//! Opt-in admission reads its first draw exactly once on every path, so the same backend admits the next stream.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const Config = @import("config.zig").Config;
const be = @import("backend.zig");
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const events = @import("events.zig");
const a = std.testing.allocator;
const ids = [_]u32{ 3, 1, 4 };

/// A backend that holds each first draw until its handle is read, as a device ring does, and counts every read of it.
const Held = struct {
    target: fake.Fake = .{ .gpa = a },
    table: be.Backend.VTable = undefined,
    reads: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    unread: ?u64 = null,
    fail_first_read: bool = false,

    fn backend(h: *Held) be.Backend {
        h.table = h.target.backend().vtable.*;
        h.table.first = first;
        h.table.read = read;
        return .{ .ptr = &h.target, .vtable = &h.table, .first_before_draft = true };
    }
    fn deinit(h: *Held) void {
        h.reads.deinit(a);
        h.target.deinit();
    }
    fn self(ptr: *anyopaque) *Held {
        const t: *fake.Fake = @ptrCast(@alignCast(ptr));
        return @fieldParentPtr("target", t);
    }
    fn first(ptr: *anyopaque, s: *sm.Stream, position: u64) anyerror!u64 {
        const h = self(ptr);
        if (h.unread != null) return error.HandleOutOfStep; // the earlier first draw still holds the slot
        const handle = try h.target.backend().first(s, position);
        try h.reads.put(a, handle, 0);
        h.unread = handle;
        if (h.fail_first_read) h.target.fail_read = handle;
        return handle;
    }
    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const h = self(ptr);
        if (h.reads.getPtr(handle)) |n| {
            n.* += 1;
            if (h.unread == handle) h.unread = null; // a read gives the slot back whatever it returns, as fake.zig's
        }
        return h.target.backend().read(handle);
    }
    /// Every first draw so far was read exactly once: none left holding its slot, none read twice.
    fn once(h: *const Held) !void {
        var it = h.reads.valueIterator();
        while (it.next()) |n| try std.testing.expectEqual(@as(u32, 1), n.*);
        try std.testing.expectEqual(@as(?u64, null), h.unread);
    }
};

fn config() !Config {
    return Config.init(a, .{ .exact_width = 8, .hidden_rows = true, .mtp = true, .speculate = true, .drafts = 7 }, 8, 7);
}

/// A second, unforced stream admitted on the same engine and backend: refused while an earlier first draw is held.
fn reuse(e: *Engine, h: *Held) !void {
    var s = try sm.Stream.init(a, .{ .id = "next", .prompt = &ids, .max_new = 8 });
    defer s.deinit(a);
    try e.addStreamCommitted(&s, null);
    try std.testing.expectEqualSlices(u32, &.{fake.next(&ids, null, ids.len)}, s.emitted());
    try h.once();
    e.discard(&s);
}

test "a forced first draw is read once, traced or not, and the same backend admits the next stream" {
    for ([_]bool{ false, true }) |traced| {
        var h: Held = .{};
        defer h.deinit();
        var cfg = try config();
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(a, &cfg, h.backend(), clock.clock());
        defer e.deinit();
        var log = events.Log.init(a);
        defer log.deinit();
        if (traced) e.log = &log;
        var s = try sm.Stream.init(a, .{ .id = "forced", .prompt = &ids, .max_new = 8 });
        defer s.deinit(a);
        try s.force.append(a, 42);
        try e.addStreamCommitted(&s, null);
        try std.testing.expectEqualSlices(u32, &.{42}, s.emitted());
        try h.once();
        try reuse(&e, &h);
        e.discard(&s);
    }
}

test "a failed first read is tried once, keeps its error, and the same backend admits the next stream" {
    for ([_]bool{ false, true }) |forced| for ([_]bool{ false, true }) |traced| {
        var h: Held = .{ .fail_first_read = true };
        defer h.deinit();
        var cfg = try config();
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(a, &cfg, h.backend(), clock.clock());
        defer e.deinit();
        var log = events.Log.init(a);
        defer log.deinit();
        if (traced) e.log = &log;
        var s = try sm.Stream.init(a, .{ .id = "unread", .prompt = &ids, .max_new = 8 });
        defer s.deinit(a);
        if (forced) try s.force.append(a, 42);
        try std.testing.expectError(error.GpuFailed, e.addStreamCommitted(&s, null));
        try std.testing.expectEqual(@as(usize, 0), s.emitted().len);
        try h.once();
        e.discard(&s);
        h.fail_first_read = false;
        try reuse(&e, &h);
    };
}

test "a logprob row failing after the read leaves the draw read once for forced and drawn firsts" {
    for ([_]bool{ false, true }) |forced| {
        var h: Held = .{};
        defer h.deinit();
        var cfg = try config();
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(a, &cfg, h.backend(), clock.clock());
        defer e.deinit();
        h.table.first_row = null;
        var s = try sm.Stream.init(a, .{ .id = "row", .prompt = &ids, .max_new = 8, .logprobs = 2 });
        defer s.deinit(a);
        if (forced) try s.force.append(a, 42);
        try std.testing.expectError(error.LogprobsUnsupported, e.addStreamCommitted(&s, null));
        try h.once();
        e.discard(&s);
        try reuse(&e, &h);
    }
}

test "every allocation failure of a traced, budget-cut admission leaves its draw read once for the next stream" {
    var drawn_failures: usize = 0;
    var completed = false;
    for (0..96) |index| {
        var h: Held = .{};
        defer h.deinit();
        var fail = std.testing.FailingAllocator.init(a, .{});
        var cfg = try config();
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(fail.allocator(), &cfg, h.backend(), clock.clock());
        defer e.deinit();
        var log = events.Log.init(a);
        defer log.deinit();
        e.log = &log;
        var s = try sm.Stream.init(a, .{ .id = "cut", .prompt = &ids, .max_new = 8, .think_budget = 1, .think_close = &.{ 7, 8 } });
        defer s.deinit(a);
        fail.fail_index = fail.alloc_index + index;
        const result = e.addStreamCommitted(&s, null);
        fail.fail_index = std.math.maxInt(usize);
        result catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            if (h.reads.count() > 0) drawn_failures += 1;
            try h.once();
            if (!s.finished) e.discard(&s);
            try reuse(&e, &h);
            continue;
        };
        try std.testing.expectEqualSlices(u32, &.{7}, s.emitted());
        try h.once();
        try reuse(&e, &h);
        e.discard(&s);
        completed = true;
        break;
    }
    try std.testing.expect(drawn_failures > 0);
    try std.testing.expect(completed);
}
