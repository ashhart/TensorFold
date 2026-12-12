//! Llama's production prompt callbacks over recording caches and the real lane host, without Metal devices.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("core/engine_api.zig");
const fill = @import("core/lane_host_fill.zig");
const callbacks = @import("families/llama/prefill.zig").Callbacks(Rig);
const t = std.testing;
const gpa = t.allocator;

const Cache = struct { len: usize = 0, stream: *lanes.Stream };
const Rig = struct {
    gpa: std.mem.Allocator = gpa,
    target: lanes.fake.Fake = .{ .gpa = gpa },
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, Cache) = .empty,
    fills: std.AutoHashMapUnmanaged(*lanes.Stream, void) = .empty,
    ends: std.ArrayList(u32) = .empty,
    heads: std.ArrayList(u32) = .empty,
    held: usize = 0,
    drains: usize = 0,
    fail_at: ?usize = null,

    fn of(ptr: *anyopaque) *Rig {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return @ptrCast(@alignCast(f.prefill_hook_ctx.?));
    }
    fn whole(ptr: *anyopaque, s: *lanes.Stream) !void {
        return callbacks.whole(of(ptr), s);
    }
    fn one(ptr: *anyopaque, s: *lanes.Stream, cap: u32) !bool {
        return callbacks.one(of(ptr), s, cap);
    }
    fn cancel(ptr: *anyopaque, s: *lanes.Stream) !void {
        return callbacks.cancel(of(ptr), s);
    }
    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        of(ptr).drop(s);
    }
    fn backend(r: *Rig, stepped: bool, vt: *lanes.backend.Backend.VTable) lanes.backend.Backend {
        r.target.prefill_hook_ctx = r;
        vt.* = r.target.backend().vtable.*;
        vt.prefill = whole;
        vt.prefill_step = if (stepped) one else null;
        vt.cancel_prefill = cancel;
        vt.release = release;
        vt.reports_fill = true;
        return .{ .ptr = &r.target, .vtable = vt };
    }
    pub fn drain(r: *Rig) !void {
        r.drains += 1;
    }
    pub fn opening(r: *Rig, s: *lanes.Stream) !*Cache {
        if (r.caches.contains(s)) return error.InvalidPrompt;
        try r.caches.put(gpa, s, .{ .stream = s });
        r.held += 1;
        errdefer r.drop(s);
        const got = try r.target.lanes.getOrPut(gpa, s);
        got.value_ptr.* = .{};
        s.cached = if (s.reuse.saved != null) s.reuse.at else 0;
        const cache = try r.cacheOf(s);
        try got.value_ptr.history.appendSlice(gpa, s.prompt()[0..s.cached]);
        cache.len = s.cached;
        s.fill_at.store(s.cached, .monotonic);
        return cache;
    }
    pub fn cacheOf(r: *Rig, s: *lanes.Stream) !*Cache {
        return r.caches.getPtr(s) orelse error.UnknownStream;
    }
    pub fn promptRows(_: *Rig) usize {
        return 2048;
    }
    pub fn promptChunk(r: *Rig, cache: *Cache, ids: []const u32, last: bool) !void {
        if (r.fail_at == cache.len) return error.GpuFailed;
        const history = &r.target.lanes.getPtr(cache.stream).?.history;
        try t.expectEqual(cache.len, history.items.len);
        try history.appendSlice(gpa, ids);
        try r.ends.append(gpa, @intCast(cache.len + ids.len));
        if (last) try r.heads.append(gpa, @intCast(cache.len + ids.len));
    }
    pub fn drop(r: *Rig, s: *lanes.Stream) void {
        _ = r.fills.remove(s);
        if (r.caches.remove(s)) r.held -= 1;
        r.target.backend().release(s);
    }
    fn deinit(r: *Rig) void {
        r.caches.deinit(gpa);
        r.fills.deinit(gpa);
        r.ends.deinit(gpa);
        r.heads.deinit(gpa);
        r.target.deinit();
    }
};

const Observer = struct {
    cancelled: bool = false,
    interrupted: ?u32 = null,
    marks: std.ArrayList(u32) = .empty,
    rig: *Rig,

    fn check(ptr: *anyopaque) bool {
        return @as(*Observer, @ptrCast(@alignCast(ptr))).cancelled;
    }
    fn mark(ptr: *anyopaque, s: *lanes.Stream, at: u32) void {
        const o: *Observer = @ptrCast(@alignCast(ptr));
        const cache = o.rig.cacheOf(s) catch @panic("missing completed cache");
        t.expectEqual(@as(usize, at), cache.len) catch @panic("capture before completion");
        t.expectEqual(at, s.fill_at.load(.monotonic)) catch @panic("stale progress");
        o.marks.append(gpa, at) catch @panic("allocation failed");
    }
    fn interrupt(ptr: *anyopaque, s: *lanes.Stream, at: u32) void {
        const o: *Observer = @ptrCast(@alignCast(ptr));
        const cache = o.rig.cacheOf(s) catch @panic("released before capture");
        t.expectEqual(@as(usize, at), cache.len) catch @panic("partial capture");
        o.interrupted = at;
    }
};

test "Llama Metal steps: whole and stepped passes preserve cuts, restored positions and capture timing" {
    const ids: [5003]u32 = @splat(3);
    for ([_]u32{ 0, 64 }) |restored| {
        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(gpa);
        for ([_]bool{ false, true }) |stepped| {
            var rig: Rig = .{};
            defer rig.deinit();
            var o: Observer = .{ .rig = &rig };
            defer o.marks.deinit(gpa);
            var s = try lanes.Stream.init(gpa, .{ .id = "prompt", .prompt = &ids, .max_new = 8, .drafts = false, .chunks = &.{ 700, 1200 }, .reuse = .{ .saved = if (restored > 0) &o else null, .at = restored, .marks = &.{ 333, 1500 }, .hook = .{ .ptr = &o, .at = Observer.mark } } });
            defer s.deinit(gpa);
            defer rig.drop(&s);
            if (stepped) {
                while (!try callbacks.one(&rig, &s, 1)) {} // a scheduler hint must never split a fixed chunk
                try t.expectEqualSlices(u32, expected.items, rig.ends.items);
            } else {
                try callbacks.whole(&rig, &s);
                try expected.appendSlice(gpa, rig.ends.items);
            }
            try t.expectEqualSlices(u32, &.{ 333, 700, 1200, 1500, 3548, 5003 }, rig.ends.items);
            try t.expectEqualSlices(u32, &.{ 333, 1500 }, o.marks.items);
            try t.expectEqualSlices(u32, &.{5003}, rig.heads.items);
            try t.expectEqual(restored, s.cached);
            try t.expectEqual(@as(usize, ids.len), (try rig.cacheOf(&s)).len);
            try t.expectEqualSlices(u32, &ids, rig.target.lanes.getPtr(&s).?.history.items);
            try t.expectEqual(@as(u32, ids.len), s.fill_at.load(.monotonic));
            try t.expectEqual(@as(u32, 0), rig.fills.count());
        }
    }
}

test "Llama Metal steps: cancellation captures landed rows, failures roll back and retry has no stale fill" {
    const ids: [6161]u32 = @splat(3);
    for ([_]bool{ false, true }) |between| {
        var rig: Rig = .{};
        defer rig.deinit();
        var o: Observer = .{ .rig = &rig };
        var s = try lanes.Stream.init(gpa, .{ .id = "cancel", .prompt = &ids, .max_new = 8, .drafts = false, .cancel_check = .{ .ptr = &o, .check = Observer.check }, .reuse = .{ .saved = &o, .at = 64, .hook = .{ .ptr = &o, .at = Observer.mark, .interrupted = Observer.interrupt } } });
        defer s.deinit(gpa);
        try t.expect(!try callbacks.one(&rig, &s, 0));
        try t.expectEqual(@as(u32, 2112), s.fill_at.load(.monotonic));
        o.cancelled = true;
        if (between) {
            try callbacks.cancel(&rig, &s);
            rig.drop(&s);
        } else try t.expectError(error.Cancelled, callbacks.one(&rig, &s, 0));
        try t.expectEqual(@as(?u32, 2112), o.interrupted);
        try t.expectEqual(@as(usize, 0), o.marks.items.len);
        try t.expectEqual(@as(usize, 0), rig.held);
        try t.expectEqual(@as(u32, 0), rig.fills.count());
        o.cancelled = false;
        rig.fail_at = 2112;
        try t.expect(!try callbacks.one(&rig, &s, 0));
        try t.expectError(error.GpuFailed, callbacks.one(&rig, &s, 0));
        rig.drop(&s); // the host's later release is idempotent
        try t.expectEqual(@as(usize, 0), rig.held);
        try t.expectEqual(@as(u32, 0), rig.target.lanes.count());
        rig.fail_at = null;
        try callbacks.whole(&rig, &s);
        try t.expectEqualSlices(u32, &ids, rig.target.lanes.getPtr(&s).?.history.items);
        rig.drop(&s);
        try t.expectEqual(@as(usize, 0), rig.held);
    }
}

const Reply = struct {
    ids: std.ArrayList(u32) = .empty,
    fn event(ptr: *anyopaque, _: api.Id, e: *const api.Event) void {
        const r: *Reply = @ptrCast(@alignCast(ptr));
        if (e.* == .tokens) r.ids.appendSlice(gpa, e.tokens) catch @panic("allocation failed");
    }
    fn exact(r: *const Reply, prompt: []const u32) !void {
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        try history.appendSlice(gpa, prompt);
        try t.expect(r.ids.items.len > 1);
        for (r.ids.items) |id| {
            try t.expectEqual(lanes.fake.next(history.items, null, history.items.len), id);
            try history.append(gpa, id);
        }
    }
};

test "Llama Metal steps: failed fill registration rolls back the admitted cache before retry" {
    var rig: Rig = .{};
    defer rig.deinit();
    var failing = t.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    rig.gpa = failing.allocator();
    var s = try lanes.Stream.init(gpa, .{ .id = "allocation", .prompt = &.{ 3, 1, 4, 1 }, .max_new = 4, .drafts = false });
    defer s.deinit(gpa);
    try t.expectError(error.OutOfMemory, callbacks.one(&rig, &s, 0));
    try t.expectEqual(@as(usize, 0), rig.held);
    try t.expectEqual(@as(u32, 0), rig.caches.count());
    try t.expectEqual(@as(u32, 0), rig.target.lanes.count());
    try t.expectEqual(@as(u32, 0), rig.fills.count());
    rig.gpa = gpa;
    try t.expect(try callbacks.one(&rig, &s, 0));
    rig.drop(&s);
    try t.expectEqual(@as(usize, 0), rig.held);
}

test "Llama Metal steps: a cold 8000-row admission yields to eleven live decoders between fixed chunks" {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true, .mtp = false }, 8, 7);
    defer cfg.deinit(gpa);
    var rig: Rig = .{};
    defer rig.deinit();
    var vt: lanes.backend.Backend.VTable = undefined;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rig.backend(true, &vt), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(gpa, t.io, &core, .{ .lanes = 12 });
    defer {
        @import("core/lane_host_end.zig").closeAll(&host);
        host.stop();
    }
    var replies: [12]Reply = @splat(.{});
    defer for (&replies) |*r| r.ids.deinit(gpa);
    const short = [_]u32{ 3, 1, 4, 1 };
    for (replies[0..11], 1..) |_, id| {
        const request: api.Request = .{ .prompt = &short, .max_tokens = 40, .drafts = false };
        try host.engine().submit(@intCast(id), &request, .{ .ctx = &replies[id - 1], .event = Reply.event });
        try t.expect(host.admitOne());
        fill.run(&host);
    }
    try t.expectEqual(@as(usize, 11), core.activeCount());
    const prompt: [8000]u32 = @splat(3);
    const cold: api.Request = .{ .prompt = &prompt, .max_tokens = 4, .drafts = false };
    try host.engine().submit(12, &cold, .{ .ctx = &replies[11], .event = Reply.event });
    const before = rig.ends.items.len;
    try t.expect(host.admitOne());
    try t.expectEqual(before, rig.ends.items.len); // admission itself runs no prompt rows
    var steps: usize = 0;
    var decoded: [11]usize = @splat(1);
    while (host.filling.items.len > 0) {
        fill.run(&host);
        steps += 1;
        try t.expectEqual(before + steps, rig.ends.items.len);
        const at = @min(steps * 2048, prompt.len);
        try t.expectEqual(@as(u32, @intCast(at)), rig.ends.items[before + steps - 1]);
        for (core.live.items[0..11], decoded) |s, count| try t.expectEqual(count, s.emitted().len);
        try core.step();
        for (core.live.items[0..11], &decoded) |s, *count| {
            try t.expect(s.emitted().len > count.*);
            count.* = s.emitted().len;
        }
        @import("core/lane_host_end.zig").deliverPending(&host);
    }
    try t.expectEqual(@as(usize, 4), steps);
    while (core.activeCount() > 0) {
        try core.step();
        @import("core/lane_host_end.zig").deliverPending(&host);
    }
    for (replies[0..11]) |*r| {
        try t.expectEqual(@as(usize, 40), r.ids.items.len);
        try r.exact(&short);
    }
    try t.expectEqual(@as(usize, 4), replies[11].ids.items.len);
    try replies[11].exact(&prompt);
    try t.expectEqual(@as(u32, 0), rig.fills.count());
    try t.expectEqual(@as(usize, 0), rig.held);
}
