//! Cumulative host time per lane engine, published through its status snapshot.
const Phase = struct { calls: u64 = 0, ns: u64 = 0 };

pub const Totals = struct {
    step: Phase = .{},
    verify: Phase = .{},
    draft: Phase = .{},
};

const std = @import("std");
const be = @import("backend.zig");
const Engine = @import("engine.zig").Engine;

pub fn start(e: *const Engine) i128 {
    return if (e.round_metrics != null) e.clock.vtable.host_ns.?(e.clock.ptr) else 0;
}

pub fn stop(e: *Engine, comptime field: []const u8, began: i128) void {
    if (e.round_metrics) |*totals| {
        const phase = &@field(totals, field);
        phase.calls += 1;
        phase.ns += @intCast(@max(0, start(e) - began));
    }
}

/// Time one synchronous call even when its windows belong to several streams.
pub fn verify(e: *Engine, windows: []const be.Window, out: []be.Verified) !void {
    const began = start(e);
    defer stop(e, "verify", began);
    try e.backend.verify(windows, out);
}

pub fn draft(e: *Engine, requests: []const be.DraftRequest) !void {
    const began = start(e);
    defer stop(e, "draft", began);
    try e.backend.draftIn(e.arena.allocator(), requests);
}

test "round metrics count a lone and a shared step, with no extra clock reads when disabled" {
    const Clock = struct {
        reads: u64 = 0,
        fn start(_: *anyopaque) void {}
        fn elapsed(_: *anyopaque, _: be.Mark) f64 {
            return 1;
        }
        fn now(ptr: *anyopaque) i128 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.reads += 1;
            return self.reads;
        }
    };
    const a = std.testing.allocator;
    const Stream = @import("stream.zig").Stream;
    for ([_]bool{ false, true }) |enabled| {
        var target: @import("fake.zig").Fake = .{ .gpa = a, .head_accepts = 1 };
        defer target.deinit();
        var clock: Clock = .{};
        var cfg = try @import("config.zig").Config.init(a, .{ .exact_width = 4, .hidden_rows = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 1 }, 4, 3);
        defer cfg.deinit(a);
        var e = Engine.init(a, &cfg, target.backend(), .{ .ptr = &clock, .vtable = &.{ .start = Clock.start, .elapsed_ms = Clock.elapsed, .host_ns = Clock.now } });
        defer e.deinit();
        if (enabled) e.round_metrics = .{};
        var first = try Stream.init(a, .{ .id = "one", .prompt = &.{1}, .max_new = 16 });
        defer first.deinit(a);
        var second = try Stream.init(a, .{ .id = "two", .prompt = &.{2}, .max_new = 16 });
        defer second.deinit(a);
        try e.addStream(&first);
        defer e.discard(&first);
        try e.step();
        try e.addStream(&second);
        defer e.discard(&second);
        try e.step();
        if (enabled) {
            const t = e.round_metrics.?;
            try std.testing.expectEqual(@as(u64, 2), t.step.calls);
            try std.testing.expectEqual(@as(u64, 2), t.verify.calls);
            try std.testing.expectEqual(t.verify.calls, t.verify.ns);
            try std.testing.expect(t.draft.calls > 0);
            try std.testing.expectEqual(t.draft.calls, t.draft.ns);
            try std.testing.expectEqual(2 + 2 * (t.verify.calls + t.draft.calls), t.step.ns);
        } else try std.testing.expectEqual(@as(u64, 0), clock.reads);
    }
}
