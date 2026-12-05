//! The round profiler's accounting and its boundaries, on a driver whose events are counters.
const std = @import("std");
const cuda = @import("cuda");
const prof = @import("cuda_round_prof.zig");

/// A driver whose events are counters: a boundary recorded after another is one millisecond later.
const Fake = struct {
    var next: usize = 1;
    var fail_all = false;
    var fail_start: ?usize = null;

    fn create(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(next);
        next += 1;
        return 0;
    }

    fn record(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn destroy(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn elapsed(out: *f32, start: cuda.abi.Event, end: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        if (fail_all or fail_start == @intFromPtr(start.?)) return cuda.abi.error_not_ready;
        out.* = @floatFromInt(@intFromPtr(end.?) - @intFromPtr(start.?));
        return 0;
    }
};

fn driver() cuda.Driver {
    var d: cuda.Driver = undefined;
    d.api.cuEventCreate = Fake.create;
    d.api.cuEventRecord = Fake.record;
    d.api.cuEventDestroy_v2 = Fake.destroy;
    d.api.cuEventElapsedTime = Fake.elapsed;
    return d;
}

fn streamOf(d: *const cuda.Driver) cuda.Stream {
    return .{ .d = d, .handle = null };
}

test "round profiler: the parts add up to the time measured, and each part's share of it" {
    var t: prof.Times = .{};
    try std.testing.expectEqual(@as(u64, 0), t.total());
    try std.testing.expectEqual(@as(f64, 0), t.share(.attn));
    t.add(.attn, 500);
    t.add(.moe, 300);
    t.add(.attn, 200);
    try std.testing.expectEqual(@as(u64, 1000), t.total());
    try std.testing.expectEqual(@as(usize, 3), t.marks);
    try std.testing.expectEqual(@as(u64, 700), t.us[@backingInt(prof.Part.attn)]);
    try std.testing.expectEqual(@as(f64, 0.7), t.share(.attn));
    var shares: f64 = 0;
    for (std.enums.values(prof.Part)) |p| shares += t.share(p);
    try std.testing.expectApproxEqAbs(@as(f64, 1), shares, 1e-9);
}

test "round profiler: a round's five parts are one millisecond each, and the totals carry every round" {
    var d = driver();
    var p = try prof.Prof.init(&d, streamOf(&d));
    for (0..2) |round| {
        p.begin();
        p.mark(.input);
        p.mark(.attn);
        p.mark(.readout);
        p.mark(.moe);
        p.finish(.head, 5, 6.5);
        try std.testing.expectEqual(round + 1, p.rounds);
        try std.testing.expectEqual(@as(usize, 5), p.round.marks);
        try std.testing.expectEqual(@as(u64, 5000), p.round.total());
        for (p.round.us) |us| try std.testing.expectEqual(@as(u64, 1000), us);
    }
    try std.testing.expectEqual(@as(u64, 10000), p.total.total());
    try std.testing.expect(p.report());
}

test "round profiler: a round with no marks prints nothing, and a finish without a begin records nothing" {
    var d = driver();
    var p: prof.Prof = .{ .d = &d, .stream = streamOf(&d) };
    p.finish(.head, 1, 1.0);
    try std.testing.expectEqual(@as(usize, 0), p.rounds);
    try std.testing.expect(!p.report());
}

test "round profiler: a round of dropped elapsed events remains reportable" {
    var d = driver();
    var p = try prof.Prof.init(&d, streamOf(&d));
    defer p.deinit();
    Fake.fail_all = true;
    defer Fake.fail_all = false;
    p.begin();
    p.mark(.input);
    p.finish(.head, 5, 6.5);
    try std.testing.expectEqual(@as(usize, 1), p.rounds);
    try std.testing.expectEqual(@as(usize, 0), p.round.marks);
    try std.testing.expectEqual(@as(u64, 0), p.round.total());
    try std.testing.expect(p.report());
}

test "round profiler: a dropped segment is counted without losing successful times or later rounds" {
    var d = driver();
    var p = try prof.Prof.init(&d, streamOf(&d));
    defer p.deinit();
    p.begin();
    p.mark(.input);
    p.mark(.attn);
    Fake.fail_start = @intFromPtr(p.ev[1].handle.?);
    defer Fake.fail_start = null;
    p.finish(.head, 5, 6.5);
    try std.testing.expectEqual(@as(usize, 2), p.round.marks);
    try std.testing.expectEqual(@as(usize, 1), p.round.dropped);
    try std.testing.expectEqual(@as(u64, 2000), p.round.total());
    Fake.fail_start = null;
    p.begin();
    p.finish(.head, 1, 1.5);
    try std.testing.expectEqual(@as(usize, 0), p.round.dropped);
    try std.testing.expectEqual(@as(usize, 3), p.total.marks);
    try std.testing.expectEqual(@as(usize, 1), p.total.dropped);
    try std.testing.expectEqual(@as(u64, 3000), p.total.total());
    try std.testing.expectEqual(@as(usize, 2), p.rounds);
}
