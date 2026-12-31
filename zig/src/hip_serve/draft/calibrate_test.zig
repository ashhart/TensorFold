//! Host unit tests for GPU-event calibration, steady-state convergence, anomaly detection, and monotonicity clamping.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const calibrate = @import("calibrate.zig");

test "draft calibrate: sampleSteadyTol converges on clean pairs, boost settle, preemption spikes, and noisy medians" {
    const Seq = struct {
        vals: []const f64,
        idx: *usize,
        fn run(s: @This()) anyerror!f64 {
            const v = s.vals[s.idx.*];
            s.idx.* += 1;
            return v;
        }
    };
    const tol: f64 = 0.015;
    // Clean pair stops after 2 calls.
    {
        var idx: usize = 0;
        const got = try calibrate.sampleSteadyTol(tol, Seq{ .vals = &.{ 25.5, 25.6, 99.0 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 2), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 25.55), got, 1e-9);
    }
    // 210W PPT boost on rep 0 then steady settle on reps 1..2.
    {
        var idx: usize = 0;
        const got = try calibrate.sampleSteadyTol(tol, Seq{ .vals = &.{ 84.0, 87.3, 87.5 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 3), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 87.4), got, 1e-9);
    }
    // Preemption spike on rep 0 rejected cleanly.
    {
        var idx: usize = 0;
        const got = try calibrate.sampleSteadyTol(tol, Seq{ .vals = &.{ 314.0, 54.1, 54.2 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 3), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 54.15), got, 1e-9);
    }
    // Noisy 5 reps falls back to median.
    {
        var idx: usize = 0;
        const got = try calibrate.sampleSteadyTol(tol, Seq{ .vals = &.{ 60.0, 34.0, 48.0, 35.0, 42.0 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 5), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 42.0), got, 1e-9);
    }
}

test "draft calibrate: holdAnchorSuspicious and sanitizeHoldMonotonic detect spikes and clamp inversions" {
    var holds = [_]lanes.depth.HoldCost{
        .{ .streams = 1, .depth = 15, .ms = 4.2 },
        .{ .streams = 2, .depth = 15, .ms = 14.0 },
        .{ .streams = 4, .depth = 15, .ms = 5.1 },
        .{ .streams = 8, .depth = 15, .ms = 6.3 },
    };
    try std.testing.expect(!calibrate.holdAnchorSuspicious(&holds, 0));
    try std.testing.expect(calibrate.holdAnchorSuspicious(&holds, 1));
    try std.testing.expect(!calibrate.holdAnchorSuspicious(&holds, 2));
    calibrate.sanitizeHoldMonotonic(&holds);
    try std.testing.expectApproxEqAbs(@as(f64, 4.2), holds[0].ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.1), holds[1].ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.1), holds[2].ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 6.3), holds[3].ms, 1e-9);
}

test "draft calibrate: EventTimer uses hip.Event.elapsedMs when finite and falls back on non-positive readings" {
    const Mock = struct {
        var next_ev: usize = 0;
        var elapsed_out: f32 = 1.75;
        var records: u32 = 0;
        var syncs: u32 = 0;
        var destroys: u32 = 0;
        fn create(out: *hip.abi.Event, _: c_uint) callconv(.c) hip.abi.Result {
            next_ev += 1;
            out.* = @ptrFromInt(0x1000 * next_ev);
            return 0;
        }
        fn destroy(_: hip.abi.Event) callconv(.c) hip.abi.Result {
            destroys += 1;
            return 0;
        }
        fn record(_: hip.abi.Event, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
            records += 1;
            return 0;
        }
        fn sync(_: hip.abi.Event) callconv(.c) hip.abi.Result {
            syncs += 1;
            return 0;
        }
        fn elapsed(out: *f32, _: hip.abi.Event, _: hip.abi.Event) callconv(.c) hip.abi.Result {
            out.* = elapsed_out;
            return 0;
        }
        fn noop(_: void) anyerror!void {}
    };
    var r: hip.Runtime = undefined;
    r.api.hipEventCreateWithFlags = Mock.create;
    r.api.hipEventDestroy = Mock.destroy;
    r.api.hipEventRecord = Mock.record;
    r.api.hipEventSynchronize = Mock.sync;
    r.api.hipEventElapsedTime = Mock.elapsed;
    Mock.next_ev = 0;
    Mock.records = 0;
    Mock.syncs = 0;
    Mock.destroys = 0;
    const stream: hip.Stream = .{ .r = &r, .handle = @ptrFromInt(0x5000) };
    var timer = calibrate.EventTimer.init(&r);
    Mock.elapsed_out = 1.75;
    const gpu_ms = try timer.time(stream, std.testing.io, {}, Mock.noop);
    try std.testing.expectApproxEqAbs(@as(f64, 1.75), gpu_ms, 1e-6);
    try std.testing.expectEqual(@as(u32, 2), Mock.records);
    try std.testing.expectEqual(@as(u32, 1), Mock.syncs);
    // Zero or NaN GPU elapsed falls back to host awake clock (>= 0, finite).
    Mock.elapsed_out = std.math.nan(f32);
    const fallback_ms = try timer.time(stream, std.testing.io, {}, Mock.noop);
    try std.testing.expect(std.math.isFinite(fallback_ms) and fallback_ms >= 0);
    timer.deinit();
    try std.testing.expectEqual(@as(u32, 2), Mock.destroys);
}
