//! Semi-AR step policy: the pass budget, the landing calibrator, the reach that earns a pass and the rows held.
const std = @import("std");
const t = std.testing;
const policy = @import("semiar_policy.zig");

test "Semi-AR policy: a stream runs the passes its depth needs, and a crowded round only the first" {
    const p = policy.Policy{};
    try t.expectEqual(@as(usize, 1), p.effectiveBlocks(0, 23));
    for ([_]u32{ 0, 1, 7 }) |depth| try t.expectEqual(@as(usize, 1), p.effectiveBlocks(1, depth));
    for ([_]u32{ 8, 9, 15 }) |depth| try t.expectEqual(@as(usize, 2), p.effectiveBlocks(1, depth));
    for ([_]u32{ 16, 17, 23, 99 }) |depth| try t.expectEqual(@as(usize, 3), p.effectiveBlocks(1, depth));
    for (1..5) |streams| try t.expectEqual(@as(usize, 3), p.effectiveBlocks(streams, 23));
    for (5..9) |streams| {
        try t.expectEqual(@as(usize, 1), p.effectiveBlocks(streams, 23));
        try t.expectEqual(@as(usize, 1), p.effectiveBlocks(streams, 8));
    }
    try t.expectEqual(@as(usize, 2), (policy.Policy{ .crowded_blocks = 2 }).effectiveBlocks(6, 23));
    try t.expectEqual(@as(usize, 2), (policy.Policy{ .max_streams = 0 }).effectiveBlocks(6, 15));
    try t.expectEqual(@as(usize, 2), (policy.Policy{ .blocks = 2 }).effectiveBlocks(1, 23));
    try t.expectEqual(@as(u32, 23), p.depthCap());
    try t.expectEqual(@as(u32, 7), p.crowdedDepth());
    try t.expectEqual(@as(u32, 0), (policy.Policy{ .blocks = 1 }).crowdedDepth());
    try t.expectEqual(@as(u32, 0), (policy.Policy{ .max_streams = 0 }).crowdedDepth());
    try t.expectEqual(@as(u32, 0), (policy.Policy{ .crowded_blocks = 3 }).crowdedDepth());
}

test "Semi-AR policy: a proposal reaches its own cap or a row short of the target's verify window, whichever is less" {
    const p = policy.Policy{};
    try t.expectEqual(@as(u32, 7), p.reachableDepth(8));
    try t.expectEqual(@as(u32, 15), p.reachableDepth(16));
    try t.expectEqual(@as(u32, 23), p.reachableDepth(24));
    try t.expectEqual(@as(u32, 23), p.reachableDepth(2048));
    const trained = policy.Policy.forConfig(.{ .blocks = 1 });
    try t.expectEqual(@as(usize, 1), trained.blocks);
    try t.expectEqual(@as(u32, 7), trained.depthCap());
    try t.expectEqual(@as(usize, 1), trained.effectiveBlocks(1, 23));
    try t.expectEqual(@as(u32, 7), trained.reachableDepth(24));
    try t.expectEqual(policy.Policy{}, policy.Policy.forConfig(.{ .blocks = 3 }));
    for (0..3) |pass| try t.expectEqual(7 + 8 * pass, policy.draftedRows(@intCast(pass)));
}

test "Semi-AR calibrator: bins by the loss an own log-probability carries, and counts greedy landings for sampled rounds too" {
    var cal = policy.Calibration{};
    try t.expectEqual(@as(usize, 0), policy.Calibration.bin(0));
    try t.expectEqual(@as(usize, 0), policy.Calibration.bin(0.5));
    try t.expectEqual(@as(usize, 0), policy.Calibration.bin(-0.0099));
    try t.expectEqual(@as(usize, 1), policy.Calibration.bin(-0.010));
    try t.expectEqual(@as(usize, 1), policy.Calibration.bin(-0.0299));
    try t.expectEqual(@as(usize, 14), policy.Calibration.bin(-3.999));
    try t.expectEqual(@as(usize, 15), policy.Calibration.bin(-4.0));
    try t.expectEqual(@as(usize, 15), policy.Calibration.bin(-400));
    try t.expectEqual(@as(usize, 15), policy.Calibration.bin(std.math.nan(f64)));
    try t.expectEqual(@as(usize, 15), policy.Calibration.bin(std.math.inf(f64)));
    for (policy.Calibration.cuts, 0..) |cut, i| {
        try t.expectEqual(i + 1, policy.Calibration.bin(-cut));
        try t.expectEqual(i, policy.Calibration.bin(-std.math.nextAfter(f32, cut, 0)));
    }
    const own = @log(@as(f64, 0.995));
    for (0..10) |_| cal.observe(false, own, true);
    for (0..5) |_| cal.observe(true, own, false);
    const greedy = cal.header(false);
    const sampled = cal.header(true);
    try t.expectEqual(@as(f32, 10), greedy.observed[0]);
    try t.expectEqual(@as(f32, 10), greedy.landed[0]);
    try t.expectEqual(@as(f32, 15), sampled.observed[0]);
    try t.expectEqual(@as(f32, 10), sampled.landed[0]);
    try t.expectEqual(@as(f32, 0), sampled.observed[1]);
    try t.expectEqual(@as(f32, 1), greedy.reach);
    try t.expectEqual(@as(u32, 0), greedy.held);
    try t.expectEqual(@as(u32, 0), greedy.continues);
    try t.expectEqual(@as(u32, 0), greedy.pass);
    try t.expectApproxEqAbs(@as(f64, (10.0 + 2.0 * 0.995) / 12.0), cal.chance(false, own), 1e-12);
    try t.expectApproxEqAbs(@as(f64, (10.0 + 2.0 * 0.995) / 17.0), cal.chance(true, own), 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0.995), (policy.Calibration{}).chance(false, own), 1e-12);
    try t.expectApproxEqAbs(@exp(@as(f64, -20.0)), (policy.Calibration{}).chance(false, std.math.nan(f64)), 1e-15);
    try t.expectEqual((policy.Calibration{}).chance(false, -20.0), (policy.Calibration{}).chance(false, std.math.inf(f64)));
    try t.expectEqual(@as(f64, 1), (policy.Calibration{}).chance(false, 0.001));
}

test "Semi-AR policy: a pass earns the next when its reach clears the threshold, with a pass and the depth to spare" {
    const p = policy.Policy{};
    const high: [7]f32 = @splat(0.96);
    const low: [7]f32 = @splat(0.9);
    try t.expect(policy.continues(p, 0, 1, 23, policy.reach(&high)));
    const rounded = [_]f32{ @bitCast(@as(u32, 0x3f400003)), @bitCast(@as(u32, 0x3f2aaaa8)), 1, 1, 1, 1, 1 };
    try t.expectEqual(@as(f64, 0.5), policy.reach(&rounded));
    try t.expect(policy.continues(p, 0, 1, 15, policy.reach(&rounded)));
    try t.expect(!policy.continues(p, 0, 1, 23, policy.reach(&low)));
    try t.expect(!policy.continues(p, 0, 1, 7, policy.reach(&high)));
    try t.expect(!policy.continues(p, 0, 6, 23, policy.reach(&high)));
    try t.expect(policy.continues(p, 1, 1, 23, 0.9));
    try t.expect(!policy.continues(p, 1, 1, 15, 0.9));
    try t.expect(!policy.continues(p, 2, 1, 23, 0.9));
    try t.expect(policy.continues(p, 0, 1, 23, policy.reach(&[_]f32{ 0.5, 1, 1, 1, 1, 1, 1 })));
    try t.expect(!policy.continues(p, 0, 1, 23, policy.reach(&[_]f32{ 0.4999, 1, 1, 1, 1, 1, 1 })));
    try t.expectEqual(@as(f64, 0.5), policy.reach(&[_]f32{ 0.5, 4, 2, 1, 1, 1, 1 }));
    try t.expectEqual(@as(f64, 0), policy.reach(&[_]f32{ 0.5, 4, -1, 1, 1, 1, 1 }));
    try t.expectEqual(@as(f64, 1), policy.reach(&.{}));
    const anything = policy.Policy{ .tau1 = 0 };
    try t.expect(policy.continues(anything, 0, 1, 23, policy.reach(&[_]f32{ 0, 1, 1, 1, 1, 1, 1 })));
    const broken = [_]f32{ std.math.nan(f32), 1, 1, 1, 1, 1, 1 };
    try t.expectEqual(@as(f64, -1), policy.reach(&broken));
    try t.expect(!policy.continues(anything, 0, 1, 23, policy.reach(&broken)));
    try t.expect(!policy.continues(anything, 0, 1, 23, std.math.nan(f64)));
    var cal = policy.Calibration{};
    const own = @log(@as(f64, 0.96));
    for (0..10) |_| cal.observe(true, own, false);
    try t.expectApproxEqAbs(policy.reach(&high), policy.calibratedReach(&high, false, &policy.Calibration{}), 1e-12);
    try t.expectApproxEqAbs(policy.reach(&high), policy.calibratedReach(&high, false, &cal), 1e-12);
    try t.expect(policy.continues(p, 0, 1, 23, policy.calibratedReach(&high, false, &cal)));
    try t.expect(!policy.continues(p, 0, 1, 23, policy.calibratedReach(&high, true, &cal)));
    try t.expectApproxEqAbs(@as(f64, 0.96), cal.chance(false, own), 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0.16), cal.chance(true, own), 1e-12);
    try t.expectEqual(@as(f64, -1), policy.calibratedReach(&broken, false, &cal));
    try t.expectEqual(@as(f64, 1), policy.calibratedReach(&.{}, true, &cal));
}

test "Semi-AR policy: the header a pass starts from carries the stream's budget and thresholds around the table" {
    const p = policy.Policy{ .tau1 = 0.4, .tau2 = 0.6 };
    var cal = policy.Calibration{};
    cal.observe(false, -0.5, true);
    const lone = p.header(1, 23, 0, false, &cal);
    try t.expectEqual(@as(f32, 0.4), lone.tau1);
    try t.expectEqual(@as(f32, 0.6), lone.tau2);
    try t.expectEqual(@as(u32, 3), lone.blocks);
    try t.expectEqual(@as(u32, 23), lone.depth);
    try t.expectEqual(@as(u32, 0), lone.pass);
    try t.expectEqual(@as(u32, 0), lone.continues);
    try t.expectEqual(@as(f32, 1), lone.reach);
    try t.expectEqual(@as(u32, 0), lone.held);
    try t.expectEqual(@as(f32, 1), lone.observed[7]);
    try t.expectEqual(@as(f32, 1), lone.landed[7]);
    const crowded = p.header(6, 23, 1, true, &cal);
    try t.expectEqual(@as(u32, 1), crowded.blocks);
    try t.expectEqual(@as(u32, 1), crowded.pass);
    try t.expectEqual(@as(u32, 2), p.header(1, 12, 0, true, &cal).blocks);
    try t.expectEqual(@as(f32, 1), crowded.observed[7]);
    cal.observe(true, -0.5, false);
    try t.expectEqual(@as(f32, 2), p.header(1, 23, 0, true, &cal).observed[7]);
    try t.expectEqual(@as(f32, 1), p.header(1, 23, 0, true, &cal).landed[7]);
    try t.expectEqual(@as(f32, 1), p.header(1, 23, 0, false, &cal).observed[7]);
}

test "Semi-AR policy: a proposal holds its leading rows while their reach clears the floor, and every row without one" {
    const reaches = [_]f32{ 0.9, 0.5, 0.12, 0.9, 0.9 };
    try t.expectEqual(@as(u32, 2), policy.heldRows(&reaches, policy.hold_floor));
    try t.expectEqual(@as(u32, 5), policy.heldRows(&reaches, 0));
    try t.expectEqual(@as(u32, 0), policy.heldRows(&reaches, 0.95));
    try t.expectEqual(@as(u32, 2), policy.heldRows(&[_]f32{ 0.9, 0.1301, 0.1 }, policy.hold_floor));
    try t.expectEqual(@as(u32, 1), policy.heldRows(&[_]f32{ 0.9, 0.1299, 0.9 }, policy.hold_floor));
    try t.expectEqual(@as(u32, 0), policy.heldRows(&[_]f32{ std.math.nan(f32), 0.9, 0.9 }, policy.hold_floor));
    try t.expectEqual(@as(u32, 0), policy.heldRows(&.{}, policy.hold_floor));
    try t.expectEqual(@as(f32, 0.90), policy.proposal_top_p);
    try t.expectEqual(@as(f64, 0.13), policy.hold_floor);
    const high: [7]f32 = @splat(0.96);
    for (1..8) |rows| {
        const reach = policy.reach(high[0..rows]);
        try t.expectApproxEqRel(std.math.pow(f64, @as(f64, @as(f32, 0.96)), @floatFromInt(rows)), reach, @as(f64, @floatFromInt(rows)) * @as(f64, std.math.floatEps(f32)));
        var cumulative: [7]f32 = @splat(@floatCast(reach));
        try t.expectEqual(@as(u32, @intCast(rows)), policy.heldRows(cumulative[0..rows], 0.75));
        cumulative[rows - 1] = 0.1;
        try t.expectEqual(@as(u32, @intCast(rows - 1)), policy.heldRows(cumulative[0..rows], 0.75));
    }
}
