//! Host tests for Little's-Law pool-turnover clock and throughput-elasticity concurrency control.
const std = @import("std");
const testing = std.testing;
const el = @import("elasticity.zig");

test "pure-integer lnMicro and throughputElasticityBps match analytical values tightly" {
    try testing.expectEqual(@as(i64, 0), el.lnMicro(10, 10));
    try testing.expectApproxEqAbs(@as(f64, 693_147.0), @as(f64, @floatFromInt(el.lnMicro(2, 1))), 2.0);
    try testing.expectApproxEqAbs(@as(f64, -693_147.0), @as(f64, @floatFromInt(el.lnMicro(1, 2))), 2.0);
    try testing.expectApproxEqAbs(@as(f64, 405_465.0), @as(f64, @floatFromInt(el.lnMicro(3, 2))), 2.0);

    // 1.5x inflight with 1.15x throughput -> elasticity ~0.3447 (>= 0.30).
    const good = el.throughputElasticityBps(1000, 1150, 10, 15).?;
    try testing.expect(good >= 3_400 and good <= 3_500);

    // 1.5x inflight with 1.08x throughput -> elasticity ~0.1898 (< 0.30).
    const flat = el.throughputElasticityBps(1000, 1080, 10, 15).?;
    try testing.expect(flat >= 1_850 and flat <= 1_950);
}

test "pool-turnover clock advances +1/inflight per completion and tapers climb to zero at 10% queue" {
    const cfg = el.ElasticityConfig{ .initial_cap = 10, .max_cap = 64 };
    var ctrl = try el.ElasticityController.init(cfg);
    for (0..10) |_| ctrl.recordCompletion(10);
    try testing.expectEqual(el.turnover_unit, ctrl.turnover_micro);

    try testing.expectEqual(@as(u32, 30_000), el.taperedClimbRatioBps(cfg, 0));
    try testing.expectEqual(@as(u32, 20_000), el.taperedClimbRatioBps(cfg, 500));
    try testing.expectEqual(@as(u32, 10_000), el.taperedClimbRatioBps(cfg, 1_000));
    try testing.expectEqual(@as(u32, 10_000), el.taperedClimbRatioBps(cfg, 2_000));
}

test "elasticity probe keeps cap increase at >= 0.30 elasticity and reverts below 0.30" {
    var ctrl = try el.ElasticityController.init(.{
        .initial_cap = 10,
        .max_cap = 64,
        .cooldown_turnovers = el.turnover_unit,
    });

    // Low queue share launches a 1.5x probe (10 -> 15).
    const start = ctrl.observe(.{ .inflight = 10, .waiting = 0, .tok_per_s = 1000 });
    try testing.expectEqual(el.ElasticityAction.probe_started, start.action);
    try testing.expectEqual(@as(u32, 15), start.concurrency_cap);

    // Mid-turnover sample stays pending.
    const mid = ctrl.observe(.{ .inflight = 15, .waiting = 0, .tok_per_s = 1180, .completions_since_last = 5 });
    try testing.expectEqual(el.ElasticityAction.probe_pending, mid.action);

    // After full turnover with +18% tok/s (elasticity ~0.408 >= 0.30), cap increase is kept.
    const kept = ctrl.observe(.{ .inflight = 15, .waiting = 0, .tok_per_s = 1180, .completions_since_last = 12 });
    try testing.expectEqual(el.ElasticityAction.probe_kept, kept.action);
    try testing.expectEqual(@as(u32, 15), kept.concurrency_cap);
    try testing.expect(kept.elasticity_bps.? >= 3_000);

    // Next probe (15 -> 23) yields flat throughput (elasticity < 0.30) and reverts cleanly to 15.
    const p2 = ctrl.observe(.{ .inflight = 15, .waiting = 0, .tok_per_s = 1180 });
    try testing.expectEqual(el.ElasticityAction.probe_started, p2.action);
    try testing.expectEqual(@as(u32, 23), p2.concurrency_cap);

    const rev = ctrl.observe(.{ .inflight = 23, .waiting = 0, .tok_per_s = 1220, .completions_since_last = 25 });
    try testing.expectEqual(el.ElasticityAction.probe_reverted, rev.action);
    try testing.expectEqual(@as(u32, 15), rev.concurrency_cap);
    try testing.expect(rev.elasticity_bps.? < 3_000);
    try testing.expectEqual(@as(u64, 1), ctrl.probes_kept);
    try testing.expectEqual(@as(u64, 1), ctrl.probes_reverted);
}

test "queued share above 15% trims cap without shed; above 50% or 2x -25% drops triggers shed backoff" {
    var ctrl = try el.ElasticityController.init(.{ .initial_cap = 20, .min_cap = 2, .max_cap = 64 });

    // Neutral band 12% holds steady.
    const hold = ctrl.observe(.{ .inflight = 20, .waiting = 2, .tok_per_s = 2000 });
    try testing.expectEqual(el.ElasticityAction.hold, hold.action);
    try testing.expectEqual(@as(u32, 20), hold.concurrency_cap);

    // 20% queued share trims cap gently (20 -> 17).
    const trim = ctrl.observe(.{ .inflight = 20, .waiting = 4, .tok_per_s = 2000 });
    try testing.expectEqual(el.ElasticityAction.trim_cap, trim.action);
    try testing.expectEqual(@as(u32, 17), trim.concurrency_cap);

    // 60% queued share triggers shed backoff (17 -> 11).
    const shed_q = ctrl.observe(.{ .inflight = 10, .waiting = 6, .tok_per_s = 2000 });
    try testing.expectEqual(el.ElasticityAction.shed_backoff, shed_q.action);
    try testing.expectEqual(@as(u32, 11), shed_q.concurrency_cap);

    // Two consecutive -25% throughput drops trigger shed backoff even with zero queue.
    const drop1 = ctrl.observe(.{ .inflight = 10, .waiting = 0, .tok_per_s = 1400 });
    try testing.expectEqual(el.ElasticityAction.hold, drop1.action);
    try testing.expectEqual(@as(u8, 1), drop1.consecutive_drop_count);

    const drop2 = ctrl.observe(.{ .inflight = 10, .waiting = 0, .tok_per_s = 1000 });
    try testing.expectEqual(el.ElasticityAction.shed_backoff, drop2.action);
    try testing.expectEqual(@as(u8, 2), drop2.consecutive_drop_count);
    try testing.expect(drop2.concurrency_cap < 11);
    try testing.expectEqual(@as(u64, 2), ctrl.sheds);
}
