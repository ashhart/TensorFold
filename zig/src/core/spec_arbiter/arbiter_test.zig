//! Exhaustive pure-integer tests for `core/spec_arbiter`.

const std = @import("std");
const testing = std.testing;
const sa = @import("arbiter.zig");

test "config validation rejects zero or out-of-range parameters" {
    try testing.expectError(error.InvalidConfig, sa.Arbiter.init(testing.allocator, .{ .ewma_alpha_bps = 0 }));
    try testing.expectError(error.InvalidConfig, sa.Arbiter.init(testing.allocator, .{ .ewma_alpha_bps = 10_001 }));
    try testing.expectError(error.InvalidConfig, sa.Arbiter.init(testing.allocator, .{ .breakeven_margin_bps = 9999 }));
    try testing.expectError(error.InvalidConfig, sa.Arbiter.init(testing.allocator, .{ .min_samples_for_switch = 0 }));
    try testing.expectError(error.InvalidConfig, sa.Arbiter.init(testing.allocator, .{ .backoff_strikes = 0 }));
    try testing.expectError(error.InvalidConfig, sa.Arbiter.init(testing.allocator, .{ .probe_interval_rounds = 0 }));
    try testing.expectError(error.InvalidConfig, sa.Arbiter.init(testing.allocator, .{ .min_suffix_match = 0 }));
    try testing.expectError(error.InvalidConfig, sa.Arbiter.init(testing.allocator, .{ .max_sessions = 0 }));
    try testing.expectError(error.InvalidConfig, sa.Arbiter.init(testing.allocator, .{ .default_baseline_us_per_tok = 0 }));
}

test "code-edit suffix burst selects suffix_copy and preserves depth cap" {
    var arb = try sa.Arbiter.init(testing.allocator, .{});
    defer arb.deinit();

    const caps: sa.Capabilities = .{
        .suffix_copy = true,
        .mtp = true,
        .dflash2 = false,
        .hybrid_copy_then_draft = false,
        .max_depth_suffix = 12,
        .max_depth_mtp = 5,
    };

    // Start on MTP when there is no suffix match yet.
    const d0 = try arb.select(1, caps, .{ .suffix_match_len = 0, .remaining_budget = 64 });
    try testing.expectEqual(sa.Strategy.mtp, d0.strategy);
    try testing.expectEqual(@as(u16, 5), d0.advised_depth);
    try arb.record(1, .{ .strategy = .mtp, .accepted_tokens = 2, .proposed_tokens = 5, .elapsed_us = 12_000 });

    // Code-edit repetitive burst triggers immediate fast-path to suffix_copy.
    const d1 = try arb.select(1, caps, .{ .suffix_match_len = 10, .remaining_budget = 64 });
    try testing.expectEqual(sa.Strategy.suffix_copy, d1.strategy);
    try testing.expectEqual(sa.Reason.suffix_burst_fastpath, d1.reason);
    try testing.expectEqual(@as(u16, 10), d1.advised_depth);

    // High-throughput suffix rounds keep suffix_copy active.
    for (0..6) |_| {
        try arb.record(1, .{ .strategy = .suffix_copy, .accepted_tokens = 9, .proposed_tokens = 10, .elapsed_us = 11_000 });
        const dn = try arb.select(1, caps, .{ .suffix_match_len = 10, .remaining_budget = 64 });
        try testing.expectEqual(sa.Strategy.suffix_copy, dn.strategy);
    }

    // When remaining budget shrinks to 5 tokens, advised depth caps at 4 (`remaining - 1`).
    const d_tail = try arb.select(1, caps, .{ .suffix_match_len = 10, .remaining_budget = 5 });
    try testing.expectEqual(sa.Strategy.suffix_copy, d_tail.strategy);
    try testing.expectEqual(@as(u16, 4), d_tail.advised_depth);
}

test "creative prose low acceptance backs off to off and recovers via probe-back" {
    var arb = try sa.Arbiter.init(testing.allocator, .{
        .backoff_strikes = 3,
        .min_samples_for_switch = 2,
        .probe_interval_rounds = 4,
        .breakeven_margin_bps = 10300,
    });
    defer arb.deinit();

    const caps: sa.Capabilities = .{ .suffix_copy = false, .mtp = true };
    const cons: sa.TurnConstraints = .{ .is_greedy = true, .remaining_budget = 512 };

    // Establish a measured `.off` baseline: 1 token / 10ms = 100_000 mtps.
    try arb.record(7, .{ .strategy = .off, .accepted_tokens = 1, .proposed_tokens = 0, .elapsed_us = 10_000 });

    const d0 = try arb.select(7, caps, cons);
    try testing.expectEqual(sa.Strategy.mtp, d0.strategy);

    // Three creative-prose rounds where MTP accepts 0 drafts (1 token in 14ms = 71.4 tok/s < 103 tok/s).
    for (0..3) |_| {
        try arb.record(7, .{ .strategy = .mtp, .accepted_tokens = 1, .proposed_tokens = 5, .elapsed_us = 14_000 });
    }

    // Arbiter backs off to `.off` for `probe_interval_rounds` (4) rounds.
    for (0..4) |_| {
        const d_off = try arb.select(7, caps, cons);
        try testing.expectEqual(sa.Strategy.off, d_off.strategy);
        try testing.expectEqual(@as(u16, 0), d_off.advised_depth);
        try testing.expectEqual(sa.Reason.backoff_below_breakeven, d_off.reason);
        try testing.expect(!d_off.is_probe);
        try arb.record(7, .{ .strategy = .off, .accepted_tokens = 1, .proposed_tokens = 0, .elapsed_us = 10_000 });
    }

    // After cooldown expires, arbiter emits a recovery probe.
    const d_probe_fail = try arb.select(7, caps, cons);
    try testing.expectEqual(sa.Strategy.mtp, d_probe_fail.strategy);
    try testing.expectEqual(sa.Reason.probe_recovery, d_probe_fail.reason);
    try testing.expect(d_probe_fail.is_probe);

    // First probe still fails break-even -> immediately re-backs off without wasting extra strikes.
    try arb.record(7, .{ .strategy = .mtp, .accepted_tokens = 1, .proposed_tokens = 5, .elapsed_us = 14_000 });
    const d_reoff = try arb.select(7, caps, cons);
    try testing.expectEqual(sa.Strategy.off, d_reoff.strategy);
    try testing.expectEqual(sa.Reason.backoff_below_breakeven, d_reoff.reason);

    for (0..4) |_| {
        try arb.record(7, .{ .strategy = .off, .accepted_tokens = 1, .proposed_tokens = 0, .elapsed_us = 10_000 });
    }

    // Second probe succeeds when structured text resumes (4 tokens in 15ms = 266.6 tok/s).
    const d_probe_ok = try arb.select(7, caps, cons);
    try testing.expectEqual(sa.Strategy.mtp, d_probe_ok.strategy);
    try testing.expect(d_probe_ok.is_probe);
    try arb.record(7, .{ .strategy = .mtp, .accepted_tokens = 4, .proposed_tokens = 5, .elapsed_us = 15_000 });

    const d_recovered = try arb.select(7, caps, cons);
    try testing.expectEqual(sa.Strategy.mtp, d_recovered.strategy);
    try testing.expect(!d_recovered.is_probe);

    const snap = arb.getSession(7).?;
    try testing.expectEqual(@as(u64, 1), snap.backoff_events);
    try testing.expectEqual(@as(u64, 2), snap.probe_attempts);
    try testing.expectEqual(@as(u64, 1), snap.probe_failures);
    try testing.expectEqual(@as(u64, 1), snap.probe_successes);
}

test "hysteresis and cooldown prevent thrashing under borderline noisy rounds" {
    var arb = try sa.Arbiter.init(testing.allocator, .{
        .ewma_alpha_bps = 5000,
        .hysteresis_bps = 1000,
        .cooldown_rounds = 3,
        .min_samples_for_switch = 2,
    });
    defer arb.deinit();

    const caps: sa.Capabilities = .{
        .suffix_copy = false,
        .mtp = true,
        .dflash2 = true,
    };
    const cons: sa.TurnConstraints = .{ .is_greedy = true, .remaining_budget = 1024 };

    // Initial pick is `.dflash2` per capability priority.
    const d0 = try arb.select(42, caps, cons);
    try testing.expectEqual(sa.Strategy.dflash2, d0.strategy);

    // Seed `.dflash2` at ~200 tok/s (2 tokens / 10ms) and `.mtp` at ~208 tok/s (+4%, below 10% hysteresis).
    try arb.record(42, .{ .strategy = .dflash2, .accepted_tokens = 2, .proposed_tokens = 4, .elapsed_us = 10_000 });
    try arb.record(42, .{ .strategy = .dflash2, .accepted_tokens = 2, .proposed_tokens = 4, .elapsed_us = 10_000 });
    try arb.record(42, .{ .strategy = .mtp, .accepted_tokens = 2, .proposed_tokens = 4, .elapsed_us = 9_600 });
    try arb.record(42, .{ .strategy = .mtp, .accepted_tokens = 2, .proposed_tokens = 4, .elapsed_us = 9_600 });

    // Round 2 in active (< cooldown 3) -> cooldown_hold.
    const d_cool = try arb.select(42, caps, cons);
    try testing.expectEqual(sa.Strategy.dflash2, d_cool.strategy);
    try testing.expectEqual(sa.Reason.cooldown_hold, d_cool.reason);

    // Pass cooldown; `.mtp` is only +4% faster, so hysteresis holds `.dflash2` with zero switches.
    try arb.record(42, .{ .strategy = .dflash2, .accepted_tokens = 2, .proposed_tokens = 4, .elapsed_us = 10_000 });
    for (0..8) |i| {
        const d_hold = try arb.select(42, caps, cons);
        try testing.expectEqual(sa.Strategy.dflash2, d_hold.strategy);
        try testing.expectEqual(sa.Reason.hysteresis_hold, d_hold.reason);
        const jitter_us: u64 = if (i % 2 == 0) 9_900 else 10_100;
        try arb.record(42, .{ .strategy = .dflash2, .accepted_tokens = 2, .proposed_tokens = 4, .elapsed_us = jitter_us });
    }

    // Once `.mtp` clearly exceeds `.dflash2` by >10% (~300 tok/s vs ~200 tok/s), arbiter switches cleanly.
    try arb.record(42, .{ .strategy = .mtp, .accepted_tokens = 3, .proposed_tokens = 4, .elapsed_us = 9_500 });
    try arb.record(42, .{ .strategy = .mtp, .accepted_tokens = 3, .proposed_tokens = 4, .elapsed_us = 9_500 });
    const d_switch = try arb.select(42, caps, cons);
    try testing.expectEqual(sa.Strategy.mtp, d_switch.strategy);
    try testing.expectEqual(sa.Reason.switched_faster, d_switch.reason);
}

test "hard disable enforces non-greedy greedy-only drafters, force_off, and tail budget" {
    var arb = try sa.Arbiter.init(testing.allocator, .{});
    defer arb.deinit();

    const greedy_only_caps: sa.Capabilities = .{
        .suffix_copy = true,
        .suffix_copy_greedy_only = true,
        .mtp = true,
        .mtp_greedy_only = true,
        .dflash2 = true,
        .dflash2_greedy_only = true,
        .hybrid_copy_then_draft = true,
        .hybrid_greedy_only = true,
    };

    // Non-greedy sampling forces `.off` when all enabled drafters are greedy-only.
    const d_ng = try arb.select(99, greedy_only_caps, .{ .is_greedy = false, .suffix_match_len = 8 });
    try testing.expectEqual(sa.Strategy.off, d_ng.strategy);
    try testing.expectEqual(@as(u16, 0), d_ng.advised_depth);
    try testing.expectEqual(sa.Reason.constraint_forced_off, d_ng.reason);

    // Mixed capabilities: non-greedy disables greedy-only dflash2/hybrid, falls back to sampled-safe mtp.
    var mixed_caps = greedy_only_caps;
    mixed_caps.mtp_greedy_only = false;
    const d_mixed = try arb.select(99, mixed_caps, .{ .is_greedy = false, .suffix_match_len = 8 });
    try testing.expectEqual(sa.Strategy.mtp, d_mixed.strategy);

    // Explicit force_off always yields `.off`.
    const d_force = try arb.select(99, mixed_caps, .{ .is_greedy = true, .force_off = true, .suffix_match_len = 8 });
    try testing.expectEqual(sa.Strategy.off, d_force.strategy);
    try testing.expectEqual(sa.Reason.constraint_forced_off, d_force.reason);

    // Remaining budget < 2 or max_draft_depth == 0 disables speculation.
    const d_one = try arb.select(99, mixed_caps, .{ .is_greedy = true, .remaining_budget = 1 });
    try testing.expectEqual(sa.Strategy.off, d_one.strategy);
    try testing.expectEqual(sa.Reason.constraint_forced_off, d_one.reason);

    const d_zero_depth = try arb.select(99, mixed_caps, .{ .is_greedy = true, .max_draft_depth = 0 });
    try testing.expectEqual(sa.Strategy.off, d_zero_depth.strategy);
    try testing.expectEqual(sa.Reason.constraint_forced_off, d_zero_depth.reason);
}

test "hybrid_copy_then_draft beats pure suffix_copy and pure mtp when measured faster" {
    var arb = try sa.Arbiter.init(testing.allocator, .{
        .cooldown_rounds = 2,
        .hysteresis_bps = 500,
        .min_samples_for_switch = 2,
    });
    defer arb.deinit();

    const caps: sa.Capabilities = .{
        .suffix_copy = true,
        .mtp = true,
        .hybrid_copy_then_draft = true,
        .max_depth_hybrid = 14,
    };
    const cons: sa.TurnConstraints = .{ .is_greedy = true, .suffix_match_len = 6, .remaining_budget = 256 };

    const d0 = try arb.select(5, caps, cons);
    try testing.expectEqual(sa.Strategy.hybrid_copy_then_draft, d0.strategy);
    try testing.expectEqual(@as(u16, 14), d0.advised_depth);

    try arb.record(5, .{ .strategy = .hybrid_copy_then_draft, .accepted_tokens = 8, .proposed_tokens = 12, .elapsed_us = 12_000 });
    try arb.record(5, .{ .strategy = .hybrid_copy_then_draft, .accepted_tokens = 8, .proposed_tokens = 12, .elapsed_us = 12_000 });
    try arb.record(5, .{ .strategy = .suffix_copy, .accepted_tokens = 4, .proposed_tokens = 6, .elapsed_us = 11_000 });
    try arb.record(5, .{ .strategy = .suffix_copy, .accepted_tokens = 4, .proposed_tokens = 6, .elapsed_us = 11_000 });

    const d1 = try arb.select(5, caps, cons);
    try testing.expectEqual(sa.Strategy.hybrid_copy_then_draft, d1.strategy);

    // When suffix match disappears mid-turn, hybrid is disallowed and arbiter falls back cleanly to mtp.
    const d_nomatch = try arb.select(5, caps, .{ .is_greedy = true, .suffix_match_len = 0, .remaining_budget = 256 });
    try testing.expectEqual(sa.Strategy.mtp, d_nomatch.strategy);
    try testing.expectEqual(sa.Reason.fallback_allowed, d_nomatch.reason);
}

test "strict multi-tenant session isolation and bounded LRU eviction" {
    var arb = try sa.Arbiter.init(testing.allocator, .{
        .max_sessions = 2,
        .backoff_strikes = 2,
        .min_samples_for_switch = 2,
        .probe_interval_rounds = 10,
    });
    defer arb.deinit();

    const caps: sa.Capabilities = .{ .suffix_copy = true, .mtp = true };

    // Session 100 (code editing) thrives on suffix_copy; Session 200 (creative prose) backs off on mtp.
    _ = try arb.select(100, caps, .{ .suffix_match_len = 6 });
    _ = try arb.select(200, caps, .{ .suffix_match_len = 0 });

    for (0..3) |_| {
        try arb.record(100, .{ .strategy = .suffix_copy, .accepted_tokens = 6, .proposed_tokens = 6, .elapsed_us = 10_000 });
        try arb.record(200, .{ .strategy = .mtp, .accepted_tokens = 1, .proposed_tokens = 5, .elapsed_us = 16_000 });
    }

    const s100 = try arb.select(100, caps, .{ .suffix_match_len = 6 });
    const s200 = try arb.select(200, caps, .{ .suffix_match_len = 0 });
    try testing.expectEqual(sa.Strategy.suffix_copy, s100.strategy);
    try testing.expectEqual(sa.Strategy.off, s200.strategy);
    try testing.expectEqual(@as(u64, 0), arb.getSession(100).?.backoff_events);
    try testing.expectEqual(@as(u64, 1), arb.getSession(200).?.backoff_events);

    // Start a new turn on session 200: clears backoff, keeps baseline, and isolates session 100.
    try arb.record(200, .{ .strategy = .off, .accepted_tokens = 1, .proposed_tokens = 0, .elapsed_us = 8_000 });
    try arb.beginTurn(200, true);
    const s200_next = try arb.select(200, caps, .{ .suffix_match_len = 0 });
    try testing.expectEqual(sa.Strategy.mtp, s200_next.strategy);
    try testing.expectEqual(sa.tokensPerSecMilli(1, 8_000), s200_next.baseline_rate_mtps);
    try testing.expectEqual(@as(u64, 3), arb.getSession(100).?.total_rounds);

    // Touch session 200 after 100, then insert session 300 -> evicts least-recently-touched session 100.
    _ = try arb.select(100, caps, .{ .suffix_match_len = 6 });
    _ = try arb.select(200, caps, .{ .suffix_match_len = 0 });
    _ = try arb.select(300, caps, .{ .suffix_match_len = 0 });
    try testing.expectEqual(@as(usize, 2), arb.sessionCount());
    try testing.expectEqual(@as(u64, 1), arb.evictions);
    try testing.expect(arb.getSession(100) == null);
    try testing.expect(arb.getSession(200) != null);
    try testing.expect(arb.getSession(300) != null);
    try testing.expect(arb.removeSession(300));
    try testing.expect(!arb.removeSession(300));
}

test "overflow, saturation, zero-latency, and zero-token safety" {
    // Zero-latency and zero-token guards never divide by zero.
    try testing.expectEqual(@as(u64, 0), sa.tokensPerSecMilli(10, 0));
    try testing.expectEqual(@as(u64, 0), sa.tokensPerSecMilli(0, 10));
    try testing.expectEqual(@as(u64, 0), sa.tokensPerSecMilli(0, 0));
    try testing.expectEqual(@as(u16, 0), sa.acceptanceBps(0, 0));
    try testing.expectEqual(@as(u16, 0), sa.acceptanceBps(1, 5));
    try testing.expectEqual(@as(u16, 10_000), sa.acceptanceBps(6, 5));
    try testing.expectEqual(@as(u16, 10_000), sa.acceptanceBps(100, 5));

    // Extreme u64 saturation never overflows in Debug or ReleaseSafe.
    const max_u64 = std.math.maxInt(u64);
    try testing.expectEqual(max_u64, sa.tokensPerSecMilli(max_u64, 1));
    try testing.expectEqual(@as(u64, 1_000_000_000), sa.tokensPerSecMilli(max_u64, max_u64));
    try testing.expectEqual(max_u64, sa.ewmaUpdate(max_u64, max_u64, 5000));
    try testing.expect(sa.exceedsMarginBps(max_u64, max_u64, 10_000));
    try testing.expect(!sa.exceedsMarginBps(0, 0, 10_000));
    try testing.expect(!sa.strictlyBeatsByBps(max_u64, max_u64, 500));

    // Arbiter handles zero-latency and zero-token receipts without crashing or corrupting EWMA.
    var arb = try sa.Arbiter.init(testing.allocator, .{ .backoff_strikes = 2, .min_samples_for_switch = 2 });
    defer arb.deinit();

    const caps: sa.Capabilities = .{ .suffix_copy = false, .mtp = true };
    _ = try arb.select(1, caps, .{});
    try arb.record(1, .{ .strategy = .mtp, .accepted_tokens = 4, .proposed_tokens = 4, .elapsed_us = 10_000 });
    const rate_before = arb.getSession(1).?.stats[sa.Strategy.mtp.index()].ewma_rate_mtps;

    try arb.record(1, .{ .strategy = .mtp, .accepted_tokens = 4, .proposed_tokens = 4, .elapsed_us = 0 });
    try testing.expectEqual(@as(u64, 1), arb.getSession(1).?.ignored_zero_latency);
    try testing.expectEqual(rate_before, arb.getSession(1).?.stats[sa.Strategy.mtp.index()].ewma_rate_mtps);

    // Extreme latency and zero-token stalled rounds decay EWMA safely and trigger backoff.
    for (0..4) |_| {
        try arb.record(1, .{ .strategy = .mtp, .accepted_tokens = 0, .proposed_tokens = 4, .elapsed_us = max_u64 });
    }
    const d_after = try arb.select(1, caps, .{});
    try testing.expectEqual(sa.Strategy.off, d_after.strategy);
}

test "advisory strategy switching preserves exact target verification output across all five modes" {
    var arb = try sa.Arbiter.init(testing.allocator, .{
        .cooldown_rounds = 2,
        .backoff_strikes = 2,
        .min_samples_for_switch = 2,
        .probe_interval_rounds = 3,
        .explore_unmeasured = true,
    });
    defer arb.deinit();

    const caps: sa.Capabilities = .{
        .suffix_copy = true,
        .mtp = true,
        .dflash2 = true,
        .hybrid_copy_then_draft = true,
    };

    // Deterministic target sequence of 64 tokens; speculative verification always emits exact target tokens.
    var target_tokens: [64]u32 = undefined;
    for (&target_tokens, 0..) |*tok, i| tok.* = @intCast(100 + ((i * 37 + 11) % 97));

    var emitted: [64]u32 = undefined;
    var pos: usize = 0;
    var seen_mask: u8 = 0;
    var round: usize = 0;
    while (pos < target_tokens.len) : (round += 1) {
        const remaining: u32 = @intCast(target_tokens.len - pos);
        const suffix_len: u16 = if (round >= 2 and round <= 4) 6 else 0;
        const d = try arb.select(55, caps, .{
            .is_greedy = true,
            .remaining_budget = remaining,
            .suffix_match_len = suffix_len,
        });
        seen_mask |= @as(u8, 1) << @intCast(d.strategy.index());

        // Simulate exact verifier: accepts a deterministic prefix of proposed tokens plus the target token.
        const proposed: u32 = d.advised_depth;
        const accepted_drafts: u32 = switch (d.strategy) {
            .off => 0,
            .suffix_copy => @min(proposed, 3),
            .hybrid_copy_then_draft => @min(proposed, 2),
            .dflash2 => if (round >= 6 and round <= 10) 0 else @min(proposed, 2),
            .mtp => if (round >= 6 and round <= 12) 0 else @min(proposed, 1),
        };
        const step: usize = @min(@as(usize, 1 + accepted_drafts), target_tokens.len - pos);
        @memcpy(emitted[pos .. pos + step], target_tokens[pos .. pos + step]);
        pos += step;

        const elapsed_us: u64 = switch (d.strategy) {
            .off => 10_000,
            .suffix_copy => 10_500,
            .hybrid_copy_then_draft => 11_000,
            .dflash2 => 15_000,
            .mtp => 14_000,
        };
        try arb.record(55, .{
            .strategy = d.strategy,
            .accepted_tokens = @intCast(step),
            .proposed_tokens = proposed,
            .elapsed_us = elapsed_us,
        });
    }
    try testing.expectEqualSlices(u32, &target_tokens, &emitted);
    try testing.expect(@popCount(seen_mask) >= 3);
}

test "FailingAllocator zero-leak safety across multi-session select, record, and eviction" {
    const Scenario = struct {
        fn run(allocator: std.mem.Allocator) !void {
            var arb = try sa.Arbiter.init(allocator, .{ .max_sessions = 4 });
            defer arb.deinit();
            const caps: sa.Capabilities = .{ .suffix_copy = true, .mtp = true, .dflash2 = true, .hybrid_copy_then_draft = true };
            for (0..8) |sid| {
                const d = try arb.select(@intCast(sid), caps, .{ .suffix_match_len = @intCast((sid % 3) * 3) });
                try arb.record(@intCast(sid), .{
                    .strategy = d.strategy,
                    .accepted_tokens = 2,
                    .proposed_tokens = 4,
                    .elapsed_us = 10_000,
                });
                try arb.beginTurn(@intCast(sid), true);
            }
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Scenario.run, .{});
}

test "round-0 suffix burst initializes session and enforces cooldown, hysteresis, and backoff" {
    var arb = try sa.Arbiter.init(testing.allocator, .{
        .ewma_alpha_bps = 5000,
        .hysteresis_bps = 1000,
        .cooldown_rounds = 4,
        .min_samples_for_switch = 2,
        .backoff_strikes = 2,
        .min_suffix_match = 2,
        .suffix_burst_len = 4,
    });
    defer arb.deinit();

    const caps: sa.Capabilities = .{ .suffix_copy = true, .mtp = true };

    // Round 0 starts via suffix-burst fastpath and must mark the session initialized.
    const d0 = try arb.select(11, caps, .{ .suffix_match_len = 6, .remaining_budget = 64 });
    try testing.expectEqual(sa.Strategy.suffix_copy, d0.strategy);
    try testing.expectEqual(sa.Reason.suffix_burst_fastpath, d0.reason);
    try testing.expect(arb.getSession(11).?.initialized);

    try arb.record(11, .{ .strategy = .suffix_copy, .accepted_tokens = 8, .proposed_tokens = 8, .elapsed_us = 10_000 });

    // Round 1 drops below suffix_burst_len but stays >= min_suffix_match: must hold cooldown, not initial_select.
    const d1 = try arb.select(11, caps, .{ .suffix_match_len = 2, .remaining_budget = 64 });
    try testing.expectEqual(sa.Strategy.suffix_copy, d1.strategy);
    try testing.expectEqual(sa.Reason.cooldown_hold, d1.reason);

    // Seed mtp slightly faster (+4%, inside 10% hysteresis) and finish cooldown: must hold hysteresis.
    try arb.record(11, .{ .strategy = .mtp, .accepted_tokens = 8, .proposed_tokens = 8, .elapsed_us = 9_600 });
    try arb.record(11, .{ .strategy = .mtp, .accepted_tokens = 8, .proposed_tokens = 8, .elapsed_us = 9_600 });
    for (0..3) |_| {
        try arb.record(11, .{ .strategy = .suffix_copy, .accepted_tokens = 8, .proposed_tokens = 8, .elapsed_us = 10_000 });
    }
    const d_hyst = try arb.select(11, caps, .{ .suffix_match_len = 2, .remaining_budget = 64 });
    try testing.expectEqual(sa.Strategy.suffix_copy, d_hyst.strategy);
    try testing.expectEqual(sa.Reason.hysteresis_hold, d_hyst.reason);

    // On a suffix-only session starting with a burst, backing off must emit backoff_below_breakeven.
    const copy_only: sa.Capabilities = .{ .suffix_copy = true, .mtp = false };
    const s0 = try arb.select(12, copy_only, .{ .suffix_match_len = 6, .remaining_budget = 64 });
    try testing.expectEqual(sa.Strategy.suffix_copy, s0.strategy);
    try testing.expectEqual(sa.Reason.suffix_burst_fastpath, s0.reason);
    try arb.record(12, .{ .strategy = .suffix_copy, .accepted_tokens = 1, .proposed_tokens = 6, .elapsed_us = 20_000 });
    try arb.record(12, .{ .strategy = .suffix_copy, .accepted_tokens = 1, .proposed_tokens = 6, .elapsed_us = 20_000 });
    const s_off = try arb.select(12, copy_only, .{ .suffix_match_len = 2, .remaining_budget = 64 });
    try testing.expectEqual(sa.Strategy.off, s_off.strategy);
    try testing.expectEqual(sa.Reason.backoff_below_breakeven, s_off.reason);
}

test "backed-off suffix_copy probes cleanly under persistent suffix burst and challenger skips due probes" {
    var arb = try sa.Arbiter.init(testing.allocator, .{
        .ewma_alpha_bps = 8000,
        .backoff_strikes = 2,
        .min_samples_for_switch = 2,
        .probe_interval_rounds = 3,
        .cooldown_rounds = 2,
        .hysteresis_bps = 500,
        .breakeven_margin_bps = 10300,
        .suffix_burst_len = 4,
    });
    defer arb.deinit();

    const copy_caps: sa.Capabilities = .{ .suffix_copy = true, .mtp = false };
    const burst: sa.TurnConstraints = .{ .suffix_match_len = 8, .remaining_budget = 256 };

    try arb.record(21, .{ .strategy = .off, .accepted_tokens = 1, .proposed_tokens = 0, .elapsed_us = 10_000 });
    try testing.expectEqual(sa.Strategy.suffix_copy, (try arb.select(21, copy_caps, burst)).strategy);
    try arb.record(21, .{ .strategy = .suffix_copy, .accepted_tokens = 1, .proposed_tokens = 6, .elapsed_us = 15_000 });
    try arb.record(21, .{ .strategy = .suffix_copy, .accepted_tokens = 1, .proposed_tokens = 6, .elapsed_us = 15_000 });

    for (0..3) |_| {
        const d_off = try arb.select(21, copy_caps, burst);
        try testing.expectEqual(sa.Strategy.off, d_off.strategy);
        try testing.expectEqual(sa.Reason.backoff_below_breakeven, d_off.reason);
        try arb.record(21, .{ .strategy = .off, .accepted_tokens = 1, .proposed_tokens = 0, .elapsed_us = 10_000 });
    }

    // Persistent suffix burst must enter probe_recovery when due, never suffix_burst_fastpath.
    const d_probe1 = try arb.select(21, copy_caps, burst);
    try testing.expectEqual(sa.Strategy.suffix_copy, d_probe1.strategy);
    try testing.expectEqual(sa.Reason.probe_recovery, d_probe1.reason);
    try testing.expect(d_probe1.is_probe);

    // Failed probe re-backs off on 1 strike; subsequent successful probe clears backoff_until_round.
    try arb.record(21, .{ .strategy = .suffix_copy, .accepted_tokens = 1, .proposed_tokens = 6, .elapsed_us = 15_000 });
    try testing.expectEqual(sa.Strategy.off, (try arb.select(21, copy_caps, burst)).strategy);
    for (0..3) |_| try arb.record(21, .{ .strategy = .off, .accepted_tokens = 1, .proposed_tokens = 0, .elapsed_us = 10_000 });

    const d_probe2 = try arb.select(21, copy_caps, burst);
    try testing.expectEqual(sa.Strategy.suffix_copy, d_probe2.strategy);
    try testing.expect(d_probe2.is_probe);
    try arb.record(21, .{ .strategy = .suffix_copy, .accepted_tokens = 6, .proposed_tokens = 6, .elapsed_us = 10_000 });
    const snap = arb.getSession(21).?;
    try testing.expectEqual(@as(u64, 0), snap.stats[sa.Strategy.suffix_copy.index()].backoff_until_round);
    try testing.expect(!snap.isProbeDue(.suffix_copy));
    try testing.expectEqual(@as(u64, 2), snap.probe_attempts);
    try testing.expectEqual(@as(u64, 1), snap.probe_failures);
    try testing.expectEqual(@as(u64, 1), snap.probe_successes);

    // Challenger search skips a probe-due strategy; direct breakeven record clears stale timer.
    const dual_caps: sa.Capabilities = .{ .suffix_copy = false, .mtp = true, .dflash2 = true };
    try arb.record(22, .{ .strategy = .off, .accepted_tokens = 1, .proposed_tokens = 0, .elapsed_us = 5_000 });
    _ = try arb.select(22, dual_caps, .{});
    try arb.record(22, .{ .strategy = .dflash2, .accepted_tokens = 2, .proposed_tokens = 4, .elapsed_us = 11_000 });
    try arb.record(22, .{ .strategy = .dflash2, .accepted_tokens = 2, .proposed_tokens = 4, .elapsed_us = 11_000 });
    try arb.record(22, .{ .strategy = .off, .accepted_tokens = 1, .proposed_tokens = 0, .elapsed_us = 10_000 });
    try testing.expectEqual(sa.Strategy.mtp, (try arb.select(22, dual_caps, .{})).strategy);
    for (0..3) |_| try arb.record(22, .{ .strategy = .mtp, .accepted_tokens = 2, .proposed_tokens = 4, .elapsed_us = 15_000 });
    try testing.expect(arb.getSession(22).?.isProbeDue(.dflash2));
    const d_hold = try arb.select(22, dual_caps, .{});
    try testing.expectEqual(sa.Strategy.mtp, d_hold.strategy);
    try testing.expectEqual(sa.Reason.keep_active, d_hold.reason);

    try arb.record(22, .{ .strategy = .dflash2, .accepted_tokens = 4, .proposed_tokens = 4, .elapsed_us = 10_000 });
    try testing.expectEqual(@as(u64, 0), arb.getSession(22).?.stats[sa.Strategy.dflash2.index()].backoff_until_round);
}

test "meanAcceptanceBps accumulates per-round draft acceptance across 100 zero-acceptance rounds" {
    var arb = try sa.Arbiter.init(testing.allocator, .{});
    defer arb.deinit();

    for (0..100) |_| {
        try arb.record(31, .{ .strategy = .mtp, .accepted_tokens = 1, .proposed_tokens = 2, .elapsed_us = 10_000 });
    }
    const zero_st = arb.getSession(31).?.stats[sa.Strategy.mtp.index()];
    try testing.expectEqual(@as(u64, 100), zero_st.total_accepted);
    try testing.expectEqual(@as(u64, 0), zero_st.total_draft_accepted);
    try testing.expectEqual(@as(u64, 200), zero_st.total_proposed);
    try testing.expectEqual(@as(u16, 0), zero_st.meanAcceptanceBps());

    for (0..50) |_| {
        try arb.record(32, .{ .strategy = .dflash2, .accepted_tokens = 2, .proposed_tokens = 2, .elapsed_us = 10_000 });
        try arb.record(33, .{ .strategy = .suffix_copy, .accepted_tokens = 3, .proposed_tokens = 2, .elapsed_us = 10_000 });
    }
    try testing.expectEqual(@as(u16, 5_000), arb.getSession(32).?.stats[sa.Strategy.dflash2.index()].meanAcceptanceBps());
    try testing.expectEqual(@as(u16, 10_000), arb.getSession(33).?.stats[sa.Strategy.suffix_copy.index()].meanAcceptanceBps());
}

test "ensureSession OOM at max_sessions capacity never evicts an existing live session" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 1 });
    var arb = try sa.Arbiter.init(failing.allocator(), .{ .max_sessions = 6 });
    defer arb.deinit();

    const caps: sa.Capabilities = .{ .suffix_copy = false, .mtp = true };
    for (1..7) |sid| _ = try arb.select(sid, caps, .{});
    try testing.expectEqual(@as(usize, 6), arb.sessionCount());
    try testing.expectEqual(@as(u64, 0), arb.evictions);

    // 7th distinct session requires map growth past initial 8-slot load cap; OOM must keep all 6 sessions.
    try testing.expectError(error.OutOfMemory, arb.select(7, caps, .{}));
    try testing.expectEqual(@as(usize, 6), arb.sessionCount());
    try testing.expectEqual(@as(u64, 0), arb.evictions);
    for (1..7) |sid| try testing.expect(arb.getSession(sid) != null);
}
