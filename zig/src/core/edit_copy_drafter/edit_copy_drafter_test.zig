//! Unit, rollback, ring-wrap, scale, overflow-preflight, and OOM tests for edit_copy_drafter.
const std = @import("std");
const t = std.testing;
const ecd = @import("root.zig");

const SuffixIndex = ecd.SuffixIndex;
const Arbiter = ecd.Arbiter;
const Token = ecd.Token;

fn smallConfig() ecd.Config {
    return .{
        .ring_capacity = 64,
        .bucket_count = 32,
        .memory_budget = 64 * 1024,
        .max_candidates_per_order = 16,
        .max_verify_len = 32,
    };
}

test "config validation and memory budget enforcement" {
    var cfg = smallConfig();
    cfg.ring_capacity = 7;
    try t.expectError(error.InvalidConfig, SuffixIndex.init(t.allocator, cfg));
    cfg = smallConfig();
    cfg.bucket_count = 0;
    try t.expectError(error.InvalidConfig, SuffixIndex.init(t.allocator, cfg));
    cfg = smallConfig();
    cfg.bucket_count = ecd.suffix_index.no_bucket;
    try t.expectError(error.InvalidConfig, SuffixIndex.init(t.allocator, cfg));
    cfg = smallConfig();
    cfg.memory_budget = 0;
    try t.expectError(error.InvalidConfig, SuffixIndex.init(t.allocator, cfg));
    cfg = smallConfig();
    cfg.max_candidates_per_order = 0;
    try t.expectError(error.InvalidConfig, SuffixIndex.init(t.allocator, cfg));
    cfg = smallConfig();
    cfg.max_verify_len = 7;
    try t.expectError(error.InvalidConfig, SuffixIndex.init(t.allocator, cfg));
    cfg = smallConfig();
    cfg.ring_capacity = std.math.maxInt(usize) / 2;
    try t.expectError(error.InvalidConfig, cfg.memoryRequired());
    cfg = smallConfig();
    cfg.memory_budget = (try cfg.memoryRequired()) - 1;
    try t.expectError(error.BudgetExceeded, SuffixIndex.init(t.allocator, cfg));
    var acfg: ecd.ArbiterConfig = .{};
    acfg.max_draft_k = 0;
    try t.expectError(error.InvalidConfig, Arbiter.init(acfg));
    acfg = .{};
    acfg.max_draft_k = ecd.arbiter.max_supported_k + 1;
    try t.expectError(error.InvalidConfig, Arbiter.init(acfg));
    acfg = .{};
    acfg.ewma_alpha_bps = 0;
    try t.expectError(error.InvalidConfig, Arbiter.init(acfg));
    acfg = .{};
    acfg.copy_min_confidence_bps = acfg.copy_only_min_confidence_bps + 1;
    try t.expectError(error.InvalidConfig, Arbiter.init(acfg));
    acfg = .{};
    acfg.copy_rejection_cooldown_threshold = 0;
    try t.expectError(error.InvalidConfig, Arbiter.init(acfg));
}

test "rolling hash matches direct hash across fill wrap and rollback" {
    var cfg = smallConfig();
    cfg.ring_capacity = 16;
    cfg.bucket_count = 16;
    var index = try SuffixIndex.init(t.allocator, cfg);
    defer index.deinit();
    var history: [80]Token = undefined;
    for (&history, 0..) |*slot, i| {
        const tok: Token = @intCast((i * 131 + 17) % 97);
        slot.* = tok;
        try index.appendToken(tok);
        try t.expect(index.checkInvariants());
        const avail = index.retainedLen();
        for (ecd.suffix_index.min_ngram..ecd.suffix_index.max_ngram + 1) |n| {
            const span = @min(avail, n);
            const expected = ecd.suffix_index.directHash(history[i + 1 - span .. i + 1]);
            try t.expectEqual(expected, index.rollingHashForOrder(n));
        }
    }
    var target: u64 = 79;
    while (target >= index.retainedStart()) : (target -= 1) {
        try index.rollbackTo(target);
        try t.expect(index.checkInvariants());
        const avail = index.retainedLen();
        for (ecd.suffix_index.min_ngram..ecd.suffix_index.max_ngram + 1) |n| {
            const span = @min(avail, n);
            const end: usize = @intCast(target);
            const expected = ecd.suffix_index.directHash(history[end - span .. end]);
            try t.expectEqual(expected, index.rollingHashForOrder(n));
        }
        if (target == index.retainedStart()) break;
    }
}

test "multi-order suffix lookup longest-match and recency tie breaking" {
    var index = try SuffixIndex.init(t.allocator, smallConfig());
    defer index.deinit();
    const seq = [_]Token{
        1,  2,  3,   4,   5,   6,  7,  8,   9,   10,  100, 101, 102,
        50, 5,  6,   7,   8,   9,  10, 200, 201, 202, 60,  7,   8,
        9,  10, 300, 301, 302, 70, 5,  6,   7,   8,   9,   10,
    };
    try index.appendSlice(&seq);
    var out: [8]Token = @splat(0xdeadbeef);
    const p1 = try index.propose(3, &out);
    try t.expectEqual(@as(usize, 6), p1.matched_suffix_len);
    try t.expectEqualSlices(Token, &.{ 200, 201, 202 }, p1.tokens);
    try t.expect(std.mem.allEqual(Token, out[3..], 0xdeadbeef));
    index.reset();
    const longer_older = [_]Token{
        10, 11, 12, 13, 14, 15,  16,  17, 18, 19, 777, 778,
        90, 16, 17, 18, 19, 888, 889, 91, 10, 11, 12,  13,
        14, 15, 16, 17, 18, 19,
    };
    try index.appendSlice(&longer_older);
    @memset(&out, 0xcccccccc);
    const p2 = try index.propose(2, &out);
    try t.expectEqual(@as(usize, 10), p2.matched_suffix_len);
    try t.expectEqualSlices(Token, &.{ 777, 778 }, p2.tokens);
    try t.expect(std.mem.allEqual(Token, out[2..], 0xcccccccc));
    try t.expectError(error.OutputTooSmall, index.propose(9, &out));
    try t.expect(std.mem.allEqual(Token, out[2..], 0xcccccccc));
    const orders = [_]usize{ 3, 4, 5, 6, 7, 8 };
    for (orders) |ord| {
        index.reset();
        var buf: [32]Token = undefined;
        var pos: usize = 0;
        buf[pos] = 900;
        pos += 1;
        for (0..ord) |k| {
            buf[pos] = @intCast(500 + k);
            pos += 1;
        }
        buf[pos] = 1234;
        pos += 1;
        buf[pos] = 1235;
        pos += 1;
        buf[pos] = 901;
        pos += 1;
        for (0..ord) |k| {
            buf[pos] = @intCast(500 + k);
            pos += 1;
        }
        try index.appendSlice(buf[0..pos]);
        const prop = try index.propose(2, &out);
        try t.expectEqual(ord, prop.matched_suffix_len);
        try t.expectEqual(@as(u8, @intCast(ord)), prop.matched_order);
        try t.expectEqualSlices(Token, &.{ 1234, 1235 }, prop.tokens);
    }
}

test "hash collision immunity under single-bucket stress and external tail lookup" {
    var cfg = smallConfig();
    cfg.bucket_count = 1;
    cfg.max_candidates_per_order = 64;
    var index = try SuffixIndex.init(t.allocator, cfg);
    defer index.deinit();
    var prompt: [48]Token = undefined;
    for (&prompt, 0..) |*v, i| v.* = @intCast(1000 + i);
    try index.appendSlice(&prompt);
    var out: [6]Token = @splat(0x55555555);
    const miss = try index.propose(4, &out);
    try t.expectEqual(@as(usize, 0), miss.tokens.len);
    try t.expectEqual(@as(u16, 0), miss.confidence_bps);
    try t.expect(std.mem.allEqual(Token, &out, 0x55555555));
    const ext = try index.proposeForTail(&.{ 1010, 1011, 1012, 1013 }, 4, &out);
    try t.expectEqual(@as(usize, 4), ext.matched_suffix_len);
    try t.expectEqualSlices(Token, &.{ 1014, 1015, 1016, 1017 }, ext.tokens);
    try t.expect(std.mem.allEqual(Token, out[4..], 0x55555555));
    const short_miss = try index.proposeForTail(&.{ 1010, 1011 }, 4, &out);
    try t.expectEqual(@as(usize, 0), short_miss.tokens.len);
}

test "rollback and speculative rejection restore exact reference state" {
    var live = try SuffixIndex.init(t.allocator, smallConfig());
    defer live.deinit();
    var ref = try SuffixIndex.init(t.allocator, smallConfig());
    defer ref.deinit();
    var prng = std.Random.DefaultPrng.init(0x5eed1234abcd);
    const rng = prng.random();
    const seed_prompt = [_]Token{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    try live.appendSlice(&seed_prompt);
    try ref.appendSlice(&seed_prompt);
    var live_out: [8]Token = undefined;
    var ref_out: [8]Token = undefined;
    for (0..40) |_| {
        const committed = live.len();
        const spec_len = rng.intRangeAtMost(usize, 1, 8);
        var spec: [8]Token = undefined;
        for (0..spec_len) |i| spec[i] = rng.intRangeAtMost(Token, 1, 20);
        try live.appendSlice(spec[0..spec_len]);
        const accept_len = rng.intRangeAtMost(usize, 0, spec_len);
        try live.rollbackTo(committed + accept_len);
        const bonus: Token = rng.intRangeAtMost(Token, 1, 20);
        try live.appendToken(bonus);
        try ref.appendSlice(spec[0..accept_len]);
        try ref.appendToken(bonus);
        try t.expect(live.checkInvariants());
        try t.expect(ref.checkInvariants());
        try t.expectEqual(ref.len(), live.len());
        const lp = try live.propose(6, &live_out);
        const rp = try ref.propose(6, &ref_out);
        try t.expectEqual(rp.matched_suffix_len, lp.matched_suffix_len);
        try t.expectEqual(rp.match_end_pos, lp.match_end_pos);
        try t.expectEqualSlices(Token, rp.tokens, lp.tokens);
    }
    const snap_len = live.len();
    const snap_rb = live.counters.rollbacks;
    try t.expectError(error.InvalidRollbackLength, live.rollbackTo(snap_len + 1));
    if (live.retainedStart() > 0) {
        try t.expectError(error.RollbackBeyondRetainedWindow, live.rollbackTo(live.retainedStart() - 1));
    }
    try t.expectEqual(snap_len, live.len());
    try t.expectEqual(snap_rb, live.counters.rollbacks);
}

test "ring-wrap boundary matches across physical seam and rolls back cleanly" {
    for ([_]usize{ 8, 16 }) |cap| {
        var cfg = smallConfig();
        cfg.ring_capacity = cap;
        cfg.bucket_count = 16;
        var index = try SuffixIndex.init(t.allocator, cfg);
        defer index.deinit();
        for (0..cap * 4) |i| try index.appendToken(@intCast(100 + i));
        try t.expectEqual(@as(u64, cap * 3), index.retainedStart());
        try t.expectEqual(@as(?Token, null), index.tokenAt(index.retainedStart() - 1));
        try t.expectEqual(@as(?Token, @intCast(100 + cap * 3)), index.tokenAt(index.retainedStart()));
        try t.expect(index.checkInvariants());
        const before = index.len();
        try index.appendSlice(&.{ 701, 702, 703, 704 });
        try index.rollbackTo(before);
        try t.expect(index.checkInvariants());
        try t.expectError(error.RollbackBeyondRetainedWindow, index.rollbackTo(index.retainedStart() - 1));
        try index.rollbackTo(index.retainedStart());
        try t.expectEqual(@as(usize, 0), index.retainedLen());
        try t.expect(index.checkInvariants());
    }
    var cfg = smallConfig();
    cfg.ring_capacity = 16;
    cfg.bucket_count = 16;
    var index = try SuffixIndex.init(t.allocator, cfg);
    defer index.deinit();
    for (0..13) |i| try index.appendToken(@intCast(500 + i));
    const seam_span = [_]Token{ 41, 42, 43, 44, 45, 46, 901, 902, 903 };
    try index.appendSlice(&seam_span);
    try index.appendSlice(&.{ 41, 42, 43, 44, 45, 46 });
    var out: [4]Token = undefined;
    const prop = try index.propose(3, &out);
    try t.expectEqual(@as(usize, 6), prop.matched_suffix_len);
    try t.expectEqualSlices(Token, &.{ 901, 902, 903 }, prop.tokens);
    try t.expect(index.checkInvariants());
}

test "262K+ prompt scale stays bounded in memory and finds O(1) matches" {
    const cfg: ecd.Config = .{
        .ring_capacity = 262_144,
        .bucket_count = 65_536,
        .memory_budget = 24 * 1024 * 1024,
        .max_candidates_per_order = 16,
        .max_verify_len = 32,
    };
    try t.expect((try cfg.memoryRequired()) <= cfg.memory_budget);
    var index = try SuffixIndex.init(t.allocator, cfg);
    defer index.deinit();
    const anchor_early = [_]Token{ 910_001, 910_002, 910_003, 910_004, 910_005, 910_006, 910_007, 910_008, 910_009, 910_010 };
    const early_cont = [_]Token{ 920_001, 920_002, 920_003, 920_004 };
    const anchor_late = [_]Token{ 930_001, 930_002, 930_003, 930_004, 930_005, 930_006, 930_007, 930_008, 930_009, 930_010 };
    const late_cont = [_]Token{ 940_001, 940_002, 940_003, 940_004 };
    var chunk: [256]Token = undefined;
    var written: usize = 0;
    while (written < 262_200) {
        if (written == 512) {
            try index.appendSlice(&anchor_early);
            try index.appendSlice(&early_cont);
            written += anchor_early.len + early_cont.len;
            continue;
        }
        if (written == 200_000) {
            try index.appendSlice(&anchor_late);
            try index.appendSlice(&late_cont);
            written += anchor_late.len + late_cont.len;
            continue;
        }
        const next_stop: usize = if (written < 512) 512 else if (written < 200_000) 200_000 else 262_200;
        const step = @min(chunk.len, next_stop - written);
        for (0..step) |i| chunk[i] = @intCast(((written + i) * 73 + 11) % 60_000);
        try index.appendSlice(chunk[0..step]);
        written += step;
    }
    try t.expectEqual(@as(u64, 262_200), index.len());
    try t.expectEqual(@as(u64, 56), index.retainedStart());
    var out: [8]Token = undefined;
    const base_len = index.len();
    try index.appendSlice(&anchor_early);
    const p_early = try index.propose(4, &out);
    try t.expectEqual(@as(usize, 10), p_early.matched_suffix_len);
    try t.expectEqualSlices(Token, &early_cont, p_early.tokens);
    try t.expect(p_early.candidates_scanned <= cfg.max_candidates_per_order);
    try index.rollbackTo(base_len);
    try index.appendSlice(&anchor_late);
    const p_late = try index.propose(4, &out);
    try t.expectEqual(@as(usize, 10), p_late.matched_suffix_len);
    try t.expectEqualSlices(Token, &late_cont, p_late.tokens);
    try t.expect(p_late.candidates_scanned <= cfg.max_candidates_per_order);
}

test "arbiter strategies EWMA isolation cooldown and high-confidence bypass" {
    var arb = try Arbiter.init(.{ .max_draft_k = 8 });
    const full_toks = [_]Token{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const copy_only_plan = try arb.planRound(.{
        .tokens = &full_toks,
        .matched_suffix_len = 8,
        .matched_order = 8,
        .confidence_bps = 9_400,
    });
    try t.expectEqual(ecd.Strategy.copy_only, copy_only_plan.strategy);
    try t.expectEqual(@as(u16, 8), copy_only_plan.copy_tokens);
    try t.expectEqual(@as(u16, 0), copy_only_plan.neural_tokens);
    const hybrid_short = try arb.planRound(.{
        .tokens = full_toks[0..3],
        .matched_suffix_len = 6,
        .matched_order = 6,
        .confidence_bps = 8_200,
    });
    try t.expectEqual(ecd.Strategy.copy_prefix_then_neural, hybrid_short.strategy);
    try t.expectEqual(@as(u16, 3), hybrid_short.copy_tokens);
    try t.expectEqual(@as(u16, 5), hybrid_short.neural_tokens);
    const neural_before = arb.neural_ewma_bps;
    try arb.recordOutcome(.{
        .plan = hybrid_short,
        .copy_proposed = 3,
        .neural_proposed = 5,
        .accepted_total = 1,
    });
    try t.expectEqual(neural_before, arb.neural_ewma_bps);
    const hybrid_mod = try arb.planRound(.{
        .tokens = &full_toks,
        .matched_suffix_len = 3,
        .matched_order = 3,
        .confidence_bps = 4_500,
    });
    try t.expectEqual(ecd.Strategy.copy_prefix_then_neural, hybrid_mod.strategy);
    try t.expect(hybrid_mod.copy_tokens > 0 and hybrid_mod.neural_tokens > 0);
    try t.expectEqual(@as(u16, 8), hybrid_mod.total_budget);
    const miss_plan = try arb.planRound(.{});
    try t.expectEqual(ecd.Strategy.neural_only, miss_plan.strategy);
    try t.expectEqual(@as(u16, 0), miss_plan.copy_tokens);
    try t.expectEqual(@as(u16, 8), miss_plan.neural_tokens);
    for (0..3) |_| {
        try arb.recordOutcome(.{
            .plan = copy_only_plan,
            .copy_proposed = 4,
            .neural_proposed = 0,
            .accepted_total = 0,
        });
    }
    try t.expect(arb.copy_cooldown > 0);
    try t.expectEqual(@as(u64, 1), arb.counters.cooldown_entries);
    const suppressed = try arb.planRound(.{
        .tokens = &full_toks,
        .matched_suffix_len = 5,
        .matched_order = 5,
        .confidence_bps = 7_200,
    });
    try t.expectEqual(ecd.Strategy.neural_only, suppressed.strategy);
    const bypassed = try arb.planRound(.{
        .tokens = &full_toks,
        .matched_suffix_len = 8,
        .matched_order = 8,
        .confidence_bps = 9_400,
    });
    try t.expect(bypassed.cooldown_bypassed);
    try t.expect(bypassed.copy_tokens > 0);
    try t.expectEqual(@as(u64, 1), arb.counters.cooldown_bypasses);
    var no_neural = try Arbiter.init(.{ .max_draft_k = 6, .neural_available = false });
    const nn_hit = try no_neural.planRound(.{
        .tokens = full_toks[0..4],
        .matched_suffix_len = 4,
        .matched_order = 4,
        .confidence_bps = 6_000,
    });
    try t.expectEqual(ecd.Strategy.copy_only, nn_hit.strategy);
    try t.expectEqual(@as(u16, 4), nn_hit.copy_tokens);
    const nn_miss = try no_neural.planRound(.{});
    try t.expectEqual(ecd.Strategy.neural_only, nn_miss.strategy);
    try t.expectEqual(@as(u16, 0), nn_miss.total_budget);
}

test "verifyRound enforces exact target prefix bonus token and output guards" {
    var out: [6]Token = @splat(0xaaaa_aaaa);
    const r1 = try Arbiter.verifyRound(&.{ 10, 20, 30, 40 }, 2, &.{ 10, 20, 30, 99, 55 }, &out);
    try t.expectEqual(@as(u16, 3), r1.accepted_total);
    try t.expectEqual(@as(u16, 2), r1.copy_accepted);
    try t.expectEqual(@as(u16, 1), r1.neural_accepted);
    try t.expectEqual(@as(u16, 1), r1.rejected_total);
    try t.expectEqual(@as(u16, 4), r1.emitted_total);
    try t.expectEqual(@as(Token, 99), r1.bonus_token);
    try t.expectEqual(@as(?u16, 3), r1.first_mismatch_idx);
    try t.expectEqualSlices(Token, &.{ 10, 20, 30, 99 }, out[0..4]);
    try t.expect(std.mem.allEqual(Token, out[4..], 0xaaaa_aaaa));
    @memset(&out, 0xbbbb_bbbb);
    const r2 = try Arbiter.verifyRound(&.{ 1, 2 }, 2, &.{ 1, 2, 3 }, &out);
    try t.expectEqual(@as(?u16, null), r2.first_mismatch_idx);
    try t.expectEqualSlices(Token, &.{ 1, 2, 3 }, out[0..3]);
    try t.expect(std.mem.allEqual(Token, out[3..], 0xbbbb_bbbb));
    try t.expectError(error.OutputTooSmall, Arbiter.verifyRound(&.{ 1, 2 }, 2, &.{ 1, 2, 3 }, out[0..2]));
    try t.expectError(error.InvalidVerification, Arbiter.verifyRound(&.{ 1, 2 }, 3, &.{ 1, 2, 3 }, &out));
    try t.expectError(error.InvalidVerification, Arbiter.verifyRound(&.{ 1, 2 }, 2, &.{ 1, 2 }, &out));
}

test "u64 overflow preflight is atomic for SuffixIndex and Arbiter" {
    const max = std.math.maxInt(u64);
    inline for (.{ "appended_tokens", "evicted_tokens" }) |field| {
        var cfg = smallConfig();
        cfg.ring_capacity = 8;
        var index = try SuffixIndex.init(t.allocator, cfg);
        defer index.deinit();
        try index.appendSlice(&.{ 1, 2, 3, 4, 5, 6, 7, 8 });
        @field(index.counters, field) = max;
        const before_c = index.counters;
        const before_len = index.len();
        try t.expectError(error.Overflow, index.appendSlice(&.{ 9, 10 }));
        try t.expectEqualDeep(before_c, index.counters);
        try t.expectEqual(before_len, index.len());
    }
    inline for (.{ "rollbacks", "rolled_back_tokens" }) |field| {
        var index = try SuffixIndex.init(t.allocator, smallConfig());
        defer index.deinit();
        try index.appendSlice(&.{ 1, 2, 3, 4, 5 });
        @field(index.counters, field) = max;
        const before_c = index.counters;
        try t.expectError(error.Overflow, index.rollbackTo(2));
        try t.expectEqualDeep(before_c, index.counters);
        try t.expectEqual(@as(u64, 5), index.len());
    }
    inline for (.{ "lookups", "lookup_hits", "candidates_scanned" }) |field| {
        var index = try SuffixIndex.init(t.allocator, smallConfig());
        defer index.deinit();
        try index.appendSlice(&.{ 1, 2, 3, 4, 5, 1, 2, 3 });
        @field(index.counters, field) = max;
        const before_c = index.counters;
        var out: [4]Token = @splat(0x7777_7777);
        try t.expectError(error.Overflow, index.propose(2, &out));
        try t.expectEqualDeep(before_c, index.counters);
        try t.expect(std.mem.allEqual(Token, &out, 0x7777_7777));
    }
    {
        var index = try SuffixIndex.init(t.allocator, smallConfig());
        defer index.deinit();
        index.total_len = max - 1;
        index.retained_start = max - 1;
        try t.expectError(error.Overflow, index.appendToken(42));
        try t.expectEqual(max - 1, index.total_len);
    }
    inline for (.{
        "rounds_planned",
        "rounds_copy_only",
        "rounds_hybrid",
        "rounds_neural_only",
        "cooldown_bypasses",
    }) |field| {
        var arb = try Arbiter.init(.{ .max_draft_k = 4 });
        const toks = [_]Token{ 1, 2, 3, 4 };
        const prop: ecd.MatchProposal = if (comptime std.mem.eql(u8, field, "rounds_neural_only"))
            .{}
        else if (comptime std.mem.eql(u8, field, "rounds_hybrid"))
            .{ .tokens = toks[0..2], .matched_suffix_len = 5, .matched_order = 5, .confidence_bps = 7_200 }
        else
            .{ .tokens = &toks, .matched_suffix_len = 8, .matched_order = 8, .confidence_bps = 9_400 };
        if (comptime std.mem.eql(u8, field, "cooldown_bypasses")) arb.copy_cooldown = 2;
        @field(arb.counters, field) = max;
        const before = arb;
        try t.expectError(error.Overflow, arb.planRound(prop));
        try t.expectEqualDeep(before, arb);
    }
    inline for (.{
        "rounds_recorded",
        "copy_tokens_proposed",
        "copy_tokens_accepted",
        "neural_tokens_proposed",
        "neural_tokens_accepted",
        "bonus_tokens_emitted",
        "total_tokens_committed",
        "rollback_events",
        "rolled_back_tokens",
        "cooldown_entries",
    }) |field| {
        var arb = try Arbiter.init(.{ .max_draft_k = 6, .copy_rejection_cooldown_threshold = 1 });
        @field(arb.counters, field) = max;
        const plan = arb.peekRound(.{});
        const outcome: ecd.RoundOutcome = if (comptime std.mem.eql(u8, field, "cooldown_entries"))
            .{ .plan = plan, .copy_proposed = 2, .neural_proposed = 0, .accepted_total = 0 }
        else
            .{ .plan = plan, .copy_proposed = 2, .neural_proposed = 3, .accepted_total = 3 };
        const before = arb;
        try t.expectError(error.Overflow, arb.recordOutcome(outcome));
        try t.expectEqualDeep(before, arb);
    }
}

fn initIndexOom(allocator: std.mem.Allocator) !void {
    var index = try SuffixIndex.init(allocator, smallConfig());
    defer index.deinit();
    try index.appendSlice(&.{ 10, 20, 30, 40, 50, 10, 20, 30 });
    var out: [4]Token = undefined;
    const p = try index.propose(2, &out);
    try t.expectEqualSlices(Token, &.{ 40, 50 }, p.tokens);
}

test "OOM allocation failures during SuffixIndex init leak zero bytes" {
    try t.checkAllAllocationFailures(t.allocator, initIndexOom, .{});
}
