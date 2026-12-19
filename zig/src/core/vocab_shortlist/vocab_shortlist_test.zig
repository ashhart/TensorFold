const std = @import("std");
const root = @import("root.zig");
const shortlist = root.shortlist;
const adaptive = root.adaptive_cache;
const mtp = root.mtp_batch_plan;

fn makeMultilingualVocab() [32]shortlist.TokenEntry {
    return .{
        .{ .id = 0, .piece = "<|bos|>", .is_special = true, .frequency = 1 },
        .{ .id = 1, .piece = "<|eos|>", .is_special = true, .frequency = 1 },
        .{ .id = 2, .piece = "<|pad|>", .is_special = true, .frequency = 0 },
        .{ .id = 3, .piece = "a", .frequency = 500 },
        .{ .id = 4, .piece = "{", .frequency = 300 },
        .{ .id = 5, .piece = "\xff", .frequency = 10 },
        .{ .id = 6, .piece = " the", .frequency = 9000 },
        .{ .id = 7, .piece = " function", .frequency = 8500 },
        .{ .id = 8, .piece = " return", .frequency = 8000 },
        .{ .id = 9, .piece = " café", .frequency = 7500 },
        .{ .id = 10, .piece = " table", .frequency = 7000 },
        .{ .id = 11, .piece = "->{", .frequency = 120 },
        .{ .id = 12, .piece = "    ", .frequency = 110 },
        .{ .id = 13, .piece = "::", .frequency = 100 },
        .{ .id = 14, .piece = "你好", .frequency = 90 },
        .{ .id = 15, .piece = "世界", .frequency = 80 },
        .{ .id = 16, .piece = "▁测试", .frequency = 70 },
        .{ .id = 17, .piece = "привет", .frequency = 60 },
        .{ .id = 18, .piece = "мир", .frequency = 55 },
        .{ .id = 19, .piece = "مرحبا", .frequency = 50 },
        .{ .id = 20, .piece = "العالم", .frequency = 45 },
        .{ .id = 21, .piece = "안녕", .frequency = 40 },
        .{ .id = 22, .piece = "하세요", .frequency = 35 },
        .{ .id = 23, .piece = "こんにちは", .frequency = 30 },
        .{ .id = 24, .piece = "カタカナ", .frequency = 25 },
        .{ .id = 25, .piece = "\xff\xfe", .frequency = 5 },
        .{ .id = 26, .piece = " longer_latin_word", .frequency = 6500 },
        .{ .id = 27, .piece = " another_latin_tok", .frequency = 6400 },
        .{ .id = 28, .piece = " third_latin_token", .frequency = 6300 },
        .{ .id = 29, .piece = " fourth_latin_word", .frequency = 6200 },
        .{ .id = 30, .piece = " fifth_latin_token", .frequency = 6100 },
        .{ .id = 31, .piece = "", .frequency = 1 },
    };
}

fn fullScanArgmax(full_logits: []const f32) adaptive.ScoredToken {
    var best = adaptive.ScoredToken{ .token_id = 0, .logit = full_logits[0] };
    for (full_logits[1..], 1..) |z, idx| {
        const cur = adaptive.ScoredToken{ .token_id = @intCast(idx), .logit = z };
        if (cur.betterThan(best)) best = cur;
    }
    return best;
}

fn fullScanTopK(full_logits: []const f32, out: []adaptive.ScoredToken) void {
    var filled: usize = 0;
    for (full_logits, 0..) |z, idx| {
        const item = adaptive.ScoredToken{ .token_id = @intCast(idx), .logit = z };
        if (filled == out.len and !item.betterThan(out[out.len - 1])) continue;
        var pos = if (filled < out.len) blk: {
            const p = filled;
            filled += 1;
            break :blk p;
        } else out.len - 1;
        out[pos] = item;
        while (pos > 0 and out[pos].betterThan(out[pos - 1])) {
            const tmp = out[pos - 1];
            out[pos - 1] = out[pos];
            out[pos] = tmp;
            pos -= 1;
        }
    }
}

test "classifyPiece covers all scripts, code punctuation, single bytes, and raw invalid UTF-8" {
    try std.testing.expectEqual(shortlist.ScriptClass.special, shortlist.classifyPiece("<|eos|>", true));
    try std.testing.expectEqual(shortlist.ScriptClass.single_byte, shortlist.classifyPiece("x", false));
    try std.testing.expectEqual(shortlist.ScriptClass.single_byte, shortlist.classifyPiece("\xff", false));
    try std.testing.expectEqual(shortlist.ScriptClass.code_punct, shortlist.classifyPiece("->", false));
    try std.testing.expectEqual(shortlist.ScriptClass.code_punct, shortlist.classifyPiece("    ", false));
    try std.testing.expectEqual(shortlist.ScriptClass.latin, shortlist.classifyPiece(" café", false));
    try std.testing.expectEqual(shortlist.ScriptClass.cjk, shortlist.classifyPiece("▁你好", false));
    try std.testing.expectEqual(shortlist.ScriptClass.cyrillic, shortlist.classifyPiece("привет", false));
    try std.testing.expectEqual(shortlist.ScriptClass.arabic, shortlist.classifyPiece("مرحبا", false));
    try std.testing.expectEqual(shortlist.ScriptClass.hangul, shortlist.classifyPiece("안녕하세요", false));
    try std.testing.expectEqual(shortlist.ScriptClass.kana, shortlist.classifyPiece("こんにちは", false));
    try std.testing.expectEqual(shortlist.ScriptClass.other, shortlist.classifyPiece("\xff\xfe", false));
    try std.testing.expectEqual(shortlist.ScriptClass.other, shortlist.classifyPiece("", false));
}

test "buildStaticShortlist preserves multi-script coverage, pins specials/bytes, and is permutation invariant" {
    const alloc = std.testing.allocator;
    const vocab = makeMultilingualVocab();

    var sl = try shortlist.buildStaticShortlist(alloc, &vocab, .{
        .vocab_size = 32,
        .max_tokens = 20,
        .auto_multilingual_floor = true,
        .require_all_specials = true,
        .require_all_single_byte = true,
    });
    defer sl.deinit(alloc);

    try std.testing.expect(sl.validateInvariants());
    try std.testing.expectEqual(@as(usize, 20), sl.len());

    for ([_]u32{ 0, 1, 2, 3, 4, 5 }) |pinned_id| {
        try std.testing.expect(sl.contains(pinned_id));
        const rank = sl.rankOf(pinned_id).?;
        try std.testing.expectEqual(pinned_id, sl.tokenAt(rank).?);
    }

    try std.testing.expect(sl.script_counts.get(.latin) >= 1);
    try std.testing.expect(sl.script_counts.get(.cjk) >= 1);
    try std.testing.expect(sl.script_counts.get(.cyrillic) >= 1);
    try std.testing.expect(sl.script_counts.get(.arabic) >= 1);
    try std.testing.expect(sl.script_counts.get(.hangul) >= 1);
    try std.testing.expect(sl.script_counts.get(.kana) >= 1);
    try std.testing.expect(sl.script_counts.get(.code_punct) >= 1);
    try std.testing.expect(!sl.contains(32));
    try std.testing.expectEqual(@as(?u32, null), sl.rankOf(999));

    var reversed: [32]shortlist.TokenEntry = undefined;
    for (vocab, 0..) |entry, i| {
        reversed[31 - i] = entry;
    }
    var sl_rev = try shortlist.buildStaticShortlist(alloc, &reversed, .{
        .vocab_size = 32,
        .max_tokens = 20,
        .auto_multilingual_floor = true,
        .require_all_specials = true,
        .require_all_single_byte = true,
    });
    defer sl_rev.deinit(alloc);
    try std.testing.expectEqualSlices(u32, sl.token_ids, sl_rev.token_ids);
}

test "buildStaticShortlist enforces strict bounds, deduplication, and overflow refusals" {
    const alloc = std.testing.allocator;
    const vocab = makeMultilingualVocab();

    try std.testing.expectError(
        error.InvalidVocabSize,
        shortlist.buildStaticShortlist(alloc, &vocab, .{ .vocab_size = 0, .max_tokens = 4 }),
    );
    try std.testing.expectError(
        error.VocabOverflow,
        shortlist.buildStaticShortlist(alloc, &vocab, .{
            .vocab_size = shortlist.MAX_SUPPORTED_VOCAB + 1,
            .max_tokens = 4,
        }),
    );
    try std.testing.expectError(
        error.InvalidCapacity,
        shortlist.buildStaticShortlist(alloc, &vocab, .{ .vocab_size = 32, .max_tokens = 0 }),
    );
    try std.testing.expectError(
        error.CapacityExceedsVocab,
        shortlist.buildStaticShortlist(alloc, &vocab, .{ .vocab_size = 32, .max_tokens = 33 }),
    );
    try std.testing.expectError(
        error.EmptyVocabulary,
        shortlist.buildStaticShortlist(alloc, &.{}, .{ .vocab_size = 32, .max_tokens = 4 }),
    );
    try std.testing.expectError(
        error.TooManyEntries,
        shortlist.buildStaticShortlist(alloc, &vocab, .{ .vocab_size = 16, .max_tokens = 8 }),
    );
    try std.testing.expectError(
        error.CapacityTooSmall,
        shortlist.buildStaticShortlist(alloc, &vocab, .{
            .vocab_size = 32,
            .max_tokens = 2,
            .require_all_specials = true,
        }),
    );
    try std.testing.expectError(
        error.QuotaExceedsCapacity,
        shortlist.buildStaticShortlist(alloc, &vocab, .{
            .vocab_size = 32,
            .max_tokens = 8,
            .script_quotas = .{ .latin = 5, .cjk = 5 },
        }),
    );

    const dup_entries = [_]shortlist.TokenEntry{
        .{ .id = 2, .piece = "aa", .frequency = 10 },
        .{ .id = 2, .piece = "bb", .frequency = 20 },
    };
    try std.testing.expectError(
        error.DuplicateTokenId,
        shortlist.buildStaticShortlist(alloc, &dup_entries, .{ .vocab_size = 8, .max_tokens = 2 }),
    );

    const oob_entries = [_]shortlist.TokenEntry{
        .{ .id = 8, .piece = "aa", .frequency = 10 },
    };
    try std.testing.expectError(
        error.TokenIdOutOfBounds,
        shortlist.buildStaticShortlist(alloc, &oob_entries, .{ .vocab_size = 8, .max_tokens = 1 }),
    );
}

test "SessionHotSet promotes, evicts via Clock-LRU, isolates tenants on reset, and merges cleanly" {
    const alloc = std.testing.allocator;
    const vocab = makeMultilingualVocab();

    var sl = try shortlist.buildStaticShortlist(alloc, &vocab, .{
        .vocab_size = 32,
        .max_tokens = 10,
        .auto_multilingual_floor = false,
        .require_all_specials = true,
    });
    defer sl.deinit(alloc);

    var hot = try adaptive.SessionHotSet.init(alloc, 101, 32, 4);
    defer hot.deinit(alloc);
    try std.testing.expect(hot.validateInvariants());

    try std.testing.expect(try hot.promote(14));
    try std.testing.expect(try hot.promote(17));
    try std.testing.expect(try hot.promote(19));
    try std.testing.expect(try hot.promote(21));
    try std.testing.expectEqual(@as(usize, 4), hot.activeSlice().len);
    try std.testing.expect(hot.validateInvariants());

    try std.testing.expect(!(try hot.promote(14)));
    try std.testing.expectEqual(@as(u64, 1), hot.hits);

    try std.testing.expect(try hot.promote(23));
    try std.testing.expectEqual(@as(u64, 1), hot.evictions);
    try std.testing.expect(hot.contains(23));
    try std.testing.expect(hot.validateInvariants());

    try std.testing.expect(!(try hot.promoteDynamic(&sl, 0)));
    try std.testing.expectError(error.TokenIdOutOfBounds, hot.promote(32));

    const before_count = hot.count;
    const before_evictions = hot.evictions;
    try std.testing.expectError(error.TokenIdOutOfBounds, hot.promotePrompt(&sl, &.{ 24, 99 }));
    try std.testing.expectEqual(before_count, hot.count);
    try std.testing.expectEqual(before_evictions, hot.evictions);
    try std.testing.expect(!hot.contains(24));

    const effective = try adaptive.collectEffectiveIds(alloc, &sl, &hot);
    defer alloc.free(effective);
    for (effective, 0..) |tid, i| {
        if (i > 0) try std.testing.expect(tid > effective[i - 1]);
        try std.testing.expect(sl.contains(tid) or hot.contains(tid));
    }

    hot.reset(202);
    try std.testing.expectEqual(@as(u64, 202), hot.session_id);
    try std.testing.expectEqual(@as(usize, 0), hot.activeSlice().len);
    try std.testing.expectEqual(@as(u64, 0), hot.promotions);
    try std.testing.expectEqual(@as(u64, 0), hot.evictions);
    for (0..32) |u| {
        try std.testing.expect(!hot.contains(@intCast(u)));
    }
    try std.testing.expect(hot.validateInvariants());
}

test "verifyOrFallback and verifyTopKOrFallback prove 0-ULP bit-exact parity across outside argmax & ties" {
    var prng = std.Random.DefaultPrng.init(0x5EED_8601_CAFE_BEEF);
    const rand = prng.random();

    const vocab_size: usize = 64;
    const cand_ids = [_]u32{ 0, 3, 7, 12, 19, 25, 31, 40, 47, 55, 63 };
    var full_logits: [vocab_size]f32 = undefined;
    var cand_logits: [cand_ids.len]f32 = undefined;
    var topk_got: [5]adaptive.ScoredToken = undefined;
    var topk_ref: [5]adaptive.ScoredToken = undefined;

    var certified_argmax_hits: usize = 0;
    var fallback_argmax_hits: usize = 0;
    var certified_topk_hits: usize = 0;
    var fallback_topk_hits: usize = 0;

    for (0..256) |trial| {
        for (&full_logits) |*z| {
            const raw: f32 = rand.float(f32) * 20.0 - 10.0;
            z.* = raw;
        }
        if (trial % 4 == 0) {
            full_logits[12] = 25.0;
            full_logits[25] = 24.0;
            full_logits[31] = 23.0;
            full_logits[40] = 22.0;
            full_logits[47] = 21.0;
        } else if (trial % 4 == 1) {
            full_logits[2] = 42.5;
        } else if (trial % 4 == 2) {
            full_logits[1] = 15.0;
            full_logits[12] = 15.0;
        } else {
            full_logits[5] = -0.0;
            full_logits[12] = 0.0;
            for (&full_logits, 0..) |*z, idx| {
                if (idx != 5 and idx != 12) z.* = -1.0;
            }
        }

        for (cand_ids, 0..) |tid, i| {
            cand_logits[i] = full_logits[@as(usize, tid)];
        }

        var max_outside: f32 = -std.math.inf(f32);
        var c_pos: usize = 0;
        for (full_logits, 0..) |z, idx| {
            if (c_pos < cand_ids.len and @as(usize, cand_ids[c_pos]) == idx) {
                c_pos += 1;
                continue;
            }
            if (z > max_outside) max_outside = z;
        }
        const slack: f32 = switch (trial % 5) {
            0 => 0.0,
            1 => 0.25,
            2 => 5.0,
            3 => std.math.inf(f32),
            else => 1e-6,
        };
        const upper_bound = if (std.math.isInf(slack)) std.math.inf(f32) else max_outside + slack;
        try std.testing.expect(adaptive.verifyBoundSoundness(&cand_ids, upper_bound, &full_logits));

        const cert = try adaptive.verifyOrFallback(
            @intCast(vocab_size),
            &cand_ids,
            &cand_logits,
            upper_bound,
            &full_logits,
        );
        const ref_best = fullScanArgmax(&full_logits);
        try std.testing.expectEqual(ref_best.token_id, cert.token_id);
        try std.testing.expectEqual(@as(u32, @bitCast(ref_best.logit)), @as(u32, @bitCast(cert.logit)));
        if (cert.fallback_used) fallback_argmax_hits += 1 else certified_argmax_hits += 1;

        const tk_cert = try adaptive.verifyTopKOrFallback(
            @intCast(vocab_size),
            &cand_ids,
            &cand_logits,
            upper_bound,
            &full_logits,
            &topk_got,
        );
        fullScanTopK(&full_logits, &topk_ref);
        for (topk_got, topk_ref) |g, r| {
            try std.testing.expectEqual(r.token_id, g.token_id);
            try std.testing.expectEqual(@as(u32, @bitCast(r.logit)), @as(u32, @bitCast(g.logit)));
        }
        if (tk_cert.fallback_used) fallback_topk_hits += 1 else certified_topk_hits += 1;
    }

    try std.testing.expect(certified_argmax_hits > 0 and fallback_argmax_hits > 0);
    try std.testing.expect(certified_topk_hits > 0 and fallback_topk_hits > 0);

    const tie_full = [_]f32{ 5.0, 10.0, 10.0, 1.0 };
    const tie_cand_ids = [_]u32{2};
    const tie_cand_logits = [_]f32{10.0};
    const tie_cert = try adaptive.verifyOrFallback(4, &tie_cand_ids, &tie_cand_logits, 10.0, &tie_full);
    try std.testing.expect(tie_cert.fallback_used);
    try std.testing.expectEqual(@as(u32, 1), tie_cert.token_id);

    const all_ids = [_]u32{ 0, 1, 2, 3 };
    const full_cov = try adaptive.verifyOrFallback(4, &all_ids, &tie_full, std.math.inf(f32), &tie_full);
    try std.testing.expectEqual(adaptive.CertificateStatus.certified_full_coverage, full_cov.status);
    try std.testing.expect(!full_cov.fallback_used);
    try std.testing.expectEqual(@as(u32, 1), full_cov.token_id);

    const hidden = [_]f32{ 3.0, -4.0 };
    const cs_bound = try adaptive.cauchySchwarzBound(&hidden, 2.5);
    try std.testing.expect(cs_bound > 12.5);
    try std.testing.expectEqual(@as(f32, 0.0), try adaptive.cauchySchwarzBound(&.{ 0.0, 0.0 }, 2.5));
    try std.testing.expectError(error.NonFiniteInput, adaptive.cauchySchwarzBound(&.{std.math.nan(f32)}, 1.0));
    try std.testing.expectError(error.NonFiniteInput, adaptive.cauchySchwarzBound(&hidden, -1.0));

    var nan_full = tie_full;
    nan_full[0] = std.math.nan(f32);
    try std.testing.expectError(
        error.NonFiniteLogit,
        adaptive.verifyOrFallback(4, &tie_cand_ids, &tie_cand_logits, 10.0, &nan_full),
    );
    try std.testing.expectError(
        error.InvalidUpperBound,
        adaptive.verifyOrFallback(4, &tie_cand_ids, &tie_cand_logits, std.math.nan(f32), &tie_full),
    );
    try std.testing.expectError(
        error.UnsortedOrDuplicateCandidate,
        adaptive.verifyOrFallback(4, &.{ 2, 1 }, &.{ 10.0, 10.0 }, 10.0, &tie_full),
    );
}

test "planBatchMtpSteps enforces c=1..8 conservation, headroom clamping, fairness, and fixed buckets" {
    const budgets = [_]u16{ 8, 12, 16, 20, 32, 64 };
    for (1..mtp.MAX_STREAMS + 1) |c| {
        var demands: [mtp.MAX_STREAMS]mtp.StreamDemand = undefined;
        for (0..c) |i| {
            demands[i] = .{
                .stream_id = @intCast(100 + (c - i) * 7),
                .accept_ema_bps = @intCast(3000 + i * 900),
                .context_headroom = if (i == 0) @as(u32, 2) else @as(u32, 64),
                .max_draft_depth = 8,
            };
        }

        for (budgets) |budget| {
            const cfg = mtp.BatchMtpConfig{ .max_verify_tokens = budget };
            const plan = try mtp.planBatchMtpSteps(demands[0..c], cfg);
            try std.testing.expect(plan.validateInvariants(demands[0..c], cfg));
            try std.testing.expect(plan.graph_bucket_tokens <= budget);
            try std.testing.expectEqual(
                plan.graph_bucket_tokens,
                plan.active_verify_tokens + plan.pad_tokens,
            );
            const capped_slot = plan.slotFor(demands[0].stream_id).?;
            try std.testing.expect(capped_slot.verify_tokens <= 2);
        }
    }

    const hetero = [_]mtp.StreamDemand{
        .{ .stream_id = 30, .accept_ema_bps = 9200, .context_headroom = 100, .max_draft_depth = 8 },
        .{ .stream_id = 10, .accept_ema_bps = 4500, .context_headroom = 100, .max_draft_depth = 8 },
        .{ .stream_id = 20, .accept_ema_bps = 1000, .context_headroom = 100, .max_draft_depth = 8 },
        .{ .stream_id = 40, .accept_ema_bps = 9000, .context_headroom = 0, .max_draft_depth = 8 },
    };
    const cfg = mtp.BatchMtpConfig{ .max_verify_tokens = 16, .min_draft_ema_bps = 1500, .fair_base_round = true };
    const plan_a = try mtp.planBatchMtpSteps(&hetero, cfg);
    try std.testing.expect(plan_a.validateInvariants(&hetero, cfg));
    try std.testing.expectEqual(@as(u8, 3), plan_a.active_stream_count);
    try std.testing.expectEqual(@as(u16, 0), plan_a.slotFor(40).?.verify_tokens);
    try std.testing.expect(plan_a.slotFor(40).?.capped_by_context);
    try std.testing.expectEqual(@as(u16, 0), plan_a.slotFor(20).?.draft_depth);
    try std.testing.expect(plan_a.slotFor(10).?.draft_depth >= 1);
    try std.testing.expect(plan_a.slotFor(30).?.draft_depth > plan_a.slotFor(10).?.draft_depth);

    const permuted = [_]mtp.StreamDemand{ hetero[2], hetero[0], hetero[3], hetero[1] };
    const plan_b = try mtp.planBatchMtpSteps(&permuted, cfg);
    try std.testing.expectEqualSlices(mtp.StreamPlan, plan_a.slice(), plan_b.slice());
    try std.testing.expectEqual(plan_a.graph_bucket_tokens, plan_b.graph_bucket_tokens);
    try std.testing.expectEqual(plan_a.expected_accepted_milli, plan_b.expected_accepted_milli);

    const exhausted = [_]mtp.StreamDemand{
        .{ .stream_id = 1, .accept_ema_bps = 8000, .context_headroom = 0 },
        .{ .stream_id = 2, .accept_ema_bps = 8000, .context_headroom = 0 },
    };
    const empty_plan = try mtp.planBatchMtpSteps(&exhausted, cfg);
    try std.testing.expect(empty_plan.validateInvariants(&exhausted, cfg));
    try std.testing.expectEqual(@as(u16, 0), empty_plan.graph_bucket_tokens);
}

test "planBatchMtpSteps and emaFromFloat refuse invalid inputs deterministically" {
    try std.testing.expectEqual(@as(u16, 7500), try mtp.emaFromFloat(0.75));
    try std.testing.expectError(error.InvalidAcceptanceEma, mtp.emaFromFloat(-0.01));
    try std.testing.expectError(error.InvalidAcceptanceEma, mtp.emaFromFloat(1.01));
    try std.testing.expectError(error.InvalidAcceptanceEma, mtp.emaFromFloat(std.math.nan(f32)));

    const ok_one = [_]mtp.StreamDemand{.{ .stream_id = 1, .accept_ema_bps = 5000, .context_headroom = 10 }};
    try std.testing.expectError(error.EmptyBatch, mtp.planBatchMtpSteps(&.{}, .{}));

    var nine: [9]mtp.StreamDemand = undefined;
    for (&nine, 0..) |*d, i| {
        d.* = .{ .stream_id = @intCast(i), .accept_ema_bps = 5000, .context_headroom = 10 };
    }
    try std.testing.expectError(error.BatchTooLarge, mtp.planBatchMtpSteps(&nine, .{}));

    const dup = [_]mtp.StreamDemand{
        .{ .stream_id = 7, .accept_ema_bps = 5000, .context_headroom = 10 },
        .{ .stream_id = 7, .accept_ema_bps = 6000, .context_headroom = 10 },
    };
    try std.testing.expectError(error.DuplicateStreamId, mtp.planBatchMtpSteps(&dup, .{}));

    const bad_ema = [_]mtp.StreamDemand{.{ .stream_id = 1, .accept_ema_bps = 10_001, .context_headroom = 10 }};
    try std.testing.expectError(error.InvalidAcceptanceEma, mtp.planBatchMtpSteps(&bad_ema, .{}));

    try std.testing.expectError(
        error.InvalidBudget,
        mtp.planBatchMtpSteps(&ok_one, .{ .max_verify_tokens = 0 }),
    );
    try std.testing.expectError(
        error.InvalidBuckets,
        mtp.planBatchMtpSteps(&ok_one, .{ .buckets = &.{} }),
    );
    try std.testing.expectError(
        error.InvalidBuckets,
        mtp.planBatchMtpSteps(&ok_one, .{ .buckets = &.{ 16, 8 } }),
    );
    try std.testing.expectError(
        error.BudgetBelowSmallestBucket,
        mtp.planBatchMtpSteps(&ok_one, .{ .max_verify_tokens = 4, .buckets = &.{ 8, 16 } }),
    );

    const five = [_]mtp.StreamDemand{
        .{ .stream_id = 1, .accept_ema_bps = 5000, .context_headroom = 5 },
        .{ .stream_id = 2, .accept_ema_bps = 5000, .context_headroom = 5 },
        .{ .stream_id = 3, .accept_ema_bps = 5000, .context_headroom = 5 },
        .{ .stream_id = 4, .accept_ema_bps = 5000, .context_headroom = 5 },
        .{ .stream_id = 5, .accept_ema_bps = 5000, .context_headroom = 5 },
    };
    try std.testing.expectError(
        error.BudgetBelowActiveStreams,
        mtp.planBatchMtpSteps(&five, .{ .max_verify_tokens = 4, .buckets = &.{ 4, 8 } }),
    );
}

test "allocating shortlist and adaptive hot-set paths are OOM-safe with zero leaks" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            const vocab = makeMultilingualVocab();
            var sl = try shortlist.buildStaticShortlist(alloc, &vocab, .{
                .vocab_size = 32,
                .max_tokens = 18,
                .auto_multilingual_floor = true,
            });
            defer sl.deinit(alloc);

            var hot = try adaptive.SessionHotSet.init(alloc, 77, 32, 6);
            defer hot.deinit(alloc);
            _ = try hot.promotePrompt(&sl, &.{ 14, 15, 17, 19, 21, 23, 24 });

            const merged = try adaptive.collectEffectiveIds(alloc, &sl, &hot);
            defer alloc.free(merged);
            try std.testing.expect(merged.len >= sl.len());
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Runner.run, .{});
}

fn dotStrictF32(a: []const f32, b: []const f32) f32 {
    @setFloatMode(.strict);
    var acc: f32 = 0.0;
    for (a, b) |x, y| acc += x * y;
    return acc;
}

fn normL2CeilF32(v: []const f32) f32 {
    @setFloatMode(.strict);
    const inf64 = std.math.inf(f64);
    var sum: f64 = 0.0;
    for (v) |x| if (x != 0.0) {
        const xf: f64 = x;
        sum = std.math.nextAfter(f64, sum + std.math.nextAfter(f64, xf * xf, inf64), inf64);
    };
    const l2_up = std.math.nextAfter(f64, @sqrt(sum), inf64);
    const c: f32 = @floatCast(l2_up);
    return if (@as(f64, c) < l2_up) std.math.nextAfter(f32, c, std.math.inf(f32)) else c;
}

test "cauchySchwarzBound is sound on D=4096 outlier spike and prevents wrong argmax" {
    var h: [4096]f32 = @splat(0.707107);
    h[0] = 2896.3093;
    const outside_dot = dotStrictF32(&h, &h);
    const bound = try adaptive.cauchySchwarzBound(&h, normL2CeilF32(&h));
    try std.testing.expect(std.math.isFinite(bound) and bound >= outside_dot);
    const full = [_]f32{ 8391000.0, outside_dot, -1.0 };
    try std.testing.expect(adaptive.verifyBoundSoundness(&.{0}, bound, &full));
    const cert = try adaptive.verifyOrFallback(3, &.{0}, &.{8391000.0}, bound, &full);
    try std.testing.expectEqual(adaptive.CertificateStatus.fallback_full_vocab, cert.status);
    try std.testing.expect(cert.fallback_used and cert.token_id == 1 and cert.logit == outside_dot);
    var topk: [2]adaptive.ScoredToken = undefined;
    const tk = try adaptive.verifyTopKOrFallback(3, &.{0}, &.{8391000.0}, bound, &full, &topk);
    try std.testing.expect(tk.fallback_used and topk[0].token_id == 1 and topk[1].token_id == 0);
}

test "cauchySchwarzBound has zero FP32 dot violations across 100 Gaussian D=4096 trials" {
    var rng = std.Random.DefaultPrng.init(0x5EED_4096);
    const rand = rng.random();
    var h: [4096]f32 = undefined;
    for (0..100) |_| {
        for (&h) |*x| {
            var s: f32 = -6.0;
            for (0..12) |_| s += rand.float(f32);
            x.* = s;
        }
        const dot = dotStrictF32(&h, &h);
        const bound = try adaptive.cauchySchwarzBound(&h, normL2CeilF32(&h));
        try std.testing.expect(std.math.isFinite(bound) and dot <= bound);
        const full = [_]f32{ dot - 1.0, dot };
        try std.testing.expect(adaptive.verifyBoundSoundness(&.{0}, bound, &full));
        const cert = try adaptive.verifyOrFallback(2, &.{0}, &.{dot - 1.0}, bound, &full);
        try std.testing.expectEqual(@as(u32, 1), cert.token_id);
    }
}

test "cauchySchwarzBound returns +inf fail-closed on near-floatMax overflow regimes" {
    const big = [_]f32{ 1.0e20, 1.0e20 };
    try std.testing.expectEqual(std.math.inf(f32), try adaptive.cauchySchwarzBound(&big, 1.0e20));
    var near_max_h: [4096]f32 = @splat(1.0e19);
    const near_max_l2: f32 = (std.math.floatMax(f32) / 6.4e20) * 0.9999;
    const b_ovf = try adaptive.cauchySchwarzBound(&near_max_h, near_max_l2);
    try std.testing.expectEqual(std.math.inf(f32), b_ovf);
    const full = [_]f32{ 100.0, 200.0 };
    const cert = try adaptive.verifyOrFallback(2, &.{0}, &.{100.0}, b_ovf, &full);
    try std.testing.expectEqual(adaptive.CertificateStatus.fallback_full_vocab, cert.status);
    try std.testing.expect(cert.fallback_used and cert.token_id == 1);
}
