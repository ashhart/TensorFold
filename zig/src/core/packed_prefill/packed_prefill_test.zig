//! Unit, property/fuzz, vision-fallback, padding-threshold, and cost-gating tests for packed_prefill.
const std = @import("std");
const t = std.testing;
const cohort = @import("cohort.zig");
const pack = @import("pack.zig");
const cost = @import("cost.zig");

const PackedShape = cohort.PackedShape;
const PrefillOffer = cohort.PrefillOffer;
const PackerConfig = cohort.PackerConfig;
const PackedPrefillBatch = pack.PackedPrefillBatch;
const LaneInput = pack.LaneInput;
const CostModel = cost.CostModel;
const CostTracker = cost.CostTracker;

fn offer(idx: u32, id: u64, total: u32, cached: u32) PrefillOffer {
    return .{
        .offer_index = idx,
        .request_id = id,
        .total_prompt_tokens = total,
        .cached_prefix_tokens = cached,
        .uncached_tokens = total - cached,
        .arrival_seq = idx,
    };
}

test "packed prefill: default shape catalog satisfies structural invariants and invalid shapes are rejected" {
    for (cohort.default_shapes) |s| {
        try t.expect(s.isValid());
        try t.expect(s.max_lanes >= cohort.min_batch and s.max_lanes <= cohort.max_batch);
        try t.expect(s.packed_tokens >= s.max_req_tokens);
    }
    const bad_shapes = [_]PackedShape{
        .{ .id = 0, .max_lanes = 1, .max_req_tokens = 128, .packed_tokens = 128 },
        .{ .id = 1, .max_lanes = 17, .max_req_tokens = 64, .packed_tokens = 1024 },
        .{ .id = 2, .max_lanes = 4, .max_req_tokens = 0, .packed_tokens = 256 },
        .{ .id = 3, .max_lanes = 4, .max_req_tokens = 256, .packed_tokens = 128 },
        .{ .id = 4, .max_lanes = 8, .max_req_tokens = 4, .packed_tokens = 4 },
    };
    for (bad_shapes) |s| try t.expect(!s.isValid());
}

test "packed prefill: max_concurrency <= 1 or disabled config routes every offer to solo" {
    const offers = [_]PrefillOffer{
        offer(0, 10, 64, 0),
        offer(1, 11, 64, 0),
        offer(2, 12, 64, 0),
        offer(3, 13, 64, 0),
    };
    for ([_]PackerConfig{ .{ .max_concurrency = 1 }, .{ .max_concurrency = 0 }, .{ .enabled = false } }) |cfg| {
        var plan = try cohort.planCohorts(t.allocator, &offers, &cohort.default_shapes, cfg, null);
        defer plan.deinit(t.allocator);
        try t.expectEqual(@as(usize, 0), plan.cohorts.items.len);
        try t.expectEqual(@as(usize, offers.len), plan.solo.items.len);
        for (plan.solo.items) |s| try t.expectEqual(cohort.RejectReason.concurrency_disabled, s.reason);
    }
}

test "packed prefill: vision, audio, prompt-only, and cancelled lanes fail closed to solo while text peers pack" {
    var offers = [_]PrefillOffer{
        offer(0, 100, 96, 32),
        offer(1, 101, 96, 32),
        offer(2, 102, 96, 32),
        offer(3, 103, 96, 32),
        offer(4, 104, 96, 32),
        offer(5, 105, 96, 32),
    };
    offers[1].has_vision = true;
    offers[3].has_audio = true;
    offers[4].prompt_only = true;
    offers[5].cancelled = true;

    var tracker = CostTracker.init(CostModel.moeBandwidthBound());
    var plan = try cohort.planCohorts(t.allocator, &offers, &cohort.default_shapes, .{}, &tracker);
    defer plan.deinit(t.allocator);

    try t.expectEqual(@as(usize, 1), plan.cohorts.items.len);
    const c = plan.cohorts.items[0];
    try t.expectEqual(@as(u16, 2), c.lane_count);
    try t.expectEqualSlices(u32, &.{ 0, 2 }, c.offers());
    try t.expectEqual(@as(usize, 4), plan.solo.items.len);
    var saw_vision = false;
    var saw_audio = false;
    var saw_prompt_only = false;
    var saw_cancelled = false;
    for (plan.solo.items) |s| switch (s.offer_index) {
        1 => {
            try t.expectEqual(cohort.RejectReason.vision_fallback, s.reason);
            saw_vision = true;
        },
        3 => {
            try t.expectEqual(cohort.RejectReason.audio_fallback, s.reason);
            saw_audio = true;
        },
        4 => {
            try t.expectEqual(cohort.RejectReason.prompt_only_fallback, s.reason);
            saw_prompt_only = true;
        },
        5 => {
            try t.expectEqual(cohort.RejectReason.cancelled, s.reason);
            saw_cancelled = true;
        },
        else => return error.UnexpectedSoloOffer,
    };
    try t.expect(saw_vision and saw_audio and saw_prompt_only and saw_cancelled);
}

test "packed prefill: two-pass priority packs warm-prefix interactive turns ahead of long cold prompts" {
    const offers = [_]PrefillOffer{
        offer(0, 1, 400, 0),
        offer(1, 2, 400, 0),
        offer(2, 3, 256, 200),
        offer(3, 4, 300, 240),
        offer(4, 5, 180, 130),
        offer(5, 6, 160, 120),
    };
    var tracker = CostTracker.init(CostModel.moeBandwidthBound());
    var plan = try cohort.planCohorts(t.allocator, &offers, &cohort.default_shapes, .{}, &tracker);
    defer plan.deinit(t.allocator);

    try t.expectEqual(@as(usize, 2), plan.cohorts.items.len);
    const first = plan.cohorts.items[0];
    try t.expectEqual(cohort.Cohort.PassKind.interactive_priority, first.pass_kind);
    try t.expectEqual(@as(u16, 4), first.lane_count);
    for (first.offers()) |idx| try t.expect(idx >= 2);
    const second = plan.cohorts.items[1];
    try t.expectEqual(cohort.Cohort.PassKind.residual_balanced, second.pass_kind);
    try t.expectEqual(@as(u16, 2), second.lane_count);
    try t.expectEqualSlices(u32, &.{ 0, 1 }, second.offers());
}

test "packed prefill: padding efficiency and skew guards prevent degrading a single long prompt" {
    const tiny_pair = [_]PrefillOffer{
        offer(0, 1, 12, 0),
        offer(1, 2, 12, 0),
    };
    var tiny_plan = try cohort.planCohorts(t.allocator, &tiny_pair, &cohort.default_shapes, .{ .min_efficiency_bps = 5000 }, null);
    defer tiny_plan.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), tiny_plan.cohorts.items.len);
    try t.expectEqual(@as(usize, 2), tiny_plan.solo.items.len);
    for (tiny_plan.solo.items) |s| try t.expectEqual(cohort.RejectReason.padding_inefficient, s.reason);

    const skewed_pair = [_]PrefillOffer{
        offer(0, 10, 480, 0),
        offer(1, 11, 16, 0),
    };
    var skew_plan = try cohort.planCohorts(t.allocator, &skewed_pair, &cohort.default_shapes, .{ .max_skew_ratio = 8, .long_solo_floor = 256 }, null);
    defer skew_plan.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), skew_plan.cohorts.items.len);
    try t.expectEqual(@as(usize, 2), skew_plan.solo.items.len);
    for (skew_plan.solo.items) |s| try t.expectEqual(cohort.RejectReason.skew_rejected, s.reason);
}

test "packed prefill: odd max_concurrency cap bounds lane count without discarding larger catalog shapes" {
    const offers = [_]PrefillOffer{
        offer(0, 1, 64, 0),
        offer(1, 2, 64, 0),
        offer(2, 3, 64, 0),
        offer(3, 4, 64, 0),
    };
    var plan = try cohort.planCohorts(t.allocator, &offers, &cohort.default_shapes, .{ .max_concurrency = 3 }, null);
    defer plan.deinit(t.allocator);
    try t.expectEqual(@as(usize, 1), plan.cohorts.items.len);
    try t.expectEqual(@as(u16, 3), plan.cohorts.items[0].lane_count);
    try t.expectEqual(@as(usize, 1), plan.solo.items.len);
    try t.expectEqual(cohort.RejectReason.insufficient_peers, plan.solo.items[0].reason);
}

test "packed prefill: resumed offers respect allow_resumed policy and aging promotes starved prompts" {
    const resumed = [_]PrefillOffer{
        offer(0, 1, 200, 140),
        offer(1, 2, 200, 140),
    };
    var off_plan = try cohort.planCohorts(t.allocator, &resumed, &cohort.default_shapes, .{ .allow_resumed = false }, null);
    defer off_plan.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), off_plan.cohorts.items.len);
    for (off_plan.solo.items) |s| try t.expectEqual(cohort.RejectReason.resumed_unsupported, s.reason);

    var aged_offers = [_]PrefillOffer{
        offer(0, 1, 64, 0),
        offer(1, 2, 64, 0),
        offer(2, 3, 256, 224),
        offer(3, 4, 256, 224),
    };
    aged_offers[0].age_ticks = 10;
    aged_offers[1].age_ticks = 10;
    var aged_plan = try cohort.planCohorts(t.allocator, &aged_offers, &cohort.default_shapes, .{ .max_concurrency = 2, .aging_threshold = 8 }, null);
    defer aged_plan.deinit(t.allocator);
    try t.expectEqual(@as(usize, 2), aged_plan.cohorts.items.len);
    try t.expectEqualSlices(u32, &.{ 0, 1 }, aged_plan.cohorts.items[0].offers());
}

test "packed prefill: cost tracker models MoE bandwidth amortization and flips off on empirical regression" {
    const shape_4x256 = cohort.default_shapes[1];
    var moe = CostTracker.init(CostModel.moeBandwidthBound());
    const lens = [_]u32{ 48, 48, 48, 48 };
    const cached = [_]u32{ 128, 128, 128, 128 };
    const cold_dec = moe.evaluate(shape_4x256, &lens, &cached);
    try t.expect(cold_dec.should_pack);
    try t.expect(cold_dec.speedup_ratio > 2.0);
    try t.expectEqual(cost.Source.analytical, cold_dec.source);

    // Compute-bound workload where solo is fast and padded packed wastes compute must decline packing.
    var cb = CostTracker.init(CostModel.computeBound());
    const tiny_lens = [_]u32{ 16, 16 };
    const zero_cached = [_]u32{ 0, 0 };
    const cb_dec = cb.evaluate(cohort.default_shapes[8], &tiny_lens, &zero_cached);
    try t.expect(!cb_dec.should_pack);

    // Feed empirical timings showing packed shape regressed slower than serial sum(B=1): must auto-disable.
    for (0..6) |_| {
        moe.observeSolo(48, 300_000);
        moe.observePacked(shape_4x256.id, 192, 4, 1_500_000);
    }
    const emp_dec = moe.evaluate(shape_4x256, &lens, &cached);
    try t.expectEqual(cost.Source.empirical, emp_dec.source);
    try t.expect(!emp_dec.should_pack);

    const offers = [_]PrefillOffer{
        offer(0, 1, 176, 128),
        offer(1, 2, 176, 128),
        offer(2, 3, 176, 128),
        offer(3, 4, 176, 128),
    };
    const single_shape = [_]PackedShape{shape_4x256};
    var gated = try cohort.planCohorts(t.allocator, &offers, &single_shape, .{}, &moe);
    defer gated.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), gated.cohorts.items.len);
    for (gated.solo.items) |s| try t.expectEqual(cohort.RejectReason.cost_unprofitable, s.reason);
}

test "packed prefill: descriptor builder rejects every invalid geometry, overlap, modality, and overflow case" {
    const shape = cohort.default_shapes[0];
    const t_a = [_]u32{ 1, 2, 3, 4 };
    const t_b = [_]u32{ 5, 6, 7 };

    try t.expectError(error.InsufficientLanes, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &t_a, .kv_base = 0, .kv_capacity = 64 },
    }, .{}));

    try t.expectError(error.TooManyLanes, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &t_a, .kv_base = 0, .kv_capacity = 64 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t_b, .kv_base = 64, .kv_capacity = 64 },
        .{ .request_id = 3, .lane_id = 2, .offer_index = 2, .tokens = &t_b, .kv_base = 128, .kv_capacity = 64 },
    }, .{}));

    try t.expectError(error.EmptyLane, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &.{}, .kv_base = 0, .kv_capacity = 64 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t_b, .kv_base = 64, .kv_capacity = 64 },
    }, .{}));

    try t.expectError(error.ModalityUnsupported, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &t_a, .kv_base = 0, .kv_capacity = 64, .has_vision = true },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t_b, .kv_base = 64, .kv_capacity = 64 },
    }, .{}));

    try t.expectError(error.OverlappingKvSlots, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &t_a, .kv_base = 0, .kv_capacity = 64 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t_b, .kv_base = 32, .kv_capacity = 64 },
    }, .{}));

    try t.expectError(error.KvOutOfBounds, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &t_a, .pos_offset = 62, .kv_base = 0, .kv_capacity = 64 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t_b, .kv_base = 64, .kv_capacity = 64 },
    }, .{}));

    try t.expectError(error.DuplicateLane, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 7, .offer_index = 0, .tokens = &t_a, .kv_base = 0, .kv_capacity = 64 },
        .{ .request_id = 2, .lane_id = 7, .offer_index = 1, .tokens = &t_b, .kv_base = 64, .kv_capacity = 64 },
    }, .{}));

    try t.expectError(error.DuplicateRequest, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 9, .lane_id = 0, .offer_index = 0, .tokens = &t_a, .kv_base = 0, .kv_capacity = 64 },
        .{ .request_id = 9, .lane_id = 1, .offer_index = 1, .tokens = &t_b, .kv_base = 64, .kv_capacity = 64 },
    }, .{}));

    try t.expectError(error.PositionOverflow, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &t_a, .pos_offset = std.math.maxInt(u32) - 1, .kv_base = 0, .kv_capacity = std.math.maxInt(u64) / 2 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t_b, .kv_base = std.math.maxInt(u64) / 2, .kv_capacity = 64 },
    }, .{}));

    try t.expectError(error.KvOverflow, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &t_a, .kv_base = std.math.maxInt(u64) - 10, .kv_capacity = 64 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t_b, .kv_base = 64, .kv_capacity = 64 },
    }, .{}));

    var big_a: [90]u32 = @splat(1);
    var big_b: [90]u32 = @splat(2);
    try t.expectError(error.BatchExceedsPackedLimit, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &big_a, .kv_base = 0, .kv_capacity = 128 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &big_b, .kv_base = 128, .kv_capacity = 128 },
    }, .{}));

    var over_req: [129]u32 = @splat(3);
    try t.expectError(error.LaneExceedsMaxReq, PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &over_req, .kv_base = 0, .kv_capacity = 256 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t_b, .kv_base = 256, .kv_capacity = 256 },
    }, .{}));
}

test "packed prefill: fuzz property verifies partition completeness, modality safety, and descriptor invariants" {
    var prng = std.Random.DefaultPrng.init(0x51a7_c0de_1337_beef);
    const rng = prng.random();
    var token_pool: [1024]u32 = undefined;
    for (&token_pool, 0..) |*tok, i| tok.* = @intCast((i * 13 + 7) % 1021);
    var tracker = CostTracker.init(CostModel.moeBandwidthBound());

    for (0..200) |_| {
        const n = rng.intRangeAtMost(usize, 1, 24);
        var offers_buf: [24]PrefillOffer = undefined;
        for (0..n) |i| {
            const uncached = rng.intRangeAtMost(u32, 0, 600);
            const cached = if (rng.boolean()) rng.intRangeAtMost(u32, 0, 512) else 0;
            offers_buf[i] = .{
                .offer_index = @intCast(i),
                .request_id = 1000 + @as(u64, @intCast(i)),
                .total_prompt_tokens = cached + uncached,
                .cached_prefix_tokens = cached,
                .uncached_tokens = uncached,
                .has_vision = rng.intRangeLessThan(u8, 0, 10) == 0,
                .has_audio = rng.intRangeLessThan(u8, 0, 12) == 0,
                .is_background = rng.intRangeLessThan(u8, 0, 5) == 0,
                .prompt_only = rng.intRangeLessThan(u8, 0, 14) == 0,
                .cancelled = rng.intRangeLessThan(u8, 0, 14) == 0,
                .arrival_seq = i,
                .age_ticks = rng.intRangeAtMost(u32, 0, 12),
            };
        }
        const cfg: PackerConfig = .{
            .max_concurrency = rng.intRangeAtMost(u32, 1, 16),
            .allow_resumed = rng.boolean(),
            .min_efficiency_bps = rng.intRangeAtMost(u16, 2500, 7500),
            .max_token_budget = if (rng.boolean()) 1024 else 512,
        };
        const offers = offers_buf[0..n];
        var plan = try cohort.planCohorts(t.allocator, offers, &cohort.default_shapes, cfg, &tracker);
        defer plan.deinit(t.allocator);

        var seen: [24]u8 = @splat(0);
        for (plan.cohorts.items) |c| {
            try t.expect(cfg.max_concurrency >= 2);
            try t.expect(c.lane_count >= cohort.min_batch and c.lane_count <= cfg.effectiveConcurrency());
            try t.expect(c.total_tokens <= c.shape.packed_tokens);
            try t.expect(c.total_tokens <= cfg.max_token_budget);
            try t.expect(c.max_lane_tokens <= c.shape.max_req_tokens);
            try t.expect(c.efficiency_bps >= cfg.min_efficiency_bps);

            var inputs: [cohort.max_batch]LaneInput = undefined;
            var kv_cursor: u64 = 0;
            for (c.offers(), 0..) |idx, lane_i| {
                const o = offers[idx];
                seen[idx] += 1;
                try t.expect(!o.has_vision and !o.has_audio and !o.prompt_only and !o.cancelled);
                if (!cfg.allow_resumed) try t.expect(!o.isWarmPrefix());
                const cap: u64 = @as(u64, o.cached_prefix_tokens) + @as(u64, o.uncached_tokens) + 16;
                inputs[lane_i] = .{
                    .request_id = o.request_id,
                    .lane_id = @intCast(lane_i),
                    .offer_index = idx,
                    .tokens = token_pool[0..o.uncached_tokens],
                    .pos_offset = o.cached_prefix_tokens,
                    .kv_base = kv_cursor,
                    .kv_capacity = cap,
                };
                kv_cursor += cap;
            }
            var batch = try PackedPrefillBatch.build(t.allocator, c.shape, inputs[0..c.lane_count], .{});
            defer batch.deinit(t.allocator);
            try batch.validate();
        }
        for (plan.solo.items) |s| seen[s.offer_index] += 1;
        for (seen[0..n]) |cnt| try t.expectEqual(@as(u8, 1), cnt);
    }
}

test "packed prefill: validate rejects malformed lane spans and u32 span overflow without panicking" {
    const shape = cohort.default_shapes[0];
    const t0 = [_]u32{11};
    const t1 = [_]u32{22};
    var batch = try PackedPrefillBatch.build(t.allocator, shape, &.{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &t0, .kv_base = 0, .kv_capacity = 64 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t1, .kv_base = 64, .kv_capacity = 64 },
    }, .{ .pad_to_shape = false });
    defer batch.deinit(t.allocator);
    try batch.validate();

    // Mutate lane 0 span past active_tokens and backing len (2 rows -> len 3): must return error, never panic.
    const saved_lane0 = batch.lanes[0];
    const saved_sr0 = batch.sample_rows[0];
    batch.lanes[0].token_len = 3;
    batch.lanes[0].sample_row = 2;
    batch.sample_rows[0] = 2;
    try t.expectError(error.InvalidDescriptor, batch.validate());
    batch.lanes[0] = saved_lane0;
    batch.sample_rows[0] = saved_sr0;
    try batch.validate();

    // Mutate lane 1 span to trigger u32 addition overflow on token_start + token_len against a max-width shape.
    var wide_batch = batch;
    wide_batch.shape = .{ .id = 9, .max_lanes = 2, .max_req_tokens = std.math.maxInt(u32), .packed_tokens = std.math.maxInt(u32) };
    const saved_lane1 = wide_batch.lanes[1];
    wide_batch.lanes[1].token_len = std.math.maxInt(u32);
    try t.expectError(error.InvalidDescriptor, wide_batch.validate());
    wide_batch.lanes[1] = saved_lane1;
    try batch.validate();

    // Mutate sample_row out of bounds before scatterFinalLogits: must return InvalidDescriptor, never panic.
    const logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var out0: [2]f32 = @splat(0.0);
    var out1: [2]f32 = @splat(0.0);
    var outs = [_]pack.LaneLogitOut{
        .{ .status = .ok, .logits = &out0 },
        .{ .status = .ok, .logits = &out1 },
    };
    batch.lanes[0].sample_row = 99;
    try t.expectError(error.InvalidDescriptor, batch.scatterFinalLogits(&logits, 2, .full_packed_rows, &outs));
    batch.lanes[0] = saved_lane0;
    try batch.scatterFinalLogits(&logits, 2, .full_packed_rows, &outs);
}
