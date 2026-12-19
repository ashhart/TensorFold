//! Adversarial unit, 1M RoPE ULP parity, refusal, and OOM tests for core(ling_route_ref).
const std = @import("std");
const ling = @import("root.zig");

const LING_1M_VL_JSON =
    \\{
    \\  "model_type": "bailing_moe_v3_vl",
    \\  "text_config": {
    \\    "vocab_size": 157184,
    \\    "hidden_size": 4096,
    \\    "num_hidden_layers": 72,
    \\    "first_k_dense_replace": 1,
    \\    "num_attention_heads": 32,
    \\    "num_key_value_heads": 4,
    \\    "head_dim": 128,
    \\    "num_experts": 256,
    \\    "num_experts_per_tok": 8,
    \\    "n_group": 8,
    \\    "topk_group": 4,
    \\    "routed_scaling_factor": 2.5,
    \\    "norm_topk_prob": true,
    \\    "moe_router_enable_expert_bias": true,
    \\    "num_shared_experts": 1,
    \\    "intermediate_size": 12288,
    \\    "moe_intermediate_size": 1536,
    \\    "max_position_embeddings": 1048576,
    \\    "num_nextn_predict_layers": 1,
    \\    "partial_rotary_factor": 0.5,
    \\    "rope_theta": 10000000,
    \\    "rope_parameters": {
    \\      "rope_type": "yarn",
    \\      "factor": 4.0,
    \\      "original_max_position_embeddings": 262144,
    \\      "beta_fast": 32.0,
    \\      "beta_slow": 1.0,
    \\      "mscale": 1.0,
    \\      "mscale_all_dim": 0.0
    \\    }
    \\  }
    \\}
;

const LING_FLAT_NTK_JSON =
    \\{
    \\  "model_type": "bailing_hybrid",
    \\  "vocab_size": 128000,
    \\  "hidden_size": 2048,
    \\  "num_hidden_layers": 32,
    \\  "first_k_dense_replace": 2,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 4,
    \\  "num_routed_experts": 128,
    \\  "num_experts_per_tok": 6,
    \\  "n_group": 8,
    \\  "topk_group": 4,
    \\  "routed_scaling_factor": 1.5,
    \\  "intermediate_size": 8192,
    \\  "max_position_embeddings": 524288,
    \\  "mtp_num_hidden_layers": 2,
    \\  "rope_theta": 1000000,
    \\  "rope_scaling": {
    \\    "type": "ntk",
    \\    "factor": 2.0,
    \\    "original_max_position_embeddings": 262144
    \\  }
    \\}
;

test "parseConfigJson admits valid Ling-3.2-Flash 1M VL and flat NTK configs with MTP detection" {
    const alloc = std.testing.allocator;
    const cfg = try ling.parseConfigJson(alloc, LING_1M_VL_JSON);

    try std.testing.expectEqual(ling.ModelType.bailing_moe_v3_vl, cfg.model_type);
    try std.testing.expectEqual(@as(u32, 72), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 1), cfg.first_k_dense_replace);
    try std.testing.expectEqual(@as(u32, 1), cfg.num_nextn_predict_layers);
    try std.testing.expect(cfg.hasMtp());
    try std.testing.expectEqual(@as(u32, 73), cfg.totalLayersWithMtp());
    try std.testing.expect(!cfg.isMoeLayer(0));
    try std.testing.expect(cfg.isMoeLayer(1));
    try std.testing.expect(cfg.isMoeLayer(72));
    try std.testing.expect(!cfg.isMtpLayer(71));
    try std.testing.expect(cfg.isMtpLayer(72));
    try std.testing.expectEqual(@as(u32, 71), cfg.moeLayerCount());
    try std.testing.expectEqual(@as(u32, 256), cfg.num_experts);
    try std.testing.expectEqual(@as(u32, 8), cfg.num_experts_per_tok);
    try std.testing.expectEqual(@as(u32, 32), cfg.groupSize());
    try std.testing.expectEqual(@as(f32, 2.5), cfg.routed_scaling_factor);
    try std.testing.expectEqual(@as(u32, 1_048_576), cfg.max_position_embeddings);
    try std.testing.expectEqual(ling.RopeScalingKind.yarn, cfg.rope.kind);
    try std.testing.expectEqual(@as(u32, 64), cfg.rope.rotary_dim);
    try std.testing.expectEqual(@as(u32, 262_144), cfg.rope.original_max_position_embeddings);

    const est = try ling.estimateKvResidency(cfg, .{
        .seq_len = 32_768,
        .batch_size = 2,
        .kv_elem_bytes = 2,
        .include_mtp_kv = true,
        .weight_bytes = 120 * 1024 * 1024 * 1024,
        .ram_budget_bytes = 256 * 1024 * 1024 * 1024,
    });
    try std.testing.expectEqual(@as(u32, 73), est.kv_layers);
    try std.testing.expectEqual(@as(u64, 2 * 4 * 128 * 2), est.bytes_per_token_per_layer);
    try std.testing.expectEqual(@as(u64, 73 * 2048), est.bytes_per_token_all_layers);
    try std.testing.expectEqual(@as(u64, 73 * 2048 * 32_768 * 2), est.total_kv_bytes);
    try std.testing.expect(est.fits_budget);

    const tight = try ling.estimateKvResidency(cfg, .{
        .seq_len = 1_048_576,
        .batch_size = 1,
        .kv_elem_bytes = 2,
        .include_mtp_kv = false,
        .ram_budget_bytes = 1024,
    });
    try std.testing.expectEqual(@as(u32, 72), tight.kv_layers);
    try std.testing.expect(!tight.fits_budget);

    const flat = try ling.parseConfigJson(alloc, LING_FLAT_NTK_JSON);
    try std.testing.expectEqual(ling.ModelType.bailing_hybrid, flat.model_type);
    try std.testing.expectEqual(@as(u32, 128), flat.head_dim);
    try std.testing.expectEqual(@as(u32, 128), flat.rope.rotary_dim);
    try std.testing.expectEqual(ling.RopeScalingKind.ntk, flat.rope.kind);
    try std.testing.expectEqual(@as(u32, 2), flat.num_nextn_predict_layers);
}

test "parseConfigJson and estimateKvResidency refuse malformed, null, negative, and overflow inputs" {
    const alloc = std.testing.allocator;
    const base_ok =
        \\{"model_type":"bailing_moe_v2","vocab_size":1024,"hidden_size":128,"num_hidden_layers":4,
        \\"num_attention_heads":4,"num_experts":8,"num_experts_per_tok":2,"n_group":2,"topk_group":1,
        \\"intermediate_size":256,"max_position_embeddings":4096,"rope_theta":10000}
    ;
    const valid = try ling.parseConfigJson(alloc, base_ok);
    try std.testing.expectEqual(@as(u32, 32), valid.head_dim);

    try std.testing.expectError(error.InvalidJson, ling.parseConfigJson(alloc, "{not-json"));
    try std.testing.expectError(error.RootNotObject, ling.parseConfigJson(alloc, "[1,2,3]"));
    try std.testing.expectError(
        error.UnsupportedModelType,
        ling.parseConfigJson(alloc, "{\"model_type\":\"llama\"}"),
    );
    try std.testing.expectError(
        error.MissingRequiredField,
        ling.parseConfigJson(alloc, "{\"model_type\":\"bailing_moe_v2\"}"),
    );
    try std.testing.expectError(
        error.InvalidFieldType,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":null,\"hidden_size\":128,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"intermediate_size\":256,\"max_position_embeddings\":4096,\"rope_theta\":10000}",
        ),
    );
    try std.testing.expectError(
        error.IntegerOverflow,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":1024,\"hidden_size\":128,\"num_hidden_layers\":-1,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"intermediate_size\":256,\"max_position_embeddings\":4096,\"rope_theta\":10000}",
        ),
    );
    try std.testing.expectError(
        error.IntegerOverflow,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":99999999999999999999,\"hidden_size\":128,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"intermediate_size\":256,\"max_position_embeddings\":4096,\"rope_theta\":10000}",
        ),
    );
    try std.testing.expectError(
        error.InvalidMoEConfig,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":1024,\"hidden_size\":128,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"n_group\":3,\"topk_group\":1,\"intermediate_size\":256,\"max_position_embeddings\":4096,\"rope_theta\":10000}",
        ),
    );
    try std.testing.expectError(
        error.InvalidMoEConfig,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":1024,\"hidden_size\":128,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"routed_scaling_factor\":0.0,\"intermediate_size\":256,\"max_position_embeddings\":4096,\"rope_theta\":10000}",
        ),
    );
    try std.testing.expectError(
        error.InvalidMoEConfig,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":1024,\"hidden_size\":128,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"intermediate_size\":131072,\"max_position_embeddings\":4096,\"rope_theta\":10000}",
        ),
    );
    try std.testing.expectError(
        error.BadRopeConfig,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":1024,\"hidden_size\":128,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"intermediate_size\":256,\"max_position_embeddings\":4096,\"rope_theta\":10000,\"rope_scaling\":\"yarn\"}",
        ),
    );
    try std.testing.expectError(
        error.UnsupportedRopeType,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":1024,\"hidden_size\":128,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"intermediate_size\":256,\"max_position_embeddings\":4096,\"rope_theta\":10000,\"rope_parameters\":{\"rope_type\":\"bogus\"}}",
        ),
    );
    try std.testing.expectError(
        error.InvalidRopeParameters,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":1024,\"hidden_size\":128,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"intermediate_size\":256,\"max_position_embeddings\":4096,\"rope_theta\":10000,\"partial_rotary_factor\":0.09375}",
        ),
    );
    try std.testing.expectError(
        error.InvalidMtpConfig,
        ling.parseConfigJson(
            alloc,
            "{\"model_type\":\"bailing_moe_v2\",\"vocab_size\":1024,\"hidden_size\":128,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_experts\":8,\"num_experts_per_tok\":2,\"intermediate_size\":256,\"max_position_embeddings\":4096,\"rope_theta\":10000,\"num_nextn_predict_layers\":17}",
        ),
    );

    try std.testing.expectError(
        error.InvalidResidencyRequest,
        ling.estimateKvResidency(valid, .{ .seq_len = 0, .batch_size = 1 }),
    );
    try std.testing.expectError(
        error.InvalidResidencyRequest,
        ling.estimateKvResidency(valid, .{ .seq_len = 4097, .batch_size = 1 }),
    );
    try std.testing.expectError(
        error.EstimateOverflow,
        ling.estimateKvResidency(valid, .{
            .seq_len = 4096,
            .batch_size = 1,
            .weight_bytes = std.math.maxInt(u64) - 8,
        }),
    );
    var synth = valid;
    synth.num_hidden_layers = std.math.maxInt(u32);
    synth.num_nextn_predict_layers = 1;
    try std.testing.expectError(
        error.EstimateOverflow,
        ling.estimateKvResidency(synth, .{ .seq_len = 1, .batch_size = 1, .include_mtp_kv = true }),
    );
}

test "routeSigmoidGroupedTopK enforces bias selection, group ties, lowest-ID ties, and scaling" {
    const spec = ling.RouterSpec{
        .num_experts = 16,
        .top_k = 4,
        .n_group = 4,
        .topk_group = 2,
        .routed_scaling_factor = 2.5,
        .norm_topk_prob = true,
    };

    var logits: [16]f32 = @splat(0.0);
    var bias: [16]f32 = @splat(0.0);
    logits[1] = 2.0;
    logits[2] = -2.0;
    bias[2] = 1.5;
    logits[9] = 2.0;
    bias[10] = 1.5;
    logits[10] = -2.0;

    var picks: [4]ling.ExpertPick = undefined;
    const rec = try ling.routeSigmoidGroupedTopK(spec, &logits, &bias, &picks);

    try std.testing.expectEqual(@as(u32, 4), rec.selected_count);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 2)), rec.kept_group_mask);
    try std.testing.expectEqual(@as(u32, 2), picks[0].expert_id);
    try std.testing.expectEqual(@as(u32, 10), picks[1].expert_id);
    try std.testing.expectEqual(@as(u32, 1), picks[2].expert_id);
    try std.testing.expectEqual(@as(u32, 9), picks[3].expert_id);
    try std.testing.expect(picks[2].weight > picks[0].weight);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), rec.scaled_weight_sum, 1e-5);

    const flat_tie_logits: [16]f32 = @splat(0.0);
    const flat_tie_bias: [16]f32 = @splat(0.0);
    const rec_tie = try ling.routeSigmoidGroupedTopK(spec, &flat_tie_logits, &flat_tie_bias, &picks);
    try std.testing.expectEqual(@as(u32, (1 << 0) | (1 << 1)), rec_tie.kept_group_mask);
    for (0..4) |i| {
        try std.testing.expectEqual(@as(u32, @intCast(i)), picks[i].expert_id);
        try std.testing.expectApproxEqAbs(@as(f32, 2.5 / 4.0), picks[i].weight, 1e-6);
    }

    var unnorm_spec = spec;
    unnorm_spec.norm_topk_prob = false;
    _ = try ling.routeSigmoidGroupedTopK(unnorm_spec, &flat_tie_logits, &flat_tie_bias, &picks);
    for (picks) |p| try std.testing.expectEqual(@as(f32, 1.25), p.weight);

    const cfg = try ling.parseConfigJson(std.testing.allocator, LING_1M_VL_JSON);
    const full_spec = ling.RouterSpec.fromConfig(cfg);
    var big_logits: [256]f32 = undefined;
    var big_bias: [256]f32 = undefined;
    for (0..256) |i| {
        big_logits[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.25;
        big_bias[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 11)) - 5)) * 0.05;
    }
    var big_picks: [8]ling.ExpertPick = undefined;
    const big_rec = try ling.routeSigmoidGroupedTopK(full_spec, &big_logits, &big_bias, &big_picks);
    try std.testing.expectEqual(@as(u32, 8), big_rec.selected_count);
    try std.testing.expectEqual(@as(u32, 4), @popCount(big_rec.kept_group_mask));
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), big_rec.scaled_weight_sum, 1e-5);
}

test "routeSigmoidGroupedTopK fails closed on NaN, Inf, zero weight norm, and bad spec" {
    const spec = ling.RouterSpec{
        .num_experts = 8,
        .top_k = 2,
        .n_group = 2,
        .topk_group = 1,
        .routed_scaling_factor = 1.0,
        .norm_topk_prob = true,
        .norm_eps = 0.0,
    };
    var logits: [8]f32 = @splat(0.5);
    var bias: [8]f32 = @splat(0.0);
    var picks: [2]ling.ExpertPick = undefined;

    logits[3] = std.math.nan(f32);
    try std.testing.expectError(
        error.NonFiniteInput,
        ling.routeSigmoidGroupedTopK(spec, &logits, &bias, &picks),
    );
    logits[3] = 0.5;
    bias[5] = std.math.inf(f32);
    try std.testing.expectError(
        error.NonFiniteInput,
        ling.routeSigmoidGroupedTopK(spec, &logits, &bias, &picks),
    );
    bias[5] = 0.0;

    const underflow_logits: [8]f32 = @splat(-1000.0);
    try std.testing.expectError(
        error.ZeroWeightNorm,
        ling.routeSigmoidGroupedTopK(spec, &underflow_logits, &bias, &picks),
    );
    try std.testing.expectError(
        error.LengthMismatch,
        ling.routeSigmoidGroupedTopK(spec, logits[0..7], &bias, &picks),
    );
    try std.testing.expectError(
        error.InvalidRouterSpec,
        ling.routeSigmoidGroupedTopK(.{
            .num_experts = 4,
            .top_k = 2,
            .n_group = 4,
            .topk_group = 2,
        }, logits[0..4], bias[0..4], &picks),
    );
}

test "1M partial-RoPE YaRN and NTK tables stay within <= 1 ULP of FP64 ground truth" {
    const alloc = std.testing.allocator;
    const cfg = try ling.parseConfigJson(alloc, LING_1M_VL_JSON);
    var yarn_tbl = try ling.buildRopeTable(alloc, cfg.rope, cfg.max_position_embeddings);
    defer yarn_tbl.deinit(alloc);

    const expected_mscale = 0.1 * @log(@as(f64, 4.0)) + 1.0;
    try std.testing.expectApproxEqAbs(expected_mscale, yarn_tbl.attention_factor_f64, 1e-15);
    try std.testing.expectEqual(@as(usize, 32), yarn_tbl.halfDim());

    const mscale_ratio = try ling.yarnMscale(4.0, 1.0, 0.7, null);
    try std.testing.expectApproxEqAbs(
        (0.1 * @log(@as(f64, 4.0)) + 1.0) / (0.07 * @log(@as(f64, 4.0)) + 1.0),
        mscale_ratio,
        1e-15,
    );
    try std.testing.expectEqual(@as(f64, 1.25), try ling.yarnMscale(4.0, 1.0, 0.0, 1.25));

    const ntk_sched = ling.RopeScheduleConfig{
        .kind = .ntk,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.5,
        .rotary_dim = 64,
        .factor = 4.0,
        .original_max_position_embeddings = 262_144,
    };
    var ntk_tbl = try ling.buildRopeTable(alloc, ntk_sched, 1_048_576);
    defer ntk_tbl.deinit(alloc);

    const def_sched = ling.RopeScheduleConfig{
        .kind = .default,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.5,
        .rotary_dim = 64,
        .factor = 1.0,
        .original_max_position_embeddings = 1_048_576,
    };
    var def_tbl = try ling.buildRopeTable(alloc, def_sched, 1_048_576);
    defer def_tbl.deinit(alloc);

    const tables = [_]*const ling.RopeTable{ &yarn_tbl, &ntk_tbl, &def_tbl };
    const positions = [_]u32{ 0, 1, 4096, 131_072, 262_144, 524_288, 1_048_576 };

    var cos64: [32]f64 = undefined;
    var sin64: [32]f64 = undefined;
    var cos32: [32]f32 = undefined;
    var sin32: [32]f32 = undefined;

    for (tables) |tbl| {
        for (tbl.inv_freq_f64, tbl.inv_freq_f32) |f64_v, f32_v| {
            try std.testing.expect(ling.ulpDistanceF32(f32_v, @floatCast(f64_v)) <= 1);
        }
        for (positions) |pos| {
            try tbl.evalCosSinF64(pos, &cos64, &sin64);
            try tbl.evalCosSinF32(pos, &cos32, &sin32);
            for (0..32) |k| {
                try std.testing.expect(ling.ulpDistanceF32(cos32[k], @floatCast(cos64[k])) <= 1);
                try std.testing.expect(ling.ulpDistanceF32(sin32[k], @floatCast(sin64[k])) <= 1);
            }
        }
    }

    try std.testing.expectError(
        error.PositionOutOfRange,
        yarn_tbl.evalCosSinF32(1_048_577, &cos32, &sin32),
    );
    try std.testing.expectError(
        error.LengthMismatch,
        yarn_tbl.evalCosSinF32(0, cos32[0..16], &sin32),
    );
}

test "parseConfigJson and buildRopeTable are OOM-safe with zero memory leaks" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            const cfg = try ling.parseConfigJson(alloc, LING_1M_VL_JSON);
            var tbl = try ling.buildRopeTable(alloc, cfg.rope, cfg.max_position_embeddings);
            defer tbl.deinit(alloc);
            var c32: [32]f32 = undefined;
            var s32: [32]f32 = undefined;
            try tbl.evalCosSinF32(1_048_576, &c32, &s32);
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Runner.run, .{});
}

test "ulpDistanceF32 crosses zero without a 1-ULP hole and YaRN clamps degenerate regimes cleanly" {
    const tiny: f32 = std.math.floatTrueMin(f32);
    try std.testing.expectEqual(@as(u32, 0), ling.ulpDistanceF32(0.0, -0.0));
    try std.testing.expectEqual(@as(u32, 1), ling.ulpDistanceF32(0.0, tiny));
    try std.testing.expectEqual(@as(u32, 1), ling.ulpDistanceF32(0.0, -tiny));
    try std.testing.expectEqual(@as(u32, 1), ling.ulpDistanceF32(-0.0, -tiny));
    try std.testing.expectEqual(@as(u32, 2), ling.ulpDistanceF32(-tiny, tiny));
    try std.testing.expectEqual(@as(u32, 1), ling.ulpDistanceF32(-1.0, std.math.nextAfter(f32, -1.0, 0.0)));

    const alloc = std.testing.allocator;
    // Regime A (corr_slow < 0): every dimension must be interpolated (inv_freq = 1 / (factor * base^(2k/dim))).
    var tbl_a = try ling.buildRopeTable(alloc, .{
        .kind = .yarn,
        .rope_theta = 10_000.0,
        .partial_rotary_factor = 1.0,
        .rotary_dim = 64,
        .factor = 4.0,
        .original_max_position_embeddings = 16,
        .beta_fast = 32.0,
        .beta_slow = 4.0,
    }, 64);
    defer tbl_a.deinit(alloc);
    for (tbl_a.inv_freq_f64, 0..) |got, k| {
        const exp = (2.0 * @as(f64, @floatFromInt(k))) / 64.0;
        const want = 1.0 / (4.0 * std.math.pow(f64, 10_000.0, exp));
        try std.testing.expectApproxEqAbs(want, got, 1e-15);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), tbl_a.inv_freq_f64[0], 1e-15);

    // Regime B (corr_fast > dim - 1): every dimension must be extrapolated (inv_freq = 1 / base^(2k/dim)).
    var tbl_b = try ling.buildRopeTable(alloc, .{
        .kind = .yarn,
        .rope_theta = 10.0,
        .partial_rotary_factor = 1.0,
        .rotary_dim = 64,
        .factor = 4.0,
        .original_max_position_embeddings = 131_072,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
    }, 524_288);
    defer tbl_b.deinit(alloc);
    for (tbl_b.inv_freq_f64, 0..) |got, k| {
        const exp = (2.0 * @as(f64, @floatFromInt(k))) / 64.0;
        const want = 1.0 / std.math.pow(f64, 10.0, exp);
        try std.testing.expectApproxEqAbs(want, got, 1e-15);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), tbl_b.inv_freq_f64[0], 1e-15);
}
