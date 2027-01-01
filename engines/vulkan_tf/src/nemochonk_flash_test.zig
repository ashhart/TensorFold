//! Host admission, sampling, SPIR-V structural, math parity, and VRAM guard tests for Mistral 5 / NemoChonk.
const std = @import("std");
const faults = @import("exact_accel_faults.zig");
const Mock = faults.Mock;
const nc_cfg = @import("nemochonk_config.zig");
const nc_state = @import("nemochonk_state.zig");
const nc_serve = @import("nemochonk_serve.zig");
const nc_cli = @import("nemochonk_cli.zig");
const nc_text = @import("nemochonk_text.zig");
const kwide = @import("nemochonk_kernels_wide.zig");
const knorm = @import("nemochonk_kernels_norm.zig");
const kgdp = @import("nemochonk_kernels_gdp.zig");
const kdsa = @import("nemochonk_kernels_dsa.zig");
const kdsa_mqa = @import("nemochonk_kernels_dsa_mqa.zig");
const kroute = @import("nemochonk_kernels_route.zig");
const kmxfp4 = @import("nemochonk_kernels_mxfp4.zig");
const kmxfp4_wmma = @import("nemochonk_kernels_mxfp4_wmma.zig");
const kdense_gemv = @import("nemochonk_kernels_dense_gemv.zig");

const flash422b_params =
    \\{
    \\  "dim": 5632, "n_layers": 92, "head_dim": 256, "hidden_dim": 22528,
    \\  "n_heads": 32, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
    \\  "max_position_embeddings": 262144,
    \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
    \\  "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
    \\  "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"activation": "softplus", "lower_bound": -20.0}},
    \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 7168, "num_shared_experts": 1, "expert_latent_dim": 1536, "shortcut_moe_pos1": true, "router_bias_space": "logit"},
    \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    \\  "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": true},
    \\  "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128}}
    \\}
;

const hybrid24b_params =
    \\{
    \\  "dim": 5120, "n_layers": 40, "head_dim": 256, "hidden_dim": 16384,
    \\  "n_heads": 24, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
    \\  "max_position_embeddings": 262144,
    \\  "hybrid_layer_pattern": "M-M-M-*-M-M-M-*-M-M-M-*-M-M-M-*-M-M-M-*-",
    \\  "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
    \\  "gdp": {"n_qk_heads": 32, "n_v_heads": 32, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"activation": "softplus", "lower_bound": -20.0}},
    \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6}
    \\}
;

fn validateSpirv(words: []const u32) !void {
    try std.testing.expect(words.len >= 5);
    try std.testing.expectEqual(@as(u32, 0x07230203), words[0]);
    try std.testing.expect(words[1] >= 0x00010500);
    try std.testing.expect(words[3] > 0);
    var pos: usize = 5;
    var has_cap = false;
    var has_entry = false;
    var has_fn = false;
    var has_fn_end = false;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos] & 0xFFFF);
        try std.testing.expect(wc >= 1);
        try std.testing.expect(pos + wc <= words.len);
        if (op == 17) has_cap = true;
        if (op == 15) has_entry = true;
        if (op == 54) has_fn = true;
        if (op == 56) has_fn_end = true;
        pos += wc;
    }
    try std.testing.expectEqual(words.len, pos);
    try std.testing.expect(has_cap and has_entry and has_fn and has_fn_end);
}

fn containsConstantWord(words: []const u32, target: u32) bool {
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos] & 0xFFFF);
        if (wc == 0 or pos + wc > words.len) return false;
        if (op == 43 and wc == 4 and words[pos + 3] == target) return true;
        pos += wc;
    }
    return false;
}

fn roundBf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return x;
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @bitCast(rounded & 0xFFFF0000);
}

fn refClampedRelu2(x: f32, clamp_scale: f32) f32 {
    if (!(x > 0.0)) return 0.0;
    const sc = @max(clamp_scale, 1e-6);
    const ratio = @min(x / sc, 15.0);
    const c = roundBf16(sc * std.math.tanh(ratio));
    return c * c;
}

fn refRouterTopk(
    logits: []const f32,
    biases: []const f32,
    topk: usize,
    routed_scale: f32,
    bias_on_logits: bool,
    out_ids: []u32,
    out_w: []f32,
) void {
    var used: [512]bool = @splat(false);
    var sum: f32 = 0.0;
    for (0..topk) |k| {
        var best_key: f32 = -std.math.inf(f32);
        var best_id: usize = 0;
        var best_sc: f32 = 0.0;
        for (logits, biases, 0..) |raw, b, id| {
            if (used[id]) continue;
            const sc = 1.0 / (1.0 + @exp(-raw));
            const key = (if (bias_on_logits) raw else sc) + b;
            if (key > best_key or (key == best_key and id < best_id)) {
                best_key = key;
                best_id = id;
                best_sc = sc;
            }
        }
        used[best_id] = true;
        out_ids[k] = @intCast(best_id);
        out_w[k] = best_sc;
        sum += best_sc;
    }
    const inv = if (sum > 0.0) routed_scale / sum else 0.0;
    for (0..topk) |k| out_w[k] *= inv;
}

test "nemochonk flash: admits Flash-422B-A24B and Hybrid-24B params.json with exact geometry" {
    const a = std.testing.allocator;
    try std.testing.expect(nc_cfg.isMistralLarge5Params(flash422b_params));
    const fc = try nc_cfg.parse(a, flash422b_params);
    try std.testing.expectEqual(@as(u32, 5632), fc.hidden);
    try std.testing.expectEqual(@as(u32, 92), fc.sublayers);
    try std.testing.expectEqual(@as(u32, 52), fc.num_blocks);
    try std.testing.expectEqual(@as(u32, 40), fc.num_gdp);
    try std.testing.expectEqual(@as(u32, 12), fc.num_dsa);
    try std.testing.expectEqual(@as(u32, 36), fc.num_moe);
    try std.testing.expectEqual(@as(u32, 4), fc.num_dense_ffn);
    try std.testing.expectEqual(@as(u32, 40), fc.gdp_heads);
    try std.testing.expectEqual(@as(u32, 32), fc.attn_heads);
    try std.testing.expectEqual(@as(u32, 8), fc.ix_heads);
    try std.testing.expectEqual(@as(u32, 1536), fc.latent);
    try std.testing.expectEqual(@as(u32, 7168), fc.moe_inter);
    try std.testing.expectEqual(@as(u32, 22528), fc.dense_inter);
    try std.testing.expectEqual(@as(u32, 262144), fc.max_pos);
    try std.testing.expectEqual(@as(f32, -20.0), fc.gdp_decay_lower_bound);
    try std.testing.expect(fc.router_bias_on_logits);
    try std.testing.expect(fc.mtp != null);
    try std.testing.expect(!fc.mtp.?.shortcut_moe);
    try std.testing.expectEqual(@as(u32, 8), fc.mtp.?.dsa_n_heads);
    try std.testing.expectApproxEqAbs(@as(f32, 0.03125), fc.ixWeightScale(), 1e-6);
    try std.testing.expectEqual(@as(u32, 512), fc.prefillChunkRows());
    try std.testing.expectEqualStrings("Mistral-5-Flash-422B-A24B", fc.variantName());

    const hc = try nc_cfg.parse(a, hybrid24b_params);
    try std.testing.expectEqual(@as(u32, 5120), hc.hidden);
    try std.testing.expectEqual(@as(u32, 20), hc.num_blocks);
    try std.testing.expectEqual(@as(u32, 15), hc.num_gdp);
    try std.testing.expectEqual(@as(u32, 5), hc.num_dsa);
    try std.testing.expectEqual(@as(u32, 0), hc.num_moe);
    try std.testing.expectEqual(@as(u32, 20), hc.num_dense_ffn);
    try std.testing.expectEqual(@as(u32, 24), hc.attn_heads);
    try std.testing.expect(hc.mtp == null);
    try std.testing.expectEqualStrings("Mistral-5-Hybrid-24B", hc.variantName());
}

test "nemochonk flash: fails closed on unsupported activation, lossy quant, and bad geometry" {
    const a = std.testing.allocator;
    const swiglu_json =
        \\{"dim": 3072, "n_layers": 2, "head_dim": 256, "hidden_dim": 12288,
        \\"n_heads": 16, "n_kv_heads": 1, "vocab_size": 262144, "activation": "swiglu",
        \\"hybrid_layer_pattern": "M-",
        \\"gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3}}
    ;
    try std.testing.expectError(error.UnsupportedNemochonkActivation, nc_cfg.parse(a, swiglu_json));

    const awq_json =
        \\{"dim": 3072, "n_layers": 2, "head_dim": 256, "hidden_dim": 12288,
        \\"n_heads": 16, "n_kv_heads": 1, "vocab_size": 262144,
        \\"quantization_config": {"quant_method": "awq"},
        \\"hybrid_layer_pattern": "M-",
        \\"gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3}}
    ;
    try std.testing.expectError(error.UnsupportedNemochonkQuant, nc_cfg.parse(a, awq_json));

    const mxfp4_json =
        \\{"dim": 3072, "n_layers": 2, "head_dim": 256, "hidden_dim": 12288,
        \\"n_heads": 16, "n_kv_heads": 1, "vocab_size": 262144,
        \\"quantization_config": {"quant_method": "mxfp4"},
        \\"hybrid_layer_pattern": "M-",
        \\"gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3}}
    ;
    _ = try nc_cfg.parse(a, mxfp4_json);

    const bad_bias_space =
        \\{"dim": 3072, "n_layers": 2, "head_dim": 256, "hidden_dim": 12288,
        \\"n_heads": 16, "n_kv_heads": 1, "vocab_size": 262144,
        \\"hybrid_layer_pattern": "ME",
        \\"gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\"moe": {"num_experts": 512, "num_experts_per_tok": 10, "expert_hidden_dim": 4096, "expert_latent_dim": 768, "router_bias_space": "softmax"}}
    ;
    try std.testing.expectError(error.BadNemochonkConfig, nc_cfg.parse(a, bad_bias_space));

    const wide_dim_oob =
        \\{"dim": 8200, "n_layers": 2, "head_dim": 256, "hidden_dim": 12288,
        \\"n_heads": 16, "n_kv_heads": 1, "vocab_size": 262144,
        \\"hybrid_layer_pattern": "M-",
        \\"gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3}}
    ;
    try std.testing.expectError(error.BadNemochonkConfig, nc_cfg.parse(a, wide_dim_oob));

    const ix_heads_oob =
        \\{"dim": 3072, "n_layers": 2, "head_dim": 256, "hidden_dim": 12288,
        \\"n_heads": 16, "n_kv_heads": 1, "vocab_size": 262144,
        \\"hybrid_layer_pattern": "*-",
        \\"gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\"dsa": {"topk": 2048, "n_heads": 16, "head_dim": 128}}
    ;
    try std.testing.expectError(error.BadNemochonkConfig, nc_cfg.parse(a, ix_heads_oob));
}

test "nemochonk flash: fail-closed VRAM and context fit guard" {
    const a = std.testing.allocator;
    const fc = try nc_cfg.parse(a, flash422b_params);
    const gib: u64 = 1024 * 1024 * 1024;

    try std.testing.expectError(error.ContextTooLarge, fc.checkVramBudget(0, true, .{ .device_local_bytes = 512 * gib }));
    try std.testing.expectError(error.ContextTooLarge, fc.checkVramBudget(fc.max_pos + 1, true, .{ .device_local_bytes = 512 * gib }));
    try std.testing.expectError(error.InsufficientVram, fc.checkVramBudget(8192, true, .{ .device_local_bytes = 24 * gib }));
    try std.testing.expectError(error.InsufficientVram, fc.checkVramBudget(262144, true, .{ .device_local_bytes = 128 * gib }));

    const need_flash = try fc.checkVramBudget(262144, true, .{ .device_local_bytes = 512 * gib });
    try std.testing.expect(need_flash > 200 * gib);
    try std.testing.expect(need_flash < 350 * gib);

    const hc = try nc_cfg.parse(a, hybrid24b_params);
    try std.testing.expectError(error.InsufficientVram, hc.checkVramBudget(8192, false, .{ .device_local_bytes = 8 * gib }));
    const need_24b = try hc.checkVramBudget(262144, false, .{ .device_local_bytes = 96 * gib });
    try std.testing.expect(need_24b > 12 * gib);
    try std.testing.expect(need_24b < 96 * gib);
}

test "nemochonk flash: official Mistral 5 sampling defaults and explicit override precedence" {
    const a = std.testing.allocator;
    var empty_parsed = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
    defer empty_parsed.deinit();
    const def_s = nc_serve.resolveSamplingParams(empty_parsed.value.object);
    try std.testing.expectEqual(@as(f32, 1.0), def_s.temperature);
    try std.testing.expectEqual(@as(f32, 1.0), def_s.top_p);
    try std.testing.expectEqual(@as(u32, 0), def_s.top_k);
    try std.testing.expectEqual(@as(f32, 0.005), def_s.min_p);

    var ov_parsed = try std.json.parseFromSlice(
        std.json.Value,
        a,
        "{\"temperature\":0.0,\"top_p\":0.9,\"top_k\":40,\"min_p\":0.0,\"seed\":99}",
        .{},
    );
    defer ov_parsed.deinit();
    const ov_s = nc_serve.resolveSamplingParams(ov_parsed.value.object);
    try std.testing.expectEqual(@as(f32, 0.0), ov_s.temperature);
    try std.testing.expectEqual(@as(f32, 0.9), ov_s.top_p);
    try std.testing.expectEqual(@as(u32, 40), ov_s.top_k);
    try std.testing.expectEqual(@as(f32, 0.0), ov_s.min_p);
    try std.testing.expectEqual(@as(u64, 99), ov_s.seed);

    const def_cli = try nc_cli.parseGenerateFlags(&.{});
    try std.testing.expectEqual(@as(f32, 1.0), def_cli.temp);
    try std.testing.expectEqual(@as(f32, 1.0), def_cli.top_p);
    try std.testing.expectEqual(@as(u32, 0), def_cli.top_k);
    try std.testing.expectEqual(@as(f32, 0.005), def_cli.min_p);

    const cli_args = [_][:0]const u8{ "--temp", "0", "--top-p", "0.85", "--top-k", "32", "--min-p", "0.02" };
    const ov_cli = try nc_cli.parseGenerateFlags(&cli_args);
    try std.testing.expectEqual(@as(f32, 0.0), ov_cli.temp);
    try std.testing.expectEqual(@as(f32, 0.85), ov_cli.top_p);
    try std.testing.expectEqual(@as(u32, 32), ov_cli.top_k);
    try std.testing.expectEqual(@as(f32, 0.02), ov_cli.min_p);
}

test "nemochonk flash: SPIR-V 1.5 structural validation of all Flash-422B upgraded shaders" {
    const a = std.testing.allocator;
    const mods = [_][]u32{
        try kwide.buildEmbedWide(a),
        try kwide.buildWideReadNorm(a),
        try kwide.buildWideWriteRead(a),
        try kwide.buildWideWrite(a),
        try knorm.buildAddRmsNorm(a),
        try knorm.buildLayerNorm(a),
        try knorm.buildMtpPrep(a),
        try knorm.buildDualRmsNorm(a),
        try kgdp.buildGdpDec(a),
        try kdsa.buildDsaKvIxWrite(a),
        try kdsa.buildDsaIxScores(a),
        try kdsa.buildDsaIxTopk(a),
        try kdsa.buildDsaKvCompact(a),
        try kdsa_mqa.buildDsaMqaDirect(a),
        try kdsa_mqa.buildDsaMqaAttend(a),
        try kdsa_mqa.buildDsaMqaMerge(a),
        try kroute.buildRouterTopk(a),
        try kmxfp4.buildXpW1R1(a),
        try kmxfp4.buildXpW2R1(a),
        try kmxfp4.buildXpCombineNormR1(a),
        try kmxfp4_wmma.buildXpCombineNorm(a),
        try kdense_gemv.buildDenseGemvR1(a, false),
    };
    defer for (mods) |w| a.free(w);
    for (mods) |w| try validateSpirv(w);

    // Confirm NaN-proof tanh input clamp constant (15.0f = 0x41700000) is emitted in Clamped-ReLU^2 shaders.
    try std.testing.expect(containsConstantWord(mods[17], @bitCast(@as(f32, 15.0))));
    try std.testing.expect(containsConstantWord(mods[21], @bitCast(@as(f32, 15.0))));
}

test "nemochonk flash: router_bias_space logit vs sigmoid, GDP decay floor, and NaN-proof Clamped-ReLU^2" {
    const logits = [_]f32{ 2.0, 0.2, -1.0, 0.5 };
    const biases = [_]f32{ -1.5, 0.6, 0.1, 0.0 };
    var ids_logit: [2]u32 = undefined;
    var w_logit: [2]f32 = undefined;
    var ids_sig: [2]u32 = undefined;
    var w_sig: [2]f32 = undefined;

    refRouterTopk(&logits, &biases, 2, 3.16, true, &ids_logit, &w_logit);
    refRouterTopk(&logits, &biases, 2, 3.16, false, &ids_sig, &w_sig);

    // Logit space picks [1, 0] (0.8 vs 0.5 tie-broken by id); sigmoid space picks [1, 3].
    try std.testing.expectEqual(@as(u32, 1), ids_logit[0]);
    try std.testing.expectEqual(@as(u32, 0), ids_logit[1]);
    try std.testing.expectEqual(@as(u32, 1), ids_sig[0]);
    try std.testing.expectEqual(@as(u32, 3), ids_sig[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16), w_logit[0] + w_logit[1], 1e-5);

    // Unbiased sigmoid weights for experts 1 and 0 must NOT include router_biases.
    const s1 = 1.0 / (1.0 + @exp(-logits[1]));
    const s0 = 1.0 / (1.0 + @exp(-logits[0]));
    const want_w0 = 3.16 * s1 / (s1 + s0);
    try std.testing.expectApproxEqAbs(want_w0, w_logit[0], 1e-6);

    // GDP log-decay floor: Flash-422B clamps at -20.0; Nano-95B leaves -50.0 unclamped.
    const raw_log_decay: f32 = -50.0;
    const flash_g = @exp(@max(raw_log_decay, @as(f32, -20.0)));
    const nano_g = @exp(@max(raw_log_decay, @as(f32, -1e30)));
    try std.testing.expectApproxEqAbs(@exp(@as(f32, -20.0)), flash_g, 1e-12);
    try std.testing.expect(flash_g > nano_g * 1e10);

    // NaN-proof Clamped-ReLU^2 on negative, mid-range, and extreme/infinite inputs.
    try std.testing.expectEqual(@as(f32, 0.0), refClampedRelu2(-4.0, 16.0));
    try std.testing.expectEqual(@as(f32, 0.0), refClampedRelu2(0.0, 16.0));
    const mid = refClampedRelu2(8.0, 16.0);
    try std.testing.expect(mid > 50.0 and mid < 60.0);
    for ([_]f32{ 1e6, 1e20, 1e38, std.math.inf(f32) }) |extreme| {
        const y = refClampedRelu2(extreme, 16.0);
        try std.testing.expect(std.math.isFinite(y));
        try std.testing.expectEqual(@as(f32, 256.0), y);
    }
}

test "nemochonk flash: dynamic 40-head Flash-422B and dense Hybrid-24B State and Scratch sizing" {
    const a = std.testing.allocator;
    var storage: [4096]u8 = @splat(0);
    var ctx = Mock.init(a, &storage);
    defer Mock.cleanup(&ctx) catch {};

    const fc = try nc_cfg.parse(a, flash422b_params);
    var st_f = try nc_state.State.init(a, &ctx, fc, 64, true);
    defer st_f.deinit();
    try std.testing.expectEqual(@as(usize, 40), st_f.gdp.len);
    try std.testing.expectEqual(@as(usize, 12), st_f.dsa.len);
    try std.testing.expect(st_f.mtp_dsa != null);
    try std.testing.expectEqual(@as(usize, 40 * 64 * 128 * 4), st_f.gdp[0].S.len);
    try std.testing.expectEqual(@as(usize, 64 * 1024), st_f.dsa[0].kv.len);

    var sc_f = try nc_state.Scratch.init(&ctx, &fc, 16, 64);
    defer sc_f.deinit();
    try std.testing.expectEqual(@as(usize, nc_state.TREE_STACK_SLOTS * 40 * 64 * 128 * 4), sc_f.gdp_tree_S.len);
    try std.testing.expectEqual(@as(usize, 16 * 32 * 16 * 258 * 4), sc_f.dsa_partial.len);
    try std.testing.expectEqual(@as(usize, 16 * 8 * 128 * 2), sc_f.ix_q.len);
    try std.testing.expectEqual(@as(usize, 16 * 1536 * 2), sc_f.lat_in.len);

    const hc = try nc_cfg.parse(a, hybrid24b_params);
    var st_h = try nc_state.State.init(a, &ctx, hc, 64, false);
    defer st_h.deinit();
    try std.testing.expectEqual(@as(usize, 15), st_h.gdp.len);
    try std.testing.expectEqual(@as(usize, 5), st_h.dsa.len);
    try std.testing.expect(st_h.mtp_dsa == null);
    try std.testing.expectEqual(@as(usize, 32 * 64 * 128 * 4), st_h.gdp[0].S.len);

    var sc_h = try nc_state.Scratch.init(&ctx, &hc, 16, 64);
    defer sc_h.deinit();
    try std.testing.expect(sc_h.total_bytes > 0);
    try std.testing.expectEqual(@as(usize, 0), sc_h.rlogits.len);
    try std.testing.expectEqual(@as(usize, 0), sc_h.xp_act.len);
    try std.testing.expectEqual(@as(usize, 0), sc_h.xp_out.len);
    try std.testing.expectEqual(@as(usize, 0), sc_h.lat_in.len);
    try std.testing.expectEqual(@as(usize, 0), sc_h.sh_act.len);
    try std.testing.expectEqual(@as(usize, 0), sc_h.mtp_cat.len);
}

test "nemochonk flash: inactive block extreme dims do not overflow or allocate unused scratch" {
    const a = std.testing.allocator;
    var storage: [4096]u8 = @splat(0);
    var ctx = Mock.init(a, &storage);
    defer Mock.cleanup(&ctx) catch {};

    const no_gdp_huge =
        "{\"dim\":3072,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":12288,\"n_heads\":16,\"n_kv_heads\":1," ++
        "\"vocab_size\":32768,\"hybrid_layer_pattern\":\"*-\"," ++
        "\"gdp\":{\"n_qk_heads\":50000000,\"n_v_heads\":50000000,\"qk_head_dim\":128,\"v_head_dim\":64}," ++
        "\"dsa\":{\"topk\":2048,\"n_heads\":4,\"head_dim\":128,\"norm_eps\":1e-6}}";
    const c_nogdp = try nc_cfg.parse(a, no_gdp_huge);
    _ = try c_nogdp.checkVramBudget(64, false, .{});
    var st_nogdp = try nc_state.State.init(a, &ctx, c_nogdp, 64, false);
    defer st_nogdp.deinit();
    var sc_nogdp = try nc_state.Scratch.init(&ctx, &c_nogdp, 16, 64);
    defer sc_nogdp.deinit();
    try std.testing.expectEqual(@as(usize, 0), sc_nogdp.qkvg.len);
    try std.testing.expectEqual(@as(usize, 0), sc_nogdp.gdp_y.len);
    try std.testing.expectEqual(@as(usize, 0), sc_nogdp.gdp_tree_S.len);

    const no_dsa_huge =
        "{\"dim\":3072,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":12288,\"n_heads\":50000000,\"n_kv_heads\":1," ++
        "\"vocab_size\":32768,\"hybrid_layer_pattern\":\"M-\"," ++
        "\"gdp\":{\"n_qk_heads\":24,\"n_v_heads\":24,\"qk_head_dim\":128,\"v_head_dim\":64}}";
    const c_nodsa = try nc_cfg.parse(a, no_dsa_huge);
    _ = try c_nodsa.checkVramBudget(64, false, .{});
    var st_nodsa = try nc_state.State.init(a, &ctx, c_nodsa, 64, false);
    defer st_nodsa.deinit();
    var sc_nodsa = try nc_state.Scratch.init(&ctx, &c_nodsa, 16, 64);
    defer sc_nodsa.deinit();
    try std.testing.expectEqual(@as(usize, 0), sc_nodsa.dsa_qkv.len);
    try std.testing.expectEqual(@as(usize, 0), sc_nodsa.dsa_y.len);
    try std.testing.expectEqual(@as(usize, 0), sc_nodsa.ix_scores.len);
    try std.testing.expectEqual(@as(usize, 0), sc_nodsa.dsa_partial.len);

    const no_moe_huge =
        "{\"dim\":3072,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":12288,\"n_heads\":16,\"n_kv_heads\":1," ++
        "\"vocab_size\":32768,\"hybrid_layer_pattern\":\"M-\"," ++
        "\"gdp\":{\"n_qk_heads\":24,\"n_v_heads\":24,\"qk_head_dim\":128,\"v_head_dim\":64}," ++
        "\"moe\":{\"num_experts\":512,\"num_experts_per_tok\":4000000000,\"expert_hidden_dim\":4000000000}}";
    const c_nomoe = try nc_cfg.parse(a, no_moe_huge);
    _ = try c_nomoe.checkVramBudget(64, false, .{});
    var sc_nomoe = try nc_state.Scratch.init(&ctx, &c_nomoe, 16, 64);
    defer sc_nomoe.deinit();
    try std.testing.expectEqual(@as(usize, 0), sc_nomoe.xp_act.len);
    try std.testing.expectEqual(@as(usize, 0), sc_nomoe.xp_out.len);
    try std.testing.expectEqual(@as(usize, 0), sc_nomoe.rlogits.len);
    try std.testing.expectEqual(@as(usize, 0), sc_nomoe.sh_act.len);

    const no_dense_huge =
        "{\"dim\":3072,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":4000000000,\"n_heads\":16,\"n_kv_heads\":1," ++
        "\"vocab_size\":32768,\"hybrid_layer_pattern\":\"ME\"," ++
        "\"gdp\":{\"n_qk_heads\":24,\"n_v_heads\":24,\"qk_head_dim\":128,\"v_head_dim\":64}," ++
        "\"moe\":{\"num_experts\":64,\"num_experts_per_tok\":4,\"expert_hidden_dim\":4096,\"expert_latent_dim\":768}}";
    const c_nodense = try nc_cfg.parse(a, no_dense_huge);
    _ = try c_nodense.checkVramBudget(64, false, .{});
    var sc_nodense = try nc_state.Scratch.init(&ctx, &c_nodense, 16, 64);
    defer sc_nodense.deinit();
    try std.testing.expectEqual(@as(usize, 0), sc_nodense.dense_act.len);
}

test "nemochonk nano: converted MXFP4 quantization and router bias guards" {
    const a = std.testing.allocator;
    const base =
        \\{"n_layers":2,"hybrid_layer_pattern":"ME","gdp":{},
    ;
    const fp8 =
        \\"quantization":{"qformat_weight":"fp8_e4m3"}
    ;
    const packed_prefix = base ++ "\"converted\":{\"PackMxfp4RoutedExperts\":true},";
    const unsupported = [_][]const u8{
        base ++ fp8 ++ "}",
        base ++ fp8 ++ ",\"converted\":true}",
        base ++ fp8 ++ ",\"converted\":{}}",
        base ++ fp8 ++ ",\"converted\":{\"PackMxfp4RoutedExperts\":false}}",
        base ++ fp8 ++ ",\"converted\":{\"PackMxfp4RoutedExperts\":\"true\"}}",
        packed_prefix ++ "\"quantization\":{\"quant_method\":\"fp8_e4m3\"}}",
        packed_prefix ++ "\"quantization\":{\"qformat_weight\":\"int4\"}}",
        packed_prefix ++ "\"quantization_config\":{\"qformat_weight\":\"fp8_e4m3\"}}",
        packed_prefix ++ "\"quantization\":{\"quant_method\":\"awq\",\"qformat_weight\":\"fp8_e4m3\"}}",
    };
    for (unsupported) |json| {
        try std.testing.expectError(error.UnsupportedNemochonkQuant, nc_cfg.parse(a, json));
    }

    const with_bias = packed_prefix ++ fp8 ++ ",\"moe\":{\"router_bias_space\":\"";
    inline for (.{ "score", "sigmoid", "prob", "logit" }) |space| {
        const c = try nc_cfg.parse(a, with_bias ++ space ++ "\"}}");
        try std.testing.expectEqual(std.mem.eql(u8, space, "logit"), c.router_bias_on_logits);
    }
    try std.testing.expectError(error.BadNemochonkConfig, nc_cfg.parse(a, with_bias ++ "unknown\"}}"));
}

test "nemochonk flash: rejects WMMA K % 64 != 0, mismatched mtp.dsa, and opaque quantization_config" {
    const a = std.testing.allocator;
    const base_m = "{\"dim\":3072,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":12288,\"n_heads\":16,\"n_kv_heads\":1,\"vocab_size\":32768,\"hybrid_layer_pattern\":\"M-\",\"gdp\":{\"n_qk_heads\":24,\"n_v_heads\":24},";
    const base_me = "{\"dim\":3072,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":12288,\"n_heads\":16,\"n_kv_heads\":1,\"vocab_size\":32768,\"hybrid_layer_pattern\":\"ME\",\"gdp\":{\"n_qk_heads\":24,\"n_v_heads\":24},";
    const base_mtp = "{\"dim\":3072,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":12288,\"n_heads\":16,\"n_kv_heads\":1,\"vocab_size\":32768,\"hybrid_layer_pattern\":\"*E\",\"gdp\":{\"n_qk_heads\":24,\"n_v_heads\":24},\"dsa\":{\"topk\":2048,\"n_heads\":8,\"head_dim\":128,\"norm_eps\":1e-6},";

    const bad_wmma_cases = [_][]const u8{
        "{\"dim\":3080,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":12288,\"n_heads\":16,\"n_kv_heads\":1,\"vocab_size\":32768,\"hybrid_layer_pattern\":\"M-\",\"gdp\":{\"n_qk_heads\":24,\"n_v_heads\":24}}",
        "{\"dim\":3072,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":12296,\"n_heads\":16,\"n_kv_heads\":1,\"vocab_size\":32768,\"hybrid_layer_pattern\":\"M-\",\"gdp\":{\"n_qk_heads\":24,\"n_v_heads\":24}}",
        base_me ++ "\"moe\":{\"num_experts\":64,\"num_experts_per_tok\":4,\"expert_hidden_dim\":4096,\"expert_latent_dim\":736}}",
        base_me ++ "\"moe\":{\"num_experts\":64,\"num_experts_per_tok\":4,\"expert_hidden_dim\":4128,\"expert_latent_dim\":768}}",
    };
    for (bad_wmma_cases) |case_json| {
        try std.testing.expectError(error.BadNemochonkConfig, nc_cfg.parse(a, case_json));
    }

    const bad_mtp_cases = [_][]const u8{
        base_mtp ++ "\"mtp\":{\"n_layers\":1,\"is_moe\":true,\"dsa\":{\"topk\":2048,\"n_heads\":4,\"head_dim\":128}}}",
        base_mtp ++ "\"mtp\":{\"n_layers\":1,\"is_moe\":true,\"dsa\":{\"topk\":2048,\"n_heads\":8,\"head_dim\":64}}}",
        base_mtp ++ "\"mtp\":{\"n_layers\":1,\"is_moe\":true,\"dsa\":{\"topk\":1024,\"n_heads\":8,\"head_dim\":128}}}",
        base_mtp ++ "\"mtp\":{\"n_layers\":1,\"is_moe\":true,\"dsa\":{\"norm_eps\":1e-5}}}",
        base_mtp ++ "\"mtp\":{\"n_layers\":1,\"is_moe\":true,\"dsa\":{\"norm_eps\":0.0}}}",
    };
    for (bad_mtp_cases) |case_json| {
        try std.testing.expectError(error.BadNemochonkConfig, nc_cfg.parse(a, case_json));
    }

    const bad_quant_cases = [_][]const u8{
        base_m ++ "\"quantization_config\":{\"bits\":4,\"group_size\":128}}",
        base_m ++ "\"quantization_config\":{\"quant_method\":null,\"bits\":4}}",
        base_m ++ "\"quantization_config\":{\"quant_method\":\"mxfp4\",\"qformat_weight\":\"int4\"}}",
    };
    for (bad_quant_cases) |case_json| {
        try std.testing.expectError(error.UnsupportedNemochonkQuant, nc_cfg.parse(a, case_json));
    }
    _ = try nc_cfg.parse(a, base_m ++ "\"quantization_config\":{}}");
    _ = try nc_cfg.parse(a, base_m ++ "\"quantization_config\":null}");
}

test "nemochonk flash: tool-call history serializes nested objects, arrays, strings, and whitespace" {
    const a = std.testing.allocator;
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(a);
    try j.appendSlice(a, "{\"config\":{\"default_num_special_tokens\":16,\"default_vocab_size\":272},\"special_tokens\":[");
    const specs = [_][]const u8{
        "<unk>",          "<s>",             "</s>",             "[INST]",
        "[/INST]",        "[TOOL_CALLS]",    "[ARGS]",           "[CALL_ID]",
        "[TOOL_RESULTS]", "[TOOL_CONTENT]",  "[/TOOL_RESULTS]",  "[THINK]",
        "[/THINK]",       "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]",
    };
    for (specs, 0..) |s, idx| {
        if (idx > 0) try j.append(a, ',');
        var buf: [96]u8 = undefined;
        const row = std.fmt.bufPrint(&buf, "{{\"rank\":{d},\"token_str\":\"{s}\",\"is_control\":true}}", .{ idx, s }) catch unreachable;
        try j.appendSlice(a, row);
    }
    try j.appendSlice(a, "],\"vocab\":[");
    var b64: [4]u8 = undefined;
    for (0..256) |b| {
        if (b > 0) try j.append(a, ',');
        const single = [_]u8{@intCast(b)};
        const enc = std.base64.standard.Encoder.encode(&b64, &single);
        var buf: [64]u8 = undefined;
        const row = std.fmt.bufPrint(&buf, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, enc }) catch unreachable;
        try j.appendSlice(a, row);
    }
    try j.appendSlice(a, "]}");
    var nt = nc_text.NemochonkTokenizer{ .a = a, .tok = try nc_text.Tekken.parse(a, j.items) };
    defer nt.deinit();

    const body =
        \\{"messages":[
        \\{"role":"user","content":"run"},
        \\{"role":"assistant","content":"","tool_calls":[
        \\{"id":"t1","type":"function","function":{"name":"query","arguments":{"filter":{"tags":["a","b"]},"limit":5}}},
        \\{"id":"t2","type":"function","function":{"name":"raw","arguments":"{\"ok\":true}"}},
        \\{"id":"t3","type":"function","function":{"name":"blank","arguments":" \t\n "}}
        \\]},
        \\{"role":"tool","content":"done"}
        \\]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();

    const ids = try nt.encodeChatRequest(a, parsed.value.object, false);
    defer a.free(ids);
    const rendered = try nt.decode(a, ids);
    defer a.free(rendered);

    const want =
        "run" ++
        "[TOOL_CALLS]query[ARGS]{\"filter\":{\"tags\":[\"a\",\"b\"]},\"limit\":5}" ++
        "[TOOL_CALLS]raw[ARGS]{\"ok\":true}" ++
        "[TOOL_CALLS]blank[ARGS]{}" ++
        "done";
    try std.testing.expectEqualStrings(want, rendered);
}
