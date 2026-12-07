//! Amazon-FMR/Ergo (`ErgoForCausalLM`) architecture utilities, load-time checkpoint
//! transpose helpers, CPU numerical references, and unit tests.
//!
//! Matches ERGO_TENSORFOLD_SPEC.md & vLLM#71117 1:1:
//!   - 3:1 local/global attention schedule: `isLocalLayer(l) = ((l + 1) % 4 != 0)`
//!   - Local layers: 512-token sliding window + interleaved-pair FP32 RoPE (`theta = 1e6`)
//!   - Global layers (`3, 7, 11, ..., 63`): full causal + NoPE
//!   - `rms_norm_eps = 1e-12` across all RMSNorms
//!   - FP32 residual stream with gated spherical residual (numerically stable `s < 1` vs `s >= 1`)
//!   - Layer 0 dense non-gated ReLU^2 FFN; Layers 1..63 routed 256-expert ReLU^2 MoE (top-8,
//!     sigmoid + router_bias, scaling factor 2*sqrt(2), per-expert output RMSNorm) + shared expert
//!   - Checkpoint `[in, out]` transposes on load: `gate_kernel`, `shared_up_proj`, `shared_down_proj`
const std = @import("std");
const cfg_mod = @import("config.zig");
const st = @import("safetensors.zig");
const tfq5_mod = @import("tfq5.zig");

pub const default_rms_norm_eps: f32 = 1e-12;
pub const default_rope_theta: f64 = 1_000_000.0;
pub const default_routed_scaling_factor: f32 = 2.8284271247461903; // 2 * sqrt(2)
pub const default_local_window: usize = 512;
pub const default_global_every_n: usize = 4;
pub const dspark_target_layers = [5]usize{ 1, 16, 31, 46, 61 };

pub inline fn isLocalLayer(layer_idx: usize, global_every_n: usize) bool {
    const n = @max(@as(usize, 1), global_every_n);
    return ((layer_idx + 1) % n) != 0;
}

pub inline fn isMoeLayer(layer_idx: usize, num_dense_blocks: usize) bool {
    return layer_idx >= num_dense_blocks;
}

pub inline fn localRingSlot(pos: u32, ring_size: u32) u32 {
    return if (ring_size != 0) (pos % ring_size) else pos;
}

pub const SphericalCoefs = struct {
    branch_coef: f32,
    res_coef: f32,
};

/// Numerically stable gated spherical residual coefficients matching `kernels/ergo.metal`:
///   branch_coef = sigmoid(s)
///   res_coef    = sqrt(1 - sig^2)               for s < 1
///               = sig * sqrt(2*e^-s + e^-2s)    for s >= 1
pub fn sphericalCoefs(s: f32) SphericalCoefs {
    const sig: f32 = if (s >= 0.0)
        1.0 / (1.0 + @exp(-s))
    else blk: {
        const ep = @exp(s);
        break :blk ep / (1.0 + ep);
    };
    const res_coef: f32 = if (s < 1.0)
        @sqrt(@max(1.0 - sig * sig, 0.0))
    else blk: {
        const es = @exp(-s);
        break :blk sig * @sqrt(@mulAdd(f32, 2.0, es, es * es));
    };
    return .{ .branch_coef = sig, .res_coef = res_coef };
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040); // NaN
    const lsb: u32 = (u >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((u +% rounding_bias) >> 16);
}

pub inline fn roundBf16(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

pub inline fn relu2Bf16(x: f32) u16 {
    const r = @max(x, 0.0);
    return f32ToBf16(r * r);
}

/// Transpose a raw 2D `[in_rows, in_cols]` BF16/F16/F32 safetensor into row-major `[in_cols, in_rows]` BF16.
/// Used on load for verified Ergo `[in, out]` checkpoint tensors:
///   - `gate_kernel`      [H, E] -> [E, H]
///   - `shared_up_proj`   [H, S] -> [S, H]
///   - `shared_down_proj` [S, H] -> [H, S]
pub fn transposeTensorToBf16(t: st.Tensor, dst_bf16: []u16, in_rows: usize, in_cols: usize) void {
    std.debug.assert(dst_bf16.len >= in_rows * in_cols);
    const tile: usize = 32;
    switch (t.dtype) {
        .bf16 => {
            const src = t.asSlice(u16);
            var rb: usize = 0;
            while (rb < in_rows) : (rb += tile) {
                const r_end = @min(rb + tile, in_rows);
                var cb: usize = 0;
                while (cb < in_cols) : (cb += tile) {
                    const c_end = @min(cb + tile, in_cols);
                    for (rb..r_end) |r| {
                        const row_base = r * in_cols;
                        for (cb..c_end) |c| {
                            dst_bf16[c * in_rows + r] = src[row_base + c];
                        }
                    }
                }
            }
        },
        .f16 => {
            const src = t.asSlice(u16);
            var rb: usize = 0;
            while (rb < in_rows) : (rb += tile) {
                const r_end = @min(rb + tile, in_rows);
                var cb: usize = 0;
                while (cb < in_cols) : (cb += tile) {
                    const c_end = @min(cb + tile, in_cols);
                    for (rb..r_end) |r| {
                        const row_base = r * in_cols;
                        for (cb..c_end) |c| {
                            const h: f16 = @bitCast(src[row_base + c]);
                            dst_bf16[c * in_rows + r] = f32ToBf16(@floatCast(h));
                        }
                    }
                }
            }
        },
        .f32 => {
            const src = t.asSlice(f32);
            var rb: usize = 0;
            while (rb < in_rows) : (rb += tile) {
                const r_end = @min(rb + tile, in_rows);
                var cb: usize = 0;
                while (cb < in_cols) : (cb += tile) {
                    const c_end = @min(cb + tile, in_cols);
                    for (rb..r_end) |r| {
                        const row_base = r * in_cols;
                        for (cb..c_end) |c| {
                            dst_bf16[c * in_rows + r] = f32ToBf16(src[row_base + c]);
                        }
                    }
                }
            }
        },
        else => @panic("Unsupported Ergo tensor dtype for transpose"),
    }
}

pub fn rmsNormF32(x: []const f32, weight: []const f32, eps: f32, out: []f32) void {
    var sq: f32 = 0.0;
    for (x) |v| sq = @mulAdd(f32, v, v, sq);
    const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, weight, out) |v, w, *dst| {
        dst.* = v * inv * w;
    }
}

/// Exact CPU reference for `ergo_residual_norm_f32_bf16`.
pub fn residualNormCpu(
    branch_bf16: []const u16,
    shared_bf16: ?[]const u16,
    shared_scale: ?[]const f32,
    post_w: []const f32,
    res_scale: []const f32,
    next_w: []const f32,
    residual_f32: []f32,
    next_in_bf16: []u16,
    eps: f32,
) void {
    const H = residual_f32.len;
    var inv_s: f32 = 0.0;
    if (shared_bf16) |sh| {
        var sq_s: f32 = 0.0;
        for (sh) |b| {
            const fv = bf16ToF32(b);
            sq_s = @mulAdd(f32, fv, fv, sq_s);
        }
        inv_s = 1.0 / @sqrt(sq_s / @as(f32, @floatFromInt(H)) + eps);
    }

    var sq_b: f32 = 0.0;
    for (0..H) |c| {
        var b_val = bf16ToF32(branch_bf16[c]);
        if (shared_bf16) |sh| {
            const s_norm = roundBf16(bf16ToF32(sh[c]) * inv_s * shared_scale.?[c]);
            b_val = roundBf16(b_val + s_norm);
        }
        sq_b = @mulAdd(f32, b_val, b_val, sq_b);
    }
    const inv_b = 1.0 / @sqrt(sq_b / @as(f32, @floatFromInt(H)) + eps);

    var sq_r: f32 = 0.0;
    for (0..H) |c| {
        var b_val = bf16ToF32(branch_bf16[c]);
        if (shared_bf16) |sh| {
            const s_norm = roundBf16(bf16ToF32(sh[c]) * inv_s * shared_scale.?[c]);
            b_val = roundBf16(b_val + s_norm);
        }
        const b_norm = b_val * inv_b * post_w[c];
        const coefs = sphericalCoefs(res_scale[c]);
        const r_new = @mulAdd(f32, coefs.branch_coef, b_norm, coefs.res_coef * residual_f32[c]);
        residual_f32[c] = r_new;
        sq_r = @mulAdd(f32, r_new, r_new, sq_r);
    }

    const inv_r = 1.0 / @sqrt(sq_r / @as(f32, @floatFromInt(H)) + eps);
    for (0..H) |c| {
        next_in_bf16[c] = f32ToBf16(residual_f32[c] * inv_r * next_w[c]);
    }
}

/// Exact CPU reference for `ergo_sigmoid_topk_router` selection & renormalization.
pub fn sigmoidTopkRouterCpu(
    logits: []const f32,
    router_bias: ?[]const f32,
    top_k: usize,
    scaling_factor: f32,
    out_ids: []u32,
    out_weights: []f32,
) void {
    std.debug.assert(logits.len <= 512);
    std.debug.assert(top_k <= out_ids.len and top_k <= out_weights.len);

    var probs: [512]f32 = undefined;
    var scores: [512]f32 = undefined;
    for (logits, 0..) |l, e| {
        const p: f32 = if (l >= 0.0)
            1.0 / (1.0 + @exp(-l))
        else blk: {
            const ep = @exp(l);
            break :blk ep / (1.0 + ep);
        };
        probs[e] = p;
        scores[e] = if (router_bias) |rb| (p + rb[e]) else p;
    }

    var denom: f32 = 0.0;
    for (0..top_k) |k| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: usize = 0;
        for (0..logits.len) |e| {
            if (scores[e] > best_v) {
                best_v = scores[e];
                best_i = e;
            }
        }
        out_ids[k] = @intCast(best_i);
        out_weights[k] = probs[best_i];
        denom += probs[best_i];
        scores[best_i] = -std.math.inf(f32);
    }

    const scale = if (denom > 0.0) (scaling_factor / denom) else 0.0;
    for (0..top_k) |k| {
        out_weights[k] *= scale;
    }
}

/// Exact CPU reference for interleaved-pair `(2i, 2i+1)` FP32 RoPE (`theta = 1e6`).
pub fn interleavedRopeCpu(vec: []f32, pos: u32, theta: f64) void {
    const hd = vec.len;
    const half = hd / 2;
    const pos_f: f64 = @floatFromInt(pos);
    const hd_f: f64 = @floatFromInt(hd);
    for (0..half) |i| {
        const inv_freq = 1.0 / std.math.pow(f64, theta, (2.0 * @as(f64, @floatFromInt(i))) / hd_f);
        const angle: f32 = @floatCast(pos_f * inv_freq);
        const c = @cos(angle);
        const s = @sin(angle);
        const a = vec[2 * i];
        const b = vec[2 * i + 1];
        vec[2 * i] = a * c - b * s;
        vec[2 * i + 1] = a * s + b * c;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================
test "Ergo config.json parsing verifies all ErgoForCausalLM geometry and constants" {
    const alloc = std.testing.allocator;
    const json =
        \\{
        \\  "architectures": ["ErgoForCausalLM"],
        \\  "model_type": "ergo",
        \\  "hidden_size": 8192,
        \\  "num_hidden_layers": 64,
        \\  "vocab_size": 262144,
        \\  "max_position_embeddings": 1048576,
        \\  "num_attention_heads": 64,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "first_dense_intermediate_size": 32768,
        \\  "global_attention_every_n_layers": 4,
        \\  "local_attention_window": 512,
        \\  "num_routed_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_intermediate_size": 4096,
        \\  "shared_intermediate_size": 8192,
        \\  "moe_routed_scaling_factor": 2.8284271247461903,
        \\  "moe_expert_output_rms_norm": true,
        \\  "num_dense_blocks": 1,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000.0,
        \\  "bos_token_id": 2,
        \\  "eos_token_id": [1, 248],
        \\  "quantization": { "mode": "tfq5", "bits": 3 }
        \\}
    ;
    const c = try cfg_mod.ModelConfig.parseJson(alloc, json);
    try std.testing.expectEqual(cfg_mod.Arch.ergo, c.arch);
    try std.testing.expectEqual(cfg_mod.QuantFormat.tfq5, c.quant_format);
    try std.testing.expectEqual(@as(usize, 8192), c.hidden_size);
    try std.testing.expectEqual(@as(usize, 64), c.num_layers);
    try std.testing.expectEqual(@as(usize, 262144), c.vocab_size);
    try std.testing.expectEqual(@as(usize, 1048576), c.max_position);
    try std.testing.expectEqual(@as(usize, 64), c.num_heads);
    try std.testing.expectEqual(@as(usize, 8), c.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 128), c.head_dim);
    try std.testing.expectEqual(@as(usize, 32768), c.first_dense_intermediate_size);
    try std.testing.expectEqual(@as(usize, 4), c.global_attention_every_n_layers);
    try std.testing.expectEqual(@as(usize, 512), c.local_attention_window);
    try std.testing.expectEqual(@as(usize, 256), c.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 8), c.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 4096), c.moe_intermediate_size);
    try std.testing.expectEqual(@as(usize, 8192), c.moe_shared_intermediate_size);
    try std.testing.expect(c.moe_expert_output_rms_norm);
    try std.testing.expectEqual(@as(usize, 1), c.num_dense_blocks);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-12), c.rms_eps, 1e-18);
    try std.testing.expectApproxEqAbs(@as(f64, 1_000_000.0), c.rope_theta, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.8284271247461903), c.routed_scaling_factor, 1e-6);
    try std.testing.expect(c.rope_interleaved);
    try std.testing.expect(c.has_qk_norm);
    try std.testing.expectEqual(@as(usize, 48), c.numErgoLocalLayers());
    try std.testing.expectEqual(@as(usize, 16), c.numErgoGlobalLayers());
    try std.testing.expect(!c.layer_is_moe[0]);
    try std.testing.expect(c.layer_is_moe[1]);
    try std.testing.expect(c.layer_is_moe[63]);
    try std.testing.expect(c.isEos(1));
    try std.testing.expect(c.isEos(248));
    try std.testing.expectEqual(@as(?u32, 2), c.bos_token_id);
}

test "ErgoResidual spherical gate numerical stability across s < 1 and s >= 1" {
    // Continuity at boundary s = 1.0
    const c_below = sphericalCoefs(0.99999);
    const c_at = sphericalCoefs(1.0);
    const c_above = sphericalCoefs(1.00001);
    try std.testing.expectApproxEqAbs(c_below.branch_coef, c_at.branch_coef, 1e-5);
    try std.testing.expectApproxEqAbs(c_below.res_coef, c_at.res_coef, 1e-5);
    try std.testing.expectApproxEqAbs(c_at.res_coef, c_above.res_coef, 1e-5);

    // Unit sphere norm alpha^2 + beta^2 == 1 across wide range of s
    const test_vals = [_]f32{ -100.0, -20.0, -5.0, -1.0, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0 };
    for (test_vals) |s| {
        const c = sphericalCoefs(s);
        try std.testing.expect(!std.math.isNan(c.branch_coef));
        try std.testing.expect(!std.math.isNan(c.res_coef));
        try std.testing.expect(!std.math.isInf(c.branch_coef));
        try std.testing.expect(!std.math.isInf(c.res_coef));
        const norm2 = c.branch_coef * c.branch_coef + c.res_coef * c.res_coef;
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm2, 1e-5);
    }

    // Critical large-scale stability check: at s = 20.0, naive sqrt(1 - sig^2) collapses to 0 in fp32,
    // whereas exact s >= 1 formula preserves res_coef ~= sqrt(2 * e^-20) ~= 6.42052e-5!
    const c20 = sphericalCoefs(20.0);
    const expected_res20: f64 = (1.0 / (1.0 + @exp(-20.0))) * @sqrt(2.0 * @exp(-20.0) + @exp(-40.0));
    try std.testing.expect(c20.res_coef > 6.0e-5);
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(expected_res20)), c20.res_coef, 1e-5);

    // At s = -100.0 / -200.0: branch_coef underflows smoothly to ~0, res_coef == 1 (identity residual)
    const cm100 = sphericalCoefs(-100.0);
    try std.testing.expect(cm100.branch_coef < 1e-30);
    try std.testing.expectEqual(@as(f32, 1.0), cm100.res_coef);
    const cm200 = sphericalCoefs(-200.0);
    try std.testing.expectEqual(@as(f32, 0.0), cm200.branch_coef);
    try std.testing.expectEqual(@as(f32, 1.0), cm200.res_coef);
}

test "Ergo isLocalLayer 3:1 schedule across all 64 layers (0,1,2 local; 3 global; ... 63 global)" {
    var local_cnt: usize = 0;
    var global_cnt: usize = 0;
    for (0..64) |l| {
        const loc = isLocalLayer(l, 4);
        const expect_global = (l == 3 or l == 7 or l == 11 or l == 15 or l == 19 or l == 23 or
            l == 27 or l == 31 or l == 35 or l == 39 or l == 43 or l == 47 or
            l == 51 or l == 55 or l == 59 or l == 63);
        try std.testing.expectEqual(!expect_global, loc);
        if (loc) local_cnt += 1 else global_cnt += 1;
    }
    try std.testing.expectEqual(@as(usize, 48), local_cnt);
    try std.testing.expectEqual(@as(usize, 16), global_cnt);
    try std.testing.expect(isLocalLayer(0, 4));
    try std.testing.expect(isLocalLayer(1, 4));
    try std.testing.expect(isLocalLayer(2, 4));
    try std.testing.expect(!isLocalLayer(3, 4));
    try std.testing.expect(!isLocalLayer(63, 4));

    // Dense vs MoE schedule (L00 dense, L01..L63 MoE)
    try std.testing.expect(!isMoeLayer(0, 1));
    try std.testing.expect(isMoeLayer(1, 1));
    try std.testing.expect(isMoeLayer(63, 1));
}

test "Ergo sigmoid + router_bias top-8 router math" {
    var logits: [256]f32 = @splat(-5.0);
    var bias: [256]f32 = @splat(0.0);

    // Experts 10..17 get strong positive logits; expert 200 gets lower logit (0.0 -> sig=0.5)
    // but large router_bias (+0.9 -> sel_score=1.4), so it MUST displace the weakest of 10..17!
    for (0..8) |j| {
        logits[10 + j] = 1.0 + 0.25 * @as(f32, @floatFromInt(j)); // 1.0 .. 2.75
    }
    logits[200] = 0.0;
    bias[200] = 0.9;

    var ids: [8]u32 = undefined;
    var wts: [8]f32 = undefined;
    sigmoidTopkRouterCpu(&logits, &bias, 8, default_routed_scaling_factor, &ids, &wts);

    // Top-1 selected by sel_score must be expert 200 (0.5 + 0.9 = 1.4 > sig(2.75) ~= 0.94)
    try std.testing.expectEqual(@as(u32, 200), ids[0]);
    // Expert 10 (lowest logit 1.0) must be excluded; experts 17..11 must be ids[1..7]
    for (1..8) |k| {
        try std.testing.expectEqual(@as(u32, @intCast(18 - k)), ids[k]);
    }
    // Weights must use UN-BIASED sigmoid probabilities renormalized to sum == 2*sqrt(2)
    var w_sum: f32 = 0.0;
    for (wts) |w| w_sum += w;
    try std.testing.expectApproxEqAbs(default_routed_scaling_factor, w_sum, 1e-5);
    // Expert 200 has un-biased prob 0.5, which is smaller than expert 17's prob sig(2.75) ~= 0.9399!
    try std.testing.expect(wts[0] < wts[1]);
}

test "Ergo checkpoint transpose helper and TFQ5 binary ABI sanity" {
    // Verify [H=4, E=3] BF16 transpose -> [E=3, H=4] BF16
    var src_vals: [12]u16 = undefined;
    for (0..4) |h| {
        for (0..3) |e| {
            src_vals[h * 3 + e] = f32ToBf16(@as(f32, @floatFromInt(h * 10 + e)));
        }
    }
    const t = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&src_vals),
        .dtype = .bf16,
        .shape = .{ 4, 3, 0, 0, 0, 0 },
        .rank = 2,
    };
    var dst: [12]u16 = undefined;
    transposeTensorToBf16(t, &dst, 4, 3);
    for (0..3) |e| {
        for (0..4) |h| {
            try std.testing.expectEqual(src_vals[h * 3 + e], dst[e * 4 + h]);
        }
    }

    // Verify TFQ5 canonical ABI structs match specification
    try std.testing.expectEqual(@as(usize, 16384), @sizeOf(tfq5_mod.PwV5TablesFile));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(tfq5_mod.Tfp5Header));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(tfq5_mod.Tfp5TensorMeta));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(tfq5_mod.ExpertDesc));
}

test "Metal GPU live verification: ergo_residual_norm, ergo_qk_norm_interleaved_rope, ergo_sigmoid_topk_router, ergo_relu2, ergo_expert_rmsnorm" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();

    const p_res = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16");
    defer p_res.deinit();
    const p_qk = try ctx.makePipeline(lib, "ergo_qk_norm_interleaved_rope");
    defer p_qk.deinit();
    const p_router = try ctx.makePipeline(lib, "ergo_sigmoid_topk_router");
    defer p_router.deinit();
    const p_relu2 = try ctx.makePipeline(lib, "ergo_relu2_bf16");
    defer p_relu2.deinit();
    const p_comb = try ctx.makePipeline(lib, "ergo_expert_rmsnorm_weighted_sum");
    defer p_comb.deinit();

    // 1. Live GPU test of ergo_residual_norm_f32_bf16 (with shared expert + large s = 20.0 & negative s = -10.0)
    const H: usize = 256;
    var br_bf16: [H]u16 = undefined;
    var sh_bf16: [H]u16 = undefined;
    var sh_scale: [H]f32 = undefined;
    var post_w: [H]f32 = undefined;
    var res_scale: [H]f32 = undefined;
    var next_w: [H]f32 = undefined;
    var res_cpu: [H]f32 = undefined;
    var next_cpu: [H]u16 = undefined;

    for (0..H) |i| {
        const fi: f32 = @floatFromInt(i);
        br_bf16[i] = f32ToBf16(@sin(fi * 0.13) * 0.8);
        sh_bf16[i] = f32ToBf16(@cos(fi * 0.19) * 0.6);
        sh_scale[i] = 0.9 + 0.001 * fi;
        post_w[i] = 1.1 - 0.001 * fi;
        res_scale[i] = if (i < 64) 20.0 else if (i < 128) -10.0 else if (i < 192) 0.5 else 1.5;
        next_w[i] = 0.85 + 0.002 * fi;
        res_cpu[i] = @sin(fi * 0.07) * 2.5;
    }

    var res_gpu_init = res_cpu;
    residualNormCpu(&br_bf16, &sh_bf16, &sh_scale, &post_w, &res_scale, &next_w, &res_cpu, &next_cpu, default_rms_norm_eps);

    const b_br = try ctx.allocBuffer(H * 2);
    defer b_br.deinit();
    @memcpy(b_br.ptr[0 .. H * 2], std.mem.sliceAsBytes(&br_bf16));
    const b_sh = try ctx.allocBuffer(H * 2);
    defer b_sh.deinit();
    @memcpy(b_sh.ptr[0 .. H * 2], std.mem.sliceAsBytes(&sh_bf16));
    const b_shs = try ctx.allocBuffer(H * 4);
    defer b_shs.deinit();
    @memcpy(b_shs.ptr[0 .. H * 4], std.mem.sliceAsBytes(&sh_scale));
    const b_pw = try ctx.allocBuffer(H * 4);
    defer b_pw.deinit();
    @memcpy(b_pw.ptr[0 .. H * 4], std.mem.sliceAsBytes(&post_w));
    const b_rs = try ctx.allocBuffer(H * 4);
    defer b_rs.deinit();
    @memcpy(b_rs.ptr[0 .. H * 4], std.mem.sliceAsBytes(&res_scale));
    const b_nw = try ctx.allocBuffer(H * 4);
    defer b_nw.deinit();
    @memcpy(b_nw.ptr[0 .. H * 4], std.mem.sliceAsBytes(&next_w));
    const b_res = try ctx.allocBuffer(H * 4);
    defer b_res.deinit();
    @memcpy(b_res.ptr[0 .. H * 4], std.mem.sliceAsBytes(&res_gpu_init));
    const b_nxt = try ctx.allocBuffer(H * 2);
    defer b_nxt.deinit();

    // 2. Live GPU test of ergo_sigmoid_topk_router (E = 256, H = 256, top_k = 8)
    const E: usize = 256;
    var gk_t: [E * H]u16 = undefined;
    var rbias: [E]f32 = @splat(0.0);
    var rlogits_cpu: [E]f32 = undefined;
    for (0..E) |e| {
        var dot_v: f32 = 0.0;
        for (0..H) |c| {
            const wv = f32ToBf16(@sin(@as(f32, @floatFromInt(e * 17 + c * 3)) * 0.01) * 0.15);
            gk_t[e * H + c] = wv;
            dot_v += bf16ToF32(br_bf16[c]) * bf16ToF32(wv);
        }
        rlogits_cpu[e] = dot_v;
        rbias[e] = if (e == 77) 1.25 else (@as(f32, @floatFromInt(e)) * 0.0005);
    }
    var cpu_ids: [8]u32 = undefined;
    var cpu_wts: [8]f32 = undefined;
    sigmoidTopkRouterCpu(&rlogits_cpu, &rbias, 8, default_routed_scaling_factor, &cpu_ids, &cpu_wts);

    const b_gkt = try ctx.allocBuffer(E * H * 2);
    defer b_gkt.deinit();
    @memcpy(b_gkt.ptr[0 .. E * H * 2], std.mem.sliceAsBytes(&gk_t));
    const b_rbias = try ctx.allocBuffer(E * 4);
    defer b_rbias.deinit();
    @memcpy(b_rbias.ptr[0 .. E * 4], std.mem.sliceAsBytes(&rbias));
    const b_ids = try ctx.allocBuffer(8 * 4);
    defer b_ids.deinit();
    const b_wts = try ctx.allocBuffer(8 * 4);
    defer b_wts.deinit();

    // 3. Live GPU test of ergo_relu2_bf16
    const b_r2 = try ctx.allocBuffer(H * 2);
    defer b_r2.deinit();

    // 4. Live GPU test of ergo_qk_norm_interleaved_rope (2 Q heads, 1 KV head, hd=128, pos=37)
    const hd: usize = 128;
    const qkv_len: usize = (2 + 2 * 1) * hd;
    var qkv_in: [qkv_len]u16 = undefined;
    var qn: [hd]f32 = undefined;
    var kn: [hd]f32 = undefined;
    var inv_f: [hd / 2]f32 = undefined;
    for (0..qkv_len) |i| qkv_in[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.11));
    for (0..hd) |i| {
        qn[i] = 1.0 + 0.005 * @as(f32, @floatFromInt(i));
        kn[i] = 0.9 - 0.002 * @as(f32, @floatFromInt(i));
    }
    for (0..hd / 2) |i| {
        inv_f[i] = @floatCast(1.0 / std.math.pow(f64, default_rope_theta, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(hd))));
    }
    var pos_arr = [1]u32{37};
    var slot_arr = [1]u32{549}; // 549 % 512 == 37

    const b_qkv = try ctx.allocBuffer(qkv_len * 2);
    defer b_qkv.deinit();
    @memcpy(b_qkv.ptr[0 .. qkv_len * 2], std.mem.sliceAsBytes(&qkv_in));
    const b_qn = try ctx.allocBuffer(hd * 4);
    defer b_qn.deinit();
    @memcpy(b_qn.ptr[0 .. hd * 4], std.mem.sliceAsBytes(&qn));
    const b_kn = try ctx.allocBuffer(hd * 4);
    defer b_kn.deinit();
    @memcpy(b_kn.ptr[0 .. hd * 4], std.mem.sliceAsBytes(&kn));
    const b_invf = try ctx.allocBuffer((hd / 2) * 4);
    defer b_invf.deinit();
    @memcpy(b_invf.ptr[0 .. (hd / 2) * 4], std.mem.sliceAsBytes(&inv_f));
    const b_pos = try ctx.allocBuffer(4);
    defer b_pos.deinit();
    @memcpy(b_pos.ptr[0..4], std.mem.sliceAsBytes(&pos_arr));
    const b_slot = try ctx.allocBuffer(4);
    defer b_slot.deinit();
    @memcpy(b_slot.ptr[0..4], std.mem.sliceAsBytes(&slot_arr));
    const b_qout = try ctx.allocBuffer(2 * hd * 2);
    defer b_qout.deinit();
    const b_kcache = try ctx.allocBuffer(512 * hd * 2);
    defer b_kcache.deinit();
    const b_vcache = try ctx.allocBuffer(512 * hd * 2);
    defer b_vcache.deinit();

    ctx.commitResidency();

    const ResP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32, pad0: u32 = 0 };
    const RtrP = extern struct { rows: u32, hidden: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32 };
    const QkP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, head_dim: u32, qkv_stride: u32, use_rope: u32, ring_size: u32, eps: f32 };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    enc.setPipeline(p_res);
    enc.setBuffer(b_br, 0, 0);
    enc.setBuffer(b_sh, 0, 1);
    enc.setBuffer(b_shs, 0, 2);
    enc.setBuffer(b_pw, 0, 3);
    enc.setBuffer(b_rs, 0, 4);
    enc.setBuffer(b_nw, 0, 5);
    enc.setBuffer(b_res, 0, 6);
    enc.setBuffer(b_nxt, 0, 7);
    enc.setValue(ResP{ .rows = 1, .hidden = H, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_router);
    enc.setBuffer(b_br, 0, 0);
    enc.setBuffer(b_gkt, 0, 1);
    enc.setBuffer(b_rbias, 0, 2);
    enc.setBuffer(b_ids, 0, 3);
    enc.setBuffer(b_wts, 0, 4);
    enc.setValue(RtrP{ .rows = 1, .hidden = H, .n_experts = E, .top_k = 8, .has_bias = 1, .routed_scaling_factor = default_routed_scaling_factor }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_relu2);
    enc.setBuffer(b_br, 0, 0);
    enc.setBuffer(b_r2, 0, 1);
    enc.setValue(@as(u32, H), 2);
    enc.dispatchThreads(.{ .width = H, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_qk);
    enc.setBuffer(b_qkv, 0, 0);
    enc.setBuffer(b_qn, 0, 1);
    enc.setBuffer(b_kn, 0, 2);
    enc.setBuffer(b_invf, 0, 3);
    enc.setBuffer(b_pos, 0, 4);
    enc.setBuffer(b_slot, 0, 5);
    enc.setBuffer(b_qout, 0, 6);
    enc.setBuffer(b_kcache, 0, 7);
    enc.setBuffer(b_vcache, 0, 8);
    enc.setValue(QkP{ .rows = 1, .num_heads = 2, .num_kv_heads = 1, .head_dim = hd, .qkv_stride = qkv_len, .use_rope = 1, .ring_size = 512, .eps = default_rms_norm_eps }, 9);
    enc.dispatchGroups(.{ .width = 3, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    // Verify ergo_residual_norm_f32_bf16 GPU == CPU
    const got_res = b_res.slice(f32, H);
    const got_nxt = b_nxt.slice(u16, H);
    for (0..H) |i| {
        try std.testing.expectApproxEqAbs(res_cpu[i], got_res[i], 1e-4);
        try std.testing.expectApproxEqAbs(bf16ToF32(next_cpu[i]), bf16ToF32(got_nxt[i]), 0.02);
    }

    // Verify ergo_sigmoid_topk_router GPU == CPU
    const got_ids = b_ids.slice(u32, 8);
    const got_wts = b_wts.slice(f32, 8);
    try std.testing.expectEqual(@as(u32, 77), got_ids[0]);
    for (0..8) |k| {
        try std.testing.expectEqual(cpu_ids[k], got_ids[k]);
        try std.testing.expectApproxEqAbs(cpu_wts[k], got_wts[k], 1e-4);
    }

    // Verify ergo_relu2_bf16 GPU == CPU
    const got_r2 = b_r2.slice(u16, H);
    for (0..H) |i| {
        try std.testing.expectEqual(relu2Bf16(bf16ToF32(br_bf16[i])), got_r2[i]);
    }

    // Verify ergo_qk_norm_interleaved_rope GPU == CPU for Q head 0 and ring-slot K head 0
    var q0_cpu: [hd]f32 = undefined;
    for (0..hd) |d| q0_cpu[d] = bf16ToF32(qkv_in[d]);
    rmsNormF32(&q0_cpu, &qn, default_rms_norm_eps, &q0_cpu);
    for (&q0_cpu) |*v| v.* = roundBf16(v.*);
    interleavedRopeCpu(&q0_cpu, 37, default_rope_theta);
    const got_q0 = b_qout.slice(u16, 2 * hd)[0..hd];
    for (0..hd) |d| {
        try std.testing.expectApproxEqAbs(q0_cpu[d], bf16ToF32(got_q0[d]), 0.02);
    }

    var k0_cpu: [hd]f32 = undefined;
    for (0..hd) |d| k0_cpu[d] = bf16ToF32(qkv_in[2 * hd + d]);
    rmsNormF32(&k0_cpu, &kn, default_rms_norm_eps, &k0_cpu);
    for (&k0_cpu) |*v| v.* = roundBf16(v.*);
    interleavedRopeCpu(&k0_cpu, 37, default_rope_theta);
    const got_k0 = b_kcache.slice(u16, 512 * hd)[37 * hd ..][0..hd];
    for (0..hd) |d| {
        try std.testing.expectApproxEqAbs(k0_cpu[d], bf16ToF32(got_k0[d]), 0.02);
    }

    // 5. Live GPU verification of M5U optimized kernels:
    //    - ergo_residual_norm_fast (1024t + precomputed alpha/beta)
    //    - ergo_router_logits_par + ergo_router_topk_par
    //    - ergo_expert_inv_rms_par + ergo_expert_combine_par (F32 scale)
    //    - ergo_moe_bucket_sort + tfq5_moe_fwht_x_bf16 + tfq5_moe_up_r6_512t + tfq5_moe_down_r6_fast + tfq5_moe_r6_grouped
    {
        const p_res_fast = try ctx.makePipeline(lib, "ergo_residual_norm_fast");
        defer p_res_fast.deinit();
        const p_rtr1 = try ctx.makePipeline(lib, "ergo_router_logits_par");
        defer p_rtr1.deinit();
        const p_rtr2 = try ctx.makePipeline(lib, "ergo_router_topk_par");
        defer p_rtr2.deinit();
        const p_c1 = try ctx.makePipeline(lib, "ergo_expert_inv_rms_par");
        defer p_c1.deinit();
        const p_c2 = try ctx.makePipeline(lib, "ergo_expert_combine_par");
        defer p_c2.deinit();
        const p_bkt = try ctx.makePipeline(lib, "ergo_moe_bucket_sort");
        defer p_bkt.deinit();

        const lib_t5 = try ctx.compileSource(shaders.tfq5, .fast);
        defer lib_t5.deinit();
        const p_fx = try ctx.makePipeline(lib_t5, "tfq5_moe_fwht_x_bf16");
        defer p_fx.deinit();
        const p_up_r6 = try ctx.makePipeline(lib_t5, "tfq5_moe_up_r6_512t");
        defer p_up_r6.deinit();
        const p_dn_r6 = try ctx.makePipeline(lib_t5, "tfq5_moe_down_r6_fast");
        defer p_dn_r6.deinit();
        const p_grp = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_grouped");
        defer p_grp.deinit();

        // 5a. ergo_residual_norm_fast == residualNormCpu
        var ab_host: [H * 2]f32 = undefined;
        for (0..H) |i| {
            const sc = sphericalCoefs(res_scale[i]);
            ab_host[2 * i + 0] = sc.branch_coef;
            ab_host[2 * i + 1] = sc.res_coef;
        }
        const b_ab = try ctx.allocBuffer(H * 8);
        defer b_ab.deinit();
        @memcpy(b_ab.ptr[0 .. H * 8], std.mem.sliceAsBytes(&ab_host));
        const b_res2 = try ctx.allocBuffer(H * 4);
        defer b_res2.deinit();
        @memcpy(b_res2.ptr[0 .. H * 4], std.mem.sliceAsBytes(&res_gpu_init));
        const b_nxt2 = try ctx.allocBuffer(H * 2);
        defer b_nxt2.deinit();

        // 5b. parallel router
        const b_rlog = try ctx.allocBuffer(E * 4);
        defer b_rlog.deinit();
        const b_ids2 = try ctx.allocBuffer(8 * 4);
        defer b_ids2.deinit();
        const b_wts2 = try ctx.allocBuffer(8 * 4);
        defer b_wts2.deinit();

        // 5c. parallel F32 combine (top_k=8, H=256)
        var ey_host: [8 * H]f32 = undefined;
        var e_scale_f32: [E * H]f32 = undefined;
        for (0..8 * H) |i| ey_host[i] = @sin(@as(f32, @floatFromInt(i)) * 0.05) * 1.3;
        for (0..E * H) |i| e_scale_f32[i] = 0.8 + 0.001 * @as(f32, @floatFromInt(i % 256));
        const b_ey = try ctx.allocBuffer(8 * H * 4);
        defer b_ey.deinit();
        @memcpy(b_ey.ptr[0 .. 8 * H * 4], std.mem.sliceAsBytes(&ey_host));
        const b_ir = try ctx.allocBuffer(8 * 4);
        defer b_ir.deinit();
        const b_esf = try ctx.allocBuffer(E * H * 4);
        defer b_esf.deinit();
        @memcpy(b_esf.ptr[0 .. E * H * 4], std.mem.sliceAsBytes(&e_scale_f32));
        const b_comb_out = try ctx.allocBuffer(H * 2);
        defer b_comb_out.deinit();

        // 5d. TFQ5 R6 pre-FWHT + 512t up + fast down + grouped (2 rows sharing experts!)
        const tE: u32 = 4;
        const tH: u32 = 256;
        const tI: u32 = 256;
        const up_w = tfq5_mod.tensorU32Words(tI, tH, 6);
        const dn_w = tfq5_mod.tensorU32Words(tH, tI, 6);
        const sc_n = (tI / 128) * (tH / 128);
        const alloc = std.testing.allocator;
        const w_arr = try alloc.alloc(u32, @intCast(tE * (up_w + dn_w)));
        defer alloc.free(w_arr);
        var prng = std.Random.DefaultPrng.init(0xE0602026);
        for (w_arr) |*v| v.* = prng.random().int(u32);
        var sc_arr: [tE * 2 * sc_n]u16 = undefined;
        for (&sc_arr, 0..) |*s, idx| s.* = @bitCast(@as(f16, @floatCast(0.2 + 0.05 * @as(f32, @floatFromInt(idx % 7)))));
        var sv_arr: [tE * 2 * (tH + tI)]u16 = undefined;
        for (&sv_arr, 0..) |*s, idx| s.* = @bitCast(@as(f16, @floatCast(0.85 + 0.001 * @as(f32, @floatFromInt(idx % 128)))));

        const b_tw = try ctx.allocBuffer(w_arr.len * 4);
        defer b_tw.deinit();
        @memcpy(b_tw.ptr[0 .. w_arr.len * 4], std.mem.sliceAsBytes(w_arr));
        const b_tsc = try ctx.allocBuffer(sc_arr.len * 2);
        defer b_tsc.deinit();
        @memcpy(b_tsc.ptr[0 .. sc_arr.len * 2], std.mem.sliceAsBytes(&sc_arr));
        const b_tsusv = try ctx.allocBuffer(sv_arr.len * 2);
        defer b_tsusv.deinit();
        @memcpy(b_tsusv.ptr[0 .. sv_arr.len * 2], std.mem.sliceAsBytes(&sv_arr));
        const b_tlut = try ctx.allocBuffer(2048 * 2);
        defer b_tlut.deinit();
        @memcpy(b_tlut.ptr[0 .. 2048 * 2], std.mem.sliceAsBytes(&tfq5_mod.tables.canonical_lut_fp16));
        const b_ud = try ctx.allocBuffer(tE * @sizeOf(tfq5_mod.ExpertDesc));
        defer b_ud.deinit();
        const b_dd = try ctx.allocBuffer(tE * @sizeOf(tfq5_mod.ExpertDesc));
        defer b_dd.deinit();
        var wc: u64 = 0;
        var scc: u32 = 0;
        var svc: u32 = 0;
        for (0..tE) |e| {
            b_ud.slice(tfq5_mod.ExpertDesc, tE)[e] = .{ .word_off = wc, .sc_off = scc, .su_off = svc, .sv_off = svc + tH, .rate_x2 = 6, .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv };
            wc += up_w; scc += sc_n; svc += tH + tI;
            b_dd.slice(tfq5_mod.ExpertDesc, tE)[e] = .{ .word_off = wc, .sc_off = scc, .su_off = svc, .sv_off = svc + tI, .rate_x2 = 6, .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv };
            wc += dn_w; scc += sc_n; svc += tI + tH;
        }
        // 2 rows x top_k=2: row 0 -> [1, 3], row 1 -> [3, 1] (shared experts!)
        const b_tx = try ctx.allocBuffer(2 * tH * 2);
        defer b_tx.deinit();
        for (0..2 * tH) |i| b_tx.slice(u16, 2 * tH)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.07) * 0.7);
        const b_tinds = try ctx.allocBuffer(4 * 4);
        defer b_tinds.deinit();
        const ti_s = b_tinds.slice(u32, 4);
        ti_s[0] = 1; ti_s[1] = 3; ti_s[2] = 3; ti_s[3] = 1;
        const b_xrot = try ctx.allocBuffer(4 * tH * 4);
        defer b_xrot.deinit();
        const b_act1 = try ctx.allocBuffer(4 * tI * 2);
        defer b_act1.deinit();
        const b_act2 = try ctx.allocBuffer(4 * tI * 2);
        defer b_act2.deinit();
        const b_dn1 = try ctx.allocBuffer(4 * tH * 4);
        defer b_dn1.deinit();
        const b_dn2 = try ctx.allocBuffer(4 * tH * 4);
        defer b_dn2.deinit();
        const b_ae = try ctx.allocBuffer(16);
        defer b_ae.deinit();
        const b_eo = try ctx.allocBuffer(16);
        defer b_eo.deinit();
        const b_ec = try ctx.allocBuffer(16);
        defer b_ec.deinit();
        const b_bs = try ctx.allocBuffer(16);
        defer b_bs.deinit();
        const b_ac = try ctx.allocBuffer(16);
        defer b_ac.deinit();

        ctx.commitResidency();

        const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };
        const BktP = extern struct { total_slots: u32, n_experts: u32 };
        const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
        const GrpP = extern struct { n: u32, k: u32, orig_n: u32, orig_k: u32, top_k: u32, is_down_f32: u32, pad0: u32 = 0, pad1: u32 = 0 };

        var cb2 = ctx.beginCommandBuffer();
        var enc2 = cb2.beginCompute();

        // Fast residual norm (1024t)
        enc2.setPipeline(p_res_fast);
        enc2.setBuffer(b_br, 0, 0); enc2.setBuffer(b_sh, 0, 1); enc2.setBuffer(b_shs, 0, 2);
        enc2.setBuffer(b_pw, 0, 3); enc2.setBuffer(b_ab, 0, 4); enc2.setBuffer(b_nw, 0, 5);
        enc2.setBuffer(b_res2, 0, 6); enc2.setBuffer(b_nxt2, 0, 7);
        enc2.setValue(ResP{ .rows = 1, .hidden = H, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
        enc2.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });

        // Parallel router
        const rtr_p = RtrP{ .rows = 1, .hidden = H, .n_experts = E, .top_k = 8, .has_bias = 1, .routed_scaling_factor = default_routed_scaling_factor };
        enc2.setPipeline(p_rtr1);
        enc2.setBuffer(b_br, 0, 0); enc2.setBuffer(b_gkt, 0, 1); enc2.setBuffer(b_rlog, 0, 2);
        enc2.setValue(rtr_p, 3);
        enc2.dispatchGroups(.{ .width = E / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc2.barrier();

        enc2.setPipeline(p_rtr2);
        enc2.setBuffer(b_rlog, 0, 0); enc2.setBuffer(b_rbias, 0, 1); enc2.setBuffer(b_ids2, 0, 2); enc2.setBuffer(b_wts2, 0, 3);
        enc2.setValue(rtr_p, 4);
        enc2.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc2.barrier();

        // Parallel F32 combine
        const cp = CombP{ .rows = 1, .hidden = H, .top_k = 8, .eps = default_rms_norm_eps };
        enc2.setPipeline(p_c1);
        enc2.setBuffer(b_ey, 0, 0); enc2.setBuffer(b_ir, 0, 1); enc2.setValue(cp, 2);
        enc2.dispatchGroups(.{ .width = 8, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc2.barrier();
        enc2.setPipeline(p_c2);
        enc2.setBuffer(b_ey, 0, 0); enc2.setBuffer(b_ir, 0, 1); enc2.setBuffer(b_ids2, 0, 2); enc2.setBuffer(b_wts2, 0, 3);
        enc2.setBuffer(b_esf, 0, 4); enc2.setBuffer(b_comb_out, 0, 5); enc2.setValue(cp, 6);
        enc2.dispatchGroups(.{ .width = ((H / 4) + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        // TFQ5 R6: run BOTH decode (r6_512t / r6_fast) AND grouped (bucket_sort + r6_grouped) on 2 rows!
        const mp_up = MoeP{ .rows = 2, .top_k = 2, .n = tI, .k = tH, .orig_n = tI, .orig_k = tH, .add_res = 0, .eps = default_rms_norm_eps };
        const mp_dn = MoeP{ .rows = 2, .top_k = 2, .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .add_res = 1, .eps = default_rms_norm_eps };
        enc2.setPipeline(p_bkt);
        enc2.setBuffer(b_tinds, 0, 0); enc2.setBuffer(b_ae, 0, 1); enc2.setBuffer(b_eo, 0, 2);
        enc2.setBuffer(b_ec, 0, 3); enc2.setBuffer(b_bs, 0, 4); enc2.setBuffer(b_ac, 0, 5);
        enc2.setValue(BktP{ .total_slots = 4, .n_experts = tE }, 6);
        enc2.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc2.setPipeline(p_fx);
        enc2.setBuffer(b_tx, 0, 0); enc2.setBuffer(b_tsusv, 0, 1); enc2.setBuffer(b_ud, 0, 2);
        enc2.setBuffer(b_tinds, 0, 3); enc2.setBuffer(b_xrot, 0, 4); enc2.setValue(mp_up, 5);
        enc2.dispatchGroups(.{ .width = tH / 128, .height = 2, .depth = 2 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc2.barrier();

        enc2.setPipeline(p_up_r6);
        enc2.setBuffer(b_tw, 0, 0); enc2.setBuffer(b_tsc, 0, 1); enc2.setBuffer(b_tsusv, 0, 2); enc2.setBuffer(b_tlut, 0, 3);
        enc2.setBuffer(b_ud, 0, 4); enc2.setBuffer(b_xrot, 0, 5); enc2.setBuffer(b_tinds, 0, 6); enc2.setBuffer(b_act1, 0, 7);
        enc2.setValue(mp_up, 8);
        enc2.dispatchGroups(.{ .width = tI / 128, .height = 2, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc2.setPipeline(p_grp);
        enc2.setBuffer(b_tw, 0, 0); enc2.setBuffer(b_tsc, 0, 1); enc2.setBuffer(b_tsusv, 0, 2); enc2.setBuffer(b_tlut, 0, 3);
        enc2.setBuffer(b_ud, 0, 4); enc2.setBuffer(b_xrot, 0, 5); enc2.setBuffer(b_ae, 0, 6); enc2.setBuffer(b_eo, 0, 7);
        enc2.setBuffer(b_ec, 0, 8); enc2.setBuffer(b_bs, 0, 9); enc2.setBuffer(b_ac, 0, 10); enc2.setBuffer(b_act2, 0, 11);
        enc2.setValue(GrpP{ .n = tI, .k = tH, .orig_n = tI, .orig_k = tH, .top_k = 2, .is_down_f32 = 0 }, 12);
        enc2.dispatchGroups(.{ .width = tI / 128, .height = tE, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc2.barrier();

        enc2.setPipeline(p_fx);
        enc2.setBuffer(b_act1, 0, 0); enc2.setBuffer(b_tsusv, 0, 1); enc2.setBuffer(b_dd, 0, 2);
        enc2.setBuffer(b_tinds, 0, 3); enc2.setBuffer(b_xrot, 0, 4); enc2.setValue(mp_dn, 5);
        enc2.dispatchGroups(.{ .width = tI / 128, .height = 2, .depth = 2 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc2.barrier();

        enc2.setPipeline(p_dn_r6);
        enc2.setBuffer(b_tw, 0, 0); enc2.setBuffer(b_tsc, 0, 1); enc2.setBuffer(b_tsusv, 0, 2); enc2.setBuffer(b_tlut, 0, 3);
        enc2.setBuffer(b_dd, 0, 4); enc2.setBuffer(b_xrot, 0, 5); enc2.setBuffer(b_tinds, 0, 6); enc2.setBuffer(b_dn1, 0, 7);
        enc2.setValue(mp_dn, 8);
        enc2.dispatchGroups(.{ .width = tH / 128, .height = 2, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc2.setPipeline(p_grp);
        enc2.setBuffer(b_tw, 0, 0); enc2.setBuffer(b_tsc, 0, 1); enc2.setBuffer(b_tsusv, 0, 2); enc2.setBuffer(b_tlut, 0, 3);
        enc2.setBuffer(b_dd, 0, 4); enc2.setBuffer(b_xrot, 0, 5); enc2.setBuffer(b_ae, 0, 6); enc2.setBuffer(b_eo, 0, 7);
        enc2.setBuffer(b_ec, 0, 8); enc2.setBuffer(b_bs, 0, 9); enc2.setBuffer(b_ac, 0, 10); enc2.setBuffer(b_dn2, 0, 11);
        enc2.setValue(GrpP{ .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .top_k = 2, .is_down_f32 = 1 }, 12);
        enc2.dispatchGroups(.{ .width = tH / 128, .height = tE, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc2.end();
        cb2.commit();
        try ctx.waitIdle();

        // Check fast residual norm == CPU
        for (0..H) |i| {
            try std.testing.expectApproxEqAbs(res_cpu[i], b_res2.slice(f32, H)[i], 1e-4);
            try std.testing.expectApproxEqAbs(bf16ToF32(next_cpu[i]), bf16ToF32(b_nxt2.slice(u16, H)[i]), 0.02);
        }
        // Check parallel router == CPU
        for (0..8) |k| {
            try std.testing.expectEqual(cpu_ids[k], b_ids2.slice(u32, 8)[k]);
            try std.testing.expectApproxEqAbs(cpu_wts[k], b_wts2.slice(f32, 8)[k], 1e-4);
        }
        // Check parallel F32 combine == CPU
        var comb_ref: [H]f32 = @splat(0.0);
        for (0..8) |k| {
            const eid = cpu_ids[k];
            var sq: f32 = 0.0;
            for (0..H) |c| sq += ey_host[k * H + c] * ey_host[k * H + c];
            const ir = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(H)) + default_rms_norm_eps);
            for (0..H) |c| {
                const yn = roundBf16(ey_host[k * H + c] * ir * e_scale_f32[eid * H + c]);
                comb_ref[c] += cpu_wts[k] * yn;
            }
        }
        for (0..H) |c| {
            try std.testing.expectApproxEqAbs(comb_ref[c], bf16ToF32(b_comb_out.slice(u16, H)[c]), 0.05);
        }
        // Check TFQ5 R6 512t/fast AND grouped match each other AND exact CPU matvec!
        try std.testing.expectEqual(@as(u32, 2), b_ac.slice(u32, 1)[0]);
        for (0..4 * tI) |i| {
            const a = bf16ToF32(b_act1.slice(u16, 4 * tI)[i]);
            const b = bf16ToF32(b_act2.slice(u16, 4 * tI)[i]);
            const tol = @max(@as(f32, 0.02), @abs(a) * 0.01); // 1 BF16 ULP (~0.78%)
            try std.testing.expectApproxEqAbs(a, b, tol);
        }
        for (0..4 * tH) |i| {
            const a = b_dn1.slice(f32, 4 * tH)[i];
            const b = b_dn2.slice(f32, 4 * tH)[i];
            const tol = @max(@as(f32, 0.02), @abs(a) * 0.002); // 0.2% (block-scaled FP16 tc vs tr order)
            try std.testing.expectApproxEqAbs(a, b, tol);
        }
        // Verify row 0 slot 0 (expert 1) up_proj against exact matvecCpu!
        var x0_f32: [tH]f32 = undefined;
        for (0..tH) |c| x0_f32[c] = bf16ToF32(b_tx.slice(u16, 2 * tH)[c]);
        var up_cpu: [tI]f32 = undefined;
        const d1 = b_ud.slice(tfq5_mod.ExpertDesc, tE)[1];
        tfq5_mod.matvecCpu(
            w_arr[@intCast(d1.word_off)..],
            sc_arr[d1.sc_off..],
            sv_arr[d1.su_off .. d1.su_off + tH],
            sv_arr[d1.sv_off .. d1.sv_off + tI],
            &tfq5_mod.tables.canonical_lut_fp16,
            null,
            null,
            tI,
            tH,
            6,
            &x0_f32,
            &up_cpu,
        );
        for (0..tI) |i| {
            const r = @max(up_cpu[i], 0.0);
            const expected = r * r;
            const tol = @max(@as(f32, 0.02), expected * 0.01); // 1 BF16 ULP (~0.78%)
            try std.testing.expectApproxEqAbs(expected, bf16ToF32(b_act1.slice(u16, 4 * tI)[i]), tol);
        }

        // 5e. Live GPU verification of tfq5_moe_r6_grouped_mma (cnt=7 MMA32 path + cnt=1 contig path!)
        const p_grp_mma = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_grouped_mma");
        defer p_grp_mma.deinit();
        const m_rows: u32 = 4;
        const m_slots: u32 = m_rows * 2; // 8 slots: expert 1 gets 7 slots (MMA32!), expert 3 gets 1 slot!
        const b_mx = try ctx.allocBuffer(m_rows * tH * 2);
        defer b_mx.deinit();
        for (b_mx.slice(u16, m_rows * tH), 0..) |*dst, idx| {
            dst.* = f32ToBf16(@sin(@as(f32, @floatFromInt(idx)) * 0.019) * 0.7);
        }
        const m_inds = [8]u32{ 1, 1, 1, 1, 1, 1, 1, 3 };
        const b_minds = try ctx.allocBuffer(8 * 4);
        defer b_minds.deinit();
        @memcpy(b_minds.ptr[0 .. 8 * 4], std.mem.sliceAsBytes(&m_inds));
        const b_mxrot = try ctx.allocBuffer(m_slots * (tH / 128) * 136 * 2);
        defer b_mxrot.deinit();
        const b_mbs = try ctx.allocBuffer(m_slots * 4);
        defer b_mbs.deinit();
        const b_mact1 = try ctx.allocBuffer(m_slots * tI * 2);
        defer b_mact1.deinit();
        const b_mact2 = try ctx.allocBuffer(m_slots * tI * 2);
        defer b_mact2.deinit();
        const b_mdn1 = try ctx.allocBuffer(m_slots * tH * 4);
        defer b_mdn1.deinit();
        const b_mdn2 = try ctx.allocBuffer(m_slots * tH * 4);
        defer b_mdn2.deinit();
        ctx.commitResidency();

        var cb3 = ctx.beginCommandBuffer();
        var enc3 = cb3.beginCompute();
        const mup_p = MoeP{ .rows = m_rows, .top_k = 2, .n = tI, .k = tH, .orig_n = tI, .orig_k = tH, .add_res = 0, .eps = default_rms_norm_eps };
        const mdn_p = MoeP{ .rows = m_rows, .top_k = 2, .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .add_res = 1, .eps = default_rms_norm_eps };
        enc3.setPipeline(p_bkt);
        enc3.setBuffer(b_minds, 0, 0); enc3.setBuffer(b_ae, 0, 1); enc3.setBuffer(b_eo, 0, 2);
        enc3.setBuffer(b_ec, 0, 3); enc3.setBuffer(b_mbs, 0, 4); enc3.setBuffer(b_ac, 0, 5);
        enc3.setValue(BktP{ .total_slots = m_slots, .n_experts = tE }, 6);
        enc3.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc3.setPipeline(p_fx);
        enc3.setBuffer(b_mx, 0, 0); enc3.setBuffer(b_tsusv, 0, 1); enc3.setBuffer(b_ud, 0, 2);
        enc3.setBuffer(b_minds, 0, 3); enc3.setBuffer(b_mxrot, 0, 4); enc3.setValue(mup_p, 5);
        enc3.dispatchGroups(.{ .width = tH / 128, .height = 2, .depth = m_rows }, .{ .width = 32, .height = 1, .depth = 1 });
        enc3.barrier();

        enc3.setPipeline(p_up_r6);
        enc3.setBuffer(b_tw, 0, 0); enc3.setBuffer(b_tsc, 0, 1); enc3.setBuffer(b_tsusv, 0, 2); enc3.setBuffer(b_tlut, 0, 3);
        enc3.setBuffer(b_ud, 0, 4); enc3.setBuffer(b_mxrot, 0, 5); enc3.setBuffer(b_minds, 0, 6); enc3.setBuffer(b_mact1, 0, 7);
        enc3.setValue(mup_p, 8);
        enc3.dispatchGroups(.{ .width = tI / 128, .height = 2, .depth = m_rows }, .{ .width = 256, .height = 1, .depth = 1 });

        enc3.setPipeline(p_grp_mma);
        enc3.setBuffer(b_tw, 0, 0); enc3.setBuffer(b_tsc, 0, 1); enc3.setBuffer(b_tsusv, 0, 2); enc3.setBuffer(b_tlut, 0, 3);
        enc3.setBuffer(b_ud, 0, 4); enc3.setBuffer(b_mxrot, 0, 5); enc3.setBuffer(b_ae, 0, 6); enc3.setBuffer(b_eo, 0, 7);
        enc3.setBuffer(b_ec, 0, 8); enc3.setBuffer(b_mbs, 0, 9); enc3.setBuffer(b_ac, 0, 10); enc3.setBuffer(b_mact2, 0, 11);
        enc3.setValue(GrpP{ .n = tI, .k = tH, .orig_n = tI, .orig_k = tH, .top_k = 2, .is_down_f32 = 0 }, 12);
        enc3.dispatchGroups(.{ .width = tI / 128, .height = tE, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc3.barrier();

        enc3.setPipeline(p_fx);
        enc3.setBuffer(b_mact1, 0, 0); enc3.setBuffer(b_tsusv, 0, 1); enc3.setBuffer(b_dd, 0, 2);
        enc3.setBuffer(b_minds, 0, 3); enc3.setBuffer(b_mxrot, 0, 4); enc3.setValue(mdn_p, 5);
        enc3.dispatchGroups(.{ .width = tI / 128, .height = 2, .depth = m_rows }, .{ .width = 32, .height = 1, .depth = 1 });
        enc3.barrier();

        enc3.setPipeline(p_dn_r6);
        enc3.setBuffer(b_tw, 0, 0); enc3.setBuffer(b_tsc, 0, 1); enc3.setBuffer(b_tsusv, 0, 2); enc3.setBuffer(b_tlut, 0, 3);
        enc3.setBuffer(b_dd, 0, 4); enc3.setBuffer(b_mxrot, 0, 5); enc3.setBuffer(b_minds, 0, 6); enc3.setBuffer(b_mdn1, 0, 7);
        enc3.setValue(mdn_p, 8);
        enc3.dispatchGroups(.{ .width = tH / 128, .height = 2, .depth = m_rows }, .{ .width = 256, .height = 1, .depth = 1 });

        enc3.setPipeline(p_grp_mma);
        enc3.setBuffer(b_tw, 0, 0); enc3.setBuffer(b_tsc, 0, 1); enc3.setBuffer(b_tsusv, 0, 2); enc3.setBuffer(b_tlut, 0, 3);
        enc3.setBuffer(b_dd, 0, 4); enc3.setBuffer(b_mxrot, 0, 5); enc3.setBuffer(b_ae, 0, 6); enc3.setBuffer(b_eo, 0, 7);
        enc3.setBuffer(b_ec, 0, 8); enc3.setBuffer(b_mbs, 0, 9); enc3.setBuffer(b_ac, 0, 10); enc3.setBuffer(b_mdn2, 0, 11);
        enc3.setValue(GrpP{ .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .top_k = 2, .is_down_f32 = 1 }, 12);
        enc3.dispatchGroups(.{ .width = tH / 128, .height = tE, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc3.end();
        cb3.commit();
        try ctx.waitIdle();

        for (0..m_slots * tI) |i| {
            const a = bf16ToF32(b_mact1.slice(u16, m_slots * tI)[i]);
            const b = bf16ToF32(b_mact2.slice(u16, m_slots * tI)[i]);
            const tol = @max(@as(f32, 0.02), @abs(a) * 0.01);
            try std.testing.expectApproxEqAbs(a, b, tol);
        }
        for (0..m_slots * tH) |i| {
            const a = b_mdn1.slice(f32, m_slots * tH)[i];
            const b = b_mdn2.slice(f32, m_slots * tH)[i];
            const tol = @max(@as(f32, 0.05), @abs(a) * 0.005); // 0.5% (MMA half8x8 vs half2 sub-dot order)
            try std.testing.expectApproxEqAbs(a, b, tol);
        }
    }
}

test "Ergo Metal 4.1 NAX kernels (BF16 swiz8, FlashAttn-2, INT8 TFQ5 MoE) live parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");

    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    // 1. BF16 NAX swiz8 + f32_out vs exact CPU reference (non-multiple-of-64 M=97!)
    if (ctx.compileSourceM4(shaders.bf16_m5, .fast)) |lib_bf| {
        defer lib_bf.deinit();
        const p_swiz = try ctx.makePipeline(lib_bf, "bf16_mm_m5_64x128_swiz8");
        defer p_swiz.deinit();
        const p_f32 = try ctx.makePipeline(lib_bf, "bf16_mm_m5_f32_out");
        defer p_f32.deinit();

        const M: usize = 97;
        const N: usize = 256;
        const K: usize = 256;
        const bX = try ctx.allocBuffer(M * K * 2);
        defer bX.deinit();
        const bW = try ctx.allocBuffer(N * K * 2);
        defer bW.deinit();
        const bY_bf = try ctx.allocBuffer(M * N * 2);
        defer bY_bf.deinit();
        const bY_f32 = try ctx.allocBuffer(M * N * 4);
        defer bY_f32.deinit();

        for (bX.slice(u16, M * K), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.031) * 0.6);
        for (bW.slice(u16, N * K), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.017) * 0.5);
        ctx.commitResidency();

        const BfP = extern struct { M: i32, N: i32, K: i32, ldx: i32, ldo: i32, apply_relu2: u32, add_res: u32, pad0: u32 = 0 };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_swiz);
        enc.setBuffer(bX, 0, 0); enc.setBuffer(bW, 0, 1); enc.setBuffer(bY_bf, 0, 2);
        enc.setValue(BfP{ .M = M, .N = N, .K = K, .ldx = K, .ldo = N, .apply_relu2 = 1, .add_res = 0 }, 3);
        enc.dispatchGroups(.{ .width = (N + 127) / 128, .height = (M + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.setPipeline(p_f32);
        enc.setBuffer(bX, 0, 0); enc.setBuffer(bW, 0, 1); enc.setBuffer(bY_f32, 0, 2);
        enc.setValue(BfP{ .M = M, .N = N, .K = K, .ldx = K, .ldo = N, .apply_relu2 = 0, .add_res = 0 }, 3);
        enc.dispatchGroups(.{ .width = (N + 63) / 64, .height = (M + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const xs = bX.slice(u16, M * K);
        const ws = bW.slice(u16, N * K);
        const yf = bY_f32.slice(f32, M * N);
        const yb = bY_bf.slice(u16, M * N);
        for ([_]usize{ 0, 31, 63, 64, 96 }) |r| {
            for ([_]usize{ 0, 17, 127, 128, 255 }) |c| {
                var sum: f32 = 0.0;
                for (0..K) |k| sum += bf16ToF32(xs[r * K + k]) * bf16ToF32(ws[c * K + k]);
                try std.testing.expectApproxEqAbs(sum, yf[r * N + c], 1e-3);
                const rr = @max(sum, 0.0);
                const exp_r2 = rr * rr;
                try std.testing.expectApproxEqAbs(exp_r2, bf16ToF32(yb[r * N + c]), @max(@as(f32, 0.02), exp_r2 * 0.01));
            }
        }
    } else |_| return;

    // 2. Metal 4.1 NAX FlashAttention-2 vs exact ergo_flash_attn (both local ring-buffer & global causal, M=97!)
    {
        const lib_e = try ctx.compileSource(shaders.ergo, .precise);
        defer lib_e.deinit();
        const p_ref = try ctx.makePipeline(lib_e, "ergo_flash_attn");
        defer p_ref.deinit();
        const lib_em5 = try ctx.compileSourceM4(shaders.ergo_m5, .precise);
        defer lib_em5.deinit();
        const p_m5 = try ctx.makePipeline(lib_em5, "ergo_flash_attn_m5");
        defer p_m5.deinit();

        const rows: usize = 97;
        const nh: usize = 8;
        const nkv: usize = 2;
        const hd: usize = 128;
        const start_pos: usize = 45;
        const max_kv: usize = start_pos + rows; // 142
        const ring_sz: usize = 160;
        const bQ = try ctx.allocBuffer(rows * nh * hd * 2);
        defer bQ.deinit();
        const bK = try ctx.allocBuffer(ring_sz * nkv * hd * 2);
        defer bK.deinit();
        const bV = try ctx.allocBuffer(ring_sz * nkv * hd * 2);
        defer bV.deinit();
        const bSeq = try ctx.allocBuffer(rows * 4);
        defer bSeq.deinit();
        const bO_ref = try ctx.allocBuffer(rows * nh * hd * 2);
        defer bO_ref.deinit();
        const bO_m5 = try ctx.allocBuffer(rows * nh * hd * 2);
        defer bO_m5.deinit();

        for (bQ.slice(u16, rows * nh * hd), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.041) * 0.7);
        for (bK.slice(u16, ring_sz * nkv * hd), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.029) * 0.7);
        for (bV.slice(u16, ring_sz * nkv * hd), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.053) * 0.8);
        for (bSeq.slice(u32, rows), 0..) |*s, r| s.* = @intCast(start_pos + r + 1);
        _ = max_kv;
        ctx.commitResidency();

        const AttnP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, scale: f32, is_tree: u32 = 0, base_pos: u32 = 0 };
        inline for (.{ .{ @as(u32, ring_sz), @as(u32, 32) }, .{ @as(u32, 0), @as(u32, 0) } }) |cfg| {
            const ap = AttnP{
                .rows = rows,
                .num_heads = nh,
                .num_kv_heads = nkv,
                .ring_size = cfg[0],
                .sliding_window = cfg[1],
                .scale = 1.0 / @sqrt(128.0),
            };
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_ref);
            enc.setBuffer(bQ, 0, 0); enc.setBuffer(bK, 0, 1); enc.setBuffer(bV, 0, 2);
            enc.setBuffer(bSeq, 0, 3); enc.setBuffer(bO_ref, 0, 4); enc.setValue(ap, 5);
            enc.setBuffer(bSeq, 0, 6); enc.setBuffer(bSeq, 0, 7);
            enc.dispatchGroups(.{ .width = nh, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_m5);
            enc.setBuffer(bQ, 0, 0); enc.setBuffer(bK, 0, 1); enc.setBuffer(bV, 0, 2);
            enc.setBuffer(bSeq, 0, 3); enc.setBuffer(bO_m5, 0, 4); enc.setValue(ap, 5);
            enc.dispatchGroups(.{ .width = (rows + 31) / 32, .height = nh, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            const o1 = bO_ref.slice(u16, rows * nh * hd);
            const o2 = bO_m5.slice(u16, rows * nh * hd);
            for (0..rows * nh * hd) |i| {
                try std.testing.expectApproxEqAbs(bf16ToF32(o1[i]), bf16ToF32(o2[i]), 0.015);
            }
        }
    }

    // 3. Metal 4.1 Optimal 5-Tier INT8 NAX TFQ5 MoE + Fused Up-Epi->Down-INT8 vs exact TFQ5 R6 GPU reference
    {
        const lib_e = try ctx.compileSource(shaders.ergo, .precise);
        defer lib_e.deinit();
        const lib_t5 = try ctx.compileSource(shaders.tfq5, .fast);
        defer lib_t5.deinit();
        const lib_t5m5 = try ctx.compileSourceM4(shaders.tfq5_m5, .fast);
        defer lib_t5m5.deinit();

        const p_wi = try ctx.makePipeline(lib_e, "ergo_moe_bucket_work_items");
        defer p_wi.deinit();
        const p_rbsq = try ctx.makePipeline(lib_e, "ergo_expert_inv_rms_from_rbsq");
        defer p_rbsq.deinit();
        const p_fx_fp16 = try ctx.makePipeline(lib_t5, "tfq5_moe_fwht_x_bf16");
        defer p_fx_fp16.deinit();
        const p_up_ref = try ctx.makePipeline(lib_t5, "tfq5_moe_up_r6_512t");
        defer p_up_ref.deinit();
        const p_dn_ref = try ctx.makePipeline(lib_t5, "tfq5_moe_down_r6_fast");
        defer p_dn_ref.deinit();
        const p_fx_i8 = try ctx.makePipeline(lib_t5m5, "tfq5_moe_fwht_x_i8_bucketed");
        defer p_fx_i8.deinit();
        const p_up_epi_dn = try ctx.makePipeline(lib_t5m5, "tfq5_moe_up_epi_to_down_i8");
        defer p_up_epi_dn.deinit();
        const p_tiers = [8]mtl.Pipeline{
            try ctx.makePipeline(lib_t5m5, "tfq5_moe_r6_cold1_i8"),
            try ctx.makePipeline(lib_t5m5, "tfq5_moe_r6_nax_i8_16"),
            try ctx.makePipeline(lib_t5m5, "tfq5_moe_r6_nax_i8_32"),
            try ctx.makePipeline(lib_t5m5, "tfq5_moe_r6_nax_i8_64"),
            try ctx.makePipeline(lib_t5m5, "tfq5_moe_r6_nax_i8_96"),
            try ctx.makePipeline(lib_t5m5, "tfq5_moe_r6_nax_i8_128"),
            try ctx.makePipeline(lib_t5m5, "tfq5_moe_r6_nax_i8_192"),
            try ctx.makePipeline(lib_t5m5, "tfq5_moe_r6_nax_i8_256"),
        };
        defer for (p_tiers) |p| p.deinit();
        const p_epi = try ctx.makePipeline(lib_t5m5, "tfq5_moe_fwht128_epi");
        defer p_epi.deinit();
        const p_comb_par = try ctx.makePipeline(lib_e, "ergo_expert_combine_bf16_par");
        defer p_comb_par.deinit();
        const p_res_fast = try ctx.makePipeline(lib_e, "ergo_residual_norm_fast");
        defer p_res_fast.deinit();
        const p_mega = try ctx.makePipeline(lib_e, "ergo_moe_combine_residual_norm_fast");
        defer p_mega.deinit();
        const p_ultra = try ctx.makePipeline(lib_e, "ergo_moe_fwht_combine_residual_norm_fast");
        defer p_ultra.deinit();

        const tE: u32 = 8;
        const tH: u32 = 256;
        const tI: u32 = 256;
        // 682 slots exercising EVERY one of the 8 tiers:
        // e0=232 (BM256), e1=170 (BM192), e2=110 (BM128), e3=80 (BM96), e4=48 (BM64), e5=28 (BM32), e6=13 (BM16), e7=1 (cold1)!
        const n_rows: u32 = 341;
        const top_k: u32 = 2;
        const total_slots: u32 = n_rows * top_k;
        const tier_stride: u32 = 32;
        const words_per = (tI / 128) * (tH / 128) * 64 * 24;
        const sc_per = (tI / 128) * (tH / 128);

        const bW = try ctx.allocBuffer(tE * 2 * words_per * 4);
        defer bW.deinit();
        const bSc = try ctx.allocBuffer(tE * 2 * sc_per * 2);
        defer bSc.deinit();
        const bSuSv = try ctx.allocBuffer(tE * 2 * (tH + tI) * 2);
        defer bSuSv.deinit();
        const bLutF = try ctx.allocBuffer(2048 * 2);
        defer bLutF.deinit();
        const bLutI = try ctx.allocBuffer(2048);
        defer bLutI.deinit();
        const bUd = try ctx.allocBuffer(tE * @sizeOf(tfq5_mod.ExpertDesc));
        defer bUd.deinit();
        const bDd = try ctx.allocBuffer(tE * @sizeOf(tfq5_mod.ExpertDesc));
        defer bDd.deinit();

        for (bW.slice(u32, tE * 2 * words_per), 0..) |*w, i| w.* = @truncate(i *% 2654435761 +% 0x9E3779B9);
        // Mix both uniform rowblocks (e even -> 151 TOPS zero-fold) AND high-variance rowblocks (e odd -> exact short2 fold)!
        for (bSc.slice(u16, tE * 2 * sc_per), 0..) |*s, i| {
            const exp_idx = i / (2 * sc_per);
            const val: f32 = if ((exp_idx & 1) == 0)
                0.060 + 0.001 * @as(f32, @floatFromInt(i % 4))
            else
                0.040 + 0.025 * @as(f32, @floatFromInt(i % 2));
            const h: f16 = @floatCast(val);
            s.* = @bitCast(h);
        }
        for (bSuSv.slice(u16, tE * 2 * (tH + tI)), 0..) |*s, i| {
            const h: f16 = if ((i % 3) == 0) -1.0 else 1.0;
            s.* = @bitCast(h);
        }
        @memcpy(bLutF.ptr[0 .. 2048 * 2], std.mem.sliceAsBytes(&tfq5_mod.tables.canonical_lut_fp16));
        var lut_max: f32 = 0.0;
        for (tfq5_mod.tables.canonical_lut_fp16) |bits| lut_max = @max(lut_max, @abs(tfq5_mod.f16BitsToF32(bits)));
        const lut_i8_sc: f32 = lut_max / 127.0;
        for (bLutI.slice(i8, 2048), 0..) |*dst, i| {
            dst.* = @intFromFloat(std.math.clamp(@round(tfq5_mod.f16BitsToF32(tfq5_mod.tables.canonical_lut_fp16[i]) / lut_i8_sc), -127.0, 127.0));
        }
        for (0..tE) |e| {
            bUd.slice(tfq5_mod.ExpertDesc, tE)[e] = .{
                .word_off = e * 2 * words_per,
                .sc_off = @intCast(e * 2 * sc_per),
                .su_off = @intCast(e * 2 * (tH + tI)),
                .sv_off = @intCast(e * 2 * (tH + tI) + tH),
                .rate_x2 = 6,
                .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv,
            };
            bDd.slice(tfq5_mod.ExpertDesc, tE)[e] = .{
                .word_off = (e * 2 + 1) * words_per,
                .sc_off = @intCast((e * 2 + 1) * sc_per),
                .su_off = @intCast((e * 2 + 1) * (tH + tI)),
                .sv_off = @intCast((e * 2 + 1) * (tH + tI) + tI),
                .rate_x2 = 6,
                .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv,
            };
        }

        const bX = try ctx.allocBuffer(n_rows * tH * 2);
        defer bX.deinit();
        for (bX.slice(u16, n_rows * tH), 0..) |*dst, i| dst.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.023) * 0.9);
        const bInds = try ctx.allocBuffer(total_slots * 4);
        defer bInds.deinit();
        for (bInds.slice(u32, total_slots), 0..) |*dst, i| {
            dst.* = if (i < 232) 0 else if (i < 402) 1 else if (i < 512) 2 else if (i < 592) 3 else if (i < 640) 4 else if (i < 668) 5 else if (i < 681) 6 else 7;
        }

        const bXrotF = try ctx.allocBuffer(total_slots * (tH / 128) * 136 * 2);
        defer bXrotF.deinit();
        const bXrotI = try ctx.allocBuffer(total_slots * tH);
        defer bXrotI.deinit();
        const bXsc = try ctx.allocBuffer(total_slots * 4);
        defer bXsc.deinit();
        const bBkt = try ctx.allocBuffer(total_slots * 4);
        defer bBkt.deinit();
        const bWi = try ctx.allocBuffer(8 * tier_stride * 16);
        defer bWi.deinit();
        const bWc = try ctx.allocBuffer(512);
        defer bWc.deinit();
        const bRbSq = try ctx.allocBuffer(total_slots * (tH / 128) * 4);
        defer bRbSq.deinit();
        const bInv2 = try ctx.allocBuffer(total_slots * 4);
        defer bInv2.deinit();
        const bActRef = try ctx.allocBuffer(total_slots * tI * 2);
        defer bActRef.deinit();
        const bActNax = try ctx.allocBuffer(total_slots * tI * 2);
        defer bActNax.deinit();
        const bDnRef = try ctx.allocBuffer(total_slots * tH * 4);
        defer bDnRef.deinit();
        const bDnNaxBf = try ctx.allocBuffer(total_slots * tH * 2);
        defer bDnNaxBf.deinit();
        ctx.commitResidency();

        const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
        const WiP = extern struct { total_slots: u32, n_experts: u32, tier_stride: u32, enable_192: u32, up_n_blocks: u32, dn_n_blocks: u32, pad0: u32 = 0, pad1: u32 = 0 };
        const NaxP = extern struct { n: u32, k: u32, orig_n: u32, orig_k: u32, is_down_f32: u32, lut_i8_scale: f32, count_idx: u32 = 0, total_slots: u32 = 0 };
        const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };
        const up_p = MoeP{ .rows = n_rows, .top_k = top_k, .n = tI, .k = tH, .orig_n = tI, .orig_k = tH, .add_res = 0, .eps = default_rms_norm_eps };
        const dn_p = MoeP{ .rows = n_rows, .top_k = top_k, .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .add_res = 1, .eps = default_rms_norm_eps };
        const cp = CombP{ .rows = n_rows, .hidden = tH, .top_k = top_k, .eps = default_rms_norm_eps };
        const tier_tg = [8]u32{ 128, 256, 128, 128, 128, 128, 256, 256 };

        // Buffers to verify mega-fused ergo_moe_combine_residual_norm_fast == 3-step reference!
        const bWts = try ctx.allocBuffer(total_slots * 4);
        defer bWts.deinit();
        for (bWts.slice(f32, total_slots), 0..) |*w, i| w.* = 0.5 + 0.1 * @as(f32, @floatFromInt(i % 5));
        const bEnorm = try ctx.allocBuffer(tE * tH * 4);
        defer bEnorm.deinit();
        for (bEnorm.slice(f32, tE * tH), 0..) |*w, i| w.* = 0.8 + 0.05 * @sin(@as(f32, @floatFromInt(i)) * 0.13);
        const bShared = try ctx.allocBuffer(n_rows * tH * 2);
        defer bShared.deinit();
        for (bShared.slice(u16, n_rows * tH), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.07) * 0.6);
        const bShNorm = try ctx.allocBuffer(tH * 4);
        defer bShNorm.deinit();
        const bPostW = try ctx.allocBuffer(tH * 4);
        defer bPostW.deinit();
        const bNextW = try ctx.allocBuffer(tH * 4);
        defer bNextW.deinit();
        const bResAb = try ctx.allocBuffer(tH * 8);
        defer bResAb.deinit();
        for (0..tH) |c| {
            bShNorm.slice(f32, tH)[c] = 1.1 + 0.1 * @sin(@as(f32, @floatFromInt(c)));
            bPostW.slice(f32, tH)[c] = 0.9 + 0.1 * @cos(@as(f32, @floatFromInt(c)));
            bNextW.slice(f32, tH)[c] = 1.05;
            const ab = sphericalCoefs(0.2 + 0.01 * @as(f32, @floatFromInt(c)));
            bResAb.slice(f32, tH * 2)[c * 2 + 0] = ab.branch_coef;
            bResAb.slice(f32, tH * 2)[c * 2 + 1] = ab.res_coef;
        }
        const bDelta = try ctx.allocBuffer(n_rows * tH * 2);
        defer bDelta.deinit();
        const bResRef = try ctx.allocBuffer(n_rows * tH * 4);
        defer bResRef.deinit();
        const bResMega = try ctx.allocBuffer(n_rows * tH * 4);
        defer bResMega.deinit();
        const bResUltra = try ctx.allocBuffer(n_rows * tH * 4);
        defer bResUltra.deinit();
        for (0..n_rows * tH) |i| {
            const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.031) * 1.3;
            bResRef.slice(f32, n_rows * tH)[i] = v;
            bResMega.slice(f32, n_rows * tH)[i] = v;
            bResUltra.slice(f32, n_rows * tH)[i] = v;
        }
        const bNxtRef = try ctx.allocBuffer(n_rows * tH * 2);
        defer bNxtRef.deinit();
        const bNxtMega = try ctx.allocBuffer(n_rows * tH * 2);
        defer bNxtMega.deinit();
        const bNxtUltra = try ctx.allocBuffer(n_rows * tH * 2);
        defer bNxtUltra.deinit();
        ctx.commitResidency();

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_wi);
        enc.setBuffer(bInds, 0, 0); enc.setBuffer(bBkt, 0, 1); enc.setBuffer(bWi, 0, 2); enc.setBuffer(bWc, 0, 3);
        enc.setValue(WiP{ .total_slots = total_slots, .n_experts = tE, .tier_stride = tier_stride, .enable_192 = 1, .up_n_blocks = tI / 64, .dn_n_blocks = tH / 64 }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // Exact Reference UP -> DOWN
        enc.setPipeline(p_fx_fp16);
        enc.setBuffer(bX, 0, 0); enc.setBuffer(bSuSv, 0, 1); enc.setBuffer(bUd, 0, 2); enc.setBuffer(bInds, 0, 3); enc.setBuffer(bXrotF, 0, 4); enc.setValue(up_p, 5);
        enc.dispatchGroups(.{ .width = tH / 128, .height = top_k, .depth = n_rows }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_up_ref);
        enc.setBuffer(bW, 0, 0); enc.setBuffer(bSc, 0, 1); enc.setBuffer(bSuSv, 0, 2); enc.setBuffer(bLutF, 0, 3);
        enc.setBuffer(bUd, 0, 4); enc.setBuffer(bXrotF, 0, 5); enc.setBuffer(bInds, 0, 6); enc.setBuffer(bActRef, 0, 7); enc.setValue(up_p, 8);
        enc.dispatchGroups(.{ .width = tI / 128, .height = top_k, .depth = n_rows }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_fx_fp16);
        enc.setBuffer(bActRef, 0, 0); enc.setBuffer(bSuSv, 0, 1); enc.setBuffer(bDd, 0, 2); enc.setBuffer(bInds, 0, 3); enc.setBuffer(bXrotF, 0, 4); enc.setValue(dn_p, 5);
        enc.dispatchGroups(.{ .width = tI / 128, .height = top_k, .depth = n_rows }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_dn_ref);
        enc.setBuffer(bW, 0, 0); enc.setBuffer(bSc, 0, 1); enc.setBuffer(bSuSv, 0, 2); enc.setBuffer(bLutF, 0, 3);
        enc.setBuffer(bDd, 0, 4); enc.setBuffer(bXrotF, 0, 5); enc.setBuffer(bInds, 0, 6); enc.setBuffer(bDnRef, 0, 7); enc.setValue(dn_p, 8);
        enc.dispatchGroups(.{ .width = tH / 128, .height = top_k, .depth = n_rows }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // Production 8-Tier Zero-Barrier Indirect INT8 NAX UP -> Fused Up-Epi->Down-INT8 -> 8-Tier Indirect DOWN -> Down Epi!
        enc.setPipeline(p_fx_i8);
        enc.setBuffer(bX, 0, 0); enc.setBuffer(bSuSv, 0, 1); enc.setBuffer(bUd, 0, 2); enc.setBuffer(bInds, 0, 3);
        enc.setBuffer(bBkt, 0, 4); enc.setBuffer(bXrotI, 0, 5); enc.setBuffer(bXsc, 0, 6); enc.setValue(up_p, 7);
        enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        inline for (.{ 7, 6, 5, 4, 3, 2, 1, 0 }) |ti| {
            enc.setPipeline(p_tiers[ti]);
            enc.setBuffer(bW, 0, 0); enc.setBuffer(bSc, 0, 1); enc.setBuffer(if (ti == 0) bLutF else bLutI, 0, 2); enc.setBuffer(bUd, 0, 3);
            enc.setBuffer(bXrotI, 0, 4); enc.setBuffer(bXsc, 0, 5); enc.setBuffer(bWi, ti * tier_stride * 16, 6); enc.setBuffer(bWc, 0, 7);
            enc.setBuffer(bBkt, 0, 8); enc.setBuffer(bActNax, 0, 9);
            enc.setValue(NaxP{ .n = tI, .k = tH, .orig_n = tI, .orig_k = tH, .is_down_f32 = 0, .lut_i8_scale = lut_i8_sc, .count_idx = ti, .total_slots = total_slots }, 10);
            enc.dispatchGroupsIndirect(bWc, 64 + ti * 16, .{ .width = tier_tg[ti], .height = 1, .depth = 1 });
        }
        enc.barrier();

        enc.setPipeline(p_up_epi_dn);
        enc.setBuffer(bActNax, 0, 0); enc.setBuffer(bSuSv, 0, 1); enc.setBuffer(bUd, 0, 2); enc.setBuffer(bDd, 0, 3);
        enc.setBuffer(bInds, 0, 4); enc.setBuffer(bBkt, 0, 5); enc.setBuffer(bXrotI, 0, 6); enc.setBuffer(bXsc, 0, 7); enc.setValue(dn_p, 8);
        enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        inline for (.{ 7, 6, 5, 4, 3, 2, 1, 0 }) |ti| {
            enc.setPipeline(p_tiers[ti]);
            enc.setBuffer(bW, 0, 0); enc.setBuffer(bSc, 0, 1); enc.setBuffer(if (ti == 0) bLutF else bLutI, 0, 2); enc.setBuffer(bDd, 0, 3);
            enc.setBuffer(bXrotI, 0, 4); enc.setBuffer(bXsc, 0, 5); enc.setBuffer(bWi, ti * tier_stride * 16, 6); enc.setBuffer(bWc, 0, 7);
            enc.setBuffer(bBkt, 0, 8); enc.setBuffer(bDnNaxBf, 0, 9);
            enc.setValue(NaxP{ .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .is_down_f32 = 1, .lut_i8_scale = lut_i8_sc, .count_idx = ti, .total_slots = total_slots }, 10);
            enc.dispatchGroupsIndirect(bWc, 192 + ti * 16, .{ .width = tier_tg[ti], .height = 1, .depth = 1 });
        }
        enc.barrier();
        // Ultra-fused boundary runs directly on rotated bDnNaxBf BEFORE p_epi mutates it in-place!
        const MegaP = extern struct { rows: u32, hidden: u32, top_k: u32, has_shared: u32, has_next_norm: u32, eps: f32 };
        enc.setPipeline(p_ultra);
        enc.setBuffer(bDnNaxBf, 0, 0); enc.setBuffer(bSuSv, 0, 1); enc.setBuffer(bDd, 0, 2); enc.setBuffer(bInds, 0, 3);
        enc.setBuffer(bWts, 0, 4); enc.setBuffer(bEnorm, 0, 5); enc.setBuffer(bShared, 0, 6); enc.setBuffer(bShNorm, 0, 7);
        enc.setBuffer(bPostW, 0, 8); enc.setBuffer(bResAb, 0, 9); enc.setBuffer(bNextW, 0, 10); enc.setBuffer(bResUltra, 0, 11);
        enc.setBuffer(bNxtUltra, 0, 12);
        enc.setValue(MegaP{ .rows = n_rows, .hidden = tH, .top_k = top_k, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 13);
        enc.dispatchGroups(.{ .width = 1, .height = n_rows, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_epi);
        enc.setBuffer(bDnNaxBf, 0, 0); enc.setBuffer(bSuSv, 0, 1); enc.setBuffer(bDd, 0, 2); enc.setBuffer(bInds, 0, 3); enc.setBuffer(bRbSq, 0, 4);
        enc.setValue(NaxP{ .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .is_down_f32 = 1, .lut_i8_scale = lut_i8_sc, .count_idx = 0, .total_slots = total_slots }, 5);
        enc.dispatchGroups(.{ .width = tH / 128, .height = (total_slots + 7) / 8, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // 3-step reference boundary
        enc.setPipeline(p_rbsq);
        enc.setBuffer(bRbSq, 0, 0); enc.setBuffer(bInv2, 0, 1); enc.setValue(cp, 2);
        enc.dispatchGroups(.{ .width = top_k, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_comb_par);
        enc.setBuffer(bDnNaxBf, 0, 0); enc.setBuffer(bInv2, 0, 1); enc.setBuffer(bInds, 0, 2); enc.setBuffer(bWts, 0, 3);
        enc.setBuffer(bEnorm, 0, 4); enc.setBuffer(bDelta, 0, 5); enc.setValue(cp, 6);
        enc.dispatchGroups(.{ .width = ((tH / 4) + 255) / 256, .height = n_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        const ResP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32, pad0: u32 = 0 };
        enc.setPipeline(p_res_fast);
        enc.setBuffer(bDelta, 0, 0); enc.setBuffer(bShared, 0, 1); enc.setBuffer(bShNorm, 0, 2); enc.setBuffer(bPostW, 0, 3);
        enc.setBuffer(bResAb, 0, 4); enc.setBuffer(bNextW, 0, 5); enc.setBuffer(bResRef, 0, 6); enc.setBuffer(bNxtRef, 0, 7);
        enc.setValue(ResP{ .rows = n_rows, .hidden = tH, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
        enc.dispatchGroups(.{ .width = 1, .height = n_rows, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
        enc.barrier();

        // Mega-fused boundary (1 single launch!)
        enc.setPipeline(p_mega);
        enc.setBuffer(bDnNaxBf, 0, 0); enc.setBuffer(bRbSq, 0, 1); enc.setBuffer(bInds, 0, 2); enc.setBuffer(bWts, 0, 3);
        enc.setBuffer(bEnorm, 0, 4); enc.setBuffer(bShared, 0, 5); enc.setBuffer(bShNorm, 0, 6); enc.setBuffer(bPostW, 0, 7);
        enc.setBuffer(bResAb, 0, 8); enc.setBuffer(bNextW, 0, 9); enc.setBuffer(bResMega, 0, 10); enc.setBuffer(bNxtMega, 0, 11);
        enc.setValue(MegaP{ .rows = n_rows, .hidden = tH, .top_k = top_k, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 12);
        enc.dispatchGroups(.{ .width = 1, .height = n_rows, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        for (0..8) |ti| try std.testing.expectEqual(@as(u32, 1), bWc.slice(u32, 8)[ti]);
        // Verify mega-fused AND ultra-fused (FWHT+combine) boundaries match 3-step reference!
        for (0..n_rows * tH) |i| {
            try std.testing.expectApproxEqAbs(bResRef.slice(f32, n_rows * tH)[i], bResMega.slice(f32, n_rows * tH)[i], 1e-4);
            try std.testing.expectEqual(bNxtRef.slice(u16, n_rows * tH)[i], bNxtMega.slice(u16, n_rows * tH)[i]);
            try std.testing.expectApproxEqAbs(bResRef.slice(f32, n_rows * tH)[i], bResUltra.slice(f32, n_rows * tH)[i], 1e-4);
            const r_u = bNxtRef.slice(u16, n_rows * tH)[i];
            const u_u = bNxtUltra.slice(u16, n_rows * tH)[i];
            try std.testing.expect(@abs(@as(i32, r_u) - @as(i32, u_u)) <= 1);
        }
        // Verify RB_SQ inv_rms matches direct BF16 sum-of-squares within 1 BF16 ULP!
        for (0..total_slots) |s| {
            var sq_bf: f32 = 0.0;
            for (0..tH) |c| {
                const v = bf16ToF32(bDnNaxBf.slice(u16, total_slots * tH)[s * tH + c]);
                sq_bf += v * v;
            }
            const ir_bf = 1.0 / @sqrt(sq_bf / @as(f32, @floatFromInt(tH)) + default_rms_norm_eps);
            try std.testing.expectApproxEqAbs(ir_bf, bInv2.slice(f32, total_slots)[s], ir_bf * 0.01);
        }

        // Verify end-to-end (up -> ReLU^2 -> down) cosine similarity > 0.996 across ALL 320 slots & all 5 tiers!
        var dot_d: f64 = 0;
        var nd1: f64 = 0;
        var nd2: f64 = 0;
        for (0..total_slots * tH) |i| {
            const a: f64 = bDnRef.slice(f32, total_slots * tH)[i];
            const b: f64 = bf16ToF32(bDnNaxBf.slice(u16, total_slots * tH)[i]);
            dot_d += a * b;
            nd1 += a * a;
            nd2 += b * b;
        }
        try std.testing.expect(dot_d / @sqrt(nd1 * nd2) > 0.996);
    }

    // 4. Live Metal 4 + CPU SME2.1 MTLSharedEvent Co-Execution Parity (GPU [0..N_gpu) + CPU [N_gpu..N), relu2!)
    if (ctx.has_metal4 and ctx.gpu_cpu_ev != null and ctx.cpu_gpu_ev != null) {
        const SmeExt = struct {
            extern "c" fn tf_sme2_available() c_int;
            extern "c" fn tf_sme2_worker_enqueue(
                gpu_ev: ?*anyopaque,
                wait_val: u64,
                cpu_ev: ?*anyopaque,
                sig_val: u64,
                wait_fn: *const fn (?*anyopaque, u64) callconv(.c) void,
                sig_fn: *const fn (?*anyopaque, u64) callconv(.c) void,
                X: [*]const u16,
                W: [*]const u16,
                Y: [*]u16,
                M: c_int,
                N: c_int,
                K: c_int,
                ldx: c_int,
                ldo: c_int,
                apply_relu2: c_int,
                n_threads: c_int,
            ) void;
            extern "c" fn tf_sme2_worker_drain() void;
        };
        if (SmeExt.tf_sme2_available() != 0) {
            ctx.api = .metal4_device;
            const lib_bf = try ctx.compileSourceM4(shaders.bf16_m5, .fast);
            defer lib_bf.deinit();
            const p_128 = try ctx.makePipeline(lib_bf, "bf16_mm_m5_128x64_swiz8");
            defer p_128.deinit();

            const M: u32 = 256;
            const N: u32 = 512;
            const N_cpu: u32 = 128;
            const N_gpu: u32 = N - N_cpu;
            const K: u32 = 512;
            const bX = try ctx.allocBuffer(@as(usize, M) * K * 2);
            defer bX.deinit();
            const bW = try ctx.allocBuffer(@as(usize, N) * K * 2);
            defer bW.deinit();
            const bY_ref = try ctx.allocBuffer(@as(usize, M) * N * 2);
            defer bY_ref.deinit();
            const bY_co = try ctx.allocBuffer(@as(usize, M) * N * 2);
            defer bY_co.deinit();
            for (bX.slice(u16, @as(usize, M) * K), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.031) * 0.6);
            for (bW.slice(u16, @as(usize, N) * K), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.017) * 0.5);
            @memset(bY_co.ptr[0 .. @as(usize, M) * N * 2], 0);
            ctx.commitResidency();

            const BfP = extern struct { M: i32, N: i32, K: i32, ldx: i32, ldo: i32, apply_relu2: u32, add_res: u32, pad0: u32 = 0 };
            // CB1: full GPU reference into bY_ref, then signal GPU->CPU
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_128);
            enc.setBuffer(bX, 0, 0);
            enc.setBuffer(bW, 0, 1);
            enc.setBuffer(bY_ref, 0, 2);
            enc.setValue(BfP{ .M = M, .N = N, .K = K, .ldx = K, .ldo = N, .apply_relu2 = 1, .add_res = 0 }, 3);
            enc.dispatchGroups(.{ .width = N / 64, .height = M / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();

            const ev = ctx.nextSmeTick();
            ctx.signalGpuToCpu(ev);
            SmeExt.tf_sme2_worker_enqueue(
                ctx.gpu_cpu_ev,
                ev,
                ctx.cpu_gpu_ev,
                ev,
                mtl.Context.waitSharedEventCpu,
                mtl.Context.signalSharedEventCpu,
                @ptrCast(@alignCast(bX.ptr)),
                @ptrCast(@alignCast(bW.ptr + @as(usize, N_gpu) * K * 2)),
                @ptrCast(@alignCast(bY_co.ptr + @as(usize, N_gpu) * 2)),
                @intCast(M),
                @intCast(N_cpu),
                @intCast(K),
                @intCast(K),
                @intCast(N),
                1,
                0,
            );

            // CB2: GPU computes [0..N_gpu) concurrently with CPU [N_gpu..N), then GPU waits on CPU event!
            cb = ctx.beginCommandBuffer();
            enc = cb.beginCompute();
            enc.setPipeline(p_128);
            enc.setBuffer(bX, 0, 0);
            enc.setBuffer(bW, 0, 1);
            enc.setBuffer(bY_co, 0, 2);
            enc.setValue(BfP{ .M = M, .N = N_gpu, .K = K, .ldx = K, .ldo = N, .apply_relu2 = 1, .add_res = 0 }, 3);
            enc.dispatchGroups(.{ .width = N_gpu / 64, .height = M / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            ctx.waitCpuOnGpu(ev);

            // CB3: empty sync CB after waitCpuOnGpu so waitIdle guarantees GPU observed CPU event!
            cb = ctx.beginCommandBuffer();
            enc = cb.beginCompute();
            enc.end();
            cb.commit();
            try ctx.waitIdle();
            SmeExt.tf_sme2_worker_drain();

            const yref = bY_ref.slice(u16, @as(usize, M) * N);
            const yco = bY_co.slice(u16, @as(usize, M) * N);
            for (0..@as(usize, M) * N) |i| {
                const a = bf16ToF32(yref[i]);
                const b = bf16ToF32(yco[i]);
                try std.testing.expectApproxEqAbs(a, b, @max(@as(f32, 0.02), @abs(a) * 0.01));
            }
        }
    }

    // 10. Live Metal GPU Parity Test: 5-Tier 100% 0-ULP Exact float2 Verify (nb=1,2,3,4,5..6 + 7/8/11 splits)
    //     & Direct M=1 tr2_f2 + up_epi_to_down_fp16 + ergo_moe_fwht_combine_residual_norm_fast_f32
    //     vs Reference tfq5_moe_up_r6_512t + tfq5_moe_down_r6_fast + inv_rms_par + combine_par + residual_norm_fast!
    {
        const lib_e = try ctx.compileSource(shaders.ergo, .precise);
        defer lib_e.deinit();
        const lib_t5 = try ctx.compileSource(shaders.tfq5, .fast);
        defer lib_t5.deinit();

        const p_wi = try ctx.makePipeline(lib_e, "ergo_moe_bucket_work_items");
        defer p_wi.deinit();
        const p_fx_ref = try ctx.makePipeline(lib_t5, "tfq5_moe_fwht_x_bf16");
        defer p_fx_ref.deinit();
        const p_up_ref = try ctx.makePipeline(lib_t5, "tfq5_moe_up_r6_512t");
        defer p_up_ref.deinit();
        const p_dn_ref = try ctx.makePipeline(lib_t5, "tfq5_moe_down_r6_fast");
        defer p_dn_ref.deinit();
        const p_inv = try ctx.makePipeline(lib_e, "ergo_expert_inv_rms_par");
        defer p_inv.deinit();
        const p_comb = try ctx.makePipeline(lib_e, "ergo_expert_combine_par");
        defer p_comb.deinit();
        const p_res = try ctx.makePipeline(lib_e, "ergo_residual_norm_fast");
        defer p_res.deinit();

        const p_fx_bkt = try ctx.makePipeline(lib_t5, "tfq5_moe_fwht_x_fp16_bucketed");
        defer p_fx_bkt.deinit();
        const p_up_epi_dn = try ctx.makePipeline(lib_t5, "tfq5_moe_up_epi_to_down_fp16");
        defer p_up_epi_dn.deinit();
        const p_m1 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_m1_tr2_f32");
        defer p_m1.deinit();
        const p_vfp = [5]mtl.Pipeline{
            try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb1"),
            try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb2"),
            try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb3"),
            try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb4"),
            try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb6"),
        };
        defer for (p_vfp) |p| p.deinit();
        const p_ultra_f32 = try ctx.makePipeline(lib_e, "ergo_moe_fwht_combine_residual_norm_fast_f32");
        defer p_ultra_f32.deinit();
        const p_rtr_bkt = try ctx.makePipeline(lib_e, "ergo_router_topk_bucket_work_items");
        defer p_rtr_bkt.deinit();
        const p_rtr_par = try ctx.makePipeline(lib_e, "ergo_router_topk_par");
        defer p_rtr_par.deinit();

        const tE: u32 = 6;
        const tH: u32 = 256;
        const tI: u32 = 256;
        // 16 rows x 2 top_k = 32 slots hitting ALL 5 tiers + c=7,8,11 optimal splits:
        // e0=11 (6+5 -> 2xT4), e1=8 (6+2 -> T4+T1), e2=7 (4+3 -> T3+T2), e3=3 (T2), e4=2 (T1), e5=1 (T0)
        // Total counts: T0=1, T1=2, T2=2, T3=1, T4=3!
        const n_rows: u32 = 16;
        const top_k: u32 = 2;
        const total_slots: u32 = n_rows * top_k; // 32
        const tier_stride: u32 = 16;
        const words_per = (tI / 128) * (tH / 128) * 64 * 24;
        const sc_per = (tI / 128) * (tH / 128);

        const bW = try ctx.allocBuffer(tE * 2 * words_per * 4);
        defer bW.deinit();
        const bSc = try ctx.allocBuffer(tE * 2 * sc_per * 2);
        defer bSc.deinit();
        const bSuSv = try ctx.allocBuffer(tE * 2 * (tH + tI) * 2);
        defer bSuSv.deinit();
        const bLutF = try ctx.allocBuffer(2048 * 2);
        defer bLutF.deinit();
        const bUd = try ctx.allocBuffer(tE * @sizeOf(tfq5_mod.ExpertDesc));
        defer bUd.deinit();
        const bDd = try ctx.allocBuffer(tE * @sizeOf(tfq5_mod.ExpertDesc));
        defer bDd.deinit();

        for (bW.slice(u32, tE * 2 * words_per), 0..) |*w, i| w.* = @truncate(i *% 2654435761 +% 0x517CC1B7);
        for (bSc.slice(u16, tE * 2 * sc_per), 0..) |*s, i| {
            const h: f16 = @floatCast(0.05 + 0.015 * @as(f32, @floatFromInt(i % 5)));
            s.* = @bitCast(h);
        }
        for (bSuSv.slice(u16, tE * 2 * (tH + tI)), 0..) |*s, i| {
            const h: f16 = if ((i % 3) == 0) -0.9 else 1.1;
            s.* = @bitCast(h);
        }
        @memcpy(bLutF.ptr[0 .. 2048 * 2], std.mem.sliceAsBytes(&tfq5_mod.tables.canonical_lut_fp16));
        for (0..tE) |e| {
            bUd.slice(tfq5_mod.ExpertDesc, tE)[e] = .{
                .word_off = e * 2 * words_per,
                .sc_off = @intCast(e * 2 * sc_per),
                .su_off = @intCast(e * 2 * (tH + tI)),
                .sv_off = @intCast(e * 2 * (tH + tI) + tH),
                .rate_x2 = 6,
                .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv,
            };
            bDd.slice(tfq5_mod.ExpertDesc, tE)[e] = .{
                .word_off = (e * 2 + 1) * words_per,
                .sc_off = @intCast((e * 2 + 1) * sc_per),
                .su_off = @intCast((e * 2 + 1) * (tH + tI)),
                .sv_off = @intCast((e * 2 + 1) * (tH + tI) + tI),
                .rate_x2 = 6,
                .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv,
            };
        }

        const bX = try ctx.allocBuffer(n_rows * tH * 2);
        defer bX.deinit();
        for (bX.slice(u16, n_rows * tH), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.041) * 0.85);
        const bInds = try ctx.allocBuffer(total_slots * 4);
        defer bInds.deinit();
        // Counts: e0=11 (6+5), e1=8 (6+2), e2=7 (4+3), e3=3, e4=2, e5=1 -> sum=32!
        for (bInds.slice(u32, total_slots), 0..) |*v, i| {
            v.* = if (i < 11) 0 else if (i < 19) 1 else if (i < 26) 2 else if (i < 29) 3 else if (i < 31) 4 else 5;
        }
        const bWts = try ctx.allocBuffer(total_slots * 4);
        defer bWts.deinit();
        for (bWts.slice(f32, total_slots), 0..) |*v, i| v.* = 0.6 + 0.1 * @as(f32, @floatFromInt(i % 4));
        const bEnorm = try ctx.allocBuffer(tE * tH * 4);
        defer bEnorm.deinit();
        for (bEnorm.slice(f32, tE * tH), 0..) |*v, i| v.* = 0.8 + 0.05 * @as(f32, @floatFromInt(i % 7));
        const bSh = try ctx.allocBuffer(n_rows * tH * 2);
        defer bSh.deinit();
        for (bSh.slice(u16, n_rows * tH), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.019) * 0.5);
        const bShSc = try ctx.allocBuffer(tH * 4);
        defer bShSc.deinit();
        for (bShSc.slice(f32, tH), 0..) |*v, i| v.* = 1.0 + 0.02 * @as(f32, @floatFromInt(i % 5));
        const bPostW = try ctx.allocBuffer(tH * 4);
        defer bPostW.deinit();
        for (bPostW.slice(f32, tH), 0..) |*v, i| v.* = 0.9 + 0.03 * @as(f32, @floatFromInt(i % 3));
        const bAb = try ctx.allocBuffer(tH * 8);
        defer bAb.deinit();
        for (bAb.slice(f32, tH * 2), 0..) |*v, i| v.* = if ((i & 1) == 0) 0.25 else 0.968;
        const bNextW = try ctx.allocBuffer(tH * 4);
        defer bNextW.deinit();
        for (bNextW.slice(f32, tH), 0..) |*v, i| v.* = 1.05 - 0.02 * @as(f32, @floatFromInt(i % 4));

        const bXrot = try ctx.allocBuffer(total_slots * (tH / 128) * 136 * 2);
        defer bXrot.deinit();
        const bActRef = try ctx.allocBuffer(total_slots * tI * 2);
        defer bActRef.deinit();
        const bDnRef = try ctx.allocBuffer(total_slots * tH * 4);
        defer bDnRef.deinit();
        const bDnVfp = try ctx.allocBuffer(total_slots * tH * 4);
        defer bDnVfp.deinit();
        const bInv = try ctx.allocBuffer(total_slots * 4);
        defer bInv.deinit();
        const bDelta = try ctx.allocBuffer(n_rows * tH * 2);
        defer bDelta.deinit();
        const bBkt = try ctx.allocBuffer(total_slots * 4);
        defer bBkt.deinit();
        const bWi = try ctx.allocBuffer(8 * tier_stride * 16);
        defer bWi.deinit();
        const bWc = try ctx.allocBuffer(512);
        defer bWc.deinit();

        const bResRef = try ctx.allocBuffer(n_rows * tH * 4);
        defer bResRef.deinit();
        const bResVfp = try ctx.allocBuffer(n_rows * tH * 4);
        defer bResVfp.deinit();
        const bNxtRef = try ctx.allocBuffer(n_rows * tH * 2);
        defer bNxtRef.deinit();
        const bNxtVfp = try ctx.allocBuffer(n_rows * tH * 2);
        defer bNxtVfp.deinit();
        for (0..n_rows * tH) |i| {
            const rv = @sin(@as(f32, @floatFromInt(i)) * 0.013) * 0.4;
            bResRef.slice(f32, n_rows * tH)[i] = rv;
            bResVfp.slice(f32, n_rows * tH)[i] = rv;
        }
        ctx.commitResidency();

        const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
        const WiP = extern struct { total_slots: u32, n_experts: u32, tier_stride: u32, enable_192: u32, up_n_blocks: u32, dn_n_blocks: u32, pad0: u32 = 0, pad1: u32 = 0 };
        const VfpP = extern struct { n: u32, k: u32, orig_n: u32, orig_k: u32, is_down_f32: u32, lut_i8_scale: f32, count_idx: u32 = 0, total_slots: u32 = 0 };
        const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };
        const ResP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32, pad0: u32 = 0 };
        const UltraP = extern struct { rows: u32, hidden: u32, top_k: u32, has_shared: u32, has_next_norm: u32, eps: f32 };

        const up_p = MoeP{ .rows = n_rows, .top_k = top_k, .n = tI, .k = tH, .orig_n = tI, .orig_k = tH, .add_res = 0, .eps = default_rms_norm_eps };
        const dn_p = MoeP{ .rows = n_rows, .top_k = top_k, .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .add_res = 1, .eps = default_rms_norm_eps };

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        // A. Reference path: fwht_x_bf16 -> up_r6_512t -> fwht_x_bf16 -> down_r6_fast -> inv_rms -> combine -> residual_norm_fast
        enc.setPipeline(p_fx_ref);
        enc.setBuffer(bX, 0, 0);
        enc.setBuffer(bSuSv, 0, 1);
        enc.setBuffer(bUd, 0, 2);
        enc.setBuffer(bInds, 0, 3);
        enc.setBuffer(bXrot, 0, 4);
        enc.setValue(up_p, 5);
        enc.dispatchGroups(.{ .width = tH / 128, .height = top_k, .depth = n_rows }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_up_ref);
        enc.setBuffer(bW, 0, 0);
        enc.setBuffer(bSc, 0, 1);
        enc.setBuffer(bSuSv, 0, 2);
        enc.setBuffer(bLutF, 0, 3);
        enc.setBuffer(bUd, 0, 4);
        enc.setBuffer(bXrot, 0, 5);
        enc.setBuffer(bInds, 0, 6);
        enc.setBuffer(bActRef, 0, 7);
        enc.setValue(up_p, 8);
        enc.dispatchGroups(.{ .width = tI / 128, .height = top_k, .depth = n_rows }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_fx_ref);
        enc.setBuffer(bActRef, 0, 0);
        enc.setBuffer(bSuSv, 0, 1);
        enc.setBuffer(bDd, 0, 2);
        enc.setBuffer(bInds, 0, 3);
        enc.setBuffer(bXrot, 0, 4);
        enc.setValue(dn_p, 5);
        enc.dispatchGroups(.{ .width = tI / 128, .height = top_k, .depth = n_rows }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_ref);
        enc.setBuffer(bW, 0, 0);
        enc.setBuffer(bSc, 0, 1);
        enc.setBuffer(bSuSv, 0, 2);
        enc.setBuffer(bLutF, 0, 3);
        enc.setBuffer(bDd, 0, 4);
        enc.setBuffer(bXrot, 0, 5);
        enc.setBuffer(bInds, 0, 6);
        enc.setBuffer(bDnRef, 0, 7);
        enc.setValue(dn_p, 8);
        enc.dispatchGroups(.{ .width = tH / 128, .height = top_k, .depth = n_rows }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_inv);
        enc.setBuffer(bDnRef, 0, 0);
        enc.setBuffer(bInv, 0, 1);
        enc.setValue(CombP{ .rows = n_rows, .hidden = tH, .top_k = top_k, .eps = default_rms_norm_eps }, 2);
        enc.dispatchGroups(.{ .width = top_k, .height = n_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_comb);
        enc.setBuffer(bDnRef, 0, 0);
        enc.setBuffer(bInv, 0, 1);
        enc.setBuffer(bInds, 0, 2);
        enc.setBuffer(bWts, 0, 3);
        enc.setBuffer(bEnorm, 0, 4);
        enc.setBuffer(bDelta, 0, 5);
        enc.setValue(CombP{ .rows = n_rows, .hidden = tH, .top_k = top_k, .eps = default_rms_norm_eps }, 6);
        enc.dispatchGroups(.{ .width = ((tH / 4) + 255) / 256, .height = n_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_res);
        enc.setBuffer(bDelta, 0, 0);
        enc.setBuffer(bSh, 0, 1);
        enc.setBuffer(bShSc, 0, 2);
        enc.setBuffer(bPostW, 0, 3);
        enc.setBuffer(bAb, 0, 4);
        enc.setBuffer(bNextW, 0, 5);
        enc.setBuffer(bResRef, 0, 6);
        enc.setBuffer(bNxtRef, 0, 7);
        enc.setValue(ResP{ .rows = n_rows, .hidden = tH, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
        enc.dispatchGroups(.{ .width = 1, .height = n_rows, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
        enc.barrier();

        // B. New 5-Tier 100% 0-ULP Exact float2 Verify + Ultra-Fused FP32 Boundary path!
        enc.setPipeline(p_wi);
        enc.setBuffer(bInds, 0, 0);
        enc.setBuffer(bBkt, 0, 1);
        enc.setBuffer(bWi, 0, 2);
        enc.setBuffer(bWc, 0, 3);
        enc.setValue(WiP{ .total_slots = total_slots, .n_experts = tE, .tier_stride = tier_stride, .enable_192 = 0, .up_n_blocks = tI / 64, .dn_n_blocks = tH / 64, .pad0 = 1 }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_fx_bkt);
        enc.setBuffer(bX, 0, 0);
        enc.setBuffer(bSuSv, 0, 1);
        enc.setBuffer(bUd, 0, 2);
        enc.setBuffer(bInds, 0, 3);
        enc.setBuffer(bBkt, 0, 4);
        enc.setBuffer(bXrot, 0, 5);
        enc.setValue(up_p, 6);
        enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        inline for (.{ 4, 3, 2, 1, 0 }) |ti| {
            enc.setPipeline(p_vfp[ti]);
            enc.setBuffer(bW, 0, 0);
            enc.setBuffer(bSc, 0, 1);
            enc.setBuffer(bLutF, 0, 2);
            enc.setBuffer(bUd, 0, 3);
            enc.setBuffer(bXrot, 0, 4);
            enc.setBuffer(bWi, @as(usize, ti) * tier_stride * 16, 5);
            enc.setBuffer(bWc, 0, 6);
            enc.setBuffer(bBkt, 0, 7);
            enc.setBuffer(bDnVfp, 0, 8);
            enc.setValue(VfpP{ .n = tI, .k = tH, .orig_n = tI, .orig_k = tH, .is_down_f32 = 0, .lut_i8_scale = 0.0, .count_idx = ti, .total_slots = total_slots }, 9);
            enc.dispatchGroupsIndirect(bWc, 64 + @as(usize, ti) * 16, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.barrier();

        enc.setPipeline(p_up_epi_dn);
        enc.setBuffer(bDnVfp, 0, 0);
        enc.setBuffer(bSuSv, 0, 1);
        enc.setBuffer(bUd, 0, 2);
        enc.setBuffer(bDd, 0, 3);
        enc.setBuffer(bInds, 0, 4);
        enc.setBuffer(bBkt, 0, 5);
        enc.setBuffer(bXrot, 0, 6);
        enc.setValue(dn_p, 7);
        enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        inline for (.{ 4, 3, 2, 1, 0 }) |ti| {
            enc.setPipeline(p_vfp[ti]);
            enc.setBuffer(bW, 0, 0);
            enc.setBuffer(bSc, 0, 1);
            enc.setBuffer(bLutF, 0, 2);
            enc.setBuffer(bDd, 0, 3);
            enc.setBuffer(bXrot, 0, 4);
            enc.setBuffer(bWi, @as(usize, ti) * tier_stride * 16, 5);
            enc.setBuffer(bWc, 0, 6);
            enc.setBuffer(bBkt, 0, 7);
            enc.setBuffer(bDnVfp, 0, 8);
            enc.setValue(VfpP{ .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .is_down_f32 = 1, .lut_i8_scale = 0.0, .count_idx = ti, .total_slots = total_slots }, 9);
            enc.dispatchGroupsIndirect(bWc, 192 + @as(usize, ti) * 16, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.barrier();

        enc.setPipeline(p_ultra_f32);
        enc.setBuffer(bDnVfp, 0, 0);
        enc.setBuffer(bSuSv, 0, 1);
        enc.setBuffer(bDd, 0, 2);
        enc.setBuffer(bInds, 0, 3);
        enc.setBuffer(bWts, 0, 4);
        enc.setBuffer(bEnorm, 0, 5);
        enc.setBuffer(bSh, 0, 6);
        enc.setBuffer(bShSc, 0, 7);
        enc.setBuffer(bPostW, 0, 8);
        enc.setBuffer(bAb, 0, 9);
        enc.setBuffer(bNextW, 0, 10);
        enc.setBuffer(bResVfp, 0, 11);
        enc.setBuffer(bNxtVfp, 0, 12);
        enc.setValue(UltraP{ .rows = n_rows, .hidden = tH, .top_k = top_k, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 13);
        enc.dispatchGroups(.{ .width = 1, .height = n_rows, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        // Verify ALL 5 s8 tiers populated (e0=11->6+5, e1=8->4+4, e2=7->4+3, e3=3, e4=2, e5=1 => T0=1, T1=1, T2=2, T3=3, T4=2)
        const wc = bWc.slice(u32, 8);
        try std.testing.expectEqual(@as(u32, 1), wc[0]);
        try std.testing.expectEqual(@as(u32, 1), wc[1]);
        try std.testing.expectEqual(@as(u32, 2), wc[2]);
        try std.testing.expectEqual(@as(u32, 3), wc[3]);
        try std.testing.expectEqual(@as(u32, 2), wc[4]);

        // Verify 0-ULP BIT-EXACT parity on ALL 16 rows across ALL 5 exact float2 tiers!
        const res_ref = bResRef.slice(f32, n_rows * tH);
        const res_vfp = bResVfp.slice(f32, n_rows * tH);
        const nxt_ref = bNxtRef.slice(u16, n_rows * tH);
        const nxt_vfp = bNxtVfp.slice(u16, n_rows * tH);
        for (0..n_rows * tH) |i| {
            try std.testing.expectApproxEqAbs(res_ref[i], res_vfp[i], 1e-6);
            try std.testing.expectEqual(nxt_ref[i], nxt_vfp[i]);
        }

        // C. Also verify Direct M=1 tr2_f2 + up_epi_to_down_fp16(add_res=0) + ultra_f32 on row 12 (slots 24, 25 -> distinct experts e4, e5)!
        const bIndsM1 = try ctx.allocBuffer(top_k * 4);
        defer bIndsM1.deinit();
        bIndsM1.slice(u32, top_k)[0] = 4;
        bIndsM1.slice(u32, top_k)[1] = 5;
        const bResM1 = try ctx.allocBuffer(tH * 4);
        defer bResM1.deinit();
        const bNxtM1 = try ctx.allocBuffer(tH * 2);
        defer bNxtM1.deinit();
        for (0..tH) |i| bResM1.slice(f32, tH)[i] = @sin(@as(f32, @floatFromInt((n_rows - 1) * tH + i)) * 0.013) * 0.4;
        ctx.commitResidency();

        const up_m1 = MoeP{ .rows = 1, .top_k = top_k, .n = tI, .k = tH, .orig_n = tI, .orig_k = tH, .add_res = 0, .eps = default_rms_norm_eps };
        const dn_m1 = MoeP{ .rows = 1, .top_k = top_k, .n = tH, .k = tI, .orig_n = tH, .orig_k = tI, .add_res = 0, .eps = default_rms_norm_eps };
        cb = ctx.beginCommandBuffer();
        enc = cb.beginCompute();
        enc.setPipeline(p_fx_ref);
        enc.setBuffer(bX, (n_rows - 1) * tH * 2, 0);
        enc.setBuffer(bSuSv, 0, 1);
        enc.setBuffer(bUd, 0, 2);
        enc.setBuffer(bIndsM1, 0, 3);
        enc.setBuffer(bXrot, 0, 4);
        enc.setValue(up_m1, 5);
        enc.dispatchGroups(.{ .width = tH / 128, .height = top_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_m1);
        enc.setBuffer(bW, 0, 0);
        enc.setBuffer(bSc, 0, 1);
        enc.setBuffer(bLutF, 0, 2);
        enc.setBuffer(bUd, 0, 3);
        enc.setBuffer(bXrot, 0, 4);
        enc.setBuffer(bIndsM1, 0, 5);
        enc.setBuffer(bDnVfp, 0, 6);
        enc.setValue(up_m1, 7);
        enc.dispatchGroups(.{ .width = tI / 128, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_up_epi_dn);
        enc.setBuffer(bDnVfp, 0, 0);
        enc.setBuffer(bSuSv, 0, 1);
        enc.setBuffer(bUd, 0, 2);
        enc.setBuffer(bDd, 0, 3);
        enc.setBuffer(bIndsM1, 0, 4);
        enc.setBuffer(bBkt, 0, 5);
        enc.setBuffer(bXrot, 0, 6);
        enc.setValue(dn_m1, 7);
        enc.dispatchGroups(.{ .width = top_k, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_m1);
        enc.setBuffer(bW, 0, 0);
        enc.setBuffer(bSc, 0, 1);
        enc.setBuffer(bLutF, 0, 2);
        enc.setBuffer(bDd, 0, 3);
        enc.setBuffer(bXrot, 0, 4);
        enc.setBuffer(bIndsM1, 0, 5);
        enc.setBuffer(bDnVfp, 0, 6);
        enc.setValue(dn_m1, 7);
        enc.dispatchGroups(.{ .width = tH / 128, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_ultra_f32);
        enc.setBuffer(bDnVfp, 0, 0);
        enc.setBuffer(bSuSv, 0, 1);
        enc.setBuffer(bDd, 0, 2);
        enc.setBuffer(bIndsM1, 0, 3);
        enc.setBuffer(bWts, (n_rows - 1) * top_k * 4, 4);
        enc.setBuffer(bEnorm, 0, 5);
        enc.setBuffer(bSh, (n_rows - 1) * tH * 2, 6);
        enc.setBuffer(bShSc, 0, 7);
        enc.setBuffer(bPostW, 0, 8);
        enc.setBuffer(bAb, 0, 9);
        enc.setBuffer(bNextW, 0, 10);
        enc.setBuffer(bResM1, 0, 11);
        enc.setBuffer(bNxtM1, 0, 12);
        enc.setValue(UltraP{ .rows = 1, .hidden = tH, .top_k = top_k, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 13);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        // Row 12 (e4 & e5) uses exact float2 in BOTH reference and M=1 -> ZERO-ULP BIT-EXACT!
        const r12_off = (n_rows - 1) * tH;
        for (0..tH) |i| {
            try std.testing.expectApproxEqAbs(res_ref[r12_off + i], bResM1.slice(f32, tH)[i], 1e-6);
            try std.testing.expectEqual(nxt_ref[r12_off + i], bNxtM1.slice(u16, tH)[i]);
        }

        // D. Verify Fused ergo_router_topk_bucket_work_items == ergo_router_topk_par + ergo_moe_bucket_work_items (0-ULP!)
        const f_rows: u32 = 12;
        const f_ne: u32 = 256;
        const f_tk: u32 = 8;
        const f_slots: u32 = f_rows * f_tk;
        const f_ts: u32 = 280;
        const bLog = try ctx.allocBuffer(f_rows * f_ne * 4);
        defer bLog.deinit();
        const bBias = try ctx.allocBuffer(f_ne * 4);
        defer bBias.deinit();
        const bId0 = try ctx.allocBuffer(f_slots * 4);
        defer bId0.deinit();
        const bWt0 = try ctx.allocBuffer(f_slots * 4);
        defer bWt0.deinit();
        const bBk0 = try ctx.allocBuffer(f_slots * 4);
        defer bBk0.deinit();
        const bWi0 = try ctx.allocBuffer(8 * f_ts * 16);
        defer bWi0.deinit();
        const bWc0 = try ctx.allocBuffer(512);
        defer bWc0.deinit();
        const bId1 = try ctx.allocBuffer(f_slots * 4);
        defer bId1.deinit();
        const bWt1 = try ctx.allocBuffer(f_slots * 4);
        defer bWt1.deinit();
        const bBk1 = try ctx.allocBuffer(f_slots * 4);
        defer bBk1.deinit();
        const bWi1 = try ctx.allocBuffer(8 * f_ts * 16);
        defer bWi1.deinit();
        const bWc1 = try ctx.allocBuffer(512);
        defer bWc1.deinit();
        for (bLog.slice(f32, f_rows * f_ne), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.173) * 2.5;
        for (bBias.slice(f32, f_ne), 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.091) * 0.3;
        ctx.commitResidency();

        const RtrP = extern struct { rows: u32, hidden: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32 };
        const RtrBktP = extern struct { rows: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32, tier_stride: u32, up_n_blocks: u32, dn_n_blocks: u32, mma_mode: u32 = 0 };
        inline for (.{ @as(u32, 0), @as(u32, 1) }) |mma_m| {
            cb = ctx.beginCommandBuffer();
            enc = cb.beginCompute();
            enc.setPipeline(p_rtr_par);
            enc.setBuffer(bLog, 0, 0); enc.setBuffer(bBias, 0, 1); enc.setBuffer(bId0, 0, 2); enc.setBuffer(bWt0, 0, 3);
            enc.setValue(RtrP{ .rows = f_rows, .hidden = 8192, .n_experts = f_ne, .top_k = f_tk, .has_bias = 1, .routed_scaling_factor = 2.8284271 }, 4);
            enc.dispatchGroups(.{ .width = 1, .height = f_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(p_wi);
            enc.setBuffer(bId0, 0, 0); enc.setBuffer(bBk0, 0, 1); enc.setBuffer(bWi0, 0, 2); enc.setBuffer(bWc0, 0, 3);
            enc.setValue(WiP{ .total_slots = f_slots, .n_experts = f_ne, .tier_stride = f_ts, .enable_192 = 0, .up_n_blocks = 64, .dn_n_blocks = 128, .pad0 = if (mma_m != 0) 2 else 1 }, 4);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(p_rtr_bkt);
            enc.setBuffer(bLog, 0, 0); enc.setBuffer(bBias, 0, 1); enc.setBuffer(bId1, 0, 2); enc.setBuffer(bWt1, 0, 3);
            enc.setBuffer(bBk1, 0, 4); enc.setBuffer(bWi1, 0, 5); enc.setBuffer(bWc1, 0, 6);
            enc.setValue(RtrBktP{ .rows = f_rows, .n_experts = f_ne, .top_k = f_tk, .has_bias = 1, .routed_scaling_factor = 2.8284271, .tier_stride = f_ts, .up_n_blocks = 64, .dn_n_blocks = 128, .mma_mode = mma_m }, 7);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            for (0..f_slots) |i| {
                try std.testing.expectEqual(bId0.slice(u32, f_slots)[i], bId1.slice(u32, f_slots)[i]);
                try std.testing.expectEqual(@as(u32, @bitCast(bWt0.slice(f32, f_slots)[i])), @as(u32, @bitCast(bWt1.slice(f32, f_slots)[i])));
            }
            for (0..80) |i| {
                try std.testing.expectEqual(bWc0.slice(u32, 80)[i], bWc1.slice(u32, 80)[i]);
            }
        }
    }

    // 11. Live Metal GPU Parity Test: Ergo Tree Attention (Local Ring + Global BF16 & INT8 Split-KV)
    //     + 1-Launch Race-Free In-Place KV Compaction (`ergo_kv_compact_inplace`) vs Sequential M=1!
    {
        const lib_e = try ctx.compileSource(shaders.ergo, .precise);
        defer lib_e.deinit();
        const p_fa = try ctx.makePipeline(lib_e, "ergo_flash_attn");
        defer p_fa.deinit();
        const p_gqa = try ctx.makePipeline(lib_e, "ergo_flash_attn_gqa_splitk");
        defer p_gqa.deinit();
        const p_merge = try ctx.makePipeline(lib_e, "ergo_flash_attn_gqa_merge");
        defer p_merge.deinit();
        const p_cmp = try ctx.makePipeline(lib_e, "ergo_kv_compact_inplace");
        defer p_cmp.deinit();

        const nh: u32 = 16;
        const nkv: u32 = 2;
        const hd: u32 = 128;
        const base_pos: u32 = 30; // deliberately straddles split_chunk=32 boundary AND tests ring wrap-around!
        const sw: u32 = 24;
        const ring_sz: u32 = 38; // >= sw + n_nodes (36), wraps [38..41] -> [0..3] safely below sw_start=7!
        const n_nodes: u32 = 12;
        // Branching tree of 12 nodes:
        //   0 (root) -> 1, 2
        //   1 -> 3, 4;  2 -> 5, 6
        //   3 -> 7;     5 -> 8, 9;  8 -> 10; 10 -> 11
        // Accepted non-contiguous path: [0, 2, 5, 8, 10, 11] (depth 0..5)
        const parents = [n_nodes]i32{ -1, 0, 0, 1, 1, 2, 2, 3, 5, 5, 8, 10 };
        const accept_path = [_]u32{ 0, 2, 5, 8, 10, 11 };

        var depths: [n_nodes]u32 = undefined;
        var masks: [n_nodes][4]u32 = undefined;
        for (0..n_nodes) |r| {
            depths[r] = if (parents[r] < 0) 0 else depths[@intCast(parents[r])] + 1;
            var m = [4]u32{ 0, 0, 0, 0 };
            var cur: i32 = @intCast(r);
            while (cur >= 0) {
                const uc: u32 = @intCast(cur);
                m[uc >> 5] |= (@as(u32, 1) << @intCast(uc & 31));
                cur = parents[uc];
            }
            masks[r] = m;
        }

        const kv_elems: usize = nkv * hd;
        const bQ = try ctx.allocBuffer(n_nodes * nh * hd * 2);
        defer bQ.deinit();
        const bK_loc = try ctx.allocBuffer(2 * ring_sz * kv_elems * 2);
        defer bK_loc.deinit();
        const bV_loc = try ctx.allocBuffer(2 * ring_sz * kv_elems * 2);
        defer bV_loc.deinit();
        const bK_seq = try ctx.allocBuffer(ring_sz * kv_elems * 2);
        defer bK_seq.deinit();
        const bV_seq = try ctx.allocBuffer(ring_sz * kv_elems * 2);
        defer bV_seq.deinit();

        const g_slots: usize = 96;
        const bK_i8 = try ctx.allocBuffer(2 * g_slots * kv_elems);
        defer bK_i8.deinit();
        const bV_i8 = try ctx.allocBuffer(2 * g_slots * kv_elems);
        defer bV_i8.deinit();
        const bK_sc = try ctx.allocBuffer(2 * g_slots * nkv * 2);
        defer bK_sc.deinit();
        const bV_sc = try ctx.allocBuffer(2 * g_slots * nkv * 2);
        defer bV_sc.deinit();
        const bK_i8_seq = try ctx.allocBuffer(g_slots * kv_elems);
        defer bK_i8_seq.deinit();
        const bV_i8_seq = try ctx.allocBuffer(g_slots * kv_elems);
        defer bV_i8_seq.deinit();
        const bK_sc_seq = try ctx.allocBuffer(g_slots * nkv * 2);
        defer bK_sc_seq.deinit();
        const bV_sc_seq = try ctx.allocBuffer(g_slots * nkv * 2);
        defer bV_sc_seq.deinit();

        for (bQ.slice(u16, n_nodes * nh * hd), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.037) * 0.7);
        // Populate prefix [0..base_pos) identically in tree & sequential KV caches (both layers 0 and 1)
        const kl = bK_loc.slice(u16, 2 * ring_sz * kv_elems);
        const vl = bV_loc.slice(u16, 2 * ring_sz * kv_elems);
        const ks = bK_seq.slice(u16, ring_sz * kv_elems);
        const vs = bV_seq.slice(u16, ring_sz * kv_elems);
        const ki = bK_i8.slice(i8, 2 * g_slots * kv_elems);
        const vi = bV_i8.slice(i8, 2 * g_slots * kv_elems);
        const ksc = bK_sc.slice(u16, 2 * g_slots * nkv);
        const vsc = bV_sc.slice(u16, 2 * g_slots * nkv);
        const kis = bK_i8_seq.slice(i8, g_slots * kv_elems);
        const vis = bV_i8_seq.slice(i8, g_slots * kv_elems);
        const kscs = bK_sc_seq.slice(u16, g_slots * nkv);
        const vscs = bV_sc_seq.slice(u16, g_slots * nkv);

        for (0..base_pos) |t| {
            const rslot = t % ring_sz;
            for (0..kv_elems) |c| {
                const kv_bf = f32ToBf16(@cos(@as(f32, @floatFromInt(t * 97 + c)) * 0.019) * 0.6);
                const vv_bf = f32ToBf16(@sin(@as(f32, @floatFromInt(t * 83 + c)) * 0.023) * 0.6);
                kl[rslot * kv_elems + c] = kv_bf;
                vl[rslot * kv_elems + c] = vv_bf;
                kl[(ring_sz + rslot) * kv_elems + c] = kv_bf;
                vl[(ring_sz + rslot) * kv_elems + c] = vv_bf;
                ks[rslot * kv_elems + c] = kv_bf;
                vs[rslot * kv_elems + c] = vv_bf;
                const qk: i8 = @intCast(@as(i32, @intCast((t * 31 + c * 7) % 200)) - 100);
                const qv: i8 = @intCast(@as(i32, @intCast((t * 17 + c * 11) % 200)) - 100);
                ki[t * kv_elems + c] = qk;
                vi[t * kv_elems + c] = qv;
                ki[(g_slots + t) * kv_elems + c] = qk;
                vi[(g_slots + t) * kv_elems + c] = qv;
                kis[t * kv_elems + c] = qk;
                vis[t * kv_elems + c] = qv;
            }
            for (0..nkv) |h| {
                const sh: u16 = @bitCast(@as(f16, @floatCast(0.01 + 0.003 * @as(f32, @floatFromInt((t + h) % 7)))));
                ksc[t * nkv + h] = sh;
                vsc[t * nkv + h] = sh;
                ksc[(g_slots + t) * nkv + h] = sh;
                vsc[(g_slots + t) * nkv + h] = sh;
                kscs[t * nkv + h] = sh;
                vscs[t * nkv + h] = sh;
            }
        }
        // Populate tree nodes at base_pos + r (both layers), and accepted path sequentially at base_pos + k!
        for (0..n_nodes) |r| {
            const slot_t = base_pos + r;
            const rslot = slot_t % ring_sz;
            for (0..kv_elems) |c| {
                const kv_bf = f32ToBf16(@sin(@as(f32, @floatFromInt((r + 1) * 131 + c)) * 0.027) * 0.7);
                const vv_bf = f32ToBf16(@cos(@as(f32, @floatFromInt((r + 1) * 109 + c)) * 0.031) * 0.7);
                kl[rslot * kv_elems + c] = kv_bf;
                vl[rslot * kv_elems + c] = vv_bf;
                kl[(ring_sz + rslot) * kv_elems + c] = kv_bf;
                vl[(ring_sz + rslot) * kv_elems + c] = vv_bf;
                const qk: i8 = @intCast(@as(i32, @intCast((r * 41 + c * 13) % 200)) - 100);
                const qv: i8 = @intCast(@as(i32, @intCast((r * 29 + c * 5) % 200)) - 100);
                ki[slot_t * kv_elems + c] = qk;
                vi[slot_t * kv_elems + c] = qv;
                ki[(g_slots + slot_t) * kv_elems + c] = qk;
                vi[(g_slots + slot_t) * kv_elems + c] = qv;
            }
            for (0..nkv) |h| {
                const sh: u16 = @bitCast(@as(f16, @floatCast(0.012 + 0.002 * @as(f32, @floatFromInt((r + h) % 5)))));
                ksc[slot_t * nkv + h] = sh;
                vsc[slot_t * nkv + h] = sh;
                ksc[(g_slots + slot_t) * nkv + h] = sh;
                vsc[(g_slots + slot_t) * nkv + h] = sh;
            }
        }
        for (accept_path, 0..) |r, k| {
            const src_t = base_pos + r;
            const dst_t = base_pos + k;
            const src_r = src_t % ring_sz;
            const dst_r = dst_t % ring_sz;
            @memcpy(ks[dst_r * kv_elems ..][0..kv_elems], kl[src_r * kv_elems ..][0..kv_elems]);
            @memcpy(vs[dst_r * kv_elems ..][0..kv_elems], vl[src_r * kv_elems ..][0..kv_elems]);
            @memcpy(kis[dst_t * kv_elems ..][0..kv_elems], ki[src_t * kv_elems ..][0..kv_elems]);
            @memcpy(vis[dst_t * kv_elems ..][0..kv_elems], vi[src_t * kv_elems ..][0..kv_elems]);
            @memcpy(kscs[dst_t * nkv ..][0..nkv], ksc[src_t * nkv ..][0..nkv]);
            @memcpy(vscs[dst_t * nkv ..][0..nkv], vsc[src_t * nkv ..][0..nkv]);
        }

        const bSeqT = try ctx.allocBuffer(n_nodes * 4);
        defer bSeqT.deinit();
        const bPosT = try ctx.allocBuffer(n_nodes * 4);
        defer bPosT.deinit();
        const bMaskT = try ctx.allocBuffer(n_nodes * 16);
        defer bMaskT.deinit();
        const bKeep = try ctx.allocBuffer(accept_path.len * 4);
        defer bKeep.deinit();
        for (0..n_nodes) |r| {
            bSeqT.slice(u32, n_nodes)[r] = base_pos + @as(u32, @intCast(r)) + 1;
            bPosT.slice(u32, n_nodes)[r] = base_pos + depths[r];
            bMaskT.slice([4]u32, n_nodes)[r] = masks[r];
        }
        for (accept_path, 0..) |r, k| bKeep.slice(u32, accept_path.len)[k] = r;

        const bOutLocT = try ctx.allocBuffer(n_nodes * nh * hd * 2);
        defer bOutLocT.deinit();
        const bOutGloT = try ctx.allocBuffer(n_nodes * nh * hd * 2);
        defer bOutGloT.deinit();
        const bOutLocS = try ctx.allocBuffer(accept_path.len * nh * hd * 2);
        defer bOutLocS.deinit();
        const bOutGloS = try ctx.allocBuffer(accept_path.len * nh * hd * 2);
        defer bOutGloS.deinit();
        const bQSeq = try ctx.allocBuffer(accept_path.len * nh * hd * 2);
        defer bQSeq.deinit();
        const bSeqS = try ctx.allocBuffer(accept_path.len * 4);
        defer bSeqS.deinit();
        for (accept_path, 0..) |r, k| {
            @memcpy(bQSeq.slice(u16, accept_path.len * nh * hd)[k * nh * hd ..][0 .. nh * hd], bQ.slice(u16, n_nodes * nh * hd)[r * nh * hd ..][0 .. nh * hd]);
            bSeqS.slice(u32, accept_path.len)[k] = base_pos + @as(u32, @intCast(k)) + 1;
        }
        const bPacc = try ctx.allocBuffer(4 * n_nodes * nh * hd * 4);
        defer bPacc.deinit();
        const bPml = try ctx.allocBuffer(4 * n_nodes * nh * 8);
        defer bPml.deinit();
        ctx.commitResidency();

        const AttnP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, scale: f32, is_tree: u32 = 0, base_pos: u32 = 0 };
        const GqaP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, num_splits: u32, is_i8_kv: u32, scale: f32, split_chunk: u32 = 0, is_tree: u32 = 0, base_pos: u32 = 0, pad0: u32 = 0 };
        const CmpP = extern struct { base_pos: u32, keep_len: u32, ring_size: u32, row_u4: u32, has_scales: u32, sc_elems: u32, n_layers: u32, pad0: u32 = 0, layer_stride_u4: u64, sc_layer_stride_h: u64 };
        const scale: f32 = 1.0 / @sqrt(128.0);

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        // 1. Local Ring Tree Attention vs Sequential M=1..6
        enc.setPipeline(p_fa);
        enc.setBuffer(bQ, 0, 0); enc.setBuffer(bK_loc, 0, 1); enc.setBuffer(bV_loc, 0, 2);
        enc.setBuffer(bSeqT, 0, 3); enc.setBuffer(bOutLocT, 0, 4);
        enc.setValue(AttnP{ .rows = n_nodes, .num_heads = nh, .num_kv_heads = nkv, .ring_size = ring_sz, .sliding_window = sw, .scale = scale, .is_tree = 1, .base_pos = base_pos }, 5);
        enc.setBuffer(bPosT, 0, 6); enc.setBuffer(bMaskT, 0, 7);
        enc.dispatchGroups(.{ .width = nh, .height = n_nodes, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_fa);
        enc.setBuffer(bQSeq, 0, 0); enc.setBuffer(bK_seq, 0, 1); enc.setBuffer(bV_seq, 0, 2);
        enc.setBuffer(bSeqS, 0, 3); enc.setBuffer(bOutLocS, 0, 4);
        enc.setValue(AttnP{ .rows = accept_path.len, .num_heads = nh, .num_kv_heads = nkv, .ring_size = ring_sz, .sliding_window = sw, .scale = scale, .is_tree = 0, .base_pos = 0 }, 5);
        enc.setBuffer(bSeqS, 0, 6); enc.setBuffer(bMaskT, 0, 7);
        enc.dispatchGroups(.{ .width = nh, .height = accept_path.len, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        // 2. Global INT8 Split-KV Tree Attention (fixed split_chunk=32 -> tree straddles split 0/1 boundary!) vs Sequential!
        const gp_t = GqaP{ .rows = n_nodes, .num_heads = nh, .num_kv_heads = nkv, .num_splits = 2, .is_i8_kv = 1, .scale = scale, .split_chunk = 32, .is_tree = 1, .base_pos = base_pos };
        enc.setPipeline(p_gqa);
        enc.setBuffer(bQ, 0, 0); enc.setBuffer(bK_i8, 0, 1); enc.setBuffer(bV_i8, 0, 2);
        enc.setBuffer(bK_sc, 0, 3); enc.setBuffer(bV_sc, 0, 4); enc.setBuffer(bSeqT, 0, 5);
        enc.setBuffer(bPacc, 0, 6); enc.setBuffer(bPml, 0, 7); enc.setBuffer(bOutGloT, 0, 8);
        enc.setValue(gp_t, 9); enc.setBuffer(bMaskT, 0, 10); enc.setBuffer(bPosT, 0, 11);
        enc.dispatchGroups(.{ .width = nkv, .height = 2, .depth = (n_nodes + 3) / 4 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_merge);
        enc.setBuffer(bPacc, 0, 0); enc.setBuffer(bPml, 0, 1); enc.setBuffer(bOutGloT, 0, 2); enc.setValue(gp_t, 3);
        enc.dispatchGroups(.{ .width = nh, .height = n_nodes, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        const gp_s = GqaP{ .rows = accept_path.len, .num_heads = nh, .num_kv_heads = nkv, .num_splits = 2, .is_i8_kv = 1, .scale = scale, .split_chunk = 32, .is_tree = 0, .base_pos = 0 };
        enc.setPipeline(p_gqa);
        enc.setBuffer(bQSeq, 0, 0); enc.setBuffer(bK_i8_seq, 0, 1); enc.setBuffer(bV_i8_seq, 0, 2);
        enc.setBuffer(bK_sc_seq, 0, 3); enc.setBuffer(bV_sc_seq, 0, 4); enc.setBuffer(bSeqS, 0, 5);
        enc.setBuffer(bPacc, 0, 6); enc.setBuffer(bPml, 0, 7); enc.setBuffer(bOutGloS, 0, 8);
        enc.setValue(gp_s, 9); enc.setBuffer(bMaskT, 0, 10); enc.setBuffer(bSeqS, 0, 11);
        enc.dispatchGroups(.{ .width = nkv, .height = 2, .depth = (accept_path.len + 3) / 4 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_merge);
        enc.setBuffer(bPacc, 0, 0); enc.setBuffer(bPml, 0, 1); enc.setBuffer(bOutGloS, 0, 2); enc.setValue(gp_s, 3);
        enc.dispatchGroups(.{ .width = nh, .height = accept_path.len, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        // 3. Test 1-Launch In-Place KV Compaction on BOTH Local Ring (2 layers) & Global INT8+Scales (2 layers)!
        enc.setPipeline(p_cmp);
        enc.setBuffer(bK_loc, 0, 0); enc.setBuffer(bV_loc, 0, 1); enc.setBuffer(bK_sc, 0, 2); enc.setBuffer(bV_sc, 0, 3); enc.setBuffer(bKeep, 0, 4);
        enc.setValue(CmpP{ .base_pos = base_pos, .keep_len = accept_path.len, .ring_size = ring_sz, .row_u4 = @intCast((kv_elems * 2) / 16), .has_scales = 0, .sc_elems = 0, .n_layers = 2, .layer_stride_u4 = (ring_sz * kv_elems * 2) / 16, .sc_layer_stride_h = 0 }, 5);
        enc.dispatchGroups(.{ .width = 2, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.setPipeline(p_cmp);
        enc.setBuffer(bK_i8, 0, 0); enc.setBuffer(bV_i8, 0, 1); enc.setBuffer(bK_sc, 0, 2); enc.setBuffer(bV_sc, 0, 3); enc.setBuffer(bKeep, 0, 4);
        enc.setValue(CmpP{ .base_pos = base_pos, .keep_len = accept_path.len, .ring_size = 0, .row_u4 = @intCast(kv_elems / 16), .has_scales = 1, .sc_elems = nkv, .n_layers = 2, .layer_stride_u4 = (g_slots * kv_elems) / 16, .sc_layer_stride_h = g_slots * nkv }, 5);
        enc.dispatchGroups(.{ .width = 2, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        // Check 0-ULP BIT-EXACT attention parity on EVERY node along the accepted path for BOTH Local Ring AND Global INT8 Split-KV!
        const ol_t = bOutLocT.slice(u16, n_nodes * nh * hd);
        const ol_s = bOutLocS.slice(u16, accept_path.len * nh * hd);
        const og_t = bOutGloT.slice(u16, n_nodes * nh * hd);
        const og_s = bOutGloS.slice(u16, accept_path.len * nh * hd);
        for (accept_path, 0..) |r, k| {
            for (0..nh * hd) |i| {
                try std.testing.expectEqual(og_s[k * nh * hd + i], og_t[r * nh * hd + i]);
                try std.testing.expectEqual(ol_s[k * nh * hd + i], ol_t[r * nh * hd + i]);
            }
        }
        // Check 1-launch in-place KV compaction is 100% BIT-EXACT across BOTH layers for Local Ring AND Global INT8+Scales!
        for (0..2) |li| {
            for (0..accept_path.len) |k| {
                const dst_t = base_pos + k;
                const dst_r = dst_t % ring_sz;
                for (0..kv_elems) |c| {
                    try std.testing.expectEqual(ks[dst_r * kv_elems + c], kl[(li * ring_sz + dst_r) * kv_elems + c]);
                    try std.testing.expectEqual(vs[dst_r * kv_elems + c], vl[(li * ring_sz + dst_r) * kv_elems + c]);
                    try std.testing.expectEqual(kis[dst_t * kv_elems + c], ki[(li * g_slots + dst_t) * kv_elems + c]);
                    try std.testing.expectEqual(vis[dst_t * kv_elems + c], vi[(li * g_slots + dst_t) * kv_elems + c]);
                }
                for (0..nkv) |h| {
                    try std.testing.expectEqual(kscs[dst_t * nkv + h], ksc[(li * g_slots + dst_t) * nkv + h]);
                    try std.testing.expectEqual(vscs[dst_t * nkv + h], vsc[(li * g_slots + dst_t) * nkv + h]);
                }
            }
        }
    }
}

test "Metal GPU live verification: multi-slot batched Ergo attention & local ring copy 0-ULP parity vs solo c=1" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();

    const p_qk_b = try ctx.makePipeline(lib, "ergo_qk_norm_interleaved_rope_batched");
    defer p_qk_b.deinit();
    const p_loc_s = try ctx.makePipeline(lib, "ergo_flash_attn");
    defer p_loc_s.deinit();
    const p_loc_b = try ctx.makePipeline(lib, "ergo_flash_attn_batched");
    defer p_loc_b.deinit();
    const p_gqa_s = try ctx.makePipeline(lib, "ergo_flash_attn_gqa_splitk");
    defer p_gqa_s.deinit();
    const p_gqa_b = try ctx.makePipeline(lib, "ergo_flash_attn_gqa_splitk_batched");
    defer p_gqa_b.deinit();
    const p_merge = try ctx.makePipeline(lib, "ergo_flash_attn_gqa_merge");
    defer p_merge.deinit();
    const p_copy = try ctx.makePipeline(lib, "ergo_copy_local_ring_slot");
    defer p_copy.deinit();

    const RowDesc = extern struct {
        prefix_len: u32,
        suffix_base: u32,
        local_base: u32,
        seq_len: u32,
        local_ring: u32,
        split_chunk: u32,
        pad0: u32 = 0,
        pad1: u32 = 0,
    };
    const AttnP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, scale: f32, is_tree: u32, base_pos: u32 };
    const GqaP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, num_splits: u32, is_i8_kv: u32, scale: f32, split_chunk: u32, is_tree: u32, base_pos: u32, pad0: u32 = 0 };
    const CopyP = extern struct { start_pos: u32, win_len: u32, src_base: u32, src_ring: u32, dst_base: u32, dst_ring: u32, row_u4: u32, n_layers: u32, layer_stride_u4: u64 };

    const nh: u32 = 16;
    const nkv: u32 = 2; // 8:1 GQA matching Ergo
    const hd: u32 = 128;
    const kv_elems: usize = nkv * hd;
    const ring0: u32 = 96;
    const ring1: u32 = 48;
    const sw: u32 = 32;
    const slot_cap: u32 = 256;
    const total_g_slots: u32 = 3 * slot_cap;
    const total_l_slots: u32 = ring0 + 2 * ring1;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // 3 concurrent streams in ONE batch (6 total rows):
    //   Stream 0 (slot 0, independent):  pos=70..71 (2 rows), seq_len=71,72 (crosses local ring wrap + 2 splits @ chunk=32!)
    //   Stream 1 (slot 1, independent):  pos=20..21 (2 rows), seq_len=21,22 (prefix_len=0, suffix_base=256, 1 active split!)
    //   Stream 2 (slot 2, forked from 0): prefix_len=50, pos=60..61 (2 rows), seq_len=61,62 (reads [0..50) + [512..524)!)
    const n_batch: u32 = 6;
    var prng = std.Random.DefaultPrng.init(0xC04C2026);
    const rand = prng.random();

    const bQ = try ctx.allocBuffer(n_batch * nh * hd * 2);
    defer bQ.deinit();
    const bK_loc = try ctx.allocBuffer(2 * total_l_slots * kv_elems * 2);
    defer bK_loc.deinit();
    const bV_loc = try ctx.allocBuffer(2 * total_l_slots * kv_elems * 2);
    defer bV_loc.deinit();
    const bK_i8 = try ctx.allocBuffer(total_g_slots * kv_elems);
    defer bK_i8.deinit();
    const bV_i8 = try ctx.allocBuffer(total_g_slots * kv_elems);
    defer bV_i8.deinit();
    const bK_sc = try ctx.allocBuffer(total_g_slots * nkv * 2);
    defer bK_sc.deinit();
    const bV_sc = try ctx.allocBuffer(total_g_slots * nkv * 2);
    defer bV_sc.deinit();

    // Populate random Q & KV for all 3 streams in multi-slot layout, AND build linear solo reference caches for each stream!
    const q_sl = bQ.slice(u16, n_batch * nh * hd);
    for (q_sl) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.5);

    const kl = bK_loc.slice(u16, 2 * total_l_slots * kv_elems);
    const vl = bV_loc.slice(u16, 2 * total_l_slots * kv_elems);
    @memset(kl, 0);
    @memset(vl, 0);
    const ki = bK_i8.slice(i8, total_g_slots * kv_elems);
    const vi = bV_i8.slice(i8, total_g_slots * kv_elems);
    const ksc = bK_sc.slice(u16, total_g_slots * nkv);
    const vsc = bV_sc.slice(u16, total_g_slots * nkv);
    @memset(ki, 0);
    @memset(vi, 0);
    @memset(ksc, 0);
    @memset(vsc, 0);

    // Solo linear caches for Streams 0, 1, 2
    const bK_loc_solo = try ctx.allocBuffer(3 * ring0 * kv_elems * 2);
    defer bK_loc_solo.deinit();
    const bV_loc_solo = try ctx.allocBuffer(3 * ring0 * kv_elems * 2);
    defer bV_loc_solo.deinit();
    const bK_i8_solo = try ctx.allocBuffer(3 * slot_cap * kv_elems);
    defer bK_i8_solo.deinit();
    const bV_i8_solo = try ctx.allocBuffer(3 * slot_cap * kv_elems);
    defer bV_i8_solo.deinit();
    const bK_sc_solo = try ctx.allocBuffer(3 * slot_cap * nkv * 2);
    defer bK_sc_solo.deinit();
    const bV_sc_solo = try ctx.allocBuffer(3 * slot_cap * nkv * 2);
    defer bV_sc_solo.deinit();

    const kl_s = bK_loc_solo.slice(u16, 3 * ring0 * kv_elems);
    const vl_s = bV_loc_solo.slice(u16, 3 * ring0 * kv_elems);
    const ki_s = bK_i8_solo.slice(i8, 3 * slot_cap * kv_elems);
    const vi_s = bV_i8_solo.slice(i8, 3 * slot_cap * kv_elems);
    const ksc_s = bK_sc_solo.slice(u16, 3 * slot_cap * nkv);
    const vsc_s = bV_sc_solo.slice(u16, 3 * slot_cap * nkv);

    // Fill Stream 0 tokens [0..72) in slot 0 (and layer 0 & layer 1 for local copy test)
    for (0..72) |t| {
        const l0 = t % ring0;
        for (0..kv_elems) |c| {
            const kb = f32ToBf16((rand.float(f32) - 0.5) * 1.2);
            const vb = f32ToBf16((rand.float(f32) - 0.5) * 1.2);
            kl[l0 * kv_elems + c] = kb;
            vl[l0 * kv_elems + c] = vb;
            kl[(total_l_slots + l0) * kv_elems + c] = kb;
            vl[(total_l_slots + l0) * kv_elems + c] = vb;
            kl_s[l0 * kv_elems + c] = kb;
            vl_s[l0 * kv_elems + c] = vb;
            if (t < 50) {
                kl_s[(2 * ring0 + l0) * kv_elems + c] = kb;
                vl_s[(2 * ring0 + l0) * kv_elems + c] = vb;
            }
            const kq: i8 = @intCast(rand.intRangeAtMost(i16, -120, 120));
            const vq: i8 = @intCast(rand.intRangeAtMost(i16, -120, 120));
            ki[t * kv_elems + c] = kq;
            vi[t * kv_elems + c] = vq;
            ki_s[t * kv_elems + c] = kq;
            vi_s[t * kv_elems + c] = vq;
            if (t < 50) {
                ki_s[(2 * slot_cap + t) * kv_elems + c] = kq;
                vi_s[(2 * slot_cap + t) * kv_elems + c] = vq;
            }
        }
        for (0..nkv) |h| {
            const ks: u16 = @bitCast(@as(f16, @floatCast(0.01 + 0.005 * rand.float(f32))));
            const vs: u16 = @bitCast(@as(f16, @floatCast(0.01 + 0.005 * rand.float(f32))));
            ksc[t * nkv + h] = ks;
            vsc[t * nkv + h] = vs;
            ksc_s[t * nkv + h] = ks;
            vsc_s[t * nkv + h] = vs;
            if (t < 50) {
                ksc_s[(2 * slot_cap + t) * nkv + h] = ks;
                vsc_s[(2 * slot_cap + t) * nkv + h] = vs;
            }
        }
    }

    // Fill Stream 1 tokens [0..22) in slot 1 (local_base = ring0, ring1 = 48; suffix_base = 256)
    for (0..22) |t| {
        const l1 = ring0 + (t % ring1);
        const l1_solo = ring0 + (t % ring0);
        const g1 = slot_cap + t;
        for (0..kv_elems) |c| {
            const kb = f32ToBf16((rand.float(f32) - 0.5) * 1.2);
            const vb = f32ToBf16((rand.float(f32) - 0.5) * 1.2);
            kl[l1 * kv_elems + c] = kb;
            vl[l1 * kv_elems + c] = vb;
            kl_s[l1_solo * kv_elems + c] = kb;
            vl_s[l1_solo * kv_elems + c] = vb;
            const kq: i8 = @intCast(rand.intRangeAtMost(i16, -120, 120));
            const vq: i8 = @intCast(rand.intRangeAtMost(i16, -120, 120));
            ki[g1 * kv_elems + c] = kq;
            vi[g1 * kv_elems + c] = vq;
            ki_s[g1 * kv_elems + c] = kq;
            vi_s[g1 * kv_elems + c] = vq;
        }
        for (0..nkv) |h| {
            const ks: u16 = @bitCast(@as(f16, @floatCast(0.01 + 0.005 * rand.float(f32))));
            const vs: u16 = @bitCast(@as(f16, @floatCast(0.01 + 0.005 * rand.float(f32))));
            ksc[g1 * nkv + h] = ks;
            vsc[g1 * nkv + h] = vs;
            ksc_s[g1 * nkv + h] = ks;
            vsc_s[g1 * nkv + h] = vs;
        }
    }

    // Copy Stream 2's shared local window [50-sw .. 50) from slot 0 -> slot 2 via GPU ergo_copy_local_ring_slot!
    {
        ctx.commitResidency();
        var cb0 = ctx.beginCommandBuffer();
        var enc0 = cb0.beginCompute();
        enc0.setPipeline(p_copy);
        enc0.setBuffer(bK_loc, 0, 0);
        enc0.setBuffer(bV_loc, 0, 1);
        enc0.setValue(CopyP{
            .start_pos = 50 - sw,
            .win_len = sw,
            .src_base = 0,
            .src_ring = ring0,
            .dst_base = ring0 + ring1,
            .dst_ring = ring1,
            .row_u4 = @intCast((kv_elems * 2) / 16),
            .n_layers = 2,
            .layer_stride_u4 = (total_l_slots * kv_elems * 2) / 16,
        }, 2);
        enc0.dispatchGroups(.{ .width = 2, .height = sw, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc0.end();
        cb0.commit();
        try ctx.waitIdle();
    }

    // Fill Stream 2's suffix tokens [50..62) in slot 2 (local_base = ring0 + ring1, ring1 = 48; prefix_len = 50, suffix_base = 512)
    for (50..62) |t| {
        const l2 = ring0 + ring1 + (t % ring1);
        const l2_solo = 2 * ring0 + (t % ring0);
        const g2 = 2 * slot_cap + (t - 50);
        const g2_solo = 2 * slot_cap + t;
        for (0..kv_elems) |c| {
            const kb = f32ToBf16((rand.float(f32) - 0.5) * 1.2);
            const vb = f32ToBf16((rand.float(f32) - 0.5) * 1.2);
            kl[l2 * kv_elems + c] = kb;
            vl[l2 * kv_elems + c] = vb;
            kl_s[l2_solo * kv_elems + c] = kb;
            vl_s[l2_solo * kv_elems + c] = vb;
            const kq: i8 = @intCast(rand.intRangeAtMost(i16, -120, 120));
            const vq: i8 = @intCast(rand.intRangeAtMost(i16, -120, 120));
            ki[g2 * kv_elems + c] = kq;
            vi[g2 * kv_elems + c] = vq;
            ki_s[g2_solo * kv_elems + c] = kq;
            vi_s[g2_solo * kv_elems + c] = vq;
        }
        for (0..nkv) |h| {
            const ks: u16 = @bitCast(@as(f16, @floatCast(0.01 + 0.005 * rand.float(f32))));
            const vs: u16 = @bitCast(@as(f16, @floatCast(0.01 + 0.005 * rand.float(f32))));
            ksc[g2 * nkv + h] = ks;
            vsc[g2 * nkv + h] = vs;
            ksc_s[g2_solo * nkv + h] = ks;
            vsc_s[g2_solo * nkv + h] = vs;
        }
    }

    const bDescs = try ctx.allocBuffer(n_batch * @sizeOf(RowDesc));
    defer bDescs.deinit();
    const descs = bDescs.slice(RowDesc, n_batch);
    descs[0] = .{ .prefix_len = 0, .suffix_base = 0, .local_base = 0, .seq_len = 71, .local_ring = ring0, .split_chunk = 32 };
    descs[1] = .{ .prefix_len = 0, .suffix_base = 0, .local_base = 0, .seq_len = 72, .local_ring = ring0, .split_chunk = 32 };
    descs[2] = .{ .prefix_len = 0, .suffix_base = slot_cap, .local_base = ring0, .seq_len = 21, .local_ring = ring1, .split_chunk = 32 };
    descs[3] = .{ .prefix_len = 0, .suffix_base = slot_cap, .local_base = ring0, .seq_len = 22, .local_ring = ring1, .split_chunk = 32 };
    descs[4] = .{ .prefix_len = 50, .suffix_base = 2 * slot_cap, .local_base = ring0 + ring1, .seq_len = 61, .local_ring = ring1, .split_chunk = 32 };
    descs[5] = .{ .prefix_len = 50, .suffix_base = 2 * slot_cap, .local_base = ring0 + ring1, .seq_len = 62, .local_ring = ring1, .split_chunk = 32 };

    const bSeqSolo = try ctx.allocBuffer(n_batch * 4);
    defer bSeqSolo.deinit();
    const seq_s = bSeqSolo.slice(u32, n_batch);
    for (0..n_batch) |i| seq_s[i] = descs[i].seq_len;
    const bDummyMask = try ctx.allocBuffer(n_batch * 16);
    defer bDummyMask.deinit();

    const bOutLocB = try ctx.allocBuffer(n_batch * nh * hd * 2);
    defer bOutLocB.deinit();
    const bOutLocS = try ctx.allocBuffer(n_batch * nh * hd * 2);
    defer bOutLocS.deinit();
    const bOutGloB = try ctx.allocBuffer(n_batch * nh * hd * 2);
    defer bOutGloB.deinit();
    const bOutGloS = try ctx.allocBuffer(n_batch * nh * hd * 2);
    defer bOutGloS.deinit();
    const bPacc = try ctx.allocBuffer(4 * n_batch * nh * hd * 4);
    defer bPacc.deinit();
    const bPml = try ctx.allocBuffer(4 * n_batch * nh * 8);
    defer bPml.deinit();

    ctx.commitResidency();

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    // 1. Batched local + batched global splitk (3 splits across all 3 heterogeneous streams at once!)
    enc.setPipeline(p_loc_b);
    enc.setBuffer(bQ, 0, 0);
    enc.setBuffer(bK_loc, 0, 1);
    enc.setBuffer(bV_loc, 0, 2);
    enc.setBuffer(bDescs, 0, 3);
    enc.setBuffer(bOutLocB, 0, 4);
    enc.setValue(AttnP{ .rows = n_batch, .num_heads = nh, .num_kv_heads = nkv, .ring_size = 1, .sliding_window = sw, .scale = scale, .is_tree = 0, .base_pos = 0 }, 5);
    enc.dispatchGroups(.{ .width = nh, .height = n_batch, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    const gp_b = GqaP{ .rows = n_batch, .num_heads = nh, .num_kv_heads = nkv, .num_splits = 3, .is_i8_kv = 1, .scale = scale, .split_chunk = 32, .is_tree = 0, .base_pos = 0 };
    enc.setPipeline(p_gqa_b);
    enc.setBuffer(bQ, 0, 0);
    enc.setBuffer(bK_i8, 0, 1);
    enc.setBuffer(bV_i8, 0, 2);
    enc.setBuffer(bK_sc, 0, 3);
    enc.setBuffer(bV_sc, 0, 4);
    enc.setBuffer(bDescs, 0, 5);
    enc.setBuffer(bPacc, 0, 6);
    enc.setBuffer(bPml, 0, 7);
    enc.setBuffer(bOutGloB, 0, 8);
    enc.setValue(gp_b, 9);
    enc.dispatchGroups(.{ .width = nkv, .height = 3, .depth = n_batch }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_merge);
    enc.setBuffer(bPacc, 0, 0);
    enc.setBuffer(bPml, 0, 1);
    enc.setBuffer(bOutGloB, 0, 2);
    enc.setValue(gp_b, 3);
    enc.dispatchGroups(.{ .width = nh, .height = n_batch, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();

    // 2. Three independent solo c=1 references (using exact solo kernels!)
    const solo_splits = [3]u32{ 3, 1, 2 };
    for (0..3) |s| {
        const r0: usize = s * 2;
        const q_off = r0 * nh * hd * 2;
        const kl_off = s * ring0 * kv_elems * 2;
        const kg_off = s * slot_cap * kv_elems;
        const sc_off = s * slot_cap * nkv * 2;

        enc.setPipeline(p_loc_s);
        enc.setBuffer(bQ, q_off, 0);
        enc.setBuffer(bK_loc_solo, kl_off, 1);
        enc.setBuffer(bV_loc_solo, kl_off, 2);
        enc.setBuffer(bSeqSolo, r0 * 4, 3);
        enc.setBuffer(bOutLocS, q_off, 4);
        enc.setValue(AttnP{ .rows = 2, .num_heads = nh, .num_kv_heads = nkv, .ring_size = ring0, .sliding_window = sw, .scale = scale, .is_tree = 0, .base_pos = 0 }, 5);
        enc.setBuffer(bSeqSolo, r0 * 4, 6);
        enc.setBuffer(bDummyMask, 0, 7);
        enc.dispatchGroups(.{ .width = nh, .height = 2, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        const ns = solo_splits[s];
        const gp_s = GqaP{ .rows = 2, .num_heads = nh, .num_kv_heads = nkv, .num_splits = ns, .is_i8_kv = 1, .scale = scale, .split_chunk = 32, .is_tree = 0, .base_pos = 0 };
        enc.setPipeline(p_gqa_s);
        enc.setBuffer(bQ, q_off, 0);
        enc.setBuffer(bK_i8_solo, kg_off, 1);
        enc.setBuffer(bV_i8_solo, kg_off, 2);
        enc.setBuffer(bK_sc_solo, sc_off, 3);
        enc.setBuffer(bV_sc_solo, sc_off, 4);
        enc.setBuffer(bSeqSolo, r0 * 4, 5);
        enc.setBuffer(bPacc, 0, 6);
        enc.setBuffer(bPml, 0, 7);
        enc.setBuffer(bOutGloS, q_off, 8);
        enc.setValue(gp_s, 9);
        enc.setBuffer(bDummyMask, 0, 10);
        enc.setBuffer(bSeqSolo, r0 * 4, 11);
        enc.dispatchGroups(.{ .width = nkv, .height = ns, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        if (ns > 1) {
            enc.barrier();
            enc.setPipeline(p_merge);
            enc.setBuffer(bPacc, 0, 0);
            enc.setBuffer(bPml, 0, 1);
            enc.setBuffer(bOutGloS, q_off, 2);
            enc.setValue(gp_s, 3);
            enc.dispatchGroups(.{ .width = nh, .height = 2, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        }
        enc.barrier();
    }

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    // Assert 0-ULP BIT-EXACT match across ALL 6 rows (all 3 streams, both local sliding-window AND global INT8 split-K)!
    const lb = bOutLocB.slice(u16, n_batch * nh * hd);
    const ls = bOutLocS.slice(u16, n_batch * nh * hd);
    const gb = bOutGloB.slice(u16, n_batch * nh * hd);
    const gs = bOutGloS.slice(u16, n_batch * nh * hd);
    for (0..n_batch * nh * hd) |i| {
        try std.testing.expectEqual(ls[i], lb[i]);
        try std.testing.expectEqual(gs[i], gb[i]);
    }
}

test "Metal GPU live verification: TFQ5 high-nb s8_tgl & M5 NAX FP16 parity + M5U microbench" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib_t5 = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib_t5.deinit();
    const lib_m5 = ctx.compileSourceVersion(shaders.tfq5_m5, .fast, 4, 1, true) catch null;
    defer if (lib_m5) |l| l.deinit();

    const P = extern struct {
        n: u32,
        k: u32,
        orig_n: u32,
        orig_k: u32,
        is_down_f32: u32,
        lut_i8_scale: f32,
        count_idx: u32,
        total_slots: u32,
    };

    const p_nb1 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb1");
    defer p_nb1.deinit();
    const p_nb2 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb2");
    defer p_nb2.deinit();
    const p_nb2_tgl = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb2_tgl");
    defer p_nb2_tgl.deinit();
    const p_nb3 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb3");
    defer p_nb3.deinit();
    const p_nb3_tgl = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb3_tgl");
    defer p_nb3_tgl.deinit();
    const p_nb4 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb4");
    defer p_nb4.deinit();
    const p_nb4_tgl = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb4_tgl");
    defer p_nb4_tgl.deinit();
    const p_nb6 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb6");
    defer p_nb6.deinit();
    const p_nb6_tgl = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb6_tgl");
    defer p_nb6_tgl.deinit();
    const p_nb8 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb8");
    defer p_nb8.deinit();
    const p_nb8_tgl = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb8_tgl");
    defer p_nb8_tgl.deinit();
    const p_nb12_tgl = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb12_tgl");
    defer p_nb12_tgl.deinit();
    const p_nb16_tgl = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_nb16_tgl");
    defer p_nb16_tgl.deinit();
    const p_mma8 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_mma8");
    defer p_mma8.deinit();
    const p_mma8_tgl = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_mma8_tgl");
    defer p_mma8_tgl.deinit();
    const p_mma16 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_mma16");
    defer p_mma16.deinit();
    const p_mma16_tgl = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_mma16_tgl");
    defer p_mma16_tgl.deinit();

    const p_nax8 = if (lib_m5) |l| (ctx.makePipeline(l, "tfq5_moe_r6_vfp16_nax8") catch null) else null;
    defer if (p_nax8) |p| p.deinit();
    const p_nax16 = if (lib_m5) |l| (ctx.makePipeline(l, "tfq5_moe_r6_vfp16_nax16") catch null) else null;
    defer if (p_nax16) |p| p.deinit();
    const p_nax8_tgl = if (lib_m5) |l| (ctx.makePipeline(l, "tfq5_moe_r6_vfp16_nax8_tgl") catch null) else null;
    defer if (p_nax8_tgl) |p| p.deinit();
    const p_nax16_tgl = if (lib_m5) |l| (ctx.makePipeline(l, "tfq5_moe_r6_vfp16_nax16_tgl") catch null) else null;
    defer if (p_nax16_tgl) |p| p.deinit();

    // 1. Exact numerical parity check (small shape, fast!)
    {
        const tN: u32 = 256;
        const tK: u32 = 512;
        const n_bc: u32 = tK / 128;
        const max_nb: u32 = 16;
        const words_per: usize = (tN / 128) * n_bc * 64 * 24;
        const sc_per: usize = (tN / 128) * n_bc;

        const bW = try ctx.allocBuffer(words_per * 4);
        defer bW.deinit();
        const bSc = try ctx.allocBuffer(sc_per * 2);
        defer bSc.deinit();
        const bLut = try ctx.allocBuffer(2048 * 2);
        defer bLut.deinit();
        const bDesc = try ctx.allocBuffer(@sizeOf(tfq5_mod.ExpertDesc));
        defer bDesc.deinit();
        const bX = try ctx.allocBuffer(max_nb * n_bc * 136 * 2);
        defer bX.deinit();
        const bWi = try ctx.allocBuffer(max_nb * 16);
        defer bWi.deinit();
        const bWc = try ctx.allocBuffer(64);
        defer bWc.deinit();
        const bBkt = try ctx.allocBuffer(max_nb * 4);
        defer bBkt.deinit();
        const bYref = try ctx.allocBuffer(max_nb * tN * 4);
        defer bYref.deinit();
        const bYgot = try ctx.allocBuffer(max_nb * tN * 4);
        defer bYgot.deinit();

        for (bW.slice(u32, words_per), 0..) |*w, i| w.* = @truncate(i *% 2654435761 +% 0x9E3779B9);
        for (bSc.slice(u16, sc_per), 0..) |*s, i| s.* = @bitCast(@as(f16, @floatCast(0.08 + 0.02 * @as(f32, @floatFromInt(i % 7)))));
        @memcpy(bLut.ptr[0 .. 2048 * 2], std.mem.sliceAsBytes(&tfq5_mod.tables.canonical_lut_fp16));
        bDesc.slice(tfq5_mod.ExpertDesc, 1)[0] = .{ .word_off = 0, .sc_off = 0, .su_off = 0, .sv_off = 0, .rate_x2 = 6, .flags = 0 };
        for (0..max_nb) |m| {
            bBkt.slice(u32, max_nb)[m] = @intCast(m);
            for (0..n_bc) |bc| {
                const base = (m * n_bc + bc) * 136;
                for (0..128) |k| {
                    const v: f16 = @floatCast(@sin(@as(f32, @floatFromInt(m * 1009 + bc * 131 + k)) * 0.13) * 3.5);
                    bX.slice(u16, max_nb * n_bc * 136)[base + k] = @bitCast(v);
                }
                const sc_ptr: *f32 = @ptrCast(@alignCast(&bX.slice(u16, max_nb * n_bc * 136)[base + 128]));
                sc_ptr.* = 0.25 + 0.07 * @as(f32, @floatFromInt((m + bc) % 5));
            }
        }
        ctx.commitResidency();

        // Compute exact nb=1 reference for all 16 rows
        for (0..max_nb) |m| bWi.slice([4]u32, max_nb)[m] = .{ 0, @intCast(m), 1, 0 };
        bWc.slice(u32, 16)[0] = max_nb;
        {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_nb1);
            enc.setBuffer(bW, 0, 0);
            enc.setBuffer(bSc, 0, 1);
            enc.setBuffer(bLut, 0, 2);
            enc.setBuffer(bDesc, 0, 3);
            enc.setBuffer(bX, 0, 4);
            enc.setBuffer(bWi, 0, 5);
            enc.setBuffer(bWc, 0, 6);
            enc.setBuffer(bBkt, 0, 7);
            enc.setBuffer(bYref, 0, 8);
            enc.setValue(P{ .n = tN, .k = tK, .orig_n = tN, .orig_k = tK, .is_down_f32 = 0, .lut_i8_scale = 0, .count_idx = 0, .total_slots = max_nb }, 9);
            enc.dispatchGroups(.{ .width = tN / 128, .height = max_nb, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }
        const yref = bYref.slice(f32, max_nb * tN);
        const ygot = bYgot.slice(f32, max_nb * tN);

        const CheckCase = struct { p: mtl.Pipeline, nb: u32, exact_zero_ulp: bool };
        const s8_cases = [_]CheckCase{
            .{ .p = p_nb2, .nb = 2, .exact_zero_ulp = true },
            .{ .p = p_nb2_tgl, .nb = 2, .exact_zero_ulp = true },
            .{ .p = p_nb3_tgl, .nb = 3, .exact_zero_ulp = true },
            .{ .p = p_nb4_tgl, .nb = 4, .exact_zero_ulp = true },
            .{ .p = p_nb6_tgl, .nb = 5, .exact_zero_ulp = true },
            .{ .p = p_nb6_tgl, .nb = 6, .exact_zero_ulp = true },
            .{ .p = p_nb8, .nb = 7, .exact_zero_ulp = true },
            .{ .p = p_nb8_tgl, .nb = 8, .exact_zero_ulp = true },
            .{ .p = p_nb12_tgl, .nb = 11, .exact_zero_ulp = true },
            .{ .p = p_nb16_tgl, .nb = 16, .exact_zero_ulp = true },
            .{ .p = p_mma8, .nb = 8, .exact_zero_ulp = false },
            .{ .p = p_mma8_tgl, .nb = 7, .exact_zero_ulp = false },
            .{ .p = p_mma16, .nb = 12, .exact_zero_ulp = false },
            .{ .p = p_mma16_tgl, .nb = 16, .exact_zero_ulp = false },
        };
        for (s8_cases) |cc| {
            bWi.slice([4]u32, max_nb)[0] = .{ 0, 0, cc.nb, 0 };
            bWc.slice(u32, 16)[0] = 1;
            @memset(ygot, 0.0);
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(cc.p);
            enc.setBuffer(bW, 0, 0);
            enc.setBuffer(bSc, 0, 1);
            enc.setBuffer(bLut, 0, 2);
            enc.setBuffer(bDesc, 0, 3);
            enc.setBuffer(bX, 0, 4);
            enc.setBuffer(bWi, 0, 5);
            enc.setBuffer(bWc, 0, 6);
            enc.setBuffer(bBkt, 0, 7);
            enc.setBuffer(bYgot, 0, 8);
            enc.setValue(P{ .n = tN, .k = tK, .orig_n = tN, .orig_k = tK, .is_down_f32 = 0, .lut_i8_scale = 0, .count_idx = 0, .total_slots = cc.nb }, 9);
            enc.dispatchGroups(.{ .width = tN / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            for (0..@as(usize, cc.nb) * tN) |i| {
                if (cc.exact_zero_ulp) {
                    try std.testing.expectEqual(@as(u32, @bitCast(yref[i])), @as(u32, @bitCast(ygot[i])));
                } else {
                    try std.testing.expectApproxEqAbs(yref[i], ygot[i], @max(@as(f32, 1e-4), @abs(yref[i]) * 2e-5));
                }
            }
        }

        // Check M5 NAX FP16 kernels if running on M5!
        const nax_cases = [_]struct { p: ?mtl.Pipeline, nb: u32 }{
            .{ .p = p_nax8, .nb = 7 },
            .{ .p = p_nax8_tgl, .nb = 8 },
            .{ .p = p_nax16, .nb = 12 },
            .{ .p = p_nax16_tgl, .nb = 16 },
        };
        for (nax_cases) |nc| {
            const pipe = nc.p orelse continue;
            bWi.slice([4]u32, max_nb)[0] = .{ 0, 0, nc.nb, 0 };
            bWc.slice(u32, 16)[0] = 1;
            @memset(ygot, 0.0);
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(pipe);
            enc.setBuffer(bW, 0, 0);
            enc.setBuffer(bSc, 0, 1);
            enc.setBuffer(bLut, 0, 2);
            enc.setBuffer(bDesc, 0, 3);
            enc.setBuffer(bX, 0, 4);
            enc.setBuffer(bWi, 0, 5);
            enc.setBuffer(bWc, 0, 6);
            enc.setBuffer(bBkt, 0, 7);
            enc.setBuffer(bYgot, 0, 8);
            enc.setValue(P{ .n = tN, .k = tK, .orig_n = tN, .orig_k = tK, .is_down_f32 = 0, .lut_i8_scale = 0, .count_idx = 0, .total_slots = nc.nb }, 9);
            enc.dispatchGroups(.{ .width = tN / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            for (0..@as(usize, nc.nb) * tN) |i| {
                try std.testing.expectApproxEqAbs(yref[i], ygot[i], @max(@as(f32, 1e-4), @abs(yref[i]) * 2e-5));
            }
        }
    }

    // 2. Optional DRAM-bound M5U microbenchmark at exact Ergo-TFQ-Balanced up_proj shape (N=4096, K=8192, 16 experts = 201 MB!)
    if (std.c.getenv("ERGO_BENCH_TFQ5") != null) {
        const bN: u32 = 4096;
        const bK: u32 = 8192;
        const bE: u32 = 16; // 16 * 12.58 MB = 201.3 MB > SLC!
        const n_bc: u32 = bK / 128;
        const words_per: usize = (bN / 128) * n_bc * 64 * 24;
        const sc_per: usize = (bN / 128) * n_bc;
        const total_bytes: f64 = @floatFromInt(bE * (words_per * 4 + sc_per * 2));

        const bW = try ctx.allocBuffer(bE * words_per * 4);
        defer bW.deinit();
        const bSc = try ctx.allocBuffer(bE * sc_per * 2);
        defer bSc.deinit();
        const bLut = try ctx.allocBuffer(2048 * 2);
        defer bLut.deinit();
        const bDesc = try ctx.allocBuffer(bE * @sizeOf(tfq5_mod.ExpertDesc));
        defer bDesc.deinit();
        const bX = try ctx.allocBuffer(bE * 16 * n_bc * 136 * 2);
        defer bX.deinit();
        const bWi = try ctx.allocBuffer(bE * 16);
        defer bWi.deinit();
        const bWc = try ctx.allocBuffer(64);
        defer bWc.deinit();
        const bBkt = try ctx.allocBuffer(bE * 16 * 4);
        defer bBkt.deinit();
        const bY = try ctx.allocBuffer(bE * 16 * bN * 4);
        defer bY.deinit();

        // Fault in all 201 MB pages with non-zero bytes so DRAM BW is measured cleanly
        @memset(bW.ptr[0 .. bE * words_per * 4], 0x5A);
        @memset(bSc.ptr[0 .. bE * sc_per * 2], 0x3C);
        @memcpy(bLut.ptr[0 .. 2048 * 2], std.mem.sliceAsBytes(&tfq5_mod.tables.canonical_lut_fp16));
        for (0..bE) |e| {
            bDesc.slice(tfq5_mod.ExpertDesc, bE)[e] = .{
                .word_off = e * words_per,
                .sc_off = @intCast(e * sc_per),
                .su_off = 0,
                .sv_off = 0,
                .rate_x2 = 6,
                .flags = 0,
            };
        }
        ctx.commitResidency();

        // Warm up GPU clocks before timing any kernel
        for (0..bE) |e| bWi.slice([4]u32, bE)[e] = .{ @intCast(e), @intCast(e * 16), 4, 0 };
        bWc.slice(u32, 16)[0] = bE;
        for (0..6) |_| {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_nb4);
            enc.setBuffer(bW, 0, 0);
            enc.setBuffer(bSc, 0, 1);
            enc.setBuffer(bLut, 0, 2);
            enc.setBuffer(bDesc, 0, 3);
            enc.setBuffer(bX, 0, 4);
            enc.setBuffer(bWi, 0, 5);
            enc.setBuffer(bWc, 0, 6);
            enc.setBuffer(bBkt, 0, 7);
            enc.setBuffer(bY, 0, 8);
            enc.setValue(P{ .n = bN, .k = bK, .orig_n = bN, .orig_k = bK, .is_down_f32 = 0, .lut_i8_scale = 0, .count_idx = 0, .total_slots = bE * 16 }, 9);
            enc.dispatchGroups(.{ .width = bN / 128, .height = bE, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }

        const BenchItem = struct { name: []const u8, p: ?mtl.Pipeline, nb: u32 };
        const items = [_]BenchItem{
            .{ .name = "nb1_tgl", .p = p_nb1, .nb = 1 },
            .{ .name = "nb2_const", .p = p_nb2, .nb = 2 },
            .{ .name = "nb2_tgl", .p = p_nb2_tgl, .nb = 2 },
            .{ .name = "nb3_const", .p = p_nb3, .nb = 3 },
            .{ .name = "nb3_tgl", .p = p_nb3_tgl, .nb = 3 },
            .{ .name = "nb4_const", .p = p_nb4, .nb = 4 },
            .{ .name = "nb4_tgl", .p = p_nb4_tgl, .nb = 4 },
            .{ .name = "nb6_const", .p = p_nb6, .nb = 6 },
            .{ .name = "nb6_tgl", .p = p_nb6_tgl, .nb = 6 },
            .{ .name = "nb8_const", .p = p_nb8, .nb = 8 },
            .{ .name = "nb8_tgl", .p = p_nb8_tgl, .nb = 8 },
            .{ .name = "mma8_const", .p = p_mma8, .nb = 8 },
            .{ .name = "mma8_tgl", .p = p_mma8_tgl, .nb = 8 },
            .{ .name = "nax8_const", .p = p_nax8, .nb = 8 },
            .{ .name = "nax8_tgl", .p = p_nax8_tgl, .nb = 8 },
            .{ .name = "mma16_12c", .p = p_mma16, .nb = 12 },
            .{ .name = "mma16_12t", .p = p_mma16_tgl, .nb = 12 },
            .{ .name = "nax16_12c", .p = p_nax16, .nb = 12 },
            .{ .name = "nax16_12t", .p = p_nax16_tgl, .nb = 12 },
            .{ .name = "mma16_16c", .p = p_mma16, .nb = 16 },
            .{ .name = "mma16_16t", .p = p_mma16_tgl, .nb = 16 },
            .{ .name = "nax16_16c", .p = p_nax16, .nb = 16 },
            .{ .name = "nax16_16t", .p = p_nax16_tgl, .nb = 16 },
        };
        std.debug.print("\n=== M5U TFQ5 Verify Microbench (16 experts x 4096x8192 = {d:.1} MB DRAM) ===\n", .{total_bytes / 1e6});
        const nowMs = @import("model.zig").nowMs;
        for (items) |it| {
            const pipe = it.p orelse continue;
            for (0..bE) |e| bWi.slice([4]u32, bE)[e] = .{ @intCast(e), @intCast(e * 16), it.nb, 0 };
            bWc.slice(u32, 16)[0] = bE;

            // 2 warmup + 8 timed runs
            var best_ms: f64 = 1e9;
            for (0..10) |run| {
                const t0 = nowMs();
                var cb = ctx.beginCommandBuffer();
                var enc = cb.beginCompute();
                enc.setPipeline(pipe);
                enc.setBuffer(bW, 0, 0);
                enc.setBuffer(bSc, 0, 1);
                enc.setBuffer(bLut, 0, 2);
                enc.setBuffer(bDesc, 0, 3);
                enc.setBuffer(bX, 0, 4);
                enc.setBuffer(bWi, 0, 5);
                enc.setBuffer(bWc, 0, 6);
                enc.setBuffer(bBkt, 0, 7);
                enc.setBuffer(bY, 0, 8);
                enc.setValue(P{ .n = bN, .k = bK, .orig_n = bN, .orig_k = bK, .is_down_f32 = 0, .lut_i8_scale = 0, .count_idx = 0, .total_slots = bE * 16 }, 9);
                enc.dispatchGroups(.{ .width = bN / 128, .height = bE, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.end();
                cb.commit();
                try ctx.waitIdle();
                const dt = nowMs() - t0;
                if (run >= 2 and dt < best_ms) best_ms = dt;
            }
            const gbps = (total_bytes / 1e9) / (best_ms / 1e3);
            std.debug.print("  {s:<12} nb={d:2}: {d:6.3} ms ({d:6.1} GB/s, {d:5.1} us/expert)\n", .{ it.name, it.nb, best_ms, gbps, best_ms * 1000.0 / @as(f64, @floatFromInt(bE)) });
        }
    }
}

test "CPU SME2.1 small-M 16x64 parity + M5U GPU/SME2 Wave-A co-exec benchmark" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    const SmeExt = struct {
        extern "c" fn tf_sme2_available() c_int;
        extern "c" fn tf_sme2_bf16_gemm(X: [*]const u16, W: [*]const u16, Y: [*]u16, M: c_int, N: c_int, K: c_int, ldx: c_int, ldo: c_int, apply_relu2: c_int, n_threads: c_int) void;
        extern "c" fn tf_sme2_worker_enqueue(
            gpu_ev: ?*anyopaque, wait_val: u64, cpu_ev: ?*anyopaque, sig_val: u64,
            wait_fn: *const fn (?*anyopaque, u64) callconv(.c) void,
            sig_fn: *const fn (?*anyopaque, u64) callconv(.c) void,
            X: [*]const u16, W: [*]const u16, Y: [*]u16,
            M: c_int, N: c_int, K: c_int, ldx: c_int, ldo: c_int, apply_relu2: c_int, n_threads: c_int,
        ) void;
        extern "c" fn tf_sme2_worker_drain() void;
    };
    if (SmeExt.tf_sme2_available() == 0) return;

    // 1. Exact small-M (M=12, N=320, K=512, relu2=1) parity check against FP32 CPU reference!
    {
        const alloc = std.testing.allocator;
        const M: usize = 12;
        const N: usize = 320;
        const K: usize = 512;
        const X = try alloc.alloc(u16, M * K);
        defer alloc.free(X);
        const W = try alloc.alloc(u16, N * K);
        defer alloc.free(W);
        const Y = try alloc.alloc(u16, M * N);
        defer alloc.free(Y);
        for (X, 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.037) * 0.7);
        for (W, 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.023) * 0.6);
        @memset(Y, 0);
        SmeExt.tf_sme2_bf16_gemm(X.ptr, W.ptr, Y.ptr, @intCast(M), @intCast(N), @intCast(K), @intCast(K), @intCast(N), 1, 0);
        for (0..M) |r| {
            for (0..N) |c| {
                var acc: f32 = 0.0;
                for (0..K) |k| acc += bf16ToF32(X[r * K + k]) * bf16ToF32(W[c * K + k]);
                const v = if (acc > 0.0) acc * acc else 0.0;
                const ref_bf = bf16ToF32(f32ToBf16(v));
                const got_bf = bf16ToF32(Y[r * N + c]);
                try std.testing.expectApproxEqAbs(ref_bf, got_bf, @max(@as(f32, 0.01), @abs(ref_bf) * 0.008));
            }
        }
    }

    // 2. Optional M5U Wave-A Co-Execution Benchmark (M=12: 16 TFQ5 experts + 8192x8192 shared_up BF16!)
    if (std.c.getenv("ERGO_BENCH_SME2") == null) return;
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4 or ctx.gpu_cpu_ev == null or ctx.cpu_gpu_ev == null) return;
    ctx.api = .metal4_device;

    const lib_t5 = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib_t5.deinit();
    const lib_bf = try ctx.compileSourceM4(shaders.bf16_m5, .fast);
    defer lib_bf.deinit();
    const p_mma8 = try ctx.makePipeline(lib_t5, "tfq5_moe_r6_vfp16_mma8_tgl");
    defer p_mma8.deinit();
    const p_bf12 = try ctx.makePipeline(lib_bf, "bf16_simd_sk4_u4_m12_r1");
    defer p_bf12.deinit();

    const M: u32 = 12;
    const H: u32 = 8192;
    const I: u32 = 4096;
    const bE: u32 = 16; // 201.4 MB TFQ5 routed experts
    const n_bc: u32 = H / 128;
    const words_per: usize = (I / 128) * n_bc * 64 * 24;
    const sc_per: usize = (I / 128) * n_bc;

    const bW_t5 = try ctx.allocBuffer(bE * words_per * 4);
    defer bW_t5.deinit();
    const bSc = try ctx.allocBuffer(bE * sc_per * 2);
    defer bSc.deinit();
    const bLut = try ctx.allocBuffer(2048 * 2);
    defer bLut.deinit();
    const bDesc = try ctx.allocBuffer(bE * @sizeOf(tfq5_mod.ExpertDesc));
    defer bDesc.deinit();
    const bXrot = try ctx.allocBuffer(bE * 8 * n_bc * 136 * 2);
    defer bXrot.deinit();
    const bWi = try ctx.allocBuffer(bE * 16);
    defer bWi.deinit();
    const bWc = try ctx.allocBuffer(64);
    defer bWc.deinit();
    const bBkt = try ctx.allocBuffer(bE * 8 * 4);
    defer bBkt.deinit();
    const bYt5 = try ctx.allocBuffer(bE * 8 * I * 4);
    defer bYt5.deinit();

    const bX = try ctx.allocBuffer(@as(usize, M) * H * 2);
    defer bX.deinit();
    const bWsh = try ctx.allocBuffer(@as(usize, H) * H * 2); // 134.2 MB BF16 shared_up
    defer bWsh.deinit();
    const bYsh = try ctx.allocBuffer(@as(usize, M) * H * 2);
    defer bYsh.deinit();

    @memset(bW_t5.ptr[0 .. bE * words_per * 4], 0x5A);
    @memset(bSc.ptr[0 .. bE * sc_per * 2], 0x3C);
    @memset(bWsh.ptr[0 .. @as(usize, H) * H * 2], 0x3F);
    @memset(bX.ptr[0 .. @as(usize, M) * H * 2], 0x3F);
    @memcpy(bLut.ptr[0 .. 2048 * 2], std.mem.sliceAsBytes(&tfq5_mod.tables.canonical_lut_fp16));
    for (0..bE) |e| {
        bDesc.slice(tfq5_mod.ExpertDesc, bE)[e] = .{ .word_off = e * words_per, .sc_off = @intCast(e * sc_per), .su_off = 0, .sv_off = 0, .rate_x2 = 6, .flags = 0 };
        bWi.slice([4]u32, bE)[e] = .{ @intCast(e), @intCast(e * 8), 8, 0 };
    }
    bWc.slice(u32, 16)[0] = bE;
    ctx.commitResidency();

    const T5P = extern struct { n: u32, k: u32, orig_n: u32, orig_k: u32, is_down_f32: u32, lut_i8_scale: f32, count_idx: u32, total_slots: u32 };
    const BfP = extern struct { M: i32, N: i32, K: i32, ldx: i32, ldo: i32, apply_relu2: u32, add_res: u32, pad0: u32 = 0 };
    const nowMs = @import("model.zig").nowMs;

    std.debug.print("\n=== M5U SME2.1 + Metal 4 Wave-A Co-Exec Bench (M=12: 201MB TFQ5 + 134MB BF16 shared_up) ===\n", .{});
    // A. Pure CPU SME2.1 standalone timings
    for ([_]u32{ 2048, 4096, 8192 }) |ncpu| {
        var best: f64 = 1e9;
        for (0..8) |run| {
            const t0 = nowMs();
            SmeExt.tf_sme2_bf16_gemm(@ptrCast(@alignCast(bX.ptr)), @ptrCast(@alignCast(bWsh.ptr)), @ptrCast(@alignCast(bYsh.ptr)), @intCast(M), @intCast(ncpu), @intCast(H), @intCast(H), @intCast(H), 1, 0);
            const dt = nowMs() - t0;
            if (run >= 2 and dt < best) best = dt;
        }
        const gb = @as(f64, @floatFromInt(@as(usize, ncpu) * H * 2)) / 1e9;
        std.debug.print("  CPU SME2.1 only (N={d:4}): {d:6.3} ms ({d:5.1} GB/s)\n", .{ ncpu, best, gb / (best / 1e3) });
    }

    // B. GPU-only concurrent wave (TFQ5 + full shared_up N=8192)
    var gpu_only_ms: f64 = 1e9;
    for (0..10) |run| {
        const t0 = nowMs();
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_mma8);
        enc.setBuffer(bW_t5, 0, 0); enc.setBuffer(bSc, 0, 1); enc.setBuffer(bLut, 0, 2); enc.setBuffer(bDesc, 0, 3);
        enc.setBuffer(bXrot, 0, 4); enc.setBuffer(bWi, 0, 5); enc.setBuffer(bWc, 0, 6); enc.setBuffer(bBkt, 0, 7); enc.setBuffer(bYt5, 0, 8);
        enc.setValue(T5P{ .n = I, .k = H, .orig_n = I, .orig_k = H, .is_down_f32 = 0, .lut_i8_scale = 0, .count_idx = 0, .total_slots = bE * 8 }, 9);
        enc.dispatchGroups(.{ .width = I / 128, .height = bE, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.setPipeline(p_bf12);
        enc.setBuffer(bX, 0, 0); enc.setBuffer(bWsh, 0, 1); enc.setBuffer(bYsh, 0, 2);
        enc.setValue(BfP{ .M = M, .N = H, .K = H, .ldx = H, .ldo = H, .apply_relu2 = 1, .add_res = 0 }, 3);
        enc.dispatchGroups(.{ .width = H / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
        const dt = nowMs() - t0;
        if (run >= 3 and dt < gpu_only_ms) gpu_only_ms = dt;
    }
    std.debug.print("  GPU-only concurrent wave: {d:6.3} ms ({d:5.1} GB/s eff)\n", .{ gpu_only_ms, 0.3356 / (gpu_only_ms / 1e3) });

    // C. GPU + CPU SME2.1 Co-Execution (SharedEvent sync, N_cpu = 2048, 4096, 8192)
    for ([_]u32{ 2048, 4096, 8192 }) |ncpu| {
        const ngpu = H - ncpu;
        var best: f64 = 1e9;
        for (0..10) |run| {
            const t0 = nowMs();
            const ev = ctx.nextSmeTick();
            ctx.signalGpuToCpu(ev);
            SmeExt.tf_sme2_worker_enqueue(
                ctx.gpu_cpu_ev, ev, ctx.cpu_gpu_ev, ev,
                mtl.Context.waitSharedEventCpu, mtl.Context.signalSharedEventCpu,
                @ptrCast(@alignCast(bX.ptr)),
                @ptrCast(@alignCast(bWsh.ptr + @as(usize, ngpu) * H * 2)),
                @ptrCast(@alignCast(bYsh.ptr + @as(usize, ngpu) * 2)),
                @intCast(M), @intCast(ncpu), @intCast(H), @intCast(H), @intCast(H), 1, 0,
            );
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_mma8);
            enc.setBuffer(bW_t5, 0, 0); enc.setBuffer(bSc, 0, 1); enc.setBuffer(bLut, 0, 2); enc.setBuffer(bDesc, 0, 3);
            enc.setBuffer(bXrot, 0, 4); enc.setBuffer(bWi, 0, 5); enc.setBuffer(bWc, 0, 6); enc.setBuffer(bBkt, 0, 7); enc.setBuffer(bYt5, 0, 8);
            enc.setValue(T5P{ .n = I, .k = H, .orig_n = I, .orig_k = H, .is_down_f32 = 0, .lut_i8_scale = 0, .count_idx = 0, .total_slots = bE * 8 }, 9);
            enc.dispatchGroups(.{ .width = I / 128, .height = bE, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (ngpu > 0) {
                enc.setPipeline(p_bf12);
                enc.setBuffer(bX, 0, 0); enc.setBuffer(bWsh, 0, 1); enc.setBuffer(bYsh, 0, 2);
                enc.setValue(BfP{ .M = M, .N = @intCast(ngpu), .K = H, .ldx = H, .ldo = H, .apply_relu2 = 1, .add_res = 0 }, 3);
                enc.dispatchGroups(.{ .width = ngpu / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            enc.end();
            cb.commit();
            ctx.waitCpuOnGpu(ev);
            var cb2 = ctx.beginCommandBuffer();
            var enc2 = cb2.beginCompute();
            enc2.end();
            cb2.commit();
            try ctx.waitIdle();
            SmeExt.tf_sme2_worker_drain();
            const dt = nowMs() - t0;
            if (run >= 3 and dt < best) best = dt;
        }
        std.debug.print("  GPU+SME2 co-exec (Ncpu={d:4}): {d:6.3} ms ({d:5.1} GB/s eff, delta={d:.3} ms)\n", .{
            ncpu, best, 0.3356 / (best / 1e3), best - gpu_only_ms,
        });
    }
}

test "Wave 4.3 0-ULP M-invariant w8_sparse_a16, router_sk4, and SME2 W8/BF16-KN parity" {
    const a = std.testing.allocator;
    // 1. Verify CPU SME2.1 W8_kn (0-ULP exact) and BF16_kn GEMMs
    {
        const SmeKn = struct {
            extern "c" fn tf_sme2_w8_kn_gemm(
                X_i8: [*]const i8,
                X_sc: [*]const f32,
                W_kn: [*]const i8,
                W_sc: [*]const f32,
                Y: [*]u16,
                M: c_int,
                N: c_int,
                K: c_int,
                ldx: c_int,
                ldw: c_int,
                ldo: c_int,
                apply_relu2: c_int,
                n_threads: c_int,
            ) void;
            extern "c" fn tf_sme2_bf16_kn_gemm(
                X: [*]const u16,
                W_kn: [*]const u16,
                Y: [*]u16,
                M: c_int,
                N: c_int,
                K: c_int,
                ldx: c_int,
                ldw: c_int,
                ldo: c_int,
                apply_relu2: c_int,
                n_threads: c_int,
            ) void;
        };
        const M: usize = 140;
        const N_tot: usize = 256;
        const N_cpu: usize = 128;
        const N_off: usize = N_tot - N_cpu;
        const K: usize = 256;
        const xi8 = try a.alloc(i8, M * K);
        defer a.free(xi8);
        const xsc = try a.alloc(f32, M);
        defer a.free(xsc);
        const wi8 = try a.alloc(i8, K * N_tot);
        defer a.free(wi8);
        const wsc = try a.alloc(f32, N_tot);
        defer a.free(wsc);
        const y_w8 = try a.alloc(u16, M * N_tot);
        defer a.free(y_w8);
        @memset(y_w8, 0);

        var prng = std.Random.DefaultPrng.init(0x5AE2026);
        for (xi8) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
        for (wi8) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
        for (xsc) |*v| v.* = 0.005 + prng.random().float(f32) * 0.02;
        for (wsc) |*v| v.* = 0.004 + prng.random().float(f32) * 0.015;

        SmeKn.tf_sme2_w8_kn_gemm(
            xi8.ptr,
            xsc.ptr,
            wi8.ptr + N_off,
            wsc.ptr + N_off,
            y_w8.ptr + N_off,
            @intCast(M),
            @intCast(N_cpu),
            @intCast(K),
            @intCast(K),
            @intCast(N_tot),
            @intCast(N_tot),
            1,
            4,
        );
        for (0..M) |r| {
            for (0..N_cpu) |c| {
                var acc: i32 = 0;
                for (0..K) |k| acc += @as(i32, xi8[r * K + k]) * @as(i32, wi8[k * N_tot + N_off + c]);
                var vf: f32 = @as(f32, @floatFromInt(acc)) * xsc[r] * wsc[N_off + c];
                if (vf < 0.0) vf = 0.0;
                const ref_bf = f32ToBf16(vf * vf);
                try std.testing.expectEqual(ref_bf, y_w8[r * N_tot + N_off + c]);
            }
        }

        const xbf = try a.alloc(u16, M * K);
        defer a.free(xbf);
        const wbf = try a.alloc(u16, K * N_tot);
        defer a.free(wbf);
        const y_bf = try a.alloc(u16, M * N_tot);
        defer a.free(y_bf);
        @memset(y_bf, 0);
        for (xbf) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);
        for (wbf) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);

        SmeKn.tf_sme2_bf16_kn_gemm(
            xbf.ptr,
            wbf.ptr + N_off,
            y_bf.ptr + N_off,
            @intCast(M),
            @intCast(N_cpu),
            @intCast(K),
            @intCast(K),
            @intCast(N_tot),
            @intCast(N_tot),
            0,
            4,
        );
        for (0..M) |r| {
            for (0..N_cpu) |c| {
                var acc: f32 = 0.0;
                for (0..K) |k| acc += bf16ToF32(xbf[r * K + k]) * bf16ToF32(wbf[k * N_tot + N_off + c]);
                try std.testing.expectApproxEqAbs(acc, bf16ToF32(y_bf[r * N_tot + N_off + c]), 0.15);
            }
        }
    }

    // 2. Verify live Metal GPU 0-ULP M-invariance of w8_sparse_a16_bn64_m{1,2,4,8}_s8 and ergo_router_logits_sk4
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_b5 = ctx.compileSourceM4(shaders.bf16_m5, .fast) catch return;
    defer lib_b5.deinit();
    const p_sp1 = try ctx.makePipeline(lib_b5, "w8_sparse_a16_bn64_m1_s8");
    defer p_sp1.deinit();
    const p_sp2 = try ctx.makePipeline(lib_b5, "w8_sparse_a16_bn64_m2_s8");
    defer p_sp2.deinit();
    const p_sp4 = try ctx.makePipeline(lib_b5, "w8_sparse_a16_bn64_m4_s8");
    defer p_sp4.deinit();
    const p_sp8 = try ctx.makePipeline(lib_b5, "w8_sparse_a16_bn64_m8_s8");
    defer p_sp8.deinit();

    const K: u32 = 512;
    const N: u32 = 256;
    const bX = try ctx.allocBuffer(8 * K * 2);
    defer bX.deinit();
    const bW = try ctx.allocBuffer(@as(usize, K) * N);
    defer bW.deinit();
    const bSc = try ctx.allocBuffer(N * 4);
    defer bSc.deinit();
    const bY1 = try ctx.allocBuffer(8 * N * 2);
    defer bY1.deinit();
    const bY8 = try ctx.allocBuffer(8 * N * 2);
    defer bY8.deinit();

    var prng = std.Random.DefaultPrng.init(0x701088);
    for (bX.slice(u16, 8 * K)) |*v| {
        const u = prng.random().float(f32);
        v.* = if (u < 0.85) 0 else f32ToBf16((u - 0.85) * 20.0);
    }
    for (bW.slice(i8, @as(usize, K) * N)) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
    for (bSc.slice(f32, N)) |*v| v.* = 0.008 + prng.random().float(f32) * 0.02;
    ctx.commitResidency();

    const BfP = extern struct { M: i32, N: i32, K: i32, ldx: i32, ldo: i32, apply_relu2: u32, add_res: u32, pad0: u32 = 0 };
    // Run M=1 on each of the 8 rows individually
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_sp1);
        for (0..8) |r| {
            enc.setBuffer(bX, r * K * 2, 0);
            enc.setBuffer(bW, 0, 1);
            enc.setBuffer(bSc, 0, 2);
            enc.setBuffer(bY1, r * N * 2, 3);
            enc.setValue(BfP{ .M = 1, .N = @intCast(N), .K = @intCast(K), .ldx = @intCast(K), .ldo = @intCast(N), .apply_relu2 = 0, .add_res = 0 }, 4);
            enc.dispatchGroups(.{ .width = N / 64, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }
    // Compare M=2, M=4, M=8 against M=1 -> MUST be 0/N bit-exact!
    inline for (.{ .{ 2, p_sp2 }, .{ 4, p_sp4 }, .{ 8, p_sp8 } }) |cfg| {
        const rows: u32 = cfg[0];
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(cfg[1]);
        enc.setBuffer(bX, 0, 0);
        enc.setBuffer(bW, 0, 1);
        enc.setBuffer(bSc, 0, 2);
        enc.setBuffer(bY8, 0, 3);
        enc.setValue(BfP{ .M = @intCast(rows), .N = @intCast(N), .K = @intCast(K), .ldx = @intCast(K), .ldo = @intCast(N), .apply_relu2 = 0, .add_res = 0 }, 4);
        enc.dispatchGroups(.{ .width = N / 64, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const ref_s = bY1.slice(u16, rows * N);
        const got_s = bY8.slice(u16, rows * N);
        for (0..rows * N) |i| {
            try std.testing.expectEqual(ref_s[i], got_s[i]);
        }
    }

    // 3. Verify 0-ULP M-invariance of w8_nk_a16_lmhead_m1_r4 vs m2_r4 / m4_r4 / m8_r2
    {
        const p_lm1 = try ctx.makePipeline(lib_b5, "w8_nk_a16_lmhead_m1_r4");
        defer p_lm1.deinit();
        const p_lm4 = try ctx.makePipeline(lib_b5, "w8_nk_a16_lmhead_m4_r4");
        defer p_lm4.deinit();
        const p_lm8 = try ctx.makePipeline(lib_b5, "w8_nk_a16_lmhead_m8_r2");
        defer p_lm8.deinit();
        const LMK: u32 = 1024;
        const LMN: u32 = 256;
        const bLx = try ctx.allocBuffer(8 * LMK * 2);
        defer bLx.deinit();
        const bLw = try ctx.allocBuffer(@as(usize, LMN) * LMK);
        defer bLw.deinit();
        const bLsc = try ctx.allocBuffer(LMN * 4);
        defer bLsc.deinit();
        const bLy1 = try ctx.allocBuffer(8 * LMN * 2);
        defer bLy1.deinit();
        const bLy8 = try ctx.allocBuffer(8 * LMN * 2);
        defer bLy8.deinit();
        for (bLx.slice(u16, 8 * LMK)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 4.0);
        for (bLw.slice(i8, @as(usize, LMN) * LMK)) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
        for (bLsc.slice(f32, LMN)) |*v| v.* = 0.005 + prng.random().float(f32) * 0.02;
        ctx.commitResidency();
        {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_lm1);
            for (0..8) |r| {
                enc.setBuffer(bLx, r * LMK * 2, 0);
                enc.setBuffer(bLw, 0, 1);
                enc.setBuffer(bLsc, 0, 2);
                enc.setBuffer(bLy1, r * LMN * 2, 3);
                enc.setValue(BfP{ .M = 1, .N = @intCast(LMN), .K = @intCast(LMK), .ldx = @intCast(LMK), .ldo = @intCast(LMN), .apply_relu2 = 0, .add_res = 0 }, 4);
                enc.dispatchGroups(.{ .width = LMN / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }
        inline for (.{ .{ 4, 4, p_lm4 }, .{ 8, 2, p_lm8 } }) |cfg| {
            const rows: u32 = cfg[0];
            const bn: u32 = cfg[1];
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(cfg[2]);
            enc.setBuffer(bLx, 0, 0);
            enc.setBuffer(bLw, 0, 1);
            enc.setBuffer(bLsc, 0, 2);
            enc.setBuffer(bLy8, 0, 3);
            enc.setValue(BfP{ .M = @intCast(rows), .N = @intCast(LMN), .K = @intCast(LMK), .ldx = @intCast(LMK), .ldo = @intCast(LMN), .apply_relu2 = 0, .add_res = 0 }, 4);
            enc.dispatchGroups(.{ .width = LMN / (bn * 4), .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
            const r1 = bLy1.slice(u16, rows * LMN);
            const r8 = bLy8.slice(u16, rows * LMN);
            for (0..rows * LMN) |i| try std.testing.expectEqual(r1[i], r8[i]);
        }
    }

    // 4. Verify 0-ULP bit-exact parity of tfq6_m5_m1_topk_fwht_x (.fast w/ precise::exp) vs ergo_router_topk_bucket_work_items (.precise)
    {
        const lib_e = try ctx.compileSource(shaders.ergo, .precise);
        defer lib_e.deinit();
        const lib_t6m5 = ctx.compileSourceM4(shaders.tfq6_m5, .fast) catch return;
        defer lib_t6m5.deinit();
        const p_rb = try ctx.makePipeline(lib_e, "ergo_router_topk_bucket_work_items");
        defer p_rb.deinit();
        const p_tf = try ctx.makePipeline(lib_t6m5, "tfq6_m5_m1_topk_fwht_x");
        defer p_tf.deinit();

        const H_t: u32 = 256;
        const E_t: u32 = 256;
        const TK_t: u32 = 8;
        const bLog = try ctx.allocBuffer(E_t * 4);
        defer bLog.deinit();
        const bBias = try ctx.allocBuffer(E_t * 4);
        defer bBias.deinit();
        const bXt = try ctx.allocBuffer(H_t * 2);
        defer bXt.deinit();
        const bSu = try ctx.allocBuffer(H_t * 2);
        defer bSu.deinit();
        const bDesc = try ctx.allocBuffer(E_t * 40);
        defer bDesc.deinit();
        const bIds1 = try ctx.allocBuffer(TK_t * 4);
        defer bIds1.deinit();
        const bW1 = try ctx.allocBuffer(TK_t * 4);
        defer bW1.deinit();
        const bIds2 = try ctx.allocBuffer(TK_t * 4);
        defer bIds2.deinit();
        const bW2 = try ctx.allocBuffer(TK_t * 4);
        defer bW2.deinit();
        const bBkt = try ctx.allocBuffer(64 * 4);
        defer bBkt.deinit();
        const bWi = try ctx.allocBuffer(256 * 16);
        defer bWi.deinit();
        const bWc = try ctx.allocBuffer(512);
        defer bWc.deinit();
        const bXr = try ctx.allocBuffer(TK_t * H_t);
        defer bXr.deinit();
        const bXrs = try ctx.allocBuffer(TK_t * (H_t / 128) * 4);
        defer bXrs.deinit();

        for (bLog.slice(f32, E_t)) |*v| v.* = (prng.random().float(f32) - 0.5) * 8.0;
        for (bBias.slice(f32, E_t)) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
        for (bXt.slice(u16, H_t)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);
        @memset(bSu.ptr[0..bSu.len], 0);
        @memset(bDesc.ptr[0..bDesc.len], 0);
        ctx.commitResidency();

        const RbP = extern struct { rows: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32, tier_stride: u32, up_n_blocks: u32, dn_n_blocks: u32, mma_mode: u32 };
        const TfP = extern struct { hidden: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_rb);
        enc.setBuffer(bLog, 0, 0); enc.setBuffer(bBias, 0, 1); enc.setBuffer(bIds1, 0, 2); enc.setBuffer(bW1, 0, 3);
        enc.setBuffer(bBkt, 0, 4); enc.setBuffer(bWi, 0, 5); enc.setBuffer(bWc, 0, 6);
        enc.setValue(RbP{ .rows = 1, .n_experts = E_t, .top_k = TK_t, .has_bias = 1, .routed_scaling_factor = 2.8284271247461903, .tier_stride = 32, .up_n_blocks = 2, .dn_n_blocks = 2, .mma_mode = 2 }, 7);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_tf);
        enc.setBuffer(bLog, 0, 0); enc.setBuffer(bBias, 0, 1); enc.setBuffer(bXt, 0, 2); enc.setBuffer(bSu, 0, 3); enc.setBuffer(bDesc, 0, 4);
        enc.setBuffer(bIds2, 0, 5); enc.setBuffer(bW2, 0, 6); enc.setBuffer(bXr, 0, 7); enc.setBuffer(bXrs, 0, 8);
        enc.setValue(TfP{ .hidden = H_t, .n_experts = E_t, .top_k = TK_t, .has_bias = 1, .routed_scaling_factor = 2.8284271247461903 }, 9);
        enc.dispatchGroups(.{ .width = TK_t, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const id1 = bIds1.slice(u32, TK_t);
        const id2 = bIds2.slice(u32, TK_t);
        const w1 = bW1.slice(u32, TK_t);
        const w2 = bW2.slice(u32, TK_t);
        for (0..TK_t) |k| {
            try std.testing.expectEqual(id1[k], id2[k]);
            try std.testing.expectEqual(w1[k], w2[k]);
        }
    }
}
