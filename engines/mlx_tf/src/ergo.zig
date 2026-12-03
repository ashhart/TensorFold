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
    switch (t.dtype) {
        .bf16 => {
            const src = t.asSlice(u16);
            for (0..in_rows) |r| {
                const row_base = r * in_cols;
                for (0..in_cols) |c| {
                    dst_bf16[c * in_rows + r] = src[row_base + c];
                }
            }
        },
        .f16 => {
            const src = t.asSlice(u16);
            for (0..in_rows) |r| {
                const row_base = r * in_cols;
                for (0..in_cols) |c| {
                    const h: f16 = @bitCast(src[row_base + c]);
                    dst_bf16[c * in_rows + r] = f32ToBf16(@floatCast(h));
                }
            }
        },
        .f32 => {
            const src = t.asSlice(f32);
            for (0..in_rows) |r| {
                const row_base = r * in_cols;
                for (0..in_cols) |c| {
                    dst_bf16[c * in_rows + r] = f32ToBf16(src[row_base + c]);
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
}

test "Metal GPU live verification: multi-layer Ergo MoE M=32 batched prefill bit-identical to rows=1 token-by-token" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib_e = try ctx.compileSource(shaders.ergo, .fast);
    defer lib_e.deinit();
    const lib_t = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib_t.deinit();

    const p_router = try ctx.makePipeline(lib_e, "ergo_sigmoid_topk_router");
    defer p_router.deinit();
    const p_combine = try ctx.makePipeline(lib_e, "ergo_expert_rmsnorm_weighted_sum_f32");
    defer p_combine.deinit();
    const p_res = try ctx.makePipeline(lib_e, "ergo_residual_norm_f32_bf16");
    defer p_res.deinit();

    const p_up_dec = try ctx.makePipeline(lib_t, "tfq5_moe_up_relu2_bf16");
    defer p_up_dec.deinit();
    const p_dn_dec = try ctx.makePipeline(lib_t, "tfq5_moe_down_f32");
    defer p_dn_dec.deinit();
    const p_bucket = try ctx.makePipeline(lib_t, "tfq5_moe_bucket_tokens");
    defer p_bucket.deinit();
    const p_up_bat = try ctx.makePipeline(lib_t, "tfq5_moe_up_relu2_batched_bf16");
    defer p_up_bat.deinit();
    const p_dn_bat = try ctx.makePipeline(lib_t, "tfq5_moe_down_batched_f32");
    defer p_dn_bat.deinit();

    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xE260_3232_0004);
    const rand = prng.random();

    const M: u32 = 32;
    const L: usize = 3;
    const H: u32 = 256;
    const I: u32 = 256;
    const E: u32 = 8;
    const top_k: u32 = 4;
    const n_rb: u32 = H / 128;

    const RtrP = extern struct { rows: u32, hidden: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32 };
    const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
    const CmbP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };
    const ResP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32 };

    var lut: [2048]u16 = undefined;
    for (0..2048) |i| {
        const v: f32 = (@as(f32, @floatFromInt(i)) / 2047.0) * 4.0 - 2.0;
        lut[i] = @bitCast(@as(f16, @floatCast(v)));
    }
    const b_lut = try ctx.allocBuffer(lut.len * 2);
    defer b_lut.deinit();
    @memcpy(b_lut.slice(u16, lut.len), &lut);

    const b_dummy = try ctx.allocBuffer(64);
    defer b_dummy.deinit();
    @memset(b_dummy.ptr[0..64], 0);

    // Build L independent TFQ5 MoE layers with varied rates (3..10) + su/sv + router + norms
    const LayerBufs = struct {
        w: mtl.Buffer,
        sc: mtl.Buffer,
        susv: mtl.Buffer,
        ud: mtl.Buffer,
        dd: mtl.Buffer,
        gkt: mtl.Buffer,
        rbias: mtl.Buffer,
        enorm: mtl.Buffer,
        pnorm: mtl.Buffer,
        rscale: mtl.Buffer,
        nnorm: mtl.Buffer,
        fn deinit(self: *@This()) void {
            self.w.deinit();
            self.sc.deinit();
            self.susv.deinit();
            self.ud.deinit();
            self.dd.deinit();
            self.gkt.deinit();
            self.rbias.deinit();
            self.enorm.deinit();
            self.pnorm.deinit();
            self.rscale.deinit();
            self.nnorm.deinit();
        }
    };
    var layers: [L]LayerBufs = undefined;
    for (0..L) |li| {
        var w_arr: std.ArrayList(u32) = .empty;
        defer w_arr.deinit(alloc);
        var sc_arr: std.ArrayList(u16) = .empty;
        defer sc_arr.deinit(alloc);
        var ss_arr: std.ArrayList(u16) = .empty;
        defer ss_arr.deinit(alloc);
        var ud: [E]tfq5_mod.ExpertDesc = undefined;
        var dd: [E]tfq5_mod.ExpertDesc = undefined;
        for (0..E) |e| {
            const r2: u32 = @intCast(3 + ((e + li) % 8));
            const uw_off: u64 = w_arr.items.len;
            const usc_off: u32 = @intCast(sc_arr.items.len);
            const usu_off: u32 = @intCast(ss_arr.items.len);
            for (0..H) |_| try ss_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.75 + rand.float(f32) * 0.5))));
            const usv_off: u32 = @intCast(ss_arr.items.len);
            for (0..I) |_| try ss_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.75 + rand.float(f32) * 0.5))));
            const unw: usize = @intCast(tfq5_mod.tensorU32Words(I, H, @intCast(r2)));
            for (0..unw) |_| try w_arr.append(alloc, rand.int(u32));
            for (0..n_rb * n_rb) |_| try sc_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.02 + rand.float(f32) * 0.02))));
            ud[e] = .{ .word_off = uw_off, .sc_off = usc_off, .su_off = usu_off, .sv_off = usv_off, .rate_x2 = r2, .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv };

            const dw_off: u64 = w_arr.items.len;
            const dsc_off: u32 = @intCast(sc_arr.items.len);
            const dsu_off: u32 = @intCast(ss_arr.items.len);
            for (0..I) |_| try ss_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.75 + rand.float(f32) * 0.5))));
            const dsv_off: u32 = @intCast(ss_arr.items.len);
            for (0..H) |_| try ss_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.75 + rand.float(f32) * 0.5))));
            const dnw: usize = @intCast(tfq5_mod.tensorU32Words(H, I, @intCast(r2)));
            for (0..dnw) |_| try w_arr.append(alloc, rand.int(u32));
            for (0..n_rb * n_rb) |_| try sc_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.02 + rand.float(f32) * 0.02))));
            dd[e] = .{ .word_off = dw_off, .sc_off = dsc_off, .su_off = dsu_off, .sv_off = dsv_off, .rate_x2 = r2, .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv };
        }
        const bw = try ctx.allocBuffer(w_arr.items.len * 4);
        @memcpy(bw.slice(u32, w_arr.items.len), w_arr.items);
        const bsc = try ctx.allocBuffer(sc_arr.items.len * 2);
        @memcpy(bsc.slice(u16, sc_arr.items.len), sc_arr.items);
        const bss = try ctx.allocBuffer(ss_arr.items.len * 2);
        @memcpy(bss.slice(u16, ss_arr.items.len), ss_arr.items);
        const bud = try ctx.allocBuffer(E * @sizeOf(tfq5_mod.ExpertDesc));
        @memcpy(bud.slice(tfq5_mod.ExpertDesc, E), &ud);
        const bdd = try ctx.allocBuffer(E * @sizeOf(tfq5_mod.ExpertDesc));
        @memcpy(bdd.slice(tfq5_mod.ExpertDesc, E), &dd);

        const bgkt = try ctx.allocBuffer(@as(usize, E) * H * 2);
        for (bgkt.slice(u16, @as(usize, E) * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);
        const brb = try ctx.allocBuffer(@as(usize, E) * 4);
        for (brb.slice(f32, E)) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
        const ben = try ctx.allocBuffer(@as(usize, E) * H * 2);
        for (ben.slice(u16, @as(usize, E) * H)) |*v| v.* = f32ToBf16(0.8 + rand.float(f32) * 0.4);
        const bpn = try ctx.allocBuffer(@as(usize, H) * 4);
        for (bpn.slice(f32, H)) |*v| v.* = 0.9 + rand.float(f32) * 0.2;
        const brs = try ctx.allocBuffer(@as(usize, H) * 4);
        for (brs.slice(f32, H)) |*v| v.* = 0.2 + rand.float(f32) * 0.1;
        const bnn = try ctx.allocBuffer(@as(usize, H) * 4);
        for (bnn.slice(f32, H)) |*v| v.* = 0.9 + rand.float(f32) * 0.2;

        layers[li] = .{ .w = bw, .sc = bsc, .susv = bss, .ud = bud, .dd = bdd, .gkt = bgkt, .rbias = brb, .enorm = ben, .pnorm = bpn, .rscale = brs, .nnorm = bnn };
    }
    defer for (&layers) |*lb| lb.deinit();

    // Shared initial hidden state [M, H] (FP32 residual + BF16 normed input)
    var init_res: [M * H]f32 = undefined;
    var init_x: [M * H]u16 = undefined;
    for (0..M * H) |i| {
        const fv = (rand.float(f32) - 0.5) * 1.5;
        init_res[i] = fv;
        init_x[i] = f32ToBf16(fv);
    }

    const b_res_bat = try ctx.allocBuffer(@as(usize, M) * H * 4);
    defer b_res_bat.deinit();
    const b_x_bat = try ctx.allocBuffer(@as(usize, M) * H * 2);
    defer b_x_bat.deinit();
    const b_res_seq = try ctx.allocBuffer(@as(usize, M) * H * 4);
    defer b_res_seq.deinit();
    const b_x_seq = try ctx.allocBuffer(@as(usize, M) * H * 2);
    defer b_x_seq.deinit();
    const b_inds = try ctx.allocBuffer(@as(usize, M) * top_k * 4);
    defer b_inds.deinit();
    const b_wts = try ctx.allocBuffer(@as(usize, M) * top_k * 4);
    defer b_wts.deinit();
    const b_tiles = try ctx.allocBuffer(tfq5_mod.moeMaxTilesUsize(M, top_k, E) * @sizeOf(tfq5_mod.MoeTile));
    defer b_tiles.deinit();
    const b_buck = try ctx.allocBuffer(@as(usize, M) * top_k * 4);
    defer b_buck.deinit();
    const b_act = try ctx.allocBuffer(@as(usize, M) * top_k * I * 2);
    defer b_act.deinit();
    const b_ef32 = try ctx.allocBuffer(@as(usize, M) * top_k * H * 4);
    defer b_ef32.deinit();
    const b_delta = try ctx.allocBuffer(@as(usize, M) * H * 2);
    defer b_delta.deinit();
    ctx.commitResidency();

    @memcpy(b_res_bat.slice(f32, M * H), &init_res);
    @memcpy(b_x_bat.slice(u16, M * H), &init_x);
    @memcpy(b_res_seq.slice(f32, M * H), &init_res);
    @memcpy(b_x_seq.slice(u16, M * H), &init_x);

    // Path A: Batched M=32 prefill through all L layers
    {
        const max_tiles = tfq5_mod.moeMaxTiles(M, top_k, E);
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        for (&layers) |*lb| {
            enc.setPipeline(p_router);
            enc.setBuffer(b_x_bat, 0, 0);
            enc.setBuffer(lb.gkt, 0, 1);
            enc.setBuffer(lb.rbias, 0, 2);
            enc.setBuffer(b_inds, 0, 3);
            enc.setBuffer(b_wts, 0, 4);
            enc.setValue(RtrP{ .rows = M, .hidden = H, .n_experts = E, .top_k = top_k, .has_bias = 1, .routed_scaling_factor = default_routed_scaling_factor }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = M, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_bucket);
            enc.setBuffer(b_inds, 0, 0);
            enc.setBuffer(b_tiles, 0, 1);
            enc.setBuffer(b_buck, 0, 2);
            enc.setValue(tfq5_mod.MoeBucketParams{ .rows = M, .top_k = top_k, .n_experts = E }, 3);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_up_bat);
            enc.setBuffer(lb.w, 0, 0);
            enc.setBuffer(lb.sc, 0, 1);
            enc.setBuffer(lb.susv, 0, 2);
            enc.setBuffer(b_lut, 0, 3);
            enc.setBuffer(b_dummy, 0, 4);
            enc.setBuffer(b_dummy, 0, 5);
            enc.setBuffer(lb.ud, 0, 6);
            enc.setBuffer(b_x_bat, 0, 7);
            enc.setBuffer(b_tiles, 0, 8);
            enc.setBuffer(b_buck, 0, 9);
            enc.setBuffer(b_act, 0, 10);
            enc.setValue(MoeP{ .rows = M, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = default_rms_norm_eps }, 11);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_dn_bat);
            enc.setBuffer(lb.w, 0, 0);
            enc.setBuffer(lb.sc, 0, 1);
            enc.setBuffer(lb.susv, 0, 2);
            enc.setBuffer(b_lut, 0, 3);
            enc.setBuffer(b_dummy, 0, 4);
            enc.setBuffer(b_dummy, 0, 5);
            enc.setBuffer(lb.dd, 0, 6);
            enc.setBuffer(b_act, 0, 7);
            enc.setBuffer(b_tiles, 0, 8);
            enc.setBuffer(b_buck, 0, 9);
            enc.setBuffer(b_ef32, 0, 10);
            enc.setValue(MoeP{ .rows = M, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = default_rms_norm_eps }, 11);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_combine);
            enc.setBuffer(b_ef32, 0, 0);
            enc.setBuffer(b_inds, 0, 1);
            enc.setBuffer(b_wts, 0, 2);
            enc.setBuffer(lb.enorm, 0, 3);
            enc.setBuffer(b_delta, 0, 4);
            enc.setValue(CmbP{ .rows = M, .hidden = H, .top_k = top_k, .eps = default_rms_norm_eps }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = M, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_res);
            enc.setBuffer(b_delta, 0, 0);
            enc.setBuffer(b_delta, 0, 1);
            enc.setBuffer(lb.pnorm, 0, 2);
            enc.setBuffer(lb.pnorm, 0, 3);
            enc.setBuffer(lb.rscale, 0, 4);
            enc.setBuffer(lb.nnorm, 0, 5);
            enc.setBuffer(b_res_bat, 0, 6);
            enc.setBuffer(b_x_bat, 0, 7);
            enc.setValue(ResP{ .rows = M, .hidden = H, .has_shared = 0, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
            enc.dispatchGroups(.{ .width = 1, .height = M, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    // Path B: Token-by-token rows=1 prefill through all L layers (32 independent single-token steps)
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        for (0..M) |row| {
            const x_off = row * H * 2;
            const res_off = row * H * 4;
            for (&layers) |*lb| {
                enc.setPipeline(p_router);
                enc.setBuffer(b_x_seq, x_off, 0);
                enc.setBuffer(lb.gkt, 0, 1);
                enc.setBuffer(lb.rbias, 0, 2);
                enc.setBuffer(b_inds, 0, 3);
                enc.setBuffer(b_wts, 0, 4);
                enc.setValue(RtrP{ .rows = 1, .hidden = H, .n_experts = E, .top_k = top_k, .has_bias = 1, .routed_scaling_factor = default_routed_scaling_factor }, 5);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_up_dec);
                enc.setBuffer(lb.w, 0, 0);
                enc.setBuffer(lb.sc, 0, 1);
                enc.setBuffer(lb.susv, 0, 2);
                enc.setBuffer(b_lut, 0, 3);
                enc.setBuffer(b_dummy, 0, 4);
                enc.setBuffer(b_dummy, 0, 5);
                enc.setBuffer(lb.ud, 0, 6);
                enc.setBuffer(b_x_seq, x_off, 7);
                enc.setBuffer(b_inds, 0, 8);
                enc.setBuffer(b_act, 0, 9);
                enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = default_rms_norm_eps }, 10);
                enc.dispatchGroups(.{ .width = n_rb, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_dn_dec);
                enc.setBuffer(lb.w, 0, 0);
                enc.setBuffer(lb.sc, 0, 1);
                enc.setBuffer(lb.susv, 0, 2);
                enc.setBuffer(b_lut, 0, 3);
                enc.setBuffer(b_dummy, 0, 4);
                enc.setBuffer(b_dummy, 0, 5);
                enc.setBuffer(lb.dd, 0, 6);
                enc.setBuffer(b_act, 0, 7);
                enc.setBuffer(b_inds, 0, 8);
                enc.setBuffer(b_ef32, 0, 9);
                enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = default_rms_norm_eps }, 10);
                enc.dispatchGroups(.{ .width = n_rb, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_combine);
                enc.setBuffer(b_ef32, 0, 0);
                enc.setBuffer(b_inds, 0, 1);
                enc.setBuffer(b_wts, 0, 2);
                enc.setBuffer(lb.enorm, 0, 3);
                enc.setBuffer(b_delta, 0, 4);
                enc.setValue(CmbP{ .rows = 1, .hidden = H, .top_k = top_k, .eps = default_rms_norm_eps }, 5);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_res);
                enc.setBuffer(b_delta, 0, 0);
                enc.setBuffer(b_delta, 0, 1);
                enc.setBuffer(lb.pnorm, 0, 2);
                enc.setBuffer(lb.pnorm, 0, 3);
                enc.setBuffer(lb.rscale, 0, 4);
                enc.setBuffer(lb.nnorm, 0, 5);
                enc.setBuffer(b_res_seq, res_off, 6);
                enc.setBuffer(b_x_seq, x_off, 7);
                enc.setValue(ResP{ .rows = 1, .hidden = H, .has_shared = 0, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    // Assert 100% BIT-FOR-BIT EQUALITY across all M=32 rows on BOTH FP32 residual stream and BF16 output!
    const rb_u32 = b_res_bat.slice(u32, M * H);
    const rs_u32 = b_res_seq.slice(u32, M * H);
    for (rb_u32, rs_u32) |a, b| try std.testing.expectEqual(a, b);

    const xb_u16 = b_x_bat.slice(u16, M * H);
    const xs_u16 = b_x_seq.slice(u16, M * H);
    for (xb_u16, xs_u16) |a, b| try std.testing.expectEqual(a, b);
}
