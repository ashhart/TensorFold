// Amazon-FMR/Ergo (ErgoForCausalLM) architecture helpers, numerical-stability math,
// hybrid local/global KV cache layout, Vulkan pipeline bundle, and CPU reference kernels.
const std = @import("std");
const gpu = @import("gpu.zig");
const cfg_mod = @import("config.zig");
const tfq5 = @import("tfq5.zig");
const ktfq5 = @import("kernels_tfq5.zig");
const kergo = @import("kernels_ergo.zig");

const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const ModelConfig = cfg_mod.ModelConfig;

pub const DEFAULT_HIDDEN_SIZE: usize = 8192;
pub const DEFAULT_NUM_LAYERS: usize = 64;
pub const DEFAULT_VOCAB_SIZE: usize = 262144;
pub const DEFAULT_MAX_POSITION: usize = 1048576;
pub const DEFAULT_NUM_HEADS: usize = 64;
pub const DEFAULT_NUM_KV_HEADS: usize = 8;
pub const DEFAULT_HEAD_DIM: usize = 128;
pub const DEFAULT_RMS_EPS: f32 = 1e-12;
pub const DEFAULT_SLIDING_WINDOW: usize = 512;
pub const DEFAULT_ROPE_THETA: f64 = 1_000_000.0;
pub const DEFAULT_L0_INTERMEDIATE: usize = 32768;
pub const DEFAULT_NUM_EXPERTS: usize = 256;
pub const DEFAULT_TOP_K: usize = 8;
pub const DEFAULT_MOE_INTERMEDIATE: usize = 4096;
pub const DEFAULT_SHARED_INTERMEDIATE: usize = 8192;
pub const DEFAULT_ROUTED_SCALING_FACTOR: f32 = 2.8284271247461903; // 2 * sqrt(2)
pub const DEFAULT_BOS_ID: u32 = 2;
pub const DEFAULT_EOS_IDS = [_]u32{ 1, 248 };
pub const DSPARK_TARGET_LAYERS = [_]u32{ 1, 16, 31, 46, 61 };

// 3:1 local SWA (512 + interleaved RoPE) / global full causal (NoPE) schedule:
// Global layers are 3, 7, 11, ..., 63 ((l + 1) % 4 == 0).
pub inline fn isLocalLayer(layer_idx: usize) bool {
    return ((layer_idx + 1) % 4) != 0;
}

pub inline fn isGlobalLayer(layer_idx: usize) bool {
    return ((layer_idx + 1) % 4) == 0;
}

// Layer 0 is dense non-gated ReLU^2 FFN; Layers 1..63 are routed MoE + shared expert.
pub inline fn isMoeLayer(layer_idx: usize) bool {
    return layer_idx > 0;
}

pub fn countLocalLayers(num_layers: usize) usize {
    var n: usize = 0;
    for (0..num_layers) |li| {
        if (isLocalLayer(li)) n += 1;
    }
    return n;
}

pub fn countGlobalLayers(num_layers: usize) usize {
    return num_layers - countLocalLayers(num_layers);
}

pub fn attentionScale(head_dim: usize, is_local: bool, global_attention_scale: f32) f32 {
    const base: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    return if (is_local) base else base * global_attention_scale;
}

// ============================================================================
// Gated Spherical ErgoResidual Coefficients (ERGO_TENSORFOLD_SPEC.md §3.3)
//   alpha = sigmoid(s)
//   beta  = sqrt(1 - alpha^2)             if s < 1
//         = alpha * sqrt(2*e^-s + e^-2s)  if s >= 1
// Computed in f64 to avoid catastrophic cancellation at large positive s.
// ============================================================================
pub const AlphaBeta = struct {
    alpha: f32,
    beta: f32,
};

pub fn computeResidualAlphaBeta(s_f32: f32) AlphaBeta {
    const s: f64 = @floatCast(s_f32);
    const alpha: f64 = if (s >= 0.0)
        1.0 / (1.0 + @exp(-s))
    else blk: {
        const es = @exp(s);
        break :blk es / (1.0 + es);
    };
    const beta: f64 = if (s < 1.0)
        @sqrt(@max(0.0, 1.0 - alpha * alpha))
    else blk: {
        const ems = @exp(-s);
        break :blk alpha * @sqrt(@max(0.0, 2.0 * ems + ems * ems));
    };
    return .{
        .alpha = @floatCast(alpha),
        .beta = @floatCast(beta),
    };
}

pub const ResidualAlphaBetaHost = struct {
    alpha: []f32,
    beta: []f32,

    pub fn deinit(self: ResidualAlphaBetaHost, a: std.mem.Allocator) void {
        a.free(self.alpha);
        a.free(self.beta);
    }
};

pub fn precomputeResidualAlphaBeta(a: std.mem.Allocator, scale_f32: []const f32) !ResidualAlphaBetaHost {
    const alpha = try a.alloc(f32, scale_f32.len);
    errdefer a.free(alpha);
    const beta = try a.alloc(f32, scale_f32.len);
    errdefer a.free(beta);
    for (scale_f32, 0..) |s, i| {
        const ab = computeResidualAlphaBeta(s);
        alpha[i] = ab.alpha;
        beta[i] = ab.beta;
    }
    return .{ .alpha = alpha, .beta = beta };
}

pub const ErgoResidualCoeffs = struct {
    alpha: BufferRef = .{},
    beta: BufferRef = .{},
};

// ============================================================================
// Checkpoint Transpose Helpers (ERGO_TENSORFOLD_SPEC.md §3)
//   - gate_kernel:       [H, E] -> [E, H]
//   - shared_up_proj:    [H, S] -> [S, H]
//   - shared_down_proj:  [S, H] -> [H, S]
//   - BF16 routed 3D:    [E, in, out] -> [E, out, in]
// ============================================================================
pub fn transposeBf16Matrix(
    a: std.mem.Allocator,
    src: []align(1) const u16,
    rows_in: usize,
    cols_out: usize,
) ![]u16 {
    if (src.len != rows_in * cols_out) return error.ShapeMismatch;
    const dst = try a.alloc(u16, rows_in * cols_out);
    for (0..rows_in) |r| {
        const row = src[r * cols_out ..][0..cols_out];
        for (0..cols_out) |c| {
            dst[c * rows_in + r] = row[c];
        }
    }
    return dst;
}

pub fn transposeStacked3dBf16(
    a: std.mem.Allocator,
    src: []align(1) const u16,
    n_experts: usize,
    rows_in: usize,
    cols_out: usize,
) ![]u16 {
    const plane = rows_in * cols_out;
    if (src.len != n_experts * plane) return error.ShapeMismatch;
    const dst = try a.alloc(u16, n_experts * plane);
    for (0..n_experts) |e| {
        const s_e = src[e * plane ..][0..plane];
        const d_e = dst[e * plane ..][0..plane];
        for (0..rows_in) |r| {
            for (0..cols_out) |c| {
                d_e[c * rows_in + r] = s_e[r * cols_out + c];
            }
        }
    }
    return dst;
}

// ============================================================================
// Hybrid Local-Ring / Global-Full KV Cache Footprint Layout
//   48 local layers: fixed 512-token ring buffers (~48 MiB total K+V in BF16/FP16)
//   16 global layers: full causal context (64 KiB/tok -> 16 GiB @ 256K, 64 GiB @ 1M)
// ============================================================================
pub const ErgoKvLayout = struct {
    num_layers: usize,
    num_local_layers: usize,
    num_global_layers: usize,
    kv_width: usize, // num_kv_heads * head_dim
    local_slots: usize, // sliding_window (512)
    global_slots: usize, // max_context
    bytes_per_elem: usize, // 2 for FP16/BF16
    local_layer_bytes: usize, // single K or V cache for one local layer
    global_layer_bytes: usize, // single K or V cache for one global layer
    total_kv_bytes: usize, // total K + V across all local + global layers
    bytes_per_global_token: usize, // K + V across all global layers per token

    pub fn compute(c: ModelConfig, max_context: usize) ErgoKvLayout {
        const num_layers = c.num_layers;
        var n_local: usize = 0;
        var n_global: usize = 0;
        for (0..num_layers) |li| {
            if (c.layer_is_sliding[li]) n_local += 1 else n_global += 1;
        }
        const kv_w = c.num_kv_heads * c.head_dim;
        const sw = if (c.sliding_window > 0) c.sliding_window else DEFAULT_SLIDING_WINDOW;
        const loc_slots = @min(sw, max_context);
        const elem_b: usize = 2;
        const loc_b = loc_slots * kv_w * elem_b;
        const glob_b = max_context * kv_w * elem_b;
        const per_tok = n_global * 2 * kv_w * elem_b;
        const total = 2 * (n_local * loc_b + n_global * glob_b);
        return .{
            .num_layers = num_layers,
            .num_local_layers = n_local,
            .num_global_layers = n_global,
            .kv_width = kv_w,
            .local_slots = loc_slots,
            .global_slots = max_context,
            .bytes_per_elem = elem_b,
            .local_layer_bytes = loc_b,
            .global_layer_bytes = glob_b,
            .total_kv_bytes = total,
            .bytes_per_global_token = per_tok,
        };
    }
};

// ============================================================================
// Vulkan Pipeline Bundle for Ergo + TFQ5 Serving
// ============================================================================
pub const ErgoPipelines = struct {
    ctx: *gpu.Context,
    rms_norm_bf16: Pipeline,
    residual_norm: Pipeline,
    qk_norm_rope: Pipeline,
    sigmoid_topk_router: Pipeline,
    relu2: Pipeline,
    expert_rmsnorm_sum: Pipeline,
    tfq5_gemv: ?Pipeline = null,
    tfq5_moe_up_relu2: ?Pipeline = null,
    tfq5_moe_down: ?Pipeline = null,
    tfq5_moe_down_rmsnorm_sum: ?Pipeline = null,
    tfq5_dequant_f16: ?Pipeline = null,
    tfq5_dequant_bf16: ?Pipeline = null,

    pub fn compile(a: std.mem.Allocator, ctx: *gpu.Context, need_tfq5: bool) !ErgoPipelines {
        const rms_spv = try kergo.spvErgoRmsNormBf16(a);
        defer a.free(rms_spv);
        const rms_p = try ctx.createPipeline(rms_spv, "ergo_rms_norm_bf16", false);
        errdefer ctx.destroyPipeline(rms_p);

        const res_spv = try kergo.spvErgoResidualNorm(a);
        defer a.free(res_spv);
        const res_p = try ctx.createPipeline(res_spv, "ergo_residual_norm", false);
        errdefer ctx.destroyPipeline(res_p);

        const qk_spv = try kergo.spvErgoQkNormInterleavedRope(a);
        defer a.free(qk_spv);
        const qk_p = try ctx.createPipeline(qk_spv, "ergo_qk_norm_rope", false);
        errdefer ctx.destroyPipeline(qk_p);

        const rt_spv = try kergo.spvErgoSigmoidTopkRouter(a);
        defer a.free(rt_spv);
        const rt_p = try ctx.createPipeline(rt_spv, "ergo_sigmoid_router", false);
        errdefer ctx.destroyPipeline(rt_p);

        const r2_spv = try kergo.spvErgoRelu2(a);
        defer a.free(r2_spv);
        const r2_p = try ctx.createPipeline(r2_spv, "ergo_relu2", false);
        errdefer ctx.destroyPipeline(r2_p);

        const es_spv = try kergo.spvErgoExpertRmsNormSum(a);
        defer a.free(es_spv);
        const es_p = try ctx.createPipeline(es_spv, "ergo_expert_rmsnorm_sum", false);
        errdefer ctx.destroyPipeline(es_p);

        var out = ErgoPipelines{
            .ctx = ctx,
            .rms_norm_bf16 = rms_p,
            .residual_norm = res_p,
            .qk_norm_rope = qk_p,
            .sigmoid_topk_router = rt_p,
            .relu2 = r2_p,
            .expert_rmsnorm_sum = es_p,
        };
        errdefer out.deinit();

        if (need_tfq5) {
            const gv_spv = try ktfq5.spvTfq5Gemv(a);
            defer a.free(gv_spv);
            out.tfq5_gemv = try ctx.createPipeline(gv_spv, "tfq5_gemv", false);

            const mu_spv = try ktfq5.spvTfq5MoeUpRelu2(a);
            defer a.free(mu_spv);
            out.tfq5_moe_up_relu2 = try ctx.createPipeline(mu_spv, "tfq5_moe_up_relu2", false);

            const md_spv = try ktfq5.spvTfq5MoeDown(a);
            defer a.free(md_spv);
            out.tfq5_moe_down = try ctx.createPipeline(md_spv, "tfq5_moe_down", false);

            const mds_spv = try ktfq5.spvTfq5MoeDownRmsNormSum(a);
            defer a.free(mds_spv);
            out.tfq5_moe_down_rmsnorm_sum = try ctx.createPipeline(mds_spv, "tfq5_moe_down_rmsnorm_sum", false);

            const dq16_spv = try ktfq5.spvTfq5DequantBlock(a, false);
            defer a.free(dq16_spv);
            out.tfq5_dequant_f16 = try ctx.createPipeline(dq16_spv, "tfq5_dequant_f16", false);

            const dqbf_spv = try ktfq5.spvTfq5DequantBlock(a, true);
            defer a.free(dqbf_spv);
            out.tfq5_dequant_bf16 = try ctx.createPipeline(dqbf_spv, "tfq5_dequant_bf16", false);
        }

        return out;
    }

    pub fn deinit(self: *ErgoPipelines) void {
        if (self.tfq5_dequant_bf16) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_dequant_f16) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_moe_down_rmsnorm_sum) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_moe_down) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_moe_up_relu2) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_gemv) |p| self.ctx.destroyPipeline(p);
        self.ctx.destroyPipeline(self.expert_rmsnorm_sum);
        self.ctx.destroyPipeline(self.relu2);
        self.ctx.destroyPipeline(self.sigmoid_topk_router);
        self.ctx.destroyPipeline(self.qk_norm_rope);
        self.ctx.destroyPipeline(self.residual_norm);
        self.ctx.destroyPipeline(self.rms_norm_bf16);
    }
};

// ============================================================================
// CPU Reference Implementations (1:1 with ERGO_TENSORFOLD_SPEC.md §3)
// ============================================================================
pub fn bf16RoundF32(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F800000) == 0x7F800000) return x;
    const lsb = (bits >> 16) & 1;
    const rounded = (bits +% (0x7FFF + lsb)) & 0xFFFF0000;
    return @bitCast(rounded);
}

pub fn rmsNormF32Ref(out: []f32, x: []const f32, w: []const f32, eps: f32, round_bf16: bool) void {
    std.debug.assert(out.len == x.len and w.len == x.len);
    var sum_sq: f64 = 0.0;
    for (x) |v| sum_sq += @as(f64, v) * @as(f64, v);
    const inv: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps)));
    for (0..x.len) |i| {
        const y = x[i] * inv * w[i];
        out[i] = if (round_bf16) bf16RoundF32(y) else y;
    }
}

pub fn residualNormRef(
    a: std.mem.Allocator,
    branch_in: []const f32,
    residual_inout: []f32,
    post_w: []const f32,
    scale_s: []const f32,
    next_w: []const f32,
    next_out: []f32,
    eps: f32,
    shared: ?[]const f32,
    shared_scale: ?[]const f32,
) !void {
    const h = residual_inout.len;
    const branch = try a.alloc(f32, h);
    defer a.free(branch);
    @memcpy(branch, branch_in);

    if (shared) |sh| {
        const s_norm = try a.alloc(f32, h);
        defer a.free(s_norm);
        rmsNormF32Ref(s_norm, sh, shared_scale.?, eps, true);
        for (0..h) |i| branch[i] = bf16RoundF32(branch[i] + s_norm[i]);
    }

    const branch_norm = try a.alloc(f32, h);
    defer a.free(branch_norm);
    rmsNormF32Ref(branch_norm, branch, post_w, eps, false);

    for (0..h) |i| {
        const ab = computeResidualAlphaBeta(scale_s[i]);
        residual_inout[i] = ab.alpha * branch_norm[i] + ab.beta * residual_inout[i];
    }

    rmsNormF32Ref(next_out, residual_inout, next_w, eps, true);
}

pub fn sigmoidTopkRouterRef(
    logits: []const f32,
    router_bias: []const f32,
    routed_scaling_factor: f32,
    top_ids_out: []u32,
    top_weights_out: []f32,
) void {
    const n_exp = logits.len;
    const top_k = top_ids_out.len;
    std.debug.assert(router_bias.len == n_exp and top_weights_out.len == top_k and n_exp <= kergo.MAX_ROUTER_EXPERTS);

    var probs: [kergo.MAX_ROUTER_EXPERTS]f32 = undefined;
    var sel: [kergo.MAX_ROUTER_EXPERTS]f32 = undefined;
    for (0..n_exp) |e| {
        const p: f32 = 1.0 / (1.0 + @exp(-logits[e]));
        probs[e] = p;
        sel[e] = p + router_bias[e];
    }

    var sum_p: f32 = 0.0;
    for (0..top_k) |k| {
        var best_s: f32 = -std.math.inf(f32);
        var best_e: usize = 0;
        for (0..n_exp) |e| {
            if (sel[e] > best_s) {
                best_s = sel[e];
                best_e = e;
            }
        }
        sel[best_e] = -std.math.inf(f32);
        top_ids_out[k] = @intCast(best_e);
        top_weights_out[k] = probs[best_e];
        sum_p += probs[best_e];
    }

    const mult: f32 = if (sum_p > 1e-20) (routed_scaling_factor / sum_p) else 0.0;
    for (0..top_k) |k| top_weights_out[k] *= mult;
}

pub fn interleavedRopeRef(vec: []f32, pos: u32, rope_theta: f64, round_bf16: bool) void {
    const hd = vec.len;
    const half = hd / 2;
    const p: f64 = @floatFromInt(pos);
    for (0..half) |i| {
        const exp_arg = -(@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(hd)));
        const freq = std.math.pow(f64, rope_theta, exp_arg);
        const angle = p * freq;
        const c: f32 = @floatCast(@cos(angle));
        const s: f32 = @floatCast(@sin(angle));
        const x0 = vec[2 * i];
        const x1 = vec[2 * i + 1];
        const r0 = x0 * c - x1 * s;
        const r1 = x1 * c + x0 * s;
        vec[2 * i] = if (round_bf16) bf16RoundF32(r0) else r0;
        vec[2 * i + 1] = if (round_bf16) bf16RoundF32(r1) else r1;
    }
}

pub fn expertRmsNormCombineRef(
    a: std.mem.Allocator,
    ey_flat: []const f32, // [top_k, hidden]
    expert_scales_flat: []const f32, // [num_experts, hidden]
    top_ids: []const u32,
    top_weights: []const f32,
    hidden: usize,
    eps: f32,
    out: []f32,
) !void {
    @memset(out, 0.0);
    const yn = try a.alloc(f32, hidden);
    defer a.free(yn);
    for (top_ids, top_weights, 0..) |eid, wk, s| {
        const ey_s = ey_flat[s * hidden ..][0..hidden];
        const sc_e = expert_scales_flat[@as(usize, eid) * hidden ..][0..hidden];
        rmsNormF32Ref(yn, ey_s, sc_e, eps, true);
        for (0..hidden) |d| out[d] += wk * yn[d];
    }
    for (out) |*v| v.* = bf16RoundF32(v.*);
}

// ============================================================================
// Unit Tests
// ============================================================================
test "ergo ErgoResidual alpha/beta numerical stability across s < 1 and s >= 1" {
    const test_vals = [_]f32{ -50.0, -20.0, -5.0, -1.0, 0.0, 0.5, 0.99999, 1.0, 1.00001, 2.0, 10.0, 20.0, 50.0, 80.0 };
    for (test_vals) |s| {
        const ab = computeResidualAlphaBeta(s);
        try std.testing.expect(!std.math.isNan(ab.alpha) and !std.math.isInf(ab.alpha));
        try std.testing.expect(!std.math.isNan(ab.beta) and !std.math.isInf(ab.beta));
        try std.testing.expect(ab.alpha >= 0.0 and ab.alpha <= 1.0);
        try std.testing.expect(ab.beta >= 0.0 and ab.beta <= 1.0);
        // Unit sphere invariant: alpha^2 + beta^2 == 1
        const r2 = @as(f64, ab.alpha) * @as(f64, ab.alpha) + @as(f64, ab.beta) * @as(f64, ab.beta);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), r2, 1e-5);
    }

    // Continuity across branch boundary s = 1.0
    const lo = computeResidualAlphaBeta(0.999999);
    const at = computeResidualAlphaBeta(1.0);
    const hi = computeResidualAlphaBeta(1.000001);
    try std.testing.expectApproxEqAbs(lo.alpha, at.alpha, 1e-5);
    try std.testing.expectApproxEqAbs(lo.beta, at.beta, 1e-5);
    try std.testing.expectApproxEqAbs(hi.alpha, at.alpha, 1e-5);
    try std.testing.expectApproxEqAbs(hi.beta, at.beta, 1e-5);

    // At s = 20, naive f32 sqrt(1 - alpha^2) collapses to 0, whereas s >= 1 branch preserves ~sqrt(2)*e^(-10) ~ 6.42e-5!
    const s20 = computeResidualAlphaBeta(20.0);
    const expected_beta20: f32 = @floatCast(@sqrt(2.0 * @exp(-20.0)));
    try std.testing.expectApproxEqRel(expected_beta20, s20.beta, 1e-4);
    try std.testing.expect(s20.beta > 5.0e-5);
}

test "ergo 3:1 local/global schedule, MoE layers, and hybrid KV cache footprint" {
    try std.testing.expectEqual(@as(usize, 48), countLocalLayers(64));
    try std.testing.expectEqual(@as(usize, 16), countGlobalLayers(64));

    // Verify exact global layers: 3, 7, 11, ..., 63
    for (0..64) |li| {
        const expected_global = ((li + 1) % 4 == 0);
        try std.testing.expectEqual(expected_global, isGlobalLayer(li));
        try std.testing.expectEqual(!expected_global, isLocalLayer(li));
        try std.testing.expectEqual(li > 0, isMoeLayer(li));
    }

    // Verify Ergo-1.1T hybrid KV footprint (64 KiB/tok global + 48 MiB local K/V -> 16 GiB @ 256K, 64 GiB @ 1M)
    var cfg = std.mem.zeroes(ModelConfig);
    cfg.num_layers = 64;
    cfg.num_kv_heads = 8;
    cfg.head_dim = 128;
    cfg.sliding_window = 512;
    for (0..64) |li| cfg.layer_is_sliding[li] = isLocalLayer(li);

    const kv_256k = ErgoKvLayout.compute(cfg, 262144);
    try std.testing.expectEqual(@as(usize, 48), kv_256k.num_local_layers);
    try std.testing.expectEqual(@as(usize, 16), kv_256k.num_global_layers);
    try std.testing.expectEqual(@as(usize, 65536), kv_256k.bytes_per_global_token); // 64 KiB/tok
    const expected_global_256k: usize = 16 * 1024 * 1024 * 1024; // 16 GiB
    const expected_local_total: usize = 48 * 2 * 512 * 8 * 128 * 2; // 96 MiB K+V
    try std.testing.expectEqual(expected_global_256k + expected_local_total, kv_256k.total_kv_bytes);
}

test "ergo sigmoid+router_bias top-8 router math, transposes, RoPE, and residual_norm" {
    const a = std.testing.allocator;

    // 1. Sigmoid + router_bias top-8 router
    var logits: [256]f32 = @splat(-2.0);
    var bias: [256]f32 = @splat(0.0);
    // Make experts 5, 17, 42, 99, 100, 150, 200, 255 win via bias even with varying logits!
    const winners = [_]usize{ 5, 17, 42, 99, 100, 150, 200, 255 };
    for (winners, 0..) |e, idx| {
        logits[e] = -0.5 + 0.25 * @as(f32, @floatFromInt(idx));
        bias[e] = 1.5;
    }
    // Give expert 3 a high logit but large negative bias so it must NOT be selected!
    logits[3] = 5.0;
    bias[3] = -2.0;

    var top_ids: [8]u32 = undefined;
    var top_w: [8]f32 = undefined;
    sigmoidTopkRouterRef(&logits, &bias, DEFAULT_ROUTED_SCALING_FACTOR, &top_ids, &top_w);

    var w_sum: f32 = 0.0;
    for (top_ids, top_w) |id, w| {
        try std.testing.expect(id != 3);
        try std.testing.expect(w > 0.0);
        w_sum += w;
    }
    try std.testing.expectApproxEqAbs(DEFAULT_ROUTED_SCALING_FACTOR, w_sum, 1e-5);
    // Highest sel_score should be expert 255 (highest logit among +1.5 biased winners)
    try std.testing.expectEqual(@as(u32, 255), top_ids[0]);

    // 2. Verify checkpoint matrix transpose ([in, out] -> [out, in])
    const mat_in = [_]u16{ 1, 2, 3, 4, 5, 6 }; // [2, 3]
    const mat_t = try transposeBf16Matrix(a, &mat_in, 2, 3);
    defer a.free(mat_t);
    try std.testing.expectEqualSlices(u16, &.{ 1, 4, 2, 5, 3, 6 }, mat_t);

    // 3. Verify interleaved-pair (2i, 2i+1) RoPE preserves L2 norm
    var qh: [128]f32 = undefined;
    var norm_before: f64 = 0.0;
    for (0..128) |i| {
        qh[i] = @sin(@as(f32, @floatFromInt(i)) * 0.21 + 0.3);
        norm_before += @as(f64, qh[i]) * @as(f64, qh[i]);
    }
    interleavedRopeRef(&qh, 42, DEFAULT_ROPE_THETA, false);
    var norm_after: f64 = 0.0;
    for (qh) |v| norm_after += @as(f64, v) * @as(f64, v);
    try std.testing.expectApproxEqRel(norm_before, norm_after, 1e-5);

    // 4. Verify per-expert output RMSNorm + BF16 round BEFORE weighted sum + residual_norm
    const H: usize = 16;
    var ey: [2 * H]f32 = undefined;
    var esc: [4 * H]f32 = @splat(1.0);
    for (0..H) |d| {
        ey[d] = 2.0; // expert 0 raw output -> RMSNorm gives 1.0
        ey[H + d] = -4.0; // expert 1 raw output -> RMSNorm gives -1.0
    }
    var routed: [H]f32 = undefined;
    try expertRmsNormCombineRef(a, &ey, &esc, &.{ 0, 1 }, &.{ 1.5, 0.5 }, H, DEFAULT_RMS_EPS, &routed);
    for (routed) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-2);

    // residual_norm with shared expert
    var res: [H]f32 = @splat(1.0);
    var post_w: [H]f32 = @splat(1.0);
    var scale_s: [H]f32 = @splat(0.0); // alpha = 0.5, beta = sqrt(0.75)
    var next_w: [H]f32 = @splat(1.0);
    var sh_vec: [H]f32 = @splat(3.0);
    var sh_sc: [H]f32 = @splat(1.0);
    var next_in: [H]f32 = undefined;
    try residualNormRef(a, &routed, &res, &post_w, &scale_s, &next_w, &next_in, DEFAULT_RMS_EPS, &sh_vec, &sh_sc);
    const ab0 = computeResidualAlphaBeta(0.0);
    const expected_res = ab0.alpha * 1.0 + ab0.beta * 1.0;
    for (res) |v| try std.testing.expectApproxEqAbs(expected_res, v, 1e-4);
    for (next_in) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-2);
}
