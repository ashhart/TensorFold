// Amazon-FMR/Ergo (ErgoForCausalLM) architecture helpers, numerical-stability math,
// hybrid local/global KV cache layout, Vulkan pipeline bundle, and CPU reference kernels.
const std = @import("std");
const gpu = @import("gpu.zig");
const cfg_mod = @import("config.zig");
const tfq5 = @import("tfq5.zig");
const ktfq5 = @import("kernels_tfq5.zig");
const kergo = @import("kernels_ergo.zig");
const routerScore = @import("router_score.zig").routerScore;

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
    _ = is_local;
    _ = global_attention_scale;
    const base: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    return base;
}

pub fn qkScale(is_local: bool, global_attention_scale: f32) f32 {
    return if (is_local) 1.0 else bf16RoundF32(@floatCast(@sqrt(@as(f64, global_attention_scale))));
}

pub fn scaleQkRef(x: f32, scale: f32) f32 {
    return bf16RoundF32(x * bf16RoundF32(scale));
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
        var features: @import("vk.zig").VkPhysicalDeviceFeatures2 = .{};
        ctx.inst.getPhysicalDeviceFeatures2(ctx.phys, &features);
        if (features.features.shaderFloat64 == 0) return error.ErgoRequiresShaderFloat64;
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
        // The six errdefers above already own the base pipelines, so a TFQ5 failure releases only its own.
        errdefer out.destroyTfq5();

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

    fn destroyTfq5(self: *ErgoPipelines) void {
        if (self.tfq5_dequant_bf16) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_dequant_f16) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_moe_down_rmsnorm_sum) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_moe_down) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_moe_up_relu2) |p| self.ctx.destroyPipeline(p);
        if (self.tfq5_gemv) |p| self.ctx.destroyPipeline(p);
    }

    pub fn deinit(self: *ErgoPipelines) void {
        self.destroyTfq5();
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
        const em = @exp(-logits[e]); // inf below about -88.72, where exp(x) / (1 + exp(x)) keeps the representable tail
        const p: f32 = if (std.math.isInf(em)) @exp(logits[e]) / (1.0 + @exp(logits[e])) else 1.0 / (1.0 + em);
        probs[e] = p;
        sel[e] = routerScore(p + router_bias[e]);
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

    const denom: f32 = sum_p + 1e-20;
    for (0..top_k) |k| top_weights_out[k] = bf16RoundF32((top_weights_out[k] / denom) * routed_scaling_factor);
}

pub fn interleavedRopeRef(vec: []f32, pos: u32, rope_theta: f64, round_bf16: bool) void {
    const hd = vec.len;
    const half = hd / 2;
    const p: f64 = @floatFromInt(pos);
    for (0..half) |i| {
        const exp_arg = -(@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(hd)));
        const raw_freq = std.math.pow(f64, rope_theta, exp_arg);
        const freq = if (round_bf16) @as(f64, @as(f32, @floatCast(1.0 / std.math.pow(f64, rope_theta, -exp_arg)))) else raw_freq;
        const angle = p * freq;
        const attention_scaling = @import("ergo_rope64.zig").default_attention_scaling;
        const c: f32 = @floatCast(@cos(angle) * attention_scaling);
        const s: f32 = @floatCast(@sin(angle) * attention_scaling);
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
test {
    _ = @import("ergo_math_test.zig");
}

test "router reference keeps representable negative-tail probability" {
    var ids: [1]u32 = undefined;
    var weights: [1]f32 = undefined;
    for ([_]f32{ -88.5, -89, -90, -95 }) |logit| {
        sigmoidTopkRouterRef(&.{logit}, &.{0}, 1.0, &ids, &weights);
        const p = @exp(@as(f64, logit)) / (1.0 + @exp(@as(f64, logit)));
        try std.testing.expectEqual(@as(u32, 0), ids[0]);
        try std.testing.expect(std.math.isFinite(weights[0]) and weights[0] > 0);
        try std.testing.expectApproxEqRel(p / (p + 1e-20), @as(f64, weights[0]), 0.01);
    }
    sigmoidTopkRouterRef(&.{0}, &.{0}, 1.0, &ids, &weights);
    try std.testing.expectEqual(@as(f32, 1), weights[0]);
}

test "ergo pipeline bundle releases each pipeline exactly once when a TFQ5 pipeline fails" {
    const vk = @import("vk.zig");
    const Mock = struct {
        created: u64 = 0,
        fail_at: u64 = std.math.maxInt(u64),
        destroyed: [16]u8 = @splat(0),

        fn of(dev: vk.VkDevice) *@This() {
            return @ptrCast(@alignCast(dev));
        }
        fn features(_: vk.VkPhysicalDevice, out: *vk.VkPhysicalDeviceFeatures2) callconv(vk.VKAPI_CALL) void {
            out.features.shaderFloat64 = 1;
        }
        fn createModule(_: vk.VkDevice, _: *const vk.VkShaderModuleCreateInfo, _: ?*const anyopaque, out: *vk.VkShaderModule) callconv(vk.VKAPI_CALL) vk.VkResult {
            out.* = 1;
            return vk.VK_SUCCESS;
        }
        fn destroyModule(_: vk.VkDevice, _: vk.VkShaderModule, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {}
        fn create(dev: vk.VkDevice, _: vk.VkPipelineCache, _: u32, _: [*]const vk.VkComputePipelineCreateInfo, _: ?*const anyopaque, out: [*]vk.VkPipeline) callconv(vk.VKAPI_CALL) vk.VkResult {
            const self = of(dev);
            if (self.created == self.fail_at) return vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
            self.created += 1;
            out[0] = self.created;
            return vk.VK_SUCCESS;
        }
        fn destroy(dev: vk.VkDevice, p: vk.VkPipeline, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
            of(dev).destroyed[@intCast(p)] += 1;
        }
    };
    for ([_]u64{ 6, 9, std.math.maxInt(u64) }) |fail_at| {
        var mock = Mock{ .fail_at = fail_at };
        var ctx: gpu.Context = undefined;
        ctx.device = @ptrCast(&mock);
        ctx.phys = @ptrCast(&mock);
        ctx.pipeline_cache = vk.VK_NULL_HANDLE;
        ctx.pipeline_layout = vk.VK_NULL_HANDLE;
        ctx.has_full_subgroups = false;
        ctx.capture_isa = false;
        ctx.caps = .{};
        ctx.inst.getPhysicalDeviceFeatures2 = &Mock.features;
        ctx.dev.createShaderModule = &Mock.createModule;
        ctx.dev.destroyShaderModule = &Mock.destroyModule;
        ctx.dev.createComputePipelines = &Mock.create;
        ctx.dev.destroyPipeline = &Mock.destroy;
        if (ErgoPipelines.compile(std.testing.allocator, &ctx, true)) |bundle| {
            var pipes = bundle;
            try std.testing.expectEqual(@as(u64, 12), mock.created);
            pipes.deinit();
        } else |err| {
            try std.testing.expectEqual(error.PipelineFailed, err);
            try std.testing.expectEqual(fail_at, mock.created);
        }
        for (mock.destroyed[1 .. mock.created + 1]) |n| try std.testing.expectEqual(@as(u8, 1), n);
        for (mock.destroyed[mock.created + 1 ..]) |n| try std.testing.expectEqual(@as(u8, 0), n);
    }
}
