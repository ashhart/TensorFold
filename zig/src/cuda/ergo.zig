//! Ergo CUDA launch wrappers and architecture helpers.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const tfq5 = @import("tfq5.zig");
pub const kernel_src = @import("ergo_kernels.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

const model = @import("ergo_model.zig");
pub const default_rms_norm_eps = model.default_rms_norm_eps;
pub const default_rope_theta = model.default_rope_theta;
pub const default_routed_scaling_factor = model.default_routed_scaling_factor;
pub const default_routed_scaling_factor_f32 = model.default_routed_scaling_factor_f32;
pub const ErgoConfig = model.ErgoConfig;
pub const WeightDtype = model.WeightDtype;
pub const WeightRole = model.WeightRole;
pub const WeightSpec = model.WeightSpec;
pub const weightLoadSpec = model.weightLoadSpec;
pub const transposeBf16Matrix = model.transposeBf16Matrix;
pub const ErgoResidual = model.ErgoResidual;
pub const ErgoRouter = model.ErgoRouter;

/// Compiled Ergo CUDA serving module (`kernels.ergo` fatbin or PTX) and launch wrappers.
pub const ErgoKernels = struct {
    d: *const Driver,
    mod: Module,
    residual_norm: Function,
    qk_norm_rope: Function,
    qk_norm_nope: Function,
    sigmoid_topk_router: Function,
    relu2_bf16: Function,
    expert_rmsnorm_sum: Function,

    /// Loads Ergo kernels from TensorFold's embedded `kernels.ergo` fatbin.
    pub fn load(d: *const Driver) !ErgoKernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.ergo);
        errdefer mod.unload();
        return fromModule(d, mod);
    }

    /// Loads Ergo kernels from JIT-compiled PTX text (e.g. NVRTC output of `kernel_src.cuda_source`).
    pub fn loadPtx(d: *const Driver, ptx: [:0]const u8, log: []u8) !ErgoKernels {
        var mod = try Module.loadPtx(d, ptx, log);
        errdefer mod.unload();
        return fromModule(d, mod);
    }

    pub fn fromModule(d: *const Driver, mod: Module) !ErgoKernels {
        return .{
            .d = d,
            .mod = mod,
            .residual_norm = try mod.function("ergo_residual_norm_f32_bf16_k"),
            .qk_norm_rope = try mod.function("ergo_qk_norm_interleaved_rope_k"),
            .qk_norm_nope = try mod.function("ergo_qk_norm_nope_k"),
            .sigmoid_topk_router = try mod.function("ergo_sigmoid_topk_router_k"),
            .relu2_bf16 = try mod.function("ergo_relu2_bf16_k"),
            .expert_rmsnorm_sum = try mod.function("ergo_expert_rmsnorm_weighted_sum_bf16_k"),
        };
    }

    pub fn unload(self: *ErgoKernels) void {
        self.mod.unload();
        self.* = undefined;
    }

    pub const ResidualNormArgs = struct {
        branch_bf16: u64,
        residual_in: u64,
        post_w: u64,
        residual_scale: u64,
        next_w: u64 = 0,
        shared_bf16: u64 = 0,
        shared_scale: u64 = 0,
        residual_out: u64,
        next_input_bf16: u64 = 0,
        num_tokens: u32,
        hidden: u32,
        branch_stride: u32 = 0,
        res_stride: u32 = 0,
        shared_stride: u32 = 0,
        next_stride: u32 = 0,
        eps: f32 = default_rms_norm_eps,
        post_w_bf16: bool = false,
        next_w_bf16: bool = false,
        shared_scale_bf16: bool = true,
    };

    /// Launches `ergo_residual_norm_f32_bf16_k` (exact fused sublayer boundary).
    pub fn residualNorm(self: *const ErgoKernels, stream: Stream, p: ResidualNormArgs) !void {
        if (p.num_tokens == 0 or p.hidden == 0) return error.InvalidErgoConfig;
        const b_stride = if (p.branch_stride != 0) p.branch_stride else p.hidden;
        const r_stride = if (p.res_stride != 0) p.res_stride else p.hidden;
        const sh_stride = if (p.shared_stride != 0) p.shared_stride else p.hidden;
        const n_stride = if (p.next_stride != 0) p.next_stride else p.hidden;
        const flags: u32 = @as(u32, @intFromBool(p.post_w_bf16)) |
            (@as(u32, @intFromBool(p.next_w_bf16)) << 1) |
            (@as(u32, @intFromBool(p.shared_scale_bf16)) << 2);
        var a: launch_.Args = .{};
        a.add(p.branch_bf16);
        a.add(p.residual_in);
        a.add(p.post_w);
        a.add(p.residual_scale);
        a.add(p.next_w);
        a.add(p.shared_bf16);
        a.add(p.shared_scale);
        a.add(p.residual_out);
        a.add(p.next_input_bf16);
        a.add(p.hidden);
        a.add(b_stride);
        a.add(r_stride);
        a.add(sh_stride);
        a.add(n_stride);
        a.add(p.eps);
        a.add(flags);
        try launch_.launch(self.residual_norm, .{ .grid = .{ .x = p.num_tokens }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Launches `ergo_qk_norm_interleaved_rope_k` for local layers (`(l + 1) % 4 != 0`).
    pub fn qkNormInterleavedRope(
        self: *const ErgoKernels,
        stream: Stream,
        q_bf16: u64,
        k_bf16: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        positions: u64,
        num_tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        q_stride: u32,
        k_stride: u32,
        eps: f32,
        rope_theta: f32,
        q_norm_bf16: bool,
        k_norm_bf16: bool,
    ) !void {
        if (num_tokens == 0 or num_q_heads == 0 or num_kv_heads == 0 or head_dim == 0 or (head_dim % 2) != 0) {
            return error.InvalidErgoConfig;
        }
        const flags: u32 = @as(u32, @intFromBool(q_norm_bf16)) | (@as(u32, @intFromBool(k_norm_bf16)) << 1);
        var a: launch_.Args = .{};
        a.add(q_bf16);
        a.add(k_bf16);
        a.add(q_norm_w);
        a.add(k_norm_w);
        a.add(positions);
        a.add(num_q_heads);
        a.add(num_kv_heads);
        a.add(head_dim);
        a.add(q_stride);
        a.add(k_stride);
        a.add(eps);
        a.add(rope_theta);
        a.add(flags);
        try launch_.launch(
            self.qk_norm_rope,
            .{ .grid = .{ .x = num_q_heads + num_kv_heads, .y = num_tokens }, .block = .{ .x = 32 } },
            stream,
            &a,
        );
    }

    /// Launches `ergo_qk_norm_nope_k` for global NoPE layers (`(l + 1) % 4 == 0`).
    pub fn qkNormNope(
        self: *const ErgoKernels,
        stream: Stream,
        q_bf16: u64,
        k_bf16: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        num_tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        q_stride: u32,
        k_stride: u32,
        eps: f32,
        qk_scale: f32, // a global layer's bf16 sqrt(global_attention_scale), ergo_round.qkScale; 0: none
        q_norm_bf16: bool,
        k_norm_bf16: bool,
    ) !void {
        if (num_tokens == 0 or num_q_heads == 0 or num_kv_heads == 0 or head_dim == 0) {
            return error.InvalidErgoConfig;
        }
        const flags: u32 = @as(u32, @intFromBool(q_norm_bf16)) | (@as(u32, @intFromBool(k_norm_bf16)) << 1);
        var a: launch_.Args = .{};
        a.add(q_bf16);
        a.add(k_bf16);
        a.add(q_norm_w);
        a.add(k_norm_w);
        a.add(num_q_heads);
        a.add(num_kv_heads);
        a.add(head_dim);
        a.add(q_stride);
        a.add(k_stride);
        a.add(eps);
        a.add(qk_scale);
        a.add(flags);
        try launch_.launch(
            self.qk_norm_nope,
            .{ .grid = .{ .x = num_q_heads + num_kv_heads, .y = num_tokens }, .block = .{ .x = 32 } },
            stream,
            &a,
        );
    }

    /// Launches `ergo_sigmoid_topk_router_k` (FP32 logits + sigmoid + bias top-8 selection + renorm * 2*sqrt(2)).
    pub fn sigmoidTopkRouter(
        self: *const ErgoKernels,
        stream: Stream,
        logits: u64,
        router_bias: u64,
        top_ids: u64,
        top_weights: u64,
        num_tokens: u32,
        num_experts: u32,
        top_k: u32,
        logit_stride: u32,
        out_stride: u32,
        routed_scaling_factor: f32,
    ) !void {
        if (num_tokens == 0 or num_experts == 0 or top_k == 0 or top_k > 32 or logit_stride < num_experts or out_stride < top_k) {
            return error.InvalidErgoConfig;
        }
        var a: launch_.Args = .{};
        a.add(logits);
        a.add(router_bias);
        a.add(top_ids);
        a.add(top_weights);
        a.add(num_tokens);
        a.add(num_experts);
        a.add(top_k);
        a.add(logit_stride);
        a.add(out_stride);
        a.add(routed_scaling_factor);
        try launch_.launch(self.sigmoid_topk_router, .{ .grid = .{ .x = num_tokens }, .block = .{ .x = 32 } }, stream, &a);
    }

    /// Launches `ergo_relu2_bf16_k` (`bf16(relu(f32(x))^2)`) for Layer 0 dense FFN and shared expert.
    pub fn relu2Bf16(self: *const ErgoKernels, stream: Stream, x_in: u64, y_out: u64, count: u64) !void {
        if (count == 0) return;
        const blocks: u32 = @intCast(@min(@as(u64, 65535), (count + 255) / 256));
        var a: launch_.Args = .{};
        a.add(x_in);
        a.add(y_out);
        a.add(count);
        try launch_.launch(self.relu2_bf16, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Launches `ergo_expert_rmsnorm_weighted_sum_bf16_k` (standalone per-expert output RMSNorm + weighted top-k sum).
    pub fn expertRmsNormWeightedSum(
        self: *const ErgoKernels,
        stream: Stream,
        ey: u64,
        expert_norm_w: u64,
        picks: u64,
        weights: u64,
        out: u64,
        rows: u32,
        dims: u32,
        num_experts: u32,
        top_k: u32,
        pick_stride: u32,
        weight_stride: u32,
        slot_stride: u32,
        out_stride: u32,
        eps: f32,
        in_f32: bool,
        out_f32: bool,
        norm_w_bf16: bool,
    ) !void {
        if (rows == 0 or dims == 0 or num_experts == 0 or top_k == 0 or top_k > 32 or out_stride < dims) {
            return error.InvalidErgoConfig;
        }
        const flags: u32 = @as(u32, @intFromBool(in_f32)) |
            (@as(u32, @intFromBool(out_f32)) << 1) |
            (@as(u32, @intFromBool(norm_w_bf16)) << 2);
        var a: launch_.Args = .{};
        a.add(ey);
        a.add(expert_norm_w);
        a.add(picks);
        a.add(weights);
        a.add(out);
        a.add(dims);
        a.add(num_experts);
        a.add(top_k);
        a.add(pick_stride);
        a.add(weight_stride);
        a.add(slot_stride);
        a.add(out_stride);
        a.add(eps);
        a.add(flags);
        try launch_.launch(self.expert_rmsnorm_sum, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Runs the complete Ergo 2-projection TFQ routed MoE layer (router -> optional EP remap -> TFQ up_relu2 +.
    pub fn moeLayerTfq5(
        self: *const ErgoKernels,
        tfq5_k: *const tfq5.Kernels,
        stream: Stream,
        l: tfq5.MoeLayer,
        x: u64,
        x_stride: usize,
        router_logits: u64,
        router_bias: u64,
        expert_norm_w: u64,
        picks_global: u64,
        picks_local: u64,
        weights: u64,
        out: u64,
        out_stride: u32,
        rows: u32,
        cfg: ErgoConfig,
        in_f32: bool,
        out_f32: bool,
        norm_w_bf16: bool,
    ) !void {
        if (l.has_gate) return error.InvalidErgoConfig;
        try self.sigmoidTopkRouter(
            stream,
            router_logits,
            router_bias,
            picks_global,
            weights,
            rows,
            cfg.num_experts,
            cfg.top_k,
            cfg.num_experts,
            cfg.top_k,
            cfg.routed_scaling_factor,
        );
        const picks_for_moe: u64 = if (l.total_experts > l.experts and l.experts > 0) blk: {
            try tfq5_k.remapOwnPicks(stream, picks_global, picks_local, rows * cfg.top_k, l.first_expert, l.experts);
            break :blk picks_local;
        } else picks_global;
        try tfq5_k.moeErgo(
            stream,
            l,
            x,
            x_stride,
            expert_norm_w,
            picks_for_moe,
            cfg.top_k,
            weights,
            cfg.top_k,
            out,
            out_stride,
            rows,
            cfg.top_k,
            cfg.rms_norm_eps,
            in_f32,
            out_f32,
            norm_w_bf16,
        );
    }
};

test {
    _ = @import("ergo_test.zig");
    _ = @import("ergo_round.zig");
}
