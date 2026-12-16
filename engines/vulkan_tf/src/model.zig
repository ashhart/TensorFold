// Bare-metal Vulkan single-command-buffer transformer forward pass and generation engine.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
const gguf = @import("gguf.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kmoe = @import("kernels_moe.zig");
const kpack = @import("kernels_pack.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const tfq5 = @import("tfq5.zig");
const ktfq5 = @import("kernels_tfq5.zig");
const kergo = @import("kernels_ergo.zig");
const ergo = @import("ergo.zig");
const samp_mod = @import("sampler.zig");
const model_util = @import("model_util.zig");
pub const buildSpliceEmbeddingsF32 = model_util.buildSpliceEmbeddingsF32;
pub const transferToComputeBarrier = model_util.transferToComputeBarrier;
pub const zeroBuffer = model_util.zeroBuffer;
pub const zeroBuffers = model_util.zeroBuffers;

pub const ModelConfig = cfg_mod.ModelConfig;
pub const ModelWeights = w_mod.ModelWeights;
pub const LinearWeight = w_mod.LinearWeight;
const NormWeight = w_mod.NormWeight;
pub const StackedExpertWeight = w_mod.StackedExpertWeight;
pub const MoeWeights = w_mod.MoeWeights;
pub const Buffer = gpu.Buffer;
pub const BufferRef = gpu.BufferRef;
pub const Pipeline = gpu.Pipeline;
pub const ceilDiv = kops.ceilDiv;

pub const max_tap_layers: usize = 8;

pub const Options = struct {
    max_context: u32 = 8192,
    max_prefill_chunk: u32 = 256,
    force_simd: bool = false,
    force_zero_copy: bool = false,
    no_pack: bool = false,
    tap_layers: []const u32 = &.{},
};

pub const GenOptions = struct {
    max_tokens: u32 = 256,
    sampling: samp_mod.SamplingParams = .{},
    stop_on_eos: bool = true,
    think: ?*@import("think_budget.zig").Budget = null,
};

pub const GenStats = struct {
    prompt_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    rounds: u32 = 0,
    drafts_accepted: u32 = 0,
    drafts_proposed: u32 = 0,
    cached_tokens: u32 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
    tok_per_sec: f64 = 0.0,
};

pub const TokenCallback = ?*const fn (user_data: ?*anyopaque, token_id: u32) bool;
pub const TapChunkCallback = ?*const fn (user_data: ?*anyopaque, tap_refs: []const BufferRef, rows: u32) anyerror!void;

pub fn gsIndex(gs: u16) ?usize {
    return switch (gs) {
        32 => 0,
        64 => 1,
        128 => 2,
        else => null,
    };
}

pub fn gsFromIndex(idx: usize) u32 {
    return switch (idx) {
        0 => 32,
        1 => 64,
        else => 128,
    };
}

pub fn tfq3BitIndex(bits: u8) ?usize {
    return switch (bits) {
        3 => 0,
        4 => 1,
        5 => 2,
        else => null,
    };
}

/// VULKAN_TF_NATIVE_BF16=1 takes the native BF16 cooperative GEMM where the device offers it; unset, blank or
/// any other value keeps the FP16-emulated BF16 GEMM, whose output bytes the default path keeps.
pub fn useNativeBf16(env_raw: ?[]const u8, has_caps: bool) bool {
    if (!has_caps) return false;
    const raw = env_raw orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "1");
}

pub fn useM16V4(env_raw: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useDense128V4(env_raw: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub const Qk4DispatchTier = enum {
    gemv,
    wmma_m16_v4,
    wmma_m16,
    wmma_m64,
    wmma_128x64_v4,
    gemm_m8,
    gemv_loop,
};

pub const Qk4DispatchCaps = struct {
    has_x_f16: bool = false,
    has_m16: bool = false,
    has_m16_v4: bool = false,
    has_m64: bool = false,
    has_128x64_v4: bool = false,
    has_m8: bool = false,
    use_m16_v4: bool = false,
    use_dense128_v4: bool = false,
};

pub fn selectQk4DispatchTier(rows: u32, caps: Qk4DispatchCaps) Qk4DispatchTier {
    if (rows <= 1) return .gemv;
    if (caps.has_x_f16) {
        if (rows >= 128 and caps.use_dense128_v4 and caps.has_128x64_v4) {
            return .wmma_128x64_v4;
        }
        if (rows < 48) {
            if (caps.use_m16_v4 and caps.has_m16_v4) return .wmma_m16_v4;
            if (caps.has_m16) return .wmma_m16;
        }
        if (rows > 16 and caps.has_m64) return .wmma_m64;
        if (caps.use_m16_v4 and caps.has_m16_v4) return .wmma_m16_v4;
        if (caps.has_m16) return .wmma_m16;
    }
    if (caps.has_m8) return .gemm_m8;
    return .gemv_loop;
}

// Splice F32 vision embeddings into h_buf rows where splice_idx[r] >= 0.

pub const Pipelines = struct {
    ctx: *gpu.Context,
    embed: Pipeline,
    gemv_f16: ?Pipeline = null,
    gemv_bf16: ?Pipeline = null,
    gemv_q4: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemv_q8: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemm_q4: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemm_wmma_q4: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemm_wmma_q8: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    gemv_qk4: ?Pipeline = null,
    gemm_qk4_m8: ?Pipeline = null,
    gemm_wmma_qk4_m16: ?Pipeline = null,
    gemm_wmma_qk4_m16_v4: ?Pipeline = null,
    splitk_reduce: ?Pipeline = null,
    gemm_wmma_qk4: ?Pipeline = null,
    gemm_wmma_128x64_qk4_256_k64_v4: ?Pipeline = null,
    fwht128: ?Pipeline = null,
    gemv_tfq3: [3]?Pipeline = .{ null, null, null },
    tfq5_gemv: ?Pipeline = null,
    ergo_pipes: ?ergo.ErgoPipelines = null,
    gemm_wmma_f16_nt: ?Pipeline = null,
    gemm_wmma_bf16: ?Pipeline = null,
    gemm_wmma_bf16_native: bool = false,
    gemm_simd_f16: ?Pipeline = null,
    rms_norm: [3]?Pipeline = .{ null, null, null },
    add_rms_norm: [3]?Pipeline = .{ null, null, null },
    rope_kv_write: ?Pipeline = null,
    gqa_decode_attn: ?Pipeline = null,
    gqa_prefill_attn: ?Pipeline = null,
    mlp_act: Pipeline,
    residual_add: ?Pipeline = null,
    bias_add: ?Pipeline = null,
    gdn_conv1d_silu: ?Pipeline = null,
    gdn_recurrence: ?Pipeline = null,
    gdn_norm_gate: ?Pipeline = null,
    moe_router_topk: ?Pipeline = null,
    moe_gemv_qk4: ?Pipeline = null,
    moe_gemv_q4: [3][2]?Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    moe_gemv_bf16: ?Pipeline = null,
    moe_act_mul: ?Pipeline = null,
    moe_weighted_combine: ?Pipeline = null,
    mamba2_conv_silu: ?Pipeline = null,
    mamba2_scan_norm: ?Pipeline = null,
    short_conv_step: ?Pipeline = null,
    mla_q_rope: ?Pipeline = null,
    mla_kv_prep: ?Pipeline = null,
    mla_kv_scatter: ?Pipeline = null,
    mla_decode_attn: ?Pipeline = null,
    copy_f32: ?Pipeline = null,
    splice_embs_f32: ?Pipeline = null,
    argmax_f32: Pipeline,
    f32_to_f16: ?Pipeline = null,
    f32_to_bf16: ?Pipeline = null,
    logit_softcap: ?Pipeline = null,

    pub const compile = @import("model_pipelines.zig").compile;

    pub const deinit = @import("model_pipelines.zig").deinit;
};

pub const Model = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    c: ModelConfig,
    w: ModelWeights,
    p: Pipelines,
    max_context: u32,
    max_rows: u32,
    use_wmma: bool,
    use_m16_v4: bool = false,
    use_dense128_v4: bool = false,
    pos: u32 = 0,

    scratch_bufs: std.ArrayList(Buffer) = .empty,
    tokens_buf: Buffer = .{},
    h_buf: Buffer = .{},
    normed_buf: Buffer = .{},
    delta_buf: Buffer = .{},
    act_buf: Buffer = .{},
    q_buf: Buffer = .{},
    k_buf: Buffer = .{},
    v_buf: Buffer = .{},
    mlp_gate_buf: Buffer = .{},
    mlp_up_buf: Buffer = .{},
    gdn_qkv_buf: Buffer = .{},
    gdn_qkv_conv_buf: Buffer = .{},
    gdn_z_buf: Buffer = .{},
    gdn_a_buf: Buffer = .{},
    gdn_b_buf: Buffer = .{},
    gdn_scan_out_buf: Buffer = .{},
    x_f16_buf: ?Buffer = null,
    splitk_buf: ?Buffer = null,
    tfq3_xrot_buf: ?Buffer = null,
    logits_buf: Buffer = .{},
    verify_logits_buf: ?Buffer = null,
    out_tok_buf: Buffer = .{},
    host_logits: []f32 = &.{},

    k_cache_buf: Buffer = .{},
    v_cache_buf: Buffer = .{},
    kv_layer_stride: usize = 0,
    gdn_conv_buf: Buffer = .{},
    gdn_state_buf: Buffer = .{},
    gdn_conv_stride: usize = 0,
    gdn_state_stride: usize = 0,

    // Pillar #1 persistent and scratch buffers for Mamba-2, ShortConv, MLA, and Sparse MoE.
    mamba_in_buf: Buffer = .{},
    mamba_conv_out_buf: Buffer = .{},
    mamba_conv_state_buf: Buffer = .{},
    mamba_ssm_state_buf: Buffer = .{},
    mamba_conv_stride: usize = 0,
    mamba_ssm_stride: usize = 0,
    short_conv_in_buf: Buffer = .{},
    short_conv_state_buf: Buffer = .{},
    short_conv_stride: usize = 0,
    mla_q_raw_buf: Buffer = .{},
    mla_q_norm_buf: Buffer = .{},
    mla_kv_a_buf: Buffer = .{},
    mla_kv_lat_buf: Buffer = .{},
    mla_kpe_buf: Buffer = .{},
    mla_kv_b_buf: Buffer = .{},
    moe_logits_buf: Buffer = .{},
    moe_ids_buf: Buffer = .{},
    moe_weights_buf: Buffer = .{},
    moe_gate_buf: Buffer = .{},
    moe_up_buf: Buffer = .{},
    moe_act_buf: Buffer = .{},
    moe_out_buf: Buffer = .{},
    moe_shared_out_buf: Buffer = .{},
    moe_shared_gate_buf: Buffer = .{},
    ergo_qkv_buf: Buffer = .{},

    // Pillar #3 DFlash2 tap capture and VLM splice state.
    tap_layers: [max_tap_layers]u32 = @splat(0),
    num_tap_layers: usize = 0,
    taps_buf: ?Buffer = null,
    taps_layer_stride: usize = 0,
    splice_idx_buf: ?Buffer = null,
    splice_embs_ref: ?BufferRef = null,
    verify_snap_gdn_conv: ?Buffer = null,
    verify_snap_gdn_state: ?Buffer = null,
    verify_snap_mamba_conv: ?Buffer = null,
    verify_snap_mamba_ssm: ?Buffer = null,
    verify_snap_sc: ?Buffer = null,
    verify_gdn_qkv_buf: ?Buffer = null,
    verify_gdn_a_buf: ?Buffer = null,
    verify_gdn_b_buf: ?Buffer = null,
    verify_gdn_qkv_stride: usize = 0,
    verify_gdn_ab_stride: usize = 0,
    verify_gdn_max_rows: u32 = 0,

    pub const init = @import("model_init.zig").init;

    pub fn deinit(self: *Model) void {
        self.ctx.waitIdle() catch {};
        self.freeScratch();
        self.p.deinit();
        self.w.deinit();
    }

    pub fn allocScratch(self: *Model, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    pub fn allocDevScratch(self: *Model, len: usize) !Buffer {
        const b = try self.ctx.allocDeviceBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    pub fn allocHostScratch(self: *Model, len: usize) !Buffer {
        const b = try self.ctx.allocHostBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    pub fn freeScratch(self: *Model) void {
        if (self.host_logits.len > 0) {
            self.a.free(self.host_logits);
            self.host_logits = &.{};
        }
        for (self.scratch_bufs.items) |b| self.ctx.freeBuffer(b);
        self.scratch_bufs.deinit(self.a);
    }

    pub fn reset(self: *Model) !void {
        try zeroBuffers(self.a, self.ctx, &.{
            self.gdn_conv_buf,
            self.gdn_state_buf,
            self.mamba_conv_state_buf,
            self.mamba_ssm_state_buf,
            self.short_conv_state_buf,
        });
        self.pos = 0;
    }

    pub fn enableTaps(self: *Model, tap_layers: []const u32) !void {
        // A dropped or unmatched tap leaves its taps_buf slice unwritten, and the drafter reads it as garbage.
        if (tap_layers.len > max_tap_layers) return error.TooManyTapLayers;
        for (tap_layers) |l| if (l >= self.c.num_layers) return error.InvalidTapLayer;
        const n = tap_layers.len;
        self.num_tap_layers = n;
        for (0..n) |i| self.tap_layers[i] = tap_layers[i];
        if (n == 0) return;

        if (self.p.copy_f32 == null) {
            const cp_spv = try kpack.buildCastToF32(self.a, 2);
            defer self.a.free(cp_spv);
            self.p.copy_f32 = try self.ctx.createPipeline(cp_spv, "copy_f32", false);
        }
        const stride = align256(@as(usize, self.max_rows) * self.c.hidden_size * 4);
        if (self.taps_buf == null or self.taps_buf.?.len < n * stride) {
            self.taps_layer_stride = stride;
            self.taps_buf = try self.allocDevScratch(n * stride);
        }
    }

    pub fn tapRefs(self: *const Model, out: []BufferRef) usize {
        const tb = self.taps_buf orelse return 0;
        const n = @min(self.num_tap_layers, out.len);
        for (0..n) |i| out[i] = tb.view(i * self.taps_layer_stride);
        return n;
    }

    pub const prefill = @import("model_generate.zig").prefill;

    pub const prefillWithTaps = @import("model_generate.zig").prefillWithTaps;

    // Multimodal VLM prefill: replaces image_token_id rows in h_buf with F32 vision embeddings.
    pub const prefillWithEmbeddings = @import("model_generate.zig").prefillWithEmbeddings;

    pub const step = @import("model_generate.zig").step;

    // Speculative verification forward pass computing argmax for every row without advancing pos.
    pub const forwardVerify = @import("model_verify.zig").forwardVerify;

    // Commit accepted rows after forwardVerify, replaying only lightweight GDN state on partial accept.
    pub const commitVerified = @import("model_verify.zig").commitVerified;

    pub const ensureSnapBuf = @import("model_verify.zig").ensureSnapBuf;

    pub const ensureVerifyRecurrentBufs = @import("model_verify.zig").ensureVerifyRecurrentBufs;

    // Single-CB restore + parallel GDN conv1d/recurrence replay on cached verify projections (zero matmuls).
    pub const replayGdnStateSingleCb = @import("model_verify.zig").replayGdnStateSingleCb;

    pub const restoreRecurrentState = @import("model_verify.zig").restoreRecurrentState;

    pub const downloadLogits = @import("model_generate.zig").downloadLogits;

    pub const sampleLogits = @import("model_generate.zig").sampleLogits;

    pub const generateFromFirstToken = @import("model_generate.zig").generateFromFirstToken;

    pub const generate = @import("model_generate.zig").generate;

    pub const LinearProj = struct {
        lw: LinearWeight,
        y_ref: BufferRef,
    };

    pub const PendingSplitK = struct {
        sk_off: usize,
        y_ref: BufferRef,
        total_elems: u32,
        split_k: u32,
    };

    pub fn pickSplitK(self: *const Model, lw: LinearWeight, rows: u32) u32 {
        if (self.p.splitk_reduce == null) return 1;
        const sk_buf = self.splitk_buf orelse return 1;
        return chooseSplitK(lw.k, lw.n, rows, sk_buf.len);
    }

    pub fn qk4DispatchCaps(self: *const Model) Qk4DispatchCaps {
        return .{
            .has_x_f16 = self.x_f16_buf != null,
            .has_m16 = self.p.gemm_wmma_qk4_m16 != null,
            .has_m16_v4 = self.p.gemm_wmma_qk4_m16_v4 != null,
            .has_m64 = self.p.gemm_wmma_qk4 != null,
            .has_128x64_v4 = self.p.gemm_wmma_128x64_qk4_256_k64_v4 != null,
            .has_m8 = self.p.gemm_qk4_m8 != null,
            .use_m16_v4 = self.use_m16_v4,
            .use_dense128_v4 = self.use_dense128_v4,
        };
    }

    pub fn selectQk4Tier(self: *const Model, rows: u32) Qk4DispatchTier {
        return selectQk4DispatchTier(rows, self.qk4DispatchCaps());
    }

    pub fn selectQk4M16Pipe(self: *const Model) ?Pipeline {
        if (self.use_m16_v4) {
            if (self.p.gemm_wmma_qk4_m16_v4) |pipe| return pipe;
        }
        return self.p.gemm_wmma_qk4_m16;
    }

    pub const dispatchLinearGroup = @import("model_linear.zig").dispatchLinearGroup;

    pub fn dispatchTfq5Gemv(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, lw: LinearWeight, y_ref: BufferRef, rows: u32) void {
        const mat = lw.tfq5_mat.?;
        const store = &self.w.tfq5_store.?;
        const pipe = self.p.tfq5_gemv orelse self.p.ergo_pipes.?.tfq5_gemv.?;
        var flags: u32 = mat.flags;
        if (self.c.arch == .ergo) flags |= ktfq5.TFQ5_GEMV_FLAG_ROUND_BF16;
        const gp = ktfq5.Tfq5GemvParams{
            .R = mat.R,
            .C = mat.C,
            .orig_R = mat.orig_R,
            .orig_C = mat.orig_C,
            .rate_x2 = mat.rate_x2,
            .flags = flags,
            .rows = rows,
            .ldx = mat.orig_C,
            .ldo = mat.orig_R,
        };
        enc.setPipeline(pipe);
        enc.setRef(mat.w_u32, 0);
        enc.setRef(mat.scales_f16, 1);
        enc.setBuffer(store.tables.lut_fp16_buf, 0, 2);
        enc.setAddr(if (mat.hasSu()) mat.su_f16.gpu_addr else 0, 3);
        enc.setAddr(if (mat.hasSv()) mat.sv_f16.gpu_addr else 0, 4);
        enc.setRef(x_ref, 5);
        enc.setRef(y_ref, 6);
        enc.setAddr(if (mat.isPerRowblkRate()) mat.rowblk_rates_u8.gpu_addr else 0, 7);
        enc.setAddr(if (mat.isPerRowblkRate()) mat.rowblk_word_offs_u64.gpu_addr else 0, 8);
        enc.setValue(gp, 9);
        enc.dispatchGroups(ceilDiv(mat.R, 128), rows, 1);
    }

    pub const dispatchLinear = @import("model_linear.zig").dispatchLinear;

    pub const dispatchMoeExpert = @import("model_moe.zig").dispatchMoeExpert;

    pub const dispatchMoeBlock = @import("model_moe.zig").dispatchMoeBlock;

    pub fn dispatchRmsNorm(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, w: NormWeight, out_ref: BufferRef, dim: u32, rows: u32, plus_one: bool) void {
        enc.setPipeline(self.p.rms_norm[@backingInt(w.dtype)].?);
        enc.setRef(x_ref, 0);
        enc.setRef(w.ref, 1);
        enc.setRef(out_ref, 2);
        enc.setU32Pair(dim, rows, 3);
        enc.setF32U32(self.c.rms_eps, if (plus_one) kops.RMS_FLAG_PLUS_ONE else 0, 4);
        enc.dispatchGroups(rows, 1, 1);
    }

    pub fn dispatchAddRmsNorm(self: *const Model, enc: *gpu.Encoder, a_ref: BufferRef, b_ref: BufferRef, w: NormWeight, out_norm: BufferRef, out_sum_addr: u64, dim: u32, rows: u32, plus_one: bool) void {
        enc.setPipeline(self.p.add_rms_norm[@backingInt(w.dtype)].?);
        enc.setRef(a_ref, 0);
        enc.setRef(b_ref, 1);
        enc.setRef(w.ref, 2);
        enc.setRef(out_norm, 3);
        enc.setAddr(out_sum_addr, 4);
        enc.setU32Pair(dim, rows, 5);
        enc.setF32U32(self.c.rms_eps, if (plus_one) kops.RMS_FLAG_PLUS_ONE else 0, 6);
        enc.dispatchGroups(rows, 1, 1);
    }

    pub fn dispatchBiasAdd(self: *const Model, enc: *gpu.Encoder, x_ref: BufferRef, bias: NormWeight, cols: u32, rows: u32) void {
        enc.setPipeline(self.p.bias_add.?);
        enc.setRef(x_ref, 0);
        enc.setRef(bias.ref, 1);
        enc.setU32Pair(cols, rows, 2);
        enc.setU32Pair(@backingInt(bias.dtype), 0, 3);
        enc.dispatchGroups(ceilDiv(cols, kops.vec_wg_size), rows, 1);
    }

    pub fn captureTapIfNeeded(self: *const Model, enc: *gpu.Encoder, li: usize, rows: u32) void {
        const tb = self.taps_buf orelse return;
        const cp = self.p.copy_f32 orelse return;
        for (0..self.num_tap_layers) |ti| {
            if (self.tap_layers[ti] == li) {
                const count = rows * @as(u32, @intCast(self.c.hidden_size));
                enc.setPipeline(cp);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(tb, ti * self.taps_layer_stride, 1);
                enc.setU32Pair(count, 0, 2);
                enc.dispatchGroups(ceilDiv(count, kpack.CAST_WG_SIZE), 1, 1);
            }
        }
    }

    pub const forwardErgoLayers = @import("model_ergo.zig").forwardErgoLayers;

    pub const forwardStackLayers = @import("model_stack.zig").forwardStackLayers;

    pub const forwardInternal = @import("model_forward.zig").forwardInternal;
};

pub fn chooseSplitK(k: u32, n: u32, rows: u32, buf_len: usize) u32 {
    const out_bytes: usize = @as(usize, rows) * @as(usize, n) * 4;
    if (k >= 2048 and n <= 18432 and out_bytes * 4 <= buf_len) return 4;
    if (k >= 2048 and n <= 36864 and out_bytes * 2 <= buf_len) return 2;
    return 1;
}

pub fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

test "taps: more tap layers than the buffer holds or ids past the last layer refuse" {
    var m: Model = undefined;
    m.c.num_layers = 36;
    m.num_tap_layers = 0;
    try std.testing.expectError(error.InvalidTapLayer, m.enableTaps(&.{ 5, 19, 33, 47, 61 }));
    try std.testing.expectError(error.InvalidTapLayer, m.enableTaps(&.{36}));
    m.c.num_layers = 64;
    try std.testing.expectError(error.TooManyTapLayers, m.enableTaps(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }));
    try std.testing.expectEqual(@as(usize, 0), m.num_tap_layers);
    try m.enableTaps(&.{});
    try std.testing.expectEqual(@as(usize, 0), m.num_tap_layers);
}
