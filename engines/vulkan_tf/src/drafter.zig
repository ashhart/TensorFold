// Clean-room DFlash2 block-diffusion speculative drafter on Vulkan SPIR-V.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const st = @import("safetensors.zig");
const w_mod = @import("weights.zig");
const model_mod = @import("model.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const pcache = @import("pack_cache.zig");
const samp_mod = @import("sampler.zig");
const spec_mod = @import("speculate.zig");
const drafter_kernels = @import("drafter_kernels.zig");
const drafter_attn_kernels = @import("drafter_attn_kernels.zig");
const drafter_quant = @import("drafter_quant.zig");
const drafter_config = @import("drafter_config.zig");
const drafter_spv = @import("drafter_spv.zig");
const drafter_cache = @import("drafter_cache.zig");
pub const CacheWriteState = drafter_cache.CacheWriteState;
pub const computeDflashFingerprint = drafter_cache.computeDflashFingerprint;
pub const dflashCachePath = drafter_cache.dflashCachePath;
pub const loadParamU32 = drafter_spv.loadParamU32;
pub const loadParamF32 = drafter_spv.loadParamF32;
pub const emitWave32Sum = drafter_spv.emitWave32Sum;
pub const WgSumOptions = drafter_spv.WgSumOptions;
pub const emitWgSum = drafter_spv.emitWgSum;
pub const emitWgSumWithOptions = drafter_spv.emitWgSumWithOptions;
pub const emitWgMax = drafter_spv.emitWgMax;
pub const buildDflashBf16ToF32 = drafter_spv.buildDflashBf16ToF32;
pub const DFlashConfig = drafter_config.DFlashConfig;
pub const quantizeTensorToQ4G64 = drafter_quant.quantizeTensorToQ4G64;
pub const quantizeTensorToQk4 = drafter_quant.quantizeTensorToQk4;
pub const quantRowsRange = drafter_quant.quantRowsRange;
pub const quantQk4RowsRange = drafter_quant.quantQk4RowsRange;
pub const buildDflashAttn = drafter_attn_kernels.buildDflashAttn;
pub const buildDflashSelectorProj = drafter_attn_kernels.buildDflashSelectorProj;
pub const buildDflashTopk16Span = drafter_attn_kernels.buildDflashTopk16Span;
pub const buildDflashTopk16Merge = drafter_attn_kernels.buildDflashTopk16Merge;
pub const buildDflashBf16RowToF16Safe = drafter_kernels.buildDflashBf16RowToF16Safe;
pub const buildDflashGatherTaps = drafter_kernels.buildDflashGatherTaps;
pub const buildDflashDynConv = drafter_kernels.buildDflashDynConv;
pub const buildDflashDynConvAddRms = drafter_kernels.buildDflashDynConvAddRms;
pub const buildDflashQkRopeStore = drafter_kernels.buildDflashQkRopeStore;

pub const Builder = spv.Builder;
pub const Buffer = gpu.Buffer;
pub const BufferRef = gpu.BufferRef;
pub const Pipeline = gpu.Pipeline;
pub const LinearWeight = w_mod.LinearWeight;
pub const Model = model_mod.Model;
pub const ceilDiv = kops.ceilDiv;

pub const max_target_layers: usize = 16;
pub const max_block_size: usize = 32;
pub const topk_k: u32 = 16;
pub const max_ctx_batch: u32 = 64;

pub const qwen38_vocab: usize = 248320;
pub const qwen38_span0_end: u32 = 98304;
pub const qwen38_span1_start: u32 = 248032;
pub const qwen38_span1_len: u32 = 288;

pub const TopkEntry = extern struct {
    token: u32 = 0,
    score: f32 = -std.math.inf(f32),
};

pub const DraftBlock = struct {
    tokens: [max_block_size]u32 = @splat(0),
    len: usize = 0,
    topk_tokens: [max_block_size * topk_k]u32 = @splat(0),
    topk_scores: [max_block_size * topk_k]f32 = @splat(-std.math.inf(f32)),

    pub fn slice(self: *const DraftBlock) []const u32 {
        return self.tokens[0..self.len];
    }
};

pub const DraftTree = struct {
    pub const max_nodes = 64;
    count: usize = 0,
    tokens: [max_nodes]u32 = @splat(0),
    parents: [max_nodes]i32 = @splat(-1),
    scores: [max_nodes]f64 = @splat(0.0),
};

pub const DynConvParams = extern struct {
    rows: u32,
    width: u32,
    conv_group: u32,
    block: u32,
    branch: u32,
    eps: f32,
};

pub const DflashPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    is_ctx: u32,
    base_pos: u32,
    window: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    eps: f32,
};

pub const DflashAttnParams = extern struct {
    block_rows: u32,
    trained_block: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    ctx_begin: u32,
    ctx_end: u32,
    window: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const TopkParams = extern struct {
    rows: u32,
    span0_len: u32,
    span1_len: u32,
    span1_base: u32,
    spans: u32,
    _pad: u32 = 0,
};

pub const GatherTapParams = extern struct {
    count: u32,
    hidden: u32,
    num_taps: u32,
    tap_idx: u32,
    ring_start: u32,
    window: u32,
};

// Convert flat BF16 tap slice to F32 for low-row GEMV path. Grid: (ceil(n_elems/256), 1, 1).

// Row-wise overflow-safe BF16 -> FP16 cast for raw target tap rows feeding fc + hidden_norm. Grid: (rows, 1, 1).

// Gather selected rows from one target F32 hidden tap into the BF16 circular tap ring.

// Branch 0: 2-tap grouped dynamic causal conv (x_f32, dyn_f32, base_k_bf16 -> out_f32).

// Branch 1: fused 2-tap dynamic causal conv + residual add (h += conv(x)) + RMSNorm -> normed.

// DFlash2 Q/K RMSNorm + full head_dim split-half RoPE + BF16 KV ring/block store.

// DFlash2 sliding-window + block GQA FlashAttention (F32 Q, BF16 KV ring & block -> F32 out).

// Selector BF16 projection: [rows, k] f32 x [n, k] bf16^T -> [rows, n] f32. Grid: (ceil(n/8), rows, 1).

// Stage 1 GPU Top-16 extraction over 1 or 2 FP32 logit spans. Grid: (spans, rows, 1).

// Stage 2 GPU Top-16 merge over 16 * 16 = 256 partial entries per row. Grid: (rows, 1, 1).

pub const DflashLayer = struct {
    input_norm: BufferRef = .{},
    post_norm: BufferRef = .{},
    q_norm: ?BufferRef = null,
    k_norm: ?BufferRef = null,
    attn_conv_base: ?BufferRef = null,
    mlp_conv_base: ?BufferRef = null,
    attn_conv_proj: ?LinearWeight = null,
    mlp_conv_proj: ?LinearWeight = null,
    q_proj: LinearWeight = undefined,
    k_proj: LinearWeight = undefined,
    v_proj: LinearWeight = undefined,
    o_proj: LinearWeight = undefined,
    gate_proj: LinearWeight = undefined,
    up_proj: LinearWeight = undefined,
    down_proj: LinearWeight = undefined,
    k_ctx: Buffer = .{},
    v_ctx: Buffer = .{},
};

pub const DispatchResult = struct {
    f16_ready: bool = false,
    used_splitk: bool = false,
};

pub fn useM16V4(env_raw: ?[]const u8, has_pipe: bool) bool {
    return model_mod.useM16V4(env_raw, has_pipe);
}

pub const DrafterQk4Tier = enum {
    gemv,
    wmma_m16_v4,
    wmma_m16,
    wmma_m64,
    gemm_m8,
};

pub const DrafterQk4Caps = struct {
    has_m16: bool = false,
    has_m16_v4: bool = false,
    has_m64: bool = false,
    use_m16_v4: bool = false,
};

pub fn selectDrafterQk4Tier(rows: u32, caps: DrafterQk4Caps) DrafterQk4Tier {
    if (rows <= 1) return .gemv;
    if (rows <= 16) {
        if (caps.use_m16_v4 and caps.has_m16_v4) return .wmma_m16_v4;
        if (caps.has_m16) return .wmma_m16;
    } else if (caps.has_m64) {
        return .wmma_m64;
    }
    return .gemm_m8;
}

pub const DFlashDrafter = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    target: *Model,
    c: DFlashConfig,
    has_dyn_conv: bool = false,
    has_selector: bool = false,
    use_trimmed_head: bool = false,
    use_wmma: bool = false,
    use_m16_v4: bool = false,

    p_embed: Pipeline,
    p_rms_norm: Pipeline,
    p_add_rms_norm: Pipeline,
    p_swiglu: Pipeline,
    p_f32_to_f16: Pipeline,
    p_bf16_to_f32: Pipeline,
    p_bf16_to_f16_safe: Pipeline,
    p_gemv_qk4: Pipeline,
    p_gemm_qk4_m8: Pipeline,
    p_gemm_wmma_qk4: ?Pipeline = null,
    p_gemm_wmma_qk4_m16: ?Pipeline = null,
    p_gemm_wmma_qk4_m16_v4: ?Pipeline = null,
    p_splitk_reduce: ?Pipeline = null,
    p_gemm_q4: Pipeline,
    p_gemm_wmma_q4: ?Pipeline = null,
    p_gemv_q4: Pipeline,
    p_head_gemv_q4: ?Pipeline = null,
    p_head_gemm_q4: ?Pipeline = null,
    p_head_wmma_q4: ?Pipeline = null,
    p_gemv_bf16: ?Pipeline = null,
    p_gemm_wmma_bf16: ?Pipeline = null,
    p_gemm_wmma_bf16_native: bool = false,
    p_f32_to_bf16: ?Pipeline = null,
    p_gemv_f16: ?Pipeline = null,
    p_gemm_simd_f16: ?Pipeline = null,
    p_gemm_wmma_f16_nt: ?Pipeline = null,
    p_gemv_q8: ?Pipeline = null,
    p_gemm_wmma_q8: ?Pipeline = null,
    p_gather_taps: Pipeline,
    p_dyn_conv: Pipeline,
    p_dyn_conv_add_rms: Pipeline,
    p_qk_rope_store: Pipeline,
    p_attn: Pipeline,
    p_sel_proj: Pipeline,
    p_topk_span: Pipeline,
    p_topk_merge: Pipeline,

    bufs: std.ArrayList(Buffer) = .empty,
    pack_cache: ?pcache.PackCache = null,
    qk4_packed_tensors: usize = 0,
    qk4_cache_hits: usize = 0,
    fc: LinearWeight = undefined,
    hidden_norm: BufferRef = .{},
    final_norm: BufferRef = .{},
    sel_hidden_proj: ?BufferRef = null,
    layers: []DflashLayer,

    pred_codebook: []u16 = &.{},
    succ_codebook: []u16 = &.{},

    ring_buf: Buffer = .{},
    tap_rows_buf: Buffer = .{},
    tokens_buf: Buffer = .{},
    h_buf: Buffer = .{},
    normed_buf: Buffer = .{},
    conv_out_buf: Buffer = .{},
    dyn_buf: Buffer = .{},
    ctx_tap_f32_buf: Buffer = .{},
    ctx_h_buf: Buffer = .{},
    ctx_normed_buf: Buffer = .{},
    ctx_k_buf: Buffer = .{},
    ctx_v_buf: Buffer = .{},
    x_f16_buf: Buffer = .{},
    splitk_buf: Buffer = .{},
    q_proj_buf: Buffer = .{},
    k_proj_buf: Buffer = .{},
    v_proj_buf: Buffer = .{},
    q_block_buf: Buffer = .{},
    k_block_buf: Buffer = .{},
    v_block_buf: Buffer = .{},
    attn_out_buf: Buffer = .{},
    delta_buf: Buffer = .{},
    mlp_gate_buf: Buffer = .{},
    mlp_up_buf: Buffer = .{},
    act_buf: Buffer = .{},
    inv_freq_buf: Buffer = .{},
    logits0_buf: Buffer = .{},
    logits1_buf: Buffer = .{},
    sel_proj_out_buf: Buffer = .{},
    topk_partials_buf: Buffer = .{},
    topk_out_buf: Buffer = .{},

    ctx_begin: u64 = 0,
    ctx_end: u64 = 0,
    committed_end: u64 = 0,

    cand_tokens: [max_block_size * topk_k]u32 = @splat(0),
    cand_unary: [max_block_size * topk_k]f32 = @splat(-std.math.inf(f32)),
    cand_proj: [max_block_size * 256]f32 = @splat(0.0),
    last_draft_ms: f64 = 0.0,

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, target: *Model, drafter_dir: []const u8) !DFlashDrafter {
        var d = try @import("drafter_init.zig").init(a, ctx, target, drafter_dir);
        errdefer d.deinit();
        try drafter_kernels.checkGeometry(d.c, d.has_dyn_conv);
        return d;
    }

    pub fn deinit(self: *DFlashDrafter) void {
        self.ctx.waitIdle() catch {};
        if (self.pred_codebook.len > 0) self.a.free(self.pred_codebook);
        if (self.succ_codebook.len > 0) self.a.free(self.succ_codebook);
        self.a.free(self.layers);
        for (self.bufs.items) |b| self.ctx.freeBuffer(b);
        self.bufs.deinit(self.a);
        if (self.pack_cache) |*pc| pc.deinit();
        self.ctx.destroyPipeline(self.p_embed);
        self.ctx.destroyPipeline(self.p_rms_norm);
        self.ctx.destroyPipeline(self.p_add_rms_norm);
        self.ctx.destroyPipeline(self.p_swiglu);
        self.ctx.destroyPipeline(self.p_f32_to_f16);
        self.ctx.destroyPipeline(self.p_bf16_to_f32);
        self.ctx.destroyPipeline(self.p_bf16_to_f16_safe);
        self.ctx.destroyPipeline(self.p_gemv_qk4);
        self.ctx.destroyPipeline(self.p_gemm_qk4_m8);
        if (self.p_gemm_wmma_qk4) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_qk4_m16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_qk4_m16_v4) |p| self.ctx.destroyPipeline(p);
        if (self.p_splitk_reduce) |p| self.ctx.destroyPipeline(p);
        self.ctx.destroyPipeline(self.p_gemm_q4);
        if (self.p_gemm_wmma_q4) |p| self.ctx.destroyPipeline(p);
        self.ctx.destroyPipeline(self.p_gemv_q4);
        if (self.p_head_gemv_q4) |p| self.ctx.destroyPipeline(p);
        if (self.p_head_gemm_q4) |p| self.ctx.destroyPipeline(p);
        if (self.p_head_wmma_q4) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemv_bf16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_bf16) |p| self.ctx.destroyPipeline(p);
        if (self.p_f32_to_bf16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemv_f16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_simd_f16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_f16_nt) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemv_q8) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_q8) |p| self.ctx.destroyPipeline(p);
        self.ctx.destroyPipeline(self.p_gather_taps);
        self.ctx.destroyPipeline(self.p_dyn_conv);
        self.ctx.destroyPipeline(self.p_dyn_conv_add_rms);
        self.ctx.destroyPipeline(self.p_qk_rope_store);
        self.ctx.destroyPipeline(self.p_attn);
        self.ctx.destroyPipeline(self.p_sel_proj);
        self.ctx.destroyPipeline(self.p_topk_span);
        self.ctx.destroyPipeline(self.p_topk_merge);
    }

    pub fn reset(self: *DFlashDrafter) void {
        self.ctx_begin = 0;
        self.ctx_end = 0;
        self.committed_end = 0;
    }

    pub fn targetLayerIds(self: *const DFlashDrafter) []const u32 {
        return self.c.targetLayers();
    }

    pub fn blockSize(self: *const DFlashDrafter) u32 {
        return self.c.block_size;
    }

    pub fn allocDevBuf(self: *DFlashDrafter, len: usize) !Buffer {
        const b = try self.ctx.allocDeviceBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        return b;
    }

    pub fn allocHostBuf(self: *DFlashDrafter, len: usize) !Buffer {
        const b = try self.ctx.allocHostBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        return b;
    }

    pub const uploadTensorBf16 = @import("drafter_init.zig").uploadTensorBf16;

    pub const packQ4ToQk4Gpu = @import("drafter_init.zig").packQ4ToQk4Gpu;

    pub const loadQuantLinear = @import("drafter_init.zig").loadQuantLinear;

    // GPU-side gather of accepted target hidden tap rows into DFlash2 sliding tap ring.
    pub const absorbTapBuffers = @import("drafter_generate.zig").absorbTapBuffers;

    pub fn absorbContiguousTaps(self: *DFlashDrafter, tap_refs: []const BufferRef, row_count: u32) !void {
        var rows: [128]u32 = undefined;
        var base: u32 = 0;
        while (base < row_count) {
            const cnt: u32 = @min(row_count - base, 128);
            for (0..cnt) |i| rows[i] = base + @as(u32, @intCast(i));
            try self.absorbTapBuffers(tap_refs, rows[0..cnt]);
            base += cnt;
        }
    }

    pub fn chooseSplitK(self: *const DFlashDrafter, rows: u32, n: u32, k: u32) u32 {
        if (self.p_splitk_reduce == null or self.splitk_buf.len == 0) return 1;
        const row_n_bytes: usize = @as(usize, rows) * @as(usize, n) * 4;
        if (k >= 2048 and n <= 16384 and row_n_bytes * 4 <= self.splitk_buf.len) return 4;
        if (k >= 4096 and n <= 32768 and row_n_bytes * 2 <= self.splitk_buf.len) return 2;
        return 1;
    }

    pub fn qk4DispatchCaps(self: *const DFlashDrafter) DrafterQk4Caps {
        return .{
            .has_m16 = self.p_gemm_wmma_qk4_m16 != null,
            .has_m16_v4 = self.p_gemm_wmma_qk4_m16_v4 != null,
            .has_m64 = self.p_gemm_wmma_qk4 != null,
            .use_m16_v4 = self.use_m16_v4,
        };
    }

    pub fn selectQk4Tier(self: *const DFlashDrafter, rows: u32) DrafterQk4Tier {
        return selectDrafterQk4Tier(rows, self.qk4DispatchCaps());
    }

    pub fn selectQk4M16Pipe(self: *const DFlashDrafter) ?Pipeline {
        if (self.use_m16_v4) {
            if (self.p_gemm_wmma_qk4_m16_v4) |pipe| return pipe;
        }
        return self.p_gemm_wmma_qk4_m16;
    }

    pub const dispatchWmmaQk4M16 = @import("drafter_dispatch.zig").dispatchWmmaQk4M16;

    pub const dispatchQ4 = @import("drafter_dispatch.zig").dispatchQ4;

    pub const dispatchTargetHeadSlice = @import("drafter_dispatch.zig").dispatchTargetHeadSlice;

    pub const flushBacklog = @import("drafter_generate.zig").flushBacklog;

    pub const encodeContextProject = @import("drafter_dispatch.zig").encodeContextProject;

    // Run single-CB DFlash2 block-diffusion draft pass and populate top-16 candidate lattice.
    pub const proposeBlock = @import("drafter_propose.zig").proposeBlock;

    // Run block-diffusion draft pass and grow a best-first speculative draft tree.
    pub const proposeTree = @import("drafter_propose.zig").proposeTree;

    // Convert last top-16 candidate lattice into normalized SparseDist slices for lossless T>0 verification.
    pub const buildDraftSparseDists = @import("drafter_propose.zig").buildDraftSparseDists;

    pub fn verifyDraftBlock(
        self: *const DFlashDrafter,
        verifier: *spec_mod.SpecVerifier,
        block: *const DraftBlock,
        target_argmax: []const u32,
    ) spec_mod.VerifyResult {
        _ = self;
        return verifier.verifyGreedyChain(block.slice(), target_argmax);
    }

    pub const edgeScore = @import("drafter_propose.zig").edgeScore;

    // Bellman DP over top-16 bilinear lattice maximizing expected accepted prefix length.
    pub const selectBestChain = @import("drafter_propose.zig").selectBestChain;

    pub const buildBilinearTree = @import("drafter_propose.zig").buildBilinearTree;
};

pub const Drafter = DFlashDrafter;

pub const TargetVerifyHooks = struct {
    user_data: ?*anyopaque = null,
    verify_chain: *const fn (ud: ?*anyopaque, row_tokens: []const u32, out_argmax: []u32) anyerror!void,
    commit_kept: *const fn (ud: ?*anyopaque, kept_rows: []const u32, out_taps: []BufferRef) anyerror!usize,
};

// High-level speculative decode loop combining DFlash2 drafting, SuffixIndex copy fast-path, and SpecVerifier.
pub const DFlashRunner = struct {
    drafter: *DFlashDrafter,
    verifier: spec_mod.SpecVerifier,
    suffix: spec_mod.SuffixIndex,

    pub fn init(a: std.mem.Allocator, drafter: *DFlashDrafter) !DFlashRunner {
        return .{
            .drafter = drafter,
            .verifier = spec_mod.SpecVerifier.init(drafter.c.block_size - 1, drafter.c.block_size - 1),
            .suffix = try spec_mod.SuffixIndex.init(a),
        };
    }

    pub fn deinit(self: *DFlashRunner) void {
        self.suffix.deinit();
    }

    pub const generateFromPrefilled = @import("drafter_generate.zig").generateFromPrefilled;

    // End-to-end speculative generation: prefill with tap capture + DFlash2 draft/verify loop.
    pub const generateModel = @import("drafter_generate.zig").generateModel;
};

pub const QuantQ4 = struct {
    words: []u32,
    scales: []u16,
    biases: []u16,
};

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(val: f32) u16 {
    const u: u32 = @bitCast(val);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

pub fn readTensorValF32(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .bf16 => bf16ToF32(t.asSlice(u16)[idx]),
        .f16 => @floatCast(@as(f16, @bitCast(t.asSlice(u16)[idx]))),
        .f32 => t.asSlice(f32)[idx],
        else => 0.0,
    };
}

pub const QuantWorkerCtx = struct {
    src: st.Tensor,
    words: []u32,
    scales: []u16,
    biases: []u16,
    k: usize,
    row_start: usize,
    row_end: usize,
};

// Pure-Zig multi-threaded on-the-fly BF16/F16/F32 -> Q4_g64 affine quantizer (zero external libs).

pub const Qk4WorkerCtx = struct {
    src: st.Tensor,
    dst: []u8,
    k: usize,
    row_start: usize,
    row_end: usize,
};

// Pure-Zig multi-threaded BF16/F16/F32 -> 144-byte QK4_256 tile quantizer (zero external libs).

pub fn fmtL(buf: *[160]u8, li: usize, suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return error.NameTooLong;
}

pub fn getL(ckpt: *const st.Checkpoint, buf: *[160]u8, li: usize, suffix: []const u8) !st.Tensor {
    return ckpt.get(try fmtL(buf, li, suffix));
}

pub fn getLOpt(ckpt: *const st.Checkpoint, buf: *[160]u8, li: usize, suffix: []const u8) ?st.Tensor {
    const key = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return null;
    return ckpt.getOptional(key);
}
