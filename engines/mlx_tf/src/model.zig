//! Clean-room Qwen3.5 / Qwen3.8 Hybrid GDN + GQA Metal forward engine.
//!
//! Zero Apple MLX. Zero TensorFold code. Supports:
//!   - Fast chunked prefill (1..128 rows)
//!   - Dedicated coalesced 32-col 128-bit qmv_1 for single-token decode (M == 1)
//!   - M5 hardware tensor-unit qk_{16,32,48} for multi-row speculative chain & tree verification (M = 2..128)
//!   - Fast speculative state commit (commitKeep) for both GDN and KV cache
//!   - Optional 5-layer hidden tap capture for DFlash2 drafting
pub const std = @import("std");
pub const shaders = @import("shaders");
pub const mtl = @import("metal4.zig");
pub const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
pub const samp_mod = @import("sampler.zig");
const tfq5_mod = @import("tfq5.zig");
pub const ergo_mod = @import("ergo.zig");

pub const ModelConfig = cfg_mod.ModelConfig;
pub const ModelWeights = w_mod.ModelWeights;
pub const QkMatrix = w_mod.QkMatrix;
pub const AffineMatrix = w_mod.AffineMatrix;
pub const Bf16Matrix = w_mod.Bf16Matrix;
pub const Tfq3Matrix = w_mod.Tfq3Matrix;
pub const Tfq5Matrix = w_mod.Tfq5Matrix;
const SubLinear = w_mod.SubLinear;
pub const LinearWeight = w_mod.LinearWeight;
pub const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;
pub const Pipeline = mtl.Pipeline;
const Size = mtl.Size;

extern "c" fn clock_gettime_nsec_np(clock: c_int) u64;
pub fn nowMs() f64 {
    return @as(f64, @floatFromInt(clock_gettime_nsec_np(8))) / 1e6;
}

pub const tap_layers = [5]usize{ 5, 19, 33, 47, 61 };

pub const QkParams = @import("model_params.zig").QkParams;

pub const EmbedParams = @import("model_params.zig").EmbedParams;

pub const NormParams = @import("model_params.zig").NormParams;

pub const ScaleParams = @import("model_params.zig").ScaleParams;

pub const PostNormResParams = @import("model_params.zig").PostNormResParams;

pub const SoftcapParams = @import("model_params.zig").SoftcapParams;

pub const GdnNormParams = @import("model_params.zig").GdnNormParams;

pub const GdnConvParams = @import("model_params.zig").GdnConvParams;

pub const GdnFusedStepParams = @import("model_params.zig").GdnFusedStepParams;

pub const GdnHistCommitParams = @import("model_params.zig").GdnHistCommitParams;

pub const GdnScanParams = @import("model_params.zig").GdnScanParams;
pub const GdnChunkNaxParams = @import("model_params.zig").GdnChunkNaxParams;

pub const AttnPrepParams = @import("model_params.zig").AttnPrepParams;

pub const Std128PrepParams = @import("model_params.zig").Std128PrepParams;

pub const Std128Decode1Params = @import("model_params.zig").Std128Decode1Params;

pub const GenPrepParams = @import("model_params.zig").GenPrepParams;

pub const GenFlashParams = @import("model_params.zig").GenFlashParams;

pub const MlaNormParams = @import("model_params.zig").MlaNormParams;

pub const MlaQPrepParams = @import("model_params.zig").MlaQPrepParams;

pub const MlaKvAParams = @import("model_params.zig").MlaKvAParams;

pub const MlaScatterParams = @import("model_params.zig").MlaScatterParams;

pub const MlaFlashParams = @import("model_params.zig").MlaFlashParams;

pub const LfmConvParams = @import("model_params.zig").LfmConvParams;

pub const AddBiasParams = @import("model_params.zig").AddBiasParams;

pub const SpliceParams = @import("model_params.zig").SpliceParams;

pub const Qwen35Decode1Params = @import("model_params.zig").Qwen35Decode1Params;

pub const MambaConvParams = @import("model_params.zig").MambaConvParams;

pub const MambaSsmParams = @import("model_params.zig").MambaSsmParams;

pub const MambaNormParams = @import("model_params.zig").MambaNormParams;
pub const MambaDec1FusedParams = @import("model_params.zig").MambaDec1FusedParams;

pub const GateParams = @import("model_params.zig").GateParams;

pub const TopkParams = @import("model_params.zig").TopkParams;

pub const MoeSwigluParams = @import("model_params.zig").MoeSwigluParams;

pub const MoeSwigluCombineParams = @import("model_params.zig").MoeSwigluCombineParams;

pub const Relu2Params = @import("model_params.zig").Relu2Params;

pub const SharedRelu2Params = @import("model_params.zig").SharedRelu2Params;

pub const MoeExpertParams = @import("model_params.zig").MoeExpertParams;

pub const MoeCombineParams = @import("model_params.zig").MoeCombineParams;

pub const MoeBucketParams = @import("model_params.zig").MoeBucketParams;

pub const MoeBatchedParams = @import("model_params.zig").MoeBatchedParams;

pub const MoeGatherSumsParams = @import("model_params.zig").MoeGatherSumsParams;

pub const MoeQkParams = @import("model_params.zig").MoeQkParams;

pub const AttnFlashParams = @import("model_params.zig").AttnFlashParams;

pub const KvCompactParams = @import("model_params.zig").KvCompactParams;

pub const MlpActParams = @import("model_params.zig").MlpActParams;

pub const ArgmaxParams = @import("model_params.zig").ArgmaxParams;

pub const CopyParams = @import("model_params.zig").CopyParams;

pub const AffineParams = @import("model_params.zig").AffineParams;

pub const Tfq3Dims = @import("model_params.zig").Tfq3Dims;

pub const Tfq3Pipes = @import("model_pipes.zig").Tfq3Pipes;

pub const Tfq5Params = @import("model_params.zig").Tfq5Params;

pub const Tfq5MoeParams = @import("model_params.zig").Tfq5MoeParams;

pub const Tfq5Pipes = @import("model_pipes.zig").Tfq5Pipes;

pub const ErgoEmbedParams = @import("model_params.zig").ErgoEmbedParams;

pub const ErgoResidualNormParams = @import("model_params.zig").ErgoResidualNormParams;

pub const ErgoQkRopeParams = @import("model_params.zig").ErgoQkRopeParams;

pub const ErgoAttnParams = @import("model_params.zig").ErgoAttnParams;

pub const ErgoRouterParams = @import("model_params.zig").ErgoRouterParams;

pub const ErgoExpertCombineParams = @import("model_params.zig").ErgoExpertCombineParams;

pub const ErgoPipes = @import("model_pipes.zig").ErgoPipes;

pub const Pipelines = @import("model_pipelines.zig").Pipelines;

pub const Options = struct {
    max_rows: u32 = 128,
    max_context: u32 = 8192,
    gu_parts: u32 = 0, // 0 = auto (4 on >=27B, 1 on smaller models)
    capture_taps: bool = false,
};

pub const PassTiming = struct {
    wall_ms: f64 = 0,
    encode_ms: f64 = 0,
};

pub const GdnVerifyLayout = struct {
    q_off: usize,
    k_off: usize,
    v_off: usize,
    decay_off: usize,
    mix_off: usize,
    qkv_off: usize,
    corr_off: usize,
    layer_stride: usize,
};

pub const Fwd = @import("model_forward.zig").Fwd;

pub const Model = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    c: ModelConfig,
    w: ModelWeights,
    p: Pipelines,
    fence: mtl.Fence,
    max_rows: u32,
    verify_rows: u32,
    max_context: u32,
    sums_stride: u32,
    gu_parts: u32,
    commit_every: usize,
    capture_taps: bool,

    // Scratch buffers
    scratch_bufs: std.ArrayList(Buffer) = .empty,
    tokens_buf: Buffer,
    h_buf: Buffer,
    normed_buf: Buffer,
    sums_buf: Buffer,
    proj_big_buf: Buffer,
    delta_buf: Buffer,
    act_buf: Buffer,
    gdn_scan_out_buf: Buffer,
    gdn_chunk_scr_buf: ?Buffer = null,
    conv_windows_buf: Buffer,
    scan_steps_buf: Buffer,
    keep_rows_buf: Buffer,
    attn_q_buf: Buffer,
    inv_freq_buf: Buffer,
    inv_freq_local_buf: Buffer,
    positions_buf: Buffer,
    kv_slots_buf: Buffer,
    seq_lens_buf: Buffer,
    tree_masks_buf: Buffer,
    partial_acc_buf: Buffer,
    partial_ml_buf: Buffer,
    kv_tmp_k_buf: Buffer,
    kv_tmp_v_buf: Buffer,
    logits_buf: Buffer,
    argmax_val_buf: Buffer,
    argmax_idx_buf: Buffer,
    out_tok_buf: Buffer,
    out_val_buf: Buffer,

    // Per-linear-layer verify cache (holds q, k, v, decay, mix, raw qkv for fast commitKeep)
    gdn_verify_buf: Buffer,
    gdn_vl: GdnVerifyLayout,
    // Single-layer prefill GDN scratch sized for full max_rows (512/1024) without bloating verify cache
    gdn_prefill_buf: Buffer,
    gdn_pf_vl: GdnVerifyLayout,

    // Optional 5-layer hidden taps for DFlash2 drafter ([5][max_rows][hidden] bf16)
    taps_buf: ?Buffer = null,
    taps_layer_stride: usize = 0,
    // Optional TFQ3 FWHT rotation & split-K reduction scratch (allocated only when tfq3_store != null)
    tfq3_xrot_buf: ?Buffer = null,
    tfq3_yr_buf: ?Buffer = null,
    tfq3_yr_elems: usize = 0,

    // Persistent stream state
    gdn_state_buf: Buffer,
    gdn_hist_buf: Buffer,
    gdn_hist_alt_buf: Buffer,
    k_cache_buf: Buffer,
    v_cache_buf: Buffer,
    gdn_state_stride: usize,
    gdn_hist_stride: usize,
    kv_layer_stride: usize,
    // Nemotron-H Mamba-2 & Sparse MoE persistent + scratch buffers
    mamba_state_buf: Buffer,
    mamba_hist_buf: Buffer,
    mamba_hist_alt_buf: Buffer,
    mamba_conv_out_buf: Buffer,
    mamba_ssm_out_buf: Buffer,
    moe_logits_buf: Buffer,
    moe_inds_buf: Buffer,
    moe_weights_buf: Buffer,
    moe_act_buf: Buffer,
    moe_out_buf: Buffer,
    moe_offsets_buf: Buffer,
    moe_counts_buf: Buffer,
    moe_buckets_buf: Buffer,
    moe_x_buf: Buffer,
    moe_sums_buf: Buffer,
    moe_shared_gate_buf: Buffer,
    moe_shared_out_buf: Buffer,
    // MLA scratch buffers (allocated when c.use_mla)
    mla_q_raw_buf: Buffer,
    mla_q_norm_buf: Buffer,
    mla_kv_a_buf: Buffer,
    mla_kv_lat_buf: Buffer,
    mla_kpe_buf: Buffer,
    // LiquidAI LFM2 / LFM2.5 ShortConv history state ([numShortConvLayers][l_cache - 1][hidden] bf16)
    lfm_hist_buf: Buffer,
    lfm_hist_stride: usize,
    // Amazon-FMR/Ergo FP32 residual stream, parallel FP32 expert scratch, and fixed 512+max_rows ring KV cache
    ergo_res_buf: Buffer,
    ergo_expert_f32_buf: Buffer,
    ergo_moe_tiles_buf: Buffer,
    ergo_local_k_buf: Buffer,
    ergo_local_v_buf: Buffer,
    ergo_local_ring_size: u32 = 0,
    ergo_local_kv_stride: usize = 0,
    ergo_tap_layers: [5]u32 = .{ 1, 16, 31, 46, 61 },
    ergo_tap_count: usize = 5,
    ergo_inv_freq: [256]f32 = @splat(0),
    // Multimodal VLM embedding splice state (active only during prefillWithEmbeddings)
    splice_idx_buf: Buffer,
    splice_embs_ref: ?BufferRef = null,
    retained_splice_buf: ?Buffer = null,
    mamba_state_stride: usize,
    mamba_hist_stride: usize,
    pos: u32 = 0,
    reset_owed: bool = false,
    tape_capture: bool = false,
    auto_api: bool = true,
    last_timing: PassTiming = .{},

    pub const max_splits: u32 = 32;
    pub var use_qmv_1: bool = true;
    pub var use_fused_1: bool = true;
    pub var use_split_k: bool = true;
    pub var use_nosplit: bool = false;
    pub var use_batched_moe: bool = false;

    pub const init = @import("model_init.zig").Methods.init;

    pub fn deinit(self: *Model) void {
        _ = @import("owner_lifecycle.zig").deinitModel(self, 30_000);
    }

    pub fn allocScratch(self: *Model, len: usize) !Buffer {
        return allocTrackedScratch(self.a, self.ctx, &self.scratch_bufs, len);
    }

    pub fn allocScratchPrivate(self: *Model, len: usize) !Buffer {
        const force_shared = (std.c.getenv("MLX_TF_SHARED_SCRATCH") != null);
        return allocTrackedScratchPrivate(self.a, self.ctx, &self.scratch_bufs, len, force_shared);
    }

    pub fn freeScratch(self: *Model) void {
        for (self.scratch_bufs.items) |b| b.deinit();
        self.scratch_bufs.deinit(self.a);
    }

    pub fn prefillChunkSize(self: *const Model) u32 {
        return self.max_rows;
    }

    pub const reset = @import("model_io.zig").Methods.reset;
    pub const resetChecked = @import("model_io.zig").Methods.resetChecked;

    /// Prefill prompt tokens in chunks up to `chunk_size` (<= max_rows).
    /// Returns the greedy next token ID predicted from the final prompt position (and populates `logits_buf`).
    pub const prefill = @import("model_io.zig").Methods.prefill;

    /// Multimodal VLM prefill: replaces each occurrence of `image_token_id` in `prompt` with the next
    /// BF16 vision embedding row from `vis_embs [total_vis_tokens * hidden_size]` after text embed scaling.
    pub const prefillWithEmbeddings = @import("model_io.zig").Methods.prefillWithEmbeddings;

    /// Decode one token (committed immediately) using fused LM-head argmax (zero logits_buf write).
    pub const step = @import("model_io.zig").Methods.step;

    /// Decode one token (committed immediately) and materialize full bf16 logits in `logits_buf` (for sampling).
    pub const stepWithLogits = @import("model_io.zig").Methods.stepWithLogits;

    /// Speculatively verify a linear chain `tokens[0..rows]` without committing GDN state or `pos`.
    /// Returns the slice of target greedy picks `picks[0..rows]` (in shared memory, valid until next call).
    pub const verifyChain = @import("model_verify.zig").Methods.verifyChain;

    /// Speculatively verify a draft tree (`parents[0] == -1`, `parents[r] < r`) without committing GDN state or `pos`.
    /// Returns greedy picks `picks[0..rows]`. Call `commitKeep` afterwards with the accepted row indices!
    pub const verifyTree = @import("model_verify.zig").Methods.verifyTree;

    /// Commit the accepted path `accepted_rows[0..keep_len]` after `verifyChain` or `verifyTree`.
    /// Updates all linear layers' GDN state + conv history, compacts KV cache if non-contiguous, and advances `pos`.
    pub const commitKeep = @import("model_verify.zig").Methods.commitKeep;

    pub const readLogit = @import("model_samples.zig").Methods.readLogit;

    /// Sample one token from row `row` of `logits_buf` using `params` (greedy fast-path when temp == 0).
    pub const sampleRow = @import("model_samples.zig").Methods.sampleRow;

    pub const sampleRowWithPenalties = @import("model_samples.zig").Methods.sampleRowWithPenalties;

    /// Public projection helper reused by multi-stream batching.
    pub const dispatchQkPub = @import("model_samples.zig").Methods.dispatchQkPub;

    /// Universal token embedding dispatch (fast 4-bit g64 path or general 2-8b/BF16/F16/F32 path).
    pub const dispatchEmbed = @import("model_samples.zig").Methods.dispatchEmbed;

    /// Return a host-readable bf16 slice for captured tap `tap_idx` (0..4) at row `row`.
    pub const tapRowBf16 = @import("model_samples.zig").Methods.tapRowBf16;

    pub const dispatchQk = @import("model_linear.zig").Methods.dispatchQk;

    pub const dispatchAffine = @import("model_linear.zig").Methods.dispatchAffine;

    pub const dispatchBf16 = @import("model_linear.zig").Methods.dispatchBf16;

    pub const dispatchTfq3FwhtX = @import("model_linear.zig").Methods.dispatchTfq3FwhtX;

    pub const dispatchTfq3Rotated = @import("model_linear.zig").Methods.dispatchTfq3Rotated;

    pub const dispatchTfq3 = @import("model_linear.zig").Methods.dispatchTfq3;

    pub const dispatchTfq5 = @import("model_linear.zig").Methods.dispatchTfq5;

    pub const dispatchQkOpt = @import("model_qk.zig").Methods.dispatchQkOpt;

    pub fn dispatchQk4Opt(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: QkMatrix, sums: BufferRef, y: BufferRef, rows: u32, parts: u32, add_residual: bool) void {
        return @import("model_qk_flags.zig").Methods.dispatchQk4Opt(self, enc, x, w, sums, y, rows, parts, add_residual, use_qmv_1);
    }

    pub const dispatchRmsNorm1 = @import("model_qk.zig").Methods.dispatchRmsNorm1;

    pub const forwardCommitChain = @import("model_io.zig").Methods.forwardCommitChain;

    pub const layerGdn = @import("model_layer_gdn.zig").layerGdn;
    pub const layerShortConv = @import("model_layer_gdn.zig").layerShortConv;
    pub const layerMla = @import("model_layer_attn.zig").layerMla;
    pub const layerAttention = @import("model_layer_attn.zig").layerAttention;
    pub const postAttention = @import("model_layer_mlp.zig").postAttention;
    pub const mlpMoe = @import("model_layer_mlp.zig").mlpMoe;
    pub const mlpDense = @import("model_layer_mlp.zig").mlpDense;
    pub const postMlp = @import("model_layer_mlp.zig").postMlp;

    pub const executeForward = @import("model_forward.zig").executeForward;

    pub const executeErgo = @import("model_ergo_forward.zig").Methods.executeErgo;

    pub fn executeNemotronH(
        self: *Model,
        rows: u32,
        want_logits: bool,
        commit_immediately: bool,
        all_row_logits: bool,
        need_full_logits: bool,
        is_tree: bool,
        t_start: f64,
    ) !void {
        return @import("model_nemotron.zig").Methods.executeNemotronH(self, rows, want_logits, commit_immediately, all_row_logits, need_full_logits, is_tree, t_start, use_qmv_1, use_fused_1);
    }
};

/// Compile a topological parent array (`parents[0] = -1`, `parents[r] < r`) into a depth-first
/// GDN scan schedule (`steps[i] = row | (restore_slot << 16) | (save_slot << 24)`).
/// Returns the maximum number of concurrent threadgroup state slots needed (1..8).
pub const compileTreeSteps = @import("tree_steps.zig").compileTreeSteps;
pub const checkTreeParents = @import("tree_steps.zig").checkParents;

pub fn gdnChunkNaxLayout(nk: u32, nv: u32, rows: u32) struct { params: GdnChunkNaxParams, bytes: usize } {
    const nc: u64 = (rows + 63) / 64;
    const h: u64 = nv;
    const r_pad: u64 = nc * 64;
    var off: u64 = 0;
    const off_qd = off;
    off = align256(off + h * r_pad * 128 * 2);
    const off_w = off;
    off = align256(off + h * r_pad * 128 * 2);
    const off_u = off;
    off = align256(off + h * r_pad * 128 * 2);
    const off_kdt = off;
    off = align256(off + h * nc * 128 * 64 * 2);
    const off_m = off;
    off = align256(off + h * nc * 64 * 64 * 2);
    const off_gend = off;
    off = align256(off + h * nc * 4);
    return .{
        .params = .{
            .nk = nk,
            .nv = nv,
            .rows = rows,
            .nc = @intCast(nc),
            .off_qd = off_qd,
            .off_w = off_w,
            .off_u = off_u,
            .off_kdt = off_kdt,
            .off_m = off_m,
            .off_gend = off_gend,
        },
        .bytes = @intCast(off),
    };
}

pub fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

fn allocTrackedScratch(a: std.mem.Allocator, ctx: anytype, bufs: *std.ArrayList(Buffer), len: usize) !Buffer {
    const b = try ctx.allocBuffer(len);
    errdefer ctx.freeBuffer(b);
    try bufs.append(a, b);
    return b;
}

fn allocTrackedScratchPrivate(
    a: std.mem.Allocator,
    ctx: anytype,
    bufs: *std.ArrayList(Buffer),
    len: usize,
    force_shared: bool,
) !Buffer {
    const b = if (!force_shared)
        (ctx.allocBufferPrivate(len) catch try ctx.allocBuffer(len))
    else
        try ctx.allocBuffer(len);
    errdefer ctx.freeBuffer(b);
    try bufs.append(a, b);
    return b;
}

test "scratch registration owns or releases each buffer" {
    const t = std.testing;
    const Fake = struct {
        bytes: [16]u8 = @splat(0x5a),
        live: usize = 0,
        freed: usize = 0,
        pub fn allocBuffer(ctx: *@This(), len: usize) !Buffer {
            ctx.live += 1;
            return .{ .id = @ptrCast(&ctx.bytes), .gpu_addr = 1, .ptr = &ctx.bytes, .len = len };
        }
        pub fn freeBuffer(ctx: *@This(), _: Buffer) void {
            std.debug.assert(ctx.live > 0);
            ctx.live -= 1;
            ctx.freed += 1;
        }
    };
    var ctx: Fake = .{};
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var refused: std.ArrayList(Buffer) = .empty;
    defer refused.deinit(failing.allocator());
    try t.expectError(error.OutOfMemory, allocTrackedScratch(failing.allocator(), &ctx, &refused, 16));
    try t.expect(failing.has_induced_failure);
    try t.expectEqual(@as(usize, 0), refused.items.len);
    try t.expectEqual(@as(usize, 0), ctx.live);
    try t.expectEqual(@as(usize, 1), ctx.freed);
    var kept: std.ArrayList(Buffer) = .empty;
    defer kept.deinit(t.allocator);
    const b = try allocTrackedScratch(t.allocator, &ctx, &kept, 16);
    try t.expectEqual(@as(usize, 1), kept.items.len);
    try t.expectEqual(@as(usize, 1), ctx.live);
    try t.expectEqual(@as(u8, 0x5a), b.ptr[0]);
    ctx.freeBuffer(b);
    try t.expectEqual(@as(usize, 0), ctx.live);
}

test "private scratch registration releases GPU buffer on append failure or fallback" {
    const t = std.testing;
    const Fake = struct {
        bytes: [16]u8 = @splat(0x3c),
        fail_private: bool = false,
        live: usize = 0,
        freed: usize = 0,
        pub fn allocBufferPrivate(ctx: *@This(), len: usize) !Buffer {
            if (ctx.fail_private) return error.BufferAllocFailed;
            ctx.live += 1;
            return .{ .id = @ptrCast(&ctx.bytes), .gpu_addr = 2, .ptr = @ptrFromInt(16), .len = len, .is_private = true };
        }
        pub fn allocBuffer(ctx: *@This(), len: usize) !Buffer {
            ctx.live += 1;
            return .{ .id = @ptrCast(&ctx.bytes), .gpu_addr = 1, .ptr = &ctx.bytes, .len = len };
        }
        pub fn freeBuffer(ctx: *@This(), _: Buffer) void {
            std.debug.assert(ctx.live > 0);
            ctx.live -= 1;
            ctx.freed += 1;
        }
    };
    var ctx: Fake = .{};
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var refused: std.ArrayList(Buffer) = .empty;
    defer refused.deinit(failing.allocator());
    try t.expectError(error.OutOfMemory, allocTrackedScratchPrivate(failing.allocator(), &ctx, &refused, 16, false));
    try t.expectEqual(@as(usize, 0), ctx.live);
    try t.expectEqual(@as(usize, 1), ctx.freed);

    ctx.fail_private = true;
    var failing_fb = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, allocTrackedScratchPrivate(failing_fb.allocator(), &ctx, &refused, 16, false));
    try t.expectEqual(@as(usize, 0), ctx.live);
    try t.expectEqual(@as(usize, 2), ctx.freed);

    ctx.fail_private = false;
    var kept: std.ArrayList(Buffer) = .empty;
    defer kept.deinit(t.allocator);
    const bp = try allocTrackedScratchPrivate(t.allocator, &ctx, &kept, 16, false);
    try t.expect(bp.is_private);
    try t.expectEqual(@as(usize, 1), ctx.live);
    ctx.freeBuffer(bp);
    try t.expectEqual(@as(usize, 0), ctx.live);
}
