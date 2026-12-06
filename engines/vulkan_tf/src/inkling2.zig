// Bare-metal Vulkan Inkling 2 Mini (inkling2_loop) 48-visit inference engine.
const std = @import("std");
const builtin = @import("builtin");
const gpu = @import("gpu.zig");
const paged_kv = @import("paged_kv.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const gguf = @import("gguf.zig");
const pack_cache = @import("pack_cache.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const km4 = @import("kernels_inkling2_m4.zig");
const kdsp = @import("kernels_dspark.zig");
const dspark = @import("dspark.zig");
const dflash2_ink2 = @import("dflash2_ink2.zig");
const sampler = @import("sampler.zig");

const is_windows = builtin.os.tag == .windows;

const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const ceilDiv = kink2.ceilDiv;

pub const NUM_LAYERS: usize = 24;
pub const NUM_VISITS: usize = 48;
pub const HIDDEN_SIZE: u32 = kink2.HIDDEN_SIZE;
pub const FFN_INTERMEDIATE: u32 = kink2.FFN_INTERMEDIATE;
pub const NUM_EXPERTS: u32 = kink2.NUM_EXPERTS;
pub const TOP_K: u32 = kink2.TOP_K;
pub const NUM_HEADS: u32 = kink2.NUM_HEADS;
pub const NUM_KV_HEADS: u32 = kink2.NUM_KV_HEADS;
pub const HEAD_DIM: u32 = kink2.HEAD_DIM;
pub const Q_DIM: u32 = NUM_HEADS * HEAD_DIM;
pub const KV_DIM: u32 = NUM_KV_HEADS * HEAD_DIM;
pub const D_REL: u32 = kink2.D_REL;
pub const REL_DIM: u32 = NUM_HEADS * D_REL;
pub const REL_EXTENT: u32 = kink2.REL_EXTENT;
pub const SWA_WINDOW: u32 = kink2.SWA_WINDOW;
pub const CONV_TAPS: u32 = 4;
pub const DYN_CONV_DIM: u32 = NUM_KV_HEADS * CONV_TAPS;
pub const LOOP_START: usize = 6;
pub const LOOP_END: usize = 18;
pub const LOOP_CORE_LAYERS: usize = LOOP_END - LOOP_START;
pub const LOOP_COUNT: usize = 3;
pub const GATE_RANK: u32 = kink2.GATE_RANK;
pub const QGRS_STRIDE: u32 = kink2.QGRS_STRIDE;
pub const KV_FUSED_ROWS: u32 = KV_DIM * 2;
pub const DEFAULT_VOCAB: u32 = 201024;
pub const DEFAULT_UNPADDED_VOCAB: u32 = 200058;
pub const DEFAULT_EOS_ID: u32 = 200006;
pub const RMS_EPS: f32 = 1e-6;
pub const MAX_PREFILL_CHUNK: u32 = 2048;
pub const TOTAL_TILES_BUF_BYTES: usize = 64;
pub const DEFAULT_DSPARK_THRESH: f32 = 0.55;
pub const DEFAULT_DSPARK_GAMMA: f32 = 1.70;
pub const DEFAULT_DFLASH2_GAMMA: f32 = 1.15;

const PACKED_ENTRY_COUNT: usize = 2 + NUM_LAYERS * 5;
const KV_SPLIT_BYTE_OFF: usize = @as(usize, KV_DIM) * (@as(usize, HIDDEN_SIZE) / kpack.QK4_TILE_ELEMS) * kpack.QK4_TILE_BYTES;
const KV_SPLIT_BYTE_OFF_QK3: usize = @as(usize, KV_DIM) * (@as(usize, HIDDEN_SIZE) / gguf.QK3_128_TILE_ELEMS) * gguf.QK3_128_TILE_BYTES;
const CONV_SITE_OFF_K: usize = 0;
const CONV_SITE_OFF_V: usize = 3 * @as(usize, KV_DIM) * 4;
const CONV_SITE_OFF_ATTN: usize = 6 * @as(usize, KV_DIM) * 4;
const CONV_SITE_OFF_MLP: usize = 6 * @as(usize, KV_DIM) * 4 + 3 * @as(usize, HIDDEN_SIZE) * 4;
const CONV_VISIT_STRIDE: usize = 6 * @as(usize, KV_DIM) * 4 + 6 * @as(usize, HIDDEN_SIZE) * 4;
const SPLITK_BUF_BYTES: usize = 16 * 1024 * 1024;
const ATTN_MAX_SPLITS: u32 = 64;
const ATTN_SPLIT_MAX_ROWS: u32 = 8;

fn prefillChunkRows(value: ?[]const u8) !u32 {
    const raw = value orelse return MAX_PREFILL_CHUNK;
    const rows = try std.fmt.parseInt(u32, std.mem.trim(u8, raw, " \t\r\n"), 10);
    return switch (rows) {
        2048, 4096, 8192 => rows,
        else => error.InvalidPrefillChunkRows,
    };
}

test "inkling2 prefill chunk rows accept supported scratch layouts" {
    try std.testing.expectEqual(@as(u32, 2048), try prefillChunkRows(null));
    try std.testing.expectEqual(@as(u32, 4096), try prefillChunkRows("4096"));
    try std.testing.expectEqual(@as(u32, 8192), try prefillChunkRows("8192"));
    try std.testing.expectError(error.InvalidPrefillChunkRows, prefillChunkRows("16384"));
}

pub const Error = error{
    UnsupportedArchitecture,
    UnsupportedFormat,
    InvalidConfig,
    MissingTensor,
    InvalidTensorShape,
    EmptyPrompt,
    ContextLengthExceeded,
    InvalidToken,
    NoLogitsAvailable,
    DSparkNotAttached,
    CacheWriteFailed,
    CacheRenameFailed,
    OutOfMemory,
};

pub const Stats = struct {
    weight_bytes: usize,
    cache_hit: bool,
    eos_id: u32,
    vocab_size: u32,
    unpadded_vocab: u32,
    max_context: u32,
};

pub const SpeculativeStepResult = struct {
    count: usize,
    drafted: usize,
    accepted: usize,
};

pub const VisitInfo = struct {
    layer: usize,
    pass: u8,
    cache_slot: usize,
    gated: bool,
    is_global: bool,
    boundary: bool,
    blocks_in: u32,
    mlp_sources_blocks: u32,
};

pub fn isGlobalLayer(layer: usize) bool {
    return ((layer + 1) % 6) == 0;
}

pub fn parseDsparkThreshold(raw: ?[]const u8) f32 {
    const s = raw orelse return DEFAULT_DSPARK_THRESH;
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    if (trimmed.len == 0) return DEFAULT_DSPARK_THRESH;
    const v = std.fmt.parseFloat(f32, trimmed) catch return DEFAULT_DSPARK_THRESH;
    if (std.math.isNan(v)) return DEFAULT_DSPARK_THRESH;
    return v;
}

pub fn computePrunedDraftCount(probs: []const f32, thresh: f32) usize {
    if (thresh <= 0.0) return probs.len;
    var reach: f32 = 1.0;
    var verify_k: usize = 0;
    for (probs) |p| {
        reach *= p;
        if (!(reach >= thresh)) break;
        verify_k += 1;
    }
    return verify_k;
}

pub fn parseDsparkGamma(env_raw: ?[]const u8) f32 {
    const s = env_raw orelse return DEFAULT_DSPARK_GAMMA;
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    if (trimmed.len == 0) return DEFAULT_DSPARK_GAMMA;
    const v = std.fmt.parseFloat(f32, trimmed) catch return DEFAULT_DSPARK_GAMMA;
    if (!std.math.isFinite(v) or !(v > 0.0)) return DEFAULT_DSPARK_GAMMA;
    return std.math.clamp(v, @as(f32, 0.5), @as(f32, 4.0));
}

pub fn computeOptimalDraftCountGamma(probs: []const f32, gamma: f32) usize {
    const eff_gamma: f32 = if (!std.math.isFinite(gamma) or !(gamma > 0.0))
        DEFAULT_DSPARK_GAMMA
    else
        std.math.clamp(gamma, @as(f32, 0.5), @as(f32, 4.0));
    var best_k: usize = 0;
    var best_score: f32 = 1.0 / 19.5;
    var reach: f32 = 1.0;
    var expected: f32 = 1.0;
    for (probs, 0..) |p, idx| {
        if (std.math.isNan(p) or !(p > 0.0)) break;
        const p_clamped = @min(p, @as(f32, 1.0));
        const p_cal = std.math.pow(f32, p_clamped, eff_gamma);
        reach *= p_cal;
        expected += reach;
        const k: usize = idx + 1;
        const t_ms: f32 = 21.5 + 4.1 * @as(f32, @floatFromInt(k));
        const score: f32 = expected / t_ms;
        if (score > best_score) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

pub fn computeOptimalDraftCount(probs: []const f32) usize {
    return computeOptimalDraftCountGamma(probs, DEFAULT_DSPARK_GAMMA);
}

pub fn selectDraftVerifyCountWithGamma(probs: []const f32, thresh_env: ?[]const u8, gamma_env: ?[]const u8) usize {
    if (thresh_env) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) {
            return computePrunedDraftCount(probs, parseDsparkThreshold(trimmed));
        }
    }
    return computeOptimalDraftCountGamma(probs, parseDsparkGamma(gamma_env));
}

pub fn selectDraftVerifyCount(probs: []const f32, env_raw: ?[]const u8) usize {
    return selectDraftVerifyCountWithGamma(probs, env_raw, null);
}

pub fn computeSafeReachEarlyExitThresh(thresh_env: ?[]const u8, gamma_env: ?[]const u8) f32 {
    if (thresh_env) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) return kdsp.REACH_EARLY_EXIT_THRESH_F32;
    }
    const eff_gamma = parseDsparkGamma(gamma_env);
    if (eff_gamma < 1.0) return kdsp.REACH_EARLY_EXIT_THRESH_F32;
    return std.math.clamp(
        std.math.pow(f32, @as(f32, 4.1 / 19.5), 1.0 / eff_gamma) - 0.02,
        kdsp.REACH_EARLY_EXIT_THRESH_F32,
        0.38,
    );
}

pub fn useFusedMoeGu(rows: u32, env_raw: ?[]const u8, has_fused: bool) bool {
    if (rows < 384 or !has_fused) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
        if (std.mem.eql(u8, trimmed, "1")) return true;
    }
    return true;
}

pub fn useMoeDown64x128(tile_m: u32, env_raw: ?[]const u8, has_64x128: bool) bool {
    if (tile_m != kprefill.WMMA_TILE_M64 or !has_64x128) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "1")) return false;
    }
    return true;
}

pub fn useAtomicMoeDown(atomic_env: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (atomic_env) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "1")) return true;
    }
    return false;
}

pub fn useParBucket(rows: u32, env_par_bucket: ?[]const u8, has_pipes: bool, is_atomic: bool) bool {
    if (rows < 256 or !has_pipes or is_atomic) return false;
    if (env_par_bucket) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useMoeDownF16(down_f32_env: ?[]const u8, has_dn_f16: bool, has_unbucket_f16: bool) bool {
    if (!has_dn_f16 or !has_unbucket_f16) return false;
    if (down_f32_env) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "1")) return false;
    }
    return true;
}

pub fn useMoeK64(env_raw: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useDenseK64(k64_env: ?[]const u8, dense_k64_env: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (k64_env) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    if (dense_k64_env) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useLdsV4(env_raw: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useAttnBn64(env_raw: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useBucketGemvM4(env_raw: ?[]const u8, has_pipes: bool) bool {
    if (!has_pipes) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useLoopCtrlQkvBlend(env_raw: ?[]const u8, use_lds_v4: bool, has_pipe: bool) bool {
    if (!use_lds_v4 or !has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useLoopYF16(env_raw: ?[]const u8, use_lds_v4: bool, has_rms_f16_inout: bool) bool {
    if (!use_lds_v4 or !has_rms_f16_inout) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useAttnPrepPrefill(env_raw: ?[]const u8, rows: u32, has_pipe: bool) bool {
    if (rows < 32 or !has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useBgemvF16Act(env_raw: ?[]const u8, has_gu: bool, has_dn: bool, has_unbucket_f16: bool) bool {
    if (!has_gu or !has_dn or !has_unbucket_f16) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useDsparkOverlap(env_raw: ?[]const u8) bool {
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useKvSplitK(rows: u32, env_raw: ?[]const u8, has_reduce: bool) bool {
    if (rows < 2 or rows > 8 or !has_reduce) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useWaveRmsNorm(rows: u32, env_raw: ?[]const u8, has_pipe: bool) bool {
    if (rows == 0 or rows > 16 or !has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "1")) return true;
    }
    return false;
}

pub fn useGemvRow2(env_raw: ?[]const u8, has_pipe: bool) bool {
    if (!has_pipe) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "1")) return true;
    }
    return false;
}

pub fn useM8Burst(rows: u32, m8_burst_env: ?[]const u8, has_pipe: bool) bool {
    if (rows < 2 or rows > 8 or !has_pipe) return false;
    if (m8_burst_env) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "1")) return true;
    }
    return false;
}

pub fn useIndirectMoe(env_raw: ?[]const u8) bool {
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useAttnBm64(env_raw: ?[]const u8, rows: u32, has_pipe: bool) bool {
    if (!has_pipe or rows < kink2.ATTN_PREFILL_BM64) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn useMoe128K32(env_raw: ?[]const u8, has_pipes: bool) bool {
    if (!has_pipes) return false;
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return false;
    }
    return true;
}

pub fn packIndirectGridX(gu_gx: u32, dn_gx: u32) u32 {
    return (gu_gx & 0xFFFF) | ((dn_gx & 0xFFFF) << 16);
}

fn isExplicitNon64MoeTile(env_raw: ?[]const u8) bool {
    const raw = env_raw orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    const v = std.fmt.parseInt(u32, trimmed, 10) catch return false;
    return v == 128 or v == 32 or v == 16;
}

pub fn selectFusedMoeTileM(rows: u32, fused_env: ?[]const u8, tile_env: ?[]const u8, has_fused_64: bool, has_fused_128: bool) ?u32 {
    if (fused_env) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "0")) return null;
    }
    if (tile_env) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.fmt.parseInt(u32, trimmed, 10)) |v| {
            if (v == 16 or v == 32) return null;
            if (v == 64) return if (has_fused_64) kprefill.WMMA_TILE_M64 else null;
            if (v == 128) return if (has_fused_128) kprefill.WMMA_TILE_M128 else null;
        } else |_| {}
    }
    if (rows >= 384 and has_fused_64) return kprefill.WMMA_TILE_M64;
    return null;
}

pub fn selectMoePrefillTileM(rows: u32, env_raw: ?[]const u8, has_32: bool, has_64: bool, has_128: bool) u32 {
    if (env_raw) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.fmt.parseInt(u32, trimmed, 10)) |v| {
            if (v == 128 and has_128) return 128;
            if (v == 64 and has_64) return 64;
            if (v == 32 and has_32) return 32;
            if (v == 16) return 16;
        } else |_| {}
    }
    if (rows >= 1536 and has_128) return 128;
    if (rows >= 384 and has_64) return 64;
    if (rows >= 192 and has_32) return 32;
    return 16;
}

pub const DispatchEnv = struct {
    wave_rms: ?[]const u8 = null,
    gemv_row2: ?[]const u8 = null,
    m8_burst: ?[]const u8 = null,
    k64: ?[]const u8 = null,
    dense_k64: ?[]const u8 = null,
    dense_128x128: ?[]const u8 = null,
    lds_v4: ?[]const u8 = null,
    qkv_blend: ?[]const u8 = null,
    loop_y_f16_env: ?[]const u8 = null,
    attn_prep_prefill: ?[]const u8 = null,
    attn_bn64_env: ?[]const u8 = null,
    attn_bm64_env: ?[]const u8 = null,
    kv_sk: ?[]const u8 = null,
    bgemv_m4: ?[]const u8 = null,
    bgemv_f16_act: ?[]const u8 = null,
    atomic_down: ?[]const u8 = null,
    par_bucket: ?[]const u8 = null,
    down_f32: ?[]const u8 = null,
    indirect_moe: ?[]const u8 = null,
    moe_tile_m: ?[]const u8 = null,
    moe_128_k32: ?[]const u8 = null,
    moe_wide: ?[]const u8 = null,
    down_n64: ?[]const u8 = null,
    fused_gu: ?[]const u8 = null,
    profile: ?[]const u8 = null,

    pub fn capture() DispatchEnv {
        return .{
            .wave_rms = os.getEnv("VULKAN_TF_INK2_WAVE_RMS"),
            .gemv_row2 = os.getEnv("VULKAN_TF_INK2_GEMV_ROW2"),
            .m8_burst = os.getEnv("VULKAN_TF_INK2_M8_BURST"),
            .k64 = os.getEnv("VULKAN_TF_INK2_K64"),
            .dense_k64 = os.getEnv("VULKAN_TF_INK2_DENSE_K64"),
            .dense_128x128 = os.getEnv("VULKAN_TF_INK2_DENSE_128X128"),
            .lds_v4 = os.getEnv("VULKAN_TF_INK2_LDS_V4"),
            .qkv_blend = os.getEnv("VULKAN_TF_INK2_QKV_BLEND"),
            .loop_y_f16_env = os.getEnv("VULKAN_TF_INK2_LOOP_Y_F16"),
            .attn_prep_prefill = os.getEnv("VULKAN_TF_INK2_ATTN_PREP_PREFILL"),
            .attn_bn64_env = os.getEnv("VULKAN_TF_INK2_ATTN_BN64"),
            .attn_bm64_env = os.getEnv("VULKAN_TF_INK2_ATTN_BM64"),
            .kv_sk = os.getEnv("VULKAN_TF_INK2_KV_SK"),
            .bgemv_m4 = os.getEnv("VULKAN_TF_INK2_BGEMV_M4"),
            .bgemv_f16_act = os.getEnv("VULKAN_TF_INK2_BGEMV_F16_ACT"),
            .atomic_down = os.getEnv("VULKAN_TF_INK2_ATOMIC_DOWN"),
            .par_bucket = os.getEnv("VULKAN_TF_INK2_PAR_BUCKET"),
            .down_f32 = os.getEnv("VULKAN_TF_INK2_DOWN_F32"),
            .indirect_moe = os.getEnv("VULKAN_TF_INK2_INDIRECT"),
            .moe_tile_m = os.getEnv("VULKAN_TF_INK2_MOE_TILE_M"),
            .moe_128_k32 = os.getEnv("VULKAN_TF_INK2_MOE_128_K32"),
            .moe_wide = os.getEnv("VULKAN_TF_INK2_MOE_WIDE"),
            .down_n64 = os.getEnv("VULKAN_TF_INK2_MOE_DOWN_N64"),
            .fused_gu = os.getEnv("VULKAN_TF_INK2_FUSED_GU"),
            .profile = os.getEnv("VULKAN_TF_INK2_PROFILE"),
        };
    }
};

pub const PipeFlags = struct {
    has_rms_norm_wave: bool = false,
    has_rms_norm_f16_inout: bool = false,
    has_gemv_qk4_row2: bool = false,
    has_gemm_qk4_m8_burst: bool = false,
    has_m16_v4: bool = false,
    has_loop_ctrl_qkv_k64_v4: bool = false,
    has_attn_prep_prefill: bool = false,
    has_attn_bn64: bool = false,
    has_attn_bm64: bool = false,
    has_splitk_reduce: bool = false,
    has_moe_bucket_build_tiled: bool = false,
    has_par_bucket: bool = false,
    has_bgemv_m4: bool = false,
    has_bgemv_gu_f16_m4: bool = false,
    has_bgemv_dn_f16_in_m4: bool = false,
    has_bgemv_down_atomic: bool = false,
    has_wmma_64x64_gu_k64: bool = false,
    has_wmma_64x64_gu_k64_v4: bool = false,
    has_wmma_64x128_dn_k64: bool = false,
    has_wmma_64x128_dn_k64_v4: bool = false,
    has_wmma_64x128_dn_f16: bool = false,
    has_wmma_64x128_dn: bool = false,
    has_wmma_64x128_dn_atomic: bool = false,
    has_unbucket_f16: bool = false,
    has_wmma_64x64_dn: bool = false,
    has_wmma_32x64_gu: bool = false,
    has_wmma_32x64_dn: bool = false,
    has_wmma_64x64_gu: bool = false,
    has_wmma_64x64_gu_situ_f16: bool = false,
    has_wmma_128x64_gu: bool = false,
    has_wmma_128x64_gu_situ_f16: bool = false,
    has_wmma_128x64_gu_k32_v4: bool = false,
    has_wmma_128x128_gu_k32_v4: bool = false,
    has_wmma_128x64_dn: bool = false,
    has_wmma_128x128_dn_f16_k32_v4: bool = false,
    has_wmma_128x256_dn_f16_k32_v4: bool = false,
    has_dense_128x128_k32_v4: bool = false,
};

pub const DispatchConfig = struct {
    use_wave_rms: bool = false,
    use_gemv_row2: bool = false,
    use_m8_burst: bool = false,
    use_dense_k64: bool = true,
    use_dense_128x128: bool = false,
    use_moe_k64: bool = true,
    use_lds_v4: bool = true,
    use_m16_v4: bool = false,
    use_qkv_blend: bool = false,
    use_loop_y_f16: bool = false,
    use_attn_prep_prefill: bool = false,
    use_attn_bn64: bool = false,
    use_attn_bm64: bool = false,
    use_kv_sk: bool = false,
    use_atomic_bgemv: bool = false,
    use_bgemv_m4: bool = false,
    use_bgemv_f16_act: bool = false,
    use_par_bucket: bool = false,
    use_down_f16: bool = false,
    use_indirect_moe: bool = true,
    fused_tile_m: ?u32 = null,
    moe_tile_m: u32 = 16,
    use_moe_128_k32: bool = false,
    use_gu_128x128_k32: bool = false,
    use_dn_128x128_f16: bool = false,
    use_dn_128x256_f16: bool = false,
    use_dn_64x128: bool = false,
    use_atomic_dn_64x128: bool = false,
    use_dn_64x128_f16: bool = false,
    prof_on: bool = false,

    pub fn resolve(env: DispatchEnv, pf: PipeFlags, rows: u32, pos0: u32) DispatchConfig {
        const use_lds_v4 = useLdsV4(env.lds_v4, true);
        const use_m16_v4 = use_lds_v4 and pf.has_m16_v4;
        const use_qkv_blend = useLoopCtrlQkvBlend(env.qkv_blend, use_lds_v4, pf.has_loop_ctrl_qkv_k64_v4);
        const use_loop_y_f16 = useLoopYF16(env.loop_y_f16_env, use_lds_v4, pf.has_rms_norm_f16_inout);
        const use_attn_prep_prefill = useAttnPrepPrefill(env.attn_prep_prefill, rows, pf.has_attn_prep_prefill);
        const use_attn_bn64 = useAttnBn64(env.attn_bn64_env, pf.has_attn_bn64);
        const use_attn_bm64 = useAttnBm64(env.attn_bm64_env, rows, pf.has_attn_bm64);
        const use_dense_k64 = useDenseK64(env.k64, env.dense_k64, true);
        const use_dense_128x128 = (rows >= 256) and pf.has_dense_128x128_k32_v4 and (if (env.dense_128x128) |raw| std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "1") else false);
        const use_moe_k64 = useMoeK64(env.k64, true);
        const use_wave_rms = useWaveRmsNorm(rows, env.wave_rms, pf.has_rms_norm_wave);
        const use_gemv_row2 = useGemvRow2(env.gemv_row2, pf.has_gemv_qk4_row2);
        const use_m8_burst = useM8Burst(rows, env.m8_burst, pf.has_gemm_qk4_m8_burst);
        const use_kv_sk = useKvSplitK(rows, env.kv_sk, pf.has_splitk_reduce);
        const use_atomic_bgemv = useAtomicMoeDown(env.atomic_down, pf.has_bgemv_down_atomic);
        const use_bgemv_m4 = !use_atomic_bgemv and useBucketGemvM4(env.bgemv_m4, pf.has_bgemv_m4);
        const use_bgemv_f16_act = !use_atomic_bgemv and useBucketGemvM4(env.bgemv_m4, true) and useBgemvF16Act(env.bgemv_f16_act, pf.has_bgemv_gu_f16_m4, pf.has_bgemv_dn_f16_in_m4, pf.has_unbucket_f16);
        const use_indirect_moe = useIndirectMoe(env.indirect_moe);

        const has_k64_gu = use_moe_k64 and ((use_lds_v4 and pf.has_wmma_64x64_gu_k64_v4) or pf.has_wmma_64x64_gu_k64);
        const has_k64_dn = use_moe_k64 and ((use_lds_v4 and pf.has_wmma_64x128_dn_k64_v4) or pf.has_wmma_64x128_dn_k64);
        const has_dn_64x128_f16 = pf.has_wmma_64x128_dn_f16 or has_k64_dn;
        const use_down_f16 = useMoeDownF16(env.down_f32, has_dn_64x128_f16, pf.has_unbucket_f16);
        const has_atomic_dn_64x128 = useAtomicMoeDown(env.atomic_down, pf.has_wmma_64x128_dn_atomic);
        const has_any_dn_64x128 = pf.has_wmma_64x128_dn or use_down_f16 or has_atomic_dn_64x128;
        const allow_dn_64x128 = useMoeDown64x128(kprefill.WMMA_TILE_M64, env.down_n64, has_any_dn_64x128);
        const has_down_64 = pf.has_wmma_64x64_dn or allow_dn_64x128;
        const has_w25_128 = useMoe128K32(env.moe_128_k32, pf.has_moe_bucket_build_tiled and pf.has_wmma_128x64_gu_k32_v4 and pf.has_wmma_128x128_dn_f16_k32_v4 and pf.has_unbucket_f16);
        const want_w25_dn_f16 = has_w25_128 and useMoeDownF16(env.down_f32, pf.has_wmma_128x128_dn_f16_k32_v4, pf.has_unbucket_f16) and !has_atomic_dn_64x128;
        const has_32 = pf.has_moe_bucket_build_tiled and pf.has_wmma_32x64_gu and pf.has_wmma_32x64_dn;
        const has_64 = pf.has_moe_bucket_build_tiled and pf.has_wmma_64x64_gu and has_down_64;
        const has_128 = pf.has_moe_bucket_build_tiled and pf.has_wmma_128x64_gu and (pf.has_wmma_128x64_dn or want_w25_dn_f16);
        const has_fused_64 = pf.has_moe_bucket_build_tiled and (pf.has_wmma_64x64_gu_situ_f16 or has_k64_gu) and has_down_64;
        const has_fused_128 = pf.has_moe_bucket_build_tiled and (pf.has_wmma_128x64_gu_situ_f16 or has_w25_128) and (pf.has_wmma_128x64_dn or want_w25_dn_f16);
        const fused_env_off = if (env.fused_gu) |raw| std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "0") else false;
        const base_fused_tile_m = selectFusedMoeTileM(rows, env.fused_gu, env.moe_tile_m, has_fused_64, has_fused_128);
        const fused_tile_m: ?u32 = if (want_w25_dn_f16 and !fused_env_off and env.moe_tile_m == null and rows >= 3072)
            kprefill.WMMA_TILE_M128
        else
            base_fused_tile_m;
        const moe_tile_m = fused_tile_m orelse selectMoePrefillTileM(rows, env.moe_tile_m, has_32, has_64, has_128);
        const use_moe_128_k32 = (moe_tile_m == kprefill.WMMA_TILE_M128) and has_w25_128;
        const use_moe_wide = useMoe128K32(env.moe_wide, true);
        const use_gu_128x128_k32 = use_moe_128_k32 and use_moe_wide and pf.has_wmma_128x128_gu_k32_v4;
        const use_dn_128x128_f16 = (moe_tile_m == kprefill.WMMA_TILE_M128) and want_w25_dn_f16;
        const use_dn_128x256_f16 = use_dn_128x128_f16 and use_moe_wide and pf.has_wmma_128x256_dn_f16_k32_v4;
        const use_dn_64x128 = useMoeDown64x128(moe_tile_m, env.down_n64, has_any_dn_64x128);
        const use_atomic_dn_64x128 = pf.has_moe_bucket_build_tiled and use_dn_64x128 and has_atomic_dn_64x128;
        const use_dn_64x128_f16 = (moe_tile_m == kprefill.WMMA_TILE_M64) and use_dn_64x128 and !use_atomic_dn_64x128 and use_down_f16;
        const use_par_bucket = useParBucket(rows, env.par_bucket, pf.has_par_bucket, use_atomic_dn_64x128);
        const prof_env_on = if (env.profile) |v| (v.len > 0 and v[0] == '1') else false;
        const prof_on = prof_env_on and ((rows == 1 and (pos0 == 15 or pos0 == 513)) or (rows >= 2 and rows <= 8 and pos0 >= 25 and pos0 <= 36) or (rows >= 64 and pos0 == 0));

        return .{
            .use_wave_rms = use_wave_rms,
            .use_gemv_row2 = use_gemv_row2,
            .use_m8_burst = use_m8_burst,
            .use_dense_k64 = use_dense_k64,
            .use_dense_128x128 = use_dense_128x128,
            .use_moe_k64 = use_moe_k64,
            .use_lds_v4 = use_lds_v4,
            .use_m16_v4 = use_m16_v4,
            .use_qkv_blend = use_qkv_blend,
            .use_loop_y_f16 = use_loop_y_f16,
            .use_attn_prep_prefill = use_attn_prep_prefill,
            .use_attn_bn64 = use_attn_bn64,
            .use_attn_bm64 = use_attn_bm64,
            .use_kv_sk = use_kv_sk,
            .use_atomic_bgemv = use_atomic_bgemv,
            .use_bgemv_m4 = use_bgemv_m4,
            .use_bgemv_f16_act = use_bgemv_f16_act,
            .use_par_bucket = use_par_bucket,
            .use_down_f16 = use_down_f16,
            .use_indirect_moe = use_indirect_moe,
            .fused_tile_m = fused_tile_m,
            .moe_tile_m = moe_tile_m,
            .use_moe_128_k32 = use_moe_128_k32,
            .use_gu_128x128_k32 = use_gu_128x128_k32,
            .use_dn_128x128_f16 = use_dn_128x128_f16,
            .use_dn_128x256_f16 = use_dn_128x256_f16,
            .use_dn_64x128 = use_dn_64x128,
            .use_atomic_dn_64x128 = use_atomic_dn_64x128,
            .use_dn_64x128_f16 = use_dn_64x128_f16,
            .prof_on = prof_on,
        };
    }
};

pub fn visitSchedule(visit_idx: usize) VisitInfo {
    const layer: usize = if (visit_idx < LOOP_START)
        visit_idx
    else if (visit_idx < LOOP_START + LOOP_CORE_LAYERS * LOOP_COUNT)
        LOOP_START + ((visit_idx - LOOP_START) % LOOP_CORE_LAYERS)
    else
        LOOP_END + (visit_idx - (LOOP_START + LOOP_CORE_LAYERS * LOOP_COUNT));

    const pass: u8 = if (visit_idx < LOOP_START)
        0
    else if (visit_idx < LOOP_START + LOOP_CORE_LAYERS * LOOP_COUNT)
        @intCast(1 + (visit_idx - LOOP_START) / LOOP_CORE_LAYERS)
    else
        0;

    const boundary = (layer % 6) == 0;
    const blocks_in: u32 = @intCast((layer + 5) / 6);
    return .{
        .layer = layer,
        .pass = pass,
        .cache_slot = visit_idx,
        .gated = pass >= 2,
        .is_global = isGlobalLayer(layer),
        .boundary = boundary,
        .blocks_in = blocks_in,
        .mlp_sources_blocks = blocks_in + @intFromBool(boundary),
    };
}

// Strided row copy kernel: dst[row, d] = src[row * src_row_stride + src_elem_off + d].
pub fn buildCopyRowsF32(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const src_base = b.loadSlot(0);
    const dst_base = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const h_dim = b.loadSlotU32Hi(2);
    const src_row_stride = b.loadSlotU32Lo(3);
    const src_elem_off = b.loadSlotU32Hi(3);

    const d = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const src_col = b.uadd(src_elem_off, d);
    const val = b.loadF32(b.addr2D(src_base, row, src_row_stride, src_col, 2));
    b.storeF32(b.addr2D(dst_base, row, h_dim, d, 2), val);

    return try b.finish();
}

// Device-side zero fill kernel used by reset() on non-host-visible VRAM.
pub fn buildZeroU32(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const dst_base = b.loadSlot(0);
    const count = b.loadSlotU32Lo(1);

    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);

    b.storeU32(b.addrU32(dst_base, gid), b.constU32(0));
    return try b.finish();
}

// Bucketed F32 SiTU activation for TFQ3 WMMA MoE prior to FWHT-128.
pub fn buildSituF32(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, kink2.VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const gu_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const total_pairs = b.loadSlotU32Lo(2);
    const i_dim = b.loadSlotU32Hi(2);

    const gid = b.globalIdX();
    const total_elems = b.umul(total_pairs, i_dim);
    const oob = b.ifBegin(b.uGe(gid, total_elems));
    b.ret();
    b.ifEnd(oob);

    const pair = b.udiv32(gid, i_dim);
    const col = b.umod32(gid, i_dim);
    const gu_stride = b.shl32(i_dim, b.constU32(1));
    const g = b.loadF32(b.addr2D(gu_base, pair, gu_stride, col, 2));
    const u = b.loadF32(b.addr2D(gu_base, pair, gu_stride, b.uadd(col, i_dim), 2));

    const g_tanh = b.tanh(b.fClamp(b.fmul(g, b.constF32(0.25)), b.constF32(-15.0), b.constF32(15.0)));
    const g_sig = b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(g))));
    const g_term = b.fmul(b.fmul(b.constF32(4.0), g_tanh), g_sig);
    const u_term = b.fmul(b.constF32(25.0), b.tanh(b.fClamp(b.fmul(u, b.constF32(0.04)), b.constF32(-15.0), b.constF32(15.0))));
    b.storeF32(b.addrF32(out_base, gid), b.fmul(g_term, u_term));

    return try b.finish();
}

const win = struct {
    const HANDLE = *anyopaque;
    const BOOL = i32;
    const DWORD = u32;
    const GENERIC_WRITE: DWORD = 0x40000000;
    const CREATE_ALWAYS: DWORD = 2;
    const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    const MOVEFILE_REPLACE_EXISTING: DWORD = 0x00000001;
    const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn MoveFileExA(lpExistingFileName: [*:0]const u8, lpNewFileName: [*:0]const u8, dwFlags: DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn DeleteFileA(lpFileName: [*:0]const u8) callconv(.winapi) BOOL;
    extern "kernel32" fn GetCurrentProcessId() callconv(.winapi) DWORD;
};

const posix = struct {
    const O_WRONLY: c_int = 1;
    const O_CREAT: c_int = if (builtin.os.tag == .macos) 0x0200 else 0o100;
    const O_TRUNC: c_int = if (builtin.os.tag == .macos) 0x0400 else 0o1000;

    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    extern "c" fn rename(old_path: [*:0]const u8, new_path: [*:0]const u8) c_int;
    extern "c" fn unlink(path: [*:0]const u8) c_int;
    extern "c" fn getpid() c_int;
};

fn currentPid() u32 {
    if (comptime is_windows) return win.GetCurrentProcessId();
    const pid = posix.getpid();
    return if (pid >= 0) @intCast(pid) else 0;
}

fn removeFilePath(a: std.mem.Allocator, path: []const u8) void {
    const zpath = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(zpath);
    if (comptime is_windows) {
        _ = win.DeleteFileA(zpath.ptr);
    } else {
        _ = posix.unlink(zpath.ptr);
    }
}

fn atomicRenamePath(a: std.mem.Allocator, src: []const u8, dst: []const u8) !void {
    const zsrc = try a.dupeSentinel(u8, src, 0);
    defer a.free(zsrc);
    const zdst = try a.dupeSentinel(u8, dst, 0);
    defer a.free(zdst);
    if (comptime is_windows) {
        if (win.MoveFileExA(zsrc.ptr, zdst.ptr, win.MOVEFILE_REPLACE_EXISTING) == 0) {
            _ = win.DeleteFileA(zsrc.ptr);
            return error.CacheRenameFailed;
        }
    } else {
        if (posix.rename(zsrc.ptr, zdst.ptr) != 0) {
            _ = posix.unlink(zsrc.ptr);
            return error.CacheRenameFailed;
        }
    }
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

fn fnvUpdate(h: *u64, bytes: []const u8) void {
    var x = h.*;
    for (bytes) |byte| {
        x ^= @as(u64, byte);
        x *%= 0x100000001b3;
    }
    h.* = x;
}

pub fn computeFingerprint(gguf_path: []const u8, file_size: u64, vocab_size: u32, unpadded_vocab: u32) u64 {
    return computeFingerprintFor(gguf_path, file_size, vocab_size, unpadded_vocab, false);
}

pub fn computeFingerprintFor(gguf_path: []const u8, file_size: u64, vocab_size: u32, unpadded_vocab: u32, use_tfq3: bool) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, if (use_tfq3) "inkling2_tfq3_v2" else "inkling2_qk4_v1");
    fnvUpdate(&h, gguf_path);
    fnvUpdate(&h, std.mem.asBytes(&file_size));
    const dims = [_]u32{
        NUM_LAYERS,
        HIDDEN_SIZE,
        NUM_EXPERTS,
        TOP_K,
        FFN_INTERMEDIATE,
        LOOP_START,
        LOOP_END,
        LOOP_COUNT,
        GATE_RANK,
        vocab_size,
        unpadded_vocab,
    };
    fnvUpdate(&h, std.mem.sliceAsBytes(&dims));
    return h;
}

pub fn cacheFilePath(a: std.mem.Allocator, fingerprint: u64) ![]u8 {
    return cacheFilePathFor(a, fingerprint, false);
}

pub fn cacheFilePathFor(a: std.mem.Allocator, fingerprint: u64, use_tfq3: bool) ![]u8 {
    var base_owned: ?[]u8 = null;
    defer if (base_owned) |b| a.free(b);

    const pack_dir: []u8 = if (os.getEnv("VULKAN_TF_CACHE_DIR")) |ev|
        try std.fs.path.join(a, &.{ ev, "pack_cache" })
    else blk: {
        const cdir = try os.getCacheDir(a);
        base_owned = cdir;
        break :blk try std.fs.path.join(a, &.{ cdir, "pack_cache" });
    };
    defer a.free(pack_dir);
    os.ensureDir(a, pack_dir);

    var fname_buf: [48]u8 = undefined;
    const fname = if (use_tfq3)
        std.fmt.bufPrint(&fname_buf, "ink2_tfq3_{x:0>16}.vktf", .{fingerprint}) catch unreachable
    else
        std.fmt.bufPrint(&fname_buf, "ink2_{x:0>16}.vktf", .{fingerprint}) catch unreachable;
    return std.fs.path.join(a, &.{ pack_dir, fname });
}

const PackKind = enum {
    token_embd,
    output,
    layer_qgrs,
    layer_kv,
    layer_o,
    layer_gu_exps,
    layer_down_exps,
};

const PackSpec = struct {
    name_buf: [pack_cache.max_name_len]u8 = @splat(0),
    name_len: u8 = 0,
    kind: PackKind = .token_embd,
    layer: u8 = 0,
    n: u32 = 0,
    k: u32 = 0,
    format: u32 = pack_cache.FORMAT_QK4_256,
    byte_len: usize = 0,

    fn name(self: *const PackSpec) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    fn init(str: []const u8, kind: PackKind, layer: u8, n: u32, k: u32, format: u32, byte_len: usize) PackSpec {
        var out = PackSpec{
            .kind = kind,
            .layer = layer,
            .n = n,
            .k = k,
            .format = format,
            .byte_len = byte_len,
            .name_len = @intCast(str.len),
        };
        @memcpy(out.name_buf[0..str.len], str);
        return out;
    }
};

fn buildPackSpecs(vocab_size: u32, use_tfq3: bool) [PACKED_ENTRY_COUNT]PackSpec {
    var specs: [PACKED_ENTRY_COUNT]PackSpec = undefined;
    var idx: usize = 0;

    specs[idx] = PackSpec.init(
        "token_embd",
        .token_embd,
        0,
        vocab_size,
        HIDDEN_SIZE,
        pack_cache.FORMAT_QK4_256,
        gguf.qk4_256ByteSize(vocab_size, HIDDEN_SIZE),
    );
    idx += 1;

    const proj_fmt: u32 = if (use_tfq3) gguf.FORMAT_QK3_128 else pack_cache.FORMAT_QK4_256;
    const dn_fmt: u32 = if (use_tfq3) gguf.FORMAT_QK3_128 else gguf.FORMAT_QK4_128;

    specs[idx] = PackSpec.init(
        "output",
        .output,
        0,
        vocab_size,
        HIDDEN_SIZE,
        proj_fmt,
        if (use_tfq3) gguf.qk3_128ByteSize(vocab_size, HIDDEN_SIZE) else gguf.qk4_256ByteSize(vocab_size, HIDDEN_SIZE),
    );
    idx += 1;

    var name_tmp: [pack_cache.max_name_len]u8 = undefined;
    for (0..NUM_LAYERS) |li| {
        const l_u8: u8 = @intCast(li);

        const qgrs_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.qgrs", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            qgrs_name,
            .layer_qgrs,
            l_u8,
            QGRS_STRIDE,
            HIDDEN_SIZE,
            proj_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(QGRS_STRIDE, HIDDEN_SIZE) else gguf.qk4_256ByteSize(QGRS_STRIDE, HIDDEN_SIZE),
        );
        idx += 1;

        const kv_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.kv", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            kv_name,
            .layer_kv,
            l_u8,
            KV_FUSED_ROWS,
            HIDDEN_SIZE,
            proj_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(KV_FUSED_ROWS, HIDDEN_SIZE) else gguf.qk4_256ByteSize(KV_FUSED_ROWS, HIDDEN_SIZE),
        );
        idx += 1;

        const o_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.o", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            o_name,
            .layer_o,
            l_u8,
            HIDDEN_SIZE,
            Q_DIM,
            proj_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(HIDDEN_SIZE, Q_DIM) else gguf.qk4_256ByteSize(HIDDEN_SIZE, Q_DIM),
        );
        idx += 1;

        const gu_rows: u32 = NUM_EXPERTS * (2 * FFN_INTERMEDIATE);
        const gu_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.gu_exps", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            gu_name,
            .layer_gu_exps,
            l_u8,
            gu_rows,
            HIDDEN_SIZE,
            proj_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(gu_rows, HIDDEN_SIZE) else gguf.qk4_256ByteSize(gu_rows, HIDDEN_SIZE),
        );
        idx += 1;

        const dn_rows: u32 = NUM_EXPERTS * HIDDEN_SIZE;
        const dn_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.down_exps", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            dn_name,
            .layer_down_exps,
            l_u8,
            dn_rows,
            FFN_INTERMEDIATE,
            dn_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(dn_rows, FFN_INTERMEDIATE) else gguf.qk4_128ByteSize(dn_rows, FFN_INTERMEDIATE),
        );
        idx += 1;
    }

    return specs;
}

// Low-RAM streaming .vktf writer compatible with pack_cache.PackCache.tryLoadPath.
const CacheStreamWriter = struct {
    a: std.mem.Allocator,
    dst_path: []u8,
    tmp_path: []u8,
    win_h: if (is_windows) ?win.HANDLE else void = if (is_windows) null else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,
    open_flag: bool = false,

    fn begin(a: std.mem.Allocator, dst_path: []const u8, fingerprint: u64, specs: []const PackSpec) !CacheStreamWriter {
        if (std.fs.path.dirname(dst_path)) |parent| {
            os.ensureDir(a, parent);
        }
        const dst_owned = try a.dupe(u8, dst_path);
        errdefer a.free(dst_owned);
        const tmp_owned = try std.fmt.allocPrint(a, "{s}.tmp.{d}", .{ dst_path, currentPid() });
        errdefer a.free(tmp_owned);

        const raw_hdr_len = @sizeOf(pack_cache.FileHeader) + specs.len * @sizeOf(pack_cache.TensorEntry);
        const data_offset = pack_cache.align4K(raw_hdr_len);
        const hdr_buf = try a.alloc(u8, data_offset);
        defer a.free(hdr_buf);
        @memset(hdr_buf, 0);

        const entries_ptr: [*]pack_cache.TensorEntry = @ptrCast(@alignCast(hdr_buf.ptr + @sizeOf(pack_cache.FileHeader)));
        var cur_off: usize = 0;
        for (specs, 0..) |*sp, i| {
            const nm = sp.name();
            var e = pack_cache.TensorEntry{
                .data_off = @intCast(cur_off),
                .byte_len = @intCast(sp.byte_len),
                .n = sp.n,
                .k = sp.k,
                .format = sp.format,
            };
            @memcpy(e.name[0..nm.len], nm);
            entries_ptr[i] = e;
            cur_off += pack_cache.align4K(sp.byte_len);
        }

        const hdr: *pack_cache.FileHeader = @ptrCast(@alignCast(hdr_buf.ptr));
        hdr.* = .{
            .fingerprint = fingerprint,
            .num_entries = @intCast(specs.len),
            .data_offset = @intCast(data_offset),
            .data_bytes = @intCast(cur_off),
            .total_file_bytes = @intCast(data_offset + cur_off),
        };

        var w = CacheStreamWriter{
            .a = a,
            .dst_path = dst_owned,
            .tmp_path = tmp_owned,
        };
        try w.openTmp();
        errdefer {
            w.closeHandle();
            removeFilePath(a, tmp_owned);
        }
        try w.writeAll(hdr_buf);
        return w;
    }

    fn beginRaw(a: std.mem.Allocator, dst_path: []const u8) !CacheStreamWriter {
        if (std.fs.path.dirname(dst_path)) |parent| os.ensureDir(a, parent);
        const dst_owned = try a.dupe(u8, dst_path);
        errdefer a.free(dst_owned);
        const tmp_owned = try std.fmt.allocPrint(a, "{s}.tmp.{d}", .{ dst_path, currentPid() });
        errdefer a.free(tmp_owned);
        var writer: CacheStreamWriter = .{ .a = a, .dst_path = dst_owned, .tmp_path = tmp_owned };
        try writer.openTmpWithMode(0o600);
        return writer;
    }

    fn openTmp(self: *CacheStreamWriter) !void {
        try self.openTmpWithMode(0o644);
    }

    fn openTmpWithMode(self: *CacheStreamWriter, mode: c_uint) !void {
        const zpath = try self.a.dupeSentinel(u8, self.tmp_path, 0);
        defer self.a.free(zpath);
        if (comptime is_windows) {
            const h = win.CreateFileA(zpath.ptr, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.CacheWriteFailed;
            self.win_h = h;
        } else {
            const fd = posix.open(zpath.ptr, posix.O_WRONLY | posix.O_CREAT | posix.O_TRUNC, mode);
            if (fd < 0) return error.CacheWriteFailed;
            self.fd = fd;
        }
        self.open_flag = true;
    }

    fn writeAll(self: *CacheStreamWriter, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            if (comptime is_windows) {
                const chunk: u32 = @intCast(@min(bytes.len - off, 64 * 1024 * 1024));
                var written: u32 = 0;
                if (win.WriteFile(self.win_h.?, bytes.ptr + off, chunk, &written, null) == 0 or written == 0) {
                    return error.CacheWriteFailed;
                }
                off += written;
            } else {
                const chunk = @min(bytes.len - off, 64 * 1024 * 1024);
                const n = posix.write(self.fd, bytes.ptr + off, chunk);
                if (n <= 0) return error.CacheWriteFailed;
                off += @intCast(n);
            }
        }
    }

    fn writeTensor(self: *CacheStreamWriter, bytes: []const u8) !void {
        if (bytes.len > 0) try self.writeAll(bytes);
        const pad_len = pack_cache.align4K(bytes.len) - bytes.len;
        if (pad_len > 0) {
            const zeros: [pack_cache.page_size]u8 = @splat(0);
            try self.writeAll(zeros[0..pad_len]);
        }
    }

    fn closeHandle(self: *CacheStreamWriter) void {
        if (!self.open_flag) return;
        self.open_flag = false;
        if (comptime is_windows) {
            if (self.win_h) |h| {
                _ = win.CloseHandle(h);
                self.win_h = null;
            }
        } else {
            if (self.fd >= 0) {
                _ = posix.close(self.fd);
                self.fd = -1;
            }
        }
    }

    fn finish(self: *CacheStreamWriter) !void {
        self.closeHandle();
        defer {
            self.a.free(self.tmp_path);
            self.a.free(self.dst_path);
        }
        try atomicRenamePath(self.a, self.tmp_path, self.dst_path);
    }

    fn abort(self: *CacheStreamWriter) void {
        self.closeHandle();
        removeFilePath(self.a, self.tmp_path);
        self.a.free(self.tmp_path);
        self.a.free(self.dst_path);
    }
};

const ControllerWeights = struct {
    down: BufferRef = .{},
    forget: BufferRef = .{},
    gain: BufferRef = .{},
};

const LayerWeights = struct {
    qgrs: BufferRef = .{},
    kv: BufferRef = .{},
    wk: BufferRef = .{},
    wv: BufferRef = .{},
    o: BufferRef = .{},
    gu_exps: BufferRef = .{},
    down_exps: BufferRef = .{},

    attn_res_query: BufferRef = .{},
    ffn_res_query: BufferRef = .{},
    q_inp_norm: BufferRef = .{},
    k_inp_norm: BufferRef = .{},
    v_inp_norm: BufferRef = .{},
    ffn_norm: BufferRef = .{},

    attn_k_conv: BufferRef = .{},
    attn_v_conv: BufferRef = .{},
    attn_post_conv: BufferRef = .{},
    ffn_post_conv: BufferRef = .{},
    k_conv_proj: BufferRef = .{},
    v_conv_proj: BufferRef = .{},

    attn_q_clip: BufferRef = .{},
    attn_rel_clip: BufferRef = .{},
    attn_rel_bias: BufferRef = .{},
    router_w: BufferRef = .{},
    router_bias: BufferRef = .{},
};

const Inkling2Weights = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    p_cache: ?pack_cache.PackCache = null,
    bufs: std.ArrayList(Buffer) = .empty,
    weight_bytes: usize = 0,
    model_fingerprint: u64 = 0,
    cache_hit: bool = false,
    vocab_size: u32 = DEFAULT_VOCAB,
    unpadded_vocab: u32 = DEFAULT_UNPADDED_VOCAB,
    eos_id: u32 = DEFAULT_EOS_ID,

    token_embd: BufferRef = .{},
    token_embd_norm: BufferRef = .{},
    output_res_query: BufferRef = .{},
    output_norm: BufferRef = .{},
    output: BufferRef = .{},
    all_loop_msg_queries: BufferRef = .{},
    loop_ctrls: [LOOP_CORE_LAYERS][4]ControllerWeights = undefined,
    layers: [NUM_LAYERS]LayerWeights = undefined,

    fn deinit(self: *Inkling2Weights) void {
        if (self.p_cache) |*pc| {
            pc.deinit();
            self.p_cache = null;
        }
        for (self.bufs.items) |b| self.ctx.freeBuffer(b);
        self.bufs.deinit(self.a);
    }

    fn allocWeightBuf(self: *Inkling2Weights, len: usize) !Buffer {
        const b = try self.ctx.allocDeviceBuffer(len);
        errdefer self.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        self.weight_bytes += b.len;
        return b;
    }

    fn assignPackedRef(self: *Inkling2Weights, sp: PackSpec, ref: BufferRef) void {
        switch (sp.kind) {
            .token_embd => self.token_embd = ref,
            .output => self.output = ref,
            .layer_qgrs => self.layers[sp.layer].qgrs = ref,
            .layer_kv => {
                const kv_off = if (sp.format == gguf.FORMAT_QK3_128) KV_SPLIT_BYTE_OFF_QK3 else KV_SPLIT_BYTE_OFF;
                self.layers[sp.layer].kv = ref;
                self.layers[sp.layer].wk = ref;
                self.layers[sp.layer].wv = ref.at(kv_off);
            },
            .layer_o => self.layers[sp.layer].o = ref,
            .layer_gu_exps => self.layers[sp.layer].gu_exps = ref,
            .layer_down_exps => self.layers[sp.layer].down_exps = ref,
        }
    }

    fn tryBindPackCache(self: *Inkling2Weights, pc: *const pack_cache.PackCache, specs: []const PackSpec) bool {
        for (specs) |sp| {
            const ct = pc.get(sp.name()) orelse return false;
            if (ct.n != sp.n or ct.k != sp.k or ct.byte_len != sp.byte_len or ct.format != sp.format) {
                return false;
            }
        }
        for (specs) |sp| {
            const ct = pc.get(sp.name()).?;
            self.assignPackedRef(sp, ct.ref);
        }
        return true;
    }

    fn load(a: std.mem.Allocator, ctx: *gpu.Context, gguf_path: []const u8, use_tfq3: bool) !Inkling2Weights {
        var gf = try gguf.GgufFile.open(a, gguf_path);
        defer gf.close();

        try validateMetadata(&gf);

        const vocab_size = gf.getU32("inkling2_loop.vocab_size") orelse DEFAULT_VOCAB;
        const unpadded_vocab = gf.getU32("inkling2_loop.vocab_size_unpadded") orelse @min(vocab_size, DEFAULT_UNPADDED_VOCAB);
        if (vocab_size == 0 or unpadded_vocab == 0 or unpadded_vocab > vocab_size) return error.InvalidConfig;
        const eos_id = gf.getU32("tokenizer.ggml.eos_token_id") orelse DEFAULT_EOS_ID;

        var w = Inkling2Weights{
            .a = a,
            .ctx = ctx,
            .vocab_size = vocab_size,
            .unpadded_vocab = unpadded_vocab,
            .eos_id = eos_id,
        };
        for (&w.layers) |*lw| lw.* = .{};
        for (&w.loop_ctrls) |*lc| {
            for (lc) |*c| c.* = .{};
        }
        errdefer w.deinit();

        const specs = buildPackSpecs(vocab_size, use_tfq3);
        const fp = computeFingerprintFor(gguf_path, gf.fileSize(), vocab_size, unpadded_vocab, use_tfq3);
        w.model_fingerprint = fp;
        const cache_disabled = pack_cache.isDisabled();
        var cache_path_opt: ?[]u8 = null;
        defer if (cache_path_opt) |p| a.free(p);
        if (!cache_disabled) {
            cache_path_opt = cacheFilePathFor(a, fp, use_tfq3) catch null;
        }

        if (cache_path_opt) |cpath| {
            if (pack_cache.PackCache.tryLoadPath(a, ctx, cpath, fp, false)) |loaded| {
                var pc = loaded;
                if (w.tryBindPackCache(&pc, &specs)) {
                    w.weight_bytes += pc.total_bytes;
                    w.p_cache = pc;
                    w.cache_hit = true;
                } else {
                    pc.deinit();
                }
            }
        }

        if (!w.cache_hit) {
            try w.packAndUploadQuantized(&gf, &specs, fp, cache_path_opt);
        }

        try w.loadSmallTensors(&gf);
        return w;
    }

    fn packAndUploadQuantized(
        self: *Inkling2Weights,
        gf: *gguf.GgufFile,
        specs: []const PackSpec,
        fp: u64,
        cache_path_opt: ?[]const u8,
    ) !void {
        var max_entry_bytes: usize = 0;
        for (specs) |sp| {
            max_entry_bytes = @max(max_entry_bytes, sp.byte_len);
        }

        const pack_buf = try self.a.alloc(u8, max_entry_bytes);
        defer self.a.free(pack_buf);

        var writer_opt: ?CacheStreamWriter = null;
        if (cache_path_opt) |cpath| {
            writer_opt = CacheStreamWriter.begin(self.a, cpath, fp, specs) catch null;
        }
        errdefer if (writer_opt) |*cw| cw.abort();

        const max_alloc: usize = if (self.ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(self.ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
        else
            1024 * 1024 * 1024;
        const max_slab = @max(align256(max_entry_bytes), max_alloc & ~@as(usize, 4095));

        var idx: usize = 0;
        while (idx < specs.len) {
            var slab_bytes: usize = 0;
            var end_idx = idx;
            while (end_idx < specs.len) : (end_idx += 1) {
                const need = align256(specs[end_idx].byte_len);
                if (end_idx > idx and slab_bytes + need > max_slab) break;
                slab_bytes += need;
            }

            const slab = try self.allocWeightBuf(slab_bytes);

            var rel_off: usize = 0;
            for (specs[idx..end_idx]) |sp| {
                const dst = pack_buf[0..sp.byte_len];
                try packSpecFromGguf(self.a, gf, sp, dst);
                try self.ctx.upload(slab, rel_off, dst);
                self.assignPackedRef(sp, slab.view(rel_off));
                rel_off += align256(sp.byte_len);

                if (writer_opt) |*cw| {
                    cw.writeTensor(dst) catch {
                        cw.abort();
                        writer_opt = null;
                    };
                }
            }
            idx = end_idx;
        }

        if (writer_opt) |*cw| {
            cw.finish() catch {};
            writer_opt = null;
        }
    }

    fn loadSmallTensors(self: *Inkling2Weights, gf: *gguf.GgufFile) !void {
        const SmallItem = struct {
            off: usize,
            bytes: usize,
        };

        var total_bytes: usize = 0;
        const reserve = struct {
            fn f(cur: *usize, n_bytes: usize) SmallItem {
                const off = cur.*;
                cur.* += align256(n_bytes);
                return .{ .off = off, .bytes = n_bytes };
            }
        }.f;

        const h_f32: usize = @as(usize, HIDDEN_SIZE) * 4;
        const emb_norm_it = reserve(&total_bytes, h_f32);
        const out_rq_it = reserve(&total_bytes, h_f32);
        const out_norm_it = reserve(&total_bytes, h_f32);
        const all_msg_it = reserve(&total_bytes, LOOP_CORE_LAYERS * 4 * h_f32);

        const CtrlItems = struct { down: SmallItem, forget: SmallItem, gain: SmallItem };
        var ctrl_items: [LOOP_CORE_LAYERS][4]CtrlItems = undefined;
        for (0..LOOP_CORE_LAYERS) |ci| {
            for (0..4) |ri| {
                ctrl_items[ci][ri] = .{
                    .down = reserve(&total_bytes, @as(usize, GATE_RANK) * (2 * @as(usize, HIDDEN_SIZE)) * 2),
                    .forget = reserve(&total_bytes, @as(usize, HIDDEN_SIZE) * @as(usize, GATE_RANK) * 2),
                    .gain = reserve(&total_bytes, @as(usize, HIDDEN_SIZE) * @as(usize, GATE_RANK) * 2),
                };
            }
        }

        const LayerItems = struct {
            attn_rq: SmallItem = .{ .off = 0, .bytes = 0 },
            ffn_rq: SmallItem = .{ .off = 0, .bytes = 0 },
            qkv_norms: SmallItem = .{ .off = 0, .bytes = 0 },
            ffn_norm: SmallItem = .{ .off = 0, .bytes = 0 },
            k_conv: SmallItem = .{ .off = 0, .bytes = 0 },
            v_conv: SmallItem = .{ .off = 0, .bytes = 0 },
            attn_post_conv: SmallItem = .{ .off = 0, .bytes = 0 },
            ffn_post_conv: SmallItem = .{ .off = 0, .bytes = 0 },
            k_conv_proj: SmallItem = .{ .off = 0, .bytes = 0 },
            v_conv_proj: SmallItem = .{ .off = 0, .bytes = 0 },
            q_clip: SmallItem = .{ .off = 0, .bytes = 0 },
            rel_clip: SmallItem = .{ .off = 0, .bytes = 0 },
            rel_bias: SmallItem = .{ .off = 0, .bytes = 0 },
            router_w: SmallItem = .{ .off = 0, .bytes = 0 },
            router_b: SmallItem = .{ .off = 0, .bytes = 0 },
        };
        var l_items: [NUM_LAYERS]LayerItems = undefined;
        for (0..NUM_LAYERS) |li| {
            const glob = isGlobalLayer(li);
            var it = LayerItems{};
            if (li >= 1) {
                it.attn_rq = reserve(&total_bytes, if (glob) 3 * h_f32 else h_f32);
            }
            it.ffn_rq = reserve(&total_bytes, h_f32);
            it.qkv_norms = reserve(&total_bytes, if (glob) 3 * h_f32 else h_f32);
            it.ffn_norm = reserve(&total_bytes, h_f32);
            it.k_conv = reserve(&total_bytes, @as(usize, KV_DIM) * CONV_TAPS * 4);
            it.v_conv = reserve(&total_bytes, @as(usize, KV_DIM) * CONV_TAPS * 4);
            it.attn_post_conv = reserve(&total_bytes, @as(usize, HIDDEN_SIZE) * CONV_TAPS * 4);
            it.ffn_post_conv = reserve(&total_bytes, @as(usize, HIDDEN_SIZE) * CONV_TAPS * 4);
            if (glob) {
                it.k_conv_proj = reserve(&total_bytes, @as(usize, DYN_CONV_DIM) * @as(usize, HIDDEN_SIZE) * 2);
                it.v_conv_proj = reserve(&total_bytes, @as(usize, DYN_CONV_DIM) * @as(usize, HIDDEN_SIZE) * 2);
            }
            it.q_clip = reserve(&total_bytes, @as(usize, Q_DIM) * 4);
            it.rel_clip = reserve(&total_bytes, @as(usize, REL_DIM) * 4);
            it.rel_bias = reserve(&total_bytes, @as(usize, REL_EXTENT) * @as(usize, D_REL) * 2);
            it.router_w = reserve(&total_bytes, @as(usize, NUM_EXPERTS) * @as(usize, HIDDEN_SIZE) * 2);
            it.router_b = reserve(&total_bytes, @as(usize, NUM_EXPERTS) * 4);
            l_items[li] = it;
        }

        const small_buf = try self.allocWeightBuf(total_bytes);

        const uploadF32 = struct {
            fn f(a: std.mem.Allocator, ctx: *gpu.Context, g: *gguf.GgufFile, dst: Buffer, it: SmallItem, name: []const u8) !BufferRef {
                const ti = g.getTensor(name) orelse return error.MissingTensor;
                const vals = try g.readTensorAsF32(a, ti);
                defer a.free(vals);
                if (vals.len * 4 != it.bytes) return error.InvalidTensorShape;
                try ctx.upload(dst, it.off, std.mem.sliceAsBytes(vals));
                return dst.view(it.off);
            }
        }.f;

        const uploadF16 = struct {
            fn f(a: std.mem.Allocator, ctx: *gpu.Context, g: *gguf.GgufFile, dst: Buffer, it: SmallItem, name: []const u8) !BufferRef {
                const ti = g.getTensor(name) orelse return error.MissingTensor;
                const vals = try g.readTensorAsF16(a, ti);
                defer a.free(vals);
                if (vals.len * 2 != it.bytes) return error.InvalidTensorShape;
                try ctx.upload(dst, it.off, std.mem.sliceAsBytes(vals));
                return dst.view(it.off);
            }
        }.f;

        self.token_embd_norm = try uploadF32(self.a, self.ctx, gf, small_buf, emb_norm_it, "token_embd_norm.weight");
        self.output_res_query = try uploadF32(self.a, self.ctx, gf, small_buf, out_rq_it, "output_res_query.weight");
        self.output_norm = try uploadF32(self.a, self.ctx, gf, small_buf, out_norm_it, "output_norm.weight");

        var nbuf: [128]u8 = undefined;
        const msg_slab = try self.a.alloc(f32, LOOP_CORE_LAYERS * 4 * @as(usize, HIDDEN_SIZE));
        defer self.a.free(msg_slab);
        const role_names = [4][]const u8{ "q", "k", "v", "ffn" };
        for (0..LOOP_CORE_LAYERS) |ci| {
            const li = LOOP_START + ci;
            const mq_name = std.fmt.bufPrint(&nbuf, "blk.{d}.loop_msg_query.weight", .{li}) catch unreachable;
            const mq_ti = gf.getTensor(mq_name) orelse return error.MissingTensor;
            const mq_vals = try gf.readTensorAsF32(self.a, mq_ti);
            defer self.a.free(mq_vals);
            const expected_mq: usize = 4 * @as(usize, HIDDEN_SIZE);
            if (mq_vals.len != expected_mq) return error.InvalidTensorShape;
            @memcpy(msg_slab[ci * expected_mq ..][0..expected_mq], mq_vals);

            for (0..4) |ri| {
                const rn = role_names[ri];
                self.loop_ctrls[ci][ri] = .{
                    .down = try uploadF16(self.a, self.ctx, gf, small_buf, ctrl_items[ci][ri].down, std.fmt.bufPrint(&nbuf, "blk.{d}.loop_{s}_ctrl_down.weight", .{ li, rn }) catch unreachable),
                    .forget = try uploadF16(self.a, self.ctx, gf, small_buf, ctrl_items[ci][ri].forget, std.fmt.bufPrint(&nbuf, "blk.{d}.loop_{s}_ctrl_forget.weight", .{ li, rn }) catch unreachable),
                    .gain = try uploadF16(self.a, self.ctx, gf, small_buf, ctrl_items[ci][ri].gain, std.fmt.bufPrint(&nbuf, "blk.{d}.loop_{s}_ctrl_gain.weight", .{ li, rn }) catch unreachable),
                };
            }
        }
        try self.ctx.upload(small_buf, all_msg_it.off, std.mem.sliceAsBytes(msg_slab));
        self.all_loop_msg_queries = small_buf.view(all_msg_it.off);

        for (0..NUM_LAYERS) |li| {
            const glob = isGlobalLayer(li);
            const it = l_items[li];
            const lw = &self.layers[li];

            if (li >= 1) {
                const nm = std.fmt.bufPrint(&nbuf, "blk.{d}.attn_res_query.weight", .{li}) catch unreachable;
                lw.attn_res_query = try uploadF32(self.a, self.ctx, gf, small_buf, it.attn_rq, nm);
            }
            lw.ffn_res_query = try uploadF32(self.a, self.ctx, gf, small_buf, it.ffn_rq, std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_res_query.weight", .{li}) catch unreachable);

            if (glob) {
                const q_it = SmallItem{ .off = it.qkv_norms.off, .bytes = h_f32 };
                const k_it = SmallItem{ .off = it.qkv_norms.off + h_f32, .bytes = h_f32 };
                const v_it = SmallItem{ .off = it.qkv_norms.off + 2 * h_f32, .bytes = h_f32 };
                lw.q_inp_norm = try uploadF32(self.a, self.ctx, gf, small_buf, q_it, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q_inp_norm.weight", .{li}) catch unreachable);
                lw.k_inp_norm = try uploadF32(self.a, self.ctx, gf, small_buf, k_it, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k_inp_norm.weight", .{li}) catch unreachable);
                lw.v_inp_norm = try uploadF32(self.a, self.ctx, gf, small_buf, v_it, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v_inp_norm.weight", .{li}) catch unreachable);
            } else {
                const norm_ref = try uploadF32(self.a, self.ctx, gf, small_buf, it.qkv_norms, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_norm.weight", .{li}) catch unreachable);
                lw.q_inp_norm = norm_ref;
                lw.k_inp_norm = norm_ref;
                lw.v_inp_norm = norm_ref;
            }
            lw.ffn_norm = try uploadF32(self.a, self.ctx, gf, small_buf, it.ffn_norm, std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_norm.weight", .{li}) catch unreachable);

            lw.attn_k_conv = try uploadF32(self.a, self.ctx, gf, small_buf, it.k_conv, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k_conv.weight", .{li}) catch unreachable);
            lw.attn_v_conv = try uploadF32(self.a, self.ctx, gf, small_buf, it.v_conv, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v_conv.weight", .{li}) catch unreachable);
            lw.attn_post_conv = try uploadF32(self.a, self.ctx, gf, small_buf, it.attn_post_conv, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_post_conv.weight", .{li}) catch unreachable);
            lw.ffn_post_conv = try uploadF32(self.a, self.ctx, gf, small_buf, it.ffn_post_conv, std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_post_conv.weight", .{li}) catch unreachable);

            if (glob) {
                lw.k_conv_proj = try uploadF16(self.a, self.ctx, gf, small_buf, it.k_conv_proj, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k_conv_proj.weight", .{li}) catch unreachable);
                lw.v_conv_proj = try uploadF16(self.a, self.ctx, gf, small_buf, it.v_conv_proj, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v_conv_proj.weight", .{li}) catch unreachable);
            }

            lw.attn_q_clip = try uploadF32(self.a, self.ctx, gf, small_buf, it.q_clip, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q_clip.weight", .{li}) catch unreachable);
            lw.attn_rel_clip = try uploadF32(self.a, self.ctx, gf, small_buf, it.rel_clip, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_rel_clip.weight", .{li}) catch unreachable);
            lw.attn_rel_bias = try uploadF16(self.a, self.ctx, gf, small_buf, it.rel_bias, std.fmt.bufPrint(&nbuf, "blk.{d}.attn_rel_bias.weight", .{li}) catch unreachable);
            lw.router_w = try uploadF16(self.a, self.ctx, gf, small_buf, it.router_w, std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_inp.weight", .{li}) catch unreachable);
            lw.router_bias = try uploadF32(self.a, self.ctx, gf, small_buf, it.router_b, std.fmt.bufPrint(&nbuf, "blk.{d}.exp_probs_b.bias", .{li}) catch unreachable);
        }
    }
};

fn validateMetadata(gf: *const gguf.GgufFile) !void {
    const arch = gf.getString("general.architecture") orelse return error.UnsupportedArchitecture;
    if (!std.mem.eql(u8, arch, "inkling2_loop")) return error.UnsupportedArchitecture;

    if ((gf.getU32("inkling2_loop.block_count") orelse 0) != NUM_LAYERS) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.embedding_length") orelse 0) != HIDDEN_SIZE) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.expert_count") orelse 0) != NUM_EXPERTS) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.expert_used_count") orelse 0) != TOP_K) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.expert_feed_forward_length") orelse 0) != FFN_INTERMEDIATE) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.loop.start") orelse 0) != LOOP_START) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.loop.end") orelse 0) != LOOP_END) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.loop.count") orelse 0) != LOOP_COUNT) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.loop.gate_rank") orelse 0) != GATE_RANK) return error.InvalidConfig;
    if (gf.getBool("inkling2_loop.loop.varying") orelse false) return error.UnsupportedArchitecture;

    if (gf.getBoolArray("inkling2_loop.attention.sliding_window_pattern")) |pat| {
        if (pat.len != NUM_LAYERS) return error.InvalidConfig;
        for (pat, 0..) |is_sliding, i| {
            if (is_sliding == isGlobalLayer(i)) return error.InvalidConfig;
        }
    }
}

fn requireTensor(gf: *const gguf.GgufFile, name: []const u8) !gguf.TensorInfo {
    return gf.getTensor(name) orelse error.MissingTensor;
}

fn packSpecFromGguf(a: std.mem.Allocator, gf: *gguf.GgufFile, sp: PackSpec, dst: []u8) !void {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    var b3: [128]u8 = undefined;
    const is_qk3 = (sp.format == gguf.FORMAT_QK3_128);

    switch (sp.kind) {
        .token_embd => {
            const t = try requireTensor(gf, "token_embd.weight");
            try gf.packTensorToQk4_256(a, t, dst);
        },
        .output => {
            const t = try requireTensor(gf, "output.weight");
            if (is_qk3) try gf.packTensorToQk3_128(a, t, dst) else try gf.packTensorToQk4_256(a, t, dst);
        },
        .layer_qgrs => {
            const li = sp.layer;
            const t_q = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.attn_q.weight", .{li}) catch unreachable);
            const t_g = try requireTensor(gf, std.fmt.bufPrint(&b1, "blk.{d}.attn_gate.weight", .{li}) catch unreachable);
            const t_r = try requireTensor(gf, std.fmt.bufPrint(&b2, "blk.{d}.attn_rel.weight", .{li}) catch unreachable);
            const t_s = try requireTensor(gf, std.fmt.bufPrint(&b3, "blk.{d}.attn_sink_proj.weight", .{li}) catch unreachable);
            if (is_qk3) try gf.packFusedToQk3_128(a, &.{ t_q, t_g, t_r, t_s }, dst) else try gf.packFusedToQk4_256(a, &.{ t_q, t_g, t_r, t_s }, dst);
        },
        .layer_kv => {
            const li = sp.layer;
            const t_k = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.attn_k.weight", .{li}) catch unreachable);
            const t_v = try requireTensor(gf, std.fmt.bufPrint(&b1, "blk.{d}.attn_v.weight", .{li}) catch unreachable);
            if (is_qk3) try gf.packFusedToQk3_128(a, &.{ t_k, t_v }, dst) else try gf.packFusedToQk4_256(a, &.{ t_k, t_v }, dst);
        },
        .layer_o => {
            const t = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.attn_output.weight", .{sp.layer}) catch unreachable);
            if (is_qk3) try gf.packTensorToQk3_128(a, t, dst) else try gf.packTensorToQk4_256(a, t, dst);
        },
        .layer_gu_exps => {
            const t = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.ffn_gate_up_exps.weight", .{sp.layer}) catch unreachable);
            if (is_qk3) try gf.packTensorToQk3_128(a, t, dst) else try gf.packTensorToQk4_256(a, t, dst);
        },
        .layer_down_exps => {
            const t = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.ffn_down_exps.weight", .{sp.layer}) catch unreachable);
            if (is_qk3) try gf.packTensorToQk3_128(a, t, dst) else try gf.packTensorToQk4_128(a, t, dst);
        },
    }
}

const Pipelines = struct {
    ctx: *gpu.Context,
    embed_norm: Pipeline = .{},
    attn_res: Pipeline = .{},
    loop_messages: Pipeline = .{},
    loop_norm_pair: Pipeline = .{},
    loop_norm_pair_qkv_f32: ?Pipeline = null,
    loop_norm_pair_f16: ?Pipeline = null,
    loop_norm_pair_qkv_f16: ?Pipeline = null,
    loop_ctrl_down: Pipeline = .{},
    loop_ctrl_apply: Pipeline = .{},
    loop_blend_rms_norm: ?Pipeline = null,
    loop_ctrl_up_blend_wmma: ?Pipeline = null,
    loop_ctrl_up_blend_wmma_k64_v4: ?Pipeline = null,
    loop_ctrl_up_blend_qkv_k64_v4: ?Pipeline = null,
    short_conv: Pipeline = .{},
    short_conv_prefill: ?Pipeline = null,
    short_conv_attn_partial: Pipeline = .{},
    short_conv_attn_partial_prefill: ?Pipeline = null,
    short_conv_mlp_partial: Pipeline = .{},
    short_conv_mlp_partial_prefill: ?Pipeline = null,
    short_conv_hist_update: ?Pipeline = null,
    attn_prep: Pipeline = .{},
    attn_prep_prefill: ?Pipeline = null,
    attn: Pipeline = .{},
    attn_decode: Pipeline = .{},
    attn_decode_multi: ?Pipeline = null,
    attn_decode_reduce: Pipeline = .{},
    attn_prefill_wmma: ?Pipeline = null,
    attn_prefill_wmma_v4: ?Pipeline = null,
    attn_prefill_wmma_bn64: ?Pipeline = null,
    attn_prefill_wmma_bm64: ?Pipeline = null,
    router_logits: Pipeline = .{},
    router_topk: Pipeline = .{},
    moe_gu_situ: ?Pipeline = null,
    moe_down_combine: ?Pipeline = null,
    moe_bucket_build: ?Pipeline = null,
    moe_bucket_build_tiled: ?Pipeline = null,
    moe_bucket_par_hist: ?Pipeline = null,
    moe_bucket_par_prefix: ?Pipeline = null,
    moe_bucket_par_scatter: ?Pipeline = null,
    moe_bucket_par_scatter_meta: ?Pipeline = null,
    moe_bucket_gemv_gu_situ: ?Pipeline = null,
    moe_bucket_gemv_gu_situ_m4: ?Pipeline = null,
    moe_bucket_gemv_gu_situ_f16_m4: ?Pipeline = null,
    moe_bucket_gemv_down: ?Pipeline = null,
    moe_bucket_gemv_down_f16_m4: ?Pipeline = null,
    moe_bucket_gemv_down_f16_in_m4: ?Pipeline = null,
    moe_bucket_gemv_down_atomic: ?Pipeline = null,
    moe_wmma_gu: ?Pipeline = null,
    moe_wmma_32x64_gu: ?Pipeline = null,
    moe_wmma_64x64_gu: ?Pipeline = null,
    moe_wmma_64x64_gu_situ_f16: ?Pipeline = null,
    moe_wmma_64x64_gu_situ_f16_k64: ?Pipeline = null,
    moe_wmma_64x64_gu_situ_f16_k64_v4: ?Pipeline = null,
    moe_wmma_128x64_gu: ?Pipeline = null,
    moe_wmma_128x64_gu_situ_f16: ?Pipeline = null,
    moe_wmma_128x64_gu_situ_f16_k32_v4: ?Pipeline = null,
    moe_wmma_128x128_gu_situ_f16_k32_v4: ?Pipeline = null,
    situ_to_f16: ?Pipeline = null,
    situ_f32: ?Pipeline = null,
    moe_wmma_down: ?Pipeline = null,
    moe_wmma_32x64_down: ?Pipeline = null,
    moe_wmma_64x64_down: ?Pipeline = null,
    moe_wmma_64x128_down: ?Pipeline = null,
    moe_wmma_64x128_down_f16: ?Pipeline = null,
    moe_wmma_64x128_down_f16_k64: ?Pipeline = null,
    moe_wmma_64x128_down_f16_k64_v4: ?Pipeline = null,
    moe_wmma_64x128_down_atomic: ?Pipeline = null,
    moe_wmma_128x64_down: ?Pipeline = null,
    moe_wmma_128x128_down_f16_k32_v4: ?Pipeline = null,
    moe_wmma_128x256_down_f16_k32_v4: ?Pipeline = null,
    moe_unbucket_combine: ?Pipeline = null,
    moe_unbucket_combine_f16: ?Pipeline = null,
    softcap: Pipeline = .{},

    fwht128: ?Pipeline = null,
    gemv_qk3: ?Pipeline = null,
    gemm_wmma_qk3: ?Pipeline = null,
    moe_gu_situ_qk3: ?Pipeline = null,
    moe_down_combine_qk3: ?Pipeline = null,
    moe_wmma_gu_qk3: ?Pipeline = null,
    moe_wmma_down_qk3: ?Pipeline = null,

    gemv_qk4: ?Pipeline = null,
    gemv_qk4_row2: ?Pipeline = null,
    gemm_qk4_m8: ?Pipeline = null,
    gemm_qk4_m8_burst: ?Pipeline = null,
    gemm_wmma_qk4_m16: ?Pipeline = null,
    gemm_wmma_qk4_m16_v4: ?Pipeline = null,
    splitk_reduce: ?Pipeline = null,
    gemm_wmma_qk4: ?Pipeline = null,
    gemm_wmma_64x64_qk4_256: ?Pipeline = null,
    gemm_wmma_128x64_qk4_256: ?Pipeline = null,
    gemm_wmma_128x64_qk4_256_k64: ?Pipeline = null,
    gemm_wmma_128x64_qk4_256_k64_v4: ?Pipeline = null,
    gemm_wmma_128x128_qk4_256_k32_v4: ?Pipeline = null,
    gemm_wmma_64x64_qk4_128: ?Pipeline = null,
    gemv_f16: Pipeline = .{},
    gemm_simd_f16: Pipeline = .{},
    gemm_wmma_f16_nt: ?Pipeline = null,
    gemm_wmma_64x64_f16_nt: ?Pipeline = null,
    gemm_wmma_64x64_f16_nt_k64: ?Pipeline = null,
    gemm_wmma_64x64_f16_nt_k64_v4: ?Pipeline = null,
    rms_norm_f32: Pipeline = .{},
    rms_norm_wave: ?Pipeline = null,
    rms_norm_f16_inout: ?Pipeline = null,
    f32_to_f16: Pipeline = .{},
    argmax_stage0: Pipeline = .{},
    argmax_stage1: Pipeline = .{},
    copy_rows_f32: Pipeline = .{},
    zero_u32: Pipeline = .{},

    fn create(a: std.mem.Allocator, ctx: *gpu.Context, spv_words: []const u32, name: []const u8, wave32: bool) !Pipeline {
        defer a.free(spv_words);
        return try ctx.createPipeline(spv_words, name, wave32);
    }

    fn tryCreate(a: std.mem.Allocator, ctx: *gpu.Context, spv_words: []const u32, name: []const u8, wave32: bool) ?Pipeline {
        defer a.free(spv_words);
        return ctx.createPipeline(spv_words, name, wave32) catch null;
    }

    fn compile(a: std.mem.Allocator, ctx: *gpu.Context, want_wmma: bool, use_tfq3: bool) !Pipelines {
        var p = Pipelines{ .ctx = ctx };
        errdefer p.deinit();

        p.embed_norm = try create(a, ctx, try kink2.buildInk2EmbedNorm(a), "ink2_embed_norm", false);
        p.attn_res = try create(a, ctx, try kink2.buildInk2AttnRes(a), "ink2_attn_res", false);
        p.loop_messages = try create(a, ctx, try kink2.buildInk2LoopMessages(a), "ink2_loop_messages", false);
        p.loop_norm_pair = try create(a, ctx, try kink2.buildInk2LoopNormPair(a), "ink2_loop_norm_pair", false);
        p.loop_norm_pair_qkv_f32 = tryCreate(a, ctx, try kink2.buildInk2LoopNormPairQkvF32(a), "ink2_loop_norm_qkv_f32", false);
        p.loop_ctrl_down = try create(a, ctx, try kink2.buildInk2LoopCtrlDown(a), "ink2_loop_ctrl_down", true);
        p.loop_ctrl_apply = try create(a, ctx, try kink2.buildInk2LoopCtrlApply(a), "ink2_loop_ctrl_apply", true);
        p.short_conv = try create(a, ctx, try kink2.buildInk2ShortConv(a), "ink2_short_conv", false);
        p.short_conv_prefill = tryCreate(a, ctx, try kink2.buildInk2ShortConvPrefill(a), "ink2_short_conv_prefill", false);
        p.short_conv_attn_partial = try create(a, ctx, try kink2.buildInk2ShortConvAttnPartial(a), "ink2_conv_attn_part", false);
        p.short_conv_attn_partial_prefill = tryCreate(a, ctx, try kink2.buildInk2ShortConvAttnPartialPrefill(a), "ink2_conv_attn_part_prefill", false);
        p.short_conv_mlp_partial = try create(a, ctx, try kink2.buildInk2ShortConvMlpPartial(a), "ink2_conv_mlp_part", false);
        p.short_conv_mlp_partial_prefill = tryCreate(a, ctx, try kink2.buildInk2ShortConvMlpPartialPrefill(a), "ink2_conv_mlp_part_prefill", false);
        p.short_conv_hist_update = tryCreate(a, ctx, try kink2.buildInk2ShortConvHistUpdate(a), "ink2_conv_hist_update", false);
        p.attn_prep = try create(a, ctx, try kink2.buildInk2AttnPrep(a), "ink2_attn_prep", true);
        p.attn_prep_prefill = tryCreate(a, ctx, try kink2.buildInk2AttnPrepPrefill(a), "ink2_attn_prep_prefill", true);
        p.attn = try create(a, ctx, try kink2.buildInk2Attn(a), "ink2_attn", true);
        p.attn_decode = try create(a, ctx, try kink2.buildInk2AttnDecode(a), "ink2_attn_decode", true);
        p.attn_decode_multi = tryCreate(a, ctx, try kink2.buildInk2AttnDecodeMulti(a), "ink2_attn_decode_multi", true);
        p.attn_decode_reduce = try create(a, ctx, try kink2.buildInk2AttnDecodeReduce(a), "ink2_attn_decode_reduce", false);
        p.router_logits = try create(a, ctx, try kink2.buildInk2RouterLogits(a), "ink2_router_logits", true);
        p.router_topk = try create(a, ctx, try kink2.buildInk2RouterTopK(a), "ink2_router_topk", false);
        p.softcap = try create(a, ctx, try kink2.buildInk2Softcap(a), "ink2_softcap", false);

        p.gemv_f16 = try create(a, ctx, try kmath.buildGemvF16(a), "gemv_f16", true);
        p.gemm_simd_f16 = try create(a, ctx, try kmath.buildGemmSimdF16(a), "gemm_simd_f16", false);
        p.rms_norm_f32 = try create(a, ctx, try kops.buildRmsNorm(a, .f32), "rms_norm_f32", false);
        p.rms_norm_wave = tryCreate(a, ctx, try kops.buildRmsNormWave(a, .f32), "ink2_rms_norm_wave", false);
        p.rms_norm_f16_inout = tryCreate(a, ctx, try kink2.buildInk2RmsNormF16InOut(a), "ink2_rms_norm_f16_inout", true);
        p.f32_to_f16 = try create(a, ctx, try kops.buildF32ToF16(a), "f32_to_f16", false);
        p.argmax_stage0 = try create(a, ctx, try kink2.buildInk2ArgmaxStage0(a), "ink2_argmax_stage0", false);
        p.argmax_stage1 = try create(a, ctx, try kink2.buildInk2ArgmaxStage1(a), "ink2_argmax_stage1", false);
        p.copy_rows_f32 = try create(a, ctx, try buildCopyRowsF32(a), "ink2_copy_rows", false);
        p.zero_u32 = try create(a, ctx, try buildZeroU32(a), "ink2_zero_u32", false);

        if (use_tfq3) {
            p.fwht128 = try create(a, ctx, try kink2.buildInk2Fwht128(a), "ink2_fwht128", true);
            p.gemv_qk3 = try create(a, ctx, try kink2.buildInk2GemvQk3_128(a), "ink2_gemv_qk3", true);
            p.moe_gu_situ_qk3 = try create(a, ctx, try kink2.buildInk2MoeGuSituQk3_128(a), "ink2_moe_gu_qk3", true);
            p.moe_down_combine_qk3 = try create(a, ctx, try kink2.buildInk2MoeDownCombineQk3_128(a), "ink2_moe_dn_qk3", true);
        } else {
            const mall_stream = if (os.getEnv("VULKAN_TF_MALL_STREAM")) |ev|
                std.mem.eql(u8, ev, "1") or std.ascii.eqlIgnoreCase(ev, "true")
            else
                false;
            p.moe_gu_situ = try create(
                a,
                ctx,
                if (mall_stream) try kink2.buildInk2MoeGuSituQk4Nt(a) else try kink2.buildInk2MoeGuSituQk4(a),
                if (mall_stream) "ink2_moe_gu_situ_nt" else "ink2_moe_gu_situ",
                true,
            );
            p.moe_down_combine = try create(
                a,
                ctx,
                if (mall_stream) try kink2.buildInk2MoeDownCombineQk4_128Nt(a) else try kink2.buildInk2MoeDownCombineQk4_128(a),
                if (mall_stream) "ink2_moe_down_comb_nt" else "ink2_moe_down_comb",
                true,
            );
            p.gemv_qk4 = try create(
                a,
                ctx,
                if (mall_stream) try kpack.buildGemvQk4Nt(a) else try kpack.buildGemvQk4(a),
                if (mall_stream) "gemv_qk4_nt" else "gemv_qk4",
                true,
            );
            p.gemv_qk4_row2 = tryCreate(
                a,
                ctx,
                if (mall_stream) try kpack.buildGemvQk4Row2Nt(a) else try kpack.buildGemvQk4Row2(a),
                if (mall_stream) "ink2_gemv_qk4_row2_nt" else "ink2_gemv_qk4_row2",
                true,
            );
            p.gemm_qk4_m8 = try create(a, ctx, try kpack.buildGemmQk4M8(a), "gemm_qk4_m8", true);
            p.gemm_qk4_m8_burst = tryCreate(a, ctx, try kprefill.buildInk2GemmQk4M8Burst(a), "ink2_gemm_qk4_m8_burst", true);
            p.moe_bucket_build_tiled = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketBuildTiled(a), "ink2_moe_bucket_tiled", false);
            p.moe_bucket_par_hist = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketParHist(a), "ink2_moe_bucket_par_hist", false);
            p.moe_bucket_par_prefix = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketParPrefix(a), "ink2_moe_bucket_par_prefix", false);
            p.moe_bucket_par_scatter = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketParScatter(a), "ink2_moe_bucket_par_scatter", false);
            p.moe_bucket_par_scatter_meta = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketParScatterMeta(a), "ink2_moe_bucket_par_scatter_meta", false);
            p.moe_bucket_gemv_gu_situ = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvGuSitu(a), "ink2_moe_bucket_gemv_gu", true);
            p.moe_bucket_gemv_gu_situ_m4 = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvGuSituM4(a), "ink2_moe_bgemv_gu_m4", true);
            p.moe_bucket_gemv_gu_situ_f16_m4 = tryCreate(
                a,
                ctx,
                if (mall_stream) try km4.buildInk2MoeBucketGemvGuSituF16M4Nt(a) else try km4.buildInk2MoeBucketGemvGuSituF16M4(a),
                if (mall_stream) "ink2_moe_bgemv_gu_f16_m4_nt" else "ink2_moe_bgemv_gu_f16_m4",
                true,
            );
            p.moe_bucket_gemv_down = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvDown(a), "ink2_moe_bucket_gemv_dn", true);
            p.moe_bucket_gemv_down_f16_m4 = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvDownF16M4(a), "ink2_moe_bgemv_dn_f16_m4", true);
            p.moe_bucket_gemv_down_f16_in_m4 = tryCreate(
                a,
                ctx,
                if (mall_stream) try km4.buildInk2MoeBucketGemvDownF16InM4Nt(a) else try km4.buildInk2MoeBucketGemvDownF16InM4(a),
                if (mall_stream) "ink2_moe_bgemv_dn_f16_in_m4_nt" else "ink2_moe_bgemv_dn_f16_in_m4",
                true,
            );
            if (ctx.caps.has_atomic_float32_add) {
                p.moe_bucket_gemv_down_atomic = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvDownAtomic(a), "ink2_moe_bgemv_dn_at", true);
            }
            p.moe_unbucket_combine = try create(a, ctx, try kink2.buildInk2MoeUnbucketCombine(a), "ink2_moe_unbucket", false);
            p.moe_unbucket_combine_f16 = tryCreate(a, ctx, try kink2.buildInk2MoeUnbucketCombineF16(a), "ink2_moe_unbucket_f16", false);
        }

        if (want_wmma and ctx.caps.has_wmma_fp16_f32) {
            p.attn_prefill_wmma = tryCreate(a, ctx, try kink2.buildInk2AttnPrefillWmma(a), "ink2_attn_prefill_wmma", true);
            p.attn_prefill_wmma_v4 = tryCreate(a, ctx, try kink2.buildInk2AttnPrefillWmmaV4(a), "ink2_attn_prefill_v4", true);
            p.attn_prefill_wmma_bn64 = tryCreate(a, ctx, try kink2.buildInk2AttnPrefillWmmaBn64(a), "ink2_attn_prefill_bn64", true);
            p.attn_prefill_wmma_bm64 = tryCreate(a, ctx, try kink2.buildInk2AttnPrefillWmmaBm64(a), "ink2_attn_prefill_bm64", true);
            p.gemm_wmma_f16_nt = tryCreate(a, ctx, try kpack.buildGemmWmmaF16DoubleBuf(a), "gemm_wmma_f16_db", true) orelse
                tryCreate(a, ctx, try kmath.buildGemmWmmaF16NT(a), "gemm_wmma_f16_nt", true);
            if (p.gemm_wmma_f16_nt != null) {
                p.loop_norm_pair_f16 = try create(a, ctx, try kink2.buildInk2LoopNormPairF16(a), "ink2_loop_norm_pair_f16", false);
                p.loop_norm_pair_qkv_f16 = tryCreate(a, ctx, try kink2.buildInk2LoopNormPairQkvF16(a), "ink2_loop_norm_qkv_f16", false);
                p.loop_blend_rms_norm = try create(a, ctx, try kink2.buildInk2LoopBlendRmsNorm(a), "ink2_loop_blend_rms", false);
                p.loop_ctrl_up_blend_wmma = tryCreate(a, ctx, try kprefill.buildInk2LoopCtrlUpBlendWmma(a), "ink2_loop_ctrl_up_wmma", true);
                p.loop_ctrl_up_blend_wmma_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2LoopCtrlUpBlendWmmaK64V4(a), "ink2_loop_ctrl_up_k64_v4", true);
                p.loop_ctrl_up_blend_qkv_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2LoopCtrlUpBlendQkvWmmaK64V4(a), "ink2_loop_ctrl_up_qkv_k64_v4", true);
            }

            if (use_tfq3) {
                p.gemm_wmma_qk3 = tryCreate(a, ctx, try kink2.buildInk2GemmWmmaQk3_128(a), "ink2_wmma_qk3", true);
                if (p.gemm_wmma_qk3 != null) {
                    p.splitk_reduce = try create(a, ctx, try kpack.buildSplitKReduce(a), "splitk_reduce", false);
                }
                p.moe_wmma_gu_qk3 = tryCreate(a, ctx, try kink2.buildInk2MoeWmmaGuQk3_128(a), "ink2_moe_wmma_gu_qk3", true);
                p.moe_wmma_down_qk3 = tryCreate(a, ctx, try kink2.buildInk2MoeWmmaDownQk3_128(a), "ink2_moe_wmma_dn_qk3", true);
                if (p.moe_wmma_gu_qk3 != null and p.moe_wmma_down_qk3 != null) {
                    p.moe_bucket_build = try create(a, ctx, try kink2.buildInk2MoeBucketBuild(a), "ink2_moe_bucket", false);
                    p.situ_f32 = try create(a, ctx, try buildSituF32(a), "ink2_situ_f32", false);
                    p.moe_unbucket_combine = try create(a, ctx, try kink2.buildInk2MoeUnbucketCombine(a), "ink2_moe_unbucket", false);
                }
            } else {
                p.gemm_wmma_qk4_m16 = tryCreate(a, ctx, try kpack.buildGemmWmmaQk4M16(a), "gemm_wmma_qk4_m16", true);
                p.gemm_wmma_qk4_m16_v4 = tryCreate(a, ctx, try kpack.buildGemmWmmaQk4M16V4(a), "gemm_wmma_qk4_m16_v4", true);
                if (p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null) {
                    p.splitk_reduce = try create(a, ctx, try kpack.buildSplitKReduce(a), "splitk_reduce", false);
                }
                p.gemm_wmma_qk4 = tryCreate(a, ctx, try kpack.buildGemmWmmaQk4(a), "gemm_wmma_qk4", true);
                p.gemm_wmma_64x64_qk4_256 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64Qk4_256(a), "ink2_wmma_64x64_qk4_256", true);
                p.gemm_wmma_128x64_qk4_256 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma128x64Qk4_256(a), "ink2_wmma_128x64_qk4_256", true);
                p.gemm_wmma_128x64_qk4_256_k64 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma128x64Qk4_256K64(a), "ink2_wmma_128x64_k64", true);
                p.gemm_wmma_128x64_qk4_256_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma128x64Qk4_256K64V4(a), "ink2_wmma_128x64_k64_v4", true);
                p.gemm_wmma_128x128_qk4_256_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma128x128Qk4_256K32V4(a), "ink2_wmma_128x128_k32_v4", true);
                p.gemm_wmma_64x64_qk4_128 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64Qk4_128(a), "ink2_wmma_64x64_qk4_128", true);
                p.gemm_wmma_64x64_f16_nt = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64F16Nt(a), "ink2_wmma_64x64_f16_nt", true);
                p.gemm_wmma_64x64_f16_nt_k64 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64F16NtK64(a), "ink2_wmma_64x64_f16_k64", true);
                p.gemm_wmma_64x64_f16_nt_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64F16NtK64V4(a), "ink2_wmma_64x64_f16_k64_v4", true);
                if (p.splitk_reduce == null and (p.gemm_wmma_64x64_f16_nt != null or p.gemm_wmma_64x64_f16_nt_k64 != null or p.gemm_wmma_64x64_f16_nt_k64_v4 != null)) {
                    p.splitk_reduce = try create(a, ctx, try kpack.buildSplitKReduce(a), "splitk_reduce", false);
                }
                p.moe_wmma_gu = tryCreate(a, ctx, try kink2.buildInk2MoeWmmaGuQk4(a), "ink2_moe_wmma_gu", true);
                p.moe_wmma_down = tryCreate(a, ctx, try kink2.buildInk2MoeWmmaDownQk4_128(a), "ink2_moe_wmma_down", true);
                p.moe_wmma_32x64_gu = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma32x64GuQk4(a), "ink2_moe_32x64_gu", true);
                p.moe_wmma_64x64_gu = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64GuQk4(a), "ink2_moe_64x64_gu", true);
                p.moe_wmma_64x64_gu_situ_f16 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64GuSituF16(a), "ink2_moe_64x64_gu_situ_f16", true);
                p.moe_wmma_64x64_gu_situ_f16_k64 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64GuSituF16K64(a), "ink2_moe_64x64_gu_k64", true);
                p.moe_wmma_64x64_gu_situ_f16_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64GuSituF16K64V4(a), "ink2_moe_64x64_gu_k64_v4", true);
                p.moe_wmma_128x64_gu = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x64GuQk4(a), "ink2_moe_128x64_gu", true);
                p.moe_wmma_128x64_gu_situ_f16 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x64GuSituF16(a), "ink2_moe_128x64_gu_situ_f16", true);
                p.moe_wmma_128x64_gu_situ_f16_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x64GuSituF16K32V4(a), "ink2_moe_128x64_gu_k32_v4", true);
                p.moe_wmma_128x128_gu_situ_f16_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x128GuSituF16K32V4(a), "ink2_moe_128x128_gu_k32_v4", true);
                p.moe_wmma_32x64_down = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma32x64DownQk4(a), "ink2_moe_32x64_down", true);
                p.moe_wmma_64x64_down = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64DownQk4(a), "ink2_moe_64x64_down", true);
                p.moe_wmma_64x128_down = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4(a), "ink2_moe_64x128_down", true);
                p.moe_wmma_64x128_down_f16 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4F16(a), "ink2_moe_64x128_dn_f16", true);
                p.moe_wmma_64x128_down_f16_k64 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4F16K64(a), "ink2_moe_64x128_dn_k64", true);
                p.moe_wmma_64x128_down_f16_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4F16K64V4(a), "ink2_moe_64x128_dn_k64_v4", true);
                if (ctx.caps.has_atomic_float32_add) {
                    p.moe_wmma_64x128_down_atomic = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4Atomic(a), "ink2_moe_64x128_dn_at", true);
                }
                p.moe_wmma_128x64_down = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x64DownQk4(a), "ink2_moe_128x64_down", true);
                p.moe_wmma_128x128_down_f16_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x128DownQk4F16K32V4(a), "ink2_moe_128x128_dn_k32_v4", true);
                p.moe_wmma_128x256_down_f16_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x256DownQk4F16K32V4(a), "ink2_moe_128x256_dn_k32_v4", true);
                if (p.moe_wmma_gu != null and p.moe_wmma_down != null) {
                    p.moe_bucket_build = try create(a, ctx, try kink2.buildInk2MoeBucketBuild(a), "ink2_moe_bucket", false);
                    p.situ_to_f16 = try create(a, ctx, try kink2.buildInk2SituToF16(a), "ink2_situ_f16", false);
                }
            }
        }

        return p;
    }

    fn deinit(self: *Pipelines) void {
        self.ctx.destroyPipeline(self.embed_norm);
        self.ctx.destroyPipeline(self.attn_res);
        self.ctx.destroyPipeline(self.loop_messages);
        self.ctx.destroyPipeline(self.loop_norm_pair);
        if (self.loop_norm_pair_qkv_f32) |x| self.ctx.destroyPipeline(x);
        if (self.loop_norm_pair_f16) |x| self.ctx.destroyPipeline(x);
        if (self.loop_norm_pair_qkv_f16) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.loop_ctrl_down);
        self.ctx.destroyPipeline(self.loop_ctrl_apply);
        if (self.loop_blend_rms_norm) |x| self.ctx.destroyPipeline(x);
        if (self.loop_ctrl_up_blend_wmma) |x| self.ctx.destroyPipeline(x);
        if (self.loop_ctrl_up_blend_wmma_k64_v4) |x| self.ctx.destroyPipeline(x);
        if (self.loop_ctrl_up_blend_qkv_k64_v4) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.short_conv);
        if (self.short_conv_prefill) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.short_conv_attn_partial);
        if (self.short_conv_attn_partial_prefill) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.short_conv_mlp_partial);
        if (self.short_conv_mlp_partial_prefill) |x| self.ctx.destroyPipeline(x);
        if (self.short_conv_hist_update) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.attn_prep);
        if (self.attn_prep_prefill) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.attn);
        self.ctx.destroyPipeline(self.attn_decode);
        if (self.attn_decode_multi) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.attn_decode_reduce);
        if (self.attn_prefill_wmma) |x| self.ctx.destroyPipeline(x);
        if (self.attn_prefill_wmma_v4) |x| self.ctx.destroyPipeline(x);
        if (self.attn_prefill_wmma_bn64) |x| self.ctx.destroyPipeline(x);
        if (self.attn_prefill_wmma_bm64) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.router_logits);
        self.ctx.destroyPipeline(self.router_topk);
        if (self.moe_gu_situ) |x| self.ctx.destroyPipeline(x);
        if (self.moe_down_combine) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_build) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_build_tiled) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_par_hist) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_par_prefix) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_par_scatter) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_par_scatter_meta) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_gu_situ) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_gu_situ_m4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_gu_situ_f16_m4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_down_f16_m4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_down_f16_in_m4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_down_atomic) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_gu) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_32x64_gu) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_gu) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_gu_situ_f16) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_gu_situ_f16_k64) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_gu_situ_f16_k64_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x64_gu) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x64_gu_situ_f16) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x64_gu_situ_f16_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x128_gu_situ_f16_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.situ_to_f16) |x| self.ctx.destroyPipeline(x);
        if (self.situ_f32) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_32x64_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down_f16) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down_f16_k64) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down_f16_k64_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down_atomic) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x64_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x128_down_f16_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x256_down_f16_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_unbucket_combine) |x| self.ctx.destroyPipeline(x);
        if (self.moe_unbucket_combine_f16) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.softcap);

        if (self.fwht128) |x| self.ctx.destroyPipeline(x);
        if (self.gemv_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.moe_gu_situ_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.moe_down_combine_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_gu_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_down_qk3) |x| self.ctx.destroyPipeline(x);

        if (self.gemv_qk4) |x| self.ctx.destroyPipeline(x);
        if (self.gemv_qk4_row2) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_qk4_m8) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_qk4_m8_burst) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk4_m16) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk4_m16_v4) |x| self.ctx.destroyPipeline(x);
        if (self.splitk_reduce) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk4) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_qk4_256) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_128x64_qk4_256) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_128x64_qk4_256_k64) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_128x64_qk4_256_k64_v4) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_128x128_qk4_256_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_qk4_128) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.gemv_f16);
        self.ctx.destroyPipeline(self.gemm_simd_f16);
        if (self.gemm_wmma_f16_nt) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_f16_nt) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_f16_nt_k64) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_f16_nt_k64_v4) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.rms_norm_f32);
        if (self.rms_norm_wave) |x| self.ctx.destroyPipeline(x);
        if (self.rms_norm_f16_inout) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.f32_to_f16);
        self.ctx.destroyPipeline(self.argmax_stage0);
        self.ctx.destroyPipeline(self.argmax_stage1);
        self.ctx.destroyPipeline(self.copy_rows_f32);
        self.ctx.destroyPipeline(self.zero_u32);
    }

    fn flags(self: *const Pipelines) PipeFlags {
        return .{
            .has_rms_norm_wave = self.rms_norm_wave != null,
            .has_rms_norm_f16_inout = self.rms_norm_f16_inout != null,
            .has_gemv_qk4_row2 = self.gemv_qk4_row2 != null,
            .has_gemm_qk4_m8_burst = self.gemm_qk4_m8_burst != null,
            .has_m16_v4 = self.gemm_wmma_qk4_m16_v4 != null,
            .has_loop_ctrl_qkv_k64_v4 = self.loop_ctrl_up_blend_qkv_k64_v4 != null,
            .has_attn_prep_prefill = self.attn_prep_prefill != null,
            .has_attn_bn64 = self.attn_prefill_wmma_bn64 != null,
            .has_attn_bm64 = self.attn_prefill_wmma_bm64 != null,
            .has_splitk_reduce = self.splitk_reduce != null,
            .has_moe_bucket_build_tiled = self.moe_bucket_build_tiled != null,
            .has_par_bucket = (self.moe_bucket_par_hist != null) and (self.moe_bucket_par_prefix != null) and (self.moe_bucket_par_scatter != null),
            .has_bgemv_m4 = (self.moe_bucket_gemv_gu_situ_m4 != null) and (self.moe_bucket_gemv_down_f16_m4 != null) and (self.moe_unbucket_combine_f16 != null),
            .has_bgemv_gu_f16_m4 = self.moe_bucket_gemv_gu_situ_f16_m4 != null,
            .has_bgemv_dn_f16_in_m4 = self.moe_bucket_gemv_down_f16_in_m4 != null,
            .has_bgemv_down_atomic = self.moe_bucket_gemv_down_atomic != null,
            .has_wmma_64x64_gu_k64 = self.moe_wmma_64x64_gu_situ_f16_k64 != null,
            .has_wmma_64x64_gu_k64_v4 = self.moe_wmma_64x64_gu_situ_f16_k64_v4 != null,
            .has_wmma_64x128_dn_k64 = self.moe_wmma_64x128_down_f16_k64 != null,
            .has_wmma_64x128_dn_k64_v4 = self.moe_wmma_64x128_down_f16_k64_v4 != null,
            .has_wmma_64x128_dn_f16 = self.moe_wmma_64x128_down_f16 != null,
            .has_wmma_64x128_dn = self.moe_wmma_64x128_down != null,
            .has_wmma_64x128_dn_atomic = self.moe_wmma_64x128_down_atomic != null,
            .has_unbucket_f16 = self.moe_unbucket_combine_f16 != null,
            .has_wmma_64x64_dn = self.moe_wmma_64x64_down != null,
            .has_wmma_32x64_gu = self.moe_wmma_32x64_gu != null,
            .has_wmma_32x64_dn = self.moe_wmma_32x64_down != null,
            .has_wmma_64x64_gu = self.moe_wmma_64x64_gu != null,
            .has_wmma_64x64_gu_situ_f16 = self.moe_wmma_64x64_gu_situ_f16 != null,
            .has_wmma_128x64_gu = self.moe_wmma_128x64_gu != null,
            .has_wmma_128x64_gu_situ_f16 = self.moe_wmma_128x64_gu_situ_f16 != null,
            .has_wmma_128x64_gu_k32_v4 = self.moe_wmma_128x64_gu_situ_f16_k32_v4 != null,
            .has_wmma_128x128_gu_k32_v4 = self.moe_wmma_128x128_gu_situ_f16_k32_v4 != null,
            .has_wmma_128x64_dn = self.moe_wmma_128x64_down != null,
            .has_wmma_128x128_dn_f16_k32_v4 = self.moe_wmma_128x128_down_f16_k32_v4 != null,
            .has_wmma_128x256_dn_f16_k32_v4 = self.moe_wmma_128x256_down_f16_k32_v4 != null,
            .has_dense_128x128_k32_v4 = self.gemm_wmma_128x128_qk4_256_k32_v4 != null,
        };
    }
};

pub fn chooseSplitK(k: u32, n: u32, rows: u32, buf_len: usize) u32 {
    const out_bytes: usize = @as(usize, rows) * @as(usize, n) * 4;
    if (k >= 2048 and n <= 18432 and out_bytes * 4 <= buf_len) return 4;
    if (k >= 2048 and n <= 36864 and out_bytes * 2 <= buf_len) return 2;
    return 1;
}

pub const PrefixSnapshot = struct {
    tokens: []u32 = &.{},
    pos: u32 = 0,
    local_win: u32 = 0,
    global_k_bufs: [8]Buffer = @splat(.{}),
    global_v_bufs: [8]Buffer = @splat(.{}),
    global_pages: ?paged_kv.Snapshot = null,
    local_kv_buf: Buffer = .{},
    conv_hist_buf: Buffer = .{},
    dspark_snap: ?dspark.DSparkDrafter.Snapshot = null,

    pub fn deinit(self: *PrefixSnapshot, a: std.mem.Allocator, ctx: *gpu.Context) void {
        if (self.tokens.len > 0) a.free(self.tokens);
        for (self.global_k_bufs) |b| ctx.freeBuffer(b);
        for (self.global_v_bufs) |b| ctx.freeBuffer(b);
        if (self.global_pages) |*pages| pages.deinit();
        ctx.freeBuffer(self.local_kv_buf);
        ctx.freeBuffer(self.conv_hist_buf);
        if (self.dspark_snap) |*ds| ds.deinit(ctx);
        self.* = .{};
    }
};

const SharedPrefixHeader = extern struct {
    magic: [8]u8 = "VKTFKV01".*,
    compatibility: u64,
    tokens: u32,
    draft_tokens: u32,
    has_draft: u32,
    reserved: u32 = 0,
};
const shared_prefix_max_tokens = 65536;
const PrefixChecksum = std.crypto.hash.blake2.Blake2b128;

fn readSnapshotBuffer(ctx: *gpu.Context, body: []const u8, off: *usize, size: usize) !Buffer {
    if (size > body.len - off.*) return error.InvalidPrefixSnapshot;
    const buf = try ctx.allocDeviceBuffer(size);
    errdefer ctx.freeBuffer(buf);
    try ctx.upload(buf, 0, body[off.*..][0..size]);
    off.* += size;
    return buf;
}

fn writeSnapshotBuffer(ctx: *gpu.Context, writer: *CacheStreamWriter, hash: *PrefixChecksum, scratch: []u8, buf: Buffer) !void {
    try writeSnapshotRange(ctx, writer, hash, scratch, buf, 0, buf.len);
}

fn writeSnapshotRange(ctx: *gpu.Context, writer: *CacheStreamWriter, hash: *PrefixChecksum, scratch: []u8, buf: Buffer, offset: usize, len: usize) !void {
    var off: usize = 0;
    while (off < len) {
        const chunk = scratch[0..@min(scratch.len, len - off)];
        try ctx.download(buf, offset + off, chunk);
        hash.update(chunk);
        try writer.writeAll(chunk);
        off += chunk.len;
    }
}

pub const INITIAL_GLOBAL_RING: u32 = 32768;

pub const Inkling2Model = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    w: Inkling2Weights,
    p: Pipelines,
    max_context: u32,
    prefill_chunk_rows: u32 = MAX_PREFILL_CHUNK,
    local_ring: u32,
    global_ring: u32,
    global_pages: ?*paged_kv.Pool = null,
    use_wmma: bool,
    use_tfq3: bool,
    cur_cfg: DispatchConfig = .{},
    pos: u32 = 0,
    has_logits: bool = false,
    logits_softcapped: bool = false,

    scratch_bufs: std.ArrayList(Buffer) = .empty,
    tokens_buf: Buffer = .{},
    out_tok_buf: Buffer = .{},
    p_buf: Buffer = .{},
    partial_buf: Buffer = .{},
    prelude_buf: Buffer = .{},
    bank0_buf: Buffer = .{},
    bank1_buf: Buffer = .{},
    blocks_buf: Buffer = .{},
    msg_weights_buf: Buffer = .{},
    hm_norm_buf: Buffer = .{},
    zeta_buf: Buffer = .{},
    ar_buf: Buffer = .{},
    norm_buf: Buffer = .{},
    qgrs_buf: Buffer = .{},
    kv_raw_buf: Buffer = .{},
    k_conv_buf: Buffer = .{},
    v_conv_buf: Buffer = .{},
    k_dyn_proj_buf: Buffer = .{},
    v_dyn_proj_buf: Buffer = .{},
    q_f16_buf: Buffer = .{},
    r_f16_buf: Buffer = .{},
    attn_split_buf: Buffer = .{},
    attn_out_buf: Buffer = .{},
    attn_dense_buf: Buffer = .{},
    router_logits_buf: Buffer = .{},
    route_ids_buf: Buffer = .{},
    route_weights_buf: Buffer = .{},
    moe_act_buf: Buffer = .{},
    bucket_tok_buf: Buffer = .{},
    bucket_wt_buf: Buffer = .{},
    bucket_chunk_cnt_buf: Buffer = .{},
    bucket_chunk_off_buf: Buffer = .{},
    inv_pos_buf: Buffer = .{},
    tile_meta_buf: Buffer = .{},
    total_tiles_buf: Buffer = .{},
    gu_bucket_buf: Buffer = .{},
    act_bucket_f16_buf: Buffer = .{},
    x_f16_buf: Buffer = .{},
    x_f16_stride: usize = 0,
    splitk_buf: Buffer = .{},
    argmax_vals_buf: Buffer = .{},
    argmax_idxs_buf: Buffer = .{},
    logits_buf: Buffer = .{},
    host_logits: []f32 = &.{},

    conv_hist_buf: Buffer = .{},
    global_kv_bufs: std.ArrayList(Buffer) = .empty,
    visit_k_buf: [NUM_VISITS]Buffer = @splat(.{}),
    visit_k_off: [NUM_VISITS]usize = @splat(0),
    visit_v_buf: [NUM_VISITS]Buffer = @splat(.{}),
    visit_v_off: [NUM_VISITS]usize = @splat(0),
    visit_k_cache: [NUM_VISITS]BufferRef = @splat(.{}),
    visit_v_cache: [NUM_VISITS]BufferRef = @splat(.{}),

    gguf_path: []u8 = &.{},
    dspark_drafter: ?SpecDrafter = null,
    taps_buf: ?Buffer = null,
    conv_hist_backup: ?Buffer = null,
    conv_trace_buf: ?Buffer = null,
    verify_logits_buf: ?Buffer = null,
    capture_tap_pipe: ?Pipeline = null,
    conv_rollback_pipe: ?Pipeline = null,
    pending_dspark_commit: ?PendingDSparkCommit = null,
    dspark_prof_steps: u32 = 0,

    const SpecDrafter = union(enum) {
        dspark: dspark.DSparkDrafter,
        dflash2: dflash2_ink2.DFlash2Drafter,

        fn deinit(self: *SpecDrafter) void {
            switch (self.*) {
                .dspark => |*d| d.deinit(),
                .dflash2 => |*d| d.deinit(),
            }
        }

        fn isDflash2(self: *const SpecDrafter) bool {
            return self.* == .dflash2;
        }

        fn stats(self: *const SpecDrafter) dspark.Stats {
            return switch (self.*) {
                .dspark => |*d| d.stats(),
                .dflash2 => |*d| d.stats(),
            };
        }

        fn ensureCapacity(self: *SpecDrafter, need_pos: u32) !void {
            switch (self.*) {
                .dspark => |*d| try d.ensureCapacity(need_pos),
                .dflash2 => |*d| try d.ensureCapacity(need_pos),
            }
        }

        fn saveSnapshot(self: *const SpecDrafter, cb: gpu.CommandBuffer) !dspark.DSparkDrafter.Snapshot {
            return switch (self.*) {
                .dspark => |*d| try d.saveSnapshot(cb),
                .dflash2 => |*d| try d.saveSnapshot(cb),
            };
        }

        fn snapshotFingerprint(self: *const SpecDrafter) u64 {
            return switch (self.*) {
                .dspark => |*d| d.snapshotFingerprint(),
                .dflash2 => |*d| d.snapshotFingerprint(),
            };
        }

        fn snapshotBufferSizes(self: *const SpecDrafter, committed: u32) [4]usize {
            return switch (self.*) {
                .dspark => |*d| d.snapshotBufferSizes(committed),
                .dflash2 => |*d| d.snapshotBufferSizes(committed),
            };
        }

        fn prepareSnapshotRestore(self: *SpecDrafter, snap: *const dspark.DSparkDrafter.Snapshot) !void {
            switch (self.*) {
                .dspark => |*d| try d.prepareSnapshotRestore(snap),
                .dflash2 => |*d| try d.prepareSnapshotRestore(snap),
            }
        }

        fn retainRestoredPages(self: *SpecDrafter, snap: *dspark.DSparkDrafter.Snapshot) !void {
            switch (self.*) {
                .dspark => |*d| try d.retainRestoredPages(snap),
                .dflash2 => |*d| try d.retainRestoredPages(snap),
            }
        }

        fn restoreSnapshot(self: *SpecDrafter, cb: gpu.CommandBuffer, snap: *const dspark.DSparkDrafter.Snapshot) void {
            switch (self.*) {
                .dspark => |*d| d.restoreSnapshot(cb, snap),
                .dflash2 => |*d| d.restoreSnapshot(cb, snap),
            }
        }

        fn setCommitted(self: *SpecDrafter, c: u32) void {
            switch (self.*) {
                .dspark => |*d| d.committed = c,
                .dflash2 => |*d| d.committed = c,
            }
        }

        fn reset(self: *SpecDrafter) void {
            switch (self.*) {
                .dspark => |*d| d.reset(),
                .dflash2 => |*d| d.reset(),
            }
        }

        fn configureForPrompt(self: *SpecDrafter, tokens: []const u32) void {
            switch (self.*) {
                .dspark => |*d| d.configureForPrompt(tokens),
                .dflash2 => |*d| d.configureForPrompt(tokens),
            }
        }

        fn absorb(self: *SpecDrafter, enc: *gpu.Encoder, taps_ref: gpu.BufferRef, start_pos: u32, rows: u32, target: dspark.TargetRefs) void {
            switch (self.*) {
                .dspark => |*d| d.absorb(enc, taps_ref, start_pos, rows, target),
                .dflash2 => |*d| d.absorb(enc, taps_ref, start_pos, rows, target),
            }
        }

        fn prepareAnchor(self: *SpecDrafter, anchor_tok: u32) !void {
            switch (self.*) {
                .dspark => {},
                .dflash2 => |*d| try d.prepareAnchor(anchor_tok),
            }
        }

        fn encodeDraftBlockWithThresh(self: *SpecDrafter, enc: *gpu.Encoder, anchor_tok: u32, anchor_pos: u32, depth: u32, target: dspark.TargetRefs, reach_thresh: f32) void {
            switch (self.*) {
                .dspark => |*d| d.encodeDraftBlockWithThresh(enc, anchor_tok, anchor_pos, depth, target, reach_thresh),
                .dflash2 => |*d| d.encodeDraftBlock(enc, anchor_tok, anchor_pos, depth, target),
            }
        }

        fn encodeAbsorbAndDraftWithThresh(
            self: *SpecDrafter,
            enc: *gpu.Encoder,
            taps_ref: gpu.BufferRef,
            absorb_start_pos: u32,
            absorb_rows: u32,
            anchor_tok: u32,
            anchor_pos: u32,
            depth: u32,
            target: dspark.TargetRefs,
            reach_thresh: f32,
        ) void {
            switch (self.*) {
                .dspark => |*d| d.encodeAbsorbAndDraftWithThresh(enc, taps_ref, absorb_start_pos, absorb_rows, anchor_tok, anchor_pos, depth, target, reach_thresh),
                .dflash2 => |*d| d.encodeAbsorbAndDraft(enc, taps_ref, absorb_start_pos, absorb_rows, anchor_tok, anchor_pos, depth, target),
            }
        }

        fn readDraftedTokensWithProbs(self: *SpecDrafter, depth: u32, out_tokens: []u32, out_probs: []f32) !usize {
            return switch (self.*) {
                .dspark => |*d| try d.readDraftedTokensWithProbs(depth, out_tokens, out_probs),
                .dflash2 => |*d| try d.readDraftedGreedy(depth, out_tokens, out_probs),
            };
        }
    };

    const PendingDSparkCommit = struct {
        pos0: u32,
        count: u32,
        m: u32,
    };

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, gguf_path: []const u8, max_context: u32, use_wmma: bool) !Inkling2Model {
        return initEx(a, ctx, gguf_path, max_context, use_wmma, false);
    }

    pub fn initEx(a: std.mem.Allocator, ctx: *gpu.Context, gguf_path: []const u8, max_context: u32, use_wmma: bool, use_tfq3: bool) !Inkling2Model {
        const chunk_rows = try prefillChunkRows(os.getEnv("VULKAN_TF_INK2_PREFILL_CHUNK"));
        const gguf_owned = try a.dupe(u8, gguf_path);
        errdefer a.free(gguf_owned);

        var w = try Inkling2Weights.load(a, ctx, gguf_path, use_tfq3);
        errdefer w.deinit();

        var cache_path_opt: ?[]u8 = null;
        defer if (cache_path_opt) |cp| a.free(cp);
        if (os.getCacheDir(a)) |cdir| {
            defer a.free(cdir);
            var fname_buf: [96]u8 = undefined;
            if (std.fmt.bufPrint(&fname_buf, "pipelines_{x:0>4}_{x:0>4}_{x}.vkcache", .{
                ctx.caps.vendor_id,
                ctx.caps.device_id,
                ctx.caps.driver_version,
            })) |fname| {
                if (std.fs.path.join(a, &.{ cdir, fname })) |cp| {
                    cache_path_opt = cp;
                    ctx.loadPipelineCacheFile(cp);
                } else |_| {}
            } else |_| {}
        } else |_| {}

        const do_profile = if (os.getEnv("VULKAN_TF_INK2_PROFILE")) |v| (v.len > 0 and v[0] == '1') else false;
        if (do_profile) ctx.capture_isa = true;
        var p = try Pipelines.compile(a, ctx, use_wmma, use_tfq3);
        errdefer p.deinit();
        if (do_profile) {
            const prof_pipes = [_]?Pipeline{
                p.attn_res,
                p.loop_messages,
                p.loop_norm_pair,
                p.loop_norm_pair_qkv_f32,
                p.loop_norm_pair_f16,
                p.loop_norm_pair_qkv_f16,
                p.loop_ctrl_down,
                p.loop_ctrl_apply,
                p.loop_blend_rms_norm,
                p.loop_ctrl_up_blend_wmma,
                p.loop_ctrl_up_blend_wmma_k64_v4,
                p.loop_ctrl_up_blend_qkv_k64_v4,
                p.short_conv,
                p.short_conv_prefill,
                p.short_conv_attn_partial,
                p.short_conv_attn_partial_prefill,
                p.short_conv_mlp_partial,
                p.short_conv_mlp_partial_prefill,
                p.short_conv_hist_update,
                p.attn_prep,
                p.attn_prep_prefill,
                p.attn,
                p.attn_decode,
                p.attn_decode_reduce,
                p.attn_prefill_wmma,
                p.attn_prefill_wmma_v4,
                p.attn_prefill_wmma_bn64,
                p.attn_prefill_wmma_bm64,
                p.router_logits,
                p.router_topk,
                p.fwht128,
                p.gemv_qk3,
                p.gemm_wmma_qk3,
                p.moe_gu_situ_qk3,
                p.moe_down_combine_qk3,
                p.moe_wmma_gu_qk3,
                p.moe_wmma_down_qk3,
                p.moe_gu_situ,
                p.moe_down_combine,
                p.moe_bucket_par_hist,
                p.moe_bucket_par_prefix,
                p.moe_bucket_par_scatter,
                p.moe_bucket_par_scatter_meta,
                p.moe_bucket_gemv_gu_situ,
                p.moe_bucket_gemv_gu_situ_m4,
                p.moe_bucket_gemv_gu_situ_f16_m4,
                p.moe_bucket_gemv_down,
                p.moe_bucket_gemv_down_f16_m4,
                p.moe_bucket_gemv_down_f16_in_m4,
                p.moe_bucket_gemv_down_atomic,
                p.gemv_qk4,
                p.gemv_qk4_row2,
                p.rms_norm_wave,
                p.rms_norm_f16_inout,
                p.gemm_qk4_m8_burst,
                p.gemm_wmma_qk4_m16,
                p.gemm_wmma_qk4_m16_v4,
                p.gemm_wmma_64x64_qk4_256,
                p.gemm_wmma_128x64_qk4_256,
                p.gemm_wmma_128x64_qk4_256_k64,
                p.gemm_wmma_128x64_qk4_256_k64_v4,
                p.gemm_wmma_128x128_qk4_256_k32_v4,
                p.gemm_wmma_64x64_qk4_128,
                p.gemm_wmma_64x64_f16_nt,
                p.gemm_wmma_64x64_f16_nt_k64,
                p.gemm_wmma_64x64_f16_nt_k64_v4,
                p.moe_wmma_gu,
                p.moe_wmma_32x64_gu,
                p.moe_wmma_64x64_gu,
                p.moe_wmma_64x64_gu_situ_f16,
                p.moe_wmma_64x64_gu_situ_f16_k64,
                p.moe_wmma_64x64_gu_situ_f16_k64_v4,
                p.moe_wmma_128x64_gu,
                p.moe_wmma_128x64_gu_situ_f16,
                p.moe_wmma_128x64_gu_situ_f16_k32_v4,
                p.moe_wmma_128x128_gu_situ_f16_k32_v4,
                p.moe_wmma_down,
                p.moe_wmma_32x64_down,
                p.moe_wmma_64x64_down,
                p.moe_wmma_64x128_down,
                p.moe_wmma_64x128_down_f16,
                p.moe_wmma_64x128_down_f16_k64,
                p.moe_wmma_64x128_down_f16_k64_v4,
                p.moe_wmma_64x128_down_atomic,
                p.moe_wmma_128x64_down,
                p.moe_wmma_128x128_down_f16_k32_v4,
                p.moe_wmma_128x256_down_f16_k32_v4,
                p.moe_unbucket_combine_f16,
            };
            for (prof_pipes) |pp_opt| {
                const pp = pp_opt orelse continue;
                if (ctx.dumpPipelineIsa(pp, a)) |txt| {
                    defer a.free(txt);
                    var lines_it = std.mem.splitScalar(u8, txt, '\n');
                    var shown: usize = 0;
                    while (lines_it.next()) |ln| {
                        if (std.mem.startsWith(u8, ln, "=== Pipeline") or
                            std.mem.indexOf(u8, ln, "numUsedVgprs") != null or
                            std.mem.indexOf(u8, ln, "ldsUsageSizeInBytes") != null or
                            std.mem.indexOf(u8, ln, "scratchMemUsageInBytes") != null)
                        {
                            os.writeStderr(ln);
                            os.writeStderr("\n");
                            shown += 1;
                            if (shown >= 4) break;
                        }
                    }
                }
            }
        }
        if (cache_path_opt) |cp| {
            if (!do_profile) ctx.savePipelineCacheFile(cp);
        }

        const eff_ctx: u32 = if (max_context == 0) 8192 else max_context;
        const local_ring: u32 = @min(eff_ctx, SWA_WINDOW + chunk_rows);
        const global_ring: u32 = @min(eff_ctx, INITIAL_GLOBAL_RING);
        const has_wmma = use_wmma and (p.gemm_wmma_qk4 != null or p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null or p.gemm_wmma_64x64_qk4_256 != null or p.gemm_wmma_128x64_qk4_256 != null or p.gemm_wmma_128x64_qk4_256_k64 != null or p.gemm_wmma_128x64_qk4_256_k64_v4 != null or p.gemm_wmma_qk3 != null or p.moe_bucket_build != null or p.gemm_wmma_f16_nt != null or p.attn_prefill_wmma != null or p.attn_prefill_wmma_v4 != null or p.attn_prefill_wmma_bn64 != null or p.attn_prefill_wmma_bm64 != null);

        var m = Inkling2Model{
            .a = a,
            .ctx = ctx,
            .w = w,
            .p = p,
            .max_context = eff_ctx,
            .prefill_chunk_rows = chunk_rows,
            .local_ring = local_ring,
            .global_ring = global_ring,
            .use_wmma = has_wmma,
            .use_tfq3 = use_tfq3,
            .cur_cfg = DispatchConfig.resolve(DispatchEnv.capture(), p.flags(), 1, 0),
            .gguf_path = gguf_owned,
        };
        errdefer m.freeScratch();

        const mr: usize = chunk_rows;
        const h: usize = HIDDEN_SIZE;
        const kv: usize = KV_DIM;
        const qd: usize = Q_DIM;

        m.tokens_buf = try m.allocHostScratch(mr * 4);
        m.out_tok_buf = try m.allocHostScratch(64);
        m.p_buf = try m.allocDevScratch(mr * h * 4);
        m.partial_buf = try m.allocDevScratch(mr * h * 4);
        m.prelude_buf = try m.allocDevScratch(mr * h * 4);
        m.bank0_buf = try m.allocDevScratch(mr * h * 4);
        m.bank1_buf = try m.allocDevScratch(mr * h * 4);
        m.blocks_buf = try m.allocDevScratch(mr * 4 * h * 4);
        m.msg_weights_buf = try m.allocDevScratch(kink2.LOOP_MSG_COUNT * mr * 2 * 4);
        m.hm_norm_buf = try m.allocDevScratch(3 * mr * (2 * h) * 4);
        m.zeta_buf = try m.allocDevScratch(3 * mr * GATE_RANK * 4);
        m.ar_buf = try m.allocDevScratch(3 * mr * h * 4);
        m.norm_buf = try m.allocDevScratch(3 * mr * h * 4);
        m.qgrs_buf = try m.allocDevScratch(mr * QGRS_STRIDE * 4);
        m.kv_raw_buf = try m.allocDevScratch(2 * mr * kv * 4);
        m.k_conv_buf = try m.allocDevScratch(mr * kv * 4);
        m.v_conv_buf = try m.allocDevScratch(mr * kv * 4);
        m.k_dyn_proj_buf = try m.allocDevScratch(mr * DYN_CONV_DIM * 4);
        m.v_dyn_proj_buf = try m.allocDevScratch(mr * DYN_CONV_DIM * 4);
        m.q_f16_buf = try m.allocDevScratch(mr * qd * 2);
        m.r_f16_buf = try m.allocDevScratch(mr * REL_DIM * 2);
        m.attn_split_buf = try m.allocDevScratch(@as(usize, ATTN_SPLIT_MAX_ROWS) * @as(usize, NUM_HEADS) * @as(usize, ATTN_MAX_SPLITS) * @as(usize, kink2.ATTN_SPLIT_STRIDE) * 4);
        m.attn_out_buf = try m.allocDevScratch(mr * qd * 4);
        m.attn_dense_buf = try m.allocDevScratch(mr * h * 4);
        m.router_logits_buf = try m.allocDevScratch(mr * NUM_EXPERTS * 4);
        m.route_ids_buf = try m.allocDevScratch(mr * TOP_K * 4);
        m.route_weights_buf = try m.allocDevScratch(mr * TOP_K * 4);
        m.moe_act_buf = try m.allocDevScratch(mr * TOP_K * FFN_INTERMEDIATE * 4);

        if (m.p.moe_bucket_build != null or m.p.moe_bucket_build_tiled != null) {
            const total_pairs: usize = mr * TOP_K;
            const max_tiles: usize = kink2.maxBucketTiles(chunk_rows, TOP_K);
            const par_bucket_bytes: usize = @as(usize, kprefill.MOE_BUCKET_PAR_CHUNKS) * @as(usize, NUM_EXPERTS) * 4;
            m.bucket_tok_buf = try m.allocDevScratch(total_pairs * 4);
            m.bucket_wt_buf = try m.allocDevScratch(total_pairs * 4);
            m.bucket_chunk_cnt_buf = try m.allocDevScratch(par_bucket_bytes);
            m.bucket_chunk_off_buf = try m.allocDevScratch(par_bucket_bytes);
            m.inv_pos_buf = try m.allocDevScratch(total_pairs * 4);
            m.tile_meta_buf = try m.allocDevScratch(max_tiles * 3 * 4);
            m.total_tiles_buf = try m.allocDevScratch(TOTAL_TILES_BUF_BYTES);
            m.gu_bucket_buf = try m.allocDevScratch(total_pairs * (2 * @as(usize, FFN_INTERMEDIATE)) * 4);
            m.act_bucket_f16_buf = try m.allocDevScratch(total_pairs * FFN_INTERMEDIATE * 2);
        }

        m.x_f16_stride = align256(mr * (2 * h) * 2);
        m.x_f16_buf = try m.allocDevScratch(3 * m.x_f16_stride);
        if (m.p.splitk_reduce != null) {
            m.splitk_buf = try m.allocDevScratch(SPLITK_BUF_BYTES);
        }
        m.argmax_vals_buf = try m.allocDevScratch(mr * @as(usize, kink2.ARGMAX_STAGE0_GROUPS) * 4);
        m.argmax_idxs_buf = try m.allocDevScratch(mr * @as(usize, kink2.ARGMAX_STAGE0_GROUPS) * 4);
        m.logits_buf = try m.allocScratch(@as(usize, m.w.vocab_size) * 4);
        m.host_logits = try a.alloc(f32, m.w.unpadded_vocab);

        m.conv_hist_buf = try m.allocDevScratch(NUM_VISITS * CONV_VISIT_STRIDE);
        if (os.getEnv("VULKAN_TF_INK2_PAGED_KV")) |setting| {
            if (std.mem.eql(u8, setting, "1")) {
                const pool = try paged_kv.Pool.create(a, ctx, 16, NUM_KV_HEADS, HEAD_DIM * 2, eff_ctx);
                m.global_pages = pool;
                m.global_ring = pool.ring();
            }
        }
        try m.allocKvCaches();
        m.reset();
        return m;
    }

    pub fn deinit(self: *Inkling2Model) void {
        self.ctx.waitIdle() catch {};
        self.freeDSpark();
        self.freeScratch();
        self.p.deinit();
        self.w.deinit();
        if (self.gguf_path.len > 0) {
            self.a.free(self.gguf_path);
            self.gguf_path = &.{};
        }
    }

    fn freeDSpark(self: *Inkling2Model) void {
        self.pending_dspark_commit = null;
        self.dspark_prof_steps = 0;
        if (self.dspark_drafter) |*ds| {
            ds.deinit();
            self.dspark_drafter = null;
        }
        if (self.capture_tap_pipe) |x| {
            self.ctx.destroyPipeline(x);
            self.capture_tap_pipe = null;
        }
        if (self.conv_rollback_pipe) |x| {
            self.ctx.destroyPipeline(x);
            self.conv_rollback_pipe = null;
        }
        if (self.taps_buf) |b| {
            self.ctx.freeBuffer(b);
            self.taps_buf = null;
        }
        if (self.conv_hist_backup) |b| {
            self.ctx.freeBuffer(b);
            self.conv_hist_backup = null;
        }
        if (self.conv_trace_buf) |b| {
            self.ctx.freeBuffer(b);
            self.conv_trace_buf = null;
        }
        if (self.verify_logits_buf) |b| {
            self.ctx.freeBuffer(b);
            self.verify_logits_buf = null;
        }
    }

    pub fn hasDSpark(self: *const Inkling2Model) bool {
        return self.dspark_drafter != null;
    }

    pub fn hasDFlash2(self: *const Inkling2Model) bool {
        if (self.dspark_drafter) |*ds| return ds.isDflash2();
        return false;
    }

    pub fn dsparkStats(self: *const Inkling2Model) ?dspark.Stats {
        if (self.dspark_drafter) |*ds| return ds.stats();
        return null;
    }

    fn selectM16Pipe(self: *const Inkling2Model) ?Pipeline {
        if (self.cur_cfg.use_lds_v4 and self.p.gemm_wmma_qk4_m16_v4 != null)
            return self.p.gemm_wmma_qk4_m16_v4;
        return self.p.gemm_wmma_qk4_m16;
    }

    fn selectAttnPrefillPipe(self: *const Inkling2Model) ?Pipeline {
        if (self.cur_cfg.use_attn_bm64 and self.p.attn_prefill_wmma_bm64 != null)
            return self.p.attn_prefill_wmma_bm64;
        if (self.cur_cfg.use_attn_bn64 and self.p.attn_prefill_wmma_bn64 != null)
            return self.p.attn_prefill_wmma_bn64;
        if (self.cur_cfg.use_lds_v4 and self.p.attn_prefill_wmma_v4 != null)
            return self.p.attn_prefill_wmma_v4;
        return self.p.attn_prefill_wmma;
    }

    pub fn targetRefs(self: *const Inkling2Model) dspark.TargetRefs {
        return .{
            .token_embd = self.w.token_embd,
            .embed_norm = self.w.token_embd_norm,
            .lm_head_qk4 = self.w.output,
            .unpadded_vocab = self.w.unpadded_vocab,
            .use_wmma = self.use_wmma,
            .embed_norm_pipe = self.p.embed_norm,
            .f32_to_f16 = self.p.f32_to_f16,
            .gemv_qk4 = self.p.gemv_qk4.?,
            .gemm_qk4_m8_burst = self.p.gemm_qk4_m8_burst,
            .gemm_wmma_qk4_m16 = self.selectM16Pipe(),
            .gemm_wmma_qk4 = self.p.gemm_wmma_64x64_qk4_256 orelse self.p.gemm_wmma_qk4,
            .split_k_reduce = self.p.splitk_reduce,
        };
    }

    pub fn attachDSpark(self: *Inkling2Model, mtp_path: []const u8) !void {
        if (self.use_tfq3) return error.UnsupportedFormat;
        if (self.dspark_drafter != null) self.freeDSpark();
        errdefer self.freeDSpark();

        self.capture_tap_pipe = try Pipelines.create(self.a, self.ctx, try kdsp.buildDsparkCaptureTap(self.a), "dspark_capture_tap", false);
        self.conv_rollback_pipe = try Pipelines.create(self.a, self.ctx, try kdsp.buildDsparkConvRollback(self.a), "dspark_conv_rollback", false);
        self.taps_buf = try self.ctx.allocDeviceBuffer(@as(usize, self.prefill_chunk_rows) * 4 * @as(usize, HIDDEN_SIZE) * 4);
        self.conv_hist_backup = try self.ctx.allocDeviceBuffer(NUM_VISITS * CONV_VISIT_STRIDE);
        self.conv_trace_buf = try self.ctx.allocDeviceBuffer(NUM_VISITS * @as(usize, kdsp.BLOCK_ROWS) * @as(usize, kdsp.CONV_VISIT_SITE_COLS) * 4);
        self.verify_logits_buf = try self.ctx.allocBuffer(@as(usize, kdsp.BLOCK_ROWS) * @as(usize, self.w.vocab_size) * 4);
        if (dflash2_ink2.isDflash2Path(self.a, mtp_path)) {
            self.dspark_drafter = .{ .dflash2 = try dflash2_ink2.DFlash2Drafter.init(self.a, self.ctx, mtp_path, self.w.output, self.max_context, self.use_wmma) };
        } else {
            self.dspark_drafter = .{ .dspark = try dspark.DSparkDrafter.init(self.a, self.ctx, mtp_path, self.gguf_path, self.max_context, self.use_wmma) };
        }
    }

    fn allocScratch(self: *Inkling2Model, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    fn allocDevScratch(self: *Inkling2Model, len: usize) !Buffer {
        const b = try self.ctx.allocDeviceBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    fn allocHostScratch(self: *Inkling2Model, len: usize) !Buffer {
        const b = try self.ctx.allocHostBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    fn freeScratch(self: *Inkling2Model) void {
        if (self.host_logits.len > 0) {
            self.a.free(self.host_logits);
            self.host_logits = &.{};
        }
        for (self.global_kv_bufs.items) |b| self.ctx.freeBuffer(b);
        self.global_kv_bufs.deinit(self.a);
        if (self.global_pages) |pool| pool.destroy();
        for (self.scratch_bufs.items) |b| self.ctx.freeBuffer(b);
        self.scratch_bufs.deinit(self.a);
    }

    fn allocKvCaches(self: *Inkling2Model) !void {
        const max_alloc: usize = if (self.ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(self.ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
        else
            1024 * 1024 * 1024;
        const max_slab = @max(@as(usize, 64 * 1024 * 1024), max_alloc & ~@as(usize, 4095));

        const local_kv_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * @as(usize, self.local_ring) * @as(usize, HEAD_DIM) * 2);
        const global_kv_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * @as(usize, self.global_ring) * @as(usize, HEAD_DIM) * 2);

        var local_ids: [NUM_VISITS]usize = undefined;
        var n_local: usize = 0;
        var n_global: usize = 0;
        for (0..NUM_VISITS) |vi| {
            const v = visitSchedule(vi);
            if (v.is_global) {
                const kv = if (self.global_pages) |pool|
                    pool.buffers[n_global * 2 ..][0..2].*
                else blk: {
                    try self.global_kv_bufs.ensureUnusedCapacity(self.a, 2);
                    const k = try self.ctx.allocDeviceBuffer(global_kv_bytes);
                    errdefer self.ctx.freeBuffer(k);
                    const v_buf = try self.ctx.allocDeviceBuffer(global_kv_bytes);
                    self.global_kv_bufs.appendAssumeCapacity(k);
                    self.global_kv_bufs.appendAssumeCapacity(v_buf);
                    break :blk [2]Buffer{ k, v_buf };
                };
                const k_buf, const v_buf = kv;
                self.visit_k_buf[vi] = k_buf;
                self.visit_k_off[vi] = 0;
                self.visit_v_buf[vi] = v_buf;
                self.visit_v_off[vi] = 0;
                self.visit_k_cache[vi] = k_buf.view(0);
                self.visit_v_cache[vi] = v_buf.view(0);
                n_global += 1;
            } else {
                local_ids[n_local] = vi;
                n_local += 1;
            }
        }

        var idx: usize = 0;
        while (idx < n_local) {
            var slab_len: usize = 0;
            var end_idx = idx;
            while (end_idx < n_local) : (end_idx += 1) {
                const pair_bytes = local_kv_bytes * 2;
                if (end_idx > idx and slab_len + pair_bytes > max_slab) break;
                slab_len += pair_bytes;
            }
            const slab = try self.allocDevScratch(slab_len);
            var off: usize = 0;
            for (idx..end_idx) |li| {
                const vi = local_ids[li];
                self.visit_k_buf[vi] = slab;
                self.visit_k_off[vi] = off;
                self.visit_k_cache[vi] = slab.view(off);
                off += local_kv_bytes;
                self.visit_v_buf[vi] = slab;
                self.visit_v_off[vi] = off;
                self.visit_v_cache[vi] = slab.view(off);
                off += local_kv_bytes;
            }
            idx = end_idx;
        }
    }

    pub fn ensureGlobalKvCapacity(self: *Inkling2Model, need_pos: u32) !void {
        if (need_pos > self.max_context) return error.ContextLengthExceeded;
        if (self.dspark_drafter) |*ds| {
            try ds.ensureCapacity(need_pos);
        }
        if (self.global_pages) |pool| return pool.prepareWrite(self.pos, need_pos);
        if (need_pos <= self.global_ring) return;

        var new_ring: u32 = @max(self.global_ring, 1);
        while (new_ring < need_pos) {
            const next = @as(u64, new_ring) * 2;
            new_ring = @intCast(@min(next, @as(u64, self.max_context)));
        }

        const new_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * @as(usize, new_ring) * @as(usize, HEAD_DIM) * 2);
        var new_bufs: std.ArrayList(Buffer) = .empty;
        errdefer {
            for (new_bufs.items) |b| self.ctx.freeBuffer(b);
            new_bufs.deinit(self.a);
        }

        var g_vis: [8]usize = undefined;
        var n_g: usize = 0;
        for (0..NUM_VISITS) |vi| {
            if (visitSchedule(vi).is_global) {
                g_vis[n_g] = vi;
                n_g += 1;
            }
        }
        try new_bufs.ensureTotalCapacity(self.a, n_g * 2);
        for (0..n_g * 2) |_| {
            const nb = try self.ctx.allocDeviceBuffer(new_bytes);
            new_bufs.appendAssumeCapacity(nb);
        }

        if (self.pos > 0) {
            const old_head_stride: u64 = @as(u64, self.global_ring) * @as(u64, HEAD_DIM) * 2;
            const new_head_stride: u64 = @as(u64, new_ring) * @as(u64, HEAD_DIM) * 2;
            const copy_len: u64 = @as(u64, self.pos) * @as(u64, HEAD_DIM) * 2;
            const cb = self.ctx.beginCommandBuffer();
            for (0..n_g) |gi| {
                const vi = g_vis[gi];
                const dst_k = new_bufs.items[gi * 2 + 0];
                const dst_v = new_bufs.items[gi * 2 + 1];
                const src_k = self.visit_k_buf[vi];
                const src_v = self.visit_v_buf[vi];
                for (0..NUM_KV_HEADS) |kvh| {
                    const old_off = @as(u64, kvh) * old_head_stride;
                    const new_off = @as(u64, kvh) * new_head_stride;
                    cb.copyBuffer(dst_k, new_off, src_k, old_off, copy_len);
                    cb.copyBuffer(dst_v, new_off, src_v, old_off, copy_len);
                }
            }
            try cb.commit();
            try self.ctx.waitIdle();
        }

        for (self.global_kv_bufs.items) |b| self.ctx.freeBuffer(b);
        self.global_kv_bufs.deinit(self.a);
        self.global_kv_bufs = new_bufs;

        for (0..n_g) |gi| {
            const vi = g_vis[gi];
            const kb = self.global_kv_bufs.items[gi * 2 + 0];
            const vb = self.global_kv_bufs.items[gi * 2 + 1];
            self.visit_k_buf[vi] = kb;
            self.visit_k_off[vi] = 0;
            self.visit_v_buf[vi] = vb;
            self.visit_v_off[vi] = 0;
            self.visit_k_cache[vi] = kb.view(0);
            self.visit_v_cache[vi] = vb.view(0);
        }
        self.global_ring = new_ring;
    }

    pub fn savePrefixSnapshot(self: *Inkling2Model, a: std.mem.Allocator, tokens: []const u32) !PrefixSnapshot {
        try self.flushPendingDSparkCommit();
        if (self.pos == 0 or tokens.len != @as(usize, self.pos)) return error.InvalidConfig;

        var snap = PrefixSnapshot{
            .tokens = try a.dupe(u32, tokens),
            .pos = self.pos,
            .local_win = @min(self.pos, SWA_WINDOW),
        };
        errdefer snap.deinit(a, self.ctx);

        const g_head_bytes: usize = @as(usize, self.pos) * @as(usize, HEAD_DIM) * 2;
        const g_visit_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * g_head_bytes);
        const l_head_bytes: usize = @as(usize, snap.local_win) * @as(usize, HEAD_DIM) * 2;
        const l_visit_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * l_head_bytes);
        const n_local_visits: usize = NUM_VISITS - 8;

        if (self.global_pages) |pool| {
            snap.global_pages = try pool.snapshot(self.pos);
        } else {
            for (0..8) |gi| {
                snap.global_k_bufs[gi] = try self.ctx.allocDeviceBuffer(g_visit_bytes);
                snap.global_v_bufs[gi] = try self.ctx.allocDeviceBuffer(g_visit_bytes);
            }
        }
        snap.local_kv_buf = try self.ctx.allocDeviceBuffer(n_local_visits * 2 * l_visit_bytes);
        snap.conv_hist_buf = try self.ctx.allocDeviceBuffer(self.conv_hist_buf.len);

        const cb = self.ctx.beginCommandBuffer();
        const g_ring_head_stride: u64 = @as(u64, self.global_ring) * @as(u64, HEAD_DIM) * 2;
        const l_ring_head_stride: u64 = @as(u64, self.local_ring) * @as(u64, HEAD_DIM) * 2;
        const row_bytes: u64 = @as(u64, HEAD_DIM) * 2;
        const start_slot: u32 = (self.pos - snap.local_win) % self.local_ring;
        const first_len: u32 = @min(snap.local_win, self.local_ring - start_slot);
        const second_len: u32 = snap.local_win - first_len;

        var gi: usize = 0;
        var li: usize = 0;
        for (0..NUM_VISITS) |vi| {
            if (visitSchedule(vi).is_global) {
                if (snap.global_pages != null) continue;
                for (0..NUM_KV_HEADS) |kvh| {
                    const src_off = @as(u64, kvh) * g_ring_head_stride;
                    const dst_off = @as(u64, kvh) * @as(u64, g_head_bytes);
                    cb.copyBuffer(snap.global_k_bufs[gi], dst_off, self.visit_k_buf[vi], src_off, g_head_bytes);
                    cb.copyBuffer(snap.global_v_bufs[gi], dst_off, self.visit_v_buf[vi], src_off, g_head_bytes);
                }
                gi += 1;
            } else {
                const dst_k_base: u64 = @as(u64, li * 2) * @as(u64, l_visit_bytes);
                const dst_v_base: u64 = @as(u64, li * 2 + 1) * @as(u64, l_visit_bytes);
                for (0..NUM_KV_HEADS) |kvh| {
                    const head_base = @as(u64, kvh) * l_ring_head_stride;
                    const dst_head = @as(u64, kvh) * @as(u64, l_head_bytes);
                    const s1_off = head_base + @as(u64, start_slot) * row_bytes;
                    const s1_len = @as(u64, first_len) * row_bytes;
                    cb.copyBuffer(snap.local_kv_buf, dst_k_base + dst_head, self.visit_k_buf[vi], self.visit_k_off[vi] + s1_off, s1_len);
                    cb.copyBuffer(snap.local_kv_buf, dst_v_base + dst_head, self.visit_v_buf[vi], self.visit_v_off[vi] + s1_off, s1_len);
                    if (second_len > 0) {
                        const s2_len = @as(u64, second_len) * row_bytes;
                        cb.copyBuffer(snap.local_kv_buf, dst_k_base + dst_head + s1_len, self.visit_k_buf[vi], self.visit_k_off[vi] + head_base, s2_len);
                        cb.copyBuffer(snap.local_kv_buf, dst_v_base + dst_head + s1_len, self.visit_v_buf[vi], self.visit_v_off[vi] + head_base, s2_len);
                    }
                }
                li += 1;
            }
        }
        cb.copyBuffer(snap.conv_hist_buf, 0, self.conv_hist_buf, 0, self.conv_hist_buf.len);
        if (self.dspark_drafter) |*ds| {
            snap.dspark_snap = try ds.saveSnapshot(cb);
        }
        try cb.commit();
        try self.ctx.waitIdle();
        return snap;
    }

    fn sharedPrefixFingerprint(self: *const Inkling2Model) u64 {
        const source_fingerprint = comptime source: {
            @setEvalBranchQuota(40000000);
            var source = std.hash.Wyhash.init(0);
            source.update(@embedFile("inkling2.zig"));
            source.update(@embedFile("dspark.zig"));
            source.update(@embedFile("dflash2_ink2.zig"));
            source.update(@embedFile("kernels_inkling2.zig"));
            source.update(@embedFile("kernels_inkling2_prefill.zig"));
            source.update(@embedFile("kernels_dspark.zig"));
            break :source source.final();
        };
        var key = std.hash.Wyhash.init(source_fingerprint);
        const draft_fingerprint = if (self.dspark_drafter) |*d| d.snapshotFingerprint() else 0;
        inline for (.{
            self.w.model_fingerprint, draft_fingerprint,           self.max_context,             self.prefill_chunk_rows,
            self.ctx.caps.vendor_id,  self.ctx.caps.device_id,     self.ctx.caps.driver_version, self.use_wmma,
            self.use_tfq3,            self.dspark_drafter != null,
        }) |value| key.update(std.mem.asBytes(&value));
        const env = DispatchEnv.capture();
        inline for (@typeInfo(DispatchEnv).@"struct".field_names) |name| {
            key.update(@field(env, name) orelse "");
            key.update("\x00");
        }
        return key.final();
    }

    pub fn sharedPrefixDiskPath(self: *const Inkling2Model, a: std.mem.Allocator, dir: []const u8) ![]u8 {
        var name: [80]u8 = undefined;
        const file = try std.fmt.bufPrint(&name, "inkling2-shared-{x:0>16}.kv", .{self.w.model_fingerprint});
        return std.fs.path.join(a, &.{ dir, file });
    }

    pub fn writeSharedPrefixSnapshot(self: *Inkling2Model, path: []const u8, snap: *const PrefixSnapshot) !void {
        if (snap.pos == 0 or snap.pos > shared_prefix_max_tokens or snap.tokens.len != snap.pos) return error.InvalidPrefixSnapshot;
        var writer = try CacheStreamWriter.beginRaw(self.a, path);
        const scratch = self.a.alloc(u8, 8 * 1024 * 1024) catch |err| {
            writer.abort();
            return err;
        };
        defer self.a.free(scratch);
        self.writeSharedPrefixBody(&writer, scratch, snap) catch |err| {
            writer.abort();
            return err;
        };
        try writer.finish();
    }

    fn writeSharedPrefixBody(self: *Inkling2Model, writer: *CacheStreamWriter, scratch: []u8, snap: *const PrefixSnapshot) !void {
        var hash = PrefixChecksum.init(.{});
        const header: SharedPrefixHeader = .{
            .compatibility = self.sharedPrefixFingerprint(),
            .tokens = snap.pos,
            .draft_tokens = if (snap.dspark_snap) |ds| ds.committed else 0,
            .has_draft = @intFromBool(snap.dspark_snap != null),
        };
        const ids_bytes = std.mem.sliceAsBytes(snap.tokens);
        hash.update(std.mem.asBytes(&header));
        hash.update(ids_bytes);
        try writer.writeAll(std.mem.asBytes(&header));
        try writer.writeAll(ids_bytes);
        if (snap.global_pages != null) {
            if (self.pos != snap.pos) return error.InvalidPrefixSnapshot;
            const head_bytes = @as(usize, snap.pos) * HEAD_DIM * 2;
            const head_stride = @as(usize, self.global_ring) * HEAD_DIM * 2;
            for (self.global_pages.?.buffers) |buffer| {
                for (0..NUM_KV_HEADS) |head| {
                    try writeSnapshotRange(self.ctx, writer, &hash, scratch, buffer, head * head_stride, head_bytes);
                }
            }
        } else {
            for (snap.global_k_bufs, snap.global_v_bufs) |k, v| {
                try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, k);
                try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, v);
            }
        }
        try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, snap.local_kv_buf);
        try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, snap.conv_hist_buf);
        if (snap.dspark_snap) |ds| {
            try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, ds.local_kv);
            if (ds.global_pages != null) {
                switch (self.dspark_drafter.?) {
                    .dspark => |*drafter| {
                        if (drafter.committed != ds.committed) return error.InvalidPrefixSnapshot;
                        const sizes = drafter.snapshotBufferSizes(ds.committed);
                        for (drafter.global_pages.?.buffers, sizes[1..3]) |buffer, bytes| {
                            try writeSnapshotRange(self.ctx, writer, &hash, scratch, buffer, 0, bytes);
                        }
                    },
                    .dflash2 => return error.InvalidPrefixSnapshot,
                }
            } else {
                try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, ds.global_k);
                try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, ds.global_v);
            }
            try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, ds.newest_f_buf);
        }
        try writer.writeAll(&hash.finalResult());
    }

    pub fn readSharedPrefixSnapshot(self: *Inkling2Model, path: []const u8) !PrefixSnapshot {
        const mapped = try os.mapFileReadOnly(self.a, path);
        defer os.unmapFile(mapped);
        if (mapped.len < @sizeOf(SharedPrefixHeader) + PrefixChecksum.digest_length) return error.InvalidPrefixSnapshot;
        const h = std.mem.bytesToValue(SharedPrefixHeader, mapped[0..@sizeOf(SharedPrefixHeader)]);
        if (!std.mem.eql(u8, &h.magic, "VKTFKV01") or h.compatibility != self.sharedPrefixFingerprint() or h.reserved != 0 or
            h.tokens == 0 or h.tokens > @min(self.max_context, shared_prefix_max_tokens) or
            h.has_draft != @as(u32, @intFromBool(self.dspark_drafter != null)) or h.draft_tokens > h.tokens or
            (h.has_draft == 0 and h.draft_tokens != 0)) return error.InvalidPrefixSnapshot;

        const local_win = @min(h.tokens, SWA_WINDOW);
        const global_bytes = align256(@as(usize, NUM_KV_HEADS) * h.tokens * HEAD_DIM * 2);
        const local_bytes = 2 * (NUM_VISITS - 8) * align256(@as(usize, NUM_KV_HEADS) * local_win * HEAD_DIM * 2);
        const conv_bytes = self.conv_hist_buf.len;
        const sizes: [4]usize = if (self.dspark_drafter) |*d| d.snapshotBufferSizes(h.draft_tokens) else @splat(0);
        const token_bytes = @as(usize, h.tokens) * @sizeOf(u32);
        const body_len = @sizeOf(SharedPrefixHeader) + token_bytes + 16 * global_bytes + local_bytes +
            conv_bytes + sizes[0] + sizes[1] + sizes[2] + sizes[3];
        if (mapped.len != body_len + PrefixChecksum.digest_length) return error.InvalidPrefixSnapshot;
        const body = mapped[0..body_len];
        var hash: [PrefixChecksum.digest_length]u8 = undefined;
        PrefixChecksum.hash(body, &hash, .{});
        if (!std.mem.eql(u8, &hash, mapped[body_len..])) return error.InvalidPrefixSnapshot;

        var off: usize = @sizeOf(SharedPrefixHeader);
        var snap: PrefixSnapshot = .{
            .pos = h.tokens,
            .local_win = local_win,
            .tokens = try self.a.alloc(u32, h.tokens),
        };
        errdefer snap.deinit(self.a, self.ctx);
        @memcpy(std.mem.sliceAsBytes(snap.tokens), body[off..][0..token_bytes]);
        off += token_bytes;
        for (snap.tokens) |id| if (id >= self.w.vocab_size) return error.InvalidPrefixSnapshot;

        for (&snap.global_k_bufs, &snap.global_v_bufs) |*k, *v| {
            k.* = try readSnapshotBuffer(self.ctx, body, &off, global_bytes);
            v.* = try readSnapshotBuffer(self.ctx, body, &off, global_bytes);
        }
        snap.local_kv_buf = try readSnapshotBuffer(self.ctx, body, &off, local_bytes);
        snap.conv_hist_buf = try readSnapshotBuffer(self.ctx, body, &off, conv_bytes);
        if (h.has_draft != 0) {
            snap.dspark_snap = .{ .committed = h.draft_tokens };
            const ds = &snap.dspark_snap.?;
            ds.local_kv = try readSnapshotBuffer(self.ctx, body, &off, sizes[0]);
            ds.global_k = try readSnapshotBuffer(self.ctx, body, &off, sizes[1]);
            ds.global_v = try readSnapshotBuffer(self.ctx, body, &off, sizes[2]);
            ds.newest_f_buf = try readSnapshotBuffer(self.ctx, body, &off, sizes[3]);
        }
        if (self.global_pages) |pool| {
            try self.restorePrefixSnapshot(&snap);
            snap.global_pages = try pool.snapshot(snap.pos);
            for (&snap.global_k_bufs, &snap.global_v_bufs) |*k, *v| {
                self.ctx.freeBuffer(k.*);
                self.ctx.freeBuffer(v.*);
                k.* = .{};
                v.* = .{};
            }
            if (snap.dspark_snap) |*ds| try self.dspark_drafter.?.retainRestoredPages(ds);
            self.reset();
        }
        return snap;
    }

    pub fn restorePrefixSnapshot(self: *Inkling2Model, snap: *const PrefixSnapshot) !void {
        if (self.global_pages) |pool| {
            if (self.dspark_drafter) |*ds| {
                if (snap.dspark_snap) |*saved| {
                    try ds.prepareSnapshotRestore(saved);
                } else {
                    try ds.ensureCapacity(snap.pos);
                }
            }
            if (snap.global_pages) |*saved| {
                try pool.restore(saved);
            } else {
                try pool.prepareWrite(0, snap.pos);
            }
        } else {
            try self.ensureGlobalKvCapacity(snap.pos);
        }
        self.pending_dspark_commit = null;
        self.has_logits = false;
        self.logits_softcapped = false;

        const g_head_bytes: usize = @as(usize, snap.pos) * @as(usize, HEAD_DIM) * 2;
        const l_head_bytes: usize = @as(usize, snap.local_win) * @as(usize, HEAD_DIM) * 2;
        const l_visit_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * l_head_bytes);
        const g_ring_head_stride: u64 = @as(u64, self.global_ring) * @as(u64, HEAD_DIM) * 2;
        const l_ring_head_stride: u64 = @as(u64, self.local_ring) * @as(u64, HEAD_DIM) * 2;
        const row_bytes: u64 = @as(u64, HEAD_DIM) * 2;
        const start_slot: u32 = (snap.pos - snap.local_win) % self.local_ring;
        const first_len: u32 = @min(snap.local_win, self.local_ring - start_slot);
        const second_len: u32 = snap.local_win - first_len;

        const cb = self.ctx.beginCommandBuffer();
        var gi: usize = 0;
        var li: usize = 0;
        for (0..NUM_VISITS) |vi| {
            if (visitSchedule(vi).is_global) {
                if (snap.global_pages != null) continue;
                for (0..NUM_KV_HEADS) |kvh| {
                    const dst_off = @as(u64, kvh) * g_ring_head_stride;
                    const src_off = @as(u64, kvh) * @as(u64, g_head_bytes);
                    cb.copyBuffer(self.visit_k_buf[vi], dst_off, snap.global_k_bufs[gi], src_off, g_head_bytes);
                    cb.copyBuffer(self.visit_v_buf[vi], dst_off, snap.global_v_bufs[gi], src_off, g_head_bytes);
                }
                gi += 1;
            } else {
                const src_k_base: u64 = @as(u64, li * 2) * @as(u64, l_visit_bytes);
                const src_v_base: u64 = @as(u64, li * 2 + 1) * @as(u64, l_visit_bytes);
                for (0..NUM_KV_HEADS) |kvh| {
                    const head_base = @as(u64, kvh) * l_ring_head_stride;
                    const src_head = @as(u64, kvh) * @as(u64, l_head_bytes);
                    const s1_off = head_base + @as(u64, start_slot) * row_bytes;
                    const s1_len = @as(u64, first_len) * row_bytes;
                    cb.copyBuffer(self.visit_k_buf[vi], self.visit_k_off[vi] + s1_off, snap.local_kv_buf, src_k_base + src_head, s1_len);
                    cb.copyBuffer(self.visit_v_buf[vi], self.visit_v_off[vi] + s1_off, snap.local_kv_buf, src_v_base + src_head, s1_len);
                    if (second_len > 0) {
                        const s2_len = @as(u64, second_len) * row_bytes;
                        cb.copyBuffer(self.visit_k_buf[vi], self.visit_k_off[vi] + head_base, snap.local_kv_buf, src_k_base + src_head + s1_len, s2_len);
                        cb.copyBuffer(self.visit_v_buf[vi], self.visit_v_off[vi] + head_base, snap.local_kv_buf, src_v_base + src_head + s1_len, s2_len);
                    }
                }
                li += 1;
            }
        }
        cb.copyBuffer(self.conv_hist_buf, 0, snap.conv_hist_buf, 0, self.conv_hist_buf.len);
        if (self.dspark_drafter) |*ds| {
            if (snap.dspark_snap) |*dsn| {
                ds.restoreSnapshot(cb, dsn);
            }
        }
        try cb.commit();
        try self.ctx.waitIdle();

        self.pos = snap.pos;
        if (self.dspark_drafter) |*ds| {
            ds.reset();
            if (snap.dspark_snap) |dsn| ds.setCommitted(dsn.committed);
            ds.configureForPrompt(snap.tokens);
        }
    }

    pub fn reset(self: *Inkling2Model) void {
        self.pos = 0;
        self.has_logits = false;
        self.logits_softcapped = false;
        self.pending_dspark_commit = null;
        self.dspark_prof_steps = 0;
        if (self.dspark_drafter) |*ds| ds.reset();
        if (self.conv_hist_buf.len == 0) return;

        if (self.conv_hist_buf.ptr) |ptr| {
            if (self.conv_hist_buf.coherent) {
                @memset(ptr[0..self.conv_hist_buf.len], 0);
                return;
            }
        }

        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        const words: u32 = @intCast(self.conv_hist_buf.len / 4);
        enc.setPipeline(self.p.zero_u32);
        enc.setBuffer(self.conv_hist_buf, 0, 0);
        enc.setU32Pair(words, 0, 1);
        enc.dispatchGroups(ceilDiv(words, 256), 1, 1);
        enc.end();
        cb.commit() catch return;
        self.ctx.waitIdle() catch {};
    }

    pub fn stats(self: *const Inkling2Model) Stats {
        return .{
            .weight_bytes = self.w.weight_bytes,
            .cache_hit = self.w.cache_hit,
            .eos_id = self.w.eos_id,
            .vocab_size = self.w.vocab_size,
            .unpadded_vocab = self.w.unpadded_vocab,
            .max_context = self.max_context,
        };
    }

    fn encodeConvRollback(self: *const Inkling2Model, enc: *gpu.Encoder, pending: PendingDSparkCommit) void {
        if (pending.count < pending.m) {
            enc.setPipeline(self.conv_rollback_pipe.?);
            enc.setBuffer(self.conv_hist_backup.?, 0, 0);
            enc.setBuffer(self.conv_trace_buf.?, 0, 1);
            enc.setBuffer(self.conv_hist_buf, 0, 2);
            enc.setU32Pair(pending.count, kdsp.BLOCK_ROWS, 3);
            enc.dispatchGroups(ceilDiv(NUM_VISITS * kdsp.CONV_VISIT_SITE_COLS, kdsp.VEC_WG_SIZE), 1, 1);
        }
    }

    fn encodePendingDSparkCommit(self: *Inkling2Model, enc: *gpu.Encoder) void {
        const pending = self.pending_dspark_commit orelse return;
        self.pending_dspark_commit = null;
        if (pending.count < pending.m) {
            self.encodeConvRollback(enc, pending);
            enc.barrier();
        }
        self.dspark_drafter.?.absorb(enc, self.taps_buf.?.view(0), pending.pos0, pending.count, self.targetRefs());
    }

    pub fn flushDSpark(self: *Inkling2Model) !void {
        try self.flushPendingDSparkCommit();
    }

    fn flushPendingDSparkCommit(self: *Inkling2Model) !void {
        if (self.pending_dspark_commit == null) return;
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        self.encodePendingDSparkCommit(&enc);
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();
    }

    pub fn prefill(self: *Inkling2Model, tokens: []const u32, need_logits: bool) !void {
        if (tokens.len == 0) return error.EmptyPrompt;
        try self.flushPendingDSparkCommit();
        if (@as(usize, self.pos) + tokens.len > self.max_context) return error.ContextLengthExceeded;
        try self.ensureGlobalKvCapacity(@intCast(@as(usize, self.pos) + tokens.len));
        if (self.dspark_drafter) |*ds| {
            ds.configureForPrompt(tokens);
        }

        var off: usize = 0;
        while (off < tokens.len) {
            const n: usize = @min(tokens.len - off, self.prefill_chunk_rows);
            const is_last = (off + n == tokens.len);
            try self.forwardChunk(tokens[off .. off + n], need_logits and is_last);
            off += n;
        }
    }

    pub fn decodeStep(self: *Inkling2Model, tok: u32, need_logits: bool) !void {
        try self.flushPendingDSparkCommit();
        try self.ensureGlobalKvCapacity(self.pos + 1);
        const one = [1]u32{tok};
        try self.forwardChunk(&one, need_logits);
    }

    pub fn forwardSpeculativeStep(self: *Inkling2Model, anchor_tok: u32, draft_depth: u32, out_tokens: []u32) !SpeculativeStepResult {
        if (self.dspark_drafter == null) return error.DSparkNotAttached;
        if (out_tokens.len == 0) return error.InvalidConfig;
        const pos0 = self.pos;
        if (pos0 >= self.max_context) return error.ContextLengthExceeded;
        if (anchor_tok >= self.w.vocab_size) return error.InvalidToken;

        const rem_ctx: u32 = self.max_context - pos0;
        const max_out: u32 = @intCast(@min(out_tokens.len, @as(usize, kdsp.BLOCK_ROWS)));
        const max_emit: u32 = @min(rem_ctx, max_out);
        try self.ensureGlobalKvCapacity(pos0 + max_emit);
        const max_draft: u32 = if (max_emit > 1) @min(draft_depth, @min(kdsp.MAX_DRAFT_DEPTH, max_emit - 1)) else 0;
        const dspark_prof = (self.dspark_prof_steps < 10) and
            (if (os.getEnv("VULKAN_TF_DSPARK_PROFILE")) |v| (v.len > 0 and v[0] == '1') else false);

        const dspark_thresh_env = os.getEnv("VULKAN_TF_DSPARK_THRESH");
        const dspark_gamma_env = os.getEnv("VULKAN_TF_DSPARK_GAMMA");
        const use_dspark_overlap = useDsparkOverlap(os.getEnv("VULKAN_TF_DSPARK_OVERLAP"));
        const reach_thresh = computeSafeReachEarlyExitThresh(dspark_thresh_env, dspark_gamma_env);
        const t0_ns: u64 = if (dspark_prof) os.nowNs() else 0;
        var draft_buf: [kdsp.MAX_DRAFT_DEPTH]u32 = @splat(0);
        var prob_buf: [kdsp.MAX_DRAFT_DEPTH]f32 = @splat(0.0);
        var k: usize = 0;
        if (self.pending_dspark_commit != null or max_draft > 0) {
            if (max_draft > 0) try self.dspark_drafter.?.prepareAnchor(anchor_tok);
            const refs = self.targetRefs();
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            if (use_dspark_overlap and self.pending_dspark_commit != null and max_draft > 0) {
                const pending = self.pending_dspark_commit.?;
                self.pending_dspark_commit = null;
                self.encodeConvRollback(&enc, pending);
                if (self.dspark_drafter.?.isDflash2() and pending.count < pending.m) enc.barrier();
                self.dspark_drafter.?.encodeAbsorbAndDraftWithThresh(
                    &enc,
                    self.taps_buf.?.view(0),
                    pending.pos0,
                    pending.count,
                    anchor_tok,
                    pos0,
                    max_draft,
                    refs,
                    reach_thresh,
                );
            } else {
                self.encodePendingDSparkCommit(&enc);
                if (max_draft > 0) {
                    self.dspark_drafter.?.encodeDraftBlockWithThresh(&enc, anchor_tok, pos0, max_draft, refs, reach_thresh);
                }
            }
            enc.end();
            try cb.commit();
            try self.ctx.waitIdle();
            if (max_draft > 0) {
                k = try self.dspark_drafter.?.readDraftedTokensWithProbs(max_draft, draft_buf[0..max_draft], prob_buf[0..max_draft]);
            }
        }
        const t1_ns: u64 = if (dspark_prof) os.nowNs() else 0;

        const verify_k: usize = if (self.dspark_drafter.?.isDflash2() and dspark_thresh_env == null and dspark_gamma_env == null)
            computeOptimalDraftCountGamma(prob_buf[0..k], DEFAULT_DFLASH2_GAMMA)
        else
            selectDraftVerifyCountWithGamma(
                prob_buf[0..k],
                dspark_thresh_env,
                dspark_gamma_env,
            );

        var verify_ids: [kdsp.BLOCK_ROWS]u32 = undefined;
        verify_ids[0] = anchor_tok;
        for (0..verify_k) |i| verify_ids[i + 1] = draft_buf[i];
        const m: usize = verify_k + 1;

        try self.forwardChunkOpts(verify_ids[0..m], .{
            .need_logits = false,
            .capture_taps = true,
            .absorb_taps = false,
            .trace_conv = true,
            .all_logits = true,
        });

        var t_next: [kdsp.BLOCK_ROWS]u32 = @splat(0);
        try self.ctx.download(self.out_tok_buf, 0, std.mem.sliceAsBytes(t_next[0..m]));

        var count: usize = 0;
        var matched: usize = 0;
        var all_matched = true;
        for (0..verify_k) |i| {
            out_tokens[count] = t_next[i];
            count += 1;
            if (t_next[i] == draft_buf[i]) {
                matched += 1;
            } else {
                all_matched = false;
                break;
            }
        }
        if (all_matched) {
            out_tokens[count] = t_next[verify_k];
            count += 1;
        }

        const t2_ns: u64 = if (dspark_prof) os.nowNs() else 0;
        if (dspark_prof) {
            var pbuf: [256]u8 = undefined;
            const cd_ms: f64 = if (t1_ns >= t0_ns) @as(f64, @floatFromInt(t1_ns - t0_ns)) / 1_000_000.0 else 0.0;
            const vf_ms: f64 = if (t2_ns >= t1_ns) @as(f64, @floatFromInt(t2_ns - t1_ns)) / 1_000_000.0 else 0.0;
            const p0: f32 = if (k > 0) prob_buf[0] else 0.0;
            const line = std.fmt.bufPrint(&pbuf, "DSPARK_PROF pos={d} commit_draft={d:.2}ms verify={d:.2}ms matched={d}/{d} kept={d}/{d} p0={d:.3}\n", .{
                pos0,
                cd_ms,
                vf_ms,
                matched,
                verify_k,
                verify_k,
                k,
                p0,
            }) catch "";
            os.writeStderr(line);
            self.dspark_prof_steps += 1;
        }

        self.pos = pos0 + @as(u32, @intCast(count));
        self.has_logits = false;
        self.logits_softcapped = false;
        self.pending_dspark_commit = .{ .pos0 = pos0, .count = @intCast(count), .m = @intCast(m) };
        return .{ .count = count, .drafted = verify_k, .accepted = matched };
    }

    fn buildTargetDistForVerifyRow(
        self: *Inkling2Model,
        row_idx: usize,
        greedy_id: u32,
        sampler_cfg: sampler.SamplingParams,
        counts_opt: ?*const std.AutoHashMap(u32, u32),
    ) !sampler.SparseDist {
        const out_vocab: usize = @intCast(self.w.unpadded_vocab);
        try self.ctx.download(
            self.verify_logits_buf.?,
            row_idx * out_vocab * 4,
            std.mem.sliceAsBytes(self.host_logits[0..out_vocab]),
        );

        if (counts_opt == null) {
            var g_id: u32 = if (greedy_id < self.w.unpadded_vocab) greedy_id else 0;
            var max_v: f32 = if (g_id < self.w.unpadded_vocab) self.host_logits[g_id] else -std.math.inf(f32);
            if (!std.math.isFinite(max_v)) {
                max_v = -std.math.inf(f32);
                for (self.host_logits[0..out_vocab], 0..) |v, idx| {
                    if (std.math.isFinite(v) and v > max_v) {
                        max_v = v;
                        g_id = @intCast(idx);
                    }
                }
            }
            return sampler.SparseDist.build(self.a, self.host_logits[0..out_vocab], g_id, max_v, sampler_cfg);
        }

        const counts = counts_opt.?;
        const rep = if (sampler_cfg.repetition_penalty > 0.0) sampler_cfg.repetition_penalty else 1.0;
        var adj_max: f32 = -std.math.inf(f32);
        var adj_greedy: u32 = if (greedy_id < self.w.unpadded_vocab) greedy_id else 0;
        for (self.host_logits[0..out_vocab], 0..) |*slot, idx| {
            var v = slot.*;
            if (!std.math.isFinite(v)) continue;
            if (counts.get(@intCast(idx))) |cnt| {
                if (cnt > 0) {
                    if (rep != 1.0) {
                        v = if (v > 0.0) v / rep else v * rep;
                    }
                    v -= sampler_cfg.presence_penalty + sampler_cfg.frequency_penalty * @as(f32, @floatFromInt(cnt));
                    slot.* = v;
                }
            }
            if (v > adj_max) {
                adj_max = v;
                adj_greedy = @intCast(idx);
            }
        }
        return sampler.SparseDist.build(self.a, self.host_logits[0..out_vocab], adj_greedy, adj_max, sampler_cfg);
    }

    pub fn forwardSpeculativeStepSampled(
        self: *Inkling2Model,
        anchor_tok: u32,
        draft_depth: u32,
        sampler_cfg: sampler.SamplingParams,
        rng: *sampler.Rng,
        recent: []const u32,
        out_tokens: []u32,
    ) !SpeculativeStepResult {
        if (self.dspark_drafter == null) return error.DSparkNotAttached;
        const has_penalties = recent.len > 0 and
            ((sampler_cfg.repetition_penalty != 1.0 and sampler_cfg.repetition_penalty > 0.0) or
                sampler_cfg.frequency_penalty != 0.0 or sampler_cfg.presence_penalty != 0.0);
        if (sampler_cfg.temperature <= 1e-6 and !has_penalties) {
            return self.forwardSpeculativeStep(anchor_tok, draft_depth, out_tokens);
        }
        if (out_tokens.len == 0) return error.InvalidConfig;
        const pos0 = self.pos;
        if (pos0 >= self.max_context) return error.ContextLengthExceeded;
        if (anchor_tok >= self.w.vocab_size) return error.InvalidToken;

        const rem_ctx: u32 = self.max_context - pos0;
        const max_out: u32 = @intCast(@min(out_tokens.len, @as(usize, kdsp.BLOCK_ROWS)));
        const max_emit: u32 = @min(rem_ctx, max_out);
        try self.ensureGlobalKvCapacity(pos0 + max_emit);
        const max_draft: u32 = if (max_emit > 1) @min(draft_depth, @min(kdsp.MAX_DRAFT_DEPTH, max_emit - 1)) else 0;

        const dspark_thresh_env = os.getEnv("VULKAN_TF_DSPARK_THRESH");
        const dspark_gamma_env = os.getEnv("VULKAN_TF_DSPARK_GAMMA");
        const use_dspark_overlap = useDsparkOverlap(os.getEnv("VULKAN_TF_DSPARK_OVERLAP"));
        const reach_thresh = computeSafeReachEarlyExitThresh(dspark_thresh_env, dspark_gamma_env);

        var draft_buf: [kdsp.MAX_DRAFT_DEPTH]u32 = @splat(0);
        var prob_buf: [kdsp.MAX_DRAFT_DEPTH]f32 = @splat(0.0);
        var draft_dists: [kdsp.MAX_DRAFT_DEPTH]sampler.SparseDist = @splat(.{});
        defer for (&draft_dists) |*sd| sd.deinit(self.a);

        var k: usize = 0;
        const is_df2 = self.dspark_drafter.?.isDflash2();
        if (self.pending_dspark_commit != null or max_draft > 0) {
            if (max_draft > 0) try self.dspark_drafter.?.prepareAnchor(anchor_tok);
            const refs = self.targetRefs();
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            if (use_dspark_overlap and self.pending_dspark_commit != null and max_draft > 0) {
                const pending = self.pending_dspark_commit.?;
                self.pending_dspark_commit = null;
                self.encodeConvRollback(&enc, pending);
                if (is_df2 and pending.count < pending.m) enc.barrier();
                self.dspark_drafter.?.encodeAbsorbAndDraftWithThresh(
                    &enc,
                    self.taps_buf.?.view(0),
                    pending.pos0,
                    pending.count,
                    anchor_tok,
                    pos0,
                    max_draft,
                    refs,
                    reach_thresh,
                );
            } else {
                self.encodePendingDSparkCommit(&enc);
                if (max_draft > 0) {
                    self.dspark_drafter.?.encodeDraftBlockWithThresh(&enc, anchor_tok, pos0, max_draft, refs, reach_thresh);
                }
            }
            enc.end();
            try cb.commit();
            try self.ctx.waitIdle();

            if (max_draft > 0) {
                switch (self.dspark_drafter.?) {
                    .dflash2 => |*df2| {
                        k = try df2.readDraftedSampled(self.a, max_draft, sampler_cfg, rng, draft_buf[0..max_draft], draft_dists[0..max_draft]);
                    },
                    .dspark => |*ds| {
                        k = try ds.readDraftedTokensWithProbs(max_draft, draft_buf[0..max_draft], prob_buf[0..max_draft]);
                        for (0..k) |i| {
                            try draft_dists[i].cands.append(self.a, .{ .id = draft_buf[i], .prob = 1.0 });
                        }
                    },
                }
            }
        }

        const verify_k: usize = if (is_df2) blk: {
            if (dspark_thresh_env != null or dspark_gamma_env != null) {
                var p_est: [kdsp.MAX_DRAFT_DEPTH]f32 = @splat(1.0);
                for (0..k) |i| {
                    var max_q: f32 = 0.0;
                    for (draft_dists[i].cands.items) |c| max_q = @max(max_q, c.prob);
                    p_est[i] = 0.50 + 0.50 * @min(max_q, @as(f32, 1.0));
                }
                break :blk selectDraftVerifyCountWithGamma(p_est[0..k], dspark_thresh_env, dspark_gamma_env);
            }
            var p_est: [kdsp.MAX_DRAFT_DEPTH]f32 = @splat(1.0);
            for (0..k) |i| {
                var max_q: f32 = 0.0;
                for (draft_dists[i].cands.items) |c| max_q = @max(max_q, c.prob);
                p_est[i] = 0.50 + 0.50 * @min(max_q, @as(f32, 1.0));
            }
            break :blk @min(k, @max(@as(usize, 2), computeOptimalDraftCountGamma(p_est[0..k], 1.0)));
        } else selectDraftVerifyCountWithGamma(prob_buf[0..k], dspark_thresh_env, dspark_gamma_env);

        var verify_ids: [kdsp.BLOCK_ROWS]u32 = undefined;
        verify_ids[0] = anchor_tok;
        for (0..verify_k) |i| verify_ids[i + 1] = draft_buf[i];
        const m: usize = verify_k + 1;

        try self.forwardChunkOpts(verify_ids[0..m], .{
            .need_logits = false,
            .capture_taps = true,
            .absorb_taps = false,
            .trace_conv = true,
            .all_logits = true,
            .softcap_all_logits = true,
        });

        var t_next: [kdsp.BLOCK_ROWS]u32 = @splat(0);
        try self.ctx.download(self.out_tok_buf, 0, std.mem.sliceAsBytes(t_next[0..m]));

        var counts_map = std.AutoHashMap(u32, u32).init(self.a);
        defer counts_map.deinit();
        if (has_penalties) {
            for (recent) |tid| {
                const gop = try counts_map.getOrPut(tid);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
        }
        const counts_ptr: ?*const std.AutoHashMap(u32, u32) = if (has_penalties) &counts_map else null;

        var count: usize = 0;
        var matched: usize = 0;
        var all_matched = true;
        for (0..verify_k) |i| {
            var p_dist = try self.buildTargetDistForVerifyRow(i, t_next[i], sampler_cfg, counts_ptr);
            defer p_dist.deinit(self.a);

            const d_tok = draft_buf[i];
            const p_d = p_dist.probOf(d_tok);
            const q_d = draft_dists[i].probOf(d_tok);
            const accept = (p_d >= q_d) or (q_d > 0.0 and rng.nextF32() * q_d < p_d);
            if (accept) {
                out_tokens[count] = d_tok;
                count += 1;
                matched += 1;
                if (has_penalties) {
                    const gop = try counts_map.getOrPut(d_tok);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
            } else {
                const corr = sampler.sampleResidual(&p_dist, &draft_dists[i], rng);
                out_tokens[count] = corr;
                count += 1;
                all_matched = false;
                break;
            }
        }
        if (all_matched) {
            var bonus_dist = try self.buildTargetDistForVerifyRow(verify_k, t_next[verify_k], sampler_cfg, counts_ptr);
            defer bonus_dist.deinit(self.a);
            out_tokens[count] = bonus_dist.sample(rng);
            count += 1;
        }

        self.pos = pos0 + @as(u32, @intCast(count));
        self.has_logits = false;
        self.logits_softcapped = false;
        self.pending_dspark_commit = .{ .pos0 = pos0, .count = @intCast(count), .m = @intCast(m) };
        return .{ .count = count, .drafted = verify_k, .accepted = matched };
    }

    pub fn argmaxNext(self: *Inkling2Model) !u32 {
        if (!self.has_logits) return error.NoLogitsAvailable;
        var out_tok: u32 = 0;
        try self.ctx.download(self.out_tok_buf, 0, std.mem.asBytes(&out_tok));
        return out_tok;
    }

    pub fn sampleNext(
        self: *Inkling2Model,
        sampler_cfg: sampler.SamplingParams,
        rng: *sampler.Rng,
        recent: []const u32,
    ) !u32 {
        if (!self.has_logits) return error.NoLogitsAvailable;
        const has_penalties = recent.len > 0 and
            ((sampler_cfg.repetition_penalty != 1.0 and sampler_cfg.repetition_penalty > 0.0) or
                sampler_cfg.frequency_penalty != 0.0 or sampler_cfg.presence_penalty != 0.0);
        if (sampler_cfg.temperature <= 1e-6 and !has_penalties) {
            return self.argmaxNext();
        }

        if (!self.logits_softcapped) {
            const out_vocab = self.w.unpadded_vocab;
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(self.p.softcap);
            enc.setBuffer(self.logits_buf, 0, 0);
            enc.setU32Pair(out_vocab, 0, 1);
            enc.dispatchGroups(ceilDiv(out_vocab, kink2.VEC_WG_SIZE), 1, 1);
            enc.end();
            try cb.commit();
            try self.ctx.waitIdle();
            self.logits_softcapped = true;
        }

        try self.ctx.download(self.logits_buf, 0, std.mem.sliceAsBytes(self.host_logits));
        if (!has_penalties) {
            return sampler.sampleF32(self.a, self.host_logits, sampler_cfg, rng, null);
        }

        var counts = std.AutoHashMap(u32, u32).init(self.a);
        defer counts.deinit();
        for (recent) |tid| {
            const gop = try counts.getOrPut(tid);
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
        return sampler.sampleF32(self.a, self.host_logits, sampler_cfg, rng, &counts);
    }

    fn convHistRef(self: *const Inkling2Model, slot: usize, site: usize) BufferRef {
        const site_off: usize = switch (site) {
            0 => CONV_SITE_OFF_K,
            1 => CONV_SITE_OFF_V,
            2 => CONV_SITE_OFF_ATTN,
            else => CONV_SITE_OFF_MLP,
        };
        return self.conv_hist_buf.view(slot * CONV_VISIT_STRIDE + site_off);
    }

    fn convTraceRef(self: *const Inkling2Model, slot: usize, site: usize) BufferRef {
        const site_elem_off: usize = switch (site) {
            0 => 0,
            1 => 1024,
            2 => 2048,
            else => 4352,
        };
        const visit_elems: usize = @as(usize, kdsp.BLOCK_ROWS) * @as(usize, kdsp.CONV_VISIT_SITE_COLS);
        const off_elems = slot * visit_elems + site_elem_off * @as(usize, kdsp.BLOCK_ROWS);
        return self.conv_trace_buf.?.view(off_elems * 4);
    }

    fn dispatchCaptureTap(self: *const Inkling2Model, enc: *gpu.Encoder, src_ref: BufferRef, ch: u32, rows: u32) void {
        enc.setPipeline(self.capture_tap_pipe.?);
        enc.setRef(src_ref, 0);
        enc.setBuffer(self.taps_buf.?, 0, 1);
        enc.setU32Pair(rows, HIDDEN_SIZE, 2);
        enc.setU32Pair(ch, 0, 3);
        enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kdsp.VEC_WG_SIZE), rows, 1);
    }

    fn msgWeightsRef(self: *const Inkling2Model, core: usize, role: usize, rows: u32) BufferRef {
        const entry: usize = core * 4 + role;
        return self.msg_weights_buf.view(entry * @as(usize, rows) * 2 * 4);
    }

    fn dispatchCopyRows(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        src: BufferRef,
        dst: BufferRef,
        rows: u32,
        h_dim: u32,
        src_row_stride: u32,
        src_elem_off: u32,
    ) void {
        enc.setPipeline(self.p.copy_rows_f32);
        enc.setRef(src, 0);
        enc.setRef(dst, 1);
        enc.setU32Pair(rows, h_dim, 2);
        enc.setU32Pair(src_row_stride, src_elem_off, 3);
        enc.dispatchGroups(ceilDiv(h_dim, 256), rows, 1);
    }

    fn dispatchRmsNorm(self: *const Inkling2Model, enc: *gpu.Encoder, x_ref: BufferRef, w_ref: BufferRef, out_ref: BufferRef, rows: u32) void {
        const pipe = if (self.cur_cfg.use_wave_rms and rows > 0 and rows <= 16 and self.p.rms_norm_wave != null)
            self.p.rms_norm_wave.?
        else
            self.p.rms_norm_f32;
        enc.setPipeline(pipe);
        enc.setRef(x_ref, 0);
        enc.setRef(w_ref, 1);
        enc.setRef(out_ref, 2);
        enc.setU32Pair(HIDDEN_SIZE, rows, 3);
        enc.setF32U32(RMS_EPS, 0, 4);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchRmsNormF16(self: *const Inkling2Model, enc: *gpu.Encoder, x_ref: BufferRef, w_ref: BufferRef, out_f16_ref: BufferRef, rows: u32) void {
        const pipe = if (self.cur_cfg.use_wave_rms and rows > 0 and rows <= 16 and self.p.rms_norm_wave != null)
            self.p.rms_norm_wave.?
        else
            self.p.rms_norm_f32;
        enc.setPipeline(pipe);
        enc.setRef(x_ref, 0);
        enc.setRef(w_ref, 1);
        enc.setRef(out_f16_ref, 2);
        enc.setU32Pair(HIDDEN_SIZE, rows, 3);
        enc.setF32U32(RMS_EPS, kops.RMS_FLAG_OUT_F16, 4);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchRmsNormF16InOut(self: *const Inkling2Model, enc: *gpu.Encoder, x_f16_ref: BufferRef, w_ref: BufferRef, out_f16_ref: BufferRef, rows: u32) void {
        enc.setPipeline(self.p.rms_norm_f16_inout.?);
        enc.setRef(x_f16_ref, 0);
        enc.setRef(w_ref, 1);
        enc.setRef(out_f16_ref, 2);
        enc.setU32Pair(HIDDEN_SIZE, rows, 3);
        enc.setF32U32(RMS_EPS, 0, 4);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchAttnRes(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        blocks_ref: BufferRef,
        partial_ref: BufferRef,
        query_ref: BufferRef,
        out_ref: BufferRef,
        rows: u32,
        n_blocks: u32,
        n_queries: u32,
        norm_w: ?BufferRef,
        norm_w_stride: u32,
        out_f16: bool,
    ) void {
        enc.setPipeline(self.p.attn_res);
        enc.setRef(blocks_ref, 0);
        enc.setRef(partial_ref, 1);
        enc.setRef(query_ref, 2);
        enc.setRef(out_ref, 3);
        enc.setU32Pair(rows, HIDDEN_SIZE, 4);
        enc.setU32Pair(n_blocks, n_queries, 5);
        if (norm_w) |nw| {
            enc.setRef(nw, 6);
            enc.setU32Pair(if (out_f16) kink2.ATTN_RES_NORM_F16 else 1, norm_w_stride, 7);
        } else {
            enc.setAddr(0, 6);
            enc.setU32Pair(0, 0, 7);
        }
        enc.dispatchGroups(n_queries, rows, 1);
    }

    fn dispatchLoopNormPair(self: *const Inkling2Model, enc: *gpu.Encoder, h_ref: BufferRef, msg_w_ref: BufferRef, hm_out: BufferRef, rows: u32) void {
        enc.setPipeline(self.p.loop_norm_pair);
        enc.setRef(h_ref, 0);
        enc.setBuffer(self.bank0_buf, 0, 1);
        enc.setBuffer(self.bank1_buf, 0, 2);
        enc.setRef(msg_w_ref, 3);
        enc.setRef(hm_out, 4);
        enc.setU32Pair(rows, HIDDEN_SIZE, 5);
        enc.dispatchGroups(2, rows, 1);
    }

    fn dispatchLoopCtrlDown(self: *const Inkling2Model, enc: *gpu.Encoder, hm_ref: BufferRef, down_w: BufferRef, zeta_out: BufferRef, rows: u32) void {
        enc.setPipeline(self.p.loop_ctrl_down);
        enc.setRef(hm_ref, 0);
        enc.setRef(down_w, 1);
        enc.setRef(zeta_out, 2);
        enc.setU32Pair(rows, 2 * HIDDEN_SIZE, 3);
        enc.dispatchGroups(GATE_RANK, rows, 1);
    }

    fn dispatchLoopCtrlApply(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        h_ref: BufferRef,
        msg_w_ref: BufferRef,
        zeta_ref: BufferRef,
        ctrl: ControllerWeights,
        out_ref: BufferRef,
        rows: u32,
    ) void {
        enc.setPipeline(self.p.loop_ctrl_apply);
        enc.setRef(h_ref, 0);
        enc.setBuffer(self.bank0_buf, 0, 1);
        enc.setBuffer(self.bank1_buf, 0, 2);
        enc.setRef(msg_w_ref, 3);
        enc.setRef(zeta_ref, 4);
        enc.setRef(ctrl.forget, 5);
        enc.setRef(ctrl.gain, 6);
        enc.setRef(out_ref, 7);
        enc.setU32Pair(rows, HIDDEN_SIZE, 8);
        enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, 16), rows, 1);
    }

    fn dispatchAttn(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        lw: *const LayerWeights,
        k_cache: BufferRef,
        v_cache: BufferRef,
        rows: u32,
        pos0: u32,
        ring: u32,
        swa: u32,
        out_f16: bool,
    ) void {
        if (rows >= 1 and rows <= ATTN_SPLIT_MAX_ROWS) {
            const kv_len: u32 = @min(pos0 + rows, if (swa > 0) swa else pos0 + rows);
            const use_multi = (rows >= 2) and (ring >= 16) and (kv_len >= 256) and (self.p.attn_decode_multi != null);
            const split_div: u32 = if (use_multi) 128 else 64;
            const num_splits: u32 = std.math.clamp(ceilDiv(kv_len, split_div), 1, ATTN_MAX_SPLITS);

            if (use_multi) {
                enc.setPipeline(self.p.attn_decode_multi.?);
                enc.setBuffer(self.q_f16_buf, 0, 0);
                enc.setBuffer(self.r_f16_buf, 0, 1);
                enc.setRef(k_cache, 2);
                enc.setRef(v_cache, 3);
                enc.setRef(lw.attn_rel_bias, 4);
                enc.setBuffer(self.attn_split_buf, 0, 5);
                enc.setU32Pair(pos0, ring, 6);
                enc.setU32Pair(swa, num_splits, 7);
                enc.setU32Pair(rows, 0, 8);
                enc.dispatchGroups(NUM_KV_HEADS, num_splits, 1);
            } else {
                enc.setPipeline(self.p.attn_decode);
                enc.setBuffer(self.q_f16_buf, 0, 0);
                enc.setBuffer(self.r_f16_buf, 0, 1);
                enc.setRef(k_cache, 2);
                enc.setRef(v_cache, 3);
                enc.setRef(lw.attn_rel_bias, 4);
                enc.setBuffer(self.attn_split_buf, 0, 5);
                enc.setU32Pair(pos0, ring, 6);
                enc.setU32Pair(swa, num_splits, 7);
                enc.dispatchGroups(NUM_KV_HEADS, num_splits, rows);
            }
            enc.barrier();

            enc.setPipeline(self.p.attn_decode_reduce);
            enc.setBuffer(self.attn_split_buf, 0, 0);
            enc.setBuffer(self.qgrs_buf, 0, 1);
            if (out_f16) {
                enc.setBuffer(self.x_f16_buf, 0, 2);
                enc.setU32Pair(num_splits | kink2.ATTN_DECODE_OUT_F16_BIT, 0, 3);
            } else {
                enc.setBuffer(self.attn_out_buf, 0, 2);
                enc.setU32Pair(num_splits, 0, 3);
            }
            enc.dispatchGroups(NUM_HEADS, 1, rows);
            enc.barrier();
            return;
        }

        if (rows >= 16 and self.use_wmma) {
            if (self.selectAttnPrefillPipe()) |attn_pipe| {
                enc.setPipeline(attn_pipe);
                enc.setBuffer(self.q_f16_buf, 0, 0);
                enc.setBuffer(self.r_f16_buf, 0, 1);
                enc.setRef(k_cache, 2);
                enc.setRef(v_cache, 3);
                enc.setRef(lw.attn_rel_bias, 4);
                enc.setBuffer(self.qgrs_buf, 0, 5);
                if (out_f16) {
                    enc.setBuffer(self.x_f16_buf, 0, 6);
                    enc.setU32Pair(rows, pos0, 7);
                    enc.setU32Pair(ring, swa | kink2.ATTN_PREFILL_OUT_F16_BIT, 8);
                } else {
                    enc.setBuffer(self.attn_out_buf, 0, 6);
                    enc.setU32Pair(rows, pos0, 7);
                    enc.setU32Pair(ring, swa, 8);
                }
                const attn_tile_m: u32 = if (self.cur_cfg.use_attn_bm64 and self.p.attn_prefill_wmma_bm64 != null)
                    kink2.ATTN_PREFILL_BM64
                else
                    kink2.ATTN_PREFILL_TILE_M;
                enc.dispatchGroups(NUM_HEADS, ceilDiv(rows, attn_tile_m), 1);
                enc.barrier();
                return;
            }
        }

        enc.setPipeline(self.p.attn);
        enc.setBuffer(self.q_f16_buf, 0, 0);
        enc.setBuffer(self.r_f16_buf, 0, 1);
        enc.setRef(k_cache, 2);
        enc.setRef(v_cache, 3);
        enc.setRef(lw.attn_rel_bias, 4);
        enc.setBuffer(self.qgrs_buf, 0, 5);
        enc.setBuffer(self.attn_out_buf, 0, 6);
        enc.setU32Pair(rows, pos0, 7);
        enc.setU32Pair(ring, swa, 8);
        enc.dispatchGroups(NUM_HEADS, rows, 1);
        enc.barrier();
    }

    fn dispatchLoopNormPairF16(self: *const Inkling2Model, enc: *gpu.Encoder, h_ref: BufferRef, msg_w_ref: BufferRef, hm_f16_out: BufferRef, rows: u32) void {
        enc.setPipeline(self.p.loop_norm_pair_f16.?);
        enc.setRef(h_ref, 0);
        enc.setBuffer(self.bank0_buf, 0, 1);
        enc.setBuffer(self.bank1_buf, 0, 2);
        enc.setRef(msg_w_ref, 3);
        enc.setRef(hm_f16_out, 4);
        enc.setU32Pair(rows, HIDDEN_SIZE, 5);
        enc.dispatchGroups(2, rows, 1);
    }

    fn dispatchLoopNormPairQkvF16(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        ar_q: BufferRef,
        ar_k: BufferRef,
        ar_v: BufferRef,
        msg_w_q: BufferRef,
        msg_w_k: BufferRef,
        msg_w_v: BufferRef,
        hm_f16_out: BufferRef,
        rows: u32,
    ) void {
        enc.setPipeline(self.p.loop_norm_pair_qkv_f16.?);
        enc.setRef(ar_q, 0);
        enc.setRef(ar_k, 1);
        enc.setRef(ar_v, 2);
        enc.setBuffer(self.bank0_buf, 0, 3);
        enc.setBuffer(self.bank1_buf, 0, 4);
        enc.setRef(msg_w_q, 5);
        enc.setRef(msg_w_k, 6);
        enc.setRef(msg_w_v, 7);
        enc.setRef(hm_f16_out, 8);
        enc.setU32Pair(rows, HIDDEN_SIZE, 9);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchLoopNormPairQkvF32(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        ar_q: BufferRef,
        ar_k: BufferRef,
        ar_v: BufferRef,
        msg_w_q: BufferRef,
        msg_w_k: BufferRef,
        msg_w_v: BufferRef,
        hm_f32_out: BufferRef,
        rows: u32,
    ) void {
        enc.setPipeline(self.p.loop_norm_pair_qkv_f32.?);
        enc.setRef(ar_q, 0);
        enc.setRef(ar_k, 1);
        enc.setRef(ar_v, 2);
        enc.setBuffer(self.bank0_buf, 0, 3);
        enc.setBuffer(self.bank1_buf, 0, 4);
        enc.setRef(msg_w_q, 5);
        enc.setRef(msg_w_k, 6);
        enc.setRef(msg_w_v, 7);
        enc.setRef(hm_f32_out, 8);
        enc.setU32Pair(rows, HIDDEN_SIZE, 9);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchLoopBlendRmsNorm(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        h_ref: BufferRef,
        msg_w_ref: BufferRef,
        f_ref: BufferRef,
        g_ref: BufferRef,
        norm_w: BufferRef,
        out_ref: BufferRef,
        rows: u32,
    ) void {
        enc.setPipeline(self.p.loop_blend_rms_norm.?);
        enc.setRef(h_ref, 0);
        enc.setBuffer(self.bank0_buf, 0, 1);
        enc.setBuffer(self.bank1_buf, 0, 2);
        enc.setRef(msg_w_ref, 3);
        enc.setRef(f_ref, 4);
        enc.setRef(g_ref, 5);
        enc.setRef(norm_w, 6);
        enc.setRef(out_ref, 7);
        enc.setU32Pair(rows, HIDDEN_SIZE, 8);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn selectLoopCtrlUpPipe(self: *const Inkling2Model) ?Pipeline {
        if (self.cur_cfg.use_lds_v4 and self.p.loop_ctrl_up_blend_wmma_k64_v4 != null)
            return self.p.loop_ctrl_up_blend_wmma_k64_v4;
        return self.p.loop_ctrl_up_blend_wmma;
    }

    fn loopCtrlUpSupportsF16(self: *const Inkling2Model) bool {
        return self.cur_cfg.use_lds_v4 and self.p.loop_ctrl_up_blend_wmma_k64_v4 != null;
    }

    fn dispatchLoopCtrlUpBlendWmma(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        h_ref: BufferRef,
        msg_w_ref: BufferRef,
        zeta_f16_off: usize,
        ctrl: ControllerWeights,
        out_ref: BufferRef,
        rows: u32,
        out_f16: bool,
    ) void {
        const is_k64_v4 = self.loopCtrlUpSupportsF16();
        const pipe = if (is_k64_v4) self.p.loop_ctrl_up_blend_wmma_k64_v4.? else self.p.loop_ctrl_up_blend_wmma.?;
        const h_packed: u32 = if (out_f16 and is_k64_v4) (HIDDEN_SIZE | kprefill.LOOP_CTRL_OUT_F16_BIT) else HIDDEN_SIZE;
        enc.setPipeline(pipe);
        enc.setRef(h_ref, 0);
        enc.setBuffer(self.bank0_buf, 0, 1);
        enc.setBuffer(self.bank1_buf, 0, 2);
        enc.setRef(msg_w_ref, 3);
        enc.setBuffer(self.x_f16_buf, zeta_f16_off, 4);
        enc.setRef(ctrl.forget, 5);
        enc.setRef(ctrl.gain, 6);
        enc.setRef(out_ref, 7);
        enc.setU32Pair(rows, h_packed, 8);
        enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kprefill.LOOP_CTRL_WMMA_TILE_N), ceilDiv(rows, kprefill.LOOP_CTRL_WMMA_TILE_M), 1);
    }

    fn dispatchLoopCtrlUpBlendQkvWmma(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        ar_q: BufferRef,
        msg_w_q: BufferRef,
        ctrls: [4]ControllerWeights,
        y0: BufferRef,
        rows: u32,
        is_global_u32: u32,
        out_f16: bool,
    ) void {
        const h_packed: u32 = if (out_f16) (HIDDEN_SIZE | kprefill.LOOP_CTRL_OUT_F16_BIT) else HIDDEN_SIZE;
        enc.setPipeline(self.p.loop_ctrl_up_blend_qkv_k64_v4.?);
        enc.setRef(ar_q, 0);
        enc.setBuffer(self.bank0_buf, 0, 1);
        enc.setBuffer(self.bank1_buf, 0, 2);
        enc.setRef(msg_w_q, 3);
        enc.setBuffer(self.x_f16_buf, 0, 4);
        enc.setRef(ctrls[0].forget, 5);
        enc.setRef(ctrls[1].forget, 6);
        enc.setRef(ctrls[2].forget, 7);
        enc.setRef(ctrls[0].gain, 8);
        enc.setRef(ctrls[1].gain, 9);
        enc.setRef(ctrls[2].gain, 10);
        enc.setRef(y0, 11);
        enc.setU32Pair(rows, h_packed, 12);
        enc.setU32Pair(is_global_u32, 0, 13);
        enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kprefill.LOOP_CTRL_WMMA_TILE_N), ceilDiv(rows, kprefill.LOOP_CTRL_WMMA_TILE_M), 1);
    }

    fn selectDense128K64Pipe(self: *const Inkling2Model) ?Pipeline {
        if (!self.cur_cfg.use_dense_k64) return null;
        if (self.cur_cfg.use_lds_v4 and self.p.gemm_wmma_128x64_qk4_256_k64_v4 != null)
            return self.p.gemm_wmma_128x64_qk4_256_k64_v4;
        return self.p.gemm_wmma_128x64_qk4_256_k64;
    }

    fn selectF16NtK64Pipe(self: *const Inkling2Model, k: u32) ?Pipeline {
        if (k < 4096 or !self.cur_cfg.use_dense_k64) return null;
        if (self.cur_cfg.use_lds_v4 and self.p.gemm_wmma_64x64_f16_nt_k64_v4 != null)
            return self.p.gemm_wmma_64x64_f16_nt_k64_v4;
        return self.p.gemm_wmma_64x64_f16_nt_k64;
    }

    fn dispatchF16Wmma(self: *const Inkling2Model, enc: *gpu.Encoder, x_f16_off: usize, w_f16: BufferRef, y_ref: BufferRef, rows: u32, k: u32, n: u32) void {
        const f16_k64_pipe = self.selectF16NtK64Pipe(k);
        const pipe = if (rows >= 48 and f16_k64_pipe != null)
            f16_k64_pipe.?
        else if (rows >= 48 and self.p.gemm_wmma_64x64_f16_nt != null)
            self.p.gemm_wmma_64x64_f16_nt.?
        else
            self.p.gemm_wmma_f16_nt.?;
        enc.setPipeline(pipe);
        enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
        enc.setRef(w_f16, 1);
        enc.setRef(y_ref, 2);
        enc.setU32Pair(rows, n, 3);
        enc.setU32Pair(k, 0, 4);
        enc.dispatchGroups(ceilDiv(n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
    }

    fn dispatchSplitKReduce(self: *const Inkling2Model, enc: *gpu.Encoder, sk_buf_off: usize, y_ref: BufferRef, total_elems: u32, sk: u32) void {
        enc.setPipeline(self.p.splitk_reduce.?);
        enc.setBuffer(self.splitk_buf, sk_buf_off, 0);
        enc.setRef(y_ref, 1);
        enc.setU32Pair(total_elems, sk, 2);
        enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
    }

    fn dispatchSplitKReduceF16(self: *const Inkling2Model, enc: *gpu.Encoder, sk_buf_off: usize, out_f16_ref: BufferRef, total_elems: u32, sk: u32) void {
        enc.setPipeline(self.p.splitk_reduce.?);
        enc.setBuffer(self.splitk_buf, sk_buf_off, 0);
        enc.setRef(out_f16_ref, 1);
        enc.setU32Pair(total_elems, sk | kpack.SPLITK_OUT_F16_BIT, 2);
        enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
    }

    fn dispatchF16WmmaSplitK(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        x_f16_off: usize,
        w_f16: BufferRef,
        y_ref: BufferRef,
        rows: u32,
        k: u32,
        n: u32,
        sk: u32,
        sk_buf_off: usize,
    ) bool {
        const need = align256(@as(usize, sk) * @as(usize, rows) * @as(usize, n) * 4);
        const sk_pipe_opt: ?Pipeline = self.selectF16NtK64Pipe(k) orelse self.p.gemm_wmma_64x64_f16_nt;
        if (rows >= 48 and sk > 1 and sk_pipe_opt != null and self.p.splitk_reduce != null and sk_buf_off + need <= self.splitk_buf.len) {
            enc.setPipeline(sk_pipe_opt.?);
            enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
            enc.setRef(w_f16, 1);
            enc.setBuffer(self.splitk_buf, sk_buf_off, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, sk, 4);
            enc.dispatchGroups(ceilDiv(n, kprefill.WMMA_TILE_N), ceilDiv(rows, kprefill.WMMA_TILE_M64), sk);
            return true;
        }
        self.dispatchF16Wmma(enc, x_f16_off, w_f16, y_ref, rows, k, n);
        return false;
    }

    fn dispatchLoopControlQkv(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        ar_q: BufferRef,
        ar_k: BufferRef,
        ar_v: BufferRef,
        msg_w_q: BufferRef,
        msg_w_k: BufferRef,
        msg_w_v: BufferRef,
        ctrls: [4]ControllerWeights,
        lw: *const LayerWeights,
        q_norm_ref: BufferRef,
        k_norm_ref: BufferRef,
        v_norm_ref: BufferRef,
        rows: u32,
        out_f16: bool,
    ) bool {
        const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
        const row_2h_bytes: usize = row_h_bytes * 2;
        const row_r_bytes: usize = @as(usize, rows) * @as(usize, GATE_RANK) * 4;
        const z0 = self.zeta_buf.view(0);
        const z1 = self.zeta_buf.view(row_r_bytes);
        const z2 = self.zeta_buf.view(2 * row_r_bytes);
        const y0 = self.hm_norm_buf.view(0);
        const y1 = self.hm_norm_buf.view(row_h_bytes);
        const y2 = self.hm_norm_buf.view(2 * row_h_bytes);

        if (rows >= 16 and self.use_wmma and self.p.gemm_wmma_f16_nt != null and self.p.loop_norm_pair_f16 != null and self.p.loop_blend_rms_norm != null) {
            const hm_f16_stride: usize = @as(usize, rows) * (2 * @as(usize, HIDDEN_SIZE)) * 2;
            const z_f16_stride: usize = @as(usize, rows) * @as(usize, GATE_RANK) * 2;

            if (self.p.loop_norm_pair_qkv_f16 != null) {
                self.dispatchLoopNormPairQkvF16(enc, ar_q, ar_k, ar_v, msg_w_q, msg_w_k, msg_w_v, self.x_f16_buf.view(0), rows);
            } else {
                self.dispatchLoopNormPairF16(enc, ar_q, msg_w_q, self.x_f16_buf.view(0), rows);
                self.dispatchLoopNormPairF16(enc, ar_k, msg_w_k, self.x_f16_buf.view(hm_f16_stride), rows);
                self.dispatchLoopNormPairF16(enc, ar_v, msg_w_v, self.x_f16_buf.view(2 * hm_f16_stride), rows);
            }
            enc.barrier();

            const down_sk: u32 = 4;
            const down_sk_stride: usize = align256(@as(usize, down_sk) * @as(usize, rows) * @as(usize, GATE_RANK) * 4);
            const has_f16_sk = (self.p.gemm_wmma_64x64_f16_nt != null) or (self.selectF16NtK64Pipe(2 * HIDDEN_SIZE) != null);
            const qkv_sk: u32 = if (rows >= 48 and 3 * down_sk_stride <= self.splitk_buf.len and has_f16_sk and self.p.splitk_reduce != null) down_sk else 1;
            const used_down_sk = self.dispatchF16WmmaSplitK(enc, 0, ctrls[0].down, z0, rows, 2 * HIDDEN_SIZE, GATE_RANK, qkv_sk, 0);
            _ = self.dispatchF16WmmaSplitK(enc, hm_f16_stride, ctrls[1].down, z1, rows, 2 * HIDDEN_SIZE, GATE_RANK, qkv_sk, down_sk_stride);
            _ = self.dispatchF16WmmaSplitK(enc, 2 * hm_f16_stride, ctrls[2].down, z2, rows, 2 * HIDDEN_SIZE, GATE_RANK, qkv_sk, 2 * down_sk_stride);
            enc.barrier();
            if (used_down_sk) {
                const z_elems = rows * GATE_RANK;
                self.dispatchSplitKReduceF16(enc, 0, self.x_f16_buf.view(0), z_elems, down_sk);
                self.dispatchSplitKReduceF16(enc, down_sk_stride, self.x_f16_buf.view(z_f16_stride), z_elems, down_sk);
                self.dispatchSplitKReduceF16(enc, 2 * down_sk_stride, self.x_f16_buf.view(2 * z_f16_stride), z_elems, down_sk);
                enc.barrier();
            } else {
                self.dispatchF32ToF16(enc, z0, 0, 3 * rows * GATE_RANK);
                enc.barrier();
            }

            const use_qkv_blend = self.cur_cfg.use_qkv_blend and self.p.loop_ctrl_up_blend_qkv_k64_v4 != null;
            if (use_qkv_blend or self.selectLoopCtrlUpPipe() != null) {
                const up_supports_f16 = use_qkv_blend or self.loopCtrlUpSupportsF16();
                const use_y_f16 = out_f16 and self.cur_cfg.use_loop_y_f16 and self.p.rms_norm_f16_inout != null and up_supports_f16;
                if (use_y_f16) {
                    const row_h_f16_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 2;
                    const yf0 = self.hm_norm_buf.view(0);
                    const yf1 = self.hm_norm_buf.view(row_h_f16_bytes);
                    const yf2 = self.hm_norm_buf.view(2 * row_h_f16_bytes);
                    if (use_qkv_blend) {
                        const is_global_u32: u32 = if (ar_k.gpu_addr != ar_q.gpu_addr) 1 else 0;
                        self.dispatchLoopCtrlUpBlendQkvWmma(enc, ar_q, msg_w_q, ctrls, yf0, rows, is_global_u32, true);
                    } else {
                        self.dispatchLoopCtrlUpBlendWmma(enc, ar_q, msg_w_q, 0, ctrls[0], yf0, rows, true);
                        self.dispatchLoopCtrlUpBlendWmma(enc, ar_k, msg_w_k, z_f16_stride, ctrls[1], yf1, rows, true);
                        self.dispatchLoopCtrlUpBlendWmma(enc, ar_v, msg_w_v, 2 * z_f16_stride, ctrls[2], yf2, rows, true);
                    }
                    enc.barrier();

                    self.dispatchRmsNormF16InOut(enc, yf0, lw.q_inp_norm, self.x_f16_buf.view(0), rows);
                    self.dispatchRmsNormF16InOut(enc, yf1, lw.k_inp_norm, self.x_f16_buf.view(self.x_f16_stride), rows);
                    self.dispatchRmsNormF16InOut(enc, yf2, lw.v_inp_norm, self.x_f16_buf.view(2 * self.x_f16_stride), rows);
                    enc.barrier();
                    return true;
                }

                if (use_qkv_blend) {
                    const is_global_u32: u32 = if (ar_k.gpu_addr != ar_q.gpu_addr) 1 else 0;
                    self.dispatchLoopCtrlUpBlendQkvWmma(enc, ar_q, msg_w_q, ctrls, y0, rows, is_global_u32, false);
                } else {
                    self.dispatchLoopCtrlUpBlendWmma(enc, ar_q, msg_w_q, 0, ctrls[0], y0, rows, false);
                    self.dispatchLoopCtrlUpBlendWmma(enc, ar_k, msg_w_k, z_f16_stride, ctrls[1], y1, rows, false);
                    self.dispatchLoopCtrlUpBlendWmma(enc, ar_v, msg_w_v, 2 * z_f16_stride, ctrls[2], y2, rows, false);
                }
                enc.barrier();

                if (out_f16) {
                    self.dispatchRmsNormF16(enc, y0, lw.q_inp_norm, self.x_f16_buf.view(0), rows);
                    self.dispatchRmsNormF16(enc, y1, lw.k_inp_norm, self.x_f16_buf.view(self.x_f16_stride), rows);
                    self.dispatchRmsNormF16(enc, y2, lw.v_inp_norm, self.x_f16_buf.view(2 * self.x_f16_stride), rows);
                    enc.barrier();
                    return true;
                }

                self.dispatchRmsNorm(enc, y0, lw.q_inp_norm, q_norm_ref, rows);
                self.dispatchRmsNorm(enc, y1, lw.k_inp_norm, k_norm_ref, rows);
                self.dispatchRmsNorm(enc, y2, lw.v_inp_norm, v_norm_ref, rows);
                enc.barrier();
                return false;
            }

            const g0 = self.hm_norm_buf.view(3 * row_h_bytes);
            const g1 = self.hm_norm_buf.view(4 * row_h_bytes);
            const g2 = self.hm_norm_buf.view(5 * row_h_bytes);

            self.dispatchF16Wmma(enc, 0, ctrls[0].forget, y0, rows, GATE_RANK, HIDDEN_SIZE);
            self.dispatchF16Wmma(enc, z_f16_stride, ctrls[1].forget, y1, rows, GATE_RANK, HIDDEN_SIZE);
            self.dispatchF16Wmma(enc, 2 * z_f16_stride, ctrls[2].forget, y2, rows, GATE_RANK, HIDDEN_SIZE);
            self.dispatchF16Wmma(enc, 0, ctrls[0].gain, g0, rows, GATE_RANK, HIDDEN_SIZE);
            self.dispatchF16Wmma(enc, z_f16_stride, ctrls[1].gain, g1, rows, GATE_RANK, HIDDEN_SIZE);
            self.dispatchF16Wmma(enc, 2 * z_f16_stride, ctrls[2].gain, g2, rows, GATE_RANK, HIDDEN_SIZE);
            enc.barrier();

            self.dispatchLoopBlendRmsNorm(enc, ar_q, msg_w_q, y0, g0, lw.q_inp_norm, q_norm_ref, rows);
            self.dispatchLoopBlendRmsNorm(enc, ar_k, msg_w_k, y1, g1, lw.k_inp_norm, k_norm_ref, rows);
            self.dispatchLoopBlendRmsNorm(enc, ar_v, msg_w_v, y2, g2, lw.v_inp_norm, v_norm_ref, rows);
            enc.barrier();
            return false;
        }

        const hm0 = self.hm_norm_buf.view(0);
        const hm1 = self.hm_norm_buf.view(row_2h_bytes);
        const hm2 = self.hm_norm_buf.view(2 * row_2h_bytes);
        if (self.p.loop_norm_pair_qkv_f32 != null) {
            self.dispatchLoopNormPairQkvF32(enc, ar_q, ar_k, ar_v, msg_w_q, msg_w_k, msg_w_v, hm0, rows);
        } else {
            self.dispatchLoopNormPair(enc, ar_q, msg_w_q, hm0, rows);
            self.dispatchLoopNormPair(enc, ar_k, msg_w_k, hm1, rows);
            self.dispatchLoopNormPair(enc, ar_v, msg_w_v, hm2, rows);
        }
        enc.barrier();

        self.dispatchLoopCtrlDown(enc, hm0, ctrls[0].down, z0, rows);
        self.dispatchLoopCtrlDown(enc, hm1, ctrls[1].down, z1, rows);
        self.dispatchLoopCtrlDown(enc, hm2, ctrls[2].down, z2, rows);
        enc.barrier();

        self.dispatchLoopCtrlApply(enc, ar_q, msg_w_q, z0, ctrls[0], y0, rows);
        self.dispatchLoopCtrlApply(enc, ar_k, msg_w_k, z1, ctrls[1], y1, rows);
        self.dispatchLoopCtrlApply(enc, ar_v, msg_w_v, z2, ctrls[2], y2, rows);
        enc.barrier();

        if (out_f16) {
            self.dispatchRmsNormF16(enc, y0, lw.q_inp_norm, self.x_f16_buf.view(0), rows);
            self.dispatchRmsNormF16(enc, y1, lw.k_inp_norm, self.x_f16_buf.view(self.x_f16_stride), rows);
            self.dispatchRmsNormF16(enc, y2, lw.v_inp_norm, self.x_f16_buf.view(2 * self.x_f16_stride), rows);
            enc.barrier();
            return true;
        }

        self.dispatchRmsNorm(enc, y0, lw.q_inp_norm, q_norm_ref, rows);
        self.dispatchRmsNorm(enc, y1, lw.k_inp_norm, k_norm_ref, rows);
        self.dispatchRmsNorm(enc, y2, lw.v_inp_norm, v_norm_ref, rows);
        enc.barrier();
        return false;
    }

    fn dispatchLoopControlSingle(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        h_ref: BufferRef,
        msg_w_ref: BufferRef,
        ctrl: ControllerWeights,
        norm_w: BufferRef,
        out_ref: BufferRef,
        rows: u32,
        out_f16: bool,
    ) bool {
        const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
        const hm0 = self.hm_norm_buf.view(0);
        const z0 = self.zeta_buf.view(0);
        const y0 = self.hm_norm_buf.view(0);
        const g0 = self.hm_norm_buf.view(row_h_bytes);

        if (rows >= 16 and self.use_wmma and self.p.gemm_wmma_f16_nt != null and self.p.loop_norm_pair_f16 != null and self.p.loop_blend_rms_norm != null) {
            self.dispatchLoopNormPairF16(enc, h_ref, msg_w_ref, self.x_f16_buf.view(0), rows);
            enc.barrier();

            const used_down_sk = self.dispatchF16WmmaSplitK(enc, 0, ctrl.down, z0, rows, 2 * HIDDEN_SIZE, GATE_RANK, 8, 0);
            enc.barrier();
            if (used_down_sk) {
                self.dispatchSplitKReduceF16(enc, 0, self.x_f16_buf.view(0), rows * GATE_RANK, 8);
                enc.barrier();
            } else {
                self.dispatchF32ToF16(enc, z0, 0, rows * GATE_RANK);
                enc.barrier();
            }

            if (self.selectLoopCtrlUpPipe() != null) {
                const use_y_f16 = out_f16 and self.cur_cfg.use_loop_y_f16 and self.p.rms_norm_f16_inout != null and self.loopCtrlUpSupportsF16();
                if (use_y_f16) {
                    self.dispatchLoopCtrlUpBlendWmma(enc, h_ref, msg_w_ref, 0, ctrl, y0, rows, true);
                    enc.barrier();

                    self.dispatchRmsNormF16InOut(enc, y0, norm_w, self.x_f16_buf.view(0), rows);
                    enc.barrier();
                    return true;
                }

                self.dispatchLoopCtrlUpBlendWmma(enc, h_ref, msg_w_ref, 0, ctrl, y0, rows, false);
                enc.barrier();

                if (out_f16) {
                    self.dispatchRmsNormF16(enc, y0, norm_w, self.x_f16_buf.view(0), rows);
                    enc.barrier();
                    return true;
                }

                self.dispatchRmsNorm(enc, y0, norm_w, out_ref, rows);
                enc.barrier();
                return false;
            }

            self.dispatchF16Wmma(enc, 0, ctrl.forget, y0, rows, GATE_RANK, HIDDEN_SIZE);
            self.dispatchF16Wmma(enc, 0, ctrl.gain, g0, rows, GATE_RANK, HIDDEN_SIZE);
            enc.barrier();

            self.dispatchLoopBlendRmsNorm(enc, h_ref, msg_w_ref, y0, g0, norm_w, out_ref, rows);
            enc.barrier();
            return false;
        }

        self.dispatchLoopNormPair(enc, h_ref, msg_w_ref, hm0, rows);
        enc.barrier();

        self.dispatchLoopCtrlDown(enc, hm0, ctrl.down, z0, rows);
        enc.barrier();

        self.dispatchLoopCtrlApply(enc, h_ref, msg_w_ref, z0, ctrl, y0, rows);
        enc.barrier();

        self.dispatchRmsNorm(enc, y0, norm_w, out_ref, rows);
        enc.barrier();
        return false;
    }

    fn dispatchFwht128(self: *const Inkling2Model, enc: *gpu.Encoder, src_ref: BufferRef, dst_ref: BufferRef, rows: u32, k_dim: u32) void {
        enc.setPipeline(self.p.fwht128.?);
        enc.setRef(src_ref, 0);
        enc.setRef(dst_ref, 1);
        enc.setU32Pair(rows, k_dim, 2);
        enc.dispatchGroups(k_dim / gguf.QK3_128_TILE_ELEMS, rows, 1);
    }

    fn dispatchShortConv(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        x_ref: BufferRef,
        w_ref: BufferRef,
        dyn_addr: u64,
        hist_ref: BufferRef,
        out_ref: BufferRef,
        rows: u32,
        c_dim: u32,
        is_dyn: bool,
    ) bool {
        if (rows >= 64 and self.p.short_conv_prefill != null and self.p.short_conv_hist_update != null) {
            enc.setPipeline(self.p.short_conv_prefill.?);
            enc.setRef(x_ref, 0);
            enc.setRef(w_ref, 1);
            enc.setAddr(dyn_addr, 2);
            enc.setRef(hist_ref, 3);
            enc.setRef(out_ref, 4);
            enc.setU32Pair(rows, c_dim, 5);
            enc.setU32Pair(@intFromBool(is_dyn), 0, 6);
            enc.dispatchGroups(ceilDiv(c_dim, kink2.SHORT_CONV_PREFILL_TILE_C), ceilDiv(rows, kink2.SHORT_CONV_PREFILL_TILE_R), 1);
            return true;
        }
        enc.setPipeline(self.p.short_conv);
        enc.setRef(x_ref, 0);
        enc.setRef(w_ref, 1);
        enc.setAddr(dyn_addr, 2);
        enc.setRef(hist_ref, 3);
        enc.setRef(out_ref, 4);
        enc.setU32Pair(rows, c_dim, 5);
        enc.setU32Pair(@intFromBool(is_dyn), 0, 6);
        enc.dispatchGroups(ceilDiv(c_dim, kink2.VEC_WG_SIZE), 1, 1);
        return false;
    }

    fn dispatchShortConvHistUpdate(self: *const Inkling2Model, enc: *gpu.Encoder, x_ref: BufferRef, hist_ref: BufferRef, rows: u32, c_dim: u32) void {
        enc.setPipeline(self.p.short_conv_hist_update.?);
        enc.setRef(x_ref, 0);
        enc.setRef(hist_ref, 1);
        enc.setU32Pair(rows, c_dim, 2);
        enc.dispatchGroups(ceilDiv(c_dim, kink2.VEC_WG_SIZE), 1, 1);
    }

    fn dispatchF32ToF16Ref(self: *const Inkling2Model, enc: *gpu.Encoder, src_ref: BufferRef, dst_ref: BufferRef, n_elems: u32) void {
        enc.setPipeline(self.p.f32_to_f16);
        enc.setRef(src_ref, 0);
        enc.setRef(dst_ref, 1);
        enc.setU32Pair(n_elems, 0, 2);
        enc.dispatchGroups(ceilDiv(n_elems, kops.conv_elems_per_wg), 1, 1);
    }

    fn dispatchF32ToF16(self: *const Inkling2Model, enc: *gpu.Encoder, src_ref: BufferRef, dst_off: usize, n_elems: u32) void {
        self.dispatchF32ToF16Ref(enc, src_ref, self.x_f16_buf.view(dst_off), n_elems);
    }

    fn dispatchF16Proj(self: *const Inkling2Model, enc: *gpu.Encoder, x_f16_off: usize, w_f16: BufferRef, y_ref: BufferRef, rows: u32, k: u32, n: u32) void {
        if (rows >= 2 and self.use_wmma and self.p.gemm_wmma_f16_nt != null) {
            self.dispatchF16Wmma(enc, x_f16_off, w_f16, y_ref, rows, k, n);
        } else {
            enc.setPipeline(self.p.gemm_simd_f16);
            enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
            enc.setRef(w_f16, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, 1, 4);
            enc.dispatchGroups(ceilDiv(n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
        }
    }

    fn dispatchArgmax(self: *const Inkling2Model, enc: *gpu.Encoder, logits_ref: BufferRef, out_tok_ref: BufferRef, vocab: u32, n_rows: u32) void {
        enc.setPipeline(self.p.argmax_stage0);
        enc.setRef(logits_ref, 0);
        enc.setBuffer(self.argmax_vals_buf, 0, 1);
        enc.setBuffer(self.argmax_idxs_buf, 0, 2);
        enc.setU32Pair(vocab, n_rows, 3);
        enc.dispatchGroups(kink2.ARGMAX_STAGE0_GROUPS, n_rows, 1);
        enc.barrier();

        enc.setPipeline(self.p.argmax_stage1);
        enc.setBuffer(self.argmax_vals_buf, 0, 0);
        enc.setBuffer(self.argmax_idxs_buf, 0, 1);
        enc.setRef(out_tok_ref, 2);
        enc.setU32Pair(kink2.ARGMAX_STAGE0_GROUPS, n_rows, 3);
        enc.dispatchGroups(1, n_rows, 1);
    }

    fn dispatchDenseSingleF16(self: *const Inkling2Model, enc: *gpu.Encoder, x_f16_off: usize, w_ref: BufferRef, y_ref: BufferRef, rows: u32, k: u32, n: u32) void {
        if (rows >= 256 and n >= 256 and self.cur_cfg.use_dense_128x128) {
            if (self.p.gemm_wmma_128x128_qk4_256_k32_v4) |pipe| {
                enc.setPipeline(pipe);
                enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, n, 3);
                enc.setU32Pair(k, 0, 4);
                enc.dispatchGroups(ceilDiv(n, kprefill.WMMA_TILE_N128), ceilDiv(rows, kprefill.WMMA_TILE_M128), 1);
                return;
            }
        }
        if (rows >= 128) {
            const pipe_opt: ?Pipeline = self.selectDense128K64Pipe() orelse self.p.gemm_wmma_128x64_qk4_256;
            if (pipe_opt) |pipe| {
                enc.setPipeline(pipe);
                enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(rows, n, 3);
                enc.setU32Pair(k, 0, 4);
                enc.dispatchGroups(ceilDiv(n, kprefill.WMMA_TILE_N), ceilDiv(rows, kprefill.WMMA_TILE_M128), 1);
                return;
            }
        }

        if (rows >= 48 and (self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)) {
            const pipe = self.p.gemm_wmma_64x64_qk4_256 orelse self.p.gemm_wmma_qk4.?;
            enc.setPipeline(pipe);
            enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, 0, 4);
            enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
            return;
        }

        const m16_pipe = self.selectM16Pipe().?;
        const sk = if (self.p.splitk_reduce != null) @min(chooseSplitK(k, n, rows, self.splitk_buf.len), 2) else 1;
        if (sk > 1) {
            enc.setPipeline(m16_pipe);
            enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
            enc.setRef(w_ref, 1);
            enc.setBuffer(self.splitk_buf, 0, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, sk, 4);
            enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), sk);
            enc.barrier();
            const total_elems = rows * n;
            enc.setPipeline(self.p.splitk_reduce.?);
            enc.setBuffer(self.splitk_buf, 0, 0);
            enc.setRef(y_ref, 1);
            enc.setU32Pair(total_elems, sk, 2);
            enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
        } else {
            enc.setPipeline(m16_pipe);
            enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, 1, 4);
            enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
        }
    }

    fn dispatchDenseSingle(self: *const Inkling2Model, enc: *gpu.Encoder, x_ref: BufferRef, w_ref: BufferRef, y_ref: BufferRef, rows: u32, k: u32, n: u32) void {
        if (self.use_tfq3) {
            if (rows == 1) {
                enc.setPipeline(self.p.gemv_qk3.?);
                enc.setRef(x_ref, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(y_ref, 2);
                enc.setU32Pair(k, n, 3);
                enc.dispatchGroups(ceilDiv(n, 4), 1, 1);
                return;
            }

            if (self.use_wmma and self.p.gemm_wmma_qk3 != null) {
                self.dispatchF32ToF16(enc, x_ref, 0, rows * k);
                enc.barrier();
                const sk = if (rows <= 16 and self.p.splitk_reduce != null) chooseSplitK(k, n, rows, self.splitk_buf.len) else 1;
                if (sk > 1) {
                    enc.setPipeline(self.p.gemm_wmma_qk3.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(w_ref, 1);
                    enc.setBuffer(self.splitk_buf, 0, 2);
                    enc.setU32Pair(rows, n, 3);
                    enc.setU32Pair(k, sk, 4);
                    enc.dispatchGroups(ceilDiv(n, kink2.MOE_WMMA_TILE_N), ceilDiv(rows, kink2.MOE_WMMA_TILE_M), sk);
                    enc.barrier();
                    const total_elems = rows * n;
                    enc.setPipeline(self.p.splitk_reduce.?);
                    enc.setBuffer(self.splitk_buf, 0, 0);
                    enc.setRef(y_ref, 1);
                    enc.setU32Pair(total_elems, sk, 2);
                    enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                } else {
                    enc.setPipeline(self.p.gemm_wmma_qk3.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, n, 3);
                    enc.setU32Pair(k, 1, 4);
                    enc.dispatchGroups(ceilDiv(n, kink2.MOE_WMMA_TILE_N), ceilDiv(rows, kink2.MOE_WMMA_TILE_M), 1);
                }
                return;
            }

            enc.setPipeline(self.p.gemv_qk3.?);
            for (0..rows) |r| {
                enc.setRef(x_ref.at(r * @as(usize, k) * 4), 0);
                enc.setRef(w_ref, 1);
                enc.setRef(y_ref.at(r * @as(usize, n) * 4), 2);
                enc.setU32Pair(k, n, 3);
                enc.dispatchGroups(ceilDiv(n, 4), 1, 1);
            }
            return;
        }

        if (rows == 1) {
            const use_row2 = self.cur_cfg.use_gemv_row2;
            const pipe = if (use_row2) self.p.gemv_qk4_row2.? else self.p.gemv_qk4.?;
            const rows_per_wg: u32 = if (use_row2) kpack.QK4_ROW2_ROWS_PER_WG else kpack.QK4_ROWS_PER_WG;
            enc.setPipeline(pipe);
            enc.setRef(x_ref, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(k, n, 3);
            enc.dispatchGroups(ceilDiv(n, rows_per_wg), 1, 1);
            return;
        }

        if (rows >= 2 and rows <= 8 and self.cur_cfg.use_m8_burst) {
            enc.setPipeline(self.p.gemm_qk4_m8_burst.?);
            enc.setRef(x_ref, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(k, n, 3);
            enc.setU32Pair(rows, 0, 4);
            enc.dispatchGroups(ceilDiv(n, kprefill.MOE_GEMV_ROWS_PER_WG), ceilDiv(rows, kprefill.MOE_BUCKET_GEMV_TILE_M), 1);
            return;
        }

        const has_dense_128_k64 = self.selectDense128K64Pipe() != null;
        const has_wmma_tier = if (rows >= 128)
            (has_dense_128_k64 or self.p.gemm_wmma_128x64_qk4_256 != null or self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)
        else if (rows >= 48)
            (self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)
        else
            (self.selectM16Pipe() != null);
        if (self.use_wmma and has_wmma_tier) {
            self.dispatchF32ToF16(enc, x_ref, 0, rows * k);
            enc.barrier();
            self.dispatchDenseSingleF16(enc, 0, w_ref, y_ref, rows, k, n);
            return;
        }

        enc.setPipeline(self.p.gemm_qk4_m8.?);
        enc.setRef(x_ref, 0);
        enc.setRef(w_ref, 1);
        enc.setRef(y_ref, 2);
        enc.setU32Pair(k, n, 3);
        enc.setU32Pair(rows, 0, 4);
        enc.dispatchGroups(ceilDiv(n, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);
    }

    fn dispatchAttnProjections(
        self: *const Inkling2Model,
        enc: *gpu.Encoder,
        lw: *const LayerWeights,
        q_norm: BufferRef,
        k_norm: BufferRef,
        v_norm: BufferRef,
        k_raw_ref: BufferRef,
        v_raw_ref: BufferRef,
        rows: u32,
        gated: bool,
        is_global: bool,
        x_pre_f16: bool,
        pre_k_f16_off: usize,
        pre_v_f16_off: usize,
    ) void {
        const separate_kv = gated or is_global;

        if (self.use_tfq3) {
            const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
            const q_fwht = self.ar_buf.view(0);
            const k_fwht = if (separate_kv) self.ar_buf.view(row_h_bytes) else q_fwht;
            const v_fwht = if (separate_kv) self.ar_buf.view(2 * row_h_bytes) else q_fwht;

            self.dispatchFwht128(enc, q_norm, q_fwht, rows, HIDDEN_SIZE);
            if (separate_kv) {
                self.dispatchFwht128(enc, k_norm, k_fwht, rows, HIDDEN_SIZE);
                self.dispatchFwht128(enc, v_norm, v_fwht, rows, HIDDEN_SIZE);
            }
            enc.barrier();

            if (rows == 1) {
                enc.setPipeline(self.p.gemv_qk3.?);
                enc.setRef(q_fwht, 0);
                enc.setRef(lw.qgrs, 1);
                enc.setBuffer(self.qgrs_buf, 0, 2);
                enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
                enc.dispatchGroups(ceilDiv(QGRS_STRIDE, 4), 1, 1);

                if (!separate_kv) {
                    enc.setRef(q_fwht, 0);
                    enc.setRef(lw.kv, 1);
                    enc.setRef(k_raw_ref, 2);
                    enc.setU32Pair(HIDDEN_SIZE, KV_FUSED_ROWS, 3);
                    enc.dispatchGroups(ceilDiv(KV_FUSED_ROWS, 4), 1, 1);
                } else {
                    enc.setRef(k_fwht, 0);
                    enc.setRef(lw.wk, 1);
                    enc.setRef(k_raw_ref, 2);
                    enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
                    enc.dispatchGroups(ceilDiv(KV_DIM, 4), 1, 1);

                    enc.setRef(v_fwht, 0);
                    enc.setRef(lw.wv, 1);
                    enc.setRef(v_raw_ref, 2);
                    enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
                    enc.dispatchGroups(ceilDiv(KV_DIM, 4), 1, 1);

                    if (is_global) {
                        enc.setPipeline(self.p.gemv_f16);
                        enc.setRef(k_norm, 0);
                        enc.setRef(lw.k_conv_proj, 1);
                        enc.setBuffer(self.k_dyn_proj_buf, 0, 2);
                        enc.setU32Pair(HIDDEN_SIZE, DYN_CONV_DIM, 3);
                        enc.dispatchGroups(ceilDiv(DYN_CONV_DIM, kmath.GEMV_ROWS_PER_WG), 1, 1);

                        enc.setRef(v_norm, 0);
                        enc.setRef(lw.v_conv_proj, 1);
                        enc.setBuffer(self.v_dyn_proj_buf, 0, 2);
                        enc.setU32Pair(HIDDEN_SIZE, DYN_CONV_DIM, 3);
                        enc.dispatchGroups(ceilDiv(DYN_CONV_DIM, kmath.GEMV_ROWS_PER_WG), 1, 1);
                    }
                }
                enc.barrier();
                return;
            }

            const h_f16_stride: usize = align256(@as(usize, rows) * @as(usize, HIDDEN_SIZE) * 2);
            const k_fwht_f16_off: usize = if (separate_kv) h_f16_stride else 0;
            const v_fwht_f16_off: usize = if (separate_kv) 2 * h_f16_stride else 0;
            const k_orig_f16_off: usize = 3 * h_f16_stride;
            const v_orig_f16_off: usize = 4 * h_f16_stride;

            if (self.use_wmma and self.p.gemm_wmma_qk3 != null) {
                const x_elems = rows * HIDDEN_SIZE;
                self.dispatchF32ToF16(enc, q_fwht, 0, x_elems);
                if (separate_kv) {
                    self.dispatchF32ToF16(enc, k_fwht, k_fwht_f16_off, x_elems);
                    self.dispatchF32ToF16(enc, v_fwht, v_fwht_f16_off, x_elems);
                }
                if (is_global) {
                    self.dispatchF32ToF16(enc, k_norm, k_orig_f16_off, x_elems);
                    self.dispatchF32ToF16(enc, v_norm, v_orig_f16_off, x_elems);
                }
                enc.barrier();

                const Pending = struct { sk_off: usize, y_ref: BufferRef, total_elems: u32, sk: u32 };
                var pend: [3]Pending = undefined;
                var n_pend: usize = 0;
                var sk_off: usize = 0;

                const jobs = [3]struct { x_off: usize, w_ref: BufferRef, y_ref: BufferRef, n: u32 }{
                    .{ .x_off = 0, .w_ref = lw.qgrs, .y_ref = self.qgrs_buf.view(0), .n = QGRS_STRIDE },
                    .{ .x_off = k_fwht_f16_off, .w_ref = lw.wk, .y_ref = k_raw_ref, .n = KV_DIM },
                    .{ .x_off = v_fwht_f16_off, .w_ref = lw.wv, .y_ref = v_raw_ref, .n = KV_DIM },
                };

                for (jobs) |jb| {
                    const sk = if (rows <= 16 and self.p.splitk_reduce != null) chooseSplitK(HIDDEN_SIZE, jb.n, rows, self.splitk_buf.len) else 1;
                    const need = align256(@as(usize, rows) * @as(usize, jb.n) * @as(usize, sk) * 4);
                    if (sk > 1 and sk_off + need <= self.splitk_buf.len) {
                        enc.setPipeline(self.p.gemm_wmma_qk3.?);
                        enc.setBuffer(self.x_f16_buf, jb.x_off, 0);
                        enc.setRef(jb.w_ref, 1);
                        enc.setBuffer(self.splitk_buf, sk_off, 2);
                        enc.setU32Pair(rows, jb.n, 3);
                        enc.setU32Pair(HIDDEN_SIZE, sk, 4);
                        enc.dispatchGroups(ceilDiv(jb.n, kink2.MOE_WMMA_TILE_N), ceilDiv(rows, kink2.MOE_WMMA_TILE_M), sk);
                        pend[n_pend] = .{ .sk_off = sk_off, .y_ref = jb.y_ref, .total_elems = rows * jb.n, .sk = sk };
                        n_pend += 1;
                        sk_off += need;
                    } else {
                        enc.setPipeline(self.p.gemm_wmma_qk3.?);
                        enc.setBuffer(self.x_f16_buf, jb.x_off, 0);
                        enc.setRef(jb.w_ref, 1);
                        enc.setRef(jb.y_ref, 2);
                        enc.setU32Pair(rows, jb.n, 3);
                        enc.setU32Pair(HIDDEN_SIZE, 1, 4);
                        enc.dispatchGroups(ceilDiv(jb.n, kink2.MOE_WMMA_TILE_N), ceilDiv(rows, kink2.MOE_WMMA_TILE_M), 1);
                    }
                }
                if (is_global) {
                    self.dispatchF16Proj(enc, k_orig_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
                    self.dispatchF16Proj(enc, v_orig_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
                }
                if (n_pend > 0) {
                    enc.barrier();
                    for (pend[0..n_pend]) |pd| {
                        enc.setPipeline(self.p.splitk_reduce.?);
                        enc.setBuffer(self.splitk_buf, pd.sk_off, 0);
                        enc.setRef(pd.y_ref, 1);
                        enc.setU32Pair(pd.total_elems, pd.sk, 2);
                        enc.dispatchGroups(ceilDiv(pd.total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                    }
                }
                enc.barrier();
                return;
            }

            enc.setPipeline(self.p.gemv_qk3.?);
            for (0..rows) |r| {
                const h_off = r * @as(usize, HIDDEN_SIZE) * 4;
                enc.setRef(q_fwht.at(h_off), 0);
                enc.setRef(lw.qgrs, 1);
                enc.setBuffer(self.qgrs_buf, r * @as(usize, QGRS_STRIDE) * 4, 2);
                enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
                enc.dispatchGroups(ceilDiv(QGRS_STRIDE, 4), 1, 1);

                enc.setRef(k_fwht.at(h_off), 0);
                enc.setRef(lw.wk, 1);
                enc.setRef(k_raw_ref.at(r * @as(usize, KV_DIM) * 4), 2);
                enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
                enc.dispatchGroups(ceilDiv(KV_DIM, 4), 1, 1);

                enc.setRef(v_fwht.at(h_off), 0);
                enc.setRef(lw.wv, 1);
                enc.setRef(v_raw_ref.at(r * @as(usize, KV_DIM) * 4), 2);
                enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
                enc.dispatchGroups(ceilDiv(KV_DIM, 4), 1, 1);
            }
            if (is_global) {
                const x_elems = rows * HIDDEN_SIZE;
                self.dispatchF32ToF16(enc, k_norm, k_orig_f16_off, x_elems);
                self.dispatchF32ToF16(enc, v_norm, v_orig_f16_off, x_elems);
                enc.barrier();
                self.dispatchF16Proj(enc, k_orig_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
                self.dispatchF16Proj(enc, v_orig_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
            }
            enc.barrier();
            return;
        }

        if (rows == 1) {
            const use_row2 = self.cur_cfg.use_gemv_row2;
            const qk4_gemv = if (use_row2) self.p.gemv_qk4_row2.? else self.p.gemv_qk4.?;
            const rows_per_wg: u32 = if (use_row2) kpack.QK4_ROW2_ROWS_PER_WG else kpack.QK4_ROWS_PER_WG;
            enc.setPipeline(qk4_gemv);
            enc.setRef(q_norm, 0);
            enc.setRef(lw.qgrs, 1);
            enc.setBuffer(self.qgrs_buf, 0, 2);
            enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
            enc.dispatchGroups(ceilDiv(QGRS_STRIDE, rows_per_wg), 1, 1);

            if (!separate_kv) {
                enc.setRef(q_norm, 0);
                enc.setRef(lw.kv, 1);
                enc.setRef(k_raw_ref, 2);
                enc.setU32Pair(HIDDEN_SIZE, KV_FUSED_ROWS, 3);
                enc.dispatchGroups(ceilDiv(KV_FUSED_ROWS, rows_per_wg), 1, 1);
            } else {
                enc.setRef(k_norm, 0);
                enc.setRef(lw.wk, 1);
                enc.setRef(k_raw_ref, 2);
                enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
                enc.dispatchGroups(ceilDiv(KV_DIM, rows_per_wg), 1, 1);

                enc.setRef(v_norm, 0);
                enc.setRef(lw.wv, 1);
                enc.setRef(v_raw_ref, 2);
                enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
                enc.dispatchGroups(ceilDiv(KV_DIM, rows_per_wg), 1, 1);

                if (is_global) {
                    enc.setPipeline(self.p.gemv_f16);
                    enc.setRef(k_norm, 0);
                    enc.setRef(lw.k_conv_proj, 1);
                    enc.setBuffer(self.k_dyn_proj_buf, 0, 2);
                    enc.setU32Pair(HIDDEN_SIZE, DYN_CONV_DIM, 3);
                    enc.dispatchGroups(ceilDiv(DYN_CONV_DIM, kmath.GEMV_ROWS_PER_WG), 1, 1);

                    enc.setRef(v_norm, 0);
                    enc.setRef(lw.v_conv_proj, 1);
                    enc.setBuffer(self.v_dyn_proj_buf, 0, 2);
                    enc.setU32Pair(HIDDEN_SIZE, DYN_CONV_DIM, 3);
                    enc.dispatchGroups(ceilDiv(DYN_CONV_DIM, kmath.GEMV_ROWS_PER_WG), 1, 1);
                }
            }
            enc.barrier();
            return;
        }

        const k_f16_off: usize = if (x_pre_f16) pre_k_f16_off else if (separate_kv) self.x_f16_stride else 0;
        const v_f16_off: usize = if (x_pre_f16) pre_v_f16_off else if (separate_kv) 2 * self.x_f16_stride else 0;

        if (rows >= 2 and rows <= 8 and self.cur_cfg.use_m8_burst) {
            const m_groups = ceilDiv(rows, kprefill.MOE_BUCKET_GEMV_TILE_M);
            enc.setPipeline(self.p.gemm_qk4_m8_burst.?);
            enc.setRef(q_norm, 0);
            enc.setRef(lw.qgrs, 1);
            enc.setBuffer(self.qgrs_buf, 0, 2);
            enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
            enc.setU32Pair(rows, 0, 4);
            enc.dispatchGroups(ceilDiv(QGRS_STRIDE, kprefill.MOE_GEMV_ROWS_PER_WG), m_groups, 1);

            enc.setRef(k_norm, 0);
            enc.setRef(lw.wk, 1);
            enc.setRef(k_raw_ref, 2);
            enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
            enc.setU32Pair(rows, 0, 4);
            enc.dispatchGroups(ceilDiv(KV_DIM, kprefill.MOE_GEMV_ROWS_PER_WG), m_groups, 1);

            enc.setRef(v_norm, 0);
            enc.setRef(lw.wv, 1);
            enc.setRef(v_raw_ref, 2);
            enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
            enc.setU32Pair(rows, 0, 4);
            enc.dispatchGroups(ceilDiv(KV_DIM, kprefill.MOE_GEMV_ROWS_PER_WG), m_groups, 1);

            if (is_global) {
                const x_elems = rows * HIDDEN_SIZE;
                self.dispatchF32ToF16(enc, k_norm, k_f16_off, x_elems);
                self.dispatchF32ToF16(enc, v_norm, v_f16_off, x_elems);
                enc.barrier();
                self.dispatchF16Proj(enc, k_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
                self.dispatchF16Proj(enc, v_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
            }
            enc.barrier();
            return;
        }

        const dense_128_k64_pipe = self.selectDense128K64Pipe();
        const m16_pipe = self.selectM16Pipe();
        const use_m128 = (rows >= 128) and self.use_wmma and (dense_128_k64_pipe != null or self.p.gemm_wmma_128x64_qk4_256 != null);
        const use_m64 = !use_m128 and (rows >= 48) and self.use_wmma and (self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null);
        const use_m16 = !use_m128 and !use_m64 and (rows < 48) and self.use_wmma and (m16_pipe != null);

        if (use_m16 or use_m64 or use_m128) {
            if (!x_pre_f16) {
                const x_elems = rows * HIDDEN_SIZE;
                self.dispatchF32ToF16(enc, q_norm, 0, x_elems);
                if (separate_kv) {
                    self.dispatchF32ToF16(enc, k_norm, k_f16_off, x_elems);
                    self.dispatchF32ToF16(enc, v_norm, v_f16_off, x_elems);
                }
                enc.barrier();
            }

            if (use_m16) {
                const kv_sk_stride: usize = align256(2 * @as(usize, rows) * @as(usize, KV_DIM) * 4);
                const use_kv_sk = self.cur_cfg.use_kv_sk and (2 * kv_sk_stride <= self.splitk_buf.len);
                const m_groups = ceilDiv(rows, kpack.WMMA_M16_TILE_M);

                enc.setPipeline(m16_pipe.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(lw.qgrs, 1);
                enc.setBuffer(self.qgrs_buf, 0, 2);
                enc.setU32Pair(rows, QGRS_STRIDE, 3);
                enc.setU32Pair(HIDDEN_SIZE, 1, 4);
                enc.dispatchGroups(ceilDiv(QGRS_STRIDE, kpack.WMMA_TILE_N), m_groups, 1);

                if (use_kv_sk) {
                    enc.setBuffer(self.x_f16_buf, k_f16_off, 0);
                    enc.setRef(lw.wk, 1);
                    enc.setBuffer(self.splitk_buf, 0, 2);
                    enc.setU32Pair(rows, KV_DIM, 3);
                    enc.setU32Pair(HIDDEN_SIZE, 2, 4);
                    enc.dispatchGroups(ceilDiv(KV_DIM, kpack.WMMA_TILE_N), m_groups, 2);

                    enc.setBuffer(self.x_f16_buf, v_f16_off, 0);
                    enc.setRef(lw.wv, 1);
                    enc.setBuffer(self.splitk_buf, kv_sk_stride, 2);
                    enc.setU32Pair(rows, KV_DIM, 3);
                    enc.setU32Pair(HIDDEN_SIZE, 2, 4);
                    enc.dispatchGroups(ceilDiv(KV_DIM, kpack.WMMA_TILE_N), m_groups, 2);
                } else {
                    enc.setBuffer(self.x_f16_buf, k_f16_off, 0);
                    enc.setRef(lw.wk, 1);
                    enc.setRef(k_raw_ref, 2);
                    enc.setU32Pair(rows, KV_DIM, 3);
                    enc.setU32Pair(HIDDEN_SIZE, 1, 4);
                    enc.dispatchGroups(ceilDiv(KV_DIM, kpack.WMMA_TILE_N), m_groups, 1);

                    enc.setBuffer(self.x_f16_buf, v_f16_off, 0);
                    enc.setRef(lw.wv, 1);
                    enc.setRef(v_raw_ref, 2);
                    enc.setU32Pair(rows, KV_DIM, 3);
                    enc.setU32Pair(HIDDEN_SIZE, 1, 4);
                    enc.dispatchGroups(ceilDiv(KV_DIM, kpack.WMMA_TILE_N), m_groups, 1);
                }

                if (is_global) {
                    self.dispatchF16Proj(enc, k_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
                    self.dispatchF16Proj(enc, v_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
                }
                if (use_kv_sk) {
                    enc.barrier();
                    const kv_elems = rows * KV_DIM;
                    self.dispatchSplitKReduce(enc, 0, k_raw_ref, kv_elems, 2);
                    self.dispatchSplitKReduce(enc, kv_sk_stride, v_raw_ref, kv_elems, 2);
                }
                enc.barrier();
                return;
            }

            const use_d128 = use_m128 and (rows >= 256) and self.cur_cfg.use_dense_128x128 and (self.p.gemm_wmma_128x128_qk4_256_k32_v4 != null);
            const qk4_pipe = if (use_d128)
                self.p.gemm_wmma_128x128_qk4_256_k32_v4.?
            else if (use_m128)
                (dense_128_k64_pipe orelse self.p.gemm_wmma_128x64_qk4_256.?)
            else
                (self.p.gemm_wmma_64x64_qk4_256 orelse self.p.gemm_wmma_qk4.?);
            const tile_m: u32 = if (use_m128) kprefill.WMMA_TILE_M128 else kpack.WMMA_TILE_M;
            const tile_n: u32 = if (use_d128) kprefill.WMMA_TILE_N128 else kpack.WMMA_TILE_N;
            enc.setPipeline(qk4_pipe);
            enc.setBuffer(self.x_f16_buf, 0, 0);
            enc.setRef(lw.qgrs, 1);
            enc.setBuffer(self.qgrs_buf, 0, 2);
            enc.setU32Pair(rows, QGRS_STRIDE, 3);
            enc.setU32Pair(HIDDEN_SIZE, 0, 4);
            enc.dispatchGroups(ceilDiv(QGRS_STRIDE, tile_n), ceilDiv(rows, tile_m), 1);

            enc.setBuffer(self.x_f16_buf, k_f16_off, 0);
            enc.setRef(lw.wk, 1);
            enc.setRef(k_raw_ref, 2);
            enc.setU32Pair(rows, KV_DIM, 3);
            enc.setU32Pair(HIDDEN_SIZE, 0, 4);
            enc.dispatchGroups(ceilDiv(KV_DIM, tile_n), ceilDiv(rows, tile_m), 1);

            enc.setBuffer(self.x_f16_buf, v_f16_off, 0);
            enc.setRef(lw.wv, 1);
            enc.setRef(v_raw_ref, 2);
            enc.setU32Pair(rows, KV_DIM, 3);
            enc.setU32Pair(HIDDEN_SIZE, 0, 4);
            enc.dispatchGroups(ceilDiv(KV_DIM, tile_n), ceilDiv(rows, tile_m), 1);

            if (is_global) {
                self.dispatchF16Proj(enc, k_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
                self.dispatchF16Proj(enc, v_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
            }
            enc.barrier();
            return;
        }

        enc.setPipeline(self.p.gemm_qk4_m8.?);
        enc.setRef(q_norm, 0);
        enc.setRef(lw.qgrs, 1);
        enc.setBuffer(self.qgrs_buf, 0, 2);
        enc.setU32Pair(HIDDEN_SIZE, QGRS_STRIDE, 3);
        enc.setU32Pair(rows, 0, 4);
        enc.dispatchGroups(ceilDiv(QGRS_STRIDE, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);

        enc.setRef(k_norm, 0);
        enc.setRef(lw.wk, 1);
        enc.setRef(k_raw_ref, 2);
        enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
        enc.setU32Pair(rows, 0, 4);
        enc.dispatchGroups(ceilDiv(KV_DIM, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);

        enc.setRef(v_norm, 0);
        enc.setRef(lw.wv, 1);
        enc.setRef(v_raw_ref, 2);
        enc.setU32Pair(HIDDEN_SIZE, KV_DIM, 3);
        enc.setU32Pair(rows, 0, 4);
        enc.dispatchGroups(ceilDiv(KV_DIM, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);

        if (is_global) {
            const x_elems = rows * HIDDEN_SIZE;
            self.dispatchF32ToF16(enc, k_norm, k_f16_off, x_elems);
            self.dispatchF32ToF16(enc, v_norm, v_f16_off, x_elems);
            enc.barrier();
            self.dispatchF16Proj(enc, k_f16_off, lw.k_conv_proj, self.k_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
            self.dispatchF16Proj(enc, v_f16_off, lw.v_conv_proj, self.v_dyn_proj_buf.view(0), rows, HIDDEN_SIZE, DYN_CONV_DIM);
        }
        enc.barrier();
    }

    const ForwardOpts = struct {
        need_logits: bool = false,
        capture_taps: bool = false,
        absorb_taps: bool = false,
        trace_conv: bool = false,
        all_logits: bool = false,
        softcap_all_logits: bool = false,
    };

    fn forwardChunk(self: *Inkling2Model, tokens: []const u32, need_logits: bool) !void {
        const has_ds = (self.dspark_drafter != null);
        try self.forwardChunkOpts(tokens, .{
            .need_logits = need_logits,
            .capture_taps = has_ds,
            .absorb_taps = has_ds,
            .trace_conv = false,
            .all_logits = false,
        });
    }

    fn forwardChunkOpts(self: *Inkling2Model, tokens: []const u32, opts: ForwardOpts) !void {
        if (tokens.len == 0) return error.EmptyPrompt;
        const rows: u32 = @intCast(tokens.len);
        if (@as(usize, self.pos) + rows > self.max_context) return error.ContextLengthExceeded;
        for (tokens) |t| {
            if (t >= self.w.vocab_size) return error.InvalidToken;
        }

        try self.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(tokens));

        const pos0 = self.pos;
        const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
        const row_h_f16_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 2;
        const kv_v_off: usize = @as(usize, self.prefill_chunk_rows) * @as(usize, KV_DIM) * 4;
        const q_norm_ref = self.norm_buf.view(0);
        const k_norm_ref = self.norm_buf.view(row_h_bytes);
        const v_norm_ref = self.norm_buf.view(2 * row_h_bytes);

        const cfg = DispatchConfig.resolve(DispatchEnv.capture(), self.p.flags(), rows, pos0);
        self.cur_cfg = cfg;
        const has_dense_128_k64 = self.selectDense128K64Pipe() != null;
        const has_qk4_wmma_for_rows = if (rows >= 128)
            (has_dense_128_k64 or self.p.gemm_wmma_128x64_qk4_256 != null or self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)
        else if (rows >= 48)
            (self.p.gemm_wmma_64x64_qk4_256 != null or self.p.gemm_wmma_qk4 != null)
        else
            (self.selectM16Pipe() != null);
        const has_attn_prefill_wmma = self.selectAttnPrefillPipe() != null;
        const pre_f16 = (rows >= 2) and !self.use_tfq3 and self.use_wmma and !cfg.use_m8_burst and has_qk4_wmma_for_rows;
        const attn_out_f16 = pre_f16 and ((rows <= ATTN_SPLIT_MAX_ROWS) or (rows >= 16 and has_attn_prefill_wmma));
        const ffn_pre_f16 = (rows >= 16) and !self.use_tfq3 and self.use_wmma and (self.p.gemm_wmma_f16_nt != null) and (self.p.moe_bucket_build != null);
        const use_atomic_bgemv = cfg.use_atomic_bgemv;
        const use_bgemv_f16_act = !use_atomic_bgemv and cfg.use_bgemv_f16_act and
            (self.p.moe_bucket_gemv_gu_situ_f16_m4 != null) and
            (self.p.moe_bucket_gemv_down_f16_in_m4 != null) and
            (self.p.moe_unbucket_combine_f16 != null);
        const use_bgemv_m4 = cfg.use_bgemv_m4 or use_bgemv_f16_act;
        const has_bgemv_m8_down = use_atomic_bgemv or ((self.p.moe_bucket_gemv_down != null) and (self.p.moe_unbucket_combine != null));
        const use_bucket_gemv = !self.use_tfq3 and (rows >= 2 and rows <= 8) and
            (self.p.moe_bucket_build_tiled != null) and
            (use_bgemv_m4 or ((self.p.moe_bucket_gemv_gu_situ != null) and has_bgemv_m8_down));
        const moe_wmma_min_rows: u32 = if (self.use_tfq3) 16 else 9;
        const use_bucketed_wmma = !use_bucket_gemv and (rows >= moe_wmma_min_rows) and self.use_wmma and (self.p.moe_bucket_build != null);
        const k64_gu_pipe: ?Pipeline = if (!cfg.use_moe_k64)
            null
        else if (cfg.use_lds_v4 and self.p.moe_wmma_64x64_gu_situ_f16_k64_v4 != null)
            self.p.moe_wmma_64x64_gu_situ_f16_k64_v4
        else
            self.p.moe_wmma_64x64_gu_situ_f16_k64;
        const k64_dn_pipe: ?Pipeline = if (!cfg.use_moe_k64)
            null
        else if (cfg.use_lds_v4 and self.p.moe_wmma_64x128_down_f16_k64_v4 != null)
            self.p.moe_wmma_64x128_down_f16_k64_v4
        else
            self.p.moe_wmma_64x128_down_f16_k64;

        const prof_on = cfg.prof_on;
        const t_rec0: u64 = if (prof_on) os.nowNs() else 0;
        const cb = self.ctx.beginCommandBuffer();
        if (prof_on) cb.writeTimestamp(0);
        var enc = cb.beginCompute();

        enc.setPipeline(self.p.embed_norm);
        enc.setBuffer(self.tokens_buf, 0, 0);
        enc.setRef(self.w.token_embd, 1);
        enc.setRef(self.w.token_embd_norm, 2);
        enc.setBuffer(self.p_buf, 0, 3);
        enc.setU32Pair(rows, HIDDEN_SIZE, 4);
        enc.dispatchGroups(rows, 1, 1);
        if (opts.trace_conv) {
            self.dispatchCopyRows(&enc, self.conv_hist_buf.view(0), self.conv_hist_backup.?.view(0), NUM_VISITS, kdsp.CONV_VISIT_STRIDE_ELEMS, kdsp.CONV_VISIT_STRIDE_ELEMS, 0);
        }
        enc.barrier();
        if (prof_on) cb.writeTimestamp(1);

        for (0..NUM_VISITS) |vi| {
            const v = visitSchedule(vi);
            const lw = &self.w.layers[v.layer];
            const ts_base: ?u32 = if (!prof_on) null else if (vi == 1) 2 else if (vi == 5) 14 else if (vi == 18) 26 else if (vi == 23) 38 else null;
            if (ts_base) |tb| cb.writeTimestamp(tb);

            if (opts.capture_taps) {
                const tap_ch: ?u32 = switch (v.cache_slot) {
                    5 => 0,
                    23 => 1,
                    41 => 2,
                    else => null,
                };
                if (tap_ch) |ch| self.dispatchCaptureTap(&enc, self.p_buf.view(0), ch, rows);
            }

            if (vi == 18 or vi == 30) {
                enc.setPipeline(self.p.loop_messages);
                enc.setBuffer(self.blocks_buf, 0, 0);
                enc.setBuffer(self.p_buf, 0, 1);
                enc.setRef(self.w.all_loop_msg_queries, 2);
                enc.setBuffer(self.bank0_buf, 0, 3);
                enc.setBuffer(self.bank1_buf, 0, 4);
                enc.setBuffer(self.msg_weights_buf, 0, 5);
                enc.setU32Pair(rows, HIDDEN_SIZE, 6);
                enc.dispatchGroups(rows, 1, 1);
                enc.barrier();

                self.dispatchCopyRows(&enc, self.prelude_buf.view(0), self.p_buf.view(0), rows, HIDDEN_SIZE, HIDDEN_SIZE, 0);
                enc.barrier();
            }
            if (ts_base) |tb| cb.writeTimestamp(tb + 1);

            var k_in_norm = q_norm_ref;
            var v_in_norm = q_norm_ref;
            var pre_is_f16 = false;
            var pre_k_f16_off: usize = 0;
            var pre_v_f16_off: usize = 0;
            if (v.layer == 0) {
                if (pre_f16) {
                    self.dispatchRmsNormF16(&enc, self.p_buf.view(0), lw.q_inp_norm, self.x_f16_buf.view(0), rows);
                    pre_is_f16 = true;
                } else {
                    self.dispatchRmsNorm(&enc, self.p_buf.view(0), lw.q_inp_norm, q_norm_ref, rows);
                }
                enc.barrier();
            } else if (v.gated) {
                const n_q: u32 = if (v.is_global) 3 else 1;
                self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, self.ar_buf.view(0), rows, v.blocks_in, n_q, null, 0, false);
                enc.barrier();

                const core = v.layer - LOOP_START;
                const ctrls = self.w.loop_ctrls[core];
                const ar_q = self.ar_buf.view(0);
                const ar_k = self.ar_buf.view(if (v.is_global) row_h_bytes else 0);
                const ar_v = self.ar_buf.view(if (v.is_global) 2 * row_h_bytes else 0);
                const msg_w_q = self.msgWeightsRef(core, 0, rows);
                const msg_w_k = self.msgWeightsRef(core, 1, rows);
                const msg_w_v = self.msgWeightsRef(core, 2, rows);
                pre_is_f16 = self.dispatchLoopControlQkv(&enc, ar_q, ar_k, ar_v, msg_w_q, msg_w_k, msg_w_v, ctrls, lw, q_norm_ref, k_norm_ref, v_norm_ref, rows, pre_f16);
                pre_k_f16_off = self.x_f16_stride;
                pre_v_f16_off = 2 * self.x_f16_stride;
                k_in_norm = k_norm_ref;
                v_in_norm = v_norm_ref;
            } else if (v.is_global) {
                if (pre_f16) {
                    self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, self.x_f16_buf.view(0), rows, v.blocks_in, 3, lw.q_inp_norm, HIDDEN_SIZE, true);
                    pre_is_f16 = true;
                    pre_k_f16_off = row_h_f16_bytes;
                    pre_v_f16_off = 2 * row_h_f16_bytes;
                } else {
                    self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, self.norm_buf.view(0), rows, v.blocks_in, 3, lw.q_inp_norm, HIDDEN_SIZE, false);
                }
                enc.barrier();
                k_in_norm = k_norm_ref;
                v_in_norm = v_norm_ref;
            } else {
                if (pre_f16) {
                    self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, self.x_f16_buf.view(0), rows, v.blocks_in, 1, lw.q_inp_norm, 0, true);
                    pre_is_f16 = true;
                } else {
                    self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), lw.attn_res_query, q_norm_ref, rows, v.blocks_in, 1, lw.q_inp_norm, 0, false);
                }
                enc.barrier();
            }
            if (ts_base) |tb| cb.writeTimestamp(tb + 2);

            const k_raw_ref = self.kv_raw_buf.view(0);
            const v_raw_ref = if (rows == 1 and !v.gated and !v.is_global)
                self.kv_raw_buf.view(@as(usize, KV_DIM) * 4)
            else
                self.kv_raw_buf.view(kv_v_off);
            self.dispatchAttnProjections(&enc, lw, q_norm_ref, k_in_norm, v_in_norm, k_raw_ref, v_raw_ref, rows, v.gated, v.is_global, pre_is_f16, pre_k_f16_off, pre_v_f16_off);
            if (ts_base) |tb| cb.writeTimestamp(tb + 3);

            const k_dyn_addr: u64 = if (v.is_global) self.k_dyn_proj_buf.gpu_addr else 0;
            const v_dyn_addr: u64 = if (v.is_global) self.v_dyn_proj_buf.gpu_addr else 0;
            if (opts.trace_conv) {
                self.dispatchCopyRows(&enc, k_raw_ref, self.convTraceRef(v.cache_slot, 0), rows, KV_DIM, KV_DIM, 0);
                self.dispatchCopyRows(&enc, v_raw_ref, self.convTraceRef(v.cache_slot, 1), rows, KV_DIM, KV_DIM, 0);
            }
            const kv_need_hist = self.dispatchShortConv(&enc, k_raw_ref, lw.attn_k_conv, k_dyn_addr, self.convHistRef(v.cache_slot, 0), self.k_conv_buf.view(0), rows, KV_DIM, v.is_global);
            _ = self.dispatchShortConv(&enc, v_raw_ref, lw.attn_v_conv, v_dyn_addr, self.convHistRef(v.cache_slot, 1), self.v_conv_buf.view(0), rows, KV_DIM, v.is_global);
            enc.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 4);

            const ring: u32 = if (v.is_global) self.global_ring else self.local_ring;
            const k_cache = self.visit_k_cache[v.cache_slot];
            const v_cache = self.visit_v_cache[v.cache_slot];

            const use_attn_prep_prefill = cfg.use_attn_prep_prefill and (self.p.attn_prep_prefill != null);
            enc.setPipeline(if (use_attn_prep_prefill) self.p.attn_prep_prefill.? else self.p.attn_prep);
            enc.setBuffer(self.qgrs_buf, 0, 0);
            enc.setBuffer(self.k_conv_buf, 0, 1);
            enc.setBuffer(self.v_conv_buf, 0, 2);
            enc.setRef(lw.attn_q_clip, 3);
            enc.setRef(lw.attn_rel_clip, 4);
            enc.setBuffer(self.q_f16_buf, 0, 5);
            enc.setBuffer(self.r_f16_buf, 0, 6);
            enc.setRef(k_cache, 7);
            enc.setRef(v_cache, 8);
            enc.setU32Pair(rows, pos0, 9);
            enc.setU32Pair(ring, @intFromBool(v.is_global), 10);
            if (use_attn_prep_prefill) {
                enc.dispatchGroups(ceilDiv(40, kink2.ATTN_PREP_PREFILL_UNITS_PER_WG), rows, 1);
            } else {
                enc.dispatchGroups(40, rows, 1);
            }
            if (kv_need_hist) {
                self.dispatchShortConvHistUpdate(&enc, k_raw_ref, self.convHistRef(v.cache_slot, 0), rows, KV_DIM);
                self.dispatchShortConvHistUpdate(&enc, v_raw_ref, self.convHistRef(v.cache_slot, 1), rows, KV_DIM);
            }
            enc.barrier();

            const window: u32 = if (v.is_global) 0 else SWA_WINDOW;
            self.dispatchAttn(&enc, lw, k_cache, v_cache, rows, pos0, ring, window, attn_out_f16);
            if (ts_base) |tb| cb.writeTimestamp(tb + 5);

            if (attn_out_f16) {
                self.dispatchDenseSingleF16(&enc, 0, lw.o, self.attn_dense_buf.view(0), rows, Q_DIM, HIDDEN_SIZE);
            } else {
                if (self.use_tfq3) {
                    self.dispatchFwht128(&enc, self.attn_out_buf.view(0), self.attn_out_buf.view(0), rows, Q_DIM);
                    enc.barrier();
                }
                self.dispatchDenseSingle(&enc, self.attn_out_buf.view(0), lw.o, self.attn_dense_buf.view(0), rows, Q_DIM, HIDDEN_SIZE);
            }
            enc.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 6);

            const boundary_slot: u32 = if (v.boundary) (v.blocks_in + 1) else 0;
            if (opts.trace_conv) {
                self.dispatchCopyRows(&enc, self.attn_dense_buf.view(0), self.convTraceRef(v.cache_slot, 2), rows, HIDDEN_SIZE, HIDDEN_SIZE, 0);
            }
            const use_conv_attn_prefill = (rows >= 64) and (self.p.short_conv_attn_partial_prefill != null) and (self.p.short_conv_hist_update != null);
            enc.setPipeline(if (use_conv_attn_prefill) self.p.short_conv_attn_partial_prefill.? else self.p.short_conv_attn_partial);
            enc.setBuffer(self.attn_dense_buf, 0, 0);
            enc.setRef(lw.attn_post_conv, 1);
            enc.setRef(self.convHistRef(v.cache_slot, 2), 2);
            enc.setBuffer(self.p_buf, 0, 3);
            enc.setBuffer(self.blocks_buf, 0, 4);
            enc.setBuffer(self.partial_buf, 0, 5);
            enc.setU32Pair(rows, HIDDEN_SIZE, 6);
            enc.setU32Pair(boundary_slot, 0, 7);
            if (use_conv_attn_prefill) {
                enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.SHORT_CONV_PREFILL_TILE_C), ceilDiv(rows, kink2.SHORT_CONV_PREFILL_TILE_R), 1);
            } else {
                enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), 1, 1);
            }
            enc.barrier();

            var ffn_is_f16 = false;
            if (v.gated) {
                self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.partial_buf.view(0), lw.ffn_res_query, self.ar_buf.view(0), rows, v.mlp_sources_blocks, 1, null, 0, false);
                if (use_conv_attn_prefill) {
                    self.dispatchShortConvHistUpdate(&enc, self.attn_dense_buf.view(0), self.convHistRef(v.cache_slot, 2), rows, HIDDEN_SIZE);
                }
                enc.barrier();

                const core = v.layer - LOOP_START;
                ffn_is_f16 = self.dispatchLoopControlSingle(&enc, self.ar_buf.view(0), self.msgWeightsRef(core, 3, rows), self.w.loop_ctrls[core][3], lw.ffn_norm, q_norm_ref, rows, ffn_pre_f16);
            } else {
                const ffn_out_ref = if (ffn_pre_f16) self.x_f16_buf.view(0) else q_norm_ref;
                self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.partial_buf.view(0), lw.ffn_res_query, ffn_out_ref, rows, v.mlp_sources_blocks, 1, lw.ffn_norm, 0, ffn_pre_f16);
                if (use_conv_attn_prefill) {
                    self.dispatchShortConvHistUpdate(&enc, self.attn_dense_buf.view(0), self.convHistRef(v.cache_slot, 2), rows, HIDDEN_SIZE);
                }
                enc.barrier();
                ffn_is_f16 = ffn_pre_f16;
            }
            if (ts_base) |tb| cb.writeTimestamp(tb + 7);

            const router_wmma = !self.use_tfq3 and rows >= 16 and self.use_wmma and self.p.gemm_wmma_f16_nt != null;
            if (router_wmma) {
                if (!ffn_is_f16) {
                    self.dispatchF32ToF16(&enc, q_norm_ref, 0, rows * HIDDEN_SIZE);
                    enc.barrier();
                }
                if (self.dispatchF16WmmaSplitK(&enc, 0, lw.router_w, self.router_logits_buf.view(0), rows, HIDDEN_SIZE, NUM_EXPERTS, 4, 0)) {
                    enc.barrier();
                    self.dispatchSplitKReduce(&enc, 0, self.router_logits_buf.view(0), rows * NUM_EXPERTS, 4);
                }
            } else {
                enc.setPipeline(self.p.router_logits);
                enc.setRef(q_norm_ref, 0);
                enc.setRef(lw.router_w, 1);
                enc.setBuffer(self.router_logits_buf, 0, 2);
                enc.setU32Pair(rows, HIDDEN_SIZE, 3);
                enc.dispatchGroups(NUM_EXPERTS / 4, rows, 1);
            }
            enc.barrier();

            enc.setPipeline(self.p.router_topk);
            enc.setBuffer(self.router_logits_buf, 0, 0);
            enc.setRef(lw.router_bias, 1);
            enc.setBuffer(self.route_ids_buf, 0, 2);
            enc.setBuffer(self.route_weights_buf, 0, 3);
            enc.setU32Pair(rows, 0, 4);
            enc.dispatchGroups(rows, 1, 1);
            enc.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 8);

            if (use_bucket_gemv) {
                const use_ind = cfg.use_indirect_moe;
                const bgemv_tile_m: u32 = if (use_bgemv_m4) kprefill.MOE_BUCKET_GEMV_TILE_M4 else kprefill.MOE_BUCKET_GEMV_TILE_M;
                const gu_gx = ceilDiv(FFN_INTERMEDIATE, kprefill.MOE_GU_GEMV_ROWS_PER_WG);
                const dn_gx = ceilDiv(HIDDEN_SIZE, kprefill.MOE_DOWN_GEMV_ROWS_PER_WG);
                const ind_packed: u32 = if (use_ind) packIndirectGridX(gu_gx, dn_gx) else 0;
                enc.setPipeline(self.p.moe_bucket_build_tiled.?);
                enc.setBuffer(self.route_ids_buf, 0, 0);
                enc.setBuffer(self.bucket_tok_buf, 0, 1);
                enc.setBuffer(self.inv_pos_buf, 0, 2);
                enc.setBuffer(self.tile_meta_buf, 0, 3);
                enc.setBuffer(self.total_tiles_buf, 0, 4);
                enc.setU32Pair(rows, TOP_K, 5);
                enc.setU32Pair(bgemv_tile_m, ind_packed, 6);
                if (use_atomic_bgemv) {
                    enc.setBuffer(self.route_weights_buf, 0, 7);
                    enc.setBuffer(self.bucket_wt_buf, 0, 8);
                } else {
                    enc.setAddr(0, 7);
                    enc.setAddr(0, 8);
                }
                enc.dispatchGroups(1, 1, 1);
                if (use_bgemv_f16_act) {
                    self.dispatchF32ToF16(&enc, q_norm_ref, 0, rows * HIDDEN_SIZE);
                }
                if (use_ind) enc.indirectBarrier() else enc.barrier();

                const max_tiles = kprefill.maxBucketTilesTiled(rows, TOP_K, bgemv_tile_m);
                if (use_bgemv_f16_act) {
                    enc.setPipeline(self.p.moe_bucket_gemv_gu_situ_f16_m4.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(lw.gu_exps, 1);
                    enc.setBuffer(self.bucket_tok_buf, 0, 2);
                    enc.setBuffer(self.tile_meta_buf, 0, 3);
                    enc.setBuffer(self.total_tiles_buf, 0, 4);
                    enc.setBuffer(self.act_bucket_f16_buf, 0, 5);
                } else {
                    enc.setPipeline(if (use_bgemv_m4) self.p.moe_bucket_gemv_gu_situ_m4.? else self.p.moe_bucket_gemv_gu_situ.?);
                    enc.setRef(q_norm_ref, 0);
                    enc.setRef(lw.gu_exps, 1);
                    enc.setBuffer(self.bucket_tok_buf, 0, 2);
                    enc.setBuffer(self.tile_meta_buf, 0, 3);
                    enc.setBuffer(self.total_tiles_buf, 0, 4);
                    enc.setBuffer(self.moe_act_buf, 0, 5);
                }
                enc.setU32Pair(HIDDEN_SIZE, FFN_INTERMEDIATE, 6);
                if (use_ind) {
                    enc.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_GU_BYTE_OFF);
                } else {
                    enc.dispatchGroups(gu_gx, max_tiles, 1);
                }
                if (use_atomic_bgemv) {
                    const dense_words = rows * HIDDEN_SIZE;
                    enc.setPipeline(self.p.zero_u32);
                    enc.setBuffer(self.attn_dense_buf, 0, 0);
                    enc.setU32Pair(dense_words, 0, 1);
                    enc.dispatchGroups(ceilDiv(dense_words, 256), 1, 1);
                }
                enc.barrier();
                if (ts_base) |tb| cb.writeTimestamp(tb + 9);

                if (use_atomic_bgemv) {
                    enc.setPipeline(self.p.moe_bucket_gemv_down_atomic.?);
                    enc.setBuffer(self.moe_act_buf, 0, 0);
                    enc.setRef(lw.down_exps, 1);
                    enc.setBuffer(self.tile_meta_buf, 0, 2);
                    enc.setBuffer(self.total_tiles_buf, 0, 3);
                    enc.setBuffer(self.bucket_tok_buf, 0, 4);
                    enc.setBuffer(self.bucket_wt_buf, 0, 5);
                    enc.setBuffer(self.attn_dense_buf, 0, 6);
                    enc.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 7);
                    if (use_ind) {
                        enc.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
                    } else {
                        enc.dispatchGroups(dn_gx, max_tiles, 1);
                    }
                    enc.barrier();
                } else if (use_bgemv_m4) {
                    if (use_bgemv_f16_act) {
                        enc.setPipeline(self.p.moe_bucket_gemv_down_f16_in_m4.?);
                        enc.setBuffer(self.act_bucket_f16_buf, 0, 0);
                    } else {
                        enc.setPipeline(self.p.moe_bucket_gemv_down_f16_m4.?);
                        enc.setBuffer(self.moe_act_buf, 0, 0);
                    }
                    enc.setRef(lw.down_exps, 1);
                    enc.setBuffer(self.tile_meta_buf, 0, 2);
                    enc.setBuffer(self.total_tiles_buf, 0, 3);
                    enc.setBuffer(self.gu_bucket_buf, 0, 4);
                    enc.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
                    if (use_ind) {
                        enc.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
                    } else {
                        enc.dispatchGroups(dn_gx, max_tiles, 1);
                    }
                    enc.barrier();

                    enc.setPipeline(self.p.moe_unbucket_combine_f16.?);
                    enc.setBuffer(self.gu_bucket_buf, 0, 0);
                    enc.setBuffer(self.inv_pos_buf, 0, 1);
                    enc.setBuffer(self.route_weights_buf, 0, 2);
                    enc.setBuffer(self.attn_dense_buf, 0, 3);
                    enc.setU32Pair(rows, HIDDEN_SIZE, 4);
                    enc.setU32Pair(TOP_K, 0, 5);
                    enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
                    enc.barrier();
                } else {
                    enc.setPipeline(self.p.moe_bucket_gemv_down.?);
                    enc.setBuffer(self.moe_act_buf, 0, 0);
                    enc.setRef(lw.down_exps, 1);
                    enc.setBuffer(self.tile_meta_buf, 0, 2);
                    enc.setBuffer(self.total_tiles_buf, 0, 3);
                    enc.setBuffer(self.gu_bucket_buf, 0, 4);
                    enc.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
                    if (use_ind) {
                        enc.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
                    } else {
                        enc.dispatchGroups(dn_gx, max_tiles, 1);
                    }
                    enc.barrier();

                    enc.setPipeline(self.p.moe_unbucket_combine.?);
                    enc.setBuffer(self.gu_bucket_buf, 0, 0);
                    enc.setBuffer(self.inv_pos_buf, 0, 1);
                    enc.setBuffer(self.route_weights_buf, 0, 2);
                    enc.setBuffer(self.attn_dense_buf, 0, 3);
                    enc.setU32Pair(rows, HIDDEN_SIZE, 4);
                    enc.setU32Pair(TOP_K, 0, 5);
                    enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
                    enc.barrier();
                }
                if (ts_base) |tb| cb.writeTimestamp(tb + 10);
            } else if (use_bucketed_wmma) {
                if (self.use_tfq3) {
                    self.dispatchFwht128(&enc, q_norm_ref, q_norm_ref, rows, HIDDEN_SIZE);

                    enc.setPipeline(self.p.moe_bucket_build.?);
                    enc.setBuffer(self.route_ids_buf, 0, 0);
                    enc.setBuffer(self.bucket_tok_buf, 0, 1);
                    enc.setBuffer(self.inv_pos_buf, 0, 2);
                    enc.setBuffer(self.tile_meta_buf, 0, 3);
                    enc.setBuffer(self.total_tiles_buf, 0, 4);
                    enc.setU32Pair(rows, TOP_K, 5);
                    enc.dispatchGroups(1, 1, 1);
                    enc.barrier();

                    self.dispatchF32ToF16(&enc, q_norm_ref, 0, rows * HIDDEN_SIZE);
                    enc.barrier();

                    const max_tiles = kink2.maxBucketTiles(rows, TOP_K);
                    enc.setPipeline(self.p.moe_wmma_gu_qk3.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(lw.gu_exps, 1);
                    enc.setBuffer(self.bucket_tok_buf, 0, 2);
                    enc.setBuffer(self.tile_meta_buf, 0, 3);
                    enc.setBuffer(self.total_tiles_buf, 0, 4);
                    enc.setBuffer(self.gu_bucket_buf, 0, 5);
                    enc.setU32Pair(HIDDEN_SIZE, 2 * FFN_INTERMEDIATE, 6);
                    enc.dispatchGroups(ceilDiv(2 * FFN_INTERMEDIATE, kink2.MOE_WMMA_TILE_N), max_tiles, 1);
                    enc.barrier();
                    if (ts_base) |tb| cb.writeTimestamp(tb + 9);

                    const total_pairs = rows * TOP_K;
                    enc.setPipeline(self.p.situ_f32.?);
                    enc.setBuffer(self.gu_bucket_buf, 0, 0);
                    enc.setBuffer(self.moe_act_buf, 0, 1);
                    enc.setU32Pair(total_pairs, FFN_INTERMEDIATE, 2);
                    enc.dispatchGroups(ceilDiv(total_pairs * FFN_INTERMEDIATE, kink2.VEC_WG_SIZE), 1, 1);
                    enc.barrier();

                    self.dispatchFwht128(&enc, self.moe_act_buf.view(0), self.moe_act_buf.view(0), total_pairs, FFN_INTERMEDIATE);
                    enc.barrier();

                    self.dispatchF32ToF16Ref(&enc, self.moe_act_buf.view(0), self.act_bucket_f16_buf.view(0), total_pairs * FFN_INTERMEDIATE);
                    enc.barrier();

                    enc.setPipeline(self.p.moe_wmma_down_qk3.?);
                    enc.setBuffer(self.act_bucket_f16_buf, 0, 0);
                    enc.setRef(lw.down_exps, 1);
                    enc.setBuffer(self.tile_meta_buf, 0, 2);
                    enc.setBuffer(self.total_tiles_buf, 0, 3);
                    enc.setBuffer(self.gu_bucket_buf, 0, 4);
                    enc.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
                    enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.MOE_WMMA_TILE_N), max_tiles, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.moe_unbucket_combine.?);
                    enc.setBuffer(self.gu_bucket_buf, 0, 0);
                    enc.setBuffer(self.inv_pos_buf, 0, 1);
                    enc.setBuffer(self.route_weights_buf, 0, 2);
                    enc.setBuffer(self.attn_dense_buf, 0, 3);
                    enc.setU32Pair(rows, HIDDEN_SIZE, 4);
                    enc.setU32Pair(TOP_K, 0, 5);
                    enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
                    enc.barrier();
                    if (ts_base) |tb| cb.writeTimestamp(tb + 10);
                } else {
                    if (!router_wmma and !ffn_is_f16) {
                        self.dispatchF32ToF16(&enc, q_norm_ref, 0, rows * HIDDEN_SIZE);
                    }

                    const fused_tile_m = cfg.fused_tile_m;
                    const tile_m = cfg.moe_tile_m;
                    const use_dn_64x128 = cfg.use_dn_64x128;
                    const use_atomic_dn_64x128 = cfg.use_atomic_dn_64x128;
                    const use_dn_64x128_f16 = cfg.use_dn_64x128_f16;
                    const use_dn_128x128_f16 = cfg.use_dn_128x128_f16;
                    const use_dn_128x256_f16 = cfg.use_dn_128x256_f16;
                    const use_par_bucket = cfg.use_par_bucket;
                    const gu_gx: u32 = if (fused_tile_m != null)
                        ceilDiv(FFN_INTERMEDIATE, if (cfg.use_gu_128x128_k32) kprefill.WMMA_TILE_N128 else kprefill.WMMA_TILE_N)
                    else
                        ceilDiv(2 * FFN_INTERMEDIATE, kink2.MOE_WMMA_TILE_N);
                    const dn_tile_n: u32 = if (use_dn_128x256_f16)
                        kprefill.WMMA_TILE_N256
                    else if (use_dn_64x128 or use_dn_128x128_f16)
                        kprefill.WMMA_TILE_N128
                    else
                        kink2.MOE_WMMA_TILE_N;
                    const dn_gx: u32 = ceilDiv(HIDDEN_SIZE, dn_tile_n);
                    const use_ind = cfg.use_indirect_moe and (use_par_bucket or self.p.moe_bucket_build_tiled != null);

                    if (use_par_bucket) {
                        const n_chunks = kprefill.MOE_BUCKET_PAR_CHUNKS;
                        enc.setPipeline(self.p.moe_bucket_par_hist.?);
                        enc.setBuffer(self.route_ids_buf, 0, 0);
                        enc.setBuffer(self.bucket_chunk_cnt_buf, 0, 1);
                        enc.setU32Pair(rows, TOP_K, 2);
                        enc.setU32Pair(n_chunks, 0, 3);
                        enc.dispatchGroups(n_chunks, 1, 1);
                        enc.barrier();

                        if (self.p.moe_bucket_par_scatter_meta != null and !self.ctx.caps.is_uma) {
                            const sm_pipe = self.p.moe_bucket_par_scatter_meta.?;
                            enc.setPipeline(sm_pipe);
                            enc.setBuffer(self.route_ids_buf, 0, 0);
                            enc.setBuffer(self.bucket_chunk_cnt_buf, 0, 1);
                            enc.setBuffer(self.bucket_tok_buf, 0, 2);
                            enc.setBuffer(self.inv_pos_buf, 0, 3);
                            enc.setBuffer(self.tile_meta_buf, 0, 4);
                            enc.setBuffer(self.total_tiles_buf, 0, 5);
                            enc.setU32Pair(rows, TOP_K, 6);
                            enc.setU32Pair(n_chunks, tile_m, 7);
                            enc.setU32Pair(if (use_ind) gu_gx else 0, if (use_ind) dn_gx else 0, 8);
                            enc.dispatchGroups(n_chunks, 1, 1);
                        } else {
                            enc.setPipeline(self.p.moe_bucket_par_prefix.?);
                            enc.setBuffer(self.bucket_chunk_cnt_buf, 0, 0);
                            enc.setBuffer(self.bucket_chunk_off_buf, 0, 1);
                            enc.setBuffer(self.tile_meta_buf, 0, 2);
                            enc.setBuffer(self.total_tiles_buf, 0, 3);
                            enc.setU32Pair(n_chunks, tile_m, 4);
                            enc.setU32Pair(if (use_ind) gu_gx else 0, if (use_ind) dn_gx else 0, 5);
                            enc.dispatchGroups(1, 1, 1);
                            enc.barrier();

                            enc.setPipeline(self.p.moe_bucket_par_scatter.?);
                            enc.setBuffer(self.route_ids_buf, 0, 0);
                            enc.setBuffer(self.bucket_chunk_off_buf, 0, 1);
                            enc.setBuffer(self.bucket_tok_buf, 0, 2);
                            enc.setBuffer(self.inv_pos_buf, 0, 3);
                            enc.setU32Pair(rows, TOP_K, 4);
                            enc.setU32Pair(n_chunks, 0, 5);
                            enc.dispatchGroups(n_chunks, 1, 1);
                        }
                    } else if (self.p.moe_bucket_build_tiled) |tb_pipe| {
                        const ind_packed: u32 = if (use_ind) packIndirectGridX(gu_gx, dn_gx) else 0;
                        enc.setPipeline(tb_pipe);
                        enc.setBuffer(self.route_ids_buf, 0, 0);
                        enc.setBuffer(self.bucket_tok_buf, 0, 1);
                        enc.setBuffer(self.inv_pos_buf, 0, 2);
                        enc.setBuffer(self.tile_meta_buf, 0, 3);
                        enc.setBuffer(self.total_tiles_buf, 0, 4);
                        enc.setU32Pair(rows, TOP_K, 5);
                        enc.setU32Pair(tile_m, ind_packed, 6);
                        if (use_atomic_dn_64x128) {
                            enc.setBuffer(self.route_weights_buf, 0, 7);
                            enc.setBuffer(self.bucket_wt_buf, 0, 8);
                        } else {
                            enc.setAddr(0, 7);
                            enc.setAddr(0, 8);
                        }
                        enc.dispatchGroups(1, 1, 1);
                    } else {
                        enc.setPipeline(self.p.moe_bucket_build.?);
                        enc.setBuffer(self.route_ids_buf, 0, 0);
                        enc.setBuffer(self.bucket_tok_buf, 0, 1);
                        enc.setBuffer(self.inv_pos_buf, 0, 2);
                        enc.setBuffer(self.tile_meta_buf, 0, 3);
                        enc.setBuffer(self.total_tiles_buf, 0, 4);
                        enc.setU32Pair(rows, TOP_K, 5);
                        enc.dispatchGroups(1, 1, 1);
                    }
                    if (use_ind) enc.indirectBarrier() else enc.barrier();

                    const max_tiles = kprefill.maxBucketTilesTiled(rows, TOP_K, tile_m);
                    if (fused_tile_m) |ftm| {
                        const fused_pipe = if (ftm == kprefill.WMMA_TILE_M128)
                            (if (cfg.use_gu_128x128_k32 and self.p.moe_wmma_128x128_gu_situ_f16_k32_v4 != null)
                                self.p.moe_wmma_128x128_gu_situ_f16_k32_v4.?
                            else if (cfg.use_moe_128_k32 and self.p.moe_wmma_128x64_gu_situ_f16_k32_v4 != null)
                                self.p.moe_wmma_128x64_gu_situ_f16_k32_v4.?
                            else
                                self.p.moe_wmma_128x64_gu_situ_f16.?)
                        else
                            (k64_gu_pipe orelse self.p.moe_wmma_64x64_gu_situ_f16.?);
                        enc.setPipeline(fused_pipe);
                        enc.setBuffer(self.x_f16_buf, 0, 0);
                        enc.setRef(lw.gu_exps, 1);
                        enc.setBuffer(self.bucket_tok_buf, 0, 2);
                        enc.setBuffer(self.tile_meta_buf, 0, 3);
                        enc.setBuffer(self.total_tiles_buf, 0, 4);
                        enc.setBuffer(self.act_bucket_f16_buf, 0, 5);
                        enc.setU32Pair(HIDDEN_SIZE, FFN_INTERMEDIATE, 6);
                        if (use_ind) {
                            enc.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_GU_BYTE_OFF);
                        } else {
                            enc.dispatchGroups(gu_gx, max_tiles, 1);
                        }
                        if (use_atomic_dn_64x128) {
                            const dense_words = rows * HIDDEN_SIZE;
                            enc.setPipeline(self.p.zero_u32);
                            enc.setBuffer(self.attn_dense_buf, 0, 0);
                            enc.setU32Pair(dense_words, 0, 1);
                            enc.dispatchGroups(ceilDiv(dense_words, 256), 1, 1);
                        }
                        enc.barrier();
                        if (ts_base) |tb| cb.writeTimestamp(tb + 9);
                    } else {
                        const gu_pipe = switch (tile_m) {
                            128 => self.p.moe_wmma_128x64_gu.?,
                            64 => self.p.moe_wmma_64x64_gu.?,
                            32 => self.p.moe_wmma_32x64_gu.?,
                            else => self.p.moe_wmma_gu.?,
                        };
                        enc.setPipeline(gu_pipe);
                        enc.setBuffer(self.x_f16_buf, 0, 0);
                        enc.setRef(lw.gu_exps, 1);
                        enc.setBuffer(self.bucket_tok_buf, 0, 2);
                        enc.setBuffer(self.tile_meta_buf, 0, 3);
                        enc.setBuffer(self.total_tiles_buf, 0, 4);
                        enc.setBuffer(self.gu_bucket_buf, 0, 5);
                        enc.setU32Pair(HIDDEN_SIZE, 2 * FFN_INTERMEDIATE, 6);
                        if (use_ind) {
                            enc.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_GU_BYTE_OFF);
                        } else {
                            enc.dispatchGroups(gu_gx, max_tiles, 1);
                        }
                        if (use_atomic_dn_64x128) {
                            const dense_words = rows * HIDDEN_SIZE;
                            enc.setPipeline(self.p.zero_u32);
                            enc.setBuffer(self.attn_dense_buf, 0, 0);
                            enc.setU32Pair(dense_words, 0, 1);
                            enc.dispatchGroups(ceilDiv(dense_words, 256), 1, 1);
                        }
                        enc.barrier();
                        if (ts_base) |tb| cb.writeTimestamp(tb + 9);

                        const total_pairs = rows * TOP_K;
                        enc.setPipeline(self.p.situ_to_f16.?);
                        enc.setBuffer(self.gu_bucket_buf, 0, 0);
                        enc.setBuffer(self.act_bucket_f16_buf, 0, 1);
                        enc.setU32Pair(total_pairs, FFN_INTERMEDIATE, 2);
                        enc.dispatchGroups(ceilDiv(total_pairs * FFN_INTERMEDIATE, kink2.VEC_WG_SIZE), 1, 1);
                        enc.barrier();
                    }

                    if (use_atomic_dn_64x128) {
                        enc.setPipeline(self.p.moe_wmma_64x128_down_atomic.?);
                        enc.setBuffer(self.act_bucket_f16_buf, 0, 0);
                        enc.setRef(lw.down_exps, 1);
                        enc.setBuffer(self.tile_meta_buf, 0, 2);
                        enc.setBuffer(self.total_tiles_buf, 0, 3);
                        enc.setBuffer(self.bucket_tok_buf, 0, 4);
                        enc.setBuffer(self.bucket_wt_buf, 0, 5);
                        enc.setBuffer(self.attn_dense_buf, 0, 6);
                        enc.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 7);
                        if (use_ind) {
                            enc.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
                        } else {
                            enc.dispatchGroups(dn_gx, max_tiles, 1);
                        }
                        enc.barrier();
                    } else if (use_dn_64x128_f16 or use_dn_128x128_f16) {
                        const dn_f16_pipe = if (use_dn_128x256_f16 and self.p.moe_wmma_128x256_down_f16_k32_v4 != null)
                            self.p.moe_wmma_128x256_down_f16_k32_v4.?
                        else if (use_dn_128x128_f16)
                            self.p.moe_wmma_128x128_down_f16_k32_v4.?
                        else
                            (k64_dn_pipe orelse self.p.moe_wmma_64x128_down_f16.?);
                        enc.setPipeline(dn_f16_pipe);
                        enc.setBuffer(self.act_bucket_f16_buf, 0, 0);
                        enc.setRef(lw.down_exps, 1);
                        enc.setBuffer(self.tile_meta_buf, 0, 2);
                        enc.setBuffer(self.total_tiles_buf, 0, 3);
                        enc.setBuffer(self.gu_bucket_buf, 0, 4);
                        enc.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
                        if (use_ind) {
                            enc.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
                        } else {
                            enc.dispatchGroups(dn_gx, max_tiles, 1);
                        }
                        enc.barrier();

                        enc.setPipeline(self.p.moe_unbucket_combine_f16.?);
                        enc.setBuffer(self.gu_bucket_buf, 0, 0);
                        enc.setBuffer(self.inv_pos_buf, 0, 1);
                        enc.setBuffer(self.route_weights_buf, 0, 2);
                        enc.setBuffer(self.attn_dense_buf, 0, 3);
                        enc.setU32Pair(rows, HIDDEN_SIZE, 4);
                        enc.setU32Pair(TOP_K, 0, 5);
                        enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
                        enc.barrier();
                    } else {
                        const dn_pipe = switch (tile_m) {
                            128 => self.p.moe_wmma_128x64_down.?,
                            64 => if (use_dn_64x128) self.p.moe_wmma_64x128_down.? else self.p.moe_wmma_64x64_down.?,
                            32 => self.p.moe_wmma_32x64_down.?,
                            else => self.p.moe_wmma_down.?,
                        };
                        enc.setPipeline(dn_pipe);
                        enc.setBuffer(self.act_bucket_f16_buf, 0, 0);
                        enc.setRef(lw.down_exps, 1);
                        enc.setBuffer(self.tile_meta_buf, 0, 2);
                        enc.setBuffer(self.total_tiles_buf, 0, 3);
                        enc.setBuffer(self.gu_bucket_buf, 0, 4);
                        enc.setU32Pair(FFN_INTERMEDIATE, HIDDEN_SIZE, 5);
                        if (use_ind) {
                            enc.dispatchIndirect(self.total_tiles_buf, kprefill.INDIRECT_CMD_DN_BYTE_OFF);
                        } else {
                            enc.dispatchGroups(dn_gx, max_tiles, 1);
                        }
                        enc.barrier();

                        enc.setPipeline(self.p.moe_unbucket_combine.?);
                        enc.setBuffer(self.gu_bucket_buf, 0, 0);
                        enc.setBuffer(self.inv_pos_buf, 0, 1);
                        enc.setBuffer(self.route_weights_buf, 0, 2);
                        enc.setBuffer(self.attn_dense_buf, 0, 3);
                        enc.setU32Pair(rows, HIDDEN_SIZE, 4);
                        enc.setU32Pair(TOP_K, 0, 5);
                        enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), rows, 1);
                        enc.barrier();
                    }
                    if (ts_base) |tb| cb.writeTimestamp(tb + 10);
                }
            } else if (self.use_tfq3) {
                self.dispatchFwht128(&enc, q_norm_ref, q_norm_ref, rows, HIDDEN_SIZE);
                enc.barrier();

                enc.setPipeline(self.p.moe_gu_situ_qk3.?);
                enc.setRef(q_norm_ref, 0);
                enc.setRef(lw.gu_exps, 1);
                enc.setBuffer(self.route_ids_buf, 0, 2);
                enc.setBuffer(self.moe_act_buf, 0, 3);
                enc.setU32Pair(rows, HIDDEN_SIZE, 4);
                enc.setU32Pair(FFN_INTERMEDIATE, TOP_K, 5);
                enc.dispatchGroups(ceilDiv(FFN_INTERMEDIATE, kink2.MOE_GEMV_ROWS_PER_WG), TOP_K, rows);
                enc.barrier();
                if (ts_base) |tb| cb.writeTimestamp(tb + 9);

                self.dispatchFwht128(&enc, self.moe_act_buf.view(0), self.moe_act_buf.view(0), rows * TOP_K, FFN_INTERMEDIATE);
                enc.barrier();

                enc.setPipeline(self.p.moe_down_combine_qk3.?);
                enc.setBuffer(self.moe_act_buf, 0, 0);
                enc.setRef(lw.down_exps, 1);
                enc.setBuffer(self.route_ids_buf, 0, 2);
                enc.setBuffer(self.route_weights_buf, 0, 3);
                enc.setBuffer(self.attn_dense_buf, 0, 4);
                enc.setU32Pair(rows, HIDDEN_SIZE, 5);
                enc.setU32Pair(FFN_INTERMEDIATE, TOP_K, 6);
                enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.MOE_GEMV_ROWS_PER_WG), rows, 1);
                enc.barrier();
                if (ts_base) |tb| cb.writeTimestamp(tb + 10);
            } else {
                enc.setPipeline(self.p.moe_gu_situ.?);
                enc.setRef(q_norm_ref, 0);
                enc.setRef(lw.gu_exps, 1);
                enc.setBuffer(self.route_ids_buf, 0, 2);
                enc.setBuffer(self.moe_act_buf, 0, 3);
                enc.setU32Pair(rows, HIDDEN_SIZE, 4);
                enc.setU32Pair(FFN_INTERMEDIATE, TOP_K, 5);
                enc.dispatchGroups(ceilDiv(FFN_INTERMEDIATE, kink2.MOE_GU_GEMV_ROWS_PER_WG), TOP_K, rows);
                enc.barrier();
                if (ts_base) |tb| cb.writeTimestamp(tb + 9);

                enc.setPipeline(self.p.moe_down_combine.?);
                enc.setBuffer(self.moe_act_buf, 0, 0);
                enc.setRef(lw.down_exps, 1);
                enc.setBuffer(self.route_ids_buf, 0, 2);
                enc.setBuffer(self.route_weights_buf, 0, 3);
                enc.setBuffer(self.attn_dense_buf, 0, 4);
                enc.setU32Pair(rows, HIDDEN_SIZE, 5);
                enc.setU32Pair(FFN_INTERMEDIATE, TOP_K, 6);
                enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.MOE_DOWN_GEMV_ROWS_PER_WG), rows, 1);
                enc.barrier();
                if (ts_base) |tb| cb.writeTimestamp(tb + 10);
            }

            if (opts.trace_conv) {
                self.dispatchCopyRows(&enc, self.attn_dense_buf.view(0), self.convTraceRef(v.cache_slot, 3), rows, HIDDEN_SIZE, HIDDEN_SIZE, 0);
            }
            const use_conv_mlp_prefill = (rows >= 64) and (self.p.short_conv_mlp_partial_prefill != null) and (self.p.short_conv_hist_update != null);
            enc.setPipeline(if (use_conv_mlp_prefill) self.p.short_conv_mlp_partial_prefill.? else self.p.short_conv_mlp_partial);
            enc.setBuffer(self.attn_dense_buf, 0, 0);
            enc.setRef(lw.ffn_post_conv, 1);
            enc.setRef(self.convHistRef(v.cache_slot, 3), 2);
            enc.setBuffer(self.partial_buf, 0, 3);
            enc.setBuffer(self.p_buf, 0, 4);
            enc.setU32Pair(rows, HIDDEN_SIZE, 5);
            if (use_conv_mlp_prefill) {
                enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.SHORT_CONV_PREFILL_TILE_C), ceilDiv(rows, kink2.SHORT_CONV_PREFILL_TILE_R), 1);
            } else {
                enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kink2.VEC_WG_SIZE), 1, 1);
            }
            enc.barrier();
            if (ts_base) |tb| cb.writeTimestamp(tb + 11);
            if (use_conv_mlp_prefill) {
                self.dispatchShortConvHistUpdate(&enc, self.attn_dense_buf.view(0), self.convHistRef(v.cache_slot, 3), rows, HIDDEN_SIZE);
            }

            if (vi == LOOP_START - 1) {
                self.dispatchCopyRows(&enc, self.p_buf.view(0), self.prelude_buf.view(0), rows, HIDDEN_SIZE, HIDDEN_SIZE, 0);
                enc.barrier();
            }
        }
        if (prof_on) cb.writeTimestamp(50);

        const need_final = opts.need_logits or opts.capture_taps or opts.all_logits;
        if (need_final) {
            const out_vocab = self.w.unpadded_vocab;
            if (opts.capture_taps or opts.all_logits) {
                self.dispatchAttnRes(&enc, self.blocks_buf.view(0), self.p_buf.view(0), self.w.output_res_query, q_norm_ref, rows, 4, 1, self.w.output_norm, 0, false);
                enc.barrier();
                if (opts.capture_taps) {
                    self.dispatchCaptureTap(&enc, q_norm_ref, 3, rows);
                }
            } else {
                const last_row: usize = @as(usize, rows) - 1;
                const last_blocks = self.blocks_buf.view(last_row * 4 * @as(usize, HIDDEN_SIZE) * 4);
                const last_p = self.p_buf.view(last_row * @as(usize, HIDDEN_SIZE) * 4);
                self.dispatchAttnRes(&enc, last_blocks, last_p, self.w.output_res_query, q_norm_ref, 1, 4, 1, self.w.output_norm, 0, false);
                enc.barrier();
            }

            if (opts.all_logits) {
                self.dispatchDenseSingle(&enc, q_norm_ref, self.w.output, self.verify_logits_buf.?.view(0), rows, HIDDEN_SIZE, out_vocab);
                enc.barrier();

                if (opts.softcap_all_logits) {
                    const total_logits: u32 = rows * out_vocab;
                    enc.setPipeline(self.p.softcap);
                    enc.setBuffer(self.verify_logits_buf.?, 0, 0);
                    enc.setU32Pair(total_logits, 0, 1);
                    enc.dispatchGroups(ceilDiv(total_logits, kink2.VEC_WG_SIZE), 1, 1);
                    enc.barrier();
                }

                self.dispatchArgmax(&enc, self.verify_logits_buf.?.view(0), self.out_tok_buf.view(0), out_vocab, rows);
            } else if (opts.need_logits) {
                const last_norm_ref = if (opts.capture_taps)
                    q_norm_ref.at((@as(usize, rows) - 1) * @as(usize, HIDDEN_SIZE) * 4)
                else
                    q_norm_ref;
                if (self.use_tfq3) {
                    self.dispatchFwht128(&enc, last_norm_ref, last_norm_ref, 1, HIDDEN_SIZE);
                    enc.barrier();
                }
                self.dispatchDenseSingle(&enc, last_norm_ref, self.w.output, self.logits_buf.view(0), 1, HIDDEN_SIZE, out_vocab);
                enc.barrier();

                self.dispatchArgmax(&enc, self.logits_buf.view(0), self.out_tok_buf.view(0), out_vocab, 1);
            } else if (opts.absorb_taps) {
                enc.barrier();
            }

            if (opts.absorb_taps) {
                self.dspark_drafter.?.absorb(&enc, self.taps_buf.?.view(0), pos0, rows, self.targetRefs());
            }
        }
        if (prof_on) cb.writeTimestamp(51);

        enc.end();
        const t_rec1: u64 = if (prof_on) os.nowNs() else 0;
        try cb.commit();
        try self.ctx.waitIdle();

        if (prof_on) {
            var ts: [56]u64 = @splat(0);
            self.ctx.readTimestampNs(0, 52, &ts) catch {};
            const us = struct {
                fn f(a_ns: u64, b_ns: u64) f64 {
                    return if (b_ns >= a_ns) @as(f64, @floatFromInt(b_ns - a_ns)) / 1000.0 else 0.0;
                }
            }.f;
            var buf: [512]u8 = undefined;
            const s0 = std.fmt.bufPrint(&buf, "INK2_PROF rows={d} pos={d} total={d:.2}ms embed={d:.1}us visits48={d:.2}ms lm_head={d:.2}ms cpu_rec={d:.0}us\n", .{
                rows,
                pos0,
                us(ts[0], ts[51]) / 1000.0,
                us(ts[0], ts[1]),
                us(ts[1], ts[50]) / 1000.0,
                us(ts[50], ts[51]) / 1000.0,
                us(t_rec0, t_rec1),
            }) catch "";
            os.writeStderr(s0);
            const names = [_][]const u8{ "v1_loc_ung", "v5_glb_ung", "v18_loc_gat", "v23_glb_gat" };
            const bases = [_]u32{ 2, 14, 26, 38 };
            for (names, bases) |nm, tb| {
                const line = std.fmt.bufPrint(&buf, "  {s}: msg={d:.0} pre={d:.0} proj={d:.0} convKV={d:.0} attn={d:.0} o={d:.0} mid={d:.0} rtr={d:.0} gu={d:.0} dn={d:.0} post={d:.0} | tot={d:.0}us\n", .{
                    nm,
                    us(ts[tb], ts[tb + 1]),
                    us(ts[tb + 1], ts[tb + 2]),
                    us(ts[tb + 2], ts[tb + 3]),
                    us(ts[tb + 3], ts[tb + 4]),
                    us(ts[tb + 4], ts[tb + 5]),
                    us(ts[tb + 5], ts[tb + 6]),
                    us(ts[tb + 6], ts[tb + 7]),
                    us(ts[tb + 7], ts[tb + 8]),
                    us(ts[tb + 8], ts[tb + 9]),
                    us(ts[tb + 9], ts[tb + 10]),
                    us(ts[tb + 10], ts[tb + 11]),
                    us(ts[tb], ts[tb + 11]),
                }) catch "";
                os.writeStderr(line);
            }
        }

        if (!opts.trace_conv) {
            self.pos += rows;
            self.has_logits = opts.need_logits;
            self.logits_softcapped = false;
        }
    }
};

test "inkling2 helper spirv modules validate" {
    const a = std.testing.allocator;
    const k1 = try buildCopyRowsF32(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildZeroU32(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    const k3 = try buildSituF32(a);
    defer a.free(k3);
    try spv.validateModule(k3);
}

test "inkling2 48-visit schedule invariants" {
    var global_visits: usize = 0;
    var gated_visits: usize = 0;
    for (0..NUM_VISITS) |vi| {
        const v = visitSchedule(vi);
        try std.testing.expectEqual(vi, v.cache_slot);
        try std.testing.expect(v.layer < NUM_LAYERS);
        if (v.is_global) global_visits += 1;
        if (v.gated) gated_visits += 1;

        if (vi < 6) {
            try std.testing.expectEqual(vi, v.layer);
            try std.testing.expectEqual(@as(u8, 0), v.pass);
            try std.testing.expect(!v.gated);
        } else if (vi < 18) {
            try std.testing.expectEqual(vi, v.layer);
            try std.testing.expectEqual(@as(u8, 1), v.pass);
            try std.testing.expect(!v.gated);
        } else if (vi < 30) {
            try std.testing.expectEqual(6 + (vi - 18), v.layer);
            try std.testing.expectEqual(@as(u8, 2), v.pass);
            try std.testing.expect(v.gated);
        } else if (vi < 42) {
            try std.testing.expectEqual(6 + (vi - 30), v.layer);
            try std.testing.expectEqual(@as(u8, 3), v.pass);
            try std.testing.expect(v.gated);
        } else {
            try std.testing.expectEqual(18 + (vi - 42), v.layer);
            try std.testing.expectEqual(@as(u8, 0), v.pass);
            try std.testing.expect(!v.gated);
        }
    }

    try std.testing.expectEqual(@as(usize, 8), global_visits);
    try std.testing.expectEqual(@as(usize, 24), gated_visits);
    try std.testing.expectEqual(@as(u32, 0), visitSchedule(0).blocks_in);
    try std.testing.expectEqual(@as(u32, 1), visitSchedule(0).mlp_sources_blocks);
    try std.testing.expectEqual(@as(u32, 1), visitSchedule(6).blocks_in);
    try std.testing.expectEqual(@as(u32, 2), visitSchedule(6).mlp_sources_blocks);
    try std.testing.expectEqual(@as(u32, 2), visitSchedule(24).blocks_in);
    try std.testing.expectEqual(@as(u32, 3), visitSchedule(24).mlp_sources_blocks);
    try std.testing.expectEqual(@as(u32, 3), visitSchedule(42).blocks_in);
    try std.testing.expectEqual(@as(u32, 4), visitSchedule(42).mlp_sources_blocks);
    try std.testing.expectEqual(@as(u32, 4), visitSchedule(47).blocks_in);
    try std.testing.expectEqual(@as(u32, 4), visitSchedule(47).mlp_sources_blocks);
}

test "inkling2 pack specs and streaming vktf cache round-trip" {
    const a = std.testing.allocator;
    const specs = buildPackSpecs(DEFAULT_VOCAB, false);
    try std.testing.expectEqual(PACKED_ENTRY_COUNT, specs.len);
    try std.testing.expectEqualStrings("token_embd", specs[0].name());
    try std.testing.expectEqualStrings("output", specs[1].name());
    try std.testing.expectEqualStrings("blk.0.qgrs", specs[2].name());
    try std.testing.expectEqualStrings("blk.23.down_exps", specs[PACKED_ENTRY_COUNT - 1].name());
    try std.testing.expectEqual(gguf.FORMAT_QK4_128, specs[PACKED_ENTRY_COUNT - 1].format);

    const q3_specs = buildPackSpecs(DEFAULT_VOCAB, true);
    try std.testing.expectEqual(PACKED_ENTRY_COUNT, q3_specs.len);
    try std.testing.expectEqual(pack_cache.FORMAT_QK4_256, q3_specs[0].format);
    try std.testing.expectEqual(gguf.FORMAT_QK3_128, q3_specs[1].format);
    try std.testing.expectEqual(gguf.FORMAT_QK3_128, q3_specs[2].format);
    try std.testing.expectEqual(gguf.FORMAT_QK3_128, q3_specs[PACKED_ENTRY_COUNT - 1].format);
    try std.testing.expectEqual(@as(usize, 1_032_192), KV_SPLIT_BYTE_OFF_QK3);

    const fp1 = computeFingerprint("model_a.gguf", 17_480_000_000, DEFAULT_VOCAB, DEFAULT_UNPADDED_VOCAB);
    const fp2 = computeFingerprint("model_a.gguf", 17_480_000_000, DEFAULT_VOCAB, DEFAULT_UNPADDED_VOCAB);
    const fp3 = computeFingerprint("model_b.gguf", 17_480_000_000, DEFAULT_VOCAB, DEFAULT_UNPADDED_VOCAB);
    const fp_q3 = computeFingerprintFor("model_a.gguf", 17_480_000_000, DEFAULT_VOCAB, DEFAULT_UNPADDED_VOCAB, true);
    try std.testing.expectEqual(fp1, fp2);
    try std.testing.expect(fp1 != fp3);
    try std.testing.expect(fp1 != fp_q3);

    const mini_specs = [_]PackSpec{
        PackSpec.init("blk.0.qgrs", .layer_qgrs, 0, 2, 256, pack_cache.FORMAT_QK4_256, gguf.qk4_256ByteSize(2, 256)),
        PackSpec.init("blk.0.down_exps", .layer_down_exps, 0, 3, 128, gguf.FORMAT_QK4_128, gguf.qk4_128ByteSize(3, 128)),
        PackSpec.init("blk.0.o", .layer_o, 0, 2, 128, gguf.FORMAT_QK3_128, gguf.qk3_128ByteSize(2, 128)),
    };
    const path = "/tmp/vktf_inkling2_stream_test.vktf";
    defer removeFilePath(a, path);

    var d0: [2 * kpack.QK4_TILE_BYTES]u8 = undefined;
    for (&d0, 0..) |*b, i| b.* = @truncate(i * 11 + 7);
    var d1: [3 * gguf.QK4_128_TILE_BYTES]u8 = undefined;
    for (&d1, 0..) |*b, i| b.* = @truncate(i * 17 + 3);
    var d2: [2 * gguf.QK3_128_TILE_BYTES]u8 = undefined;
    for (&d2, 0..) |*b, i| b.* = @truncate(i * 23 + 5);

    var cw = try CacheStreamWriter.begin(a, path, fp1, &mini_specs);
    errdefer cw.abort();
    try cw.writeTensor(&d0);
    try cw.writeTensor(&d1);
    try cw.writeTensor(&d2);
    try cw.finish();

    const mapped = try os.mapFile(a, path);
    defer os.unmapFile(mapped);
    const parsed = try pack_cache.validateMapped(mapped, fp1);
    try std.testing.expectEqual(@as(u32, 3), parsed.hdr.num_entries);
    try std.testing.expectEqualStrings("blk.0.qgrs", parsed.entries[0].nameSlice());
    try std.testing.expectEqual(pack_cache.FORMAT_QK4_256, parsed.entries[0].format);
    try std.testing.expectEqualStrings("blk.0.down_exps", parsed.entries[1].nameSlice());
    try std.testing.expectEqual(gguf.FORMAT_QK4_128, parsed.entries[1].format);
    try std.testing.expectEqualStrings("blk.0.o", parsed.entries[2].nameSlice());
    try std.testing.expectEqual(gguf.FORMAT_QK3_128, parsed.entries[2].format);

    const base: usize = @intCast(parsed.hdr.data_offset);
    try std.testing.expectEqualSlices(u8, &d0, mapped[base + @as(usize, @intCast(parsed.entries[0].data_off)) ..][0..d0.len]);
    try std.testing.expectEqualSlices(u8, &d1, mapped[base + @as(usize, @intCast(parsed.entries[1].data_off)) ..][0..d1.len]);
    try std.testing.expectEqualSlices(u8, &d2, mapped[base + @as(usize, @intCast(parsed.entries[2].data_off)) ..][0..d2.len]);
}

test "inkling2 dspark adaptive pruning and threshold parsing" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), DEFAULT_DSPARK_THRESH, 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_THRESH, parseDsparkThreshold(null), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_THRESH, parseDsparkThreshold(""), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_THRESH, parseDsparkThreshold("not_a_float"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_THRESH, parseDsparkThreshold("nan"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), parseDsparkThreshold("0.0"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.22), parseDsparkThreshold(" 0.22\n"), 1e-6);

    const hi = [_]f32{ 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 };
    try std.testing.expectEqual(@as(usize, 7), computePrunedDraftCount(&hi, DEFAULT_DSPARK_THRESH));

    const lo0 = [_]f32{ 0.50, 0.99, 0.99, 0.99 };
    try std.testing.expectEqual(@as(usize, 0), computePrunedDraftCount(&lo0, DEFAULT_DSPARK_THRESH));
    try std.testing.expectEqual(@as(usize, 4), computePrunedDraftCount(&lo0, 0.0));

    const mid = [_]f32{ 0.8, 0.7, 0.4, 0.95 };
    try std.testing.expectEqual(@as(usize, 2), computePrunedDraftCount(&mid, DEFAULT_DSPARK_THRESH));

    const empty: []const f32 = &.{};
    try std.testing.expectEqual(@as(usize, 0), computePrunedDraftCount(empty, DEFAULT_DSPARK_THRESH));

    const with_nan = [_]f32{ 0.9, std.math.nan(f32), 0.9 };
    try std.testing.expectEqual(@as(usize, 1), computePrunedDraftCount(&with_nan, DEFAULT_DSPARK_THRESH));
}

test "inkling2 optimal expected tok/s draft length and env override" {
    const hi = [_]f32{ 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 };
    try std.testing.expectEqual(@as(usize, 7), computeOptimalDraftCount(&hi));
    try std.testing.expectEqual(@as(usize, 7), selectDraftVerifyCount(&hi, null));
    try std.testing.expectEqual(@as(usize, 7), selectDraftVerifyCountWithGamma(&hi, null, null));

    const rebound = [_]f32{ 0.54, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 };
    const rebound_k = computeOptimalDraftCount(&rebound);
    try std.testing.expect(rebound_k >= 4);
    try std.testing.expectEqual(rebound_k, selectDraftVerifyCount(&rebound, null));
    try std.testing.expectEqual(rebound_k, selectDraftVerifyCount(&rebound, " \t\n"));
    try std.testing.expectEqual(@as(usize, 0), selectDraftVerifyCount(&rebound, "0.55"));
    try std.testing.expectEqual(@as(usize, 0), selectDraftVerifyCountWithGamma(&rebound, "0.55", "1.0"));

    const low = [_]f32{ 0.30, 0.20 };
    try std.testing.expectEqual(@as(usize, 0), computeOptimalDraftCount(&low));
    try std.testing.expectEqual(@as(usize, 2), selectDraftVerifyCount(&low, "0.0"));

    const tail_drop = [_]f32{ 0.99, 0.99, 0.10 };
    try std.testing.expectEqual(@as(usize, 2), computeOptimalDraftCount(&tail_drop));

    const mid = [_]f32{ 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70 };
    const k_g1 = computeOptimalDraftCountGamma(&mid, 1.0);
    const k_gdef = computeOptimalDraftCountGamma(&mid, DEFAULT_DSPARK_GAMMA);
    const k_ghi = computeOptimalDraftCountGamma(&mid, 3.0);
    try std.testing.expect(k_g1 >= k_gdef);
    try std.testing.expect(k_gdef >= k_ghi);
    try std.testing.expectEqual(k_g1, selectDraftVerifyCountWithGamma(&mid, null, "1.0"));
    try std.testing.expectEqual(k_ghi, selectDraftVerifyCountWithGamma(&mid, " ", "3.0"));
    try std.testing.expectEqual(k_gdef, computeOptimalDraftCountGamma(&mid, std.math.nan(f32)));
    try std.testing.expectEqual(k_gdef, computeOptimalDraftCountGamma(&mid, -1.0));

    const empty: []const f32 = &.{};
    try std.testing.expectEqual(@as(usize, 0), computeOptimalDraftCount(empty));

    const with_nan = [_]f32{ 0.99, std.math.nan(f32), 0.99 };
    try std.testing.expectEqual(@as(usize, 1), computeOptimalDraftCount(&with_nan));

    const with_zero = [_]f32{ 0.99, 0.0, 0.99 };
    try std.testing.expectEqual(@as(usize, 1), computeOptimalDraftCount(&with_zero));

    const with_neg = [_]f32{ 0.99, -0.25, 0.99 };
    try std.testing.expectEqual(@as(usize, 1), computeOptimalDraftCount(&with_neg));

    const clamped = [_]f32{ 1.5, 1.5 };
    try std.testing.expectEqual(@as(usize, 2), computeOptimalDraftCount(&clamped));
}

test "inkling2 fused moe gu selection and wave 10 tile constants" {
    try std.testing.expect(!useFusedMoeGu(383, null, true));
    try std.testing.expect(!useFusedMoeGu(383, "1", true));
    try std.testing.expect(!useFusedMoeGu(2048, null, false));
    try std.testing.expect(!useFusedMoeGu(2048, "1", false));
    try std.testing.expect(useFusedMoeGu(384, null, true));
    try std.testing.expect(useFusedMoeGu(2048, null, true));
    try std.testing.expect(useFusedMoeGu(2048, " 1\n", true));
    try std.testing.expect(!useFusedMoeGu(2048, "0", true));
    try std.testing.expect(!useFusedMoeGu(384, " 0\r\n", true));
    try std.testing.expect(useFusedMoeGu(512, "", true));
    try std.testing.expect(useFusedMoeGu(512, "invalid", true));

    try std.testing.expect(!isExplicitNon64MoeTile(null));
    try std.testing.expect(!isExplicitNon64MoeTile(""));
    try std.testing.expect(!isExplicitNon64MoeTile("64"));
    try std.testing.expect(!isExplicitNon64MoeTile("invalid"));
    try std.testing.expect(isExplicitNon64MoeTile("128"));
    try std.testing.expect(isExplicitNon64MoeTile(" 128\n"));
    try std.testing.expect(isExplicitNon64MoeTile("32"));
    try std.testing.expect(isExplicitNon64MoeTile("16"));

    try std.testing.expectEqual(@as(u32, 32), kink2.ATTN_PREFILL_TILE_M);
    try std.testing.expectEqual(@as(u32, 128), kink2.SHORT_CONV_PREFILL_TILE_C);
    try std.testing.expectEqual(@as(u32, 32), kink2.SHORT_CONV_PREFILL_TILE_R);
    try std.testing.expectEqual(@as(u32, 64), kprefill.WMMA_TILE_M64);
    try std.testing.expectEqual(@as(u32, 128), kprefill.WMMA_TILE_M128);
    try std.testing.expectEqual(@as(u32, 64), kprefill.WMMA_TILE_N);
}

test "inkling2 fused moe 128x64 vs 64x64 selection and overrides" {
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(383, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(384, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(512, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(1023, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(1024, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(2048, null, null, true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(2048, null, null, true, false));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, null, false, false));

    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, "0", null, true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, " 0\n", "128", true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, "0", "64", true, true));

    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, "16", true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, "32", true, true));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(2048, null, "64", true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, "64", false, true));
    try std.testing.expectEqual(@as(?u32, 128), selectFusedMoeTileM(512, null, "128", true, true));
    try std.testing.expectEqual(@as(?u32, 128), selectFusedMoeTileM(2048, "1", " 128\n", true, true));
    try std.testing.expectEqual(@as(?u32, null), selectFusedMoeTileM(2048, null, "128", true, false));
    try std.testing.expectEqual(@as(?u32, 64), selectFusedMoeTileM(2048, "1", "invalid", true, true));
}

test "inkling2 moe prefill tile_m selection and wave 7 scratch bounds" {
    try std.testing.expectEqual(@as(u32, 2048), MAX_PREFILL_CHUNK);
    try std.testing.expectEqual(@as(u32, 8), ATTN_SPLIT_MAX_ROWS);

    try std.testing.expectEqual(@as(u32, 16), selectMoePrefillTileM(64, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 32), selectMoePrefillTileM(192, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 32), selectMoePrefillTileM(383, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(384, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(512, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(640, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 128), selectMoePrefillTileM(1536, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 128), selectMoePrefillTileM(2048, null, true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(2048, null, true, true, false));
    try std.testing.expectEqual(@as(u32, 128), selectMoePrefillTileM(128, "128", true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(2048, " 64\n", true, true, true));
    try std.testing.expectEqual(@as(u32, 32), selectMoePrefillTileM(2048, "32", true, true, true));
    try std.testing.expectEqual(@as(u32, 16), selectMoePrefillTileM(2048, "16", true, true, true));
    try std.testing.expectEqual(@as(u32, 64), selectMoePrefillTileM(512, "128", true, true, false));
    try std.testing.expectEqual(@as(u32, 128), selectMoePrefillTileM(2048, "invalid", true, true, true));

    const cap_tiles = kink2.maxBucketTiles(MAX_PREFILL_CHUNK, TOP_K);
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(8, TOP_K, kprefill.MOE_BUCKET_GEMV_TILE_M));
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(MAX_PREFILL_CHUNK, TOP_K, 16));
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(MAX_PREFILL_CHUNK, TOP_K, 32));
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(MAX_PREFILL_CHUNK, TOP_K, 64));
    try std.testing.expect(cap_tiles >= kprefill.maxBucketTilesTiled(MAX_PREFILL_CHUNK, TOP_K, 128));
}

test "inkling2 splitk and decl check" {
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(HIDDEN_SIZE, QGRS_STRIDE, 8, SPLITK_BUF_BYTES));
    try std.testing.expectEqual(@as(u32, 4), chooseSplitK(Q_DIM, HIDDEN_SIZE, 16, SPLITK_BUF_BYTES));
    try std.testing.expectEqual(@as(u32, 1), chooseSplitK(HIDDEN_SIZE, DEFAULT_UNPADDED_VOCAB, 1, SPLITK_BUF_BYTES));
    try std.testing.expectEqual(@as(usize, 79_872), CONV_VISIT_STRIDE);
    std.testing.refAllDecls(Inkling2Model);
    std.testing.refAllDecls(Inkling2Weights);
    std.testing.refAllDecls(Pipelines);
}

test "inkling2 wave 12 compact msg weights, loop ctrl wmma, down gemv, and argmax invariants" {
    const msg_w_bytes: usize = @as(usize, kink2.LOOP_MSG_COUNT) * @as(usize, MAX_PREFILL_CHUNK) * 2 * 4;
    try std.testing.expectEqual(@as(usize, 786_432), msg_w_bytes);
    try std.testing.expectEqual(@as(u32, 64), kprefill.LOOP_CTRL_WMMA_TILE_M);
    try std.testing.expectEqual(@as(u32, 64), kprefill.LOOP_CTRL_WMMA_TILE_N);
    try std.testing.expectEqual(@as(u32, 36), ceilDiv(HIDDEN_SIZE, kprefill.LOOP_CTRL_WMMA_TILE_N));
    try std.testing.expectEqual(@as(u32, 32), ceilDiv(MAX_PREFILL_CHUNK, kprefill.LOOP_CTRL_WMMA_TILE_M));
    try std.testing.expectEqual(@as(u32, 8), kprefill.MOE_DOWN_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 8), kink2.MOE_DOWN_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 4), kprefill.MOE_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 4), kink2.MOE_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(HIDDEN_SIZE, kink2.MOE_DOWN_GEMV_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(HIDDEN_SIZE, kprefill.MOE_DOWN_GEMV_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 64), kink2.ARGMAX_STAGE0_GROUPS);
    const argmax_stage_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, kink2.ARGMAX_STAGE0_GROUPS) * 4;
    try std.testing.expectEqual(@as(usize, 524_288), argmax_stage_bytes);
    const qkv_down_sk_bytes: usize = 3 * align256(4 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, GATE_RANK) * 4);
    const ffn_down_sk_bytes: usize = align256(8 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, GATE_RANK) * 4);
    const rtr_sk_bytes: usize = align256(4 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, NUM_EXPERTS) * 4);
    try std.testing.expect(qkv_down_sk_bytes <= SPLITK_BUF_BYTES);
    try std.testing.expect(ffn_down_sk_bytes <= SPLITK_BUF_BYTES);
    try std.testing.expect(rtr_sk_bytes <= SPLITK_BUF_BYTES);
}

test "inkling2 wave 14 attn tile_m, moe 64x128 down selection, and fused qkv norm stride invariants" {
    try std.testing.expectEqual(@as(u32, 32), kink2.ATTN_PREFILL_TILE_M);
    try std.testing.expectEqual(@as(u32, 64), ceilDiv(MAX_PREFILL_CHUNK, kink2.ATTN_PREFILL_TILE_M));
    try std.testing.expectEqual(@as(u32, 128), kprefill.WMMA_TILE_N128);
    try std.testing.expectEqual(@as(u32, 18), ceilDiv(HIDDEN_SIZE, kprefill.WMMA_TILE_N128));

    try std.testing.expect(useMoeDown64x128(64, null, true));
    try std.testing.expect(useMoeDown64x128(64, "0", true));
    try std.testing.expect(useMoeDown64x128(64, "", true));
    try std.testing.expect(useMoeDown64x128(64, "invalid", true));
    try std.testing.expect(!useMoeDown64x128(64, "1", true));
    try std.testing.expect(!useMoeDown64x128(64, " 1\r\n", true));
    try std.testing.expect(!useMoeDown64x128(64, null, false));
    try std.testing.expect(!useMoeDown64x128(128, null, true));
    try std.testing.expect(!useMoeDown64x128(32, null, true));
    try std.testing.expect(!useMoeDown64x128(16, null, true));

    const row_hm_f16_bytes: usize = 2 * @as(usize, HIDDEN_SIZE) * 2;
    try std.testing.expectEqual(@as(usize, 9_216), row_hm_f16_bytes);
    try std.testing.expectEqual(@as(usize, 0), row_hm_f16_bytes % 256);
    const max_hm_f16_stride: usize = @as(usize, MAX_PREFILL_CHUNK) * row_hm_f16_bytes;
    try std.testing.expectEqual(@as(usize, 18_874_368), max_hm_f16_stride);
    try std.testing.expectEqual(align256(max_hm_f16_stride), max_hm_f16_stride);
    const sample_rows = [_]u32{ 16, 17, 64, 512, MAX_PREFILL_CHUNK };
    for (sample_rows) |r| {
        const hm_f16_stride: usize = @as(usize, r) * (2 * @as(usize, HIDDEN_SIZE)) * 2;
        try std.testing.expectEqual(align256(hm_f16_stride), hm_f16_stride);
        try std.testing.expect(3 * hm_f16_stride <= 3 * align256(max_hm_f16_stride));
    }
}

test "inkling2 wave 15b par bucket, fp16 moe down, opt-in atomic/m8, and fused fp16 invariants" {
    try std.testing.expectEqual(@as(u32, 4), kink2.MOE_GU_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 4), kprefill.MOE_GU_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(FFN_INTERMEDIATE, kink2.MOE_GU_GEMV_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(FFN_INTERMEDIATE, kprefill.MOE_GU_GEMV_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 32), kprefill.MOE_BUCKET_PAR_CHUNKS);

    try std.testing.expect(!useAtomicMoeDown(null, true));
    try std.testing.expect(!useAtomicMoeDown("0", true));
    try std.testing.expect(!useAtomicMoeDown("", true));
    try std.testing.expect(!useAtomicMoeDown("invalid", true));
    try std.testing.expect(useAtomicMoeDown("1", true));
    try std.testing.expect(useAtomicMoeDown(" 1\r\n", true));
    try std.testing.expect(!useAtomicMoeDown("1", false));
    try std.testing.expect(!useAtomicMoeDown(null, false));

    try std.testing.expect(!useParBucket(255, null, true, false));
    try std.testing.expect(useParBucket(256, null, true, false));
    try std.testing.expect(useParBucket(2048, null, true, false));
    try std.testing.expect(useParBucket(2048, "1", true, false));
    try std.testing.expect(useParBucket(2048, "", true, false));
    try std.testing.expect(useParBucket(2048, "invalid", true, false));
    try std.testing.expect(!useParBucket(2048, "0", true, false));
    try std.testing.expect(!useParBucket(2048, " 0\r\n", true, false));
    try std.testing.expect(!useParBucket(2048, null, false, false));
    try std.testing.expect(!useParBucket(2048, null, true, true));

    try std.testing.expect(useMoeDownF16(null, true, true));
    try std.testing.expect(useMoeDownF16("0", true, true));
    try std.testing.expect(useMoeDownF16("", true, true));
    try std.testing.expect(useMoeDownF16("invalid", true, true));
    try std.testing.expect(!useMoeDownF16("1", true, true));
    try std.testing.expect(!useMoeDownF16(" 1\r\n", true, true));
    try std.testing.expect(!useMoeDownF16(null, false, true));
    try std.testing.expect(!useMoeDownF16(null, true, false));

    try std.testing.expect(!useM8Burst(1, "1", true));
    try std.testing.expect(!useM8Burst(2, null, true));
    try std.testing.expect(!useM8Burst(5, "0", true));
    try std.testing.expect(!useM8Burst(8, "", true));
    try std.testing.expect(!useM8Burst(4, "invalid", true));
    try std.testing.expect(useM8Burst(2, "1", true));
    try std.testing.expect(useM8Burst(5, " 1\n", true));
    try std.testing.expect(useM8Burst(8, "1", true));
    try std.testing.expect(!useM8Burst(9, "1", true));
    try std.testing.expect(!useM8Burst(16, "1", true));
    try std.testing.expect(!useM8Burst(4, "1", false));

    try std.testing.expectEqual(@as(u32, 0x8000_0000), kink2.ATTN_PREFILL_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 0), SWA_WINDOW & kink2.ATTN_PREFILL_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 2), kink2.ATTN_RES_NORM_F16);
    try std.testing.expectEqual(@as(u32, 2), kops.RMS_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 0), kops.RMS_FLAG_PLUS_ONE & kops.RMS_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), kpack.SPLITK_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 0), @as(u32, 8) & kpack.SPLITK_OUT_F16_BIT);

    const x_f16_stride_bytes: usize = align256(@as(usize, MAX_PREFILL_CHUNK) * (2 * @as(usize, HIDDEN_SIZE)) * 2);
    const x_f16_buf_bytes: usize = 3 * x_f16_stride_bytes;
    const attn_out_f16_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, Q_DIM) * 2;
    const qkv_contig_f16_bytes: usize = 3 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, HIDDEN_SIZE) * 2;
    const par_bucket_bytes: usize = @as(usize, kprefill.MOE_BUCKET_PAR_CHUNKS) * @as(usize, NUM_EXPERTS) * 4;
    const gu_bucket_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * (2 * @as(usize, FFN_INTERMEDIATE)) * 4;
    const down_f16_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * @as(usize, HIDDEN_SIZE) * 2;
    try std.testing.expect(x_f16_buf_bytes >= attn_out_f16_bytes);
    try std.testing.expect(x_f16_buf_bytes >= qkv_contig_f16_bytes);
    try std.testing.expectEqual(@as(usize, 0), (@as(usize, HIDDEN_SIZE) * 2) % 256);
    try std.testing.expectEqual(@as(usize, 65_536), @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * 4);
    try std.testing.expectEqual(@as(usize, 16_384), par_bucket_bytes);
    try std.testing.expect(down_f16_bytes <= gu_bucket_bytes);
}

test "inkling2 wave 16 k64 moe super-kernels and dspark gamma calibration" {
    try std.testing.expectApproxEqAbs(@as(f32, 1.70), DEFAULT_DSPARK_GAMMA, 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma(null), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma(""), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma(" \t\r\n"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("not_a_float"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("nan"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("inf"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("-inf"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("0.0"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_GAMMA, parseDsparkGamma("-1.2"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), parseDsparkGamma("0.1"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), parseDsparkGamma("9.5"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.85), parseDsparkGamma(" 1.85\n"), 1e-6);

    try std.testing.expect(useMoeK64(null, true));
    try std.testing.expect(useMoeK64("1", true));
    try std.testing.expect(useMoeK64("", true));
    try std.testing.expect(useMoeK64("invalid", true));
    try std.testing.expect(!useMoeK64("0", true));
    try std.testing.expect(!useMoeK64(" 0\r\n", true));
    try std.testing.expect(!useMoeK64(null, false));
    try std.testing.expect(!useMoeK64("1", false));

    try std.testing.expectEqual(@as(u32, 64), kprefill.WMMA_K_TILE64);
    try std.testing.expectEqual(@as(u32, 72), kprefill.LDS_STRIDE_K64);
    try std.testing.expectEqual(@as(u32, 320), kdsp.LOGITS_STAGE0_GROUPS);
    try std.testing.expectEqual(@as(u32, 2), kdsp.RESID_NORM_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 2), kdsp.ATTN_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 1), kdsp.SWIGLU_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), kdsp.FUSE_TAPS_OUT_F16_BIT);
}

test "inkling2 wave 17 dense k64, dspark verify overdrive, wave rms, and row2 gemv" {
    try std.testing.expectApproxEqAbs(@as(f32, 1.70), DEFAULT_DSPARK_GAMMA, 1e-6);

    try std.testing.expect(useDenseK64(null, null, true));
    try std.testing.expect(useDenseK64("1", "1", true));
    try std.testing.expect(useDenseK64("", "", true));
    try std.testing.expect(useDenseK64("invalid", "invalid", true));
    try std.testing.expect(!useDenseK64("0", null, true));
    try std.testing.expect(!useDenseK64(" 0\r\n", "1", true));
    try std.testing.expect(!useDenseK64(null, "0", true));
    try std.testing.expect(!useDenseK64("1", " 0\n", true));
    try std.testing.expect(!useDenseK64(null, null, false));
    try std.testing.expect(!useDenseK64("1", "1", false));

    try std.testing.expect(!useKvSplitK(0, null, true));
    try std.testing.expect(!useKvSplitK(1, null, true));
    try std.testing.expect(useKvSplitK(2, null, true));
    try std.testing.expect(useKvSplitK(5, null, true));
    try std.testing.expect(useKvSplitK(8, null, true));
    try std.testing.expect(useKvSplitK(4, "1", true));
    try std.testing.expect(useKvSplitK(4, "", true));
    try std.testing.expect(useKvSplitK(4, "invalid", true));
    try std.testing.expect(!useKvSplitK(4, "0", true));
    try std.testing.expect(!useKvSplitK(8, " 0\r\n", true));
    try std.testing.expect(!useKvSplitK(4, null, false));
    try std.testing.expect(!useKvSplitK(9, null, true));
    try std.testing.expect(!useKvSplitK(16, null, true));

    try std.testing.expect(!useWaveRmsNorm(0, "1", true));
    try std.testing.expect(!useWaveRmsNorm(1, null, true));
    try std.testing.expect(!useWaveRmsNorm(8, null, true));
    try std.testing.expect(!useWaveRmsNorm(16, null, true));
    try std.testing.expect(useWaveRmsNorm(1, "1", true));
    try std.testing.expect(useWaveRmsNorm(8, " 1\r\n", true));
    try std.testing.expect(useWaveRmsNorm(16, "1", true));
    try std.testing.expect(!useWaveRmsNorm(1, "", true));
    try std.testing.expect(!useWaveRmsNorm(1, "invalid", true));
    try std.testing.expect(!useWaveRmsNorm(1, "0", true));
    try std.testing.expect(!useWaveRmsNorm(1, "1", false));
    try std.testing.expect(!useWaveRmsNorm(17, "1", true));
    try std.testing.expect(!useWaveRmsNorm(64, "1", true));

    try std.testing.expect(!useGemvRow2(null, true));
    try std.testing.expect(useGemvRow2("1", true));
    try std.testing.expect(useGemvRow2(" 1\n", true));
    try std.testing.expect(!useGemvRow2("", true));
    try std.testing.expect(!useGemvRow2("invalid", true));
    try std.testing.expect(!useGemvRow2("0", true));
    try std.testing.expect(!useGemvRow2(null, false));
    try std.testing.expect(!useGemvRow2("1", false));

    try std.testing.expectEqual(@as(u32, 0x8000_0000), kink2.ATTN_DECODE_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 0), ATTN_MAX_SPLITS & kink2.ATTN_DECODE_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 8), kpack.QK4_ROW2_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 819), ceilDiv(QGRS_STRIDE, kpack.QK4_ROW2_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 128), ceilDiv(KV_DIM, kpack.QK4_ROW2_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(HIDDEN_SIZE, kpack.QK4_ROW2_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 25008), ceilDiv(DEFAULT_UNPADDED_VOCAB, kpack.QK4_ROW2_ROWS_PER_WG));

    const kv_sk_stride: usize = align256(2 * @as(usize, ATTN_SPLIT_MAX_ROWS) * @as(usize, KV_DIM) * 4);
    try std.testing.expectEqual(@as(usize, 65_536), kv_sk_stride);
    try std.testing.expect(2 * kv_sk_stride <= SPLITK_BUF_BYTES);
    try std.testing.expectEqual(@as(u32, 1024), dspark.MIN_DRAFT_VOCAB);
}

test "inkling2 wave 18 v4 lds, m4 bucket gemv, and dspark hot vocab invariants" {
    try std.testing.expect(useLdsV4(null, true));
    try std.testing.expect(useLdsV4("1", true));
    try std.testing.expect(useLdsV4("", true));
    try std.testing.expect(useLdsV4("invalid", true));
    try std.testing.expect(!useLdsV4("0", true));
    try std.testing.expect(!useLdsV4(" 0\r\n", true));
    try std.testing.expect(!useLdsV4(null, false));
    try std.testing.expect(!useLdsV4("1", false));

    try std.testing.expect(useBucketGemvM4(null, true));
    try std.testing.expect(useBucketGemvM4("1", true));
    try std.testing.expect(useBucketGemvM4("", true));
    try std.testing.expect(useBucketGemvM4("invalid", true));
    try std.testing.expect(!useBucketGemvM4("0", true));
    try std.testing.expect(!useBucketGemvM4(" 0\r\n", true));
    try std.testing.expect(!useBucketGemvM4(null, false));
    try std.testing.expect(!useBucketGemvM4("1", false));

    try std.testing.expectEqual(@as(u32, 4), kprefill.MOE_BUCKET_GEMV_TILE_M4);
    try std.testing.expectEqual(@as(u32, 9), kprefill.LDS_STRIDE_K64_V4);
    try std.testing.expectEqual(@as(u32, 65536), dspark.HOT_VOCAB_MAX);
    try std.testing.expectEqual(@as(u32, 32768), dspark.DEFAULT_HOT_VOCAB);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), dspark.HOT_RANK_NONE);

    const m4_tiles_8 = kprefill.maxBucketTilesTiled(8, 8, 4);
    try std.testing.expectEqual(@as(u32, 64), m4_tiles_8);
    const cap_tiles = kink2.maxBucketTiles(MAX_PREFILL_CHUNK, TOP_K);
    try std.testing.expect(cap_tiles >= m4_tiles_8);
    try std.testing.expectEqual(@as(u32, 16), kprefill.maxBucketTilesTiled(2, TOP_K, kprefill.MOE_BUCKET_GEMV_TILE_M4));
    const m4_down_f16_bytes: usize = 8 * @as(usize, TOP_K) * @as(usize, HIDDEN_SIZE) * 2;
    const gu_bucket_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * (2 * @as(usize, FFN_INTERMEDIATE)) * 4;
    try std.testing.expect(m4_down_f16_bytes <= gu_bucket_bytes);
}

test "inkling2 wave 19 dispatch config, loopctrl k64v4, and indirect moe invariants" {
    try std.testing.expect(useIndirectMoe(null));
    try std.testing.expect(useIndirectMoe("1"));
    try std.testing.expect(useIndirectMoe(""));
    try std.testing.expect(useIndirectMoe("invalid"));
    try std.testing.expect(!useIndirectMoe("0"));
    try std.testing.expect(!useIndirectMoe(" 0\r\n"));

    try std.testing.expectEqual(@as(u32, 16), kprefill.INDIRECT_CMD_GU_BYTE_OFF);
    try std.testing.expectEqual(@as(u32, 32), kprefill.INDIRECT_CMD_DN_BYTE_OFF);
    try std.testing.expect(TOTAL_TILES_BUF_BYTES >= 64);
    try std.testing.expect(TOTAL_TILES_BUF_BYTES >= kprefill.INDIRECT_CMD_DN_BYTE_OFF + 12);

    const bgemv_gu_gx = ceilDiv(FFN_INTERMEDIATE, kprefill.MOE_GU_GEMV_ROWS_PER_WG);
    const bgemv_dn_gx = ceilDiv(HIDDEN_SIZE, kprefill.MOE_DOWN_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 288), bgemv_gu_gx);
    try std.testing.expectEqual(@as(u32, 288), bgemv_dn_gx);
    const packed_288 = packIndirectGridX(bgemv_gu_gx, bgemv_dn_gx);
    try std.testing.expectEqual(@as(u32, (288 << 16) | 288), packed_288);
    try std.testing.expectEqual(@as(u32, 288), packed_288 & 0xFFFF);
    try std.testing.expectEqual(@as(u32, 288), packed_288 >> 16);

    const pref_gu_gx = ceilDiv(FFN_INTERMEDIATE, kprefill.WMMA_TILE_N);
    const pref_dn_gx = ceilDiv(HIDDEN_SIZE, kprefill.WMMA_TILE_N128);
    try std.testing.expectEqual(@as(u32, 18), pref_gu_gx);
    try std.testing.expectEqual(@as(u32, 18), pref_dn_gx);
    const packed_18 = packIndirectGridX(pref_gu_gx, pref_dn_gx);
    try std.testing.expectEqual(@as(u32, (18 << 16) | 18), packed_18);

    try std.testing.expect(@hasField(Pipelines, "loop_ctrl_up_blend_wmma_k64_v4"));
    try std.testing.expect(@hasField(Inkling2Model, "cur_cfg"));

    const all_pipes = PipeFlags{
        .has_rms_norm_wave = true,
        .has_gemv_qk4_row2 = true,
        .has_gemm_qk4_m8_burst = true,
        .has_splitk_reduce = true,
        .has_moe_bucket_build_tiled = true,
        .has_par_bucket = true,
        .has_bgemv_m4 = true,
        .has_bgemv_down_atomic = true,
        .has_wmma_64x64_gu_k64 = true,
        .has_wmma_64x64_gu_k64_v4 = true,
        .has_wmma_64x128_dn_k64 = true,
        .has_wmma_64x128_dn_k64_v4 = true,
        .has_wmma_64x128_dn_f16 = true,
        .has_wmma_64x128_dn = true,
        .has_wmma_64x128_dn_atomic = true,
        .has_unbucket_f16 = true,
        .has_wmma_64x64_dn = true,
        .has_wmma_32x64_gu = true,
        .has_wmma_32x64_dn = true,
        .has_wmma_64x64_gu = true,
        .has_wmma_64x64_gu_situ_f16 = true,
        .has_wmma_128x64_gu = true,
        .has_wmma_128x64_gu_situ_f16 = true,
        .has_wmma_128x64_dn = true,
    };

    const pref_cfg = DispatchConfig.resolve(.{}, all_pipes, 512, 0);
    try std.testing.expect(!pref_cfg.use_wave_rms);
    try std.testing.expect(!pref_cfg.use_gemv_row2);
    try std.testing.expect(!pref_cfg.use_m8_burst);
    try std.testing.expect(pref_cfg.use_dense_k64);
    try std.testing.expect(pref_cfg.use_moe_k64);
    try std.testing.expect(pref_cfg.use_lds_v4);
    try std.testing.expect(!pref_cfg.use_kv_sk);
    try std.testing.expect(!pref_cfg.use_atomic_bgemv);
    try std.testing.expect(pref_cfg.use_bgemv_m4);
    try std.testing.expect(pref_cfg.use_par_bucket);
    try std.testing.expect(pref_cfg.use_down_f16);
    try std.testing.expect(pref_cfg.use_indirect_moe);
    try std.testing.expectEqual(@as(?u32, 64), pref_cfg.fused_tile_m);
    try std.testing.expectEqual(@as(u32, 64), pref_cfg.moe_tile_m);
    try std.testing.expect(pref_cfg.use_dn_64x128);
    try std.testing.expect(!pref_cfg.use_atomic_dn_64x128);
    try std.testing.expect(pref_cfg.use_dn_64x128_f16);
    try std.testing.expect(!pref_cfg.prof_on);

    const ver_cfg = DispatchConfig.resolve(.{ .wave_rms = "1", .m8_burst = "1", .profile = "1" }, all_pipes, 4, 30);
    try std.testing.expect(ver_cfg.use_wave_rms);
    try std.testing.expect(ver_cfg.use_m8_burst);
    try std.testing.expect(ver_cfg.use_kv_sk);
    try std.testing.expect(ver_cfg.use_bgemv_m4);
    try std.testing.expect(!ver_cfg.use_par_bucket);
    try std.testing.expect(ver_cfg.use_indirect_moe);
    try std.testing.expect(ver_cfg.prof_on);

    const ovr_cfg = DispatchConfig.resolve(.{
        .gemv_row2 = "1",
        .k64 = "0",
        .lds_v4 = "0",
        .kv_sk = "0",
        .bgemv_m4 = "0",
        .atomic_down = "1",
        .par_bucket = "0",
        .down_f32 = "1",
        .indirect_moe = "0",
        .moe_tile_m = "32",
        .down_n64 = "1",
        .fused_gu = "0",
        .profile = "1",
    }, all_pipes, 512, 0);
    try std.testing.expect(ovr_cfg.use_gemv_row2);
    try std.testing.expect(!ovr_cfg.use_dense_k64);
    try std.testing.expect(!ovr_cfg.use_moe_k64);
    try std.testing.expect(!ovr_cfg.use_lds_v4);
    try std.testing.expect(!ovr_cfg.use_bgemv_m4);
    try std.testing.expect(ovr_cfg.use_atomic_bgemv);
    try std.testing.expect(!ovr_cfg.use_par_bucket);
    try std.testing.expect(!ovr_cfg.use_down_f16);
    try std.testing.expect(!ovr_cfg.use_indirect_moe);
    try std.testing.expectEqual(@as(?u32, null), ovr_cfg.fused_tile_m);
    try std.testing.expectEqual(@as(u32, 32), ovr_cfg.moe_tile_m);
    try std.testing.expect(!ovr_cfg.use_dn_64x128);
    try std.testing.expect(ovr_cfg.prof_on);
}

test "inkling2 wave 20 m16_v4, attn_bn64, dispatch config, and dspark targetRefs invariants" {
    try std.testing.expect(useAttnBn64(null, true));
    try std.testing.expect(useAttnBn64("1", true));
    try std.testing.expect(useAttnBn64("", true));
    try std.testing.expect(useAttnBn64("invalid", true));
    try std.testing.expect(!useAttnBn64("0", true));
    try std.testing.expect(!useAttnBn64(" 0\r\n", true));
    try std.testing.expect(!useAttnBn64(null, false));
    try std.testing.expect(!useAttnBn64("1", false));

    try std.testing.expect(@hasField(Pipelines, "gemm_wmma_qk4_m16_v4"));
    try std.testing.expect(@hasField(Pipelines, "attn_prefill_wmma_bn64"));
    try std.testing.expect(@hasField(PipeFlags, "has_m16_v4"));
    try std.testing.expect(@hasField(PipeFlags, "has_attn_bn64"));
    try std.testing.expect(@hasField(DispatchEnv, "attn_bn64_env"));
    try std.testing.expect(@hasField(DispatchConfig, "use_attn_bn64"));
    try std.testing.expect(@hasField(DispatchConfig, "use_m16_v4"));

    const pf_all = PipeFlags{
        .has_m16_v4 = true,
        .has_attn_bn64 = true,
    };
    const cfg_def = DispatchConfig.resolve(.{}, pf_all, 512, 0);
    try std.testing.expect(cfg_def.use_lds_v4);
    try std.testing.expect(cfg_def.use_m16_v4);
    try std.testing.expect(cfg_def.use_attn_bn64);

    const cfg_no_bn64 = DispatchConfig.resolve(.{ .attn_bn64_env = "0" }, pf_all, 512, 0);
    try std.testing.expect(cfg_no_bn64.use_lds_v4);
    try std.testing.expect(cfg_no_bn64.use_m16_v4);
    try std.testing.expect(!cfg_no_bn64.use_attn_bn64);

    const cfg_no_v4 = DispatchConfig.resolve(.{ .lds_v4 = "0" }, pf_all, 8, 28);
    try std.testing.expect(!cfg_no_v4.use_lds_v4);
    try std.testing.expect(!cfg_no_v4.use_m16_v4);
    try std.testing.expect(cfg_no_v4.use_attn_bn64);

    const cfg_missing = DispatchConfig.resolve(.{}, .{}, 512, 0);
    try std.testing.expect(cfg_missing.use_lds_v4);
    try std.testing.expect(!cfg_missing.use_m16_v4);
    try std.testing.expect(!cfg_missing.use_attn_bn64);

    var dummy_ctx: gpu.Context = undefined;
    const p_m16 = Pipeline{ .handle = 101 };
    const p_m16_v4 = Pipeline{ .handle = 102 };
    const p_attn = Pipeline{ .handle = 201 };
    const p_attn_v4 = Pipeline{ .handle = 202 };
    const p_attn_bn64 = Pipeline{ .handle = 203 };
    const p_gemv = Pipeline{ .handle = 301 };

    var pipes = Pipelines{
        .ctx = &dummy_ctx,
        .gemv_qk4 = p_gemv,
        .gemm_wmma_qk4_m16 = p_m16,
        .gemm_wmma_qk4_m16_v4 = p_m16_v4,
        .attn_prefill_wmma = p_attn,
        .attn_prefill_wmma_v4 = p_attn_v4,
        .attn_prefill_wmma_bn64 = p_attn_bn64,
    };
    const flags = pipes.flags();
    try std.testing.expect(flags.has_m16_v4);
    try std.testing.expect(flags.has_attn_bn64);

    var model = Inkling2Model{
        .a = std.testing.allocator,
        .ctx = &dummy_ctx,
        .w = .{ .a = std.testing.allocator, .ctx = &dummy_ctx },
        .p = pipes,
        .max_context = 4096,
        .local_ring = 512,
        .global_ring = 4096,
        .use_wmma = true,
        .use_tfq3 = false,
        .cur_cfg = DispatchConfig.resolve(.{}, flags, 8, 0),
    };

    try std.testing.expectEqual(@as(?u64, 102), if (model.selectM16Pipe()) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 102), if (model.targetRefs().gemm_wmma_qk4_m16) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 203), if (model.selectAttnPrefillPipe()) |x| x.handle else null);

    model.cur_cfg = DispatchConfig.resolve(.{ .lds_v4 = "0" }, flags, 8, 0);
    try std.testing.expectEqual(@as(?u64, 101), if (model.selectM16Pipe()) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 101), if (model.targetRefs().gemm_wmma_qk4_m16) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 203), if (model.selectAttnPrefillPipe()) |x| x.handle else null);

    model.cur_cfg = DispatchConfig.resolve(.{ .attn_bn64_env = "0" }, flags, 512, 0);
    try std.testing.expectEqual(@as(?u64, 202), if (model.selectAttnPrefillPipe()) |x| x.handle else null);

    model.cur_cfg = DispatchConfig.resolve(.{ .attn_bn64_env = "0", .lds_v4 = "0" }, flags, 512, 0);
    try std.testing.expectEqual(@as(?u64, 201), if (model.selectAttnPrefillPipe()) |x| x.handle else null);

    model.p.gemm_wmma_qk4_m16_v4 = null;
    model.cur_cfg = DispatchConfig.resolve(.{}, model.p.flags(), 8, 0);
    try std.testing.expect(!model.cur_cfg.use_m16_v4);
    try std.testing.expectEqual(@as(?u64, 101), if (model.selectM16Pipe()) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 101), if (model.targetRefs().gemm_wmma_qk4_m16) |x| x.handle else null);

    model.p.attn_prefill_wmma = null;
    model.p.attn_prefill_wmma_v4 = null;
    model.p.attn_prefill_wmma_bn64 = p_attn_bn64;
    model.cur_cfg = DispatchConfig.resolve(.{}, model.p.flags(), 512, 0);
    try std.testing.expect(model.cur_cfg.use_attn_bn64);
    try std.testing.expectEqual(@as(?u64, 203), if (model.selectAttnPrefillPipe()) |x| x.handle else null);
    model.cur_cfg = DispatchConfig.resolve(.{ .attn_bn64_env = "0" }, model.p.flags(), 512, 0);
    try std.testing.expectEqual(@as(?Pipeline, null), model.selectAttnPrefillPipe());

    pipes.gemm_wmma_qk4_m16_v4 = null;
    pipes.attn_prefill_wmma_bn64 = null;
    try std.testing.expect(!pipes.flags().has_m16_v4);
    try std.testing.expect(!pipes.flags().has_attn_bn64);
}

test "wave20b computeSafeReachEarlyExitThresh and lossless optimal draft count proof" {
    // 1. Custom threshold env always preserves 0.05 GPU floor; blank/whitespace falls through to gamma mode.
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh("0.55", null));
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh("0.0", "1.7"));
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh(" 0.10\n", "2.0"));

    // 2. Gamma < 1.0 preserves 0.05 floor; gamma >= 1.0 computes safe clamped threshold in [0.05, 0.38].
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh(null, "0.5"));
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh(null, "0.99"));
    const t_def = computeSafeReachEarlyExitThresh(null, null);
    try std.testing.expectEqual(t_def, computeSafeReachEarlyExitThresh("", ""));
    try std.testing.expectEqual(t_def, computeSafeReachEarlyExitThresh(" \t\r\n", "nan"));
    try std.testing.expect(t_def >= 0.37 and t_def <= 0.38);
    try std.testing.expect(std.math.pow(f32, t_def, DEFAULT_DSPARK_GAMMA) < @as(f32, 4.1 / 19.5));

    const t_g1 = computeSafeReachEarlyExitThresh(null, "1.0");
    try std.testing.expectApproxEqAbs(@as(f32, 4.1 / 19.5 - 0.02), t_g1, 1e-6);
    try std.testing.expectEqual(@as(f32, 0.38), computeSafeReachEarlyExitThresh(null, "2.0"));
    try std.testing.expectEqual(@as(f32, 0.38), computeSafeReachEarlyExitThresh(null, "2.5"));
    try std.testing.expectEqual(@as(f32, 0.38), computeSafeReachEarlyExitThresh(null, "4.0"));

    // 3. Exhaustive lossless proof across 2,000+ random and adversarial edge sequences for gamma = 1.0, 1.4, 1.7, 2.0, 2.5.
    const GammaCase = struct { g: f32, env: []const u8 };
    const gamma_cases = [_]GammaCase{
        .{ .g = 1.0, .env = "1.0" },
        .{ .g = 1.4, .env = "1.4" },
        .{ .g = 1.7, .env = "1.7" },
        .{ .g = 2.0, .env = "2.0" },
        .{ .g = 2.5, .env = "2.5" },
    };

    var rng: u32 = 0x20B7_4D91;
    const nextU32 = struct {
        fn f(s: *u32) u32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return s.*;
        }
    }.f;
    const nextUnit = struct {
        fn f(s: *u32) f32 {
            return @as(f32, @floatFromInt(nextU32(s) >> 8)) / 16777216.0;
        }
    }.f;
    const applyGpuEarlyExit = struct {
        fn f(probs: [kdsp.MAX_DRAFT_DEPTH]f32, thresh: f32) [kdsp.MAX_DRAFT_DEPTH]f32 {
            var out: [kdsp.MAX_DRAFT_DEPTH]f32 = probs;
            var reach: f32 = 1.0;
            for (0..kdsp.MAX_DRAFT_DEPTH) |s| {
                if (s > 0 and reach < thresh) {
                    out[s] = 0.0;
                    continue;
                }
                const prev_reach: f32 = if (s == 0) 1.0 else reach;
                reach = prev_reach * probs[s];
            }
            return out;
        }
    }.f;

    var total_checked: usize = 0;
    var total_early_exited: usize = 0;
    for (gamma_cases) |gc| {
        const thresh = computeSafeReachEarlyExitThresh(null, gc.env);
        try std.testing.expect(thresh >= kdsp.REACH_EARLY_EXIT_THRESH_F32 and thresh <= 0.38);
        try std.testing.expect(std.math.pow(f32, thresh, gc.g) < @as(f32, 4.1 / 19.5));

        const edge_seqs = [_][kdsp.MAX_DRAFT_DEPTH]f32{
            .{ 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ thresh - 1e-6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ thresh, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ thresh + 1e-6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ 0.99, thresh - 1e-5, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ 0.99, 0.99, 0.99, thresh - 1e-5, 1.0, 1.0, 1.0 },
            .{ 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ 0.95, 0.95, 0.25, 1.0, 1.0, 1.0, 1.0 },
            .{ 0.20, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 },
        };
        for (edge_seqs) |seq| {
            const trunc = applyGpuEarlyExit(seq, thresh);
            const k_full = computeOptimalDraftCountGamma(&seq, gc.g);
            const k_trunc = computeOptimalDraftCountGamma(&trunc, gc.g);
            try std.testing.expectEqual(k_full, k_trunc);
            total_checked += 1;
        }

        for (0..400) |iter| {
            var seq: [kdsp.MAX_DRAFT_DEPTH]f32 = undefined;
            const mode = iter % 4;
            for (0..kdsp.MAX_DRAFT_DEPTH) |s| {
                seq[s] = switch (mode) {
                    0 => nextUnit(&rng),
                    1 => if (s < 3) 0.5 + 0.5 * nextUnit(&rng) else if (s == 3) nextUnit(&rng) * thresh else 1.0,
                    2 => std.math.clamp(thresh + (nextUnit(&rng) - 0.5) * 0.2, 0.0, 1.0),
                    else => if (s == 0) nextUnit(&rng) * 0.6 else 0.95 + 0.05 * nextUnit(&rng),
                };
            }
            const trunc = applyGpuEarlyExit(seq, thresh);
            if (!std.mem.eql(f32, &seq, &trunc)) total_early_exited += 1;
            const k_full = computeOptimalDraftCountGamma(&seq, gc.g);
            const k_trunc = computeOptimalDraftCountGamma(&trunc, gc.g);
            try std.testing.expectEqual(k_full, k_trunc);
            total_checked += 1;
        }
    }
    try std.testing.expect(total_checked >= 2050);
    try std.testing.expect(total_early_exited > 500);
}

test "inkling2 wave 21 toggles, dispatch config, pipelines, and scratch invariants" {
    try std.testing.expect(useLoopCtrlQkvBlend(null, true, true));
    try std.testing.expect(useLoopCtrlQkvBlend("1", true, true));
    try std.testing.expect(useLoopCtrlQkvBlend("", true, true));
    try std.testing.expect(useLoopCtrlQkvBlend("invalid", true, true));
    try std.testing.expect(!useLoopCtrlQkvBlend("0", true, true));
    try std.testing.expect(!useLoopCtrlQkvBlend(" 0\r\n", true, true));
    try std.testing.expect(!useLoopCtrlQkvBlend(null, false, true));
    try std.testing.expect(!useLoopCtrlQkvBlend("1", false, true));
    try std.testing.expect(!useLoopCtrlQkvBlend(null, true, false));
    try std.testing.expect(!useLoopCtrlQkvBlend("1", true, false));

    try std.testing.expect(!useAttnPrepPrefill(null, 0, true));
    try std.testing.expect(!useAttnPrepPrefill(null, 1, true));
    try std.testing.expect(!useAttnPrepPrefill(null, 16, true));
    try std.testing.expect(!useAttnPrepPrefill("1", 31, true));
    try std.testing.expect(useAttnPrepPrefill(null, 32, true));
    try std.testing.expect(useAttnPrepPrefill(null, 512, true));
    try std.testing.expect(useAttnPrepPrefill("1", 2048, true));
    try std.testing.expect(useAttnPrepPrefill("", 32, true));
    try std.testing.expect(useAttnPrepPrefill("invalid", 64, true));
    try std.testing.expect(!useAttnPrepPrefill("0", 32, true));
    try std.testing.expect(!useAttnPrepPrefill(" 0\r\n", 512, true));
    try std.testing.expect(!useAttnPrepPrefill(null, 512, false));
    try std.testing.expect(!useAttnPrepPrefill("1", 512, false));

    try std.testing.expect(useBgemvF16Act(null, true, true, true));
    try std.testing.expect(useBgemvF16Act("1", true, true, true));
    try std.testing.expect(useBgemvF16Act("", true, true, true));
    try std.testing.expect(useBgemvF16Act("invalid", true, true, true));
    try std.testing.expect(!useBgemvF16Act("0", true, true, true));
    try std.testing.expect(!useBgemvF16Act(" 0\r\n", true, true, true));
    try std.testing.expect(!useBgemvF16Act("1", false, true, true));
    try std.testing.expect(!useBgemvF16Act("1", true, false, true));
    try std.testing.expect(!useBgemvF16Act("1", true, true, false));

    try std.testing.expect(useDsparkOverlap(null));
    try std.testing.expect(useDsparkOverlap("1"));
    try std.testing.expect(useDsparkOverlap(""));
    try std.testing.expect(useDsparkOverlap("invalid"));
    try std.testing.expect(!useDsparkOverlap("0"));
    try std.testing.expect(!useDsparkOverlap(" 0\r\n"));

    try std.testing.expect(@hasField(Pipelines, "loop_ctrl_up_blend_qkv_k64_v4"));
    try std.testing.expect(@hasField(Pipelines, "attn_prep_prefill"));
    try std.testing.expect(@hasField(Pipelines, "moe_bucket_gemv_gu_situ_f16_m4"));
    try std.testing.expect(@hasField(Pipelines, "moe_bucket_gemv_down_f16_in_m4"));
    try std.testing.expect(@hasField(PipeFlags, "has_loop_ctrl_qkv_k64_v4"));
    try std.testing.expect(@hasField(PipeFlags, "has_attn_prep_prefill"));
    try std.testing.expect(@hasField(PipeFlags, "has_bgemv_gu_f16_m4"));
    try std.testing.expect(@hasField(PipeFlags, "has_bgemv_dn_f16_in_m4"));
    try std.testing.expect(@hasField(DispatchEnv, "qkv_blend"));
    try std.testing.expect(@hasField(DispatchEnv, "attn_prep_prefill"));
    try std.testing.expect(@hasField(DispatchEnv, "bgemv_f16_act"));
    try std.testing.expect(@hasField(DispatchConfig, "use_qkv_blend"));
    try std.testing.expect(@hasField(DispatchConfig, "use_attn_prep_prefill"));
    try std.testing.expect(@hasField(DispatchConfig, "use_bgemv_f16_act"));

    var dummy_ctx: gpu.Context = undefined;
    var pipes = Pipelines{
        .ctx = &dummy_ctx,
        .loop_ctrl_up_blend_qkv_k64_v4 = .{ .handle = 401 },
        .attn_prep_prefill = .{ .handle = 402 },
        .moe_bucket_gemv_gu_situ_m4 = .{ .handle = 403 },
        .moe_bucket_gemv_down_f16_m4 = .{ .handle = 404 },
        .moe_bucket_gemv_gu_situ_f16_m4 = .{ .handle = 405 },
        .moe_bucket_gemv_down_f16_in_m4 = .{ .handle = 406 },
        .moe_bucket_gemv_down_atomic = .{ .handle = 407 },
        .moe_unbucket_combine_f16 = .{ .handle = 408 },
    };
    const pf = pipes.flags();
    try std.testing.expect(pf.has_loop_ctrl_qkv_k64_v4);
    try std.testing.expect(pf.has_attn_prep_prefill);
    try std.testing.expect(pf.has_bgemv_m4);
    try std.testing.expect(pf.has_bgemv_gu_f16_m4);
    try std.testing.expect(pf.has_bgemv_dn_f16_in_m4);
    try std.testing.expect(pf.has_unbucket_f16);

    const cfg_pref = DispatchConfig.resolve(.{}, pf, 512, 0);
    try std.testing.expect(cfg_pref.use_qkv_blend);
    try std.testing.expect(cfg_pref.use_attn_prep_prefill);
    try std.testing.expect(cfg_pref.use_bgemv_m4);
    try std.testing.expect(cfg_pref.use_bgemv_f16_act);

    const cfg_r31 = DispatchConfig.resolve(.{}, pf, 31, 0);
    try std.testing.expect(cfg_r31.use_qkv_blend);
    try std.testing.expect(!cfg_r31.use_attn_prep_prefill);
    try std.testing.expect(cfg_r31.use_bgemv_f16_act);

    const cfg_r32 = DispatchConfig.resolve(.{}, pf, 32, 0);
    try std.testing.expect(cfg_r32.use_attn_prep_prefill);

    const cfg_no_v4 = DispatchConfig.resolve(.{ .lds_v4 = "0" }, pf, 512, 0);
    try std.testing.expect(!cfg_no_v4.use_qkv_blend);
    try std.testing.expect(cfg_no_v4.use_attn_prep_prefill);
    try std.testing.expect(cfg_no_v4.use_bgemv_f16_act);

    const cfg_no_qkv = DispatchConfig.resolve(.{ .qkv_blend = "0" }, pf, 512, 0);
    try std.testing.expect(!cfg_no_qkv.use_qkv_blend);
    try std.testing.expect(cfg_no_qkv.use_lds_v4);

    const cfg_no_prep = DispatchConfig.resolve(.{ .attn_prep_prefill = "0" }, pf, 512, 0);
    try std.testing.expect(!cfg_no_prep.use_attn_prep_prefill);

    const cfg_no_f16_act = DispatchConfig.resolve(.{ .bgemv_f16_act = "0" }, pf, 8, 28);
    try std.testing.expect(cfg_no_f16_act.use_bgemv_m4);
    try std.testing.expect(!cfg_no_f16_act.use_bgemv_f16_act);

    const cfg_no_m4 = DispatchConfig.resolve(.{ .bgemv_m4 = "0" }, pf, 8, 28);
    try std.testing.expect(!cfg_no_m4.use_bgemv_m4);
    try std.testing.expect(!cfg_no_m4.use_bgemv_f16_act);

    const cfg_atomic = DispatchConfig.resolve(.{ .atomic_down = "1" }, pf, 8, 28);
    try std.testing.expect(cfg_atomic.use_atomic_bgemv);
    try std.testing.expect(!cfg_atomic.use_bgemv_m4);
    try std.testing.expect(!cfg_atomic.use_bgemv_f16_act);

    pipes.moe_bucket_gemv_down_f16_in_m4 = null;
    const pf_no_dn = pipes.flags();
    try std.testing.expect(!pf_no_dn.has_bgemv_dn_f16_in_m4);
    try std.testing.expect(!DispatchConfig.resolve(.{}, pf_no_dn, 8, 28).use_bgemv_f16_act);

    pipes.loop_ctrl_up_blend_qkv_k64_v4 = null;
    pipes.attn_prep_prefill = null;
    pipes.moe_bucket_gemv_gu_situ_f16_m4 = null;
    const pf_none = pipes.flags();
    try std.testing.expect(!pf_none.has_loop_ctrl_qkv_k64_v4);
    try std.testing.expect(!pf_none.has_attn_prep_prefill);
    try std.testing.expect(!pf_none.has_bgemv_gu_f16_m4);
    const cfg_none = DispatchConfig.resolve(.{}, pf_none, 512, 0);
    try std.testing.expect(!cfg_none.use_qkv_blend);
    try std.testing.expect(!cfg_none.use_attn_prep_prefill);
    try std.testing.expect(!cfg_none.use_bgemv_f16_act);

    try std.testing.expectEqual(@as(u32, 8), kink2.ATTN_PREP_PREFILL_UNITS_PER_WG);
    try std.testing.expectEqual(@as(u32, 5), ceilDiv(40, kink2.ATTN_PREP_PREFILL_UNITS_PER_WG));
    try std.testing.expectEqual(@as(u32, 0), 40 % kink2.ATTN_PREP_PREFILL_UNITS_PER_WG);
    try std.testing.expectEqual(@as(usize, 128), @as(usize, GATE_RANK) * 2);
    try std.testing.expectEqual(kprefill.MOE_BUCKET_GEMV_TILE_M4, km4.TILE_M4);
    try std.testing.expectEqual(kprefill.MOE_GU_GEMV_ROWS_PER_WG, km4.GU_ROWS_PER_WG);
    try std.testing.expectEqual(kprefill.MOE_DOWN_GEMV_ROWS_PER_WG, km4.DOWN_ROWS_PER_WG);

    const x_f16_buf_bytes: usize = 3 * align256(@as(usize, MAX_PREFILL_CHUNK) * (2 * @as(usize, HIDDEN_SIZE)) * 2);
    const act_bucket_f16_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * @as(usize, FFN_INTERMEDIATE) * 2;
    const gu_bucket_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * (2 * @as(usize, FFN_INTERMEDIATE)) * 4;
    try std.testing.expect(x_f16_buf_bytes >= 8 * @as(usize, HIDDEN_SIZE) * 2);
    try std.testing.expect(act_bucket_f16_bytes >= 8 * @as(usize, TOP_K) * @as(usize, FFN_INTERMEDIATE) * 2);
    try std.testing.expect(gu_bucket_bytes >= 8 * @as(usize, TOP_K) * @as(usize, HIDDEN_SIZE) * 2);

    const ovl_sig: *const fn (*dspark.DSparkDrafter, *gpu.Encoder, BufferRef, u32, u32, u32, u32, u32, dspark.TargetRefs, f32) void = &dspark.DSparkDrafter.encodeAbsorbAndDraftWithThresh;
    try std.testing.expect(@intFromPtr(ovl_sig) != 0);
}

test "inkling2 wave 21 fused qkv loop ctrl dispatch abi and conv rollback overlap" {
    const vk = @import("vk.zig");
    const Rec = struct {
        pipe: vk.VkPipeline,
        epoch: usize,
        gx: u32,
        gy: u32,
        gz: u32,
        slots: gpu.PushSlots,
    };
    const Recorder = struct {
        cur_pipe: vk.VkPipeline = 0,
        cur_slots: gpu.PushSlots = .{},
        epoch: usize = 0,
        count: usize = 0,
        recs: [64]Rec = undefined,

        fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
            return @ptrCast(@alignCast(cmd));
        }
        fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).cur_pipe = pipe;
        }
        fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
            fromCmd(cmd).cur_slots = src.*;
        }
        fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
            const self = fromCmd(cmd);
            if (self.count < self.recs.len) {
                self.recs[self.count] = .{
                    .pipe = self.cur_pipe,
                    .epoch = self.epoch,
                    .gx = gx,
                    .gy = gy,
                    .gz = gz,
                    .slots = self.cur_slots,
                };
            }
            self.count += 1;
        }
        fn pipelineBarrier(cmd: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).epoch += 1;
        }
    };

    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.pipelineBarrier;

    const P_NORM_QKV_F16: vk.VkPipeline = 501;
    const P_GEMM_F16: vk.VkPipeline = 502;
    const P_F32_F16: vk.VkPipeline = 503;
    const P_UP_WMMA: vk.VkPipeline = 504;
    const P_UP_K64_V4: vk.VkPipeline = 505;
    const P_UP_QKV_V4: vk.VkPipeline = 506;
    const P_RMS: vk.VkPipeline = 507;
    const P_BLEND_RMS: vk.VkPipeline = 508;
    const P_CONV_RB: vk.VkPipeline = 509;

    const pipes = Pipelines{
        .ctx = &ctx,
        .loop_norm_pair_f16 = .{ .handle = 500 },
        .loop_norm_pair_qkv_f16 = .{ .handle = P_NORM_QKV_F16 },
        .loop_blend_rms_norm = .{ .handle = P_BLEND_RMS },
        .loop_ctrl_up_blend_wmma = .{ .handle = P_UP_WMMA },
        .loop_ctrl_up_blend_wmma_k64_v4 = .{ .handle = P_UP_K64_V4 },
        .loop_ctrl_up_blend_qkv_k64_v4 = .{ .handle = P_UP_QKV_V4 },
        .gemm_wmma_f16_nt = .{ .handle = P_GEMM_F16 },
        .f32_to_f16 = .{ .handle = P_F32_F16 },
        .rms_norm_f32 = .{ .handle = P_RMS },
    };

    var model = Inkling2Model{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .w = .{ .a = std.testing.allocator, .ctx = &ctx },
        .p = pipes,
        .max_context = 4096,
        .local_ring = 512,
        .global_ring = 4096,
        .use_wmma = true,
        .use_tfq3 = false,
        .cur_cfg = DispatchConfig.resolve(.{}, pipes.flags(), 128, 0),
        .bank0_buf = .{ .gpu_addr = 0x1000_0000, .len = 64 * 1024 * 1024 },
        .bank1_buf = .{ .gpu_addr = 0x2000_0000, .len = 64 * 1024 * 1024 },
        .hm_norm_buf = .{ .gpu_addr = 0x3000_0000, .len = 64 * 1024 * 1024 },
        .zeta_buf = .{ .gpu_addr = 0x4000_0000, .len = 16 * 1024 * 1024 },
        .x_f16_buf = .{ .gpu_addr = 0x5000_0000, .len = 64 * 1024 * 1024 },
        .x_f16_stride = 16 * 1024 * 1024,
        .conv_hist_buf = .{ .gpu_addr = 0x6000_0000, .len = NUM_VISITS * CONV_VISIT_STRIDE },
        .conv_hist_backup = .{ .gpu_addr = 0x6100_0000, .len = NUM_VISITS * CONV_VISIT_STRIDE },
        .conv_trace_buf = .{ .gpu_addr = 0x6200_0000, .len = 16 * 1024 * 1024 },
        .conv_rollback_pipe = .{ .handle = P_CONV_RB },
    };

    const rows: u32 = 128;
    const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
    const ar_q = BufferRef{ .gpu_addr = 0x7000_0000 };
    const ar_k_glob = BufferRef{ .gpu_addr = ar_q.gpu_addr + row_h_bytes };
    const ar_v_glob = BufferRef{ .gpu_addr = ar_q.gpu_addr + 2 * row_h_bytes };
    const msg_w_q = BufferRef{ .gpu_addr = 0x7100_0000 };
    const msg_w_k = BufferRef{ .gpu_addr = msg_w_q.gpu_addr + @as(usize, rows) * 8 };
    const msg_w_v = BufferRef{ .gpu_addr = msg_w_q.gpu_addr + 2 * @as(usize, rows) * 8 };
    const ctrls = [4]ControllerWeights{
        .{ .down = .{ .gpu_addr = 0x8000_0000 }, .forget = .{ .gpu_addr = 0x8100_0000 }, .gain = .{ .gpu_addr = 0x8200_0000 } },
        .{ .down = .{ .gpu_addr = 0x8001_0000 }, .forget = .{ .gpu_addr = 0x8101_0000 }, .gain = .{ .gpu_addr = 0x8201_0000 } },
        .{ .down = .{ .gpu_addr = 0x8002_0000 }, .forget = .{ .gpu_addr = 0x8102_0000 }, .gain = .{ .gpu_addr = 0x8202_0000 } },
        .{ .down = .{ .gpu_addr = 0x8003_0000 }, .forget = .{ .gpu_addr = 0x8103_0000 }, .gain = .{ .gpu_addr = 0x8203_0000 } },
    };
    const lw = LayerWeights{
        .q_inp_norm = .{ .gpu_addr = 0x9000_0000 },
        .k_inp_norm = .{ .gpu_addr = 0x9001_0000 },
        .v_inp_norm = .{ .gpu_addr = 0x9002_0000 },
    };
    const q_norm = BufferRef{ .gpu_addr = 0x9100_0000 };
    const k_norm = BufferRef{ .gpu_addr = 0x9100_0000 + row_h_bytes };
    const v_norm = BufferRef{ .gpu_addr = 0x9100_0000 + 2 * row_h_bytes };

    for ([_]bool{ false, true }) |is_glob| {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ak = if (is_glob) ar_k_glob else ar_q;
        const av = if (is_glob) ar_v_glob else ar_q;
        const ret_f16 = model.dispatchLoopControlQkv(&enc, ar_q, ak, av, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret_f16);

        var qkv_count: usize = 0;
        var single_count: usize = 0;
        var qkv_rec: Rec = undefined;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) {
                qkv_count += 1;
                qkv_rec = r;
            } else if (r.pipe == P_UP_K64_V4 or r.pipe == P_UP_WMMA) {
                single_count += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), qkv_count);
        try std.testing.expectEqual(@as(usize, 0), single_count);
        try std.testing.expectEqual(@as(u32, 36), qkv_rec.gx);
        try std.testing.expectEqual(@as(u32, 2), qkv_rec.gy);
        try std.testing.expectEqual(@as(u32, 1), qkv_rec.gz);
        try std.testing.expectEqual(ar_q.gpu_addr, qkv_rec.slots.addrs[0]);
        try std.testing.expectEqual(model.bank0_buf.gpu_addr, qkv_rec.slots.addrs[1]);
        try std.testing.expectEqual(model.bank1_buf.gpu_addr, qkv_rec.slots.addrs[2]);
        try std.testing.expectEqual(msg_w_q.gpu_addr, qkv_rec.slots.addrs[3]);
        try std.testing.expectEqual(model.x_f16_buf.gpu_addr, qkv_rec.slots.addrs[4]);
        try std.testing.expectEqual(ctrls[0].forget.gpu_addr, qkv_rec.slots.addrs[5]);
        try std.testing.expectEqual(ctrls[1].forget.gpu_addr, qkv_rec.slots.addrs[6]);
        try std.testing.expectEqual(ctrls[2].forget.gpu_addr, qkv_rec.slots.addrs[7]);
        try std.testing.expectEqual(ctrls[0].gain.gpu_addr, qkv_rec.slots.addrs[8]);
        try std.testing.expectEqual(ctrls[1].gain.gpu_addr, qkv_rec.slots.addrs[9]);
        try std.testing.expectEqual(ctrls[2].gain.gpu_addr, qkv_rec.slots.addrs[10]);
        try std.testing.expectEqual(model.hm_norm_buf.gpu_addr, qkv_rec.slots.addrs[11]);
        try std.testing.expectEqual(@as(u64, rows) | (@as(u64, HIDDEN_SIZE) << 32), qkv_rec.slots.addrs[12]);
        try std.testing.expectEqual(@as(u64, if (is_glob) 1 else 0), qkv_rec.slots.addrs[13]);
    }

    model.cur_cfg = DispatchConfig.resolve(.{ .qkv_blend = "0" }, pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        _ = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, false);
        var qkv_count: usize = 0;
        var k64_v4_count: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) qkv_count += 1;
            if (r.pipe == P_UP_K64_V4) k64_v4_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), qkv_count);
        try std.testing.expectEqual(@as(usize, 3), k64_v4_count);
    }

    model.cur_cfg = DispatchConfig.resolve(.{ .lds_v4 = "0" }, pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        _ = model.dispatchLoopControlQkv(&enc, ar_q, ar_q, ar_q, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, false);
        var qkv_count: usize = 0;
        var base_count: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) qkv_count += 1;
            if (r.pipe == P_UP_WMMA) base_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), qkv_count);
        try std.testing.expectEqual(@as(usize, 3), base_count);
    }

    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        model.encodeConvRollback(&enc, .{ .pos0 = 32, .count = 3, .m = 6 });
        try std.testing.expectEqual(@as(usize, 1), rec.count);
        try std.testing.expectEqual(@as(usize, 0), rec.epoch);
        try std.testing.expectEqual(P_CONV_RB, rec.recs[0].pipe);
        try std.testing.expectEqual(model.conv_hist_backup.?.gpu_addr, rec.recs[0].slots.addrs[0]);
        try std.testing.expectEqual(model.conv_trace_buf.?.gpu_addr, rec.recs[0].slots.addrs[1]);
        try std.testing.expectEqual(model.conv_hist_buf.gpu_addr, rec.recs[0].slots.addrs[2]);
        try std.testing.expectEqual(@as(u64, 3) | (@as(u64, kdsp.BLOCK_ROWS) << 32), rec.recs[0].slots.addrs[3]);

        model.encodeConvRollback(&enc, .{ .pos0 = 32, .count = 6, .m = 6 });
        try std.testing.expectEqual(@as(usize, 1), rec.count);
        try std.testing.expectEqual(@as(usize, 0), rec.epoch);
    }
}

test "inkling2 wave 22 loop y f16 toggles, dispatch config, and tile invariants" {
    try std.testing.expect(useLoopYF16(null, true, true));
    try std.testing.expect(useLoopYF16("1", true, true));
    try std.testing.expect(useLoopYF16("", true, true));
    try std.testing.expect(useLoopYF16("invalid", true, true));
    try std.testing.expect(!useLoopYF16("0", true, true));
    try std.testing.expect(!useLoopYF16(" 0\r\n", true, true));
    try std.testing.expect(!useLoopYF16(null, false, true));
    try std.testing.expect(!useLoopYF16("1", false, true));
    try std.testing.expect(!useLoopYF16(null, true, false));
    try std.testing.expect(!useLoopYF16("1", true, false));

    try std.testing.expect(@hasField(Pipelines, "rms_norm_f16_inout"));
    try std.testing.expect(@hasField(PipeFlags, "has_rms_norm_f16_inout"));
    try std.testing.expect(@hasField(DispatchEnv, "loop_y_f16_env"));
    try std.testing.expect(@hasField(DispatchConfig, "use_loop_y_f16"));

    try std.testing.expectEqual(@as(u32, 0x8000_0000), kprefill.LOOP_CTRL_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 0), HIDDEN_SIZE & kprefill.LOOP_CTRL_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, HIDDEN_SIZE), (HIDDEN_SIZE | kprefill.LOOP_CTRL_OUT_F16_BIT) & 0x7FFF_FFFF);
    try std.testing.expectEqual(@as(u32, 128), kink2.SHORT_CONV_PREFILL_TILE_C);
    try std.testing.expectEqual(@as(u32, 32), kink2.SHORT_CONV_PREFILL_TILE_R);
    try std.testing.expectEqual(@as(u32, 18), ceilDiv(HIDDEN_SIZE, kink2.SHORT_CONV_PREFILL_TILE_C));
    try std.testing.expectEqual(@as(u32, 8), ceilDiv(KV_DIM, kink2.SHORT_CONV_PREFILL_TILE_C));

    const max_y_f16_qkv_bytes: usize = 3 * @as(usize, MAX_PREFILL_CHUNK) * @as(usize, HIDDEN_SIZE) * 2;
    const hm_norm_buf_bytes: usize = 3 * @as(usize, MAX_PREFILL_CHUNK) * (2 * @as(usize, HIDDEN_SIZE)) * 4;
    try std.testing.expect(max_y_f16_qkv_bytes <= hm_norm_buf_bytes);
    try std.testing.expectEqual(@as(usize, 0), (@as(usize, HIDDEN_SIZE) * 2) % 256);

    var dummy_ctx: gpu.Context = undefined;
    var pipes = Pipelines{
        .ctx = &dummy_ctx,
        .rms_norm_f16_inout = .{ .handle = 601 },
        .loop_ctrl_up_blend_qkv_k64_v4 = .{ .handle = 602 },
    };
    const pf = pipes.flags();
    try std.testing.expect(pf.has_rms_norm_f16_inout);
    try std.testing.expect(pf.has_loop_ctrl_qkv_k64_v4);

    const cfg_def = DispatchConfig.resolve(.{}, pf, 512, 0);
    try std.testing.expect(cfg_def.use_lds_v4);
    try std.testing.expect(cfg_def.use_loop_y_f16);

    const cfg_off = DispatchConfig.resolve(.{ .loop_y_f16_env = "0" }, pf, 512, 0);
    try std.testing.expect(cfg_off.use_lds_v4);
    try std.testing.expect(!cfg_off.use_loop_y_f16);

    const cfg_no_v4 = DispatchConfig.resolve(.{ .lds_v4 = "0" }, pf, 512, 0);
    try std.testing.expect(!cfg_no_v4.use_lds_v4);
    try std.testing.expect(!cfg_no_v4.use_loop_y_f16);

    pipes.rms_norm_f16_inout = null;
    const pf_missing = pipes.flags();
    try std.testing.expect(!pf_missing.has_rms_norm_f16_inout);
    try std.testing.expect(!DispatchConfig.resolve(.{}, pf_missing, 512, 0).use_loop_y_f16);
}

test "inkling2 wave 22 loop ctrl fp16 y intermediate and rms_norm_f16_inout dispatch abi" {
    const vk = @import("vk.zig");
    const Rec = struct {
        pipe: vk.VkPipeline,
        epoch: usize,
        gx: u32,
        gy: u32,
        gz: u32,
        slots: gpu.PushSlots,
    };
    const Recorder = struct {
        cur_pipe: vk.VkPipeline = 0,
        cur_slots: gpu.PushSlots = .{},
        epoch: usize = 0,
        count: usize = 0,
        recs: [64]Rec = undefined,

        fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
            return @ptrCast(@alignCast(cmd));
        }
        fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).cur_pipe = pipe;
        }
        fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
            fromCmd(cmd).cur_slots = src.*;
        }
        fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
            const self = fromCmd(cmd);
            if (self.count < self.recs.len) {
                self.recs[self.count] = .{
                    .pipe = self.cur_pipe,
                    .epoch = self.epoch,
                    .gx = gx,
                    .gy = gy,
                    .gz = gz,
                    .slots = self.cur_slots,
                };
            }
            self.count += 1;
        }
        fn pipelineBarrier(cmd: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).epoch += 1;
        }
    };

    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.pipelineBarrier;

    const P_NORM_F16: vk.VkPipeline = 700;
    const P_NORM_QKV_F16: vk.VkPipeline = 701;
    const P_GEMM_F16: vk.VkPipeline = 702;
    const P_F32_F16: vk.VkPipeline = 703;
    const P_UP_WMMA: vk.VkPipeline = 704;
    const P_UP_K64_V4: vk.VkPipeline = 705;
    const P_UP_QKV_V4: vk.VkPipeline = 706;
    const P_RMS_F32: vk.VkPipeline = 707;
    const P_RMS_F16_INOUT: vk.VkPipeline = 708;
    const P_BLEND_RMS: vk.VkPipeline = 709;

    const full_pipes = Pipelines{
        .ctx = &ctx,
        .loop_norm_pair_f16 = .{ .handle = P_NORM_F16 },
        .loop_norm_pair_qkv_f16 = .{ .handle = P_NORM_QKV_F16 },
        .loop_blend_rms_norm = .{ .handle = P_BLEND_RMS },
        .loop_ctrl_up_blend_wmma = .{ .handle = P_UP_WMMA },
        .loop_ctrl_up_blend_wmma_k64_v4 = .{ .handle = P_UP_K64_V4 },
        .loop_ctrl_up_blend_qkv_k64_v4 = .{ .handle = P_UP_QKV_V4 },
        .gemm_wmma_f16_nt = .{ .handle = P_GEMM_F16 },
        .f32_to_f16 = .{ .handle = P_F32_F16 },
        .rms_norm_f32 = .{ .handle = P_RMS_F32 },
        .rms_norm_f16_inout = .{ .handle = P_RMS_F16_INOUT },
    };

    var model = Inkling2Model{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .w = .{ .a = std.testing.allocator, .ctx = &ctx },
        .p = full_pipes,
        .max_context = 4096,
        .local_ring = 512,
        .global_ring = 4096,
        .use_wmma = true,
        .use_tfq3 = false,
        .cur_cfg = DispatchConfig.resolve(.{}, full_pipes.flags(), 128, 0),
        .bank0_buf = .{ .gpu_addr = 0x1000_0000, .len = 64 * 1024 * 1024 },
        .bank1_buf = .{ .gpu_addr = 0x2000_0000, .len = 64 * 1024 * 1024 },
        .hm_norm_buf = .{ .gpu_addr = 0x3000_0000, .len = 64 * 1024 * 1024 },
        .zeta_buf = .{ .gpu_addr = 0x4000_0000, .len = 16 * 1024 * 1024 },
        .x_f16_buf = .{ .gpu_addr = 0x5000_0000, .len = 64 * 1024 * 1024 },
        .x_f16_stride = 16 * 1024 * 1024,
    };

    const rows: u32 = 128;
    const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
    const row_h_f16_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 2;
    const h_f16_packed: u64 = @as(u64, rows) | (@as(u64, HIDDEN_SIZE | kprefill.LOOP_CTRL_OUT_F16_BIT) << 32);
    const h_f32_packed: u64 = @as(u64, rows) | (@as(u64, HIDDEN_SIZE) << 32);
    const rms_slot3: u64 = @as(u64, HIDDEN_SIZE) | (@as(u64, rows) << 32);
    const rms_slot4_zero: u64 = @as(u64, @as(u32, @bitCast(RMS_EPS)));
    const rms_slot4_f16: u64 = rms_slot4_zero | (@as(u64, kops.RMS_FLAG_OUT_F16) << 32);

    const ar_q = BufferRef{ .gpu_addr = 0x7000_0000 };
    const ar_k_glob = BufferRef{ .gpu_addr = ar_q.gpu_addr + row_h_bytes };
    const ar_v_glob = BufferRef{ .gpu_addr = ar_q.gpu_addr + 2 * row_h_bytes };
    const msg_w_q = BufferRef{ .gpu_addr = 0x7100_0000 };
    const msg_w_k = BufferRef{ .gpu_addr = msg_w_q.gpu_addr + @as(usize, rows) * 8 };
    const msg_w_v = BufferRef{ .gpu_addr = msg_w_q.gpu_addr + 2 * @as(usize, rows) * 8 };
    const ctrls = [4]ControllerWeights{
        .{ .down = .{ .gpu_addr = 0x8000_0000 }, .forget = .{ .gpu_addr = 0x8100_0000 }, .gain = .{ .gpu_addr = 0x8200_0000 } },
        .{ .down = .{ .gpu_addr = 0x8001_0000 }, .forget = .{ .gpu_addr = 0x8101_0000 }, .gain = .{ .gpu_addr = 0x8201_0000 } },
        .{ .down = .{ .gpu_addr = 0x8002_0000 }, .forget = .{ .gpu_addr = 0x8102_0000 }, .gain = .{ .gpu_addr = 0x8202_0000 } },
        .{ .down = .{ .gpu_addr = 0x8003_0000 }, .forget = .{ .gpu_addr = 0x8103_0000 }, .gain = .{ .gpu_addr = 0x8203_0000 } },
    };
    const lw = LayerWeights{
        .q_inp_norm = .{ .gpu_addr = 0x9000_0000 },
        .k_inp_norm = .{ .gpu_addr = 0x9001_0000 },
        .v_inp_norm = .{ .gpu_addr = 0x9002_0000 },
        .ffn_norm = .{ .gpu_addr = 0x9003_0000 },
    };
    const q_norm = BufferRef{ .gpu_addr = 0x9100_0000 };
    const k_norm = BufferRef{ .gpu_addr = 0x9100_0000 + row_h_bytes };
    const v_norm = BufferRef{ .gpu_addr = 0x9100_0000 + 2 * row_h_bytes };

    for ([_]bool{ false, true }) |is_glob| {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ak = if (is_glob) ar_k_glob else ar_q;
        const av = if (is_glob) ar_v_glob else ar_q;
        const ret = model.dispatchLoopControlQkv(&enc, ar_q, ak, av, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret);

        var qkv_n: usize = 0;
        var qkv_rec: Rec = undefined;
        var rms_f16_n: usize = 0;
        var rms_f16_recs: [3]Rec = undefined;
        var rms_f32_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) {
                qkv_rec = r;
                qkv_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                if (rms_f16_n < 3) rms_f16_recs[rms_f16_n] = r;
                rms_f16_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                rms_f32_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), qkv_n);
        try std.testing.expectEqual(@as(usize, 3), rms_f16_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f32_n);
        try std.testing.expectEqual(model.hm_norm_buf.gpu_addr, qkv_rec.slots.addrs[11]);
        try std.testing.expectEqual(h_f16_packed, qkv_rec.slots.addrs[12]);
        try std.testing.expectEqual(@as(u64, if (is_glob) 1 else 0), qkv_rec.slots.addrs[13]);

        const exp_w = [_]u64{ lw.q_inp_norm.gpu_addr, lw.k_inp_norm.gpu_addr, lw.v_inp_norm.gpu_addr };
        for (0..3) |i| {
            try std.testing.expect(rms_f16_recs[i].epoch > qkv_rec.epoch);
            try std.testing.expectEqual(rows, rms_f16_recs[i].gx);
            try std.testing.expectEqual(@as(u32, 1), rms_f16_recs[i].gy);
            try std.testing.expectEqual(@as(u32, 1), rms_f16_recs[i].gz);
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_f16_bytes, rms_f16_recs[i].slots.addrs[0]);
            try std.testing.expectEqual(exp_w[i], rms_f16_recs[i].slots.addrs[1]);
            try std.testing.expectEqual(model.x_f16_buf.gpu_addr + i * model.x_f16_stride, rms_f16_recs[i].slots.addrs[2]);
            try std.testing.expectEqual(rms_slot3, rms_f16_recs[i].slots.addrs[3]);
            try std.testing.expectEqual(rms_slot4_zero, rms_f16_recs[i].slots.addrs[4]);
        }
    }

    model.cur_cfg = DispatchConfig.resolve(.{ .qkv_blend = "0" }, full_pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret);

        var up_n: usize = 0;
        var up_recs: [3]Rec = undefined;
        var rms_f16_n: usize = 0;
        var rms_f16_recs: [3]Rec = undefined;
        var rms_f32_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_K64_V4) {
                if (up_n < 3) up_recs[up_n] = r;
                up_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                if (rms_f16_n < 3) rms_f16_recs[rms_f16_n] = r;
                rms_f16_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                rms_f32_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 3), up_n);
        try std.testing.expectEqual(@as(usize, 3), rms_f16_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f32_n);
        for (0..3) |i| {
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_f16_bytes, up_recs[i].slots.addrs[7]);
            try std.testing.expectEqual(h_f16_packed, up_recs[i].slots.addrs[8]);
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_f16_bytes, rms_f16_recs[i].slots.addrs[0]);
            try std.testing.expect(rms_f16_recs[i].epoch > up_recs[i].epoch);
        }
    }

    model.cur_cfg = DispatchConfig.resolve(.{}, full_pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret = model.dispatchLoopControlSingle(&enc, ar_q, msg_w_q, ctrls[3], lw.ffn_norm, q_norm, rows, true);
        try std.testing.expect(ret);

        var up_n: usize = 0;
        var up_rec: Rec = undefined;
        var rms_f16_n: usize = 0;
        var rms_f16_rec: Rec = undefined;
        var rms_f32_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_K64_V4) {
                up_rec = r;
                up_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                rms_f16_rec = r;
                rms_f16_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                rms_f32_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), up_n);
        try std.testing.expectEqual(@as(usize, 1), rms_f16_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f32_n);
        try std.testing.expectEqual(model.hm_norm_buf.gpu_addr, up_rec.slots.addrs[7]);
        try std.testing.expectEqual(h_f16_packed, up_rec.slots.addrs[8]);
        try std.testing.expect(rms_f16_rec.epoch > up_rec.epoch);
        try std.testing.expectEqual(rows, rms_f16_rec.gx);
        try std.testing.expectEqual(model.hm_norm_buf.gpu_addr, rms_f16_rec.slots.addrs[0]);
        try std.testing.expectEqual(lw.ffn_norm.gpu_addr, rms_f16_rec.slots.addrs[1]);
        try std.testing.expectEqual(model.x_f16_buf.gpu_addr, rms_f16_rec.slots.addrs[2]);
        try std.testing.expectEqual(rms_slot3, rms_f16_rec.slots.addrs[3]);
        try std.testing.expectEqual(rms_slot4_zero, rms_f16_rec.slots.addrs[4]);
    }

    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret_qkv = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, false);
        try std.testing.expect(!ret_qkv);
        var qkv_rec: Rec = undefined;
        var rms_f32_n: usize = 0;
        var rms_f32_recs: [3]Rec = undefined;
        var rms_f16_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) qkv_rec = r;
            if (r.pipe == P_RMS_F32) {
                if (rms_f32_n < 3) rms_f32_recs[rms_f32_n] = r;
                rms_f32_n += 1;
            }
            if (r.pipe == P_RMS_F16_INOUT) rms_f16_n += 1;
        }
        try std.testing.expectEqual(h_f32_packed, qkv_rec.slots.addrs[12]);
        try std.testing.expectEqual(@as(usize, 3), rms_f32_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f16_n);
        const exp_out = [_]u64{ q_norm.gpu_addr, k_norm.gpu_addr, v_norm.gpu_addr };
        for (0..3) |i| {
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_bytes, rms_f32_recs[i].slots.addrs[0]);
            try std.testing.expectEqual(exp_out[i], rms_f32_recs[i].slots.addrs[2]);
            try std.testing.expectEqual(rms_slot4_zero, rms_f32_recs[i].slots.addrs[4]);
        }
    }

    model.cur_cfg = DispatchConfig.resolve(.{ .loop_y_f16_env = "0" }, full_pipes.flags(), rows, 0);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret_qkv = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret_qkv);
        var qkv_rec: Rec = undefined;
        var rms_f32_n: usize = 0;
        var rms_f32_recs: [3]Rec = undefined;
        var rms_f16_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_QKV_V4) qkv_rec = r;
            if (r.pipe == P_RMS_F32) {
                if (rms_f32_n < 3) rms_f32_recs[rms_f32_n] = r;
                rms_f32_n += 1;
            }
            if (r.pipe == P_RMS_F16_INOUT) rms_f16_n += 1;
        }
        try std.testing.expectEqual(h_f32_packed, qkv_rec.slots.addrs[12]);
        try std.testing.expectEqual(@as(usize, 3), rms_f32_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f16_n);
        for (0..3) |i| {
            try std.testing.expectEqual(model.hm_norm_buf.gpu_addr + i * row_h_bytes, rms_f32_recs[i].slots.addrs[0]);
            try std.testing.expectEqual(rms_slot4_f16, rms_f32_recs[i].slots.addrs[4]);
        }

        var rec_s = Recorder{};
        var enc_s = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_s) };
        const ret_s = model.dispatchLoopControlSingle(&enc_s, ar_q, msg_w_q, ctrls[3], lw.ffn_norm, q_norm, rows, true);
        try std.testing.expect(ret_s);
        var up_s: Rec = undefined;
        var rms_s_f32_n: usize = 0;
        var rms_s_f16_n: usize = 0;
        for (rec_s.recs[0..rec_s.count]) |r| {
            if (r.pipe == P_UP_K64_V4) up_s = r;
            if (r.pipe == P_RMS_F32) rms_s_f32_n += 1;
            if (r.pipe == P_RMS_F16_INOUT) rms_s_f16_n += 1;
        }
        try std.testing.expectEqual(h_f32_packed, up_s.slots.addrs[8]);
        try std.testing.expectEqual(@as(usize, 1), rms_s_f32_n);
        try std.testing.expectEqual(@as(usize, 0), rms_s_f16_n);
    }

    model.p.loop_ctrl_up_blend_qkv_k64_v4 = null;
    model.p.loop_ctrl_up_blend_wmma_k64_v4 = null;
    model.cur_cfg = DispatchConfig.resolve(.{}, model.p.flags(), rows, 0);
    try std.testing.expect(model.cur_cfg.use_loop_y_f16);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const ret_qkv = model.dispatchLoopControlQkv(&enc, ar_q, ar_k_glob, ar_v_glob, msg_w_q, msg_w_k, msg_w_v, ctrls, &lw, q_norm, k_norm, v_norm, rows, true);
        try std.testing.expect(ret_qkv);
        var k32_n: usize = 0;
        var rms_f32_n: usize = 0;
        var rms_f16_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_UP_WMMA) {
                try std.testing.expectEqual(h_f32_packed, r.slots.addrs[8]);
                k32_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                rms_f32_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                rms_f16_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 3), k32_n);
        try std.testing.expectEqual(@as(usize, 3), rms_f32_n);
        try std.testing.expectEqual(@as(usize, 0), rms_f16_n);

        var rec_s = Recorder{};
        var enc_s = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_s) };
        const ret_s = model.dispatchLoopControlSingle(&enc_s, ar_q, msg_w_q, ctrls[3], lw.ffn_norm, q_norm, rows, true);
        try std.testing.expect(ret_s);
        var s_k32_n: usize = 0;
        var s_rms_f32_n: usize = 0;
        var s_rms_f16_n: usize = 0;
        for (rec_s.recs[0..rec_s.count]) |r| {
            if (r.pipe == P_UP_WMMA) {
                try std.testing.expectEqual(h_f32_packed, r.slots.addrs[8]);
                s_k32_n += 1;
            } else if (r.pipe == P_RMS_F32) {
                s_rms_f32_n += 1;
            } else if (r.pipe == P_RMS_F16_INOUT) {
                s_rms_f16_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), s_k32_n);
        try std.testing.expectEqual(@as(usize, 1), s_rms_f32_n);
        try std.testing.expectEqual(@as(usize, 0), s_rms_f16_n);

        var rec_d = Recorder{};
        var enc_d = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_d) };
        model.dispatchLoopCtrlUpBlendWmma(&enc_d, ar_q, msg_w_q, 0, ctrls[0], model.hm_norm_buf.view(0), rows, true);
        try std.testing.expectEqual(@as(usize, 1), rec_d.count);
        try std.testing.expectEqual(P_UP_WMMA, rec_d.recs[0].pipe);
        try std.testing.expectEqual(h_f32_packed, rec_d.recs[0].slots.addrs[8]);
    }
}
