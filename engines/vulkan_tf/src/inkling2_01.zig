//! Part 1 of 9 of inkling2.zig: std to PipeFlags.
const builtin = @import("builtin");
const os = @import("os.zig");
const gguf = @import("gguf.zig");
const kpack = @import("kernels_pack.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const kdsp = @import("kernels_dspark.zig");

// Bare-metal Vulkan Inkling 2 Mini (inkling2_loop) 48-visit inference engine.
pub const std = @import("std");

pub const is_windows = builtin.os.tag == .windows;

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

pub const PACKED_ENTRY_COUNT: usize = 2 + NUM_LAYERS * 5;

pub const KV_SPLIT_BYTE_OFF: usize = @as(usize, KV_DIM) * (@as(usize, HIDDEN_SIZE) / kpack.QK4_TILE_ELEMS) * kpack.QK4_TILE_BYTES;

pub const KV_SPLIT_BYTE_OFF_QK3: usize = @as(usize, KV_DIM) * (@as(usize, HIDDEN_SIZE) / gguf.QK3_128_TILE_ELEMS) * gguf.QK3_128_TILE_BYTES;

pub const CONV_SITE_OFF_K: usize = 0;

pub const CONV_SITE_OFF_V: usize = 3 * @as(usize, KV_DIM) * 4;

pub const CONV_SITE_OFF_ATTN: usize = 6 * @as(usize, KV_DIM) * 4;

pub const CONV_SITE_OFF_MLP: usize = 6 * @as(usize, KV_DIM) * 4 + 3 * @as(usize, HIDDEN_SIZE) * 4;

pub const CONV_VISIT_STRIDE: usize = 6 * @as(usize, KV_DIM) * 4 + 6 * @as(usize, HIDDEN_SIZE) * 4;

pub const SPLITK_BUF_BYTES: usize = 16 * 1024 * 1024;

pub const ATTN_MAX_SPLITS: u32 = 64;

pub const ATTN_SPLIT_MAX_ROWS: u32 = 8;

pub fn prefillChunkRows(value: ?[]const u8) !u32 {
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

pub fn isExplicitNon64MoeTile(env_raw: ?[]const u8) bool {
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
