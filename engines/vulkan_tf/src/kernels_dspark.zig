// Inkling 2 Mini DSpark speculative drafter SPIR-V 1.5 compute kernels for Vulkan BDA.
const common = @import("kernels_dspark_common.zig");
const core = @import("kernels_dspark_core.zig");
const attn = @import("kernels_dspark_attn.zig");
const logits = @import("kernels_dspark_logits.zig");
const dflash2 = @import("kernels_dspark_dflash2.zig");
const spirv_tmp = @import("kernels_inkling2_write_spirv_tmp_file.zig");
const std = @import("std");

pub const QK4_256_TILE_ELEMS = common.QK4_256_TILE_ELEMS;
pub const QK4_256_TILE_BYTES = common.QK4_256_TILE_BYTES;
pub const QK4_256_HEADER_BYTES = common.QK4_256_HEADER_BYTES;
pub const HIDDEN_SIZE = common.HIDDEN_SIZE;
pub const Q_DIM = common.Q_DIM;
pub const KV_DIM = common.KV_DIM;
pub const NUM_HEADS = common.NUM_HEADS;
pub const NUM_KV_HEADS = common.NUM_KV_HEADS;
pub const HEAD_DIM = common.HEAD_DIM;
pub const INTER_SIZE = common.INTER_SIZE;
pub const BLOCK_ROWS = common.BLOCK_ROWS;
pub const RANK = common.RANK;
pub const RNN_WIDTH = common.RNN_WIDTH;
pub const SWA_WINDOW = common.SWA_WINDOW;
pub const UNPADDED_VOCAB = common.UNPADDED_VOCAB;
pub const VOCAB_PADDED = common.VOCAB_PADDED;
pub const MAX_DRAFT_DEPTH = common.MAX_DRAFT_DEPTH;
pub const NUM_VISITS = common.NUM_VISITS;
pub const CONV_VISIT_SITE_COLS = common.CONV_VISIT_SITE_COLS;
pub const CONV_VISIT_STRIDE_ELEMS = common.CONV_VISIT_STRIDE_ELEMS;
pub const VEC_WG_SIZE = common.VEC_WG_SIZE;
pub const LOGITS_ROWS_PER_WG = common.LOGITS_ROWS_PER_WG;
pub const LOGITS_STAGE0_GROUPS = common.LOGITS_STAGE0_GROUPS;
pub const RECURRENT_GROUPS = common.RECURRENT_GROUPS;
pub const GROUP_STAT_FLOATS = common.GROUP_STAT_FLOATS;
pub const GROUP_STAT_BYTES = common.GROUP_STAT_BYTES;
pub const RESID_NORM_FLAG_INIT = common.RESID_NORM_FLAG_INIT;
pub const RESID_NORM_FLAG_OUT_F16 = common.RESID_NORM_FLAG_OUT_F16;
pub const BLOCK_QKV_FLAG_INTERLEAVED = common.BLOCK_QKV_FLAG_INTERLEAVED;
pub const ATTN_FLAG_LOCAL = common.ATTN_FLAG_LOCAL;
pub const ATTN_FLAG_OUT_F16 = common.ATTN_FLAG_OUT_F16;
pub const SWIGLU_FLAG_OUT_F16 = common.SWIGLU_FLAG_OUT_F16;
pub const SWIGLU_FLAG_INTERLEAVED = common.SWIGLU_FLAG_INTERLEAVED;
pub const FUSE_TAPS_OUT_F16_BIT = common.FUSE_TAPS_OUT_F16_BIT;
pub const EPS_F32 = common.EPS_F32;
pub const ROPE_THETA_F32 = common.ROPE_THETA_F32;
pub const ATTN_SCALE_F32 = common.ATTN_SCALE_F32;
pub const LOGIT_CAP_F32 = common.LOGIT_CAP_F32;
pub const LOG2E_F32 = common.LOG2E_F32;
pub const REACH_EARLY_EXIT_THRESH_F32 = common.REACH_EARLY_EXIT_THRESH_F32;
pub const DFLASH2_NUM_LAYERS = common.DFLASH2_NUM_LAYERS;
pub const DFLASH2_NUM_HEADS = common.DFLASH2_NUM_HEADS;
pub const DFLASH2_Q_DIM = common.DFLASH2_Q_DIM;
pub const DFLASH2_INTER_SIZE = common.DFLASH2_INTER_SIZE;
pub const DFLASH2_SWA_WINDOW = common.DFLASH2_SWA_WINDOW;
pub const DFLASH2_ROPE_THETA_F32 = common.DFLASH2_ROPE_THETA_F32;
pub const DFLASH2_MASK_TOKEN_ID = common.DFLASH2_MASK_TOKEN_ID;
pub const DFLASH2_TOP_K = common.DFLASH2_TOP_K;
pub const DFLASH2_CONV_GROUP_SIZE = common.DFLASH2_CONV_GROUP_SIZE;
pub const DFLASH2_CONV_GROUPS = common.DFLASH2_CONV_GROUPS;
pub const DFLASH2_CONV_PROJ_DIM = common.DFLASH2_CONV_PROJ_DIM;
pub const DFLASH2_TOP16_GROUPS = common.DFLASH2_TOP16_GROUPS;
pub const DFLASH2_CONV_FLAG_SIDE1 = common.DFLASH2_CONV_FLAG_SIDE1;
pub const DFLASH2_CONV_FLAG_OUT_F16 = common.DFLASH2_CONV_FLAG_OUT_F16;
pub const DFLASH2_CONVNORM_FLAG_SHIFT_ROW1 = common.DFLASH2_CONVNORM_FLAG_SHIFT_ROW1;
pub const ceilDiv = common.ceilDiv;

pub const buildDsparkCaptureTap = core.buildDsparkCaptureTap;
pub const buildDsparkConvRollback = core.buildDsparkConvRollback;
pub const buildDsparkFuseTaps = core.buildDsparkFuseTaps;
pub const buildDsparkContextKv = core.buildDsparkContextKv;
pub const buildDflash2ContextKv = core.buildDflash2ContextKv;
pub const buildDsparkInitRows = core.buildDsparkInitRows;
pub const buildDsparkResidualNorm = core.buildDsparkResidualNorm;
pub const buildDsparkBlockQkv = core.buildDsparkBlockQkv;
pub const buildDflash2BlockQkv = core.buildDflash2BlockQkv;
pub const buildDsparkAttention = attn.buildDsparkAttention;
pub const buildDflash2Attention = attn.buildDflash2Attention;
pub const buildDsparkSwiglu = attn.buildDsparkSwiglu;
pub const buildDflash2Swiglu = attn.buildDflash2Swiglu;
pub const buildDsparkKappa = attn.buildDsparkKappa;
pub const buildDsparkRecurrentStep = attn.buildDsparkRecurrentStep;
pub const buildDsparkLogitsArgmaxStage0 = logits.buildDsparkLogitsArgmaxStage0;
pub const buildDsparkLogitsArgmaxStage1 = logits.buildDsparkLogitsArgmaxStage1;
pub const buildDsparkPrepDraft = logits.buildDsparkPrepDraft;
pub const buildDflash2RmsNorm = dflash2.buildDflash2RmsNorm;
pub const buildDflash2GroupedConv = dflash2.buildDflash2GroupedConv;
pub const buildDflash2GroupedConvNorm = dflash2.buildDflash2GroupedConvNorm;
pub const buildDflash2Top16Stage0 = dflash2.buildDflash2Top16Stage0;
pub const buildDflash2Top16Stage1 = dflash2.buildDflash2Top16Stage1;
pub const buildDflash2ScoreEdges = dflash2.buildDflash2ScoreEdges;
pub const buildDflash2GatherRowsU32 = dflash2.buildDflash2GatherRowsU32;

pub fn validateWithKhronosSpirvVal(a: std.mem.Allocator, tool: []const u8, name: []const u8, words: []const u32) !void {
    try spirv_tmp.validateWithKhronosSpirvValPrefixed(a, tool, "dspark", name, words);
}

/// Every kernel source file of this module, for a cache key over the kernels' text.
pub const source_files = [_][]const u8{
    @embedFile("kernels_dspark.zig"),
    @embedFile("kernels_dspark_common.zig"),
    @embedFile("kernels_dspark_core.zig"),
    @embedFile("kernels_dspark_attn.zig"),
    @embedFile("kernels_dspark_logits.zig"),
    @embedFile("kernels_dspark_dflash2.zig"),
};

test {
    std.testing.refAllDecls(@This());
    _ = @import("kernels_dspark_validate_test.zig");
    _ = @import("kernels_dspark_stage_test.zig");
    _ = @import("kernels_dspark_remap_test.zig");
    _ = @import("kernels_dspark_wave22_test.zig");
    _ = @import("kernels_dspark_wave23_test.zig");
}
