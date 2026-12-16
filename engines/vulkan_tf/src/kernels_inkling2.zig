//! kernels inkling2 public interface.
const std = @import("std");
const spv = @import("spv.zig");
pub const Builder = @import("kernels_inkling2_builder.zig").Builder;
pub const QK4_256_TILE_ELEMS = @import("kernels_inkling2_builder.zig").QK4_256_TILE_ELEMS;
pub const QK4_256_TILE_BYTES = @import("kernels_inkling2_builder.zig").QK4_256_TILE_BYTES;
pub const QK4_256_HEADER_BYTES = @import("kernels_inkling2_builder.zig").QK4_256_HEADER_BYTES;
pub const QK4_128_TILE_ELEMS = @import("kernels_inkling2_builder.zig").QK4_128_TILE_ELEMS;
pub const QK4_128_TILE_BYTES = @import("kernels_inkling2_builder.zig").QK4_128_TILE_BYTES;
pub const QK4_128_HEADER_BYTES = @import("kernels_inkling2_builder.zig").QK4_128_HEADER_BYTES;
pub const QK3_128_TILE_ELEMS = @import("kernels_inkling2_builder.zig").QK3_128_TILE_ELEMS;
pub const QK3_128_TILE_BYTES = @import("kernels_inkling2_builder.zig").QK3_128_TILE_BYTES;
pub const QK3_128_HEADER_BYTES = @import("kernels_inkling2_builder.zig").QK3_128_HEADER_BYTES;
pub const HIDDEN_SIZE = @import("kernels_inkling2_builder.zig").HIDDEN_SIZE;
pub const FFN_INTERMEDIATE = @import("kernels_inkling2_builder.zig").FFN_INTERMEDIATE;
pub const NUM_EXPERTS = @import("kernels_inkling2_builder.zig").NUM_EXPERTS;
pub const TOP_K = @import("kernels_inkling2_builder.zig").TOP_K;
pub const NUM_HEADS = @import("kernels_inkling2_builder.zig").NUM_HEADS;
pub const NUM_KV_HEADS = @import("kernels_inkling2_builder.zig").NUM_KV_HEADS;
pub const HEAD_DIM = @import("kernels_inkling2_builder.zig").HEAD_DIM;
pub const D_REL = @import("kernels_inkling2_builder.zig").D_REL;
pub const REL_EXTENT = @import("kernels_inkling2_builder.zig").REL_EXTENT;
pub const SWA_WINDOW = @import("kernels_inkling2_builder.zig").SWA_WINDOW;
pub const GATE_RANK = @import("kernels_inkling2_builder.zig").GATE_RANK;
pub const LOOP_MSG_COUNT = @import("kernels_inkling2_builder.zig").LOOP_MSG_COUNT;
pub const ATTN_SPLIT_STRIDE = @import("kernels_inkling2_builder.zig").ATTN_SPLIT_STRIDE;
pub const QGRS_STRIDE = @import("kernels_inkling2_builder.zig").QGRS_STRIDE;
pub const QGRS_GATE_OFF = @import("kernels_inkling2_builder.zig").QGRS_GATE_OFF;
pub const QGRS_REL_OFF = @import("kernels_inkling2_builder.zig").QGRS_REL_OFF;
pub const QGRS_SINK_OFF = @import("kernels_inkling2_builder.zig").QGRS_SINK_OFF;
pub const MOE_GEMV_ROWS_PER_WG = @import("kernels_inkling2_builder.zig").MOE_GEMV_ROWS_PER_WG;
pub const MOE_GU_GEMV_ROWS_PER_WG = @import("kernels_inkling2_builder.zig").MOE_GU_GEMV_ROWS_PER_WG;
pub const MOE_DOWN_GEMV_ROWS_PER_WG = @import("kernels_inkling2_builder.zig").MOE_DOWN_GEMV_ROWS_PER_WG;
pub const MOE_WMMA_TILE_M = @import("kernels_inkling2_builder.zig").MOE_WMMA_TILE_M;
pub const MOE_WMMA_TILE_N = @import("kernels_inkling2_builder.zig").MOE_WMMA_TILE_N;
pub const VEC_WG_SIZE = @import("kernels_inkling2_builder.zig").VEC_WG_SIZE;
pub const SHORT_CONV_PREFILL_TILE_C = @import("kernels_inkling2_builder.zig").SHORT_CONV_PREFILL_TILE_C;
pub const SHORT_CONV_PREFILL_TILE_R = @import("kernels_inkling2_builder.zig").SHORT_CONV_PREFILL_TILE_R;
pub const ATTN_PREP_PREFILL_UNITS_PER_WG = @import("kernels_inkling2_builder.zig").ATTN_PREP_PREFILL_UNITS_PER_WG;
pub const ATTN_PREFILL_TILE_M = @import("kernels_inkling2_builder.zig").ATTN_PREFILL_TILE_M;
pub const ATTN_PREFILL_BM64 = @import("kernels_inkling2_builder.zig").ATTN_PREFILL_BM64;
pub const ATTN_PREFILL_OUT_F16_BIT = @import("kernels_inkling2_builder.zig").ATTN_PREFILL_OUT_F16_BIT;
pub const ATTN_DECODE_OUT_F16_BIT = @import("kernels_inkling2_builder.zig").ATTN_DECODE_OUT_F16_BIT;
pub const ATTN_RES_NORM_F16 = @import("kernels_inkling2_builder.zig").ATTN_RES_NORM_F16;
pub const ARGMAX_STAGE0_GROUPS = @import("kernels_inkling2_builder.zig").ARGMAX_STAGE0_GROUPS;
pub const LOG2E_F32 = @import("kernels_inkling2_builder.zig").LOG2E_F32;
pub const EPS_F32 = @import("kernels_inkling2_builder.zig").EPS_F32;
pub const QK_CLIP_F32 = @import("kernels_inkling2_builder.zig").QK_CLIP_F32;
pub const REL_CLIP_F32 = @import("kernels_inkling2_builder.zig").REL_CLIP_F32;
pub const LOG_FLOOR_INV_F32 = @import("kernels_inkling2_builder.zig").LOG_FLOOR_INV_F32;
pub const LOG_ALPHA_F32 = @import("kernels_inkling2_builder.zig").LOG_ALPHA_F32;
pub const ROUTE_SCALE_F32 = @import("kernels_inkling2_builder.zig").ROUTE_SCALE_F32;
pub const SITU_BETA_F32 = @import("kernels_inkling2_builder.zig").SITU_BETA_F32;
pub const SITU_BETA_INV_F32 = @import("kernels_inkling2_builder.zig").SITU_BETA_INV_F32;
pub const SITU_LIN_BETA_F32 = @import("kernels_inkling2_builder.zig").SITU_LIN_BETA_F32;
pub const SITU_LIN_BETA_INV_F32 = @import("kernels_inkling2_builder.zig").SITU_LIN_BETA_INV_F32;
pub const LOGIT_CAP_F32 = @import("kernels_inkling2_builder.zig").LOGIT_CAP_F32;
pub const INV_SQRT_HEAD_DIM_F32 = @import("kernels_inkling2_builder.zig").INV_SQRT_HEAD_DIM_F32;
pub const CONV_STATIC_DIV_F32 = @import("kernels_inkling2_builder.zig").CONV_STATIC_DIV_F32;
pub const CONV_DYN_DIV_F32 = @import("kernels_inkling2_builder.zig").CONV_DYN_DIV_F32;
pub const ceilDiv = @import("kernels_inkling2_builder.zig").ceilDiv;
pub const maxBucketTiles = @import("kernels_inkling2_builder.zig").maxBucketTiles;
pub const loopCondDontUnroll = @import("kernels_inkling2_builder.zig").loopCondDontUnroll;
pub const reduceWave32 = @import("kernels_inkling2_builder.zig").reduceWave32;
pub const reduceWave32Max = @import("kernels_inkling2_builder.zig").reduceWave32Max;
pub const emitWgSum256 = @import("kernels_inkling2_builder.zig").emitWgSum256;
pub const emitSafeTanh = @import("kernels_inkling2_builder.zig").emitSafeTanh;
pub const emitSigmoid = @import("kernels_inkling2_builder.zig").emitSigmoid;
pub const emitSitu = @import("kernels_inkling2_builder.zig").emitSitu;
pub const extractNibbleF32 = @import("kernels_inkling2_builder.zig").extractNibbleF32;
pub const sumV4 = @import("kernels_inkling2_builder.zig").sumV4;
pub const dotQ4WordOnly = @import("kernels_inkling2_builder.zig").dotQ4WordOnly;
pub const emitStoreRegV4ToLdsF16 = @import("kernels_inkling2_builder.zig").emitStoreRegV4ToLdsF16;
pub const loadWorkgroupV4Lane = @import("kernels_inkling2_builder.zig").loadWorkgroupV4Lane;
pub const emitTailLoad8F16 = @import("kernels_inkling2_builder.zig").emitTailLoad8F16;
pub const packV4F32ToV2U32 = @import("kernels_inkling2_builder.zig").packV4F32ToV2U32;
pub const storeV4Out = @import("kernels_inkling2_builder.zig").storeV4Out;
pub const buildInk2EmbedNorm = @import("kernels_inkling2_builder.zig").buildInk2EmbedNorm;
pub const buildInk2AttnRes = @import("kernels_inkling2_build_ink2_attn_res.zig").buildInk2AttnRes;
pub const buildInk2LoopMessages = @import("kernels_inkling2_build_ink2_attn_res.zig").buildInk2LoopMessages;
pub const buildInk2LoopControl = @import("kernels_inkling2_build_ink2_loop_control.zig").buildInk2LoopControl;
pub const buildInk2ShortConv = @import("kernels_inkling2_build_ink2_loop_control.zig").buildInk2ShortConv;
pub const emitInk2AttnPrep = @import("kernels_inkling2_build_ink2_loop_control.zig").emitInk2AttnPrep;
pub const buildInk2AttnPrep = @import("kernels_inkling2_build_ink2_loop_control.zig").buildInk2AttnPrep;
pub const buildInk2AttnPrepPrefill = @import("kernels_inkling2_build_ink2_loop_control.zig").buildInk2AttnPrepPrefill;
pub const buildInk2Attn = @import("kernels_inkling2_build_ink2_loop_control.zig").buildInk2Attn;
pub const buildInk2Router = @import("kernels_inkling2_build_ink2_router.zig").buildInk2Router;
pub const buildInk2MoeGuSituQk4 = @import("kernels_inkling2_build_ink2_router.zig").buildInk2MoeGuSituQk4;
pub const buildInk2MoeGuSituQk4Nt = @import("kernels_inkling2_build_ink2_router.zig").buildInk2MoeGuSituQk4Nt;
pub const buildInk2MoeGuSituQk4Ex = @import("kernels_inkling2_build_ink2_router.zig").buildInk2MoeGuSituQk4Ex;
pub const buildInk2MoeDownCombineQk4_128 = @import("kernels_inkling2_build_ink2_router.zig").buildInk2MoeDownCombineQk4_128;
pub const buildInk2MoeDownCombineQk4_128Nt = @import("kernels_inkling2_build_ink2_router.zig").buildInk2MoeDownCombineQk4_128Nt;
pub const buildInk2MoeDownCombineQk4_128Ex = @import("kernels_inkling2_build_ink2_router.zig").buildInk2MoeDownCombineQk4_128Ex;
pub const buildInk2MoeBucketBuild = @import("kernels_inkling2_build_ink2_router.zig").buildInk2MoeBucketBuild;
pub const buildInk2MoeWmmaGuQk4 = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk4.zig").buildInk2MoeWmmaGuQk4;
pub const buildInk2SituToF16 = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk4.zig").buildInk2SituToF16;
pub const buildInk2MoeWmmaDownQk4_128 = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk4.zig").buildInk2MoeWmmaDownQk4_128;
pub const emitInk2MoeUnbucketCombine = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk4.zig").emitInk2MoeUnbucketCombine;
pub const buildInk2MoeUnbucketCombine = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk4.zig").buildInk2MoeUnbucketCombine;
pub const buildInk2MoeUnbucketCombineF16 = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk4.zig").buildInk2MoeUnbucketCombineF16;
pub const buildInk2AttnPartial = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk4.zig").buildInk2AttnPartial;
pub const buildInk2MlpPartial = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk4.zig").buildInk2MlpPartial;
pub const buildInk2Softcap = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk4.zig").buildInk2Softcap;
pub const emitWave32F16Gemv = @import("kernels_inkling2_emit_wave32_f16_gemv.zig").emitWave32F16Gemv;
pub const buildInk2RouterLogits = @import("kernels_inkling2_emit_wave32_f16_gemv.zig").buildInk2RouterLogits;
pub const buildInk2RouterTopK = @import("kernels_inkling2_emit_wave32_f16_gemv.zig").buildInk2RouterTopK;
pub const storeV4OutAll3 = @import("kernels_inkling2_emit_wave32_f16_gemv.zig").storeV4OutAll3;
pub const emitLoopNormPair = @import("kernels_inkling2_emit_wave32_f16_gemv.zig").emitLoopNormPair;
pub const buildInk2LoopNormPair = @import("kernels_inkling2_emit_wave32_f16_gemv.zig").buildInk2LoopNormPair;
pub const buildInk2LoopNormPairF16 = @import("kernels_inkling2_emit_wave32_f16_gemv.zig").buildInk2LoopNormPairF16;
pub const emitInk2LoopNormPairQkv = @import("kernels_inkling2_emit_ink2_loop_norm_pair_qkv.zig").emitInk2LoopNormPairQkv;
pub const buildInk2LoopNormPairQkvF16 = @import("kernels_inkling2_emit_ink2_loop_norm_pair_qkv.zig").buildInk2LoopNormPairQkvF16;
pub const buildInk2LoopNormPairQkvF32 = @import("kernels_inkling2_emit_ink2_loop_norm_pair_qkv.zig").buildInk2LoopNormPairQkvF32;
pub const buildInk2LoopCtrlDown = @import("kernels_inkling2_emit_ink2_loop_norm_pair_qkv.zig").buildInk2LoopCtrlDown;
pub const buildInk2LoopCtrlApply = @import("kernels_inkling2_emit_ink2_loop_norm_pair_qkv.zig").buildInk2LoopCtrlApply;
pub const buildInk2ShortConvAttnPartial = @import("kernels_inkling2_emit_ink2_loop_norm_pair_qkv.zig").buildInk2ShortConvAttnPartial;
pub const buildInk2ShortConvMlpPartial = @import("kernels_inkling2_build_ink2_short_conv_mlp_partial.zig").buildInk2ShortConvMlpPartial;
pub const emitShortConvPrefillInitTaps = @import("kernels_inkling2_build_ink2_short_conv_mlp_partial.zig").emitShortConvPrefillInitTaps;
pub const emitShortConvPrefillInitTapsV4 = @import("kernels_inkling2_build_ink2_short_conv_mlp_partial.zig").emitShortConvPrefillInitTapsV4;
pub const emitLoadShortConvWeightsV4 = @import("kernels_inkling2_build_ink2_short_conv_mlp_partial.zig").emitLoadShortConvWeightsV4;
pub const buildInk2ShortConvPrefill = @import("kernels_inkling2_build_ink2_short_conv_mlp_partial.zig").buildInk2ShortConvPrefill;
pub const buildInk2ShortConvAttnPartialPrefill = @import("kernels_inkling2_build_ink2_short_conv_mlp_partial.zig").buildInk2ShortConvAttnPartialPrefill;
pub const buildInk2ShortConvMlpPartialPrefill = @import("kernels_inkling2_build_ink2_short_conv_mlp_partial.zig").buildInk2ShortConvMlpPartialPrefill;
pub const buildInk2ShortConvHistUpdate = @import("kernels_inkling2_build_ink2_short_conv_mlp_partial.zig").buildInk2ShortConvHistUpdate;
pub const buildInk2LoopBlend = @import("kernels_inkling2_build_ink2_short_conv_mlp_partial.zig").buildInk2LoopBlend;
pub const buildInk2LoopBlendRmsNorm = @import("kernels_inkling2_build_ink2_loop_blend_rms_norm.zig").buildInk2LoopBlendRmsNorm;
pub const buildInk2Fwht128 = @import("kernels_inkling2_build_ink2_loop_blend_rms_norm.zig").buildInk2Fwht128;
pub const extractPackedQ3F32 = @import("kernels_inkling2_build_ink2_loop_blend_rms_norm.zig").extractPackedQ3F32;
pub const emitDotQk3ChunkSingle = @import("kernels_inkling2_build_ink2_loop_blend_rms_norm.zig").emitDotQk3ChunkSingle;
pub const buildInk2GemvQk3_128 = @import("kernels_inkling2_build_ink2_loop_blend_rms_norm.zig").buildInk2GemvQk3_128;
pub const buildInk2MoeGuSituQk3_128 = @import("kernels_inkling2_build_ink2_loop_blend_rms_norm.zig").buildInk2MoeGuSituQk3_128;
pub const buildInk2MoeDownCombineQk3_128 = @import("kernels_inkling2_build_ink2_loop_blend_rms_norm.zig").buildInk2MoeDownCombineQk3_128;
pub const emitDequantQk3Chunk32ToLds = @import("kernels_inkling2_build_ink2_loop_blend_rms_norm.zig").emitDequantQk3Chunk32ToLds;
pub const buildInk2GemmWmmaQk3_128 = @import("kernels_inkling2_build_ink2_loop_blend_rms_norm.zig").buildInk2GemmWmmaQk3_128;
pub const buildInk2MoeWmmaGuQk3_128 = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk3_128.zig").buildInk2MoeWmmaGuQk3_128;
pub const buildInk2MoeWmmaDownQk3_128 = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk3_128.zig").buildInk2MoeWmmaDownQk3_128;
pub const buildInk2AttnDecode = @import("kernels_inkling2_build_ink2_moe_wmma_gu_qk3_128.zig").buildInk2AttnDecode;
pub const buildInk2AttnDecodeReduce = @import("kernels_inkling2_build_ink2_attn_decode_reduce.zig").buildInk2AttnDecodeReduce;
pub const buildInk2AttnDecodeMulti = @import("kernels_inkling2_build_ink2_attn_decode_reduce.zig").buildInk2AttnDecodeMulti;
pub const emitInk2AttnPrefillWmma = @import("kernels_inkling2_emit_ink2_attn_prefill_wmma.zig").emitInk2AttnPrefillWmma;
pub const buildInk2AttnPrefillWmma = @import("kernels_inkling2_emit_ink2_attn_prefill_wmma.zig").buildInk2AttnPrefillWmma;
pub const buildInk2AttnPrefillWmmaV4 = @import("kernels_inkling2_emit_ink2_attn_prefill_wmma.zig").buildInk2AttnPrefillWmmaV4;
pub const buildInk2AttnPrefillWmmaBn64 = @import("kernels_inkling2_build_ink2_attn_prefill_wmma_bn64.zig").buildInk2AttnPrefillWmmaBn64;
pub const buildInk2AttnPrefillWmmaBm64 = @import("kernels_inkling2_build_ink2_attn_prefill_wmma_bm64.zig").buildInk2AttnPrefillWmmaBm64;
pub const buildInk2ArgmaxStage0 = @import("kernels_inkling2_build_ink2_attn_prefill_wmma_bm64.zig").buildInk2ArgmaxStage0;
pub const buildInk2ArgmaxStage1 = @import("kernels_inkling2_build_ink2_argmax_stage1.zig").buildInk2ArgmaxStage1;
pub const buildInk2ArgmaxStage0Wave32 = @import("kernels_inkling2_build_ink2_attn_prefill_wmma_bm64.zig").buildInk2ArgmaxStage0Wave32;
pub const buildInk2ArgmaxStage1Wave32 = @import("kernels_inkling2_build_ink2_argmax_stage1.zig").buildInk2ArgmaxStage1Wave32;
pub const buildInk2RmsNormF16InOut = @import("kernels_inkling2_build_ink2_argmax_stage1.zig").buildInk2RmsNormF16InOut;
pub const ModuleStats = @import("kernels_inkling2_build_ink2_argmax_stage1.zig").ModuleStats;
pub const validateDeepModule = @import("kernels_inkling2_validate_deep_module.zig").validateDeepModule;
pub const spirv_val_c_io = @import("kernels_inkling2_validate_deep_module.zig").spirv_val_c_io;
pub const findSpirvValPath = @import("kernels_inkling2_validate_deep_module.zig").findSpirvValPath;
pub const writeSpirvTmpFile = @import("kernels_inkling2_write_spirv_tmp_file.zig").writeSpirvTmpFile;
pub const spirvValSupportsCoopMatKhr = @import("kernels_inkling2_write_spirv_tmp_file.zig").spirvValSupportsCoopMatKhr;
pub const validateWithKhronosSpirvVal = @import("kernels_inkling2_write_spirv_tmp_file.zig").validateWithKhronosSpirvVal;
test {
    _ = @import("kernels_inkling2_tests.zig");
}
test {
    _ = @import("kernels_inkling2_tests_19.zig");
}
test {
    _ = @import("kernels_inkling2_tests_20.zig");
}
test {
    _ = @import("kernels_inkling2_tests_21.zig");
}
test {
    _ = @import("kernels_inkling2_tests_22.zig");
}
test {
    _ = @import("kernels_inkling2_tests_23.zig");
}
test {
    _ = @import("kernels_inkling2_tests_24.zig");
}
test {
    _ = @import("kernels_inkling2_tests_25.zig");
}
test {
    _ = @import("kernels_inkling2_tests_26.zig");
}
test {
    _ = @import("kernels_inkling2_tests_27.zig");
}
test {
    _ = @import("kernels_inkling2_tests_28.zig");
}
test {
    _ = @import("kernels_inkling2_tests_29.zig");
}
test {
    _ = @import("kernels_inkling2_tests_30.zig");
}
test {
    _ = @import("kernels_inkling2_tests_31.zig");
}
test {
    _ = @import("kernels_inkling2_argmax_wave32.zig");
}
pub const verifyBn64RangeChecks = @import("kernels_inkling2_verify_bn64_range_checks.zig").verifyBn64RangeChecks;
