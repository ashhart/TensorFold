//! kernels ergo public interface.
const std = @import("std");
const spv = @import("spv.zig");
pub const Builder = @import("kernels_ergo_builder.zig").Builder;
pub const WG_SIZE = @import("kernels_ergo_builder.zig").WG_SIZE;
pub const QK_WG_SIZE = @import("kernels_ergo_builder.zig").QK_WG_SIZE;
pub const MAX_ROUTER_EXPERTS = @import("kernels_ergo_builder.zig").MAX_ROUTER_EXPERTS;
pub const MAX_ROUTER_TOPK = @import("kernels_ergo_builder.zig").MAX_ROUTER_TOPK;
pub const MAX_HEAD_DIM = @import("kernels_ergo_builder.zig").MAX_HEAD_DIM;
pub const ERGO_RES_FLAG_HAS_SHARED = @import("kernels_ergo_builder.zig").ERGO_RES_FLAG_HAS_SHARED;
pub const ERGO_RES_FLAG_OUT_BF16 = @import("kernels_ergo_builder.zig").ERGO_RES_FLAG_OUT_BF16;
pub const ERGO_RES_FLAG_ROUND_NEXT_BF16 = @import("kernels_ergo_builder.zig").ERGO_RES_FLAG_ROUND_NEXT_BF16;
pub const ERGO_QK_FLAG_IS_LOCAL = @import("kernels_ergo_builder.zig").ERGO_QK_FLAG_IS_LOCAL;
pub const ERGO_QK_FLAG_ROUND_BF16 = @import("kernels_ergo_builder.zig").ERGO_QK_FLAG_ROUND_BF16;
pub const ERGO_RELU2_FLAG_ROUND_BF16 = @import("kernels_ergo_builder.zig").ERGO_RELU2_FLAG_ROUND_BF16;
pub const ErgoResidualNormParams = @import("kernels_ergo_builder.zig").ErgoResidualNormParams;
pub const ErgoQkRopeParams = @import("kernels_ergo_builder.zig").ErgoQkRopeParams;
pub const ErgoRouterParams = @import("kernels_ergo_builder.zig").ErgoRouterParams;
pub const ErgoExpertSumParams = @import("kernels_ergo_builder.zig").ErgoExpertSumParams;
pub const loadParamU32 = @import("kernels_ergo_builder.zig").loadParamU32;
pub const loadParamF32 = @import("kernels_ergo_builder.zig").loadParamF32;
pub const emitBf16RoundF32 = @import("kernels_ergo_builder.zig").emitBf16RoundF32;
pub const emitLoadWeightDynamic = @import("kernels_ergo_builder.zig").emitLoadWeightDynamic;
pub const emitLdsSum256 = @import("kernels_ergo_builder.zig").emitLdsSum256;
pub const emitLdsSum64 = @import("kernels_ergo_builder.zig").emitLdsSum64;
pub const spvErgoRmsNormBf16 = @import("kernels_ergo_builder.zig").spvErgoRmsNormBf16;
pub const spvErgoResidualNorm = @import("kernels_ergo_builder.zig").spvErgoResidualNorm;
pub const spvErgoQkNormInterleavedRope = @import("kernels_ergo_builder.zig").spvErgoQkNormInterleavedRope;
comptime {
    _ = @import("kernels_ergo_builder.zig");
}
pub const spvErgoSigmoidTopkRouter = @import("kernels_ergo_spv_ergo_sigmoid_topk_router.zig").spvErgoSigmoidTopkRouter;
pub const spvErgoRelu2 = @import("kernels_ergo_spv_ergo_sigmoid_topk_router.zig").spvErgoRelu2;
pub const spvErgoExpertRmsNormSum = @import("kernels_ergo_spv_ergo_sigmoid_topk_router.zig").spvErgoExpertRmsNormSum;
pub const verifyErgoSpirv = @import("kernels_ergo_spv_ergo_sigmoid_topk_router.zig").verifyErgoSpirv;
test {
    _ = @import("kernels_ergo_tests.zig");
}
