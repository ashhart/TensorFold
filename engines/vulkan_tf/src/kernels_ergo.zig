//! Ergo SPIR-V entry points; shared models keep their existing shader owners.
const std = @import("std");
const spv = @import("spv.zig");
const common = @import("kernels_ergo_common.zig");
pub const WG_SIZE = common.WG_SIZE;
pub const QK_WG_SIZE = common.QK_WG_SIZE;
pub const MAX_ROUTER_EXPERTS = common.MAX_ROUTER_EXPERTS;
pub const MAX_ROUTER_TOPK = common.MAX_ROUTER_TOPK;
pub const MAX_HEAD_DIM = common.MAX_HEAD_DIM;
pub const ERGO_RES_FLAG_HAS_SHARED = common.ERGO_RES_FLAG_HAS_SHARED;
pub const ERGO_RES_FLAG_OUT_BF16 = common.ERGO_RES_FLAG_OUT_BF16;
pub const ERGO_RES_FLAG_ROUND_NEXT_BF16 = common.ERGO_RES_FLAG_ROUND_NEXT_BF16;
pub const ERGO_QK_FLAG_IS_LOCAL = common.ERGO_QK_FLAG_IS_LOCAL;
pub const ERGO_QK_FLAG_ROUND_BF16 = common.ERGO_QK_FLAG_ROUND_BF16;
pub const ERGO_RELU2_FLAG_ROUND_BF16 = common.ERGO_RELU2_FLAG_ROUND_BF16;
pub const ErgoResidualNormParams = common.ErgoResidualNormParams;
pub const ErgoQkRopeParams = common.ErgoQkRopeParams;
pub const ErgoRouterParams = common.ErgoRouterParams;
pub const ErgoExpertSumParams = common.ErgoExpertSumParams;

pub const spvErgoRmsNormBf16 = @import("kernels_ergo_norm.zig").spvErgoRmsNormBf16;
pub const spvErgoResidualNorm = @import("kernels_ergo_norm.zig").spvErgoResidualNorm;
pub const spvErgoRelu2 = @import("kernels_ergo_norm.zig").spvErgoRelu2;
pub const spvErgoQkNormInterleavedRope = @import("kernels_ergo_qk.zig").spvErgoQkNormInterleavedRope;
pub const spvErgoSigmoidTopkRouter = @import("kernels_ergo_router.zig").spvErgoSigmoidTopkRouter;
pub const spvErgoExpertRmsNormSum = @import("kernels_ergo_expert.zig").spvErgoExpertRmsNormSum;

fn verifyErgoSpirv(words: []const u32, expected_lx: u32) !void {
    try std.testing.expect(words.len >= 5);
    try std.testing.expectEqual(spv.MAGIC, words[0]);
    try std.testing.expectEqual(spv.VERSION_1_5, words[1]);
    try std.testing.expect(words[3] > 1);
    try spv.validateModule(words);

    var saw_lx = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        try std.testing.expect(wc >= 1 and pos + wc <= words.len);
        if (op == spv.Op.execution_mode and wc == 6 and words[pos + 2] == spv.ExecutionMode.local_size) {
            if (words[pos + 3] == expected_lx and words[pos + 4] == 1 and words[pos + 5] == 1) saw_lx = true;
        }
        pos += wc;
    }
    try std.testing.expect(saw_lx);
}

test "kernels_ergo validate all 6 Ergo SPIR-V shaders structurally" {
    const a = std.testing.allocator;

    const k_rms = try spvErgoRmsNormBf16(a);
    defer a.free(k_rms);
    try verifyErgoSpirv(k_rms, WG_SIZE);

    const k_res = try spvErgoResidualNorm(a);
    defer a.free(k_res);
    try verifyErgoSpirv(k_res, WG_SIZE);

    const k_qk = try spvErgoQkNormInterleavedRope(a);
    defer a.free(k_qk);
    try verifyErgoSpirv(k_qk, QK_WG_SIZE);

    const k_rt = try spvErgoSigmoidTopkRouter(a);
    defer a.free(k_rt);
    try verifyErgoSpirv(k_rt, WG_SIZE);

    const k_relu2 = try spvErgoRelu2(a);
    defer a.free(k_relu2);
    try verifyErgoSpirv(k_relu2, WG_SIZE);

    const k_esum = try spvErgoExpertRmsNormSum(a);
    defer a.free(k_esum);
    try verifyErgoSpirv(k_esum, WG_SIZE);
}
