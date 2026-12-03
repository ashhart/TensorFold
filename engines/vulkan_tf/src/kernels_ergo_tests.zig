//! kernels ergo implementation.
const std = @import("std");
const module_owner = @import("kernels_ergo.zig");
const QK_WG_SIZE = module_owner.QK_WG_SIZE;
const WG_SIZE = module_owner.WG_SIZE;
const spvErgoExpertRmsNormSum = module_owner.spvErgoExpertRmsNormSum;
const spvErgoQkNormInterleavedRope = module_owner.spvErgoQkNormInterleavedRope;
const spvErgoRelu2 = module_owner.spvErgoRelu2;
const spvErgoResidualNorm = module_owner.spvErgoResidualNorm;
const spvErgoRmsNormBf16 = module_owner.spvErgoRmsNormBf16;
const spvErgoSigmoidTopkRouter = module_owner.spvErgoSigmoidTopkRouter;
const verifyErgoSpirv = module_owner.verifyErgoSpirv;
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
