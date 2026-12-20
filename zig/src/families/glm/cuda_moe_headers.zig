//! Router geometry must match the configured expert table before its bytes reach CUDA.
const core = @import("core");

pub fn check(router: core.checkpoint.Tensor, bias: core.checkpoint.Tensor, experts: usize, hidden: usize) !void {
    if (router.rank != 2 or router.dim(0) != experts or router.dim(1) != hidden or
        bias.rank != 1 or bias.dim(0) != experts) return error.UnexpectedTensor;
    if ((router.dtype != .bf16 and router.dtype != .f32) or (bias.dtype != .bf16 and bias.dtype != .f32))
        return error.UnexpectedTensor;
}
