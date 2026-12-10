//! The runtime TFP6 libraries Experts.load compiles, shared with the source inventory and the kernel contract.
const sources = "../../../kernels/metal/tfq6/";
/// The batched TFP6 kernels: NAX on M5 under MLX's language, else Metal 3.1.
pub const source = @embedFile(sources ++ "tfq6.metal") ++
    @embedFile(sources ++ "tfq6_part1.metal") ++
    @embedFile(sources ++ "tfq6_part2.metal") ++
    @embedFile(sources ++ "tfq6_part3.metal") ++
    @embedFile(sources ++ "tfq6_part4.metal") ++
    "\n" ++ @embedFile("metal_tfq6_shared.metal");
/// Before M5 a few rows take one threadgroup per column block (metal_tfq6_blocks.metal) in the Metal 3.1 library.
pub const block_source = source ++ @embedFile("metal_tfq6_blocks.metal");
/// q4_route and q4_mix with the one-threadgroup router and the check kernels, under MLX's language.
pub const group_source = @import("limits_sources.zig").moe_source ++ @embedFile("moe_route_group.metal");
/// Multi-row pre-quantized TFP6 MoE kernels built on the common tfq6.metal header.
pub const mr_source = @embedFile(sources ++ "tfq6.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/tfq6_mr_common.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/tfq6_mr_gu.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/tfq6_mr_down.metal");
/// Multi-row warp router, split bucketer, and Metal 3.2+ fused BF16 router kernels.
pub const route_mr_source = @import("limits_sources.zig").moe_source ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/moe_route_mr.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/moe_route_mr_fused.metal");
