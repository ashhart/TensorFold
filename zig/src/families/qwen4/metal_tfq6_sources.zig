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
/// Metal 4.0 language standard for NAX multi-row TFQ MoE and fused router libraries.
pub const nax_metal_std = "metal4.0";
/// Metal 4 NAX int8 multi-row and single-row TFQ expert kernels.
pub const nax_mr_source = source ++ "\n" ++ @embedFile("metal_tfq6_nax_mr_gu.metal") ++ "\n" ++
    @embedFile("metal_tfq6_nax_mr_down.metal") ++ "\n" ++ @embedFile("metal_tfq6_m1.metal");
/// Router-First NAX16 fused router+bucketer and single-row fused router.
pub const nax16_route_source = group_source ++ "\n" ++ @embedFile("moe_route_group_nax16.metal");
