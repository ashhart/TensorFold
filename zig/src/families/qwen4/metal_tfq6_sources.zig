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

/// Experimental Slice 2 routing, isolated from the default library.
pub const slice2_group_source = group_source ++
    @embedFile("moe_route_group_s2_1.metal") ++
    @embedFile("moe_route_group_s2_2.metal") ++
    @embedFile("moe_route_group_s2_3.metal") ++
    @embedFile("moe_route_group_s2_4.metal") ++
    @embedFile("moe_route_group_s2_5.metal") ++
    @embedFile("moe_route_group_s2_bucket.metal");
/// The reference NAX int8 path and Wave 11B fused reduction, under Metal 4 only.
pub const slice2_source = source ++
    @embedFile("metal_tfq6_nax_mr.metal") ++
    @embedFile("metal_tfq6_nax_mr_gu.metal") ++
    @embedFile("metal_tfq6_nax_mr_down.metal") ++
    @embedFile("metal_tfq6_nax_mr_mix.metal");
