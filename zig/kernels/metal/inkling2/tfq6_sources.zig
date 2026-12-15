//! Inkling 2 Mini's TFQ6 A8 routed MoE source: the shared TFQ6 kernels, then the softcapped gate/up launch.
const shared = "../tfq6/";
pub const tfq6 = @embedFile(shared ++ "tfq6.metal") ++
    @embedFile(shared ++ "tfq6_part1.metal") ++
    @embedFile(shared ++ "tfq6_part2.metal") ++
    @embedFile(shared ++ "tfq6_part3.metal") ++
    @embedFile(shared ++ "tfq6_part4.metal") ++
    @embedFile("tfq6_gu.metal");
