//! Embedded Metal shader sources for Qwen4 SiOQ v0.9.8 dense HI/HSQ4/slab and Pop25/HI6/HSQ4 MoE kernels.
pub const hi_metal_source = @embedFile("../../../kernels/metal/qwen4/sioq_hi_base_0.metal");
pub const hi_nax_metal_source = @embedFile("../../../kernels/metal/qwen4/sioq_hi_nax_0.metal");
pub const hi_v098_decode_metal_source =
    @embedFile("../../../kernels/metal/qwen4/sioq_hi_v098_0.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/sioq_hi_v098_1.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/sioq_hi_v098_2.metal");

pub const moe_metal_source =
    @embedFile("../../../kernels/metal/qwen4/sioq_pop25_moe_0.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/sioq_pop25_moe_1.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/sioq_pop25_moe_2.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/sioq_pop25_moe_3.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/sioq_pop25_moe_4.metal");

pub const moe_nax_metal_source =
    @embedFile("../../../kernels/metal/qwen4/sioq_pop25_moe_nax_0.metal") ++ "\n" ++
    @embedFile("../../../kernels/metal/qwen4/sioq_pop25_moe_nax_1.metal");
