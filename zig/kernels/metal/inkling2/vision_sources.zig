//! Inkling 2's image tower: the prefill GEMM template, the towers' shared glue, the tower's GEMMs and its glue kernels.
const guard = @import("../threadgroup_source.zig");

pub const vision = guard.normalize(@embedFile("../prefill/gemm_nax.metal") ++ @embedFile("../prefill/gemm_nax_kernel.metal") ++
    @embedFile("../prefill/vision_glue.metal") ++ @embedFile("../prefill/vision_heads.h") ++ @embedFile("vision_gemm.metal") ++ @embedFile("vision.metal"));
