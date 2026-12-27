//! Ling Metal kernel sources (registered in runtime_sources/catalogs.zig and covered by metal-lint).
pub const route = @embedFile("route.metal");
pub const mla = @embedFile("mla.metal");
pub const ops = @embedFile("ops.metal");
pub const bf16_proj = @embedFile("bf16_proj.metal");
pub const bf16_nax = @embedFile("bf16_nax.metal");
pub const mla_nax_proj = @embedFile("mla_nax_proj.metal");
pub const csa_indexer = @embedFile("csa_indexer.metal") ++ "\n" ++ @embedFile("csa_window.metal");
pub const moe_fp8_nax = @embedFile("../core/fp8_half_exact.h") ++ "\n" ++ @embedFile("../core/fp8_nax41.h") ++ "\n" ++ @embedFile("moe_fp8_nax.metal") ++ "\n" ++ @embedFile("moe_fp8_nax41.metal");
pub const moe_bf16_nax = @embedFile("moe_bf16_nax.metal");
pub const moe_exl3_nax = @embedFile("moe_exl3_nax.metal");
pub const moe_fitq2 = @embedFile("moe_fitq2.metal");
pub const ling_kda = @embedFile("kda.metal");
pub const bikda = @embedFile("bikda.metal");
pub const dspark = @embedFile("dspark.metal");
/// Ling's own parts of the TFQ6 libraries that ling_sources.zig joins with the shared kernels.
pub const tfq6_dense = @embedFile("tfq6_dense.metal");
pub const tfq6_sums32 = @embedFile("tfq6_sums32.metal");
pub const tfq6_rate5 = @embedFile("tfq6_rate5.metal");
pub const tfq6_moe = @embedFile("tfq6_moe.metal");
pub const tfq6_window = @embedFile("tfq6_window.metal");
pub const tfq6_window_dense = @embedFile("tfq6_window_dense.metal");
