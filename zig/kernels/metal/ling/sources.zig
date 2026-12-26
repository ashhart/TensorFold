//! Ling Metal kernel sources (registered in runtime_sources/catalogs.zig and covered by metal-lint).
pub const route = @embedFile("route.metal");
pub const mla = @embedFile("mla.metal");
pub const ops = @embedFile("ops.metal");
pub const bf16_proj = @embedFile("bf16_proj.metal");
pub const bf16_nax = @embedFile("bf16_nax.metal");
pub const mla_nax_proj = @embedFile("mla_nax_proj.metal");
pub const csa_indexer = @embedFile("csa_indexer.metal");
pub const moe_fp8_nax = @embedFile("moe_fp8_nax.metal");
pub const moe_exl3_nax = @embedFile("moe_exl3_nax.metal");
pub const moe_fitq2 = @embedFile("moe_fitq2.metal");
pub const ling_kda = @embedFile("kda.metal");
pub const dspark = @embedFile("dspark.metal");
