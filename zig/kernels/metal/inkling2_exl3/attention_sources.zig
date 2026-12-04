//! Shader texts; the prompt's fragment helpers are inline so both chip paths use the same resolver.

pub const attention = @embedFile("attention.metal");
pub const attention_gqa3 = @embedFile("attention_gqa3.metal");
pub const attention_prep_fuse = @embedFile("attention_prep_fuse.metal");
pub const tree_attention = @embedFile("tree_attention.metal");
pub const prompt_attention = @embedFile("../nax.h") ++ @embedFile("prompt_attention.metal");
pub const prompt_attention_pre_m5 = "#define TF_SIMD_FRAGS 1\n" ++ prompt_attention;
pub const prompt_attention_m5u = @embedFile("../nax.h") ++ @embedFile("prompt_attention_m5u.metal");
pub const prompt_attention_w4 = @embedFile("../nax.h") ++ @embedFile("prompt_attention_w4.metal");
pub const prompt_attention_nax = @embedFile("prompt_attention_nax.metal") ++ "\n" ++ @embedFile("prompt_attention_nax_b.metal");
pub const attention_gqa3_v2 = @embedFile("attention_gqa3_v2.metal") ++ "\n" ++ @embedFile("attention_gqa3_v2_b.metal");
pub const attention_gqa3_v2_direct = @embedFile("attention_gqa3_v2_direct.metal") ++ "\n" ++ @embedFile("attention_gqa3_v2_tree.metal");
