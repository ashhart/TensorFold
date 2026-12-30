//! Dory 1.0 Metal kernel source assemblies (split <= 600 lines per file).
pub const glue = @embedFile("glue_0.metal") ++ "\n" ++ @embedFile("glue_1.metal") ++ "\n" ++ @embedFile("glue_2.metal") ++ "\n" ++ @embedFile("glue_3.metal") ++ "\n" ++ @embedFile("glue_4.metal") ++ "\n" ++ @embedFile("glue_5.metal") ++ "\n" ++ @embedFile("glue_6.metal") ++ "\n" ++ @embedFile("glue_7.metal") ++ "\n" ++ @embedFile("glue_8.metal");
pub const prompt_attention_nax = @embedFile("prompt_attention_nax_0.metal") ++ "\n" ++ @embedFile("prompt_attention_nax_1.metal");
pub const prompt_attention_pre_m5 = @embedFile("prompt_attention_pre_m5_0.metal") ++ "\n" ++ @embedFile("prompt_attention_pre_m5_1.metal");
pub const exl3_nax = @embedFile("exl3_nax_0.metal") ++ "\n" ++ @embedFile("exl3_nax_1.metal") ++ "\n" ++ @embedFile("exl3_nax_2.metal") ++ "\n" ++ @embedFile("exl3_nax_3.metal");
pub const fp8_head_nax = @embedFile("../core/fp8_half_exact.h") ++ "\n" ++ @embedFile("../core/fp8_nax41.h") ++ "\n" ++ @embedFile("fp8_head_nax_0.metal") ++ "\n" ++ @embedFile("fp8_head_nax_1.metal") ++ "\n" ++ @embedFile("fp8_head_nax41.metal");
pub const exl3_pre_m5 = @embedFile("exl3_pre_m5_0.metal") ++ "\n" ++ @embedFile("exl3_pre_m5_1.metal") ++ "\n" ++ @embedFile("exl3_pre_m5_2.metal") ++ "\n" ++ @embedFile("exl3_pre_m5_3.metal");
pub const fp8_pre_m5 = @embedFile("fp8_pre_m5_0.metal") ++ "\n" ++ @embedFile("fp8_pre_m5_1.metal");
