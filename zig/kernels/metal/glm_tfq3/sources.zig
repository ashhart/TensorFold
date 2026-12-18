//! Embedded Metal sources for GLM-5.3-Flash TFQ3 (2D-AffineCoset/half4) decode and prefill.
pub const header = "#include \"../nax.h\"\nusing namespace metal;\n";
pub const common = "#define TF_PW_EXPERT_META PwExpertMeta\n#define TF_PW_V3_TABLES PwV3Tables\n" ++ @embedFile("../core/tfq3_common.metal") ++ "\n" ++ @embedFile("common.metal");
pub const moe_mv = "#define TF_PW_V3_TABLES PwV3Tables\n" ++ @embedFile("../core/tfq3_moe_mv.metal") ++ "\n" ++ @embedFile("moe_mv.metal");
pub const moe_decode = @embedFile("moe_decode.metal");
pub const dense_decode = @embedFile("dense_decode.metal");
pub const prefill = "#define TF_PW_V3_TABLES PwV3Tables\n" ++ @embedFile("../core/tfq3_prefill.metal") ++ "\n" ++ @embedFile("prefill.metal");
pub const kda_q8 = @embedFile("kda_q8.metal");
