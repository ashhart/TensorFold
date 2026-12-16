//! Embedded FlashNext TFQ3 Metal shader sources.
pub const common = @embedFile("common.metal");
pub const moe_mv = "#define TF_PW_V3_TABLES FnPwV3Tables\n" ++ @embedFile("../core/tfq3_moe_mv.metal");
pub const moe_decode = @embedFile("moe_decode.metal");
pub const prefill = @embedFile("prefill.metal");
