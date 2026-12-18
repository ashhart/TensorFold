//! Embedded FlashNext TFQ3 Metal shader sources.
pub const common = "#include <metal_stdlib>\n#include \"../nax.h\"\nusing namespace metal;\n#define TF_PW_EXPERT_META FnPwExpertMeta\n#define TF_PW_V3_TABLES FnPwV3Tables\n" ++ @embedFile("../core/tfq3_common.metal") ++ "\n" ++ @embedFile("common.metal");
pub const moe_mv = "#define TF_PW_V3_TABLES FnPwV3Tables\n" ++ @embedFile("../core/tfq3_moe_mv.metal");
pub const moe_decode = @embedFile("moe_decode.metal");
pub const prefill = "#define TF_PW_V3_TABLES FnPwV3Tables\n" ++ @embedFile("../core/tfq3_prefill.metal") ++ "\n" ++ @embedFile("prefill.metal");
