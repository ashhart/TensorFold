//! Inkling 2 DFlash2 drafter shaders.

pub const dflash2 = @embedFile("../core/df_norm.metal") ++ "\n" ++ @embedFile("dflash2.metal") ++ "\n" ++ @embedFile("dflash2_fast.metal") ++ "\n" ++ @embedFile("dflash2_quant.metal");
