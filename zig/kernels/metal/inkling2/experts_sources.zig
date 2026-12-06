//! Inkling 2 Mini's M3 packed-weight expert kernels; activations stay BF16 throughout.
const guard = @import("../threadgroup_source.zig");
pub const experts = guard.normalize(@embedFile("experts.metal") ++ "\n" ++ @embedFile("experts_grouped.metal"));
/// The same products on simdgroup matrices, for GPUs without tensor units: after the decode helpers above.
pub const experts_mma = guard.normalize(experts ++ @embedFile("experts_mma.metal"));
/// Tensor-unit products use the current packed-weight decoders and the same grouped table layout.
pub const experts_units = guard.normalize(@embedFile("../nax.h") ++ experts ++ @embedFile("units.metal") ++ @embedFile("experts_units.metal"));
/// Mini EXLR8 job selection and activation, after the expert helpers so ink2_act is the one the other forms use.
pub const exlr8 = guard.normalize(experts ++ "\n#define INK2_EXLR8_FN inline\n#define INK2_EXLR8_CONST device const\n#define INK2_EXLR8_WRITE device\n" ++ @embedFile("exlr8_jobs.h") ++ @embedFile("exlr8.metal"));
