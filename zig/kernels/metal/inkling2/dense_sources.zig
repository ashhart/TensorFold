//! Inkling 2 Mini's multi-row bf16 prompt projections: simdgroup matrices (pre-M5) and register-tiled (M5+).
const guard = @import("../threadgroup_source.zig");
pub const dense_mma = guard.normalize(@embedFile("dense_mma.metal"));
// Visit projections reuse the core helper verbatim; keeping them in dense_tiled preserves source routing.
pub const dense_tiled = guard.normalize(@embedFile("../core/bf16_matvec.metal") ++ @embedFile("dense_tiled.metal") ++ @embedFile("visit_dense.metal"));
