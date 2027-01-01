//! Semi-AR drafter shader source: one BF16 library for the walk, dense and attention kernels.
const guard = @import("../threadgroup_source.zig");

/// The BF16 path in dependency order: token injector, conv, norms, projections, attention, top-16, selector, landing.
pub const semiar = guard.normalize(@embedFile("semiar_walk.metal") ++ @embedFile("semiar_dense.metal") ++ @embedFile("semiar_attention.metal"));
