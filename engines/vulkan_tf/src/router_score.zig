//! Router scores as sort keys, as mlx_tf's router_score.metal has them.
const std = @import("std");
const Builder = @import("spv.zig").Builder;

/// A NaN score's sort key: below any sigmoid or softmax plus its bias, above the routers' picked mark.
pub const nan_key: f32 = -1.0e38;

/// True for a NaN by its bits: a driver that keeps no NaNs may fold OpIsNan to false.
pub fn emitIsNan(b: *Builder, v: u32) u32 {
    return b.uGt(b.and32(b.bitcast(b.typeU32(), v), b.constU32(0x7FFFFFFF)), b.constU32(0x7F800000));
}

pub fn emitRouterScore(b: *Builder, v: u32) u32 {
    return b.select(b.typeF32(), emitIsNan(b, v), b.constF32(nan_key), v);
}

pub fn routerScore(v: f32) f32 {
    return if (std.math.isNan(v)) nan_key else v;
}
