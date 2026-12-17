//! Scalar models of the existing projection schedule and the fused router's cooperative schedule.
const r = @import("metal_fused_router.zig");

fn sum32(input: [32]f32) f32 {
    var lanes = input;
    var offset: usize = 16;
    while (offset != 0) : (offset >>= 1) {
        const old = lanes;
        for (0..32) |i| lanes[i] = old[i] + old[i ^ offset];
    }
    return lanes[0];
}

/// Mirrors bf16_proj.metal: 128 K-split threads for K >= 1024, otherwise one GEMV SIMD group.
pub fn unfused(x: []const u16, w: []const u16) f32 {
    const groups: usize = if (x.len >= 1024) 4 else 1;
    var partial: [4]f32 = @splat(0);
    for (0..groups) |sg| {
        var lanes: [32]f32 = @splat(0);
        for (0..32) |lane| {
            var i = 8 * (sg * 32 + lane);
            while (i < x.len) : (i += groups * 256) lanes[lane] += r.dot8(x[i..][0..8], w[i..][0..8]);
        }
        partial[sg] = sum32(lanes);
    }
    return if (groups == 4) ((partial[0] + partial[1]) + partial[2]) + partial[3] else partial[0];
}

/// Mirrors the shader's chunk-first traversal with independent lane accumulators and shared partials.
pub fn fused(x: []const u16, w: []const u16) f32 {
    const threads: usize = if (x.len >= 1024) 128 else 32;
    var acc: [128]f32 = @splat(0);
    for (0..x.len / 8) |v| acc[v % threads] += r.dot8(x[v * 8 ..][0..8], w[v * 8 ..][0..8]);
    var partial: [4]f32 = @splat(0);
    for (0..threads / 32) |sg| partial[sg] = sum32(acc[sg * 32 ..][0..32].*);
    return if (threads == 128) ((partial[0] + partial[1]) + partial[2]) + partial[3] else partial[0];
}
