//! GLM's and Ling's CUDA SwiGLU from the shipped header against the fminf/fmaxf clamps GLM's order had.
const std = @import("std");
const t = std.testing;
extern fn glm_swiglu_host(c_int, f32, f32, f32) f32;
extern fn old_glm_swiglu_host(f32, f32, f32) f32;

const inf = std.math.inf(f32);
// Positive, infinite, zero and negative limits: the fix may change no bit at any of them.
const limits = [_]f32{ 0.5, 10.0, inf, 0.0, -0.0, -1.0 };

fn bits(x: f32) u32 {
    return @bitCast(x);
}

test "GLM SwiGLU: a NaN gate or up stays NaN in both clamp orders, where fminf/fmaxf returned a number" {
    const nan = std.math.nan(f32);
    var hidden: usize = 0; // pairs the old clamps turned into a number
    for ([_][2]f32{ .{ nan, 1 }, .{ 1, nan }, .{ nan, nan }, .{ -nan, -3 }, .{ -20, nan }, .{ nan, 0 } }) |p| {
        for (limits) |limit| {
            hidden += @intFromBool(!std.math.isNan(old_glm_swiglu_host(p[0], p[1], limit)));
            try t.expect(std.math.isNan(glm_swiglu_host(0, p[0], p[1], limit)));
            try t.expect(std.math.isNan(glm_swiglu_host(1, p[0], p[1], limit)));
        }
    }
    try t.expect(hidden > 0);
}

test "GLM SwiGLU: every bf16 gate and up that is not NaN keeps the bits the fminf/fmaxf clamps gave, at every limit" {
    const others = [_]f32{ -inf, -30, -10, -2.5, -0.0, 0.0, 1, 10, 30, inf };
    for (limits) |limit| for (0..1 << 16) |b| {
        const v: f32 = @bitCast(@as(u32, @intCast(b)) << 16);
        if (std.math.isNan(v)) continue;
        for (others) |o| for ([_][2]f32{ .{ v, o }, .{ o, v } }) |p| {
            const want = old_glm_swiglu_host(p[0], p[1], limit);
            const got = glm_swiglu_host(0, p[0], p[1], limit);
            if (std.math.isNan(want)) try t.expect(std.math.isNan(got)) else try t.expectEqual(bits(want), bits(got));
        };
    };
}
