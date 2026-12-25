//! The CUDA experts' clamped SwiGLU epilogue, from the shipped header, against the fminf/fmaxf clamps it had.
const std = @import("std");
const t = std.testing;
extern fn experts_swiglu_host(f32, f32, f32) c_int;
extern fn old_swiglu_host(f32, f32, f32) c_int;

const limits = [_]f32{ 0.5, 10.0, std.math.inf(f32) };

fn isNan(bits: c_int) !bool {
    try t.expect(bits >= 0);
    return bits & 0x7fff > 0x7f80;
}

test "experts SwiGLU: a NaN gate or up sum stays NaN, clamped or not" {
    const nan = std.math.nan(f32);
    for ([_][2]f32{ .{ nan, 1 }, .{ 1, nan }, .{ nan, nan }, .{ -nan, -3 }, .{ -20, nan } }) |p| {
        for (limits) |limit| {
            try t.expect(!try isNan(old_swiglu_host(p[0], p[1], limit)));
            try t.expect(try isNan(experts_swiglu_host(p[0], p[1], limit)));
        }
        try t.expect(try isNan(experts_swiglu_host(p[0], p[1], 0)));
    }
}

test "experts SwiGLU: every bf16 gate and up that is not NaN keeps the bits the fminf/fmaxf clamps gave" {
    const others = [_]f32{ -std.math.inf(f32), -30, -10, -2.5, -0.0, 0.0, 1, 10, 30, std.math.inf(f32) };
    for (limits) |limit| for (0..1 << 16) |bits| {
        const v: f32 = @bitCast(@as(u32, @intCast(bits)) << 16);
        if (std.math.isNan(v)) continue;
        for (others) |o| for ([_][2]f32{ .{ v, o }, .{ o, v } }) |p| {
            const want = old_swiglu_host(p[0], p[1], limit);
            const got = experts_swiglu_host(p[0], p[1], limit);
            if (try isNan(want)) try t.expect(try isNan(got)) else try t.expectEqual(want, got);
        };
    };
}
