//! Kolibri-1's RoPE tables (moved out of forward.zig, unchanged).
const std = @import("std");
const cuda = @import("cuda");
const Model = @import("forward.zig").Model;

/// RoPE tables: angle p / theta^(2j / D) in float64, cos and sin rounded to fp32, the halves repeated (neox).
pub fn tables(m: *Model, s: cuda.Stream) !void {
    const dh = m.c.head_dim;
    if (m.planned != null) {
        m.cos = try m.alloc(m.context * dh * 4);
        m.sin = try m.alloc(m.context * dh * 4);
        return;
    }
    const cos = try m.gpa.alloc(f32, m.context * dh);
    defer m.gpa.free(cos);
    const sin = try m.gpa.alloc(f32, m.context * dh);
    defer m.gpa.free(sin);
    const theta: f64 = m.c.rope_theta;
    for (0..m.context) |p| for (0..dh / 2) |j| {
        const frac = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(dh));
        const ang = @as(f64, @floatFromInt(p)) / std.math.pow(f64, theta, frac);
        for ([_]usize{ j, j + dh / 2 }) |col| {
            cos[p * dh + col] = @floatCast(@cos(ang));
            sin[p * dh + col] = @floatCast(@sin(ang));
        }
    };
    m.cos = try m.alloc(cos.len * 4);
    m.sin = try m.alloc(sin.len * 4);
    try m.upload(s, m.cos, std.mem.sliceAsBytes(cos));
    try m.upload(s, m.sin, std.mem.sliceAsBytes(sin));
    try s.synchronize(); // the host tables are freed on return
}
