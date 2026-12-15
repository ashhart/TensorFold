//! Integer-position FP64 phases with host trigonometric range reduction and one FP32 table store.
const std = @import("std");
pub const Pair = struct { cos: f32, sin: f32 };
pub fn inverse(theta: f64, dim: usize, pair: usize) !f64 {
    if (!std.math.isFinite(theta) or theta <= 0 or dim == 0 or dim % 2 != 0 or pair >= dim / 2) return error.BadRotaryPhase;
    return 1 / std.math.pow(f64, theta, @as(f64, @floatFromInt(pair * 2)) / @as(f64, @floatFromInt(dim)));
}
pub fn at(position: u64, frequency: f64) !Pair {
    @setFloatMode(.strict);
    if (position > (1 << 53) or !std.math.isFinite(frequency)) return error.BadRotaryPhase;
    const phase = @as(f64, @floatFromInt(position)) * frequency;
    if (!std.math.isFinite(phase)) return error.BadRotaryPhase;
    return .{ .cos = @floatCast(@cos(phase)), .sin = @floatCast(@sin(phase)) };
}
pub fn table(a: std.mem.Allocator, positions: usize, dim: usize, theta: f64) ![]f32 {
    if (positions == 0 or positions > std.math.maxInt(i32) or dim == 0 or dim > 512 or dim % 2 != 0) return error.BadRotaryPhase;
    const out = try a.alloc(f32, try std.math.mul(usize, positions, dim));
    errdefer a.free(out);
    for (0..dim / 2) |pair| {
        const frequency = try inverse(theta, dim, pair);
        for (0..positions) |position| {
            const value = try at(position, frequency);
            out[position * dim + pair * 2] = value.cos;
            out[position * dim + pair * 2 + 1] = value.sin;
        }
    }
    return out;
}
pub fn tableFrequencies(a: std.mem.Allocator, positions: usize, frequencies: []const f32, scale: f32) ![]f32 {
    @setFloatMode(.strict);
    if (positions == 0 or positions > std.math.maxInt(i32) or frequencies.len == 0 or frequencies.len > 256 or !std.math.isFinite(scale) or scale <= 0) return error.BadRotaryPhase;
    const dim = frequencies.len * 2;
    const out = try a.alloc(f32, try std.math.mul(usize, positions, dim));
    errdefer a.free(out);
    for (frequencies, 0..) |frequency, pair| for (0..positions) |position| {
        const value = try at(position, frequency);
        out[position * dim + pair * 2] = value.cos * scale;
        out[position * dim + pair * 2 + 1] = value.sin * scale;
    };
    return out;
}
pub fn tagged(a: std.mem.Allocator, positions: usize, frequencies: []const f32) ![]f32 {
    const words = try tableFrequencies(a, positions, frequencies, 1);
    defer a.free(words);
    const out = try a.alloc(f32, frequencies.len + words.len);
    @memset(out[0..frequencies.len], 0);
    out[0] = @bitCast(@as(u32, 0xffc0de01));
    @memcpy(out[frequencies.len..], words);
    return out;
}
pub const device = @import("rope_phase_device.zig").Tables(@This());
test "phase exact: integer long-context positions avoid FP32 phase rounding" {
    for ([_]u64{ 32768, 65535, 131071, 221183, 221184 }) |position| {
        var different: usize = 0;
        for (0..64) |pair| {
            const frequency = try inverse(1e7, 128, pair);
            const got = try at(position, frequency);
            const phase = @as(f64, @floatFromInt(position)) * frequency;
            try std.testing.expectEqual(@as(f32, @floatCast(@cos(phase))), got.cos);
            try std.testing.expectEqual(@as(f32, @floatCast(@sin(phase))), got.sin);
            const legacy: f32 = @as(f32, @floatFromInt(position)) * @as(f32, @floatCast(frequency));
            if (got.cos != @as(f32, @floatCast(@cos(@as(f64, legacy))))) different += 1;
        }
        try std.testing.expect(different > 32);
    }
    try std.testing.expectError(error.BadRotaryPhase, at((1 << 53) + 1, 1));
    try std.testing.expectError(error.BadRotaryPhase, at(1, std.math.nan(f64)));
    try std.testing.expectError(error.BadRotaryPhase, inverse(0, 128, 0));
}

test "phase exact: independent high-precision range-reduced fixture words" {
    const Case = struct { position: u64, frequency: f64, cos: u32, sin: u32 };
    const cases = [_]Case{
        .{ .position = 32768, .frequency = 1.0, .cos = 0x3ebef1b5, .sin = 0x3f6d87fe },
        .{ .position = 32768, .frequency = 0.5, .cos = 0xbf541ad1, .sin = 0xbf0f5821 },
        .{ .position = 32768, .frequency = 0.125, .cos = 0x3f4dd254, .sin = 0xbf183a75 },
        .{ .position = 32768, .frequency = 0.7773650302387758, .cos = 0x3f4998be, .sin = 0x3f1dc7e5 },
        .{ .position = 65535, .frequency = 1.0, .cos = 0x3e44f5d5, .sin = 0x3f7b3848 },
        .{ .position = 65535, .frequency = 0.5, .cos = 0x3f45a9c6, .sin = 0x3f22ae77 },
        .{ .position = 65535, .frequency = 0.125, .cos = 0x3e2f6b02, .sin = 0xbf7c373b },
        .{ .position = 65535, .frequency = 0.7773650302387758, .cos = 0x3f5a241a, .sin = 0x3f05fabd },
        .{ .position = 131071, .frequency = 1.0, .cos = 0xbf51675e, .sin = 0xbf13430a },
        .{ .position = 131071, .frequency = 0.5, .cos = 0xbe9a753e, .sin = 0x3f7412b7 },
        .{ .position = 131071, .frequency = 0.125, .cos = 0xbf64523d, .sin = 0xbee7903e },
        .{ .position = 131071, .frequency = 0.7773650302387758, .cos = 0xbe9b4883, .sin = 0x3f73f131 },
        .{ .position = 221183, .frequency = 1.0, .cos = 0xbf2c9f1e, .sin = 0x3f3d0b60 },
        .{ .position = 221183, .frequency = 0.5, .cos = 0x3ece9d72, .sin = 0x3f6a3ace },
        .{ .position = 221183, .frequency = 0.125, .cos = 0xbe91d821, .sin = 0x3f7564f1 },
        .{ .position = 221183, .frequency = 0.7773650302387758, .cos = 0x3f5869b3, .sin = 0x3f08c0d8 },
        .{ .position = 221184, .frequency = 1.0, .cos = 0xbf7c57de, .sin = 0xbe2c75a3 },
        .{ .position = 221184, .frequency = 0.5, .cos = 0xbdad1425, .sin = 0x3f7f158c },
        .{ .position = 221184, .frequency = 0.125, .cos = 0xbecde530, .sin = 0x3f6a635b },
        .{ .position = 221184, .frequency = 0.7773650302387758, .cos = 0x3e69540c, .sin = 0x3f794402 },
    };
    for (cases) |c| {
        const got = try at(c.position, c.frequency);
        try std.testing.expectEqual(c.cos, @as(u32, @bitCast(got.cos)));
        try std.testing.expectEqual(c.sin, @as(u32, @bitCast(got.sin)));
    }
}
