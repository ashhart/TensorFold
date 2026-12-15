//! Clef-2's FP32 exponential for host and Metal softmax.
const std = @import("std");

pub const metal = @embedFile("clef_exp.metal");

// Read the integer coefficients once at compile time so the host and shader cannot drift apart.
const coeff: [64][3]i32 = blk: {
    @setEvalBranchQuota(100000);
    const marker = "clef_ex2_coeff[64][3] = {";
    const start = (std.mem.indexOf(u8, metal, marker) orelse @compileError("missing EX2 table")) + marker.len;
    const end = std.mem.indexOf(u8, metal[start..], "};") orelse @compileError("unterminated EX2 table");
    var it = std.mem.tokenizeAny(u8, metal[start..][0..end], " \t\r\n{},");
    var rows: [64][3]i32 = undefined;
    for (&rows) |*row| {
        for (row) |*v| {
            const token = it.next() orelse @compileError("short EX2 table");
            v.* = std.fmt.parseInt(i32, token, 10) catch @compileError("invalid EX2 coefficient");
        }
    }
    if (it.next() != null) @compileError("long EX2 table");
    break :blk rows;
};

fn fp(bits: u32) f32 {
    return @bitCast(bits);
}

fn ex2(arg: f32) f32 {
    @setFloatMode(.strict);
    if (arg >= 128) return std.math.inf(f32);
    if (arg < -150) return 0;
    if (std.math.isNan(arg)) return arg;
    const subnormal = arg < -126;
    const x = if (subnormal) arg * 0.5 else arg;
    const scaled: i32 = @intFromFloat(x * 0x1p23);
    const fixed = scaled - @as(i32, @intFromBool(scaled < 0 and (scaled & 0x7fffff) != 0));
    const a, const b, const c = coeff[@intCast((fixed >> 17) & 63)];
    const t = (fixed & 0x1ffff) - 65536;
    var sq = (t >> 9) * (t >> 9);
    inline for (2..9) |d| sq += 2 * ((t >> d) & 1) * (t >> (18 - d));
    const z = 2 * (sq - ((t >> 9) & 1) - ((t >> 1) & 1)) - (t & 1);
    const low = (a & 3) * 32768 + b * (t & 255) + c * z + 57224;
    const mantissa = (a >> 2) + ((b * (t >> 8) + (low >> 8)) >> 9);
    const exponent: u32 = @intCast((fixed >> 23) + 127);
    const value = fp((exponent << 23) +% @as(u32, @bitCast(mantissa)));
    return if (subnormal) value * value else value;
}

pub fn expf(x: f32) f32 {
    @setFloatMode(.strict);
    if (std.math.isNan(x)) return x;
    const y = std.math.clamp(@mulAdd(f32, x, fp(0x3bbb989d), 0.5), 0, 1);
    const whole = @floor(y * 252);
    const rounded_up = @mulAdd(f32, y, 252, -whole) < 0;
    const e = whole - @as(f32, if (rounded_up) 127 else 126);
    const z = @mulAdd(f32, x, fp(0x32a57060), @mulAdd(f32, x, fp(0x3fb8aa3b), -e));
    return ex2(z) * fp(@as(u32, @intFromFloat(e + 127)) << 23);
}

test "Clef-2 host exponential matches the Metal kernel across all 64 intervals" {
    var hash: u64 = 0;
    for (0..65536) |i| {
        const x = (@as(f32, @floatFromInt(i)) - 32768) / 1024;
        hash = hash *% 31 +% @as(u32, @bitCast(expf(x)));
    }
    try std.testing.expectEqual(@as(u64, 0x08f4531d74562690), hash);
    try std.testing.expectEqual(@as(f32, 1), expf(0));
    try std.testing.expectEqual(@as(f32, 0), expf(-std.math.inf(f32)));
    try std.testing.expectEqual(std.math.inf(f32), expf(std.math.inf(f32)));
    try std.testing.expect(std.math.isNan(expf(std.math.nan(f32))));
}
