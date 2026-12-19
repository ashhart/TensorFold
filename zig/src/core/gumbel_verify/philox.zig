const std = @import("std");

pub fn block(counter: [4]u32, key: [2]u32) [4]u32 {
    var c = counter;
    var k = key;
    for (0..10) |_| {
        const a = @as(u64, c[0]) * 0xd2511f53;
        const b = @as(u64, c[2]) * 0xcd9e8d57;
        c = .{ @as(u32, @truncate(b >> 32)) ^ c[1] ^ k[0], @truncate(b), @as(u32, @truncate(a >> 32)) ^ c[3] ^ k[1], @truncate(a) };
        k[0] +%= 0x9e3779b9;
        k[1] +%= 0xbb67ae85;
    }
    return c;
}

pub fn bits(seed: u64, position: u64, token: u64) u64 {
    const c = block(.{ @truncate(token), @truncate(token >> 32), @truncate(position), @truncate(position >> 32) }, .{ @truncate(seed), @truncate(seed >> 32) });
    return (@as(u64, c[0]) << 32) | c[1];
}

/// The 2^52 equally likely midpoints are exact odd multiples of 2^-53; neither endpoint is reachable.
pub fn uniform52(raw: u64) f64 {
    @setFloatMode(.strict);
    return @as(f64, @floatFromInt(raw >> 12)) * 0x1p-52 + 0x1p-53;
}

/// Fixed reduction and series avoid target-specific libm lowering; this is not a correctly rounded libm API.
pub fn log(x: f64) f64 {
    @setFloatMode(.strict);
    if (!(x > 0) or !std.math.isFinite(x)) return std.math.nan(f64);
    var value = x;
    var adjustment: i32 = 0;
    if (value < 0x1p-1022) {
        value *= 0x1p54;
        adjustment = -54;
    }
    const raw: u64 = @bitCast(value);
    var exponent = @as(i32, @intCast((raw >> 52) & 0x7ff)) - 1023 + adjustment;
    var m: f64 = @bitCast((raw & 0x000fffffffffffff) | 0x3ff0000000000000);
    if (m > 0x1.6a09e667f3bcdp0) {
        m *= 0.5;
        exponent += 1;
    }
    const t = (m - 1) / (m + 1);
    const square = t * t;
    var term = t;
    var sum = t;
    for (1..40) |i| {
        term *= square;
        sum += term / @as(f64, @floatFromInt(2 * i + 1));
    }
    return @as(f64, @floatFromInt(exponent)) * 0x1.62e42fefa39efp-1 + 2 * sum;
}

/// Deterministic binary64 exp for nonpositive softmax differences, including gradual underflow.
pub fn expNegative(x: f64) f64 {
    @setFloatMode(.strict);
    if (x == -std.math.inf(f64) or x < -746) return 0;
    if (!std.math.isFinite(x) or x > 0) return std.math.nan(f64);
    const n: u32 = @intFromFloat(@floor(-x / 0x1.62e42fefa39efp-1));
    const r = x + @as(f64, @floatFromInt(n)) * 0x1.62e42fefa39efp-1;
    var term: f64 = 1;
    var sum: f64 = 1;
    for (1..32) |i| {
        term *= r / @as(f64, @floatFromInt(i));
        sum += term;
    }
    if (n <= 1022) {
        const scale: f64 = @bitCast(@as(u64, 1023 - n) << 52);
        return sum * scale;
    }
    const scale: f64 = @bitCast(@as(u64, 2045 - n) << 52);
    return (sum * scale) * 0x1p-1022;
}

pub fn gumbelFromBits(raw: u64) f64 {
    @setFloatMode(.strict);
    return -log(-log(uniform52(raw)));
}

pub fn gumbel(seed: u64, position: u64, token: u64) f64 {
    return gumbelFromBits(bits(seed, position, token));
}
