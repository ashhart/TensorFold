//! Myelin's exactness gate: what a candidate is fed, at which row counts it is checked, and what it may then serve.
const std = @import("std");

/// A lane projection candidate is checked at every row count from 1 to this (or its test rows) and serves no more.
pub const gate_rows: u32 = 64;
/// An open kernel is checked at one row (open_verify.zig), so it serves one-row dispatches only.
pub const open_rows: u32 = 1;

/// The row counts a candidate is checked at, 1 through this, and the most rows it may then serve.
pub fn checkedRows(test_rows: u32, capacity: u32) u32 {
    return @max(1, @min(@min(test_rows, capacity), gate_rows));
}

/// Whether an open kernel may replace main's at a dispatch of `rows` rows.
pub fn openServes(rows: u32) bool {
    return rows == open_rows;
}

/// A gate activation: BF16 of either sign with exponents from 2^-12 to 2^12, so an f32 sum of 64 depends on its order.
pub fn wideBf16(seed: *u64) u16 {
    seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
    const r: u32 = @truncate(seed.* >> 32);
    const exponent: u32 = 127 - 12 + r % 25;
    return @truncate(((r >> 31) << 15) | (exponent << 7) | ((r >> 8) & 0x7f));
}

pub fn bf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "a candidate serves only the rows it was checked at" {
    try std.testing.expectEqual(@as(u32, 16), checkedRows(16, 128));
    try std.testing.expectEqual(gate_rows, checkedRows(2048, 2048));
    try std.testing.expectEqual(@as(u32, 1), checkedRows(64, 1)); // compact_m1
    try std.testing.expectEqual(@as(u32, 1), checkedRows(0, 128));
    try std.testing.expect(openServes(1) and !openServes(2) and !openServes(16) and !openServes(0));
}

/// The gate's former activations: int8 / 256, whose 64-value sums are exact in f32 in any order.
fn int8Bf16(seed: *u64) u16 {
    seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
    const unit: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((seed.* >> 40) & 0xff)) - 128)) * (1.0 / 256.0);
    return @truncate(@as(u32, @bitCast(unit)) >> 16);
}

/// Of `groups` 64-value groups from `gen`, how many sum differently in f32 forward, backward and pairwise.
fn orderSensitive(gen: *const fn (*u64) u16, groups: usize) usize {
    var seed: u64 = 0x9e3779b97f4a7c15;
    var differ: usize = 0;
    for (0..groups) |_| {
        var v: [64]f32 = undefined;
        for (&v) |*x| x.* = bf16(gen(&seed));
        var fwd: f32 = 0;
        for (v) |x| fwd += x;
        var back: f32 = 0;
        var i: usize = 64;
        while (i > 0) : (i -= 1) back += v[i - 1];
        var width: usize = 64;
        while (width > 1) : (width /= 2) for (0..width / 2) |j| {
            v[j] = v[2 * j] + v[2 * j + 1];
        };
        if (fwd != back or fwd != v[0]) differ += 1;
    }
    return differ;
}

test "the gate's activations make a change of summation order visible; int8 / 256 hid it" {
    try std.testing.expectEqual(@as(usize, 0), orderSensitive(int8Bf16, 4096));
    try std.testing.expect(orderSensitive(wideBf16, 4096) > 4096 * 9 / 10);
    var seed: u64 = 1;
    for (0..4096) |_| {
        const x = bf16(wideBf16(&seed));
        try std.testing.expect(std.math.isFinite(x) and @abs(x) >= 0x1p-12 and @abs(x) < 0x1p13);
    }
}
