//! Order witnesses for bf16 rows: a reversed RMS sum flipped 28 of 22.1 M outputs (#7286), a cell flips its own.
const std = @import("std");

/// +big + 1 rounds back to +big in fp32 (a tie, to even), -big + 1 is exact: the +1 lives only if -big comes first.
pub const big: f32 = 0x1p24;

/// +big, +1, -big at offsets 0, stride, 2 stride (other terms 0): upward the chain sums to 0, downward to 1.
pub fn cell(comptime T: type, terms: []T, stride: usize, from: fn (f32) T) void {
    std.debug.assert(stride > 0 and terms.len > 2 * stride);
    terms[0] = from(big);
    terms[stride] = from(1);
    terms[2 * stride] = from(-big);
}

/// A planted order reversal: each `len`-long row reversed in place; paired operands reversed alike keep the math.
pub fn reverseRows(comptime T: type, xs: []T, len: usize) void {
    std.debug.assert(len > 0 and xs.len % len == 0);
    var at: usize = 0;
    while (at < xs.len) : (at += len) std.mem.reverse(T, xs[at..][0..len]);
}

fn same(x: f32) f32 {
    return x;
}

/// The fp32 sum of every stride-th term from `first`, upward or downward: one lane of a strided chain.
fn lane(t: []const f32, stride: usize, first: usize, down: bool) f32 {
    var s: f32 = 0;
    var k: usize = 0;
    const n = (t.len - first + stride - 1) / stride;
    while (k < n) : (k += 1) s += t[first + stride * (if (down) n - 1 - k else k)];
    return s;
}

test "a cell sums to 0 upward and 1 downward in one chain and in a strided lane" {
    var t: [96]f32 = @splat(0);
    cell(f32, &t, 1, same);
    try std.testing.expectEqual(@as(f32, 0), lane(&t, 1, 0, false));
    try std.testing.expectEqual(@as(f32, 1), lane(&t, 1, 0, true));
    @memset(&t, 0);
    cell(f32, &t, 32, same);
    try std.testing.expectEqual(@as(f32, 0), lane(&t, 32, 0, false));
    try std.testing.expectEqual(@as(f32, 1), lane(&t, 32, 0, true));
}

test "reversed rows put a cell in the last lane, summed downward from the row's end" {
    var t: [2 * 96]f32 = @splat(0);
    cell(f32, t[0..96], 32, same);
    cell(f32, t[96..], 32, same);
    reverseRows(f32, &t, 96);
    for (0..2) |r| {
        const row = t[r * 96 ..][0..96];
        try std.testing.expectEqual(@as(f32, 1), lane(row, 32, 31, false));
        for (0..31) |l| try std.testing.expectEqual(@as(f32, 0), lane(row, 32, l, false));
    }
}

test "random terms rarely show a reversed chain, the cell always does" {
    var prng = std.Random.DefaultPrng.init(0x7286);
    const r = prng.random();
    var t: [2304]f32 = undefined;
    var flips: usize = 0;
    const rows = 256;
    for (0..rows) |_| {
        for (&t) |*v| v.* = r.float(f32) * 2 - 1;
        const up: f32 = @floatCast(@as(f64, lane(&t, 32, 0, false)) * 0x1p-4);
        const down: f32 = @floatCast(@as(f64, lane(&t, 32, 0, true)) * 0x1p-4);
        if (toBf16(up) != toBf16(down)) flips += 1;
    }
    try std.testing.expect(flips < rows / 4);
    @memset(&t, 0);
    cell(f32, &t, 32, same);
    try std.testing.expect(toBf16(lane(&t, 32, 0, false)) != toBf16(lane(&t, 32, 0, true)));
}

fn toBf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}
