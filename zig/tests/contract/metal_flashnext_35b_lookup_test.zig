//! The 35B lookup oracle against integer rationals, and the one-bit control the old float64 allowance admitted.
const std = @import("std");
const contract = @import("contract");
const lk = @import("metal_flashnext_35b_lookup.zig");
const er = @import("metal_flashnext_35b_err.zig");
const t = std.testing;
const E = er.E;

/// A finite value m * 2^e.
const Exact = struct { m: i128, e: i32 };

fn exact(h: u16) Exact {
    const field: i32 = (h >> 7) & 0xff;
    const m: i128 = if (field == 0) h & 0x7f else (h & 0x7f) | 0x80;
    return .{ .m = if (h & 0x8000 != 0) -m else m, .e = @as(i32, @max(field, 1)) - 134 };
}

/// m * 2^e to bf16 by integer round to nearest even, for normal results (asserted).
fn toWord(x: Exact) u16 {
    if (x.m == 0) return 0;
    var m: u128 = @abs(x.m);
    var e = x.e;
    const bits: i32 = 128 - @as(i32, @clz(m));
    if (bits > 8) {
        const drop: u7 = @intCast(bits - 8);
        const rest = m & ((@as(u128, 1) << drop) - 1);
        const half = @as(u128, 1) << (drop - 1);
        m >>= drop;
        e += drop;
        if (rest > half or (rest == half and m & 1 == 1)) m += 1;
        if (m == 256) {
            m = 128;
            e += 1;
        }
    } else {
        const up: u7 = @intCast(8 - bits);
        m <<= up;
        e -= up;
    }
    const field = e + 134;
    std.debug.assert(field >= 1 and field <= 254);
    const sign: u16 = if (x.m < 0) 0x8000 else 0;
    return sign | @as(u16, @intCast(field)) << 7 | @as(u16, @intCast(m & 0x7f));
}

fn add(a: Exact, b: Exact) Exact {
    if (a.m == 0) return b;
    if (b.m == 0) return a;
    const e = @min(a.e, b.e);
    return .{ .m = (a.m << @intCast(a.e - e)) + (b.m << @intCast(b.e - e)), .e = e };
}

fn reference(code: u8, scale: u16, bias: u16) u16 {
    const s = exact(scale);
    const product = toWord(.{ .m = s.m * code, .e = s.e });
    return toWord(add(exact(product), exact(bias)));
}

test "Flash Next 35B lookup: words equal hand-derived rationals at ties, cancellation and the inner rounding" {
    const cases = [_]struct { u8, u16, u16, u16 }{
        .{ 64, 0x3c80, 0x0000, 0x3f80 }, // 64 / 64 = 1
        .{ 3, 0x3f81, 0x0000, 0x4042 }, // 387 / 128 ties up to even
        .{ 3, 0x3f83, 0x0000, 0x4044 }, // 393 / 128 ties down to even
        .{ 3, 0xbf81, 0x0000, 0xc042 }, // a negative tie
        .{ 1, 0x4380, 0x3f80, 0x4380 }, // 256 + 1 ties down
        .{ 1, 0x4380, 0x4040, 0x4382 }, // 256 + 3 ties up
        .{ 3, 0x3f80, 0xc040, 0x0000 }, // 3 - 3 is +0
        .{ 255, 0x3f80, 0xc37f, 0x0000 }, // 255 - 255 is +0
        .{ 255, 0x3c00, 0xbe7f, 0x3fdf }, // partial cancellation
        .{ 3, 0x3f83, 0x3c00, 0x4044 }, // one rounding of 3 s + b would give 0x4045
        .{ 0, 0x3c80, 0xbdcd, 0xbdcd }, // code 0 leaves the bias
    };
    for (cases) |x| {
        try t.expectEqual(x[3], lk.word(x[0], x[1], x[2]));
        try t.expectEqual(x[3], reference(x[0], x[1], x[2]));
    }
}

test "Flash Next 35B lookup: every code over probe-range scales and biases equals the integer reference" {
    const scales = [_]u16{ 0x3a83, 0x3b03, 0x3c80, 0x3c23, 0x3ca4, 0x3cac, 0x3f81, 0xbc80, 0xbb83 };
    const biases = [_]u16{ 0x0000, 0x8000, 0x3dcd, 0xbdcd, 0xbe1a, 0x3a00, 0xbf80, 0x3c00, 0xbc81 };
    var n: usize = 0;
    for (scales) |s| for (biases) |b| for (0..256) |code| {
        const want = reference(@intCast(code), s, b);
        const got = lk.word(@intCast(code), s, b);
        // both zeros: a sum to zero is +0 under round to nearest; the integer form keeps no sign
        if (want == 0 and got & 0x7fff == 0) continue;
        try t.expectEqual(want, got);
        n += 1;
    };
    try t.expect(n > 20000);
}

fn words(comptime n: usize, values: [n]u16) [2 * n]u8 {
    var out: [2 * n]u8 = undefined;
    for (values, 0..) |v, i| std.mem.writeInt(u16, out[2 * i ..][0..2], v, .little);
    return out;
}

test "Flash Next 35B lookup: the one-bit control passed the old float64 allowance and fails the exact check" {
    // the old reference and allowance, as Lookup.reference wrote them
    const old = E.bits(0x3c80).mul(E.of(64)).bf().add(E.bits(0)).bf();
    const adjacent = contract.spec.fromBf16(0x3f81);
    try t.expectEqual(@as(f64, 1), old.v);
    try t.expect(@abs(adjacent - old.v) <= old.e);
    var codes: [64]u8 = @splat(64);
    const table: lk.Table = .{ .ids = &.{0}, .codes = &codes, .scales = &.{0x3c80}, .biases = &.{0}, .dims = 64, .copies = 1, .ple = false };
    var out: [64]u16 = @splat(0x3f80);
    try t.expect(lk.mismatch(table, &words(64, out), 64) == null);
    out[17] = 0x3f81;
    try t.expect(lk.mismatch(table, &words(64, out), 64) != null);
    codes[5] = 63;
    try t.expect(lk.mismatch(table, &words(64, @splat(0x3f80)), 64) != null);
}

test "Flash Next 35B lookup: rows and heads index their own table rows, and only NaN payloads may differ" {
    // PLE: 2 output rows of 128 dims over 3 table rows; embed: two token rows, each copied to 2 streams
    var codes: [3 * 128]u8 = undefined;
    for (&codes, 0..) |*q, i| q.* = @truncate(i * 37 + 11);
    const scales = [_]u16{ 0x3c80, 0x3c23, 0x3ca4, 0x3b03, 0x7fc0, 0x3c80 };
    const biases = [_]u16{ 0x3dcd, 0xbe1a, 0x0000, 0x7f80, 0xbdcd, 0x3a00 };
    const ple: lk.Table = .{ .ids = &.{ 2, 1 }, .codes = &codes, .scales = &scales, .biases = &biases, .dims = 128, .copies = 16, .ple = true };
    var out: [256]u16 = undefined;
    for (&out, 0..) |*w, i| {
        const id: usize = if (i < 128) 2 else 1;
        const d = i % 128;
        const g = id * 2 + d / 64;
        // table row 2's first group has a NaN scale and row 1's second group an infinite bias
        w.* = if (g == 4) 0x7fc0 else if (g == 3) 0x7f80 else reference(codes[id * 128 + d], scales[g], biases[g]);
    }
    try t.expect(lk.mismatch(ple, &words(256, out), 256) == null);
    out[3] = 0x7fc1; // a NaN with another payload where the scale is NaN
    try t.expect(lk.mismatch(ple, &words(256, out), 256) == null);
    out[3] = 0x7f80; // infinity where the scale is NaN
    try t.expect(lk.mismatch(ple, &words(256, out), 256) != null);
    out[3] = 0x7fc0;
    out[150] ^= 1;
    try t.expect(lk.mismatch(ple, &words(256, out), 256) != null);
    out[150] ^= 1;
    const swapped: lk.Table = .{ .ids = &.{ 1, 2 }, .codes = &codes, .scales = &scales, .biases = &biases, .dims = 128, .copies = 16, .ple = true };
    try t.expect(lk.mismatch(swapped, &words(256, out), 256) != null);
    const embed: lk.Table = .{ .ids = &.{ 2, 1 }, .codes = &codes, .scales = &scales, .biases = &biases, .dims = 128, .copies = 2, .ple = false };
    var copied: [512]u16 = undefined;
    for (0..4) |k| @memcpy(copied[k * 128 ..][0..128], out[k / 2 * 128 ..][0..128]);
    try t.expect(lk.mismatch(embed, &words(512, copied), 512) == null);
    try t.expect(lk.mismatch(embed, &words(511, copied[0..511].*), 512) != null);
}
