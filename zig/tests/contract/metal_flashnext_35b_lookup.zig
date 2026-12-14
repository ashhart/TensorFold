//! Exact words for the 35B 8b/g64 lookups: bf16(bf16(scale * code) + bias), compared byte for byte.
const std = @import("std");

/// f32 to bf16, round to nearest even; a NaN stays a quiet NaN of its sign.
pub fn round(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((u >> 16) | 0x40);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn widen(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn isNan(h: u16) bool {
    return h & 0x7f80 == 0x7f80 and h & 0x7f != 0;
}

/// One word: the f32 product is exact (8 by 8 bits), and f32 then bf16 on the sum is one rounding (24 >= 2 * 8 + 2).
pub fn word(code: u8, scale: u16, bias: u16) u16 {
    const product = round(widen(scale) * @as(f32, @floatFromInt(code)));
    return round(widen(product) + widen(bias));
}

/// A probe's tables: one code byte a value, a bf16 scale and bias per 64 values; ids index rows across all tables.
pub const Table = struct {
    ids: []const u32,
    codes: []const u8,
    scales: []const u16,
    biases: []const u16,
    dims: usize,
    /// embed: each token row is written to `copies` streams; PLE: one id per (row, head) output row
    copies: usize,
    ple: bool,
};

/// Null when all `count` words equal `word`'s (two NaNs match whatever their payloads), else what differs.
pub fn mismatch(t: Table, out: []const u8, count: usize) ?[]const u8 {
    if (out.len != 2 * count) return "the output is not one bf16 word per looked-up value";
    for (0..count) |i| {
        const row = i / t.dims;
        const d = i % t.dims;
        const id = t.ids[if (t.ple) row else row / t.copies];
        const sb = id * (t.dims / 64) + d / 64;
        const want = word(t.codes[id * t.dims + d], t.scales[sb], t.biases[sb]);
        const got = std.mem.readInt(u16, out[2 * i ..][0..2], .little);
        if (got != want and !(isNan(got) and isNan(want))) return "a word differs from bf16(bf16(scale * code) + bias)";
    }
    return null;
}
