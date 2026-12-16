//! SealKV block-mean KV compression (arXiv:2612.02036, Phase 1): a completed block stores one per-channel mean.
const std = @import("std");
const bf16_round = @import("bf16_round.zig");

/// Phase 1 codes residuals in exactly 4 bits and per-channel means in exactly 8 bits; other widths are refused.
pub const residual_bits: u5 = 4;
pub const mean_code_bits: u5 = 8;
/// The widest channel count one block seals: the per-channel mean buffers live on the stack.
pub const max_dim: u32 = 4096;
const bf16_max: f32 = 0x1.FEp127;
const mean_levels: f32 = 255;
const mean_zero: u8 = 128;

pub const Config = struct {
    dim: u32,
    block: u32 = 64,
    sink: u32 = 4,
    window: u32 = 32,
    bits: u5 = residual_bits,
    mean_bits: u5 = mean_code_bits,
};

pub const Error = error{
    UnsupportedBits,
    UnsupportedMeanBits,
    ZeroDim,
    DimTooLarge,
    ZeroBlock,
    SizeOverflow,
    RowsLengthMismatch,
    OutputTooShort,
    RecordTooShort,
    NonFiniteInput,
    InvalidScale,
    NonZeroPadding,
};

/// A frame's regions for `pos` positions: sink and the open tail stay bf16; only completed middle blocks seal.
pub const Plan = struct {
    sink: u32,
    sealed: u32,
    open: u32,
    window: u32,
};

pub fn plan(cfg: Config, pos: u32) Error!Plan {
    if (cfg.block == 0) return error.ZeroBlock;
    const live = std.math.add(u32, cfg.sink, cfg.window) catch return error.SizeOverflow;
    const sealed = if (pos <= live) 0 else (pos - live) / cfg.block * cfg.block;
    const sink = @min(pos, cfg.sink);
    const tail = pos - sink - sealed;
    const window = @min(tail, cfg.window);
    return .{ .sink = sink, .sealed = sealed, .open = tail - window, .window = window };
}

/// Refuses any configuration outside the fixed Phase 1 domain before a caller touches its buffers.
pub fn check(cfg: Config) Error!void {
    if (cfg.bits != residual_bits) return error.UnsupportedBits;
    if (cfg.mean_bits != mean_code_bits) return error.UnsupportedMeanBits;
    if (cfg.dim == 0) return error.ZeroDim;
    if (cfg.dim > max_dim) return error.DimTooLarge;
    if (cfg.block == 0) return error.ZeroBlock;
}

fn codesBytes(dim: u32) usize {
    return (@as(usize, dim) + 1) / 2;
}

/// Bytes of one sealed block in `T`: a scale and `dim` mean codes, then `block` records of a scale and packed nibbles.
pub fn blockBytesIn(comptime T: type, cfg: Config) Error!T {
    try check(cfg);
    const record = std.math.cast(T, 2 + codesBytes(cfg.dim)) orelse return error.SizeOverflow;
    const records = std.math.mul(T, std.math.cast(T, cfg.block) orelse return error.SizeOverflow, record) catch return error.SizeOverflow;
    const mean = std.math.cast(T, 2 + @as(usize, cfg.dim)) orelse return error.SizeOverflow;
    return std.math.add(T, mean, records) catch return error.SizeOverflow;
}

/// Bytes of one sealed block: a mean record then `block` per-token records.
pub fn blockBytes(cfg: Config) Error!usize {
    return blockBytesIn(usize, cfg);
}

/// `block * dim`, the bf16 element count of one block.
pub fn blockElements(cfg: Config) Error!usize {
    try check(cfg);
    return std.math.mul(usize, cfg.block, cfg.dim) catch return error.SizeOverflow;
}

/// A non-negative finite scale's bf16 bits, clamped so a finite extreme never rounds to infinity.
fn scaleBits(v: f64) u16 {
    return bf16_round.bits(@floatCast(@min(v, bf16_max)));
}

fn meanCode(mu: f32, stored: f32) u8 {
    if (stored == 0) return mean_zero;
    const u = @round((@as(f64, mu) / stored + 1) * 0.5 * mean_levels);
    return @intFromFloat(std.math.clamp(u, 0, @as(f64, mean_levels)));
}

fn meanValue(stored: f32, code: u8) f32 {
    return stored * (@as(f32, @floatFromInt(code)) * 2 / mean_levels - 1);
}

/// A residual's 4-bit two's-complement code in -7..7; a zero scale codes 0.
fn nib(residual: f64, s: f32) u8 {
    if (s == 0) return 0;
    const q: i8 = @intFromFloat(std.math.clamp(@round(residual / s * 7), -7, 7));
    return @as(u8, @bitCast(q)) & 0xf;
}

/// Per-channel means of `rows` ([block][dim] bf16), then the sealed record into `out`; every check precedes any write.
pub fn sealBlock(cfg: Config, rows: []const u16, out: []u8) Error!usize {
    const bytes = try blockBytes(cfg);
    if (rows.len != try blockElements(cfg)) return error.RowsLengthMismatch;
    if (out.len < bytes) return error.OutputTooShort;
    for (rows) |h| if (!std.math.isFinite(bf16_round.value(h))) return error.NonFiniteInput;

    const dim: usize = cfg.dim;
    var sum: [max_dim]f64 = undefined;
    @memset(sum[0..dim], 0);
    for (0..cfg.block) |t| {
        for (sum[0..dim], rows[t * dim ..][0..dim]) |*acc, h| acc.* += bf16_round.value(h);
    }
    var mu: [max_dim]f32 = undefined;
    var absmax: f64 = 0;
    for (mu[0..dim], sum[0..dim]) |*m, acc| {
        const mean = acc / @as(f64, @floatFromInt(cfg.block));
        absmax = @max(absmax, @abs(mean));
        m.* = @floatCast(mean);
    }
    const scale = scaleBits(absmax);
    std.mem.writeInt(u16, out[0..2], scale, .little);
    const stored = bf16_round.value(scale);
    for (mu[0..dim], out[2..][0..dim]) |*m, *code| {
        code.* = meanCode(m.*, stored);
        m.* = meanValue(stored, code.*);
    }

    var at: usize = 2 + dim;
    for (0..cfg.block) |t| {
        const row = rows[t * dim ..][0..dim];
        var rmax: f64 = 0;
        for (row, mu[0..dim]) |h, m| rmax = @max(rmax, @abs(@as(f64, bf16_round.value(h)) - m));
        const s_bits = scaleBits(rmax);
        std.mem.writeInt(u16, out[at..][0..2], s_bits, .little);
        const s = bf16_round.value(s_bits);
        const codes = out[at + 2 ..][0..codesBytes(cfg.dim)];
        for (codes, 0..) |*byte, i| {
            const lo = nib(@as(f64, bf16_round.value(row[2 * i])) - mu[2 * i], s);
            const hi = if (2 * i + 1 < dim) nib(@as(f64, bf16_round.value(row[2 * i + 1])) - mu[2 * i + 1], s) else 0;
            byte.* = hi << 4 | lo;
        }
        at += 2 + codes.len;
    }
    return at;
}

/// A stored bf16 scale, admitted only when finite and non-negative, as `sealBlock` writes it.
fn storedScale(bits: u16) Error!f32 {
    const v = bf16_round.value(bits);
    if (!std.math.isFinite(v) or v < 0) return error.InvalidScale;
    return v;
}

fn residualValue(code: u4) f32 {
    const q: i8 = @as(i4, @bitCast(code));
    return @as(f32, @floatFromInt(q)) / 7;
}

/// Inverse of `sealBlock`; the whole record is checked before `out_rows` is written, and a refusal leaves it untouched.
pub fn unsealBlock(cfg: Config, rec: []const u8, out_rows: []u16) Error!void {
    const bytes = try blockBytes(cfg);
    if (out_rows.len != try blockElements(cfg)) return error.RowsLengthMismatch;
    if (rec.len < bytes) return error.RecordTooShort;
    const dim: usize = cfg.dim;
    const stride = 2 + codesBytes(cfg.dim);
    const stored = try storedScale(std.mem.readInt(u16, rec[0..2], .little));
    for (0..cfg.block) |t| {
        const at = 2 + dim + t * stride;
        _ = try storedScale(std.mem.readInt(u16, rec[at..][0..2], .little));
        if (dim % 2 == 1 and rec[at + stride - 1] >> 4 != 0) return error.NonZeroPadding;
    }

    var mu: [max_dim]f32 = undefined;
    for (mu[0..dim], rec[2..][0..dim]) |*m, code| m.* = meanValue(stored, code);
    for (0..cfg.block) |t| {
        const at = 2 + dim + t * stride;
        const s = bf16_round.value(std.mem.readInt(u16, rec[at..][0..2], .little));
        for (out_rows[t * dim ..][0..dim], mu[0..dim], 0..) |*o, m, d| {
            const byte = rec[at + 2 + d / 2];
            const code: u4 = @truncate(if (d % 2 == 0) byte else byte >> 4);
            const y = std.math.clamp(residualValue(code) * s + m, -bf16_max, bf16_max);
            o.* = bf16_round.bits(bf16_round.round32(y));
        }
    }
}

/// Frobenius reconstruction error of `got` against `want`, both [n] bf16.
pub fn froErr(want: []const u16, got: []const u16) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (want, got) |w, g| {
        const d = @as(f64, bf16_round.value(w)) - bf16_round.value(g);
        num += d * d;
        const a: f64 = bf16_round.value(w);
        den += a * a;
    }
    return if (den == 0) num else @sqrt(num / den);
}

const testing = std.testing;
const nan_bits: u16 = 0x7fc0;
const inf_bits: u16 = 0x7f80;

test "seal: offset-heavy block reconstructs far under plain per-token coding" {
    const cfg: Config = .{ .dim = 64, .block = 16 };
    var rng = std.Random.DefaultPrng.init(0x5ea1);
    const r = rng.random();
    var offset: [64]f32 = undefined;
    for (&offset) |*o| o.* = r.floatNorm(f32) * 1.5;
    var rows: [16 * 64]u16 = undefined;
    for (0..16) |t| for (0..64) |d| {
        rows[t * 64 + d] = bf16_round.bits(offset[d] + r.floatNorm(f32) * 0.02);
    };
    var rec: [16 * 64]u8 = undefined;
    const n = try sealBlock(cfg, &rows, &rec);
    try testing.expectEqual(try blockBytes(cfg), n);
    var back: [16 * 64]u16 = undefined;
    try unsealBlock(cfg, rec[0..n], &back);
    const sealed_err = froErr(&rows, &back);
    var plain: [16 * 64]u16 = undefined;
    for (0..16) |t| {
        var amax: f32 = 0;
        for (0..64) |d| amax = @max(amax, @abs(bf16_round.value(rows[t * 64 + d])));
        for (0..64) |d| {
            const q: i8 = @intFromFloat(@round(bf16_round.value(rows[t * 64 + d]) / amax * 7));
            plain[t * 64 + d] = bf16_round.bits(bf16_round.round32(@as(f32, @floatFromInt(std.math.clamp(q, -7, 7))) / 7 * amax));
        }
    }
    const plain_err = froErr(&rows, &plain);
    try testing.expect(sealed_err < plain_err * 0.1);
    try testing.expect(sealed_err < 0.02);
}

test "seal: deterministic bytes" {
    const cfg: Config = .{ .dim = 32, .block = 8 };
    var rows: [8 * 32]u16 = undefined;
    @memset(&rows, bf16_round.bits(0.25));
    var a: [8 * 32]u8 = undefined;
    var b: [8 * 32]u8 = undefined;
    const n = try sealBlock(cfg, &rows, &a);
    try testing.expectEqual(n, try sealBlock(cfg, &rows, &b));
    try testing.expectEqualSlices(u8, a[0..n], b[0..n]);
    var back: [8 * 32]u16 = undefined;
    try unsealBlock(cfg, a[0..n], &back);
    try testing.expect(froErr(&rows, &back) < 0.05);
}

test "seal: a real all-zero block codes and decodes exact zeros" {
    const cfg: Config = .{ .dim = 6, .block = 4 };
    const rows: [4 * 6]u16 = @splat(0);
    var rec: [64]u8 = undefined;
    const n = try sealBlock(cfg, &rows, &rec);
    try testing.expectEqual(@as(usize, 2 + 6 + 4 * (2 + 3)), n);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 128, 128, 128, 128, 128, 128 }, rec[0..8]);
    for (rec[8..n]) |byte| try testing.expectEqual(@as(u8, 0), byte);
    var back: [4 * 6]u16 = @splat(0xBEEF);
    try unsealBlock(cfg, rec[0..n], &back);
    for (back) |h| try testing.expectEqual(@as(u16, 0), h);
}

test "plan: sink, sealed blocks, open tail and window" {
    const cfg: Config = .{ .dim = 128 };
    try testing.expectEqual(Plan{ .sink = 4, .sealed = 0, .open = 0, .window = 24 }, try plan(cfg, 28));
    try testing.expectEqual(Plan{ .sink = 4, .sealed = 0, .open = 0, .window = 32 }, try plan(cfg, 36));
    try testing.expectEqual(Plan{ .sink = 4, .sealed = 64, .open = 0, .window = 32 }, try plan(cfg, 100));
    try testing.expectEqual(Plan{ .sink = 4, .sealed = 64, .open = 5, .window = 32 }, try plan(cfg, 105));
    try testing.expectError(error.ZeroBlock, plan(.{ .dim = 128, .block = 0 }, 100));
    try testing.expectError(error.SizeOverflow, plan(.{ .dim = 128, .sink = std.math.maxInt(u32), .window = 1 }, 100));
}

test "the Phase 1 domain: fixed widths, bounded geometry and checked sizes" {
    try testing.expectError(error.UnsupportedBits, check(.{ .dim = 8, .bits = 3 }));
    try testing.expectError(error.UnsupportedBits, check(.{ .dim = 8, .bits = 8 }));
    try testing.expectError(error.UnsupportedMeanBits, check(.{ .dim = 8, .mean_bits = 4 }));
    try testing.expectError(error.UnsupportedMeanBits, check(.{ .dim = 8, .mean_bits = 16 }));
    try testing.expectError(error.ZeroDim, check(.{ .dim = 0 }));
    try testing.expectError(error.DimTooLarge, check(.{ .dim = max_dim + 1 }));
    try testing.expectError(error.ZeroBlock, check(.{ .dim = 8, .block = 0 }));
    try check(.{ .dim = max_dim, .block = std.math.maxInt(u32) });
    try testing.expectEqual(@as(usize, 2 + 5 + 3 * (2 + 3)), try blockBytes(.{ .dim = 5, .block = 3 }));
    try testing.expectEqual(@as(u64, 2 + 4096 + 4294967295 * (2 + 2048)), try blockBytesIn(u64, .{ .dim = max_dim, .block = std.math.maxInt(u32) }));
    try testing.expectError(error.SizeOverflow, blockBytesIn(u32, .{ .dim = max_dim, .block = std.math.maxInt(u32) }));
    try testing.expectError(error.SizeOverflow, blockBytesIn(u16, .{ .dim = 4096, .block = 64 }));
}

test "seal: every refusal comes before the first write" {
    const cfg: Config = .{ .dim = 4, .block = 2 };
    var rows: [8]u16 = @splat(bf16_round.bits(1.5));
    var out: [32]u8 = @splat(0xAA);
    const fresh: [32]u8 = @splat(0xAA);
    try testing.expectError(error.UnsupportedBits, sealBlock(.{ .dim = 4, .block = 2, .bits = 2 }, &rows, &out));
    try testing.expectError(error.UnsupportedMeanBits, sealBlock(.{ .dim = 4, .block = 2, .mean_bits = 7 }, &rows, &out));
    try testing.expectError(error.ZeroDim, sealBlock(.{ .dim = 0, .block = 2 }, rows[0..0], &out));
    try testing.expectError(error.RowsLengthMismatch, sealBlock(cfg, rows[0..7], &out));
    try testing.expectError(error.RowsLengthMismatch, sealBlock(.{ .dim = 4, .block = 1 }, &rows, &out));
    try testing.expectError(error.OutputTooShort, sealBlock(cfg, &rows, out[0 .. try blockBytes(cfg) - 1]));
    rows[5] = nan_bits;
    try testing.expectError(error.NonFiniteInput, sealBlock(cfg, &rows, &out));
    rows[5] = inf_bits;
    try testing.expectError(error.NonFiniteInput, sealBlock(cfg, &rows, &out));
    rows[5] = inf_bits | 0x8000;
    try testing.expectError(error.NonFiniteInput, sealBlock(cfg, &rows, &out));
    try testing.expectEqualSlices(u8, &fresh, &out);
}

test "unseal: odd-dim padding, scales and lengths are checked before the first write" {
    const cfg: Config = .{ .dim = 5, .block = 3 };
    var rows: [15]u16 = undefined;
    for (&rows, 0..) |*h, i| h.* = bf16_round.bits(@as(f32, @floatFromInt(i)) * 0.5 - 3);
    var rec: [64]u8 = undefined;
    const n = try sealBlock(cfg, &rows, &rec);
    const stride = 2 + 3;
    for (0..3) |t| try testing.expectEqual(@as(u8, 0), rec[2 + 5 + t * stride + stride - 1] >> 4);
    var back: [15]u16 = @splat(0xBEEF);
    const fresh: [15]u16 = @splat(0xBEEF);
    try testing.expectError(error.RecordTooShort, unsealBlock(cfg, rec[0 .. n - 1], &back));
    try testing.expectError(error.RowsLengthMismatch, unsealBlock(cfg, rec[0..n], back[0..14]));
    try testing.expectError(error.UnsupportedBits, unsealBlock(.{ .dim = 5, .block = 3, .bits = 5 }, rec[0..n], &back));
    var bad = rec;
    bad[2 + 5 + 2 * stride + stride - 1] |= 0x10;
    try testing.expectError(error.NonZeroPadding, unsealBlock(cfg, bad[0..n], &back));
    for ([_]u16{ nan_bits, inf_bits, inf_bits | 0x8000, bf16_round.bits(-1) }) |s| {
        bad = rec;
        std.mem.writeInt(u16, bad[0..2], s, .little);
        try testing.expectError(error.InvalidScale, unsealBlock(cfg, bad[0..n], &back));
        bad = rec;
        std.mem.writeInt(u16, bad[2 + 5 + stride ..][0..2], s, .little);
        try testing.expectError(error.InvalidScale, unsealBlock(cfg, bad[0..n], &back));
    }
    try testing.expectEqualSlices(u16, &fresh, &back);
    try unsealBlock(cfg, rec[0..n], &back);
    try testing.expect(froErr(&rows, &back) < 0.2);
}

test "seal: finite extremes stay finite through means, residuals and decode" {
    const cfg: Config = .{ .dim = 3, .block = 16 };
    const top = bf16_round.bits(bf16_max);
    const bottom = top | 0x8000;
    var rows: [16 * 3]u16 = undefined;
    for (0..16) |t| {
        rows[t * 3] = top;
        rows[t * 3 + 1] = if (t % 2 == 0) top else bottom;
        rows[t * 3 + 2] = if (t == 15) bottom else top;
    }
    var rec: [128]u8 = undefined;
    const n = try sealBlock(cfg, &rows, &rec);
    var back: [16 * 3]u16 = undefined;
    try unsealBlock(cfg, rec[0..n], &back);
    for (back) |h| try testing.expect(std.math.isFinite(bf16_round.value(h)));
    for (0..16) |t| {
        try testing.expectEqual(top, back[t * 3]);
        const step = @as(f64, bf16_max) * 2 / 255; // f64: in f32 both the bound and the difference overflow to inf
        try testing.expect(std.math.isFinite(step));
        try testing.expect(@abs(@as(f64, bf16_round.value(back[t * 3 + 1])) - bf16_round.value(rows[t * 3 + 1])) <= step);
    }
}

test "seal: a cancellation-heavy channel keeps the mean record an f32 sum would lose" {
    const cfg: Config = .{ .dim = 2, .block = 16 };
    var rows: [16 * 2]u16 = @splat(0);
    for (0..16) |t| rows[t * 2] = bf16_round.bits(if (t == 0) 0x1p24 else if (t == 15) -0x1p24 else 1.0);
    var naive: f32 = 0;
    for (0..16) |t| naive += bf16_round.value(rows[t * 2]);
    try testing.expectEqual(@as(f32, 0), naive);
    var rec: [64]u8 = undefined;
    const n = try sealBlock(cfg, &rows, &rec);
    try testing.expectEqual(@as(f32, 0.875), bf16_round.value(std.mem.readInt(u16, rec[0..2], .little)));
    try testing.expectEqual(@as(u8, 255), rec[2]);
    var back: [16 * 2]u16 = undefined;
    try unsealBlock(cfg, rec[0..n], &back);
    for (1..15) |t| try testing.expectEqual(@as(f32, 1.0), bf16_round.value(back[t * 2]));
    try testing.expectEqual(rows[0], back[0]);
    try testing.expectEqual(rows[30], back[30]);
}
