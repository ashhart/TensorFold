//! SealKV block-mean KV compression (arXiv:2612.02036): finite bf16 in, f64 means, clamped scales, named refusals.
const std = @import("std");
const bf16_round = @import("bf16_round.zig");

pub const Config = struct {
    dim: u32,
    block: u32 = 64,
    sink: u32 = 4,
    window: u32 = 32,
    bits: u5 = 4, // scalar path: fixed 4-bit nibbles; trellis path: payload bits per value
    mean_bits: u5 = 8, // record format: one 8-bit offset code per channel mean
    trellis_window: u5 = 10, // trellis path: L, the code-window width
};

/// Named refusals for bad geometry, unrepresentable data and malformed records.
pub const Error = error{
    ZeroDim,
    DimTooLarge,
    ZeroBlock,
    BlockTooLarge,
    UnsupportedBits,
    UnsupportedMeanBits,
    UnsupportedTrellisWindow,
    TrellisTooShort,
    RowsLength,
    OutputTooShort,
    RecordTooShort,
    NonfiniteInput,
    NonfiniteRecord,
};

pub const max_dim = 4096;
const max_block = 4096;
const bf16_max = 3.3895313892515355e38; // largest finite bf16 (0x7F7F)

fn geometry(cfg: Config) Error!void {
    if (cfg.dim == 0) return error.ZeroDim;
    if (cfg.dim > max_dim) return error.DimTooLarge;
    if (cfg.block == 0) return error.ZeroBlock;
    if (cfg.block > max_block) return error.BlockTooLarge;
    if (cfg.mean_bits != 8) return error.UnsupportedMeanBits;
}

/// Refuse configurations the record format or scratch bounds cannot represent.
pub fn validate(cfg: Config) Error!void {
    try geometry(cfg);
    if (cfg.bits != 4) return error.UnsupportedBits;
}

/// The trellis path runs the reference payload widths and refuses a window wider than the table.
pub fn validateTrellis(cfg: Config) Error!void {
    try geometry(cfg);
    switch (cfg.bits) {
        2, 3, 4, 6 => {},
        else => return error.UnsupportedBits,
    }
    if (cfg.trellis_window <= cfg.bits or cfg.trellis_window > 10) return error.UnsupportedTrellisWindow;
    if (@as(usize, cfg.bits) * cfg.dim < cfg.trellis_window) return error.TrellisTooShort;
}

/// A frame's regions for `pos` positions: sink and the open tail stay bf16; only completed middle blocks seal.
pub const Plan = struct {
    sink: u32,
    sealed: u32,
    open: u32,
    window: u32,
};

pub fn plan(cfg: Config, pos: u32) Error!Plan {
    try geometry(cfg);
    const live: u64 = @as(u64, cfg.sink) + cfg.window;
    const sealed: u32 = if (pos <= live) 0 else @intCast((@as(u64, pos) - live) / cfg.block * cfg.block);
    const sink = @min(pos, cfg.sink);
    const tail = pos - sink - sealed;
    const window = @min(tail, cfg.window);
    return .{ .sink = sink, .sealed = sealed, .open = tail - window, .window = window };
}

/// Bytes of one sealed block: a mean record then `block` records of a bf16 scale plus `bits*dim` code bits.
pub fn blockBytes(cfg: Config) usize {
    const codes = (@as(usize, cfg.dim) * cfg.bits + 7) / 8;
    return 2 + @as(usize, cfg.dim) * cfg.mean_bits / 8 + @as(usize, cfg.block) * (2 + codes);
}

const Header = struct { scale: u16, codes: usize };

fn putHeader(rec: []u8, scale: u16, dim: u32) Header {
    std.mem.writeInt(u16, rec[0..2], scale, .little);
    return .{ .scale = scale, .codes = @as(usize, dim) };
}

/// Write the shared mean record into `out` and the stored means into `mu`; returns the record offset.
pub fn putMeanRecord(cfg: Config, rows: []const u16, out: []u8, mu: *[max_dim]f32) Error!usize {
    var mu64: [max_dim]f64 = undefined;
    @memset(mu64[0..cfg.dim], 0);
    var t: usize = 0;
    while (t < cfg.block) : (t += 1) {
        for (0..cfg.dim) |d| {
            const v = bf16_round.value(rows[t * cfg.dim + d]);
            if (!std.math.isFinite(v)) return error.NonfiniteInput;
            mu64[d] += v;
        }
    }
    var absmax: f64 = 0;
    for (0..cfg.dim) |d| {
        mu64[d] /= @floatFromInt(cfg.block);
        absmax = @max(absmax, @abs(mu64[d]));
    }
    const h = putHeader(out, scaleBits(absmax), cfg.dim);
    const levels: f32 = @floatFromInt((@as(u32, 1) << cfg.mean_bits) - 1);
    const stored = bf16_round.value(h.scale);
    for (0..cfg.dim) |d| {
        const u: u8 = if (stored == 0) @intCast((@as(u32, 1) << cfg.mean_bits) / 2) else f64Code(mu64[d] / stored + 1, levels);
        out[2 + d] = u;
        mu[d] = stored * (@as(f32, @floatFromInt(u)) * 2 / levels - 1);
    }
    return 2 + h.codes;
}

/// Read the shared mean record from `rec` into `mu`; returns `at`, the offset where per-token records start.
pub fn getMeanRecord(cfg: Config, rec: []const u8, mu: *[max_dim]f32) Error!usize {
    const stored = bf16_round.value(std.mem.readInt(u16, rec[0..2], .little));
    if (!std.math.isFinite(stored)) return error.NonfiniteRecord;
    const levels: f32 = @floatFromInt((@as(u32, 1) << cfg.mean_bits) - 1);
    for (0..cfg.dim) |d| mu[d] = stored * (@as(f32, @floatFromInt(rec[2 + d])) * 2 / levels - 1);
    return 2 + @as(usize, cfg.dim) * cfg.mean_bits / 8;
}

/// Per-channel means of `rows` ([b][dim] bf16), then the sealed record into `out` ([block][dim] coded).
pub fn sealBlock(cfg: Config, rows: []const u16, out: []u8) Error!usize {
    try validate(cfg);
    const cells = @as(usize, cfg.block) * cfg.dim;
    if (rows.len != cells) return error.RowsLength;
    if (out.len < blockBytes(cfg)) return error.OutputTooShort;
    var mu: [max_dim]f32 = undefined;
    var at = try putMeanRecord(cfg, rows, out, &mu);
    var t: usize = 0;
    while (t < cfg.block) : (t += 1) {
        var rmax: f64 = 0;
        for (0..cfg.dim) |d| {
            rmax = @max(rmax, @abs(@as(f64, bf16_round.value(rows[t * cfg.dim + d])) - mu[d]));
        }
        const sh = putHeader(out[at..], scaleBits(rmax), 0);
        const s = bf16_round.value(sh.scale);
        const half = @as(usize, cfg.dim) / 2;
        for (0..half) |d| {
            const lo = nib(rows[t * cfg.dim + 2 * d], mu[2 * d], s);
            const hi = nib(rows[t * cfg.dim + 2 * d + 1], mu[2 * d + 1], s);
            out[at + 2 + d] = @as(u8, hi) << 4 | @as(u8, lo);
        }
        if (cfg.dim % 2 == 1) out[at + 2 + half] = nib(rows[t * cfg.dim + cfg.dim - 1], mu[cfg.dim - 1], s);
        at += 2 + codesBytes(cfg.dim);
    }
    return at;
}

/// bf16 bits of a scale clamped to the largest finite bf16, so finite data never stores Inf.
pub fn scaleBits(v: f64) u16 {
    return bf16_round.bits(@floatCast(@min(@max(v, 0), bf16_max)));
}

/// `(x * 0.5 * levels)` clamped into the code range before the integer cast.
fn f64Code(x: f64, levels: f32) u8 {
    return @intFromFloat(std.math.clamp(@round(x * 0.5 * @as(f64, levels)), 0, @as(f64, levels)));
}

fn nib(row: u16, mu: f32, s: f32) u8 {
    if (s == 0) return 8;
    const q = std.math.clamp(@round((bf16_round.value(row) - mu) / s * 7), -7, 7);
    return @bitCast(@as(i8, @intFromFloat(q)) & 0xf);
}

fn codesBytes(dim: u32) usize {
    return (@as(usize, dim) + 1) / 2;
}

/// Inverse of `sealBlock`: the coded record back to [block][dim] bf16 rows.
pub fn unsealBlock(cfg: Config, rec: []const u8, out_rows: []u16) Error!void {
    try validate(cfg);
    const cells = @as(usize, cfg.block) * cfg.dim;
    if (rec.len < blockBytes(cfg)) return error.RecordTooShort;
    if (out_rows.len != cells) return error.RowsLength;
    var mu: [max_dim]f32 = undefined;
    var at = try getMeanRecord(cfg, rec, &mu);
    var t: usize = 0;
    while (t < cfg.block) : (t += 1) {
        const s = bf16_round.value(std.mem.readInt(u16, rec[at..][0..2], .little));
        if (!std.math.isFinite(s)) return error.NonfiniteRecord;
        const half = @as(usize, cfg.dim) / 2;
        for (0..half) |d| {
            const byte = rec[at + 2 + d];
            for (0..2) |k| {
                const raw: i8 = @intCast(if (k == 0) byte & 0xf else byte >> 4);
                const q: i8 = if (raw >= 8) raw - 16 else raw;
                out_rows[t * cfg.dim + 2 * d + k] = bf16_round.bits(bf16_round.round32(@as(f32, @floatFromInt(q)) / 7 * s + mu[2 * d + k]));
            }
        }
        if (cfg.dim % 2 == 1) {
            const raw: i8 = @intCast(rec[at + 2 + half]);
            const q: i8 = if (raw >= 8) raw - 16 else raw;
            out_rows[t * cfg.dim + cfg.dim - 1] = bf16_round.bits(bf16_round.round32(@as(f32, @floatFromInt(q)) / 7 * s + mu[cfg.dim - 1]));
        }
        at += 2 + codesBytes(cfg.dim);
    }
}

// Phase 2 trellis-coded residuals (arXiv:2612.02036 sections 2.1, 3.2): same record shape, circular bitstream.
pub const Table = @import("seal_kv_trellis.zig").Table;
pub const code_std = @import("seal_kv_trellis.zig").code_std;
pub const fitTable = @import("seal_kv_trellis.zig").fitTable;
pub const sealBlockTrellis = @import("seal_kv_trellis.zig").sealBlockTrellis;
pub const unsealBlockTrellis = @import("seal_kv_trellis.zig").unsealBlockTrellis;

test {
    _ = @import("seal_kv_trellis.zig");
}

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
    try std.testing.expectEqual(blockBytes(cfg), n);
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
    try std.testing.expect(sealed_err < plain_err * 0.1);
    try std.testing.expect(sealed_err < 0.02);
}

test "seal: deterministic bytes, layout and zero blocks" {
    const cfg: Config = .{ .dim = 32, .block = 8 };
    var rows: [8 * 32]u16 = undefined;
    @memset(&rows, bf16_round.bits(0.25));
    var a: [8 * 32]u8 = undefined;
    var b: [8 * 32]u8 = undefined;
    _ = try sealBlock(cfg, &rows, &a);
    _ = try sealBlock(cfg, &rows, &b);
    try std.testing.expectEqualSlices(u8, a[0..blockBytes(cfg)], b[0..blockBytes(cfg)]);
    // mean record: scale 0.25 (0x3E80 LE), one 0xFF offset code per channel
    try std.testing.expectEqual(@as(u16, 0x3E80), std.mem.readInt(u16, a[0..2], .little));
    for (a[2..34]) |u| try std.testing.expectEqual(@as(u8, 0xFF), u);
    // token records: zero residual scale then 16 bytes of the 0x88 mid code
    for (0..8) |t| {
        const rec = a[34 + t * 18 ..][0..18];
        try std.testing.expectEqual(@as(u16, 0), std.mem.readInt(u16, rec[0..2], .little));
        for (rec[2..18]) |u| try std.testing.expectEqual(@as(u8, 0x88), u);
    }
    var back: [8 * 32]u16 = undefined;
    try unsealBlock(cfg, &a, &back);
    try std.testing.expect(froErr(&rows, &back) < 0.05);
    @memset(&rows, 0);
    _ = try sealBlock(cfg, &rows, &a);
    try unsealBlock(cfg, &a, &back);
    try std.testing.expectEqual(@as(f64, 0), froErr(&rows, &back));
}

test "seal: odd dimension round-trips" {
    const cfg: Config = .{ .dim = 33, .block = 8 };
    var rng = std.Random.DefaultPrng.init(0x0dd);
    const r = rng.random();
    var rows: [8 * 33]u16 = undefined;
    for (&rows) |*x| x.* = bf16_round.bits(r.floatNorm(f32));
    var rec: [8 * 33]u8 = undefined;
    const n = try sealBlock(cfg, &rows, &rec);
    try std.testing.expectEqual(blockBytes(cfg), n);
    var back: [8 * 33]u16 = undefined;
    try unsealBlock(cfg, rec[0..n], &back);
    try std.testing.expect(froErr(&rows, &back) < 0.15);
}

test "config: named refusals for bad geometry and unsupported formats" {
    const rows: [8]u16 = @splat(0);
    var out: [64]u8 = undefined;
    try std.testing.expectError(error.ZeroDim, sealBlock(.{ .dim = 0 }, &rows, &out));
    try std.testing.expectError(error.DimTooLarge, sealBlock(.{ .dim = 4097 }, &rows, &out));
    try std.testing.expectError(error.ZeroBlock, sealBlock(.{ .dim = 4, .block = 0 }, &rows, &out));
    try std.testing.expectError(error.BlockTooLarge, sealBlock(.{ .dim = 4, .block = 4097 }, &rows, &out));
    try std.testing.expectError(error.UnsupportedBits, sealBlock(.{ .dim = 4, .block = 2, .bits = 8 }, &rows, &out));
    try std.testing.expectError(error.UnsupportedMeanBits, sealBlock(.{ .dim = 4, .block = 2, .mean_bits = 16 }, &rows, &out));
    try std.testing.expectError(error.ZeroBlock, plan(.{ .dim = 4, .block = 0 }, 100));
}

test "seal: finite extremes saturate and nonfinite inputs refuse" {
    const cfg: Config = .{ .dim = 4, .block = 8 };
    var rows: [8 * 4]u16 = undefined;
    @memset(&rows, 0x7F7F); // all-max finite bf16: f32 mean sums would overflow
    var rec: [64]u8 = undefined;
    const n = try sealBlock(cfg, &rows, &rec);
    var back: [8 * 4]u16 = undefined;
    try unsealBlock(cfg, rec[0..n], &back);
    for (back) |b| try std.testing.expect(std.math.isFinite(bf16_round.value(b)));
    for (0..8) |t| for (0..4) |d| {
        rows[t * 4 + d] = if (t % 2 == 0) 0x7F7F else 0xFF7F; // residual range overflows f32
    };
    _ = try sealBlock(cfg, &rows, &rec);
    rows[0] = 0x7FC0; // NaN payload
    try std.testing.expectError(error.NonfiniteInput, sealBlock(cfg, &rows, &rec));
    rows[0] = 0x7F80; // Inf
    try std.testing.expectError(error.NonfiniteInput, sealBlock(cfg, &rows, &rec));
}

test "seal: short outputs and malformed records refuse" {
    const cfg: Config = .{ .dim = 4, .block = 2 };
    var rows: [2 * 4]u16 = undefined;
    @memset(&rows, bf16_round.bits(0.5));
    var rec: [64]u8 = undefined;
    const n = try sealBlock(cfg, &rows, &rec);
    var short: [4]u8 = undefined;
    try std.testing.expectError(error.OutputTooShort, sealBlock(cfg, &rows, &short));
    try std.testing.expectError(error.RowsLength, sealBlock(cfg, rows[0..4], &rec));
    var back: [2 * 4]u16 = undefined;
    try std.testing.expectError(error.RecordTooShort, unsealBlock(cfg, rec[0 .. n - 1], &back));
    try std.testing.expectError(error.RowsLength, unsealBlock(cfg, rec[0..n], back[0..4]));
    rec[0] = 0x80;
    rec[1] = 0x7F; // mean scale Inf
    try std.testing.expectError(error.NonfiniteRecord, unsealBlock(cfg, rec[0..n], &back));
    rec[0] = 0;
    rec[1] = 0;
    const at = 2 + cfg.dim;
    rec[at] = 0x80;
    rec[at + 1] = 0x7F; // token scale Inf
    try std.testing.expectError(error.NonfiniteRecord, unsealBlock(cfg, rec[0..n], &back));
}

test "plan: sink, sealed blocks, open tail and window" {
    const cfg: Config = .{ .dim = 128 };
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 0, .open = 0, .window = 24 }, try plan(cfg, 28));
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 0, .open = 0, .window = 32 }, try plan(cfg, 36));
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 64, .open = 0, .window = 32 }, try plan(cfg, 100));
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 64, .open = 5, .window = 32 }, try plan(cfg, 105));
}
