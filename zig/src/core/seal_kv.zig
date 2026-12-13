//! SealKV block-mean KV compression (arXiv:2612.02036, Phase 1): a completed block stores one per-channel mean before residual coding.
const std = @import("std");
const bf16_round = @import("bf16_round.zig");

pub const Config = struct {
    dim: u32,
    block: u32 = 64,
    sink: u32 = 4,
    window: u32 = 32,
    bits: u5 = 4,
    mean_bits: u5 = 8,
};

/// A frame's regions for `pos` committed positions: sink and the open tail stay bf16; only completed middle blocks seal.
pub const Plan = struct {
    sink: u32,
    sealed: u32,
    open: u32,
    window: u32,
};

pub fn plan(cfg: Config, pos: u32) Plan {
    const live = cfg.sink + cfg.window;
    const sealed = if (pos <= live) 0 else (pos - live) / cfg.block * cfg.block;
    const sink = @min(pos, cfg.sink);
    const tail = pos - sink - sealed;
    const window = @min(tail, cfg.window);
    return .{ .sink = sink, .sealed = sealed, .open = tail - window, .window = window };
}

/// Bytes of one sealed block: a mean record then `block` per-token records.
pub fn blockBytes(cfg: Config) usize {
    const codes = (cfg.dim + 1) / 2;
    const mean_codes = @as(usize, cfg.dim) * cfg.mean_bits / 8;
    return 2 + mean_codes + cfg.block * (2 + codes);
}

const Header = struct { scale: u16, codes: usize };

fn putHeader(rec: []u8, scale: u16, dim: u32) Header {
    std.mem.writeInt(u16, rec[0..2], scale, .little);
    return .{ .scale = scale, .codes = @as(usize, dim) };
}

/// Per-channel means of `rows` ([b][dim] bf16) into `mu` (fp32), then the sealed record into `out` ([block][dim] coded).
pub fn sealBlock(cfg: Config, rows: []const u16, out: []u8) usize {
    std.debug.assert(rows.len == cfg.block * cfg.dim);
    std.debug.assert(out.len >= blockBytes(cfg));
    var mu: [4096]f32 = undefined;
    std.debug.assert(cfg.dim <= mu.len);
    @memset(mu[0..cfg.dim], 0);
    var t: usize = 0;
    while (t < cfg.block) : (t += 1) {
        for (0..cfg.dim) |d| mu[d] += bf16_round.value(rows[t * cfg.dim + d]);
    }
    var absmax: f32 = 0;
    for (0..cfg.dim) |d| {
        mu[d] /= @floatFromInt(cfg.block);
        absmax = @max(absmax, @abs(mu[d]));
    }
    const h = putHeader(out, bf16_round.bits(absmax), cfg.dim);
    const levels: f32 = @floatFromInt((@as(u32, 1) << cfg.mean_bits) - 1);
    const stored = bf16_round.value(h.scale);
    for (0..cfg.dim) |d| {
        const u: u8 = if (stored == 0) @intCast((@as(u32, 1) << cfg.mean_bits) / 2) else @intFromFloat(@round((mu[d] / stored + 1) * 0.5 * levels));
        out[2 + d] = u;
        mu[d] = stored * (@as(f32, @floatFromInt(u)) * 2 / levels - 1);
    }
    var at: usize = 2 + h.codes;
    t = 0;
    while (t < cfg.block) : (t += 1) {
        var rmax: f32 = 0;
        for (0..cfg.dim) |d| rmax = @max(rmax, @abs(bf16_round.value(rows[t * cfg.dim + d]) - mu[d]));
        const sh = putHeader(out[at..], bf16_round.bits(rmax), 0);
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

fn nib(row: u16, mu: f32, s: f32) u8 {
    if (s == 0) return 8;
    const q: i8 = @intFromFloat(@round((bf16_round.value(row) - mu) / s * 7));
    return @bitCast(std.math.clamp(q, -7, 7) & 0xf);
}

fn codesBytes(dim: u32) usize {
    return (dim + 1) / 2;
}

/// Inverse of `sealBlock`: the coded record back to [block][dim] bf16 rows.
pub fn unsealBlock(cfg: Config, rec: []const u8, out_rows: []u16) void {
    std.debug.assert(rec.len >= blockBytes(cfg));
    std.debug.assert(out_rows.len == cfg.block * cfg.dim);
    const stored = bf16_round.value(std.mem.readInt(u16, rec[0..2], .little));
    const levels: f32 = @floatFromInt((@as(u32, 1) << cfg.mean_bits) - 1);
    var mu: [4096]f32 = undefined;
    std.debug.assert(cfg.dim <= mu.len);
    for (0..cfg.dim) |d| mu[d] = stored * (@as(f32, @floatFromInt(rec[2 + d])) * 2 / levels - 1);
    var at: usize = 2 + cfg.dim * cfg.mean_bits / 8;
    var t: usize = 0;
    while (t < cfg.block) : (t += 1) {
        const s = bf16_round.value(std.mem.readInt(u16, rec[at..][0..2], .little));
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
    const n = sealBlock(cfg, &rows, &rec);
    try std.testing.expectEqual(blockBytes(cfg), n);
    var back: [16 * 64]u16 = undefined;
    unsealBlock(cfg, rec[0..n], &back);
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

test "seal: deterministic bytes and zero blocks" {
    const cfg: Config = .{ .dim = 32, .block = 8 };
    var rows: [8 * 32]u16 = undefined;
    @memset(&rows, bf16_round.bits(0.25));
    var a: [8 * 32]u8 = undefined;
    var b: [8 * 32]u8 = undefined;
    _ = sealBlock(cfg, &rows, &a);
    _ = sealBlock(cfg, &rows, &b);
    try std.testing.expectEqualSlices(u8, a[0..blockBytes(cfg)], b[0..blockBytes(cfg)]);
    var back: [8 * 32]u16 = undefined;
    unsealBlock(cfg, &a, &back);
    try std.testing.expect(froErr(&rows, &back) < 0.05);
}

test "plan: sink, sealed blocks, open tail and window" {
    const cfg: Config = .{ .dim = 128 };
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 0, .open = 0, .window = 24 }, plan(cfg, 28));
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 0, .open = 0, .window = 32 }, plan(cfg, 36));
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 64, .open = 0, .window = 32 }, plan(cfg, 100));
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 64, .open = 5, .window = 32 }, plan(cfg, 105));
}
