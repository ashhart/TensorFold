//! Host-side MLX affine 8-bit quantization and NAX reg_layout tile packing for the Inkling 2 Mini DFlash2 drafter only.
const std = @import("std");

pub const group = 64;

fn bf16Value(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn bf16Round(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// Rounds halves to even, matching Metal rint.
pub fn rint(x: f32) f32 {
    if (@abs(x - @trunc(x)) == 0.5) return 2 * @round(x / 2);
    return @round(x);
}

/// mx.quantize(group_size=64, bits=8) of a BF16 [n, k] matrix: four codes a word, low byte first; BF16 scale and bias.
pub fn quantize(src: []const u16, n: usize, k: usize, words: []u32, scales: []u16, biases: []u16) void {
    const groups = k / group;
    for (0..n) |r| for (0..groups) |g| {
        const base = r * k + g * group;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (src[base..][0..group]) |h| {
            const v = bf16Value(h);
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        var scale = @max((hi - lo) / 255.0, 1e-7);
        const side = @abs(lo) > @abs(hi);
        if (!side) scale = -scale;
        const edge = if (side) lo else hi;
        const q0 = rint(edge / scale);
        var bias: f32 = 0;
        if (q0 != 0) {
            scale = edge / q0;
            bias = edge;
        }
        scales[r * groups + g] = bf16Round(scale);
        biases[r * groups + g] = bf16Round(bias);
        const row_words = r * (k / 4) + g * (group / 4);
        for (0..group / 4) |wi| {
            var word: u32 = 0;
            for (0..4) |bi| {
                const v = bf16Value(src[base + wi * 4 + bi]);
                const code: u32 = @intFromFloat(std.math.clamp(rint((v - bias) / scale), 0, 255));
                word |= code << @intCast(8 * bi);
            }
            words[row_words + wi] = word;
        }
    };
}

/// Rewrites tile-order 8-bit g64 words in place into NAX reg_layout order.
pub fn regOrder8(words: []u32, n: usize, k: usize) !void {
    if (n == 0 or n % 32 != 0 or k == 0 or k % 64 != 0 or words.len != n * k / 4) return error.InvalidShape;
    var block: [512]u32 = undefined;
    var at: usize = 0;
    while (at < words.len) : (at += 512) {
        const tiled = words[at..][0..512];
        for (0..32) |lane_id| for (0..8) |w| {
            const col = ((lane_id >> 1) & 3) + 4 * ((lane_id >> 4) & 1) + 8 * (w >> 1);
            const first = 2 * (((lane_id >> 3) & 1) + 4 * (w & 1)) + (lane_id & 1);
            const q = w >> 1;
            const j = 2 * (w & 1);
            block[(q * 32 + lane_id) * 4 + j] = tiled[col * 16 + first];
            block[(q * 32 + lane_id) * 4 + j + 1] = tiled[col * 16 + first + 4];
        };
        @memcpy(tiled, &block);
    }
}

/// Quantizes and packs one tile's `live` BF16 rows (<= 32) directly into 8-bit reg_layout words and metadata.
pub fn packTileReg8Rows(
    live_rows: []const u16,
    live: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: []u16,
    tile_words: []u32,
    tile_scales: []u16,
    tile_biases: []u16,
    out_w: []u32,
    out_sb: []u16,
) !void {
    const ng = k / group;
    const wp = group / 4;
    const row_words = k / 4;
    const n0 = tile * 32;
    const tile_in: []const u16 = if (live == 32) live_rows[0 .. 32 * k] else blk: {
        @memcpy(tile_src[0 .. live * k], live_rows[0 .. live * k]);
        @memset(tile_src[live * k .. 32 * k], 0);
        break :blk tile_src[0 .. 32 * k];
    };
    quantize(tile_in, 32, k, tile_words, tile_scales, tile_biases);
    const tile_base = tile * ng * 32 * wp;
    for (0..ng) |g| for (0..32) |col| {
        const dst = tile_base + (g * 32 + col) * wp;
        @memcpy(out_w[dst..][0..wp], tile_words[col * row_words + g * wp ..][0..wp]);
        const sb = (g * n_pad + n0 + col) * 2;
        out_sb[sb] = tile_scales[col * ng + g];
        out_sb[sb + 1] = tile_biases[col * ng + g];
    };
    try regOrder8(out_w[tile_base..][0 .. ng * 32 * wp], 32, k);
}

/// Quantizes and packs one 32-row BF16 tile from a full matrix slice into 8-bit reg_layout words and metadata.
pub fn packTileReg8(
    src: []const u16,
    vocab: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: []u16,
    tile_words: []u32,
    tile_scales: []u16,
    tile_biases: []u16,
    out_w: []u32,
    out_sb: []u16,
) !void {
    const n0 = tile * 32;
    const live = @min(32, vocab -| n0);
    return packTileReg8Rows(src[n0 * k ..][0 .. live * k], live, n_pad, k, tile, tile_src, tile_words, tile_scales, tile_biases, out_w, out_sb);
}
