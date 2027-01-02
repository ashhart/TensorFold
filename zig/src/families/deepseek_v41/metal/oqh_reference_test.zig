//! Scalar oQh v2 device-test oracle; words are unpacked into logical groups before any arithmetic.
const std = @import("std");

pub fn bf(bits: u16) f64 {
    return @as(f32, @bitCast(@as(u32, bits) << 16));
}

fn sign(bits: []const u32, i: usize) f64 {
    return if ((bits[i / 32] >> @intCast(i % 32)) & 1 != 0) -1 else 1;
}

fn hadamard(x: []f64) void {
    var half = x.len / 2;
    while (half > 0) : (half /= 2) {
        var at: usize = 0;
        while (at < x.len) : (at += 2 * half) {
            for (x[at..][0..half], x[at + half ..][0..half]) |*lo, *hi| {
                const a = lo.*;
                lo.* = a + hi.*;
                hi.* = a - hi.*;
            }
        }
    }
}

const Tile = [4][12]u32;

fn unpack(words: []const u32, width: usize, tiles: usize, col: usize) Tile {
    var tile: Tile = undefined;
    for (0..width) |i| {
        const g = if (i < 16) i / 4 else (i - 16) / (width / 4 - 4);
        const w = if (i < 16) i % 4 else 4 + (i - 16) % (width / 4 - 4);
        tile[g][w] = words[(i / 4 * tiles + col) * 4 + i % 4];
    }
    return tile;
}

fn quad(tile: *const Tile, width: usize, row: usize, q: usize) u32 {
    const g = row / 4;
    const index = row % 4 * 4 + q;
    const split = width == 48;
    const end = (index + 1) * (if (split) @as(usize, 8) else width / 2);
    const base: usize = if (split) 8 else 0;
    const prev = if (end < 32) tile[(g + 3) % 4][width / 4 - 1] else tile[g][base + end / 32 - 1];
    const offset = end % 32;
    const window = if (offset == 0) prev else @as(u32, @truncate((@as(u64, prev) << 32 | tile[g][base + end / 32]) >> @intCast(32 - offset)));
    const sy = [4]u32{ 0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded };
    if (!split) {
        const v = window *% sy[q];
        return v +% (17 *% (v & 0x87878787));
    }
    const a = window *% ([4]u32{ 0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423 })[q];
    const b = window *% ([4]u32{ 0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37 })[q];
    var packed_bytes: u32 = 0;
    for (0..4) |z| {
        const shift: u5 = @intCast(8 * z);
        const aa = a >> shift;
        const fine = (tile[g][index / 2] >> @intCast(8 * z + 4 * (index % 2))) & 15;
        const code = 4 * ((aa & 15) + ((aa >> 4) & 15) + ((b >> shift) & 15)) + 3 * fine;
        packed_bytes |= code << shift;
    }
    return packed_bytes;
}

pub fn project(mat: anytype, x: []const f64, expert: usize, y: []f64, omit_dc: bool) void {
    const k = x.len;
    const w: usize = mat.w;
    const rot: usize = mat.rot;
    const start = expert * y.len;
    const ins = mat.isign.ptr(u32)[(if (mat.shared_isign) 0 else expert * k / 32)..][0 .. k / 32];
    @memset(y, 0);
    var dc: f64 = 0;
    var block: usize = 0;
    while (block < k) : (block += rot) {
        var v: [4096]f64 = undefined;
        for (v[0..rot], x[block..][0..rot], 0..) |*val, raw, i| val.* = raw * sign(ins, block + i);
        hadamard(v[0..rot]);
        for (v[0..rot]) |val| dc += val;
        for (0..rot / 16) |j| {
            const col = block + j * 16;
            const stripe = col / 512 * 512;
            for (0..y.len / 16) |r| {
                const tiles = @min(k - stripe, 512) / 16;
                const addr = ((start / 16 + r) * k + stripe) / 16 * w;
                const tile = unpack(mat.words.ptr(u32)[addr..][0 .. tiles * w], w, tiles, (col - stripe) / 16);
                for (0..16) |row| for (0..4) |q| {
                    const codes = quad(&tile, w, row, q);
                    for (0..4) |z| y[r * 16 + row] += v[j * 16 + q * 4 + z] * @as(f64, @floatFromInt(@as(u8, @truncate(codes >> @intCast(z * 8)))));
                };
            }
        }
    }
    const center: f64 = if (w == 48) 112.5 else 32347.0 / 256.0;
    for (y, 0..) |*val, i| val.* = (val.* - (if (omit_dc) 0 else dc * center)) * mat.rscale.ptr(f32)[start + i] / @sqrt(@as(f64, @floatFromInt(rot * 128)));
    const outs = mat.osign.ptr(u32)[0 .. (start + y.len) / 32];
    for (0..y.len / 128) |b| hadamard(y[b * 128 ..][0..128]);
    for (y, 0..) |*val, i| val.* *= sign(outs, start + i);
}

pub fn activation(g: f64, u: f64, limit: f64) f64 {
    const gate = @min(g, limit);
    return gate / (1 + @exp(-gate)) * std.math.clamp(u, -limit, limit);
}

pub fn close(got: f64, want: f64, bf16: bool) bool {
    // The final BF16 store has 8 significand bits; allow a separate fp32 accumulation error for these fixtures.
    return @abs(got - want) <= 0.00002 * (1 + @abs(want)) + (if (bf16) @abs(want) / 256 else 0);
}
