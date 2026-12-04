//! CPU references for the Metal kernels: tile packing and decode, the FWHT and a dense matvec.
const tfq5 = @import("tfq5.zig");
const std = @import("std");
const lut_shift = tfq5.lut_shift;
const mul_const = tfq5.mul_const;
const rateKEven = tfq5.rateKEven;
const rateKOdd = tfq5.rateKOdd;
const seed_init = tfq5.seed_init;
const tileU32Words = tfq5.tileU32Words;

pub fn f16BitsToF32(h: u16) f32 {
    const f: f16 = @bitCast(h);
    return @floatCast(f);
}

pub fn packTileSymbols(syms: *const [256]u32, rate_x2: u32, words_out: []u32) void {
    const ke = rateKEven(rate_x2);
    const ko = rateKOdd(rate_x2);
    const nw = tileU32Words(rate_x2);
    @memset(words_out[0..nw], 0);
    var bit_pos: u32 = 0;
    for (0..256) |p| {
        const k: u32 = if ((p & 1) != 0) ko else ke;
        const mask: u32 = (@as(u32, 1) << @intCast(k)) - 1;
        const sym = syms[p] & mask;
        var b: i32 = @intCast(k);
        b -= 1;
        while (b >= 0) : (b -= 1) {
            if (((sym >> @intCast(b)) & 1) != 0) {
                const w = bit_pos >> 5;
                const off: u5 = @intCast(31 - (bit_pos & 31));
                words_out[w] |= (@as(u32, 1) << off);
            }
            bit_pos += 1;
        }
    }
}

/// Exact branchless 8-weight-per-lane decoder mirroring `tfq5_decode_lane8` in `kernels/tfq5.metal`.
pub fn decodeLane8Cpu(words: []const u32, lut_fp16: *const [2048]u16, rate_x2: u32, lane: u32) [8]u16 {
    const ke = rateKEven(rate_x2);
    const ko = rateKOdd(rate_x2);
    const nw = tileU32Words(rate_x2);
    const b0: u32 = 16 + 4 * lane * rate_x2 + ke;
    const widx: u32 = b0 >> 5;
    const off: u6 = @intCast(b0 & 31);
    const t0: u32 = if (widx == 0) seed_init else if (widx <= nw) words[widx - 1] else 0;
    const t1: u32 = if (widx + 1 <= nw) words[widx] else 0;
    const t2: u32 = if (widx + 2 <= nw) words[widx + 1] else 0;
    const hi: u64 = (@as(u64, t0) << 32) | @as(u64, t1);
    const bits: u64 = (hi << off) | ((@as(u64, t2) << off) >> 32);

    var out: [8]u16 = undefined;
    for (0..4) |pair| {
        const sh_e: u6 = @intCast(48 - @as(u32, @intCast(pair)) * rate_x2);
        const sh_o: u6 = @intCast(48 - @as(u32, @intCast(pair)) * rate_x2 - ko);
        const se: u32 = @truncate((bits >> sh_e) & 0xFFFF);
        const so: u32 = @truncate((bits >> sh_o) & 0xFFFF);
        out[2 * pair + 0] = lut_fp16[(se *% mul_const) >> lut_shift];
        out[2 * pair + 1] = lut_fp16[(so *% mul_const) >> lut_shift];
    }
    return out;
}

/// Decode one 16x16 MMA tile into row-major `[16, 16]` FP32 weights.
pub fn decodeTileCpu(words: []const u32, lut_fp16: *const [2048]u16, rate_x2: u32, out_16x16: *[256]f32) void {
    for (0..32) |lane_usize| {
        const lane: u32 = @intCast(lane_usize);
        const wv = decodeLane8Cpu(words, lut_fp16, rate_x2, lane);
        const out_r0 = lane >> 2;
        const out_r1 = out_r0 + 8;
        const t = (lane & 3) << 1;
        out_16x16[out_r0 * 16 + t + 0] = f16BitsToF32(wv[0]);
        out_16x16[out_r0 * 16 + t + 1] = f16BitsToF32(wv[1]);
        out_16x16[out_r0 * 16 + t + 8] = f16BitsToF32(wv[2]);
        out_16x16[out_r0 * 16 + t + 9] = f16BitsToF32(wv[3]);
        out_16x16[out_r1 * 16 + t + 0] = f16BitsToF32(wv[4]);
        out_16x16[out_r1 * 16 + t + 1] = f16BitsToF32(wv[5]);
        out_16x16[out_r1 * 16 + t + 8] = f16BitsToF32(wv[6]);
        out_16x16[out_r1 * 16 + t + 9] = f16BitsToF32(wv[7]);
    }
}

/// Orthonormal length-128 Fast Walsh-Hadamard Transform (`H_128 @ H_128 = I`).
pub fn fwht128Cpu(v: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (i..i + h) |j| {
                const x = v[j];
                const y = v[j + h];
                v[j] = x + y;
                v[j + h] = x - y;
            }
        }
    }
    const scale: f32 = 0.08838834764831845; // 1 / sqrt(128)
    for (v) |*e| e.* *= scale;
}

/// CPU reference dense matvec `y = W @ x` matching `kernels/tfq5.metal`.
pub fn matvecCpu(
    words: []const u32,
    scales: []const u16,
    su: ?[]const u16,
    sv: ?[]const u16,
    lut_fp16: *const [2048]u16,
    rb_rates: ?[]const u8,
    rb_woffs: ?[]const u64,
    R: u32,
    C: u32,
    rate_x2: u32,
    x: []const f32,
    y_out: []f32,
) void {
    const n_rb = R / 128;
    const n_bc = C / 128;

    for (0..n_rb) |rb| {
        const r2: u32 = if (rb_rates) |rr| rr[rb] else rate_x2;
        const tw: u64 = tileU32Words(r2);
        const w_rb_off: usize = @intCast(if (rb_woffs) |rw| rw[rb] else @as(u64, rb) * n_bc * 64 * tw);

        var y_rot: [128]f32 = @splat(0.0);
        for (0..n_bc) |bc| {
            var x_rot: [128]f32 = @splat(0.0);
            for (0..128) |j| {
                const col = bc * 128 + j;
                var xv = if (col < x.len) x[col] else 0.0;
                if (su) |s| xv *= f16BitsToF32(s[col]);
                x_rot[j] = xv;
            }
            fwht128Cpu(&x_rot);
            for (&x_rot) |*e| {
                const clamped = std.math.clamp(e.*, -65504.0, 65504.0);
                const h: f16 = @floatCast(clamped);
                e.* = @floatCast(h);
            }

            const fsc = f16BitsToF32(scales[rb * n_bc + bc]);
            const blk_off = w_rb_off + bc * @as(usize, @intCast(64 * tw));
            for (0..8) |tc8| {
                for (0..8) |tr| {
                    const tile_off = blk_off + (8 * tc8 + tr) * @as(usize, @intCast(tw));
                    var tile_w: [256]f32 = undefined;
                    decodeTileCpu(words[tile_off .. tile_off + @as(usize, @intCast(tw))], lut_fp16, r2, &tile_w);
                    for (0..16) |ir| {
                        var sum: f32 = 0.0;
                        for (0..16) |ic| {
                            sum += tile_w[ir * 16 + ic] * x_rot[tc8 * 16 + ic];
                        }
                        y_rot[tr * 16 + ir] += sum * fsc;
                    }
                }
            }
        }
        fwht128Cpu(&y_rot);
        for (0..128) |j| {
            const row = rb * 128 + j;
            if (row < y_out.len) {
                var val = y_rot[j];
                if (sv) |s| val *= f16BitsToF32(s[row]);
                y_out[row] = val;
            }
        }
    }
}
