//! TFQ5 Weyl-Golden-Angle trellis decode, FWHT-128, and float conversion helpers for Metal contract probes.
const std = @import("std");
const contract = @import("contract");
const tfq5_tables = @import("mlx_tf_tfq5_tables");

const c = contract.spec;

pub const lut_fp16 = &tfq5_tables.canonical_lut_fp16;
pub const inv_sqrt_128: f64 = 1.0 / @sqrt(128.0);
pub const fp16_max: f64 = 65504.0;

const mul_const: u32 = 0x61C88647;
const lut_shift: u5 = 21;
const seed_init: u32 = 0x5A5A;

pub inline fn f16BitsToF64(bits: u16) f64 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub inline fn f64ToF16Bits(v: f64) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

pub inline fn f64RoundF16(v: f64) f64 {
    const h: f16 = @floatCast(v);
    return @floatCast(h);
}

pub inline fn roundBf16F64(v: f64) f64 {
    if (std.math.isNan(v)) return std.math.nan(f64);
    if (std.math.isInf(v)) return v;
    const f: f32 = @floatCast(v);
    return @as(f64, c.fromBf16(c.toBf16(f)));
}

fn tileWords(rate_x2: u32) usize {
    return @as(usize, rate_x2) * 4;
}

fn decodeLane8(words: []const u32, rate_x2: u32, lane: u32) [8]u16 {
    const ke: u32 = rate_x2 >> 1;
    const ko: u32 = (rate_x2 + 1) >> 1;
    const nw: u32 = 4 * rate_x2;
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

pub fn decodeBlock128(blk_words: []const u32, rate_x2: u32, out_w: *[128 * 128]f64) void {
    const tw = tileWords(rate_x2);
    for (0..8) |tc8| {
        for (0..8) |tr| {
            const tile = blk_words[(8 * tc8 + tr) * tw ..][0..tw];
            for (0..32) |lane_usize| {
                const lane: u32 = @intCast(lane_usize);
                const wv = decodeLane8(tile, rate_x2, lane);
                const out_r0 = tr * 16 + (lane >> 2);
                const out_r1 = out_r0 + 8;
                const col0 = tc8 * 16 + ((lane & 3) << 1);
                out_w[out_r0 * 128 + col0 + 0] = f16BitsToF64(wv[0]);
                out_w[out_r0 * 128 + col0 + 1] = f16BitsToF64(wv[1]);
                out_w[out_r0 * 128 + col0 + 8] = f16BitsToF64(wv[2]);
                out_w[out_r0 * 128 + col0 + 9] = f16BitsToF64(wv[3]);
                out_w[out_r1 * 128 + col0 + 0] = f16BitsToF64(wv[4]);
                out_w[out_r1 * 128 + col0 + 1] = f16BitsToF64(wv[5]);
                out_w[out_r1 * 128 + col0 + 8] = f16BitsToF64(wv[6]);
                out_w[out_r1 * 128 + col0 + 9] = f16BitsToF64(wv[7]);
            }
        }
    }
}

pub fn fwht128_64(v: *[128]f64) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (i..i + h) |j| {
                const a = v[j];
                const b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    for (v) |*e| e.* *= inv_sqrt_128;
}
