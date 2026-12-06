//! Independent decoded-code and FP64 rotation fixtures for the stored TFQ3 format.
const std = @import("std");
const check = @import("tfq3_check.zig");
const plan = @import("tfq3_plan.zig");
pub const Q27PwV3Tables = extern struct {
    magic: u32,
    version: u32,
    a3: f32,
    b3: f32,
    a4: f32,
    b4: f32,
    a5: f32,
    b5: f32,
    pad0: [8]u32,
    lut3: [256]u32,
    lut4: [1024]u32,
    lut5: [1024]u32,
    c64_3: [64][4]u16,
    c64_4: [64][4]u16,
    c64_5: [64][4]u16,
};

pub fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% 0x7fff +% lsb) >> 16);
}

pub fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

pub fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

pub fn f16BitsToF32(b: u16) f32 {
    const h: f16 = @bitCast(b);
    return @floatCast(h);
}

pub fn packHalf2(a: f32, b: f32) u32 {
    return @as(u32, f32ToF16Bits(a)) | (@as(u32, f32ToF16Bits(b)) << 16);
}

pub fn unpackHalf2(u: u32) [2]f32 {
    return .{ f16BitsToF32(@truncate(u)), f16BitsToF32(@truncate(u >> 16)) };
}

pub fn pwSgn(seed: u32, i: u32) f64 {
    const h = (seed ^ i) *% 2654435761;
    return if (((h >> 31) & 1) != 0) -1.0 else 1.0;
}

pub fn fwht128(v: *[128]f64) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const s = 1.0 / @sqrt(128.0);
    for (v) |*e| e.* *= s;
}

pub fn makeTables(rng: std.Random) Q27PwV3Tables {
    var t: Q27PwV3Tables = std.mem.zeroes(Q27PwV3Tables);
    t.magic = check.magic_v3_tables;
    t.version = check.format_version;
    for (&t.lut3) |*e| e.* = packHalf2(@as(f32, @floatFromInt(rng.intRangeAtMost(i8, -8, 8))) / 16, @as(f32, @floatFromInt(rng.intRangeAtMost(i8, -8, 8))) / 16);
    for (&t.lut4) |*e| e.* = packHalf2(@as(f32, @floatFromInt(rng.intRangeAtMost(i8, -8, 8))) / 16, @as(f32, @floatFromInt(rng.intRangeAtMost(i8, -8, 8))) / 16);
    for (&t.lut5) |*e| e.* = packHalf2(@as(f32, @floatFromInt(rng.intRangeAtMost(i8, -8, 8))) / 16, @as(f32, @floatFromInt(rng.intRangeAtMost(i8, -8, 8))) / 16);
    for (0..64) |i| {
        const s0 = 0.5;
        const s1 = 0.5;
        const b0 = 0.125;
        const b1 = 0.125;
        const row = [4]u16{ f32ToF16Bits(s0), f32ToF16Bits(s1), f32ToF16Bits(b0), f32ToF16Bits(b1) };
        t.c64_3[i] = row;
        t.c64_4[i] = row;
        t.c64_5[i] = row;
    }
    return t;
}

fn decodeQ8(bits: u8, st: *u32, c0: u32, c1: u32, t: *const Q27PwV3Tables) [8]f64 {
    const s0 = st.*;
    var q: [8]f64 = undefined;
    var cs: [4]f32 = undefined;
    var cs2: [4]f32 = undefined;
    var p0: [2]f32 = undefined;
    var p1: [2]f32 = undefined;
    var p2: [2]f32 = undefined;
    var p3: [2]f32 = undefined;
    if (bits == 4) {
        const wc = c0;
        const h0 = s0 *% 0x9E3779B1;
        const h1 = ((s0 << 8) | (wc >> 24)) *% 0x9E3779B1;
        const h2 = ((s0 << 16) | (wc >> 16)) *% 0x9E3779B1;
        const h3 = ((s0 << 24) | (wc >> 8)) *% 0x9E3779B1;
        st.* = wc;
        for (0..4) |j| {
            cs[j] = f16BitsToF32(t.c64_4[(h0 >> 16) & 63][j]);
            cs2[j] = f16BitsToF32(t.c64_4[(h2 >> 16) & 63][j]);
        }
        p0 = unpackHalf2(t.lut4[(((wc >> 24) << 2) ^ (h0 >> 22)) & 1023]);
        p1 = unpackHalf2(t.lut4[((((wc >> 16) & 255) << 2) ^ (h1 >> 22)) & 1023]);
        p2 = unpackHalf2(t.lut4[((((wc >> 8) & 255) << 2) ^ (h2 >> 22)) & 1023]);
        p3 = unpackHalf2(t.lut4[(((wc & 255) << 2) ^ (h3 >> 22)) & 1023]);
    } else if (bits == 3) {
        const m24 = c0;
        const h0 = s0 *% 0x9E3779B1;
        const h1 = ((s0 << 6) | (m24 >> 18)) *% 0x9E3779B1;
        const h2 = ((s0 << 12) | (m24 >> 12)) *% 0x9E3779B1;
        const h3 = ((s0 << 18) | (m24 >> 6)) *% 0x9E3779B1;
        st.* = (s0 << 24) | m24;
        for (0..4) |j| {
            cs[j] = f16BitsToF32(t.c64_3[(h0 >> 16) & 63][j]);
            cs2[j] = f16BitsToF32(t.c64_3[(h2 >> 16) & 63][j]);
        }
        p0 = unpackHalf2(t.lut3[(((m24 >> 16) & 0xFC) ^ (h0 >> 24)) & 255]);
        p1 = unpackHalf2(t.lut3[(((m24 >> 10) & 0xFC) ^ (h1 >> 24)) & 255]);
        p2 = unpackHalf2(t.lut3[(((m24 >> 4) & 0xFC) ^ (h2 >> 24)) & 255]);
        p3 = unpackHalf2(t.lut3[(((m24 << 2) & 0xFC) ^ (h3 >> 24)) & 255]);
    } else {
        const hi8 = c0;
        const lo32 = c1;
        const b0 = ((hi8 << 2) | (lo32 >> 30)) & 1023;
        const b1 = (lo32 >> 20) & 1023;
        const b2 = (lo32 >> 10) & 1023;
        const b3 = lo32 & 1023;
        const h0 = s0 *% 0x9E3779B1;
        const h1 = ((s0 << 10) | b0) *% 0x9E3779B1;
        const h2 = ((s0 << 20) | (hi8 << 12) | (lo32 >> 20)) *% 0x9E3779B1;
        const h3 = ((s0 << 30) | (hi8 << 22) | (lo32 >> 10)) *% 0x9E3779B1;
        st.* = lo32;
        for (0..4) |j| {
            cs[j] = f16BitsToF32(t.c64_5[(h0 >> 16) & 63][j]);
            cs2[j] = f16BitsToF32(t.c64_5[(h2 >> 16) & 63][j]);
        }
        p0 = unpackHalf2(t.lut5[(b0 ^ (h0 >> 22)) & 1023]);
        p1 = unpackHalf2(t.lut5[(b1 ^ (h1 >> 22)) & 1023]);
        p2 = unpackHalf2(t.lut5[(b2 ^ (h2 >> 22)) & 1023]);
        p3 = unpackHalf2(t.lut5[(b3 ^ (h3 >> 22)) & 1023]);
    }
    q[0] = @as(f64, p0[0]) * cs[0] + cs[2];
    q[1] = @as(f64, p0[1]) * cs[1] + cs[3];
    q[2] = @as(f64, p1[0]) * cs[0] + cs[2];
    q[3] = @as(f64, p1[1]) * cs[1] + cs[3];
    q[4] = @as(f64, p2[0]) * cs2[0] + cs2[2];
    q[5] = @as(f64, p2[1]) * cs2[1] + cs2[3];
    q[6] = @as(f64, p3[0]) * cs2[0] + cs2[2];
    q[7] = @as(f64, p3[1]) * cs2[1] + cs2[3];
    return q;
}

/// CPU fp64 reference matching TFQ3 rotated decode + inverse FWHT-128 + `sr_split` sign unflip.
pub fn cpuTfq3Ref(
    a: std.mem.Allocator,
    bits: u8,
    n: usize,
    k: usize,
    sr_split: usize,
    words: []const u32,
    scales: []const u16,
    t: *const Q27PwV3Tables,
    x_bf16: []const u16,
    rows: usize,
    magnitudes: ?[]f64,
) ![]f64 {
    const n_bc = k / 128;
    const wpb: usize = @as(usize, bits) * 2;
    const w_rot = try a.alloc(f64, n * k);
    defer a.free(w_rot);
    @memset(w_rot, 0.0);

    for (0..n / 16) |strip| {
        const w_base = words[strip * n_bc * wpb * 32 ..];
        const s_base = scales[(strip / 8) * n_bc ..];
        for (0..32) |lane| {
            const hx: usize = (lane & 8) + ((lane & 1) << 2);
            const hy: usize = ((lane & 16) >> 2) | ((lane >> 1) & 3);
            var st: u32 = 0x13579BDF ^ (@as(u32, @intCast(lane)) *% 0x9E3779B1);
            for (0..n_bc) |bc| {
                const sc: f64 = f16BitsToF32(s_base[bc]);
                for (0..2) |h| {
                    var q_sets: [4][8]f64 = undefined;
                    if (bits == 4) {
                        const off = (bc * 2 + h) * 32 * 4 + lane * 4;
                        for (0..4) |j| q_sets[j] = decodeQ8(4, &st, w_base[off + j], 0, t);
                    } else if (bits == 3) {
                        const blk = w_base[(bc * 6 + h * 3) * 32 + lane ..];
                        const a0 = blk[0];
                        const a1 = blk[32];
                        const a2 = blk[64];
                        q_sets[0] = decodeQ8(3, &st, a0 >> 8, 0, t);
                        q_sets[1] = decodeQ8(3, &st, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFF, 0, t);
                        q_sets[2] = decodeQ8(3, &st, ((a1 << 8) | (a2 >> 24)) & 0xFFFFFF, 0, t);
                        q_sets[3] = decodeQ8(3, &st, a2 & 0xFFFFFF, 0, t);
                    } else {
                        const blk = w_base[(bc * 10 + h * 5) * 32 + lane ..];
                        const w0 = blk[0];
                        const w1 = blk[32];
                        const w2 = blk[64];
                        const w3 = blk[96];
                        const w4 = blk[128];
                        q_sets[0] = decodeQ8(5, &st, w0 >> 24, (w0 << 8) | (w1 >> 24), t);
                        q_sets[1] = decodeQ8(5, &st, (w1 >> 16) & 255, (w1 << 16) | (w2 >> 16), t);
                        q_sets[2] = decodeQ8(5, &st, (w2 >> 8) & 255, (w2 << 24) | (w3 >> 8), t);
                        q_sets[3] = decodeQ8(5, &st, w3 & 255, w4, t);
                    }
                    for (0..4) |j| {
                        const cb = bc * 128 + h * 64 + j * 16 + hx;
                        const r0 = strip * 16 + hy;
                        const r1 = r0 + 8;
                        for (0..4) |e| {
                            w_rot[r0 * k + cb + e] = q_sets[j][e] * sc;
                            w_rot[r1 * k + cb + e] = q_sets[j][4 + e] * sc;
                        }
                    }
                }
            }
        }
    }

    const out = try a.alloc(f64, rows * n);
    const x_rot = try a.alloc(f64, k);
    defer a.free(x_rot);
    for (0..rows) |m| {
        for (0..n_bc) |bc| {
            var blk: [128]f64 = undefined;
            for (0..128) |i| {
                const c = bc * 128 + i;
                blk[i] = @as(f64, bf16ToF32(x_bf16[m * k + c])) * pwSgn(0x12345678, @intCast(c));
            }
            fwht128(&blk);
            for (0..128) |i| x_rot[bc * 128 + i] = blk[i];
        }
        var x_magnitude: f64 = 0;
        for (x_rot) |value| x_magnitude += @abs(value);
        for (0..n / 128) |br| {
            var term_magnitude: f64 = 0;
            var yb: [128]f64 = undefined;
            for (0..128) |i| {
                const r = br * 128 + i;
                var acc: f64 = 0.0;
                for (0..k) |c| {
                    acc += w_rot[r * k + c] * x_rot[c];
                    term_magnitude += @abs(w_rot[r * k + c]) * @max(@abs(x_rot[c]), x_magnitude * 0x1p-24);
                }
                yb[i] = acc;
            }
            fwht128(&yb);
            const r0 = br * 128;
            const sr0 = plan.signRow(@intCast(r0), @intCast(sr_split));
            for (0..128) |i| {
                out[m * n + r0 + i] = yb[i] * pwSgn(0x9E3779B9, @intCast(sr0 + i));
                if (magnitudes) |mag| mag[m * n + r0 + i] = term_magnitude / @sqrt(128.0);
            }
        }
    }
    return out;
}
