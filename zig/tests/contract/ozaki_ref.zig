//! Exact 128-bit integer references (rn(sum_R x_k w_k)) and bit-level metrics for Ozaki-II.
const std = @import("std");
const tf = @import("tensorfold");
const contract = @import("contract");
const c = contract.spec;
const fmt = tf.exl3_projection.format;

pub const F32Diff = struct { worst_abs: f64, rel_rms: f64, max_ulp: u32 };

fn f32Signed(bits: u32) i64 {
    const mag: i64 = bits & 0x7fffffff;
    return if (bits >> 31 != 0) -mag else mag;
}

pub fn diffF32(got: []const u8, want: []const u8, n: usize) F32Diff {
    var worst: f64 = 0;
    var sum: f64 = 0;
    var ref: f64 = 0;
    var ulp: u32 = 0;
    for (0..n) |i| {
        const g = c.read(.f32, got, i);
        const w = c.read(.f32, want, i);
        const d = g - w;
        worst = @max(worst, @abs(d));
        sum += d * d;
        ref += w * w;
        const gb = std.mem.readInt(u32, got[4 * i ..][0..4], .little);
        const wb = std.mem.readInt(u32, want[4 * i ..][0..4], .little);
        ulp = @max(ulp, @as(u32, @intCast(@abs(f32Signed(gb) - f32Signed(wb)))));
    }
    const fn_: f64 = @floatFromInt(n);
    return .{ .worst_abs = worst, .rel_rms = @sqrt(sum / fn_) / @max(@sqrt(ref / fn_), 1e-30), .max_ulp = ulp };
}

pub fn diffF32ToF64(got: []const u8, ref: []const f64, n: usize) F32Diff {
    var worst: f64 = 0;
    var sum: f64 = 0;
    var mag: f64 = 0;
    var ulp: u32 = 0;
    for (0..n) |i| {
        const g: f64 = c.read(.f32, got, i);
        const w = ref[i];
        const d = g - w;
        worst = @max(worst, @abs(d));
        sum += d * d;
        mag += w * w;
        const gb = std.mem.readInt(u32, got[4 * i ..][0..4], .little);
        const rb: u32 = @bitCast(@as(f32, @floatCast(w)));
        ulp = @max(ulp, @as(u32, @intCast(@abs(f32Signed(gb) - f32Signed(rb)))));
    }
    const fn_: f64 = @floatFromInt(n);
    return .{ .worst_abs = worst, .rel_rms = @sqrt(sum / fn_) / @max(@sqrt(mag / fn_), 1e-30), .max_ulp = ulp };
}

pub const BfDiff = struct { elements: usize, bytes: usize };

pub fn diffBf16(got: []const u8, want: []const u8, n: usize) BfDiff {
    var elements: usize = 0;
    var bytes: usize = 0;
    for (0..n) |i| {
        const g0 = got[2 * i];
        const g1 = got[2 * i + 1];
        const w0 = want[2 * i];
        const w1 = want[2 * i + 1];
        if (g0 != w0 or g1 != w1) elements += 1;
        if (g0 != w0) bytes += 1;
        if (g1 != w1) bytes += 1;
    }
    return .{ .elements = elements, .bytes = bytes };
}

pub fn hadamard128F32(v: *[4][32]f32) void {
    var d: usize = 1;
    while (d < 32) : (d *= 2) {
        for (0..4) |j| {
            const old = v[j];
            for (0..32) |l| {
                const peer = old[l ^ d];
                v[j][l] = if ((l & d) != 0) peer - old[l] else old[l] + peer;
            }
        }
    }
    for (0..32) |l| {
        const a = v[0][l];
        const b = v[1][l];
        const cval = v[2][l];
        const dd = v[3][l];
        v[0][l] = a + b;
        v[1][l] = a - b;
        v[2][l] = cval + dd;
        v[3][l] = cval - dd;
        const e = v[0][l];
        const f = v[1][l];
        const g = v[2][l];
        const h = v[3][l];
        v[0][l] = e + g;
        v[1][l] = f + h;
        v[2][l] = e - g;
        v[3][l] = f - h;
    }
}

pub fn scaleVal(p: []const u16, i: usize, packed_signs: bool) f32 {
    if (packed_signs) return if (((p[i / 16] >> @intCast(i % 16)) & 1) != 0) -1.0 else 1.0;
    return @floatCast(@as(f16, @bitCast(p[i])));
}

/// GPU rot_in Hadamard in the exact same FP32 operation order, returning fp16 rotated rows.
pub fn rotInHalf(a: std.mem.Allocator, rows: usize, k: usize, x_bf16: []const u16, su: []const u16, su_signs: bool) ![]f16 {
    const out = try a.alloc(f16, rows * k);
    for (0..rows) |row| {
        var base: usize = 0;
        while (base < k) : (base += 128) {
            var v: [4][32]f32 = undefined;
            for (0..32) |l| for (0..4) |j| {
                const at = base + l + 32 * j;
                const xf: f32 = @bitCast(@as(u32, x_bf16[row * k + at]) << 16);
                v[j][l] = xf * scaleVal(su, at, su_signs);
            };
            hadamard128F32(&v);
            for (0..32) |l| for (0..4) |j| {
                out[row * k + base + l + 32 * j] = @floatCast(v[j][l] * @as(f32, 0.08838834764831845));
            };
        }
    }
    return out;
}

/// Single IEEE-754 RNE conversion of signed 128-bit integer * 2^-41 to normal FP32 (0 -> +0.0f).
pub fn i128ToF32Rne(val: i128) f32 {
    if (val == 0) return 0.0;
    const neg = val < 0;
    const mag: u128 = if (neg) ~@as(u128, @bitCast(val)) +% 1 else @as(u128, @bitCast(val));
    var msb: i32 = 127 - @as(i32, @intCast(@clz(mag)));
    var sig24: u32 = undefined;
    if (msb <= 23) {
        sig24 = @intCast(mag << @intCast(23 - msb));
    } else {
        const sh: u7 = @intCast(msb - 23);
        sig24 = @intCast((mag >> sh) & 0xFFFFFF);
        const rbit = ((mag >> (sh - 1)) & 1) != 0;
        const smask: u128 = if (sh == 1) 0 else (@as(u128, 1) << (sh - 1)) - 1;
        const sticky = (mag & smask) != 0;
        if (rbit and (sticky or (sig24 & 1) != 0)) sig24 += 1;
        if (sig24 == (@as(u32, 1) << 24)) {
            sig24 >>= 1;
            msb += 1;
        }
    }
    const exp_bits: u32 = @intCast(msb - 41 + 127);
    const bits: u32 = (if (neg) @as(u32, 0x80000000) else 0) | (exp_bits << 23) | (sig24 & 0x7FFFFF);
    return @bitCast(bits);
}

/// Exact i128 dot product of finite fp16 rotated rows with mul1 fp16 weights, rounded once to FP32.
pub fn exactSumsF32(a: std.mem.Allocator, rows: usize, k: usize, n: usize, xr_h: []const f16, w_h: []const f16, out: []f32) !void {
    const wq = try a.alloc(i128, w_h.len);
    defer a.free(wq);
    for (w_h, 0..) |v, i| wq[i] = @intFromFloat(@round(@as(f64, @floatCast(v)) * 131072.0));
    const xq = try a.alloc(i128, xr_h.len);
    defer a.free(xq);
    for (xr_h, 0..) |v, i| xq[i] = @intFromFloat(@round(std.math.ldexp(@as(f64, @floatCast(v)), 24)));
    const acc = try a.alloc(i128, n);
    defer a.free(acc);
    for (0..rows) |row| {
        @memset(acc, 0);
        for (0..k) |kk| {
            const xv = xq[row * k + kk];
            const wr = wq[kk * n ..][0..n];
            for (0..n) |nn| acc[nn] += xv * wr[nn];
        }
        for (0..n) |nn| out[row * n + nn] = i128ToF32Rne(acc[nn]);
    }
}

/// Deterministic ascending-k FP32 dot product for rows containing NaN/Inf.
pub fn nonFiniteSumsF32(rows: usize, k: usize, n: usize, xr_h: []const f16, w_h: []const f16, out: []f32) void {
    for (0..rows) |row| {
        for (0..n) |nn| {
            var acc: f32 = 0.0;
            for (0..k) |kk| acc += @as(f32, @floatCast(xr_h[row * k + kk])) * @as(f32, @floatCast(w_h[kk * n + nn]));
            out[row * n + nn] = acc;
        }
    }
}

/// Exact output rotation in GPU FP32 butterfly order + sv scale + optional bias, writing bf16 or f32 bytes.
pub fn finalExact(rows: usize, n: usize, sums_in: []const f32, sv: []const u16, sv_signs: bool, bias: ?[]const f16, out_f32: bool, out: []u8) void {
    for (0..rows) |row| {
        var base: usize = 0;
        while (base < n) : (base += 128) {
            var v: [4][32]f32 = undefined;
            for (0..32) |l| for (0..4) |j| {
                v[j][l] = sums_in[row * n + base + l + 32 * j];
            };
            hadamard128F32(&v);
            for (0..32) |l| for (0..4) |j| {
                const col = base + l + 32 * j;
                var val = (v[j][l] * @as(f32, 0.08838834764831845)) * scaleVal(sv, col, sv_signs);
                if (bias) |b| val += @as(f32, @floatCast(b[col]));
                if (out_f32) {
                    const bits: u32 = @bitCast(val);
                    std.mem.writeInt(u32, out[4 * (row * n + col) ..][0..4], bits, .little);
                } else {
                    const bits = c.toBf16(val);
                    std.mem.writeInt(u16, out[2 * (row * n + col) ..][0..2], bits, .little);
                }
            };
        }
    }
}

/// Exact FP64 sums (informational comparison only; use exactSumsF32 for exact assertions).
pub fn sums(a: std.mem.Allocator, rows: usize, k: usize, n: usize, x_rot: []const f16, w: []const f16, out: []f64) !void {
    const acc = try a.alloc(f64, n);
    defer a.free(acc);
    for (0..rows) |row| {
        @memset(acc, 0);
        for (0..k) |kk| {
            const xv: f64 = @floatCast(x_rot[row * k + kk]);
            const wr = w[kk * n ..][0..n];
            for (0..n) |nn| acc[nn] += xv * @as(f64, @floatCast(wr[nn]));
        }
        @memcpy(out[row * n ..][0..n], acc);
    }
}

/// Single IEEE-754 RNE conversion of signed 128-bit integer * 2^exp_shift to normal FP32 (0 -> +0.0f).
pub fn i128ToF32RneExp(val: i128, exp_shift: i32) f32 {
    if (val == 0) return 0.0;
    const neg = val < 0;
    const mag: u128 = if (neg) ~@as(u128, @bitCast(val)) +% 1 else @as(u128, @bitCast(val));
    var msb: i32 = 127 - @as(i32, @intCast(@clz(mag)));
    var sig24: u32 = undefined;
    if (msb <= 23) {
        sig24 = @intCast(mag << @intCast(23 - msb));
    } else {
        const sh: u7 = @intCast(msb - 23);
        sig24 = @intCast((mag >> sh) & 0xFFFFFF);
        const rbit = ((mag >> (sh - 1)) & 1) != 0;
        const smask: u128 = if (sh == 1) 0 else (@as(u128, 1) << (sh - 1)) - 1;
        const sticky = (mag & smask) != 0;
        if (rbit and (sticky or (sig24 & 1) != 0)) sig24 += 1;
        if (sig24 == (@as(u32, 1) << 24)) {
            sig24 >>= 1;
            msb += 1;
        }
    }
    const exp_bits: u32 = @intCast(msb + exp_shift + 127);
    const bits: u32 = (if (neg) @as(u32, 0x80000000) else 0) | (exp_bits << 23) | (sig24 & 0x7FFFFF);
    return @bitCast(bits);
}

test "i128ToF32Rne handles zero, shift regimes, ties-to-even, and exponent carry" {
    try std.testing.expectEqual(@as(u32, 0x00000000), @as(u32, @bitCast(i128ToF32Rne(0))));
    try std.testing.expectEqual(std.math.ldexp(@as(f32, 1.0), -41), i128ToF32Rne(1));
    try std.testing.expectEqual(-std.math.ldexp(@as(f32, 1.0), -41), i128ToF32Rne(-1));
    const exact_w = fmt.mul1WeightInt(0);
    try std.testing.expectEqual(@as(f32, -3.453125), i128ToF32Rne(@as(i128, exact_w) * (@as(i128, 1) << 24)));
    // Exact ties-to-even across sh = 1, 10, 31, 32, 33, 63, 64, 65 and exponent-increment carry.
    for ([_]u7{ 1, 10, 31, 32, 33, 63, 64, 65 }) |sh| {
        const base_even: u128 = (@as(u128, 0x800000) << sh);
        const half: u128 = @as(u128, 1) << (sh - 1);
        const base_odd: u128 = (@as(u128, 0x800001) << sh);
        const base_max: u128 = (@as(u128, 0xFFFFFF) << sh);
        const e_shift: i32 = -@as(i32, sh);
        const f_even: u32 = @bitCast(i128ToF32RneExp(@intCast(base_even + half), e_shift));
        const f_even_want: u32 = @bitCast(i128ToF32RneExp(@intCast(base_even), e_shift));
        try std.testing.expectEqual(f_even_want, f_even);
        const f_odd: u32 = @bitCast(i128ToF32RneExp(@intCast(base_odd + half), e_shift));
        const f_odd_want: u32 = @bitCast(i128ToF32RneExp(@intCast(@as(u128, 0x800002) << sh), e_shift));
        try std.testing.expectEqual(f_odd_want, f_odd);
        const f_carry: u32 = @bitCast(i128ToF32RneExp(@intCast(base_max + half), e_shift));
        const f_carry_want: u32 = @bitCast(i128ToF32RneExp(@intCast(@as(u128, 1) << (@as(u7, 24) + sh)), e_shift));
        try std.testing.expectEqual(f_carry_want, f_carry);
        const fn_carry: u32 = @bitCast(i128ToF32RneExp(-@as(i128, @intCast(base_max + half)), e_shift));
        try std.testing.expectEqual(f_carry_want | 0x80000000, fn_carry);
    }
}

const rot_scale: f32 = 0.08838834764831845;

fn clipF32(x: f32, lo: f32, hi: f32) f32 {
    if (std.math.isNan(x)) return x;
    return @min(@max(x, lo), hi);
}

fn actQuantExp(amax: f32) i32 {
    const b: u32 = @bitCast(@max(amax, @as(f32, 1e-4)) * (@as(f32, 1.0) / 448.0));
    const e: i32 = @as(i32, @intCast((b >> 23) & 0xFF)) - 127;
    return e + if ((b & 0x7FFFFF) != 0) @as(i32, 1) else 0;
}

fn pow2F32(e: i32) f32 {
    return @bitCast(@as(u32, @intCast(e + 127)) << 23);
}

fn rintEvenU32(x: f32) u32 {
    const fl = @floor(x);
    const frac = x - fl;
    const base: u32 = @intFromFloat(fl);
    if (frac > 0.5) return base + 1;
    if (frac < 0.5) return base;
    return if ((base & 1) != 0) base + 1 else base;
}

fn actQuantCode(a: f32, neg: bool) u32 {
    var b: u32 = @bitCast(a);
    b +%= 0x7FFFF + ((b >> 20) & 1);
    const cv: u32 = if (a < 0.015625)
        rintEvenU32(a * 512.0)
    else
        (((b >> 23) - 120) << 3) | ((b >> 20) & 7);
    return if (neg) (cv | 0x80) else cv;
}

fn actQuantVal(cv: u32) f32 {
    const hb: u16 = @intCast(((cv & 0x7F) << 7) | ((cv & 0x80) << 8));
    return @as(f32, @floatCast(@as(f16, @bitCast(hb)))) * 256.0;
}

/// Exact host SwiGLU * weight + E4M3 32-block act_quant matching tf_dsv41_x3_act & Ozaki MoE kernels.
pub fn moeActQuantSlot(
    gate_sums: []const f32,
    up_sums: []const f32,
    sv_g: []const u16,
    sv_g_signs: bool,
    sv_u: []const u16,
    sv_u_signs: bool,
    wt: f32,
    limit: f32,
    n: usize,
    silu_lut: ?[]const f32,
    out_bf16: []u16,
) void {
    var b: usize = 0;
    while (b < n) : (b += 128) {
        var hg: [4][32]f32 = undefined;
        var hu: [4][32]f32 = undefined;
        for (0..4) |j| for (0..32) |l| {
            hg[j][l] = gate_sums[b + l + 32 * j];
            hu[j][l] = up_sums[b + l + 32 * j];
        };
        hadamard128F32(&hg);
        hadamard128F32(&hu);
        for (0..4) |j| {
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            var bad = false;
            for (0..32) |l| {
                const col = b + l + 32 * j;
                const yg = c.fromBf16(c.toBf16((hg[j][l] * rot_scale) * scaleVal(sv_g, col, sv_g_signs)));
                const yu = c.fromBf16(c.toBf16((hu[j][l] * rot_scale) * scaleVal(sv_u, col, sv_u_signs)));
                const g = clipF32(yg, -std.math.inf(f32), limit);
                const u = clipF32(yu, -limit, limit);
                const silu = if (silu_lut) |lut| lut[c.toBf16(g)] else (g / (1.0 + @exp(-g)));
                const v = c.fromBf16(c.toBf16(silu * u * wt));
                vals[l] = v;
                if (std.math.isFinite(v)) {
                    const av = @abs(v);
                    if (av > amax) amax = av;
                } else {
                    bad = true;
                }
            }
            const sc_e = actQuantExp(amax);
            const inv_s = pow2F32(-sc_e);
            const fwd_s = pow2F32(sc_e);
            for (0..32) |l| {
                const col = b + l + 32 * j;
                const v = vals[l];
                const neg = (@as(u32, @bitCast(v)) >> 31) != 0;
                const q = actQuantVal(actQuantCode(@min(@abs(v) * inv_s, 448.0), neg)) * fwd_s;
                out_bf16[col] = c.toBf16(if (bad) std.math.nan(f32) else q);
            }
        }
    }
}

/// Exact host down rotate_out + 8-group binary-tree combine matching ex.combine and Ozaki MoE kernels.
pub fn moeCombine8Row(
    dn_sums: []const f32,
    picks: []const u32,
    sv_list: []const []const u16,
    sv_signs: []const bool,
    n: usize,
    topk: usize,
    experts: usize,
    out_f32: []f32,
) void {
    const per_group: usize = @max((experts + 7) / 8, 1);
    var b: usize = 0;
    while (b < n) : (b += 128) {
        var part: [128][8]f32 = @splat(@splat(0.0));
        for (0..topk) |k| {
            const id = picks[k];
            if (id >= experts) continue;
            const grp = id / per_group;
            var h: [4][32]f32 = undefined;
            for (0..4) |j| for (0..32) |l| {
                h[j][l] = dn_sums[k * n + b + l + 32 * j];
            };
            hadamard128F32(&h);
            for (0..4) |j| for (0..32) |l| {
                const col = b + l + 32 * j;
                const val = c.fromBf16(c.toBf16((h[j][l] * rot_scale) * scaleVal(sv_list[id], col, sv_signs[id])));
                part[l + 32 * j][grp] = @mulAdd(f32, 1.0, val, part[l + 32 * j][grp]);
            };
        }
        for (0..128) |q| {
            var w: usize = 8;
            while (w > 1) : (w /= 2) {
                for (0..w / 2) |i| part[q][i] = part[q][2 * i] + part[q][2 * i + 1];
            }
            out_f32[b + q] = part[q][0];
        }
    }
}

/// Exact uncontracted #11441 hc_post matching tf_exl3_hc_post_col and tf_ozms_hc_post_col.
pub fn hcPostRow(b_bf16: []const u16, res: []const u16, comb: []const f32, post: []const f32, n: usize, out: []u16) void {
    for (0..n) |col| {
        const b = c.fromBf16(b_bf16[col]);
        const r0 = c.fromBf16(res[col]);
        const r1 = c.fromBf16(res[n + col]);
        const r2 = c.fromBf16(res[2 * n + col]);
        const r3 = c.fromBf16(res[3 * n + col]);
        for (0..4) |k| {
            const p0 = comb[k] * r0;
            const p1 = comb[4 + k] * r1;
            const p2 = comb[8 + k] * r2;
            const p3 = comb[12 + k] * r3;
            const mm = ((p0 + p1) + p2) + p3;
            out[k * n + col] = c.toBf16(post[k] * b + mm);
        }
    }
}

test "Ozaki V2 S=6/7/8 CRT dynamic range bounds hold with zero overflow for all admitted K <= 8192" {
    const m6: u128 = 256 * 255 * 253 * 251 * 247 * 241;
    const m7: u128 = m6 * 239;
    const m8: u128 = m7 * 233;
    try std.testing.expectEqual(@as(u128, 246_767_740_327_680), m6);
    try std.testing.expectEqual(@as(u128, 58_977_489_938_315_520), m7);
    try std.testing.expectEqual(@as(u128, 13_741_755_155_627_516_160), m8);
    // Worst-case K=8192, bx=30, |w_int| <= 452,608 fits strictly inside M_8 / 2.
    const worst_k8192: u128 = 8192 * (@as(u128, 1) << 30) * 452_608;
    try std.testing.expect(worst_k8192 < m8 / 2);
}
