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
