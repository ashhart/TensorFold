//! Independent CPU 384-bit Kulisch oracle and helpers for metal_fitq2_exact_nax.zig.
const std = @import("std");
const tf = @import("tensorfold");
const fitq = tf.fitq;

pub fn randNext(s: *u32) u32 {
    var x = s.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s.* = x;
    return x;
}

pub fn f32Bits(x: f32) u32 {
    return @bitCast(x);
}

/// Independent CPU 384-bit exact Kulisch accumulator (anchored at 2^-150) for 0-ULP oracle.
pub const CpuKulisch = struct {
    w: [12]u32 = @splat(0),
    nf: u32 = 0,

    pub fn addF32MulI32(self: *CpuKulisch, x: f32, coeff: i32) void {
        if (coeff == 0) return;
        const ub: u32 = @bitCast(x);
        const eb = (ub >> 23) & 0xFF;
        const mt = ub & 0x7FFFFF;
        const sgn = ub >> 31;
        if (eb == 0xFF) {
            if (mt != 0) {
                self.nf |= 4;
            } else {
                const neg_inf = (sgn ^ @intFromBool(coeff < 0)) != 0;
                self.nf |= if (neg_inf) 2 else 1;
            }
            return;
        }
        if (eb == 0 and mt == 0) return;
        var m24: u32 = if (eb == 0) mt else (mt | 0x800000);
        var e: i32 = if (eb == 0) -149 else (@as(i32, @intCast(eb)) - 150);
        const tz: u5 = @intCast(@ctz(m24));
        m24 >>= tz;
        e += tz;
        const val: i64 = (if (sgn != 0) -@as(i64, m24) else @as(i64, m24)) * @as(i64, coeff);
        self.addI64At(val, e + 150);
    }

    pub fn addI64At(self: *CpuKulisch, val: i64, bit_pos: i32) void {
        if (val == 0) return;
        const neg = val < 0;
        const mag: u64 = if (neg) (0 -% @as(u64, @bitCast(val))) else @as(u64, @bitCast(val));
        const wi: i32 = bit_pos >> 5;
        const bi: u6 = @intCast(bit_pos & 31);
        const parts = [3]u64{ (mag << bi) & 0xFFFFFFFF, ((mag << bi) >> 32) & 0xFFFFFFFF, if (bi == 0) 0 else (mag >> @intCast(64 - @as(u7, bi))) };
        if (!neg) {
            var carry: u64 = 0;
            for (0..3) |i| {
                const idx = wi + @as(i32, @intCast(i));
                if (idx >= 0 and idx < 12) {
                    const ui: usize = @intCast(idx);
                    const s = @as(u64, self.w[ui]) + parts[i] + carry;
                    self.w[ui] = @truncate(s);
                    carry = s >> 32;
                }
            }
            var idx = wi + 3;
            while (idx < 12 and carry != 0) : (idx += 1) {
                if (idx >= 0) {
                    const ui: usize = @intCast(idx);
                    const s = @as(u64, self.w[ui]) + carry;
                    self.w[ui] = @truncate(s);
                    carry = s >> 32;
                }
            }
        } else {
            var borrow: u64 = 0;
            for (0..3) |i| {
                const idx = wi + @as(i32, @intCast(i));
                if (idx >= 0 and idx < 12) {
                    const ui: usize = @intCast(idx);
                    const sub = parts[i] + borrow;
                    const cur = @as(u64, self.w[ui]);
                    if (cur >= sub) {
                        self.w[ui] = @truncate(cur - sub);
                        borrow = 0;
                    } else {
                        self.w[ui] = @truncate(cur + 0x100000000 - sub);
                        borrow = 1;
                    }
                }
            }
            var idx = wi + 3;
            while (idx < 12 and borrow != 0) : (idx += 1) {
                if (idx >= 0) {
                    const ui: usize = @intCast(idx);
                    const cur = @as(u64, self.w[ui]);
                    if (cur >= borrow) {
                        self.w[ui] = @truncate(cur - borrow);
                        borrow = 0;
                    } else {
                        self.w[ui] = @truncate(cur + 0x100000000 - borrow);
                        borrow = 1;
                    }
                }
            }
        }
    }

    pub fn roundToF32(self: CpuKulisch, unit: f32, s_row: f32) f32 {
        if (self.nf != 0) {
            if ((self.nf & 4) != 0 or (self.nf & 3) == 3) return @bitCast(@as(u32, 0x7FC00000));
            const ub = f32Bits(unit);
            const sb = f32Bits(s_row);
            if (((ub >> 23) & 0xFF) == 0xFF or ((sb >> 23) & 0xFF) == 0xFF) return @bitCast(@as(u32, 0x7FC00000));
            if (unit == 0 or s_row == 0) return @bitCast(@as(u32, 0x7FC00000));
            const inf_neg: u32 = @intFromBool(((self.nf & 2) != 0) != (((ub ^ sb) >> 31) != 0));
            return @bitCast((inf_neg << 31) | 0x7F800000);
        }
        const neg: u32 = (self.w[11] >> 31) & 1;
        var m: [12]u32 = self.w;
        if (neg != 0) {
            var carry: u64 = 1;
            for (0..12) |i| {
                const v = @as(u64, ~self.w[i]) + carry;
                m[i] = @truncate(v);
                carry = v >> 32;
            }
        }
        var top: i32 = -1;
        var ti: i32 = 11;
        while (ti >= 0) : (ti -= 1) {
            if (m[@intCast(ti)] != 0) {
                top = ti;
                break;
            }
        }
        if (top < 0) {
            const ub = f32Bits(unit);
            const sb = f32Bits(s_row);
            if (((ub >> 23) & 0xFF) == 0xFF or ((sb >> 23) & 0xFF) == 0xFF) return @bitCast(@as(u32, 0x7FC00000));
        }
        if (top < 0 or unit == 0 or s_row == 0) return 0.0;
        const msb_bit: i32 = top * 32 + (31 - @as(i32, @clz(m[@intCast(top)])));
        var low_bit: i32 = msb_bit - 126;
        if (low_bit < 0) low_bit = 0;
        const lw: i32 = low_bit >> 5;
        const lb: u5 = @intCast(low_bit & 31);
        var ext = [4]u32{ 0, 0, 0, 0 };
        for (0..4) |i| {
            const idx = lw + @as(i32, @intCast(i));
            const lo_w: u32 = if (idx >= 0 and idx < 12) m[@intCast(idx)] else 0;
            const hi_w: u32 = if (idx + 1 >= 0 and idx + 1 < 12) m[@intCast(idx + 1)] else 0;
            ext[i] = if (lb == 0) lo_w else ((lo_w >> lb) | (hi_w << @intCast(32 - @as(u6, lb))));
        }
        var sticky: u32 = 0;
        for (0..@as(usize, @intCast(lw))) |i| if (m[i] != 0) {
            sticky = 1;
        };
        if (lb != 0 and lw < 12 and (m[@intCast(lw)] & ((@as(u32, 1) << lb) - 1)) != 0) sticky = 1;
        if (sticky != 0) ext[0] |= 1;
        const mag128: u128 = @as(u128, ext[0]) | (@as(u128, ext[1]) << 32) | (@as(u128, ext[2]) << 64) | (@as(u128, ext[3]) << 96);
        return roundU128Prod(mag128, neg, low_bit - 150, unit, s_row);
    }
};

pub fn roundU128Prod(mag: u128, neg: u32, exp2: i32, unit: f32, s_row: f32) f32 {
    const ub = f32Bits(unit);
    const sb = f32Bits(s_row);
    const sign: u32 = ((ub ^ sb) >> 31) ^ neg;
    const u_eb = (ub >> 23) & 0xFF;
    const s_eb = (sb >> 23) & 0xFF;
    if (u_eb == 0xFF or s_eb == 0xFF) return @bitCast(@as(u32, 0x7FC00000));
    const u_m: u32 = if (u_eb == 0) (ub & 0x7FFFFF) else ((ub & 0x7FFFFF) | 0x800000);
    const u_e: i32 = if (u_eb == 0) -149 else (@as(i32, @intCast(u_eb)) - 150);
    const s_m: u32 = if (s_eb == 0) (sb & 0x7FFFFF) else ((sb & 0x7FFFFF) | 0x800000);
    const s_e: i32 = if (s_eb == 0) -149 else (@as(i32, @intCast(s_eb)) - 150);
    const p: u128 = @as(u128, u_m) * @as(u128, s_m);
    const lo: u128 = (mag & 0xFFFFFFFFFFFFFFFF) * p;
    const hi_raw: u128 = (mag >> 64) * p;
    const w1_sum: u128 = hi_raw + (lo >> 64);
    var w: u128 = (lo & 0xFFFFFFFFFFFFFFFF) | ((w1_sum & 0xFFFFFFFFFFFFFFFF) << 64);
    const w2: u64 = @truncate(w1_sum >> 64);
    var e: i32 = exp2 + u_e + s_e;
    if (w == 0 and w2 == 0) return @bitCast(sign << 31);
    if (w2 != 0) {
        const s: u7 = @intCast(64 - @clz(w2));
        const st: u128 = if ((w & 0xFFFFFFFFFFFFFFFF) != 0) 1 else 0;
        w = (w >> s) | (@as(u128, w2) << @intCast(128 - @as(u8, s))) | st;
        e += s;
    }
    const msb: i32 = 127 - @as(i32, @clz(w));
    const out_e: i32 = e + msb;
    var sh: i32 = msb - 23;
    if (out_e < -126) {
        const sub_sh: i32 = -149 - e;
        if (sub_sh > 128) return @bitCast(sign << 31);
        sh = sub_sh;
    }
    var m24: u32 = 0;
    var rbit: u32 = 0;
    var sticky: u32 = 0;
    if (sh <= 0) {
        m24 = @truncate(w << @intCast(-sh));
    } else if (sh < 128) {
        const us: u7 = @intCast(sh);
        m24 = @truncate(w >> us);
        rbit = @truncate((w >> (us - 1)) & 1);
        if (us > 1) {
            const mask = (@as(u128, 1) << (us - 1)) - 1;
            sticky = if ((w & mask) != 0) 1 else 0;
        }
    } else if (sh == 128) {
        rbit = @truncate(w >> 127);
        sticky = if ((w & ((@as(u128, 1) << 127) - 1)) != 0) 1 else 0;
    } else {
        sticky = 1;
    }
    if (rbit != 0 and (sticky != 0 or (m24 & 1) != 0)) m24 += 1;
    if (m24 == 0) return @bitCast(sign << 31);
    var res_e: i32 = if (out_e < -126) -126 else out_e;
    if (out_e < -126 and m24 >= 0x800000) return @bitCast((sign << 31) | 0x00800000);
    if (out_e < -126) return @bitCast((sign << 31) | m24);
    if (m24 >= 0x1000000) {
        m24 >>= 1;
        res_e += 1;
    }
    if (res_e > 127) return @bitCast((sign << 31) | 0x7F800000);
    const eb: u32 = @intCast(res_e + 127);
    return @bitCast((sign << 31) | (eb << 23) | (m24 & 0x7FFFFF));
}

pub fn cpuOracleRow(a: std.mem.Allocator, x_row: []const f32, w_bytes: []const u8, scales: []const f32, n: usize, k: usize, code: u32, out: []f32) !void {
    const unit: f32 = if (code == 15) 1.0 else @bitCast((@as(fitq.Code2, @fromBackingInt(@intCast(code)))).spec().unit_bits);
    const cfloor: i32 = if (code == 15) 128 else ((@as(fitq.Code2, @fromBackingInt(@intCast(code)))).spec().centre256 >> 8);
    const hc: i32 = if (code == 15) 0 else (((@as(fitq.Code2, @fromBackingInt(@intCast(code)))).spec().centre256 >> 7) & 1);
    const u_half: f32 = std.math.ldexp(unit, -1);
    const k_tiles = k / 16;
    const n_tiles = n / 16;
    if (code == 15) {
        for (0..n) |col| {
            var kul = CpuKulisch{};
            for (0..k) |kk| kul.addF32MulI32(x_row[kk], 2 * (@as(i32, w_bytes[col * k + kk]) - cfloor) - hc);
            out[col] = kul.roundToF32(u_half, scales[col]);
        }
        return;
    }
    const spec = (@as(fitq.Code2, @fromBackingInt(@intCast(code)))).spec();
    const tb: usize = @as(usize, spec.W) * 4;
    const enum_code: fitq.Code2 = @fromBackingInt(@intCast(code));
    const qbuf = try a.alloc(u8, 256);
    defer a.free(qbuf);
    for (0..n_tiles) |nt| {
        for (0..16) |r| {
            var kul = CpuKulisch{};
            for (0..k_tiles) |kt| {
                const off = (kt * n_tiles + nt) * tb;
                fitq.codes2.decodeTile(enum_code, w_bytes[off .. off + tb], qbuf[0..256]);
                for (0..16) |kk| {
                    const q: i32 = qbuf[r * 16 + kk];
                    kul.addF32MulI32(x_row[kt * 16 + kk], 2 * (q - cfloor) - hc);
                }
            }
            const col = nt * 16 + r;
            out[col] = kul.roundToF32(u_half, scales[col]);
        }
    }
}

pub fn equalBits(got: []const f32, want: []const f32, label: []const u8) !void {
    for (got, want, 0..) |g, w, i| {
        const gb = f32Bits(g);
        const wb = f32Bits(w);
        if (gb != wb) {
            if (std.math.isNan(g) and std.math.isNan(w)) continue;
            std.debug.print("FAIL {s} idx={d} got=0x{x:0>8} ({d}) want=0x{x:0>8} ({d})\n", .{ label, i, gb, g, wb, w });
            return error.ExactMismatch;
        }
    }
}

/// sub_sh == 128 must round the 2^-149 bit, not flush it: w = 2^127 + 1 -> +-0x00000001.
pub fn selfCheckSubSh128() !void {
    const mag: u128 = (@as(u128, 1) << 127) | 1;
    const tiny: f32 = @bitCast(@as(u32, 0x00000001));
    if (f32Bits(roundU128Prod(mag, 0, 21, tiny, tiny)) != 0x00000001) return error.SubSh128Mismatch;
    if (f32Bits(roundU128Prod(mag, 1, 21, tiny, tiny)) != 0x80000001) return error.SubSh128Mismatch;
    std.debug.print("PASS FITQ2 EXACT math: sub_sh==128 w=2^127+1 -> +-0x00000001\n", .{});
}

/// 0 * Inf and 0 * NaN must be NaN, not zero, on empty accumulators.
pub fn selfCheckZeroNonFinite() !void {
    const inf: f32 = @bitCast(@as(u32, 0x7F800000));
    const nan: f32 = @bitCast(@as(u32, 0x7FC00000));
    var k = CpuKulisch{};
    if (f32Bits(k.roundToF32(inf, 1.0)) != 0x7FC00000) return error.ZeroNonFiniteMismatch;
    if (f32Bits(k.roundToF32(nan, 1.0)) != 0x7FC00000) return error.ZeroNonFiniteMismatch;
    if (f32Bits(k.roundToF32(1.0, inf)) != 0x7FC00000) return error.ZeroNonFiniteMismatch;
    if (f32Bits(k.roundToF32(1.0, nan)) != 0x7FC00000) return error.ZeroNonFiniteMismatch;
    if (f32Bits(roundU128Prod(0, 0, 0, inf, 1.0)) != 0x7FC00000) return error.ZeroNonFiniteMismatch;
    if (f32Bits(roundU128Prod(0, 0, 0, 1.0, nan)) != 0x7FC00000) return error.ZeroNonFiniteMismatch;
    std.debug.print("PASS FITQ2 EXACT math: 0*Inf and 0*NaN -> NaN\n", .{});
}

test "FITQ2 exact math: sub_sh == 128 keeps +-2^-149" {
    try selfCheckSubSh128();
}

test "FITQ2 exact math: zero times Inf/NaN is NaN" {
    try selfCheckZeroNonFinite();
}
