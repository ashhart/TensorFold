//! Independent CPU FP64/Kulisch oracle and packed-weight fixtures for NemoChonk FITQ 2.0.
const std = @import("std");
const tf = @import("tensorfold");
const fitq = tf.fitq;

pub const inv_sqrt128: f32 = @bitCast(@as(u32, 0x3db504f3));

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

pub fn bf16OfF32(x: f32) u16 {
    const u = f32Bits(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

pub fn f32OfBf16(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

pub fn bf16RoundF64(x: f64) f64 {
    return f32OfBf16(bf16OfF32(@floatCast(x)));
}

/// Exact 384-bit Kulisch accumulator anchored at 2^-150, independent of GPU buffers.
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
        if (sub_sh >= 128) return @bitCast(sign << 31);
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

pub const PackedDense = struct {
    streams: []u8,
    s_row: []u8,
    sign_in: ?[]u8,
    out_signs: []u8,
    n: u32,
    k: u32,
    code: u32,
    rot_in: u32,
    rot_out: u32,

    pub fn deinit(d: *PackedDense, a: std.mem.Allocator) void {
        a.free(d.streams);
        a.free(d.s_row);
        if (d.sign_in) |v| a.free(v);
        a.free(d.out_signs);
    }
};

pub fn makePackedDense(a: std.mem.Allocator, n: u32, k: u32, code: u32, rot_in: u32, rot_out: u32, seed: u32, with_sign: bool) !PackedDense {
    const spec = (@as(fitq.Code2, @fromBackingInt(@intCast(@as(u8, @intCast(code)))))).spec();
    const tile_bytes: usize = @as(usize, spec.W) * 4;
    const tiles: usize = @as(usize, n / 16) * @as(usize, k / 16);
    const streams = try a.alloc(u8, tiles * tile_bytes);
    errdefer a.free(streams);
    var s = seed;
    for (streams) |*b| b.* = @truncate(randNext(&s));
    const s_row = try a.alloc(u8, @as(usize, n) * 4);
    errdefer a.free(s_row);
    for (0..n) |i| {
        const v: f32 = 0.01 + @as(f32, @floatFromInt((i * 13 + 7) % 37)) * 0.001;
        std.mem.writeInt(u32, s_row[i * 4 ..][0..4], @bitCast(v), .little);
    }
    var sign_in: ?[]u8 = null;
    if (with_sign) {
        const b = try a.alloc(u8, (k + 31) / 32 * 4);
        errdefer a.free(b);
        for (b) |*v| v.* = @truncate(randNext(&s));
        sign_in = b;
    }
    const out_signs = try a.alloc(u8, (n + 31) / 32 * 4);
    errdefer a.free(out_signs);
    @memset(out_signs, 0);
    if (rot_out == 128) for (out_signs) |*v| {
        v.* = @truncate(randNext(&s));
    };
    return .{ .streams = streams, .s_row = s_row, .sign_in = sign_in, .out_signs = out_signs, .n = n, .k = k, .code = code, .rot_in = rot_in, .rot_out = rot_out };
}

fn signBit(bits: []const u8, i: usize) bool {
    const w = std.mem.readInt(u32, bits[(i >> 5) * 4 ..][0..4], .little);
    return ((w >> @intCast(i & 31)) & 1) != 0;
}

pub fn clampedRelu2F32(x: f32, clamp_scale: f32) f32 {
    if (!(x > 0.0)) return 0.0;
    const c = f32OfBf16(bf16OfF32(clamp_scale * std.math.tanh(x / clamp_scale)));
    return c * c;
}

/// The encoder's unnormalised FWHT-128 and input signs in the kernel's exact butterfly order.
pub fn rotateInput(x_bf16: []const u16, sign_in: ?[]const u8, rows: usize, k: usize, clamp_scale: f32, out: []f32) void {
    std.debug.assert(out.len == rows * k);
    for (0..rows) |r| {
        for (0..k / 128) |blk| {
            const base = blk * 128;
            var v: [4][32]f32 = undefined;
            for (0..32) |lane| for (0..4) |q| {
                const c = base + lane + q * 32;
                var val = f32OfBf16(x_bf16[r * k + c]);
                if (clamp_scale > 0.0) val = f32OfBf16(bf16OfF32(clampedRelu2F32(val, clamp_scale)));
                if (sign_in) |si| if (signBit(si, c)) {
                    val = -val;
                };
                v[q][lane] = val;
            };
            for ([_]usize{ 1, 2, 4, 8, 16 }) |d| {
                var nv: [4][32]f32 = undefined;
                for (0..4) |q| for (0..32) |lane| {
                    const peer = v[q][lane ^ d];
                    nv[q][lane] = if ((lane & d) != 0) peer - v[q][lane] else v[q][lane] + peer;
                };
                v = nv;
            }
            for (0..32) |lane| {
                const a0 = v[0][lane] + v[1][lane];
                const a1 = v[0][lane] - v[1][lane];
                const a2 = v[2][lane] + v[3][lane];
                const a3 = v[2][lane] - v[3][lane];
                out[r * k + base + lane] = a0 + a2;
                out[r * k + base + lane + 32] = a1 + a3;
                out[r * k + base + lane + 64] = a0 - a2;
                out[r * k + base + lane + 96] = a1 - a3;
            }
        }
    }
}

pub fn fwht128Kernel(src: []const f32, dst: []f32) void {
    std.debug.assert(src.len == 128 and dst.len == 128);
    var v: [4][32]f32 = undefined;
    for (0..4) |q| {
        for (0..32) |lane| v[q][lane] = src[lane + q * 32];
    }
    for ([_]usize{ 1, 2, 4, 8, 16 }) |d| {
        var nv: [4][32]f32 = undefined;
        for (0..4) |q| for (0..32) |lane| {
            const peer = v[q][lane ^ d];
            nv[q][lane] = if ((lane & d) != 0) peer - v[q][lane] else v[q][lane] + peer;
        };
        v = nv;
    }
    for (0..32) |lane| {
        const a0 = v[0][lane] + v[1][lane];
        const a1 = v[0][lane] - v[1][lane];
        const a2 = v[2][lane] + v[3][lane];
        const a3 = v[2][lane] - v[3][lane];
        dst[lane] = (a0 + a2) * 0.0078125;
        dst[lane + 32] = (a1 + a3) * 0.0078125;
        dst[lane + 64] = (a0 - a2) * 0.0078125;
        dst[lane + 96] = (a1 - a3) * 0.0078125;
    }
}

/// Exact codebook projection in the rotated basis, rounded once with unit and s_row.
pub fn exactDenseProjection(fx: *const PackedDense, x_rot: []const f32, rows: usize, out: []f32) void {
    const code: fitq.Code2 = @fromBackingInt(@intCast(@as(u8, @intCast(fx.code))));
    const spec = code.spec();
    const unit: f32 = @bitCast(spec.unit_bits);
    const cfloor: i32 = spec.centre256 >> 8;
    const hc: i32 = (spec.centre256 >> 7) & 1;
    const tile_bytes: usize = @as(usize, spec.W) * 4;
    const n_tiles: usize = fx.n / 16;
    const k_tiles: usize = fx.k / 16;
    var q: [256]u8 = undefined;
    for (0..rows) |r| {
        for (0..fx.n) |col| {
            const nt = col / 16;
            const rr = col % 16;
            var kul = CpuKulisch{};
            for (0..k_tiles) |kt| {
                const off = (kt * n_tiles + nt) * tile_bytes;
                fitq.codes2.decodeTile(code, fx.streams[off..][0..tile_bytes], &q);
                for (0..16) |kk| {
                    const qv: i32 = q[rr * 16 + kk];
                    kul.addF32MulI32(x_rot[r * fx.k + kt * 16 + kk], 2 * (qv - cfloor) - hc);
                }
            }
            const srow: f32 = @bitCast(std.mem.readInt(u32, fx.s_row[col * 4 ..][0..4], .little));
            out[r * fx.n + col] = kul.roundToF32(unit * 0.5, srow);
        }
    }
}

/// Bit-exact f32 output of the bridge decode: rotated-basis dot, then raw or FWHT-128 epilogue.
pub fn exactDenseF32(a: std.mem.Allocator, fx: *const PackedDense, x_bf16: []const u16, rows: usize, out: []f32) !void {
    const xr = try a.alloc(f32, rows * fx.k);
    defer a.free(xr);
    rotateInput(x_bf16, fx.sign_in, rows, fx.k, 0.0, xr);
    const pre = try a.alloc(f32, rows * fx.n);
    defer a.free(pre);
    exactDenseProjection(fx, xr, rows, pre);
    var src: [128]f32 = undefined;
    var dst: [128]f32 = undefined;
    for (0..rows) |r| {
        if (fx.rot_out == 128) {
            for (0..fx.n / 128) |blk| {
                for (0..128) |j| src[j] = pre[r * fx.n + blk * 128 + j];
                fwht128Kernel(&src, &dst);
                for (0..128) |j| {
                    const col = blk * 128 + j;
                    out[r * fx.n + col] = if (signBit(fx.out_signs, col)) -dst[j] else dst[j];
                }
            }
        } else {
            for (0..fx.n) |col| {
                var v = pre[r * fx.n + col] * inv_sqrt128;
                if (signBit(fx.out_signs, col)) v = -v;
                out[r * fx.n + col] = v;
            }
        }
    }
}

/// Canonical FP64 result: decode the packed record to its original basis, then dot in FP64.
pub fn canonicalDenseF64(a: std.mem.Allocator, fx: *const PackedDense, x_bf16: []const u16, rows: usize, want: []f64, mag: ?[]f64) !void {
    const spec = (@as(fitq.Code2, @fromBackingInt(@intCast(@as(u8, @intCast(fx.code)))))).spec();
    const w = try a.alloc(f32, @as(usize, fx.n) * fx.k);
    defer a.free(w);
    const scratch = try a.alloc(f64, @as(usize, fx.n) * fx.k);
    defer a.free(scratch);
    const empty: []const u8 = "";
    fitq.codes2.decodeMatrixOriginal(
        @fromBackingInt(@intCast(@as(u8, @intCast(fx.code)))),
        fx.streams,
        fx.s_row,
        if (fx.sign_in) |si| si else empty,
        fx.out_signs,
        fx.n,
        fx.k,
        fx.rot_in,
        fx.rot_out,
        spec.unit32(),
        w,
        scratch,
    );
    for (0..rows) |r| {
        for (0..fx.n) |col| {
            var acc: f64 = 0.0;
            var m: f64 = 0.0;
            for (0..fx.k) |kk| {
                const term = @as(f64, f32OfBf16(x_bf16[r * fx.k + kk])) * @as(f64, w[col * fx.k + kk]);
                acc += term;
                m += @abs(term);
            }
            want[r * fx.n + col] = acc;
            if (mag) |mp| mp[r * fx.n + col] = m;
        }
    }
}

pub fn gateF64(x_bf16: []const u16, w_bf16: []const u16, rows: usize, n: usize, k: usize, want: []f64, mag: ?[]f64) void {
    for (0..rows) |r| {
        for (0..n) |col| {
            var acc: f64 = 0.0;
            var m: f64 = 0.0;
            for (0..k) |kk| {
                const term = @as(f64, f32OfBf16(x_bf16[r * k + kk])) * @as(f64, f32OfBf16(w_bf16[col * k + kk]));
                acc += term;
                m += @abs(term);
            }
            want[r * n + col] = acc;
            if (mag) |mp| mp[r * n + col] = m;
        }
    }
}

// Host checks of the fixture's tile span arithmetic.
test "FITQ2 fixture tile spans are whole tiles and byte-exact" {
    const t = std.testing;
    var fx = try makePackedDense(t.allocator, 64, 256, 12, 128, 128, 0x51C0DE17, true);
    defer fx.deinit(t.allocator);
    const spec = (@as(fitq.Code2, @fromBackingInt(@intCast(12)))).spec();
    try t.expectEqual(@as(usize, 64 / 16 * 256 / 16 * @as(usize, spec.W) * 4), fx.streams.len);
    try t.expectEqual(@as(usize, 64 * 4), fx.s_row.len);
    try t.expectEqual(@as(usize, (256 + 31) / 32 * 4), fx.sign_in.?.len);
    try t.expectEqual(@as(usize, (64 + 31) / 32 * 4), fx.out_signs.len);
    try t.expectEqual(@as(u32, 128), fx.rot_in);
    try t.expectEqual(@as(u32, 128), fx.rot_out);
}

test "FITQ2 FWHT-128 kernel form applies the unnormalised 1/128 twice" {
    const t = std.testing;
    var x: [128]f32 = undefined;
    var y: [128]f32 = undefined;
    var z: [128]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64));
    fwht128Kernel(&x, &y);
    fwht128Kernel(&y, &z);
    for (x, z) |a, b| try t.expectEqual(a * 0.0078125, b);
}

/// Decodes the packed record once to its canonical original-basis FP32 weights.
pub fn decodeOriginalWeights(a: std.mem.Allocator, fx: *const PackedDense) ![]f32 {
    const spec = (@as(fitq.Code2, @fromBackingInt(@intCast(@as(u8, @intCast(fx.code)))))).spec();
    const w = try a.alloc(f32, @as(usize, fx.n) * fx.k);
    errdefer a.free(w);
    const scratch = try a.alloc(f64, @as(usize, fx.n) * fx.k);
    defer a.free(scratch);
    const empty: []const u8 = "";
    fitq.codes2.decodeMatrixOriginal(
        @fromBackingInt(@intCast(@as(u8, @intCast(fx.code)))),
        fx.streams,
        fx.s_row,
        if (fx.sign_in) |si| si else empty,
        fx.out_signs,
        fx.n,
        fx.k,
        fx.rot_in,
        fx.rot_out,
        spec.unit32(),
        w,
        scratch,
    );
    return w;
}

pub fn dotDenseF64(x_bf16: []const u16, w: []const f32, rows: usize, n: usize, k: usize, want: []f64, mag: ?[]f64) void {
    for (0..rows) |r| for (0..n) |col| {
        var acc: f64 = 0.0;
        var m: f64 = 0.0;
        for (0..k) |kk| {
            const term = @as(f64, f32OfBf16(x_bf16[r * k + kk])) * @as(f64, w[col * k + kk]);
            acc += term;
            m += @abs(term);
        }
        want[r * n + col] = acc;
        if (mag) |mp| mp[r * n + col] = m;
    };
}

pub fn clampedRelu2F64(x: f64, clamp_scale: f64) f64 {
    if (!(x > 0.0)) return 0.0;
    const c = bf16RoundF64(clamp_scale * std.math.tanh(x / clamp_scale));
    return c * c;
}

pub fn dotF64F32(x: []const f64, w: []const f32, rows: usize, n: usize, k: usize, want: []f64, mag: ?[]f64) void {
    for (0..rows) |r| for (0..n) |col| {
        var acc: f64 = 0.0;
        var m: f64 = 0.0;
        for (0..k) |kk| {
            const term = x[r * k + kk] * @as(f64, w[col * k + kk]);
            acc += term;
            m += @abs(term);
        }
        want[r * n + col] = acc;
        if (mag) |mp| mp[r * n + col] = m;
    };
}
