//! Exact bit-for-bit host reference for wave32 HIP TFQ v6 A16 and A8 MoE kernels, plus Gate 4 sum simulator.
const std = @import("std");
const core = @import("core");

const tfq6 = core.tfq6_format;
const c = core.contract.spec;
const g = core.contract.gates;

pub const nan_f32_bits: u32 = 0x7FC00000;
pub const nan_bf16_bits: u16 = 0x7FC0;

pub fn canonicalF32Bits(f: f32) u32 {
    if (std.math.isNan(f)) return nan_f32_bits;
    return @bitCast(f);
}

pub fn f32ToBf16Bits(f: f32) u16 {
    if (std.math.isNan(f)) return nan_bf16_bits;
    const u: u32 = @bitCast(f);
    const lsb: u32 = (u >> 16) & 1;
    return @intCast((u + 0x7FFF + lsb) >> 16);
}

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn rintF32(x: f32) f32 {
    return @floatCast(tfq6.rintF64(@floatCast(x)));
}

pub fn fwht128F32(v: *[128]f32) void {
    for ([_]usize{ 4, 8, 16, 32, 64, 1, 2 }) |bit| {
        for (0..128) |i| {
            if ((i & bit) != 0) continue;
            const a = v[i];
            const b = v[i + bit];
            v[i] = a + b;
            v[i + bit] = a - b;
        }
    }
    const inv: f32 = 0.08838834764831845;
    for (v) |*x| x.* *= inv;
}

pub fn quantA8F32(rot: [128]f32, out_q: *[128]i8) f32 {
    for (rot) |v| if (!std.math.isFinite(v)) {
        @memset(out_q, 0);
        return @bitCast(nan_f32_bits);
    };
    var amax: f32 = 0;
    for (rot) |v| amax = @max(amax, @abs(v));
    if (!(amax > 0.0)) {
        @memset(out_q, 0);
        return 0.0;
    }
    const tiny = amax < 1.0e-34;
    const lift: f32 = if (tiny) 0x1p32 else 1.0;
    const sc: f32 = (amax * lift) / 127.0;
    const inv_sc: f32 = 1.0 / sc;
    for (rot, out_q) |v, *q| {
        q.* = @intFromFloat(std.math.clamp(rintF32((v * lift) * inv_sc), -127.0, 127.0));
    }
    return if (tiny) sc * 0x1p-32 else sc;
}

fn mulSigmoidF32(scale: f32, x: f32, u: f32) f32 {
    if (x >= 0.0) return (scale / (1.0 + @exp(-x))) * u;
    if (x < -80.0) return ((scale * @exp(x + 20.0)) * u) * @as(f32, 2.061153622438558e-9);
    const e: f32 = @exp(x);
    return (scale * (e / (1.0 + e))) * u;
}

pub fn activateF32(g_in: f32, u_in: f32, mode: tfq6.MoeActMode, p0: f32, p1: f32) f32 {
    if (mode == .swiglu_softcap) {
        const raw = bf16ToF32(f32ToBf16Bits(g_in));
        const up = bf16ToF32(f32ToBf16Bits(u_in));
        const gc = p0 * std.math.tanh(raw / p0);
        const uc = p1 * std.math.tanh(up / p1);
        return mulSigmoidF32(gc, raw, uc);
    }
    var gv = g_in;
    var uv = u_in;
    if (mode == .swiglu_clamp and p0 > 0.0) {
        if (!std.math.isNan(gv)) gv = @min(gv, p0);
        if (!std.math.isNan(uv)) uv = @min(@max(uv, -p0), p0);
    }
    return mulSigmoidF32(gv, gv, uv);
}

/// Exact operation-for-operation host reference for one TFQ6 A16 or A8 matrix-vector product.
pub fn matvecExactF32(
    a: std.mem.Allocator,
    words: []const u32,
    scales: []const u16,
    su: ?[]const u16,
    sv: ?[]const u16,
    x: []const f32,
    r: usize,
    cols: usize,
    rate_x2: u32,
    prefers_a8: bool,
    y_out: []f32,
) !void {
    const rp = try tfq6.rateSpec(rate_x2);
    const nbr = r / 128;
    const nbc = cols / 128;
    const unit: f32 = rp.unitF32();
    var tile: [256]i8 = undefined;

    const rot_blks = try a.alloc([128]f32, nbc);
    defer a.free(rot_blks);
    const q_blks: [][128]i8 = if (prefers_a8) try a.alloc([128]i8, nbc) else &.{};
    defer if (prefers_a8) a.free(q_blks);
    const sc_blks: []f32 = if (prefers_a8) try a.alloc(f32, nbc) else &.{};
    defer if (prefers_a8) a.free(sc_blks);

    for (0..nbc) |bc| {
        for (0..128) |lc| {
            var v = x[bc * 128 + lc];
            if (su) |s| v *= @floatCast(@as(f16, @bitCast(s[bc * 128 + lc])));
            rot_blks[bc][lc] = v;
        }
        fwht128F32(&rot_blks[bc]);
        if (prefers_a8) sc_blks[bc] = quantA8F32(rot_blks[bc], &q_blks[bc]);
    }

    for (0..nbr) |br| {
        var acc: [128]f32 = @splat(0.0);
        for (0..nbc) |bc| {
            const idx = br * nbc + bc;
            const fsc: f32 = @as(f32, @floatCast(@as(f16, @bitCast(scales[idx])))) * unit;
            const b_off = idx * rp.block128Words();
            if (prefers_a8) {
                var dot: [128]i32 = @splat(0);
                for (0..8) |tc8| for (0..8) |tr8| {
                    try tfq6.decodeTileI8(words[b_off + (8 * tc8 + tr8) * rp.w_tot ..][0..rp.w_tot], rate_x2, &tile, null);
                    for (0..16) |lr| {
                        var s: i32 = 0;
                        for (0..16) |lc| s += @as(i32, tile[lr * 16 + lc]) * @as(i32, q_blks[bc][tc8 * 16 + lc]);
                        dot[tr8 * 16 + lr] += s;
                    }
                };
                const sc: f32 = fsc * sc_blks[bc];
                for (0..128) |lr| acc[lr] = @mulAdd(f32, @floatFromInt(dot[lr]), sc, acc[lr]);
            } else {
                var lane_acc: [128][4]f32 = @splat(@splat(0.0));
                for (0..8) |tc8| for (0..8) |tr8| {
                    try tfq6.decodeTileI8(words[b_off + (8 * tc8 + tr8) * rp.w_tot ..][0..rp.w_tot], rate_x2, &tile, null);
                    for (0..16) |lr| {
                        const row_idx = tr8 * 16 + lr;
                        for (0..4) |t| {
                            var s = lane_acc[row_idx][t];
                            for (0..4) |j| {
                                const lc = t * 4 + j;
                                const wf: f32 = @floatFromInt(tile[lr * 16 + lc]);
                                s = @mulAdd(f32, wf, rot_blks[bc][tc8 * 16 + lc], s);
                            }
                            lane_acc[row_idx][t] = s;
                        }
                    }
                };
                for (0..128) |lr| {
                    const b_sum: f32 = (lane_acc[lr][0] + lane_acc[lr][1]) + (lane_acc[lr][2] + lane_acc[lr][3]);
                    acc[lr] = @mulAdd(f32, b_sum, fsc, acc[lr]);
                }
            }
        }
        fwht128F32(&acc);
        for (0..128) |lr| {
            const row = br * 128 + lr;
            y_out[row] = if (sv) |s| acc[lr] * @as(f32, @floatCast(@as(f16, @bitCast(s[row])))) else acc[lr];
        }
    }
}

fn roundAcc(v: f64, accum: c.Accum) f64 {
    return switch (accum) {
        .f32 => @as(f32, @floatCast(v)),
        .f16 => @as(f16, @floatCast(v)),
        .bf16 => c.fromBf16(c.toBf16(@floatCast(v))),
        .f64, .none => v,
    };
}

fn pairSum(terms: []const [128]f64, lo: usize, hi: usize, lr: usize, accum: c.Accum) f64 {
    if (hi - lo == 1) return roundAcc(terms[lo][lr], accum);
    const mid = lo + (hi - lo) / 2;
    return roundAcc(pairSum(terms, lo, mid, lr, accum) + pairSum(terms, mid, hi, lr, accum), accum);
}

fn reduceOrder(terms: []const [128]f64, nbc: usize, lr: usize, accum: c.Accum, order: g.Order) f64 {
    if (accum == .none) {
        var s: f64 = 0;
        for (0..nbc) |bc| s += terms[bc][lr];
        return s;
    }
    return switch (order) {
        .sequential => blk: {
            var s: f64 = 0;
            for (0..nbc) |bc| s = roundAcc(s + terms[bc][lr], accum);
            break :blk s;
        },
        .strided => blk: {
            var s: f64 = 0;
            for (0..2) |p| {
                var bc = p;
                while (bc < nbc) : (bc += 2) s = roundAcc(s + terms[bc][lr], accum);
            }
            break :blk s;
        },
        .pairwise => pairSum(terms, 0, nbc, lr, accum),
    };
}

/// Gate 4 accumulator-precision simulation across `bc` blocks for both A16 and A8 modes.
pub fn matvecSimOrder(
    a: std.mem.Allocator,
    words: []const u32,
    scales: []const u16,
    su: ?[]const u16,
    sv: ?[]const u16,
    x: []const f32,
    r: usize,
    cols: usize,
    rate_x2: u32,
    prefers_a8: bool,
    accum: c.Accum,
    order: g.Order,
    y_out: []f64,
) !void {
    const rp = try tfq6.rateSpec(rate_x2);
    const nbr = r / 128;
    const nbc = cols / 128;
    const unit: f32 = rp.unitF32();
    var tile: [256]i8 = undefined;

    const rot_blks = try a.alloc([128]f32, nbc);
    defer a.free(rot_blks);
    const q_blks: [][128]i8 = if (prefers_a8) try a.alloc([128]i8, nbc) else &.{};
    defer if (prefers_a8) a.free(q_blks);
    const sc_blks: []f32 = if (prefers_a8) try a.alloc(f32, nbc) else &.{};
    defer if (prefers_a8) a.free(sc_blks);

    for (0..nbc) |bc| {
        for (0..128) |lc| {
            var v = x[bc * 128 + lc];
            if (su) |s| v *= @floatCast(@as(f16, @bitCast(s[bc * 128 + lc])));
            rot_blks[bc][lc] = v;
        }
        fwht128F32(&rot_blks[bc]);
        if (prefers_a8) sc_blks[bc] = quantA8F32(rot_blks[bc], &q_blks[bc]);
    }

    const terms = try a.alloc([128]f64, nbc);
    defer a.free(terms);
    for (0..nbr) |br| {
        for (0..nbc) |bc| {
            const idx = br * nbc + bc;
            const fsc: f32 = @as(f32, @floatCast(@as(f16, @bitCast(scales[idx])))) * unit;
            const b_off = idx * rp.block128Words();
            if (prefers_a8) {
                var dot: [128]i32 = @splat(0);
                for (0..8) |tc8| for (0..8) |tr8| {
                    try tfq6.decodeTileI8(words[b_off + (8 * tc8 + tr8) * rp.w_tot ..][0..rp.w_tot], rate_x2, &tile, null);
                    for (0..16) |lr| {
                        var s: i32 = 0;
                        for (0..16) |lc| s += @as(i32, tile[lr * 16 + lc]) * @as(i32, q_blks[bc][tc8 * 16 + lc]);
                        dot[tr8 * 16 + lr] += s;
                    }
                };
                const sc: f32 = fsc * sc_blks[bc];
                for (0..128) |lr| terms[bc][lr] = @as(f64, @as(f32, @floatFromInt(dot[lr])) * sc);
            } else {
                var lane_acc: [128][4]f32 = @splat(@splat(0.0));
                for (0..8) |tc8| for (0..8) |tr8| {
                    try tfq6.decodeTileI8(words[b_off + (8 * tc8 + tr8) * rp.w_tot ..][0..rp.w_tot], rate_x2, &tile, null);
                    for (0..16) |lr| {
                        const row_idx = tr8 * 16 + lr;
                        for (0..4) |t| {
                            var s = lane_acc[row_idx][t];
                            for (0..4) |j| {
                                const lc = t * 4 + j;
                                const wf: f32 = @floatFromInt(tile[lr * 16 + lc]);
                                s = @mulAdd(f32, wf, rot_blks[bc][tc8 * 16 + lc], s);
                            }
                            lane_acc[row_idx][t] = s;
                        }
                    }
                };
                for (0..128) |lr| {
                    const b_sum: f32 = (lane_acc[lr][0] + lane_acc[lr][1]) + (lane_acc[lr][2] + lane_acc[lr][3]);
                    terms[bc][lr] = @as(f64, b_sum * fsc);
                }
            }
        }
        var acc: [128]f32 = undefined;
        for (0..128) |lr| acc[lr] = @floatCast(reduceOrder(terms, nbc, lr, accum, order));
        fwht128F32(&acc);
        for (0..128) |lr| {
            const row = br * 128 + lr;
            const out_f32: f32 = if (sv) |s| acc[lr] * @as(f32, @floatCast(@as(f16, @bitCast(s[row])))) else acc[lr];
            y_out[row] = @floatCast(out_f32);
        }
    }
}
