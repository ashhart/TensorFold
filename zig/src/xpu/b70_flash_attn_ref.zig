//! Host exactness oracle for Xe2 / Arc Pro B70 lossless F16/BF16 split-KV FlashAttention decode.
const std = @import("std");
const fa = @import("b70_flash_attn.zig");

pub const KvFormat = fa.KvFormat;
pub const Plan = fa.Plan;

/// Bit-exact IEEE-754 binary16 to binary32 decode matching the OpenCL kernel.
pub fn f16ToF32(h: u16) f32 {
    const sign: u32 = @as(u32, h & 0x8000) << 16;
    const exp: u32 = (@as(u32, h) >> 10) & 0x1f;
    var mant: u32 = @as(u32, h & 0x03ff);
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        var e: u32 = 113;
        while ((mant & 0x0400) == 0) {
            mant <<= 1;
            e -= 1;
        }
        return @bitCast(sign | (e << 23) | ((mant & 0x03ff) << 13));
    }
    if (exp == 31) {
        if (mant == 0) return @bitCast(sign | 0x7f800000);
        return @bitCast(sign | 0x7fc00000 | (mant << 13));
    }
    return @bitCast(sign | ((exp + 112) << 23) | (mant << 13));
}

/// Bit-exact IEEE-754 binary32 to binary16 round-to-nearest-even matching the OpenCL kernel.
pub fn f32ToF16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    const sign: u32 = (u >> 16) & 0x8000;
    const exp: u32 = (u >> 23) & 0xff;
    const mant: u32 = u & 0x007fffff;
    if (exp == 0xff) {
        if (mant == 0) return @truncate(sign | 0x7c00);
        return @truncate(sign | 0x7e00 | (mant >> 13));
    }
    const unbiased: i32 = @as(i32, @intCast(exp)) - 127;
    if (unbiased > 15) return @truncate(sign | 0x7c00);
    if (unbiased >= -14) {
        var he: u32 = @intCast(unbiased + 15);
        const rem: u32 = mant & 0x00001fff;
        var hm: u32 = mant >> 13;
        if (rem > 0x00001000 or (rem == 0x00001000 and (hm & 1) != 0)) {
            hm += 1;
            if (hm == 0x0400) {
                hm = 0;
                he += 1;
                if (he >= 31) return @truncate(sign | 0x7c00);
            }
        }
        return @truncate(sign | (he << 10) | hm);
    }
    if (unbiased >= -25) {
        const sig: u32 = mant | 0x00800000;
        const shift: u5 = @intCast(-1 - unbiased);
        var hm: u32 = sig >> shift;
        const mask: u32 = (@as(u32, 1) << shift) - 1;
        const rem: u32 = sig & mask;
        const half_bit: u32 = @as(u32, 1) << (shift - 1);
        if (rem > half_bit or (rem == half_bit and (hm & 1) != 0)) hm += 1;
        return @truncate(sign | hm);
    }
    return @truncate(sign);
}

pub fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

pub fn f32ToBf16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    const rounded = u +% 0x7fff +% ((u >> 16) & 1);
    return @truncate(rounded >> 16);
}

pub fn kvToF32(h: u16, fmt: KvFormat) f32 {
    return switch (fmt) {
        .f16 => f16ToF32(h),
        .bf16 => bf16ToF32(h),
    };
}

pub fn f32ToKv(f: f32, fmt: KvFormat) u16 {
    return switch (fmt) {
        .f16 => f32ToF16(f),
        .bf16 => f32ToBf16(f),
    };
}

/// NaN-propagating maximum matching the OpenCL kernel.
pub fn nanMax(a: f32, b: f32) f32 {
    if (std.math.isNan(a)) return a;
    if (std.math.isNan(b)) return b;
    return @max(a, b);
}

/// Planted-fault switches for negative controls (all false on the real kernel path).
pub const Faults = struct {
    skip_nan_score: bool = false,
    round_prob_bf16: bool = false,
    drop_last_split: bool = false,
    quantize_kv_q8: bool = false,
};

fn pickMax(a: f32, b: f32, drop_nan: bool) f32 {
    if (!drop_nan) return nanMax(a, b);
    if (std.math.isNan(a)) return b;
    if (std.math.isNan(b)) return a;
    return @max(a, b);
}

fn q8Round(x: f32) f32 {
    const clamped = std.math.clamp(x, -4.0, 4.0);
    const q = @round(clamped * 31.0);
    return q / 31.0;
}

/// Host mirror of the two-pass Xe2 split-KV FlashAttention decode kernel (lossless FP32).
pub fn evalSplitKv(
    gpa: std.mem.Allocator,
    plan: Plan,
    q: []const u16,
    kc: []const u16,
    vc: []const u16,
    out: []u16,
    out_f32: ?[]f32,
    faults: Faults,
) !void {
    const hd: usize = plan.head_dim;
    const nq: usize = plan.nq;
    const nkv: usize = plan.nkv;
    const gqa: usize = plan.gqa;
    const nsplits: usize = plan.num_splits;
    const d_per_lane: usize = hd / fa.xe2_subgroup_size;
    const slots = @as(usize, plan.rows) * nq * nsplits;
    const po = try gpa.alloc(f32, slots * hd);
    defer gpa.free(po);
    const pm = try gpa.alloc(f32, slots);
    defer gpa.free(pm);
    const pl = try gpa.alloc(f32, slots);
    defer gpa.free(pl);

    for (0..plan.rows) |z| {
        const p: u32 = plan.pos0 + @as(u32, @intCast(z));
        const base_lo = fa.keyLo(p, plan.window);
        for (0..nkv) |hk| {
            for (0..nsplits) |c| {
                const lo: u32 = base_lo + @as(u32, @intCast(c)) * plan.split_kv;
                const hi: u32 = @min(p + 1, lo + plan.split_kv);
                for (0..gqa) |sg| {
                    const h = hk * gqa + sg;
                    const slot = (z * nq + h) * nsplits + c;
                    if (lo >= hi) {
                        @memset(po[slot * hd ..][0..hd], 0.0);
                        pm[slot] = -std.math.inf(f32);
                        pl[slot] = 0.0;
                        continue;
                    }
                    var qv: [256]f32 = undefined;
                    var ov: [256]f32 = @splat(0.0);
                    const q_off = (z * nq + h) * hd;
                    for (0..hd) |d| qv[d] = kvToF32(q[q_off + d], plan.kv_fmt);
                    var m: f32 = -std.math.inf(f32);
                    var l: f32 = 0.0;
                    var kpos: u32 = lo;
                    while (kpos < hi) : (kpos += 1) {
                        const phys: usize = if (plan.ring == 0) kpos else (kpos % plan.ring);
                        const kv_off = (phys * nkv + hk) * hd;
                        var lane_dots: [fa.xe2_subgroup_size]f32 = undefined;
                        for (0..fa.xe2_subgroup_size) |lane| {
                            var acc_lane: f32 = 0.0;
                            for (0..d_per_lane) |i| {
                                const d = i * fa.xe2_subgroup_size + lane;
                                var kv = kvToF32(kc[kv_off + d], plan.kv_fmt);
                                if (faults.quantize_kv_q8) kv = q8Round(kv);
                                acc_lane += qv[d] * kv;
                            }
                            lane_dots[lane] = acc_lane;
                        }
                        var stride: usize = fa.xe2_subgroup_size / 2;
                        while (stride > 0) : (stride >>= 1) {
                            for (0..stride) |i| lane_dots[i] += lane_dots[i + stride];
                        }
                        const s = lane_dots[0] * plan.scale;
                        if (faults.skip_nan_score and std.math.isNan(s)) continue;
                        const mn = pickMax(m, s, faults.skip_nan_score);
                        var corr: f32 = 1.0;
                        var w: f32 = 0.0;
                        if (!(std.math.isInf(mn) and mn < 0.0)) {
                            corr = if (std.math.isInf(m) and m < 0.0 and !std.math.isNan(mn)) 0.0 else @exp(m - mn);
                            w = @exp(s - mn);
                            if (faults.round_prob_bf16) w = bf16ToF32(f32ToBf16(w));
                        }
                        l = l * corr + w;
                        for (0..hd) |d| {
                            var vv = kvToF32(vc[kv_off + d], plan.kv_fmt);
                            if (faults.quantize_kv_q8) vv = q8Round(vv);
                            ov[d] = ov[d] * corr + w * vv;
                        }
                        m = mn;
                    }
                    @memcpy(po[slot * hd ..][0..hd], ov[0..hd]);
                    pm[slot] = m;
                    pl[slot] = l;
                }
            }
        }
    }

    for (0..plan.rows) |z| {
        const p: u32 = plan.pos0 + @as(u32, @intCast(z));
        const len = p + 1 - fa.keyLo(p, plan.window);
        var used: usize = (len + plan.split_kv - 1) / plan.split_kv;
        if (faults.drop_last_split and used > 1) used -= 1;
        for (0..nq) |h| {
            const base = (z * nq + h) * nsplits;
            var mx: f32 = -std.math.inf(f32);
            for (0..used) |c| mx = pickMax(mx, pm[base + c], faults.skip_nan_score);
            var denom: f32 = 0.0;
            var acc: [256]f32 = @splat(0.0);
            for (0..used) |c| {
                const mc = pm[base + c];
                var w: f32 = 0.0;
                if (!(std.math.isInf(mx) and mx < 0.0)) {
                    w = if (std.math.isInf(mc) and mc < 0.0 and !std.math.isNan(mx)) 0.0 else @exp(mc - mx);
                }
                denom += pl[base + c] * w;
                const po_off = (base + c) * hd;
                for (0..hd) |d| acc[d] += po[po_off + d] * w;
            }
            const out_off = (z * nq + h) * hd;
            for (0..hd) |d| {
                const v = acc[d] / denom;
                if (out_f32) |dst| dst[out_off + d] = v;
                out[out_off + d] = f32ToKv(v, plan.kv_fmt);
            }
        }
    }
}

/// Textbook 2-pass sequential FP32 reference over the same F16/BF16 KV cache.
pub fn evalSequentialF32(
    gpa: std.mem.Allocator,
    plan: Plan,
    q: []const u16,
    kc: []const u16,
    vc: []const u16,
    out: []u16,
) !void {
    const hd: usize = plan.head_dim;
    const nq: usize = plan.nq;
    const nkv: usize = plan.nkv;
    const gqa: usize = plan.gqa;
    const scores = try gpa.alloc(f32, plan.max_visible_keys);
    defer gpa.free(scores);

    for (0..plan.rows) |z| {
        const p: u32 = plan.pos0 + @as(u32, @intCast(z));
        const lo = fa.keyLo(p, plan.window);
        const count: usize = p + 1 - lo;
        for (0..nq) |h| {
            const hk = h / gqa;
            const q_off = (z * nq + h) * hd;
            var mx: f32 = -std.math.inf(f32);
            for (0..count) |idx| {
                const kpos = lo + @as(u32, @intCast(idx));
                const phys: usize = if (plan.ring == 0) kpos else (kpos % plan.ring);
                const kv_off = (phys * nkv + hk) * hd;
                var dot: f32 = 0.0;
                for (0..hd) |d| dot += kvToF32(q[q_off + d], plan.kv_fmt) * kvToF32(kc[kv_off + d], plan.kv_fmt);
                const s = dot * plan.scale;
                scores[idx] = s;
                mx = nanMax(mx, s);
            }
            var denom: f32 = 0.0;
            var acc: [256]f32 = @splat(0.0);
            for (0..count) |idx| {
                const kpos = lo + @as(u32, @intCast(idx));
                const phys: usize = if (plan.ring == 0) kpos else (kpos % plan.ring);
                const kv_off = (phys * nkv + hk) * hd;
                const w: f32 = if (std.math.isInf(mx) and mx < 0.0) 0.0 else @exp(scores[idx] - mx);
                denom += w;
                for (0..hd) |d| acc[d] += w * kvToF32(vc[kv_off + d], plan.kv_fmt);
            }
            const out_off = (z * nq + h) * hd;
            for (0..hd) |d| out[out_off + d] = f32ToKv(acc[d] / denom, plan.kv_fmt);
        }
    }
}

/// High-precision FP64 2-pass reference rounded once to F16/BF16 at output.
pub fn evalSequentialF64(
    gpa: std.mem.Allocator,
    plan: Plan,
    q: []const u16,
    kc: []const u16,
    vc: []const u16,
    out: []u16,
    out_f64: ?[]f64,
) !void {
    const hd: usize = plan.head_dim;
    const nq: usize = plan.nq;
    const nkv: usize = plan.nkv;
    const gqa: usize = plan.gqa;
    const scores = try gpa.alloc(f64, plan.max_visible_keys);
    defer gpa.free(scores);

    for (0..plan.rows) |z| {
        const p: u32 = plan.pos0 + @as(u32, @intCast(z));
        const lo = fa.keyLo(p, plan.window);
        const count: usize = p + 1 - lo;
        for (0..nq) |h| {
            const hk = h / gqa;
            const q_off = (z * nq + h) * hd;
            var mx: f64 = -std.math.inf(f64);
            for (0..count) |idx| {
                const kpos = lo + @as(u32, @intCast(idx));
                const phys: usize = if (plan.ring == 0) kpos else (kpos % plan.ring);
                const kv_off = (phys * nkv + hk) * hd;
                var dot: f64 = 0.0;
                for (0..hd) |d| {
                    dot += @as(f64, kvToF32(q[q_off + d], plan.kv_fmt)) * @as(f64, kvToF32(kc[kv_off + d], plan.kv_fmt));
                }
                const s = dot * @as(f64, plan.scale);
                scores[idx] = s;
                mx = if (std.math.isNan(mx)) mx else if (std.math.isNan(s)) s else @max(mx, s);
            }
            var denom: f64 = 0.0;
            var acc: [256]f64 = @splat(0.0);
            for (0..count) |idx| {
                const kpos = lo + @as(u32, @intCast(idx));
                const phys: usize = if (plan.ring == 0) kpos else (kpos % plan.ring);
                const kv_off = (phys * nkv + hk) * hd;
                const w: f64 = if (std.math.isInf(mx) and mx < 0.0) 0.0 else @exp(scores[idx] - mx);
                denom += w;
                for (0..hd) |d| acc[d] += w * @as(f64, kvToF32(vc[kv_off + d], plan.kv_fmt));
            }
            const out_off = (z * nq + h) * hd;
            for (0..hd) |d| {
                const v = acc[d] / denom;
                if (out_f64) |dst| dst[out_off + d] = v;
                out[out_off + d] = f32ToKv(@floatCast(v), plan.kv_fmt);
            }
        }
    }
}

/// Ordered ULP distance between two 16-bit F16/BF16 values (0 when both NaN, maxInt on mismatch).
pub fn ulpDiffU16(a: u16, b: u16, fmt: KvFormat) u32 {
    const fa_v = kvToF32(a, fmt);
    const fb_v = kvToF32(b, fmt);
    if (std.math.isNan(fa_v) and std.math.isNan(fb_v)) return 0;
    if (std.math.isNan(fa_v) or std.math.isNan(fb_v)) return std.math.maxInt(u32);
    if (fa_v == 0.0 and fb_v == 0.0) return 0;
    const oa: i32 = if ((a & 0x8000) != 0) -@as(i32, a & 0x7fff) else @as(i32, a & 0x7fff);
    const ob: i32 = if ((b & 0x8000) != 0) -@as(i32, b & 0x7fff) else @as(i32, b & 0x7fff);
    return @intCast(@abs(oa - ob));
}
