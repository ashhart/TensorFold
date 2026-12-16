//! Host reference math, routing/bucket verifiers, and ABI structs for Qwen4 Metal 4 MR TFQ MoE contracts.
const std = @import("std");
const ct = @import("contract");
const family = @import("qwen4").family;

const spec = ct.spec;
const rows_mod = ct.rows;
const sources = family.metal_tfq6_sources;

pub const RouteVariant = enum { router_m1, router_rt_m8, router_rt_m16, router_m8, router_m16 };
pub const RouteControl = enum { production, bad_nan, bad_repeat, bad_shapes, bad_sums };
pub const ExpertVariant = enum { gu_rb1, gu_rb2, gu_rb4, gu_shared, gu_red_i8, dn_k4, dn_shared, dn_red_k4, dn_wb, m1_gu, m1_red_h16, m1_dn };
pub const ExpertControl = enum { production, bad_shapes, bad_nan_xsc, bad_nan_sxs, bad_nan_h16, bad_sums_gu, bad_sums_m1 };

pub const RouteSpec = struct { name: [:0]const u8, variant: RouteVariant, threads: usize, tg_memory: usize };
pub const ExpertSpec = struct { name: [:0]const u8, variant: ExpertVariant, threads: usize, tg_memory: usize };

/// All 5 exported NAX16 / M1 fused router symbols in `moe_route_group_nax16.metal`.
pub const route_specs = [_]RouteSpec{
    .{ .name = "q4_router_route_fused_32tg_bf16", .variant = .router_m1, .threads = 256, .tg_memory = 512 },
    .{ .name = "q4_router_bucket_fused_nax16_rt_m8_bf16", .variant = .router_rt_m8, .threads = 256, .tg_memory = 4096 },
    .{ .name = "q4_router_bucket_fused_nax16_rt_m16_bf16", .variant = .router_rt_m16, .threads = 256, .tg_memory = 4352 },
    .{ .name = "q4_router_bucket_fused_nax16_m8_bf16", .variant = .router_m8, .threads = 256, .tg_memory = 4096 },
    .{ .name = "q4_router_bucket_fused_nax16_m16_bf16", .variant = .router_m16, .threads = 256, .tg_memory = 4352 },
};

/// All 12 exported multi-row and single-row TFQ MoE expert kernels.
pub const mr_specs = [_]ExpertSpec{
    .{ .name = "tfq6_mr_gu_nax_i8_rb1", .variant = .gu_rb1, .threads = 256, .tg_memory = 18688 },
    .{ .name = "tfq6_mr_gu_nax_i8_rb2", .variant = .gu_rb2, .threads = 256, .tg_memory = 18688 },
    .{ .name = "tfq6_mr_gu_nax_i8_rb4", .variant = .gu_rb4, .threads = 256, .tg_memory = 18688 },
    .{ .name = "tfq6_mr_gu_nax_i8_shared", .variant = .gu_shared, .threads = 256, .tg_memory = 18688 },
    .{ .name = "tfq6_mr_gu_reduce_preq_i8_64", .variant = .gu_red_i8, .threads = 64, .tg_memory = 768 },
    .{ .name = "tfq6_mr_down_nax_i8_k4", .variant = .dn_k4, .threads = 256, .tg_memory = 18688 },
    .{ .name = "tfq6_mr_down_nax_i8_k4_shared", .variant = .dn_shared, .threads = 256, .tg_memory = 18688 },
    .{ .name = "tfq6_mr_down_reduce_k4", .variant = .dn_red_k4, .threads = 32, .tg_memory = 256 },
    .{ .name = "tfq6_mr_down_reduce_mix_wb_norm_k4", .variant = .dn_wb, .threads = 288, .tg_memory = 4864 },
    .{ .name = "tfq6_m1_gu_k16_rb2", .variant = .m1_gu, .threads = 256, .tg_memory = 512 },
    .{ .name = "tfq6_mr_gu_reduce_preq_64", .variant = .m1_red_h16, .threads = 64, .tg_memory = 768 },
    .{ .name = "tfq6_m1_down_preq_1024_w14", .variant = .m1_dn, .threads = 1024, .tg_memory = 3328 },
};

pub const Desc = extern struct {
    word_off: u64 = 0,
    sc_off: u32 = 0,
    su_off: u32 = no_vec,
    sv_off: u32 = no_vec,
    rate_x2: u32 = 8,
    flags: u32 = 0,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
    pad0: u32 = 0,
};

pub const Blocks = extern struct { rows: u32, top: u32, experts: u32, shared: u32, hidden: u32, inter: u32, stage: u32, tiles: u32 };
pub const MoeWbArgs = extern struct { rows: u32, top: u32, experts: u32, shared: u32, hidden: u32, inter: u32, stage: u32, round_mid: u32 };
pub const FusedRouterP = extern struct { rows: u32, k: u32, width: u32, top: u32 };
pub const Tile = extern struct { expert: u32, off: u32, nb: u32, pad0: u32 };

pub const flag_has_su: u32 = 1;
pub const flag_has_sv: u32 = 2;
pub const no_vec: u32 = 0xFFFFFFFF;
pub const tfq_seed: u32 = 0x9E375A5A;
pub const tfq_mask: u32 = 0x0003FFFF;

const a_mul = [13]u32{ 0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3 };
const b2_mul = [13]u32{ 0, 0, 0, 0, 0, 12, 10, 6, 10, 10, 10, 4, 4 };
const bias_swar = [13]u32{ 0, 0, 0, 0x62626262, 0x62626262, 0x5C5C5C5C, 0x5D5D5D5D, 0x59595959, 0x35353535, 0x03030303, 0x03030303, 0x08080808, 0x08080808 };
const unit_u32 = [13]u32{ 0, 0, 0, 0x3DD1EB85, 0x3DE56042, 0x3DC7AE14, 0x3DD91687, 0x3DCCCCCD, 0x3D54FDF4, 0x3CFDF3B6, 0x3CFDF3B6, 0x3D1374BC, 0x3D16BB99 };

pub fn unitF32(r2: u32) f32 {
    return @bitCast(unit_u32[r2]);
}

pub fn exactStressScale(r2: u32) struct { sc: f16, inv: f32 } {
    const sc: f16 = if (r2 == 4 or r2 == 8) 0.1875 else 1.0;
    const p: f32 = @as(f32, @floatCast(sc)) * unitF32(r2);
    return .{ .sc = sc, .inv = 1.0 / p };
}

fn ror18_7(x: u32) u32 {
    return ((x >> 7) & 0x7FF) | ((x & 0x7F) << 11);
}

pub fn rintEven(v: f64) f64 {
    if (!std.math.isFinite(v)) return v;
    const lo = @floor(v);
    const diff = v - lo;
    if (diff < 0.5) return lo;
    if (diff > 0.5) return lo + 1.0;
    return if (@mod(lo, 2.0) == 0.0) lo else lo + 1.0;
}

/// Decodes one 128x128 TFQ super-block for any rate `r2 in 3..12` matching the Metal decoders bit-for-bit.
pub fn decodeBlock128(blk: []const u32, r2: u32, out: *[128 * 128]i8) void {
    const kS: u32 = if ((r2 & 1) != 0) 6 else 8;
    const w_c: u32 = if ((r2 & 1) != 0) 12 else 16;
    const fb: u32 = (r2 - 3) >> 1;
    const tw: usize = 4 * r2;
    const m_nib: u32 = 0x0F0F0F0F;
    for (0..8) |sg| for (0..8) |tc8| {
        const wa = blk[(tc8 * 8 + sg) * tw ..][0..tw];
        for (0..32) |lane_u| {
            const lane: u32 = @intCast(lane_u);
            const b0 = (14 + kS) + (2 * kS) * lane;
            const widx = b0 >> 5;
            const widx_cl = @min(widx, w_c - 1);
            const r_sh = (46 - kS) - (b0 & 31);
            const r_ge32 = r_sh >= 32;
            const t0w = if (widx == 0) tfq_seed else wa[widx - 1];
            const t1w = if (r_ge32) 0 else wa[widx_cl];
            const win = if (r_ge32) (t0w >> @intCast(r_sh - 32)) else ((t0w << @intCast(32 - r_sh)) | (t1w >> @intCast(r_sh)));
            const x0 = (win >> @intCast(kS)) & tfq_mask;
            const x1 = win & tfq_mask;
            const odd = (lane & 1) != 0;
            const ka0: u32 = if (odd) 0x3C6EF373 else 0x6A09E667;
            const kb0: u32 = if (odd) 0x1F83D9AB else 0x510E527F;
            const ka1: u32 = if (odd) 0xA54FF53B else 0xBB67AE85;
            const kb1: u32 = if (odd) 0x5BE0CD19 else 0x9B05688D;
            const a0 = x0 *% ka0;
            const b0v = ror18_7(x0) *% kb0;
            const s0 = (a0 & m_nib) +% ((a0 >> 4) & m_nib) +% (b0v & m_nib) +% ((b0v >> 4) & m_nib);
            const a1 = x1 *% ka1;
            const b1v = ror18_7(x1) *% kb1;
            const s1 = (a1 & m_nib) +% ((a1 >> 4) & m_nib) +% (b1v & m_nib) +% ((b1v >> 4) & m_nib);
            var acc0 = s0 *% a_mul[r2];
            var acc1 = s1 *% a_mul[r2];
            const f_off0: usize = w_c + if (fb == 2) (lane >> 1) else if (fb == 4) lane else (lane >> 2);
            const sh2: u5 = @intCast((lane & 3) * 2);
            const sh4: u5 = @intCast((lane & 1) * 4);
            const b2 = b2_mul[r2];
            if (fb == 3) {
                const p0 = wa[f_off0] >> sh2;
                const p1 = wa[f_off0 + 8] >> sh2;
                const p2 = wa[f_off0 + 16] >> sh2;
                const f0 = (p0 & 0x01010101) | ((p1 & 0x01010101) << 1) | ((p2 & 0x01010101) << 2);
                const f1 = ((p0 >> 1) & 0x01010101) | (((p1 >> 1) & 0x01010101) << 1) | (((p2 >> 1) & 0x01010101) << 2);
                acc0 +%= f0 *% b2;
                acc1 +%= f1 *% b2;
            } else if (fb == 2) {
                const fw = wa[f_off0] >> sh4;
                acc0 +%= (fw & 0x03030303) *% b2;
                acc1 +%= ((fw >> 2) & 0x03030303) *% b2;
            } else if (fb == 4) {
                const p0 = wa[f_off0];
                acc0 +%= (p0 & m_nib) *% b2;
                acc1 +%= ((p0 >> 4) & m_nib) *% b2;
            } else if (fb == 1) {
                const fw = wa[f_off0] >> sh2;
                acc0 +%= (fw & 0x01010101) *% b2;
                acc1 +%= ((fw >> 1) & 0x01010101) *% b2;
            }
            const w0_u = (acc0 +% bias_swar[r2]) ^ 0x80808080;
            const w1_u = (acc1 +% bias_swar[r2]) ^ 0x80808080;
            const row = sg * 16 + (lane_u >> 1);
            const col = tc8 * 16 + (lane_u & 1) * 8;
            for (0..4) |bi| {
                const sh: u5 = @intCast(bi * 8);
                out[row * 128 + col + bi] = @bitCast(@as(u8, @truncate(w0_u >> sh)));
                out[row * 128 + col + 4 + bi] = @bitCast(@as(u8, @truncate(w1_u >> sh)));
            }
        }
    };
}

/// Orthonormal 7-stage Sylvester FWHT-128 matching `tfq6_fwht128_simd4`.
pub fn fwht128(v: *[128]f64) void {
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += stride * 2) {
            for (0..stride) |i| {
                const a = v[base + i];
                const b = v[base + i + stride];
                v[base + i] = a + b;
                v[base + i + stride] = a - b;
            }
        }
    }
    const scale: f64 = 0.08838834764831845;
    for (v) |*x| x.* *= scale;
}

pub fn quant128I8(row: []const u16, su: ?[]const f16, col0: usize, q_out: *[128]i8) f32 {
    var v: [128]f64 = undefined;
    for (0..128) |i| {
        var x: f64 = spec.fromBf16(row[col0 + i]);
        if (su) |s| x *= @as(f64, @floatCast(s[col0 + i]));
        v[i] = x;
    }
    fwht128(&v);
    var amax: f64 = 0;
    for (v) |x| {
        const ax = @abs(x);
        if (ax > amax) amax = ax;
    }
    const sc: f32 = if (amax > 0) @floatCast(amax / 127.0) else 0;
    const inv: f64 = if (amax > 0) 1.0 / @as(f64, sc) else 0;
    for (0..128) |i| {
        const r = std.math.clamp(rintEven(v[i] * inv), -127.0, 127.0);
        q_out[i] = if (std.math.isFinite(r)) @intFromFloat(r) else 0;
    }
    return sc;
}

pub fn quant128H16(row: []const u16, su: ?[]const f16, col0: usize, q_out: *[128]f16) f32 {
    var qi: [128]i8 = undefined;
    const sc = quant128I8(row, su, col0, &qi);
    for (0..128) |i| q_out[i] = @floatFromInt(qi[i]);
    return sc;
}

/// Exact ordered key matching `q4_bf16_ordered_key` in `moe_route_group_nax16.metal`.
pub fn routerOrderedKey(bits: u16, idx: u32) u32 {
    if ((bits & 0x7fff) > 0x7f80) return (@as(u32, 0x10000) << 8) | (255 - idx);
    const b: u32 = if (bits == 0x8000) 0 else bits;
    const ord: u32 = if ((b & 0x8000) != 0) (~b & 0xffff) else (b ^ 0x8000);
    return (ord << 8) | (255 - idx);
}

/// Verifies top-8 picks, softmax weights, bucket tiles, slot bijection, and all 40 indirect-arg words.
pub fn verifyRoutingOutputs(
    rows: usize,
    inc_shared: bool,
    bucketed: bool,
    check_weights: bool,
    logits_bits: []const u16,
    picks: []const i32,
    weights_bits: []const u16,
    tiles: []const Tile,
    slots: []const u32,
    ind_args: []const u32,
) ?[]const u8 {
    var cnt: [256]u32 = @splat(0);
    for (0..rows) |r| {
        var keys: [256]u32 = undefined;
        for (0..256) |e| keys[e] = routerOrderedKey(logits_bits[r * 256 + e], @intCast(e));
        var want_picks: [8]u32 = undefined;
        for (0..8) |slot| {
            var best: u32 = 0;
            for (keys) |kv| if (kv > best) {
                best = kv;
            };
            const bid = 255 - (best & 0xff);
            want_picks[slot] = bid;
            keys[bid] = 0;
            const got = picks[r * 8 + slot];
            if (got != @as(i32, @intCast(bid))) return "router picks mismatch";
            cnt[bid] += 1;
        }
        if (check_weights) {
            const hi: f64 = spec.fromBf16(logits_bits[r * 256 + want_picks[0]]);
            var exps: [8]f64 = undefined;
            var sum: f64 = 0;
            for (0..8) |slot| {
                exps[slot] = @exp(@as(f64, spec.fromBf16(logits_bits[r * 256 + want_picks[slot]])) - hi);
                sum += exps[slot];
            }
            for (0..8) |slot| {
                const want_w = exps[slot] / sum;
                const got_w: f64 = spec.fromBf16(weights_bits[r * 8 + slot]);
                const tol = @max(@abs(want_w) * 0x1p-6, 0x1p-12);
                if (!std.math.isFinite(got_w) or !(@abs(got_w - want_w) <= tol)) return "router weights mismatch";
            }
        }
    }
    if (!bucketed) return null;
    var base: [256]u32 = @splat(0);
    var tot_n1: u32 = 0;
    var tot_rt_nm: u32 = 0;
    var cur: u32 = 0;
    for (0..256) |e| {
        base[e] = cur;
        cur += cnt[e];
        if (cnt[e] == 1) {
            const t = tiles[tot_n1];
            if (t.expert != e or t.off != base[e] or t.nb != 1 or t.pad0 != 0) return "router nb=1 tile mismatch";
            tot_n1 += 1;
        } else if (cnt[e] >= 2) {
            const t = tiles[128 + tot_rt_nm];
            if (t.expert != e or t.off != base[e] or t.nb != cnt[e] or t.pad0 != 0) return "router nb>=2 tile mismatch";
            tot_rt_nm += 1;
        }
    }
    const total: u32 = @intCast(rows * 8);
    var tot_nm = tot_rt_nm;
    if (inc_shared) {
        const st = tiles[128 + tot_rt_nm];
        if (st.expert != 256 or st.off != total or st.nb != rows or st.pad0 != 0) return "router shared tile mismatch";
        tot_nm += 1;
    }
    var seen: [128]bool = @splat(false);
    for (0..256) |e| {
        for (0..cnt[e]) |j| {
            const u = slots[base[e] + j];
            if (u >= total or seen[u]) return "router bucket_slots bijection failed";
            seen[u] = true;
            if (picks[u] != @as(i32, @intCast(e))) return "router bucket_slots expert mismatch";
        }
    }
    const want_ind = [40]u32{
        16, 1,      tot_n1 * 2, 0, 16, 2,      tot_nm * 2, 0,
        16, 4,      tot_nm * 2, 0, 16, 1,      tot_nm * 2, 0,
        16, tot_n1, 1,          0, 16, tot_nm, 1,          0,
        4,  16,     tot_n1,     0, 4,  16,     tot_nm,     0,
        16, 2,      tot_n1 * 2, 0, 16, 4,      tot_n1 * 2, 0,
    };
    if (!std.mem.eql(u32, ind_args[0..40], &want_ind)) return "router indirect args mismatch";
    return null;
}

pub fn fillRouterStress(rows: usize, k: usize, x: []u16, wr: []u16, ws: []u16) void {
    @memset(x, spec.toBf16(0.0));
    @memset(wr, spec.toBf16(1.0));
    @memset(ws, spec.toBf16(1.0));
    for (0..rows) |r| {
        const row = x[r * k ..][0..k];
        row[0] = spec.toBf16(32768.0);
        row[k - 32] = spec.toBf16(-32768.0);
        for (1..8) |t| row[t * 32] = spec.toBf16(1.0);
    }
}

pub fn evalRouterHost(a: std.mem.Allocator, rows: usize, experts: usize, k: usize, x: []const u16, wr: []const u16, ws: []const u16, acc: ?spec.Accum, order: rows_mod.Order, out: []f64, mag: ?[]f64) !void {
    const terms = try a.alloc(f64, k);
    defer a.free(terms);
    for (0..rows) |r| {
        for (0..experts) |e| {
            var sum: f64 = 0;
            var mg: f64 = 0;
            for (0..k) |kk| {
                const prod = @as(f64, spec.fromBf16(x[r * k + kk])) * @as(f64, spec.fromBf16(wr[e * k + kk]));
                terms[kk] = prod;
                sum += prod;
                mg += @abs(prod);
            }
            out[r * experts + e] = if (acc) |ac| rows_mod.sumIn(ac, order, terms) else sum;
            if (mag) |m| m[r * experts + e] = mg;
        }
        var sh: f64 = 0;
        var smg: f64 = 0;
        for (0..k) |kk| {
            const prod = @as(f64, spec.fromBf16(x[r * k + kk])) * @as(f64, spec.fromBf16(ws[kk]));
            terms[kk] = prod;
            sh += prod;
            smg += @abs(prod);
        }
        out[rows * experts + r] = if (acc) |ac| rows_mod.sumIn(ac, order, terms) else sh;
        if (mag) |m| m[rows * experts + r] = smg;
    }
}

pub fn evalDownReduceHost(units: usize, hidden: usize, picks: []const i32, routed: usize, shared: u32, descs: []const Desc, scales: []const f16, su_sv: []const f16, dot_dn: []const f32, act_sxs: []const f32, acc: ?spec.Accum, order: rows_mod.Order, out: []f64, mag: ?[]f64) void {
    for (0..units) |u| {
        const exp: usize = if (u < routed) @intCast(picks[u]) else shared;
        const d = descs[exp];
        const usc: f64 = unitF32(d.rate_x2);
        for (0..hidden / 128) |rb| {
            var v: [128]f64 = undefined;
            var mg_b: [128]f64 = undefined;
            for (0..128) |i| {
                var t: [4]f64 = undefined;
                var s: f64 = 0;
                var mg: f64 = 0;
                for (0..4) |k| {
                    const sc: f64 = (@as(f32, @floatCast(scales[d.sc_off + rb * 4 + k])) * @as(f32, @floatCast(usc))) * act_sxs[u * 4 + k];
                    t[k] = @as(f64, dot_dn[(u * 4 + k) * hidden + rb * 128 + i]) * sc;
                    s += t[k];
                    mg += @abs(t[k]);
                }
                v[i] = if (acc) |ac| rows_mod.sumIn(ac, order, &t) else s;
                mg_b[i] = mg;
            }
            fwht128(&v);
            var sum_mg: f64 = 0;
            for (mg_b) |x| sum_mg += x;
            const has_sv = ((d.flags & flag_has_sv) != 0) and (d.sv_off != no_vec);
            for (0..128) |i| {
                var val = v[i];
                var mval = sum_mg * 0.08838834764831845;
                if (has_sv) {
                    const sv: f64 = @floatCast(su_sv[d.sv_off + rb * 128 + i]);
                    val *= sv;
                    mval *= @abs(sv);
                }
                out[u * hidden + rb * 128 + i] = val;
                if (mag) |m| m[u * hidden + rb * 128 + i] = mval;
            }
        }
    }
}

fn replaceMust(a: std.mem.Allocator, text: []const u8, old: []const u8, new: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, text, old) == null) return error.Qwen4ContractSourceChanged;
    return std.mem.replaceOwned(u8, a, text, old, new);
}

pub fn routeSourceFor(a: std.mem.Allocator, control: RouteControl) ![]u8 {
    const base = sources.nax16_route_source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_nan => replaceMust(a, base, "logits[col0 + lid] = bfloat(v);", "logits[col0 + lid] = isnan(v) ? bfloat(0.0f) : bfloat(v);"),
        .bad_repeat => blk: {
            const s1 = try replaceMust(a, base, "logits[col0 + lid] = bfloat(v);", "logits[col0 + lid] = bfloat(v + float(atomic_load_explicit(done_cnt + 1u, memory_order_relaxed)));");
            defer a.free(s1);
            break :blk try replaceMust(a, s1, "if (lane == 0u) atomic_store_explicit(done_cnt, 0u, memory_order_relaxed);", "if (lane == 0u) { atomic_store_explicit(done_cnt, 0u, memory_order_relaxed); atomic_fetch_add_explicit(done_cnt + 1u, 1u, memory_order_relaxed); }");
        },
        .bad_shapes => replaceMust(a, base, "if (lid < nr) {", "if (lid + 1u < nr) {"),
        .bad_sums => replaceMust(a, base, "if (lane == 0u) sm[r][sg] = s_acc;", "if (lane == 0u) sm[r][sg] = float(bfloat(s_acc));"),
    };
}

pub fn evalGuReduceScaleHost(units: usize, inter: usize, picks: []const i32, routed: usize, shared: u32, descs_g: []const Desc, descs_u: []const Desc, descs_d: []const Desc, scales: []const f16, su_sv: []const f16, dot: []const f32, xsc: []const f32, acc: ?spec.Accum, order: rows_mod.Order, out: []f64, mag: ?[]f64) void {
    for (0..units) |u| {
        const exp: usize = if (u < routed) @intCast(picks[u]) else shared;
        const dg = descs_g[exp];
        const du = descs_u[exp];
        const dd = descs_d[exp];
        for (0..4) |rb| {
            var gv: [128]f64 = undefined;
            var uv: [128]f64 = undefined;
            for (0..2) |sg| {
                const d = if (sg == 0) dg else du;
                const dst = if (sg == 0) &gv else &uv;
                const usc: f64 = unitF32(d.rate_x2);
                for (0..128) |i| {
                    var t: [16]f64 = undefined;
                    var sum: f64 = 0;
                    for (0..16) |k| {
                        const sc: f64 = (@as(f32, @floatCast(scales[d.sc_off + rb * 16 + k])) * @as(f32, @floatCast(usc))) * xsc[(2 * u + sg) * 16 + k];
                        t[k] = @as(f64, dot[((2 * u + sg) * 16 + k) * inter + rb * 128 + i]) * sc;
                        sum += t[k];
                    }
                    dst[i] = if (acc) |ac| rows_mod.sumIn(ac, order, &t) else sum;
                }
                fwht128(dst);
                if (((d.flags & flag_has_sv) != 0) and (d.sv_off != no_vec)) for (0..128) |i| {
                    dst[i] *= @as(f64, @floatCast(su_sv[d.sv_off + rb * 128 + i]));
                };
            }
            var act: [128]f64 = undefined;
            for (0..128) |i| {
                const silu = (gv[i] / (1.0 + @exp(-gv[i]))) * uv[i];
                act[i] = spec.fromBf16(spec.toBf16(@floatCast(silu)));
                if (((dd.flags & flag_has_su) != 0) and (dd.su_off != no_vec)) {
                    act[i] *= @as(f64, @floatCast(su_sv[dd.su_off + rb * 128 + i]));
                }
            }
            fwht128(&act);
            var amax: f64 = 0;
            for (act) |x| amax = @max(amax, @abs(x));
            const sc: f64 = if (amax > 0) amax / 127.0 else 0;
            out[u * 4 + rb] = sc;
            if (mag) |m| m[u * 4 + rb] = sc;
        }
    }
}

pub fn evalM1DownHost(units: usize, hidden: usize, inter: usize, picks: []const i32, routed: usize, shared: u32, descs_d: []const Desc, w_host: []const u32, scales: []const f16, su_sv: []const f16, act_h16: []const f16, act_sxs: []const f32, acc: ?spec.Accum, order: rows_mod.Order, out: []f64, mag: ?[]f64) void {
    var w_blk: [128 * 128]i8 = undefined;
    for (0..units) |u| {
        const exp: usize = if (u < routed) @intCast(picks[u]) else shared;
        const d = descs_d[exp];
        const blk_w: usize = 64 * 4 * d.rate_x2;
        const usc: f64 = unitF32(d.rate_x2);
        for (0..16) |rb| {
            var dots: [4][128]f64 = undefined;
            for (0..4) |bc| {
                const off = @as(usize, @intCast(d.word_off)) + (rb * 4 + bc) * blk_w;
                decodeBlock128(w_host[off..][0..blk_w], d.rate_x2, &w_blk);
                const sc: f64 = (@as(f32, @floatCast(scales[d.sc_off + rb * 4 + bc])) * @as(f32, @floatCast(usc))) * act_sxs[u * 4 + bc];
                for (0..128) |ri| {
                    var dp: f64 = 0;
                    for (0..128) |ci| dp += @as(f64, @floatFromInt(w_blk[ri * 128 + ci])) * @as(f64, @floatCast(act_h16[u * inter + bc * 128 + ci]));
                    dots[bc][ri] = dp * sc;
                }
            }
            var v: [128]f64 = undefined;
            var mg_sum: f64 = 0;
            for (0..128) |ri| {
                const t = [4]f64{ dots[0][ri], dots[1][ri], dots[2][ri], dots[3][ri] };
                v[ri] = if (acc) |ac| rows_mod.sumIn(ac, order, &t) else (t[0] + t[1] + t[2] + t[3]);
                for (t) |tv| mg_sum += @abs(tv);
            }
            fwht128(&v);
            const has_sv = ((d.flags & flag_has_sv) != 0) and (d.sv_off != no_vec);
            for (0..128) |i| {
                var val = v[i];
                var mval = mg_sum * 0.08838834764831845;
                if (has_sv) {
                    const sv: f64 = @floatCast(su_sv[d.sv_off + rb * 128 + i]);
                    val *= sv;
                    mval *= @abs(sv);
                }
                out[u * hidden + rb * 128 + i] = val;
                if (mag) |m| m[u * hidden + rb * 128 + i] = mval;
            }
        }
    }
}

pub fn mrSourceFor(a: std.mem.Allocator, control: ExpertControl) ![]u8 {
    const base = sources.nax_mr_source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_shapes => replaceMust(a, base, "const uint rb = gid.x, unit = P.stage + gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;", "const uint rb = gid.x, unit = P.stage + gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;\n    if (rb == 15u) return;"),
        .bad_nan_xsc => replaceMust(a, base, "if (lane == 0u && rb_grp == 0u) XSC[ulong(2u * u + proj) * 16u + bc] = sxs_val;", "if (lane == 0u && rb_grp == 0u) XSC[ulong(2u * u + proj) * 16u + bc] = as_type<float>(0x7fc00000u);"),
        .bad_nan_sxs => replaceMust(a, base, "if (lane == 0u) ACT_SXS[ulong(unit) * 4u + rb] = sc;", "if (lane == 0u) ACT_SXS[ulong(unit) * 4u + rb] = as_type<float>(0x7fc00000u);"),
        .bad_nan_h16 => replaceMust(a, base, "dst_q[lane]       = half(q.x);", "dst_q[lane]       = as_type<half>(ushort(0x7e00u));"),
        .bad_sums_gu => replaceMust(a, base, "v.x = fma(dp[off],       c, v.x);", "v.x = float(bfloat(fma(dp[off],       c, v.x)));"),
        .bad_sums_m1 => replaceMust(a, base, "v.x = fma(sm_out[k][lane],       sc_k, v.x);", "v.x = float(bfloat(fma(sm_out[k][lane],       sc_k, v.x)));"),
    };
}
