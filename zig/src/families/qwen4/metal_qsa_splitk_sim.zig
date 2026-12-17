//! Host mirror of qsa_splitk_adapt.metal and fixed-16 QSA reference under parameterized math contracts.
const std = @import("std");
const host = @import("mtp_host.zig");
const splitk = @import("metal_qsa_splitk.zig");

pub const SumOrder = enum { xor_asc, xor_desc, serial };
pub const ExpKind = enum { exact, fast_1ulp };
pub const MathModel = struct { sum_order: SumOrder = .xor_asc, exp_kind: ExpKind = .exact };

pub const AttentionInputs = struct {
    q: []const u16,
    kc: []const u16,
    vc: []const u16,
    ids: []const i32,
    nk: []const i32,
    sparse: []const i32,
    gp: []const u16 = &.{},
};

pub fn simdSumModel(lanes: [32]f32, order: SumOrder) f32 {
    if (order == .serial) {
        var acc: f32 = 0.0;
        for (lanes) |v| acc = acc + v;
        return acc;
    }
    var cur = lanes;
    if (order == .xor_desc) {
        var stride: usize = 16;
        while (stride > 0) : (stride >>= 1) {
            for (0..stride) |i| cur[i] = cur[i] + cur[i + stride];
        }
        return cur[0];
    }
    var stride: usize = 1;
    while (stride < 32) : (stride <<= 1) {
        var i: usize = 0;
        while (i < 32) : (i += stride * 2) cur[i] = cur[i] + cur[i + stride];
    }
    return cur[0];
}

pub fn expModel(x: f32, kind: ExpKind) f32 {
    const y: f32 = @exp(x);
    if (kind == .exact or x == 0.0 or !std.math.isFinite(y) or y <= 0.0) return y;
    return @bitCast(@as(u32, @bitCast(y)) ^ 1);
}

fn outputGate(ratio: f32, g: f32, round_mid: u32) u16 {
    const x = host.float(host.bf16(ratio));
    const e: f32 = @exp(if (round_mid != 0) -@abs(g) else if (g < 0.0) 0.5 * g else -g);
    const res: f32 = if (round_mid != 0)
        x * host.float(host.bf16((if (g < 0.0) e else 1.0) / (1.0 + e)))
    else if (g < 0.0)
        ((x * e) * e) / (1.0 + e * e)
    else
        x * (1.0 / (1.0 + e));
    return host.bf16(res);
}

/// Exact host mirror of qwen4_qsa_splitk_parts parameterized over simd_sum and metal::exp contracts.
pub fn simSplitkParts(args: splitk.SplitkArgs, in: AttentionInputs, po: []f32, pm: []f32, model: MathModel) void {
    const d_len: usize = splitk.head_dim;
    const per: usize = 8;
    const group_size = args.heads / args.kv;
    if (args.parts != 16 and args.parts != 32 and args.parts != 64) return;
    const sub_per_part: usize = args.parts / splitk.logical_parts;
    const sgs_per_tg: usize = splitk.sgs_per_part / sub_per_part;
    for (0..args.rows) |r| {
        const nk_raw = in.nk[r];
        const is_sparse = in.sparse[r] != 0;
        for (0..args.heads) |h| {
            const kvh = h / group_size;
            for (0..args.parts) |part| {
                const lp = part / sub_per_part;
                const sub = part % sub_per_part;
                for (0..sgs_per_tg) |sg| {
                    const g = sub * sgs_per_tg + sg;
                    const at = (r * args.heads + h) * splitk.canonical_slots + lp * splitk.sgs_per_part + g;
                    if (nk_raw < 0) {
                        @memset(po[at * d_len ..][0..d_len], std.math.nan(f32));
                        pm[at * 2] = std.math.nan(f32);
                        pm[at * 2 + 1] = std.math.nan(f32);
                        continue;
                    }
                    const n: u64 = @intCast(nk_raw);
                    const lo: usize = @intCast((@as(u64, lp) * n) / splitk.logical_parts);
                    const hi: usize = @intCast((@as(u64, lp + 1) * n) / splitk.logical_parts);
                    if (lo >= hi) {
                        @memset(po[at * d_len ..][0..d_len], 0.0);
                        pm[at * 2] = -std.math.inf(f32);
                        pm[at * 2 + 1] = 0.0;
                        continue;
                    }
                    var o_sg: [splitk.head_dim]f32 = @splat(0.0);
                    var m: f32 = -std.math.inf(f32);
                    var l: f32 = 0.0;
                    var poisoned = false;
                    var j = lo + g;
                    while (j < hi) : (j += splitk.sgs_per_part) {
                        const raw_id = if (is_sparse) in.ids[r * args.ids_stride + j] else @as(i32, @intCast(j));
                        if (raw_id < 0 or @as(u32, @intCast(raw_id)) >= args.capacity) {
                            poisoned = true;
                            break;
                        }
                        const key = (@as(usize, @intCast(raw_id)) * args.kv + kvh) * d_len;
                        const q_base = (r * args.heads + h) * d_len;
                        var lane_sc: [32]f32 = @splat(0.0);
                        var bad_v = false;
                        for (0..32) |lane| {
                            var sc_l: f32 = 0.0;
                            for (0..per) |i| {
                                const d = lane * per + i;
                                if (std.math.isNan(host.float(in.vc[key + d]))) bad_v = true;
                                sc_l = @mulAdd(f32, args.scale * host.float(in.q[q_base + d]), host.float(in.kc[key + d]), sc_l);
                            }
                            lane_sc[lane] = sc_l;
                        }
                        const sc = simdSumModel(lane_sc, model.sum_order);
                        if (std.math.isNan(sc) or bad_v) {
                            poisoned = true;
                            break;
                        }
                        const mn = @max(m, sc);
                        const f: f32 = if (m == -std.math.inf(f32)) 0.0 else expModel(m - mn, model.exp_kind);
                        const e: f32 = if (sc == -std.math.inf(f32)) 0.0 else expModel(sc - mn, model.exp_kind);
                        l = @mulAdd(f32, l, f, e);
                        for (0..d_len) |d| o_sg[d] = @mulAdd(f32, e, host.float(in.vc[key + d]), o_sg[d] * f);
                        m = mn;
                    }
                    if (poisoned) {
                        @memset(po[at * d_len ..][0..d_len], std.math.nan(f32));
                        pm[at * 2] = std.math.nan(f32);
                        pm[at * 2 + 1] = std.math.nan(f32);
                    } else {
                        @memcpy(po[at * d_len ..][0..d_len], &o_sg);
                        pm[at * 2] = m;
                        pm[at * 2 + 1] = l;
                    }
                }
            }
        }
    }
}

/// Exact host mirror of qwen4_qsa_splitk_merge parameterized over metal::exp contract.
pub fn simSplitkMerge(args: splitk.SplitkArgs, po: []const f32, pm: []const f32, gp: []const u16, out: []u16, model: MathModel) void {
    const d_len: usize = splitk.head_dim;
    if (args.parts != 16 and args.parts != 32 and args.parts != 64) return;
    for (0..args.rows) |r| for (0..args.heads) |h| {
        const at = (r * args.heads + h) * splitk.canonical_slots;
        const dst = out[(r * args.heads + h) * d_len ..][0..d_len];
        for (0..d_len) |d| {
            var part_o: [splitk.logical_parts]f32 = undefined;
            var part_m: [splitk.logical_parts]f32 = undefined;
            var part_l: [splitk.logical_parts]f32 = undefined;
            var top: f32 = -std.math.inf(f32);
            var bad = false;
            for (0..splitk.logical_parts) |lp| {
                var top_p: f32 = -std.math.inf(f32);
                var any_nan_p = false;
                for (0..splitk.sgs_per_part) |g| {
                    const s_idx = at + lp * splitk.sgs_per_part + g;
                    const mg = pm[s_idx * 2];
                    if (std.math.isNan(mg) or std.math.isNan(pm[s_idx * 2 + 1])) any_nan_p = true else if (mg > top_p) top_p = mg;
                }
                if (any_nan_p) {
                    bad = true;
                    break;
                }
                var po_p: f32 = 0.0;
                var pm_l_p: f32 = 0.0;
                for (0..splitk.sgs_per_part) |g| {
                    const s_idx = at + lp * splitk.sgs_per_part + g;
                    const mg = pm[s_idx * 2];
                    const og = po[s_idx * d_len + d];
                    if (std.math.isNan(og)) {
                        bad = true;
                        break;
                    }
                    const mine: f32 = if (mg == -std.math.inf(f32)) 0.0 else expModel(mg - top_p, model.exp_kind);
                    po_p = po_p + (og * mine);
                    pm_l_p = pm_l_p + (if (mg == -std.math.inf(f32)) 0.0 else pm[s_idx * 2 + 1] * mine);
                }
                if (bad) break;
                part_o[lp] = po_p;
                part_m[lp] = top_p;
                part_l[lp] = pm_l_p;
                if (top_p > top) top = top_p;
            }
            if (bad) {
                dst[d] = host.bf16(std.math.nan(f32));
                continue;
            }
            var total: f32 = 0.0;
            var acc: f32 = 0.0;
            for (0..splitk.logical_parts) |lp| {
                const mk = part_m[lp];
                const w: f32 = if (mk == -std.math.inf(f32)) 0.0 else expModel(mk - top, model.exp_kind);
                total = @mulAdd(f32, part_l[lp], w, total);
                acc = @mulAdd(f32, part_o[lp], w, acc);
            }
            const ratio: f32 = if (total > 0.0) acc / total else 0.0;
            dst[d] = if (args.apply_gate != 0) outputGate(ratio, host.float(gp[r * args.proj_w + h * 512 + d_len + d]), args.round_mid) else host.bf16(ratio);
        }
    };
}

/// Independent fixed-16 QSA reference matching q4_attn_parts + q4_attn_merge under any simd_sum/exp model.
pub fn refFixed16Attention(a: std.mem.Allocator, args: splitk.SplitkArgs, in: AttentionInputs, out: []u16, model: MathModel) !void {
    if (args.rows == 0 or args.heads == 0 or args.kv == 0 or (args.heads % args.kv) != 0) return error.Qwen4SplitkShape;
    const d_len: usize = splitk.head_dim;
    const group_size = args.heads / args.kv;
    const po16 = try a.alloc(f32, splitk.logical_parts * d_len);
    defer a.free(po16);
    const pm16 = try a.alloc(f32, splitk.logical_parts * 2);
    defer a.free(pm16);
    for (0..args.rows) |r| {
        const nk_raw = in.nk[r];
        const is_sparse = in.sparse[r] != 0;
        for (0..args.heads) |h| {
            const kvh = h / group_size;
            const dst = out[(r * args.heads + h) * d_len ..][0..d_len];
            if (nk_raw < 0) {
                @memset(dst, host.bf16(std.math.nan(f32)));
                continue;
            }
            const n: u64 = @intCast(nk_raw);
            for (0..splitk.logical_parts) |p| {
                const lo: usize = @intCast((@as(u64, p) * n) / splitk.logical_parts);
                const hi: usize = @intCast((@as(u64, p + 1) * n) / splitk.logical_parts);
                if (lo >= hi) {
                    @memset(po16[p * d_len ..][0..d_len], 0.0);
                    pm16[p * 2] = -std.math.inf(f32);
                    pm16[p * 2 + 1] = 0.0;
                    continue;
                }
                var ms: [splitk.sgs_per_part]f32 = @splat(-std.math.inf(f32));
                var ls: [splitk.sgs_per_part]f32 = @splat(0.0);
                var tile: [splitk.sgs_per_part][splitk.head_dim]f32 = undefined;
                for (0..splitk.sgs_per_part) |g| {
                    var o_sg: [splitk.head_dim]f32 = @splat(0.0);
                    var m: f32 = -std.math.inf(f32);
                    var l: f32 = 0.0;
                    var poisoned = false;
                    var j = lo + g;
                    while (j < hi) : (j += splitk.sgs_per_part) {
                        const raw_id = if (is_sparse) in.ids[r * args.ids_stride + j] else @as(i32, @intCast(j));
                        if (raw_id < 0 or @as(u32, @intCast(raw_id)) >= args.capacity) {
                            poisoned = true;
                            break;
                        }
                        const key = (@as(usize, @intCast(raw_id)) * args.kv + kvh) * d_len;
                        const q_base = (r * args.heads + h) * d_len;
                        var lane_sc: [32]f32 = @splat(0.0);
                        var bad_v = false;
                        for (0..32) |lane| {
                            var sc_l: f32 = 0.0;
                            for (0..8) |i| {
                                const d = lane * 8 + i;
                                if (std.math.isNan(host.float(in.vc[key + d]))) bad_v = true;
                                sc_l = @mulAdd(f32, args.scale * host.float(in.q[q_base + d]), host.float(in.kc[key + d]), sc_l);
                            }
                            lane_sc[lane] = sc_l;
                        }
                        const sc = simdSumModel(lane_sc, model.sum_order);
                        if (std.math.isNan(sc) or bad_v) {
                            poisoned = true;
                            break;
                        }
                        const mn = @max(m, sc);
                        const f: f32 = if (m == -std.math.inf(f32)) 0.0 else expModel(m - mn, model.exp_kind);
                        const e: f32 = if (sc == -std.math.inf(f32)) 0.0 else expModel(sc - mn, model.exp_kind);
                        l = @mulAdd(f32, l, f, e);
                        for (0..d_len) |d| o_sg[d] = @mulAdd(f32, e, host.float(in.vc[key + d]), o_sg[d] * f);
                        m = mn;
                    }
                    if (poisoned) {
                        ms[g] = std.math.nan(f32);
                        ls[g] = std.math.nan(f32);
                        @memset(&tile[g], std.math.nan(f32));
                    } else {
                        ms[g] = m;
                        ls[g] = l;
                        tile[g] = o_sg;
                    }
                }
                var top_p: f32 = -std.math.inf(f32);
                var any_nan = false;
                for (0..splitk.sgs_per_part) |g| if (std.math.isNan(ms[g]) or std.math.isNan(ls[g])) {
                    any_nan = true;
                } else if (ms[g] > top_p) {
                    top_p = ms[g];
                };
                if (any_nan) {
                    @memset(po16[p * d_len ..][0..d_len], std.math.nan(f32));
                    pm16[p * 2] = std.math.nan(f32);
                    pm16[p * 2 + 1] = std.math.nan(f32);
                    continue;
                }
                for (0..splitk.sgs_per_part) |g| {
                    const mine: f32 = if (ms[g] == -std.math.inf(f32)) 0.0 else expModel(ms[g] - top_p, model.exp_kind);
                    for (0..d_len) |d| tile[g][d] = tile[g][d] * mine;
                }
                for (0..d_len) |d| {
                    var acc_p: f32 = 0.0;
                    for (0..splitk.sgs_per_part) |g| acc_p = acc_p + tile[g][d];
                    po16[p * d_len + d] = acc_p;
                }
                var total_p: f32 = 0.0;
                for (0..splitk.sgs_per_part) |g| total_p = total_p + (if (ms[g] == -std.math.inf(f32)) 0.0 else ls[g] * expModel(ms[g] - top_p, model.exp_kind));
                pm16[p * 2] = top_p;
                pm16[p * 2 + 1] = total_p;
            }
            var top: f32 = -std.math.inf(f32);
            var any_nan_m = false;
            for (0..splitk.logical_parts) |p| if (std.math.isNan(pm16[p * 2])) {
                any_nan_m = true;
            } else if (pm16[p * 2] > top) {
                top = pm16[p * 2];
            };
            if (any_nan_m) {
                @memset(dst, host.bf16(std.math.nan(f32)));
                continue;
            }
            for (0..d_len) |d| {
                var total: f32 = 0.0;
                var acc: f32 = 0.0;
                var bad = false;
                for (0..splitk.logical_parts) |p| {
                    const mk = pm16[p * 2];
                    const lk = pm16[p * 2 + 1];
                    const pk = po16[p * d_len + d];
                    if (std.math.isNan(lk) or std.math.isNan(pk)) {
                        bad = true;
                        break;
                    }
                    const w: f32 = if (mk == -std.math.inf(f32)) 0.0 else expModel(mk - top, model.exp_kind);
                    total = @mulAdd(f32, lk, w, total);
                    acc = @mulAdd(f32, pk, w, acc);
                }
                if (bad) {
                    dst[d] = host.bf16(std.math.nan(f32));
                    continue;
                }
                const ratio: f32 = if (total > 0.0) acc / total else 0.0;
                dst[d] = if (args.apply_gate != 0) outputGate(ratio, host.float(in.gp[r * args.proj_w + h * 512 + d_len + d]), args.round_mid) else host.bf16(ratio);
            }
        }
    }
}
