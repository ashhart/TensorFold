//! Verification and reference checkers for all 12 Qwen4 Metal 4 MR/M1 TFQ MoE expert kernels.
const std = @import("std");
const ct = @import("contract");
const ref = @import("metal_qwen4_nax_mr_ref.zig");

const spec = ct.spec;
const shared_id: usize = 9;
const top_k: usize = 8;
const hidden_dim: usize = 2048;
const inter_dim: usize = 512;

pub fn scaleMatches(got: f32, want: f32, rel: f32, abs_min: f32) bool {
    if (!std.math.isFinite(got) or !std.math.isFinite(want)) return false;
    return @abs(got - want) <= @max(@abs(want) * rel, abs_min);
}

pub fn quantMatches(got: f64, want: f64) bool {
    if (!std.math.isFinite(got) or !std.math.isFinite(want)) return false;
    return @abs(got - want) <= 2.0;
}

pub fn evalWbH(c: anytype, rows: usize, routed: usize, dn: []const f64, want: []f64, mag: ?[]f64) void {
    for (0..rows) |r| for (0..hidden_dim) |h| {
        var br: f64 = 0;
        var mg: f64 = 0;
        for (0..9) |k| {
            const u = if (k < top_k) r * top_k + k else routed + r;
            const vb: f64 = spec.fromBf16(spec.toBf16(@floatCast(dn[u * hidden_dim + h])));
            const wt: f64 = if (k < top_k) spec.fromBf16(c.w_route_host.items[r * top_k + k]) else 1.0 / (1.0 + @exp(-@as(f64, spec.fromBf16(c.sh_gate_host.items[r]))));
            br += vb * wt;
            mg += @abs(vb * wt);
        }
        const brb: f64 = spec.fromBf16(spec.toBf16(@floatCast(br)));
        for (0..4) |s| {
            const off = (r * 4 + s) * hidden_dim + h;
            const h0: f64 = spec.fromBf16(c.h_init_host.items[off]);
            const iv: f64 = spec.fromBf16(c.inj_host.items[r * 4 + s]);
            want[off] = brb * iv + h0;
            if (mag) |m| m[off] = mg * @abs(iv) + @abs(h0);
        }
    };
}

pub fn checkGuDot(c: anytype, routed: usize, units: usize, nf: bool) ?[]const u8 {
    const dot_bytes = c.rig.bytes(c.dot_ref, 2 * units * 16 * inter_dim * 4);
    const dot_got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, dot_bytes));
    const xsc_got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c.rig.bytes(c.xsc_ref, 2 * units * 16 * 4)));
    const u_start: usize = if (c.variant == .gu_shared) routed else 0;
    if (c.variant == .gu_shared) {
        for (dot_bytes[0 .. 2 * routed * 16 * inter_dim * 4]) |b| if (b != 0xff) return "gu_shared overwrote routed DOT";
    }
    var w_blk: [128 * 128]i8 = undefined;
    var qx: [128]i8 = undefined;
    for (u_start..units) |u| {
        const r_idx = if (u < routed) u / top_k else u - routed;
        const exp: usize = if (u < routed) @intCast(c.picks_host.items[u]) else shared_id;
        for (0..2) |proj| {
            const desc = if (proj == 0) c.descs_g[exp] else c.descs_u[exp];
            const has_su = ((desc.flags & ref.flag_has_su) != 0) and (desc.su_off != ref.no_vec);
            const su: ?[]const f16 = if (has_su) c.susv_host.items[desc.su_off..][0..hidden_dim] else null;
            const blk_w: usize = 64 * 4 * desc.rate_x2;
            for (0..16) |bc| {
                const got_sc = xsc_got[(2 * u + proj) * 16 + bc];
                if (nf and bc == 0 and r_idx >= 1 and r_idx <= 3) {
                    if (!(std.math.isInf(got_sc) and got_sc > 0)) return "nonfinite gu XSC did not propagate +inf";
                    continue;
                }
                if (nf and bc == 0 and r_idx == 0) continue;
                const want_sc = ref.quant128I8(c.x_host.items[r_idx * hidden_dim ..][0..hidden_dim], su, bc * 128, &qx);
                if (!scaleMatches(got_sc, want_sc, 1e-4, 1e-6)) return "gu XSC mismatch";
                for (0..4) |rb| {
                    const off = @as(usize, @intCast(desc.word_off)) + (rb * 16 + bc) * blk_w;
                    ref.decodeBlock128(c.w_host.items[off..][0..blk_w], desc.rate_x2, &w_blk);
                    for (0..128) |ri| {
                        var acc: i32 = 0;
                        for (0..128) |ci| acc += @as(i32, w_blk[ri * 128 + ci]) * @as(i32, qx[ci]);
                        const got = dot_got[((2 * u + proj) * 16 + bc) * inter_dim + rb * 128 + ri];
                        if (got != @as(f32, @floatFromInt(acc))) return "gu DOT int32 mismatch";
                    }
                }
            }
        }
    }
    return null;
}

pub fn checkGuReduce(c: anytype, routed: usize, units: usize, nf: bool) ?[]const u8 {
    const sxs_got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c.rig.bytes(c.act_sxs_ref, units * 4 * 4)));
    const q_bytes = c.rig.bytes(c.act_q_ref, units * inter_dim * (if (c.variant == .gu_red_i8) @as(usize, 1) else 2));
    for (0..units) |u| {
        const r_idx = if (u < routed) u / top_k else u - routed;
        const exp: usize = if (u < routed) @intCast(c.picks_host.items[u]) else shared_id;
        const dg = c.descs_g[exp];
        const du = c.descs_u[exp];
        const dd = c.descs_d[exp];
        for (0..4) |rb| {
            const got_sxs = sxs_got[u * 4 + rb];
            if (nf and rb == 0 and r_idx == 1 and u == top_k) {
                if (!(std.math.isInf(got_sxs) and got_sxs > 0)) return "nonfinite gu_reduce ACT_SXS did not propagate +inf";
                continue;
            }
            if (nf and rb == 0 and r_idx <= 3 and (u == 0 or u == top_k or u == 2 * top_k or u == 3 * top_k)) continue;
            var gv: [128]f64 = undefined;
            var uv: [128]f64 = undefined;
            for (0..2) |sg| {
                const d = if (sg == 0) dg else du;
                const dst = if (sg == 0) &gv else &uv;
                const usc: f64 = ref.unitF32(d.rate_x2);
                for (0..128) |i| {
                    var sum: f64 = 0;
                    for (0..16) |k| {
                        const sc = (@as(f64, @floatCast(c.scales_host.items[d.sc_off + rb * 16 + k])) * usc) * @as(f64, c.xsc_host.items[(2 * u + sg) * 16 + k]);
                        sum += @as(f64, c.dot_host.items[((2 * u + sg) * 16 + k) * inter_dim + rb * 128 + i]) * sc;
                    }
                    dst[i] = sum;
                }
                ref.fwht128(dst);
                if (((d.flags & ref.flag_has_sv) != 0) and (d.sv_off != ref.no_vec)) for (0..128) |i| {
                    dst[i] *= @as(f64, @floatCast(c.susv_host.items[d.sv_off + rb * 128 + i]));
                };
            }
            var act: [128]f64 = undefined;
            for (0..128) |i| {
                const silu = (gv[i] / (1.0 + @exp(-gv[i]))) * uv[i];
                act[i] = spec.fromBf16(spec.toBf16(@floatCast(silu)));
                if (((dd.flags & ref.flag_has_su) != 0) and (dd.su_off != ref.no_vec)) {
                    act[i] *= @as(f64, @floatCast(c.susv_host.items[dd.su_off + rb * 128 + i]));
                }
            }
            ref.fwht128(&act);
            var amax: f64 = 0;
            for (act) |x| amax = @max(amax, @abs(x));
            const want_sc: f32 = if (amax > 0) @floatCast(amax / 127.0) else 0;
            if (!scaleMatches(got_sxs, want_sc, 0x1p-6, 1e-5)) return "gu_reduce ACT_SXS mismatch";
            const inv: f64 = if (amax > 0) 1.0 / @as(f64, want_sc) else 0;
            for (0..128) |i| {
                const wq = std.math.clamp(ref.rintEven(act[i] * inv), -127.0, 127.0);
                const gq: f64 = if (c.variant == .gu_red_i8) @floatFromInt(@as(i8, @bitCast(q_bytes[u * inter_dim + rb * 128 + i]))) else @floatCast(std.mem.bytesAsSlice(f16, @as([]align(2) const u8, @alignCast(q_bytes)))[u * inter_dim + rb * 128 + i]);
                if (!quantMatches(gq, wq)) return "gu_reduce ACT_Q mismatch";
            }
        }
    }
    return null;
}

pub fn checkDownDot(c: anytype, rows: usize, routed: usize, units: usize) ?[]const u8 {
    const out_u = if (c.variant == .dn_shared) rows else units;
    const dot_got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c.rig.bytes(c.dot_ref, out_u * 4 * hidden_dim * 4)));
    var w_blk: [128 * 128]i8 = undefined;
    for (0..out_u) |oi| {
        const u = if (c.variant == .dn_shared) routed + oi else oi;
        const exp: usize = if (u < routed) @intCast(c.picks_host.items[u]) else shared_id;
        const d = c.descs_d[exp];
        const blk_w: usize = 64 * 4 * d.rate_x2;
        for (0..4) |bc| for (0..16) |rb| {
            const off = @as(usize, @intCast(d.word_off)) + (rb * 4 + bc) * blk_w;
            ref.decodeBlock128(c.w_host.items[off..][0..blk_w], d.rate_x2, &w_blk);
            const act = c.act_i8_host.items[u * inter_dim + bc * 128 ..][0..128];
            for (0..128) |ri| {
                var acc: i32 = 0;
                for (0..128) |ci| acc += @as(i32, w_blk[ri * 128 + ci]) * @as(i32, act[ci]);
                if (dot_got[(oi * 4 + bc) * hidden_dim + rb * 128 + ri] != @as(f32, @floatFromInt(acc))) return "down DOT_DN int32 mismatch";
            }
        };
    }
    return null;
}

pub fn checkDownReduce(c: anytype, units: usize, nf: bool) !?[]const u8 {
    const n = units * hidden_dim;
    const want = try c.a.alloc(f64, n);
    defer c.a.free(want);
    const mag = try c.a.alloc(f64, n);
    defer c.a.free(mag);
    try c.reference(want, mag);
    const out = try c.rig.outputBytes();
    var planted: usize = 0;
    for (0..n) |i| {
        const got = spec.read(.bf16, out, i);
        if (nf) {
            if (spec.classOf(want[i]) != .finite) planted += 1;
            if (spec.classOf(got) != spec.classOf(want[i])) return "down_reduce nonfinite class mismatch";
        } else {
            const lim = @max(@abs(want[i]) * 0x1p-6 + mag[i] * 0x1p-19, 0x1p-12);
            if (!std.math.isFinite(got) or !(@abs(got - want[i]) <= lim)) return "down_reduce numerical mismatch";
        }
    }
    if (nf and (planted == 0 or planted == n)) return "down_reduce nonfinite planted coverage invalid";
    return null;
}

pub fn checkDownWb(c: anytype, rows: usize, routed: usize, units: usize, nf: bool) !?[]const u8 {
    const h_n = rows * 4 * hidden_dim;
    const want = try c.a.alloc(f64, h_n);
    defer c.a.free(want);
    const mag = try c.a.alloc(f64, h_n);
    defer c.a.free(mag);
    const dn = try c.a.alloc(f64, units * hidden_dim);
    defer c.a.free(dn);
    ref.evalDownReduceHost(units, hidden_dim, c.picks_host.items, routed, shared_id, &c.descs_d, c.scales_host.items, c.susv_host.items, c.dot_host.items, c.act_sxs_host.items, null, .sequential, dn, null);
    evalWbH(c, rows, routed, dn, want, mag);
    const h_got = c.rig.bytes(c.h_ref, h_n * 2);
    const on_got = c.rig.bytes(c.out_norm_ref, h_n * 2);
    const ss_got: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, c.rig.bytes(c.hc_ss_ref, rows * 4 * 4)));
    const nxt_got: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, c.rig.bytes(c.hc_next_ref, 32 * 4)));
    for (nxt_got) |z| if (z != 0) return "down_wb HC_SS_NEXT not zeroed";
    var planted: usize = 0;
    for (0..rows) |r| for (0..4) |s| {
        var ss_want: f64 = 0;
        var row_fin = true;
        for (0..hidden_dim) |h| {
            const idx = (r * 4 + s) * hidden_dim + h;
            const hg = spec.read(.bf16, h_got, idx);
            const ong = spec.read(.bf16, on_got, idx);
            const nw: f64 = c.nw_host.items[s * hidden_dim + h];
            if (nf) {
                if (spec.classOf(want[idx]) != .finite) {
                    planted += 1;
                    row_fin = false;
                }
                if (spec.classOf(hg) != spec.classOf(want[idx])) return "down_wb H nonfinite class mismatch";
                if (spec.classOf(ong) != spec.classOf(want[idx] * nw)) return "down_wb OUT_NORM nonfinite class mismatch";
            } else {
                const lim = @max(@abs(want[idx]) * 0x1p-5 + mag[idx] * 0x1p-18, 0x1p-11);
                if (!std.math.isFinite(hg) or !(@abs(hg - want[idx]) <= lim)) return "down_wb H mismatch";
                const w_on = hg * nw;
                if (!std.math.isFinite(ong) or !(@abs(ong - w_on) <= @max(@abs(w_on) * 0x1p-6, 0x1p-11))) return "down_wb OUT_NORM mismatch";
                ss_want += hg * hg;
            }
        }
        if (!nf and row_fin) {
            const exp_ss: i64 = @intFromFloat(ref.rintEven(@min(ss_want * 1024.0, 1.0e8)));
            if (@abs(@as(i64, ss_got[r * 4 + s]) - exp_ss) > 64) return "down_wb HC_SS mismatch";
        }
    };
    if (nf and (planted == 0 or planted == h_n)) return "down_wb nonfinite planted coverage invalid";
    return null;
}

pub fn checkM1Down(c: anytype, routed: usize, units: usize, nf: bool) !?[]const u8 {
    const out = try c.rig.outputBytes();
    var w_blk: [128 * 128]i8 = undefined;
    var planted: usize = 0;
    for (0..units) |u| {
        const exp: usize = if (u < routed) @intCast(c.picks_host.items[u]) else shared_id;
        const d = c.descs_d[exp];
        const blk_w: usize = 64 * 4 * d.rate_x2;
        const usc: f64 = ref.unitF32(d.rate_x2);
        for (0..16) |rb| {
            var v: [128]f64 = @splat(0);
            var mg_sum: f64 = 0;
            for (0..4) |bc| {
                const off = @as(usize, @intCast(d.word_off)) + (rb * 4 + bc) * blk_w;
                ref.decodeBlock128(c.w_host.items[off..][0..blk_w], d.rate_x2, &w_blk);
                const sc = (@as(f64, @floatCast(c.scales_host.items[d.sc_off + rb * 4 + bc])) * usc) * @as(f64, c.act_sxs_host.items[u * 4 + bc]);
                for (0..128) |ri| {
                    var dot: f64 = 0;
                    for (0..128) |ci| dot += @as(f64, @floatFromInt(w_blk[ri * 128 + ci])) * @as(f64, @floatCast(c.act_h16_host.items[u * inter_dim + bc * 128 + ci]));
                    v[ri] += dot * sc;
                    mg_sum += @abs(dot * sc);
                }
            }
            ref.fwht128(&v);
            const has_sv = ((d.flags & ref.flag_has_sv) != 0) and (d.sv_off != ref.no_vec);
            for (0..128) |i| {
                var want = v[i];
                if (has_sv) want *= @as(f64, @floatCast(c.susv_host.items[d.sv_off + rb * 128 + i]));
                const got = spec.read(.bf16, out, u * hidden_dim + rb * 128 + i);
                if (nf) {
                    if (spec.classOf(want) != .finite) planted += 1;
                    if (spec.classOf(got) != spec.classOf(want)) return "m1_down nonfinite class mismatch";
                } else {
                    const lim = @max(@abs(want) * 0x1p-6 + mg_sum * 0x1p-19, 0x1p-12);
                    if (!std.math.isFinite(got) or !(@abs(got - want) <= lim)) return "m1_down numerical mismatch";
                }
            }
        }
    }
    if (nf and (planted == 0 or planted == units * hidden_dim)) return "m1_down nonfinite planted coverage invalid";
    return null;
}
