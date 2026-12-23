//! Bit-accurate host execution helpers for Muse-Glimmer fractional_q4 Split-K, Split-KV, and Top-K kernels.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const ref = @import("cuda_ref.zig");

const Dtype = cfg_mod.Dtype;

pub fn ptrAs(comptime T: type, addr: u64) [*]T {
    return @ptrFromInt(@as(usize, @intCast(addr)));
}

pub fn constPtrAs(comptime T: type, addr: u64) [*]const T {
    return @ptrFromInt(@as(usize, @intCast(addr)));
}

pub fn argVal(comptime T: type, params: [*]?*anyopaque, idx: usize) T {
    const p: *const T = @ptrCast(@alignCast(params[idx].?));
    return p.*;
}

fn q4DotSlice(x_row: []const u16, w_mma: [*]const u8, w_so: [*]const u32, col_n: usize, k: usize, grp0: usize, grp1: usize) f32 {
    const n_groups = k >> 8;
    const half_k = k >> 1;
    var acc: f32 = 0.0;
    for (grp0..grp1) |grp| {
        const so = w_so[col_n * n_groups + grp];
        if (so == 0) continue;
        const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(so)))));
        const off: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(so >> 16)))));
        const d0 = grp << 8;
        for (d0..d0 + 256) |d| {
            const b = w_mma[col_n * half_k + (d >> 1)];
            const nib: u32 = if ((d & 1) != 0) (b >> 4) & 0xF else b & 0xF;
            const wv = ref.load16(ref.store16((@as(f32, @floatFromInt(nib)) + off) * sc, .bf16), .bf16);
            acc = @mulAdd(f32, ref.load16(x_row[d], .bf16), wv, acc);
        }
    }
    return acc;
}

pub fn execQ4Gemm(p: [*]?*anyopaque) void {
    const x = constPtrAs(u16, argVal(u64, p, 0));
    const w_mma = constPtrAs(u8, argVal(u64, p, 1));
    const w_so = constPtrAs(u32, argVal(u64, p, 2));
    const out_addr = argVal(u64, p, 3);
    const m: usize = @intCast(argVal(i32, p, 4));
    const n: usize = @intCast(argVal(i32, p, 5));
    const k: usize = @intCast(argVal(i32, p, 6));
    const out_f32 = argVal(i32, p, 7) != 0;
    const splits: usize = @intCast(argVal(i32, p, 8));
    const n_groups = k >> 8;
    for (0..splits) |sp| {
        const g0 = (sp * n_groups) / splits;
        const g1 = ((sp + 1) * n_groups) / splits;
        for (0..m) |r| {
            const x_row = x[r * k ..][0..k];
            for (0..n) |c| {
                const acc = q4DotSlice(x_row, w_mma, w_so, c, k, g0, g1);
                if (splits > 1) {
                    ptrAs(f32, out_addr)[(sp * m + r) * n + c] = acc;
                } else if (out_f32) {
                    ptrAs(f32, out_addr)[r * n + c] = acc;
                } else {
                    ptrAs(u16, out_addr)[r * n + c] = ref.store16(acc, .bf16);
                }
            }
        }
    }
}

pub fn execQ4SplitkReduce(p: [*]?*anyopaque) void {
    const part = constPtrAs(f32, argVal(u64, p, 0));
    const out_addr = argVal(u64, p, 1);
    const elems: usize = @intCast(argVal(i64, p, 2));
    const splits: usize = @intCast(argVal(i32, p, 3));
    const out_f32 = argVal(i32, p, 4) != 0;
    for (0..elems) |i| {
        var acc = part[i];
        for (1..splits) |s| acc += part[s * elems + i];
        if (out_f32) ptrAs(f32, out_addr)[i] = acc else ptrAs(u16, out_addr)[i] = ref.store16(acc, .bf16);
    }
}

pub fn execQ4Qkvg(p: [*]?*anyopaque, has_sk: bool) void {
    const x = constPtrAs(u16, argVal(u64, p, 0));
    const mats = [4]struct { w: u64, so: u64, out: u64, n: usize }{
        .{ .w = argVal(u64, p, 1), .so = argVal(u64, p, 2), .out = argVal(u64, p, 3), .n = @intCast(argVal(i32, p, 4)) },
        .{ .w = argVal(u64, p, 5), .so = argVal(u64, p, 6), .out = argVal(u64, p, 7), .n = @intCast(argVal(i32, p, 8)) },
        .{ .w = argVal(u64, p, 9), .so = argVal(u64, p, 10), .out = argVal(u64, p, 11), .n = @intCast(argVal(i32, p, 12)) },
        .{ .w = argVal(u64, p, 13), .so = argVal(u64, p, 14), .out = argVal(u64, p, 15), .n = @intCast(argVal(i32, p, 16)) },
    };
    const sk_addr: u64 = if (has_sk) argVal(u64, p, 17) else 0;
    const m: usize = @intCast(argVal(i32, p, if (has_sk) 18 else 17));
    const k: usize = @intCast(argVal(i32, p, if (has_sk) 19 else 18));
    const splits: usize = if (has_sk) @intCast(argVal(i32, p, 20)) else 1;
    const n_tot = mats[0].n + mats[1].n + mats[2].n + mats[3].n;
    const n_groups = k >> 8;
    for (0..splits) |sp| {
        const g0 = (sp * n_groups) / splits;
        const g1 = ((sp + 1) * n_groups) / splits;
        for (0..m) |r| {
            const x_row = x[r * k ..][0..k];
            var col_off: usize = 0;
            for (mats) |mt| {
                for (0..mt.n) |c| {
                    const acc = q4DotSlice(x_row, constPtrAs(u8, mt.w), constPtrAs(u32, mt.so), c, k, g0, g1);
                    if (splits > 1) {
                        ptrAs(f32, sk_addr)[(sp * m + r) * n_tot + col_off + c] = acc;
                    } else {
                        ptrAs(u16, mt.out)[r * mt.n + c] = ref.store16(acc, .bf16);
                    }
                }
                col_off += mt.n;
            }
        }
    }
}

pub fn execQ4QkvgReduce(p: [*]?*anyopaque) void {
    const sk = constPtrAs(f32, argVal(u64, p, 0));
    const outs = [4]struct { out: u64, n: usize }{
        .{ .out = argVal(u64, p, 1), .n = @intCast(argVal(i32, p, 2)) },
        .{ .out = argVal(u64, p, 3), .n = @intCast(argVal(i32, p, 4)) },
        .{ .out = argVal(u64, p, 5), .n = @intCast(argVal(i32, p, 6)) },
        .{ .out = argVal(u64, p, 7), .n = @intCast(argVal(i32, p, 8)) },
    };
    const m: usize = @intCast(argVal(i32, p, 9));
    const splits: usize = @intCast(argVal(i32, p, 10));
    const n_tot = outs[0].n + outs[1].n + outs[2].n + outs[3].n;
    for (0..m) |r| {
        var col_off: usize = 0;
        for (outs) |ot| {
            for (0..ot.n) |c| {
                var acc = sk[r * n_tot + col_off + c];
                for (1..splits) |s| acc += sk[(s * m + r) * n_tot + col_off + c];
                ptrAs(u16, ot.out)[r * ot.n + c] = ref.store16(acc, .bf16);
            }
            col_off += ot.n;
        }
    }
}

pub fn execQ4GateUpSwiglu(p: [*]?*anyopaque) void {
    const x = constPtrAs(u16, argVal(u64, p, 0));
    const wg = constPtrAs(u8, argVal(u64, p, 1));
    const sog = constPtrAs(u32, argVal(u64, p, 2));
    const wu = constPtrAs(u8, argVal(u64, p, 3));
    const sou = constPtrAs(u32, argVal(u64, p, 4));
    const out = ptrAs(u16, argVal(u64, p, 5));
    const m: usize = @intCast(argVal(i32, p, 6));
    const n: usize = @intCast(argVal(i32, p, 7));
    const k: usize = @intCast(argVal(i32, p, 8));
    const n_groups = k >> 8;
    for (0..m) |r| {
        const x_row = x[r * k ..][0..k];
        for (0..n) |c| {
            const gv = ref.load16(ref.store16(q4DotSlice(x_row, wg, sog, c, k, 0, n_groups), .bf16), .bf16);
            const uv = ref.load16(ref.store16(q4DotSlice(x_row, wu, sou, c, k, 0, n_groups), .bf16), .bf16);
            const silu = gv / (1.0 + @exp(-gv));
            out[r * n + c] = ref.store16(silu * uv, .bf16);
        }
    }
}

pub fn execGqaFlashSplit(p: [*]?*anyopaque) void {
    const q = constPtrAs(u16, argVal(u64, p, 0));
    const kc = constPtrAs(u16, argVal(u64, p, 1));
    const vc = constPtrAs(u16, argVal(u64, p, 2));
    const gate_addr = argVal(u64, p, 3);
    const out = ptrAs(u16, argVal(u64, p, 4));
    const part_o = ptrAs(f32, argVal(u64, p, 5));
    const part_m = ptrAs(f32, argVal(u64, p, 6));
    const part_l = ptrAs(f32, argVal(u64, p, 7));
    const pos = constPtrAs(i64, argVal(u64, p, 8));
    const rows: usize = @intCast(argVal(i32, p, 11));
    const qh: usize = @intCast(argVal(i32, p, 12));
    const kvh: usize = @intCast(argVal(i32, p, 13));
    const kv_slots: usize = @intCast(argVal(i64, p, 14));
    const ring_win: usize = @intCast(argVal(i32, p, 15));
    const splits: usize = @intCast(argVal(i32, p, 16));
    const sm_scale = argVal(f32, p, 17);
    const hd: usize = 128;
    const q_row = qh * hd;
    const kv_row = kvh * hd;
    if (splits == 1) {
        for (0..rows) |r| {
            const g_opt: ?[]const u16 = if (gate_addr != 0) constPtrAs(u16, gate_addr)[r * q_row ..][0..q_row] else null;
            ref.gqaDecodeGatedRing(q[r * q_row ..][0..q_row], kc[0 .. kv_slots * kv_row], vc[0 .. kv_slots * kv_row], g_opt, out[r * q_row ..][0..q_row], pos[r], qh, kvh, hd, kv_slots, ring_win, sm_scale, .bf16);
        }
        return;
    }
    const group = qh / kvh;
    for (0..rows) |r| {
        const p_r = pos[r];
        const t_start: usize = if (ring_win > 0 and p_r >= @as(i64, @intCast(ring_win))) @intCast(p_r - @as(i64, @intCast(ring_win)) + 1) else 0;
        const t_len: usize = @intCast(p_r - @as(i64, @intCast(t_start)) + 1);
        for (0..qh) |h| {
            const kvh_i = h / group;
            const q_vec = q[(r * qh + h) * hd ..][0..hd];
            for (0..splits) |sp| {
                const s0 = (sp * t_len) / splits;
                const s1 = ((sp + 1) * t_len) / splits;
                const slot_idx = (r * qh + h) * splits + sp;
                var m_val: f32 = -std.math.inf(f32);
                var l_val: f32 = 0.0;
                var o_acc: [128]f32 = @splat(0.0);
                for (s0..s1) |ti| {
                    const t_pos = t_start + ti;
                    const kv_slot = if (ring_win > 0) t_pos % kv_slots else t_pos;
                    const k_vec = kc[(kv_slot * kvh + kvh_i) * hd ..][0..hd];
                    const v_vec = vc[(kv_slot * kvh + kvh_i) * hd ..][0..hd];
                    var dot: f32 = 0.0;
                    for (0..hd) |d| dot = @mulAdd(f32, ref.load16(q_vec[d], .bf16), ref.load16(k_vec[d], .bf16), dot);
                    const score = dot * sm_scale;
                    const m_new = @max(m_val, score);
                    const alpha = if (m_val == -std.math.inf(f32)) 0.0 else @exp(m_val - m_new);
                    const beta = @exp(score - m_new);
                    l_val = l_val * alpha + beta;
                    for (0..hd) |d| o_acc[d] = o_acc[d] * alpha + beta * ref.load16(v_vec[d], .bf16);
                    m_val = m_new;
                }
                part_m[slot_idx] = m_val;
                part_l[slot_idx] = l_val;
                @memcpy(part_o[slot_idx * hd ..][0..hd], &o_acc);
            }
        }
    }
}

pub fn execGqaReduce(rows: usize, p: [*]?*anyopaque) void {
    const part_o = constPtrAs(f32, argVal(u64, p, 0));
    const part_m = constPtrAs(f32, argVal(u64, p, 1));
    const part_l = constPtrAs(f32, argVal(u64, p, 2));
    const gate_addr = argVal(u64, p, 3);
    const out = ptrAs(u16, argVal(u64, p, 4));
    const qh: usize = @intCast(argVal(i32, p, 5));
    const splits: usize = @intCast(argVal(i32, p, 6));
    const dt: Dtype = if (argVal(i32, p, 7) != 0) .fp16 else .bf16;
    const hd: usize = 128;
    for (0..rows) |r| {
        for (0..qh) |h| {
            const base = (r * qh + h) * splits;
            var m_max: f32 = -std.math.inf(f32);
            for (0..splits) |sp| m_max = @max(m_max, part_m[base + sp]);
            var l_sum: f32 = 0.0;
            var o_acc: [128]f32 = @splat(0.0);
            for (0..splits) |sp| {
                const l_s = part_l[base + sp];
                if (l_s == 0.0) continue;
                const w = @exp(part_m[base + sp] - m_max);
                l_sum += l_s * w;
                const po = part_o[(base + sp) * hd ..][0..hd];
                for (0..hd) |d| o_acc[d] += po[d] * w;
            }
            const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
            const out_h = out[(r * qh + h) * hd ..][0..hd];
            for (0..hd) |d| {
                var val = o_acc[d] * inv_l;
                if (gate_addr != 0) {
                    const gv = ref.load16(constPtrAs(u16, gate_addr)[(r * qh + h) * hd + d], dt);
                    val *= 1.0 / (1.0 + @exp(-gv));
                }
                out_h[d] = ref.store16(val, dt);
            }
        }
    }
}

fn orderKey(v: f32) u32 {
    if (std.math.isNan(v)) return 0;
    const b: u32 = @bitCast(v);
    return if ((b & 0x8000_0000) != 0) ~b else (b | 0x8000_0000);
}

pub fn execTopkP1(p: [*]?*anyopaque) void {
    const logits = constPtrAs(f32, argVal(u64, p, 0));
    const part_k = ptrAs(u32, argVal(u64, p, 1));
    const part_i = ptrAs(u32, argVal(u64, p, 2));
    const vocab: usize = @intCast(argVal(i32, p, 3));
    const rows: usize = @intCast(argVal(i32, p, 4));
    const chunks: usize = @intCast(argVal(i32, p, 5));
    const k: usize = @intCast(argVal(i32, p, 6));
    const inv_t = argVal(f32, p, 7);
    const per = (vocab + chunks - 1) / chunks;
    var sk: [6400]u32 = undefined;
    for (0..rows) |r| {
        const row = logits[r * vocab ..][0..vocab];
        for (0..chunks) |ch| {
            const v0 = ch * per;
            const v1 = @min(vocab, @max(v0, @min(vocab, v0 + per)));
            const len = if (v1 > v0) v1 - v0 else 0;
            for (0..len) |off| sk[off] = orderKey(row[v0 + off] * inv_t);
            const ob = (r * chunks + ch) * k;
            for (0..k) |m| {
                var bk: u32 = 0;
                var bi: usize = std.math.maxInt(usize);
                for (0..len) |off| {
                    if (sk[off] > bk or (sk[off] == bk and bk != 0 and off < bi)) {
                        bk = sk[off];
                        bi = off;
                    }
                }
                part_k[ob + m] = bk;
                part_i[ob + m] = if (bk != 0 and bi < len) @intCast(v0 + bi) else 0xffff_ffff;
                if (bk != 0 and bi < len) sk[bi] = 0;
            }
        }
    }
}

pub fn execTopkP2(p: [*]?*anyopaque) void {
    const logits = constPtrAs(f32, argVal(u64, p, 0));
    const part_k = constPtrAs(u32, argVal(u64, p, 1));
    const part_i = constPtrAs(u32, argVal(u64, p, 2));
    const out_v = ptrAs(f32, argVal(u64, p, 3));
    const out_i = ptrAs(u32, argVal(u64, p, 4));
    const vocab: usize = @intCast(argVal(i32, p, 5));
    const rows: usize = @intCast(argVal(i32, p, 6));
    const n: usize = @intCast(argVal(i32, p, 7));
    const k: usize = @intCast(argVal(i32, p, 8));
    var sk: [4096]u32 = undefined;
    var si: [4096]u32 = undefined;
    for (0..rows) |r| {
        const row = logits[r * vocab ..][0..vocab];
        @memcpy(sk[0..n], part_k[r * n ..][0..n]);
        @memcpy(si[0..n], part_i[r * n ..][0..n]);
        for (0..k) |m| {
            var bk: u32 = 0;
            var bi: u32 = 0xffff_ffff;
            var bp: usize = n;
            for (0..n) |idx| {
                if (sk[idx] > bk or (sk[idx] == bk and bk != 0 and si[idx] < bi)) {
                    bk = sk[idx];
                    bi = si[idx];
                    bp = idx;
                }
            }
            out_i[r * k + m] = bi;
            out_v[r * k + m] = if (bk != 0 and bi < vocab) row[bi] else -std.math.inf(f32);
            if (bp < n) sk[bp] = 0;
        }
    }
}
