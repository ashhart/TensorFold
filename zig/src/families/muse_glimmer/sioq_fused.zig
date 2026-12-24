//! Fused Metal SiOQ v0.9.8 QKVG and gate_up SwiGLU dispatch helpers for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const sioq = @import("sioq.zig");
const Gpu = sioq.Gpu;
const Ref = sioq.Ref;
const SioqMat = sioq.SioqMat;
const QuantBatchArgs = sioq.QuantBatchArgs;
const QkvgArgs = sioq.QkvgArgs;
const GemmBf16Args = sioq.GemmBf16Args;
const KvgPrefillArgs = sioq.KvgPrefillArgs;
const GuSwigluArgs = sioq.GuSwigluArgs;
const ceilDiv = sioq.ceilDiv;

fn sameQuantInput(a: SioqMat, b: SioqMat) bool {
    if (a.blk128 != b.blk128 or a.use_rot != b.use_rot) return false;
    if (!a.use_rot) return true;
    return a.rot_seed_right == b.rot_seed_right;
}

fn planQuantSlots(mats: []const SioqMat, rows: u32, k: u32) struct { args: QuantBatchArgs, rots: [4]Ref } {
    const nb: u32 = k >> 7;
    const i8_stride: u32 = rows * k;
    var args = QuantBatchArgs{
        .M = rows,
        .K = k,
        .x_stride = k,
        .n_targets = @intCast(mats.len),
        .flags = @splat(0),
        .act_i8_off = @splat(0),
        .act_sc_off = @splat(0),
    };
    var rots: [4]Ref = undefined;
    var cur_i8: u32 = 0;
    var cur_sc: u32 = 0;
    for (mats, 0..) |m, ti| {
        var dup: ?usize = null;
        for (0..ti) |j| {
            if (sameQuantInput(mats[j], m)) {
                dup = j;
                break;
            }
        }
        if (dup) |j| {
            args.flags[ti] = (@as(u32, @intFromBool(m.use_rot)) << 0) | (@as(u32, @intFromBool(m.blk128)) << 1) | 4;
            args.act_i8_off[ti] = args.act_i8_off[j];
            args.act_sc_off[ti] = args.act_sc_off[j];
        } else {
            const sc_stride: u32 = if (m.blk128) rows * nb * 4 else rows * 4;
            args.flags[ti] = (@as(u32, @intFromBool(m.use_rot)) << 0) | (@as(u32, @intFromBool(m.blk128)) << 1);
            args.act_i8_off[ti] = cur_i8;
            args.act_sc_off[ti] = cur_sc;
            cur_i8 += i8_stride;
            cur_sc += sc_stride;
        }
        rots[ti] = if (m.use_rot) m.rot_signs.? else .{ .buf = undefined, .off = 0 };
    }
    return .{ .args = args, .rots = rots };
}

pub fn canFuseQkvg(g: *const Gpu, rows: u32, k: u32) bool {
    if (!g.fuse_enabled) return false;
    if (rows == 0 or rows > g.max_rows or k == 0 or (k & 127) != 0) return false;
    const need_i8: usize = 4 * @as(usize, rows) * k;
    const need_sc: usize = 4 * @as(usize, rows) * (k >> 7) * 4;
    return need_i8 <= g.act_i8_bytes and need_sc <= g.act_scales_bytes;
}

pub fn canFuseGateUp(g: *const Gpu, mg_mat: SioqMat, mu_mat: SioqMat, rows: u32, k: u32, n: u32) bool {
    if (!g.fuse_enabled) return false;
    if (mg_mat.kind != .hsq4_gauss_g16 or mu_mat.kind != .hsq4_gauss_g16) return false;
    if (mg_mat.blk128 != mu_mat.blk128) return false;
    if (mg_mat.k != k or mu_mat.k != k or mg_mat.n != n or mu_mat.n != n) return false;
    if (rows == 0 or rows > g.max_rows or k == 0 or (k & 127) != 0) return false;
    const need_i8: usize = 2 * @as(usize, rows) * k;
    const need_sc: usize = 2 * @as(usize, rows) * (k >> 7) * 4;
    return need_i8 <= g.act_i8_bytes and need_sc <= g.act_scales_bytes;
}

/// Encodes fused Q, K, V, Gate projections with 1x batched single-pass quant and direct BF16 outputs. Decode (M <= 8)
pub fn encodeQkvg(
    g: *const Gpu,
    e: mtl.ComputeEncoder,
    q_mat: SioqMat,
    k_mat: SioqMat,
    v_mat: SioqMat,
    g_mat: SioqMat,
    x: Ref,
    y_q: Ref,
    y_k: Ref,
    y_v: Ref,
    y_g: Ref,
    rows: u32,
    k: u32,
    x_stride: u32,
    q_stride: u32,
    k_stride: u32,
    v_stride: u32,
    g_stride: u32,
) void {
    const mats = [_]SioqMat{ q_mat, k_mat, v_mat, g_mat };
    std.debug.assert(canFuseQkvg(g, rows, k));
    std.debug.assert(q_mat.k == k and k_mat.k == k and v_mat.k == k and g_mat.k == k);

    var plan = planQuantSlots(&mats, rows, k);
    plan.args.x_stride = x_stride;
    for (0..4) |ti| {
        if (!mats[ti].use_rot) plan.rots[ti] = .{ .buf = g.dummy_rot, .off = 0 };
    }

    // 1. Batched single-pass quant (1 launch + 1 barrier for all 4 projections)
    e.setPipeline(g.pipes.quant_batch);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(plan.rots[0].buf, plan.rots[0].off, 1);
    e.setBuffer(plan.rots[1].buf, plan.rots[1].off, 2);
    e.setBuffer(plan.rots[2].buf, plan.rots[2].off, 3);
    e.setBuffer(plan.rots[3].buf, plan.rots[3].off, 4);
    e.setBuffer(g.act_i8, 0, 5);
    e.setBuffer(g.act_scales, 0, 6);
    e.setValue(plan.args, 7);
    e.dispatchGroups(mtl.Size.of(rows, 4, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();

    const ys = [_]Ref{ y_q, y_k, y_v, y_g };
    const y_strides = [_]u32{ q_stride, k_stride, v_stride, g_stride };

    if (rows <= 8) {
        var qargs = QkvgArgs{
            .M = rows,
            .K = k,
            .kind = undefined,
            .blk128 = undefined,
            .N = undefined,
            .y_stride = y_strides,
            .act_i8_off = plan.args.act_i8_off,
            .act_sc_off = plan.args.act_sc_off,
            .tg_end = undefined,
        };
        var tg_acc: u32 = 0;
        for (0..4) |i| {
            qargs.kind[i] = @backingInt(mats[i].kind);
            qargs.blk128[i] = @intFromBool(mats[i].blk128);
            qargs.N[i] = mats[i].n;
            tg_acc += ceilDiv(mats[i].n, 8);
            qargs.tg_end[i] = tg_acc;
        }
        e.setPipeline(g.pipes.qkvg_decode_bf16);
        e.setBuffer(g.act_i8, 0, 0);
        e.setBuffer(g.act_scales, 0, 1);
        e.setBuffer(q_mat.codes.buf, q_mat.codes.off, 2);
        e.setBuffer(q_mat.scales.buf, q_mat.scales.off, 3);
        e.setBuffer(k_mat.codes.buf, k_mat.codes.off, 4);
        e.setBuffer(k_mat.scales.buf, k_mat.scales.off, 5);
        e.setBuffer(v_mat.codes.buf, v_mat.codes.off, 6);
        e.setBuffer(v_mat.scales.buf, v_mat.scales.off, 7);
        e.setBuffer(g_mat.codes.buf, g_mat.codes.off, 8);
        e.setBuffer(g_mat.scales.buf, g_mat.scales.off, 9);
        e.setBuffer(y_q.buf, y_q.off, 10);
        e.setBuffer(y_k.buf, y_k.off, 11);
        e.setBuffer(y_v.buf, y_v.off, 12);
        e.setBuffer(y_g.buf, y_g.off, 13);
        e.setValue(qargs, 14);
        e.dispatchGroups(mtl.Size.of(tg_acc, 1, 1), mtl.Size.of(128, 1, 1));
        return;
    }

    // Prefill (M >= 9): dispatch HI6(Q) + batched HSQ4(K,V,G) concurrently with ZERO barriers!
    const kvg_same_hsq4 = (k_mat.kind == .hsq4_gauss_g16 and v_mat.kind == .hsq4_gauss_g16 and g_mat.kind == .hsq4_gauss_g16 and
        k_mat.blk128 == v_mat.blk128 and k_mat.blk128 == g_mat.blk128);

    if (q_mat.kind == .hi6_lut64) {
        const p_opt = g.pipes.hi6_prefill_bf16;
        const bm: u32 = if (p_opt != null) 64 else 32;
        const pipe = p_opt orelse g.pipes.hi6_prefill_simd_bf16;
        e.setPipeline(pipe);
        e.setBuffer(g.act_i8, plan.args.act_i8_off[0], 0);
        e.setBuffer(g.act_scales, plan.args.act_sc_off[0], 1);
        e.setBuffer(q_mat.codes.buf, q_mat.codes.off, 2);
        e.setBuffer(q_mat.scales.buf, q_mat.scales.off, 3);
        e.setBuffer(y_q.buf, y_q.off, 4);
        e.setValue(GemmBf16Args{ .M = rows, .N = q_mat.n, .K = k, .y_stride = q_stride }, 5);
        e.dispatchGroups(mtl.Size.of(ceilDiv(q_mat.n, 64), ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
    } else {
        // Uncommon fallback if Q is HSQ4 in a custom checkpoint.
        encodePrefillSlotDirectBf16(g, e, q_mat, plan.args.act_i8_off[0], plan.args.act_sc_off[0], y_q, rows, k, q_stride);
    }

    if (kvg_same_hsq4) {
        const is_blk128 = k_mat.blk128;
        const p_nax = if (is_blk128) g.pipes.kvg_prefill_blk128_nax else g.pipes.kvg_prefill_rot_nax;
        const bm: u32 = if (p_nax != null) 64 else 32;
        const pipe = p_nax orelse (if (is_blk128) g.pipes.kvg_prefill_blk128_simd else g.pipes.kvg_prefill_rot_simd);
        const t0 = ceilDiv(k_mat.n, 64);
        const t1 = t0 + ceilDiv(v_mat.n, 64);
        const t2 = t1 + ceilDiv(g_mat.n, 64);
        const kargs = KvgPrefillArgs{
            .M = rows,
            .K = k,
            .N = .{ k_mat.n, v_mat.n, g_mat.n },
            .y_stride = .{ k_stride, v_stride, g_stride },
            .act_i8_off = .{ plan.args.act_i8_off[1], plan.args.act_i8_off[2], plan.args.act_i8_off[3] },
            .act_sc_off = .{ plan.args.act_sc_off[1], plan.args.act_sc_off[2], plan.args.act_sc_off[3] },
            .tg_end = .{ t0, t1, t2 },
        };
        e.setPipeline(pipe);
        e.setBuffer(g.act_i8, 0, 0);
        e.setBuffer(g.act_scales, 0, 1);
        e.setBuffer(k_mat.codes.buf, k_mat.codes.off, 2);
        e.setBuffer(k_mat.scales.buf, k_mat.scales.off, 3);
        e.setBuffer(v_mat.codes.buf, v_mat.codes.off, 4);
        e.setBuffer(v_mat.scales.buf, v_mat.scales.off, 5);
        e.setBuffer(g_mat.codes.buf, g_mat.codes.off, 6);
        e.setBuffer(g_mat.scales.buf, g_mat.scales.off, 7);
        e.setBuffer(y_k.buf, y_k.off, 8);
        e.setBuffer(y_v.buf, y_v.off, 9);
        e.setBuffer(y_g.buf, y_g.off, 10);
        e.setValue(kargs, 11);
        e.dispatchGroups(mtl.Size.of(t2, ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
    } else {
        for (1..4) |i| {
            encodePrefillSlotDirectBf16(g, e, mats[i], plan.args.act_i8_off[i], plan.args.act_sc_off[i], ys[i], rows, k, y_strides[i]);
        }
    }
}

fn encodePrefillSlotDirectBf16(
    g: *const Gpu,
    e: mtl.ComputeEncoder,
    mat: SioqMat,
    i8_off: u32,
    sc_off: u32,
    y: Ref,
    rows: u32,
    k: u32,
    y_stride: u32,
) void {
    if (mat.kind == .hi6_lut64) {
        const p_opt = g.pipes.hi6_prefill_bf16;
        const bm: u32 = if (p_opt != null) 64 else 32;
        const pipe = p_opt orelse g.pipes.hi6_prefill_simd_bf16;
        e.setPipeline(pipe);
        e.setBuffer(g.act_i8, i8_off, 0);
        e.setBuffer(g.act_scales, sc_off, 1);
        e.setBuffer(mat.codes.buf, mat.codes.off, 2);
        e.setBuffer(mat.scales.buf, mat.scales.off, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setValue(GemmBf16Args{ .M = rows, .N = mat.n, .K = k, .y_stride = y_stride }, 5);
        e.dispatchGroups(mtl.Size.of(ceilDiv(mat.n, 64), ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
    } else {
        const p_nax = if (mat.blk128) g.pipes.kvg_prefill_blk128_nax else g.pipes.kvg_prefill_rot_nax;
        const bm: u32 = if (p_nax != null) 64 else 32;
        const pipe = p_nax orelse (if (mat.blk128) g.pipes.kvg_prefill_blk128_simd else g.pipes.kvg_prefill_rot_simd);
        const t = ceilDiv(mat.n, 64);
        const kargs = KvgPrefillArgs{
            .M = rows,
            .K = k,
            .N = .{ mat.n, 0, 0 },
            .y_stride = .{ y_stride, 0, 0 },
            .act_i8_off = .{ i8_off, i8_off, i8_off },
            .act_sc_off = .{ sc_off, sc_off, sc_off },
            .tg_end = .{ t, t, t },
        };
        e.setPipeline(pipe);
        e.setBuffer(g.act_i8, 0, 0);
        e.setBuffer(g.act_scales, 0, 1);
        e.setBuffer(mat.codes.buf, mat.codes.off, 2);
        e.setBuffer(mat.scales.buf, mat.scales.off, 3);
        e.setBuffer(mat.codes.buf, mat.codes.off, 4);
        e.setBuffer(mat.scales.buf, mat.scales.off, 5);
        e.setBuffer(mat.codes.buf, mat.codes.off, 6);
        e.setBuffer(mat.scales.buf, mat.scales.off, 7);
        e.setBuffer(y.buf, y.off, 8);
        e.setBuffer(y.buf, y.off, 9);
        e.setBuffer(y.buf, y.off, 10);
        e.setValue(kargs, 11);
        e.dispatchGroups(mtl.Size.of(t, ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
    }
}

/// Encodes fused HSQ4_GAUSS_G16 `act = bf16(silu(bf16(x @ Wg^T)) * bf16(x @ Wu^T))`. 1 batched single-pass quant + 1 b
pub fn encodeGateUpSwiglu(
    g: *const Gpu,
    e: mtl.ComputeEncoder,
    mg_mat: SioqMat,
    mu_mat: SioqMat,
    x: Ref,
    out_act: Ref,
    rows: u32,
    k: u32,
    n: u32,
    x_stride: u32,
    y_stride: u32,
) void {
    std.debug.assert(canFuseGateUp(g, mg_mat, mu_mat, rows, k, n));
    const mats = [_]SioqMat{ mg_mat, mu_mat };
    var plan = planQuantSlots(&mats, rows, k);
    plan.args.x_stride = x_stride;
    for (0..2) |ti| {
        if (!mats[ti].use_rot) plan.rots[ti] = .{ .buf = g.dummy_rot, .off = 0 };
    }
    plan.rots[2] = .{ .buf = g.dummy_rot, .off = 0 };
    plan.rots[3] = .{ .buf = g.dummy_rot, .off = 0 };

    // 1. Batched single-pass quant (1 launch + 1 barrier)
    e.setPipeline(g.pipes.quant_batch);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(plan.rots[0].buf, plan.rots[0].off, 1);
    e.setBuffer(plan.rots[1].buf, plan.rots[1].off, 2);
    e.setBuffer(plan.rots[2].buf, plan.rots[2].off, 3);
    e.setBuffer(plan.rots[3].buf, plan.rots[3].off, 4);
    e.setBuffer(g.act_i8, 0, 5);
    e.setBuffer(g.act_scales, 0, 6);
    e.setValue(plan.args, 7);
    e.dispatchGroups(mtl.Size.of(rows, 2, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();

    const gargs = GuSwigluArgs{
        .M = rows,
        .N = n,
        .K = k,
        .y_stride = y_stride,
        .g_act_i8_off = plan.args.act_i8_off[0],
        .g_act_sc_off = plan.args.act_sc_off[0],
        .u_act_i8_off = plan.args.act_i8_off[1],
        .u_act_sc_off = plan.args.act_sc_off[1],
    };

    if (rows <= 8) {
        const blk128_u32: u32 = @intFromBool(mg_mat.blk128);
        e.setPipeline(g.pipes.gu_swiglu_decode);
        e.setBuffer(g.act_i8, 0, 0);
        e.setBuffer(g.act_scales, 0, 1);
        e.setBuffer(mg_mat.codes.buf, mg_mat.codes.off, 2);
        e.setBuffer(mg_mat.scales.buf, mg_mat.scales.off, 3);
        e.setBuffer(mu_mat.codes.buf, mu_mat.codes.off, 4);
        e.setBuffer(mu_mat.scales.buf, mu_mat.scales.off, 5);
        e.setBuffer(out_act.buf, out_act.off, 6);
        e.setValue(gargs, 7);
        e.setValue(blk128_u32, 8);
        e.dispatchGroups(mtl.Size.of(ceilDiv(n, 8), 1, 1), mtl.Size.of(128, 1, 1));
        return;
    }

    const is_blk128 = mg_mat.blk128;
    const p_nax = if (is_blk128) g.pipes.gu_swiglu_prefill_blk128_nax else g.pipes.gu_swiglu_prefill_rot_nax;
    const bm: u32 = if (p_nax != null) 64 else 32;
    const pipe = p_nax orelse (if (is_blk128) g.pipes.gu_swiglu_prefill_blk128_simd else g.pipes.gu_swiglu_prefill_rot_simd);
    e.setPipeline(pipe);
    e.setBuffer(g.act_i8, 0, 0);
    e.setBuffer(g.act_scales, 0, 1);
    e.setBuffer(mg_mat.codes.buf, mg_mat.codes.off, 2);
    e.setBuffer(mg_mat.scales.buf, mg_mat.scales.off, 3);
    e.setBuffer(mu_mat.codes.buf, mu_mat.codes.off, 4);
    e.setBuffer(mu_mat.scales.buf, mu_mat.scales.off, 5);
    e.setBuffer(out_act.buf, out_act.off, 6);
    e.setValue(gargs, 7);
    e.dispatchGroups(mtl.Size.of(ceilDiv(n, 64), ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
}
