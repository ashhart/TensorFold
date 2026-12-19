//! NemoChonk fused 100% exact native BF16 Draft LM-Head Top-3 + Online Safe-Softmax (M=1..4)
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

/// Host-mapped Top-3 result per row (32 bytes/row, aligned for direct GPU store).
pub const Top3Row = extern struct {
    id: [3]u32,
    pad0: u32,
    prob: [3]f32,
    pad1: u32,
};

comptime {
    std.debug.assert(@sizeOf(Top3Row) == 32);
}

fn emitInsertTop3(
    b: *Builder,
    v0: *u32,
    id0: *u32,
    v1: *u32,
    id1: *u32,
    v2: *u32,
    id2: *u32,
    cand_v: u32,
    cand_i: u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const gt0 = b.logicalOr(b.fGt(cand_v, v0.*), b.logicalAnd(b.fEq(cand_v, v0.*), b.uLt(cand_i, id0.*)));
    const gt1 = b.logicalOr(b.fGt(cand_v, v1.*), b.logicalAnd(b.fEq(cand_v, v1.*), b.uLt(cand_i, id1.*)));
    const gt2 = b.logicalOr(b.fGt(cand_v, v2.*), b.logicalAnd(b.fEq(cand_v, v2.*), b.uLt(cand_i, id2.*)));

    const nv2 = b.select(tf32, gt1, v1.*, b.select(tf32, gt2, cand_v, v2.*));
    const ni2 = b.select(tu32, gt1, id1.*, b.select(tu32, gt2, cand_i, id2.*));
    const nv1 = b.select(tf32, gt0, v0.*, b.select(tf32, gt1, cand_v, v1.*));
    const ni1 = b.select(tu32, gt0, id0.*, b.select(tu32, gt1, cand_i, id1.*));
    const nv0 = b.select(tf32, gt0, cand_v, v0.*);
    const ni0 = b.select(tu32, gt0, cand_i, id0.*);

    v0.* = nv0;
    id0.* = ni0;
    v1.* = nv1;
    id1.* = ni1;
    v2.* = nv2;
    id2.* = ni2;
}

/// Persistent 128-WG fused exact BF16 Draft LMHead + Top-3 + Online Safe-Softmax partial reduction!
pub fn buildLmHeadTop3(a: std.mem.Allocator, comptime M: u32) ![]u32 {
    comptime std.debug.assert(M >= 1 and M <= 4);

    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sh_f = b.declareWorkgroupArray(tf32, 4 * M * 5);
    const sh_i = b.declareWorkgroupArray(tu32, 4 * M * 3);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const part_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);

    const lane = b.localIdX();
    const wave = b.localIdY();
    const wg = b.workgroupIdX();
    const neg_big = b.constF32(-3.4028234e38);
    const inv_idx = b.constU32(0xFFFFFFFF);

    const if_init = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    inline for (0..M) |rm| {
        const slot = b.uadd(b.constU32(rm * 4), wave);
        const fb = b.umul(slot, b.constU32(5));
        const ib = b.umul(slot, b.constU32(3));
        b.storeWorkgroup(sh_f, fb, neg_big);
        b.storeWorkgroup(sh_f, b.uadd(fb, b.constU32(1)), neg_big);
        b.storeWorkgroup(sh_f, b.uadd(fb, b.constU32(2)), neg_big);
        b.storeWorkgroup(sh_f, b.uadd(fb, b.constU32(3)), neg_big);
        b.storeWorkgroup(sh_f, b.uadd(fb, b.constU32(4)), b.constF32(0.0));
        b.storeWorkgroup(sh_i, ib, inv_idx);
        b.storeWorkgroup(sh_i, b.uadd(ib, b.constU32(1)), inv_idx);
        b.storeWorkgroup(sh_i, b.uadd(ib, b.constU32(2)), inv_idx);
    }
    b.ifEnd(if_init);

    const row_bytes = b.shlU64(b.u32ToU64(k_dim), 1);
    var acc_v: [M]u32 = undefined;
    inline for (0..M) |rm| acc_v[rm] = b.declVar(tf32);

    const r_v = b.declVarInit(tu32, b.uadd(b.shl32(wg, b.constU32(2)), wave));
    const lp_row = b.loopBegin();
    const r0 = b.loadVar(r_v, tu32);
    nc.loopCondDontUnroll(&b, lp_row, b.uLt(r0, n_dim));

    const w_row = b.addrOff(w_base, b.mulU64(b.u32ToU64(r0), row_bytes));
    inline for (0..M) |rm| b.storeVar(acc_v[rm], b.constF32(0.0));

    const k_v = b.declVarInit(tu32, b.shl32(lane, b.constU32(3)));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(k, k_dim));

    const w_raw = b.loadV4U32Nt(b.addrU16(w_row, k));
    inline for (0..M) |rm| {
        const x_addr = if (M == 1) b.addrU16(x_base, k) else b.addr2D(x_base, b.constU32(rm), k_dim, k, 1);
        const xv = nc.emitUnpackBf16x8(&b, b.loadV4U32(x_addr));
        var al = b.loadVar(acc_v[rm], tf32);
        inline for (0..4) |wi| {
            const ww = b.compositeExtract(tu32, w_raw, wi);
            al = b.fma(xv[wi * 2], b.bf16FromU32Lo(ww), al);
            al = b.fma(xv[wi * 2 + 1], b.bf16FromU32Hi(ww), al);
        }
        b.storeVar(acc_v[rm], al);
    }

    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(k, b.constU32(256)));
    b.loopEnd(lp);

    inline for (0..M) |rm| {
        const sum = nc.reduceWave32Sum(&b, b.loadVar(acc_v[rm], tf32));
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const slot = b.uadd(b.constU32(rm * 4), wave);
        const fb = b.umul(slot, b.constU32(5));
        const ib = b.umul(slot, b.constU32(3));

        var v0 = b.loadWorkgroup(sh_f, fb);
        var v1 = b.loadWorkgroup(sh_f, b.uadd(fb, b.constU32(1)));
        var v2 = b.loadWorkgroup(sh_f, b.uadd(fb, b.constU32(2)));
        const om = b.loadWorkgroup(sh_f, b.uadd(fb, b.constU32(3)));
        const ol = b.loadWorkgroup(sh_f, b.uadd(fb, b.constU32(4)));
        var id0 = b.loadWorkgroup(sh_i, ib);
        var id1 = b.loadWorkgroup(sh_i, b.uadd(ib, b.constU32(1)));
        var id2 = b.loadWorkgroup(sh_i, b.uadd(ib, b.constU32(2)));

        emitInsertTop3(&b, &v0, &id0, &v1, &id1, &v2, &id2, sum, r0);
        const nm = b.fMax(om, sum);
        const e_old = b.select(tf32, b.fEq(ol, b.constF32(0.0)), b.constF32(0.0), b.exp(b.fsub(om, nm)));
        const nl = b.fma(ol, e_old, b.exp(b.fsub(sum, nm)));

        b.storeWorkgroup(sh_f, fb, v0);
        b.storeWorkgroup(sh_f, b.uadd(fb, b.constU32(1)), v1);
        b.storeWorkgroup(sh_f, b.uadd(fb, b.constU32(2)), v2);
        b.storeWorkgroup(sh_f, b.uadd(fb, b.constU32(3)), nm);
        b.storeWorkgroup(sh_f, b.uadd(fb, b.constU32(4)), nl);
        b.storeWorkgroup(sh_i, ib, id0);
        b.storeWorkgroup(sh_i, b.uadd(ib, b.constU32(1)), id1);
        b.storeWorkgroup(sh_i, b.uadd(ib, b.constU32(2)), id2);
        b.ifEnd(if_l0);
    }

    b.loopContinue(lp_row);
    b.storeVar(r_v, b.uadd(r0, b.constU32(512)));
    b.loopEnd(lp_row);

    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.logicalAnd(b.iEqual(wave, b.constU32(0)), b.iEqual(lane, b.constU32(0))));
    inline for (0..M) |rm| {
        const fb0: u32 = (rm * 4) * 5;
        const ib0: u32 = (rm * 4) * 3;
        var v0 = b.loadWorkgroup(sh_f, b.constU32(fb0));
        var v1 = b.loadWorkgroup(sh_f, b.constU32(fb0 + 1));
        var v2 = b.loadWorkgroup(sh_f, b.constU32(fb0 + 2));
        var gm = b.loadWorkgroup(sh_f, b.constU32(fb0 + 3));
        var gl = b.loadWorkgroup(sh_f, b.constU32(fb0 + 4));
        var id0 = b.loadWorkgroup(sh_i, b.constU32(ib0));
        var id1 = b.loadWorkgroup(sh_i, b.constU32(ib0 + 1));
        var id2 = b.loadWorkgroup(sh_i, b.constU32(ib0 + 2));

        inline for (1..4) |wi| {
            const fw: u32 = (rm * 4 + wi) * 5;
            const iw: u32 = (rm * 4 + wi) * 3;
            inline for (0..3) |ci| {
                emitInsertTop3(&b, &v0, &id0, &v1, &id1, &v2, &id2, b.loadWorkgroup(sh_f, b.constU32(fw + ci)), b.loadWorkgroup(sh_i, b.constU32(iw + ci)));
            }
            const wm = b.loadWorkgroup(sh_f, b.constU32(fw + 3));
            const wl = b.loadWorkgroup(sh_f, b.constU32(fw + 4));
            const nm = b.fMax(gm, wm);
            const eg = b.select(tf32, b.fEq(gl, b.constF32(0.0)), b.constF32(0.0), b.exp(b.fsub(gm, nm)));
            const ew = b.select(tf32, b.fEq(wl, b.constF32(0.0)), b.constF32(0.0), b.exp(b.fsub(wm, nm)));
            gl = b.fma(gl, eg, b.fmul(wl, ew));
            gm = nm;
        }

        const dst = b.addrOff(part_base, b.mulU64(b.u32ToU64(b.uadd(b.constU32(rm * 128), wg)), b.constU64(32)));
        const p0 = b.compositeConstruct(b.typeV4U32(), &.{ b.bitcast(tu32, v0), id0, b.bitcast(tu32, v1), id1 });
        const p1 = b.compositeConstruct(b.typeV4U32(), &.{ b.bitcast(tu32, v2), id2, b.bitcast(tu32, gm), b.bitcast(tu32, gl) });
        b.storeV4U32(dst, p0);
        b.storeV4U32(b.addrOff(dst, b.constU64(16)), p1);
    }
    b.ifEnd(if_t0);
    return try b.finish();
}

/// GPU Top-3 Join + exact softmax probs + GPU `draft_to_vocab` remap!
pub fn buildTop3Join(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 128, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sh_p0 = b.declareWorkgroupArray(b.typeV4U32(), 128);
    const sh_p1 = b.declareWorkgroupArray(b.typeV4U32(), 128);

    const part_base = b.loadSlot(0);
    const map_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const n_rows = b.loadSlotU32Lo(3);
    const v_short = b.loadSlotU32Hi(3);

    const rm = b.workgroupIdX();
    const t = b.localIdX();
    const oob = b.ifBegin(b.uGe(rm, n_rows));
    b.ret();
    b.ifEnd(oob);

    const src = b.addrOff(part_base, b.mulU64(b.u32ToU64(b.uadd(b.shl32(rm, b.constU32(7)), t)), b.constU64(32)));
    b.storeWorkgroup(sh_p0, t, b.loadV4U32(src));
    b.storeWorkgroup(sh_p1, t, b.loadV4U32(b.addrOff(src, b.constU64(16))));
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(t, b.constU32(0)));
    const neg_big = b.constF32(-3.4028234e38);
    const inv_idx = b.constU32(0xFFFFFFFF);
    const v0_v = b.declVarInit(tf32, neg_big);
    const v1_v = b.declVarInit(tf32, neg_big);
    const v2_v = b.declVarInit(tf32, neg_big);
    const i0_v = b.declVarInit(tu32, inv_idx);
    const i1_v = b.declVarInit(tu32, inv_idx);
    const i2_v = b.declVarInit(tu32, inv_idx);
    const gm_v = b.declVarInit(tf32, neg_big);
    const gl_v = b.declVarInit(tf32, b.constF32(0.0));

    const w_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const w = b.loadVar(w_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(w, b.constU32(128)));

    const p0 = b.loadWorkgroup(sh_p0, w);
    const p1 = b.loadWorkgroup(sh_p1, w);
    var v0 = b.loadVar(v0_v, tf32);
    var v1 = b.loadVar(v1_v, tf32);
    var v2 = b.loadVar(v2_v, tf32);
    var id0 = b.loadVar(i0_v, tu32);
    var id1 = b.loadVar(i1_v, tu32);
    var id2 = b.loadVar(i2_v, tu32);

    emitInsertTop3(&b, &v0, &id0, &v1, &id1, &v2, &id2, b.bitcast(tf32, b.compositeExtract(tu32, p0, 0)), b.compositeExtract(tu32, p0, 1));
    emitInsertTop3(&b, &v0, &id0, &v1, &id1, &v2, &id2, b.bitcast(tf32, b.compositeExtract(tu32, p0, 2)), b.compositeExtract(tu32, p0, 3));
    emitInsertTop3(&b, &v0, &id0, &v1, &id1, &v2, &id2, b.bitcast(tf32, b.compositeExtract(tu32, p1, 0)), b.compositeExtract(tu32, p1, 1));

    b.storeVar(v0_v, v0);
    b.storeVar(v1_v, v1);
    b.storeVar(v2_v, v2);
    b.storeVar(i0_v, id0);
    b.storeVar(i1_v, id1);
    b.storeVar(i2_v, id2);

    const gm = b.loadVar(gm_v, tf32);
    const gl = b.loadVar(gl_v, tf32);
    const wm = b.bitcast(tf32, b.compositeExtract(tu32, p1, 2));
    const wl = b.bitcast(tf32, b.compositeExtract(tu32, p1, 3));
    const nm = b.fMax(gm, wm);
    const eg = b.select(tf32, b.fEq(gl, b.constF32(0.0)), b.constF32(0.0), b.exp(b.fsub(gm, nm)));
    const ew = b.select(tf32, b.fEq(wl, b.constF32(0.0)), b.constF32(0.0), b.exp(b.fsub(wm, nm)));
    b.storeVar(gl_v, b.fma(gl, eg, b.fmul(wl, ew)));
    b.storeVar(gm_v, nm);

    b.loopContinue(lp);
    b.storeVar(w_v, b.uadd(w, b.constU32(1)));
    b.loopEnd(lp);

    const gm_f = b.loadVar(gm_v, tf32);
    const inv_l = b.fdiv(b.constF32(1.0), b.fMax(b.loadVar(gl_v, tf32), b.constF32(1e-30)));
    const idxs = [3]u32{ b.loadVar(i0_v, tu32), b.loadVar(i1_v, tu32), b.loadVar(i2_v, tu32) };
    const vals = [3]u32{ b.loadVar(v0_v, tf32), b.loadVar(v1_v, tf32), b.loadVar(v2_v, tf32) };

    var mapped: [3]u32 = undefined;
    var probs: [3]u32 = undefined;
    inline for (0..3) |k| {
        const safe_i = b.select(tu32, b.uLt(idxs[k], v_short), idxs[k], b.constU32(0));
        mapped[k] = b.loadU32(b.addrU32(map_base, safe_i));
        probs[k] = b.bitcast(tu32, b.fmul(b.exp(b.fsub(vals[k], gm_f)), inv_l));
    }

    const dst = b.addrOff(out_base, b.mulU64(b.u32ToU64(rm), b.constU64(32)));
    b.storeV4U32(dst, b.compositeConstruct(b.typeV4U32(), &.{ mapped[0], mapped[1], mapped[2], b.constU32(0) }));
    b.storeV4U32(b.addrOff(dst, b.constU64(16)), b.compositeConstruct(b.typeV4U32(), &.{ probs[0], probs[1], probs[2], b.constU32(0) }));
    b.ifEnd(if_t0);
    return try b.finish();
}
