//! NemoChonk indirect batched MXFP4 expert kernels (rows=2..16, 2 rows/sub-wave, cnt==1 fast path).
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const km = @import("nemochonk_kernels_mxfp4.zig");

const Builder = spv.Builder;
const emitMxfp4Block32Dot2 = km.emitMxfp4Block32Dot2;

/// Indirect Batched MXFP4 w1 (rows = 2..16): 2 rows/sub-wave = 32 rows/WG!
pub fn buildXpW1Batched(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 128, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w1p_base = b.loadSlot(1);
    const w1s_base = b.loadSlot(2);
    const slots_ptr = b.loadSlot(3);
    const pairs_ptr = b.loadSlot(4);
    const act_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const n_dim = b.loadSlotU32Hi(6);
    const clamp_scale = b.loadSlotF32Lo(7);

    const sidx = b.workgroupIdY();
    const tid = b.localIdX();
    const sg = b.shr32(tid, b.constU32(5));
    const lane = b.and32(tid, b.constU32(31));

    const sub_id = b.uadd(b.shl32(b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), sg), b.constU32(2)), b.shr32(lane, b.constU32(3)));
    const n0 = b.shl32(sub_id, b.constU32(1));
    const n1 = b.uadd(n0, b.constU32(1));
    const c = b.and32(lane, b.constU32(7));
    const live0 = b.uLt(n0, n_dim);
    const live1 = b.uLt(n1, n_dim);
    const n0_safe = b.select(tu32, live0, n0, b.constU32(0));
    const n1_safe = b.select(tu32, live1, n1, n0_safe);

    const s3 = b.umul(sidx, b.constU32(3));
    const expert = b.loadU32(b.addrU32(slots_ptr, s3));
    const first = b.loadU32(b.addrU32(slots_ptr, b.uadd(s3, b.constU32(1))));
    const cnt = b.loadU32(b.addrU32(slots_ptr, b.uadd(s3, b.constU32(2))));

    const rowb = b.shr32(k_dim, b.constU32(1));
    const groups = b.shr32(k_dim, b.constU32(5));
    const exp_base = b.umul(expert, n_dim);
    const wp0_row = b.addrOff(w1p_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n0_safe)), b.u32ToU64(rowb)));
    const ws0_row = b.addrOff(w1s_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n0_safe)), b.u32ToU64(groups)));
    const wp1_row = b.addrOff(w1p_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n1_safe)), b.u32ToU64(rowb)));
    const ws1_row = b.addrOff(w1s_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n1_safe)), b.u32ToU64(groups)));

    const is_c0 = b.iEqual(c, b.constU32(0));

    var if_one = b.ifBegin(b.iEqual(cnt, b.constU32(1)));
    {
        const row_id = b.loadU32(b.addrU32(pairs_ptr, first));
        const x_row = b.addr2D(x_base, row_id, k_dim, b.constU32(0), 1);
        const acc0_v = b.declVarInit(tf32, b.constF32(0.0));
        const acc1_v = b.declVarInit(tf32, b.constF32(0.0));
        const g_v = b.declVarInit(tu32, c);
        const lp = b.loopBegin();
        const g = b.loadVar(g_v, tu32);
        nc.loopCondDontUnroll(&b, lp, b.uLt(g, groups));
        const g16 = b.shlU64(b.u32ToU64(g), 4);
        const res = emitMxfp4Block32Dot2(
            &b,
            b.addrOff(wp0_row, g16),
            b.addrU8(ws0_row, g),
            b.addrOff(wp1_row, g16),
            b.addrU8(ws1_row, g),
            b.addrU16(x_row, b.shl32(g, b.constU32(5))),
            b.loadVar(acc0_v, tf32),
            b.loadVar(acc1_v, tf32),
        );
        b.storeVar(acc0_v, res[0]);
        b.storeVar(acc1_v, res[1]);
        b.loopContinue(lp);
        b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(8)));
        b.loopEnd(lp);

        const v0 = nc.reduceTree8Sum(&b, b.loadVar(acc0_v, tf32));
        const v1 = nc.reduceTree8Sum(&b, b.loadVar(acc1_v, tf32));
        const if_o0 = b.ifBegin(b.logicalAnd(is_c0, live0));
        b.storeF32AsBf16(b.addr2D(act_base, first, n_dim, n0, 1), nc.emitClampedRelu2(&b, v0, clamp_scale));
        b.ifEnd(if_o0);
        const if_o1 = b.ifBegin(b.logicalAnd(is_c0, live1));
        b.storeF32AsBf16(b.addr2D(act_base, first, n_dim, n1, 1), nc.emitClampedRelu2(&b, v1, clamp_scale));
        b.ifEnd(if_o1);
    }
    b.elseBegin(&if_one);
    {
        var acc0: [4]u32 = undefined;
        var acc1: [4]u32 = undefined;
        inline for (0..4) |ri| {
            acc0[ri] = b.declVar(tf32);
            acc1[ri] = b.declVar(tf32);
        }
        const r0_v = b.declVarInit(tu32, b.constU32(0));
        const lp_chunk = b.loopBegin();
        const r0 = b.loadVar(r0_v, tu32);
        nc.loopCondDontUnroll(&b, lp_chunk, b.uLt(r0, cnt));

        const rem = b.uMin(tu32, b.constU32(4), b.usub(cnt, r0));
        var xp: [4]u32 = undefined;
        inline for (0..4) |ri| {
            const idx_c = b.uadd(first, b.uadd(r0, b.uMin(tu32, b.constU32(ri), b.usub(rem, b.constU32(1)))));
            const row_id = b.loadU32(b.addrU32(pairs_ptr, idx_c));
            xp[ri] = b.addr2D(x_base, row_id, k_dim, b.constU32(0), 1);
            b.storeVar(acc0[ri], b.constF32(0.0));
            b.storeVar(acc1[ri], b.constF32(0.0));
        }

        const g_v = b.declVarInit(tu32, c);
        const lp_g = b.loopBegin();
        const g = b.loadVar(g_v, tu32);
        nc.loopCondDontUnroll(&b, lp_g, b.uLt(g, groups));

        const g16 = b.shlU64(b.u32ToU64(g), 4);
        const q0_v4 = b.loadV4U32Nt(b.addrOff(wp0_row, g16));
        const sc0 = nc.emitE8m0Fp4(&b, b.uConvert(tu32, b.loadU8(b.addrU8(ws0_row, g))));
        const q1_v4 = b.loadV4U32Nt(b.addrOff(wp1_row, g16));
        const sc1 = nc.emitE8m0Fp4(&b, b.uConvert(tu32, b.loadU8(b.addrU8(ws1_row, g))));
        const x_off = b.shlU64(b.u32ToU64(g), 6);

        inline for (0..4) |ri| {
            if (ri == 0) {
                const xa = b.addrOff(xp[0], x_off);
                var g0 = b.constF32(0.0);
                var g1 = b.constF32(0.0);
                inline for (0..4) |j| {
                    const xv = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(xa, b.constU64(j * 16))));
                    g0 = nc.emitFp4Dot8(&b, b.compositeExtract(tu32, q0_v4, j), xv, g0);
                    g1 = nc.emitFp4Dot8(&b, b.compositeExtract(tu32, q1_v4, j), xv, g1);
                }
                b.storeVar(acc0[0], b.fma(g0, sc0, b.loadVar(acc0[0], tf32)));
                b.storeVar(acc1[0], b.fma(g1, sc1, b.loadVar(acc1[0], tf32)));
            } else {
                const if_r = b.ifBegin(b.uLt(b.constU32(ri), rem));
                const xa = b.addrOff(xp[ri], x_off);
                var g0 = b.constF32(0.0);
                var g1 = b.constF32(0.0);
                inline for (0..4) |j| {
                    const xv = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(xa, b.constU64(j * 16))));
                    g0 = nc.emitFp4Dot8(&b, b.compositeExtract(tu32, q0_v4, j), xv, g0);
                    g1 = nc.emitFp4Dot8(&b, b.compositeExtract(tu32, q1_v4, j), xv, g1);
                }
                b.storeVar(acc0[ri], b.fma(g0, sc0, b.loadVar(acc0[ri], tf32)));
                b.storeVar(acc1[ri], b.fma(g1, sc1, b.loadVar(acc1[ri], tf32)));
                b.ifEnd(if_r);
            }
        }

        b.loopContinue(lp_g);
        b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(8)));
        b.loopEnd(lp_g);

        inline for (0..4) |ri| {
            const if_r = b.ifBegin(b.uLt(b.constU32(ri), rem));
            const v0 = nc.reduceTree8Sum(&b, b.loadVar(acc0[ri], tf32));
            const v1 = nc.reduceTree8Sum(&b, b.loadVar(acc1[ri], tf32));
            const pos = b.uadd(first, b.uadd(r0, b.constU32(ri)));
            const if_o0 = b.ifBegin(b.logicalAnd(is_c0, live0));
            b.storeF32AsBf16(b.addr2D(act_base, pos, n_dim, n0, 1), nc.emitClampedRelu2(&b, v0, clamp_scale));
            b.ifEnd(if_o0);
            const if_o1 = b.ifBegin(b.logicalAnd(is_c0, live1));
            b.storeF32AsBf16(b.addr2D(act_base, pos, n_dim, n1, 1), nc.emitClampedRelu2(&b, v1, clamp_scale));
            b.ifEnd(if_o1);
            b.ifEnd(if_r);
        }

        b.loopContinue(lp_chunk);
        b.storeVar(r0_v, b.uadd(b.loadVar(r0_v, tu32), b.constU32(4)));
        b.loopEnd(lp_chunk);
    }
    b.ifEnd(if_one);

    return try b.finish();
}

/// Indirect Batched MXFP4 w2 (rows = 2..16): 2 rows/wave = 8 rows/WG!
pub fn buildXpW2Batched(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 128, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const act_base = b.loadSlot(0);
    const w2p_base = b.loadSlot(1);
    const w2s_base = b.loadSlot(2);
    const slots_ptr = b.loadSlot(3);
    const xout_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);

    const sidx = b.workgroupIdY();
    const tid = b.localIdX();
    const sg = b.shr32(tid, b.constU32(5));
    const lane = b.and32(tid, b.constU32(31));

    const n0 = b.shl32(b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), sg), b.constU32(1));
    const n1 = b.uadd(n0, b.constU32(1));
    const oob = b.ifBegin(b.uGe(n0, n_dim));
    b.ret();
    b.ifEnd(oob);
    const live1 = b.uLt(n1, n_dim);
    const n1_safe = b.select(tu32, live1, n1, n0);

    const s3 = b.umul(sidx, b.constU32(3));
    const expert = b.loadU32(b.addrU32(slots_ptr, s3));
    const first = b.loadU32(b.addrU32(slots_ptr, b.uadd(s3, b.constU32(1))));
    const cnt = b.loadU32(b.addrU32(slots_ptr, b.uadd(s3, b.constU32(2))));

    const rowb = b.shr32(k_dim, b.constU32(1));
    const groups = b.shr32(k_dim, b.constU32(5));
    const exp_base = b.umul(expert, n_dim);
    const wp0_row = b.addrOff(w2p_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n0)), b.u32ToU64(rowb)));
    const ws0_row = b.addrOff(w2s_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n0)), b.u32ToU64(groups)));
    const wp1_row = b.addrOff(w2p_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n1_safe)), b.u32ToU64(rowb)));
    const ws1_row = b.addrOff(w2s_base, b.mulU64(b.u32ToU64(b.uadd(exp_base, n1_safe)), b.u32ToU64(groups)));

    var if_one = b.ifBegin(b.iEqual(cnt, b.constU32(1)));
    {
        const x_row = b.addr2D(act_base, first, k_dim, b.constU32(0), 1);
        const acc0_v = b.declVarInit(tf32, b.constF32(0.0));
        const acc1_v = b.declVarInit(tf32, b.constF32(0.0));
        const g_v = b.declVarInit(tu32, lane);
        const lp = b.loopBegin();
        const g = b.loadVar(g_v, tu32);
        nc.loopCondDontUnroll(&b, lp, b.uLt(g, groups));
        const g16 = b.shlU64(b.u32ToU64(g), 4);
        const res = emitMxfp4Block32Dot2(
            &b,
            b.addrOff(wp0_row, g16),
            b.addrU8(ws0_row, g),
            b.addrOff(wp1_row, g16),
            b.addrU8(ws1_row, g),
            b.addrU16(x_row, b.shl32(g, b.constU32(5))),
            b.loadVar(acc0_v, tf32),
            b.loadVar(acc1_v, tf32),
        );
        b.storeVar(acc0_v, res[0]);
        b.storeVar(acc1_v, res[1]);
        b.loopContinue(lp);
        b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(32)));
        b.loopEnd(lp);

        const v0 = nc.reduceWave32Sum(&b, b.loadVar(acc0_v, tf32));
        const v1 = nc.reduceWave32Sum(&b, b.loadVar(acc1_v, tf32));
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        b.storeF32AsBf16(b.addr2D(xout_base, first, n_dim, n0, 1), v0);
        const if_o1 = b.ifBegin(live1);
        b.storeF32AsBf16(b.addr2D(xout_base, first, n_dim, n1, 1), v1);
        b.ifEnd(if_o1);
        b.ifEnd(if_l0);
    }
    b.elseBegin(&if_one);
    {
        var acc0: [4]u32 = undefined;
        var acc1: [4]u32 = undefined;
        inline for (0..4) |ri| {
            acc0[ri] = b.declVar(tf32);
            acc1[ri] = b.declVar(tf32);
        }
        const r0_v = b.declVarInit(tu32, b.constU32(0));
        const lp_chunk = b.loopBegin();
        const r0 = b.loadVar(r0_v, tu32);
        nc.loopCondDontUnroll(&b, lp_chunk, b.uLt(r0, cnt));

        const rem = b.uMin(tu32, b.constU32(4), b.usub(cnt, r0));
        var xp: [4]u32 = undefined;
        inline for (0..4) |ri| {
            const pos_c = b.uadd(first, b.uadd(r0, b.uMin(tu32, b.constU32(ri), b.usub(rem, b.constU32(1)))));
            xp[ri] = b.addr2D(act_base, pos_c, k_dim, b.constU32(0), 1);
            b.storeVar(acc0[ri], b.constF32(0.0));
            b.storeVar(acc1[ri], b.constF32(0.0));
        }

        const g_v = b.declVarInit(tu32, lane);
        const lp_g = b.loopBegin();
        const g = b.loadVar(g_v, tu32);
        nc.loopCondDontUnroll(&b, lp_g, b.uLt(g, groups));

        const g16 = b.shlU64(b.u32ToU64(g), 4);
        const q0_v4 = b.loadV4U32Nt(b.addrOff(wp0_row, g16));
        const sc0 = nc.emitE8m0Fp4(&b, b.uConvert(tu32, b.loadU8(b.addrU8(ws0_row, g))));
        const q1_v4 = b.loadV4U32Nt(b.addrOff(wp1_row, g16));
        const sc1 = nc.emitE8m0Fp4(&b, b.uConvert(tu32, b.loadU8(b.addrU8(ws1_row, g))));
        const x_off = b.shlU64(b.u32ToU64(g), 6);

        inline for (0..4) |ri| {
            if (ri == 0) {
                const xa = b.addrOff(xp[0], x_off);
                var g0 = b.constF32(0.0);
                var g1 = b.constF32(0.0);
                inline for (0..4) |j| {
                    const xv = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(xa, b.constU64(j * 16))));
                    g0 = nc.emitFp4Dot8(&b, b.compositeExtract(tu32, q0_v4, j), xv, g0);
                    g1 = nc.emitFp4Dot8(&b, b.compositeExtract(tu32, q1_v4, j), xv, g1);
                }
                b.storeVar(acc0[0], b.fma(g0, sc0, b.loadVar(acc0[0], tf32)));
                b.storeVar(acc1[0], b.fma(g1, sc1, b.loadVar(acc1[0], tf32)));
            } else {
                const if_r = b.ifBegin(b.uLt(b.constU32(ri), rem));
                const xa = b.addrOff(xp[ri], x_off);
                var g0 = b.constF32(0.0);
                var g1 = b.constF32(0.0);
                inline for (0..4) |j| {
                    const xv = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrOff(xa, b.constU64(j * 16))));
                    g0 = nc.emitFp4Dot8(&b, b.compositeExtract(tu32, q0_v4, j), xv, g0);
                    g1 = nc.emitFp4Dot8(&b, b.compositeExtract(tu32, q1_v4, j), xv, g1);
                }
                b.storeVar(acc0[ri], b.fma(g0, sc0, b.loadVar(acc0[ri], tf32)));
                b.storeVar(acc1[ri], b.fma(g1, sc1, b.loadVar(acc1[ri], tf32)));
                b.ifEnd(if_r);
            }
        }

        b.loopContinue(lp_g);
        b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(32)));
        b.loopEnd(lp_g);

        inline for (0..4) |ri| {
            const if_r = b.ifBegin(b.uLt(b.constU32(ri), rem));
            const v0 = nc.reduceWave32Sum(&b, b.loadVar(acc0[ri], tf32));
            const v1 = nc.reduceWave32Sum(&b, b.loadVar(acc1[ri], tf32));
            const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
            const pos = b.uadd(first, b.uadd(r0, b.constU32(ri)));
            b.storeF32AsBf16(b.addr2D(xout_base, pos, n_dim, n0, 1), v0);
            const if_o1 = b.ifBegin(live1);
            b.storeF32AsBf16(b.addr2D(xout_base, pos, n_dim, n1, 1), v1);
            b.ifEnd(if_o1);
            b.ifEnd(if_l0);
            b.ifEnd(if_r);
        }

        b.loopContinue(lp_chunk);
        b.storeVar(r0_v, b.uadd(b.loadVar(r0_v, tu32), b.constU32(4)));
        b.loopEnd(lp_chunk);
    }
    b.ifEnd(if_one);

    return try b.finish();
}
