//! NemoChonk software-pipelined indirect RDNA 3.5 exact BF16 WMMA prefill kernels
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const kmxfp4 = @import("nemochonk_kernels_mxfp4.zig");

const Builder = spv.Builder;
const XP_TM = kmxfp4.XP_TM;
const NOWHERE = kmxfp4.NOWHERE;

fn fp4WordToBf16V4(b: *Builder, word_u32: u32, sc: u32) u32 {
    const tv4u32 = b.typeV4U32();
    const fv = nc.emitFp4Decode8(b, word_u32);
    var out: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const p0 = b.fmul(fv[pi * 2], sc);
        const p1 = b.fmul(fv[pi * 2 + 1], sc);
        out[pi] = nc.emitPackBf16x2(b, p0, p1);
    }
    return b.compositeConstruct(tv4u32, &out);
}

fn emitPrefetch(
    b: *Builder,
    g_val: u32,
    a_live: u32,
    a_ptr0: u32,
    b_live: u32,
    b_g: u32,
    b_ws_row: u32,
    b_wp_row: u32,
    reg_a0: u32,
    reg_a1: u32,
    reg_sc: u32,
    reg_wv: u32,
) void {
    const tv4u32 = b.typeV4U32();
    const zero_v4 = b.constNull(tv4u32);
    const kb = b.shlU64(b.u32ToU64(g_val), 6);
    const a_cur = b.addrOff(a_ptr0, kb);
    var if_a = b.ifBegin(a_live);
    b.storeVar(reg_a0, b.loadV4U32(a_cur));
    b.storeVar(reg_a1, b.loadV4U32(b.addrOff(a_cur, b.constU64(16))));
    b.elseBegin(&if_a);
    b.storeVar(reg_a0, zero_v4);
    b.storeVar(reg_a1, zero_v4);
    b.ifEnd(if_a);

    const gg = b.uadd(g_val, b_g);
    var if_b = b.ifBegin(b_live);
    b.storeVar(reg_sc, nc.emitE8m0Fp4(b, b.uConvert(b.typeU32(), b.loadU8(b.addrU8(b_ws_row, gg)))));
    b.storeVar(reg_wv, b.loadV4U32(b.addrOff(b_wp_row, b.shlU64(b.u32ToU64(gg), 4))));
    b.elseBegin(&if_b);
    b.storeVar(reg_sc, b.constF32(0.0));
    b.storeVar(reg_wv, zero_v4);
    b.ifEnd(if_b);
}

fn emitCommitLds(
    b: *Builder,
    shared_a: u32,
    shared_b: u32,
    a_lds_v4: u32,
    b_lds_v4: u32,
    b_live: u32,
    reg_a0: u32,
    reg_a1: u32,
    reg_sc: u32,
    reg_wv: u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();
    b.storeWorkgroup(shared_a, a_lds_v4, b.loadVar(reg_a0, tv4u32));
    b.storeWorkgroup(shared_a, b.uadd(a_lds_v4, b.constU32(1)), b.loadVar(reg_a1, tv4u32));

    var if_b = b.ifBegin(b_live);
    const sc = b.loadVar(reg_sc, tf32);
    const w_v4 = b.loadVar(reg_wv, tv4u32);
    inline for (0..4) |wi| {
        const dst = if (wi == 0) b_lds_v4 else b.uadd(b_lds_v4, b.constU32(wi));
        b.storeWorkgroup(shared_b, dst, fp4WordToBf16V4(b, b.compositeExtract(tu32, w_v4, wi), sc));
    }
    b.elseBegin(&if_b);
    inline for (0..4) |wi| {
        const dst = if (wi == 0) b_lds_v4 else b.uadd(b_lds_v4, b.constU32(wi));
        b.storeWorkgroup(shared_b, dst, b.constNull(tv4u32));
    }
    b.ifEnd(if_b);
}

/// Software-pipelined indirect RDNA 3.5 exact BF16 WMMA routed expert kernel (TM=32, TN=64, K_STEP=64).
pub fn buildXpWmma(a: std.mem.Allocator, comptime is_w1: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tbf16 = b.typeBf16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_v4: u32 = 9;
    const sb_v4: u32 = 9;
    const shared_a = b.declareWorkgroupArray(tv4u32, 32 * sa_v4);
    const shared_b = b.declareWorkgroupArray(tv4u32, 64 * sb_v4);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tbf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tbf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const x_base = b.loadSlot(0);
    const wp_base = b.loadSlot(1);
    const ws_base = b.loadSlot(2);
    const tiles_ptr = b.loadSlot(3);
    const pairs_ptr = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const n_dim = b.loadSlotU32Hi(6);
    const clamp_scale = b.loadSlotF32Lo(7);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const ti_id = b.workgroupIdY();

    const tile = b.loadV4U32(b.addrV4(tiles_ptr, ti_id));
    const expert = b.compositeExtract(tu32, tile, 0);
    const first = b.compositeExtract(tu32, tile, 1);
    const rn = b.compositeExtract(tu32, tile, 2);

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc0_v = b.declVarInit(mat_c_ty, zero_mat);
    const acc1_v = b.declVarInit(mat_c_ty, zero_mat);

    const rowb = b.shr32(k_dim, b.constU32(1));
    const groups = b.shr32(k_dim, b.constU32(5));

    const a_row = b.shr32(tid, b.constU32(2));
    const a_q = b.and32(tid, b.constU32(3));
    const a_col0 = b.shl32(a_q, b.constU32(4));
    const a_live = b.uLt(a_row, rn);
    const a_pair = b.uadd(first, b.select(tu32, a_live, a_row, b.constU32(0)));
    const a_row_idx = if (is_w1) b.loadU32(b.addrU32(pairs_ptr, a_pair)) else a_pair;
    const a_lds_v4 = b.uadd(b.umul(a_row, b.constU32(sa_v4)), b.shl32(a_q, b.constU32(1)));
    const a_ptr0 = b.addr2D(x_base, a_row_idx, k_dim, a_col0, 1);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_g = b.and32(tid, b.constU32(1));
    const b_gn = b.uadd(n0, b_ln);
    const b_live = b.uLt(b_gn, n_dim);
    const b_gn_safe = b.select(tu32, b_live, b_gn, b.constU32(0));
    const b_exp_row = b.uadd(b.umul(expert, n_dim), b_gn_safe);
    const b_wp_row = b.addrOff(wp_base, b.mulU64(b.u32ToU64(b_exp_row), b.u32ToU64(rowb)));
    const b_ws_row = b.addrOff(ws_base, b.mulU64(b.u32ToU64(b_exp_row), b.u32ToU64(groups)));
    const b_lds_v4 = b.uadd(b.umul(b_ln, b.constU32(sb_v4)), b.shl32(b_g, b.constU32(2)));

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(4));
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5));
    const a_row_lds = b.umul(wm_off, b.constU32(sa_v4));
    const b0_row_lds = b.umul(wn_off, b.constU32(sb_v4));
    const b1_row_lds = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_v4));

    const reg_a0 = b.declVar(tv4u32);
    const reg_a1 = b.declVar(tv4u32);
    const reg_sc = b.declVar(tf32);
    const reg_wv = b.declVar(tv4u32);

    // Prologue: prefetch g=0 into LDS
    emitPrefetch(&b, b.constU32(0), a_live, a_ptr0, b_live, b_g, b_ws_row, b_wp_row, reg_a0, reg_a1, reg_sc, reg_wv);
    emitCommitLds(&b, shared_a, shared_b, a_lds_v4, b_lds_v4, b_live, reg_a0, reg_a1, reg_sc, reg_wv);
    b.workgroupBarrier();

    const g_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const g = b.loadVar(g_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(g, groups));

    const g_next = b.uadd(g, b.constU32(2));
    const has_next = b.uLt(g_next, groups);
    const if_pf = b.ifBegin(has_next);
    emitPrefetch(&b, g_next, a_live, a_ptr0, b_live, b_g, b_ws_row, b_wp_row, reg_a0, reg_a1, reg_sc, reg_wv);
    b.ifEnd(if_pf);

    inline for (0..4) |ks| {
        const kv: u32 = ks * 2;
        const a_idx = if (kv == 0) a_row_lds else b.uadd(a_row_lds, b.constU32(kv));
        const b0_idx = if (kv == 0) b0_row_lds else b.uadd(b0_row_lds, b.constU32(kv));
        const b1_idx = if (kv == 0) b1_row_lds else b.uadd(b1_row_lds, b.constU32(kv));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, a_idx), b.constU32(sa_v4), spv.CoopMatLayout.row_major);
        const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b0_idx), b.constU32(sb_v4), spv.CoopMatLayout.col_major);
        b.storeVar(acc0_v, b.coopMatMulAdd(mat_c_ty, ma, mb0, b.loadVar(acc0_v, mat_c_ty), spv.CoopMatOperands.none));
        const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b1_idx), b.constU32(sb_v4), spv.CoopMatLayout.col_major);
        b.storeVar(acc1_v, b.coopMatMulAdd(mat_c_ty, ma, mb1, b.loadVar(acc1_v, mat_c_ty), spv.CoopMatOperands.none));
    }

    const if_st = b.ifBegin(has_next);
    b.workgroupBarrier();
    emitCommitLds(&b, shared_a, shared_b, a_lds_v4, b_lds_v4, b_live, reg_a0, reg_a1, reg_sc, reg_wv);
    b.workgroupBarrier();
    b.ifEnd(if_st);

    b.loopContinue(lp);
    b.storeVar(g_v, g_next);
    b.loopEnd(lp);

    const c_lds_base = b.shl32(ly, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
    const tile_accs = [2]u32{ acc0_v, acc1_v };
    const s_v = b.declVar(tu32);

    inline for (0..2) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(tile_accs[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        const base_n = b.uadd(b.uadd(n0, wn_off), b.constU32(ti * 16));
        b.storeVar(s_v, b.constU32(0));
        const lp_ep = b.loopBegin();
        const s = b.loadVar(s_v, tu32);
        b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
        const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
        const lr = b.uadd(wm_off, b.shr32(elem, b.constU32(4)));
        const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
        const in_c = b.ifBegin(b.logicalAnd(b.uLt(lr, rn), b.uLt(gn, n_dim)));
        const cv = b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem));
        const ov = if (is_w1) nc.emitClampedRelu2(&b, cv, clamp_scale) else cv;
        b.storeF32AsBf16(b.addr2D(out_base, b.uadd(first, lr), n_dim, gn, 1), ov);
        b.ifEnd(in_c);
        b.loopContinue(lp_ep);
        b.storeVar(s_v, b.uadd(s, b.constU32(1)));
        b.loopEnd(lp_ep);
        if (ti == 0) b.subgroupBarrier();
    }

    _ = XP_TM;
    return try b.finish();
}

/// Multi-row weighted gather-combine + BF16 round + RMSNorm (L=768, eps=1e-5).
pub fn buildXpCombineNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const part = b.declareWorkgroupArray(tf32, 8);
    const pos_sh = b.declareWorkgroupArray(tu32, 16);
    const w_sh = b.declareWorkgroupArray(tf32, 16);

    const xout = b.loadSlot(0);
    const where_ptr = b.loadSlot(1);
    const tw_ptr = b.loadSlot(2);
    const nw = b.loadSlot(3);
    const ynorm = b.loadSlot(4);
    const n_dim = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);
    const rows = b.loadSlotU32Lo(6);
    const eps = b.loadSlotF32Hi(6);

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const if_k = b.ifBegin(b.uLt(t, topk));
    b.storeWorkgroup(pos_sh, t, b.loadU32(b.addr2D(where_ptr, r, topk, t, 2)));
    b.storeWorkgroup(w_sh, t, b.loadF32(b.addr2D(tw_ptr, r, topk, t, 2)));
    b.ifEnd(if_k);
    b.workgroupBarrier();

    var vals: [16]u32 = undefined;
    inline for (0..16) |c| vals[c] = b.declVarInit(tf32, b.constF32(0.0));
    const ss_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVar(tu32);

    inline for (0..16) |c| {
        const d = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d, n_dim));
        const s_v = b.declVarInit(tf32, b.constF32(0.0));
        b.storeVar(k_v, b.constU32(0));
        const lp_k = b.loopBegin();
        const k = b.loadVar(k_v, tu32);
        b.loopCond(lp_k, b.uLt(k, topk));
        const pk = b.loadWorkgroup(pos_sh, k);
        const if_p = b.ifBegin(b.iNotEqual(pk, b.constU32(NOWHERE)));
        const xv = b.loadBf16AsF32(b.addr2D(xout, pk, n_dim, d, 1));
        b.storeVar(s_v, b.fma(b.loadWorkgroup(w_sh, k), xv, b.loadVar(s_v, tf32)));
        b.ifEnd(if_p);
        b.loopContinue(lp_k);
        b.storeVar(k_v, b.uadd(k, b.constU32(1)));
        b.loopEnd(lp_k);
        const vr = nc.emitRoundBf16(&b, b.loadVar(s_v, tf32));
        b.storeVar(vals[c], vr);
        b.storeVar(ss_v, b.fma(vr, vr, b.loadVar(ss_v, tf32)));
        b.ifEnd(if_in);
    }

    const ws = nc.reduceWave32Sum(&b, b.loadVar(ss_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, ws);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var tot = b.loadWorkgroup(part, b.constU32(0));
    inline for (1..8) |i| tot = b.fadd(tot, b.loadWorkgroup(part, b.constU32(i)));
    const rstd = b.inverseSqrt(b.fadd(b.fdiv(tot, b.uToF(tf32, n_dim)), eps));

    inline for (0..16) |c| {
        const d = b.uadd(t, b.constU32(c * 256));
        const if_in = b.ifBegin(b.uLt(d, n_dim));
        const wv = b.loadBf16AsF32(b.addrU16(nw, d));
        b.storeF32AsBf16(b.addr2D(ynorm, r, n_dim, d, 1), b.fmul(b.fmul(b.loadVar(vals[c], tf32), rstd), wv));
        b.ifEnd(if_in);
    }
    return try b.finish();
}
