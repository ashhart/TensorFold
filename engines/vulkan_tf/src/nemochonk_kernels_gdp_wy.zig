//! NemoChonk Chunkwise Parallel WY 3-Householder GDP Prefill Kernel 3B (WY block-inversion + U/W/KdT).
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const kdense = @import("nemochonk_kernels_dense.zig");
const kqkv = @import("nemochonk_kernels_gdp_qkv.zig");

const Builder = spv.Builder;
const bf16V4ToLdsV4 = kdense.bf16V4ToLdsV4;
const C_TOK = kqkv.C_TOK;
const C_STEP = kqkv.C_STEP;
const C_QT = kqkv.C_QT;
const H_NUM = kqkv.H_NUM;
const DK = kqkv.DK;
const DV = kqkv.DV;
const loadParamU64 = kqkv.loadParamU64;
const loadParamU32 = kqkv.loadParamU32;
pub const GdpWyParams = kqkv.GdpWyParams;

/// Kernel 3B: Chunkwise WY block-inversion & WMMA prep (KK/QK, FP32 block-16 T=(I+A)^-1, U, W, KdT, scaled Q).
/// Slots: 0=params(*const GdpWyParams).
/// Grid: (24, nc, 1), Local: (32, 4, 1) = 128 threads, 45.7 KiB LDS.
pub fn buildGdpChunkWy(a: std.mem.Allocator, comptime is_bf16: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const elem_ty = if (is_bf16) b.typeBf16() else b.typeF16();

    const s_v4: u32 = 9; // 8 v4u32 (64 elems) + 1 pad
    const tm_arr = b.declareWorkgroupArray(tf32, C_STEP * C_STEP); // 16 KiB
    const tmp_arr = b.declareWorkgroupArray(tf32, 32 * 32); // 4 KiB
    const sm_a = b.declareWorkgroupArray(tv4u32, 64 * s_v4); // 9.2 KiB
    const sm_b = b.declareWorkgroupArray(tv4u32, 64 * s_v4); // 9.2 KiB
    const sm_c = b.declareWorkgroupArray(tf32, 4 * 256); // 4 KiB
    const gp_arr = b.declareWorkgroupArray(tf32, C_STEP);
    const bt_arr = b.declareWorkgroupArray(tf32, C_STEP);
    const expg_arr = b.declareWorkgroupArray(tf32, C_STEP);

    const mat_a_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const params = b.loadSlot(0);
    const h = b.workgroupIdX();
    const ch = b.workgroupIdY();
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const nc_val = loadParamU32(&b, params, 17 * 8 + 4);
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(H_NUM)), b.uGe(ch, nc_val)));
    b.ret();
    b.ifEnd(oob);

    const q_off = b.uadd(b.umul(b.umul(h, nc_val), b.constU32(C_QT)), b.umul(ch, b.constU32(C_QT)));
    const k_off = b.uadd(b.umul(b.umul(h, nc_val), b.constU32(C_STEP)), b.umul(ch, b.constU32(C_STEP)));
    const hc = b.uadd(b.umul(h, nc_val), ch);
    const q_c = b.addrOff(loadParamU64(&b, params, 7), b.mulU64(b.u32ToU64(q_off), b.constU64(DK * 2)));
    const k_c = b.addrOff(loadParamU64(&b, params, 8), b.mulU64(b.u32ToU64(k_off), b.constU64(DK * 2)));
    const v_c = b.addrOff(loadParamU64(&b, params, 9), b.mulU64(b.u32ToU64(k_off), b.constU64(DV * 2)));
    const w_c = b.addrOff(loadParamU64(&b, params, 10), b.mulU64(b.u32ToU64(k_off), b.constU64(DK * 2)));
    const u_c = b.addrOff(loadParamU64(&b, params, 11), b.mulU64(b.u32ToU64(k_off), b.constU64(DV * 2)));
    const kdt_c = b.addrOff(loadParamU64(&b, params, 12), b.mulU64(b.u32ToU64(hc), b.constU64(DK * C_STEP * 2)));
    const m_c = b.addrOff(loadParamU64(&b, params, 13), b.mulU64(b.u32ToU64(hc), b.constU64(C_QT * C_STEP * 2)));
    const lg_c = b.addrOff(loadParamU64(&b, params, 14), b.shlU64(b.u32ToU64(k_off), 2));
    const bt_c = b.addrOff(loadParamU64(&b, params, 15), b.shlU64(b.u32ToU64(k_off), 2));
    const gend_buf = loadParamU64(&b, params, 16);

    // 0. Prefix sum Gp[0..63] + ExpG[0..63] + Gend[h, ch] = exp(Gp[63])
    const if_lt64 = b.ifBegin(b.uLt(tid, b.constU32(C_STEP)));
    b.storeWorkgroup(gp_arr, tid, b.loadF32(b.addrF32(lg_c, tid)));
    b.storeWorkgroup(bt_arr, tid, b.loadF32(b.addrF32(bt_c, tid)));
    b.ifEnd(if_lt64);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    const ps_v = b.declVarInit(tf32, b.constF32(0.0));
    const pi_v = b.declVarInit(tu32, b.constU32(0));
    const lp_ps = b.loopBegin();
    const pi = b.loadVar(pi_v, tu32);
    b.loopCond(lp_ps, b.uLt(pi, b.constU32(C_STEP)));
    const nv = b.fadd(b.loadVar(ps_v, tf32), b.loadWorkgroup(gp_arr, pi));
    b.storeVar(ps_v, nv);
    b.storeWorkgroup(gp_arr, pi, nv);
    b.loopContinue(lp_ps);
    b.storeVar(pi_v, b.uadd(pi, b.constU32(1)));
    b.loopEnd(lp_ps);
    b.storeF32(b.addrF32(gend_buf, hc), b.exp(b.loadVar(ps_v, tf32)));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const if_eg = b.ifBegin(b.uLt(tid, b.constU32(C_STEP)));
    b.storeWorkgroup(expg_arr, tid, b.exp(b.loadWorkgroup(gp_arr, tid)));
    b.ifEnd(if_eg);
    b.workgroupBarrier();

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(5)); // 0 or 32
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5)); // 0 or 32
    const row_l = b.shr32(tid, b.constU32(3)); // 0..15
    const col_v4 = b.and32(tid, b.constU32(7)); // 0..7
    const col_e = b.shl32(col_v4, b.constU32(3));
    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const c_lds_base = b.shl32(ly, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(sm_c, c_lds_base);
    const s_v = b.declVar(tu32);

    // 1A. KK = K_c @ K_c^T [64, 64] via 64x64 WMMA -> masked Tm[r, j]
    var acc_kk: [2][2]u32 = undefined;
    var acc_qk: [2]u32 = undefined;
    inline for (0..2) |mi| {
        acc_qk[mi] = b.declVarInit(mat_c_ty, zero_mat);
        inline for (0..2) |ni| acc_kk[mi][ni] = b.declVarInit(mat_c_ty, zero_mat);
    }

    const q_wm = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(4)); // 0 or 16
    inline for (0..2) |ks| {
        const k_base_e: u32 = ks * 64;
        inline for (0..4) |p| {
            const lr = b.uadd(row_l, b.constU32(p * 16));
            const kv4 = bf16V4ToLdsV4(&b, b.loadV4U32(b.addr2D(k_c, lr, b.constU32(DK), b.uadd(b.constU32(k_base_e), col_e), 1)), is_bf16, true);
            b.storeWorkgroup(sm_b, b.uadd(b.umul(lr, b.constU32(s_v4)), col_v4), kv4);
        }
        inline for (0..2) |p| {
            const lr = b.uadd(row_l, b.constU32(p * 16));
            const qv4 = bf16V4ToLdsV4(&b, b.loadV4U32(b.addr2D(q_c, lr, b.constU32(DK), b.uadd(b.constU32(k_base_e), col_e), 1)), is_bf16, true);
            b.storeWorkgroup(sm_a, b.uadd(b.umul(lr, b.constU32(s_v4)), col_v4), qv4);
        }
        b.workgroupBarrier();

        inline for (0..4) |kk| {
            const kv: u32 = kk * 2;
            const mk0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(sm_b, b.uadd(b.umul(wm_off, b.constU32(s_v4)), b.constU32(kv))), b.constU32(s_v4), spv.CoopMatLayout.row_major);
            const mk1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(sm_b, b.uadd(b.umul(b.uadd(wm_off, b.constU32(16)), b.constU32(s_v4)), b.constU32(kv))), b.constU32(s_v4), spv.CoopMatLayout.row_major);
            const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(sm_b, b.uadd(b.umul(wn_off, b.constU32(s_v4)), b.constU32(kv))), b.constU32(s_v4), spv.CoopMatLayout.col_major);
            const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(sm_b, b.uadd(b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(s_v4)), b.constU32(kv))), b.constU32(s_v4), spv.CoopMatLayout.col_major);
            b.storeVar(acc_kk[0][0], b.coopMatMulAdd(mat_c_ty, mk0, mb0, b.loadVar(acc_kk[0][0], mat_c_ty), spv.CoopMatOperands.none));
            b.storeVar(acc_kk[0][1], b.coopMatMulAdd(mat_c_ty, mk0, mb1, b.loadVar(acc_kk[0][1], mat_c_ty), spv.CoopMatOperands.none));
            b.storeVar(acc_kk[1][0], b.coopMatMulAdd(mat_c_ty, mk1, mb0, b.loadVar(acc_kk[1][0], mat_c_ty), spv.CoopMatOperands.none));
            b.storeVar(acc_kk[1][1], b.coopMatMulAdd(mat_c_ty, mk1, mb1, b.loadVar(acc_kk[1][1], mat_c_ty), spv.CoopMatOperands.none));

            const mq = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(sm_a, b.uadd(b.umul(q_wm, b.constU32(s_v4)), b.constU32(kv))), b.constU32(s_v4), spv.CoopMatLayout.row_major);
            b.storeVar(acc_qk[0], b.coopMatMulAdd(mat_c_ty, mq, mb0, b.loadVar(acc_qk[0], mat_c_ty), spv.CoopMatOperands.none));
            b.storeVar(acc_qk[1], b.coopMatMulAdd(mat_c_ty, mq, mb1, b.loadVar(acc_qk[1], mat_c_ty), spv.CoopMatOperands.none));
        }
        b.workgroupBarrier();
    }

    // Store masked Tm[64, 64] (strict lower * Bt[r] * exp(Gp[r]-Gp[j]) + diag 1.0)
    inline for (0..2) |mi| {
        inline for (0..2) |ni| {
            b.coopMatStore(c_lds_ptr, b.loadVar(acc_kk[mi][ni], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            const br = b.uadd(wm_off, b.constU32(mi * 16));
            const bc = b.uadd(wn_off, b.constU32(ni * 16));
            b.storeVar(s_v, b.constU32(0));
            const lp_m = b.loopBegin();
            const s = b.loadVar(s_v, tu32);
            b.loopCond(lp_m, b.uLt(s, b.constU32(8)));
            const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
            const rr = b.uadd(br, b.shr32(elem, b.constU32(4)));
            const cc = b.uadd(bc, b.and32(elem, b.constU32(15)));
            const raw = b.loadWorkgroup(sm_c, b.uadd(c_lds_base, elem));
            const lt = b.uLt(cc, rr);
            const eq = b.iEqual(cc, rr);
            const dval = b.select(tf32, eq, b.constF32(1.0), b.constF32(0.0));
            const v_out = b.declVarInit(tf32, dval);
            const if_lt = b.ifBegin(lt);
            const sc = b.fmul(b.loadWorkgroup(bt_arr, rr), b.exp(b.fsub(b.loadWorkgroup(gp_arr, rr), b.loadWorkgroup(gp_arr, cc))));
            b.storeVar(v_out, b.fmul(sc, raw));
            b.ifEnd(if_lt);
            b.storeWorkgroup(tm_arr, b.uadd(b.shl32(rr, b.constU32(6)), cc), b.loadVar(v_out, tf32));
            b.loopContinue(lp_m);
            b.storeVar(s_v, b.uadd(s, b.constU32(1)));
            b.loopEnd(lp_m);
            b.subgroupBarrier();
        }
    }

    // Store masked M_c[32, 64] (bf16)
    inline for (0..2) |ni| {
        b.coopMatStore(c_lds_ptr, b.loadVar(acc_qk[ni], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        const bc = b.uadd(wn_off, b.constU32(ni * 16));
        b.storeVar(s_v, b.constU32(0));
        const lp_q = b.loopBegin();
        const s = b.loadVar(s_v, tu32);
        b.loopCond(lp_q, b.uLt(s, b.constU32(8)));
        const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
        const rr = b.uadd(q_wm, b.shr32(elem, b.constU32(4)));
        const cc = b.uadd(bc, b.and32(elem, b.constU32(15)));
        const raw = b.loadWorkgroup(sm_c, b.uadd(c_lds_base, elem));
        const p_lim = b.uadd(b.umul(rr, b.constU32(3)), b.constU32(2));
        const ok = b.logicalAnd(b.uLt(rr, b.constU32(C_TOK)), b.uLe(cc, p_lim));
        const m_v = b.declVarInit(tf32, b.constF32(0.0));
        const if_ok = b.ifBegin(ok);
        b.storeVar(m_v, b.fmul(b.exp(b.fsub(b.loadWorkgroup(gp_arr, p_lim), b.loadWorkgroup(gp_arr, cc))), raw));
        b.ifEnd(if_ok);
        b.storeF32AsBf16(b.addr2D(m_c, rr, b.constU32(C_STEP), cc, 1), b.loadVar(m_v, tf32));
        b.loopContinue(lp_q);
        b.storeVar(s_v, b.uadd(s, b.constU32(1)));
        b.loopEnd(lp_q);
        if (ni == 0) b.subgroupBarrier();
    }
    b.workgroupBarrier();

    // 2. Exact FP32 block-16 lower-triangular inversion T = (I + A)^-1 in tm_arr[64, 64]
    // 2A. 4 diagonal 16x16 blocks in parallel (1 wave per block)
    const b0 = b.shl32(ly, b.constU32(4));
    const ii_v = b.declVarInit(tu32, b.constU32(1));
    const lp_d16 = b.loopBegin();
    const ii = b.loadVar(ii_v, tu32);
    nc.loopCondDontUnroll(&b, lp_d16, b.uLt(ii, b.constU32(16)));
    const val_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_li = b.ifBegin(b.uLt(lx, ii));
    const acc_d = b.declVarInit(tf32, b.constF32(0.0));
    const mm_v = b.declVarInit(tu32, lx);
    const lp_dm = b.loopBegin();
    const mm = b.loadVar(mm_v, tu32);
    b.loopCond(lp_dm, b.uLt(mm, ii));
    const a_im = b.loadWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(b0, ii), b.constU32(6)), b.uadd(b0, mm)));
    const t_ml = b.loadWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(b0, mm), b.constU32(6)), b.uadd(b0, lx)));
    b.storeVar(acc_d, b.fma(a_im, t_ml, b.loadVar(acc_d, tf32)));
    b.loopContinue(lp_dm);
    b.storeVar(mm_v, b.uadd(mm, b.constU32(1)));
    b.loopEnd(lp_dm);
    b.storeVar(val_v, b.fneg(b.loadVar(acc_d, tf32)));
    b.ifEnd(if_li);
    b.subgroupBarrier();
    const if_li2 = b.ifBegin(b.uLt(lx, ii));
    b.storeWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(b0, ii), b.constU32(6)), b.uadd(b0, lx)), b.loadVar(val_v, tf32));
    b.ifEnd(if_li2);
    b.subgroupBarrier();
    b.loopContinue(lp_d16);
    b.storeVar(ii_v, b.uadd(ii, b.constU32(1)));
    b.loopEnd(lp_d16);
    b.workgroupBarrier();

    // 2B. Off-diagonal 16x16 pairs: T10 = -T11@(A10@T00) and T32 = -T33@(A32@T22) (64 threads/pair!)
    const pair_id = b.shr32(tid, b.constU32(6)); // 0 or 1
    const ltid = b.and32(tid, b.constU32(63));
    const r_hi = b.shl32(b.uadd(b.shl32(pair_id, b.constU32(1)), b.constU32(1)), b.constU32(4));
    const c_lo = b.shl32(b.shl32(pair_id, b.constU32(1)), b.constU32(4));
    const tmp_off = b.shl32(pair_id, b.constU32(8));
    inline for (0..4) |k| {
        const idx = b.uadd(ltid, b.constU32(k * 64));
        const ri = b.shr32(idx, b.constU32(4));
        const ci = b.and32(idx, b.constU32(15));
        const acc_p = b.declVarInit(tf32, b.constF32(0.0));
        const m_v = b.declVarInit(tu32, ci);
        const lp_p = b.loopBegin();
        const m = b.loadVar(m_v, tu32);
        b.loopCond(lp_p, b.uLt(m, b.constU32(16)));
        const v1 = b.loadWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(r_hi, ri), b.constU32(6)), b.uadd(c_lo, m)));
        const v2 = b.loadWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(c_lo, m), b.constU32(6)), b.uadd(c_lo, ci)));
        b.storeVar(acc_p, b.fma(v1, v2, b.loadVar(acc_p, tf32)));
        b.loopContinue(lp_p);
        b.storeVar(m_v, b.uadd(m, b.constU32(1)));
        b.loopEnd(lp_p);
        b.storeWorkgroup(tmp_arr, b.uadd(tmp_off, idx), b.loadVar(acc_p, tf32));
    }
    b.workgroupBarrier();
    inline for (0..4) |k| {
        const idx = b.uadd(ltid, b.constU32(k * 64));
        const ri = b.shr32(idx, b.constU32(4));
        const ci = b.and32(idx, b.constU32(15));
        const acc_p = b.declVarInit(tf32, b.constF32(0.0));
        const m_v = b.declVarInit(tu32, b.constU32(0));
        const lp_p = b.loopBegin();
        const m = b.loadVar(m_v, tu32);
        b.loopCond(lp_p, b.uLe(m, ri));
        const v1 = b.loadWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(r_hi, ri), b.constU32(6)), b.uadd(r_hi, m)));
        const v2 = b.loadWorkgroup(tmp_arr, b.uadd(tmp_off, b.uadd(b.shl32(m, b.constU32(4)), ci)));
        b.storeVar(acc_p, b.fma(v1, v2, b.loadVar(acc_p, tf32)));
        b.loopContinue(lp_p);
        b.storeVar(m_v, b.uadd(m, b.constU32(1)));
        b.loopEnd(lp_p);
        b.storeWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(r_hi, ri), b.constU32(6)), b.uadd(c_lo, ci)), b.fneg(b.loadVar(acc_p, tf32)));
    }
    b.workgroupBarrier();

    // 2C. Off-diagonal 32x32 block: T21 = -T22 @ (A21 @ T11) (128 threads x 8 elems = 1024!)
    inline for (0..8) |k| {
        const idx = b.uadd(tid, b.constU32(k * 128));
        const ri = b.shr32(idx, b.constU32(5));
        const ci = b.and32(idx, b.constU32(31));
        const acc_p = b.declVarInit(tf32, b.constF32(0.0));
        const m_v = b.declVarInit(tu32, ci);
        const lp_p = b.loopBegin();
        const m = b.loadVar(m_v, tu32);
        b.loopCond(lp_p, b.uLt(m, b.constU32(32)));
        const v1 = b.loadWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(b.constU32(32), ri), b.constU32(6)), m));
        const v2 = b.loadWorkgroup(tm_arr, b.uadd(b.shl32(m, b.constU32(6)), ci));
        b.storeVar(acc_p, b.fma(v1, v2, b.loadVar(acc_p, tf32)));
        b.loopContinue(lp_p);
        b.storeVar(m_v, b.uadd(m, b.constU32(1)));
        b.loopEnd(lp_p);
        b.storeWorkgroup(tmp_arr, idx, b.loadVar(acc_p, tf32));
    }
    b.workgroupBarrier();
    inline for (0..8) |k| {
        const idx = b.uadd(tid, b.constU32(k * 128));
        const ri = b.shr32(idx, b.constU32(5));
        const ci = b.and32(idx, b.constU32(31));
        const acc_p = b.declVarInit(tf32, b.constF32(0.0));
        const m_v = b.declVarInit(tu32, b.constU32(0));
        const lp_p = b.loopBegin();
        const m = b.loadVar(m_v, tu32);
        b.loopCond(lp_p, b.uLe(m, ri));
        const v1 = b.loadWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(b.constU32(32), ri), b.constU32(6)), b.uadd(b.constU32(32), m)));
        const v2 = b.loadWorkgroup(tmp_arr, b.uadd(b.shl32(m, b.constU32(5)), ci));
        b.storeVar(acc_p, b.fma(v1, v2, b.loadVar(acc_p, tf32)));
        b.loopContinue(lp_p);
        b.storeVar(m_v, b.uadd(m, b.constU32(1)));
        b.loopEnd(lp_p);
        b.storeWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(b.constU32(32), ri), b.constU32(6)), ci), b.fneg(b.loadVar(acc_p, tf32)));
    }
    b.workgroupBarrier();

    // 3. Pack Tm[64, 64] -> sm_a[64, 9] v4u32 (F16/BF16), scale Q_c in-place, load beta*V_c -> sm_b[64, 9]!
    inline for (0..4) |p| {
        const lr = b.uadd(row_l, b.constU32(p * 16));
        const rbase = b.uadd(b.shl32(lr, b.constU32(6)), col_e);
        var tv4: [4]u32 = undefined;
        inline for (0..4) |wi| {
            const f0 = b.fClamp(b.loadWorkgroup(tm_arr, b.uadd(rbase, b.constU32(wi * 2))), b.constF32(-65504.0), b.constF32(65504.0));
            const f1 = b.fClamp(b.loadWorkgroup(tm_arr, b.uadd(rbase, b.constU32(wi * 2 + 1))), b.constF32(-65504.0), b.constF32(65504.0));
            tv4[wi] = if (is_bf16) nc.emitPackBf16x2(&b, f0, f1) else b.packF16Pair(b.compositeConstruct(tv2f32, &.{ f0, f1 }));
        }
        b.storeWorkgroup(sm_a, b.uadd(b.umul(lr, b.constU32(s_v4)), col_v4), b.compositeConstruct(tv4u32, &tv4));

        // Load beta * V_c -> sm_b
        const bv = b.loadWorkgroup(bt_arr, lr);
        const vv = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addr2D(v_c, lr, b.constU32(DV), col_e, 1)));
        var vpack: [4]u32 = undefined;
        inline for (0..4) |wi| {
            const f0 = b.fClamp(b.fmul(vv[wi * 2], bv), b.constF32(-65504.0), b.constF32(65504.0));
            const f1 = b.fClamp(b.fmul(vv[wi * 2 + 1], bv), b.constF32(-65504.0), b.constF32(65504.0));
            vpack[wi] = if (is_bf16) nc.emitPackBf16x2(&b, f0, f1) else b.packF16Pair(b.compositeConstruct(tv2f32, &.{ f0, f1 }));
        }
        b.storeWorkgroup(sm_b, b.uadd(b.umul(lr, b.constU32(s_v4)), col_v4), b.compositeConstruct(tv4u32, &vpack));
    }

    // Scale Q_c[0..20, 0..127] in-place by ExpG[3*tc+2] (128 threads: 16 cols/row * 8 v4u32 -> 4 rows/iter x 6 iters)
    const qr0 = b.shr32(tid, b.constU32(4)); // 0..7
    const qc_e = b.shl32(b.and32(tid, b.constU32(15)), b.constU32(3));
    inline for (0..3) |qi| {
        const tc = b.uadd(qr0, b.constU32(qi * 8));
        const if_q = b.ifBegin(b.uLt(tc, b.constU32(C_TOK)));
        const eq = b.loadWorkgroup(expg_arr, b.uadd(b.umul(tc, b.constU32(3)), b.constU32(2)));
        const qp = b.addr2D(q_c, tc, b.constU32(DK), qc_e, 1);
        const qv = nc.emitUnpackBf16x8(&b, b.loadV4U32(qp));
        var qo: [8]u32 = undefined;
        inline for (0..8) |j| qo[j] = b.fmul(qv[j], eq);
        b.storeV4U32(qp, nc.emitPackBf16x8(&b, qo));
        b.ifEnd(if_q);
    }
    b.workgroupBarrier();

    // Helper: U = sm_a @ sm_b [64, 64] (B is row-major!) -> write BF16 [64, dst_stride] at dst_col_off
    const runMatMul64 = struct {
        fn go(
            bb: *Builder,
            ma_t: u32,
            mb_t: u32,
            mc_t: u32,
            zmat: u32,
            sa: u32,
            sb: u32,
            sc_arr: u32,
            c_base: u32,
            c_ptr: u32,
            wm: u32,
            wn: u32,
            lxx: u32,
            sv: u32,
            dst_base: u32,
            dst_stride: u32,
            dst_c0: u32,
        ) void {
            var ac: [2][2]u32 = undefined;
            inline for (0..2) |mi| {
                inline for (0..2) |ni| ac[mi][ni] = bb.declVarInit(mc_t, zmat);
            }
            inline for (0..4) |kk| {
                const kv: u32 = kk * 2;
                const a0 = bb.coopMatLoad(ma_t, bb.workgroupElemPtr(sa, bb.uadd(bb.umul(wm, bb.constU32(s_v4)), bb.constU32(kv))), bb.constU32(s_v4), spv.CoopMatLayout.row_major);
                const a1 = bb.coopMatLoad(ma_t, bb.workgroupElemPtr(sa, bb.uadd(bb.umul(bb.uadd(wm, bb.constU32(16)), bb.constU32(s_v4)), bb.constU32(kv))), bb.constU32(s_v4), spv.CoopMatLayout.row_major);
                const b_k_row = bb.constU32(kk * 16 * s_v4);
                const b0_o = bb.uadd(b_k_row, bb.shr32(wn, bb.constU32(3)));
                const b1_o = bb.uadd(b0_o, bb.constU32(2));
                const mb0 = bb.coopMatLoad(mb_t, bb.workgroupElemPtr(sb, b0_o), bb.constU32(s_v4), spv.CoopMatLayout.row_major);
                const mb1 = bb.coopMatLoad(mb_t, bb.workgroupElemPtr(sb, b1_o), bb.constU32(s_v4), spv.CoopMatLayout.row_major);
                bb.storeVar(ac[0][0], bb.coopMatMulAdd(mc_t, a0, mb0, bb.loadVar(ac[0][0], mc_t), spv.CoopMatOperands.none));
                bb.storeVar(ac[0][1], bb.coopMatMulAdd(mc_t, a0, mb1, bb.loadVar(ac[0][1], mc_t), spv.CoopMatOperands.none));
                bb.storeVar(ac[1][0], bb.coopMatMulAdd(mc_t, a1, mb0, bb.loadVar(ac[1][0], mc_t), spv.CoopMatOperands.none));
                bb.storeVar(ac[1][1], bb.coopMatMulAdd(mc_t, a1, mb1, bb.loadVar(ac[1][1], mc_t), spv.CoopMatOperands.none));
            }
            inline for (0..2) |mi| {
                inline for (0..2) |ni| {
                    bb.coopMatStore(c_ptr, bb.loadVar(ac[mi][ni], mc_t), bb.constU32(16), spv.CoopMatLayout.row_major);
                    bb.subgroupBarrier();
                    const br = bb.uadd(wm, bb.constU32(mi * 16));
                    const bc = bb.uadd(wn, bb.constU32(ni * 16));
                    bb.storeVar(sv, bb.constU32(0));
                    const lp_e = bb.loopBegin();
                    const s = bb.loadVar(sv, bb.typeU32());
                    bb.loopCond(lp_e, bb.uLt(s, bb.constU32(8)));
                    const elem = bb.uadd(bb.shl32(s, bb.constU32(5)), lxx);
                    const rr = bb.uadd(br, bb.shr32(elem, bb.constU32(4)));
                    const cc = bb.uadd(bc, bb.and32(elem, bb.constU32(15)));
                    bb.storeF32AsBf16(bb.addr2D(dst_base, rr, bb.constU32(dst_stride), bb.uadd(bb.constU32(dst_c0), cc), 1), bb.loadWorkgroup(sc_arr, bb.uadd(c_base, elem)));
                    bb.loopContinue(lp_e);
                    bb.storeVar(sv, bb.uadd(s, bb.constU32(1)));
                    bb.loopEnd(lp_e);
                    if (mi * 2 + ni < 3) bb.subgroupBarrier();
                }
            }
        }
    }.go;

    // 3B. U_c = T @ (beta * V_c)
    runMatMul64(&b, mat_a_ty, mat_b_ty, mat_c_ty, zero_mat, sm_a, sm_b, sm_c, c_lds_base, c_lds_ptr, wm_off, wn_off, lx, s_v, u_c, DV, 0);
    b.workgroupBarrier();

    // 4. Two 64-col halves of K_c: transpose KdT_c (via tm_arr) + load beta*exp(G)*K -> sm_b -> W_c = T @ K_scaled!
    const g_end = b.loadWorkgroup(gp_arr, b.constU32(C_STEP - 1));
    inline for (0..2) |half_d| {
        const d0: u32 = half_d * 64;
        inline for (0..4) |p| {
            const lr = b.uadd(row_l, b.constU32(p * 16));
            const ek = b.exp(b.fsub(g_end, b.loadWorkgroup(gp_arr, lr)));
            const bw = b.fmul(b.loadWorkgroup(bt_arr, lr), b.loadWorkgroup(expg_arr, lr));
            const kv = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addr2D(k_c, lr, b.constU32(DK), b.uadd(b.constU32(d0), col_e), 1)));
            var ks_pack: [4]u32 = undefined;
            inline for (0..8) |j| {
                b.storeWorkgroup(tm_arr, b.uadd(b.shl32(lr, b.constU32(6)), b.uadd(col_e, b.constU32(j))), b.fmul(kv[j], ek));
            }
            inline for (0..4) |wi| {
                const f0 = b.fClamp(b.fmul(kv[wi * 2], bw), b.constF32(-65504.0), b.constF32(65504.0));
                const f1 = b.fClamp(b.fmul(kv[wi * 2 + 1], bw), b.constF32(-65504.0), b.constF32(65504.0));
                ks_pack[wi] = if (is_bf16) nc.emitPackBf16x2(&b, f0, f1) else b.packF16Pair(b.compositeConstruct(tv2f32, &.{ f0, f1 }));
            }
            b.storeWorkgroup(sm_b, b.uadd(b.umul(lr, b.constU32(s_v4)), col_v4), b.compositeConstruct(tv4u32, &ks_pack));
        }
        b.workgroupBarrier();

        // Store transposed KdT_c[d0..d0+64, 0..64] from tm_arr
        inline for (0..4) |p| {
            const ld = b.uadd(row_l, b.constU32(p * 16));
            var kt_out: [8]u32 = undefined;
            inline for (0..8) |j| {
                kt_out[j] = b.loadWorkgroup(tm_arr, b.uadd(b.shl32(b.uadd(col_e, b.constU32(j)), b.constU32(6)), ld));
            }
            b.storeV4U32(b.addr2D(kdt_c, b.uadd(b.constU32(d0), ld), b.constU32(C_STEP), col_e, 1), nc.emitPackBf16x8(&b, kt_out));
        }
        runMatMul64(&b, mat_a_ty, mat_b_ty, mat_c_ty, zero_mat, sm_a, sm_b, sm_c, c_lds_base, c_lds_ptr, wm_off, wn_off, lx, s_v, w_c, DK, d0);
        if (half_d == 0) b.workgroupBarrier();
    }
    return try b.finish();
}
