//! Pure-Zig SPIR-V 1.5 emitters for GatedDeltaNet linear-attention (conv1d+SiLU, recurrent step, norm+gate).
const std = @import("std");
const dsb = @import("day0_spv_builder.zig");
const Builder = dsb.Builder;
const FloatDType = dsb.FloatDType;
const Day0Genome = dsb.Day0Genome;

/// Emits GatedDeltaNet stage 1: causal depthwise conv1d + SiLU over `[m, conv_dim]`.
pub fn buildDeltaNetConvSilu(a: std.mem.Allocator, dtype: FloatDType) ![]u32 {
    var b = Builder.init(a, 128, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const qkv_in = b.loadSlot(0);
    const conv_w = b.loadSlot(1);
    const conv_b = b.loadSlot(2);
    const conv_state = b.loadSlot(3);
    const qkv_out = b.loadSlot(4);
    const m_rows = b.loadSlotU32Lo(5);
    const conv_dim = b.loadSlotU32Hi(5);
    const taps = b.uMin(tu32, b.loadSlotU32Lo(6), b.constU32(8));
    const has_bias = b.loadSlotU32Hi(6);

    const c = b.globalIdX();
    const oob = b.ifBegin(b.uGe(c, conv_dim));
    b.ret();
    b.ifEnd(oob);

    const keep = b.usub(taps, b.constU32(1));
    const w_row = b.addr2D(conv_w, c, taps, b.constU32(0), dtype.byteShift());
    const bias_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_b = b.ifBegin(b.iNotEqual(has_bias, b.constU32(0)));
    b.storeVar(bias_v, dsb.loadFloatElem(&b, dtype, conv_b, c));
    b.ifEnd(if_b);

    const rv = b.declVarInit(tu32, b.constU32(0));
    const lp_r = b.loopBegin();
    const r = b.loadVar(rv, tu32);
    b.loopCond(lp_r, b.uLt(r, m_rows));

    const in_ptr = b.addr2D(qkv_in, r, conv_dim, c, dtype.byteShift());
    const cur = dsb.loadFloatElem(&b, dtype, in_ptr, b.constU32(0));
    const acc_v = b.declVarInit(tf32, b.loadVar(bias_v, tf32));

    const tv = b.declVarInit(tu32, b.constU32(0));
    const lp_t = b.loopBegin();
    const ti = b.loadVar(tv, tu32);
    b.loopCond(lp_t, b.uLt(ti, keep));
    const h_ptr = b.addr2D(conv_state, ti, conv_dim, c, dtype.byteShift());
    const hv = dsb.loadFloatElem(&b, dtype, h_ptr, b.constU32(0));
    b.storeVar(acc_v, b.fma(dsb.loadFloatElem(&b, dtype, w_row, ti), hv, b.loadVar(acc_v, tf32)));
    b.loopContinue(lp_t);
    b.storeVar(tv, b.uadd(b.loadVar(tv, tu32), b.constU32(1)));
    b.loopEnd(lp_t);

    b.storeVar(acc_v, b.fma(dsb.loadFloatElem(&b, dtype, w_row, keep), cur, b.loadVar(acc_v, tf32)));

    const sv = b.declVarInit(tu32, b.constU32(0));
    const lp_s = b.loopBegin();
    const si = b.loadVar(sv, tu32);
    b.loopCond(lp_s, b.uLt(b.uadd(si, b.constU32(1)), keep));
    const dst_s = b.addr2D(conv_state, si, conv_dim, c, dtype.byteShift());
    const src_s = b.addr2D(conv_state, b.uadd(si, b.constU32(1)), conv_dim, c, dtype.byteShift());
    dsb.storeFloatElem(&b, dtype, dst_s, b.constU32(0), dsb.loadFloatElem(&b, dtype, src_s, b.constU32(0)));
    b.loopContinue(lp_s);
    b.storeVar(sv, b.uadd(b.loadVar(sv, tu32), b.constU32(1)));
    b.loopEnd(lp_s);

    const if_k = b.ifBegin(b.uGt(keep, b.constU32(0)));
    const last_s = b.addr2D(conv_state, b.usub(keep, b.constU32(1)), conv_dim, c, dtype.byteShift());
    dsb.storeFloatElem(&b, dtype, last_s, b.constU32(0), cur);
    b.ifEnd(if_k);

    const out_ptr = b.addr2D(qkv_out, r, conv_dim, c, dtype.byteShift());
    const acc_val = b.loadVar(acc_v, tf32);
    dsb.storeFloatElem(&b, dtype, out_ptr, b.constU32(0), b.fmul(acc_val, dsb.emitSigmoid(&b, acc_val)));

    b.loopContinue(lp_r);
    b.storeVar(rv, b.uadd(b.loadVar(rv, tu32), b.constU32(1)));
    b.loopEnd(lp_r);
    return try b.finish();
}

/// Emits GatedDeltaNet stage 2: FP32 recurrent state update with exact L2-normalized Q/K and forget gate.
pub fn buildDeltaNetStep(a: std.mem.Allocator, dtype: FloatDType, g: Day0Genome) ![]u32 {
    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    var b = Builder.init(a, sg_sz, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const qkv_act = b.loadSlot(0);
    const a_in = b.loadSlot(1);
    const b_in = b.loadSlot(2);
    const a_log_addr = b.loadSlot(3);
    const dt_bias_addr = b.loadSlot(4);
    const state_addr = b.loadSlot(5);
    const y_rec = b.loadSlot(6);
    const m_rows = b.loadSlotU32Lo(7);
    const nk = b.loadSlotU32Hi(7);
    const nv = b.loadSlotU32Lo(8);
    const dk = b.loadSlotU32Hi(8);
    const dv = b.loadSlotU32Lo(9);

    const vh = b.workgroupIdX();
    const vd = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(vh, nv), b.uGe(vd, dv)));
    b.ret();
    b.ifEnd(oob);

    const lane = b.localIdX();
    const kh = b.udiv32(vh, b.udiv32(nv, nk));
    const conv_dim = b.uadd(b.shl32(b.umul(nk, dk), b.constU32(1)), b.umul(nv, dv));
    const state_row = b.addr2D(state_addr, b.uadd(b.umul(vh, dv), vd), dk, b.constU32(0), 2);
    const a_log = b.loadF32(b.addrF32(a_log_addr, vh));
    const dt_b = b.loadF32(b.addrF32(dt_bias_addr, vh));
    const dk_f = b.uToF(tf32, dk);
    const q_sc = b.fdiv(b.constF32(1.0), dk_f);
    const k_sc = b.inverseSqrt(dk_f);

    const rv = b.declVarInit(tu32, b.constU32(0));
    const lp_r = b.loopBegin();
    const r = b.loadVar(rv, tu32);
    b.loopCond(lp_r, b.uLt(r, m_rows));

    const rbase = b.addr2D(qkv_act, r, conv_dim, b.constU32(0), dtype.byteShift());
    const q_off = b.umul(kh, dk);
    const k_off = b.umul(b.uadd(nk, kh), dk);
    const v_off = b.uadd(b.shl32(b.umul(nk, dk), b.constU32(1)), b.uadd(b.umul(vh, dv), vd));

    const qsq_v = b.declVarInit(tf32, b.constF32(0.0));
    const ksq_v = b.declVarInit(tf32, b.constF32(0.0));
    const pv = b.declVarInit(tu32, lane);
    const lp_n = b.loopBegin();
    const p1 = b.loadVar(pv, tu32);
    b.loopCond(lp_n, b.uLt(p1, dk));
    const qv1 = dsb.loadFloatElem(&b, dtype, rbase, b.uadd(q_off, p1));
    const kv1 = dsb.loadFloatElem(&b, dtype, rbase, b.uadd(k_off, p1));
    b.storeVar(qsq_v, b.fma(qv1, qv1, b.loadVar(qsq_v, tf32)));
    b.storeVar(ksq_v, b.fma(kv1, kv1, b.loadVar(ksq_v, tf32)));
    b.loopContinue(lp_n);
    b.storeVar(pv, b.uadd(b.loadVar(pv, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_n);

    const q_inv = b.inverseSqrt(b.fadd(b.fdiv(dsb.emitSubgroupSum(&b, b.loadVar(qsq_v, tf32), @intCast(sg_sz)), dk_f), b.constF32(1e-6)));
    const k_inv = b.inverseSqrt(b.fadd(b.fdiv(dsb.emitSubgroupSum(&b, b.loadVar(ksq_v, tf32), @intCast(sg_sz)), dk_f), b.constF32(1e-6)));

    const at_idx = b.uadd(b.umul(r, nv), vh);
    const shifted = b.fadd(dsb.loadFloatElem(&b, dtype, a_in, at_idx), dt_b);
    const sp = b.fadd(b.fMax(shifted, b.constF32(0.0)), b.log(b.fadd(b.constF32(1.0), b.exp(b.fneg(b.fAbs(shifted))))));
    const forget = b.exp(b.fneg(b.fmul(b.exp(a_log), sp)));
    const mix = dsb.emitSigmoid(&b, dsb.loadFloatElem(&b, dtype, b_in, at_idx));
    const val = dsb.loadFloatElem(&b, dtype, rbase, v_off);

    const rem_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(pv, lane);
    const lp_d = b.loopBegin();
    const p2 = b.loadVar(pv, tu32);
    b.loopCond(lp_d, b.uLt(p2, dk));
    const s_dec = b.fmul(b.loadF32(b.addrF32(state_row, p2)), forget);
    b.storeF32(b.addrF32(state_row, p2), s_dec);
    const kn = b.fmul(k_sc, b.fmul(dsb.loadFloatElem(&b, dtype, rbase, b.uadd(k_off, p2)), k_inv));
    b.storeVar(rem_v, b.fma(s_dec, kn, b.loadVar(rem_v, tf32)));
    b.loopContinue(lp_d);
    b.storeVar(pv, b.uadd(b.loadVar(pv, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_d);

    const remembered = dsb.emitSubgroupSum(&b, b.loadVar(rem_v, tf32), @intCast(sg_sz));
    const corr = b.fmul(b.fsub(val, remembered), mix);

    const out_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(pv, lane);
    const lp_u = b.loopBegin();
    const p3 = b.loadVar(pv, tu32);
    b.loopCond(lp_u, b.uLt(p3, dk));
    const kn3 = b.fmul(k_sc, b.fmul(dsb.loadFloatElem(&b, dtype, rbase, b.uadd(k_off, p3)), k_inv));
    const qn3 = b.fmul(q_sc, b.fmul(dsb.loadFloatElem(&b, dtype, rbase, b.uadd(q_off, p3)), q_inv));
    const s_new = b.fma(kn3, corr, b.loadF32(b.addrF32(state_row, p3)));
    b.storeF32(b.addrF32(state_row, p3), s_new);
    b.storeVar(out_v, b.fma(s_new, qn3, b.loadVar(out_v, tf32)));
    b.loopContinue(lp_u);
    b.storeVar(pv, b.uadd(b.loadVar(pv, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_u);

    const res = dsb.emitSubgroupSum(&b, b.loadVar(out_v, tf32), @intCast(sg_sz));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const y_ptr = b.addr2D(y_rec, at_idx, dv, vd, dtype.byteShift());
    dsb.storeFloatElem(&b, dtype, y_ptr, b.constU32(0), res);
    b.ifEnd(if_l0);

    b.loopContinue(lp_r);
    b.storeVar(rv, b.uadd(b.loadVar(rv, tu32), b.constU32(1)));
    b.loopEnd(lp_r);
    return try b.finish();
}

/// Emits GatedDeltaNet stage 3: per-head RMSNorm multiplied by SiLU(z).
pub fn buildDeltaNetNormGate(a: std.mem.Allocator, dtype: FloatDType, g: Day0Genome) ![]u32 {
    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    var b = Builder.init(a, sg_sz, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const y_rec = b.loadSlot(0);
    const z_in = b.loadSlot(1);
    const norm_w = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const m_rows = b.loadSlotU32Lo(4);
    const nv = b.loadSlotU32Hi(4);
    const dv = b.loadSlotU32Lo(5);
    const eps = b.loadSlotF32Lo(6);

    const vh = b.workgroupIdX();
    const r = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(vh, nv), b.uGe(r, m_rows)));
    b.ret();
    b.ifEnd(oob);

    const lane = b.localIdX();
    const row_idx = b.uadd(b.umul(r, nv), vh);
    const y_head = b.addr2D(y_rec, row_idx, dv, b.constU32(0), dtype.byteShift());
    const z_head = b.addr2D(z_in, row_idx, dv, b.constU32(0), dtype.byteShift());
    const o_head = b.addr2D(out_addr, row_idx, dv, b.constU32(0), dtype.byteShift());

    const ss_v = b.declVarInit(tf32, b.constF32(0.0));
    const dv_v = b.declVarInit(tu32, lane);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(dv_v, tu32);
    b.loopCond(lp1, b.uLt(d1, dv));
    const v1 = dsb.loadFloatElem(&b, dtype, y_head, d1);
    b.storeVar(ss_v, b.fma(v1, v1, b.loadVar(ss_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(dv_v, b.uadd(b.loadVar(dv_v, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp1);

    const inv = b.inverseSqrt(b.fadd(b.fdiv(dsb.emitSubgroupSum(&b, b.loadVar(ss_v, tf32), @intCast(sg_sz)), b.uToF(tf32, dv)), eps));

    b.storeVar(dv_v, lane);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(dv_v, tu32);
    b.loopCond(lp2, b.uLt(d2, dv));
    const v2 = dsb.loadFloatElem(&b, dtype, y_head, d2);
    const nw = dsb.loadFloatElem(&b, dtype, norm_w, d2);
    const normed = b.fmul(nw, b.fmul(v2, inv));
    const zv = dsb.loadFloatElem(&b, dtype, z_head, d2);
    const z_act = b.fmul(zv, dsb.emitSigmoid(&b, zv));
    dsb.storeFloatElem(&b, dtype, o_head, d2, b.fmul(z_act, normed));
    b.loopContinue(lp2);
    b.storeVar(dv_v, b.uadd(b.loadVar(dv_v, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp2);

    return try b.finish();
}
