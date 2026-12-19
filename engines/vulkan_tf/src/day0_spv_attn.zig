//! Pure-Zig SPIR-V 1.5 emitters for Day-0 RoPE+KV, GQA Decode/Prefill Attention, and GatedDeltaNet.
const std = @import("std");
const dsb = @import("day0_spv_builder.zig");
const Builder = dsb.Builder;
const FloatDType = dsb.FloatDType;
const Day0Genome = dsb.Day0Genome;

/// Emits table-driven RoPE + exact BF16/FP16 KV write (supports optional weightless QK-norm + qk_scale).
pub fn buildRopeKvWrite(a: std.mem.Allocator, dtype: FloatDType, weightless_qk_norm: bool) ![]u32 {
    if (weightless_qk_norm) return buildWeightlessQkNormRopeKv(a, dtype);
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const q_addr = b.loadSlot(0);
    const k_addr = b.loadSlot(1);
    const v_addr = b.loadSlot(2);
    const kc_addr = b.loadSlot(3);
    const vc_addr = b.loadSlot(4);
    const inv_freq_addr = b.loadSlot(5);
    const heads = b.loadSlotU32Lo(6);
    const kv_heads = b.loadSlotU32Hi(6);
    const head_dim = b.loadSlotU32Lo(7);
    const rot_dim = b.loadSlotU32Hi(7);
    const pos = b.loadSlotU32Lo(8);
    const max_seq = b.loadSlotU32Hi(8);
    const mscale = b.loadSlotF32Lo(9);
    const no_rope = b.loadSlotU32Hi(9);

    const d = b.globalIdX();
    const h = b.workgroupIdY();
    const half_d = b.shr32(head_dim, b.constU32(1));
    const half_rot = b.shr32(rot_dim, b.constU32(1));
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, half_d), b.uGe(h, b.uadd(heads, kv_heads))));
    b.ret();
    b.ifEnd(oob);

    const in_rot = b.uLt(d, half_rot);
    const do_rot = b.logicalAnd(b.iEqual(no_rope, b.constU32(0)), in_rot);
    const idx0 = b.select(tu32, in_rot, d, b.uadd(rot_dim, b.shl32(b.usub(d, half_rot), b.constU32(1))));
    const idx1 = b.select(tu32, in_rot, b.uadd(d, half_rot), b.uadd(idx0, b.constU32(1)));

    const cos_v = b.declVarInit(tf32, b.constF32(1.0));
    const sin_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_rot = b.ifBegin(do_rot);
    const freq = b.loadF32(b.addrF32(inv_freq_addr, d));
    const angle = b.fmul(b.uToF(tf32, pos), freq);
    b.storeVar(cos_v, b.fmul(b.cos(angle), mscale));
    b.storeVar(sin_v, b.fmul(b.sin(angle), mscale));
    b.ifEnd(if_rot);
    const c_val = b.loadVar(cos_v, tf32);
    const s_val = b.loadVar(sin_v, tf32);

    var if_q = b.ifBegin(b.uLt(h, heads));
    {
        const if_qr = b.ifBegin(do_rot);
        const q_head = b.addr2D(q_addr, h, head_dim, b.constU32(0), dtype.byteShift());
        const q0 = dsb.loadFloatElem(&b, dtype, q_head, idx0);
        const q1 = dsb.loadFloatElem(&b, dtype, q_head, idx1);
        dsb.storeFloatElem(&b, dtype, q_head, idx0, b.fsub(b.fmul(q0, c_val), b.fmul(q1, s_val)));
        dsb.storeFloatElem(&b, dtype, q_head, idx1, b.fadd(b.fmul(q1, c_val), b.fmul(q0, s_val)));
        b.ifEnd(if_qr);
    }
    b.elseBegin(&if_q);
    {
        const kh = b.usub(h, heads);
        const k_head = b.addr2D(k_addr, kh, head_dim, b.constU32(0), dtype.byteShift());
        const v_head = b.addr2D(v_addr, kh, head_dim, b.constU32(0), dtype.byteShift());
        const kv_row = b.uadd(b.umul(kh, max_seq), pos);
        const kc_dst = b.addr2D(kc_addr, kv_row, head_dim, b.constU32(0), dtype.byteShift());
        const vc_dst = b.addr2D(vc_addr, kv_row, head_dim, b.constU32(0), dtype.byteShift());
        const k0 = dsb.loadFloatElem(&b, dtype, k_head, idx0);
        const k1 = dsb.loadFloatElem(&b, dtype, k_head, idx1);
        var if_kr = b.ifBegin(do_rot);
        dsb.storeFloatElem(&b, dtype, kc_dst, idx0, b.fsub(b.fmul(k0, c_val), b.fmul(k1, s_val)));
        dsb.storeFloatElem(&b, dtype, kc_dst, idx1, b.fadd(b.fmul(k1, c_val), b.fmul(k0, s_val)));
        b.elseBegin(&if_kr);
        dsb.storeFloatElem(&b, dtype, kc_dst, idx0, k0);
        dsb.storeFloatElem(&b, dtype, kc_dst, idx1, k1);
        b.ifEnd(if_kr);
        dsb.storeFloatElem(&b, dtype, vc_dst, idx0, dsb.loadFloatElem(&b, dtype, v_head, idx0));
        dsb.storeFloatElem(&b, dtype, vc_dst, idx1, dsb.loadFloatElem(&b, dtype, v_head, idx1));
    }
    b.ifEnd(if_q);

    return try b.finish();
}

fn buildWeightlessQkNormRopeKv(a: std.mem.Allocator, dtype: FloatDType) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const q_addr = b.loadSlot(0);
    const k_addr = b.loadSlot(1);
    const v_addr = b.loadSlot(2);
    const kc_addr = b.loadSlot(3);
    const vc_addr = b.loadSlot(4);
    const inv_freq_addr = b.loadSlot(5);
    const heads = b.loadSlotU32Lo(6);
    const kv_heads = b.loadSlotU32Hi(6);
    const head_dim = b.loadSlotU32Lo(7);
    const rot_dim = b.loadSlotU32Hi(7);
    const pos = b.loadSlotU32Lo(8);
    const max_seq = b.loadSlotU32Hi(8);
    const mscale = b.loadSlotF32Lo(9);
    const no_rope = b.loadSlotU32Hi(9);
    const eps = b.loadSlotF32Lo(10);
    const qk_scale = b.loadSlotF32Hi(10);

    const h = b.workgroupIdY();
    const oob_h = b.ifBegin(b.uGe(h, b.uadd(heads, kv_heads)));
    b.ret();
    b.ifEnd(oob_h);

    const lid = b.localIdX();
    const half_d = b.shr32(head_dim, b.constU32(1));
    const half_rot = b.shr32(rot_dim, b.constU32(1));
    const is_q = b.uLt(h, heads);
    const red_lds = b.declareWorkgroupArray(tf32, 32);

    const src_v = b.declVar(tu64);
    var if_src = b.ifBegin(is_q);
    b.storeVar(src_v, b.addr2D(q_addr, h, head_dim, b.constU32(0), dtype.byteShift()));
    b.elseBegin(&if_src);
    b.storeVar(src_v, b.addr2D(k_addr, b.usub(h, heads), head_dim, b.constU32(0), dtype.byteShift()));
    b.ifEnd(if_src);
    const src_head = b.loadVar(src_v, tu64);

    const ss_v = b.declVarInit(tf32, b.constF32(0.0));
    const dv = b.declVarInit(tu32, lid);
    const lp_ss = b.loopBegin();
    const ds = b.loadVar(dv, tu32);
    b.loopCond(lp_ss, b.uLt(ds, half_d));
    const x0 = dsb.loadFloatElem(&b, dtype, src_head, ds);
    const x1 = dsb.loadFloatElem(&b, dtype, src_head, b.uadd(ds, half_d));
    b.storeVar(ss_v, b.fma(x1, x1, b.fma(x0, x0, b.loadVar(ss_v, tf32))));
    b.loopContinue(lp_ss);
    b.storeVar(dv, b.uadd(b.loadVar(dv, tu32), b.constU32(64)));
    b.loopEnd(lp_ss);

    const tot = dsb.emitWorkgroupSum(&b, b.loadVar(ss_v, tf32), 64, lid, red_lds);
    const rstd = b.inverseSqrt(b.fadd(b.fdiv(tot, b.uToF(tf32, head_dim)), eps));
    const norm_scale = b.select(tf32, is_q, b.fmul(rstd, qk_scale), rstd);

    b.storeVar(dv, lid);
    const lp_wr = b.loopBegin();
    const d = b.loadVar(dv, tu32);
    b.loopCond(lp_wr, b.uLt(d, half_d));
    const in_rot = b.uLt(d, half_rot);
    const do_rot = b.logicalAnd(b.iEqual(no_rope, b.constU32(0)), in_rot);
    const idx0 = b.select(tu32, in_rot, d, b.uadd(rot_dim, b.shl32(b.usub(d, half_rot), b.constU32(1))));
    const idx1 = b.select(tu32, in_rot, b.uadd(d, half_rot), b.uadd(idx0, b.constU32(1)));

    const r0 = dsb.roundFloatElem(&b, dtype, b.fmul(dsb.loadFloatElem(&b, dtype, src_head, idx0), norm_scale));
    const r1 = dsb.roundFloatElem(&b, dtype, b.fmul(dsb.loadFloatElem(&b, dtype, src_head, idx1), norm_scale));
    const y0_v = b.declVarInit(tf32, r0);
    const y1_v = b.declVarInit(tf32, r1);
    const if_rot = b.ifBegin(do_rot);
    const freq = b.loadF32(b.addrF32(inv_freq_addr, d));
    const angle = b.fmul(b.uToF(tf32, pos), freq);
    const c_val = b.fmul(b.cos(angle), mscale);
    const s_val = b.fmul(b.sin(angle), mscale);
    b.storeVar(y0_v, b.fsub(b.fmul(r0, c_val), b.fmul(r1, s_val)));
    b.storeVar(y1_v, b.fadd(b.fmul(r1, c_val), b.fmul(r0, s_val)));
    b.ifEnd(if_rot);

    var if_st = b.ifBegin(is_q);
    dsb.storeFloatElem(&b, dtype, src_head, idx0, b.loadVar(y0_v, tf32));
    dsb.storeFloatElem(&b, dtype, src_head, idx1, b.loadVar(y1_v, tf32));
    b.elseBegin(&if_st);
    const kh = b.usub(h, heads);
    const v_head = b.addr2D(v_addr, kh, head_dim, b.constU32(0), dtype.byteShift());
    const kv_row = b.uadd(b.umul(kh, max_seq), pos);
    const kc_dst = b.addr2D(kc_addr, kv_row, head_dim, b.constU32(0), dtype.byteShift());
    const vc_dst = b.addr2D(vc_addr, kv_row, head_dim, b.constU32(0), dtype.byteShift());
    dsb.storeFloatElem(&b, dtype, kc_dst, idx0, b.loadVar(y0_v, tf32));
    dsb.storeFloatElem(&b, dtype, kc_dst, idx1, b.loadVar(y1_v, tf32));
    dsb.storeFloatElem(&b, dtype, vc_dst, idx0, dsb.loadFloatElem(&b, dtype, v_head, idx0));
    dsb.storeFloatElem(&b, dtype, vc_dst, idx1, dsb.loadFloatElem(&b, dtype, v_head, idx1));
    b.ifEnd(if_st);

    b.loopContinue(lp_wr);
    b.storeVar(dv, b.uadd(b.loadVar(dv, tu32), b.constU32(64)));
    b.loopEnd(lp_wr);

    return try b.finish();
}

/// Emits online-softmax GQA decode attention over BF16/FP16 KV (sliding window, softcap, output gate).
pub fn buildAttnDecode(a: std.mem.Allocator, dtype: FloatDType, g: Day0Genome) ![]u32 {
    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    const wg_x: u32 = @max(sg_sz, @min(@as(u32, 256), g.local_size_x));
    const nsg: u32 = @max(@as(u32, 1), @min(@as(u32, 8), wg_x / sg_sz));

    var b = Builder.init(a, wg_x, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const q_addr = b.loadSlot(0);
    const kc_addr = b.loadSlot(1);
    const vc_addr = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const gate_addr = b.loadSlot(4);
    const heads = b.loadSlotU32Lo(5);
    const kv_heads = b.loadSlotU32Hi(5);
    const head_dim = b.loadSlotU32Lo(6);
    const seq_len = b.loadSlotU32Hi(6);
    const max_seq = b.loadSlotU32Lo(7);
    const window = b.loadSlotU32Hi(7);
    const scale = b.loadSlotF32Lo(8);
    const softcap = b.loadSlotF32Hi(8);
    const gate_mode = b.loadSlotU32Lo(9);

    const qh = b.workgroupIdX();
    const oob = b.ifBegin(b.uGe(qh, heads));
    b.ret();
    b.ifEnd(oob);

    const lid = b.localIdX();
    const sg_id = b.udiv32(lid, b.constU32(sg_sz));
    const lane = b.umod32(lid, b.constU32(sg_sz));
    const kh = b.udiv32(qh, b.udiv32(heads, kv_heads));
    const has_win = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(seq_len, window));
    const t_start = b.select(tu32, has_win, b.usub(seq_len, window), b.constU32(0));

    const q_sh = b.declareWorkgroupArray(tf32, 256);
    const sg_out = b.declareWorkgroupArray(tf32, nsg * 256);
    const sg_m = b.declareWorkgroupArray(tf32, 8);
    const sg_l = b.declareWorkgroupArray(tf32, 8);

    const q_head = b.addr2D(q_addr, qh, head_dim, b.constU32(0), dtype.byteShift());
    const dv = b.declVarInit(tu32, lid);
    const lp_q = b.loopBegin();
    const dq = b.loadVar(dv, tu32);
    b.loopCond(lp_q, b.uLt(dq, head_dim));
    b.storeWorkgroup(q_sh, dq, dsb.loadFloatElem(&b, dtype, q_head, dq));
    b.loopContinue(lp_q);
    b.storeVar(dv, b.uadd(b.loadVar(dv, tu32), b.constU32(wg_x)));
    b.loopEnd(lp_q);

    const dvz = b.declVarInit(tu32, lane);
    const lp_z = b.loopBegin();
    const dz = b.loadVar(dvz, tu32);
    b.loopCond(lp_z, b.uLt(dz, head_dim));
    b.storeWorkgroup(sg_out, b.uadd(b.umul(sg_id, b.constU32(256)), dz), b.constF32(0.0));
    b.loopContinue(lp_z);
    b.storeVar(dvz, b.uadd(b.loadVar(dvz, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_z);
    b.workgroupBarrier();

    const neg_inf = b.constF32(-std.math.inf(f32));
    const m_v = b.declVarInit(tf32, neg_inf);
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const kh_base = b.umul(kh, max_seq);

    const tv = b.declVarInit(tu32, b.uadd(t_start, sg_id));
    const lp_t = b.loopBegin();
    const t_cur = b.loadVar(tv, tu32);
    b.loopCond(lp_t, b.uLt(t_cur, seq_len));

    const kv_row = b.uadd(kh_base, t_cur);
    const kt_ptr = b.addr2D(kc_addr, kv_row, head_dim, b.constU32(0), dtype.byteShift());
    const vt_ptr = b.addr2D(vc_addr, kv_row, head_dim, b.constU32(0), dtype.byteShift());

    const dot_v = b.declVarInit(tf32, b.constF32(0.0));
    const dk_v = b.declVarInit(tu32, lane);
    const lp_k = b.loopBegin();
    const dk = b.loadVar(dk_v, tu32);
    b.loopCond(lp_k, b.uLt(dk, head_dim));
    const kv = dsb.loadFloatElem(&b, dtype, kt_ptr, dk);
    b.storeVar(dot_v, b.fma(b.loadWorkgroup(q_sh, dk), kv, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_k);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_k);

    const raw_score = b.fmul(dsb.emitSubgroupSum(&b, b.loadVar(dot_v, tf32), @intCast(sg_sz)), scale);
    const score = dsb.emitSoftcap(&b, raw_score, softcap);
    const m_old = b.loadVar(m_v, tf32);
    const m_new = b.fMax(m_old, score);
    const alpha = b.select(tf32, b.fGt(m_old, neg_inf), b.exp(b.fsub(m_old, m_new)), b.constF32(0.0));
    const p = b.exp(b.fsub(score, m_new));
    b.storeVar(l_v, b.fma(b.loadVar(l_v, tf32), alpha, p));
    b.storeVar(m_v, m_new);

    const dv_v = b.declVarInit(tu32, lane);
    const lp_v = b.loopBegin();
    const dvi = b.loadVar(dv_v, tu32);
    b.loopCond(lp_v, b.uLt(dvi, head_dim));
    const s_idx = b.uadd(b.umul(sg_id, b.constU32(256)), dvi);
    const prev_o = b.loadWorkgroup(sg_out, s_idx);
    const vv = dsb.loadFloatElem(&b, dtype, vt_ptr, dvi);
    b.storeWorkgroup(sg_out, s_idx, b.fma(vv, p, b.fmul(prev_o, alpha)));
    b.loopContinue(lp_v);
    b.storeVar(dv_v, b.uadd(b.loadVar(dv_v, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_v);

    b.loopContinue(lp_t);
    b.storeVar(tv, b.uadd(b.loadVar(tv, tu32), b.constU32(nsg)));
    b.loopEnd(lp_t);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sg_m, sg_id, b.loadVar(m_v, tf32));
    b.storeWorkgroup(sg_l, sg_id, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const m_all_v = b.declVarInit(tf32, neg_inf);
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp_m = b.loopBegin();
    const sm_i = b.loadVar(s_v, tu32);
    b.loopCond(lp_m, b.uLt(sm_i, b.constU32(nsg)));
    const if_pos = b.ifBegin(b.fGt(b.loadWorkgroup(sg_l, sm_i), b.constF32(0.0)));
    b.storeVar(m_all_v, b.fMax(b.loadVar(m_all_v, tf32), b.loadWorkgroup(sg_m, sm_i)));
    b.ifEnd(if_pos);
    b.loopContinue(lp_m);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp_m);
    const m_all = b.loadVar(m_all_v, tf32);

    const l_all_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(s_v, b.constU32(0));
    const lp_l = b.loopBegin();
    const sl_i = b.loadVar(s_v, tu32);
    b.loopCond(lp_l, b.uLt(sl_i, b.constU32(nsg)));
    const li_val = b.loadWorkgroup(sg_l, sl_i);
    const sc_s = b.select(tf32, b.fGt(li_val, b.constF32(0.0)), b.exp(b.fsub(b.loadWorkgroup(sg_m, sl_i), m_all)), b.constF32(0.0));
    b.storeVar(l_all_v, b.fma(li_val, sc_s, b.loadVar(l_all_v, tf32)));
    b.loopContinue(lp_l);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp_l);
    const l_all = b.loadVar(l_all_v, tf32);
    const inv_l = b.select(tf32, b.fGt(l_all, b.constF32(0.0)), b.fdiv(b.constF32(1.0), l_all), b.constF32(0.0));

    const out_head = b.addr2D(out_addr, qh, head_dim, b.constU32(0), dtype.byteShift());
    const out_dv = b.declVarInit(tu32, lid);
    const lp_out = b.loopBegin();
    const od = b.loadVar(out_dv, tu32);
    b.loopCond(lp_out, b.uLt(od, head_dim));
    const acc_o = b.declVarInit(tf32, b.constF32(0.0));
    const rs_v = b.declVarInit(tu32, b.constU32(0));
    const lp_ro = b.loopBegin();
    const rs = b.loadVar(rs_v, tu32);
    b.loopCond(lp_ro, b.uLt(rs, b.constU32(nsg)));
    const li_v = b.loadWorkgroup(sg_l, rs);
    const sc_r = b.select(tf32, b.fGt(li_v, b.constF32(0.0)), b.exp(b.fsub(b.loadWorkgroup(sg_m, rs), m_all)), b.constF32(0.0));
    b.storeVar(acc_o, b.fma(sc_r, b.loadWorkgroup(sg_out, b.uadd(b.umul(rs, b.constU32(256)), od)), b.loadVar(acc_o, tf32)));
    b.loopContinue(lp_ro);
    b.storeVar(rs_v, b.uadd(b.loadVar(rs_v, tu32), b.constU32(1)));
    b.loopEnd(lp_ro);

    const res_v = b.declVarInit(tf32, b.fmul(b.loadVar(acc_o, tf32), inv_l));
    const if_g1 = b.ifBegin(b.iEqual(gate_mode, b.constU32(1)));
    const g_head = b.addr2D(gate_addr, qh, head_dim, od, dtype.byteShift());
    const gv1 = dsb.emitSigmoid(&b, dsb.loadFloatElem(&b, dtype, g_head, b.constU32(0)));
    b.storeVar(res_v, b.fmul(b.loadVar(res_v, tf32), gv1));
    b.ifEnd(if_g1);
    const if_g2 = b.ifBegin(b.iEqual(gate_mode, b.constU32(2)));
    const gv2 = dsb.emitSigmoid(&b, dsb.loadFloatElem(&b, dtype, gate_addr, qh));
    b.storeVar(res_v, b.fmul(b.loadVar(res_v, tf32), gv2));
    b.ifEnd(if_g2);
    dsb.storeFloatElem(&b, dtype, out_head, od, b.loadVar(res_v, tf32));

    b.loopContinue(lp_out);
    b.storeVar(out_dv, b.uadd(b.loadVar(out_dv, tu32), b.constU32(wg_x)));
    b.loopEnd(lp_out);

    return try b.finish();
}

/// Emits causal GQA prefill attention over exact BF16/FP16 KV (sliding window, softcap, sigmoid gate).
pub fn buildAttnPrefill(a: std.mem.Allocator, dtype: FloatDType, g: Day0Genome) ![]u32 {
    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    const wg_x: u32 = sg_sz;
    var b = Builder.init(a, wg_x, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const q_addr = b.loadSlot(0);
    const kc_addr = b.loadSlot(1);
    const vc_addr = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const gate_addr = b.loadSlot(4);
    const heads = b.loadSlotU32Lo(5);
    const kv_heads = b.loadSlotU32Hi(5);
    const head_dim = b.loadSlotU32Lo(6);
    const seq_m = b.loadSlotU32Hi(6);
    const pos_start = b.loadSlotU32Lo(7);
    const max_seq = b.loadSlotU32Hi(7);
    const window = b.loadSlotU32Lo(8);
    const gate_mode = b.loadSlotU32Hi(8);
    const scale = b.loadSlotF32Lo(9);
    const softcap = b.loadSlotF32Hi(9);

    const qh = b.workgroupIdX();
    const qi = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(qh, heads), b.uGe(qi, seq_m)));
    b.ret();
    b.ifEnd(oob);

    const lane = b.localIdX();
    const kh = b.udiv32(qh, b.udiv32(heads, kv_heads));
    const q_pos = b.uadd(pos_start, qi);
    const seq_end = b.uadd(q_pos, b.constU32(1));
    const has_win = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(seq_end, window));
    const t_start = b.select(tu32, has_win, b.usub(seq_end, window), b.constU32(0));

    const q_sh = b.declareWorkgroupArray(tf32, 256);
    const o_sh = b.declareWorkgroupArray(tf32, 256);
    const q_row_idx = b.uadd(b.umul(qi, heads), qh);
    const q_head = b.addr2D(q_addr, q_row_idx, head_dim, b.constU32(0), dtype.byteShift());
    const dv = b.declVarInit(tu32, lane);
    const lp_q = b.loopBegin();
    const dq = b.loadVar(dv, tu32);
    b.loopCond(lp_q, b.uLt(dq, head_dim));
    b.storeWorkgroup(q_sh, dq, dsb.loadFloatElem(&b, dtype, q_head, dq));
    b.storeWorkgroup(o_sh, dq, b.constF32(0.0));
    b.loopContinue(lp_q);
    b.storeVar(dv, b.uadd(b.loadVar(dv, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_q);
    b.workgroupBarrier();

    const neg_inf = b.constF32(-std.math.inf(f32));
    const m_v = b.declVarInit(tf32, neg_inf);
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const kh_base = b.umul(kh, max_seq);

    const tv = b.declVarInit(tu32, t_start);
    const lp_t = b.loopBegin();
    const tc = b.loadVar(tv, tu32);
    b.loopCond(lp_t, b.uLt(tc, seq_end));
    const kv_row = b.uadd(kh_base, tc);
    const kt_ptr = b.addr2D(kc_addr, kv_row, head_dim, b.constU32(0), dtype.byteShift());
    const vt_ptr = b.addr2D(vc_addr, kv_row, head_dim, b.constU32(0), dtype.byteShift());

    const dot_v = b.declVarInit(tf32, b.constF32(0.0));
    const dkv = b.declVarInit(tu32, lane);
    const lp_k = b.loopBegin();
    const dk = b.loadVar(dkv, tu32);
    b.loopCond(lp_k, b.uLt(dk, head_dim));
    b.storeVar(dot_v, b.fma(b.loadWorkgroup(q_sh, dk), dsb.loadFloatElem(&b, dtype, kt_ptr, dk), b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_k);
    b.storeVar(dkv, b.uadd(b.loadVar(dkv, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_k);

    const score = dsb.emitSoftcap(&b, b.fmul(dsb.emitSubgroupSum(&b, b.loadVar(dot_v, tf32), @intCast(sg_sz)), scale), softcap);
    const m_old = b.loadVar(m_v, tf32);
    const m_new = b.fMax(m_old, score);
    const alpha = b.select(tf32, b.fGt(m_old, neg_inf), b.exp(b.fsub(m_old, m_new)), b.constF32(0.0));
    const p = b.exp(b.fsub(score, m_new));
    b.storeVar(l_v, b.fma(b.loadVar(l_v, tf32), alpha, p));
    b.storeVar(m_v, m_new);

    const dvv = b.declVarInit(tu32, lane);
    const lp_v = b.loopBegin();
    const dvi = b.loadVar(dvv, tu32);
    b.loopCond(lp_v, b.uLt(dvi, head_dim));
    const prev_o = b.loadWorkgroup(o_sh, dvi);
    b.storeWorkgroup(o_sh, dvi, b.fma(dsb.loadFloatElem(&b, dtype, vt_ptr, dvi), p, b.fmul(prev_o, alpha)));
    b.loopContinue(lp_v);
    b.storeVar(dvv, b.uadd(b.loadVar(dvv, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_v);

    b.loopContinue(lp_t);
    b.storeVar(tv, b.uadd(b.loadVar(tv, tu32), b.constU32(1)));
    b.loopEnd(lp_t);

    const l_all = b.loadVar(l_v, tf32);
    const inv_l = b.select(tf32, b.fGt(l_all, b.constF32(0.0)), b.fdiv(b.constF32(1.0), l_all), b.constF32(0.0));
    const out_head = b.addr2D(out_addr, q_row_idx, head_dim, b.constU32(0), dtype.byteShift());
    const ov = b.declVarInit(tu32, lane);
    const lp_o = b.loopBegin();
    const od = b.loadVar(ov, tu32);
    b.loopCond(lp_o, b.uLt(od, head_dim));
    const res_v = b.declVarInit(tf32, b.fmul(b.loadWorkgroup(o_sh, od), inv_l));
    const if_g1 = b.ifBegin(b.iEqual(gate_mode, b.constU32(1)));
    const g_head = b.addr2D(gate_addr, q_row_idx, head_dim, od, dtype.byteShift());
    const gv1 = dsb.emitSigmoid(&b, dsb.loadFloatElem(&b, dtype, g_head, b.constU32(0)));
    b.storeVar(res_v, b.fmul(b.loadVar(res_v, tf32), gv1));
    b.ifEnd(if_g1);
    const if_g2 = b.ifBegin(b.iEqual(gate_mode, b.constU32(2)));
    const gv2 = dsb.emitSigmoid(&b, dsb.loadFloatElem(&b, dtype, gate_addr, q_row_idx));
    b.storeVar(res_v, b.fmul(b.loadVar(res_v, tf32), gv2));
    b.ifEnd(if_g2);
    dsb.storeFloatElem(&b, dtype, out_head, od, b.loadVar(res_v, tf32));
    b.loopContinue(lp_o);
    b.storeVar(ov, b.uadd(b.loadVar(ov, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_o);

    return try b.finish();
}
