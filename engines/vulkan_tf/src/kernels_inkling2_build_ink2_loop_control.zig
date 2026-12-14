//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_PREP_PREFILL_UNITS_PER_WG = module_owner.ATTN_PREP_PREFILL_UNITS_PER_WG;
const Builder = module_owner.Builder;
const CONV_DYN_DIV_F32 = module_owner.CONV_DYN_DIV_F32;
const CONV_STATIC_DIV_F32 = module_owner.CONV_STATIC_DIV_F32;
const D_REL = module_owner.D_REL;
const EPS_F32 = module_owner.EPS_F32;
const GATE_RANK = module_owner.GATE_RANK;
const HEAD_DIM = module_owner.HEAD_DIM;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const LOG2E_F32 = module_owner.LOG2E_F32;
const LOG_ALPHA_F32 = module_owner.LOG_ALPHA_F32;
const LOG_FLOOR_INV_F32 = module_owner.LOG_FLOOR_INV_F32;
const NUM_HEADS = module_owner.NUM_HEADS;
const NUM_KV_HEADS = module_owner.NUM_KV_HEADS;
const QGRS_GATE_OFF = module_owner.QGRS_GATE_OFF;
const QGRS_REL_OFF = module_owner.QGRS_REL_OFF;
const QGRS_SINK_OFF = module_owner.QGRS_SINK_OFF;
const QGRS_STRIDE = module_owner.QGRS_STRIDE;
const QK_CLIP_F32 = module_owner.QK_CLIP_F32;
const REL_CLIP_F32 = module_owner.REL_CLIP_F32;
const REL_EXTENT = module_owner.REL_EXTENT;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const emitSafeTanh = module_owner.emitSafeTanh;
const emitSigmoid = module_owner.emitSigmoid;
const emitWgSum256 = module_owner.emitWgSum256;
const packV4F32ToV2U32 = module_owner.packV4F32ToV2U32;
const reduceWave32 = module_owner.reduceWave32;
pub fn buildInk2LoopControl(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_hm = b.declareWorkgroupArray(tf32, HIDDEN_SIZE * 2);
    const shared_zeta = b.declareWorkgroupArray(tf32, GATE_RANK);
    const shared_red = b.declareWorkgroupArray(tf32, 256);
    const h_base = b.loadSlot(0);
    const m_base = b.loadSlot(1);
    const down_base = b.loadSlot(2);
    const forget_base = b.loadSlot(3);
    const gain_base = b.loadSlot(4);
    const norm_w_base = b.loadSlot(5);
    const out_base = b.loadSlot(6);
    const rows = b.loadSlotU32Lo(7);
    const apply_norm = b.loadSlotU32Hi(7);
    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);
    const h_c = b.constU32(HIDDEN_SIZE);
    const h2_c = b.constU32(HIDDEN_SIZE * 2);
    const h_f32 = b.constF32(@floatFromInt(HIDDEN_SIZE));
    const h_row = b.addr2D(h_base, row, h_c, b.constU32(0), 2);
    const m_row = b.addr2D(m_base, row, h_c, b.constU32(0), 2);
    const out_row = b.addr2D(out_base, row, h_c, b.constU32(0), 2);
    // Stage 1: RMS-normalize h and m into shared_hm[0..4607].
    const sq_h_v = b.declVarInit(tf32, b.constF32(0.0));
    const sq_m_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(d1, h_c));
    const hv = b.loadF32(b.addrF32(h_row, d1));
    const mv = b.loadF32(b.addrF32(m_row, d1));
    b.storeWorkgroup(shared_hm, d1, hv);
    b.storeWorkgroup(shared_hm, b.uadd(d1, h_c), mv);
    b.storeVar(sq_h_v, b.fma(hv, hv, b.loadVar(sq_h_v, tf32)));
    b.storeVar(sq_m_v, b.fma(mv, mv, b.loadVar(sq_m_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();
    const sg_sqh = b.subgroupFAdd(b.loadVar(sq_h_v, tf32));
    const sg_sqm = b.subgroupFAdd(b.loadVar(sq_m_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, sg_id, sg_sqh);
    b.storeWorkgroup(shared_red, b.uadd(sg_id, b.constU32(64)), sg_sqm);
    b.ifEnd(if_l0);
    b.workgroupBarrier();
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(256), sg_size), b.constU32(1));
    const th_v = b.declVarInit(tf32, b.constF32(0.0));
    const tm_v = b.declVarInit(tf32, b.constF32(0.0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_sg = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_sg, b.uLt(j, num_sg));
    b.storeVar(th_v, b.fadd(b.loadVar(th_v, tf32), b.loadWorkgroup(shared_red, j)));
    b.storeVar(tm_v, b.fadd(b.loadVar(tm_v, tf32), b.loadWorkgroup(shared_red, b.uadd(j, b.constU32(64)))));
    b.loopContinue(lp_sg);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sg);
    b.storeWorkgroup(shared_red, b.constU32(0), b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(th_v, tf32), h_f32), b.constF32(EPS_F32))));
    b.storeWorkgroup(shared_red, b.constU32(1), b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(tm_v, tf32), h_f32), b.constF32(EPS_F32))));
    b.ifEnd(if_t0);
    b.workgroupBarrier();
    const inv_h = b.loadWorkgroup(shared_red, b.constU32(0));
    const inv_m = b.loadWorkgroup(shared_red, b.constU32(1));
    b.storeVar(d_v, lid);
    const lp_n = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_n, b.uLt(dn, h_c));
    b.storeWorkgroup(shared_hm, dn, b.fmul(b.loadWorkgroup(shared_hm, dn), inv_h));
    const dm = b.uadd(dn, h_c);
    b.storeWorkgroup(shared_hm, dm, b.fmul(b.loadWorkgroup(shared_hm, dm), inv_m));
    b.loopContinue(lp_n);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp_n);
    b.workgroupBarrier();
    // Stage 2: 256 threads cooperate (4 threads per rank r in 0..63) to compute zeta[64] = ctrl_down_f16 @ shared_hm.
    const r_idx = b.shr32(lid, b.constU32(2));
    const g4 = b.and32(lid, b.constU32(3));
    const down_row = b.addr2D(down_base, r_idx, h2_c, b.constU32(0), 1);
    const z_acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.shl32(g4, b.constU32(3)));
    const lp_z = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_z, b.uLt(k, h2_c));
    const w_v4 = b.loadV4U32(b.addrF16(down_row, k));
    var za = b.loadVar(z_acc_v, tf32);
    inline for (0..4) |wi| {
        const pair = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, @intCast(wi)));
        const k0 = if (wi == 0) k else b.uadd(k, b.constU32(@intCast(wi * 2)));
        const k1 = b.uadd(k, b.constU32(@intCast(wi * 2 + 1)));
        za = b.fma(b.compositeExtract(tf32, pair, 0), b.loadWorkgroup(shared_hm, k0), za);
        za = b.fma(b.compositeExtract(tf32, pair, 1), b.loadWorkgroup(shared_hm, k1), za);
    }
    b.storeVar(z_acc_v, za);
    b.loopContinue(lp_z);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);
    b.storeWorkgroup(shared_red, lid, b.loadVar(z_acc_v, tf32));
    b.workgroupBarrier();
    const if_z = b.ifBegin(b.uLt(lid, b.constU32(GATE_RANK)));
    const b4 = b.shl32(lid, b.constU32(2));
    const z01 = b.fadd(b.loadWorkgroup(shared_red, b4), b.loadWorkgroup(shared_red, b.uadd(b4, b.constU32(1))));
    const z23 = b.fadd(b.loadWorkgroup(shared_red, b.uadd(b4, b.constU32(2))), b.loadWorkgroup(shared_red, b.uadd(b4, b.constU32(3))));
    b.storeWorkgroup(shared_zeta, lid, b.fadd(z01, z23));
    b.ifEnd(if_z);
    b.workgroupBarrier();
    // Stage 3: compute forget/gain gates and blended y = (1 - f) * h + g * m.
    const do_norm = b.iNotEqual(apply_norm, b.constU32(0));
    const sq_y_v = b.declVarInit(tf32, b.constF32(0.0));
    const fg_acc_v = b.declVar(tf32);
    const gn_acc_v = b.declVar(tf32);
    const rk_v = b.declVar(tu32);
    b.storeVar(d_v, lid);
    const lp3 = b.loopBegin();
    const d3 = b.loadVar(d_v, tu32);
    b.loopCond(lp3, b.uLt(d3, h_c));
    const fg_row = b.addr2D(forget_base, d3, b.constU32(GATE_RANK), b.constU32(0), 1);
    const gn_row = b.addr2D(gain_base, d3, b.constU32(GATE_RANK), b.constU32(0), 1);
    b.storeVar(fg_acc_v, b.constF32(0.0));
    b.storeVar(gn_acc_v, b.constF32(0.0));
    b.storeVar(rk_v, b.constU32(0));
    const lp_rk = b.loopBegin();
    const rk = b.loadVar(rk_v, tu32);
    b.loopCond(lp_rk, b.uLt(rk, b.constU32(GATE_RANK)));
    const wf_v4 = b.loadV4U32(b.addrF16(fg_row, rk));
    const wg_v4 = b.loadV4U32(b.addrF16(gn_row, rk));
    var fa = b.loadVar(fg_acc_v, tf32);
    var ga = b.loadVar(gn_acc_v, tf32);
    inline for (0..4) |wi| {
        const pf = b.unpackF16Pair(b.compositeExtract(tu32, wf_v4, @intCast(wi)));
        const pg = b.unpackF16Pair(b.compositeExtract(tu32, wg_v4, @intCast(wi)));
        const z0 = b.loadWorkgroup(shared_zeta, if (wi == 0) rk else b.uadd(rk, b.constU32(@intCast(wi * 2))));
        const z1 = b.loadWorkgroup(shared_zeta, b.uadd(rk, b.constU32(@intCast(wi * 2 + 1))));
        fa = b.fma(b.compositeExtract(tf32, pf, 0), z0, fa);
        fa = b.fma(b.compositeExtract(tf32, pf, 1), z1, fa);
        ga = b.fma(b.compositeExtract(tf32, pg, 0), z0, ga);
        ga = b.fma(b.compositeExtract(tf32, pg, 1), z1, ga);
    }
    b.storeVar(fg_acc_v, fa);
    b.storeVar(gn_acc_v, ga);
    b.loopContinue(lp_rk);
    b.storeVar(rk_v, b.uadd(b.loadVar(rk_v, tu32), b.constU32(8)));
    b.loopEnd(lp_rk);
    const f_val = emitSafeTanh(&b, b.loadVar(fg_acc_v, tf32));
    const g_val = emitSafeTanh(&b, b.loadVar(gn_acc_v, tf32));
    const hv3 = b.loadF32(b.addrF32(h_row, d3));
    const mv3 = b.loadF32(b.addrF32(m_row, d3));
    const y_val = b.fma(b.fsub(b.constF32(1.0), f_val), hv3, b.fmul(g_val, mv3));
    var if_dn = b.ifBegin(do_norm);
    b.storeWorkgroup(shared_hm, d3, y_val);
    b.storeVar(sq_y_v, b.fma(y_val, y_val, b.loadVar(sq_y_v, tf32)));
    b.elseBegin(&if_dn);
    b.storeF32(b.addrF32(out_row, d3), y_val);
    b.ifEnd(if_dn);
    b.loopContinue(lp3);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp3);
    // Stage 4: optional fused RMSNorm (uniform branch across entire workgroup).
    const if_norm = b.ifBegin(do_norm);
    const total_sq_y = emitWgSum256(&b, b.loadVar(sq_y_v, tf32), lid, shared_red);
    const inv_y = b.inverseSqrt(b.fadd(b.fdiv(total_sq_y, h_f32), b.constF32(EPS_F32)));
    b.storeVar(d_v, lid);
    const lp4 = b.loopBegin();
    const d4 = b.loadVar(d_v, tu32);
    b.loopCond(lp4, b.uLt(d4, h_c));
    const yv = b.loadWorkgroup(shared_hm, d4);
    const nw = b.loadF32(b.addrF32(norm_w_base, d4));
    b.storeF32(b.addrF32(out_row, d4), b.fmul(b.fmul(yv, inv_y), nw));
    b.loopContinue(lp4);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp4);
    b.ifEnd(if_norm);
    return try b.finish();
}

pub fn buildInk2ShortConv(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const dyn_base = b.loadSlot(2);
    const hist_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const c_dim = b.loadSlotU32Hi(5);
    const is_dyn = b.loadSlotU32Lo(6);
    const c = b.globalIdX();
    const oob = b.ifBegin(b.uGe(c, c_dim));
    b.ret();
    b.ifEnd(oob);
    const dyn_flag = b.iNotEqual(is_dyn, b.constU32(0));
    const div_c = b.select(tf32, dyn_flag, b.constF32(CONV_DYN_DIV_F32), b.constF32(CONV_STATIC_DIV_F32));
    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);
    const h0_addr = b.addrF32(hist_base, c);
    const h1_addr = b.addrF32(hist_base, b.uadd(c_dim, c));
    const h2_addr = b.addrF32(hist_base, b.uadd(b.shl32(c_dim, b.constU32(1)), c));
    const h0_v = b.declVarInit(tf32, b.loadF32(h0_addr));
    const h1_v = b.declVarInit(tf32, b.loadF32(h1_addr));
    const h2_v = b.declVarInit(tf32, b.loadF32(h2_addr));
    const head = b.shr32(c, b.constU32(7));
    const head_off = b.shl32(head, b.constU32(2));
    const acc_v = b.declVar(tf32);
    const r_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, rows));
    const cur = b.loadF32(b.addr2D(x_base, r, c_dim, c, 2));
    const h0 = b.loadVar(h0_v, tf32);
    const h1 = b.loadVar(h1_v, tf32);
    const h2 = b.loadVar(h2_v, tf32);
    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    b.storeVar(acc_v, acc);
    const if_dyn = b.ifBegin(dyn_flag);
    const dyn_v4 = b.loadV4F32(b.addr2D(dyn_base, r, b.constU32(32), head_off, 2));
    var dacc = b.loadVar(acc_v, tf32);
    dacc = b.fma(b.compositeExtract(tf32, dyn_v4, 0), cur, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_v4, 1), h2, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_v4, 2), h1, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_v4, 3), h0, dacc);
    b.storeVar(acc_v, dacc);
    b.ifEnd(if_dyn);
    b.storeF32(b.addr2D(out_base, r, c_dim, c, 2), b.fmul(b.loadVar(acc_v, tf32), div_c));
    b.storeVar(h0_v, h1);
    b.storeVar(h1_v, h2);
    b.storeVar(h2_v, cur);
    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeF32(h0_addr, b.loadVar(h0_v, tf32));
    b.storeF32(h1_addr, b.loadVar(h1_v, tf32));
    b.storeF32(h2_addr, b.loadVar(h2_v, tf32));
    return try b.finish();
}

pub fn emitInk2AttnPrep(a: std.mem.Allocator, comptime waves_per_wg: u32) ![]u32 {
    comptime std.debug.assert(waves_per_wg == 1 or waves_per_wg == ATTN_PREP_PREFILL_UNITS_PER_WG);
    var b = Builder.init(a, 32, waves_per_wg, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const qgrs_base = b.loadSlot(0);
    const k_in_base = b.loadSlot(1);
    const v_in_base = b.loadSlot(2);
    const q_clip_base = b.loadSlot(3);
    const r_clip_base = b.loadSlot(4);
    const q_out_base = b.loadSlot(5);
    const r_out_base = b.loadSlot(6);
    const k_cache_base = b.loadSlot(7);
    const v_cache_base = b.loadSlot(8);
    const rows = b.loadSlotU32Lo(9);
    const pos0 = b.loadSlotU32Hi(9);
    const ring = b.loadSlotU32Lo(10);
    const is_global = b.loadSlotU32Hi(10);
    const wg_x = b.workgroupIdX();
    const unit = if (waves_per_wg == 1)
        wg_x
    else
        b.uadd(b.shl32(wg_x, b.constU32(comptime std.math.log2_int(u32, waves_per_wg))), b.localIdY());
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(unit, b.constU32(40)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const pos = b.uadd(pos0, row);
    const dim0 = b.shl32(lane, b.constU32(2));
    var if_qr = b.ifBegin(b.uLt(unit, b.constU32(NUM_HEADS)));
    {
        const ratio = b.fMax(b.constF32(1.0), b.fmul(b.uToF(tf32, b.uadd(pos, b.constU32(1))), b.constF32(LOG_FLOOR_INV_F32)));
        const tau_global = b.fma(b.constF32(LOG_ALPHA_F32), b.log(ratio), b.constF32(1.0));
        const tau = b.select(tf32, b.iNotEqual(is_global, b.constU32(0)), tau_global, b.constF32(1.0));
        const h = unit;
        const h_dim_off = b.uadd(b.shl32(h, b.constU32(7)), dim0);
        const q_raw = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), h_dim_off, 2));
        const q_cw = b.loadV4F32(b.addrF32(q_clip_base, h_dim_off));
        const q_v = b.fmulT(tv4f32, q_raw, q_cw);
        const q_sq = reduceWave32(&b, b.dot(q_v, q_v));
        const q_f = b.fMin(b.fdiv(b.constF32(QK_CLIP_F32), b.fadd(b.sqrt(q_sq), b.constF32(EPS_F32))), b.constF32(1.0));
        const q_scaled = b.vecTimesScalar(tv4f32, q_v, b.fmul(q_f, tau));
        b.storeV2U32(b.addr2D(q_out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1), packV4F32ToV2U32(&b, q_scaled));
        // Relative projection R has d_rel=16; all 32 lanes stay active through reduceWave32.
        const r_val_v = b.declVarInit(tf32, b.constF32(0.0));
        const is_r_lane = b.uLt(lane, b.constU32(D_REL));
        const r_head_off = b.uadd(b.shl32(h, b.constU32(4)), lane);
        const if_rl = b.ifBegin(is_r_lane);
        const r_raw = b.loadF32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_REL_OFF), r_head_off), 2));
        const r_cw = b.loadF32(b.addrF32(r_clip_base, r_head_off));
        b.storeVar(r_val_v, b.fmul(r_raw, r_cw));
        b.ifEnd(if_rl);
        const r_val = b.loadVar(r_val_v, tf32);
        const r_sq = reduceWave32(&b, b.fmul(r_val, r_val));
        const r_f = b.fMin(b.fdiv(b.constF32(REL_CLIP_F32), b.fadd(b.sqrt(r_sq), b.constF32(EPS_F32))), b.constF32(1.0));
        const if_rs = b.ifBegin(is_r_lane);
        const r_out_addr = b.addr2D(r_out_base, row, b.constU32(NUM_HEADS * D_REL), r_head_off, 1);
        b.storeF32AsF16(r_out_addr, b.fmul(r_val, b.fmul(r_f, tau)));
        b.ifEnd(if_rs);
    }
    b.elseBegin(&if_qr);
    {
        const slot = b.umod32(pos, ring);
        var if_k = b.ifBegin(b.uLt(unit, b.constU32(NUM_HEADS + NUM_KV_HEADS)));
        {
            const kvh = b.usub(unit, b.constU32(NUM_HEADS));
            const kv_off = b.uadd(b.shl32(kvh, b.constU32(7)), dim0);
            const k_v = b.loadV4F32(b.addr2D(k_in_base, row, b.constU32(NUM_KV_HEADS * HEAD_DIM), kv_off, 2));
            const k_sq = reduceWave32(&b, b.dot(k_v, k_v));
            const k_f = b.fMin(b.fdiv(b.constF32(QK_CLIP_F32), b.fadd(b.sqrt(k_sq), b.constF32(EPS_F32))), b.constF32(1.0));
            const k_scaled = b.vecTimesScalar(tv4f32, k_v, k_f);
            const cache_row = b.addU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), b.u32ToU64(slot));
            const dst_elem = b.addU64(b.shlU64(cache_row, 7), b.u32ToU64(dim0));
            b.storeV2U32(b.addrOff(k_cache_base, b.shlU64(dst_elem, 1)), packV4F32ToV2U32(&b, k_scaled));
        }
        b.elseBegin(&if_k);
        {
            const kvh = b.usub(unit, b.constU32(NUM_HEADS + NUM_KV_HEADS));
            const kv_off = b.uadd(b.shl32(kvh, b.constU32(7)), dim0);
            const v_v = b.loadV4F32(b.addr2D(v_in_base, row, b.constU32(NUM_KV_HEADS * HEAD_DIM), kv_off, 2));
            const v_sq = reduceWave32(&b, b.dot(v_v, v_v));
            const v_inv = b.inverseSqrt(b.fadd(b.fmul(v_sq, b.constF32(1.0 / 128.0)), b.constF32(EPS_F32)));
            const v_scaled = b.vecTimesScalar(tv4f32, v_v, v_inv);
            const cache_row = b.addU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), b.u32ToU64(slot));
            const dst_elem = b.addU64(b.shlU64(cache_row, 7), b.u32ToU64(dim0));
            b.storeV2U32(b.addrOff(v_cache_base, b.shlU64(dst_elem, 1)), packV4F32ToV2U32(&b, v_scaled));
        }
        b.ifEnd(if_k);
    }
    b.ifEnd(if_qr);
    return try b.finish();
}

pub fn buildInk2AttnPrep(a: std.mem.Allocator) ![]u32 {
    return emitInk2AttnPrep(a, 1);
}

pub fn buildInk2AttnPrepPrefill(a: std.mem.Allocator) ![]u32 {
    return emitInk2AttnPrep(a, ATTN_PREP_PREFILL_UNITS_PER_WG);
}

pub fn buildInk2Attn(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const shared_acc = b.declareWorkgroupArray(tf32, 8 * HEAD_DIM);
    const shared_m = b.declareWorkgroupArray(tf32, 8);
    const shared_l = b.declareWorkgroupArray(tf32, 8);
    const shared_r = b.declareWorkgroupArray(tf32, D_REL);
    const q_base = b.loadSlot(0);
    const r_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const rel_bias_base = b.loadSlot(4);
    const qgrs_base = b.loadSlot(5);
    const out_base = b.loadSlot(6);
    const rows = b.loadSlotU32Lo(7);
    const pos0 = b.loadSlotU32Hi(7);
    const ring = b.loadSlotU32Lo(8);
    const window = b.loadSlotU32Hi(8);
    const h = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(NUM_HEADS)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const kvh = b.udiv32(h, b.constU32(NUM_HEADS / NUM_KV_HEADS));
    const pos = b.uadd(pos0, row);
    const kv_hi = b.uadd(pos, b.constU32(1));
    const use_sw = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi, window));
    const kv_lo = b.select(tu32, use_sw, b.usub(kv_hi, window), b.constU32(0));
    const dim0 = b.shl32(lane, b.constU32(2));
    const h_dim_off = b.uadd(b.shl32(h, b.constU32(7)), dim0);
    // Pre-scale q[h, lane*4..+3] by 1/sqrt(128) and stage r[h, 0..15] once in LDS for all 8 waves.
    const q_v2 = b.loadV2U32(b.addr2D(q_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1));
    const q_p0 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 0));
    const q_p1 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 1));
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const q0 = b.fmul(b.compositeExtract(tf32, q_p0, 0), scale_c);
    const q1 = b.fmul(b.compositeExtract(tf32, q_p0, 1), scale_c);
    const q2 = b.fmul(b.compositeExtract(tf32, q_p1, 0), scale_c);
    const q3 = b.fmul(b.compositeExtract(tf32, q_p1, 1), scale_c);
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));
    const if_sr = b.ifBegin(b.logicalAnd(b.iEqual(wy, b.constU32(0)), b.uLt(lane, b.constU32(D_REL))));
    var if_hr = b.ifBegin(has_rel_tbl);
    const r_off = b.uadd(b.shl32(h, b.constU32(4)), lane);
    b.storeWorkgroup(shared_r, lane, b.loadF16AsF32(b.addr2D(r_base, row, b.constU32(NUM_HEADS * D_REL), r_off, 1)));
    b.elseBegin(&if_hr);
    b.storeWorkgroup(shared_r, lane, b.constF32(0.0));
    b.ifEnd(if_hr);
    b.ifEnd(if_sr);
    b.workgroupBarrier();
    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const k_head_base = b.addrOff(k_cache_base, b.shlU64(kvh_base_elems, 1));
    const v_head_base = b.addrOff(v_cache_base, b.shlU64(kvh_base_elems, 1));
    const dim0_64 = b.u32ToU64(dim0);
    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |i| {
        acc_vars[i] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const bias_lane_v = b.declVar(tf32);
    const step_v = b.declVar(tu32);
    const k0_v = b.declVarInit(tu32, b.uadd(kv_lo, b.shl32(wy, b.constU32(5))));
    const log2e = b.constF32(LOG2E_F32);
    // Process contiguous 32-key tiles per wave (stride 256 across 8 waves) and precompute 32 relative biases in parallel.
    const lp_tile = b.loopBegin();
    const k0 = b.loadVar(k0_v, tu32);
    b.loopCond(lp_tile, b.uLt(k0, kv_hi));
    const tile_end = b.uMin(tu32, b.uadd(k0, b.constU32(32)), kv_hi);
    const tile_len = b.usub(tile_end, k0);
    const min_dist = b.usub(pos, b.usub(tile_end, b.constU32(1)));
    b.storeVar(bias_lane_v, b.constF32(0.0));
    const if_tile_rel = b.ifBegin(b.logicalAnd(has_rel_tbl, b.uLt(min_dist, b.constU32(REL_EXTENT))));
    const kp_l = b.uadd(k0, lane);
    const if_in_tile = b.ifBegin(b.uLt(kp_l, tile_end));
    const dist_l = b.usub(pos, kp_l);
    const if_in_ext = b.ifBegin(b.uLt(dist_l, b.constU32(REL_EXTENT)));
    const rb_row = b.addr2D(rel_bias_base, dist_l, b.constU32(D_REL), b.constU32(0), 1);
    const rb_lo = b.loadV4U32(rb_row);
    const rb_hi = b.loadV4U32(b.addrOff(rb_row, b.constU64(16)));
    var rb_dot = b.constF32(0.0);
    inline for (0..4) |wi| {
        const p_lo = b.unpackF16Pair(b.compositeExtract(tu32, rb_lo, @intCast(wi)));
        rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(wi * 2))), b.compositeExtract(tf32, p_lo, 0), rb_dot);
        rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(wi * 2 + 1))), b.compositeExtract(tf32, p_lo, 1), rb_dot);
    }
    inline for (0..4) |wi| {
        const p_hi = b.unpackF16Pair(b.compositeExtract(tu32, rb_hi, @intCast(wi)));
        rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(8 + wi * 2))), b.compositeExtract(tf32, p_hi, 0), rb_dot);
        rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(8 + wi * 2 + 1))), b.compositeExtract(tf32, p_hi, 1), rb_dot);
    }
    b.storeVar(bias_lane_v, rb_dot);
    b.ifEnd(if_in_ext);
    b.ifEnd(if_in_tile);
    b.ifEnd(if_tile_rel);
    const bias_lane = b.loadVar(bias_lane_v, tf32);
    b.storeVar(step_v, b.constU32(0));
    const lp_step = b.loopBegin();
    const step = b.loadVar(step_v, tu32);
    b.loopCond(lp_step, b.uLt(step, tile_len));
    const kp = b.uadd(k0, step);
    const slot = b.umod32(kp, ring);
    const slot_byte_off = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(slot), 7), dim0_64), 1);
    const k_v2 = b.loadV2U32(b.addrOff(k_head_base, slot_byte_off));
    const k_p0 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 0));
    const k_p1 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 1));
    var dot_p = b.fmul(q0, b.compositeExtract(tf32, k_p0, 0));
    dot_p = b.fma(q1, b.compositeExtract(tf32, k_p0, 1), dot_p);
    dot_p = b.fma(q2, b.compositeExtract(tf32, k_p1, 0), dot_p);
    dot_p = b.fma(q3, b.compositeExtract(tf32, k_p1, 1), dot_p);
    const bias_step = b.subgroupShuffle(tf32, bias_lane, step);
    const score = b.fadd(reduceWave32(&b, dot_p), bias_step);
    const s2 = b.fmul(score, log2e);
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_first = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, s2);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_first);
    const new_m = b.fMax(cur_m, s2);
    const a_val = b.exp2(b.fsub(cur_m, new_m));
    const p_val = b.exp2(b.fsub(s2, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_first);
    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    const v_v2 = b.loadV2U32(b.addrOff(v_head_base, slot_byte_off));
    const v_p0 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 0));
    const v_p1 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 1));
    const v_s = [4]u32{
        b.compositeExtract(tf32, v_p0, 0),
        b.compositeExtract(tf32, v_p0, 1),
        b.compositeExtract(tf32, v_p1, 0),
        b.compositeExtract(tf32, v_p1, 1),
    };
    inline for (0..4) |i| {
        b.storeVar(acc_vars[i], b.fma(b.loadVar(acc_vars[i], tf32), alpha, b.fmul(prob, v_s[i])));
    }
    b.loopContinue(lp_step);
    b.storeVar(step_v, b.uadd(b.loadVar(step_v, tu32), b.constU32(1)));
    b.loopEnd(lp_step);
    b.loopContinue(lp_tile);
    b.storeVar(k0_v, b.uadd(b.loadVar(k0_v, tu32), b.constU32(256)));
    b.loopEnd(lp_tile);
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);
    const wy_base = b.shl32(wy, b.constU32(7));
    inline for (0..4) |i| {
        const slot_acc = b.uadd(b.uadd(wy_base, b.constU32(@intCast(i * 32))), lane);
        b.storeWorkgroup(shared_acc, slot_acc, b.loadVar(acc_vars[i], tf32));
    }
    b.workgroupBarrier();
    // Wave 0 merges all 8 wave partials with the attention sink logit and applies fused sigmoid gate.
    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    const sink_raw = b.loadF32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_SINK_OFF), h), 2));
    const m_sink = b.fmul(sink_raw, log2e);
    var ms: [8]u32 = undefined;
    var ls: [8]u32 = undefined;
    var gm = m_sink;
    inline for (0..8) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        gm = b.select(tf32, b.fGt(ls[s], b.constF32(0.0)), b.fMax(gm, ms[s]), gm);
    }
    var ws: [8]u32 = undefined;
    var gl = b.exp2(b.fsub(m_sink, gm));
    inline for (0..8) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp2(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..8) |s| {
        ws[s] = b.fmul(ws[s], inv_l);
    }
    const g_v4 = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_GATE_OFF), h_dim_off), 2));
    var out_s: [4]u32 = undefined;
    inline for (0..4) |i| {
        var o = b.fmul(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(i * 32)), lane)), ws[0]);
        inline for (1..8) |s| {
            const idx_s = b.uadd(b.constU32(@intCast(s * HEAD_DIM + i * 32)), lane);
            o = b.fma(b.loadWorkgroup(shared_acc, idx_s), ws[s], o);
        }
        out_s[i] = b.fmul(o, emitSigmoid(&b, b.compositeExtract(tf32, g_v4, @intCast(i))));
    }
    b.storeV4F32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 2), b.compositeConstruct(tv4f32, &out_s));
    b.ifEnd(if_w0);
    return try b.finish();
}
