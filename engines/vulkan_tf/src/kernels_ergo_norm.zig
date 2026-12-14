//! Ergo norm shader emission.
const std = @import("std");
const spv = @import("spv.zig");
const Builder = spv.Builder;
const common = @import("kernels_ergo_common.zig");
const WG_SIZE = common.WG_SIZE;
const QK_WG_SIZE = common.QK_WG_SIZE;
const MAX_ROUTER_EXPERTS = common.MAX_ROUTER_EXPERTS;
const MAX_ROUTER_TOPK = common.MAX_ROUTER_TOPK;
const MAX_HEAD_DIM = common.MAX_HEAD_DIM;
const ERGO_RES_FLAG_HAS_SHARED = common.ERGO_RES_FLAG_HAS_SHARED;
const ERGO_RES_FLAG_OUT_BF16 = common.ERGO_RES_FLAG_OUT_BF16;
const ERGO_RES_FLAG_ROUND_NEXT_BF16 = common.ERGO_RES_FLAG_ROUND_NEXT_BF16;
const ERGO_QK_FLAG_IS_LOCAL = common.ERGO_QK_FLAG_IS_LOCAL;
const ERGO_QK_FLAG_ROUND_BF16 = common.ERGO_QK_FLAG_ROUND_BF16;
const ERGO_RELU2_FLAG_ROUND_BF16 = common.ERGO_RELU2_FLAG_ROUND_BF16;
const ErgoResidualNormParams = common.ErgoResidualNormParams;
const ErgoQkRopeParams = common.ErgoQkRopeParams;
const ErgoRouterParams = common.ErgoRouterParams;
const ErgoExpertSumParams = common.ErgoExpertSumParams;
const loadParamU32 = common.loadParamU32;
const loadParamF32 = common.loadParamF32;
const emitBf16RoundF32 = common.emitBf16RoundF32;
const emitLoadWeightDynamic = common.emitLoadWeightDynamic;
const emitLdsSum256 = common.emitLdsSum256;
const emitLdsSum64 = common.emitLdsSum64;

pub fn spvErgoRmsNormBf16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const hidden = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const eps = b.loadSlotF32Lo(4);
    const w_dtype = b.loadSlotU32Hi(4);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const x_row = b.addr2D(x_base, row, hidden, b.constU32(0), 2);
    const out_row = b.addr2D(out_base, row, hidden, b.constU32(0), 2);

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, b.constU32(0));
    const lp1 = b.loopBegin();
    const b1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(b1, hidden));
    const d1 = b.uadd(b1, tid);
    const if1 = b.ifBegin(b.uLt(d1, hidden));
    const xv = b.loadF32(b.addrF32(x_row, d1));
    b.storeVar(sq_v, b.fma(xv, xv, b.loadVar(sq_v, tf32)));
    b.ifEnd(if1);
    b.subgroupBarrier();
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp1);

    const total_sq = emitLdsSum256(&b, b.loadVar(sq_v, tf32), sm_red, tid);
    const inv_rms = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, hidden)), eps));

    b.storeVar(d_v, b.constU32(0));
    const lp2 = b.loopBegin();
    const b2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(b2, hidden));
    const d2 = b.uadd(b2, tid);
    const if2 = b.ifBegin(b.uLt(d2, hidden));
    const x2 = b.loadF32(b.addrF32(x_row, d2));
    const w2 = emitLoadWeightDynamic(&b, w_base, d2, w_dtype);
    const y2 = emitBf16RoundF32(&b, b.fmul(b.fmul(x2, inv_rms), w2));
    b.storeF32(b.addrF32(out_row, d2), y2);
    b.ifEnd(if2);
    b.subgroupBarrier();
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp2);

    return try b.finish();
}

pub fn spvErgoResidualNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);

    const branch_base = b.loadSlot(0);
    const res_base = b.loadSlot(1);
    const post_w_base = b.loadSlot(2);
    const alpha_base = b.loadSlot(3);
    const beta_base = b.loadSlot(4);
    const next_w_base = b.loadSlot(5);
    const next_in_base = b.loadSlot(6);
    const shared_base = b.loadSlot(7);
    const shared_sc_base = b.loadSlot(8);
    const params = b.loadSlot(9);

    const hidden = loadParamU32(&b, params, 0);
    const rows = loadParamU32(&b, params, 4);
    const eps = loadParamF32(&b, params, 8);
    const flags = loadParamU32(&b, params, 12);
    const post_w_dtype = loadParamU32(&b, params, 16);
    const next_w_dtype = loadParamU32(&b, params, 20);
    const shared_sc_dtype = loadParamU32(&b, params, 24);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const has_shared = b.logicalAnd(
        b.iNotEqual(b.and32(flags, b.constU32(ERGO_RES_FLAG_HAS_SHARED)), b.constU32(0)),
        b.iNotEqual(shared_base, b.constU64(0)),
    );
    const out_bf16 = b.iNotEqual(b.and32(flags, b.constU32(ERGO_RES_FLAG_OUT_BF16)), b.constU32(0));
    const round_next = b.iNotEqual(b.and32(flags, b.constU32(ERGO_RES_FLAG_ROUND_NEXT_BF16)), b.constU32(0));

    const branch_row = b.addr2D(branch_base, row, hidden, b.constU32(0), 2);
    const res_row = b.addr2D(res_base, row, hidden, b.constU32(0), 2);
    const inv_h = b.fdiv(b.constF32(1.0), b.uToF(tf32, hidden));

    const sq_b_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVar(tu32);

    // Step 1: If shared provided, RMSNorm(shared, shared_scale, eps) -> bf16, merge into branch -> bf16,
    // accumulating sq_b simultaneously. Otherwise simply accumulate sq_b from branch.
    var if_sh = b.ifBegin(has_shared);
    const shared_row = b.addr2D(shared_base, row, hidden, b.constU32(0), 2);
    const sq_s_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, b.constU32(0));
    const lp_sh1 = b.loopBegin();
    const bs1 = b.loadVar(d_v, tu32);
    b.loopCond(lp_sh1, b.uLt(bs1, hidden));
    const ds1 = b.uadd(bs1, tid);
    const if_s1 = b.ifBegin(b.uLt(ds1, hidden));
    const sv1 = b.loadF32(b.addrF32(shared_row, ds1));
    b.storeVar(sq_s_v, b.fma(sv1, sv1, b.loadVar(sq_s_v, tf32)));
    b.ifEnd(if_s1);
    b.subgroupBarrier();
    b.loopContinue(lp_sh1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_sh1);

    const total_sq_s = emitLdsSum256(&b, b.loadVar(sq_s_v, tf32), sm_red, tid);
    const inv_s = b.inverseSqrt(b.fma(total_sq_s, inv_h, eps));

    b.storeVar(d_v, b.constU32(0));
    const lp_sh2 = b.loopBegin();
    const bs2 = b.loadVar(d_v, tu32);
    b.loopCond(lp_sh2, b.uLt(bs2, hidden));
    const ds2 = b.uadd(bs2, tid);
    const if_s2 = b.ifBegin(b.uLt(ds2, hidden));
    const sv2 = b.loadF32(b.addrF32(shared_row, ds2));
    const sw2 = emitLoadWeightDynamic(&b, shared_sc_base, ds2, shared_sc_dtype);
    const s_norm = emitBf16RoundF32(&b, b.fmul(b.fmul(sv2, inv_s), sw2));
    const b_raw = b.loadF32(b.addrF32(branch_row, ds2));
    const b_merged = emitBf16RoundF32(&b, b.fadd(b_raw, s_norm));
    // Thread-owned store read back by the SAME thread tid in Step 2 (zero global sync needed)
    b.storeF32(b.addrF32(branch_row, ds2), b_merged);
    b.storeVar(sq_b_v, b.fma(b_merged, b_merged, b.loadVar(sq_b_v, tf32)));
    b.ifEnd(if_s2);
    b.subgroupBarrier();
    b.loopContinue(lp_sh2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_sh2);

    b.elseBegin(&if_sh);
    b.storeVar(d_v, b.constU32(0));
    const lp_b1 = b.loopBegin();
    const bb1 = b.loadVar(d_v, tu32);
    b.loopCond(lp_b1, b.uLt(bb1, hidden));
    const db1 = b.uadd(bb1, tid);
    const if_b1 = b.ifBegin(b.uLt(db1, hidden));
    const bv1 = b.loadF32(b.addrF32(branch_row, db1));
    b.storeVar(sq_b_v, b.fma(bv1, bv1, b.loadVar(sq_b_v, tf32)));
    b.ifEnd(if_b1);
    b.subgroupBarrier();
    b.loopContinue(lp_b1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_b1);
    b.ifEnd(if_sh);

    // Step 2 & 3: branch_norm = rms_norm_f32(branch, post_w, eps)
    //             residual_out = alpha * branch_norm + beta * residual (FP32!)
    const total_sq_b = emitLdsSum256(&b, b.loadVar(sq_b_v, tf32), sm_red, tid);
    const inv_b = b.inverseSqrt(b.fma(total_sq_b, inv_h, eps));

    const sq_r_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, b.constU32(0));
    const lp_res = b.loopBegin();
    const br = b.loadVar(d_v, tu32);
    b.loopCond(lp_res, b.uLt(br, hidden));
    const dr = b.uadd(br, tid);
    const if_r = b.ifBegin(b.uLt(dr, hidden));
    const bv2 = b.loadF32(b.addrF32(branch_row, dr));
    const pw = emitLoadWeightDynamic(&b, post_w_base, dr, post_w_dtype);
    const b_norm = b.fmul(b.fmul(bv2, inv_b), pw);
    const alp = b.loadF32(b.addrF32(alpha_base, dr));
    const bet = b.loadF32(b.addrF32(beta_base, dr));
    const res_old = b.loadF32(b.addrF32(res_row, dr));
    const res_new = b.fma(alp, b_norm, b.fmul(bet, res_old));
    b.storeF32(b.addrF32(res_row, dr), res_new);
    b.storeVar(sq_r_v, b.fma(res_new, res_new, b.loadVar(sq_r_v, tf32)));
    b.ifEnd(if_r);
    b.subgroupBarrier();
    b.loopContinue(lp_res);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_res);

    // Step 4: next_input = bf16(rms_norm_f32(residual_out, next_w, eps))
    const total_sq_r = emitLdsSum256(&b, b.loadVar(sq_r_v, tf32), sm_red, tid);
    const inv_r = b.inverseSqrt(b.fma(total_sq_r, inv_h, eps));

    b.storeVar(d_v, b.constU32(0));
    const lp_nxt = b.loopBegin();
    const bn = b.loadVar(d_v, tu32);
    b.loopCond(lp_nxt, b.uLt(bn, hidden));
    const dn = b.uadd(bn, tid);
    const if_n = b.ifBegin(b.uLt(dn, hidden));
    const rv = b.loadF32(b.addrF32(res_row, dn));
    const nw = emitLoadWeightDynamic(&b, next_w_base, dn, next_w_dtype);
    const ny = b.fmul(b.fmul(rv, inv_r), nw);
    var if_obf = b.ifBegin(out_bf16);
    b.storeF32AsBf16(b.addr2D(next_in_base, row, hidden, dn, 1), ny);
    b.elseBegin(&if_obf);
    const ny_out = b.select(tf32, round_next, emitBf16RoundF32(&b, ny), ny);
    b.storeF32(b.addr2D(next_in_base, row, hidden, dn, 2), ny_out);
    b.ifEnd(if_obf);
    b.ifEnd(if_n);
    b.subgroupBarrier();
    b.loopContinue(lp_nxt);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_nxt);

    return try b.finish();
}

pub fn spvErgoRelu2(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const n_elems = b.loadSlotU32Lo(2);
    const flags = b.loadSlotU32Hi(2);

    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, n_elems));
    b.ret();
    b.ifEnd(oob);

    const round_bf16 = b.iNotEqual(b.and32(flags, b.constU32(ERGO_RELU2_FLAG_ROUND_BF16)), b.constU32(0));
    const x = b.loadF32(b.addrF32(x_base, gid));
    const r = b.fMax(x, b.constF32(0.0));
    const sq = b.fmul(r, r);
    const y = b.select(tf32, round_bf16, emitBf16RoundF32(&b, sq), sq);
    b.storeF32(b.addrF32(out_base, gid), y);

    return try b.finish();
}
