//! Ergo expert shader emission.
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

pub fn spvErgoExpertRmsNormSum(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);
    const sm_inv_rms = b.declareWorkgroupArray(tf32, MAX_ROUTER_TOPK);

    const ey_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const top_ids_base = b.loadSlot(2);
    const top_w_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const params = b.loadSlot(5);

    const hidden = loadParamU32(&b, params, 0);
    const num_experts = loadParamU32(&b, params, 4);
    const top_k = loadParamU32(&b, params, 8);
    const rows = loadParamU32(&b, params, 12);
    const eps = loadParamF32(&b, params, 16);
    const scale_dtype = loadParamU32(&b, params, 20);
    const round_bf16_u = loadParamU32(&b, params, 24);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const round_bf16 = b.iNotEqual(round_bf16_u, b.constU32(0));
    const inv_h = b.fdiv(b.constF32(1.0), b.uToF(tf32, hidden));
    const d_v = b.declVar(tu32);

    // Pass 1: Compute per-slot inv_rms over all `hidden` elements for each slot s = 0..top_k-1
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp_s1 = b.loopBegin();
    const s1 = b.loadVar(s_v, tu32);
    b.loopCond(lp_s1, b.uLt(s1, top_k));

    const sf1 = b.uadd(b.umul(row, top_k), s1);
    const ey_row = b.addr2D(ey_base, sf1, hidden, b.constU32(0), 2);
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, b.constU32(0));
    const lp_sq = b.loopBegin();
    const bs = b.loadVar(d_v, tu32);
    b.loopCond(lp_sq, b.uLt(bs, hidden));
    const ds = b.uadd(bs, tid);
    const if_sq = b.ifBegin(b.uLt(ds, hidden));
    const yv = b.loadF32(b.addrF32(ey_row, ds));
    b.storeVar(sq_v, b.fma(yv, yv, b.loadVar(sq_v, tf32)));
    b.ifEnd(if_sq);
    b.subgroupBarrier();
    b.loopContinue(lp_sq);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_sq);

    const total_sq = emitLdsSum256(&b, b.loadVar(sq_v, tf32), sm_red, tid);
    const inv_rms = b.inverseSqrt(b.fma(total_sq, inv_h, eps));
    const if_t0 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    b.storeWorkgroup(sm_inv_rms, s1, inv_rms);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    b.loopContinue(lp_s1);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s1);

    // Pass 2: Normalize each expert output with expert_output_norm.scale[eid], round to BF16,
    // and accumulate weighted FP32 sum across top_k slots.
    const out_row = b.addr2D(out_base, row, hidden, b.constU32(0), 2);
    const norm_shift = b.select(tu32, b.iEqual(scale_dtype, b.constU32(0)), b.constU32(2), b.constU32(1));
    const norm_shift64 = b.u32ToU64(norm_shift);

    const acc_v = b.declVar(tf32);
    b.storeVar(d_v, b.constU32(0));
    const lp_d = b.loopBegin();
    const bd = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(bd, hidden));
    const d = b.uadd(bd, tid);
    const if_d = b.ifBegin(b.uLt(d, hidden));

    b.storeVar(acc_v, b.constF32(0.0));
    b.storeVar(s_v, b.constU32(0));
    const lp_s2 = b.loopBegin();
    const s2 = b.loadVar(s_v, tu32);
    b.loopCond(lp_s2, b.uLt(s2, top_k));

    const sf2 = b.uadd(b.umul(row, top_k), s2);
    const eid = b.loadU32(b.addrU32(top_ids_base, sf2));
    const if_ve = b.ifBegin(b.uLt(eid, num_experts));
    const wk = b.loadF32(b.addrF32(top_w_base, sf2));
    const ir = b.loadWorkgroup(sm_inv_rms, s2);
    const y_raw = b.loadF32(b.addr2D(ey_base, sf2, hidden, d, 2));
    const sc_row = b.addU64(scales_base, b.shl(tu64, b.mulU64(b.u32ToU64(eid), b.u32ToU64(hidden)), norm_shift64));
    const sc_w = emitLoadWeightDynamic(&b, sc_row, d, scale_dtype);
    const y_norm = emitBf16RoundF32(&b, b.fmul(b.fmul(y_raw, ir), sc_w));
    b.storeVar(acc_v, b.fma(wk, y_norm, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_ve);

    b.loopContinue(lp_s2);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s2);

    const sum_f32 = b.loadVar(acc_v, tf32);
    const out_val = b.select(tf32, round_bf16, emitBf16RoundF32(&b, sum_f32), sum_f32);
    b.storeF32(b.addrF32(out_row, d), out_val);
    b.ifEnd(if_d);
    b.subgroupBarrier();

    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_d);

    return try b.finish();
}
