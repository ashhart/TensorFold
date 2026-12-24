//! Ergo router shader emission.
const std = @import("std");
const spv = @import("spv.zig");
const Builder = spv.Builder;
const common = @import("kernels_ergo_common.zig");
const router_score = @import("router_score.zig");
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

pub fn spvErgoSigmoidTopkRouter(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sm_prob = b.declareWorkgroupArray(tf32, MAX_ROUTER_EXPERTS);
    const sm_sel = b.declareWorkgroupArray(tf32, MAX_ROUTER_EXPERTS);
    const sm_top_p = b.declareWorkgroupArray(tf32, MAX_ROUTER_TOPK);

    const logits_base = b.loadSlot(0);
    const bias_base = b.loadSlot(1);
    const top_ids_base = b.loadSlot(2);
    const top_w_base = b.loadSlot(3);
    const params = b.loadSlot(4);

    const num_experts = loadParamU32(&b, params, 0);
    const top_k = loadParamU32(&b, params, 4);
    const rows = loadParamU32(&b, params, 8);
    const bias_dtype = loadParamU32(&b, params, 12);
    const routed_scale = loadParamF32(&b, params, 16);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const logits_row = b.addr2D(logits_base, row, num_experts, b.constU32(0), 2);
    const has_bias = b.iNotEqual(bias_base, b.constU64(0));

    // Step 1: Compute probs[e] = sigmoid(logits[e]) and sel[e] = probs[e] + bias[e]
    const e_v = b.declVarInit(tu32, b.constU32(0));
    const lp_p = b.loopBegin();
    const be = b.loadVar(e_v, tu32);
    b.loopCond(lp_p, b.uLt(be, num_experts));
    const e = b.uadd(be, tid);
    const if_e = b.ifBegin(b.uLt(e, num_experts));
    const lg = b.loadF32(b.addrF32(logits_row, e));
    // Clamp -lg to [-88, 88] for overflow-free exp
    const neg_lg = b.fClamp(b.fneg(lg), b.constF32(-88.0), b.constF32(88.0));
    const sig = b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(neg_lg)));
    // The clamp may turn a NaN into a bound, and the row's weights must show it.
    const prob = b.select(tf32, router_score.emitIsNan(&b, lg), lg, sig);
    b.storeWorkgroup(sm_prob, e, prob);

    const sel_v = b.declVarInit(tf32, prob);
    const if_b = b.ifBegin(has_bias);
    const bv = emitLoadWeightDynamic(&b, bias_base, e, bias_dtype);
    b.storeVar(sel_v, b.fadd(prob, bv));
    b.ifEnd(if_b);
    b.storeWorkgroup(sm_sel, e, router_score.emitRouterScore(&b, b.loadVar(sel_v, tf32)));
    b.ifEnd(if_e);
    b.subgroupBarrier();

    b.loopContinue(lp_p);
    b.storeVar(e_v, b.uadd(b.loadVar(e_v, tu32), b.constU32(WG_SIZE)));
    b.loopEnd(lp_p);
    b.workgroupBarrier();

    // Step 2: Thread 0 extracts deterministic top-k by sel_scores, normalizes probs[top_ids] * routed_scale
    const if_t0 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    const ids_row = b.addr2D(top_ids_base, row, top_k, b.constU32(0), 2);
    const w_row = b.addr2D(top_w_base, row, top_k, b.constU32(0), 2);

    const sum_p_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const ki = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(ki, top_k));

    const best_s_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const best_i_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_j = b.loopBegin();
    const ji = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(ji, num_experts));
    const sc = b.loadWorkgroup(sm_sel, ji);
    // Strict > ensures smaller index wins exact ties deterministically
    const if_gt = b.ifBegin(b.fGt(sc, b.loadVar(best_s_v, tf32)));
    b.storeVar(best_s_v, sc);
    b.storeVar(best_i_v, ji);
    b.ifEnd(if_gt);
    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);

    const best_e = b.loadVar(best_i_v, tu32);
    b.storeWorkgroup(sm_sel, best_e, b.constF32(-3.4028234e38));
    b.storeU32(b.addrU32(ids_row, ki), best_e);
    const bp = b.loadWorkgroup(sm_prob, best_e);
    b.storeWorkgroup(sm_top_p, ki, bp);
    b.storeVar(sum_p_v, b.fadd(b.loadVar(sum_p_v, tf32), bp));

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    const sum_p = b.loadVar(sum_p_v, tf32);
    const denom = b.fadd(sum_p, b.constF32(1.0e-20));

    b.storeVar(k_v, b.constU32(0));
    const lp_w = b.loopBegin();
    const kw = b.loadVar(k_v, tu32);
    b.loopCond(lp_w, b.uLt(kw, top_k));
    const normalized = b.fdiv(b.loadWorkgroup(sm_top_p, kw), denom);
    const wk = b.fmul(normalized, routed_scale);
    b.storeF32(b.addrF32(w_row, kw), emitBf16RoundF32(&b, wk));
    b.loopContinue(lp_w);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_w);

    b.ifEnd(if_t0);

    return try b.finish();
}
