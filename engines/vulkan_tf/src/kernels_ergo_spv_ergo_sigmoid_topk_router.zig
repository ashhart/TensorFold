//! kernels ergo implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_ergo.zig");
const Builder = module_owner.Builder;
const ERGO_RELU2_FLAG_ROUND_BF16 = module_owner.ERGO_RELU2_FLAG_ROUND_BF16;
const MAX_ROUTER_EXPERTS = module_owner.MAX_ROUTER_EXPERTS;
const MAX_ROUTER_TOPK = module_owner.MAX_ROUTER_TOPK;
const WG_SIZE = module_owner.WG_SIZE;
const emitBf16RoundF32 = module_owner.emitBf16RoundF32;
const emitLdsSum256 = module_owner.emitLdsSum256;
const emitLoadWeightDynamic = module_owner.emitLoadWeightDynamic;
const loadParamF32 = module_owner.loadParamF32;
const loadParamU32 = module_owner.loadParamU32;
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
    const prob = b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(neg_lg)));
    b.storeWorkgroup(sm_prob, e, prob);
    const sel_v = b.declVarInit(tf32, prob);
    const if_b = b.ifBegin(has_bias);
    const bv = emitLoadWeightDynamic(&b, bias_base, e, bias_dtype);
    b.storeVar(sel_v, b.fadd(prob, bv));
    b.ifEnd(if_b);
    b.storeWorkgroup(sm_sel, e, b.loadVar(sel_v, tf32));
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
    const scale_mult = b.select(
        tf32,
        b.fGt(sum_p, b.constF32(1.0e-20)),
        b.fdiv(routed_scale, sum_p),
        b.constF32(0.0),
    );
    b.storeVar(k_v, b.constU32(0));
    const lp_w = b.loopBegin();
    const kw = b.loadVar(k_v, tu32);
    b.loopCond(lp_w, b.uLt(kw, top_k));
    const wk = b.fmul(b.loadWorkgroup(sm_top_p, kw), scale_mult);
    b.storeF32(b.addrF32(w_row, kw), wk);
    b.loopContinue(lp_w);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_w);
    b.ifEnd(if_t0);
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

pub fn verifyErgoSpirv(words: []const u32, expected_lx: u32) !void {
    try std.testing.expect(words.len >= 5);
    try std.testing.expectEqual(spv.MAGIC, words[0]);
    try std.testing.expectEqual(spv.VERSION_1_5, words[1]);
    try std.testing.expect(words[3] > 1);
    try spv.validateModule(words);
    var saw_lx = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        try std.testing.expect(wc >= 1 and pos + wc <= words.len);
        if (op == spv.Op.execution_mode and wc == 6 and words[pos + 2] == spv.ExecutionMode.local_size) {
            if (words[pos + 3] == expected_lx and words[pos + 4] == 1 and words[pos + 5] == 1) saw_lx = true;
        }
        pos += wc;
    }
    try std.testing.expect(saw_lx);
}
