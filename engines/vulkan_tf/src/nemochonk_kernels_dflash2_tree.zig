//! NemoChonk Tree-DFlash2 SPIR-V Compute Kernels:
//!   - `buildDf2GatherTaps`: GPU v4u32 gather of winning-path target taps `[prev_path[j]] -> tap_gather[j]`
//!   - `buildDf2TreeWalk`:   32-wave parallel best-first CandidateSelector tree builder (root_branch=8, deep_branch=4,
//!                           max_nodes=15, min_prob=0.01, ZERO extra drafter forward passes, parent-closed cum_p-monotone!)
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

pub const Df2TreeWalkParams = extern struct {
    slots: u32,
    rank: u32,
    top: u32,
    vocab: u32,
    max_nodes: u32,
    root_branch: u32,
    deep_branch: u32,
    _pad: u32 = 0,
    softcap: f32,
    inv_t: f32,
    min_prob: f32,
    _pad2: f32 = 0.0,
};

fn loadP32(b: *Builder, p: u32, idx: u32) u32 {
    return b.loadU32(b.addrU32(p, b.constU32(idx)));
}

fn loadPF32(b: *Builder, p: u32, idx: u32) u32 {
    return b.loadF32(b.addrF32(p, b.constU32(idx)));
}

/// GPU 128-bit v4u32 gather of winning-path target taps: `dst[r, :] = src[idx[r], :]`.
/// Slots: 0=src(bf16[max_rows, tap_width]), 1=idx(u32[rows]), 2=dst(bf16[rows, tap_width]), 3=(rows, tap_width).
/// Grid: (ceil(tap_width/8 / 64), rows, 1), Local: (64, 1, 1).
pub fn buildDf2GatherTaps(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();
    const src = b.loadSlot(0);
    const idx = b.loadSlot(1);
    const dst = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const width = b.loadSlotU32Hi(3);

    const d8 = b.globalIdX();
    const r = b.workgroupIdY();
    const w8 = b.shr32(width, b.constU32(3));
    const oob = b.ifBegin(b.logicalOr(b.uGe(d8, w8), b.uGe(r, rows)));
    b.ret();
    b.ifEnd(oob);

    const src_r = b.loadU32(b.addrU32(idx, r));
    const val = b.loadV4U32(b.addr2D(src, src_r, w8, d8, 4));
    b.storeV4U32(b.addr2D(dst, r, w8, d8, 4), val);
    return try b.finish();
}

/// 32-wave parallel best-first CandidateSelector tree builder (1024 threads = 32 wave32s, 1 WG).
/// Expands parent-closed, cum_p-monotone tree from single-block outputs (UV, UI, H, A, B):
///   - seq[0] = pending root token (input), seq[1..1+emitted] = draft tokens (output)
///   - probs_out[0..emitted-1] = cumulative probabilities cum_p (output)
///   - parents_out[0..emitted-1] = parent draft index (0xFFFFFFFF for root children), parents_out[15] = emitted!
/// Slots: 0=UV(f32[slots,top]), 1=UI(u32[slots,top]), 2=H(bf16[slots,rank]), 3=A(bf16[vocab,rank]),
///        4=B(bf16[vocab,rank]), 5=seq(u32[16]), 6=probs_out(f32[15]), 7=parents_out(u32[16]), 8=params.
/// Grid: (1, 1, 1), Local: (32, 32, 1).
pub fn buildDf2TreeWalk(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 32, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const FMAX: u32 = 64;
    const ah = b.declareWorkgroupArray(tf32, 256);
    const cscore = b.declareWorkgroupArray(tf32, 32);
    const cprob = b.declareWorkgroupArray(tf32, 32);
    const f_cp = b.declareWorkgroupArray(tf32, FMAX);
    const f_tok = b.declareWorkgroupArray(tu32, FMAX);
    const f_par = b.declareWorkgroupArray(tu32, FMAX);
    const f_dep = b.declareWorkgroupArray(tu32, FMAX);
    const f_used = b.declareWorkgroupArray(tu32, FMAX);
    // Scalar state in LDS: [0]=f_len, [1]=emitted, [2]=exp_tok, [3]=exp_idx(u32, 0xFFFFFFFF=-1), [4]=exp_slot, [5]=done
    const st_u = b.declareWorkgroupArray(tu32, 6);
    const exp_cp_sh = b.declareWorkgroupArray(tf32, 1);

    const uv_ptr = b.loadSlot(0);
    const ui_ptr = b.loadSlot(1);
    const h_ptr = b.loadSlot(2);
    const a_ptr = b.loadSlot(3);
    const b_ptr = b.loadSlot(4);
    const seq_ptr = b.loadSlot(5);
    const probs_ptr = b.loadSlot(6);
    const par_ptr = b.loadSlot(7);
    const p = b.loadSlot(8);

    const slots = loadP32(&b, p, 0);
    const rank = loadP32(&b, p, 1);
    const top = loadP32(&b, p, 2);
    const vocab = loadP32(&b, p, 3);
    const max_nodes = loadP32(&b, p, 4);
    const root_branch = loadP32(&b, p, 5);
    const deep_branch = loadP32(&b, p, 6);
    const softcap = loadPF32(&b, p, 8);
    const inv_t = loadPF32(&b, p, 9);
    const min_prob = loadPF32(&b, p, 10);

    const lane = b.localIdX();
    const sg = b.localIdY();
    const tid = b.uadd(b.shl32(sg, b.constU32(5)), lane);
    const neg_inf = b.constF32(-std.math.inf(f32));
    const pos_inf = b.constF32(std.math.inf(f32));
    const root_par = b.constU32(0xFFFFFFFF);
    const zero_u = b.constU32(0);
    const one_u = b.constU32(1);

    const if_t0_i = b.ifBegin(b.iEqual(tid, zero_u));
    const init_tok = b.loadU32(b.addrU32(seq_ptr, zero_u));
    b.storeWorkgroup(st_u, zero_u, zero_u); // f_len = 0
    b.storeWorkgroup(st_u, one_u, zero_u); // emitted = 0
    b.storeWorkgroup(st_u, b.constU32(2), init_tok); // exp_tok = seq[0]
    b.storeWorkgroup(st_u, b.constU32(3), root_par); // exp_idx = -1
    b.storeWorkgroup(st_u, b.constU32(4), zero_u); // exp_slot = 0
    const bad_init = b.logicalOr(b.uGe(init_tok, vocab), b.logicalOr(b.iEqual(max_nodes, zero_u), b.iEqual(slots, zero_u)));
    b.storeWorkgroup(st_u, b.constU32(5), b.select(tu32, bad_init, one_u, zero_u));
    b.storeWorkgroup(exp_cp_sh, zero_u, b.constF32(1.0));
    b.ifEnd(if_t0_i);

    const if_fu = b.ifBegin(b.uLt(tid, b.constU32(FMAX)));
    b.storeWorkgroup(f_used, tid, zero_u);
    b.ifEnd(if_fu);
    b.workgroupBarrier();

    const max_n = b.uMin(tu32, max_nodes, b.constU32(15));
    const step_v = b.declVarInit(tu32, zero_u);
    const lp_step = b.loopBegin();
    const step = b.loadVar(step_v, tu32);
    nc.loopCondDontUnroll(&b, lp_step, b.uLt(step, max_n));

    const not_done = b.iEqual(b.loadWorkgroup(st_u, b.constU32(5)), zero_u);
    const if_nd = b.ifBegin(not_done);

    const exp_tok = b.loadWorkgroup(st_u, b.constU32(2));
    const exp_idx = b.loadWorkgroup(st_u, b.constU32(3));
    const exp_slot = b.loadWorkgroup(st_u, b.constU32(4));
    const exp_cp = b.loadWorkgroup(exp_cp_sh, zero_u);
    const can_exp = b.logicalAnd(b.uLt(exp_tok, vocab), b.uLt(exp_slot, slots));

    const if_exp = b.ifBegin(can_exp);
    // 1. Precompute ah[0..rank-1] = bf16(A[exp_tok, t] * H[exp_slot, t])
    const if_ah = b.ifBegin(b.uLt(tid, rank));
    const av = b.loadBf16AsF32(b.addr2D(a_ptr, exp_tok, rank, tid, 1));
    const hv = b.loadBf16AsF32(b.addr2D(h_ptr, exp_slot, rank, tid, 1));
    b.storeWorkgroup(ah, tid, nc.emitRoundBf16(&b, b.fmul(av, hv)));
    b.ifEnd(if_ah);
    b.workgroupBarrier();

    // 2. 32 waves evaluate all Top-32 candidates in parallel
    const if_cand = b.ifBegin(b.uLt(sg, top));
    const cand = b.loadU32(b.addr2D(ui_ptr, exp_slot, top, sg, 2));
    const ok_c = b.uLt(cand, vocab);
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_dot = b.ifBegin(ok_c);
    const br = b.addr2D(b_ptr, cand, rank, zero_u, 1);
    const off8 = b.shl32(lane, b.constU32(3));
    const bv8 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrU16(br, off8)));
    var dot_l = b.constF32(0.0);
    inline for (0..8) |j| dot_l = b.fma(b.loadWorkgroup(ah, b.uadd(off8, b.constU32(j))), bv8[j], dot_l);
    b.storeVar(acc_v, dot_l);
    b.ifEnd(if_dot);
    const pair = nc.reduceWave32Sum(&b, b.loadVar(acc_v, tf32));

    const if_l0 = b.ifBegin(b.iEqual(lane, zero_u));
    const sc_v = b.declVarInit(tf32, neg_inf);
    const if_sc = b.ifBegin(ok_c);
    const uval = b.loadF32(b.addr2D(uv_ptr, exp_slot, top, sg, 2));
    const sv0 = nc.emitRoundBf16(&b, b.fadd(uval, nc.emitRoundBf16(&b, pair)));
    b.storeVar(sc_v, sv0);
    const if_cap = b.ifBegin(b.fGt(softcap, b.constF32(0.0)));
    b.storeVar(sc_v, b.fmul(softcap, b.tanh(b.fdiv(sv0, softcap))));
    b.ifEnd(if_cap);
    b.ifEnd(if_sc);
    const s_raw = b.loadVar(sc_v, tf32);
    const s_fin = b.fLt(b.fAbs(s_raw), pos_inf);
    b.storeWorkgroup(cscore, sg, b.select(tf32, s_fin, s_raw, neg_inf));
    b.ifEnd(if_l0);
    b.ifEnd(if_cand);
    b.workgroupBarrier();

    // 3. Wave 0 computes exact softmax probs cprob[0..top-1]
    const if_sg0 = b.ifBegin(b.iEqual(sg, zero_u));
    const in_top = b.uLt(lane, top);
    const my_s = b.select(tf32, in_top, b.loadWorkgroup(cscore, lane), neg_inf);
    const best_s = nc.reduceWave32Max(&b, my_s);
    const ok_p = b.logicalAnd(in_top, b.logicalAnd(b.fLt(b.fAbs(my_s), pos_inf), b.fLt(b.fAbs(best_s), pos_inf)));
    const p_num = b.select(tf32, ok_p, b.exp(b.fmul(b.fsub(my_s, best_s), inv_t)), b.constF32(0.0));
    const p_den = nc.reduceWave32Sum(&b, p_num);
    const if_lt = b.ifBegin(in_top);
    const pr = b.select(tf32, b.logicalAnd(ok_p, b.fGt(p_den, b.constF32(0.0))), b.fdiv(p_num, p_den), b.constF32(0.0));
    b.storeWorkgroup(cprob, lane, pr);
    b.ifEnd(if_lt);
    b.ifEnd(if_sg0);
    b.workgroupBarrier();

    // 4. Thread 0 inserts top bcap (root=8, deep=4) candidates into 64-slot frontier
    const if_t0_ins = b.ifBegin(b.iEqual(tid, zero_u));
    const bcap = b.uMin(tu32, b.select(tu32, b.iEqual(exp_idx, root_par), root_branch, deep_branch), top);
    const pmask_v = b.declVarInit(tu32, zero_u);
    const stop_rk = b.declVarInit(tu32, zero_u);
    const rk_v = b.declVarInit(tu32, zero_u);
    const lp_rk = b.loopBegin();
    const rk = b.loadVar(rk_v, tu32);
    nc.loopCondDontUnroll(&b, lp_rk, b.logicalAnd(b.uLt(rk, bcap), b.iEqual(b.loadVar(stop_rk, tu32), zero_u)));

    const bp_v = b.declVarInit(tf32, b.constF32(-1.0));
    const bc_v = b.declVarInit(tu32, b.constU32(32));
    const ci_v = b.declVarInit(tu32, zero_u);
    const pmask = b.loadVar(pmask_v, tu32);
    const lp_c = b.loopBegin();
    const ci = b.loadVar(ci_v, tu32);
    nc.loopCondDontUnroll(&b, lp_c, b.uLt(ci, top));
    const not_pk = b.iEqual(b.and32(pmask, b.shl32(one_u, ci)), zero_u);
    const if_np = b.ifBegin(not_pk);
    const pc = b.loadWorkgroup(cprob, ci);
    const ctok = b.loadU32(b.addr2D(ui_ptr, exp_slot, top, ci, 2));
    const better_c = b.logicalAnd(b.fGt(pc, b.loadVar(bp_v, tf32)), b.uLt(ctok, vocab));
    b.storeVar(bp_v, b.select(tf32, better_c, pc, b.loadVar(bp_v, tf32)));
    b.storeVar(bc_v, b.select(tu32, better_c, ci, b.loadVar(bc_v, tu32)));
    b.ifEnd(if_np);
    b.loopContinue(lp_c);
    b.storeVar(ci_v, b.uadd(ci, one_u));
    b.loopEnd(lp_c);

    const best_c = b.loadVar(bc_v, tu32);
    const best_p = b.loadVar(bp_v, tf32);
    const ok_pick = b.logicalAnd(b.uLt(best_c, top), b.fGt(best_p, b.constF32(0.0)));
    var if_okp = b.ifBegin(ok_pick);
    b.storeVar(pmask_v, b.or32(pmask, b.shl32(one_u, best_c)));
    const cp = b.fmul(exp_cp, best_p);
    const fl_cur = b.loadWorkgroup(st_u, zero_u);
    const em_cur = b.loadWorkgroup(st_u, one_u);
    const is_first = b.logicalAnd(b.iEqual(em_cur, zero_u), b.logicalAnd(b.iEqual(fl_cur, zero_u), b.iEqual(rk, zero_u)));
    var if_keep = b.ifBegin(b.logicalOr(b.fGe(cp, min_prob), is_first));

    // Find free slot in frontier [0..f_len), or grow f_len < FMAX, or evict worst < cp
    const ins_v = b.declVarInit(tu32, b.constU32(FMAX));
    const j_v = b.declVarInit(tu32, zero_u);
    const lp_j1 = b.loopBegin();
    const j1 = b.loadVar(j_v, tu32);
    nc.loopCondDontUnroll(&b, lp_j1, b.logicalAnd(b.uLt(j1, fl_cur), b.iEqual(b.loadVar(ins_v, tu32), b.constU32(FMAX))));
    const if_fr = b.ifBegin(b.iEqual(b.loadWorkgroup(f_used, j1), zero_u));
    b.storeVar(ins_v, j1);
    b.ifEnd(if_fr);
    b.loopContinue(lp_j1);
    b.storeVar(j_v, b.uadd(j1, one_u));
    b.loopEnd(lp_j1);

    const if_grow = b.ifBegin(b.logicalAnd(b.iEqual(b.loadVar(ins_v, tu32), b.constU32(FMAX)), b.uLt(fl_cur, b.constU32(FMAX))));
    b.storeVar(ins_v, fl_cur);
    b.storeWorkgroup(st_u, zero_u, b.uadd(fl_cur, one_u));
    b.ifEnd(if_grow);

    const if_ev = b.ifBegin(b.iEqual(b.loadVar(ins_v, tu32), b.constU32(FMAX)));
    const wp_v = b.declVarInit(tf32, cp);
    b.storeVar(j_v, zero_u);
    const lp_j2 = b.loopBegin();
    const j2 = b.loadVar(j_v, tu32);
    nc.loopCondDontUnroll(&b, lp_j2, b.uLt(j2, b.constU32(FMAX)));
    const if_u2 = b.ifBegin(b.iNotEqual(b.loadWorkgroup(f_used, j2), zero_u));
    const fcp2 = b.loadWorkgroup(f_cp, j2);
    const wors = b.fLt(fcp2, b.loadVar(wp_v, tf32));
    b.storeVar(wp_v, b.select(tf32, wors, fcp2, b.loadVar(wp_v, tf32)));
    b.storeVar(ins_v, b.select(tu32, wors, j2, b.loadVar(ins_v, tu32)));
    b.ifEnd(if_u2);
    b.loopContinue(lp_j2);
    b.storeVar(j_v, b.uadd(j2, one_u));
    b.loopEnd(lp_j2);
    b.ifEnd(if_ev);

    const ins = b.loadVar(ins_v, tu32);
    const if_wr = b.ifBegin(b.uLt(ins, b.constU32(FMAX)));
    b.storeWorkgroup(f_tok, ins, b.loadU32(b.addr2D(ui_ptr, exp_slot, top, best_c, 2)));
    b.storeWorkgroup(f_par, ins, exp_idx);
    b.storeWorkgroup(f_dep, ins, exp_slot);
    b.storeWorkgroup(f_cp, ins, cp);
    b.storeWorkgroup(f_used, ins, one_u);
    b.ifEnd(if_wr);

    b.elseBegin(&if_keep);
    b.storeVar(stop_rk, one_u);
    b.ifEnd(if_keep);
    b.elseBegin(&if_okp);
    b.storeVar(stop_rk, one_u);
    b.ifEnd(if_okp);

    b.loopContinue(lp_rk);
    b.storeVar(rk_v, b.uadd(rk, one_u));
    b.loopEnd(lp_rk);
    b.ifEnd(if_t0_ins);
    b.workgroupBarrier();
    b.ifEnd(if_exp);

    // 5. Thread 0 pops highest cum_p (tie-break shallowest depth) from frontier and emits node m
    const if_t0_pop = b.ifBegin(b.iEqual(tid, zero_u));
    const fl_pop = b.loadWorkgroup(st_u, zero_u);
    const bj_v = b.declVarInit(tu32, b.constU32(FMAX));
    const bcp_v = b.declVarInit(tf32, b.constF32(-1.0));
    const bdep_v = b.declVarInit(tu32, b.constU32(99));
    const jp_v = b.declVarInit(tu32, zero_u);
    const lp_pop = b.loopBegin();
    const jp = b.loadVar(jp_v, tu32);
    nc.loopCondDontUnroll(&b, lp_pop, b.uLt(jp, fl_pop));
    const if_up = b.ifBegin(b.iNotEqual(b.loadWorkgroup(f_used, jp), zero_u));
    const cp_p = b.loadWorkgroup(f_cp, jp);
    const dep_p = b.loadWorkgroup(f_dep, jp);
    const cur_bcp = b.loadVar(bcp_v, tf32);
    const bet_p = b.logicalOr(b.fGt(cp_p, cur_bcp), b.logicalAnd(b.fEq(cp_p, cur_bcp), b.uLt(dep_p, b.loadVar(bdep_v, tu32))));
    b.storeVar(bcp_v, b.select(tf32, bet_p, cp_p, cur_bcp));
    b.storeVar(bdep_v, b.select(tu32, bet_p, dep_p, b.loadVar(bdep_v, tu32)));
    b.storeVar(bj_v, b.select(tu32, bet_p, jp, b.loadVar(bj_v, tu32)));
    b.ifEnd(if_up);
    b.loopContinue(lp_pop);
    b.storeVar(jp_v, b.uadd(jp, one_u));
    b.loopEnd(lp_pop);

    const best_j = b.loadVar(bj_v, tu32);
    var if_has = b.ifBegin(b.uLt(best_j, b.constU32(FMAX)));
    b.storeWorkgroup(f_used, best_j, zero_u);
    const m = b.loadWorkgroup(st_u, one_u);
    const tok_m = b.loadWorkgroup(f_tok, best_j);
    const par_m = b.loadWorkgroup(f_par, best_j);
    const cp_m = b.loadWorkgroup(f_cp, best_j);
    const dep_m = b.loadWorkgroup(f_dep, best_j);
    b.storeU32(b.addrU32(seq_ptr, b.uadd(one_u, m)), tok_m);
    b.storeU32(b.addrU32(par_ptr, m), par_m);
    b.storeF32(b.addrF32(probs_ptr, m), cp_m);
    b.storeWorkgroup(st_u, one_u, b.uadd(m, one_u));
    b.storeWorkgroup(st_u, b.constU32(2), tok_m);
    b.storeWorkgroup(st_u, b.constU32(3), m);
    b.storeWorkgroup(st_u, b.constU32(4), b.uadd(dep_m, one_u));
    b.storeWorkgroup(exp_cp_sh, zero_u, cp_m);
    b.elseBegin(&if_has);
    b.storeWorkgroup(st_u, b.constU32(5), one_u);
    b.ifEnd(if_has);
    b.ifEnd(if_t0_pop);
    b.workgroupBarrier();

    b.ifEnd(if_nd);
    b.loopContinue(lp_step);
    b.storeVar(step_v, b.uadd(step, one_u));
    b.loopEnd(lp_step);

    const if_t0_end = b.ifBegin(b.iEqual(tid, zero_u));
    b.storeU32(b.addrU32(par_ptr, b.constU32(15)), b.loadWorkgroup(st_u, one_u));
    b.ifEnd(if_t0_end);
    return try b.finish();
}
