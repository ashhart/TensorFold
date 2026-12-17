const std = @import("std");
const common = @import("kernels_dspark_common.zig");
const Builder = common.Builder;
const QK4_256_TILE_BYTES = common.QK4_256_TILE_BYTES;
const QK4_256_HEADER_BYTES = common.QK4_256_HEADER_BYTES;
const RANK = common.RANK;
const VEC_WG_SIZE = common.VEC_WG_SIZE;
const LOGITS_ROWS_PER_WG = common.LOGITS_ROWS_PER_WG;
const LOGITS_STAGE0_GROUPS = common.LOGITS_STAGE0_GROUPS;
const LOGIT_CAP_F32 = common.LOGIT_CAP_F32;
const REACH_EARLY_EXIT_THRESH_F32 = common.REACH_EARLY_EXIT_THRESH_F32;
const loopCondDontUnroll = common.loopCondDontUnroll;
const reduceWave32 = common.reduceWave32;
const emitSafeTanh = common.emitSafeTanh;
const sumV4 = common.sumV4;
const dotQ4WordOnly = common.dotQ4WordOnly;

const GroupMergeResult = struct {
    m: u32,
    l: u32,
    bv: u32,
    bi: u32,
};

fn emitMergeGroupStat(
    b: *Builder,
    am: u32,
    al: u32,
    abv: u32,
    abi: u32,
    bm: u32,
    bl: u32,
    bbv: u32,
    bbi: u32,
    sentinel: u32,
) GroupMergeResult {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const a_has = b.fGt(al, b.constF32(0.0));
    const b_has = b.fGt(bl, b.constF32(0.0));
    const both = b.logicalAnd(a_has, b_has);
    const max_ab = b.fMax(am, bm);
    const nm = b.select(tf32, both, max_ab, b.select(tf32, b_has, bm, am));
    const l_both = b.fadd(
        b.fmul(al, b.exp(b.fsub(am, max_ab))),
        b.fmul(bl, b.exp(b.fsub(bm, max_ab))),
    );
    const nl = b.select(tf32, both, l_both, b.select(tf32, b_has, bl, al));

    const b_valid = b.iNotEqual(bbi, sentinel);
    const a_empty = b.iEqual(abi, sentinel);
    const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bbv, abv), b.logicalAnd(b.fEq(bbv, abv), b.uLt(bbi, abi))));
    const b_wins = b.logicalAnd(b_valid, b_better);
    const nbv = b.select(tf32, b_wins, bbv, abv);
    const nbi = b.select(tu32, b_wins, bbi, abi);

    return .{ .m = nm, .l = nl, .bv = nbv, .bi = nbi };
}

// 12a. Persistent 320-WG register-pinned QK4_256 phi [V, 256] dot lambda [256] + beta + base_step + softcap(30)
pub fn buildDsparkLogitsArgmaxStage0(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, LOGITS_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const shared_lam = b.declareWorkgroupArray(tf32, RANK);
    const shared_m = b.declareWorkgroupArray(tf32, LOGITS_ROWS_PER_WG);
    const shared_l = b.declareWorkgroupArray(tf32, LOGITS_ROWS_PER_WG);
    const shared_v = b.declareWorkgroupArray(tf32, LOGITS_ROWS_PER_WG);
    const shared_id = b.declareWorkgroupArray(tu32, LOGITS_ROWS_PER_WG);

    const reach_base = b.loadSlot(5);
    const step = b.loadSlotU32Hi(6);

    const if_step = b.ifBegin(b.uGt(step, b.constU32(0)));
    const cur_reach = b.loadF32(reach_base);
    const reach_thresh = b.loadF32(b.addrF32(reach_base, b.constU32(1)));
    const if_skip = b.ifBegin(b.fLt(cur_reach, reach_thresh));
    b.ret();
    b.ifEnd(if_skip);
    b.ifEnd(if_step);

    const wg_x = b.workgroupIdX();
    const oob_wg = b.ifBegin(b.uGe(wg_x, b.constU32(LOGITS_STAGE0_GROUPS)));
    b.ret();
    b.ifEnd(oob_wg);

    const base_step_base = b.loadSlot(0);
    const phi_base = b.loadSlot(1);
    const beta_base = b.loadSlot(2);
    const lambda_base = b.loadSlot(3);
    const stats_buf_base = b.loadSlot(4);
    const vocab_count = b.loadSlotU32Lo(6);

    const lane = b.localIdX();
    const wy = b.localIdY();
    const tid = b.uadd(b.shl32(wy, b.constU32(5)), lane);

    // Cooperatively load lambda[0..255] once into LDS, then pin each lane's 8 floats and sum sx in VGPRs.
    b.storeWorkgroup(shared_lam, tid, b.loadF32(b.addrF32(lambda_base, tid)));
    b.workgroupBarrier();

    const k0 = b.shl32(lane, b.constU32(3));
    var x0_arr: [4]u32 = undefined;
    var x1_arr: [4]u32 = undefined;
    inline for (0..4) |ci| {
        const idx0 = if (ci == 0) k0 else b.uadd(k0, b.constU32(@intCast(ci)));
        const idx1 = b.uadd(k0, b.constU32(@intCast(ci + 4)));
        x0_arr[ci] = b.loadWorkgroup(shared_lam, idx0);
        x1_arr[ci] = b.loadWorkgroup(shared_lam, idx1);
    }
    const x0_v4 = b.compositeConstruct(tv4f32, &x0_arr);
    const x1_v4 = b.compositeConstruct(tv4f32, &x1_arr);
    const sx = b.fadd(sumV4(&b, x0_v4), sumV4(&b, x1_v4));

    const hdr_off = b.shl32(b.shr32(lane, b.constU32(3)), b.constU32(2));
    const pay_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(lane, b.constU32(2)));
    const v_stride_u32: u32 = LOGITS_STAGE0_GROUPS * LOGITS_ROWS_PER_WG;
    const v_stride = b.constU32(v_stride_u32);
    const tile_stride = b.constU64(@as(u64, v_stride_u32) * @as(u64, QK4_256_TILE_BYTES));
    const sentinel = b.constU32(0xFFFFFFFF);
    const neg_max = b.constF32(-3.4028234e38);
    const cap_c = b.constF32(LOGIT_CAP_F32);

    const v0 = b.uadd(b.shl32(wg_x, b.constU32(3)), wy);
    const v_var = b.declVarInit(tu32, v0);
    const tile_var = b.declVarInit(tu64, b.addrOff(phi_base, b.mulU64(b.u32ToU64(v0), b.constU64(QK4_256_TILE_BYTES))));
    const m_v = b.declVarInit(tf32, neg_max);
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const bv_v = b.declVarInit(tf32, neg_max);
    const bi_v = b.declVarInit(tu32, sentinel);

    const lp = b.loopBegin();
    const v = b.loadVar(v_var, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(v, vocab_count));

    const cur_tile = b.loadVar(tile_var, tu64);
    const sb = b.unpackF16Pair(b.loadU32(b.addrOffU32(cur_tile, hdr_off)));
    const word = b.loadU32(b.addrOffU32(cur_tile, pay_off));
    const dq = dotQ4WordOnly(&b, word, x0_v4, x1_v4, b.constF32(0.0));
    const lane_dot = b.fma(b.compositeExtract(tf32, sb, 0), dq, b.fmul(b.compositeExtract(tf32, sb, 1), sx));
    const dot_val = reduceWave32(&b, lane_dot);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const beta_val = b.loadF32(b.addrF32(beta_base, v));
    const base_val = b.loadF32(b.addrF32(base_step_base, v));
    const raw_logit = b.fadd(base_val, b.fadd(beta_val, dot_val));
    const capped = b.fmul(cap_c, emitSafeTanh(&b, b.fdiv(raw_logit, cap_c)));
    const raw_abs = b.and32(b.bitcast(tu32, raw_logit), b.constU32(0x7FFFFFFF));
    const not_nan = b.uLe(raw_abs, b.constU32(0x7F800000));
    const cap_fin = b.iNotEqual(b.and32(b.bitcast(tu32, capped), b.constU32(0x7F800000)), b.constU32(0x7F800000));
    const valid = b.logicalAnd(not_nan, cap_fin);

    const if_valid = b.ifBegin(valid);
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    const cur_bv = b.loadVar(bv_v, tf32);
    const cur_bi = b.loadVar(bi_v, tu32);

    const has_prev = b.fGt(cur_l, b.constF32(0.0));
    const new_m = b.select(tf32, has_prev, b.fMax(cur_m, capped), capped);
    const merged_l = b.fma(cur_l, b.exp(b.fsub(cur_m, new_m)), b.exp(b.fsub(capped, new_m)));
    const new_l = b.select(tf32, has_prev, merged_l, b.constF32(1.0));
    const b_empty = b.iEqual(cur_bi, sentinel);
    const c_wins = b.logicalOr(b_empty, b.logicalOr(b.fGt(capped, cur_bv), b.logicalAnd(b.fEq(capped, cur_bv), b.uLt(v, cur_bi))));

    b.storeVar(m_v, new_m);
    b.storeVar(l_v, new_l);
    b.storeVar(bv_v, b.select(tf32, c_wins, capped, cur_bv));
    b.storeVar(bi_v, b.select(tu32, c_wins, v, cur_bi));
    b.ifEnd(if_valid);
    b.ifEnd(if_l0);

    b.loopContinue(lp);
    b.storeVar(v_var, b.uadd(b.loadVar(v_var, tu32), v_stride));
    b.storeVar(tile_var, b.addU64(b.loadVar(tile_var, tu64), tile_stride));
    b.loopEnd(lp);

    const if_st = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.storeWorkgroup(shared_v, wy, b.loadVar(bv_v, tf32));
    b.storeWorkgroup(shared_id, wy, b.loadVar(bi_v, tu32));
    b.ifEnd(if_st);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    var gm = b.loadWorkgroup(shared_m, b.constU32(0));
    var gl = b.loadWorkgroup(shared_l, b.constU32(0));
    var gbv = b.loadWorkgroup(shared_v, b.constU32(0));
    var gbi = b.loadWorkgroup(shared_id, b.constU32(0));
    inline for (1..LOGITS_ROWS_PER_WG) |k| {
        const idx = b.constU32(@intCast(k));
        const merged = emitMergeGroupStat(
            &b,
            gm,
            gl,
            gbv,
            gbi,
            b.loadWorkgroup(shared_m, idx),
            b.loadWorkgroup(shared_l, idx),
            b.loadWorkgroup(shared_v, idx),
            b.loadWorkgroup(shared_id, idx),
            sentinel,
        );
        gm = merged.m;
        gl = merged.l;
        gbv = merged.bv;
        gbi = merged.bi;
    }

    const stat_v4 = b.compositeConstruct(tv4u32, &.{
        b.bitcast(tu32, gm),
        b.bitcast(tu32, gl),
        b.bitcast(tu32, gbv),
        gbi,
    });
    b.storeV4U32(b.addrV4(stats_buf_base, wg_x), stat_v4);
    b.ifEnd(if_t0);

    return try b.finish();
}

// 12b. Final single-WG online softmax + argmax reduction over Stage 0 16B stats -> writes held_u32[step + 1]
pub fn buildDsparkLogitsArgmaxStage1(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_m = b.declareWorkgroupArray(tf32, VEC_WG_SIZE);
    const shared_l = b.declareWorkgroupArray(tf32, VEC_WG_SIZE);
    const shared_v = b.declareWorkgroupArray(tf32, VEC_WG_SIZE);
    const shared_id = b.declareWorkgroupArray(tu32, VEC_WG_SIZE);

    const stats_buf_base = b.loadSlot(0);
    const held_base = b.loadSlot(1);
    const probs_base = b.loadSlot(2);
    const reach_base = b.loadSlot(3);
    const num_groups = b.loadSlotU32Lo(4);
    const step = b.loadSlotU32Hi(4);
    const hot_ids_base = b.loadSlot(5);

    const lid = b.localIdX();
    const cur_reach = b.loadF32(reach_base);
    const reach_thresh = b.loadF32(b.addrF32(reach_base, b.constU32(1)));
    const skip_cond = b.logicalAnd(
        b.uGt(step, b.constU32(0)),
        b.fLt(cur_reach, reach_thresh),
    );
    const if_skip = b.ifBegin(skip_cond);
    const if_skip_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    b.storeU32(b.addrU32(held_base, b.uadd(step, b.constU32(1))), b.constU32(0));
    b.storeF32(b.addrF32(probs_base, step), b.constF32(0.0));
    b.ifEnd(if_skip_t0);
    b.ret();
    b.ifEnd(if_skip);
    const neg_max = b.constF32(-3.4028234e38);
    const sentinel = b.constU32(0xFFFFFFFF);
    const m_v = b.declVarInit(tf32, neg_max);
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const best_v = b.declVarInit(tf32, neg_max);
    const best_i = b.declVarInit(tu32, sentinel);
    const g_v = b.declVarInit(tu32, lid);

    const lp = b.loopBegin();
    const g = b.loadVar(g_v, tu32);
    b.loopCond(lp, b.uLt(g, num_groups));
    const st = b.loadV4U32(b.addrV4(stats_buf_base, g));
    const gm = b.bitcast(tf32, b.compositeExtract(tu32, st, 0));
    const gl = b.bitcast(tf32, b.compositeExtract(tu32, st, 1));
    const gbv = b.bitcast(tf32, b.compositeExtract(tu32, st, 2));
    const gbi = b.compositeExtract(tu32, st, 3);
    const merged = emitMergeGroupStat(
        &b,
        b.loadVar(m_v, tf32),
        b.loadVar(l_v, tf32),
        b.loadVar(best_v, tf32),
        b.loadVar(best_i, tu32),
        gm,
        gl,
        gbv,
        gbi,
        sentinel,
    );
    b.storeVar(m_v, merged.m);
    b.storeVar(l_v, merged.l);
    b.storeVar(best_v, merged.bv);
    b.storeVar(best_i, merged.bi);
    b.loopContinue(lp);
    b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp);

    b.storeWorkgroup(shared_m, lid, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, lid, b.loadVar(l_v, tf32));
    b.storeWorkgroup(shared_v, lid, b.loadVar(best_v, tf32));
    b.storeWorkgroup(shared_id, lid, b.loadVar(best_i, tu32));
    b.workgroupBarrier();

    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const other = b.uadd(lid, b.constU32(stride));
        const res = emitMergeGroupStat(
            &b,
            b.loadWorkgroup(shared_m, lid),
            b.loadWorkgroup(shared_l, lid),
            b.loadWorkgroup(shared_v, lid),
            b.loadWorkgroup(shared_id, lid),
            b.loadWorkgroup(shared_m, other),
            b.loadWorkgroup(shared_l, other),
            b.loadWorkgroup(shared_v, other),
            b.loadWorkgroup(shared_id, other),
            sentinel,
        );
        b.storeWorkgroup(shared_m, lid, res.m);
        b.storeWorkgroup(shared_l, lid, res.l);
        b.storeWorkgroup(shared_v, lid, res.bv);
        b.storeWorkgroup(shared_id, lid, res.bi);
        b.ifEnd(if_red);
        b.workgroupBarrier();
    }

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const fm = b.loadWorkgroup(shared_m, b.constU32(0));
    const fl = b.loadWorkgroup(shared_l, b.constU32(0));
    const fbv = b.loadWorkgroup(shared_v, b.constU32(0));
    const winner = b.loadWorkgroup(shared_id, b.constU32(0));
    const has_winner = b.iNotEqual(winner, sentinel);
    const final_id = b.select(tu32, has_winner, winner, b.constU32(0));
    const mapped_var = b.declVarInit(tu32, final_id);
    const if_map = b.ifBegin(b.logicalAnd(has_winner, b.iNotEqual(hot_ids_base, b.constU64(0))));
    b.storeVar(mapped_var, b.loadU32(b.addrU32(hot_ids_base, final_id)));
    b.ifEnd(if_map);
    b.storeU32(b.addrU32(held_base, b.uadd(step, b.constU32(1))), b.loadVar(mapped_var, tu32));

    const prob_ok = b.logicalAnd(has_winner, b.fGt(fl, b.constF32(0.0)));
    const safe_l = b.select(tf32, prob_ok, fl, b.constF32(1.0));
    const raw_prob = b.fdiv(b.exp(b.fsub(fbv, fm)), safe_l);
    const clamped_prob = b.fClamp(raw_prob, b.constF32(0.0), b.constF32(1.0));
    const prob_out = b.select(tf32, prob_ok, clamped_prob, b.constF32(0.0));
    b.storeF32(b.addrF32(probs_base, step), prob_out);
    const prev_reach = b.select(tf32, b.iEqual(step, b.constU32(0)), b.constF32(1.0), cur_reach);
    b.storeF32(reach_base, b.fmul(prev_reach, prob_out));
    b.ifEnd(if_t0);

    return try b.finish();
}

// 13. Zero-upload draft prep: zeroes state_f32[0..255], writes anchor_tok into tok_id_u32[0] and held_u32[0]
pub fn buildDsparkPrepDraft(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, RANK, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const tok_id_base = b.loadSlot(0);
    const held_base = b.loadSlot(1);
    const state_base = b.loadSlot(2);
    const reach_base = b.loadSlot(3);
    const anchor_tok = b.loadSlotU32Lo(4);
    const thresh_bits = b.loadSlotU32Hi(4);

    const lid = b.localIdX();
    b.storeF32(b.addrF32(state_base, lid), b.constF32(0.0));

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    b.storeU32(tok_id_base, anchor_tok);
    b.storeU32(held_base, anchor_tok);
    b.storeF32(reach_base, b.constF32(1.0));
    const dyn_thresh = b.select(
        tf32,
        b.iNotEqual(thresh_bits, b.constU32(0)),
        b.bitcast(tf32, thresh_bits),
        b.constF32(REACH_EARLY_EXIT_THRESH_F32),
    );
    b.storeF32(b.addrF32(reach_base, b.constU32(1)), dyn_thresh);
    b.ifEnd(if_t0);

    return try b.finish();
}
