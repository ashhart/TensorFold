const std = @import("std");
const common = @import("kernels_dspark_common.zig");
const Builder = common.Builder;
const HIDDEN_SIZE = common.HIDDEN_SIZE;
const KV_DIM = common.KV_DIM;
const NUM_HEADS = common.NUM_HEADS;
const NUM_KV_HEADS = common.NUM_KV_HEADS;
const HEAD_DIM = common.HEAD_DIM;
const INTER_SIZE = common.INTER_SIZE;
const BLOCK_ROWS = common.BLOCK_ROWS;
const RANK = common.RANK;
const RNN_WIDTH = common.RNN_WIDTH;
const SWA_WINDOW = common.SWA_WINDOW;
const MAX_DRAFT_DEPTH = common.MAX_DRAFT_DEPTH;
const VEC_WG_SIZE = common.VEC_WG_SIZE;
const RECURRENT_GROUPS = common.RECURRENT_GROUPS;
const ATTN_FLAG_LOCAL = common.ATTN_FLAG_LOCAL;
const ATTN_FLAG_OUT_F16 = common.ATTN_FLAG_OUT_F16;
const SWIGLU_FLAG_OUT_F16 = common.SWIGLU_FLAG_OUT_F16;
const SWIGLU_FLAG_INTERLEAVED = common.SWIGLU_FLAG_INTERLEAVED;
const ATTN_SCALE_F32 = common.ATTN_SCALE_F32;
const LOG2E_F32 = common.LOG2E_F32;
const DFLASH2_NUM_HEADS = common.DFLASH2_NUM_HEADS;
const DFLASH2_INTER_SIZE = common.DFLASH2_INTER_SIZE;
const DFLASH2_SWA_WINDOW = common.DFLASH2_SWA_WINDOW;
const reduceWave32 = common.reduceWave32;
const emitSafeTanh = common.emitSafeTanh;
const emitSigmoid = common.emitSigmoid;

pub fn buildDsparkAttention(a: std.mem.Allocator) ![]u32 {
    return buildAttentionFor(a, NUM_HEADS, SWA_WINDOW);
}

pub fn buildDflash2Attention(a: std.mem.Allocator) ![]u32 {
    return buildAttentionFor(a, DFLASH2_NUM_HEADS, DFLASH2_SWA_WINDOW);
}

fn buildAttentionFor(a: std.mem.Allocator, comptime num_heads: u32, comptime swa_window: u32) ![]u32 {
    const q_dim: u32 = num_heads * HEAD_DIM;
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();

    const shared_acc = b.declareWorkgroupArray(tf32, 4 * HEAD_DIM);
    const shared_m = b.declareWorkgroupArray(tf32, 4);
    const shared_l = b.declareWorkgroupArray(tf32, 4);

    const q_base = b.loadSlot(0);
    const block_k_base = b.loadSlot(1);
    const block_v_base = b.loadSlot(2);
    const ctx_k_base = b.loadSlot(3);
    const ctx_v_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const committed = b.loadSlotU32Lo(6);
    const ring = b.loadSlotU32Hi(6);
    const raw_flags = b.loadSlotU32Lo(7);
    const is_local = b.iNotEqual(b.and32(raw_flags, b.constU32(ATTN_FLAG_LOCAL)), b.constU32(0));
    const out_f16 = b.iNotEqual(b.and32(raw_flags, b.constU32(ATTN_FLAG_OUT_F16)), b.constU32(0));

    const h = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(num_heads)), b.uGe(row, b.constU32(BLOCK_ROWS))));
    b.ret();
    b.ifEnd(oob);

    const kvh = b.udiv32(h, b.constU32(num_heads / NUM_KV_HEADS));
    const use_sw = b.logicalAnd(is_local, b.uGt(committed, b.constU32(swa_window)));
    const first = b.select(tu32, use_sw, b.usub(committed, b.constU32(swa_window)), b.constU32(0));
    const retained = b.usub(committed, first);
    const count = b.uadd(retained, b.constU32(BLOCK_ROWS));

    const dim0 = b.shl32(lane, b.constU32(2));
    const q_col = b.uadd(b.shl32(h, b.constU32(7)), dim0);
    const kv_col = b.uadd(b.shl32(kvh, b.constU32(7)), dim0);
    const kv_c = b.constU32(KV_DIM);

    const q_v2 = b.loadV2U32(b.addr2D(q_base, row, b.constU32(q_dim), q_col, 1));
    const q_p0 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 0));
    const q_p1 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 1));
    const scale_c = b.constF32(ATTN_SCALE_F32);
    const q0 = b.fmul(b.compositeExtract(tf32, q_p0, 0), scale_c);
    const q1 = b.fmul(b.compositeExtract(tf32, q_p0, 1), scale_c);
    const q2 = b.fmul(b.compositeExtract(tf32, q_p1, 0), scale_c);
    const q3 = b.fmul(b.compositeExtract(tf32, q_p1, 1), scale_c);

    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |i| {
        acc_vars[i] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const k_addr_v = b.declVar(tu64);
    const v_addr_v = b.declVar(tu64);
    const j_v = b.declVarInit(tu32, wy);
    const log2e = b.constF32(LOG2E_F32);

    const lp = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp, b.uLt(j, count));

    var if_ctx = b.ifBegin(b.uLt(j, retained));
    const slot = b.umod32(b.uadd(first, j), ring);
    b.storeVar(k_addr_v, b.addr2D(ctx_k_base, slot, kv_c, kv_col, 1));
    b.storeVar(v_addr_v, b.addr2D(ctx_v_base, slot, kv_c, kv_col, 1));
    b.elseBegin(&if_ctx);
    const b_row = b.usub(j, retained);
    b.storeVar(k_addr_v, b.addr2D(block_k_base, b_row, kv_c, kv_col, 1));
    b.storeVar(v_addr_v, b.addr2D(block_v_base, b_row, kv_c, kv_col, 1));
    b.ifEnd(if_ctx);

    const k_v2 = b.loadV2U32(b.loadVar(k_addr_v, tu64));
    const k_p0 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 0));
    const k_p1 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 1));
    var dot_p = b.fmul(q0, b.compositeExtract(tf32, k_p0, 0));
    dot_p = b.fma(q1, b.compositeExtract(tf32, k_p0, 1), dot_p);
    dot_p = b.fma(q2, b.compositeExtract(tf32, k_p1, 0), dot_p);
    dot_p = b.fma(q3, b.compositeExtract(tf32, k_p1, 1), dot_p);

    const score = reduceWave32(&b, dot_p);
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
    const v_v2 = b.loadV2U32(b.loadVar(v_addr_v, tu64));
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

    b.loopContinue(lp);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(4)));
    b.loopEnd(lp);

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

    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [4]u32 = undefined;
    var ls: [4]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    inline for (0..4) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        gm = b.select(tf32, b.fGt(ls[s], b.constF32(0.0)), b.fMax(gm, ms[s]), gm);
    }

    var ws: [4]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..4) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp2(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..4) |s| {
        ws[s] = b.fmul(ws[s], inv_l);
    }

    var out_s: [4]u32 = undefined;
    inline for (0..4) |i| {
        var o = b.fmul(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(i * 32)), lane)), ws[0]);
        inline for (1..4) |s| {
            const idx_s = b.uadd(b.constU32(@intCast(s * HEAD_DIM + i * 32)), lane);
            o = b.fma(b.loadWorkgroup(shared_acc, idx_s), ws[s], o);
        }
        out_s[i] = o;
    }
    var if_f16 = b.ifBegin(out_f16);
    const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[0], out_s[1] }));
    const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[2], out_s[3] }));
    b.storeV2U32(b.addr2D(out_base, row, b.constU32(q_dim), q_col, 1), b.compositeConstruct(tv2u32, &.{ p0, p1 }));
    b.elseBegin(&if_f16);
    b.storeV4F32(b.addr2D(out_base, row, b.constU32(q_dim), q_col, 2), b.compositeConstruct(tv4f32, &out_s));
    b.ifEnd(if_f16);
    b.ifEnd(if_w0);

    return try b.finish();
}

// 9. Exact tf_ink2_dspark_swiglu (F32/F16 out via SWIGLU_FLAG_OUT_F16, optional fused row-interleaved gate+up
pub fn buildDsparkSwiglu(a: std.mem.Allocator) ![]u32 {
    return buildSwigluFor(a, INTER_SIZE);
}

pub fn buildDflash2Swiglu(a: std.mem.Allocator) ![]u32 {
    return buildSwigluFor(a, DFLASH2_INTER_SIZE);
}

fn buildSwigluFor(a: std.mem.Allocator, comptime inter_size: u32) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();

    const gate_base = b.loadSlot(0);
    const up_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const count = b.loadSlotU32Lo(3);
    const flags = b.loadSlotU32Hi(3);
    const out_f16 = b.iNotEqual(b.and32(flags, b.constU32(SWIGLU_FLAG_OUT_F16)), b.constU32(0));
    const is_interleaved = b.iNotEqual(b.and32(flags, b.constU32(SWIGLU_FLAG_INTERLEAVED)), b.constU32(0));

    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);

    const inter_c = b.constU32(inter_size);
    const row = b.udiv32(gid, inter_c);
    const gate_idx_int = b.uadd(gid, b.umul(row, inter_c));
    const up_idx_int = b.uadd(gate_idx_int, inter_c);
    const g_idx = b.select(tu32, is_interleaved, gate_idx_int, gid);
    const u_idx = b.select(tu32, is_interleaved, up_idx_int, gid);
    const u_base = b.select(tu64, is_interleaved, gate_base, up_base);

    const g = b.loadF32(b.addrF32(gate_base, g_idx));
    const u = b.loadF32(b.addrF32(u_base, u_idx));
    const silu = b.fdiv(g, b.fadd(b.constF32(1.0), b.exp(b.fneg(g))));
    const val = b.fmul(silu, u);
    var if_f16 = b.ifBegin(out_f16);
    b.storeF32AsF16(b.addrF16(out_base, gid), val);
    b.elseBegin(&if_f16);
    b.storeF32(b.addrF32(out_base, gid), val);
    b.ifEnd(if_f16);

    return try b.finish();
}

// 10. Cooperative 4-wave tf_ink2_dspark_kappa (F32 inputs, F16 rnn_kappa [4608, 768], F32 rnn_bias [768], F32
pub fn buildDsparkKappa(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sy = b.declareWorkgroupArray(tf32, 4 * 32);
    const shared_sf = b.declareWorkgroupArray(tf32, 4 * 32);

    const y_base = b.loadSlot(0);
    const newest_f_base = b.loadSlot(1);
    const w_kappa_base = b.loadSlot(2);
    const bias_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const max_depth = b.loadSlotU32Lo(5);

    const wg_x = b.workgroupIdX();
    const lx = b.localIdX();
    const ly = b.localIdY();
    const oob = b.ifBegin(b.uGe(wg_x, b.constU32(RNN_WIDTH / 32)));
    b.ret();
    b.ifEnd(oob);

    const ch = b.uadd(b.shl32(wg_x, b.constU32(5)), lx);
    const sh_idx = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const depth = b.uMin(tu32, max_depth, b.constU32(MAX_DRAFT_DEPTH));
    const h_c = b.constU32(HIDDEN_SIZE);
    const rnn_c = b.constU32(RNN_WIDTH);

    var sy_vars: [MAX_DRAFT_DEPTH]u32 = undefined;
    inline for (0..MAX_DRAFT_DEPTH) |r| {
        sy_vars[r] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const d_v = b.declVarInit(tu32, ly);
    const lp_y = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp_y, b.uLt(d1, h_c));

    const wy = b.loadF16AsF32(b.addr2D(w_kappa_base, d1, rnn_c, ch, 1));
    inline for (0..MAX_DRAFT_DEPTH) |r| {
        const if_r = b.ifBegin(b.uLt(b.constU32(@intCast(r)), depth));
        const yv = b.loadF32(b.addr2D(y_base, b.constU32(@intCast(1 + r)), h_c, d1, 2));
        b.storeVar(sy_vars[r], b.fma(yv, wy, b.loadVar(sy_vars[r], tf32)));
        b.ifEnd(if_r);
    }

    b.loopContinue(lp_y);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4)));
    b.loopEnd(lp_y);

    const sf_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, ly);
    const lp_f = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp_f, b.uLt(d2, h_c));

    const fv = b.loadF32(b.addrF32(newest_f_base, d2));
    const wf = b.loadF16AsF32(b.addr2D(w_kappa_base, b.uadd(h_c, d2), rnn_c, ch, 1));
    b.storeVar(sf_v, b.fma(fv, wf, b.loadVar(sf_v, tf32)));

    b.loopContinue(lp_f);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4)));
    b.loopEnd(lp_f);

    b.storeWorkgroup(shared_sf, sh_idx, b.loadVar(sf_v, tf32));
    b.workgroupBarrier();

    const sf_tot_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_sf0 = b.ifBegin(b.iEqual(ly, b.constU32(0)));
    var sf_sum = b.loadF32(b.addrF32(bias_base, ch));
    inline for (0..4) |w| {
        const s_idx = if (w == 0) lx else b.uadd(b.constU32(@intCast(w * 32)), lx);
        sf_sum = b.fadd(sf_sum, b.loadWorkgroup(shared_sf, s_idx));
    }
    b.storeVar(sf_tot_v, sf_sum);
    b.ifEnd(if_sf0);

    inline for (0..MAX_DRAFT_DEPTH) |r| {
        const if_w = b.ifBegin(b.uLt(b.constU32(@intCast(r)), depth));
        b.storeWorkgroup(shared_sy, sh_idx, b.loadVar(sy_vars[r], tf32));
        b.workgroupBarrier();
        const if_w0 = b.ifBegin(b.iEqual(ly, b.constU32(0)));
        var sum_r = b.loadVar(sf_tot_v, tf32);
        inline for (0..4) |w| {
            const s_idx = if (w == 0) lx else b.uadd(b.constU32(@intCast(w * 32)), lx);
            sum_r = b.fadd(sum_r, b.loadWorkgroup(shared_sy, s_idx));
        }
        b.storeF32(b.addr2D(out_base, b.constU32(@intCast(r)), rnn_c, ch, 2), sum_r);
        b.ifEnd(if_w0);
        if (r + 1 < MAX_DRAFT_DEPTH) b.workgroupBarrier();
        b.ifEnd(if_w);
    }

    return try b.finish();
}

// 11. Exact 16-WG wave32 tf_ink2_dspark_recurrent: GRU recurrence step + Markov lambda with cumulative-reach
pub fn buildDsparkRecurrentStep(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const sh_sm = b.declareWorkgroupArray(tf32, RANK * 2);
    const sh_red = b.declareWorkgroupArray(tf32, 8 * 3 * 16);

    const reach_base = b.loadSlot(7);
    const step = b.loadSlotU32Lo(8);

    const if_step = b.ifBegin(b.uGt(step, b.constU32(0)));
    const cur_reach = b.loadF32(reach_base);
    const reach_thresh = b.loadF32(b.addrF32(reach_base, b.constU32(1)));
    const if_skip = b.ifBegin(b.fLt(cur_reach, reach_thresh));
    b.ret();
    b.ifEnd(if_skip);
    b.ifEnd(if_step);

    const wg_x = b.workgroupIdX();
    const oob_wg = b.ifBegin(b.uGe(wg_x, b.constU32(RECURRENT_GROUPS)));
    b.ret();
    b.ifEnd(oob_wg);

    const state_base = b.loadSlot(0);
    const kappa_base = b.loadSlot(1);
    const rnn_rec_base = b.loadSlot(2);
    const markov_w1_base = b.loadSlot(3);
    const next_state_base = b.loadSlot(4);
    const lambda_base = b.loadSlot(5);
    const held_base = b.loadSlot(6);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const rank_c = b.constU32(RANK);
    const rnn_c = b.constU32(RNN_WIDTH);

    // Cooperatively load state[0..255] and markov_w1[tok, 0..255] into sh_sm[0..511].
    const tok = b.loadU32(b.addrU32(held_base, step));
    const s_tid = b.loadF32(b.addrF32(state_base, tid));
    const m_tid = b.loadF16AsF32(b.addr2D(markov_w1_base, tok, rank_c, tid, 1));
    b.storeWorkgroup(sh_sm, tid, s_tid);
    b.storeWorkgroup(sh_sm, b.uadd(rank_c, tid), m_tid);
    b.workgroupBarrier();

    const lane_c = b.and32(lx, b.constU32(15));
    const half_d = b.shr32(lx, b.constU32(4));
    const i = b.uadd(b.shl32(wg_x, b.constU32(4)), lane_c);
    const chs = [3]u32{
        i,
        b.uadd(rank_c, i),
        b.uadd(b.constU32(RANK * 2), i),
    };
    const w16 = b.uadd(b.shl32(ly, b.constU32(1)), half_d);
    const d_start = b.shl32(w16, b.constU32(5));
    const d_end = b.uadd(d_start, b.constU32(32));

    var v_vars: [3]u32 = undefined;
    inline for (0..3) |p| {
        v_vars[p] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const w_off_1 = b.constU64(@as(u64, RANK) * 2);
    const w_off_2 = b.constU64(@as(u64, RANK * 2) * 2);
    const w_off_r = b.constU64(@as(u64, RNN_WIDTH) * 2);
    const w_off_r1 = b.constU64(@as(u64, RNN_WIDTH + RANK) * 2);
    const w_off_r2 = b.constU64(@as(u64, RNN_WIDTH + RANK * 2) * 2);
    const w_row2_stride = b.constU64(@as(u64, RNN_WIDTH) * 4);
    const d_v = b.declVarInit(tu32, d_start);
    const w_ptr_v = b.declVarInit(tu64, b.addr2D(rnn_rec_base, d_start, rnn_c, i, 1));

    const lp = b.loopBegin();
    const d = b.loadVar(d_v, tu32);
    b.loopCond(lp, b.uLt(d, d_end));
    const sv0 = b.loadWorkgroup(sh_sm, d);
    const sv1 = b.loadWorkgroup(sh_sm, b.uadd(d, b.constU32(1)));
    const wp = b.loadVar(w_ptr_v, tu64);
    const w00 = b.loadF16AsF32(wp);
    const w01 = b.loadF16AsF32(b.addrOff(wp, w_off_1));
    const w02 = b.loadF16AsF32(b.addrOff(wp, w_off_2));
    const w10 = b.loadF16AsF32(b.addrOff(wp, w_off_r));
    const w11 = b.loadF16AsF32(b.addrOff(wp, w_off_r1));
    const w12 = b.loadF16AsF32(b.addrOff(wp, w_off_r2));
    b.storeVar(v_vars[0], b.fma(sv1, w10, b.fma(sv0, w00, b.loadVar(v_vars[0], tf32))));
    b.storeVar(v_vars[1], b.fma(sv1, w11, b.fma(sv0, w01, b.loadVar(v_vars[1], tf32))));
    b.storeVar(v_vars[2], b.fma(sv1, w12, b.fma(sv0, w02, b.loadVar(v_vars[2], tf32))));
    b.loopContinue(lp);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(2)));
    b.storeVar(w_ptr_v, b.addU64(b.loadVar(w_ptr_v, tu64), w_row2_stride));
    b.loopEnd(lp);

    // Fold half_d=0 and half_d=1 across wave32 lanes with all 32 lanes active.
    var v_fold: [3]u32 = undefined;
    inline for (0..3) |p| {
        const vp = b.loadVar(v_vars[p], tf32);
        v_fold[p] = b.fadd(vp, b.subgroupShuffleXor(tf32, vp, b.constU32(16)));
    }

    const if_lo = b.ifBegin(b.uLt(lx, b.constU32(16)));
    const red_w_base = b.umul(ly, b.constU32(48));
    inline for (0..3) |p| {
        const red_idx = if (p == 0)
            b.uadd(red_w_base, lane_c)
        else
            b.uadd(b.uadd(red_w_base, b.constU32(@intCast(p * 16))), lane_c);
        b.storeWorkgroup(sh_red, red_idx, v_fold[p]);
    }
    b.ifEnd(if_lo);
    b.workgroupBarrier();

    const if_out = b.ifBegin(b.logicalAnd(b.iEqual(ly, b.constU32(0)), b.uLt(lx, b.constU32(16))));
    var sums: [3]u32 = undefined;
    inline for (0..3) |p| {
        var acc = b.loadWorkgroup(sh_red, if (p == 0) lane_c else b.uadd(b.constU32(@intCast(p * 16)), lane_c));
        inline for (1..8) |w| {
            const r_idx = b.uadd(b.constU32(@intCast(w * 48 + p * 16)), lane_c);
            acc = b.fadd(acc, b.loadWorkgroup(sh_red, r_idx));
        }
        sums[p] = b.fadd(acc, b.loadF32(b.addrF32(kappa_base, chs[p])));
    }

    const gamma = emitSigmoid(&b, sums[0]);
    const cand = emitSafeTanh(&b, sums[1]);
    const keep = b.fsub(b.constF32(1.0), gamma);
    const s_i = b.loadWorkgroup(sh_sm, i);
    const next_s = b.fma(gamma, s_i, b.fmul(keep, cand));
    const lam = emitSafeTanh(&b, sums[2]);

    b.storeF32(b.addrF32(next_state_base, i), next_s);
    b.storeF32(b.addrF32(lambda_base, i), lam);
    b.ifEnd(if_out);

    return try b.finish();
}
