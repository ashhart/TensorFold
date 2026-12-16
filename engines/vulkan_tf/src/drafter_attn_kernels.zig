//! DFlash2 drafter kernels as SPIR-V: block attention, the selector projection and the top-16 span and merge.
const drafter = @import("drafter.zig");
const std = @import("std");
const Builder = drafter.Builder;
const emitWave32Sum = drafter.emitWave32Sum;
const loadParamF32 = drafter.loadParamF32;
const loadParamU32 = drafter.loadParamU32;

pub fn buildDflashAttn(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();

    const shared_m = b.declareWorkgroupArray(tf32, 4);
    const shared_l = b.declareWorkgroupArray(tf32, 4);
    const shared_acc = b.declareWorkgroupArray(tf32, 1024);

    const q_block = b.loadSlot(0);
    const k_ctx = b.loadSlot(1);
    const v_ctx = b.loadSlot(2);
    const k_block = b.loadSlot(3);
    const v_block = b.loadSlot(4);
    const out_addr = b.loadSlot(5);
    const params = b.loadSlot(6);

    const block_rows = loadParamU32(&b, params, 0);
    const trained_block = loadParamU32(&b, params, 4);
    const num_heads = loadParamU32(&b, params, 8);
    const num_kv_heads = loadParamU32(&b, params, 12);
    const head_dim = loadParamU32(&b, params, 16);
    const ctx_begin = loadParamU32(&b, params, 20);
    const ctx_end = loadParamU32(&b, params, 24);
    const window = loadParamU32(&b, params, 28);
    const scale = loadParamF32(&b, params, 32);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, num_heads), b.uGe(row, block_rows)));
    b.ret();
    b.ifEnd(oob);

    const ratio = b.uMax(tu32, b.udiv32(num_heads, num_kv_heads), b.constU32(1));
    const kv_head = b.udiv32(head, ratio);
    const q_ptr = b.addU64(q_block, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_heads), head)), b.u32ToU64(head_dim)), 2));

    const q_pos = b.uadd(ctx_end, row);
    const win_min = b.select(tu32, b.uGt(b.uadd(q_pos, b.constU32(1)), window), b.usub(b.uadd(q_pos, b.constU32(1)), window), b.constU32(0));
    const c_start = b.uMax(tu32, ctx_begin, win_min);
    const c_count = b.select(tu32, b.uGt(ctx_end, c_start), b.usub(ctx_end, c_start), b.constU32(0));
    const b_limit = b.select(tu32, b.uLt(row, trained_block), b.uMin(tu32, trained_block, block_rows), block_rows);
    const total_k = b.uadd(c_count, b_limit);

    const wy_base = b.shl32(wy, b.constU32(8));
    const d_v = b.declVarInit(tu32, lane);
    const lp_z = b.loopBegin();
    const dz = b.loadVar(d_v, tu32);
    b.loopCond(lp_z, b.uLt(dz, head_dim));
    b.storeWorkgroup(shared_acc, b.uadd(wy_base, dz), b.constF32(0.0));
    b.loopContinue(lp_z);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);

    const kv_stride64 = b.u32ToU64(b.umul(num_kv_heads, head_dim));
    const kh_off64 = b.u32ToU64(b.umul(kv_head, head_dim));
    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const dot_v = b.declVar(tf32);
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const kp_v = b.declVar(b.typeU64());
    const vp_v = b.declVar(b.typeU64());

    const idx_v = b.declVarInit(tu32, wy);
    const lp_k = b.loopBegin();
    const idx = b.loadVar(idx_v, tu32);
    b.loopCond(lp_k, b.uLt(idx, total_k));

    var if_ctx = b.ifBegin(b.uLt(idx, c_count));
    const slot = b.umod32(b.uadd(c_start, idx), window);
    const c_elem = b.addU64(b.mulU64(b.u32ToU64(slot), kv_stride64), kh_off64);
    b.storeVar(kp_v, b.addU64(k_ctx, b.shlU64(c_elem, 1)));
    b.storeVar(vp_v, b.addU64(v_ctx, b.shlU64(c_elem, 1)));
    b.elseBegin(&if_ctx);
    const b_slot = b.usub(idx, c_count);
    const b_elem = b.addU64(b.mulU64(b.u32ToU64(b_slot), kv_stride64), kh_off64);
    b.storeVar(kp_v, b.addU64(k_block, b.shlU64(b_elem, 1)));
    b.storeVar(vp_v, b.addU64(v_block, b.shlU64(b_elem, 1)));
    b.ifEnd(if_ctx);

    const kp = b.loadVar(kp_v, b.typeU64());
    const vp = b.loadVar(vp_v, b.typeU64());

    b.storeVar(dot_v, b.constF32(0.0));
    b.storeVar(d_v, lane);
    const lp_d = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(dd, head_dim));
    const qv = b.fmul(b.loadF32(b.addrF32(q_ptr, dd)), scale);
    const kv = b.loadBf16AsF32(b.addrU16(kp, dd));
    b.storeVar(dot_v, b.fma(qv, kv, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_d);

    const score = emitWave32Sum(&b, b.loadVar(dot_v, tf32));
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_f = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, score);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_f);
    const new_m = b.fMax(cur_m, score);
    const a_val = b.exp(b.fsub(cur_m, new_m));
    const p_val = b.exp(b.fsub(score, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_f);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    b.storeVar(d_v, lane);
    const lp_v = b.loopBegin();
    const dv = b.loadVar(d_v, tu32);
    b.loopCond(lp_v, b.uLt(dv, head_dim));
    const a_slot = b.uadd(wy_base, dv);
    const prev_a = b.loadWorkgroup(shared_acc, a_slot);
    const vv = b.loadBf16AsF32(b.addrU16(vp, dv));
    b.storeWorkgroup(shared_acc, a_slot, b.fma(prev_a, alpha, b.fmul(prob, vv)));
    b.loopContinue(lp_v);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_v);

    b.loopContinue(lp_k);
    b.storeVar(idx_v, b.uadd(b.loadVar(idx_v, tu32), b.constU32(4)));
    b.loopEnd(lp_k);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [4]u32 = undefined;
    var ls: [4]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    var found = b.constBool(false);
    inline for (0..4) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const next_gm = b.select(tf32, found, b.fMax(gm, ms[s]), ms[s]);
        gm = b.select(tf32, pos_l, next_gm, gm);
        found = b.select(tbool, pos_l, b.constBool(true), found);
    }
    var ws: [4]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..4) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..4) |s| ws[s] = b.fmul(ws[s], inv_l);

    const out_ptr = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_heads), head)), b.u32ToU64(head_dim)), 2));
    b.storeVar(d_v, lane);
    const lp_o = b.loopBegin();
    const dout = b.loadVar(d_v, tu32);
    b.loopCond(lp_o, b.uLt(dout, head_dim));
    var o = b.fmul(b.loadWorkgroup(shared_acc, dout), ws[0]);
    inline for (1..4) |s| {
        o = b.fma(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(s * 256)), dout)), ws[s], o);
    }
    b.storeF32(b.addrF32(out_ptr, dout), o);
    b.loopContinue(lp_o);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_o);
    b.ifEnd(if_w0);

    return try b.finish();
}

pub fn buildDflashSelectorProj(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const y_addr = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const lane = b.localIdX();
    const wy = b.localIdY();
    const col = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(3)), wy);
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col, n_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const x_row = b.addU64(x_addr, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(k_dim)), 2));
    const w_row = b.addU64(w_addr, b.shlU64(b.mulU64(b.u32ToU64(col), b.u32ToU64(k_dim)), 1));

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(i, k_dim));
    b.storeVar(acc_v, b.fma(b.loadF32(b.addrF32(x_row, i)), b.loadBf16AsF32(b.addrU16(w_row, i)), b.loadVar(acc_v, tf32)));
    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    const sum = emitWave32Sum(&b, b.loadVar(acc_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(y_addr, row, n_dim, col, 2), sum);
    b.ifEnd(if_l0);

    return try b.finish();
}

pub fn buildDflashTopk16Span(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_v = b.declareWorkgroupArray(tf32, 256);
    const shared_i = b.declareWorkgroupArray(tu32, 256);
    const picked = b.declareWorkgroupArray(tu32, 16);

    const logits0 = b.loadSlot(0);
    const logits1 = b.loadSlot(1);
    const partials = b.loadSlot(2);
    const params = b.loadSlot(3);

    const rows = loadParamU32(&b, params, 0);
    const span0_len = loadParamU32(&b, params, 4);
    const span1_len = loadParamU32(&b, params, 8);
    const span1_base = loadParamU32(&b, params, 12);
    const spans = loadParamU32(&b, params, 16);

    const span = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(span, spans), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const total_v = b.uadd(span0_len, span1_len);
    const span_len = b.udiv32(b.usub(b.uadd(total_v, spans), b.constU32(1)), spans);
    const start = b.umul(span, span_len);
    const end = b.uMin(tu32, total_v, b.uadd(start, span_len));

    const l0_row = b.addU64(logits0, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(span0_len)), 2));
    const l1_row = b.addU64(logits1, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(span1_len)), 2));

    const neg_inf = b.constF32(-3.4028234e38);
    const f_neg_inf = b.bitcast(tf32, b.constU32(0xFF800000));
    const sentinel = b.constU32(0xFFFFFFFF);
    const exp_mask = b.constU32(0x7F800000);
    const sg_size = b.subgroupSize();
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const num_sg = b.udiv32(b.uadd(b.constU32(255), sg_size), sg_size);

    const k_v = b.declVarInit(tu32, b.constU32(0));
    const bv_v = b.declVar(tf32);
    const bi_v = b.declVar(tu32);
    const idx_v = b.declVar(tu32);
    const j_v = b.declVar(tu32);
    const skip_v = b.declVar(b.typeBool());
    const val_v = b.declVar(tf32);
    const tok_v = b.declVar(tu32);
    const acc_v = b.declVar(tf32);
    const acc_i = b.declVar(tu32);
    const s_v = b.declVar(tu32);

    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k, b.constU32(16)));

    b.storeVar(bv_v, neg_inf);
    b.storeVar(bi_v, sentinel);
    b.storeVar(idx_v, b.uadd(start, lid));

    const lp_i = b.loopBegin();
    const idx = b.loadVar(idx_v, tu32);
    b.loopCond(lp_i, b.uLt(idx, end));

    b.storeVar(skip_v, b.constBool(false));
    b.storeVar(j_v, b.constU32(0));
    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, k));
    const if_eq = b.ifBegin(b.iEqual(b.loadWorkgroup(picked, j), idx));
    b.storeVar(skip_v, b.constBool(true));
    b.loopBreak(lp_j);
    b.ifEnd(if_eq);
    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);

    const if_ok = b.ifBegin(b.logicalNot(b.loadVar(skip_v, b.typeBool())));
    var if_s0 = b.ifBegin(b.uLt(idx, span0_len));
    b.storeVar(val_v, b.loadF32(b.addrF32(l0_row, idx)));
    b.elseBegin(&if_s0);
    b.storeVar(val_v, b.loadF32(b.addrF32(l1_row, b.usub(idx, span0_len))));
    b.ifEnd(if_s0);

    const v = b.loadVar(val_v, tf32);
    const is_fin = b.iNotEqual(b.and32(b.bitcast(tu32, v), exp_mask), exp_mask);
    const cur_v = b.loadVar(bv_v, tf32);
    const cur_i = b.loadVar(bi_v, tu32);
    const is_empty = b.iEqual(cur_i, sentinel);
    const better = b.logicalOr(is_empty, b.logicalOr(b.fGt(v, cur_v), b.logicalAnd(b.fEq(v, cur_v), b.uLt(idx, cur_i))));
    const wins = b.logicalAnd(is_fin, better);
    b.storeVar(bv_v, b.select(tf32, wins, v, cur_v));
    b.storeVar(bi_v, b.select(tu32, wins, idx, cur_i));
    b.ifEnd(if_ok);

    b.loopContinue(lp_i);
    b.storeVar(idx_v, b.uadd(b.loadVar(idx_v, tu32), b.constU32(256)));
    b.loopEnd(lp_i);

    // Collapse 9 reduction barriers to 1 via bit-exact subgroupFMax + subgroupUMin.
    const my_v = b.loadVar(bv_v, tf32);
    const my_i = b.loadVar(bi_v, tu32);
    const my_valid = b.iNotEqual(my_i, sentinel);
    const sg_max = b.subgroupFMax(b.select(tf32, my_valid, my_v, f_neg_inf));
    const sg_min_i = b.subgroupUMin(b.select(tu32, b.logicalAnd(my_valid, b.fEq(my_v, sg_max)), my_i, sentinel));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_v, sg_id, neg_inf);
    b.storeWorkgroup(shared_i, sg_id, sg_min_i);
    b.ifEnd(if_l0);
    b.subgroupBarrier();
    const if_swin = b.ifBegin(b.logicalAnd(my_valid, b.iEqual(my_i, sg_min_i)));
    b.storeWorkgroup(shared_v, sg_id, my_v);
    b.ifEnd(if_swin);
    b.workgroupBarrier();

    const if_sg0 = b.ifBegin(b.iEqual(sg_id, b.constU32(0)));
    b.storeVar(acc_v, neg_inf);
    b.storeVar(acc_i, sentinel);
    b.storeVar(s_v, lane);
    const lp_s = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp_s, b.uLt(s, num_sg));
    const sv = b.loadWorkgroup(shared_v, s);
    const si = b.loadWorkgroup(shared_i, s);
    const cv = b.loadVar(acc_v, tf32);
    const ci = b.loadVar(acc_i, tu32);
    const s_valid = b.iNotEqual(si, sentinel);
    const c_empty = b.iEqual(ci, sentinel);
    const s_better = b.logicalOr(c_empty, b.logicalOr(b.fGt(sv, cv), b.logicalAnd(b.fEq(sv, cv), b.uLt(si, ci))));
    const s_wins = b.logicalAnd(s_valid, s_better);
    b.storeVar(acc_v, b.select(tf32, s_wins, sv, cv));
    b.storeVar(acc_i, b.select(tu32, s_wins, si, ci));
    b.loopContinue(lp_s);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), sg_size));
    b.loopEnd(lp_s);
    const lv = b.loadVar(acc_v, tf32);
    const li = b.loadVar(acc_i, tu32);
    const l_valid = b.iNotEqual(li, sentinel);
    const f_max = b.subgroupFMax(b.select(tf32, l_valid, lv, f_neg_inf));
    const win_i = b.subgroupUMin(b.select(tu32, b.logicalAnd(l_valid, b.fEq(lv, f_max)), li, sentinel));
    const if_z0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_v, b.constU32(0), neg_inf);
    b.ifEnd(if_z0);
    b.subgroupBarrier();
    const if_fwin = b.ifBegin(b.logicalAnd(l_valid, b.iEqual(li, win_i)));
    b.storeWorkgroup(shared_v, b.constU32(0), lv);
    b.ifEnd(if_fwin);
    b.subgroupBarrier();
    const if_t0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const win_v = b.loadWorkgroup(shared_v, b.constU32(0));
    b.storeWorkgroup(picked, k, win_i);
    const real_tok = b.select(
        tu32,
        b.iEqual(win_i, sentinel),
        sentinel,
        b.select(tu32, b.uLt(win_i, span0_len), win_i, b.uadd(span1_base, b.usub(win_i, span0_len))),
    );
    b.storeVar(tok_v, real_tok);
    const out_idx = b.uadd(b.shl32(b.uadd(b.umul(row, spans), span), b.constU32(4)), k);
    const entry_addr = b.addU64(partials, b.shlU64(b.u32ToU64(out_idx), 3));
    b.storeU32(entry_addr, b.loadVar(tok_v, tu32));
    b.storeF32(b.addrOff(entry_addr, b.constU64(4)), win_v);
    b.ifEnd(if_t0);
    b.ifEnd(if_sg0);
    b.workgroupBarrier();

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    return try b.finish();
}

pub fn buildDflashTopk16Merge(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const vals = b.declareWorkgroupArray(tf32, 256);
    const toks = b.declareWorkgroupArray(tu32, 256);
    const red_v = b.declareWorkgroupArray(tf32, 256);
    const red_s = b.declareWorkgroupArray(tu32, 256);

    const partials = b.loadSlot(0);
    const out_addr = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const row_src = b.addU64(partials, b.shlU64(b.mulU64(b.u32ToU64(row), b.constU64(256)), 3));
    const e_ptr = b.addU64(row_src, b.shlU64(b.u32ToU64(lid), 3));
    b.storeWorkgroup(toks, lid, b.loadU32(e_ptr));
    b.storeWorkgroup(vals, lid, b.loadF32(b.addrOff(e_ptr, b.constU64(4))));
    b.workgroupBarrier();

    const neg_inf = b.constF32(-3.4028234e38);
    const f_neg_inf = b.bitcast(tf32, b.constU32(0xFF800000));
    const sentinel = b.constU32(0xFFFFFFFF);
    const sg_size = b.subgroupSize();
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const num_sg = b.udiv32(b.uadd(b.constU32(255), sg_size), sg_size);
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const acc_v = b.declVar(tf32);
    const acc_t = b.declVar(tu32);
    const acc_s = b.declVar(tu32);
    const s_v = b.declVar(tu32);

    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k, b.constU32(16)));

    // Collapse 9 reduction barriers to 1 via exact (max_val, min_tok, min_slot) subgroup reduction.
    const my_v = b.loadWorkgroup(vals, lid);
    const my_t = b.loadWorkgroup(toks, lid);
    const my_valid = b.iNotEqual(my_t, sentinel);
    const sg_max = b.subgroupFMax(b.select(tf32, my_valid, my_v, f_neg_inf));
    const sg_tie_v = b.logicalAnd(my_valid, b.fEq(my_v, sg_max));
    const sg_min_t = b.subgroupUMin(b.select(tu32, sg_tie_v, my_t, sentinel));
    const sg_min_s = b.subgroupUMin(b.select(tu32, b.logicalAnd(sg_tie_v, b.iEqual(my_t, sg_min_t)), lid, sentinel));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(red_v, sg_id, neg_inf);
    b.storeWorkgroup(red_s, sg_id, sg_min_s);
    b.ifEnd(if_l0);
    b.subgroupBarrier();
    const if_swin = b.ifBegin(b.logicalAnd(my_valid, b.iEqual(lid, sg_min_s)));
    b.storeWorkgroup(red_v, sg_id, my_v);
    b.ifEnd(if_swin);
    b.workgroupBarrier();

    const if_sg0 = b.ifBegin(b.iEqual(sg_id, b.constU32(0)));
    b.storeVar(acc_v, neg_inf);
    b.storeVar(acc_t, sentinel);
    b.storeVar(acc_s, sentinel);
    b.storeVar(s_v, lane);
    const lp_s = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp_s, b.uLt(s, num_sg));
    const sv = b.loadWorkgroup(red_v, s);
    const ss = b.loadWorkgroup(red_s, s);
    const s_valid = b.iNotEqual(ss, sentinel);
    const safe_ss = b.select(tu32, s_valid, ss, b.constU32(0));
    const st = b.select(tu32, s_valid, b.loadWorkgroup(toks, safe_ss), sentinel);
    const cv = b.loadVar(acc_v, tf32);
    const ct = b.loadVar(acc_t, tu32);
    const cs = b.loadVar(acc_s, tu32);
    const c_empty = b.iEqual(ct, sentinel);
    const tie_vt = b.logicalAnd(b.fEq(sv, cv), b.iEqual(st, ct));
    const tie_v = b.logicalAnd(b.fEq(sv, cv), b.uLt(st, ct));
    const s_better = b.logicalOr(c_empty, b.logicalOr(b.fGt(sv, cv), b.logicalOr(tie_v, b.logicalAnd(tie_vt, b.uLt(ss, cs)))));
    const s_wins = b.logicalAnd(s_valid, s_better);
    b.storeVar(acc_v, b.select(tf32, s_wins, sv, cv));
    b.storeVar(acc_t, b.select(tu32, s_wins, st, ct));
    b.storeVar(acc_s, b.select(tu32, s_wins, ss, cs));
    b.loopContinue(lp_s);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), sg_size));
    b.loopEnd(lp_s);
    const lv = b.loadVar(acc_v, tf32);
    const lt = b.loadVar(acc_t, tu32);
    const ls = b.loadVar(acc_s, tu32);
    const l_valid = b.iNotEqual(ls, sentinel);
    const f_max = b.subgroupFMax(b.select(tf32, l_valid, lv, f_neg_inf));
    const f_tie_v = b.logicalAnd(l_valid, b.fEq(lv, f_max));
    const f_min_t = b.subgroupUMin(b.select(tu32, f_tie_v, lt, sentinel));
    const f_min_s = b.subgroupUMin(b.select(tu32, b.logicalAnd(f_tie_v, b.iEqual(lt, f_min_t)), ls, sentinel));
    const if_z0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(red_v, b.constU32(0), neg_inf);
    b.ifEnd(if_z0);
    b.subgroupBarrier();
    const if_fwin = b.ifBegin(b.logicalAnd(l_valid, b.iEqual(ls, f_min_s)));
    b.storeWorkgroup(red_v, b.constU32(0), lv);
    b.ifEnd(if_fwin);
    b.subgroupBarrier();
    const if_t0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const has_win = b.iNotEqual(f_min_s, sentinel);
    const best_slot = b.select(tu32, has_win, f_min_s, b.constU32(0));
    const best_v = b.loadWorkgroup(red_v, b.constU32(0));
    const best_t = b.select(tu32, has_win, f_min_t, sentinel);
    const out_idx = b.uadd(b.shl32(row, b.constU32(4)), k);
    const dst = b.addU64(out_addr, b.shlU64(b.u32ToU64(out_idx), 3));
    b.storeU32(dst, b.select(tu32, b.iEqual(best_t, sentinel), b.constU32(0), best_t));
    b.storeF32(b.addrOff(dst, b.constU64(4)), best_v);
    b.storeWorkgroup(vals, best_slot, neg_inf);
    b.storeWorkgroup(toks, best_slot, sentinel);
    b.ifEnd(if_t0);
    b.ifEnd(if_sg0);
    b.workgroupBarrier();

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    return try b.finish();
}
