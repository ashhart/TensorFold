const std = @import("std");
const common = @import("kernels_dspark_common.zig");
const Builder = common.Builder;
const HIDDEN_SIZE = common.HIDDEN_SIZE;
const BLOCK_ROWS = common.BLOCK_ROWS;
const RANK = common.RANK;
const VOCAB_PADDED = common.VOCAB_PADDED;
const VEC_WG_SIZE = common.VEC_WG_SIZE;
const EPS_F32 = common.EPS_F32;
const LOGIT_CAP_F32 = common.LOGIT_CAP_F32;
const DFLASH2_TOP_K = common.DFLASH2_TOP_K;
const DFLASH2_CONV_GROUPS = common.DFLASH2_CONV_GROUPS;
const DFLASH2_CONV_PROJ_DIM = common.DFLASH2_CONV_PROJ_DIM;
const DFLASH2_TOP16_GROUPS = common.DFLASH2_TOP16_GROUPS;
const DFLASH2_CONV_FLAG_SIDE1 = common.DFLASH2_CONV_FLAG_SIDE1;
const DFLASH2_CONV_FLAG_OUT_F16 = common.DFLASH2_CONV_FLAG_OUT_F16;
const DFLASH2_CONVNORM_FLAG_SHIFT_ROW1 = common.DFLASH2_CONVNORM_FLAG_SHIFT_ROW1;
const loopCondDontUnroll = common.loopCondDontUnroll;
const reduceWave32 = common.reduceWave32;
const emitWgSum256 = common.emitWgSum256;
const emitSafeTanh = common.emitSafeTanh;

pub fn buildDflash2RmsNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 32);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const out_f16 = b.iNotEqual(b.and32(b.loadSlotU32Hi(3), b.constU32(1)), b.constU32(0));
    const dual_f16_base = b.loadSlot(4);
    const has_dual_f16 = b.iNotEqual(dual_f16_base, b.constU64(0));

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const h_c = b.constU32(HIDDEN_SIZE);
    const sum_v = b.declVarInit(tf32, b.constF32(0.0));
    const idx_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(idx_v, tu32);
    loopCondDontUnroll(&b, lp1, b.uLt(d1, h_c));
    const xv1 = b.loadF32(b.addr2D(x_base, row, h_c, d1, 2));
    b.storeVar(sum_v, b.fma(xv1, xv1, b.loadVar(sum_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(idx_v, b.uadd(d1, b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum256(&b, b.loadVar(sum_v, tf32), lid, shared_red);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.constF32(@as(f32, @floatFromInt(HIDDEN_SIZE)))), b.constF32(EPS_F32)));

    b.storeVar(idx_v, lid);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(idx_v, tu32);
    loopCondDontUnroll(&b, lp2, b.uLt(d2, h_c));
    const xv2 = b.loadF32(b.addr2D(x_base, row, h_c, d2, 2));
    const wv = b.loadF32(b.addrF32(w_base, d2));
    const val = b.fmul(b.fmul(xv2, inv), wv);
    var if_f16 = b.ifBegin(out_f16);
    b.storeF32AsF16(b.addr2D(out_base, row, h_c, d2, 1), val);
    b.elseBegin(&if_f16);
    b.storeF32(b.addr2D(out_base, row, h_c, d2, 2), val);
    const if_dual = b.ifBegin(has_dual_f16);
    b.storeF32AsF16(b.addr2D(dual_f16_base, row, h_c, d2, 1), val);
    b.ifEnd(if_dual);
    b.ifEnd(if_f16);
    b.loopContinue(lp2);
    b.storeVar(idx_v, b.uadd(d2, b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp2);

    return try b.finish();
}

// 15. DFlash2 2-tap dynamic grouped depthwise conv over [8, 2304] (group_size=16, num_groups=144, optional
pub fn buildDflash2GroupedConv(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const coef_base = b.loadSlot(1);
    const base_k = b.loadSlot(2);
    const resid_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const flags = b.loadSlotU32Lo(5);
    const side = b.and32(flags, b.constU32(DFLASH2_CONV_FLAG_SIDE1));
    const out_f16 = b.iNotEqual(b.and32(flags, b.constU32(DFLASH2_CONV_FLAG_OUT_F16)), b.constU32(0));
    const add_resid = b.iNotEqual(resid_base, b.constU64(0));

    const ch = b.globalIdX();
    const pos = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(ch, b.constU32(HIDDEN_SIZE)), b.uGe(pos, b.constU32(BLOCK_ROWS))));
    b.ret();
    b.ifEnd(oob);

    const h_c = b.constU32(HIDDEN_SIZE);
    const grp = b.shr32(ch, b.constU32(4));
    const side_base_off = b.umul(side, b.constU32(2 * HIDDEN_SIZE));
    const side_coef_off = b.umul(side, b.constU32(2 * DFLASH2_CONV_GROUPS));
    const coef_row_off = b.uadd(b.umul(pos, b.constU32(DFLASH2_CONV_PROJ_DIM)), side_coef_off);

    const w0 = b.fadd(b.loadF32(b.addrF32(base_k, b.uadd(side_base_off, ch))), b.loadF32(b.addrF32(coef_base, b.uadd(coef_row_off, grp))));
    const x0 = b.loadF32(b.addr2D(x_base, pos, h_c, ch, 2));
    const acc_v = b.declVarInit(tf32, b.fmul(w0, x0));

    const if_t1 = b.ifBegin(b.uGe(pos, b.constU32(1)));
    const w1 = b.fadd(
        b.loadF32(b.addrF32(base_k, b.uadd(b.uadd(side_base_off, h_c), ch))),
        b.loadF32(b.addrF32(coef_base, b.uadd(b.uadd(coef_row_off, b.constU32(DFLASH2_CONV_GROUPS)), grp))),
    );
    const x1 = b.loadF32(b.addr2D(x_base, b.usub(pos, b.constU32(1)), h_c, ch, 2));
    b.storeVar(acc_v, b.fma(w1, x1, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_t1);

    const if_res = b.ifBegin(add_resid);
    const rv = b.loadF32(b.addr2D(resid_base, pos, h_c, ch, 2));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), rv));
    b.ifEnd(if_res);

    const final_v = b.loadVar(acc_v, tf32);
    var if_f16 = b.ifBegin(out_f16);
    b.storeF32AsF16(b.addr2D(out_base, pos, h_c, ch, 1), final_v);
    b.elseBegin(&if_f16);
    b.storeF32(b.addr2D(out_base, pos, h_c, ch, 2), final_v);
    b.ifEnd(if_f16);

    return try b.finish();
}

// 15b. Fused DFlash2 side-1 grouped conv + residual add + RMSNorm (dual F32/F16 out, optional row+1 shift for
pub fn buildDflash2GroupedConvNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 64);

    const x_base = b.loadSlot(0);
    const coef_base = b.loadSlot(1);
    const base_k = b.loadSlot(2);
    const resid_base = b.loadSlot(3);
    const norm_w_base = b.loadSlot(4);
    const new_resid_base = b.loadSlot(5);
    const out_f32_base = b.loadSlot(6);
    const out_f16_base = b.loadSlot(7);
    const rows = b.loadSlotU32Lo(8);
    const flags = b.loadSlotU32Hi(8);

    const out_row = b.workgroupIdX();
    const lid = b.localIdX();
    const shift = b.and32(flags, b.constU32(DFLASH2_CONVNORM_FLAG_SHIFT_ROW1));
    const pos = b.uadd(out_row, shift);
    const oob = b.ifBegin(b.logicalOr(b.uGe(out_row, rows), b.uGe(pos, b.constU32(BLOCK_ROWS))));
    b.ret();
    b.ifEnd(oob);

    const h_c = b.constU32(HIDDEN_SIZE);
    const side1_base0_c = b.constU32(2 * HIDDEN_SIZE);
    const side1_base1_c = b.constU32(3 * HIDDEN_SIZE);
    const coef_row0 = b.uadd(b.umul(pos, b.constU32(DFLASH2_CONV_PROJ_DIM)), b.constU32(2 * DFLASH2_CONV_GROUPS));
    const coef_row1 = b.uadd(coef_row0, b.constU32(DFLASH2_CONV_GROUPS));
    const has_prev = b.uGe(pos, b.constU32(1));
    const prev_pos = b.select(tu32, has_prev, b.usub(pos, b.constU32(1)), b.constU32(0));

    const x_row = b.addr2D(x_base, pos, h_c, b.constU32(0), 2);
    const x_prev_row = b.addr2D(x_base, prev_pos, h_c, b.constU32(0), 2);
    const resid_row = b.addr2D(resid_base, pos, h_c, b.constU32(0), 2);

    var reg_vars: [9]u32 = undefined;
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const grp = b.shr32(ch, b.constU32(4));
        const w0 = b.fadd(b.loadF32(b.addrF32(base_k, b.uadd(side1_base0_c, ch))), b.loadF32(b.addrF32(coef_base, b.uadd(coef_row0, grp))));
        const x0 = b.loadF32(b.addrF32(x_row, ch));
        reg_vars[n] = b.declVarInit(tf32, b.fmul(w0, x0));
    }

    const if_prev = b.ifBegin(has_prev);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const grp = b.shr32(ch, b.constU32(4));
        const w1 = b.fadd(b.loadF32(b.addrF32(base_k, b.uadd(side1_base1_c, ch))), b.loadF32(b.addrF32(coef_base, b.uadd(coef_row1, grp))));
        const x1 = b.loadF32(b.addrF32(x_prev_row, ch));
        b.storeVar(reg_vars[n], b.fma(w1, x1, b.loadVar(reg_vars[n], tf32)));
    }
    b.ifEnd(if_prev);

    var sq_sum = b.constF32(0.0);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const v = b.fadd(b.loadVar(reg_vars[n], tf32), b.loadF32(b.addrF32(resid_row, ch)));
        b.storeVar(reg_vars[n], v);
        sq_sum = b.fma(v, v, sq_sum);
    }

    const total_sq = emitWgSum256(&b, sq_sum, lid, shared_red);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.constF32(@as(f32, @floatFromInt(HIDDEN_SIZE)))), b.constF32(EPS_F32)));

    const if_wr_res = b.ifBegin(b.iNotEqual(new_resid_base, b.constU64(0)));
    const new_res_row = b.addr2D(new_resid_base, pos, h_c, b.constU32(0), 2);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        b.storeF32(b.addrF32(new_res_row, ch), b.loadVar(reg_vars[n], tf32));
    }
    b.ifEnd(if_wr_res);

    var norm_vals: [9]u32 = undefined;
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const nw = b.loadF32(b.addrF32(norm_w_base, ch));
        norm_vals[n] = b.fmul(b.fmul(b.loadVar(reg_vars[n], tf32), inv), nw);
    }

    const if_wr_f32 = b.ifBegin(b.iNotEqual(out_f32_base, b.constU64(0)));
    const out_f32_row = b.addr2D(out_f32_base, out_row, h_c, b.constU32(0), 2);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        b.storeF32(b.addrF32(out_f32_row, ch), norm_vals[n]);
    }
    b.ifEnd(if_wr_f32);

    const if_wr_f16 = b.ifBegin(b.iNotEqual(out_f16_base, b.constU64(0)));
    const out_f16_row = b.addr2D(out_f16_base, out_row, h_c, b.constU32(0), 1);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        b.storeF32AsF16(b.addrF16(out_f16_row, ch), norm_vals[n]);
    }
    b.ifEnd(if_wr_f16);

    return try b.finish();
}

fn emitWgArgmax256(
    b: *Builder,
    val_in: u32,
    idx_in: u32,
    slot_in: u32,
    lid: u32,
    sh_v: u32,
    sh_i: u32,
    sh_s: u32,
) [3]u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const lane = b.and32(lid, b.constU32(31));
    const wid = b.shr32(lid, b.constU32(5));

    var bv = val_in;
    var bi = idx_in;
    var bs = slot_in;
    inline for ([_]u32{ 16, 8, 4, 2, 1 }) |off| {
        const pv = b.subgroupShuffleXor(tf32, bv, b.constU32(off));
        const pi = b.subgroupShuffleXor(tu32, bi, b.constU32(off));
        const ps = b.subgroupShuffleXor(tu32, bs, b.constU32(off));
        const take = b.logicalOr(b.fGt(pv, bv), b.logicalAnd(b.fEq(pv, bv), b.uLt(pi, bi)));
        bv = b.select(tf32, take, pv, bv);
        bi = b.select(tu32, take, pi, bi);
        bs = b.select(tu32, take, ps, bs);
    }
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sh_v, wid, bv);
    b.storeWorkgroup(sh_i, wid, bi);
    b.storeWorkgroup(sh_s, wid, bs);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const w_ok = b.uLt(lane, b.constU32(8));
    var gv = b.select(tf32, w_ok, b.loadWorkgroup(sh_v, b.and32(lane, b.constU32(7))), b.constF32(-3.4028234e38));
    var gi = b.select(tu32, w_ok, b.loadWorkgroup(sh_i, b.and32(lane, b.constU32(7))), b.constU32(0xFFFFFFFF));
    var gs = b.select(tu32, w_ok, b.loadWorkgroup(sh_s, b.and32(lane, b.constU32(7))), b.constU32(0));
    inline for ([_]u32{ 4, 2, 1 }) |off| {
        const pv = b.subgroupShuffleXor(tf32, gv, b.constU32(off));
        const pi = b.subgroupShuffleXor(tu32, gi, b.constU32(off));
        const ps = b.subgroupShuffleXor(tu32, gs, b.constU32(off));
        const take = b.logicalOr(b.fGt(pv, gv), b.logicalAnd(b.fEq(pv, gv), b.uLt(pi, gi)));
        gv = b.select(tf32, take, pv, gv);
        gi = b.select(tu32, take, pi, gi);
        gs = b.select(tu32, take, ps, gs);
    }
    return .{ gv, gi, gs };
}

// 16a. DFlash2 exact Top-16 Stage 0 (64 WGs/row, 256 threads/WG, thread top-2 + 16-pass WG selection). Slots
pub fn buildDflash2Top16Stage0(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sh_val = b.declareWorkgroupArray(tf32, 512);
    const sh_idx = b.declareWorkgroupArray(tu32, 512);
    const sh_rv = b.declareWorkgroupArray(tf32, 8);
    const sh_ri = b.declareWorkgroupArray(tu32, 8);
    const sh_rs = b.declareWorkgroupArray(tu32, 8);

    const logits_base = b.loadSlot(0);
    const out_vals = b.loadSlot(1);
    const out_idxs = b.loadSlot(2);
    const vocab = b.loadSlotU32Lo(3);
    const d_rows = b.loadSlotU32Hi(3);

    const gx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(gx, b.constU32(DFLASH2_TOP16_GROUPS)), b.uGe(row, d_rows)));
    b.ret();
    b.ifEnd(oob);

    const neg_inf = b.constF32(-3.4028234e38);
    const v0_v = b.declVarInit(tf32, neg_inf);
    const i0_v = b.declVarInit(tu32, b.constU32(0));
    const v1_v = b.declVarInit(tf32, neg_inf);
    const i1_v = b.declVarInit(tu32, b.constU32(0));
    const pos_v = b.declVarInit(tu32, b.uadd(b.shl32(gx, b.constU32(8)), lid));
    const stride = b.constU32(DFLASH2_TOP16_GROUPS * VEC_WG_SIZE);

    const lp = b.loopBegin();
    const idx = b.loadVar(pos_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(idx, vocab));
    const raw = b.loadF32(b.addr2D(logits_base, row, vocab, idx, 2));
    const finite = b.fEq(raw, raw);
    const val = b.select(tf32, finite, raw, neg_inf);
    const cur0 = b.loadVar(v0_v, tf32);
    const cur1 = b.loadVar(v1_v, tf32);
    var if_gt0 = b.ifBegin(b.fGt(val, cur0));
    b.storeVar(v1_v, cur0);
    b.storeVar(i1_v, b.loadVar(i0_v, tu32));
    b.storeVar(v0_v, val);
    b.storeVar(i0_v, idx);
    b.elseBegin(&if_gt0);
    const if_gt1 = b.ifBegin(b.fGt(val, cur1));
    b.storeVar(v1_v, val);
    b.storeVar(i1_v, idx);
    b.ifEnd(if_gt1);
    b.ifEnd(if_gt0);
    b.loopContinue(lp);
    b.storeVar(pos_v, b.uadd(idx, stride));
    b.loopEnd(lp);

    b.storeWorkgroup(sh_val, lid, b.loadVar(v0_v, tf32));
    b.storeWorkgroup(sh_idx, lid, b.loadVar(i0_v, tu32));
    const lid2 = b.uadd(lid, b.constU32(256));
    b.storeWorkgroup(sh_val, lid2, b.loadVar(v1_v, tf32));
    b.storeWorkgroup(sh_idx, lid2, b.loadVar(i1_v, tu32));
    b.workgroupBarrier();

    const out_base_off = b.shl32(b.uadd(b.umul(row, b.constU32(DFLASH2_TOP16_GROUPS)), gx), b.constU32(4));
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    loopCondDontUnroll(&b, lp_k, b.uLt(k, b.constU32(DFLASH2_TOP_K)));
    const a_v = b.loadWorkgroup(sh_val, lid);
    const a_i = b.loadWorkgroup(sh_idx, lid);
    const b_v = b.loadWorkgroup(sh_val, lid2);
    const b_i = b.loadWorkgroup(sh_idx, lid2);
    const pick_b = b.logicalOr(b.fGt(b_v, a_v), b.logicalAnd(b.fEq(b_v, a_v), b.uLt(b_i, a_i)));
    const res = emitWgArgmax256(&b, b.select(tf32, pick_b, b_v, a_v), b.select(tu32, pick_b, b_i, a_i), b.select(tu32, pick_b, lid2, lid), lid, sh_rv, sh_ri, sh_rs);
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const dst = b.uadd(out_base_off, k);
    b.storeF32(b.addrF32(out_vals, dst), res[0]);
    b.storeU32(b.addrU32(out_idxs, dst), res[1]);
    b.storeWorkgroup(sh_val, res[2], neg_inf);
    b.ifEnd(if_t0);
    b.workgroupBarrier();
    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(k, b.constU32(1)));
    b.loopEnd(lp_k);

    return try b.finish();
}

// 16b. DFlash2 exact Top-16 Stage 1 (1 WG/row, 256 threads merging 1024 stage-0 candidates into sorted top-16
pub fn buildDflash2Top16Stage1(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sh_val = b.declareWorkgroupArray(tf32, 1024);
    const sh_idx = b.declareWorkgroupArray(tu32, 1024);
    const sh_rv = b.declareWorkgroupArray(tf32, 8);
    const sh_ri = b.declareWorkgroupArray(tu32, 8);
    const sh_rs = b.declareWorkgroupArray(tu32, 8);

    const st_vals = b.loadSlot(0);
    const st_idxs = b.loadSlot(1);
    const out_vals = b.loadSlot(2);
    const out_idxs = b.loadSlot(3);
    const d_rows = b.loadSlotU32Lo(4);
    const hot_ids = b.loadSlot(5);
    const has_hot = b.iNotEqual(hot_ids, b.constU64(0));

    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, d_rows));
    b.ret();
    b.ifEnd(oob);

    const row_off = b.shl32(row, b.constU32(10));
    inline for (0..4) |ci| {
        const s = if (ci == 0) lid else b.uadd(lid, b.constU32(@intCast(ci * 256)));
        const g = b.uadd(row_off, s);
        b.storeWorkgroup(sh_val, s, b.loadF32(b.addrF32(st_vals, g)));
        b.storeWorkgroup(sh_idx, s, b.loadU32(b.addrU32(st_idxs, g)));
    }
    b.workgroupBarrier();

    const neg_inf = b.constF32(-3.4028234e38);
    const out_off = b.shl32(row, b.constU32(4));
    const tok_v = b.declVar(tu32);
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    loopCondDontUnroll(&b, lp_k, b.uLt(k, b.constU32(DFLASH2_TOP_K)));
    var bv = b.loadWorkgroup(sh_val, lid);
    var bi = b.loadWorkgroup(sh_idx, lid);
    var bs = lid;
    inline for (1..4) |ci| {
        const s = b.uadd(lid, b.constU32(@intCast(ci * 256)));
        const cv = b.loadWorkgroup(sh_val, s);
        const ci_id = b.loadWorkgroup(sh_idx, s);
        const pick = b.logicalOr(b.fGt(cv, bv), b.logicalAnd(b.fEq(cv, bv), b.uLt(ci_id, bi)));
        bv = b.select(tf32, pick, cv, bv);
        bi = b.select(tu32, pick, ci_id, bi);
        bs = b.select(tu32, pick, s, bs);
    }
    const res = emitWgArgmax256(&b, bv, bi, bs, lid, sh_rv, sh_ri, sh_rs);
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const dst = b.uadd(out_off, k);
    b.storeVar(tok_v, res[1]);
    const if_hot = b.ifBegin(has_hot);
    b.storeVar(tok_v, b.loadU32(b.addrU32(hot_ids, res[1])));
    b.ifEnd(if_hot);
    b.storeF32(b.addrF32(out_vals, dst), res[0]);
    b.storeU32(b.addrU32(out_idxs, dst), b.loadVar(tok_v, tu32));
    b.storeWorkgroup(sh_val, res[2], neg_inf);
    b.ifEnd(if_t0);
    b.workgroupBarrier();
    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(k, b.constU32(1)));
    b.loopEnd(lp_k);

    return try b.finish();
}

// 17. DFlash2 CandidateSelector edge scorer with post-correction softcap=30.0 (zero LDS, coalesced 128-bit F16
pub fn buildDflash2ScoreEdges(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const pred_cb = b.loadSlot(0);
    const succ_cb = b.loadSlot(1);
    const cand_ids = b.loadSlot(2);
    const cand_vals = b.loadSlot(3);
    const h_proj = b.loadSlot(4);
    const out_scores = b.loadSlot(5);
    const anchor_tok = b.loadSlotU32Lo(6);
    const d_rows = b.loadSlotU32Hi(6);

    const p = b.workgroupIdX();
    const l = b.workgroupIdY();
    const lx = b.localIdX();
    const ly = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(p, b.constU32(DFLASH2_TOP_K)), b.logicalOr(b.uGe(l, d_rows), b.logicalAnd(b.iEqual(l, b.constU32(0)), b.uGt(p, b.constU32(0))))));
    b.ret();
    b.ifEnd(oob);

    const prev_v = b.declVarInit(tu32, anchor_tok);
    const if_prev = b.ifBegin(b.uGt(l, b.constU32(0)));
    const prev_idx = b.uadd(b.shl32(b.usub(l, b.constU32(1)), b.constU32(4)), p);
    b.storeVar(prev_v, b.loadU32(b.addrU32(cand_ids, prev_idx)));
    b.ifEnd(if_prev);
    const prev_id = b.uMin(tu32, b.loadVar(prev_v, tu32), b.constU32(VOCAB_PADDED - 1));

    const r0 = b.shl32(lx, b.constU32(3));
    const rank_c = b.constU32(RANK);
    const pv_v4 = b.loadV4U32(b.addr2D(pred_cb, prev_id, rank_c, r0, 1));
    const h_addr = b.addr2D(h_proj, l, rank_c, r0, 2);
    const h0 = b.loadV4F32(h_addr);
    const h1 = b.loadV4F32(b.addrOff(h_addr, b.constU64(16)));

    var ph: [8]u32 = undefined;
    inline for (0..4) |wi| {
        const pp = b.unpackF16Pair(b.compositeExtract(tu32, pv_v4, @intCast(wi)));
        const h_vec = if (wi < 2) h0 else h1;
        const h_base: u32 = @intCast((wi & 1) * 2);
        ph[wi * 2 + 0] = b.fmul(b.compositeExtract(tf32, pp, 0), b.compositeExtract(tf32, h_vec, h_base));
        ph[wi * 2 + 1] = b.fmul(b.compositeExtract(tf32, pp, 1), b.compositeExtract(tf32, h_vec, h_base + 1));
    }

    const row_c_off = b.shl32(l, b.constU32(4));
    const out_lp = b.shl32(b.uadd(row_c_off, p), b.constU32(4));
    inline for (0..2) |ci| {
        const c = b.uadd(b.shl32(ly, b.constU32(1)), b.constU32(@intCast(ci)));
        const c_pos = b.uadd(row_c_off, c);
        const cid = b.uMin(tu32, b.loadU32(b.addrU32(cand_ids, c_pos)), b.constU32(VOCAB_PADDED - 1));
        const sv_v4 = b.loadV4U32(b.addr2D(succ_cb, cid, rank_c, r0, 1));
        var dot = b.constF32(0.0);
        inline for (0..4) |wi| {
            const sp = b.unpackF16Pair(b.compositeExtract(tu32, sv_v4, @intCast(wi)));
            dot = b.fma(ph[wi * 2 + 0], b.compositeExtract(tf32, sp, 0), dot);
            dot = b.fma(ph[wi * 2 + 1], b.compositeExtract(tf32, sp, 1), dot);
        }
        const total = reduceWave32(&b, dot);
        const if_l0 = b.ifBegin(b.iEqual(lx, b.constU32(0)));
        const unary = b.loadF32(b.addrF32(cand_vals, c_pos));
        const raw = b.fadd(unary, total);
        const capped = b.fmul(b.constF32(LOGIT_CAP_F32), emitSafeTanh(&b, b.fmul(raw, b.constF32(1.0 / LOGIT_CAP_F32))));
        b.storeF32(b.addrF32(out_scores, b.uadd(out_lp, c)), capped);
        b.ifEnd(if_l0);
    }

    return try b.finish();
}

// 18. Gather hot-vocab QK4_256 rows [n_hot, row_u32s] from target lm_head on GPU in one pass. Slots: 0=src_u32
pub fn buildDflash2GatherRowsU32(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const src_base = b.loadSlot(0);
    const ids_base = b.loadSlot(1);
    const dst_base = b.loadSlot(2);
    const n_hot = b.loadSlotU32Lo(3);
    const row_u32s = b.loadSlotU32Hi(3);

    const col = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col, row_u32s), b.uGe(row, n_hot)));
    b.ret();
    b.ifEnd(oob);

    const src_row = b.loadU32(b.addrU32(ids_base, row));
    const val = b.loadU32(b.addr2D(src_base, src_row, row_u32s, col, 2));
    b.storeU32(b.addr2D(dst_base, row, row_u32s, col, 2), val);

    return try b.finish();
}
