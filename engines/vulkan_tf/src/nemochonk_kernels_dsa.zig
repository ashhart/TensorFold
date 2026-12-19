//! NemoChonk NoPE DSA Sparse MQA (16 Q heads, 1 KV head, head_dim=256, topk=2048, indexer 4x128)
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

pub const N_HEADS: u32 = 16;
pub const HEAD_DIM: u32 = 256;
pub const IDX_HEADS: u32 = 4;
pub const IDX_HEADS_MAX: u32 = 8;
pub const IDX_DIM: u32 = 128;
pub const BF16_KV_ROW: u32 = 1024; // 256 K bf16 + 256 V bf16
pub const FP8_IX_ROW: u32 = 132; // 128 K_ix fp8 + 1 f32 scale
pub const MQA_SCALE: f32 = 0.0625; // 256^-0.5
pub const IDX_W_SCALE: f32 = 0.04419417382415922; // 128^-0.5 * 4^-0.5

/// Fused exact BF16 KV cache write + optional Indexer K LayerNorm (128, eps=1e-6) & FP8 write!
pub fn buildDsaKvIxWrite(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const part = b.declareWorkgroupArray(tf32, 8);

    const qkv_ptr = b.loadSlot(0);
    const kv_cache = b.loadSlot(1);
    const ln_w = b.loadSlot(2);
    const ln_b = b.loadSlot(3);
    const ix_cache = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const pos_start = b.loadSlotU32Hi(5);
    const qkv_stride = b.loadSlotU32Lo(6);
    const flags = b.loadSlotU32Hi(6);
    const n_heads = b.loadSlotU32Lo(7);
    const ix_eps = b.loadSlotF32Hi(7);

    const has_ix = b.iNotEqual(flags, b.constU32(0));

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const pos = b.uadd(pos_start, r);
    const qkv_row = b.addr2D(qkv_ptr, r, qkv_stride, b.constU32(0), 1);
    const q_dim = b.umul(n_heads, b.constU32(HEAD_DIM));
    const k_src = b.addrU16(qkv_row, q_dim);
    const v_src = b.addrU16(qkv_row, b.uadd(q_dim, b.constU32(HEAD_DIM)));

    // 1. Exact BF16 KV cache write (1024 B/tok: 256 K bf16 + 256 V bf16)
    const bf_dst = b.addrOff(kv_cache, b.mulU64(b.u32ToU64(pos), b.constU64(BF16_KV_ROW)));
    b.storeU16(b.addrU16(bf_dst, t), b.loadU16(b.addrU16(k_src, t)));
    b.storeU16(b.addrU16(bf_dst, b.uadd(b.constU32(256), t)), b.loadU16(b.addrU16(v_src, t)));

    // 2. Optional Indexer K LayerNorm (128 dims, eps=1e-6) + FP8 write using threads 0..127!
    const if_ix = b.ifBegin(has_ix);
    const x_v = b.declVarInit(tf32, b.constF32(0.0));
    const diff_v = b.declVarInit(tf32, b.constF32(0.0));
    const norm_v = b.declVarInit(tf32, b.constF32(0.0));
    const lt128 = b.uLt(t, b.constU32(IDX_DIM));

    const if_a = b.ifBegin(lt128);
    const x_ix = b.loadBf16AsF32(b.addrU16(qkv_row, b.uadd(b.uadd(q_dim, b.constU32(2 * HEAD_DIM)), t)));
    b.storeVar(x_v, x_ix);
    const ws = nc.reduceWave32Sum(&b, x_ix);
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, ws);
    b.ifEnd(if_l0);
    b.ifEnd(if_a);
    b.workgroupBarrier();

    const if_b = b.ifBegin(lt128);
    const tot_s = b.fadd(b.fadd(b.loadWorkgroup(part, b.constU32(0)), b.loadWorkgroup(part, b.constU32(1))), b.fadd(b.loadWorkgroup(part, b.constU32(2)), b.loadWorkgroup(part, b.constU32(3))));
    const mean = b.fmul(tot_s, b.constF32(1.0 / 128.0));
    const diff = b.fsub(b.loadVar(x_v, tf32), mean);
    b.storeVar(diff_v, diff);
    const wv = nc.reduceWave32Sum(&b, b.fmul(diff, diff));
    const if_l0b = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, wv);
    b.ifEnd(if_l0b);
    b.ifEnd(if_b);
    b.workgroupBarrier();

    const if_c = b.ifBegin(lt128);
    const tot_v = b.fadd(b.fadd(b.loadWorkgroup(part, b.constU32(0)), b.loadWorkgroup(part, b.constU32(1))), b.fadd(b.loadWorkgroup(part, b.constU32(2)), b.loadWorkgroup(part, b.constU32(3))));
    const var_val = b.fmul(tot_v, b.constF32(1.0 / 128.0));
    const rstd = b.inverseSqrt(b.fadd(var_val, ix_eps));
    const lw = b.loadBf16AsF32(b.addrU16(ln_w, t));
    const lb = b.loadBf16AsF32(b.addrU16(ln_b, t));
    const normed = nc.emitRoundBf16(&b, b.fma(b.fmul(b.loadVar(diff_v, tf32), rstd), lw, lb));
    b.storeVar(norm_v, normed);
    const wam = nc.reduceWave32Max(&b, b.fAbs(normed));
    const if_l0c = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(part, sg, wam);
    b.ifEnd(if_l0c);
    b.ifEnd(if_c);
    b.workgroupBarrier();

    const if_d = b.ifBegin(lt128);
    const amax = b.fMax(b.fMax(b.loadWorkgroup(part, b.constU32(0)), b.loadWorkgroup(part, b.constU32(1))), b.fMax(b.loadWorkgroup(part, b.constU32(2)), b.loadWorkgroup(part, b.constU32(3))));
    const e8 = nc.emitAmaxToE8m0(&b, b.fMax(amax, b.constF32(1e-10)));
    const sc = nc.emitE8m0(&b, e8);
    const is_zero = b.logicalOr(b.iEqual(e8, b.constU32(0)), b.fEq(sc, b.constF32(0.0)));
    const inv = b.select(tf32, is_zero, b.constF32(0.0), b.fdiv(b.constF32(1.0), sc));
    const ix_dst = b.addrOff(ix_cache, b.mulU64(b.u32ToU64(pos), b.constU64(FP8_IX_ROW)));
    b.storeU8(b.addrU8(ix_dst, t), nc.emitFp8Quant(&b, b.fmul(b.loadVar(norm_v, tf32), inv)));
    const if_t0 = b.ifBegin(b.iEqual(t, b.constU32(0)));
    b.storeF32(b.addrOff(ix_dst, b.constU64(128)), b.select(tf32, b.iEqual(e8, b.constU32(0)), b.constF32(0.0), sc));
    b.ifEnd(if_t0);
    b.ifEnd(if_d);
    b.ifEnd(if_ix);

    return try b.finish();
}

/// Indexer dynamic-head (<= 8) FP8 scoring for sub-batch row `r_loc` (global row `r = row_base + r_loc`).
pub fn buildDsaIxScores(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 128, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sq = b.declareWorkgroupArray(tf32, IDX_HEADS_MAX * IDX_DIM);
    const sw = b.declareWorkgroupArray(tf32, IDX_HEADS_MAX);

    const q_ix = b.loadSlot(0);
    const w_ix = b.loadSlot(1);
    const ix_cache = b.loadSlot(2);
    const scores = b.loadSlot(3);
    const sub_rows = b.loadSlotU32Lo(4);
    const row_base = b.loadSlotU32Hi(4);
    const pos_start = b.loadSlotU32Lo(5);
    const slot_keys = b.loadSlotU32Hi(5);
    const tree_mask_ptr = b.loadSlot(6);
    const tree_mode = b.iNotEqual(b.loadSlotU32Lo(7), b.constU32(0));
    const ix_heads = b.loadSlotU32Hi(7);
    const ix_w_scale = b.loadSlotF32Lo(8);

    const r_loc = b.workgroupIdY();
    const tid = b.localIdX();
    const sg = b.shr32(tid, b.constU32(5));
    const lane = b.and32(tid, b.constU32(31));

    const oob_r = b.ifBegin(b.uGe(r_loc, sub_rows));
    b.ret();
    b.ifEnd(oob_r);

    const r = b.uadd(row_base, r_loc);
    const tree_base = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(16))), pos_start);
    const tree_len = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(17))), b.constU32(0));
    const row_mask = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, r)), b.constU32(0xFFFFFFFF));
    const c_end = b.select(tu32, tree_mode, b.uadd(tree_base, tree_len), b.uadd(b.uadd(pos_start, r), b.constU32(1)));
    const j_base = b.shl32(b.workgroupIdX(), b.constU32(2));
    const oob_j = b.ifBegin(b.uGe(j_base, c_end));
    b.ret();
    b.ifEnd(oob_j);

    // Cooperatively load q_ix[r, 0..ix_heads*128) and w_ix[r, 0..ix_heads).
    const q_stride = b.umul(ix_heads, b.constU32(IDX_DIM));
    const hc_v = b.declVarInit(tu32, b.constU32(0));
    const lp_ld = b.loopBegin();
    const hc = b.loadVar(hc_v, tu32);
    b.loopCond(lp_ld, b.uLt(hc, ix_heads));
    const idx = b.uadd(tid, b.umul(hc, b.constU32(IDX_DIM)));
    b.storeWorkgroup(sq, idx, b.loadBf16AsF32(b.addr2D(q_ix, r, q_stride, idx, 1)));
    b.loopContinue(lp_ld);
    b.storeVar(hc_v, b.uadd(hc, b.constU32(1)));
    b.loopEnd(lp_ld);
    const if_w = b.ifBegin(b.uLt(tid, ix_heads));
    b.storeWorkgroup(sw, tid, b.fmul(b.loadBf16AsF32(b.addr2D(w_ix, r, ix_heads, tid, 1)), ix_w_scale));
    b.ifEnd(if_w);
    b.workgroupBarrier();

    const j = b.uadd(j_base, sg);
    const oob_k = b.ifBegin(b.uGe(j, c_end));
    b.ret();
    b.ifEnd(oob_k);

    const kp = b.addrOff(ix_cache, b.mulU64(b.u32ToU64(j), b.constU64(FP8_IX_ROW)));
    const ksc256 = b.fmul(b.loadF32(b.addrOff(kp, b.constU64(128))), b.constF32(256.0));
    const kw = b.loadU32(b.addrU32(kp, lane));
    const kv = nc.emitE4m3x4(&b, kw, ksc256);

    const l4 = b.shl32(lane, b.constU32(2));
    const tot_v = b.declVarInit(tf32, b.constF32(0.0));
    const hs_v = b.declVarInit(tu32, b.constU32(0));
    const lp_sc = b.loopBegin();
    const hs = b.loadVar(hs_v, tu32);
    nc.loopCondDontUnroll(&b, lp_sc, b.uLt(hs, ix_heads));
    const qbase = b.uadd(b.umul(hs, b.constU32(IDX_DIM)), l4);
    var d = b.fmul(b.loadWorkgroup(sq, qbase), kv[0]);
    d = b.fma(b.loadWorkgroup(sq, b.uadd(qbase, b.constU32(1))), kv[1], d);
    d = b.fma(b.loadWorkgroup(sq, b.uadd(qbase, b.constU32(2))), kv[2], d);
    d = b.fma(b.loadWorkgroup(sq, b.uadd(qbase, b.constU32(3))), kv[3], d);
    d = nc.reduceWave32Sum(&b, d);
    const pos_d = b.fMax(d, b.constF32(0.0));
    b.storeVar(tot_v, b.fma(b.loadWorkgroup(sw, hs), pos_d, b.loadVar(tot_v, tf32)));
    b.loopContinue(lp_sc);
    b.storeVar(hs_v, b.uadd(hs, b.constU32(1)));
    b.loopEnd(lp_sc);
    const total = b.loadVar(tot_v, tf32);

    const in_tr = b.logicalAnd(tree_mode, b.uGe(j, tree_base));
    const ok_tr = b.logicalOr(b.logicalNot(in_tr), b.iNotEqual(b.and32(b.shr32(row_mask, b.select(tu32, in_tr, b.usub(j, tree_base), b.constU32(0))), b.constU32(1)), b.constU32(0)));
    const final_score = b.select(tf32, ok_tr, total, b.constF32(-std.math.inf(f32)));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(scores, r_loc, slot_keys, j, 2), final_score);
    b.ifEnd(if_l0);

    return try b.finish();
}

/// Exact 256-bin IEEE float radix threshold Top-2048 selection!
pub fn buildDsaIxTopk(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const hist = b.declareWorkgroupArray(tu32, 256);
    const meta = b.declareWorkgroupArray(tu32, 4); // [0]=out_cnt, [1]=thresh_prefix, [2]=target

    const scores = b.loadSlot(0);
    const topk_idx = b.loadSlot(1);
    const sub_rows = b.loadSlotU32Lo(2);
    const row_base = b.loadSlotU32Hi(2);
    const pos_start = b.loadSlotU32Lo(3);
    const slot_keys = b.loadSlotU32Hi(3);
    const topk = b.loadSlotU32Lo(4);
    const tree_end = b.loadSlotU32Hi(4);

    const r_loc = b.workgroupIdX();
    const t = b.localIdX();
    const oob = b.ifBegin(b.uGe(r_loc, sub_rows));
    b.ret();
    b.ifEnd(oob);

    const r = b.uadd(row_base, r_loc);
    const c_end = b.select(tu32, b.uGt(tree_end, b.constU32(0)), tree_end, b.uadd(b.uadd(pos_start, r), b.constU32(1)));
    const dst = b.addr2D(topk_idx, r, topk, b.constU32(0), 2);

    const if_small = b.ifBegin(b.uLe(c_end, topk));
    const j0_v = b.declVarInit(tu32, t);
    const lp_sm = b.loopBegin();
    const j0 = b.loadVar(j0_v, tu32);
    b.loopCond(lp_sm, b.uLt(j0, c_end));
    b.storeU32(b.addrU32(dst, j0), j0);
    b.loopContinue(lp_sm);
    b.storeVar(j0_v, b.uadd(b.loadVar(j0_v, tu32), b.constU32(256)));
    b.loopEnd(lp_sm);
    b.ret();
    b.ifEnd(if_small);

    const sr = b.addr2D(scores, r_loc, slot_keys, b.constU32(0), 2);
    const if_init = b.ifBegin(b.iEqual(t, b.constU32(0)));
    b.storeWorkgroup(meta, b.constU32(0), b.constU32(0));
    b.storeWorkgroup(meta, b.constU32(1), b.constU32(0));
    b.storeWorkgroup(meta, b.constU32(2), topk);
    b.ifEnd(if_init);
    b.workgroupBarrier();

    const mp_v = b.declVarInit(tu32, b.constU32(0));
    const mm_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVar(tu32);

    inline for (.{ 24, 16, 8, 0 }) |shift| {
        b.storeWorkgroup(hist, t, b.constU32(0));
        b.workgroupBarrier();

        const mp = b.loadVar(mp_v, tu32);
        const mm = b.loadVar(mm_v, tu32);
        b.storeVar(j_v, t);
        const lp_h = b.loopBegin();
        const j = b.loadVar(j_v, tu32);
        b.loopCond(lp_h, b.uLt(j, c_end));
        const fb = b.loadU32(b.addrU32(sr, j));
        const is_neg = b.iNotEqual(b.and32(fb, b.constU32(0x80000000)), b.constU32(0));
        const ord = b.select(tu32, is_neg, b.bitNot(tu32, fb), b.xor32(fb, b.constU32(0x80000000)));
        const if_m = b.ifBegin(b.iEqual(b.and32(ord, mm), mp));
        const bin = b.and32(b.shr32(ord, b.constU32(shift)), b.constU32(0xFF));
        _ = b.atomicAddWorkgroup(hist, bin, b.constU32(1));
        b.ifEnd(if_m);
        b.loopContinue(lp_h);
        b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(256)));
        b.loopEnd(lp_h);
        b.workgroupBarrier();

        const if_scan = b.ifBegin(b.iEqual(t, b.constU32(0)));
        const acc_v = b.declVarInit(tu32, b.constU32(0));
        const chosen_v = b.declVarInit(tu32, b.constU32(0));
        const targ = b.loadWorkgroup(meta, b.constU32(2));
        const bi_v = b.declVarInit(tu32, b.constU32(255));
        const lp_b = b.loopBegin();
        const bi = b.loadVar(bi_v, tu32);
        b.loopCond(lp_b, b.uLe(bi, b.constU32(255)));
        const c = b.loadWorkgroup(hist, bi);
        const acc = b.loadVar(acc_v, tu32);
        const if_hit = b.ifBegin(b.uGe(b.uadd(acc, c), targ));
        b.storeVar(chosen_v, bi);
        b.storeWorkgroup(meta, b.constU32(2), b.usub(targ, acc));
        b.loopBreak(lp_b);
        b.ifEnd(if_hit);
        b.storeVar(acc_v, b.uadd(acc, c));
        b.loopContinue(lp_b);
        b.storeVar(bi_v, b.usub(b.loadVar(bi_v, tu32), b.constU32(1)));
        b.loopEnd(lp_b);
        b.storeWorkgroup(meta, b.constU32(1), b.loadVar(chosen_v, tu32));
        b.ifEnd(if_scan);
        b.workgroupBarrier();

        const chosen = b.loadWorkgroup(meta, b.constU32(1));
        b.storeVar(mp_v, b.or32(mp, b.shl32(chosen, b.constU32(shift))));
        b.storeVar(mm_v, b.or32(mm, b.shl32(b.constU32(0xFF), b.constU32(shift))));
    }

    const kth = b.loadVar(mp_v, tu32);
    // Pass 1: strictly > kth
    b.storeVar(j_v, t);
    const lp_gt = b.loopBegin();
    const jg = b.loadVar(j_v, tu32);
    b.loopCond(lp_gt, b.uLt(jg, c_end));
    const fb1 = b.loadU32(b.addrU32(sr, jg));
    const is_n1 = b.iNotEqual(b.and32(fb1, b.constU32(0x80000000)), b.constU32(0));
    const ord1 = b.select(tu32, is_n1, b.bitNot(tu32, fb1), b.xor32(fb1, b.constU32(0x80000000)));
    const if_gt = b.ifBegin(b.uGt(ord1, kth));
    const pos1 = b.atomicAddWorkgroup(meta, b.constU32(0), b.constU32(1));
    const if_p1 = b.ifBegin(b.uLt(pos1, topk));
    b.storeU32(b.addrU32(dst, pos1), jg);
    b.ifEnd(if_p1);
    b.ifEnd(if_gt);
    b.loopContinue(lp_gt);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(256)));
    b.loopEnd(lp_gt);
    b.workgroupBarrier();

    // Pass 2: equal == kth to fill remaining slots up to topk
    b.storeVar(j_v, t);
    const lp_eq = b.loopBegin();
    const je = b.loadVar(j_v, tu32);
    b.loopCond(lp_eq, b.uLt(je, c_end));
    const fb2 = b.loadU32(b.addrU32(sr, je));
    const is_n2 = b.iNotEqual(b.and32(fb2, b.constU32(0x80000000)), b.constU32(0));
    const ord2 = b.select(tu32, is_n2, b.bitNot(tu32, fb2), b.xor32(fb2, b.constU32(0x80000000)));
    const if_eq = b.ifBegin(b.iEqual(ord2, kth));
    const pos2 = b.atomicAddWorkgroup(meta, b.constU32(0), b.constU32(1));
    const if_p2 = b.ifBegin(b.uLt(pos2, topk));
    b.storeU32(b.addrU32(dst, pos2), je);
    b.ifEnd(if_p2);
    b.ifEnd(if_eq);
    b.loopContinue(lp_eq);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(256)));
    b.loopEnd(lp_eq);

    return try b.finish();
}

/// Compact accepted Tree MTP rows in exact BF16 KV cache (+ optional FP8 IX cache) in-place!
pub fn buildDsaKvCompact(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();

    const kv_cache = b.loadSlot(0);
    const ix_cache = b.loadSlot(1);
    const path_ptr = b.loadSlot(2);
    const pos_start = b.loadSlotU32Lo(3);
    const landed = b.loadSlotU32Hi(3);
    const has_ix = b.iNotEqual(b.loadSlotU32Lo(4), b.constU32(0));
    const t = b.localIdX();

    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(j, landed));

    const src_off = b.loadU32(b.addrU32(path_ptr, j));
    const if_mv = b.ifBegin(b.iNotEqual(src_off, j));
    const src_pos = b.uadd(pos_start, src_off);
    const dst_pos = b.uadd(pos_start, j);
    const kv_src = b.addrOff(kv_cache, b.mulU64(b.u32ToU64(src_pos), b.constU64(BF16_KV_ROW)));
    const kv_dst = b.addrOff(kv_cache, b.mulU64(b.u32ToU64(dst_pos), b.constU64(BF16_KV_ROW)));
    b.storeU16(b.addrU16(kv_dst, t), b.loadU16(b.addrU16(kv_src, t)));
    b.storeU16(b.addrU16(kv_dst, b.uadd(b.constU32(256), t)), b.loadU16(b.addrU16(kv_src, b.uadd(b.constU32(256), t))));

    const if_ix = b.ifBegin(b.logicalAnd(has_ix, b.uLt(t, b.constU32(33))));
    const ix_src = b.addrOff(ix_cache, b.mulU64(b.u32ToU64(src_pos), b.constU64(FP8_IX_ROW)));
    const ix_dst = b.addrOff(ix_cache, b.mulU64(b.u32ToU64(dst_pos), b.constU64(FP8_IX_ROW)));
    b.storeU32(b.addrU32(ix_dst, t), b.loadU32(b.addrU32(ix_src, t)));
    b.ifEnd(if_ix);
    b.ifEnd(if_mv);

    b.workgroupBarrier();
    b.loopContinue(lp);
    b.storeVar(j_v, b.uadd(j, b.constU32(1)));
    b.loopEnd(lp);
    return try b.finish();
}
