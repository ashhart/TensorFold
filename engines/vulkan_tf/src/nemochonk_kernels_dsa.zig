//! NemoChonk NoPE DSA Sparse MQA (16 Q heads, 1 KV head, head_dim=256, topk=2048, indexer 4x128):
//! - Fused exact BF16 KV (1024 B/tok) + exact BF16 Indexer K LayerNorm (256 B/tok) cache write
//! - Exact BF16 Indexer 4-head scoring (decode/tree path)
//! - 2-pass 11-bit radix top-2048 selection (2048 bins, parallel subgroupExclusiveIAdd, v4u32 loads, 1-pass extract!)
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
pub const BF16_IX_ROW: u32 = 256; // 128 K_ix exact bf16 (ZERO FP8 quant!)
pub const MQA_SCALE: f32 = 0.0625; // 256^-0.5
pub const IDX_W_SCALE: f32 = 0.04419417382415922; // 128^-0.5 * 4^-0.5

/// Fused exact BF16 KV cache write + optional exact BF16 Indexer K LayerNorm (128, eps=1e-6) write!
/// Slots: 0=qkv(bf16[rows, qkv_stride]), 1=kv_cache, 2=ln_w(bf16[128]), 3=ln_b(bf16[128]),
///        4=ix_cache, 5=(rows, pos_start), 6=(qkv_stride, has_ix).
/// Grid: (rows, 1, 1), Local: (256, 1, 1) = 8 wave32s.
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

    // 2. Optional exact BF16 Indexer K LayerNorm (128 dims, eps=1e-6) using threads 0..127!
    const if_ix = b.ifBegin(has_ix);
    const x_v = b.declVarInit(tf32, b.constF32(0.0));
    const diff_v = b.declVarInit(tf32, b.constF32(0.0));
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
    const normed = b.fma(b.fmul(b.loadVar(diff_v, tf32), rstd), lw, lb);
    const ix_dst = b.addrOff(ix_cache, b.mulU64(b.u32ToU64(pos), b.constU64(BF16_IX_ROW)));
    b.storeF32AsBf16(b.addrU16(ix_dst, t), normed);
    b.ifEnd(if_c);
    b.ifEnd(if_ix);

    return try b.finish();
}

/// Exact BF16 Indexer 4-head scoring for decode & tree verify (128 threads = 4 wave32s, 1 key/wave, v4u32 loads).
/// Slots: 0=q_ix(bf16[rows,512]), 1=w_ix(bf16[rows,4]), 2=ix_cache(bf16[ctx,128]), 3=scores(f32[sub_rows, stride]),
///        4=(sub_rows, row_base), 5=(pos_start, scores_stride), 6=(topk, tree_mode), 7=tree_mask(u32[18]).
/// Grid: (ceil(active_len / 4), sub_rows, 1), Local: (128, 1, 1).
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
    const scores_stride = b.loadSlotU32Hi(5);
    const topk = b.loadSlotU32Lo(6);
    const tree_mode = b.iNotEqual(b.loadSlotU32Hi(6), b.constU32(0));
    const tree_mask_ptr = b.loadSlot(7);
    const ix_heads = b.loadSlotU32Lo(8);
    const ix_w_scale = b.loadSlotF32Hi(8);

    const r_loc = b.workgroupIdY();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r_loc, sub_rows));
    b.ret();
    b.ifEnd(oob);

    const r = b.uadd(row_base, r_loc);
    const tree_base = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(16))), b.constU32(0));
    const tree_len = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(17))), b.constU32(0));
    const row_mask = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, r)), b.constU32(0xFFFFFFFF));
    const c_end = b.select(tu32, tree_mode, b.uadd(tree_base, tree_len), b.uadd(b.uadd(pos_start, r), b.constU32(1)));

    const j = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), sg);
    const skip = b.ifBegin(b.uLe(c_end, topk));
    b.ret();
    b.ifEnd(skip);

    const q_stride = b.umul(ix_heads, b.constU32(IDX_DIM));
    const q_row = b.addr2D(q_ix, r, q_stride, b.constU32(0), 1);
    inline for (0..IDX_HEADS_MAX) |c| {
        const if_qh = b.ifBegin(b.uLt(b.constU32(c), ix_heads));
        const idx = b.uadd(t, b.constU32(c * IDX_DIM));
        b.storeWorkgroup(sq, idx, b.loadBf16AsF32(b.addrU16(q_row, idx)));
        b.ifEnd(if_qh);
    }
    const if_w = b.ifBegin(b.uLt(t, ix_heads));
    const wr = b.addr2D(w_ix, r, ix_heads, t, 1);
    b.storeWorkgroup(sw, t, b.fmul(b.loadBf16AsF32(wr), ix_w_scale));
    b.ifEnd(if_w);
    b.workgroupBarrier();

    const if_j = b.ifBegin(b.uLt(j, c_end));
    const k_row = b.addrOff(ix_cache, b.mulU64(b.u32ToU64(j), b.constU64(BF16_IX_ROW)));
    const l4 = b.shl32(lane, b.constU32(2));
    const kv = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addrU16(k_row, l4)));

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
    const acc = b.loadVar(tot_v, tf32);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const in_tree = b.logicalAnd(tree_mode, b.uGe(j, tree_base));
    const bit_ok = b.iNotEqual(b.and32(b.shr32(row_mask, b.select(tu32, in_tree, b.usub(j, tree_base), b.constU32(0))), b.constU32(1)), b.constU32(0));
    const sc_final = b.select(tf32, b.logicalAnd(in_tree, b.logicalNot(bit_ok)), b.constF32(-std.math.inf(f32)), acc);
    b.storeF32(b.addr2D(scores, r_loc, scores_stride, j, 2), sc_final);
    b.ifEnd(if_l0);
    b.ifEnd(if_j);

    return try b.finish();
}

fn emitF32Ord(b: *Builder, fb: u32) u32 {
    const tu32 = b.typeU32();
    const is_neg = b.iNotEqual(b.and32(fb, b.constU32(0x80000000)), b.constU32(0));
    return b.select(tu32, is_neg, b.bitNot(tu32, fb), b.xor32(fb, b.constU32(0x80000000)));
}

/// Descending parallel histogram bin finder (256 threads = 8 wave32s, `nbins` = 2048 or 1024).
fn emitFindBinDesc(
    b: *Builder,
    hist: u32,
    sg_tot: u32,
    meta: u32,
    t: u32,
    sg: u32,
    lane: u32,
    comptime nbins: u32,
    cur_target: u32,
) void {
    const tu32 = b.typeU32();
    const per_t: u32 = nbins >> 8;
    const hi_bin = b.usub(b.constU32(nbins - 1), b.umul(t, b.constU32(per_t)));
    var my_sum = b.constU32(0);
    inline for (0..per_t) |k| {
        const bi = if (k == 0) hi_bin else b.usub(hi_bin, b.constU32(k));
        my_sum = b.uadd(my_sum, b.loadWorkgroup(hist, bi));
    }
    const excl = b.subgroupExclusiveIAdd(tu32, my_sum);
    const if_l31 = b.ifBegin(b.iEqual(lane, b.constU32(31)));
    b.storeWorkgroup(sg_tot, sg, b.uadd(excl, my_sum));
    b.ifEnd(if_l31);
    b.workgroupBarrier();

    var sg_off = b.constU32(0);
    inline for (0..8) |g| {
        sg_off = b.uadd(sg_off, b.select(tu32, b.uLt(b.constU32(g), sg), b.loadWorkgroup(sg_tot, b.constU32(g)), b.constU32(0)));
    }
    const base = b.uadd(sg_off, excl);
    const if_hit = b.ifBegin(b.logicalAnd(b.uLt(base, cur_target), b.uGe(b.uadd(base, my_sum), cur_target)));
    const acc_v = b.declVarInit(tu32, base);
    const found_v = b.declVarInit(tu32, b.constU32(0));
    inline for (0..per_t) |k| {
        const if_nf = b.ifBegin(b.iEqual(b.loadVar(found_v, tu32), b.constU32(0)));
        const bi = if (k == 0) hi_bin else b.usub(hi_bin, b.constU32(k));
        const c = b.loadWorkgroup(hist, bi);
        const acc = b.loadVar(acc_v, tu32);
        const if_eq = b.ifBegin(b.uGe(b.uadd(acc, c), cur_target));
        b.storeWorkgroup(meta, b.constU32(2), bi);
        b.storeWorkgroup(meta, b.constU32(3), c);
        b.storeWorkgroup(meta, b.constU32(4), b.usub(cur_target, acc));
        b.storeVar(found_v, b.constU32(1));
        b.ifEnd(if_eq);
        b.storeVar(acc_v, b.uadd(acc, c));
        b.ifEnd(if_nf);
    }
    b.ifEnd(if_hit);
    b.workgroupBarrier();
}

/// 2-pass 11-bit exact IEEE float radix top-2048 selection (+ optional 10-bit tie pass, v4u32 loads, 1-pass extract!).
/// Slots: 0=scores(f32[sub_rows, scores_stride]), 1=topk_idx(u32[rows, topk]),
///        2=(sub_rows, row_base), 3=(pos_start, scores_stride), 4=(topk, tree_mode), 5=tree_mask(u32[18]).
/// Grid: (sub_rows, 1, 1), Local: (256, 1, 1).
pub fn buildDsaIxTopk(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const hist = b.declareWorkgroupArray(tu32, 2048); // 8 KiB
    const sg_tot = b.declareWorkgroupArray(tu32, 8);
    const meta = b.declareWorkgroupArray(tu32, 6); // 0=out_cnt, 1=eq_cnt, 2=chosen, 3=cnt, 4=target

    const scores = b.loadSlot(0);
    const topk_idx = b.loadSlot(1);
    const sub_rows = b.loadSlotU32Lo(2);
    const row_base = b.loadSlotU32Hi(2);
    const pos_start = b.loadSlotU32Lo(3);
    const scores_stride = b.loadSlotU32Hi(3);
    const topk = b.loadSlotU32Lo(4);
    const tree_mode = b.iNotEqual(b.loadSlotU32Hi(4), b.constU32(0));
    const tree_mask_ptr = b.loadSlot(5);

    const r_loc = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r_loc, sub_rows));
    b.ret();
    b.ifEnd(oob);

    const r = b.uadd(row_base, r_loc);
    const tree_base = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(16))), b.constU32(0));
    const tree_len = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(17))), b.constU32(0));
    const c_end = b.select(tu32, tree_mode, b.uadd(tree_base, tree_len), b.uadd(b.uadd(pos_start, r), b.constU32(1)));
    const dst = b.addr2D(topk_idx, r, topk, b.constU32(0), 2);

    const if_small = b.ifBegin(b.uLe(c_end, topk));
    const j0_v = b.declVarInit(tu32, t);
    const lp_sm = b.loopBegin();
    const j0 = b.loadVar(j0_v, tu32);
    b.loopCond(lp_sm, b.uLt(j0, c_end));
    b.storeU32(b.addrU32(dst, j0), j0);
    b.loopContinue(lp_sm);
    b.storeVar(j0_v, b.uadd(j0, b.constU32(256)));
    b.loopEnd(lp_sm);
    b.ret();
    b.ifEnd(if_small);

    const sr = b.addr2D(scores, r_loc, scores_stride, b.constU32(0), 2);
    const n4 = b.shr32(c_end, b.constU32(2));
    const tail_base = b.shl32(n4, b.constU32(2));

    const if_init = b.ifBegin(b.iEqual(t, b.constU32(0)));
    b.storeWorkgroup(meta, b.constU32(0), b.constU32(0));
    b.storeWorkgroup(meta, b.constU32(1), b.constU32(0));
    b.ifEnd(if_init);

    const mp_v = b.declVarInit(tu32, b.constU32(0));
    const mm_v = b.declVarInit(tu32, b.constU32(0));
    const targ_v = b.declVarInit(tu32, topk);
    const cnt_v = b.declVarInit(tu32, c_end);
    const j_v = b.declVar(tu32);

    // Pass 1: bits [31:21] (2048 bins), Pass 2: bits [20:10] (2048 bins), Pass 3 (rare ties): bits [9:0] (1024 bins)
    inline for (.{ .{ 21, 2048, 0x7FF }, .{ 10, 2048, 0x7FF }, .{ 0, 1024, 0x3FF } }, 0..) |spec, pi| {
        const shift: u32 = spec[0];
        const nbins: u32 = spec[1];
        const bmask: u32 = spec[2];
        const need = if (pi == 0) b.constBool(true) else b.uGt(b.loadVar(cnt_v, tu32), b.loadVar(targ_v, tu32));
        const if_pass = b.ifBegin(need);
        inline for (0..(nbins / 256)) |zi| {
            b.storeWorkgroup(hist, b.uadd(t, b.constU32(zi * 256)), b.constU32(0));
        }
        b.workgroupBarrier();

        const mp = b.loadVar(mp_v, tu32);
        const mm = b.loadVar(mm_v, tu32);
        b.storeVar(j_v, t);
        const lp4 = b.loopBegin();
        const j4 = b.loadVar(j_v, tu32);
        nc.loopCondDontUnroll(&b, lp4, b.uLt(j4, n4));
        const v4 = b.loadV4U32(b.addrOff(sr, b.shlU64(b.u32ToU64(j4), 4)));
        inline for (0..4) |wi| {
            const ord = emitF32Ord(&b, b.compositeExtract(tu32, v4, wi));
            if (pi == 0) {
                _ = b.atomicAddWorkgroup(hist, b.shr32(ord, b.constU32(shift)), b.constU32(1));
            } else {
                const if_m = b.ifBegin(b.iEqual(b.and32(ord, mm), mp));
                const bin = b.and32(b.shr32(ord, b.constU32(shift)), b.constU32(bmask));
                _ = b.atomicAddWorkgroup(hist, bin, b.constU32(1));
                b.ifEnd(if_m);
            }
        }
        b.loopContinue(lp4);
        b.storeVar(j_v, b.uadd(j4, b.constU32(256)));
        b.loopEnd(lp4);

        const jt = b.uadd(tail_base, t);
        const if_tl = b.ifBegin(b.uLt(jt, c_end));
        const ord_t = emitF32Ord(&b, b.loadU32(b.addrU32(sr, jt)));
        if (pi == 0) {
            _ = b.atomicAddWorkgroup(hist, b.shr32(ord_t, b.constU32(shift)), b.constU32(1));
        } else {
            const if_mt = b.ifBegin(b.iEqual(b.and32(ord_t, mm), mp));
            _ = b.atomicAddWorkgroup(hist, b.and32(b.shr32(ord_t, b.constU32(shift)), b.constU32(bmask)), b.constU32(1));
            b.ifEnd(if_mt);
        }
        b.ifEnd(if_tl);
        b.workgroupBarrier();

        emitFindBinDesc(&b, hist, sg_tot, meta, t, sg, lane, nbins, b.loadVar(targ_v, tu32));
        const chosen = b.loadWorkgroup(meta, b.constU32(2));
        b.storeVar(cnt_v, b.loadWorkgroup(meta, b.constU32(3)));
        b.storeVar(targ_v, b.loadWorkgroup(meta, b.constU32(4)));
        b.storeVar(mp_v, b.or32(mp, b.shl32(chosen, b.constU32(shift))));
        b.storeVar(mm_v, b.or32(mm, b.shl32(b.constU32(bmask), b.constU32(shift))));
        b.ifEnd(if_pass);
    }

    // 1-pass vectorized extract: ord > hi_bound -> [0..gt_base), ord in [lo_bound..hi_bound] -> [gt_base..topk)
    const lo_b = b.loadVar(mp_v, tu32);
    const hi_b = b.or32(lo_b, b.bitNot(tu32, b.loadVar(mm_v, tu32)));
    const eq_need = b.loadVar(targ_v, tu32);
    const eq_base = b.usub(topk, eq_need);

    b.storeVar(j_v, t);
    const lpe4 = b.loopBegin();
    const je4 = b.loadVar(j_v, tu32);
    nc.loopCondDontUnroll(&b, lpe4, b.uLt(je4, n4));
    const ev4 = b.loadV4U32(b.addrOff(sr, b.shlU64(b.u32ToU64(je4), 4)));
    const j_base = b.shl32(je4, b.constU32(2));
    inline for (0..4) |wi| {
        const j_idx = b.uadd(j_base, b.constU32(wi));
        const ord = emitF32Ord(&b, b.compositeExtract(tu32, ev4, wi));
        var if_gt = b.ifBegin(b.uGt(ord, hi_b));
        const p1 = b.atomicAddWorkgroup(meta, b.constU32(0), b.constU32(1));
        const if_p1 = b.ifBegin(b.uLt(p1, eq_base));
        b.storeU32(b.addrU32(dst, p1), j_idx);
        b.ifEnd(if_p1);
        b.elseBegin(&if_gt);
        const if_eq = b.ifBegin(b.uGe(ord, lo_b));
        const p2 = b.atomicAddWorkgroup(meta, b.constU32(1), b.constU32(1));
        const if_p2 = b.ifBegin(b.uLt(p2, eq_need));
        b.storeU32(b.addrU32(dst, b.uadd(eq_base, p2)), j_idx);
        b.ifEnd(if_p2);
        b.ifEnd(if_eq);
        b.ifEnd(if_gt);
    }
    b.loopContinue(lpe4);
    b.storeVar(j_v, b.uadd(je4, b.constU32(256)));
    b.loopEnd(lpe4);

    const je_t = b.uadd(tail_base, t);
    const if_etl = b.ifBegin(b.uLt(je_t, c_end));
    const ord_e = emitF32Ord(&b, b.loadU32(b.addrU32(sr, je_t)));
    var if_gt2 = b.ifBegin(b.uGt(ord_e, hi_b));
    const p1t = b.atomicAddWorkgroup(meta, b.constU32(0), b.constU32(1));
    const if_p1t = b.ifBegin(b.uLt(p1t, eq_base));
    b.storeU32(b.addrU32(dst, p1t), je_t);
    b.ifEnd(if_p1t);
    b.elseBegin(&if_gt2);
    const if_eq2 = b.ifBegin(b.uGe(ord_e, lo_b));
    const p2t = b.atomicAddWorkgroup(meta, b.constU32(1), b.constU32(1));
    const if_p2t = b.ifBegin(b.uLt(p2t, eq_need));
    b.storeU32(b.addrU32(dst, b.uadd(eq_base, p2t)), je_t);
    b.ifEnd(if_p2t);
    b.ifEnd(if_eq2);
    b.ifEnd(if_gt2);
    b.ifEnd(if_etl);

    return try b.finish();
}

/// Compact accepted Tree MTP rows in exact BF16 KV cache (+ optional exact BF16 IX cache) in-place!
/// Slots: 0=kv_cache, 1=ix_cache, 2=path_idx(u32[16]), 3=(pos_start, landed), 4=(has_ix, 0).
/// Grid: (1, 1, 1), Local: (256, 1, 1).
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

    const if_ix = b.ifBegin(b.logicalAnd(has_ix, b.uLt(t, b.constU32(64))));
    const ix_src = b.addrOff(ix_cache, b.mulU64(b.u32ToU64(src_pos), b.constU64(BF16_IX_ROW)));
    const ix_dst = b.addrOff(ix_cache, b.mulU64(b.u32ToU64(dst_pos), b.constU64(BF16_IX_ROW)));
    b.storeU32(b.addrU32(ix_dst, t), b.loadU32(b.addrU32(ix_src, t)));
    b.ifEnd(if_ix);
    b.ifEnd(if_mv);

    b.workgroupBarrier();
    b.loopContinue(lp);
    b.storeVar(j_v, b.uadd(j, b.constU32(1)));
    b.loopEnd(lp);
    return try b.finish();
}
