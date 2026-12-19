//! NemoChonk RDNA 3.5 WMMA DSA prefill kernels (100% exact BF16 KV + exact BF16 ix_cache):
//!   - `buildDsaIxScoresWmma`: 32x64 WMMA 4-head indexer scoring w/ causal & non-sparse tile skip
//!   - `buildDsaMqaWmma`:      BK=32 blocked WMMA Flash-MQA (16 Q-heads x 32 keys x D=256, 32x fewer barriers!)
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const kdense = @import("nemochonk_kernels_dense.zig");
const kdsa = @import("nemochonk_kernels_dsa.zig");

const Builder = spv.Builder;
const bf16V4ToLdsV4 = kdense.bf16V4ToLdsV4;
const N_HEADS = kdsa.N_HEADS;
const HEAD_DIM = kdsa.HEAD_DIM;
const IDX_HEADS = kdsa.IDX_HEADS;
const IDX_DIM = kdsa.IDX_DIM;
const BF16_KV_ROW = kdsa.BF16_KV_ROW;
const BF16_IX_ROW = kdsa.BF16_IX_ROW;
const MQA_SCALE = kdsa.MQA_SCALE;
const IDX_W_SCALE = kdsa.IDX_W_SCALE;

/// 32x64 WMMA 4-head Indexer Scoring on exact BF16 ix_cache (non-tree prefill, causal & non-sparse skip!).
/// Slots: 0=q_ix(bf16[rows,512]), 1=w_ix(bf16[rows,4]), 2=ix_cache(bf16[ctx,128]), 3=scores(f32[sub_rows,stride]),
///        4=(sub_rows, row_base), 5=(pos_start, scores_stride), 6=(topk, 0).
/// Grid: (ceil(active_len/64), ceil(sub_rows/32), 1), Local: (32, 4, 1) = 128 threads, 26.6 KiB LDS.
pub fn buildDsaIxScoresWmma(a: std.mem.Allocator, comptime is_bf16: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();
    const elem_ty = if (is_bf16) b.typeBf16() else b.typeF16();

    const sa_v4: u32 = 9;
    const sb_v4: u32 = 9;
    const shared_a = b.declareWorkgroupArray(tv4u32, 32 * sa_v4);
    const shared_b = b.declareWorkgroupArray(tv4u32, 64 * sb_v4);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 256);
    const sm_acc = b.declareWorkgroupArray(tf32, 32 * 64);
    const sm_w = b.declareWorkgroupArray(tf32, 32 * 4);

    const mat_a_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const q_ix = b.loadSlot(0);
    const w_ix = b.loadSlot(1);
    const ix_cache = b.loadSlot(2);
    const scores = b.loadSlot(3);
    const sub_rows = b.loadSlotU32Lo(4);
    const row_base = b.loadSlotU32Hi(4);
    const pos_start = b.loadSlotU32Lo(5);
    const scores_stride = b.loadSlotU32Hi(5);
    const topk = b.loadSlotU32Lo(6);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const j0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const r0 = b.shl32(b.workgroupIdY(), b.constU32(5));

    const oob = b.ifBegin(b.uGe(r0, sub_rows));
    b.ret();
    b.ifEnd(oob);

    const q_rem = b.uMin(tu32, b.constU32(32), b.usub(sub_rows, r0));
    const max_cend = b.uadd(b.uadd(pos_start, b.uadd(row_base, r0)), q_rem);
    const skip = b.ifBegin(b.logicalOr(b.uLe(max_cend, topk), b.uGe(j0, max_cend)));
    b.ret();
    b.ifEnd(skip);

    const if_w = b.ifBegin(b.uLt(tid, b.shl32(q_rem, b.constU32(2))));
    const wr_r = b.uadd(row_base, b.uadd(r0, b.shr32(tid, b.constU32(2))));
    const wr_h = b.and32(tid, b.constU32(3));
    const wv = b.fmul(b.loadBf16AsF32(b.addr2D(w_ix, wr_r, b.constU32(IDX_HEADS), wr_h, 1)), b.constF32(IDX_W_SCALE));
    b.storeWorkgroup(sm_w, tid, wv);
    b.ifEnd(if_w);

    inline for (0..16) |zi| b.storeWorkgroup(sm_acc, b.uadd(tid, b.constU32(zi * 128)), b.constF32(0.0));
    b.workgroupBarrier();

    const wm_off = b.shl32(b.shr32(ly, b.constU32(1)), b.constU32(4)); // 0 or 16
    const wn_off = b.shl32(b.and32(ly, b.constU32(1)), b.constU32(5)); // 0 or 32
    const a_row_lds = b.umul(wm_off, b.constU32(sa_v4));
    const b_row0 = b.umul(wn_off, b.constU32(sb_v4));
    const b_row1 = b.umul(b.uadd(wn_off, b.constU32(16)), b.constU32(sb_v4));

    const row_base_l = b.shr32(tid, b.constU32(3)); // 0..15
    const col_v4 = b.and32(tid, b.constU32(7));
    const col_e = b.shl32(col_v4, b.constU32(3));
    const zero_v4 = b.constNull(tv4u32);
    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const acc0_v = b.declVar(mat_c_ty);
    const acc1_v = b.declVar(mat_c_ty);
    const c_lds_base = b.shl32(ly, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(shared_c, c_lds_base);
    const s_v = b.declVar(tu32);

    inline for (0..IDX_HEADS) |h| {
        b.storeVar(acc0_v, zero_mat);
        b.storeVar(acc1_v, zero_mat);

        inline for (0..2) |ks| {
            const k_off: u32 = ks * 64;
            inline for (0..2) |pa| {
                const lr = b.uadd(row_base_l, b.constU32(pa * 16));
                const ok_a = b.uLt(lr, q_rem);
                const gr = b.uadd(row_base, b.uadd(r0, b.select(tu32, ok_a, lr, b.constU32(0))));
                const lds_a = b.uadd(b.umul(lr, b.constU32(sa_v4)), col_v4);
                var if_a = b.ifBegin(ok_a);
                const qa = b.addr2D(q_ix, gr, b.constU32(IDX_HEADS * IDX_DIM), b.uadd(b.constU32(h * IDX_DIM + k_off), col_e), 1);
                b.storeWorkgroup(shared_a, lds_a, bf16V4ToLdsV4(&b, b.loadV4U32(qa), is_bf16, true));
                b.elseBegin(&if_a);
                b.storeWorkgroup(shared_a, lds_a, zero_v4);
                b.ifEnd(if_a);
            }
            inline for (0..4) |pb| {
                const lr = b.uadd(row_base_l, b.constU32(pb * 16));
                const gj = b.uadd(j0, lr);
                const ok_b = b.uLt(gj, max_cend);
                const gj_s = b.select(tu32, ok_b, gj, b.constU32(0));
                const lds_b = b.uadd(b.umul(lr, b.constU32(sb_v4)), col_v4);
                var if_b = b.ifBegin(ok_b);
                const kb = b.addrOff(ix_cache, b.addU64(b.mulU64(b.u32ToU64(gj_s), b.constU64(BF16_IX_ROW)), b.shlU64(b.u32ToU64(b.uadd(b.constU32(k_off), col_e)), 1)));
                b.storeWorkgroup(shared_b, lds_b, bf16V4ToLdsV4(&b, b.loadV4U32(kb), is_bf16, true));
                b.elseBegin(&if_b);
                b.storeWorkgroup(shared_b, lds_b, zero_v4);
                b.ifEnd(if_b);
            }
            b.workgroupBarrier();

            inline for (0..4) |kk| {
                const kv: u32 = kk * 2;
                const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, if (kv == 0) a_row_lds else b.uadd(a_row_lds, b.constU32(kv))), b.constU32(sa_v4), spv.CoopMatLayout.row_major);
                const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (kv == 0) b_row0 else b.uadd(b_row0, b.constU32(kv))), b.constU32(sb_v4), spv.CoopMatLayout.col_major);
                const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, if (kv == 0) b_row1 else b.uadd(b_row1, b.constU32(kv))), b.constU32(sb_v4), spv.CoopMatLayout.col_major);
                b.storeVar(acc0_v, b.coopMatMulAdd(mat_c_ty, ma, mb0, b.loadVar(acc0_v, mat_c_ty), spv.CoopMatOperands.none));
                b.storeVar(acc1_v, b.coopMatMulAdd(mat_c_ty, ma, mb1, b.loadVar(acc1_v, mat_c_ty), spv.CoopMatOperands.none));
            }
            b.workgroupBarrier();
        }

        const tiles = [2]u32{ acc0_v, acc1_v };
        inline for (0..2) |ti| {
            b.coopMatStore(c_lds_ptr, b.loadVar(tiles[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            const base_c = b.uadd(wn_off, b.constU32(ti * 16));
            b.storeVar(s_v, b.constU32(0));
            const lp_u = b.loopBegin();
            const s = b.loadVar(s_v, tu32);
            b.loopCond(lp_u, b.uLt(s, b.constU32(8)));
            const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
            const lr = b.uadd(wm_off, b.shr32(elem, b.constU32(4)));
            const lc = b.uadd(base_c, b.and32(elem, b.constU32(15)));
            const cv = b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem));
            const if_pos = b.ifBegin(b.logicalAnd(b.fGt(cv, b.constF32(0.0)), b.uLt(lr, q_rem)));
            const w_h = b.loadWorkgroup(sm_w, b.uadd(b.shl32(lr, b.constU32(2)), b.constU32(h)));
            const a_idx = b.uadd(b.shl32(lr, b.constU32(6)), lc);
            b.storeWorkgroup(sm_acc, a_idx, b.fma(w_h, cv, b.loadWorkgroup(sm_acc, a_idx)));
            b.ifEnd(if_pos);
            b.loopContinue(lp_u);
            b.storeVar(s_v, b.uadd(s, b.constU32(1)));
            b.loopEnd(lp_u);
            if (ti == 0) b.subgroupBarrier();
        }
    }

    b.workgroupBarrier();
    inline for (0..16) |oi| {
        const idx = b.uadd(tid, b.constU32(oi * 128));
        const lr = b.shr32(idx, b.constU32(6));
        const lc = b.and32(idx, b.constU32(63));
        const c_end = b.uadd(b.uadd(pos_start, b.uadd(row_base, b.uadd(r0, lr))), b.constU32(1));
        const gj = b.uadd(j0, lc);
        const ok = b.logicalAnd(b.logicalAnd(b.uLt(lr, q_rem), b.uGt(c_end, topk)), b.uLt(gj, c_end));
        const if_st = b.ifBegin(ok);
        b.storeF32(b.addr2D(scores, b.uadd(r0, lr), scores_stride, gj, 2), b.loadWorkgroup(sm_acc, idx));
        b.ifEnd(if_st);
    }
    return try b.finish();
}

/// Blocked BK=32 WMMA Flash-MQA for DSA prefill (16 Q-heads x 32 keys x D=256, dense & sparse!).
/// 128 threads = 4 wave32s, 30.8 KiB LDS, 32x fewer barriers than scalar MQA!
/// Slots: 0=qkv(bf16[rows,qkv_stride]), 1=kv_cache(bf16[ctx,512]), 2=topk_idx(u32[rows,topk]),
///        3=out(bf16[rows,4096]), 4=(rows, pos_start), 5=(qkv_stride, topk), 6=(use_sparse, 0).
/// Grid: (rows, 1, 1), Local: (32, 4, 1).
pub fn buildDsaMqaWmma(a: std.mem.Allocator, comptime is_bf16: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const elem_ty = if (is_bf16) b.typeBf16() else b.typeF16();

    const s_kv_v4: u32 = 33; // 32 v4u32 (256 elems) + 1 pad -> bank-conflict-free!
    const s_p_v4: u32 = 5; // 4 v4u32 (32 elems) + 1 pad
    const sm_q = b.declareWorkgroupArray(tv4u32, 16 * s_kv_v4); // 8,448 B
    const sm_kv = b.declareWorkgroupArray(tv4u32, 32 * s_kv_v4); // 16,896 B
    const sm_c = b.declareWorkgroupArray(tf32, 4 * 256); // 4,096 B
    const sm_p_f32 = b.declareWorkgroupArray(tf32, 16 * 32); // 2,048 B
    const sm_p = b.declareWorkgroupArray(tv4u32, 16 * s_p_v4); // 1,280 B
    const sm_a = b.declareWorkgroupArray(tf32, 16); // 64 B
    const sm_idx = b.declareWorkgroupArray(tu32, 32); // 128 B

    const mat_a_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(elem_ty, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const qkv = b.loadSlot(0);
    const kv_cache = b.loadSlot(1);
    const topk_idx = b.loadSlot(2);
    const out = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const pos_start = b.loadSlotU32Hi(4);
    const qkv_stride = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);
    const use_sparse = b.iNotEqual(b.loadSlotU32Lo(6), b.constU32(0));

    const r = b.workgroupIdX();
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const c_end = b.uadd(b.uadd(pos_start, r), b.constU32(1));
    const sparse = b.logicalAnd(use_sparse, b.uGt(c_end, topk));
    const n_keys = b.select(tu32, sparse, topk, c_end);
    const idx_row = b.addr2D(topk_idx, r, topk, b.constU32(0), 2);
    const q_row = b.addr2D(qkv, r, qkv_stride, b.constU32(0), 1);

    // 1. Load Q[16, 256] scaled by MQA_SCALE into sm_q once (128 threads x 4 iters = 512 v4u32!)
    const q_col_v4 = b.and32(tid, b.constU32(31));
    const q_col_e = b.shl32(q_col_v4, b.constU32(3));
    const q_r0 = b.shr32(tid, b.constU32(5)); // 0..3
    inline for (0..4) |qi| {
        const h = b.uadd(q_r0, b.constU32(qi * 4));
        const raw = b.loadV4U32(b.addrU16(q_row, b.uadd(b.shl32(h, b.constU32(8)), q_col_e)));
        var scaled: [4]u32 = undefined;
        inline for (0..4) |wi| {
            const w = b.compositeExtract(tu32, raw, wi);
            const f0 = b.fClamp(b.fmul(b.bf16FromU32Lo(w), b.constF32(MQA_SCALE)), b.constF32(-65504.0), b.constF32(65504.0));
            const f1 = b.fClamp(b.fmul(b.bf16FromU32Hi(w), b.constF32(MQA_SCALE)), b.constF32(-65504.0), b.constF32(65504.0));
            scaled[wi] = if (is_bf16) nc.emitPackBf16x2(&b, f0, f1) else b.packF16Pair(b.compositeConstruct(tv2f32, &.{ f0, f1 }));
        }
        b.storeWorkgroup(sm_q, b.uadd(b.umul(h, b.constU32(s_kv_v4)), q_col_v4), b.compositeConstruct(tv4u32, &scaled));
    }

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const zero_v4 = b.constNull(tv4u32);
    var o_acc: [4]u32 = undefined;
    inline for (0..4) |ti| o_acc[ti] = b.declVarInit(mat_c_ty, zero_mat);

    const neg_inf = b.constF32(-std.math.inf(f32));
    var rm: [4]u32 = undefined;
    var rl: [4]u32 = undefined;
    inline for (0..4) |hi| {
        rm[hi] = b.declVarInit(tf32, neg_inf);
        rl[hi] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const qk_half = b.shr32(ly, b.constU32(1)); // 0 => K=0..127, 1 => K=128..255
    const qk_n16 = b.and32(ly, b.constU32(1)); // 0 => keys 0..15, 1 => keys 16..31
    const qk_k_v4 = b.shl32(qk_half, b.constU32(4)); // 0 or 16 v4u32
    const qk_b_row = b.umul(b.shl32(qk_n16, b.constU32(4)), b.constU32(s_kv_v4));
    const c_lds_base = b.shl32(ly, b.constU32(8));
    const c_lds_ptr = b.workgroupElemPtr(sm_c, c_lds_base);
    const qk_acc = b.declVar(mat_c_ty);
    const s_v = b.declVar(tu32);

    const blk_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const blk = b.loadVar(blk_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(blk, n_keys));

    // Prefetch 32 sparse key indices into sm_idx
    const if_sp = b.ifBegin(b.logicalAnd(sparse, b.uLt(tid, b.constU32(32))));
    const gidx = b.uadd(blk, tid);
    const kpos = b.select(tu32, b.uLt(gidx, n_keys), b.loadU32(b.addrU32(idx_row, b.select(tu32, b.uLt(gidx, n_keys), gidx, b.constU32(0)))), b.constU32(0));
    b.storeWorkgroup(sm_idx, tid, kpos);
    b.ifEnd(if_sp);
    b.workgroupBarrier();

    // 2. Load K[32, 256] into sm_kv (128 threads x 8 iters = 1024 v4u32!)
    inline for (0..8) |ki| {
        const kr = b.uadd(q_r0, b.constU32(ki * 4));
        const g_k = b.uadd(blk, kr);
        const ok = b.uLt(g_k, n_keys);
        const lds_k = b.uadd(b.umul(kr, b.constU32(s_kv_v4)), q_col_v4);
        var if_k = b.ifBegin(ok);
        const kp = b.select(tu32, sparse, b.loadWorkgroup(sm_idx, kr), g_k);
        const ka = b.addrOff(kv_cache, b.addU64(b.mulU64(b.u32ToU64(kp), b.constU64(BF16_KV_ROW)), b.shlU64(b.u32ToU64(q_col_e), 1)));
        b.storeWorkgroup(sm_kv, lds_k, bf16V4ToLdsV4(&b, b.loadV4U32(ka), is_bf16, true));
        b.elseBegin(&if_k);
        b.storeWorkgroup(sm_kv, lds_k, zero_v4);
        b.ifEnd(if_k);
    }
    b.workgroupBarrier();

    // 3. QK WMMA: 16x16 per wave (split K=0..127 / 128..255 across waves 0/2 and 1/3)
    b.storeVar(qk_acc, zero_mat);
    inline for (0..8) |kk| {
        const kv = b.uadd(qk_k_v4, b.constU32(kk * 2));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(sm_q, kv), b.constU32(s_kv_v4), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(sm_kv, b.uadd(qk_b_row, kv)), b.constU32(s_kv_v4), spv.CoopMatLayout.col_major);
        b.storeVar(qk_acc, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(qk_acc, mat_c_ty), spv.CoopMatOperands.none));
    }
    b.coopMatStore(c_lds_ptr, b.loadVar(qk_acc, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.workgroupBarrier();

    // 4. Online Softmax in 4 waves (each wave owns 4 Q-heads, lane 0..31 = key 0..31!)
    const vk = b.uLt(b.uadd(blk, lx), n_keys);
    const k_half = b.shr32(lx, b.constU32(4)); // 0 => wave 0+2, 1 => wave 1+3
    const k_col = b.and32(lx, b.constU32(15));
    const is_first = b.iEqual(blk, b.constU32(0));
    inline for (0..4) |hi| {
        const h = b.uadd(b.shl32(ly, b.constU32(2)), b.constU32(hi));
        const h16 = b.uadd(b.shl32(h, b.constU32(4)), k_col);
        const s0 = b.loadWorkgroup(sm_c, b.uadd(b.shl32(k_half, b.constU32(8)), h16));
        const s1 = b.loadWorkgroup(sm_c, b.uadd(b.shl32(b.uadd(k_half, b.constU32(2)), b.constU32(8)), h16));
        const raw_s = b.fadd(s0, s1);
        const bmax = nc.reduceWave32Max(&b, b.select(tf32, vk, raw_s, neg_inf));
        const old_m = b.loadVar(rm[hi], tf32);
        const nm = b.select(tf32, is_first, bmax, b.fMax(old_m, bmax));
        const al = b.select(tf32, is_first, b.constF32(0.0), b.exp(b.fsub(old_m, nm)));
        const pv = b.select(tf32, vk, b.exp(b.fsub(raw_s, nm)), b.constF32(0.0));
        b.storeVar(rl[hi], b.fma(b.loadVar(rl[hi], tf32), al, nc.reduceWave32Sum(&b, pv)));
        b.storeVar(rm[hi], nm);
        b.storeWorkgroup(sm_p_f32, b.uadd(b.shl32(h, b.constU32(5)), lx), pv);
        const if_l0 = b.ifBegin(b.iEqual(lx, b.constU32(0)));
        b.storeWorkgroup(sm_a, h, al);
        b.ifEnd(if_l0);
    }
    b.workgroupBarrier();

    // Pack sm_p_f32[16, 32] -> sm_p[16, 5] v4u32 (first 64 threads) + load V[32, 256] -> sm_kv!
    const if_pk = b.ifBegin(b.uLt(tid, b.constU32(64)));
    const ph = b.shr32(tid, b.constU32(2));
    const pc4 = b.and32(tid, b.constU32(3));
    const p_base = b.uadd(b.shl32(ph, b.constU32(5)), b.shl32(pc4, b.constU32(3)));
    var pv4: [4]u32 = undefined;
    inline for (0..4) |wi| {
        const f0 = b.loadWorkgroup(sm_p_f32, b.uadd(p_base, b.constU32(wi * 2)));
        const f1 = b.loadWorkgroup(sm_p_f32, b.uadd(p_base, b.constU32(wi * 2 + 1)));
        pv4[wi] = if (is_bf16) nc.emitPackBf16x2(&b, f0, f1) else b.packF16Pair(b.compositeConstruct(tv2f32, &.{ f0, f1 }));
    }
    b.storeWorkgroup(sm_p, b.uadd(b.umul(ph, b.constU32(s_p_v4)), pc4), b.compositeConstruct(tv4u32, &pv4));
    b.ifEnd(if_pk);

    inline for (0..8) |ki| {
        const kr = b.uadd(q_r0, b.constU32(ki * 4));
        const g_k = b.uadd(blk, kr);
        const ok = b.uLt(g_k, n_keys);
        const lds_v = b.uadd(b.umul(kr, b.constU32(s_kv_v4)), q_col_v4);
        var if_v = b.ifBegin(ok);
        const kp = b.select(tu32, sparse, b.loadWorkgroup(sm_idx, kr), g_k);
        const va = b.addrOff(kv_cache, b.addU64(b.mulU64(b.u32ToU64(kp), b.constU64(BF16_KV_ROW)), b.shlU64(b.u32ToU64(b.uadd(b.constU32(HEAD_DIM), q_col_e)), 1)));
        b.storeWorkgroup(sm_kv, lds_v, bf16V4ToLdsV4(&b, b.loadV4U32(va), is_bf16, true));
        b.elseBegin(&if_v);
        b.storeWorkgroup(sm_kv, lds_v, zero_v4);
        b.ifEnd(if_v);
    }
    b.workgroupBarrier();

    // 5. Rescale o_acc[0..3] if blk > 0, then PV WMMA: O[16, ly*64 + ti*16] += P[16, 32] @ V[32, ly*64 + ti*16]!
    const mp0 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(sm_p, b.constU32(0)), b.constU32(s_p_v4), spv.CoopMatLayout.row_major);
    const mp1 = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(sm_p, b.constU32(2)), b.constU32(s_p_v4), spv.CoopMatLayout.row_major);
    inline for (0..4) |ti| {
        const if_rs = b.ifBegin(b.logicalNot(is_first));
        b.coopMatStore(c_lds_ptr, b.loadVar(o_acc[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        b.storeVar(s_v, b.constU32(0));
        const lp_rs = b.loopBegin();
        const s = b.loadVar(s_v, tu32);
        b.loopCond(lp_rs, b.uLt(s, b.constU32(8)));
        const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
        const rh = b.shr32(elem, b.constU32(4));
        const ci = b.uadd(c_lds_base, elem);
        b.storeWorkgroup(sm_c, ci, b.fmul(b.loadWorkgroup(sm_c, ci), b.loadWorkgroup(sm_a, rh)));
        b.loopContinue(lp_rs);
        b.storeVar(s_v, b.uadd(s, b.constU32(1)));
        b.loopEnd(lp_rs);
        b.subgroupBarrier();
        b.storeVar(o_acc[ti], b.coopMatLoad(mat_c_ty, c_lds_ptr, b.constU32(16), spv.CoopMatLayout.row_major));
        b.ifEnd(if_rs);

        const d_v4 = b.uadd(b.shl32(ly, b.constU32(3)), b.constU32(ti * 2));
        const mv0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(sm_kv, d_v4), b.constU32(s_kv_v4), spv.CoopMatLayout.row_major);
        const mv1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(sm_kv, b.uadd(b.constU32(16 * s_kv_v4), d_v4)), b.constU32(s_kv_v4), spv.CoopMatLayout.row_major);
        const tmp0 = b.coopMatMulAdd(mat_c_ty, mp0, mv0, b.loadVar(o_acc[ti], mat_c_ty), spv.CoopMatOperands.none);
        b.storeVar(o_acc[ti], b.coopMatMulAdd(mat_c_ty, mp1, mv1, tmp0, spv.CoopMatOperands.none));
    }
    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(blk_v, b.uadd(blk, b.constU32(32)));
    b.loopEnd(lp);

    // 6. Final normalize & store out[r, h*256 + d] (bf16)
    const if_l0f = b.ifBegin(b.iEqual(lx, b.constU32(0)));
    inline for (0..4) |hi| {
        const h = b.uadd(b.shl32(ly, b.constU32(2)), b.constU32(hi));
        const lval = b.loadVar(rl[hi], tf32);
        b.storeWorkgroup(sm_a, h, b.select(tf32, b.fGt(lval, b.constF32(0.0)), b.fdiv(b.constF32(1.0), lval), b.constF32(0.0)));
    }
    b.ifEnd(if_l0f);
    b.workgroupBarrier();

    const out_row = b.addr2D(out, r, b.constU32(N_HEADS * HEAD_DIM), b.constU32(0), 1);
    inline for (0..4) |ti| {
        b.coopMatStore(c_lds_ptr, b.loadVar(o_acc[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        const d_base = b.uadd(b.shl32(ly, b.constU32(6)), b.constU32(ti * 16));
        b.storeVar(s_v, b.constU32(0));
        const lp_ep = b.loopBegin();
        const s = b.loadVar(s_v, tu32);
        b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
        const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
        const rh = b.shr32(elem, b.constU32(4));
        const dc = b.uadd(d_base, b.and32(elem, b.constU32(15)));
        const val = b.fmul(b.loadWorkgroup(sm_c, b.uadd(c_lds_base, elem)), b.loadWorkgroup(sm_a, rh));
        b.storeF32AsBf16(b.addrU16(out_row, b.uadd(b.shl32(rh, b.constU32(8)), dc)), val);
        b.loopContinue(lp_ep);
        b.storeVar(s_v, b.uadd(s, b.constU32(1)));
        b.loopEnd(lp_ep);
        if (ti < 3) b.subgroupBarrier();
    }
    return try b.finish();
}
