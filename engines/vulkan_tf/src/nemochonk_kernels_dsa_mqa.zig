//! NemoChonk NoPE DSA Sparse MQA attention kernels (direct, split-K attend, split-K merge).
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const kdsa = @import("nemochonk_kernels_dsa.zig");

const Builder = spv.Builder;
const N_HEADS = kdsa.N_HEADS;
const HEAD_DIM = kdsa.HEAD_DIM;
const BF16_KV_ROW = kdsa.BF16_KV_ROW;
const MQA_SCALE = kdsa.MQA_SCALE;

/// Helper: cooperatively load 1 exact BF16 KV row (`key_pos`) into shared `sk[256]` and `sv[256]`.
fn emitLoadKvRowToLds(b: *Builder, kv_cache: u32, key_pos: u32, t: u32, sk: u32, sv: u32) void {
    const bf_row = b.addrOff(kv_cache, b.mulU64(b.u32ToU64(key_pos), b.constU64(BF16_KV_ROW)));
    b.storeWorkgroup(sk, t, b.loadBf16AsF32(b.addrU16(bf_row, t)));
    b.storeWorkgroup(sv, t, b.loadBf16AsF32(b.addrU16(bf_row, b.uadd(b.constU32(256), t))));
}

/// Direct splits=1 MQA Attention (256 threads = 8 wave32s, 2 Q heads/wave, 8 dims/lane in registers!).
pub fn buildDsaMqaDirect(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sk = b.declareWorkgroupArray(tf32, HEAD_DIM);
    const sv = b.declareWorkgroupArray(tf32, HEAD_DIM);

    const qkv = b.loadSlot(0);
    const kv_cache = b.loadSlot(1);
    const topk_idx = b.loadSlot(2);
    const out = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const pos_start = b.loadSlotU32Hi(4);
    const qkv_stride = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);
    const flags = b.loadSlotU32Lo(6);
    const n_heads = b.loadSlotU32Hi(6);
    const tree_mask_ptr = b.loadSlot(7);

    const use_sparse = b.iNotEqual(b.and32(flags, b.constU32(1)), b.constU32(0));
    const tree_mode = b.iNotEqual(b.and32(flags, b.constU32(2)), b.constU32(0));

    const r = b.workgroupIdX();
    const h_base = b.shl32(b.workgroupIdY(), b.constU32(4));
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5)); // 0..7 -> heads h_base + 2*sg, h_base + 2*sg+1
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.logicalOr(b.uGe(r, rows), b.uGe(h_base, n_heads)));
    b.ret();
    b.ifEnd(oob);

    const tree_base = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(16))), pos_start);
    const tree_len = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(17))), b.constU32(0));
    const row_mask = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, r)), b.constU32(0xFFFFFFFF));
    const c_end = b.select(tu32, tree_mode, b.uadd(tree_base, tree_len), b.uadd(b.uadd(pos_start, r), b.constU32(1)));
    const sparse = b.logicalAnd(use_sparse, b.uGt(c_end, topk));
    const n_keys = b.select(tu32, sparse, topk, c_end);

    const h0 = b.uadd(h_base, b.shl32(sg, b.constU32(1)));
    const h1 = b.uadd(h0, b.constU32(1));
    const live0 = b.uLt(h0, n_heads);
    const live1 = b.uLt(h1, n_heads);
    const h0_safe = b.select(tu32, live0, h0, b.constU32(0));
    const h1_safe = b.select(tu32, live1, h1, b.constU32(0));
    const q_base = b.addr2D(qkv, r, qkv_stride, b.constU32(0), 1);
    const l8 = b.shl32(lane, b.constU32(3));

    var q0: [8]u32 = undefined;
    var q1: [8]u32 = undefined;
    var acc0: [8]u32 = undefined;
    var acc1: [8]u32 = undefined;
    inline for (0..8) |i| {
        const d = b.uadd(l8, b.constU32(i));
        q0[i] = b.fmul(b.loadBf16AsF32(b.addrU16(q_base, b.uadd(b.umul(h0_safe, b.constU32(HEAD_DIM)), d))), b.constF32(MQA_SCALE));
        q1[i] = b.fmul(b.loadBf16AsF32(b.addrU16(q_base, b.uadd(b.umul(h1_safe, b.constU32(HEAD_DIM)), d))), b.constF32(MQA_SCALE));
        acc0[i] = b.declVarInit(tf32, b.constF32(0.0));
        acc1[i] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const neg_inf = b.constF32(-std.math.inf(f32));
    const m0_v = b.declVarInit(tf32, neg_inf);
    const l0_v = b.declVarInit(tf32, b.constF32(0.0));
    const m1_v = b.declVarInit(tf32, neg_inf);
    const l1_v = b.declVarInit(tf32, b.constF32(0.0));
    const idx_row = b.addr2D(topk_idx, r, topk, b.constU32(0), 2);

    const idx_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const idx = b.loadVar(idx_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(idx, n_keys));

    const key_pos = b.select(tu32, sparse, b.loadU32(b.addrU32(idx_row, idx)), idx);
    const in_tree = b.logicalAnd(tree_mode, b.uGe(key_pos, tree_base));
    const bit_ok = b.iNotEqual(b.and32(b.shr32(row_mask, b.select(tu32, in_tree, b.usub(key_pos, tree_base), b.constU32(0))), b.constU32(1)), b.constU32(0));
    const key_ok = b.logicalOr(b.logicalNot(in_tree), bit_ok);
    const if_kok = b.ifBegin(key_ok);
    emitLoadKvRowToLds(&b, kv_cache, key_pos, t, sk, sv);
    b.workgroupBarrier();

    var s0 = b.constF32(0.0);
    var s1 = b.constF32(0.0);
    var vv: [8]u32 = undefined;
    inline for (0..8) |i| {
        const d = b.uadd(l8, b.constU32(i));
        const kd = b.loadWorkgroup(sk, d);
        vv[i] = b.loadWorkgroup(sv, d);
        s0 = b.fma(q0[i], kd, s0);
        s1 = b.fma(q1[i], kd, s1);
    }
    s0 = nc.reduceWave32Sum(&b, s0);
    s1 = nc.reduceWave32Sum(&b, s1);

    const om0 = b.loadVar(m0_v, tf32);
    const nm0 = b.fMax(om0, s0);
    const e_old0 = b.select(tf32, b.fEq(om0, neg_inf), b.constF32(0.0), b.exp(b.fsub(om0, nm0)));
    const e_new0 = b.exp(b.fsub(s0, nm0));
    b.storeVar(l0_v, b.fma(b.loadVar(l0_v, tf32), e_old0, e_new0));
    b.storeVar(m0_v, nm0);
    inline for (0..8) |i| b.storeVar(acc0[i], b.fma(b.loadVar(acc0[i], tf32), e_old0, b.fmul(e_new0, vv[i])));

    const om1 = b.loadVar(m1_v, tf32);
    const nm1 = b.fMax(om1, s1);
    const e_old1 = b.select(tf32, b.fEq(om1, neg_inf), b.constF32(0.0), b.exp(b.fsub(om1, nm1)));
    const e_new1 = b.exp(b.fsub(s1, nm1));
    b.storeVar(l1_v, b.fma(b.loadVar(l1_v, tf32), e_old1, e_new1));
    b.storeVar(m1_v, nm1);
    inline for (0..8) |i| b.storeVar(acc1[i], b.fma(b.loadVar(acc1[i], tf32), e_old1, b.fmul(e_new1, vv[i])));

    b.workgroupBarrier();
    b.ifEnd(if_kok);
    b.loopContinue(lp);
    b.storeVar(idx_v, b.uadd(b.loadVar(idx_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    const fl0 = b.loadVar(l0_v, tf32);
    const fl1 = b.loadVar(l1_v, tf32);
    const inv0 = b.select(tf32, b.fGt(fl0, b.constF32(0.0)), b.fdiv(b.constF32(1.0), fl0), b.constF32(0.0));
    const inv1 = b.select(tf32, b.fGt(fl1, b.constF32(0.0)), b.fdiv(b.constF32(1.0), fl1), b.constF32(0.0));
    const q_dim = b.umul(n_heads, b.constU32(HEAD_DIM));
    const if_y0 = b.ifBegin(live0);
    const y0 = b.addr2D(out, r, q_dim, b.uadd(b.umul(h0, b.constU32(HEAD_DIM)), l8), 1);
    inline for (0..8) |i| b.storeF32AsBf16(b.addrU16(y0, b.constU32(i)), b.fmul(b.loadVar(acc0[i], tf32), inv0));
    b.ifEnd(if_y0);
    const if_y1 = b.ifBegin(live1);
    const y1 = b.addr2D(out, r, q_dim, b.uadd(b.umul(h1, b.constU32(HEAD_DIM)), l8), 1);
    inline for (0..8) |i| b.storeF32AsBf16(b.addrU16(y1, b.constU32(i)), b.fmul(b.loadVar(acc1[i], tf32), inv1));
    b.ifEnd(if_y1);
    return try b.finish();
}

/// Split-K MQA Attention Stage 1 (for long-context decode `active_len > 64`)
pub fn buildDsaMqaAttend(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sk = b.declareWorkgroupArray(tf32, HEAD_DIM);
    const sv = b.declareWorkgroupArray(tf32, HEAD_DIM);

    const qkv = b.loadSlot(0);
    const kv_cache = b.loadSlot(1);
    const topk_idx = b.loadSlot(2);
    const partial = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const pos_start = b.loadSlotU32Hi(4);
    const qkv_stride = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);
    const flags = b.loadSlotU32Lo(6);
    const splits = b.loadSlotU32Hi(6);
    const tree_mask_ptr = b.loadSlot(7);
    const n_heads = b.loadSlotU32Lo(8);

    const use_sparse = b.iNotEqual(b.and32(flags, b.constU32(1)), b.constU32(0));
    const tree_mode = b.iNotEqual(b.and32(flags, b.constU32(2)), b.constU32(0));

    const split = b.workgroupIdX();
    const r = b.workgroupIdY();
    const h_base = b.shl32(b.workgroupIdZ(), b.constU32(4));
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(r, rows), b.uGe(split, splits)), b.uGe(h_base, n_heads)));
    b.ret();
    b.ifEnd(oob);

    const tree_base = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(16))), pos_start);
    const tree_len = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, b.constU32(17))), b.constU32(0));
    const row_mask = b.select(tu32, tree_mode, b.loadU32(b.addrU32(tree_mask_ptr, r)), b.constU32(0xFFFFFFFF));
    const c_end = b.select(tu32, tree_mode, b.uadd(tree_base, tree_len), b.uadd(b.uadd(pos_start, r), b.constU32(1)));
    const sparse = b.logicalAnd(use_sparse, b.uGt(c_end, topk));
    const n_keys = b.select(tu32, sparse, topk, c_end);

    const chunk = b.udiv32(b.usub(b.uadd(n_keys, splits), b.constU32(1)), splits);
    const k_beg = b.umul(split, chunk);
    const k_end = b.uMin(tu32, n_keys, b.uadd(k_beg, chunk));

    const h0 = b.uadd(h_base, b.shl32(sg, b.constU32(1)));
    const h1 = b.uadd(h0, b.constU32(1));
    const live0 = b.uLt(h0, n_heads);
    const live1 = b.uLt(h1, n_heads);
    const h0_safe = b.select(tu32, live0, h0, b.constU32(0));
    const h1_safe = b.select(tu32, live1, h1, b.constU32(0));
    const q_base = b.addr2D(qkv, r, qkv_stride, b.constU32(0), 1);
    const l8 = b.shl32(lane, b.constU32(3));

    var q0: [8]u32 = undefined;
    var q1: [8]u32 = undefined;
    var acc0: [8]u32 = undefined;
    var acc1: [8]u32 = undefined;
    inline for (0..8) |i| {
        const d = b.uadd(l8, b.constU32(i));
        q0[i] = b.fmul(b.loadBf16AsF32(b.addrU16(q_base, b.uadd(b.umul(h0_safe, b.constU32(HEAD_DIM)), d))), b.constF32(MQA_SCALE));
        q1[i] = b.fmul(b.loadBf16AsF32(b.addrU16(q_base, b.uadd(b.umul(h1_safe, b.constU32(HEAD_DIM)), d))), b.constF32(MQA_SCALE));
        acc0[i] = b.declVarInit(tf32, b.constF32(0.0));
        acc1[i] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const neg_inf = b.constF32(-std.math.inf(f32));
    const m0_v = b.declVarInit(tf32, neg_inf);
    const l0_v = b.declVarInit(tf32, b.constF32(0.0));
    const m1_v = b.declVarInit(tf32, neg_inf);
    const l1_v = b.declVarInit(tf32, b.constF32(0.0));
    const idx_row = b.addr2D(topk_idx, r, topk, b.constU32(0), 2);

    const idx_v = b.declVarInit(tu32, k_beg);
    const lp = b.loopBegin();
    const idx = b.loadVar(idx_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(idx, k_end));

    const key_pos = b.select(tu32, sparse, b.loadU32(b.addrU32(idx_row, idx)), idx);
    const in_tree = b.logicalAnd(tree_mode, b.uGe(key_pos, tree_base));
    const bit_ok = b.iNotEqual(b.and32(b.shr32(row_mask, b.select(tu32, in_tree, b.usub(key_pos, tree_base), b.constU32(0))), b.constU32(1)), b.constU32(0));
    const key_ok = b.logicalOr(b.logicalNot(in_tree), bit_ok);
    const if_kok = b.ifBegin(key_ok);
    emitLoadKvRowToLds(&b, kv_cache, key_pos, t, sk, sv);
    b.workgroupBarrier();

    var s0 = b.constF32(0.0);
    var s1 = b.constF32(0.0);
    var vv: [8]u32 = undefined;
    inline for (0..8) |i| {
        const d = b.uadd(l8, b.constU32(i));
        const kd = b.loadWorkgroup(sk, d);
        vv[i] = b.loadWorkgroup(sv, d);
        s0 = b.fma(q0[i], kd, s0);
        s1 = b.fma(q1[i], kd, s1);
    }
    s0 = nc.reduceWave32Sum(&b, s0);
    s1 = nc.reduceWave32Sum(&b, s1);

    const om0 = b.loadVar(m0_v, tf32);
    const nm0 = b.fMax(om0, s0);
    const e_old0 = b.select(tf32, b.fEq(om0, neg_inf), b.constF32(0.0), b.exp(b.fsub(om0, nm0)));
    const e_new0 = b.exp(b.fsub(s0, nm0));
    b.storeVar(l0_v, b.fma(b.loadVar(l0_v, tf32), e_old0, e_new0));
    b.storeVar(m0_v, nm0);
    inline for (0..8) |i| b.storeVar(acc0[i], b.fma(b.loadVar(acc0[i], tf32), e_old0, b.fmul(e_new0, vv[i])));

    const om1 = b.loadVar(m1_v, tf32);
    const nm1 = b.fMax(om1, s1);
    const e_old1 = b.select(tf32, b.fEq(om1, neg_inf), b.constF32(0.0), b.exp(b.fsub(om1, nm1)));
    const e_new1 = b.exp(b.fsub(s1, nm1));
    b.storeVar(l1_v, b.fma(b.loadVar(l1_v, tf32), e_old1, e_new1));
    b.storeVar(m1_v, nm1);
    inline for (0..8) |i| b.storeVar(acc1[i], b.fma(b.loadVar(acc1[i], tf32), e_old1, b.fmul(e_new1, vv[i])));

    b.workgroupBarrier();
    b.ifEnd(if_kok);
    b.loopContinue(lp);
    b.storeVar(idx_v, b.uadd(b.loadVar(idx_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    const p_stride: u32 = HEAD_DIM + 2;
    const is_l0 = b.iEqual(lane, b.constU32(0));
    const if_p0 = b.ifBegin(live0);
    const p0_idx = b.uadd(b.umul(b.uadd(b.umul(r, n_heads), h0), splits), split);
    const p0 = b.addr2D(partial, p0_idx, b.constU32(p_stride), b.constU32(0), 2);
    inline for (0..8) |i| b.storeF32(b.addrF32(p0, b.uadd(l8, b.constU32(i))), b.loadVar(acc0[i], tf32));
    const if_l0a = b.ifBegin(is_l0);
    b.storeF32(b.addrF32(p0, b.constU32(HEAD_DIM)), b.loadVar(m0_v, tf32));
    b.storeF32(b.addrF32(p0, b.constU32(HEAD_DIM + 1)), b.loadVar(l0_v, tf32));
    b.ifEnd(if_l0a);
    b.ifEnd(if_p0);

    const if_p1 = b.ifBegin(live1);
    const p1_idx = b.uadd(b.umul(b.uadd(b.umul(r, n_heads), h1), splits), split);
    const p1 = b.addr2D(partial, p1_idx, b.constU32(p_stride), b.constU32(0), 2);
    inline for (0..8) |i| b.storeF32(b.addrF32(p1, b.uadd(l8, b.constU32(i))), b.loadVar(acc1[i], tf32));
    const if_l0b = b.ifBegin(is_l0);
    b.storeF32(b.addrF32(p1, b.constU32(HEAD_DIM)), b.loadVar(m1_v, tf32));
    b.storeF32(b.addrF32(p1, b.constU32(HEAD_DIM + 1)), b.loadVar(l1_v, tf32));
    b.ifEnd(if_l0b);
    b.ifEnd(if_p1);

    return try b.finish();
}

/// Split-K MQA Merge Stage 2: 1 WG (256 threads = HEAD_DIM) per (head, row).
pub fn buildDsaMqaMerge(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const partial = b.loadSlot(0);
    const out = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const splits = b.loadSlotU32Hi(2);
    const n_heads = b.loadSlotU32Lo(3);

    const h = b.workgroupIdX();
    const r = b.workgroupIdY();
    const d = b.localIdX(); // 0..255
    const oob = b.ifBegin(b.logicalOr(b.uGe(r, rows), b.uGe(h, n_heads)));
    b.ret();
    b.ifEnd(oob);

    const p_stride: u32 = HEAD_DIM + 2;
    const base_idx = b.umul(b.uadd(b.umul(r, n_heads), h), splits);
    const neg_inf = b.constF32(-std.math.inf(f32));

    const gm_v = b.declVarInit(tf32, neg_inf);
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp1 = b.loopBegin();
    const s1 = b.loadVar(s_v, tu32);
    b.loopCond(lp1, b.uLt(s1, splits));
    const m_s = b.loadF32(b.addr2D(partial, b.uadd(base_idx, s1), b.constU32(p_stride), b.constU32(HEAD_DIM), 2));
    b.storeVar(gm_v, b.fMax(b.loadVar(gm_v, tf32), m_s));
    b.loopContinue(lp1);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp1);

    const gm = b.loadVar(gm_v, tf32);
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const lsum_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(s_v, b.constU32(0));
    const lp2 = b.loopBegin();
    const s2 = b.loadVar(s_v, tu32);
    b.loopCond(lp2, b.uLt(s2, splits));
    const pidx = b.uadd(base_idx, s2);
    const m_s2 = b.loadF32(b.addr2D(partial, pidx, b.constU32(p_stride), b.constU32(HEAD_DIM), 2));
    const l_s = b.loadF32(b.addr2D(partial, pidx, b.constU32(p_stride), b.constU32(HEAD_DIM + 1), 2));
    const a_s = b.loadF32(b.addr2D(partial, pidx, b.constU32(p_stride), d, 2));
    const valid = b.logicalAnd(b.fGt(l_s, b.constF32(0.0)), b.fNe(m_s2, neg_inf));
    const sc = b.select(tf32, valid, b.exp(b.fsub(m_s2, gm)), b.constF32(0.0));
    b.storeVar(acc_v, b.fma(a_s, sc, b.loadVar(acc_v, tf32)));
    b.storeVar(lsum_v, b.fma(l_s, sc, b.loadVar(lsum_v, tf32)));
    b.loopContinue(lp2);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp2);

    const lsum = b.loadVar(lsum_v, tf32);
    const inv = b.select(tf32, b.fGt(lsum, b.constF32(0.0)), b.fdiv(b.constF32(1.0), lsum), b.constF32(0.0));
    const q_dim = b.umul(n_heads, b.constU32(HEAD_DIM));
    const dst = b.addr2D(out, r, q_dim, b.uadd(b.umul(h, b.constU32(HEAD_DIM)), d), 1);
    b.storeF32AsBf16(dst, b.fmul(b.loadVar(acc_v, tf32), inv));
    _ = N_HEADS;

    return try b.finish();
}
