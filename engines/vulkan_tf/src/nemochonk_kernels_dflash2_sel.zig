//! NemoChonk DFlash2 SPIR-V Compute Kernels (Part 2):
//!   - `buildDf2Attend` & `buildDf2AttendMerge`: bidirectional sliding/full block GQA (24Q/8KV, head_dim=128)
//!   - `buildDf2Topk32Part` & `buildDf2Topk32Join`: zero-atomic exact Top-32 per slot w/ shortlist LUT remap
//!   - `buildDf2Walk`: 32-wave parallel candidate_selector greedy bilinear walk + softmax probs!
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

pub const Df2AttendParams = extern struct {
    rows: u32,
    pos0: u32,
    heads: u32,
    groups: u32, // kv_heads
    blocks: u32,
    chunk: u32, // 128
    first: u32,
    scale: f32, // 1/sqrt(128)
    hi: u32,
    window: u32,
    ring: u32,
    floor: u32,
};

fn loadU32P(b: *Builder, p: u32, idx: u32) u32 {
    return b.loadU32(b.addrU32(p, b.constU32(idx)));
}

fn loadF32P(b: *Builder, p: u32, idx: u32) u32 {
    return b.loadF32(b.addrF32(p, b.constU32(idx)));
}

/// Sliding/global bidirectional block GQA attention (1 wave32 per Q-head, 4 dims/lane!).
/// Slots: 0=Q(bf16), 1=K_ring(bf16), 2=V_ring(bf16), 3=PM(f32), 4=PL(f32), 5=PO(f32), 6=direct_out(bf16), 7=params.
/// Grid: (heads, rows, blocks), Local: (32, 1, 1).
pub fn buildDf2Attend(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const q_ptr = b.loadSlot(0);
    const k_ring = b.loadSlot(1);
    const v_ring = b.loadSlot(2);
    const pm_ptr = b.loadSlot(3);
    const pl_ptr = b.loadSlot(4);
    const po_ptr = b.loadSlot(5);
    const dir_out = b.loadSlot(6);
    const p = b.loadSlot(7);

    const rows = loadU32P(&b, p, 0);
    const pos0 = loadU32P(&b, p, 1);
    const heads = loadU32P(&b, p, 2);
    const groups = loadU32P(&b, p, 3);
    const blocks = loadU32P(&b, p, 4);
    const chunk = loadU32P(&b, p, 5);
    const first = loadU32P(&b, p, 6);
    const scale = loadF32P(&b, p, 7);
    const hi = loadU32P(&b, p, 8);
    const window = loadU32P(&b, p, 9);
    const ring = loadU32P(&b, p, 10);
    const floor_v = loadU32P(&b, p, 11);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const z = b.workgroupIdZ();
    const lane = b.localIdX();

    const oob = b.ifBegin(b.logicalOr(b.uGe(head, heads), b.logicalOr(b.uGe(row, rows), b.uGe(z, blocks))));
    b.ret();
    b.ifEnd(oob);

    const g_per_kv = b.udiv32(heads, groups);
    const kv = b.udiv32(head, g_per_kv);
    const slot_out = b.uadd(b.umul(b.uadd(b.umul(head, rows), row), blocks), z);

    const p_row = b.uadd(pos0, row);
    const p1 = b.uadd(p_row, b.constU32(1));
    const win_lo = b.select(tu32, b.uGt(p1, window), b.usub(p1, window), b.constU32(0));
    const lo = b.uMax(tu32, win_lo, floor_v);
    const blk_start = b.umul(b.uadd(first, z), chunk);
    const from = b.uMax(tu32, lo, blk_start);
    const to = b.uMin(tu32, hi, b.uadd(blk_start, chunk));

    const neg_inf = b.constF32(-std.math.inf(f32));
    const is_single = b.iEqual(blocks, b.constU32(1));

    const if_empty = b.ifBegin(b.uGe(from, to));
    var if_s0 = b.ifBegin(is_single);
    const d_addr0 = b.addr2D(dir_out, b.uadd(b.umul(row, heads), head), b.constU32(32), lane, 3);
    b.storeV2U32(d_addr0, b.constNull(b.typeV2U32()));
    b.elseBegin(&if_s0);
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(pm_ptr, slot_out), neg_inf);
    b.storeF32(b.addrF32(pl_ptr, slot_out), b.constF32(0.0));
    b.ifEnd(if_l0);
    b.ifEnd(if_s0);
    b.ret();
    b.ifEnd(if_empty);

    const q_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addr2D(q_ptr, b.uadd(b.umul(row, heads), head), b.constU32(32), lane, 3)));
    var qv: [4]u32 = undefined;
    var acc: [4]u32 = undefined;
    inline for (0..4) |j| {
        qv[j] = b.fmul(q_raw[j], scale);
        acc[j] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const top_v = b.declVarInit(tf32, neg_inf);
    const mass_v = b.declVarInit(tf32, b.constF32(0.0));

    const i_v = b.declVarInit(tu32, from);
    const lp = b.loopBegin();
    const ki = b.loadVar(i_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(ki, to));

    const kslot = b.uadd(b.umul(b.umod32(ki, ring), groups), kv);
    const kv_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addr2D(k_ring, kslot, b.constU32(32), lane, 3)));
    const vv_raw = nc.emitUnpackBf16x4(&b, b.loadV2U32(b.addr2D(v_ring, kslot, b.constU32(32), lane, 3)));
    var dp = b.constF32(0.0);
    inline for (0..4) |j| dp = b.fma(qv[j], kv_raw[j], dp);
    const sc = nc.reduceWave32Sum(&b, dp);

    const old_t = b.loadVar(top_v, tf32);
    const peak = b.fMax(old_t, sc);
    const rs = b.select(tf32, b.fEq(old_t, neg_inf), b.constF32(0.0), b.exp(b.fsub(old_t, peak)));
    const w_exp = b.exp(b.fsub(sc, peak));
    b.storeVar(mass_v, b.fma(b.loadVar(mass_v, tf32), rs, w_exp));
    b.storeVar(top_v, peak);
    inline for (0..4) |j| b.storeVar(acc[j], b.fma(b.loadVar(acc[j], tf32), rs, b.fmul(w_exp, vv_raw[j])));

    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(ki, b.constU32(1)));
    b.loopEnd(lp);

    var if_s1 = b.ifBegin(is_single);
    const mv = b.loadVar(mass_v, tf32);
    const inv = b.select(tf32, b.fGt(mv, b.constF32(0.0)), b.fdiv(b.constF32(1.0), mv), b.constF32(0.0));
    var out4: [4]u32 = undefined;
    inline for (0..4) |j| out4[j] = b.fmul(b.loadVar(acc[j], tf32), inv);
    b.storeV2U32(b.addr2D(dir_out, b.uadd(b.umul(row, heads), head), b.constU32(32), lane, 3), nc.emitPackBf16x4(&b, out4[0], out4[1], out4[2], out4[3]));
    b.elseBegin(&if_s1);
    const if_l0b = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(pm_ptr, slot_out), b.loadVar(top_v, tf32));
    b.storeF32(b.addrF32(pl_ptr, slot_out), b.loadVar(mass_v, tf32));
    b.ifEnd(if_l0b);
    b.storeV4F32(b.addr2D(po_ptr, slot_out, b.constU32(32), lane, 4), b.compositeConstruct(b.typeV4F32(), &.{
        b.loadVar(acc[0], tf32),
        b.loadVar(acc[1], tf32),
        b.loadVar(acc[2], tf32),
        b.loadVar(acc[3], tf32),
    }));
    b.ifEnd(if_s1);
    return try b.finish();
}

/// Merge DFlash2 attention partials across `blocks` -> BF16 O[rows, heads*128].
/// Slots: 0=PM, 1=PL, 2=PO, 3=O(bf16), 4=(rows, heads), 5=(blocks, 0).
/// Grid: (heads, rows, 1), Local: (32, 1, 1).
pub fn buildDf2AttendMerge(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const pm_ptr = b.loadSlot(0);
    const pl_ptr = b.loadSlot(1);
    const po_ptr = b.loadSlot(2);
    const o_ptr = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const heads = b.loadSlotU32Hi(4);
    const blocks = b.loadSlotU32Lo(5);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, heads), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const base = b.umul(b.uadd(b.umul(head, rows), row), blocks);
    const neg_inf = b.constF32(-std.math.inf(f32));
    const top_v = b.declVarInit(tf32, neg_inf);
    const z_v = b.declVarInit(tu32, b.constU32(0));
    const lp1 = b.loopBegin();
    const z1 = b.loadVar(z_v, tu32);
    b.loopCond(lp1, b.uLt(z1, blocks));
    b.storeVar(top_v, b.fMax(b.loadVar(top_v, tf32), b.loadF32(b.addrF32(pm_ptr, b.uadd(base, z1)))));
    b.loopContinue(lp1);
    b.storeVar(z_v, b.uadd(z1, b.constU32(1)));
    b.loopEnd(lp1);

    const top = b.loadVar(top_v, tf32);
    var acc: [4]u32 = undefined;
    inline for (0..4) |j| acc[j] = b.declVarInit(tf32, b.constF32(0.0));
    const mass_v = b.declVarInit(tf32, b.constF32(0.0));

    b.storeVar(z_v, b.constU32(0));
    const lp2 = b.loopBegin();
    const z2 = b.loadVar(z_v, tu32);
    b.loopCond(lp2, b.uLt(z2, blocks));
    const sl = b.uadd(base, z2);
    const mv = b.loadF32(b.addrF32(pm_ptr, sl));
    const if_ok = b.ifBegin(b.fNe(mv, neg_inf));
    const w = b.exp(b.fsub(mv, top));
    b.storeVar(mass_v, b.fma(b.loadF32(b.addrF32(pl_ptr, sl)), w, b.loadVar(mass_v, tf32)));
    const po = b.loadV4F32(b.addr2D(po_ptr, sl, b.constU32(32), lane, 4));
    inline for (0..4) |j| b.storeVar(acc[j], b.fma(b.compositeExtract(tf32, po, j), w, b.loadVar(acc[j], tf32)));
    b.ifEnd(if_ok);
    b.loopContinue(lp2);
    b.storeVar(z_v, b.uadd(z2, b.constU32(1)));
    b.loopEnd(lp2);

    const msum = b.loadVar(mass_v, tf32);
    const inv = b.select(tf32, b.fGt(msum, b.constF32(0.0)), b.fdiv(b.constF32(1.0), msum), b.constF32(0.0));
    var out4: [4]u32 = undefined;
    inline for (0..4) |j| out4[j] = b.fmul(b.loadVar(acc[j], tf32), inv);
    b.storeV2U32(b.addr2D(o_ptr, b.uadd(b.umul(row, heads), head), b.constU32(32), lane, 3), nc.emitPackBf16x4(&b, out4[0], out4[1], out4[2], out4[3]));
    return try b.finish();
}

/// Stage 1 zero-atomic Top-32 per 2048-vocab chunk (BF16 logits -> pvals/pids with optional LUT remap!).
/// Slots: 0=logits(bf16[rows, vocab]), 1=pvals(f32[rows, chunks, k]), 2=pids(u32), 3=lut(u32),
///        4=(rows, vocab), 5=(k, chunks), 6=(has_lut, 0).
/// Grid: (chunks, rows, 1), Local: (256, 1, 1).
pub fn buildDf2Topk32Part(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sm_v = b.declareWorkgroupArray(tf32, 8);
    const sm_i = b.declareWorkgroupArray(tu32, 8);
    const sm_win = b.declareWorkgroupArray(tu32, 1);

    const logits = b.loadSlot(0);
    const pvals = b.loadSlot(1);
    const pids = b.loadSlot(2);
    const lut = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const vocab = b.loadSlotU32Hi(4);
    const topk = b.loadSlotU32Lo(5);
    const chunks = b.loadSlotU32Hi(5);
    const has_lut = b.iNotEqual(b.loadSlotU32Lo(6), b.constU32(0));

    const chunk = b.workgroupIdX();
    const row = b.workgroupIdY();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));
    const oob = b.ifBegin(b.logicalOr(b.uGe(chunk, chunks), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const neg_inf = b.constF32(-std.math.inf(f32));
    const inv_id = b.constU32(0xFFFFFFFF);
    const idx0 = b.uadd(b.shl32(chunk, b.constU32(11)), b.shl32(t, b.constU32(3)));
    const row_ptr = b.addr2D(logits, row, vocab, b.constU32(0), 1);

    var rv: [8]u32 = undefined;
    var ri: [8]u32 = undefined;
    const lv_v = b.declVarInit(tf32, neg_inf);
    const li_v = b.declVarInit(tu32, inv_id);
    inline for (0..8) |j| {
        rv[j] = b.declVarInit(tf32, neg_inf);
        ri[j] = b.declVarInit(tu32, inv_id);
    }

    var if_fast = b.ifBegin(b.uLe(b.uadd(idx0, b.constU32(8)), vocab));
    const v8 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrU16(row_ptr, idx0)));
    inline for (0..8) |j| {
        const tok = b.uadd(idx0, b.constU32(j));
        b.storeVar(rv[j], v8[j]);
        b.storeVar(ri[j], tok);
        const cur_v = b.loadVar(lv_v, tf32);
        const cur_i = b.loadVar(li_v, tu32);
        const bet = b.fGt(v8[j], cur_v);
        b.storeVar(lv_v, b.select(tf32, bet, v8[j], cur_v));
        b.storeVar(li_v, b.select(tu32, bet, tok, cur_i));
    }
    b.elseBegin(&if_fast);
    inline for (0..8) |j| {
        const tok = b.uadd(idx0, b.constU32(j));
        const if_t = b.ifBegin(b.uLt(tok, vocab));
        const val = b.loadBf16AsF32(b.addrU16(row_ptr, tok));
        b.storeVar(rv[j], val);
        b.storeVar(ri[j], tok);
        const cur_v = b.loadVar(lv_v, tf32);
        const cur_i = b.loadVar(li_v, tu32);
        const bet = b.fGt(val, cur_v);
        b.storeVar(lv_v, b.select(tf32, bet, val, cur_v));
        b.storeVar(li_v, b.select(tu32, bet, tok, cur_i));
        b.ifEnd(if_t);
    }
    b.ifEnd(if_fast);

    const out_base = b.umul(b.uadd(b.umul(row, chunks), chunk), topk);
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const ki = b.loadVar(k_v, tu32);
    nc.loopCondDontUnroll(&b, lp_k, b.uLt(ki, topk));

    const lv = b.loadVar(lv_v, tf32);
    const li = b.loadVar(li_v, tu32);
    const sv = nc.reduceWave32Max(&b, lv);
    const si = b.subgroupUMin(b.select(tu32, b.fEq(lv, sv), li, inv_id));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sm_v, sg, sv);
    b.storeWorkgroup(sm_i, sg, si);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_sg0 = b.ifBegin(b.iEqual(sg, b.constU32(0)));
    const gv = b.select(tf32, b.uLt(lane, b.constU32(8)), b.loadWorkgroup(sm_v, b.and32(lane, b.constU32(7))), neg_inf);
    const gi = b.select(tu32, b.uLt(lane, b.constU32(8)), b.loadWorkgroup(sm_i, b.and32(lane, b.constU32(7))), inv_id);
    const bv = nc.reduceWave32Max(&b, gv);
    const bi = b.subgroupUMin(b.select(tu32, b.fEq(gv, bv), gi, inv_id));
    const if_t0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sm_win, b.constU32(0), bi);
    const out_i = b.uadd(out_base, ki);
    b.storeF32(b.addrF32(pvals, out_i), bv);
    const mapped_v = b.declVarInit(tu32, bi);
    const if_map = b.ifBegin(b.logicalAnd(has_lut, b.uLt(bi, vocab)));
    b.storeVar(mapped_v, b.loadU32(b.addrU32(lut, bi)));
    b.ifEnd(if_map);
    b.storeU32(b.addrU32(pids, out_i), b.loadVar(mapped_v, tu32));
    b.ifEnd(if_t0);
    b.ifEnd(if_sg0);
    b.workgroupBarrier();

    const win = b.loadWorkgroup(sm_win, b.constU32(0));
    const if_w = b.ifBegin(b.iEqual(li, win));
    b.storeVar(lv_v, neg_inf);
    b.storeVar(li_v, inv_id);
    inline for (0..8) |j| {
        const cij = b.loadVar(ri[j], tu32);
        var if_rm = b.ifBegin(b.iEqual(cij, win));
        b.storeVar(rv[j], neg_inf);
        b.storeVar(ri[j], inv_id);
        b.elseBegin(&if_rm);
        const cv = b.loadVar(rv[j], tf32);
        const cur_v = b.loadVar(lv_v, tf32);
        const cur_i = b.loadVar(li_v, tu32);
        const bet = b.logicalOr(b.fGt(cv, cur_v), b.logicalAnd(b.fEq(cv, cur_v), b.uLt(cij, cur_i)));
        b.storeVar(lv_v, b.select(tf32, bet, cv, cur_v));
        b.storeVar(li_v, b.select(tu32, bet, cij, cur_i));
        b.ifEnd(if_rm);
    }
    b.ifEnd(if_w);

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(ki, b.constU32(1)));
    b.loopEnd(lp_k);
    return try b.finish();
}

/// Stage 2 Top-32 Join across chunks -> exact top-k values & vocab IDs per row!
/// Slots: 0=pvals(f32), 1=pids(u32), 2=vals_out(f32[rows, k]), 3=ids_out(u32[rows, k]), 4=(rows, k), 5=(chunks, 0).
/// Grid: (rows, 1, 1), Local: (256, 1, 1).
pub fn buildDf2Topk32Join(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sm_v = b.declareWorkgroupArray(tf32, 8);
    const sm_i = b.declareWorkgroupArray(tu32, 8);
    const sm_win = b.declareWorkgroupArray(tu32, 1);

    const pvals = b.loadSlot(0);
    const pids = b.loadSlot(1);
    const vals_out = b.loadSlot(2);
    const ids_out = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const topk = b.loadSlotU32Hi(4);
    const chunks = b.loadSlotU32Lo(5);

    const row = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const total = b.umul(chunks, topk);
    const row_base = b.umul(row, total);
    const neg_inf = b.constF32(-std.math.inf(f32));
    const inv_id = b.constU32(0xFFFFFFFF);

    // 32K shortlist -> 16 chunks * 32 = 512 items -> 2 items/thread! Support up to 16 items/thread (262K full vocab)!
    var rv: [16]u32 = undefined;
    var ri: [16]u32 = undefined;
    inline for (0..16) |j| {
        rv[j] = b.declVarInit(tf32, neg_inf);
        ri[j] = b.declVarInit(tu32, inv_id);
    }
    const lv_v = b.declVarInit(tf32, neg_inf);
    const li_v = b.declVarInit(tu32, inv_id);

    inline for (0..16) |j| {
        const idx = b.uadd(t, b.constU32(j * 256));
        const if_in = b.ifBegin(b.uLt(idx, total));
        const val = b.loadF32(b.addrF32(pvals, b.uadd(row_base, idx)));
        const id = b.loadU32(b.addrU32(pids, b.uadd(row_base, idx)));
        b.storeVar(rv[j], val);
        b.storeVar(ri[j], id);
        const cur_v = b.loadVar(lv_v, tf32);
        const cur_i = b.loadVar(li_v, tu32);
        const bet = b.logicalOr(b.fGt(val, cur_v), b.logicalAnd(b.fEq(val, cur_v), b.uLt(id, cur_i)));
        b.storeVar(lv_v, b.select(tf32, bet, val, cur_v));
        b.storeVar(li_v, b.select(tu32, bet, id, cur_i));
        b.ifEnd(if_in);
    }

    const dst_base = b.umul(row, topk);
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const ki = b.loadVar(k_v, tu32);
    nc.loopCondDontUnroll(&b, lp_k, b.uLt(ki, topk));

    const lv = b.loadVar(lv_v, tf32);
    const li = b.loadVar(li_v, tu32);
    const sv = nc.reduceWave32Max(&b, lv);
    const si = b.subgroupUMin(b.select(tu32, b.fEq(lv, sv), li, inv_id));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sm_v, sg, sv);
    b.storeWorkgroup(sm_i, sg, si);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_sg0 = b.ifBegin(b.iEqual(sg, b.constU32(0)));
    const gv = b.select(tf32, b.uLt(lane, b.constU32(8)), b.loadWorkgroup(sm_v, b.and32(lane, b.constU32(7))), neg_inf);
    const gi = b.select(tu32, b.uLt(lane, b.constU32(8)), b.loadWorkgroup(sm_i, b.and32(lane, b.constU32(7))), inv_id);
    const bv = nc.reduceWave32Max(&b, gv);
    const bi = b.subgroupUMin(b.select(tu32, b.fEq(gv, bv), gi, inv_id));
    const if_t0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sm_win, b.constU32(0), bi);
    b.storeF32(b.addrF32(vals_out, b.uadd(dst_base, ki)), bv);
    b.storeU32(b.addrU32(ids_out, b.uadd(dst_base, ki)), bi);
    b.ifEnd(if_t0);
    b.ifEnd(if_sg0);
    b.workgroupBarrier();

    const win = b.loadWorkgroup(sm_win, b.constU32(0));
    const if_w = b.ifBegin(b.iEqual(li, win));
    b.storeVar(lv_v, neg_inf);
    b.storeVar(li_v, inv_id);
    inline for (0..16) |j| {
        const cij = b.loadVar(ri[j], tu32);
        var if_rm = b.ifBegin(b.iEqual(cij, win));
        b.storeVar(rv[j], neg_inf);
        b.storeVar(ri[j], inv_id);
        b.elseBegin(&if_rm);
        const cv = b.loadVar(rv[j], tf32);
        const cur_v = b.loadVar(lv_v, tf32);
        const cur_i = b.loadVar(li_v, tu32);
        const bet = b.logicalOr(b.fGt(cv, cur_v), b.logicalAnd(b.fEq(cv, cur_v), b.uLt(cij, cur_i)));
        b.storeVar(lv_v, b.select(tf32, bet, cv, cur_v));
        b.storeVar(li_v, b.select(tu32, bet, cij, cur_i));
        b.ifEnd(if_rm);
    }
    b.ifEnd(if_w);

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(ki, b.constU32(1)));
    b.loopEnd(lp_k);
    return try b.finish();
}

/// 32-wave parallel CandidateSelector greedy bilinear walk (rank=256, top<=32, 1024 threads = 32 wave32s!).
/// Slots: 0=UV(f32[slots,top]), 1=UI(u32[slots,top]), 2=H(bf16[slots,rank]), 3=A(bf16[vocab,rank]),
///        4=B(bf16[vocab,rank]), 5=seq(u32[slots+1]), 6=probs(f32[slots]),
///        7=(slots, rank), 8=(top, vocab), 9=(softcap_f32, inv_t_f32).
/// Grid: (1, 1, 1), Local: (32, 32, 1) = 1024 threads!
pub fn buildDf2Walk(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 32, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const ah = b.declareWorkgroupArray(tf32, 256);
    const cscore = b.declareWorkgroupArray(tf32, 32);
    const prev_sh = b.declareWorkgroupArray(tu32, 1);

    const uv_ptr = b.loadSlot(0);
    const ui_ptr = b.loadSlot(1);
    const h_ptr = b.loadSlot(2);
    const a_ptr = b.loadSlot(3);
    const b_ptr = b.loadSlot(4);
    const seq_ptr = b.loadSlot(5);
    const probs_ptr = b.loadSlot(6);
    const slots = b.loadSlotU32Lo(7);
    const rank = b.loadSlotU32Hi(7);
    const top = b.loadSlotU32Lo(8);
    const vocab = b.loadSlotU32Hi(8);
    const softcap = b.loadSlotF32Lo(9);
    const inv_t = b.loadSlotF32Hi(9);

    const lane = b.localIdX();
    const sg = b.localIdY();
    const tid = b.uadd(b.shl32(sg, b.constU32(5)), lane);
    const neg_inf = b.constF32(-std.math.inf(f32));

    const if_t0 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    b.storeWorkgroup(prev_sh, b.constU32(0), b.loadU32(b.addrU32(seq_ptr, b.constU32(0))));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const e_v = b.declVarInit(tu32, b.constU32(0));
    const lp_e = b.loopBegin();
    const e = b.loadVar(e_v, tu32);
    nc.loopCondDontUnroll(&b, lp_e, b.uLt(e, slots));

    const prev = b.loadWorkgroup(prev_sh, b.constU32(0));
    const if_ah = b.ifBegin(b.logicalAnd(b.uLt(prev, vocab), b.uLt(tid, rank)));
    const av = b.loadBf16AsF32(b.addr2D(a_ptr, prev, rank, tid, 1));
    const hv = b.loadBf16AsF32(b.addr2D(h_ptr, e, rank, tid, 1));
    b.storeWorkgroup(ah, tid, nc.emitRoundBf16(&b, b.fmul(av, hv)));
    b.ifEnd(if_ah);
    b.workgroupBarrier();

    const if_cand = b.ifBegin(b.uLt(sg, top));
    const cand = b.loadU32(b.addr2D(ui_ptr, e, top, sg, 2));
    const ok_c = b.logicalAnd(b.uLt(prev, vocab), b.uLt(cand, vocab));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_dot = b.ifBegin(ok_c);
    const br = b.addr2D(b_ptr, cand, rank, b.constU32(0), 1);
    const off8 = b.shl32(lane, b.constU32(3));
    const bv8 = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrU16(br, off8)));
    var dot_l = b.constF32(0.0);
    inline for (0..8) |j| dot_l = b.fma(b.loadWorkgroup(ah, b.uadd(off8, b.constU32(j))), bv8[j], dot_l);
    b.storeVar(acc_v, dot_l);
    b.ifEnd(if_dot);
    const pair = nc.reduceWave32Sum(&b, b.loadVar(acc_v, tf32));

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const sc_v = b.declVarInit(tf32, neg_inf);
    const if_sc = b.ifBegin(ok_c);
    const uval = b.loadF32(b.addr2D(uv_ptr, e, top, sg, 2));
    const sv0 = nc.emitRoundBf16(&b, b.fadd(uval, nc.emitRoundBf16(&b, pair)));
    b.storeVar(sc_v, sv0);
    const if_cap = b.ifBegin(b.fGt(softcap, b.constF32(0.0)));
    b.storeVar(sc_v, b.fmul(softcap, b.tanh(b.fdiv(sv0, softcap))));
    b.ifEnd(if_cap);
    b.ifEnd(if_sc);
    b.storeWorkgroup(cscore, sg, b.loadVar(sc_v, tf32));
    b.ifEnd(if_l0);
    b.ifEnd(if_cand);
    b.workgroupBarrier();

    const if_sg0 = b.ifBegin(b.iEqual(sg, b.constU32(0)));
    const in_top = b.uLt(lane, top);
    const my_s = b.select(tf32, in_top, b.loadWorkgroup(cscore, lane), neg_inf);
    const best = nc.reduceWave32Max(&b, my_s);
    const best_c = b.subgroupUMin(b.select(tu32, b.logicalAnd(in_top, b.fEq(my_s, best)), lane, b.constU32(32)));
    const p_num = b.select(tf32, b.logicalAnd(in_top, b.fGt(my_s, neg_inf)), b.exp(b.fmul(b.fsub(my_s, best), inv_t)), b.constF32(0.0));
    const p_den = nc.reduceWave32Sum(&b, p_num);
    const if_w0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const ok_w = b.logicalAnd(b.uLt(best_c, top), b.fGt(best, neg_inf));
    const safe_c = b.select(tu32, ok_w, best_c, b.constU32(0));
    const next_tok = b.select(tu32, ok_w, b.loadU32(b.addr2D(ui_ptr, e, top, safe_c, 2)), b.constU32(0xFFFFFFFF));
    b.storeWorkgroup(prev_sh, b.constU32(0), next_tok);
    b.storeU32(b.addrU32(seq_ptr, b.uadd(e, b.constU32(1))), next_tok);
    const pr = b.select(tf32, b.logicalAnd(ok_w, b.fGt(p_den, b.constF32(0.0))), b.fdiv(b.constF32(1.0), p_den), b.constF32(0.0));
    b.storeF32(b.addrF32(probs_ptr, e), pr);
    b.ifEnd(if_w0);
    b.ifEnd(if_sg0);
    b.workgroupBarrier();

    b.loopContinue(lp_e);
    b.storeVar(e_v, b.uadd(e, b.constU32(1)));
    b.loopEnd(lp_e);
    return try b.finish();
}
