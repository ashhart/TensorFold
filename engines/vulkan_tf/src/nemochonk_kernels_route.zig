//! NemoChonk router top-k & 2-stage parallel FP32 argmax kernels.
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");
const Builder = spv.Builder;

/// Slots: 0=logits(f32), 1=bias(f32), 2=topk_ids(u32), 3=topk_w(f32),
pub fn buildRouterTopk(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const logits_ptr = b.loadSlot(0);
    const bias_ptr = b.loadSlot(1);
    const ids_ptr = b.loadSlot(2);
    const w_ptr = b.loadSlot(3);
    const experts = b.loadSlotU32Lo(4);
    const topk = b.loadSlotU32Hi(4);
    const routed_scale = b.loadSlotF32Lo(5);
    const rows = b.loadSlotU32Hi(5);
    const bias_on_logits = b.iNotEqual(b.loadSlotU32Lo(6), b.constU32(0));

    const r = b.workgroupIdX();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const neg_inf = b.constF32(-std.math.inf(f32));
    const pos_inf = b.constF32(std.math.inf(f32));
    const lr = b.addr2D(logits_ptr, r, experts, b.constU32(0), 2);

    // 16 experts per lane (32 * 16 = 512)
    var keys: [16]u32 = undefined;
    var scores: [16]u32 = undefined;
    inline for (0..16) |j| {
        keys[j] = b.declVarInit(tf32, neg_inf);
        scores[j] = b.declVarInit(tf32, b.constF32(0.0));
        const id = b.uadd(lane, b.constU32(j * 32));
        const if_ok = b.ifBegin(b.uLt(id, experts));
        const raw = b.loadF32(b.addrF32(lr, id));
        const sc = nc.emitSigmoid(&b, raw);
        const ky_base = b.select(tf32, bias_on_logits, raw, sc);
        const ky_raw = b.fadd(ky_base, b.loadF32(b.addrF32(bias_ptr, id)));
        const ky = b.select(tf32, b.isNan(ky_raw), pos_inf, ky_raw);
        b.storeVar(keys[j], ky);
        b.storeVar(scores[j], sc);
        b.ifEnd(if_ok);
    }

    // Store picked ids/scores in a 16-entry local array or workgroup array for lane 0
    const picked_ids = b.declareWorkgroupArray(tu32, 16);
    const picked_sc = b.declareWorkgroupArray(tf32, 16);

    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    nc.loopCondDontUnroll(&b, lp_k, b.uLt(k, topk));

    var bv = neg_inf;
    var bid = b.constU32(0xFFFFFFFF);
    var bsc = b.constF32(0.0);
    inline for (0..16) |j| {
        const kv = b.loadVar(keys[j], tf32);
        const id = b.uadd(lane, b.constU32(j * 32));
        const better = b.logicalOr(b.fGt(kv, bv), b.logicalAnd(b.fEq(kv, bv), b.uLt(id, bid)));
        bv = b.select(tf32, better, kv, bv);
        bid = b.select(tu32, better, id, bid);
        bsc = b.select(tf32, better, b.loadVar(scores[j], tf32), bsc);
    }

    inline for (.{ 16, 8, 4, 2, 1 }) |off| {
        const ov = b.subgroupShuffleXor(tf32, bv, b.constU32(off));
        const oid = b.subgroupShuffleXor(tu32, bid, b.constU32(off));
        const osc = b.subgroupShuffleXor(tf32, bsc, b.constU32(off));
        const obet = b.logicalOr(b.fGt(ov, bv), b.logicalAnd(b.fEq(ov, bv), b.uLt(oid, bid)));
        bv = b.select(tf32, obet, ov, bv);
        bid = b.select(tu32, obet, oid, bid);
        bsc = b.select(tf32, obet, osc, bsc);
    }

    // Clear chosen slot in the owning lane
    const own_lane = b.iEqual(b.and32(bid, b.constU32(31)), lane);
    const slot_j = b.shr32(bid, b.constU32(5));
    const if_own = b.ifBegin(own_lane);
    inline for (0..16) |j| {
        const is_j = b.iEqual(slot_j, b.constU32(j));
        b.storeVar(keys[j], b.select(tf32, is_j, neg_inf, b.loadVar(keys[j], tf32)));
    }
    b.ifEnd(if_own);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(picked_ids, k, bid);
    b.storeWorkgroup(picked_sc, k, bsc);
    b.ifEnd(if_l0);

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    const if_out = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const sum_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(k_v, b.constU32(0));
    const lp_s = b.loopBegin();
    const ks = b.loadVar(k_v, tu32);
    b.loopCond(lp_s, b.uLt(ks, topk));
    b.storeVar(sum_v, b.fadd(b.loadVar(sum_v, tf32), b.loadWorkgroup(picked_sc, ks)));
    b.loopContinue(lp_s);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_s);

    const sum = b.loadVar(sum_v, tf32);
    const inv = b.select(tf32, b.fGt(sum, b.constF32(0.0)), b.fdiv(routed_scale, sum), b.constF32(0.0));

    b.storeVar(k_v, b.constU32(0));
    const lp_w = b.loopBegin();
    const kw = b.loadVar(k_v, tu32);
    b.loopCond(lp_w, b.uLt(kw, topk));
    b.storeU32(b.addr2D(ids_ptr, r, topk, kw, 2), b.loadWorkgroup(picked_ids, kw));
    b.storeF32(b.addr2D(w_ptr, r, topk, kw, 2), b.fmul(b.loadWorkgroup(picked_sc, kw), inv));
    b.loopContinue(lp_w);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_w);
    b.ifEnd(if_out);

    return try b.finish();
}

/// 2-stage parallel FP32 argmax stage 1: 128 WGs x 256 threads per row over vocab V.
pub fn buildArgmaxF32Part(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_val = b.declareWorkgroupArray(tf32, 8);
    const sg_id = b.declareWorkgroupArray(tu32, 8);

    const logits = b.loadSlot(0);
    const parts = b.loadSlot(1);
    const vocab = b.loadSlotU32Lo(2);
    const rows = b.loadSlotU32Hi(2);

    const p = b.workgroupIdX();
    const r = b.workgroupIdY();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const chunk = b.shr32(b.uadd(vocab, b.constU32(127)), b.constU32(7));
    const beg = b.umul(p, chunk);
    const end = b.uMin(tu32, vocab, b.uadd(beg, chunk));
    const row_base = b.addr2D(logits, r, vocab, b.constU32(0), 2);

    const neg_inf = b.constF32(-std.math.inf(f32));
    const bv_v = b.declVarInit(tf32, neg_inf);
    const bid_v = b.declVarInit(tu32, b.constU32(0xFFFFFFFF));

    const i_v = b.declVarInit(tu32, b.uadd(beg, t));
    const lp = b.loopBegin();
    const idx = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(idx, end));
    const v = b.loadF32(b.addrF32(row_base, idx));
    const cur_v = b.loadVar(bv_v, tf32);
    const cur_id = b.loadVar(bid_v, tu32);
    // fGt is FOrdGreaterThan (false if v is NaN)
    const better = b.logicalOr(b.fGt(v, cur_v), b.logicalAnd(b.fEq(v, cur_v), b.uLt(idx, cur_id)));
    b.storeVar(bv_v, b.select(tf32, better, v, cur_v));
    b.storeVar(bid_v, b.select(tu32, better, idx, cur_id));
    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp);

    var bv = b.loadVar(bv_v, tf32);
    var bid = b.loadVar(bid_v, tu32);
    inline for (.{ 16, 8, 4, 2, 1 }) |off| {
        const ov = b.subgroupShuffleXor(tf32, bv, b.constU32(off));
        const oid = b.subgroupShuffleXor(tu32, bid, b.constU32(off));
        const obet = b.logicalOr(b.fGt(ov, bv), b.logicalAnd(b.fEq(ov, bv), b.uLt(oid, bid)));
        bv = b.select(tf32, obet, ov, bv);
        bid = b.select(tu32, obet, oid, bid);
    }

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sg_val, sg, bv);
    b.storeWorkgroup(sg_id, sg, bid);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(t, b.constU32(0)));
    var fv = b.loadWorkgroup(sg_val, b.constU32(0));
    var fid = b.loadWorkgroup(sg_id, b.constU32(0));
    inline for (1..8) |g| {
        const gv = b.loadWorkgroup(sg_val, b.constU32(g));
        const gid = b.loadWorkgroup(sg_id, b.constU32(g));
        const gbet = b.logicalOr(b.fGt(gv, fv), b.logicalAnd(b.fEq(gv, fv), b.uLt(gid, fid)));
        fv = b.select(tf32, gbet, gv, fv);
        fid = b.select(tu32, gbet, gid, fid);
    }
    const pair = b.compositeConstruct(b.typeV2U32(), &.{ b.bitcast(tu32, fv), fid });
    b.storeV2U32(b.addr2D(parts, r, b.constU32(128), p, 3), pair);
    b.ifEnd(if_t0);

    return try b.finish();
}

/// 2-stage parallel FP32 argmax stage 2: 128 threads join 128 partial winners -> out[r].
pub fn buildArgmaxF32Join(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 128, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_val = b.declareWorkgroupArray(tf32, 4);
    const sg_id = b.declareWorkgroupArray(tu32, 4);

    const parts = b.loadSlot(0);
    const out = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const use_remap = b.iNotEqual(b.loadSlotU32Hi(2), b.constU32(0));
    const remap_ptr = b.loadSlot(3);

    const r = b.workgroupIdX();
    const t = b.localIdX();
    const sg = b.shr32(t, b.constU32(5));
    const lane = b.and32(t, b.constU32(31));

    const oob = b.ifBegin(b.uGe(r, rows));
    b.ret();
    b.ifEnd(oob);

    const pr = b.loadV2U32(b.addr2D(parts, r, b.constU32(128), t, 3));
    var bv = b.bitcast(tf32, b.compositeExtract(tu32, pr, 0));
    var bid = b.compositeExtract(tu32, pr, 1);

    inline for (.{ 16, 8, 4, 2, 1 }) |off| {
        const ov = b.subgroupShuffleXor(tf32, bv, b.constU32(off));
        const oid = b.subgroupShuffleXor(tu32, bid, b.constU32(off));
        const obet = b.logicalOr(b.fGt(ov, bv), b.logicalAnd(b.fEq(ov, bv), b.uLt(oid, bid)));
        bv = b.select(tf32, obet, ov, bv);
        bid = b.select(tu32, obet, oid, bid);
    }

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sg_val, sg, bv);
    b.storeWorkgroup(sg_id, sg, bid);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(t, b.constU32(0)));
    var fv = b.loadWorkgroup(sg_val, b.constU32(0));
    var fid = b.loadWorkgroup(sg_id, b.constU32(0));
    inline for (1..4) |g| {
        const gv = b.loadWorkgroup(sg_val, b.constU32(g));
        const gid = b.loadWorkgroup(sg_id, b.constU32(g));
        const gbet = b.logicalOr(b.fGt(gv, fv), b.logicalAnd(b.fEq(gv, fv), b.uLt(gid, fid)));
        fv = b.select(tf32, gbet, gv, fv);
        fid = b.select(tu32, gbet, gid, fid);
    }
    const raw_id = b.select(tu32, b.iEqual(fid, b.constU32(0xFFFFFFFF)), b.constU32(0), fid);
    const out_v = b.declVarInit(tu32, raw_id);
    const if_rm = b.ifBegin(use_remap);
    b.storeVar(out_v, b.loadU32(b.addrU32(remap_ptr, raw_id)));
    b.ifEnd(if_rm);
    b.storeU32(b.addrU32(out, r), b.loadVar(out_v, tu32));
    b.ifEnd(if_t0);

    return try b.finish();
}
