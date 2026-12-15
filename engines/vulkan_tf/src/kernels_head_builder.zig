//! kernels head implementation.
const gpu = @import("gpu.zig");
const kernels_ops = @import("kernels_ops.zig");
const std = @import("std");
pub const Builder = kernels_ops.Builder;

pub fn buildArgmaxF32(a: std.mem.Allocator) ![]u32 {
    return buildArgmaxF32With(a, true);
}

pub fn buildArgmaxF32Tree(a: std.mem.Allocator) ![]u32 {
    return buildArgmaxF32With(a, false);
}

pub fn buildArgmaxF32ForCaps(a: std.mem.Allocator, caps: gpu.DeviceCaps) ![]u32 {
    return buildArgmaxF32With(a, caps.has_compute_subgroup_arithmetic);
}

pub fn buildArgmaxF32With(a: std.mem.Allocator, use_subgroup_arithmetic: bool) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_v = b.declareWorkgroupArray(tf32, 256);
    const shared_i = b.declareWorkgroupArray(tu32, 256);
    const logits = b.loadSlot(0);
    const out_u32 = b.loadSlot(1);
    const vocab_size = b.loadSlotU32Lo(2);
    const rows_opt = b.loadSlotU32Hi(2);
    const lid = b.localIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalAnd(b.iNotEqual(rows_opt, b.constU32(0)), b.uGe(row, rows_opt)));
    b.ret();
    b.ifEnd(oob);
    const row_base = b.addU64(logits, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(vocab_size)), 2));
    const neg_max = b.constF32(-3.4028234e38);
    const exp_mask = b.constU32(0x7F800000);
    const sentinel = b.constU32(0xFFFFFFFF);
    const best_v = b.declVarInit(tf32, neg_max);
    const best_i = b.declVarInit(tu32, sentinel);
    const vec_limit = b.and32(vocab_size, b.constU32(0xFFFFFC00));
    const base_v = b.declVarInit(tu32, b.constU32(0));
    // Vectorized 4-wide (1024-elem/WG) bulk scan with uniform loop header and subgroup barrier.
    const lp_vec = b.loopBegin();
    const base = b.loadVar(base_v, tu32);
    b.loopCond(lp_vec, b.uLt(base, vec_limit));
    const idx0 = b.uadd(base, b.shl32(lid, b.constU32(2)));
    const v4 = b.loadV4F32A(b.addrF32(row_base, idx0), 4);
    inline for (0..4) |ci| {
        const v = b.compositeExtract(tf32, v4, ci);
        const idx = if (ci == 0) idx0 else b.uadd(idx0, b.constU32(ci));
        const is_fin = b.iNotEqual(b.and32(b.bitcast(tu32, v), exp_mask), exp_mask);
        const cur_v = b.loadVar(best_v, tf32);
        const cur_i = b.loadVar(best_i, tu32);
        const is_empty = b.iEqual(cur_i, sentinel);
        const better = b.logicalOr(is_empty, b.logicalOr(b.fGt(v, cur_v), b.logicalAnd(b.fEq(v, cur_v), b.uLt(idx, cur_i))));
        const wins = b.logicalAnd(is_fin, better);
        b.storeVar(best_v, b.select(tf32, wins, v, cur_v));
        b.storeVar(best_i, b.select(tu32, wins, idx, cur_i));
    }
    b.subgroupBarrier();
    b.loopContinue(lp_vec);
    b.storeVar(base_v, b.uadd(b.loadVar(base_v, tu32), b.constU32(1024)));
    b.loopEnd(lp_vec);
    // Uniform-header scalar tail for remaining <1024 elements.
    const lp_tail = b.loopBegin();
    const tbase = b.loadVar(base_v, tu32);
    b.loopCond(lp_tail, b.uLt(tbase, vocab_size));
    const idx = b.uadd(tbase, lid);
    const if_in = b.ifBegin(b.uLt(idx, vocab_size));
    const v = b.loadF32(b.addrF32(row_base, idx));
    const is_fin = b.iNotEqual(b.and32(b.bitcast(tu32, v), exp_mask), exp_mask);
    const cur_v = b.loadVar(best_v, tf32);
    const cur_i = b.loadVar(best_i, tu32);
    const is_empty = b.iEqual(cur_i, sentinel);
    const better = b.logicalOr(is_empty, b.logicalOr(b.fGt(v, cur_v), b.logicalAnd(b.fEq(v, cur_v), b.uLt(idx, cur_i))));
    const wins = b.logicalAnd(is_fin, better);
    b.storeVar(best_v, b.select(tf32, wins, v, cur_v));
    b.storeVar(best_i, b.select(tu32, wins, idx, cur_i));
    b.ifEnd(if_in);
    b.subgroupBarrier();
    b.loopContinue(lp_tail);
    b.storeVar(base_v, b.uadd(b.loadVar(base_v, tu32), b.constU32(256)));
    b.loopEnd(lp_tail);
    if (!use_subgroup_arithmetic) {
        b.storeWorkgroup(shared_v, lid, b.loadVar(best_v, tf32));
        b.storeWorkgroup(shared_i, lid, b.loadVar(best_i, tu32));
        b.workgroupBarrier();
        inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
            const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
            const other = b.uadd(lid, b.constU32(stride));
            const av = b.loadWorkgroup(shared_v, lid);
            const ai = b.loadWorkgroup(shared_i, lid);
            const bv = b.loadWorkgroup(shared_v, other);
            const bi = b.loadWorkgroup(shared_i, other);
            const b_valid = b.iNotEqual(bi, sentinel);
            const a_empty = b.iEqual(ai, sentinel);
            const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bv, av), b.logicalAnd(b.fEq(bv, av), b.uLt(bi, ai))));
            const b_wins = b.logicalAnd(b_valid, b_better);
            b.storeWorkgroup(shared_v, lid, b.select(tf32, b_wins, bv, av));
            b.storeWorkgroup(shared_i, lid, b.select(tu32, b_wins, bi, ai));
            b.ifEnd(if_red);
            b.workgroupBarrier();
        }
        const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
        const winner = b.loadWorkgroup(shared_i, b.constU32(0));
        const final_id = b.select(tu32, b.iEqual(winner, sentinel), b.constU32(0), winner);
        b.storeU32(b.addrU32(out_u32, row), final_id);
        b.ifEnd(if_t0);
        return try b.finish();
    }
    const neg_inf = b.bitcast(tf32, b.constU32(0xFF800000));
    const my_v = b.loadVar(best_v, tf32);
    const my_i = b.loadVar(best_i, tu32);
    const my_valid = b.iNotEqual(my_i, sentinel);
    const sg_max = b.subgroupFMax(b.select(tf32, my_valid, my_v, neg_inf));
    const sg_cand_i = b.select(tu32, b.logicalAnd(my_valid, b.fEq(my_v, sg_max)), my_i, sentinel);
    const sg_min_i = b.subgroupUMin(sg_cand_i);
    const sg_size = b.subgroupSize();
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();

    // Single-subgroup workgroups skip LDS and workgroup barriers completely.
    const if_single = b.ifBegin(b.uGe(sg_size, b.constU32(256)));
    const if_s0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const final_single = b.select(tu32, b.iEqual(sg_min_i, sentinel), b.constU32(0), sg_min_i);
    b.storeU32(b.addrU32(out_u32, row), final_single);
    b.ifEnd(if_s0);
    b.ret();
    b.ifEnd(if_single);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_v, sg_id, sg_max);
    b.storeWorkgroup(shared_i, sg_id, sg_min_i);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_sg0 = b.ifBegin(b.iEqual(sg_id, b.constU32(0)));
    const num_sg = b.udiv32(b.uadd(b.constU32(255), sg_size), sg_size);
    const acc_v = b.declVarInit(tf32, neg_inf);
    const acc_i = b.declVarInit(tu32, sentinel);
    const s_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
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
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), sg_size));
    b.loopEnd(lp);
    const lv = b.loadVar(acc_v, tf32);
    const li = b.loadVar(acc_i, tu32);
    const l_valid = b.iNotEqual(li, sentinel);
    const f_max = b.subgroupFMax(b.select(tf32, l_valid, lv, neg_inf));
    const f_cand_i = b.select(tu32, b.logicalAnd(l_valid, b.fEq(lv, f_max)), li, sentinel);
    const f_min_i = b.subgroupUMin(f_cand_i);
    const if_w0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const final_id = b.select(tu32, b.iEqual(f_min_i, sentinel), b.constU32(0), f_min_i);
    b.storeU32(b.addrU32(out_u32, row), final_id);
    b.ifEnd(if_w0);
    b.ifEnd(if_sg0);
    return try b.finish();
}

pub fn buildF32ToF16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const n_elems = b.loadSlotU32Lo(2);
    const base = b.shl32(b.globalIdX(), b.constU32(2));
    const oob = b.ifBegin(b.uGe(base, n_elems));
    b.ret();
    b.ifEnd(oob);
    var if_vec = b.ifBegin(b.uLe(b.uadd(base, b.constU32(4)), n_elems));
    const v4 = b.loadV4F32A(b.addU64(src, b.shlU64(b.u32ToU64(base), 2)), 4);
    const x0 = b.compositeExtract(tf32, v4, 0);
    const x1 = b.compositeExtract(tf32, v4, 1);
    const x2 = b.compositeExtract(tf32, v4, 2);
    const x3 = b.compositeExtract(tf32, v4, 3);
    const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ x0, x1 }));
    const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ x2, x3 }));
    const dst_addr = b.addU64(dst, b.shlU64(b.u32ToU64(base), 1));
    b.storePsb(tv2u32, dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }), 4);
    b.elseBegin(&if_vec);
    inline for (0..3) |t| {
        const idx = if (t == 0) base else b.uadd(base, b.constU32(t));
        const ok = b.ifBegin(b.uLt(idx, n_elems));
        b.storeF32AsF16(b.addrF16(dst, idx), b.loadF32(b.addrF32(src, idx)));
        b.ifEnd(ok);
    }
    b.ifEnd(if_vec);
    return try b.finish();
}

/// Host form of f32ToBf16Nan: round to nearest even; a NaN stays a quiet NaN with its sign and top payload.
pub fn f32ToBf16Bits(bits: u32) u16 {
    if (bits & 0x7FFF_FFFF > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
}

/// The rounding bias alone carries NaNs with low payload bits into Inf, and all-ones NaNs into a signed zero.
fn f32ToBf16Nan(b: *Builder, x: u32) u32 {
    const tu32 = b.typeU32();
    const bits = b.bitcast(tu32, x);
    const is_nan = b.uGt(b.and32(bits, b.constU32(0x7FFF_FFFF)), b.constU32(0x7F80_0000));
    const quiet = b.or32(b.shr32(bits, b.constU32(16)), b.constU32(0x0040));
    const rounded = b.uConvert(tu32, b.f32ToBf16(x));
    return b.uConvert(b.typeU16(), b.select(tu32, is_nan, quiet, rounded));
}

pub fn buildF32ToBf16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const n_elems = b.loadSlotU32Lo(2);
    const base = b.shl32(b.globalIdX(), b.constU32(2));
    const oob = b.ifBegin(b.uGe(base, n_elems));
    b.ret();
    b.ifEnd(oob);
    var if_vec = b.ifBegin(b.uLe(b.uadd(base, b.constU32(4)), n_elems));
    const v4 = b.loadV4F32A(b.addU64(src, b.shlU64(b.u32ToU64(base), 2)), 4);
    const b0 = b.uConvert(tu32, f32ToBf16Nan(&b, b.compositeExtract(tf32, v4, 0)));
    const b1 = b.uConvert(tu32, f32ToBf16Nan(&b, b.compositeExtract(tf32, v4, 1)));
    const b2 = b.uConvert(tu32, f32ToBf16Nan(&b, b.compositeExtract(tf32, v4, 2)));
    const b3 = b.uConvert(tu32, f32ToBf16Nan(&b, b.compositeExtract(tf32, v4, 3)));
    const p0 = b.or32(b0, b.shl32(b1, b.constU32(16)));
    const p1 = b.or32(b2, b.shl32(b3, b.constU32(16)));
    const dst_addr = b.addU64(dst, b.shlU64(b.u32ToU64(base), 1));
    b.storePsb(tv2u32, dst_addr, b.compositeConstruct(tv2u32, &.{ p0, p1 }), 4);
    b.elseBegin(&if_vec);
    inline for (0..3) |t| {
        const idx = if (t == 0) base else b.uadd(base, b.constU32(t));
        const ok = b.ifBegin(b.uLt(idx, n_elems));
        b.storeU16(b.addrU16(dst, idx), f32ToBf16Nan(&b, b.loadF32(b.addrF32(src, idx))));
        b.ifEnd(ok);
    }
    b.ifEnd(if_vec);
    return try b.finish();
}

pub fn buildF16ToF32(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const n_elems = b.loadSlotU32Lo(2);
    const base = b.shl32(b.globalIdX(), b.constU32(2));
    const oob = b.ifBegin(b.uGe(base, n_elems));
    b.ret();
    b.ifEnd(oob);
    var if_vec = b.ifBegin(b.uLe(b.uadd(base, b.constU32(4)), n_elems));
    const src_addr = b.addU64(src, b.shlU64(b.u32ToU64(base), 1));
    const pair = b.loadPsb(tv2u32, src_addr, 4);
    const lo = b.unpackF16Pair(b.compositeExtract(tu32, pair, 0));
    const hi = b.unpackF16Pair(b.compositeExtract(tu32, pair, 1));
    const v4 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, lo, 0),
        b.compositeExtract(tf32, lo, 1),
        b.compositeExtract(tf32, hi, 0),
        b.compositeExtract(tf32, hi, 1),
    });
    b.storeV4F32A(b.addU64(dst, b.shlU64(b.u32ToU64(base), 2)), v4, 4);
    b.elseBegin(&if_vec);
    inline for (0..3) |t| {
        const idx = if (t == 0) base else b.uadd(base, b.constU32(t));
        const ok = b.ifBegin(b.uLt(idx, n_elems));
        b.storeF32(b.addrF32(dst, idx), b.loadF16AsF32(b.addrF16(src, idx)));
        b.ifEnd(ok);
    }
    b.ifEnd(if_vec);
    return try b.finish();
}

pub fn buildLogitSoftcap(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const logits = b.loadSlot(0);
    const n_elems = b.loadSlotU32Lo(1);
    const cap = b.loadSlotF32Lo(2);
    const idx = b.globalIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(idx, n_elems), b.fLe(cap, b.constF32(0.0))));
    b.ret();
    b.ifEnd(oob);
    const addr = b.addrF32(logits, idx);
    const v = b.loadF32(addr);
    const clamped = b.fClamp(b.fdiv(v, cap), b.constF32(-15.0), b.constF32(15.0));
    b.storeF32(addr, b.fmul(cap, b.tanh(clamped)));
    return try b.finish();
}
