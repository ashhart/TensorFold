//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const emitRouterScore = @import("router_score.zig").emitRouterScore;
const Builder = module_owner.Builder;
const EPS_F32 = module_owner.EPS_F32;
const NUM_EXPERTS = module_owner.NUM_EXPERTS;
const ROUTE_SCALE_F32 = module_owner.ROUTE_SCALE_F32;
const TOP_K = module_owner.TOP_K;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const emitSigmoid = module_owner.emitSigmoid;
const emitWgSum256 = module_owner.emitWgSum256;
const loopCondDontUnroll = module_owner.loopCondDontUnroll;
const packV4F32ToV2U32 = module_owner.packV4F32ToV2U32;
const reduceWave32 = module_owner.reduceWave32;
const storeV4Out = module_owner.storeV4Out;
pub fn emitWave32F16Gemv(a: std.mem.Allocator, comptime out_dim: u32) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const k_dim = b.loadSlotU32Hi(3);
    const lane = b.localIdX();
    const out_idx = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(out_idx, b.constU32(out_dim)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const x_row = b.addr2D(x_base, row, k_dim, b.constU32(0), 2);
    const w_row = b.addr2D(w_base, out_idx, k_dim, b.constU32(0), 1);
    const k_vec8_elems = b.and32(k_dim, b.constU32(0xFFFFFFF8));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.shl32(lane, b.constU32(3)));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp, b.uLt(k, k_vec8_elems));
    const w_v4 = b.loadV4U32A(b.addrF16(w_row, k), 2);
    const x0 = b.loadV4F32A(b.addrF32(x_row, k), 4);
    const x1 = b.loadV4F32A(b.addrF32(x_row, b.uadd(k, b.constU32(4))), 4);
    var acc = b.loadVar(acc_v, tf32);
    const p0 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 0));
    acc = b.fma(b.compositeExtract(tf32, x0, 0), b.compositeExtract(tf32, p0, 0), acc);
    acc = b.fma(b.compositeExtract(tf32, x0, 1), b.compositeExtract(tf32, p0, 1), acc);
    const p1 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 1));
    acc = b.fma(b.compositeExtract(tf32, x0, 2), b.compositeExtract(tf32, p1, 0), acc);
    acc = b.fma(b.compositeExtract(tf32, x0, 3), b.compositeExtract(tf32, p1, 1), acc);
    const p2 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 2));
    acc = b.fma(b.compositeExtract(tf32, x1, 0), b.compositeExtract(tf32, p2, 0), acc);
    acc = b.fma(b.compositeExtract(tf32, x1, 1), b.compositeExtract(tf32, p2, 1), acc);
    const p3 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 3));
    acc = b.fma(b.compositeExtract(tf32, x1, 2), b.compositeExtract(tf32, p3, 0), acc);
    acc = b.fma(b.compositeExtract(tf32, x1, 3), b.compositeExtract(tf32, p3, 1), acc);
    b.storeVar(acc_v, acc);
    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(256)));
    b.loopEnd(lp);
    const k_tail = b.uadd(k_vec8_elems, lane);
    const if_tail = b.ifBegin(b.uLt(k_tail, k_dim));
    const xt = b.loadF32(b.addrF32(x_row, k_tail));
    const wt = b.loadF16AsF32(b.addrF16(w_row, k_tail));
    b.storeVar(acc_v, b.fma(xt, wt, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_tail);
    const sum = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, row, b.constU32(out_dim), out_idx, 2), sum);
    b.ifEnd(is_l0);
    return try b.finish();
}

pub fn buildInk2RouterLogits(a: std.mem.Allocator) ![]u32 {
    return emitWave32F16Gemv(a, NUM_EXPERTS);
}

pub fn buildInk2RouterTopK(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_key = b.declareWorkgroupArray(tf32, NUM_EXPERTS);
    const shared_sel = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_chosen_sig = b.declareWorkgroupArray(tf32, TOP_K);
    const logits_base = b.loadSlot(0);
    const bias_base = b.loadSlot(1);
    const out_ids_base = b.loadSlot(2);
    const out_w_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const row = b.workgroupIdX();
    const e = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);
    const if_z = b.ifBegin(b.uLt(e, b.constU32(TOP_K)));
    b.storeWorkgroup(shared_chosen_sig, e, b.constF32(0.0));
    b.ifEnd(if_z);
    const logit = b.loadF32(b.addr2D(logits_base, row, b.constU32(NUM_EXPERTS), e, 2));
    const sig = emitSigmoid(&b, logit);
    const bias_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_b = b.ifBegin(b.iNotEqual(bias_base, b.constU64(0)));
    b.storeVar(bias_v, b.loadF32(b.addrF32(bias_base, e)));
    b.ifEnd(if_b);
    const my_key = emitRouterScore(&b, b.fadd(sig, b.loadVar(bias_v, tf32)));
    b.storeWorkgroup(shared_key, e, my_key);
    b.workgroupBarrier();
    // All 128 threads compute exact rank in parallel with deterministic lower-ID tie breaking.
    const rank_v = b.declVarInit(tu32, b.constU32(0));
    const f_v = b.declVarInit(tu32, b.constU32(0));
    const lp_rk = b.loopBegin();
    const f = b.loadVar(f_v, tu32);
    b.loopCond(lp_rk, b.uLt(f, b.constU32(NUM_EXPERTS)));
    const fk = b.loadWorkgroup(shared_key, f);
    const better = b.logicalOr(b.fGt(fk, my_key), b.logicalAnd(b.fEq(fk, my_key), b.uLt(f, e)));
    b.storeVar(rank_v, b.uadd(b.loadVar(rank_v, tu32), b.select(tu32, better, b.constU32(1), b.constU32(0))));
    b.loopContinue(lp_rk);
    b.storeVar(f_v, b.uadd(b.loadVar(f_v, tu32), b.constU32(1)));
    b.loopEnd(lp_rk);
    const is_chosen = b.uLt(b.loadVar(rank_v, tu32), b.constU32(TOP_K));
    b.storeWorkgroup(shared_sel, e, b.select(tu32, is_chosen, b.constU32(1), b.constU32(0)));
    b.workgroupBarrier();
    // Prefix count over shared_sel[0..e-1] places chosen experts directly in ascending ID order.
    const out_row_base = b.umul(row, b.constU32(TOP_K));
    const if_ch = b.ifBegin(is_chosen);
    const slot_v = b.declVarInit(tu32, b.constU32(0));
    b.storeVar(f_v, b.constU32(0));
    const lp_pf = b.loopBegin();
    const fp = b.loadVar(f_v, tu32);
    b.loopCond(lp_pf, b.uLt(fp, e));
    b.storeVar(slot_v, b.uadd(b.loadVar(slot_v, tu32), b.loadWorkgroup(shared_sel, fp)));
    b.loopContinue(lp_pf);
    b.storeVar(f_v, b.uadd(b.loadVar(f_v, tu32), b.constU32(1)));
    b.loopEnd(lp_pf);
    const slot = b.loadVar(slot_v, tu32);
    const if_ok = b.ifBegin(b.uLt(slot, b.constU32(TOP_K)));
    b.storeU32(b.addrU32(out_ids_base, b.uadd(out_row_base, slot)), e);
    b.storeWorkgroup(shared_chosen_sig, slot, sig);
    b.ifEnd(if_ok);
    b.ifEnd(if_ch);
    b.workgroupBarrier();
    const if_wr = b.ifBegin(b.uLt(e, b.constU32(TOP_K)));
    var sum_s = b.loadWorkgroup(shared_chosen_sig, b.constU32(0));
    inline for (1..TOP_K) |si| {
        sum_s = b.fadd(sum_s, b.loadWorkgroup(shared_chosen_sig, b.constU32(@intCast(si))));
    }
    const scale = b.fdiv(b.constF32(ROUTE_SCALE_F32), b.fadd(sum_s, b.constF32(1e-20)));
    const w_val = b.fmul(b.loadWorkgroup(shared_chosen_sig, e), scale);
    b.storeF32(b.addrF32(out_w_base, b.uadd(out_row_base, e)), w_val);
    b.ifEnd(if_wr);
    return try b.finish();
}

pub fn storeV4OutAll3(b: *Builder, comptime out_f16: bool, rows3: [3]u32, col: u32, val_v4: u32) void {
    if (out_f16) {
        const packed_v2 = packV4F32ToV2U32(b, val_v4);
        inline for (0..3) |ri| {
            b.storeV2U32(b.addrF16(rows3[ri], col), packed_v2);
        }
    } else {
        inline for (0..3) |ri| {
            b.storeV4F32(b.addrF32(rows3[ri], col), val_v4);
        }
    }
}

pub fn emitLoopNormPair(a: std.mem.Allocator, comptime out_f16: bool) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const zero_v4 = b.constNull(tv4f32);
    const shared_sq = b.declareWorkgroupArray(tf32, 64);
    const h_base = b.loadSlot(0);
    const bank0_base = b.loadSlot(1);
    const bank1_base = b.loadSlot(2);
    const msg_w_base = b.loadSlot(3);
    const hm_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);
    const which = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(which, b.constU32(2)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);
    const is_h = b.iEqual(which, b.constU32(0));
    const h_f32 = b.uToF(tf32, h_dim);
    const dst_col0 = b.select(tu32, is_h, b.constU32(0), h_dim);
    const dst_row = b.addr2D(hm_base, row, b.shl32(h_dim, b.constU32(1)), dst_col0, if (out_f16) 1 else 2);
    const vec4_ok = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const d0 = b.shl32(lid, b.constU32(2));
    const d_k = [3]u32{
        d0,
        b.uadd(d0, b.constU32(4 * VEC_WG_SIZE)),
        b.uadd(d0, b.constU32(8 * VEC_WG_SIZE)),
    };
    const in_k = [3]u32{
        b.uLt(d_k[0], h_dim),
        b.uLt(d_k[1], h_dim),
        b.uLt(d_k[2], h_dim),
    };
    // Cache up to 3 v4f32 quads per thread (12*256 = 3072 >= HIDDEN_SIZE) in VGPRs so DRAM is read once.
    var vals_v4: [3]u32 = undefined;
    inline for (0..3) |ki| {
        vals_v4[ki] = b.declVarInit(tv4f32, zero_v4);
    }
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVar(tu32);
    var if_vec4 = b.ifBegin(vec4_ok);
    {
        var if_h = b.ifBegin(is_h);
        {
            const h_row = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                const xv = b.loadV4F32(b.addrF32(h_row, d_k[ki]));
                b.storeVar(vals_v4[ki], xv);
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
                b.ifEnd(if_in);
            }
            const if_ex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_ex = b.loopBegin();
            const de = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ex, b.uLt(de, h_dim));
            const xv = b.loadV4F32(b.addrF32(h_row, de));
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
            b.loopContinue(lp_ex);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_ex);
            b.ifEnd(if_ex);
        }
        b.elseBegin(&if_h);
        {
            const b0_row = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
            const b1_row = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
            const mw_row = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
            const c0 = b.loadF32(mw_row);
            const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
            const c0_v4 = b.compositeConstruct(tv4f32, &.{ c0, c0, c0, c0 });
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                const b0v = b.loadV4F32(b.addrF32(b0_row, d_k[ki]));
                const b1v = b.loadV4F32(b.addrF32(b1_row, d_k[ki]));
                const mv = b.fmaT(tv4f32, c0_v4, b0v, b.vecTimesScalar(tv4f32, b1v, c1));
                b.storeVar(vals_v4[ki], mv);
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(mv, mv)));
                b.ifEnd(if_in);
            }
            const if_ex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_ex = b.loopBegin();
            const de = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ex, b.uLt(de, h_dim));
            const b0v = b.loadV4F32(b.addrF32(b0_row, de));
            const b1v = b.loadV4F32(b.addrF32(b1_row, de));
            const mv = b.fmaT(tv4f32, c0_v4, b0v, b.vecTimesScalar(tv4f32, b1v, c1));
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(mv, mv)));
            b.loopContinue(lp_ex);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_ex);
            b.ifEnd(if_ex);
        }
        b.ifEnd(if_h);
        const total_sq = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
        const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, h_f32), b.constF32(EPS_F32)));
        inline for (0..3) |ki| {
            const if_out = b.ifBegin(in_k[ki]);
            const scaled = b.vecTimesScalar(tv4f32, b.loadVar(vals_v4[ki], tv4f32), inv);
            storeV4Out(&b, out_f16, dst_row, d_k[ki], scaled);
            b.ifEnd(if_out);
        }
        const if_ex2 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
        var if_h2 = b.ifBegin(is_h);
        {
            const h_row2 = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_ex2 = b.loopBegin();
            const d2 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ex2, b.uLt(d2, h_dim));
            const scaled = b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(h_row2, d2)), inv);
            storeV4Out(&b, out_f16, dst_row, d2, scaled);
            b.loopContinue(lp_ex2);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_ex2);
        }
        b.elseBegin(&if_h2);
        {
            const b0_row2 = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
            const b1_row2 = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
            const mw_row2 = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
            const c0_2 = b.loadF32(mw_row2);
            const c1_2 = b.loadF32(b.addrOff(mw_row2, b.constU64(4)));
            const c0_2_v4 = b.compositeConstruct(tv4f32, &.{ c0_2, c0_2, c0_2, c0_2 });
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_ex3 = b.loopBegin();
            const d3 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ex3, b.uLt(d3, h_dim));
            const b0v3 = b.loadV4F32(b.addrF32(b0_row2, d3));
            const b1v3 = b.loadV4F32(b.addrF32(b1_row2, d3));
            const mv3 = b.fmaT(tv4f32, c0_2_v4, b0v3, b.vecTimesScalar(tv4f32, b1v3, c1_2));
            const scaled = b.vecTimesScalar(tv4f32, mv3, inv);
            storeV4Out(&b, out_f16, dst_row, d3, scaled);
            b.loopContinue(lp_ex3);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_ex3);
        }
        b.ifEnd(if_h2);
        b.ifEnd(if_ex2);
    }
    b.elseBegin(&if_vec4);
    {
        var if_hs = b.ifBegin(is_h);
        {
            const h_row_s = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
            b.storeVar(d_v, lid);
            const lp_s1 = b.loopBegin();
            const ds1 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_s1, b.uLt(ds1, h_dim));
            const xv = b.loadF32(b.addrF32(h_row_s, ds1));
            b.storeVar(sq_v, b.fma(xv, xv, b.loadVar(sq_v, tf32)));
            b.loopContinue(lp_s1);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_s1);
        }
        b.elseBegin(&if_hs);
        {
            const b0_row_s = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
            const b1_row_s = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
            const mw_row_s = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
            const c0_s = b.loadF32(mw_row_s);
            const c1_s = b.loadF32(b.addrOff(mw_row_s, b.constU64(4)));
            b.storeVar(d_v, lid);
            const lp_s2 = b.loopBegin();
            const ds2 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_s2, b.uLt(ds2, h_dim));
            const mv = b.fma(c0_s, b.loadF32(b.addrF32(b0_row_s, ds2)), b.fmul(c1_s, b.loadF32(b.addrF32(b1_row_s, ds2))));
            b.storeVar(sq_v, b.fma(mv, mv, b.loadVar(sq_v, tf32)));
            b.loopContinue(lp_s2);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_s2);
        }
        b.ifEnd(if_hs);
        const total_sq_s = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
        const inv_s = b.inverseSqrt(b.fadd(b.fdiv(total_sq_s, h_f32), b.constF32(EPS_F32)));
        var if_hs2 = b.ifBegin(is_h);
        {
            const h_row_s2 = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
            b.storeVar(d_v, lid);
            const lp_s3 = b.loopBegin();
            const ds3 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_s3, b.uLt(ds3, h_dim));
            const scaled = b.fmul(b.loadF32(b.addrF32(h_row_s2, ds3)), inv_s);
            if (out_f16) {
                b.storeF32AsF16(b.addrF16(dst_row, ds3), scaled);
            } else {
                b.storeF32(b.addrF32(dst_row, ds3), scaled);
            }
            b.loopContinue(lp_s3);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_s3);
        }
        b.elseBegin(&if_hs2);
        {
            const b0_row_s2 = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
            const b1_row_s2 = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
            const mw_row_s2 = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
            const c0_s2 = b.loadF32(mw_row_s2);
            const c1_s2 = b.loadF32(b.addrOff(mw_row_s2, b.constU64(4)));
            b.storeVar(d_v, lid);
            const lp_s4 = b.loopBegin();
            const ds4 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_s4, b.uLt(ds4, h_dim));
            const mv4 = b.fma(c0_s2, b.loadF32(b.addrF32(b0_row_s2, ds4)), b.fmul(c1_s2, b.loadF32(b.addrF32(b1_row_s2, ds4))));
            const scaled = b.fmul(mv4, inv_s);
            if (out_f16) {
                b.storeF32AsF16(b.addrF16(dst_row, ds4), scaled);
            } else {
                b.storeF32(b.addrF32(dst_row, ds4), scaled);
            }
            b.loopContinue(lp_s4);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_s4);
        }
        b.ifEnd(if_hs2);
    }
    b.ifEnd(if_vec4);
    return try b.finish();
}

pub fn buildInk2LoopNormPair(a: std.mem.Allocator) ![]u32 {
    return emitLoopNormPair(a, false);
}

pub fn buildInk2LoopNormPairF16(a: std.mem.Allocator) ![]u32 {
    return emitLoopNormPair(a, true);
}
