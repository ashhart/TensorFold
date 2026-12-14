//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const Builder = module_owner.Builder;
const CONV_DYN_DIV_F32 = module_owner.CONV_DYN_DIV_F32;
const CONV_STATIC_DIV_F32 = module_owner.CONV_STATIC_DIV_F32;
const SHORT_CONV_PREFILL_TILE_C = module_owner.SHORT_CONV_PREFILL_TILE_C;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const emitSafeTanh = module_owner.emitSafeTanh;
pub fn buildInk2ShortConvMlpPartial(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const hist_base = b.loadSlot(2);
    const partial_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);
    const c = b.globalIdX();
    const oob = b.ifBegin(b.uGe(c, h_dim));
    b.ret();
    b.ifEnd(oob);
    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);
    const div_c = b.constF32(CONV_STATIC_DIV_F32);
    const h0_addr = b.addrF32(hist_base, c);
    const h1_addr = b.addrF32(hist_base, b.uadd(h_dim, c));
    const h2_addr = b.addrF32(hist_base, b.uadd(b.shl32(h_dim, b.constU32(1)), c));
    const h0_v = b.declVarInit(tf32, b.loadF32(h0_addr));
    const h1_v = b.declVarInit(tf32, b.loadF32(h1_addr));
    const h2_v = b.declVarInit(tf32, b.loadF32(h2_addr));
    const r_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, rows));
    const cur = b.loadF32(b.addr2D(x_base, r, h_dim, c, 2));
    const h0 = b.loadVar(h0_v, tf32);
    const h1 = b.loadVar(h1_v, tf32);
    const h2 = b.loadVar(h2_v, tf32);
    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    const conv_out = b.fmul(acc, div_c);
    const pv = b.loadF32(b.addr2D(partial_base, r, h_dim, c, 2));
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), b.fadd(pv, conv_out));
    b.storeVar(h0_v, h1);
    b.storeVar(h1_v, h2);
    b.storeVar(h2_v, cur);
    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeF32(h0_addr, b.loadVar(h0_v, tf32));
    b.storeF32(h1_addr, b.loadVar(h1_v, tf32));
    b.storeF32(h2_addr, b.loadVar(h2_v, tf32));
    return try b.finish();
}

pub fn emitShortConvPrefillInitTaps(
    b: *Builder,
    x_base: u32,
    hist_base: u32,
    c_dim: u32,
    c: u32,
    r_base: u32,
) struct { h0_v: u32, h1_v: u32, h2_v: u32 } {
    const tf32 = b.typeF32();
    const h0_v = b.declVar(tf32);
    const h1_v = b.declVar(tf32);
    const h2_v = b.declVar(tf32);
    var if_r0 = b.ifBegin(b.iEqual(r_base, b.constU32(0)));
    b.storeVar(h0_v, b.loadF32(b.addrF32(hist_base, c)));
    b.storeVar(h1_v, b.loadF32(b.addrF32(hist_base, b.uadd(c_dim, c))));
    b.storeVar(h2_v, b.loadF32(b.addrF32(hist_base, b.uadd(b.shl32(c_dim, b.constU32(1)), c))));
    b.elseBegin(&if_r0);
    b.storeVar(h0_v, b.loadF32(b.addr2D(x_base, b.usub(r_base, b.constU32(3)), c_dim, c, 2)));
    b.storeVar(h1_v, b.loadF32(b.addr2D(x_base, b.usub(r_base, b.constU32(2)), c_dim, c, 2)));
    b.storeVar(h2_v, b.loadF32(b.addr2D(x_base, b.usub(r_base, b.constU32(1)), c_dim, c, 2)));
    b.ifEnd(if_r0);
    return .{ .h0_v = h0_v, .h1_v = h1_v, .h2_v = h2_v };
}

pub fn emitShortConvPrefillInitTapsV4(
    b: *Builder,
    x_base: u32,
    hist_base: u32,
    c_dim: u32,
    c0: u32,
    r_base: u32,
) struct { h0_v: u32, h1_v: u32, h2_v: u32 } {
    const tv4f32 = b.typeV4F32();
    const h0_v = b.declVar(tv4f32);
    const h1_v = b.declVar(tv4f32);
    const h2_v = b.declVar(tv4f32);
    var if_r0 = b.ifBegin(b.iEqual(r_base, b.constU32(0)));
    b.storeVar(h0_v, b.loadV4F32(b.addrF32(hist_base, c0)));
    b.storeVar(h1_v, b.loadV4F32(b.addrF32(hist_base, b.uadd(c_dim, c0))));
    b.storeVar(h2_v, b.loadV4F32(b.addrF32(hist_base, b.uadd(b.shl32(c_dim, b.constU32(1)), c0))));
    b.elseBegin(&if_r0);
    b.storeVar(h0_v, b.loadV4F32(b.addr2D(x_base, b.usub(r_base, b.constU32(3)), c_dim, c0, 2)));
    b.storeVar(h1_v, b.loadV4F32(b.addr2D(x_base, b.usub(r_base, b.constU32(2)), c_dim, c0, 2)));
    b.storeVar(h2_v, b.loadV4F32(b.addr2D(x_base, b.usub(r_base, b.constU32(1)), c_dim, c0, 2)));
    b.ifEnd(if_r0);
    return .{ .h0_v = h0_v, .h1_v = h1_v, .h2_v = h2_v };
}

pub fn emitLoadShortConvWeightsV4(b: *Builder, w_base: u32, c0: u32) struct { wt0: u32, wt1: u32, wt2: u32, wt3: u32 } {
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const w_addr0 = b.addrV4(w_base, c0);
    const wc0 = b.loadV4F32(w_addr0);
    const wc1 = b.loadV4F32(b.addrOff(w_addr0, b.constU64(16)));
    const wc2 = b.loadV4F32(b.addrOff(w_addr0, b.constU64(32)));
    const wc3 = b.loadV4F32(b.addrOff(w_addr0, b.constU64(48)));
    const wt0 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, wc0, 0),
        b.compositeExtract(tf32, wc1, 0),
        b.compositeExtract(tf32, wc2, 0),
        b.compositeExtract(tf32, wc3, 0),
    });
    const wt1 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, wc0, 1),
        b.compositeExtract(tf32, wc1, 1),
        b.compositeExtract(tf32, wc2, 1),
        b.compositeExtract(tf32, wc3, 1),
    });
    const wt2 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, wc0, 2),
        b.compositeExtract(tf32, wc1, 2),
        b.compositeExtract(tf32, wc2, 2),
        b.compositeExtract(tf32, wc3, 2),
    });
    const wt3 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, wc0, 3),
        b.compositeExtract(tf32, wc1, 3),
        b.compositeExtract(tf32, wc2, 3),
        b.compositeExtract(tf32, wc3, 3),
    });
    return .{ .wt0 = wt0, .wt1 = wt1, .wt2 = wt2, .wt3 = wt3 };
}

pub fn buildInk2ShortConvPrefill(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, SHORT_CONV_PREFILL_TILE_C / 4, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const dyn_base = b.loadSlot(2);
    const hist_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const c_dim = b.loadSlotU32Hi(5);
    const is_dyn = b.loadSlotU32Lo(6);
    const c0 = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(7)), b.shl32(b.localIdX(), b.constU32(2)));
    const r_base = b.uadd(b.shl32(b.workgroupIdY(), b.constU32(5)), b.shl32(b.localIdY(), b.constU32(3)));
    const oob = b.ifBegin(b.logicalOr(b.uGe(c0, c_dim), b.uGe(r_base, rows)));
    b.ret();
    b.ifEnd(oob);
    const dyn_flag = b.iNotEqual(is_dyn, b.constU32(0));
    const div_c = b.select(tf32, dyn_flag, b.constF32(CONV_DYN_DIV_F32), b.constF32(CONV_STATIC_DIV_F32));
    const r_end = b.uMin(tu32, b.uadd(r_base, b.constU32(8)), rows);
    const head = b.shr32(c0, b.constU32(7));
    const head_off = b.shl32(head, b.constU32(2));
    const vec4_ok = b.logicalAnd(
        b.iEqual(b.and32(c_dim, b.constU32(3)), b.constU32(0)),
        b.uLe(b.uadd(c0, b.constU32(4)), c_dim),
    );
    var if_v4 = b.ifBegin(vec4_ok);
    const wt = emitLoadShortConvWeightsV4(&b, w_base, c0);
    const taps_v4 = emitShortConvPrefillInitTapsV4(&b, x_base, hist_base, c_dim, c0, r_base);
    const acc_v4 = b.declVar(tv4f32);
    const rv4 = b.declVarInit(tu32, r_base);
    const lp_v4 = b.loopBegin();
    const r4 = b.loadVar(rv4, tu32);
    b.loopCond(lp_v4, b.uLt(r4, r_end));
    const cur4 = b.loadV4F32(b.addr2D(x_base, r4, c_dim, c0, 2));
    const h0_4 = b.loadVar(taps_v4.h0_v, tv4f32);
    const h1_4 = b.loadVar(taps_v4.h1_v, tv4f32);
    const h2_4 = b.loadVar(taps_v4.h2_v, tv4f32);
    var acc4 = b.fmaT(tv4f32, wt.wt3, cur4, cur4);
    acc4 = b.fmaT(tv4f32, wt.wt2, h2_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt1, h1_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt0, h0_4, acc4);
    b.storeVar(acc_v4, acc4);
    const if_dyn4 = b.ifBegin(dyn_flag);
    const dyn_v4 = b.loadV4F32(b.addr2D(dyn_base, r4, b.constU32(32), head_off, 2));
    const dw0 = b.compositeExtract(tf32, dyn_v4, 0);
    const dw1 = b.compositeExtract(tf32, dyn_v4, 1);
    const dw2 = b.compositeExtract(tf32, dyn_v4, 2);
    const dw3 = b.compositeExtract(tf32, dyn_v4, 3);
    var dacc4 = b.loadVar(acc_v4, tv4f32);
    dacc4 = b.fmaT(tv4f32, b.compositeConstruct(tv4f32, &.{ dw0, dw0, dw0, dw0 }), cur4, dacc4);
    dacc4 = b.fmaT(tv4f32, b.compositeConstruct(tv4f32, &.{ dw1, dw1, dw1, dw1 }), h2_4, dacc4);
    dacc4 = b.fmaT(tv4f32, b.compositeConstruct(tv4f32, &.{ dw2, dw2, dw2, dw2 }), h1_4, dacc4);
    dacc4 = b.fmaT(tv4f32, b.compositeConstruct(tv4f32, &.{ dw3, dw3, dw3, dw3 }), h0_4, dacc4);
    b.storeVar(acc_v4, dacc4);
    b.ifEnd(if_dyn4);
    b.storeV4F32(b.addr2D(out_base, r4, c_dim, c0, 2), b.vecTimesScalar(tv4f32, b.loadVar(acc_v4, tv4f32), div_c));
    b.storeVar(taps_v4.h0_v, h1_4);
    b.storeVar(taps_v4.h1_v, h2_4);
    b.storeVar(taps_v4.h2_v, cur4);
    b.loopContinue(lp_v4);
    b.storeVar(rv4, b.uadd(b.loadVar(rv4, tu32), b.constU32(1)));
    b.loopEnd(lp_v4);
    b.elseBegin(&if_v4);
    const rem = b.uMin(tu32, b.constU32(4), b.usub(c_dim, c0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const acc_v = b.declVar(tf32);
    const r_v = b.declVar(tu32);
    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, rem));
    const c = b.uadd(c0, j);
    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);
    const taps = emitShortConvPrefillInitTaps(&b, x_base, hist_base, c_dim, c, r_base);
    b.storeVar(r_v, r_base);
    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, r_end));
    const cur = b.loadF32(b.addr2D(x_base, r, c_dim, c, 2));
    const h0 = b.loadVar(taps.h0_v, tf32);
    const h1 = b.loadVar(taps.h1_v, tf32);
    const h2 = b.loadVar(taps.h2_v, tf32);
    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    b.storeVar(acc_v, acc);
    const if_dyn = b.ifBegin(dyn_flag);
    const dyn_s_v4 = b.loadV4F32(b.addr2D(dyn_base, r, b.constU32(32), head_off, 2));
    var dacc = b.loadVar(acc_v, tf32);
    dacc = b.fma(b.compositeExtract(tf32, dyn_s_v4, 0), cur, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_s_v4, 1), h2, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_s_v4, 2), h1, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_s_v4, 3), h0, dacc);
    b.storeVar(acc_v, dacc);
    b.ifEnd(if_dyn);
    b.storeF32(b.addr2D(out_base, r, c_dim, c, 2), b.fmul(b.loadVar(acc_v, tf32), div_c));
    b.storeVar(taps.h0_v, h1);
    b.storeVar(taps.h1_v, h2);
    b.storeVar(taps.h2_v, cur);
    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);
    b.ifEnd(if_v4);
    return try b.finish();
}

pub fn buildInk2ShortConvAttnPartialPrefill(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, SHORT_CONV_PREFILL_TILE_C / 4, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const hist_base = b.loadSlot(2);
    const p_base = b.loadSlot(3);
    const blocks_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const h_dim = b.loadSlotU32Hi(6);
    const boundary = b.loadSlotU32Lo(7);
    const c0 = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(7)), b.shl32(b.localIdX(), b.constU32(2)));
    const r_base = b.uadd(b.shl32(b.workgroupIdY(), b.constU32(5)), b.shl32(b.localIdY(), b.constU32(3)));
    const oob = b.ifBegin(b.logicalOr(b.uGe(c0, h_dim), b.uGe(r_base, rows)));
    b.ret();
    b.ifEnd(oob);
    const div_c = b.constF32(CONV_STATIC_DIV_F32);
    const is_bnd = b.iNotEqual(boundary, b.constU32(0));
    const b_slot = b.usub(boundary, b.constU32(1));
    const r_end = b.uMin(tu32, b.uadd(r_base, b.constU32(8)), rows);
    const vec4_ok = b.logicalAnd(
        b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0)),
        b.uLe(b.uadd(c0, b.constU32(4)), h_dim),
    );
    var if_v4 = b.ifBegin(vec4_ok);
    const wt = emitLoadShortConvWeightsV4(&b, w_base, c0);
    const taps_v4 = emitShortConvPrefillInitTapsV4(&b, x_base, hist_base, h_dim, c0, r_base);
    const rv4 = b.declVarInit(tu32, r_base);
    const lp_v4 = b.loopBegin();
    const r4 = b.loadVar(rv4, tu32);
    b.loopCond(lp_v4, b.uLt(r4, r_end));
    const cur4 = b.loadV4F32(b.addr2D(x_base, r4, h_dim, c0, 2));
    const h0_4 = b.loadVar(taps_v4.h0_v, tv4f32);
    const h1_4 = b.loadVar(taps_v4.h1_v, tv4f32);
    const h2_4 = b.loadVar(taps_v4.h2_v, tv4f32);
    var acc4 = b.fmaT(tv4f32, wt.wt3, cur4, cur4);
    acc4 = b.fmaT(tv4f32, wt.wt2, h2_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt1, h1_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt0, h0_4, acc4);
    const conv_out4 = b.vecTimesScalar(tv4f32, acc4, div_c);
    const pv4 = b.loadV4F32(b.addr2D(p_base, r4, h_dim, c0, 2));
    var if_bnd4 = b.ifBegin(is_bnd);
    b.storeV4F32(b.addr2D(out_base, r4, h_dim, c0, 2), conv_out4);
    const blk_row4 = b.uadd(b.shl32(r4, b.constU32(2)), b_slot);
    b.storeV4F32(b.addr2D(blocks_base, blk_row4, h_dim, c0, 2), pv4);
    b.elseBegin(&if_bnd4);
    b.storeV4F32(b.addr2D(out_base, r4, h_dim, c0, 2), b.faddT(tv4f32, pv4, conv_out4));
    b.ifEnd(if_bnd4);
    b.storeVar(taps_v4.h0_v, h1_4);
    b.storeVar(taps_v4.h1_v, h2_4);
    b.storeVar(taps_v4.h2_v, cur4);
    b.loopContinue(lp_v4);
    b.storeVar(rv4, b.uadd(b.loadVar(rv4, tu32), b.constU32(1)));
    b.loopEnd(lp_v4);
    b.elseBegin(&if_v4);
    const rem = b.uMin(tu32, b.constU32(4), b.usub(h_dim, c0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const r_v = b.declVar(tu32);
    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, rem));
    const c = b.uadd(c0, j);
    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);
    const taps = emitShortConvPrefillInitTaps(&b, x_base, hist_base, h_dim, c, r_base);
    b.storeVar(r_v, r_base);
    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, r_end));
    const cur = b.loadF32(b.addr2D(x_base, r, h_dim, c, 2));
    const h0 = b.loadVar(taps.h0_v, tf32);
    const h1 = b.loadVar(taps.h1_v, tf32);
    const h2 = b.loadVar(taps.h2_v, tf32);
    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    const conv_out = b.fmul(acc, div_c);
    const pv = b.loadF32(b.addr2D(p_base, r, h_dim, c, 2));
    var if_bnd = b.ifBegin(is_bnd);
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), conv_out);
    const blk_row = b.uadd(b.shl32(r, b.constU32(2)), b_slot);
    b.storeF32(b.addr2D(blocks_base, blk_row, h_dim, c, 2), pv);
    b.elseBegin(&if_bnd);
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), b.fadd(pv, conv_out));
    b.ifEnd(if_bnd);
    b.storeVar(taps.h0_v, h1);
    b.storeVar(taps.h1_v, h2);
    b.storeVar(taps.h2_v, cur);
    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);
    b.ifEnd(if_v4);
    return try b.finish();
}

pub fn buildInk2ShortConvMlpPartialPrefill(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, SHORT_CONV_PREFILL_TILE_C / 4, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const hist_base = b.loadSlot(2);
    const partial_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);
    const c0 = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(7)), b.shl32(b.localIdX(), b.constU32(2)));
    const r_base = b.uadd(b.shl32(b.workgroupIdY(), b.constU32(5)), b.shl32(b.localIdY(), b.constU32(3)));
    const oob = b.ifBegin(b.logicalOr(b.uGe(c0, h_dim), b.uGe(r_base, rows)));
    b.ret();
    b.ifEnd(oob);
    const div_c = b.constF32(CONV_STATIC_DIV_F32);
    const r_end = b.uMin(tu32, b.uadd(r_base, b.constU32(8)), rows);
    const vec4_ok = b.logicalAnd(
        b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0)),
        b.uLe(b.uadd(c0, b.constU32(4)), h_dim),
    );
    var if_v4 = b.ifBegin(vec4_ok);
    const wt = emitLoadShortConvWeightsV4(&b, w_base, c0);
    const taps_v4 = emitShortConvPrefillInitTapsV4(&b, x_base, hist_base, h_dim, c0, r_base);
    const rv4 = b.declVarInit(tu32, r_base);
    const lp_v4 = b.loopBegin();
    const r4 = b.loadVar(rv4, tu32);
    b.loopCond(lp_v4, b.uLt(r4, r_end));
    const cur4 = b.loadV4F32(b.addr2D(x_base, r4, h_dim, c0, 2));
    const h0_4 = b.loadVar(taps_v4.h0_v, tv4f32);
    const h1_4 = b.loadVar(taps_v4.h1_v, tv4f32);
    const h2_4 = b.loadVar(taps_v4.h2_v, tv4f32);
    var acc4 = b.fmaT(tv4f32, wt.wt3, cur4, cur4);
    acc4 = b.fmaT(tv4f32, wt.wt2, h2_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt1, h1_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt0, h0_4, acc4);
    const conv_out4 = b.vecTimesScalar(tv4f32, acc4, div_c);
    const pv4 = b.loadV4F32(b.addr2D(partial_base, r4, h_dim, c0, 2));
    b.storeV4F32(b.addr2D(out_base, r4, h_dim, c0, 2), b.faddT(tv4f32, pv4, conv_out4));
    b.storeVar(taps_v4.h0_v, h1_4);
    b.storeVar(taps_v4.h1_v, h2_4);
    b.storeVar(taps_v4.h2_v, cur4);
    b.loopContinue(lp_v4);
    b.storeVar(rv4, b.uadd(b.loadVar(rv4, tu32), b.constU32(1)));
    b.loopEnd(lp_v4);
    b.elseBegin(&if_v4);
    const rem = b.uMin(tu32, b.constU32(4), b.usub(h_dim, c0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const r_v = b.declVar(tu32);
    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, rem));
    const c = b.uadd(c0, j);
    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);
    const taps = emitShortConvPrefillInitTaps(&b, x_base, hist_base, h_dim, c, r_base);
    b.storeVar(r_v, r_base);
    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, r_end));
    const cur = b.loadF32(b.addr2D(x_base, r, h_dim, c, 2));
    const h0 = b.loadVar(taps.h0_v, tf32);
    const h1 = b.loadVar(taps.h1_v, tf32);
    const h2 = b.loadVar(taps.h2_v, tf32);
    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    const conv_out = b.fmul(acc, div_c);
    const pv = b.loadF32(b.addr2D(partial_base, r, h_dim, c, 2));
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), b.fadd(pv, conv_out));
    b.storeVar(taps.h0_v, h1);
    b.storeVar(taps.h1_v, h2);
    b.storeVar(taps.h2_v, cur);
    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);
    b.ifEnd(if_v4);
    return try b.finish();
}

pub fn buildInk2ShortConvHistUpdate(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const hist_base = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const c_dim = b.loadSlotU32Hi(2);
    const c = b.globalIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(c, c_dim), b.iEqual(rows, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);
    const h0_addr = b.addrF32(hist_base, c);
    const h1_addr = b.addrF32(hist_base, b.uadd(c_dim, c));
    const h2_addr = b.addrF32(hist_base, b.uadd(b.shl32(c_dim, b.constU32(1)), c));
    const nh0_v = b.declVar(tf32);
    const nh1_v = b.declVar(tf32);
    const nh2_v = b.declVar(tf32);
    var if_ge3 = b.ifBegin(b.uGe(rows, b.constU32(3)));
    b.storeVar(nh0_v, b.loadF32(b.addr2D(x_base, b.usub(rows, b.constU32(3)), c_dim, c, 2)));
    b.storeVar(nh1_v, b.loadF32(b.addr2D(x_base, b.usub(rows, b.constU32(2)), c_dim, c, 2)));
    b.storeVar(nh2_v, b.loadF32(b.addr2D(x_base, b.usub(rows, b.constU32(1)), c_dim, c, 2)));
    b.elseBegin(&if_ge3);
    var if_eq2 = b.ifBegin(b.iEqual(rows, b.constU32(2)));
    b.storeVar(nh0_v, b.loadF32(h2_addr));
    b.storeVar(nh1_v, b.loadF32(b.addr2D(x_base, b.constU32(0), c_dim, c, 2)));
    b.storeVar(nh2_v, b.loadF32(b.addr2D(x_base, b.constU32(1), c_dim, c, 2)));
    b.elseBegin(&if_eq2);
    b.storeVar(nh0_v, b.loadF32(h1_addr));
    b.storeVar(nh1_v, b.loadF32(h2_addr));
    b.storeVar(nh2_v, b.loadF32(b.addr2D(x_base, b.constU32(0), c_dim, c, 2)));
    b.ifEnd(if_eq2);
    b.ifEnd(if_ge3);
    b.storeF32(h0_addr, b.loadVar(nh0_v, tf32));
    b.storeF32(h1_addr, b.loadVar(nh1_v, tf32));
    b.storeF32(h2_addr, b.loadVar(nh2_v, tf32));
    return try b.finish();
}

pub fn buildInk2LoopBlend(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();
    const h_base = b.loadSlot(0);
    const m_base = b.loadSlot(1);
    const f_base = b.loadSlot(2);
    const g_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const total_elems = b.loadSlotU32Lo(5);
    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, total_elems));
    b.ret();
    b.ifEnd(oob);
    const hv = b.loadF32(b.addrF32(h_base, gid));
    const mv = b.loadF32(b.addrF32(m_base, gid));
    const fv = emitSafeTanh(&b, b.loadF32(b.addrF32(f_base, gid)));
    const gv = emitSafeTanh(&b, b.loadF32(b.addrF32(g_base, gid)));
    const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
    b.storeF32(b.addrF32(out_base, gid), yv);
    return try b.finish();
}
