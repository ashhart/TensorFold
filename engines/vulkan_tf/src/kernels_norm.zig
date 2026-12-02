//! RMS norms as SPIR-V: the plain, wave and residual-add forms.
const kernels_ops = @import("kernels_ops.zig");
const std = @import("std");
const Builder = kernels_ops.Builder;
const RMS_FLAG_OUT_F16 = kernels_ops.RMS_FLAG_OUT_F16;
const RMS_FLAG_PLUS_ONE = kernels_ops.RMS_FLAG_PLUS_ONE;
const WeightDType = kernels_ops.WeightDType;
const emitLoadWeight = kernels_ops.emitLoadWeight;
const emitLoadWeightV4 = kernels_ops.emitLoadWeightV4;
const emitWgSum = kernels_ops.emitWgSum;
const emitWgSum64 = kernels_ops.emitWgSum64;

pub fn buildRmsNorm(a: std.mem.Allocator, weight_dtype: WeightDType) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const dim = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const eps = b.loadSlotF32Lo(4);
    const flags = b.loadSlotU32Hi(4);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const out_f16 = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_OUT_F16)), b.constU32(0));
    const row_elems = b.mulU64(b.u32ToU64(row), b.u32ToU64(dim));
    const row_bytes = b.shlU64(row_elems, 2);
    const row_bytes_out = b.select(tu64, out_f16, b.shlU64(row_elems, 1), row_bytes);
    const x_row = b.addU64(x_addr, row_bytes);
    const out_row = b.addU64(out_addr, row_bytes_out);

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, b.constU32(0));
    const lp1 = b.loopBegin();
    const base1 = b.loadVar(i_v, tu32);
    b.loopCond(lp1, b.uLt(base1, dim));
    const idx1 = b.uadd(base1, lid);
    const if1 = b.ifBegin(b.uLt(idx1, dim));
    const xv1 = b.loadF32(b.addrF32(x_row, idx1));
    b.storeVar(sq_v, b.fma(xv1, xv1, b.loadVar(sq_v, tf32)));
    b.ifEnd(if1);
    b.subgroupBarrier();
    b.loopContinue(lp1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum(&b, b.loadVar(sq_v, tf32), 256, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, dim)), eps));
    const plus_one = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_PLUS_ONE)), b.constU32(0));

    b.storeVar(i_v, b.constU32(0));
    const lp2 = b.loopBegin();
    const base2 = b.loadVar(i_v, tu32);
    b.loopCond(lp2, b.uLt(base2, dim));
    const idx2 = b.uadd(base2, lid);
    const if2 = b.ifBegin(b.uLt(idx2, dim));
    const xv2 = b.loadF32(b.addrF32(x_row, idx2));
    const wv = emitLoadWeight(&b, w_addr, idx2, weight_dtype);
    const w_eff = b.select(tf32, plus_one, b.fadd(wv, b.constF32(1.0)), wv);
    const y = b.fmul(b.fmul(xv2, inv), w_eff);
    var if_f16 = b.ifBegin(out_f16);
    b.storeF16(b.addrF16(out_row, idx2), b.fConvert(tf16, y));
    b.elseBegin(&if_f16);
    b.storeF32(b.addrF32(out_row, idx2), y);
    b.ifEnd(if_f16);
    b.ifEnd(if2);
    b.subgroupBarrier();
    b.loopContinue(lp2);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    return try b.finish();
}

pub fn buildRmsNormWave(a: std.mem.Allocator, weight_dtype: WeightDType) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv2f32 = b.typeV2F32();
    const tv4f32 = b.typeV4F32();
    const shared_sq = b.declareWorkgroupArray(tf32, 16);

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const dim = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const eps = b.loadSlotF32Lo(4);
    const flags = b.loadSlotU32Hi(4);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const out_f16 = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_OUT_F16)), b.constU32(0));
    const is_vec4 = b.iEqual(b.and32(dim, b.constU32(3)), b.constU32(0));
    const row_elems = b.mulU64(b.u32ToU64(row), b.u32ToU64(dim));
    const row_bytes = b.shlU64(row_elems, 2);
    const row_bytes_out = b.select(tu64, out_f16, b.shlU64(row_elems, 1), row_bytes);
    const x_row = b.addU64(x_addr, row_bytes);
    const out_row = b.addU64(out_addr, row_bytes_out);

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const sq_v4 = b.declVarInit(tv4f32, b.constNull(tv4f32));
    const i_v = b.declVar(tu32);
    const lid4 = b.shl32(lid, b.constU32(2));

    var if_p1_v4 = b.ifBegin(is_vec4);
    b.storeVar(i_v, lid4);
    const lp1_v4 = b.loopBegin();
    const idx1_v4 = b.loadVar(i_v, tu32);
    b.loopCond(lp1_v4, b.uLt(idx1_v4, dim));
    const xv1_v4 = b.loadV4F32A(b.addrF32(x_row, idx1_v4), 4);
    b.storeVar(sq_v4, b.fmaT(tv4f32, xv1_v4, xv1_v4, b.loadVar(sq_v4, tv4f32)));
    b.loopContinue(lp1_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1_v4);
    const sv = b.loadVar(sq_v4, tv4f32);
    const s01 = b.fadd(b.compositeExtract(tf32, sv, 0), b.compositeExtract(tf32, sv, 1));
    const s23 = b.fadd(b.compositeExtract(tf32, sv, 2), b.compositeExtract(tf32, sv, 3));
    b.storeVar(sq_v, b.fadd(s01, s23));
    b.elseBegin(&if_p1_v4);
    b.storeVar(i_v, lid);
    const lp1_s = b.loopBegin();
    const idx1_s = b.loadVar(i_v, tu32);
    b.loopCond(lp1_s, b.uLt(idx1_s, dim));
    const xv1_s = b.loadF32(b.addrF32(x_row, idx1_s));
    b.storeVar(sq_v, b.fma(xv1_s, xv1_s, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp1_s);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(64)));
    b.loopEnd(lp1_s);
    b.ifEnd(if_p1_v4);

    const total_sq = emitWgSum64(&b, b.loadVar(sq_v, tf32), shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, dim)), eps));
    const plus_one = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_PLUS_ONE)), b.constU32(0));

    var if_p2_v4 = b.ifBegin(is_vec4);
    b.storeVar(i_v, lid4);
    const lp2_v4 = b.loopBegin();
    const idx2_v4 = b.loadVar(i_v, tu32);
    b.loopCond(lp2_v4, b.uLt(idx2_v4, dim));
    const xv2_v4 = b.loadV4F32A(b.addrF32(x_row, idx2_v4), 4);
    const wv_v4 = emitLoadWeightV4(&b, w_addr, idx2_v4, weight_dtype);
    var ys: [4]u32 = undefined;
    inline for (0..4) |ci| {
        const w_eff = b.select(tf32, plus_one, b.fadd(wv_v4[ci], b.constF32(1.0)), wv_v4[ci]);
        ys[ci] = b.fmul(b.fmul(b.compositeExtract(tf32, xv2_v4, @intCast(ci)), inv), w_eff);
    }
    var if_f16_v4 = b.ifBegin(out_f16);
    const p01 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ ys[0], ys[1] }));
    const p23 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ ys[2], ys[3] }));
    b.storePsb(tv2u32, b.addrF16(out_row, idx2_v4), b.compositeConstruct(tv2u32, &.{ p01, p23 }), 4);
    b.elseBegin(&if_f16_v4);
    b.storeV4F32A(b.addrF32(out_row, idx2_v4), b.compositeConstruct(tv4f32, &ys), 4);
    b.ifEnd(if_f16_v4);
    b.loopContinue(lp2_v4);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2_v4);
    b.elseBegin(&if_p2_v4);
    b.storeVar(i_v, lid);
    const lp2_s = b.loopBegin();
    const idx2_s = b.loadVar(i_v, tu32);
    b.loopCond(lp2_s, b.uLt(idx2_s, dim));
    const xv2_s = b.loadF32(b.addrF32(x_row, idx2_s));
    const wv_s = emitLoadWeight(&b, w_addr, idx2_s, weight_dtype);
    const w_eff_s = b.select(tf32, plus_one, b.fadd(wv_s, b.constF32(1.0)), wv_s);
    const y_s = b.fmul(b.fmul(xv2_s, inv), w_eff_s);
    var if_f16_s = b.ifBegin(out_f16);
    b.storeF16(b.addrF16(out_row, idx2_s), b.fConvert(tf16, y_s));
    b.elseBegin(&if_f16_s);
    b.storeF32(b.addrF32(out_row, idx2_s), y_s);
    b.ifEnd(if_f16_s);
    b.loopContinue(lp2_s);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(64)));
    b.loopEnd(lp2_s);
    b.ifEnd(if_p2_v4);

    return try b.finish();
}

pub fn buildAddRmsNorm(a: std.mem.Allocator, weight_dtype: WeightDType) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const a_addr = b.loadSlot(0);
    const b_addr = b.loadSlot(1);
    const w_addr = b.loadSlot(2);
    const out_norm_addr = b.loadSlot(3);
    const out_sum_addr = b.loadSlot(4);
    const dim = b.loadSlotU32Lo(5);
    const rows = b.loadSlotU32Hi(5);
    const eps = b.loadSlotF32Lo(6);
    const flags = b.loadSlotU32Hi(6);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const row_bytes = b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(dim)), 2);
    const a_row = b.addU64(a_addr, row_bytes);
    const b_row = b.addU64(b_addr, row_bytes);
    const norm_row = b.addU64(out_norm_addr, row_bytes);
    const sum_row = b.addU64(out_sum_addr, row_bytes);
    const has_out_sum = b.iNotEqual(out_sum_addr, b.constU64(0));

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, b.constU32(0));
    const lp1 = b.loopBegin();
    const base1 = b.loadVar(i_v, tu32);
    b.loopCond(lp1, b.uLt(base1, dim));
    const idx1 = b.uadd(base1, lid);
    const if1 = b.ifBegin(b.uLt(idx1, dim));
    const s1 = b.fadd(b.loadF32(b.addrF32(a_row, idx1)), b.loadF32(b.addrF32(b_row, idx1)));
    const if_ws = b.ifBegin(has_out_sum);
    b.storeF32(b.addrF32(sum_row, idx1), s1);
    b.ifEnd(if_ws);
    b.storeVar(sq_v, b.fma(s1, s1, b.loadVar(sq_v, tf32)));
    b.ifEnd(if1);
    b.subgroupBarrier();
    b.loopContinue(lp1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum(&b, b.loadVar(sq_v, tf32), 256, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, dim)), eps));
    const plus_one = b.iNotEqual(b.and32(flags, b.constU32(RMS_FLAG_PLUS_ONE)), b.constU32(0));

    const s_cur_v = b.declVar(tf32);
    b.storeVar(i_v, b.constU32(0));
    const lp2 = b.loopBegin();
    const base2 = b.loadVar(i_v, tu32);
    b.loopCond(lp2, b.uLt(base2, dim));
    const idx2 = b.uadd(base2, lid);
    const if2 = b.ifBegin(b.uLt(idx2, dim));
    var if_rs = b.ifBegin(has_out_sum);
    b.storeVar(s_cur_v, b.loadF32(b.addrF32(sum_row, idx2)));
    b.elseBegin(&if_rs);
    b.storeVar(s_cur_v, b.fadd(b.loadF32(b.addrF32(a_row, idx2)), b.loadF32(b.addrF32(b_row, idx2))));
    b.ifEnd(if_rs);
    const wv = emitLoadWeight(&b, w_addr, idx2, weight_dtype);
    const w_eff = b.select(tf32, plus_one, b.fadd(wv, b.constF32(1.0)), wv);
    b.storeF32(b.addrF32(norm_row, idx2), b.fmul(b.fmul(b.loadVar(s_cur_v, tf32), inv), w_eff));
    b.ifEnd(if2);
    b.subgroupBarrier();
    b.loopContinue(lp2);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    return try b.finish();
}
