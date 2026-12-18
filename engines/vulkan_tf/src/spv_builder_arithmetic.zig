//! spv implementation.
const std = @import("std");
const module_owner = @import("spv.zig");
const Builder = module_owner.Builder;
const Glsl = module_owner.Glsl;
const Op = module_owner.Op;
pub fn binOp(self: *Builder, op: u16, ty: u32, a: u32, b: u32) u32 {
    const id = self.allocId();
    self.emitInst(&self.body, op, &.{ ty, id, a, b });
    return id;
}

pub fn extInst(self: *Builder, res_ty: u32, glsl_op: u32, args: []const u32) u32 {
    const id = self.allocId();
    var buf: [10]u32 = undefined;
    std.debug.assert(args.len <= 6);
    buf[0] = res_ty;
    buf[1] = id;
    buf[2] = self.glsl_ext_id;
    buf[3] = glsl_op;
    @memcpy(buf[4 .. 4 + args.len], args);
    self.emitInst(&self.body, Op.ext_inst, buf[0 .. 4 + args.len]);
    return id;
}

pub fn fadd(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_add, self.typeF32(), a, b);
}

pub fn fsub(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_sub, self.typeF32(), a, b);
}

pub fn fmul(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_mul, self.typeF32(), a, b);
}

pub fn fdiv(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_div, self.typeF32(), a, b);
}

pub fn fneg(self: *Builder, a: u32) u32 {
    return self.unOp(Op.f_negate, self.typeF32(), a);
}

pub fn faddT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.f_add, ty, a, b);
}

pub fn fsubT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.f_sub, ty, a, b);
}

pub fn fmulT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.f_mul, ty, a, b);
}

pub fn fdivT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.f_div, ty, a, b);
}

pub fn fnegT(self: *Builder, ty: u32, a: u32) u32 {
    return self.unOp(Op.f_negate, ty, a);
}

pub fn dot(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.dot, self.typeF32(), a, b);
}

pub fn vecTimesScalar(self: *Builder, vec_ty: u32, vec: u32, scalar: u32) u32 {
    return self.binOp(Op.vec_times_scalar, vec_ty, vec, scalar);
}

pub fn iadd(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.i_add, ty, a, b);
}

pub fn isub(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.i_sub, ty, a, b);
}

pub fn imul(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.i_mul, ty, a, b);
}

pub fn udiv(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.u_div, ty, a, b);
}

pub fn umod(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.u_mod, ty, a, b);
}

pub fn sdiv(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.s_div, ty, a, b);
}

pub fn srem(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.s_rem, ty, a, b);
}

pub fn sneg(self: *Builder, ty: u32, a: u32) u32 {
    return self.unOp(Op.s_negate, ty, a);
}

pub fn uadd(self: *Builder, a: u32, b: u32) u32 {
    return self.iadd(self.typeU32(), a, b);
}

pub fn usub(self: *Builder, a: u32, b: u32) u32 {
    return self.isub(self.typeU32(), a, b);
}

pub fn umul(self: *Builder, a: u32, b: u32) u32 {
    return self.imul(self.typeU32(), a, b);
}

pub fn udiv32(self: *Builder, a: u32, b: u32) u32 {
    return self.udiv(self.typeU32(), a, b);
}

pub fn umod32(self: *Builder, a: u32, b: u32) u32 {
    return self.umod(self.typeU32(), a, b);
}

pub fn shl(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.shift_left_logical, ty, a, b);
}

pub fn shrU(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.shift_right_logical, ty, a, b);
}

pub fn shrS(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.shift_right_arithmetic, ty, a, b);
}

pub fn bitAnd(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.bitwise_and, ty, a, b);
}

pub fn bitOr(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.bitwise_or, ty, a, b);
}

pub fn bitXor(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.binOp(Op.bitwise_xor, ty, a, b);
}

pub fn bitNot(self: *Builder, ty: u32, a: u32) u32 {
    return self.unOp(Op.bit_not, ty, a);
}

pub fn bitFieldUExtract(self: *Builder, ty: u32, base: u32, offset: u32, count: u32) u32 {
    const id = self.allocId();
    self.emitInst(&self.body, Op.bit_field_u_extract, &.{ ty, id, base, offset, count });
    return id;
}

pub fn shl32(self: *Builder, a: u32, b: u32) u32 {
    return self.shl(self.typeU32(), a, b);
}

pub fn shr32(self: *Builder, a: u32, b: u32) u32 {
    return self.shrU(self.typeU32(), a, b);
}

pub fn and32(self: *Builder, a: u32, b: u32) u32 {
    return self.bitAnd(self.typeU32(), a, b);
}

pub fn or32(self: *Builder, a: u32, b: u32) u32 {
    return self.bitOr(self.typeU32(), a, b);
}

pub fn xor32(self: *Builder, a: u32, b: u32) u32 {
    return self.bitXor(self.typeU32(), a, b);
}

pub fn iEqual(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.i_equal, self.typeBool(), a, b);
}

pub fn iNotEqual(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.i_not_equal, self.typeBool(), a, b);
}

pub fn uLt(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.u_less_than, self.typeBool(), a, b);
}

pub fn uLe(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.u_less_than_equal, self.typeBool(), a, b);
}

pub fn uGt(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.u_greater_than, self.typeBool(), a, b);
}

pub fn uGe(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.u_greater_than_equal, self.typeBool(), a, b);
}

pub fn sLt(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.s_less_than, self.typeBool(), a, b);
}

pub fn sLe(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.s_less_than_equal, self.typeBool(), a, b);
}

pub fn sGt(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.s_greater_than, self.typeBool(), a, b);
}

pub fn sGe(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.s_greater_than_equal, self.typeBool(), a, b);
}

pub fn fEq(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_ord_equal, self.typeBool(), a, b);
}

pub fn fNe(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_ord_not_equal, self.typeBool(), a, b);
}

pub fn fGt(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_ord_greater_than, self.typeBool(), a, b);
}

pub fn isNan(self: *Builder, x: u32) u32 {
    const id = self.allocId();
    self.emitInst(&self.body, Op.is_nan, &.{ self.typeBool(), id, x });
    return id;
}

pub fn fGe(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_ord_greater_than_equal, self.typeBool(), a, b);
}

pub fn fLt(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_ord_less_than, self.typeBool(), a, b);
}

pub fn fLe(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.f_ord_less_than_equal, self.typeBool(), a, b);
}

pub fn logicalAnd(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.logical_and, self.typeBool(), a, b);
}

pub fn logicalOr(self: *Builder, a: u32, b: u32) u32 {
    return self.binOp(Op.logical_or, self.typeBool(), a, b);
}

pub fn logicalNot(self: *Builder, a: u32) u32 {
    return self.unOp(Op.logical_not, self.typeBool(), a);
}

pub fn select(self: *Builder, ty: u32, cond: u32, t_val: u32, f_val: u32) u32 {
    const id = self.allocId();
    self.emitInst(&self.body, Op.select, &.{ ty, id, cond, t_val, f_val });
    return id;
}

pub fn uToF(self: *Builder, dst_ty: u32, v: u32) u32 {
    return self.unOp(Op.convert_u_to_f, dst_ty, v);
}

pub fn sToF(self: *Builder, dst_ty: u32, v: u32) u32 {
    return self.unOp(Op.convert_s_to_f, dst_ty, v);
}

pub fn fToU(self: *Builder, dst_ty: u32, v: u32) u32 {
    return self.unOp(Op.convert_f_to_u, dst_ty, v);
}

pub fn fToS(self: *Builder, dst_ty: u32, v: u32) u32 {
    return self.unOp(Op.convert_f_to_s, dst_ty, v);
}

pub fn bitcast(self: *Builder, dst_ty: u32, v: u32) u32 {
    return self.unOp(Op.bitcast, dst_ty, v);
}

pub fn uConvert(self: *Builder, dst_ty: u32, v: u32) u32 {
    return self.unOp(Op.u_convert, dst_ty, v);
}

pub fn sConvert(self: *Builder, dst_ty: u32, v: u32) u32 {
    return self.unOp(Op.s_convert, dst_ty, v);
}

pub fn fConvert(self: *Builder, dst_ty: u32, v: u32) u32 {
    return self.unOp(Op.f_convert, dst_ty, v);
}

pub fn compositeExtract(self: *Builder, res_ty: u32, comp: u32, idx: u32) u32 {
    const id = self.allocId();
    self.emitInst(&self.body, Op.composite_extract, &.{ res_ty, id, comp, idx });
    return id;
}

pub fn compositeConstruct(self: *Builder, res_ty: u32, elems: []const u32) u32 {
    const id = self.allocId();
    var buf: [18]u32 = undefined;
    std.debug.assert(elems.len <= 16);
    buf[0] = res_ty;
    buf[1] = id;
    @memcpy(buf[2 .. 2 + elems.len], elems);
    self.emitInst(&self.body, Op.composite_construct, buf[0 .. 2 + elems.len]);
    return id;
}

pub fn compositeInsert(self: *Builder, res_ty: u32, obj: u32, comp: u32, idx: u32) u32 {
    const id = self.allocId();
    self.emitInst(&self.body, Op.composite_insert, &.{ res_ty, id, obj, comp, idx });
    return id;
}

pub fn exp(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.exp, &.{x});
}

pub fn exp2(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.exp2, &.{x});
}

pub fn log(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.log, &.{x});
}

pub fn log2(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.log2, &.{x});
}

pub fn sqrt(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.sqrt, &.{x});
}

pub fn inverseSqrt(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.inverse_sqrt, &.{x});
}

pub fn tanh(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.tanh, &.{x});
}

pub fn sin(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.sin, &.{x});
}

pub fn cos(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.cos, &.{x});
}

pub fn fAbs(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.f_abs, &.{x});
}

pub fn floor(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.floor, &.{x});
}

pub fn ceil(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.ceil, &.{x});
}

pub fn roundEven(self: *Builder, x: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.round_even, &.{x});
}

pub fn pow(self: *Builder, x: u32, y: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.pow, &.{ x, y });
}

pub fn fMax(self: *Builder, a: u32, b: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.f_max, &.{ a, b });
}

pub fn fMin(self: *Builder, a: u32, b: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.f_min, &.{ a, b });
}

pub fn fma(self: *Builder, a: u32, b: u32, c: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.fma, &.{ a, b, c });
}

pub fn fmaT(self: *Builder, ty: u32, a: u32, b: u32, c: u32) u32 {
    return self.extInst(ty, Glsl.fma, &.{ a, b, c });
}

pub fn fMaxT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.extInst(ty, Glsl.f_max, &.{ a, b });
}

pub fn fMinT(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.extInst(ty, Glsl.f_min, &.{ a, b });
}

pub fn fClamp(self: *Builder, x: u32, lo: u32, hi: u32) u32 {
    return self.extInst(self.typeF32(), Glsl.f_clamp, &.{ x, lo, hi });
}

pub fn sMax(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.extInst(ty, Glsl.s_max, &.{ a, b });
}

pub fn sMin(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.extInst(ty, Glsl.s_min, &.{ a, b });
}

pub fn uMax(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.extInst(ty, Glsl.u_max, &.{ a, b });
}

pub fn uMin(self: *Builder, ty: u32, a: u32, b: u32) u32 {
    return self.extInst(ty, Glsl.u_min, &.{ a, b });
}
