//! spv implementation.
const std = @import("std");
const module_owner = @import("spv.zig");
const Builder = module_owner.Builder;
const ConstKey = module_owner.ConstKey;
const Op = module_owner.Op;
pub fn constBool(self: *Builder, v: bool) u32 {
    if (v) {
        if (self.const_true_id == 0) {
            const tb = self.typeBool();
            self.const_true_id = self.allocId();
            self.emitInst(&self.types_globals, Op.constant_true, &.{ tb, self.const_true_id });
        }
        return self.const_true_id;
    } else {
        if (self.const_false_id == 0) {
            const tb = self.typeBool();
            self.const_false_id = self.allocId();
            self.emitInst(&self.types_globals, Op.constant_false, &.{ tb, self.const_false_id });
        }
        return self.const_false_id;
    }
}

pub fn constU8(self: *Builder, v: u8) u32 {
    const ty = self.typeU8();
    const key = ConstKey{ .ty = ty, .bits = v };
    if (self.const_map.get(key)) |id| return id;
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, @as(u32, v) });
    self.const_map.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn constU16(self: *Builder, v: u16) u32 {
    const ty = self.typeU16();
    const key = ConstKey{ .ty = ty, .bits = v };
    if (self.const_map.get(key)) |id| return id;
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, @as(u32, v) });
    self.const_map.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn constU32(self: *Builder, v: u32) u32 {
    const ty = self.typeU32();
    const key = ConstKey{ .ty = ty, .bits = v };
    if (self.const_map.get(key)) |id| return id;
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, v });
    self.const_map.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn constI32(self: *Builder, v: i32) u32 {
    const ty = self.typeI32();
    const bits: u32 = @bitCast(v);
    const key = ConstKey{ .ty = ty, .bits = bits };
    if (self.const_map.get(key)) |id| return id;
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, bits });
    self.const_map.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn constU64(self: *Builder, v: u64) u32 {
    const ty = self.typeU64();
    const key = ConstKey{ .ty = ty, .bits = v };
    if (self.const_map.get(key)) |id| return id;
    const id = self.allocId();
    const lo: u32 = @truncate(v);
    const hi: u32 = @truncate(v >> 32);
    self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, lo, hi });
    self.const_map.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn constF16Bits(self: *Builder, bits: u16) u32 {
    const ty = self.typeF16();
    const key = ConstKey{ .ty = ty, .bits = bits };
    if (self.const_map.get(key)) |id| return id;
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, @as(u32, bits) });
    self.const_map.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn constF16(self: *Builder, v: f16) u32 {
    return self.constF16Bits(@bitCast(v));
}

pub fn constF32(self: *Builder, v: f32) u32 {
    const ty = self.typeF32();
    const bits: u32 = @bitCast(v);
    const key = ConstKey{ .ty = ty, .bits = bits };
    if (self.const_map.get(key)) |id| return id;
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.constant, &.{ ty, id, bits });
    self.const_map.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn constNull(self: *Builder, ty: u32) u32 {
    if (self.const_null_map.get(ty)) |id| return id;
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.constant_null, &.{ ty, id });
    self.const_null_map.put(self.a, ty, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn constComposite(self: *Builder, ty: u32, elems: []const u32) u32 {
    const id = self.allocId();
    var buf: [18]u32 = undefined;
    std.debug.assert(elems.len <= 16);
    buf[0] = ty;
    buf[1] = id;
    @memcpy(buf[2 .. 2 + elems.len], elems);
    self.emitInst(&self.types_globals, Op.constant_composite, buf[0 .. 2 + elems.len]);
    return id;
}

pub fn coopMatConstantZero(self: *Builder, mat_ty: u32) u32 {
    const elem_ty = self.coop_mat_elem.get(mat_ty) orelse self.typeF32();
    const zero_scalar = if (elem_ty == self.t_f16)
        self.constF16Bits(0)
    else if (elem_ty != 0 and elem_ty == self.t_bf16)
        self.constNull(self.t_bf16)
    else if (elem_ty == self.t_i32)
        self.constI32(0)
    else if (elem_ty == self.t_u32)
        self.constU32(0)
    else
        self.constF32(0.0);
    return self.constComposite(mat_ty, &.{zero_scalar});
}
