//! spv implementation.
const module_owner = @import("spv.zig");
const ArrKey = module_owner.ArrKey;
const Builder = module_owner.Builder;
const Cap = module_owner.Cap;
const CoopMatKey = module_owner.CoopMatKey;
const Decoration = module_owner.Decoration;
const Op = module_owner.Op;
const PtrKey = module_owner.PtrKey;
const VecKey = module_owner.VecKey;
pub fn typeVoid(self: *Builder) u32 {
    if (self.t_void == 0) {
        self.t_void = self.allocId();
        self.emitInst(&self.types_globals, Op.type_void, &.{self.t_void});
    }
    return self.t_void;
}

pub fn typeBool(self: *Builder) u32 {
    if (self.t_bool == 0) {
        self.t_bool = self.allocId();
        self.emitInst(&self.types_globals, Op.type_bool, &.{self.t_bool});
    }
    return self.t_bool;
}

pub fn typeU8(self: *Builder) u32 {
    if (self.t_u8 == 0) {
        self.addCap(Cap.int8);
        self.t_u8 = self.allocId();
        self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_u8, 8, 0 });
    }
    return self.t_u8;
}

pub fn typeU16(self: *Builder) u32 {
    if (self.t_u16 == 0) {
        self.addCap(Cap.int16);
        self.t_u16 = self.allocId();
        self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_u16, 16, 0 });
    }
    return self.t_u16;
}

pub fn typeI16(self: *Builder) u32 {
    if (self.t_i16 == 0) {
        self.addCap(Cap.int16);
        self.t_i16 = self.allocId();
        self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_i16, 16, 1 });
    }
    return self.t_i16;
}

pub fn typeU32(self: *Builder) u32 {
    if (self.t_u32 == 0) {
        self.t_u32 = self.allocId();
        self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_u32, 32, 0 });
    }
    return self.t_u32;
}

pub fn typeI32(self: *Builder) u32 {
    if (self.t_i32 == 0) {
        self.t_i32 = self.allocId();
        self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_i32, 32, 1 });
    }
    return self.t_i32;
}

pub fn typeU64(self: *Builder) u32 {
    if (self.t_u64 == 0) {
        self.t_u64 = self.allocId();
        self.emitInst(&self.types_globals, Op.type_int, &.{ self.t_u64, 64, 0 });
    }
    return self.t_u64;
}

pub fn typeF16(self: *Builder) u32 {
    if (self.t_f16 == 0) {
        self.addCap(Cap.float16);
        self.t_f16 = self.allocId();
        self.emitInst(&self.types_globals, Op.type_float, &.{ self.t_f16, 16 });
    }
    return self.t_f16;
}

pub fn typeBf16(self: *Builder) u32 {
    if (self.t_bf16 == 0) {
        self.addCap(Cap.bfloat16_type_khr);
        self.addExt("SPV_KHR_bfloat16");
        self.t_bf16 = self.allocId();
        self.emitInst(&self.types_globals, Op.type_float, &.{ self.t_bf16, 16, 0 });
    }
    return self.t_bf16;
}

pub fn typeF32(self: *Builder) u32 {
    if (self.t_f32 == 0) {
        self.t_f32 = self.allocId();
        self.emitInst(&self.types_globals, Op.type_float, &.{ self.t_f32, 32 });
    }
    return self.t_f32;
}

pub fn typeVec(self: *Builder, elem_ty: u32, count: u32) u32 {
    const key = VecKey{ .elem_ty = elem_ty, .count = count };
    if (self.vec_types.get(key)) |id| return id;
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.type_vector, &.{ id, elem_ty, count });
    self.vec_types.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn typeV2F32(self: *Builder) u32 {
    return self.typeVec(self.typeF32(), 2);
}

pub fn typeV4F32(self: *Builder) u32 {
    return self.typeVec(self.typeF32(), 4);
}

pub fn typeV2U32(self: *Builder) u32 {
    return self.typeVec(self.typeU32(), 2);
}

pub fn typeV3U32(self: *Builder) u32 {
    return self.typeVec(self.typeU32(), 3);
}

pub fn typeV4U32(self: *Builder) u32 {
    return self.typeVec(self.typeU32(), 4);
}

pub fn typeV2F16(self: *Builder) u32 {
    return self.typeVec(self.typeF16(), 2);
}

pub fn typeV4F16(self: *Builder) u32 {
    return self.typeVec(self.typeF16(), 4);
}

pub fn typeV2Bf16(self: *Builder) u32 {
    return self.typeVec(self.typeBf16(), 2);
}

pub fn typeArray(self: *Builder, elem_ty: u32, count: u32) u32 {
    return self.typeArrayStrided(elem_ty, count, 0);
}

pub fn typeArrayStrided(self: *Builder, elem_ty: u32, count: u32, stride: u32) u32 {
    const key = ArrKey{ .elem_ty = elem_ty, .count = count, .stride = stride };
    if (self.arr_types.get(key)) |id| return id;
    const c_len = self.constU32(count);
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.type_array, &.{ id, elem_ty, c_len });
    if (stride != 0) self.decorate(id, Decoration.array_stride, &.{stride});
    self.arr_types.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn typePointer(self: *Builder, sc: u32, pointee_ty: u32) u32 {
    const key = PtrKey{ .sc = sc, .pointee_ty = pointee_ty };
    if (self.ptr_types.get(key)) |id| return id;
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.type_pointer, &.{ id, sc, pointee_ty });
    self.ptr_types.put(self.a, key, id) catch {
        self.oom = true;
    };
    return id;
}

pub fn typeFunctionVoid(self: *Builder) u32 {
    if (self.t_fn_void == 0) {
        const tv = self.typeVoid();
        self.t_fn_void = self.allocId();
        self.emitInst(&self.types_globals, Op.type_function, &.{ self.t_fn_void, tv });
    }
    return self.t_fn_void;
}

pub fn typeCoopMat(self: *Builder, elem_ty: u32, scope: u32, rows: u32, cols: u32, use: u32) u32 {
    const key = CoopMatKey{ .elem_ty = elem_ty, .scope = scope, .rows = rows, .cols = cols, .use = use };
    if (self.coop_mat_types.get(key)) |id| return id;
    self.addCap(Cap.cooperative_matrix_khr);
    self.addExt("SPV_KHR_cooperative_matrix");
    if (elem_ty != 0 and elem_ty == self.t_bf16) {
        self.addCap(Cap.bfloat16_coop_mat_khr);
        self.addExt("SPV_KHR_bfloat16");
    }
    const c_scope = self.constU32(scope);
    const c_rows = self.constU32(rows);
    const c_cols = self.constU32(cols);
    const c_use = self.constU32(use);
    const id = self.allocId();
    self.emitInst(&self.types_globals, Op.type_coop_mat_khr, &.{ id, elem_ty, c_scope, c_rows, c_cols, c_use });
    self.coop_mat_types.put(self.a, key, id) catch {
        self.oom = true;
    };
    self.coop_mat_elem.put(self.a, id, elem_ty) catch {
        self.oom = true;
    };
    return id;
}
