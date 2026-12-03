//! spv implementation.
const module_owner = @import("spv.zig");
const Builder = module_owner.Builder;
const MemoryOperands = module_owner.MemoryOperands;
const Op = module_owner.Op;
const StorageClass = module_owner.StorageClass;
pub fn coopMatLoad(self: *Builder, mat_ty: u32, ptr: u32, stride_u32: u32, layout: u32) u32 {
    const c_layout = self.constU32(layout);
    const id = self.allocId();
    self.emitInst(&self.body, Op.coop_mat_load_khr, &.{ mat_ty, id, ptr, c_layout, stride_u32, MemoryOperands.non_private_pointer });
    return id;
}

pub fn coopMatLoadAligned(self: *Builder, mat_ty: u32, ptr: u32, stride_u32: u32, layout: u32, alignment: u32) u32 {
    const c_layout = self.constU32(layout);
    const id = self.allocId();
    self.emitInst(&self.body, Op.coop_mat_load_khr, &.{ mat_ty, id, ptr, c_layout, stride_u32, MemoryOperands.aligned | MemoryOperands.non_private_pointer, alignment });
    return id;
}

pub fn coopMatStore(self: *Builder, ptr: u32, obj: u32, stride_u32: u32, layout: u32) void {
    const c_layout = self.constU32(layout);
    self.emitInst(&self.body, Op.coop_mat_store_khr, &.{ ptr, obj, c_layout, stride_u32, MemoryOperands.non_private_pointer });
}

pub fn coopMatStoreAligned(self: *Builder, ptr: u32, obj: u32, stride_u32: u32, layout: u32, alignment: u32) void {
    const c_layout = self.constU32(layout);
    self.emitInst(&self.body, Op.coop_mat_store_khr, &.{ ptr, obj, c_layout, stride_u32, MemoryOperands.aligned | MemoryOperands.non_private_pointer, alignment });
}

pub fn coopMatMulAdd(self: *Builder, res_ty: u32, a: u32, b: u32, c: u32, operands: u32) u32 {
    const id = self.allocId();
    if (operands == 0) {
        self.emitInst(&self.body, Op.coop_mat_mul_add_khr, &.{ res_ty, id, a, b, c });
    } else {
        self.emitInst(&self.body, Op.coop_mat_mul_add_khr, &.{ res_ty, id, a, b, c, operands });
    }
    return id;
}

pub fn coopMatElemLoad(self: *Builder, elem_ty: u32, mat_var_id: u32, idx_id: u32) u32 {
    const ptr_ty = self.typePointer(StorageClass.function, elem_ty);
    const ptr_id = self.allocId();
    self.emitInst(&self.body, Op.access_chain, &.{ ptr_ty, ptr_id, mat_var_id, idx_id });
    const val_id = self.allocId();
    self.emitInst(&self.body, Op.load, &.{ elem_ty, val_id, ptr_id });
    return val_id;
}

pub fn coopMatElemStore(self: *Builder, elem_ty: u32, mat_var_id: u32, idx_id: u32, val_id: u32) void {
    const ptr_ty = self.typePointer(StorageClass.function, elem_ty);
    const ptr_id = self.allocId();
    self.emitInst(&self.body, Op.access_chain, &.{ ptr_ty, ptr_id, mat_var_id, idx_id });
    self.emitInst(&self.body, Op.store, &.{ ptr_id, val_id });
}
