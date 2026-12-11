//! spv implementation.
const module_owner = @import("spv.zig");
const Builder = module_owner.Builder;
const BuiltIn = module_owner.BuiltIn;
const Cap = module_owner.Cap;
const Decoration = module_owner.Decoration;
const Op = module_owner.Op;
const StorageClass = module_owner.StorageClass;
pub fn ensurePushConstants(self: *Builder) void {
    if (self.push_var_id != 0) return;
    const tu64 = self.typeU64();
    const arr_ty = self.typeArrayStrided(tu64, 16, 8);
    const st_ty = self.allocId();
    self.emitInst(&self.types_globals, Op.type_struct, &.{ st_ty, arr_ty });
    self.decorate(st_ty, Decoration.block, &.{});
    self.memberDecorate(st_ty, 0, Decoration.offset, &.{0});
    const ptr_st = self.typePointer(StorageClass.push_constant, st_ty);
    self.push_ptr_u64_ty = self.typePointer(StorageClass.push_constant, tu64);
    self.push_var_id = self.allocId();
    self.emitInst(&self.types_globals, Op.variable, &.{ ptr_st, self.push_var_id, StorageClass.push_constant });
    self.addInterface(self.push_var_id);
}

pub fn loadSlot(self: *Builder, slot_idx: u32) u32 {
    self.ensurePushConstants();
    const c0 = self.constI32(0);
    const ci = self.constU32(slot_idx);
    const ptr = self.allocId();
    self.emitInst(&self.body, Op.access_chain, &.{ self.push_ptr_u64_ty, ptr, self.push_var_id, c0, ci });
    const val = self.allocId();
    self.emitInst(&self.body, Op.load, &.{ self.typeU64(), val, ptr });
    return val;
}

pub fn loadSlotU32Lo(self: *Builder, slot_idx: u32) u32 {
    return self.uConvert(self.typeU32(), self.loadSlot(slot_idx));
}

pub fn loadSlotU32Hi(self: *Builder, slot_idx: u32) u32 {
    const s = self.loadSlot(slot_idx);
    const shifted = self.shrU(self.typeU64(), s, self.constU64(32));
    return self.uConvert(self.typeU32(), shifted);
}

pub fn loadSlotF32Lo(self: *Builder, slot_idx: u32) u32 {
    return self.bitcast(self.typeF32(), self.loadSlotU32Lo(slot_idx));
}

pub fn loadSlotF32Hi(self: *Builder, slot_idx: u32) u32 {
    return self.bitcast(self.typeF32(), self.loadSlotU32Hi(slot_idx));
}

pub fn ensureBuiltin(self: *Builder, builtin_id: u32, val_ty: u32) u32 {
    if (self.builtin_vars.get(builtin_id)) |v| return v;
    if (builtin_id == BuiltIn.subgroup_size or builtin_id == BuiltIn.subgroup_id or builtin_id == BuiltIn.subgroup_local_invocation_id or builtin_id == BuiltIn.num_subgroups) {
        self.addCap(Cap.group_non_uniform);
    }
    const ptr_ty = self.typePointer(StorageClass.input, val_ty);
    const var_id = self.allocId();
    self.emitInst(&self.types_globals, Op.variable, &.{ ptr_ty, var_id, StorageClass.input });
    self.decorate(var_id, Decoration.built_in, &.{builtin_id});
    self.addInterface(var_id);
    self.builtin_vars.put(self.a, builtin_id, var_id) catch {
        self.oom = true;
    };
    return var_id;
}

pub fn loadBuiltinVecComp(self: *Builder, builtin_id: u32, comp: u32) u32 {
    const v3 = self.typeV3U32();
    const var_id = self.ensureBuiltin(builtin_id, v3);
    const ptr_u32 = self.typePointer(StorageClass.input, self.typeU32());
    const c_idx = self.constU32(comp);
    const ptr = self.allocId();
    self.emitInst(&self.body, Op.access_chain, &.{ ptr_u32, ptr, var_id, c_idx });
    const val = self.allocId();
    self.emitInst(&self.body, Op.load, &.{ self.typeU32(), val, ptr });
    return val;
}

pub fn loadBuiltinU32(self: *Builder, builtin_id: u32) u32 {
    const tu32 = self.typeU32();
    const var_id = self.ensureBuiltin(builtin_id, tu32);
    const val = self.allocId();
    self.emitInst(&self.body, Op.load, &.{ tu32, val, var_id });
    return val;
}

pub fn workgroupId(self: *Builder) u32 {
    const v3 = self.typeV3U32();
    const var_id = self.ensureBuiltin(BuiltIn.workgroup_id, v3);
    const val = self.allocId();
    self.emitInst(&self.body, Op.load, &.{ v3, val, var_id });
    return val;
}

pub fn workgroupIdX(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.workgroup_id, 0);
}

pub fn workgroupIdY(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.workgroup_id, 1);
}

pub fn workgroupIdZ(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.workgroup_id, 2);
}

pub fn localInvocationId(self: *Builder) u32 {
    const v3 = self.typeV3U32();
    const var_id = self.ensureBuiltin(BuiltIn.local_invocation_id, v3);
    const val = self.allocId();
    self.emitInst(&self.body, Op.load, &.{ v3, val, var_id });
    return val;
}

pub fn localIdX(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.local_invocation_id, 0);
}

pub fn localIdY(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.local_invocation_id, 1);
}

pub fn localIdZ(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.local_invocation_id, 2);
}

pub fn globalInvocationId(self: *Builder) u32 {
    const v3 = self.typeV3U32();
    const var_id = self.ensureBuiltin(BuiltIn.global_invocation_id, v3);
    const val = self.allocId();
    self.emitInst(&self.body, Op.load, &.{ v3, val, var_id });
    return val;
}

pub fn globalIdX(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.global_invocation_id, 0);
}

pub fn globalIdY(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.global_invocation_id, 1);
}

pub fn globalIdZ(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.global_invocation_id, 2);
}

pub fn localInvocationIndex(self: *Builder) u32 {
    return self.loadBuiltinU32(BuiltIn.local_invocation_index);
}

pub fn numWorkgroupsX(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.num_workgroups, 0);
}

pub fn numWorkgroupsY(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.num_workgroups, 1);
}

pub fn numWorkgroupsZ(self: *Builder) u32 {
    return self.loadBuiltinVecComp(BuiltIn.num_workgroups, 2);
}

pub fn subgroupSize(self: *Builder) u32 {
    return self.loadBuiltinU32(BuiltIn.subgroup_size);
}

pub fn subgroupId(self: *Builder) u32 {
    return self.loadBuiltinU32(BuiltIn.subgroup_id);
}

pub fn subgroupLocalId(self: *Builder) u32 {
    return self.loadBuiltinU32(BuiltIn.subgroup_local_invocation_id);
}
