//! spv implementation.
const module_owner = @import("spv.zig");
const Builder = module_owner.Builder;
const Cap = module_owner.Cap;
const Decoration = module_owner.Decoration;
const Glsl = module_owner.Glsl;
const MemoryOperands = module_owner.MemoryOperands;
const MemorySemantics = module_owner.MemorySemantics;
const Op = module_owner.Op;
const PsbArrKey = module_owner.PsbArrKey;
const PsbArrWrap = module_owner.PsbArrWrap;
const PsbWrap = module_owner.PsbWrap;
const Scope = module_owner.Scope;
const StorageClass = module_owner.StorageClass;
fn addStorageWidthCaps(self: *Builder, elem_ty: u32) void {
    if (elem_ty == 0) return;
    if (elem_ty == self.t_f16 or elem_ty == self.t_bf16 or elem_ty == self.t_u16 or elem_ty == self.t_i16) {
        self.addCap(Cap.storage_buffer_16bit_access);
        self.addExt("SPV_KHR_16bit_storage");
    } else if (elem_ty == self.t_u8) {
        self.addCap(Cap.storage_buffer_8bit_access);
        self.addExt("SPV_KHR_8bit_storage");
    }
}

pub fn ensurePsbWrap(self: *Builder, elem_ty: u32) PsbWrap {
    if (self.psb_wraps.get(elem_ty)) |w| return w;
    addStorageWidthCaps(self, elem_ty);
    const st_ty = self.allocId();
    self.emitInst(&self.types_globals, Op.type_struct, &.{ st_ty, elem_ty });
    self.decorate(st_ty, Decoration.block, &.{});
    self.memberDecorate(st_ty, 0, Decoration.offset, &.{0});
    const ptr_st = self.typePointer(StorageClass.physical_storage_buffer, st_ty);
    const ptr_el = self.typePointer(StorageClass.physical_storage_buffer, elem_ty);
    const w = PsbWrap{ .struct_ty = st_ty, .ptr_struct_ty = ptr_st, .ptr_elem_ty = ptr_el };
    self.psb_wraps.put(self.a, elem_ty, w) catch {
        self.oom = true;
    };
    return w;
}

pub fn psbArrayElemPtr(self: *Builder, elem_ty: u32, elem_stride_bytes: u32, base_addr_u64: u32, elem_idx_u32: u32) u32 {
    const key = PsbArrKey{ .elem_ty = elem_ty, .stride = elem_stride_bytes };
    const w = self.psb_arr_wraps.get(key) orelse blk: {
        addStorageWidthCaps(self, elem_ty);
        const rarr_ty = self.allocId();
        self.emitInst(&self.types_globals, Op.type_runtime_array, &.{ rarr_ty, elem_ty });
        self.decorate(rarr_ty, Decoration.array_stride, &.{elem_stride_bytes});
        const st_ty = self.allocId();
        self.emitInst(&self.types_globals, Op.type_struct, &.{ st_ty, rarr_ty });
        self.decorate(st_ty, Decoration.block, &.{});
        self.memberDecorate(st_ty, 0, Decoration.offset, &.{0});
        const ptr_st = self.typePointer(StorageClass.physical_storage_buffer, st_ty);
        const ptr_el = self.typePointer(StorageClass.physical_storage_buffer, elem_ty);
        const nw = PsbArrWrap{ .struct_ty = st_ty, .ptr_struct_ty = ptr_st, .ptr_elem_ty = ptr_el };
        self.psb_arr_wraps.put(self.a, key, nw) catch {
            self.oom = true;
        };
        break :blk nw;
    };
    const sptr = self.allocId();
    self.emitInst(&self.body, Op.convert_u_to_ptr, &.{ w.ptr_struct_ty, sptr, base_addr_u64 });
    const c0 = self.constI32(0);
    const fptr = self.allocId();
    self.emitInst(&self.body, Op.access_chain, &.{ w.ptr_elem_ty, fptr, sptr, c0, elem_idx_u32 });
    return fptr;
}

pub fn loadPsbEx(self: *Builder, elem_ty: u32, addr_u64: u32, alignment: u32, comptime nontemporal: bool) u32 {
    const w = self.ensurePsbWrap(elem_ty);
    const sptr = self.allocId();
    self.emitInst(&self.body, Op.convert_u_to_ptr, &.{ w.ptr_struct_ty, sptr, addr_u64 });
    const c0 = self.constI32(0);
    const fptr = self.allocId();
    self.emitInst(&self.body, Op.access_chain, &.{ w.ptr_elem_ty, fptr, sptr, c0 });
    const val = self.allocId();
    const base_ops: u32 = MemoryOperands.aligned | MemoryOperands.non_private_pointer;
    const mem_ops: u32 = if (nontemporal) (base_ops | MemoryOperands.nontemporal) else base_ops;
    self.emitInst(&self.body, Op.load, &.{ elem_ty, val, fptr, mem_ops, alignment });
    return val;
}

pub fn loadPsb(self: *Builder, elem_ty: u32, addr_u64: u32, alignment: u32) u32 {
    return self.loadPsbEx(elem_ty, addr_u64, alignment, false);
}

pub fn loadU32Nt(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsbEx(self.typeU32(), addr_u64, 4, true);
}

pub fn loadV2U32Nt(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsbEx(self.typeV2U32(), addr_u64, 8, true);
}

pub fn loadV4U32Nt(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsbEx(self.typeV4U32(), addr_u64, 16, true);
}

pub fn loadV4U32ANt(self: *Builder, addr_u64: u32, alignment: u32) u32 {
    return self.loadPsbEx(self.typeV4U32(), addr_u64, alignment, true);
}

pub fn storePsb(self: *Builder, elem_ty: u32, addr_u64: u32, val: u32, alignment: u32) void {
    const w = self.ensurePsbWrap(elem_ty);
    const sptr = self.allocId();
    self.emitInst(&self.body, Op.convert_u_to_ptr, &.{ w.ptr_struct_ty, sptr, addr_u64 });
    const c0 = self.constI32(0);
    const fptr = self.allocId();
    self.emitInst(&self.body, Op.access_chain, &.{ w.ptr_elem_ty, fptr, sptr, c0 });
    self.emitInst(&self.body, Op.store, &.{ fptr, val, MemoryOperands.aligned | MemoryOperands.non_private_pointer, alignment });
}

pub fn loadU8(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeU8(), addr_u64, 1);
}

pub fn storeU8(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeU8(), addr_u64, val, 1);
}

pub fn loadU16(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeU16(), addr_u64, 2);
}

pub fn storeU16(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeU16(), addr_u64, val, 2);
}

pub fn loadF16(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeF16(), addr_u64, 2);
}

pub fn storeF16(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeF16(), addr_u64, val, 2);
}

pub fn loadU32(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeU32(), addr_u64, 4);
}

pub fn storeU32(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeU32(), addr_u64, val, 4);
}

pub fn loadI32(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeI32(), addr_u64, 4);
}

pub fn storeI32(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeI32(), addr_u64, val, 4);
}

pub fn loadF32(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeF32(), addr_u64, 4);
}

pub fn storeF32(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeF32(), addr_u64, val, 4);
}

pub fn atomicFAddF32(self: *Builder, addr_u64: u32, val_f32: u32) void {
    self.addCap(Cap.atomic_float32_add_ext);
    self.addCap(Cap.vulkan_memory_model_device_scope);
    self.addExt("SPV_EXT_shader_atomic_float_add");
    const tf32 = self.typeF32();
    const w = self.ensurePsbWrap(tf32);
    const sptr = self.allocId();
    self.emitInst(&self.body, Op.convert_u_to_ptr, &.{ w.ptr_struct_ty, sptr, addr_u64 });
    const c0 = self.constI32(0);
    const fptr = self.allocId();
    self.emitInst(&self.body, Op.access_chain, &.{ w.ptr_elem_ty, fptr, sptr, c0 });
    const res = self.allocId();
    const scope = self.constU32(Scope.device);
    const sem = self.constU32(MemorySemantics.none);
    self.emitInst(&self.body, Op.atomic_f_add_ext, &.{ tf32, res, fptr, scope, sem, val_f32 });
}

pub fn loadU64(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeU64(), addr_u64, 8);
}

pub fn storeU64(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeU64(), addr_u64, val, 8);
}

pub fn loadV2U32(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeV2U32(), addr_u64, 8);
}

pub fn storeV2U32(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeV2U32(), addr_u64, val, 8);
}

pub fn loadV2F32(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeV2F32(), addr_u64, 8);
}

pub fn storeV2F32(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeV2F32(), addr_u64, val, 8);
}

pub fn loadV4U32(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeV4U32(), addr_u64, 16);
}

pub fn storeV4U32(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeV4U32(), addr_u64, val, 16);
}

pub fn loadV4F32(self: *Builder, addr_u64: u32) u32 {
    return self.loadPsb(self.typeV4F32(), addr_u64, 16);
}

pub fn storeV4F32(self: *Builder, addr_u64: u32, val: u32) void {
    self.storePsb(self.typeV4F32(), addr_u64, val, 16);
}

pub fn loadV4U32A(self: *Builder, addr_u64: u32, alignment: u32) u32 {
    return self.loadPsb(self.typeV4U32(), addr_u64, alignment);
}

pub fn loadV4F32A(self: *Builder, addr_u64: u32, alignment: u32) u32 {
    return self.loadPsb(self.typeV4F32(), addr_u64, alignment);
}

pub fn storeV4F32A(self: *Builder, addr_u64: u32, val: u32, alignment: u32) void {
    self.storePsb(self.typeV4F32(), addr_u64, val, alignment);
}

pub fn loadF16AsF32(self: *Builder, addr_u64: u32) u32 {
    return self.fConvert(self.typeF32(), self.loadF16(addr_u64));
}

pub fn loadBf16AsF32(self: *Builder, addr_u64: u32) u32 {
    return self.bf16ToF32(self.loadU16(addr_u64));
}

pub fn storeF32AsF16(self: *Builder, addr_u64: u32, val_f32: u32) void {
    self.storeF16(addr_u64, self.fConvert(self.typeF16(), val_f32));
}

pub fn storeF32AsBf16(self: *Builder, addr_u64: u32, val_f32: u32) void {
    self.storeU16(addr_u64, self.f32ToBf16(val_f32));
}

pub fn bf16ToF32(self: *Builder, u16_id: u32) u32 {
    const u = self.uConvert(self.typeU32(), u16_id);
    const s = self.shl(self.typeU32(), u, self.constU32(16));
    return self.bitcast(self.typeF32(), s);
}

pub fn bf16FromU32Lo(self: *Builder, u32_id: u32) u32 {
    const s = self.shl(self.typeU32(), u32_id, self.constU32(16));
    return self.bitcast(self.typeF32(), s);
}

pub fn bf16FromU32Hi(self: *Builder, u32_id: u32) u32 {
    const m = self.bitAnd(self.typeU32(), u32_id, self.constU32(0xFFFF0000));
    return self.bitcast(self.typeF32(), m);
}

pub fn f32ToBf16(self: *Builder, f32_id: u32) u32 {
    const tu32 = self.typeU32();
    const bits = self.bitcast(tu32, f32_id);
    const shifted_lsb = self.shrU(tu32, bits, self.constU32(16));
    const lsb = self.bitAnd(tu32, shifted_lsb, self.constU32(1));
    const bias = self.iadd(tu32, self.constU32(0x7FFF), lsb);
    const rounded = self.iadd(tu32, bits, bias);
    const hi = self.shrU(tu32, rounded, self.constU32(16));
    return self.uConvert(self.typeU16(), hi);
}

pub fn unpackF16Pair(self: *Builder, u32_id: u32) u32 {
    return self.extInst(self.typeV2F32(), Glsl.unpack_half_2x16, &.{u32_id});
}

pub fn packF16Pair(self: *Builder, v2f32_id: u32) u32 {
    return self.extInst(self.typeU32(), Glsl.pack_half_2x16, &.{v2f32_id});
}

pub fn u32ToU64(self: *Builder, v_u32: u32) u32 {
    return self.uConvert(self.typeU64(), v_u32);
}

pub fn u64ToU32(self: *Builder, v_u64: u32) u32 {
    return self.uConvert(self.typeU32(), v_u64);
}

pub fn addU64(self: *Builder, a_u64: u32, b_u64: u32) u32 {
    return self.iadd(self.typeU64(), a_u64, b_u64);
}

pub fn subU64(self: *Builder, a_u64: u32, b_u64: u32) u32 {
    return self.isub(self.typeU64(), a_u64, b_u64);
}

pub fn mulU64(self: *Builder, a_u64: u32, b_u64: u32) u32 {
    return self.imul(self.typeU64(), a_u64, b_u64);
}

pub fn shlU64(self: *Builder, a_u64: u32, shift: u32) u32 {
    return self.shl(self.typeU64(), a_u64, self.constU64(shift));
}

pub fn addrOff(self: *Builder, base_u64: u32, byte_off_u64: u32) u32 {
    return self.addU64(base_u64, byte_off_u64);
}

pub fn addrOffU32(self: *Builder, base_u64: u32, byte_off_u32: u32) u32 {
    return self.addU64(base_u64, self.u32ToU64(byte_off_u32));
}

pub fn addrElem(self: *Builder, base_u64: u32, elem_idx_u32: u32, elem_shift: u32) u32 {
    const idx64 = self.u32ToU64(elem_idx_u32);
    const off = if (elem_shift == 0) idx64 else self.shlU64(idx64, elem_shift);
    return self.addU64(base_u64, off);
}

pub fn addrU8(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
    return self.addrElem(base_u64, idx_u32, 0);
}

pub fn addrU16(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
    return self.addrElem(base_u64, idx_u32, 1);
}

pub fn addrF16(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
    return self.addrElem(base_u64, idx_u32, 1);
}

pub fn addrU32(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
    return self.addrElem(base_u64, idx_u32, 2);
}

pub fn addrF32(self: *Builder, base_u64: u32, idx_u32: u32) u32 {
    return self.addrElem(base_u64, idx_u32, 2);
}

pub fn addrV4(self: *Builder, base_u64: u32, vec_idx_u32: u32) u32 {
    return self.addrElem(base_u64, vec_idx_u32, 4);
}

pub fn addr2D(self: *Builder, base_u64: u32, row_u32: u32, stride_u32: u32, col_u32: u32, elem_shift: u32) u32 {
    const r64 = self.u32ToU64(row_u32);
    const s64 = self.u32ToU64(stride_u32);
    const c64 = self.u32ToU64(col_u32);
    const elem_idx = self.addU64(self.mulU64(r64, s64), c64);
    const off = if (elem_shift == 0) elem_idx else self.shlU64(elem_idx, elem_shift);
    return self.addU64(base_u64, off);
}

pub fn declareWorkgroupArray(self: *Builder, elem_ty: u32, count: u32) u32 {
    const arr_ty = self.typeArray(elem_ty, count);
    const ptr_arr = self.typePointer(StorageClass.workgroup, arr_ty);
    const var_id = self.allocId();
    self.emitInst(&self.types_globals, Op.variable, &.{ ptr_arr, var_id, StorageClass.workgroup });
    self.addInterface(var_id);
    self.wg_elem_types.put(self.a, var_id, elem_ty) catch {
        self.oom = true;
    };
    return var_id;
}

pub fn workgroupElemPtr(self: *Builder, arr_var: u32, idx_u32: u32) u32 {
    const elem_ty = self.wg_elem_types.get(arr_var) orelse self.typeF32();
    const ptr_elem = self.typePointer(StorageClass.workgroup, elem_ty);
    const ptr = self.allocId();
    self.emitInst(&self.body, Op.access_chain, &.{ ptr_elem, ptr, arr_var, idx_u32 });
    return ptr;
}

pub fn loadWorkgroup(self: *Builder, arr_var: u32, idx_u32: u32) u32 {
    const elem_ty = self.wg_elem_types.get(arr_var) orelse self.typeF32();
    const ptr = self.workgroupElemPtr(arr_var, idx_u32);
    const val = self.allocId();
    self.emitInst(&self.body, Op.load, &.{ elem_ty, val, ptr, MemoryOperands.non_private_pointer });
    return val;
}

pub fn storeWorkgroup(self: *Builder, arr_var: u32, idx_u32: u32, val: u32) void {
    const ptr = self.workgroupElemPtr(arr_var, idx_u32);
    self.emitInst(&self.body, Op.store, &.{ ptr, val, MemoryOperands.non_private_pointer });
}

pub fn atomicAddWorkgroup(self: *Builder, arr_var: u32, idx_u32: u32, val_u32: u32) u32 {
    const ptr = self.workgroupElemPtr(arr_var, idx_u32);
    const res = self.allocId();
    const sc = self.constU32(Scope.workgroup);
    const sem = self.constU32(MemorySemantics.none);
    self.emitInst(&self.body, Op.atomic_i_add, &.{ self.typeU32(), res, ptr, sc, sem, val_u32 });
    return res;
}

pub fn workgroupBarrier(self: *Builder) void {
    const sc_wg = self.constU32(Scope.workgroup);
    const sem = self.constU32(MemorySemantics.acquire_release | MemorySemantics.workgroup_memory);
    self.emitInst(&self.body, Op.control_barrier, &.{ sc_wg, sc_wg, sem });
}

pub fn subgroupBarrier(self: *Builder) void {
    self.addCap(Cap.group_non_uniform);
    const sc_sg = self.constU32(Scope.subgroup);
    const sem = self.constU32(MemorySemantics.acquire_release | MemorySemantics.workgroup_memory);
    self.emitInst(&self.body, Op.control_barrier, &.{ sc_sg, sc_sg, sem });
}

pub fn declVar(self: *Builder, ty: u32) u32 {
    const ptr_ty = self.typePointer(StorageClass.function, ty);
    const var_id = self.allocId();
    self.emitInst(&self.entry_vars, Op.variable, &.{ ptr_ty, var_id, StorageClass.function });
    return var_id;
}

pub fn declVarInit(self: *Builder, ty: u32, init_val: u32) u32 {
    const v = self.declVar(ty);
    self.storeVar(v, init_val);
    return v;
}

pub fn loadVar(self: *Builder, var_id: u32, ty: u32) u32 {
    const val = self.allocId();
    self.emitInst(&self.body, Op.load, &.{ ty, val, var_id });
    return val;
}

test "psbArrayElemPtr emits 8-bit storage capability and extension for u8 runtime arrays" {
    const std = @import("std");
    var b = Builder.init(std.testing.allocator, 64, 1, 1);
    defer b.deinit();

    const u8_ty = b.typeU8();
    const base = b.loadSlot(0);
    const idx = b.globalIdX();
    _ = b.psbArrayElemPtr(u8_ty, 1, base, idx);

    try std.testing.expect(std.mem.indexOfScalar(u32, b.caps.items, Cap.storage_buffer_8bit_access) != null);
    var has_ext = false;
    for (b.exts.items) |ext| {
        if (std.mem.eql(u8, ext, "SPV_KHR_8bit_storage")) has_ext = true;
    }
    try std.testing.expect(has_ext);

    const words = try b.finish();
    defer std.testing.allocator.free(words);
    try module_owner.validateModule(words);
}
