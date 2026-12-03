//! spv implementation.
const std = @import("std");
const module_owner = @import("spv.zig");
const Builder = module_owner.Builder;
const Cap = module_owner.Cap;
const CoopMatLayout = module_owner.CoopMatLayout;
const CoopMatOperands = module_owner.CoopMatOperands;
const CoopMatUse = module_owner.CoopMatUse;
const MemoryOperands = module_owner.MemoryOperands;
const Op = module_owner.Op;
const Scope = module_owner.Scope;
const validateModule = module_owner.validateModule;
test "spv builder basic copy and control flow" {
    const a = std.testing.allocator;
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();
    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const n = b.loadSlotU32Lo(2);
    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, n));
    b.ret();
    b.ifEnd(oob);
    const acc_v = b.declVarInit(b.typeF32(), b.constF32(0.0));
    const lp = b.loopBegin();
    const cur = b.loadVar(acc_v, b.typeF32());
    b.loopCond(lp, b.fLt(cur, b.constF32(1.0)));
    const val = b.loadF32(b.addrF32(src, gid));
    b.storeVar(acc_v, b.fadd(cur, b.fMax(val, b.constF32(1.0))));
    b.loopContinue(lp);
    b.loopEnd(lp);
    b.storeF32(b.addrF32(dst, gid), b.loadVar(acc_v, b.typeF32()));
    const words = try b.finish();
    defer a.free(words);
    try validateModule(words);
}

test "spv builder coopmat and workgroup lds" {
    const a = std.testing.allocator;
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const lds_a = b.declareWorkgroupArray(b.typeF16(), 64 * 24);
    const mat_a_ty = b.typeCoopMat(b.typeF16(), Scope.subgroup, 16, 16, CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(b.typeF16(), Scope.subgroup, 16, 16, CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(b.typeF32(), Scope.subgroup, 16, 16, CoopMatUse.accumulator);
    const acc = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    b.storeWorkgroup(lds_a, b.localIdX(), b.constF16(1.0));
    b.workgroupBarrier();
    const ptr = b.workgroupElemPtr(lds_a, b.constU32(0));
    const ma = b.coopMatLoad(mat_a_ty, ptr, b.constU32(24), CoopMatLayout.row_major);
    const mb = b.coopMatLoad(mat_b_ty, ptr, b.constU32(24), CoopMatLayout.row_major);
    const mc = b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc, mat_c_ty), CoopMatOperands.none);
    b.storeVar(acc, mc);
    const words = try b.finish();
    defer a.free(words);
    try validateModule(words);
}

test "spv builder atomicFAddF32 and subgroupBarrier" {
    const a = std.testing.allocator;
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    const dst = b.loadSlot(0);
    const gid = b.globalIdX();
    const lid = b.localIdX();
    const lds = b.declareWorkgroupArray(b.typeF32(), 32);
    b.storeWorkgroup(lds, lid, b.constF32(1.5));
    b.subgroupBarrier();
    const v = b.loadWorkgroup(lds, lid);
    b.atomicFAddF32(b.addrF32(dst, gid), v);
    const words = try b.finish();
    defer a.free(words);
    try validateModule(words);
    var saw_atomic_cap = false;
    var saw_dev_scope_cap = false;
    var saw_atomic_op = false;
    var saw_barrier_op = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (op == Op.capability and wc == 2) {
            if (words[pos + 1] == Cap.atomic_float32_add_ext) saw_atomic_cap = true;
            if (words[pos + 1] == Cap.vulkan_memory_model_device_scope) saw_dev_scope_cap = true;
        } else if (op == Op.atomic_f_add_ext) {
            saw_atomic_op = true;
        } else if (op == Op.control_barrier) {
            saw_barrier_op = true;
        }
        pos += wc;
    }
    try std.testing.expect(saw_atomic_cap);
    try std.testing.expect(saw_dev_scope_cap);
    try std.testing.expect(saw_atomic_op);
    try std.testing.expect(saw_barrier_op);
}

test "spv builder emits NonPrivatePointer on PSB, workgroup, and native bf16 coopMat" {
    const a = std.testing.allocator;
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tbf16 = b.typeBf16();
    const tf32 = b.typeF32();
    const sh_a = b.declareWorkgroupArray(tbf16, 16 * 16);
    const sh_c = b.declareWorkgroupArray(tf32, 16 * 16);
    const mat_a = b.typeCoopMat(tbf16, Scope.subgroup, 16, 16, CoopMatUse.matrix_a);
    const mat_b = b.typeCoopMat(tbf16, Scope.subgroup, 16, 16, CoopMatUse.matrix_b);
    const mat_c = b.typeCoopMat(tf32, Scope.subgroup, 16, 16, CoopMatUse.accumulator);
    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const lid = b.localIdX();
    const raw = b.loadU16(b.addrU16(src, lid));
    b.storeWorkgroup(sh_a, lid, b.bitcast(tbf16, raw));
    b.workgroupBarrier();
    const ptr_a = b.workgroupElemPtr(sh_a, b.constU32(0));
    const ptr_c = b.workgroupElemPtr(sh_c, b.constU32(0));
    const ma = b.coopMatLoad(mat_a, ptr_a, b.constU32(16), CoopMatLayout.row_major);
    const mb = b.coopMatLoad(mat_b, ptr_a, b.constU32(16), CoopMatLayout.col_major);
    const mc = b.coopMatMulAdd(mat_c, ma, mb, b.coopMatConstantZero(mat_c), CoopMatOperands.none);
    b.coopMatStore(ptr_c, mc, b.constU32(16), CoopMatLayout.row_major);
    b.workgroupBarrier();
    b.storeF32(b.addrF32(dst, lid), b.loadWorkgroup(sh_c, lid));
    const words = try b.finish();
    defer a.free(words);
    try validateModule(words);
    var saw_bf16_type = false;
    var saw_bf16_cm = false;
    var coop_loads: u32 = 0;
    var coop_stores: u32 = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos]);
        if (op == Op.capability and wc >= 2) {
            if (words[pos + 1] == Cap.bfloat16_type_khr) saw_bf16_type = true;
            if (words[pos + 1] == Cap.bfloat16_coop_mat_khr) saw_bf16_cm = true;
        } else if (op == Op.coop_mat_load_khr) {
            coop_loads += 1;
            try std.testing.expect(wc >= 7);
            try std.testing.expect((words[pos + 6] & MemoryOperands.non_private_pointer) != 0);
        } else if (op == Op.coop_mat_store_khr) {
            coop_stores += 1;
            try std.testing.expect(wc >= 6);
            try std.testing.expect((words[pos + 5] & MemoryOperands.non_private_pointer) != 0);
        }
        pos += wc;
    }
    try std.testing.expect(saw_bf16_type);
    try std.testing.expect(saw_bf16_cm);
    try std.testing.expectEqual(@as(u32, 2), coop_loads);
    try std.testing.expectEqual(@as(u32, 1), coop_stores);
}
