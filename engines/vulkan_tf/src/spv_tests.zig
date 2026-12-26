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

test "spv decorate and memberDecorate emit arbitrary operand runs without a staging cap" {
    const a = std.testing.allocator;
    var extra_buf: [8]u32 = undefined;
    for (&extra_buf, 0..) |*w, i| w.* = 0x100 + @as(u32, @intCast(i));

    var b = Builder.init(a, 1, 1, 1);
    defer b.deinit();

    const len_count = extra_buf.len + 1;
    for (0..len_count) |n| b.decorate(42, 7, extra_buf[0..n]);
    for (0..len_count) |n| b.memberDecorate(43, 1, 8, extra_buf[0..n]);

    const words = b.annotations.items;
    var pos: usize = 0;
    for (0..len_count) |n| {
        try std.testing.expect(pos + 3 + n <= words.len);
        try std.testing.expectEqual(@as(u16, @intCast(3 + n)), @as(u16, @truncate(words[pos] >> 16)));
        try std.testing.expectEqual(Op.decorate, @as(u16, @truncate(words[pos])));
        try std.testing.expectEqual(@as(u32, 42), words[pos + 1]);
        try std.testing.expectEqual(@as(u32, 7), words[pos + 2]);
        try std.testing.expectEqualSlices(u32, extra_buf[0..n], words[pos + 3 .. pos + 3 + n]);
        pos += 3 + n;
    }
    for (0..len_count) |n| {
        try std.testing.expect(pos + 3 + n <= words.len);
        try std.testing.expectEqual(@as(u16, @intCast(4 + n)), @as(u16, @truncate(words[pos] >> 16)));
        try std.testing.expectEqual(Op.member_decorate, @as(u16, @truncate(words[pos])));
        try std.testing.expectEqual(@as(u32, 43), words[pos + 1]);
        try std.testing.expectEqual(@as(u32, 1), words[pos + 2]);
        try std.testing.expectEqual(@as(u32, 8), words[pos + 3]);
        try std.testing.expectEqualSlices(u32, extra_buf[0..n], words[pos + 4 .. pos + 4 + n]);
        pos += 4 + n;
    }
    try std.testing.expectEqual(words.len, pos);
}

test "spv decorate and memberDecorate refuse operand runs past the u16 word count" {
    const a = std.testing.allocator;
    const too_many = try a.alloc(u32, std.math.maxInt(u16));
    defer a.free(too_many);
    @memset(too_many, 0);

    var b = Builder.init(a, 1, 1, 1);
    defer b.deinit();
    b.decorate(1, 2, too_many);
    try std.testing.expect(b.oom);
    try std.testing.expectEqual(@as(usize, 0), b.annotations.items.len);
    try std.testing.expectError(error.OutOfMemory, b.finish());

    var c = Builder.init(a, 1, 1, 1);
    defer c.deinit();
    c.memberDecorate(1, 0, 2, too_many);
    try std.testing.expect(c.oom);
    try std.testing.expectEqual(@as(usize, 0), c.annotations.items.len);

    var d = Builder.init(a, 1, 1, 1);
    defer d.deinit();
    _ = d.extInst(1, 2, too_many);
    try std.testing.expect(d.oom);
    try std.testing.expectEqual(@as(usize, 0), d.body.items.len);
}

test "spv extInst and composite helpers emit operand runs past their old staging caps" {
    const a = std.testing.allocator;
    var b = Builder.init(a, 1, 1, 1);
    defer b.deinit();

    const args = [_]u32{ 11, 12, 13, 14, 15, 16, 17 };
    const ext_id = b.extInst(21, 22, &args);
    try std.testing.expectEqual(@as(usize, 12), b.body.items.len);
    try std.testing.expectEqual(@as(u16, 12), @as(u16, @truncate(b.body.items[0] >> 16)));
    try std.testing.expectEqual(Op.ext_inst, @as(u16, @truncate(b.body.items[0])));
    try std.testing.expectEqualSlices(u32, &.{ 21, ext_id, b.glsl_ext_id, 22 }, b.body.items[1..5]);
    try std.testing.expectEqualSlices(u32, &args, b.body.items[5..12]);

    const elems = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const cc_id = b.compositeConstruct(31, &elems);
    const cc = b.body.items[12..];
    try std.testing.expectEqual(@as(usize, 20), cc.len);
    try std.testing.expectEqual(@as(u16, 20), @as(u16, @truncate(cc[0] >> 16)));
    try std.testing.expectEqual(Op.composite_construct, @as(u16, @truncate(cc[0])));
    try std.testing.expectEqualSlices(u32, &.{ 31, cc_id }, cc[1..3]);
    try std.testing.expectEqualSlices(u32, &elems, cc[3..20]);

    const k_id = b.constComposite(32, &elems);
    const kg = b.types_globals.items;
    try std.testing.expectEqual(@as(usize, 20), kg.len);
    try std.testing.expectEqual(@as(u16, 20), @as(u16, @truncate(kg[0] >> 16)));
    try std.testing.expectEqual(Op.constant_composite, @as(u16, @truncate(kg[0])));
    try std.testing.expectEqualSlices(u32, &.{ 32, k_id }, kg[1..3]);
    try std.testing.expectEqualSlices(u32, &elems, kg[3..20]);
}
