//! spv implementation.
const std = @import("std");
const module_owner = @import("spv.zig");
const AddressingModel = module_owner.AddressingModel;
const Builder = module_owner.Builder;
const Cap = module_owner.Cap;
const ExecutionMode = module_owner.ExecutionMode;
const ExecutionModel = module_owner.ExecutionModel;
const MAGIC = module_owner.MAGIC;
const MemoryModel = module_owner.MemoryModel;
const Op = module_owner.Op;
pub fn init(a: std.mem.Allocator, lx: u32, ly: u32, lz: u32) Builder {
    var b = Builder{
        .a = a,
        .local_size = .{ lx, ly, lz },
    };
    b.glsl_ext_id = b.allocId();
    b.main_fn_id = b.allocId();
    b.entry_lbl_id = b.allocId();
    b.addCap(Cap.shader);
    b.addCap(Cap.int64);
    b.addCap(Cap.vulkan_memory_model);
    b.addCap(Cap.physical_storage_buffer_addresses);
    b.addExt("SPV_KHR_physical_storage_buffer");
    b.addExt("SPV_KHR_vulkan_memory_model");
    return b;
}

pub fn deinit(self: *Builder) void {
    self.caps.deinit(self.a);
    self.exts.deinit(self.a);
    self.entry_interface.deinit(self.a);
    self.annotations.deinit(self.a);
    self.types_globals.deinit(self.a);
    self.entry_vars.deinit(self.a);
    self.body.deinit(self.a);
    self.vec_types.deinit(self.a);
    self.arr_types.deinit(self.a);
    self.ptr_types.deinit(self.a);
    self.const_map.deinit(self.a);
    self.const_null_map.deinit(self.a);
    self.builtin_vars.deinit(self.a);
    self.psb_wraps.deinit(self.a);
    self.psb_arr_wraps.deinit(self.a);
    self.wg_elem_types.deinit(self.a);
    self.coop_mat_types.deinit(self.a);
    self.coop_mat_elem.deinit(self.a);
}

pub fn allocId(self: *Builder) u32 {
    const id = self.next_id;
    self.next_id += 1;
    return id;
}

pub fn addCap(self: *Builder, cap: u32) void {
    for (self.caps.items) |c| {
        if (c == cap) return;
    }
    self.caps.append(self.a, cap) catch {
        self.oom = true;
    };
}

pub fn addExt(self: *Builder, ext: []const u8) void {
    for (self.exts.items) |e| {
        if (std.mem.eql(u8, e, ext)) return;
    }
    self.exts.append(self.a, ext) catch {
        self.oom = true;
    };
}

pub fn addInterface(self: *Builder, var_id: u32) void {
    for (self.entry_interface.items) |v| {
        if (v == var_id) return;
    }
    self.entry_interface.append(self.a, var_id) catch {
        self.oom = true;
    };
}

pub fn emitInst(self: *Builder, list: *std.ArrayList(u32), op: u16, ops: []const u32) void {
    if (self.oom) return;
    if (ops.len >= std.math.maxInt(u16)) {
        self.oom = true;
        return;
    }
    const wc: u32 = @intCast(1 + ops.len);
    list.ensureUnusedCapacity(self.a, wc) catch {
        self.oom = true;
        return;
    };
    list.appendAssumeCapacity((wc << 16) | @as(u32, op));
    list.appendSliceAssumeCapacity(ops);
}

/// Emit one instruction from two operand runs without staging them in a
/// fixed-size stack buffer. The SPIR-V word count is checked before any word
/// is written, and allocation failure is reported through `oom`.
pub fn emitInstSplit(self: *Builder, list: *std.ArrayList(u32), op: u16, prefix: []const u32, suffix: []const u32) void {
    if (self.oom) return;
    const operands = std.math.add(usize, prefix.len, suffix.len) catch {
        self.oom = true;
        return;
    };
    if (operands >= std.math.maxInt(u16)) {
        self.oom = true;
        return;
    }
    const wc: u32 = @intCast(1 + operands);
    list.ensureUnusedCapacity(self.a, wc) catch {
        self.oom = true;
        return;
    };
    list.appendAssumeCapacity((wc << 16) | @as(u32, op));
    list.appendSliceAssumeCapacity(prefix);
    list.appendSliceAssumeCapacity(suffix);
}

pub fn emitInstStr(list: *std.ArrayList(u32), a: std.mem.Allocator, op: u16, prefix: []const u32, str: []const u8, suffix: []const u32) !void {
    const str_words = (str.len / 4) + 1;
    const total_prefix = std.math.add(usize, 1, prefix.len) catch return error.InstructionTooLong;
    const total_body = std.math.add(usize, total_prefix, str_words) catch return error.InstructionTooLong;
    const total_words = std.math.add(usize, total_body, suffix.len) catch return error.InstructionTooLong;
    if (total_words > std.math.maxInt(u16)) return error.InstructionTooLong;
    const wc: u32 = @intCast(total_words);
    try list.ensureUnusedCapacity(a, total_words);
    list.appendAssumeCapacity((wc << 16) | @as(u32, op));
    list.appendSliceAssumeCapacity(prefix);
    var w_idx: usize = 0;
    while (w_idx < str_words) : (w_idx += 1) {
        var word: u32 = 0;
        var byte_i: usize = 0;
        while (byte_i < 4) : (byte_i += 1) {
            const pos = w_idx * 4 + byte_i;
            const ch: u32 = if (pos < str.len) str[pos] else 0;
            word |= ch << @intCast(byte_i * 8);
        }
        list.appendAssumeCapacity(word);
    }
    list.appendSliceAssumeCapacity(suffix);
}

pub fn decorate(self: *Builder, target: u32, dec: u32, extra: []const u32) void {
    self.emitInstSplit(&self.annotations, Op.decorate, &.{ target, dec }, extra);
}

pub fn memberDecorate(self: *Builder, struct_ty: u32, member: u32, dec: u32, extra: []const u32) void {
    self.emitInstSplit(&self.annotations, Op.member_decorate, &.{ struct_ty, member, dec }, extra);
}

pub fn finish(self: *Builder) ![]u32 {
    if (self.oom) return error.OutOfMemory;
    const tv = self.typeVoid();
    const tfn = self.typeFunctionVoid();
    if (!self.block_terminated) self.ret();
    if (self.oom) return error.OutOfMemory;
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(self.a);
    try out.appendSlice(self.a, &.{ MAGIC, self.version, 0, self.next_id, 0 });
    for (self.caps.items) |cap| {
        try out.appendSlice(self.a, &.{ (2 << 16) | @as(u32, Op.capability), cap });
    }
    for (self.exts.items) |ext| {
        try emitInstStr(&out, self.a, Op.extension, &.{}, ext, &.{});
    }
    try emitInstStr(&out, self.a, Op.ext_inst_import, &.{self.glsl_ext_id}, "GLSL.std.450", &.{});
    try out.appendSlice(self.a, &.{
        (3 << 16) | @as(u32, Op.memory_model),
        AddressingModel.physical_storage_buffer_64,
        MemoryModel.vulkan,
    });
    try emitInstStr(&out, self.a, Op.entry_point, &.{ ExecutionModel.gl_compute, self.main_fn_id }, "main", self.entry_interface.items);
    try out.appendSlice(self.a, &.{
        (6 << 16) | @as(u32, Op.execution_mode),
        self.main_fn_id,
        ExecutionMode.local_size,
        self.local_size[0],
        self.local_size[1],
        self.local_size[2],
    });
    try out.appendSlice(self.a, self.annotations.items);
    try out.appendSlice(self.a, self.types_globals.items);
    try out.appendSlice(self.a, &.{
        (5 << 16) | @as(u32, Op.function),
        tv,
        self.main_fn_id,
        0,
        tfn,
    });
    try out.appendSlice(self.a, &.{ (2 << 16) | @as(u32, Op.label), self.entry_lbl_id });
    try out.appendSlice(self.a, self.entry_vars.items);
    try out.appendSlice(self.a, self.body.items);
    try out.append(self.a, (1 << 16) | @as(u32, Op.function_end));
    return out.toOwnedSlice(self.a);
}

test "spv emitInst and emitInstStr reject u16 word-count overflow and partial OOM writes" {
    const a = std.testing.allocator;
    const big_suffix = try a.alloc(u32, std.math.maxInt(u16) - 1);
    defer a.free(big_suffix);
    @memset(big_suffix, 1);

    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(a);
    try std.testing.expectError(
        error.InstructionTooLong,
        emitInstStr(&list, a, Op.entry_point, &.{}, "", big_suffix),
    );
    try std.testing.expectEqual(@as(usize, 0), list.items.len);

    var failing = std.testing.FailingAllocator.init(a, .{});
    var partial: std.ArrayList(u32) = .empty;
    defer partial.deinit(failing.allocator());
    try partial.ensureTotalCapacityPrecise(failing.allocator(), 1);
    failing.fail_index = failing.alloc_index;
    failing.resize_fail_index = failing.resize_index;
    try std.testing.expectError(
        error.OutOfMemory,
        emitInstStr(&partial, failing.allocator(), Op.extension, &.{}, "SPV_KHR_storage_buffer_storage_class", &.{}),
    );
    try std.testing.expectEqual(@as(usize, 0), partial.items.len);

    var b = Builder.init(a, 1, 1, 1);
    defer b.deinit();
    const too_many_ops = try a.alloc(u32, std.math.maxInt(u16));
    defer a.free(too_many_ops);
    @memset(too_many_ops, 0);
    b.emitInst(&b.body, Op.nop, too_many_ops);
    try std.testing.expect(b.oom);
    try std.testing.expectEqual(@as(usize, 0), b.body.items.len);
}
