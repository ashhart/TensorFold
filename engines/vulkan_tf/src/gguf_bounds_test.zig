//! Host regression tests for GGUF parser bounds, duplicate-key safety, OOM cleanup, and nested arrays.
const std = @import("std");
const gguf = @import("gguf.zig");
const config_gguf = @import("config_gguf.zig");
const tokenizer = @import("tokenizer.zig");

const Writer = struct {
    a: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    fn deinit(self: *Writer) void {
        self.buf.deinit(self.a);
    }

    fn writeBytes(self: *Writer, bytes: []const u8) !void {
        try self.buf.appendSlice(self.a, bytes);
    }

    fn writeInt(self: *Writer, comptime T: type, val: T) !void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, val, .little);
        try self.buf.appendSlice(self.a, &b);
    }

    fn writeStr(self: *Writer, s: []const u8) !void {
        try self.writeInt(u64, s.len);
        try self.buf.appendSlice(self.a, s);
    }

    fn alignTo(self: *Writer, alignment: usize) !void {
        while (self.buf.items.len % alignment != 0) try self.buf.append(self.a, 0);
    }
};

fn writeTempGguf(tmp: *std.testing.TmpDir, a: std.mem.Allocator, name: []const u8, data: []const u8) ![]u8 {
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = name, .data = data });
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    return std.fs.path.join(a, &.{ dir, name });
}

test "GGUF duplicate metadata keys do not use-after-free, double-free, or leak" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var w = Writer{ .a = a };
    defer w.deinit();
    try w.writeBytes("GGUF");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 0);
    try w.writeInt(u64, 3);
    // Duplicate string key and duplicate u32 key.
    try w.writeStr("general.name");
    try w.writeInt(u32, 8);
    try w.writeStr("first_name_value");
    try w.writeStr("general.name");
    try w.writeInt(u32, 8);
    try w.writeStr("second_name_value");
    try w.writeStr("general.architecture");
    try w.writeInt(u32, 8);
    try w.writeStr("llama");
    try w.alignTo(32);

    const path = try writeTempGguf(&tmp, a, "dup_meta.gguf", w.buf.items);
    defer a.free(path);

    var gf = try gguf.GgufFile.open(a, path);
    defer gf.close();
    try std.testing.expectEqualStrings("second_name_value", gf.getString("general.name").?);
    try std.testing.expectEqualStrings("llama", gf.getString("general.architecture").?);
}

test "GGUF duplicate tensor names do not use-after-free, double-free, or leak" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var w = Writer{ .a = a };
    defer w.deinit();
    try w.writeBytes("GGUF");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 2);
    try w.writeInt(u64, 0);

    try w.writeStr("blk.0.attn_norm.weight");
    try w.writeInt(u32, 1);
    try w.writeInt(u64, 4);
    try w.writeInt(u32, @backingInt(gguf.GgmlType.f32));
    try w.writeInt(u64, 0);

    try w.writeStr("blk.0.attn_norm.weight");
    try w.writeInt(u32, 1);
    try w.writeInt(u64, 4);
    try w.writeInt(u32, @backingInt(gguf.GgmlType.f32));
    try w.writeInt(u64, 16);

    try w.alignTo(32);
    for (0..32) |_| try w.writeInt(u8, 0);

    const path = try writeTempGguf(&tmp, a, "dup_tensor.gguf", w.buf.items);
    defer a.free(path);

    var gf = try gguf.GgufFile.open(a, path);
    defer gf.close();
    const ti = gf.getTensor("blk.0.attn_norm.weight").?;
    try std.testing.expectEqualStrings("blk.0.attn_norm.weight", ti.name);
    try std.testing.expectEqual(gf.tensor_data_offset + 16, ti.data_offset);
}

test "GGUF open OOM sweep cleans up keys and metadata without leaks" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var w = Writer{ .a = a };
    defer w.deinit();
    try w.writeBytes("GGUF");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 1);
    try w.writeInt(u64, 4);

    try w.writeStr("general.architecture");
    try w.writeInt(u32, 8);
    try w.writeStr("llama");
    try w.writeStr("llama.block_count");
    try w.writeInt(u32, 4);
    try w.writeInt(u32, 2);
    try w.writeStr("test.flags");
    try w.writeInt(u32, 9);
    try w.writeInt(u32, 7);
    try w.writeInt(u64, 2);
    try w.writeInt(u8, 1);
    try w.writeInt(u8, 0);
    try w.writeStr("test.ids");
    try w.writeInt(u32, 9);
    try w.writeInt(u32, 4);
    try w.writeInt(u64, 2);
    try w.writeInt(u32, 10);
    try w.writeInt(u32, 20);

    try w.writeStr("w.0");
    try w.writeInt(u32, 1);
    try w.writeInt(u64, 4);
    try w.writeInt(u32, @backingInt(gguf.GgmlType.f32));
    try w.writeInt(u64, 0);
    try w.alignTo(32);
    for (0..16) |_| try w.writeInt(u8, 0);

    const path = try writeTempGguf(&tmp, a, "oom_sweep.gguf", w.buf.items);
    defer a.free(path);

    var fail_idx: usize = 0;
    var succeeded = false;
    while (fail_idx < 64) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        var gf = gguf.GgufFile.open(fa.allocator(), path) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer gf.close();
        try std.testing.expectEqualStrings("llama", gf.getString("general.architecture").?);
        succeeded = true;
        break;
    }
    try std.testing.expect(succeeded);
}

const CapAllocator = struct {
    backing: std.mem.Allocator,
    max_single_alloc: usize,
    peak_single_alloc: usize = 0,
    rejected_oversize: usize = 0,

    fn allocator(self: *CapAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable = std.mem.Allocator.VTable{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *CapAllocator = @ptrCast(@alignCast(ctx));
        if (len > self.peak_single_alloc) self.peak_single_alloc = len;
        if (len > self.max_single_alloc) {
            self.rejected_oversize += 1;
            return null;
        }
        return self.backing.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *CapAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > self.peak_single_alloc) self.peak_single_alloc = new_len;
        if (new_len > self.max_single_alloc) {
            self.rejected_oversize += 1;
            return false;
        }
        return self.backing.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *CapAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > self.peak_single_alloc) self.peak_single_alloc = new_len;
        if (new_len > self.max_single_alloc) {
            self.rejected_oversize += 1;
            return null;
        }
        return self.backing.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *CapAllocator = @ptrCast(@alignCast(ctx));
        self.backing.rawFree(memory, alignment, ret_addr);
    }
};

test "GGUF rejects excessive array nesting depth and truncated metadata arrays before allocating" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // 24-deep nested array exceeds safe nesting limit and must return InvalidMetadata.
    var deep = Writer{ .a = a };
    defer deep.deinit();
    try deep.writeBytes("GGUF");
    try deep.writeInt(u32, 3);
    try deep.writeInt(u64, 0);
    try deep.writeInt(u64, 1);
    try deep.writeStr("nested.bad");
    try deep.writeInt(u32, 9);
    for (0..24) |_| {
        try deep.writeInt(u32, 9);
        try deep.writeInt(u64, 1);
    }
    try deep.writeInt(u32, 4);
    try deep.writeInt(u64, 0);
    try deep.alignTo(32);

    const deep_path = try writeTempGguf(&tmp, a, "deep_arr.gguf", deep.buf.items);
    defer a.free(deep_path);
    try std.testing.expectError(error.InvalidMetadata, gguf.GgufFile.open(a, deep_path));

    // Truncated u32 array claiming 1_000_000 elements must fail UnexpectedEof without attempting a 4 MiB alloc.
    var trunc_u32 = Writer{ .a = a };
    defer trunc_u32.deinit();
    try trunc_u32.writeBytes("GGUF");
    try trunc_u32.writeInt(u32, 3);
    try trunc_u32.writeInt(u64, 0);
    try trunc_u32.writeInt(u64, 1);
    try trunc_u32.writeStr("trunc.ids");
    try trunc_u32.writeInt(u32, 9);
    try trunc_u32.writeInt(u32, 4);
    try trunc_u32.writeInt(u64, 1_000_000);
    try trunc_u32.writeInt(u32, 7);

    const trunc_u32_path = try writeTempGguf(&tmp, a, "trunc_u32.gguf", trunc_u32.buf.items);
    defer a.free(trunc_u32_path);
    var cap_u32 = CapAllocator{ .backing = a, .max_single_alloc = gguf.HEADER_BUF_BYTES };
    try std.testing.expectError(error.UnexpectedEof, gguf.GgufFile.open(cap_u32.allocator(), trunc_u32_path));
    try std.testing.expectEqual(@as(usize, 0), cap_u32.rejected_oversize);
    try std.testing.expect(cap_u32.peak_single_alloc <= gguf.HEADER_BUF_BYTES);

    // Truncated bool array claiming 500_000 elements must fail UnexpectedEof without attempting a 500 KiB alloc.
    var trunc_bool = Writer{ .a = a };
    defer trunc_bool.deinit();
    try trunc_bool.writeBytes("GGUF");
    try trunc_bool.writeInt(u32, 3);
    try trunc_bool.writeInt(u64, 0);
    try trunc_bool.writeInt(u64, 1);
    try trunc_bool.writeStr("trunc.flags");
    try trunc_bool.writeInt(u32, 9);
    try trunc_bool.writeInt(u32, 7);
    try trunc_bool.writeInt(u64, 500_000);
    try trunc_bool.writeInt(u8, 1);

    const trunc_bool_path = try writeTempGguf(&tmp, a, "trunc_bool.gguf", trunc_bool.buf.items);
    defer a.free(trunc_bool_path);
    var cap_bool = CapAllocator{ .backing = a, .max_single_alloc = gguf.HEADER_BUF_BYTES };
    try std.testing.expectError(error.UnexpectedEof, gguf.GgufFile.open(cap_bool.allocator(), trunc_bool_path));
    try std.testing.expectEqual(@as(usize, 0), cap_bool.rejected_oversize);
    try std.testing.expect(cap_bool.peak_single_alloc <= gguf.HEADER_BUF_BYTES);

    _ = &config_gguf.parse;
    _ = &tokenizer.Tokenizer.loadFromGguf;
}

test "GGUF tensor dimension overflow checks refuse cleanly without panicking" {
    const a = std.testing.allocator;
    const huge = gguf.TensorInfo{
        .name = "huge",
        .n_dims = 2,
        .dims = .{ 256, std.math.maxInt(u64) / 2, 1, 1 },
        .ggml_type = .f32,
        .data_offset = 0,
        .byte_len = 0,
    };
    try std.testing.expect(huge.elemCountChecked() == null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var w = Writer{ .a = a };
    defer w.deinit();
    try w.writeBytes("GGUF");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 0);
    try w.writeInt(u64, 0);
    try w.alignTo(32);
    const path = try writeTempGguf(&tmp, a, "empty.gguf", w.buf.items);
    defer a.free(path);

    var gf = try gguf.GgufFile.open(a, path);
    defer gf.close();
    try std.testing.expectError(error.InvalidTensorSize, gf.readTensorAsF32(a, huge));
    var dst: [0]u8 = .{};
    try std.testing.expectError(error.InvalidShape, gf.packFusedToQk4_256(a, &.{huge}, &dst));
    try std.testing.expectError(error.InvalidShape, gf.packTensorToQk4_256(a, huge, &dst));
}
