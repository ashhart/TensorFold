//! The actual GLM weight-load entry point on a synthetic residual checkpoint, without CUDA execution.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm");
const core = @import("core");
const t = std.testing;

const Fake = struct {
    var live: usize = 0;
    var calls: usize = 0;
    var requests: [16]usize = undefined;
    fn alloc(ptr: *u64, n: usize) callconv(.c) c_int {
        if (calls < requests.len) requests[calls] = n;
        calls += 1;
        const bytes = std.heap.page_allocator.alloc(u8, n + 8) catch return 2;
        std.mem.writeInt(usize, bytes[0..8], n, .little);
        ptr.* = @intFromPtr(bytes.ptr) + 8;
        live += 1;
        return 0;
    }
    fn free(ptr: u64) callconv(.c) c_int {
        const p: [*]u8 = @ptrFromInt(ptr - 8);
        const n = std.mem.readInt(usize, p[0..8], .little);
        std.heap.page_allocator.free(p[0 .. n + 8]);
        live -= 1;
        return 0;
    }
    fn copy(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) c_int {
        const to: [*]u8 = @ptrFromInt(dst);
        const from: [*]const u8 = @ptrCast(src.?);
        @memcpy(to[0..n], from[0..n]);
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn driver() cuda.Driver {
        var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyHtoD_v2 = copy;
        d.api.cuStreamSynchronize = sync;
        return d;
    }
};

const Meta = enum { bf16, f16, f32 };

fn checkpoint(dir: std.Io.Dir, metadata: Meta, bits: usize) !void {
    const a = t.allocator;
    const cols = 256;
    const rows = 512;
    const words = try a.alloc(u32, rows * cols * bits / 32);
    defer a.free(words);
    for (words, 0..) |*w, i| w.* = @as(u32, @intCast(i / (cols * bits / 32) % (if (bits == 4) @as(usize, 13) else 251))) * (if (bits == 4) @as(u32, 0x11111111) else 0x01010101);
    const scales = try a.alloc(u16, rows * cols / 64);
    defer a.free(scales);
    @memset(scales, if (metadata == .f16) 0x3c00 else 0x3f80);
    const scales32 = try a.alloc(u32, scales.len);
    defer a.free(scales32);
    @memset(scales32, 0x3f800000);
    const biases32 = try a.alloc(u32, scales.len);
    defer a.free(biases32);
    @memset(biases32, 0);
    const dtype: []const u8 = switch (metadata) {
        .bf16 => "BF16",
        .f16 => "F16",
        .f32 => "F32",
    };
    const biases = try a.alloc(u16, scales.len);
    defer a.free(biases);
    @memset(biases, 0);
    const norm: [cols]u16 = @splat(0x3f80);
    const Entry = struct { key: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 };
    const entries = [_]Entry{
        .{ .key = "model.language_model.embed_tokens.weight", .dtype = "U32", .shape = &.{ rows, cols * bits / 32 }, .bytes = std.mem.sliceAsBytes(words) },
        .{ .key = "model.language_model.embed_tokens.scales", .dtype = dtype, .shape = &.{ rows, cols / 64 }, .bytes = if (metadata == .f32) std.mem.sliceAsBytes(scales32) else std.mem.sliceAsBytes(scales) },
        .{ .key = "model.language_model.embed_tokens.biases", .dtype = dtype, .shape = &.{ rows, cols / 64 }, .bytes = if (metadata == .f32) std.mem.sliceAsBytes(biases32) else std.mem.sliceAsBytes(biases) },
        .{ .key = "model.language_model.norm.weight", .dtype = "BF16", .shape = &.{cols}, .bytes = std.mem.asBytes(&norm) },
        .{ .key = "lm_head.weight", .dtype = "U32", .shape = &.{ rows, cols * bits / 32 }, .bytes = std.mem.sliceAsBytes(words) },
        .{ .key = "lm_head.scales", .dtype = dtype, .shape = &.{ rows, cols / 64 }, .bytes = if (metadata == .f32) std.mem.sliceAsBytes(scales32) else std.mem.sliceAsBytes(scales) },
        .{ .key = "lm_head.biases", .dtype = dtype, .shape = &.{ rows, cols / 64 }, .bytes = if (metadata == .f32) std.mem.sliceAsBytes(biases32) else std.mem.sliceAsBytes(biases) },
    };
    var header: std.Io.Writer.Allocating = .init(a);
    defer header.deinit();
    try header.writer.writeAll("{");
    var at: usize = 0;
    for (entries, 0..) |e, i| {
        if (i != 0) try header.writer.writeAll(",");
        try header.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.key, e.dtype });
        for (e.shape, 0..) |v, j| {
            if (j != 0) try header.writer.writeAll(",");
            try header.writer.print("{d}", .{v});
        }
        try header.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + e.bytes.len });
        at += e.bytes.len;
    }
    try header.writer.writeAll("}");
    var file: std.Io.Writer.Allocating = .init(a);
    defer file.deinit();
    var length: [8]u8 = undefined;
    std.mem.writeInt(u64, &length, header.written().len, .little);
    try file.writer.writeAll(&length);
    try file.writer.writeAll(header.written());
    for (entries) |e| try file.writer.writeAll(e.bytes);
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = file.written() });
    const config = try std.fmt.allocPrint(a, "{{\"quantization\":{{\"bits\":{d},\"group_size\":64}}}}", .{bits});
    defer a.free(config);
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
    var tables: [cuda.tfq3_format.tables_file_bytes]u8 = @splat(0);
    std.mem.writeInt(u32, tables[0..4], cuda.tfq3_format.magic_tables, .little);
    std.mem.writeInt(u32, tables[4..8], 3, .little);
    try dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
    var expert: [16]u8 = @splat(0);
    std.mem.writeInt(u32, expert[0..4], cuda.tfq3_format.magic_tfpw, .little);
    std.mem.writeInt(u32, expert[4..8], 3, .little);
    std.mem.writeInt(u32, expert[12..16], 1, .little);
    try dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = &expert });
}

test "CUDA TFQ3: TP production weight entry loads each rank's residual head and releases all owners" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    var d = Fake.driver();
    const c: glm.config.Config = .{ .hidden = 256, .vocab = 512 };
    for (std.enums.values(Meta)) |metadata| for ([_]usize{ 4, 8 }) |bits| {
        try checkpoint(tmp.dir, metadata, bits);
        for ([_]usize{ 2, 4 }) |world| for (0..world) |rank| {
            const share = try glm.shard.Share.of(&c, rank, world);
            var w = try glm.weights.load(t.allocator, t.io, &d, .{ .d = &d, .handle = null }, .{ .pack_dense = undefined, .lane = undefined }, path, c, share, &.{}, false);
            try t.expect(w.tfq3 != null);
            try t.expect(w.head == .bf16);
            const actual: [*]const u16 = @ptrFromInt(w.head.bf16);
            for (0..share.vocab.len()) |r| {
                const expected = core.bf16_round.bits(@floatFromInt((share.vocab.lo + r) % (if (bits == 4) @as(usize, 13) else 251)));
                for (0..c.hidden) |col| try t.expectEqual(expected, actual[r * c.hidden + col]);
            }
            w.deinit();
            try t.expectEqual(@as(usize, 0), Fake.live);
        };
    };
}

fn tfq4Checkpoint(dir: std.Io.Dir, bits: u32) !void {
    const fmt = cuda.tfq3_format;
    const tf4 = fmt.tfq4;
    try checkpoint(dir, .bf16, 4);
    try dir.deleteFile(t.io, "pw_v3_tables.bin");
    var tables: [tf4.tables_1024_bytes]u8 = @splat(0);
    var header = std.mem.zeroes(tf4.PwV4Header);
    header.magic = tf4.magic_tables;
    header.version = tf4.format_version;
    header.k_codes = tf4.k_codes_1024;
    header.dim = tf4.dim;
    header.table_kind = tf4.table_kind_true_e8p1024;
    @memcpy(tables[0..@sizeOf(tf4.PwV4Header)], std.mem.asBytes(&header));
    var at: usize = tf4.lut_offset;
    while (at < tf4.lut_offset + tf4.lut_1024_bytes) : (at += 2)
        std.mem.writeInt(u16, tables[at..][0..2], 0x3800, .little);
    _ = try tf4.validatePwV4Tables(&tables);
    try dir.writeFile(t.io, .{ .sub_path = "pw_v4_e8p_tables.bin", .data = &tables });
    const words = fmt.tensorWords(512, 256, bits);
    const scales = fmt.tensorScales(512, 256);
    var h = std.mem.zeroes(fmt.TfpwHeader);
    h.magic = fmt.magic_tfpw;
    h.version = fmt.format_version;
    h.layer_idx = 3;
    h.num_experts = 1;
    h.hidden_size = 256;
    h.moe_inter = 512;
    h.stream_words = 3 * words;
    h.scale_halfs = 3 * scales;
    h.off_meta = @sizeOf(fmt.TfpwHeader);
    h.off_scales = fmt.section_align;
    h.off_weights = 2 * fmt.section_align;
    const bytes = try t.allocator.alloc(u8, @intCast(h.off_weights + h.stream_words * 4));
    defer t.allocator.free(bytes);
    @memset(bytes, 0);
    @memcpy(bytes[0..@sizeOf(fmt.TfpwHeader)], std.mem.asBytes(&h));
    var meta = std.mem.zeroes(fmt.TfpwExpertMeta);
    meta.b_bits = bits;
    meta.up_word_off = words;
    meta.down_word_off = 2 * words;
    meta.up_sc_off = @intCast(scales);
    meta.down_sc_off = @intCast(2 * scales);
    @memcpy(bytes[@intCast(h.off_meta)..][0..@sizeOf(fmt.TfpwExpertMeta)], std.mem.asBytes(&meta));
    const parsed = try fmt.validateTfpw(bytes, 1, 256, 512, 3);
    try t.expect(parsed.has_tfq4 and !parsed.has_tfq3);
    try dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = bytes });
}

test "CUDA TFQ3: TP production weight entry refuses pure TFQ4 before reading TFQ3 tables or allocating" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    var d = Fake.driver();
    const c: glm.config.Config = .{ .hidden = 256, .vocab = 512, .moe_inter = 512 };
    for ([_]u32{ 2, 225 }) |bits| {
        try tfq4Checkpoint(tmp.dir, bits);
        try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "pw_v3_tables.bin", .{}));
        try t.expect(glm.tfq3.isTfq3(t.allocator, t.io, path));
        for ([_]usize{ 2, 4 }) |world| for (0..world) |rank| {
            Fake.calls = 0;
            const share = try glm.shard.Share.of(&c, rank, world);
            try t.expectError(error.UnsupportedTfq4Partition, glm.weights.load(t.allocator, t.io, &d, .{ .d = &d, .handle = null }, .{ .pack_dense = undefined, .lane = undefined }, path, c, share, &.{}, false));
            try t.expectEqual(@as(usize, 0), Fake.calls);
            try t.expectEqual(@as(usize, 0), Fake.live);
        };
    }
}

test "CUDA TFQ3: TP production weight entry rolls back every failed device allocation" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    try checkpoint(tmp.dir, .bf16, 4);
    var d = Fake.driver();
    const c: glm.config.Config = .{ .hidden = 256, .vocab = 512 };
    for ([_]usize{ 2, 4 }) |world| for (0..world) |rank| {
        const share = try glm.shard.Share.of(&c, rank, world);
        Fake.calls = 0;
        var w = try glm.weights.load(t.allocator, t.io, &d, .{ .d = &d, .handle = null }, .{ .pack_dense = undefined, .lane = undefined }, path, c, share, &.{}, false);
        const count = Fake.calls;
        const requests = Fake.requests;
        w.deinit();
        try t.expect(count > 1 and count <= requests.len);
        var cap: u64 = 0;
        for (requests[0..count], 0..) |bytes, successful| {
            Fake.calls = 0;
            const previous = try cuda.memory.setAllocationLimit(cap);
            defer _ = cuda.memory.setAllocationLimit(previous) catch unreachable;
            try t.expectError(error.OutOfDeviceMemory, glm.weights.load(t.allocator, t.io, &d, .{ .d = &d, .handle = null }, .{ .pack_dense = undefined, .lane = undefined }, path, c, share, &.{}, false));
            try t.expectEqual(successful, Fake.calls);
            try t.expectEqual(@as(usize, 0), Fake.live);
            try t.expectEqual(@as(u64, 0), cuda.memory.usage(false).device);
            cap += bytes;
        }
    };
}
