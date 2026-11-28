//! The actual GLM weight-load entry point on a synthetic residual checkpoint, without CUDA execution.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm");
const core = @import("core");
const t = std.testing;

const Fake = struct {
    var live: usize = 0;
    fn alloc(ptr: *u64, n: usize) callconv(.c) c_int {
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
