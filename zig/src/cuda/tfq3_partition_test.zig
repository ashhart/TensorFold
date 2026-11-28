//! Exercise the production rank uploader with synthetic shards and recording host memory.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const part = @import("tfq3_partition.zig");
const upload = @import("tfq3_partition_upload.zig");
const Driver = @import("driver.zig").Driver;
const t = std.testing;
const abi = @import("abi.zig");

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
    fn sync(_: abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn driver() Driver {
        var d: Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyHtoD_v2 = copy;
        d.api.cuStreamSynchronize = sync;
        return d;
    }
};

fn fixture(bits: u32) ![]u8 {
    const words = fmt.tensorWords(512, 256, bits);
    const scales = fmt.tensorScales(512, 256);
    var h = std.mem.zeroes(fmt.TfpwHeader);
    h.magic = fmt.magic_tfpw;
    h.version = 3;
    h.layer_idx = 3;
    h.num_experts = 2;
    h.hidden_size = 256;
    h.moe_inter = 512;
    h.stream_words = 6 * words;
    h.scale_halfs = 6 * scales;
    h.off_meta = @sizeOf(fmt.TfpwHeader);
    h.off_scales = fmt.section_align;
    h.off_weights = 2 * fmt.section_align;
    const bytes = try t.allocator.alloc(u8, @intCast(h.off_weights + h.stream_words * 4));
    @memset(bytes, 0);
    @memcpy(bytes[0..@sizeOf(fmt.TfpwHeader)], std.mem.asBytes(&h));
    for (0..2) |e| {
        var m = std.mem.zeroes(fmt.TfpwExpertMeta);
        m.b_bits = bits;
        m.heat_rank = @intCast(e);
        m.gate_word_off = e * 3 * words;
        m.up_word_off = m.gate_word_off + words;
        m.down_word_off = m.up_word_off + words;
        m.gate_sc_off = @intCast(e * 3 * scales);
        m.up_sc_off = m.gate_sc_off + @as(u32, @intCast(scales));
        m.down_sc_off = m.up_sc_off + @as(u32, @intCast(scales));
        @memcpy(bytes[@as(usize, @intCast(h.off_meta)) + e * 64 ..][0..64], std.mem.asBytes(&m));
    }
    for (0..@intCast(h.stream_words)) |i| std.mem.writeInt(u32, bytes[@as(usize, @intCast(h.off_weights)) + i * 4 ..][0..4], @intCast(i), .little);
    return bytes;
}

test "CUDA TFQ3: TP uploader owns only each rank's packed cuts and preserves the source file" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, "layer_03.tffpw" });
    defer t.allocator.free(path);
    var d = Fake.driver();
    for ([_]u32{ 3, 4, 5 }) |bits| {
        const source = try fixture(bits);
        defer t.allocator.free(source);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = source });
        const parsed = try fmt.validateTfpw(source, 2, 256, 512, 3);
        for (0..4) |rank| {
            const cut = try part.Cut.init(256, 512, rank * 128, 128);
            var owned = try upload.load(t.allocator, t.io, &d, path, 1, cut, 2, 3);
            try t.expectEqual(@as(u32, 128), owned.layer.inter);
            try t.expectEqual(@as(u32, @intCast(rank * 128)), owned.layer.inter_offset);
            const actual: [*]const u8 = @ptrFromInt(owned.w_buf.ptr);
            const metas: [*]const fmt.TfpwExpertMeta = @ptrFromInt(owned.m_buf.ptr);
            var wo: usize = 0;
            for (parsed.metas, 0..) |m, e| {
                const expected = try part.repack(t.allocator, cut, m, source[@intCast(parsed.header.off_weights)..], source[@intCast(parsed.header.off_scales)..][0..@intCast(parsed.header.scale_halfs * 2)]);
                defer expected.deinit(t.allocator);
                try t.expectEqualSlices(u8, expected.words, actual[wo * 4 ..][0..expected.words.len]);
                try t.expectEqual(expected.meta.gate_word_off + wo, metas[e].gate_word_off);
                if (rank > 0) try t.expectEqual(expected.meta.reserved[0] + @as(u32, @intCast(wo)), metas[e].reserved[0]);
                wo += expected.words.len / 4;
            }
            try t.expect(owned.w_buf.len < source.len / 2);
            owned.deinit();
            try t.expectEqual(@as(usize, 0), Fake.live);
        }
        const after = try tmp.dir.readFileAlloc(t.io, "layer_03.tffpw", t.allocator, .limited(1 << 20));
        defer t.allocator.free(after);
        try t.expectEqualSlices(u8, source, after);
    }
}

test "CUDA TFQ3: TP refuses TFQ4 and malformed source before any device allocation" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, "layer_03.tffpw" });
    defer t.allocator.free(path);
    var d = Fake.driver();
    const cut = try part.Cut.init(256, 512, 128, 128);
    for ([_]u32{ 2, 225 }) |bits| {
        const bytes = try fixture(bits);
        defer t.allocator.free(bytes);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = bytes });
        try t.expectError(error.UnsupportedTfq4Partition, upload.load(t.allocator, t.io, &d, path, 1, cut, 2, 3));
        try t.expectEqual(@as(usize, 0), Fake.live);
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = "truncated" });
    try t.expectError(error.InvalidTfq3Shard, upload.load(t.allocator, t.io, &d, path, 1, cut, 2, 3));
    try t.expectEqual(@as(usize, 0), Fake.live);
}

fn allocationCase(a: std.mem.Allocator, d: *const Driver, path: []const u8) !void {
    defer std.debug.assert(Fake.live == 0);
    var owned = try upload.load(a, t.io, d, path, 1, try part.Cut.init(256, 512, 128, 128), 2, 3);
    defer owned.deinit();
}

test "CUDA TFQ3: TP allocation failures release every partially uploaded owner" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, "layer_03.tffpw" });
    defer t.allocator.free(path);
    const bytes = try fixture(4);
    defer t.allocator.free(bytes);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = bytes });
    var d = Fake.driver();
    try t.checkAllAllocationFailures(t.allocator, allocationCase, .{ &d, path });
    try t.expectEqual(@as(usize, 0), Fake.live);
}
