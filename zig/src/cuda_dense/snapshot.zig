//! A copied dense KV prefix, compacted across the valid rows of its final page.
const std = @import("std");
const cuda = @import("cuda");
const mdl = @import("model.zig");
const pages = @import("pages.zig");

pub const Saved = struct {
    at: u32,
    buf: cuda.DeviceBuffer,
};

pub fn bytes(m: *const mdl.Model, at: u32) u64 {
    return @as(u64, at) * m.g.layers * 2 * m.g.kvWidth() * 2;
}

pub fn save(m: *const mdl.Model, stream: cuda.Stream, slot: usize, at: u32) !*Saved {
    const saved = try m.gpa.create(Saved);
    errdefer m.gpa.destroy(saved);
    saved.* = .{ .at = at, .buf = try cuda.DeviceBuffer.alloc(m.d, bytes(m, at)) };
    errdefer saved.buf.free();
    errdefer cuda.completion.drain(m.d, stream, "dense prefix save did not drain before freeing its buffer");
    try transfer(m, stream, slot, saved, true);
    return saved;
}

pub fn restore(m: *const mdl.Model, stream: cuda.Stream, slot: usize, saved: *const Saved) !void {
    try transfer(m, stream, slot, saved, false);
}

pub fn drop(m: *const mdl.Model, stream: cuda.Stream, saved: *Saved) void {
    cuda.completion.drain(m.d, stream, "dense prefix copies did not drain before freeing their buffer");
    saved.buf.free();
    m.gpa.destroy(saved);
}

fn transfer(m: *const mdl.Model, stream: cuda.Stream, slot: usize, saved: *const Saved, outward: bool) !void {
    const at = saved.at;
    if (slot >= m.slots or at == 0 or at > m.context or at > m.caps[slot]) return error.NotAtMark;
    const table = m.ids[slot * m.perSlot() ..][0..pages.pagesOf(at)];
    const page_bytes = m.pageBytes();
    for (table, 0..) |id, page| {
        const dev = m.arena + id * page_bytes;
        const kept = saved.buf.ptr + page * page_bytes;
        const src, const dst = if (outward) .{ dev, kept } else .{ kept, dev };
        const rows = @min(pages.page_rows, at - page * pages.page_rows);
        if (rows == pages.page_rows) {
            try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(dst, src, page_bytes, stream.handle), "cuMemcpyDtoDAsync");
        } else {
            const row = m.g.kvWidth() * 2;
            const full = pages.page_rows * row;
            const partial = rows * row;
            const cp: cuda.abi.Memcpy2D = .{
                .src = src,
                .dst = dst,
                .src_pitch = if (outward) full else partial,
                .dst_pitch = if (outward) partial else full,
                .width = partial,
                .height = 2 * m.g.layers,
            };
            try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, stream.handle), "cuMemcpy2DAsync");
        }
    }
}

test "snapshots compact the tail of every K/V plane and restore into a different page table" {
    const Fake = struct {
        var bulk: [3]u64 = undefined;
        var tail: cuda.abi.Memcpy2D = undefined;

        fn whole(dst: u64, src: u64, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            bulk = .{ dst, src, len };
            return 0;
        }

        fn partial(copy: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            tail = copy.*;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuMemcpyDtoDAsync_v2 = Fake.whole;
    d.api.cuMemcpy2DAsync_v2 = Fake.partial;
    var ids = [_]u32{ 2, 0, 1, 3 };
    var caps = [_]usize{ 1024, 1024 };
    var m: mdl.Model = undefined;
    m.d = &d;
    m.context = 1000;
    m.slots = 2;
    m.g.layers = 44;
    m.g.head_dim = 128;
    m.g.kv_heads = 8;
    m.ids = &ids;
    m.caps = &caps;
    m.arena = 0x100000;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const storage: u64 = 0x40000000;
    const b = m.pageBytes();
    const kept: Saved = .{ .at = 513, .buf = .{ .d = &d, .ptr = storage, .len = bytes(&m, 513) } };
    try std.testing.expectEqual(b + 44 * 2 * 2048, kept.buf.len);
    try transfer(&m, stream, 0, &kept, true);
    try std.testing.expectEqual([_]u64{ storage, m.arena + 2 * b, b }, Fake.bulk);
    try std.testing.expectEqual(m.arena, Fake.tail.src);
    try std.testing.expectEqual(storage + b, Fake.tail.dst);
    try std.testing.expectEqual(@as(usize, 2048), Fake.tail.width);
    try std.testing.expectEqual(@as(usize, 88), Fake.tail.height);
    try std.testing.expectEqual(@as(usize, 512 * 2048), Fake.tail.src_pitch);
    try std.testing.expectEqual(@as(usize, 2048), Fake.tail.dst_pitch);

    try restore(&m, stream, 1, &kept);
    try std.testing.expectEqual([_]u64{ m.arena + b, storage, b }, Fake.bulk);
    try std.testing.expectEqual(storage + b, Fake.tail.src);
    try std.testing.expectEqual(m.arena + 3 * b, Fake.tail.dst);
    try std.testing.expectEqual(@as(usize, 2048), Fake.tail.src_pitch);
    try std.testing.expectEqual(@as(usize, 512 * 2048), Fake.tail.dst_pitch);
    caps[1] = 512;
    try std.testing.expectError(error.NotAtMark, restore(&m, stream, 1, &kept));
}
