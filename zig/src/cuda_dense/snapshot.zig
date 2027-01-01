//! A copied dense KV prefix, compacted across the valid rows of its final page.
const std = @import("std");
const cuda = @import("cuda");
const Stream = @import("lanes").Stream;
const mdl = @import("model.zig");
const pages = @import("pages.zig");

pub const Saved = struct {
    at: u32,
    buf: cuda.DeviceBuffer,
};

fn stateBytes(m: *const mdl.Model, at: u32) u64 {
    return @as(u64, at) * m.g.layers * 2 * m.g.kvWidth() * 2;
}

fn blank(m: *const mdl.Model, at: u32) !*Saved {
    if (at == 0 or at > m.context) return error.NotAtMark;
    const saved = try m.gpa.create(Saved);
    errdefer m.gpa.destroy(saved);
    saved.* = .{ .at = at, .buf = try cuda.DeviceBuffer.alloc(m.d, stateBytes(m, at)) };
    return saved;
}

pub fn save(m: *const mdl.Model, stream: cuda.Stream, slot: usize, at: u32) !*Saved {
    const saved = try blank(m, at);
    errdefer m.gpa.destroy(saved);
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
    var page: usize = 0;
    while (page < table.len) {
        const id = table[page];
        const dev = m.arena + @as(u64, id) * page_bytes;
        const kept = saved.buf.ptr + @as(u64, page) * page_bytes;
        const src, const dst = if (outward) .{ dev, kept } else .{ kept, dev };
        const rows = @min(pages.page_rows, at - page * pages.page_rows);
        if (rows == pages.page_rows) {
            var n: usize = 1;
            while (page + n < table.len and (page + n + 1) * pages.page_rows <= at and
                @as(usize, table[page + n]) == @as(usize, id) + n) n += 1;
            try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(dst, src, n * page_bytes, stream.handle), "cuMemcpyDtoDAsync");
            page += n;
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
            page += 1;
        }
    }
}

/// Native prompt-cache callbacks and the byte image used by the shared conversation store.
pub fn Hooks(comptime D: type) type {
    return struct {
        pub const View = struct {
            pub const Target = D;
            pub const State = Saved;
            pub const probe_seed: u64 = 0x4e423433;
            pub const one_rank = true;

            pub fn parts(t: *const D, at: u32, out: anytype, a: std.mem.Allocator) !void {
                // A compact partial page is laid out by plane, so persist the image as one opaque part.
                try out.append(a, .{ .bytes = stateBytes(t.m, at) });
            }

            pub fn buffers(st: *const State) [2]?cuda.DeviceBuffer {
                return .{ st.buf, null };
            }

            pub const blank = blankState;
            pub const save = saveForLane;
            pub const drop = dropState;

            pub fn drafts(_: *const D) bool {
                return false;
            }

            pub fn context(t: *const D) usize {
                return t.m.context;
            }

            pub fn stream(t: *const D) cuda.Stream {
                return t.e.s;
            }

            pub fn facts(t: *const D) [5]u64 {
                // Layout version, logical layers, KV channels, page rows, and context.
                return .{ 1, t.m.g.layers, t.m.g.kvWidth(), pages.page_rows, t.m.context };
            }
        };

        fn target(ptr: *anyopaque) *D {
            return @ptrCast(@alignCast(ptr));
        }

        fn blankState(t: *D, at: u32) !*Saved {
            return blank(t.m, at);
        }

        fn saveForLane(t: *D, s: *const Stream, at: u32) !*Saved {
            const l = t.lanes.getPtr(s) orelse return error.UnknownStream;
            if ((l.fill orelse l.len) != at) return error.NotAtMark;
            return save(t.m, t.e.s, l.slot, at);
        }

        fn dropState(t: *D, state: *Saved) void {
            drop(t.m, t.e.s, state);
        }

        pub fn bytes(ptr: *anyopaque, at: u32) u64 {
            return stateBytes(target(ptr).m, at);
        }

        pub fn saveOpaque(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
            const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
            return @ptrCast(try saveForLane(target(ptr), s, at));
        }

        pub fn restoreOpaque(ptr: *anyopaque, owner: ?*anyopaque, raw: *anyopaque) anyerror!void {
            const t = target(ptr);
            const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
            const l = t.lanes.getPtr(s) orelse return error.UnknownStream;
            const state: *const Saved = @ptrCast(@alignCast(raw));
            try restore(t.m, t.e.s, l.slot, state);
            l.len = state.at;
        }

        pub fn dropOpaque(ptr: *anyopaque, raw: *anyopaque) void {
            dropState(target(ptr), @ptrCast(@alignCast(raw)));
        }
    };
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
    const kept: Saved = .{ .at = 513, .buf = .{ .d = &d, .ptr = storage, .len = stateBytes(&m, 513) } };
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

test "snapshots coalesce consecutive full pages into one async copy while keeping partial tail compact" {
    const Fake = struct {
        var bulks: [4][3]u64 = undefined;
        var n_bulks: usize = 0;
        var tails: usize = 0;
        var last_tail: cuda.abi.Memcpy2D = undefined;

        fn whole(dst: u64, src: u64, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            bulks[n_bulks] = .{ dst, src, len };
            n_bulks += 1;
            return 0;
        }

        fn partial(copy: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            last_tail = copy.*;
            tails += 1;
            return 0;
        }
    };
    Fake.n_bulks = 0;
    Fake.tails = 0;
    var d: cuda.Driver = undefined;
    d.api.cuMemcpyDtoDAsync_v2 = Fake.whole;
    d.api.cuMemcpy2DAsync_v2 = Fake.partial;
    var ids = [_]u32{ 4, 5, 6, 9, 2 };
    var caps = [_]usize{5 * 512};
    var m: mdl.Model = undefined;
    m.d = &d;
    m.context = 5 * 512;
    m.slots = 1;
    m.g.layers = 4;
    m.g.head_dim = 128;
    m.g.kv_heads = 2;
    m.ids = &ids;
    m.caps = &caps;
    m.arena = 0x100000;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const storage: u64 = 0x40000000;
    const b = m.pageBytes();
    const at: u32 = 4 * 512 + 7;
    const kept: Saved = .{ .at = at, .buf = .{ .d = &d, .ptr = storage, .len = stateBytes(&m, at) } };
    try transfer(&m, stream, 0, &kept, true);
    try std.testing.expectEqual(@as(usize, 2), Fake.n_bulks);
    try std.testing.expectEqual([_]u64{ storage, m.arena + 4 * b, 3 * b }, Fake.bulks[0]);
    try std.testing.expectEqual([_]u64{ storage + 3 * b, m.arena + 9 * b, b }, Fake.bulks[1]);
    try std.testing.expectEqual(@as(usize, 1), Fake.tails);
    try std.testing.expectEqual(m.arena + 2 * b, Fake.last_tail.src);
    try std.testing.expectEqual(storage + 4 * b, Fake.last_tail.dst);
}
