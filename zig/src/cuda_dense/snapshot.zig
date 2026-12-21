//! A copied dense KV prefix, compacted across the valid rows of its final page.
const std = @import("std");
const cuda = @import("cuda");
const Stream = @import("lanes").Stream;
const mdl = @import("model.zig");
const pages = @import("pages.zig");

pub const Saved = struct {
    at: u32,
    buf: cuda.DeviceBuffer,
    async_pool: bool = false,
};

var pool_configured: std.atomic.Value(bool) = .init(false);

/// Pre-warm the default CUDA mempool at startup so the first cold 8K/16K prompt-cache save
/// pays 0 ms of Linux unified-memory OS first-touch page faults.
pub fn warmPool(m: *const mdl.Model, stream: cuda.Stream) void {
    const alloc_fn = m.d.mem_alloc_async orelse return;
    const free_fn = m.d.mem_free_async orelse return;
    if (!pool_configured.swap(true, .acq_rel)) {
        m.d.retainDefaultMemPool(std.math.maxInt(u64));
    }
    var warm_mib: u64 = 2560;
    if (std.c.getenv("TF_MEMPOOL_WARM_MIB")) |v| {
        warm_mib = std.fmt.parseInt(u64, std.mem.span(v), 10) catch 2560;
    }
    if (warm_mib == 0) return;
    const bytes: usize = @intCast(warm_mib * 1024 * 1024);
    var ptr: cuda.abi.DevicePtr = 0;
    if (alloc_fn(&ptr, bytes, stream.handle) != cuda.abi.success) return;
    _ = m.d.api.cuMemsetD8Async(ptr, 0, bytes, stream.handle);
    _ = free_fn(ptr, stream.handle);
    stream.synchronize() catch {};
    std.log.info("cuda_dense: pre-warmed async prompt-cache mempool ({d} MiB)", .{warm_mib});
}

fn fullBytes(m: *const mdl.Model, at: u32) u64 {
    return @as(u64, at) * m.g.fullLayers() * 2 * m.g.kvRowElems() * 2;
}

fn swaKeepRows(m: *const mdl.Model, at: u32) usize {
    if (m.g.swa_layers == 0) return 0;
    return @min(@as(usize, at), m.g.swa_window);
}

fn swaBytes(m: *const mdl.Model, at: u32) u64 {
    if (m.g.swa_layers == 0) return 0;
    return @as(u64, swaKeepRows(m, at)) * m.g.swa_layers * 2 * m.g.kvRowElems() * 2;
}

fn stateBytes(m: *const mdl.Model, at: u32) u64 {
    return fullBytes(m, at) + swaBytes(m, at);
}

fn blank(m: *const mdl.Model, at: u32) !*Saved {
    if (at == 0 or at > m.context) return error.NotAtMark;
    const saved = try m.gpa.create(Saved);
    errdefer m.gpa.destroy(saved);
    saved.* = .{ .at = at, .buf = try cuda.DeviceBuffer.alloc(m.d, stateBytes(m, at)) };
    return saved;
}

fn blankAsync(m: *const mdl.Model, stream: cuda.Stream, at: u32) !*Saved {
    if (at == 0 or at > m.context) return error.NotAtMark;
    const alloc_fn = m.d.mem_alloc_async orelse return blank(m, at);
    if (m.d.mem_free_async == null) return blank(m, at);
    if (!pool_configured.swap(true, .acq_rel)) {
        m.d.retainDefaultMemPool(std.math.maxInt(u64));
    }
    const len = stateBytes(m, at);
    var ptr: cuda.abi.DevicePtr = 0;
    const res = alloc_fn(&ptr, len, stream.handle);
    if (res != cuda.abi.success) return blank(m, at);
    const saved = try m.gpa.create(Saved);
    errdefer {
        if (m.d.mem_free_async) |free_fn| _ = free_fn(ptr, stream.handle);
        m.gpa.destroy(saved);
    }
    saved.* = .{
        .at = at,
        .buf = .{ .d = m.d, .ptr = ptr, .len = len, .borrowed = true },
        .async_pool = true,
    };
    return saved;
}

pub fn save(m: *const mdl.Model, stream: cuda.Stream, slot: usize, at: u32) !*Saved {
    const saved = try blankAsync(m, stream, at);
    errdefer drop(m, stream, saved);
    try transfer(m, stream, slot, saved, true);
    return saved;
}

pub fn restore(m: *const mdl.Model, stream: cuda.Stream, slot: usize, saved: *const Saved) !void {
    try transfer(m, stream, slot, saved, false);
}

pub fn drop(m: *const mdl.Model, stream: cuda.Stream, saved: *Saved) void {
    if (saved.async_pool) {
        if (m.d.mem_free_async) |free_fn| {
            _ = free_fn(saved.buf.ptr, stream.handle);
        }
        m.gpa.destroy(saved);
        return;
    }
    cuda.completion.drain(m.d, stream, "dense prefix copies did not drain before freeing their buffer");
    saved.buf.free();
    m.gpa.destroy(saved);
}

fn transfer(m: *const mdl.Model, stream: cuda.Stream, slot: usize, saved: *const Saved, outward: bool) !void {
    const at = saved.at;
    if (slot >= m.slots or at == 0 or at > m.context or at > m.caps[slot]) return error.NotAtMark;
    const table = m.ids[slot * m.perSlot() ..][0..pages.pagesOf(at)];
    const page_bytes = m.pageBytes();
    const row_bytes: usize = m.g.kvRowElems() * 2;
    const full_pitch: usize = pages.page_rows * row_bytes;
    for (table, 0..) |id, page| {
        const dev = m.arena + id * page_bytes;
        const kept = saved.buf.ptr + page * page_bytes;
        const src, const dst = if (outward) .{ dev, kept } else .{ kept, dev };
        const rows = @min(pages.page_rows, at - page * pages.page_rows);
        if (rows == pages.page_rows) {
            try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(dst, src, page_bytes, stream.handle), "cuMemcpyDtoDAsync");
        } else {
            const partial = rows * row_bytes;
            const cp: cuda.abi.Memcpy2D = .{
                .src = src,
                .dst = dst,
                .src_pitch = if (outward) full_pitch else partial,
                .dst_pitch = if (outward) partial else full_pitch,
                .width = partial,
                .height = 2 * m.g.fullLayers(),
            };
            try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, stream.handle), "cuMemcpy2DAsync");
        }
    }
    if (m.g.swa_layers > 0) {
        const keep = swaKeepRows(m, at);
        var pos: usize = @as(usize, at) - keep;
        var kept_off: u64 = fullBytes(m, at);
        const swa_page_bytes = m.swaPageBytes();
        const swa_planes: usize = 2 * m.g.swa_layers;
        const swa_table = m.swa_ids[slot * m.perSlot() ..];
        while (pos < at) {
            const pg = pos / pages.page_rows;
            const row_in_pg = pos % pages.page_rows;
            const take = @min(@as(usize, at) - pos, pages.page_rows - row_in_pg);
            const dev_page = m.swa_arena + swa_table[pg] * swa_page_bytes;
            const dev_off = dev_page + row_in_pg * row_bytes;
            const kept_chunk = saved.buf.ptr + kept_off;
            const chunk_bytes: u64 = @as(u64, take) * row_bytes * swa_planes;
            if (row_in_pg == 0 and take == pages.page_rows) {
                const src, const dst = if (outward) .{ dev_page, kept_chunk } else .{ kept_chunk, dev_page };
                try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(dst, src, swa_page_bytes, stream.handle), "cuMemcpyDtoDAsync");
            } else {
                const slice_bytes = take * row_bytes;
                const cp: cuda.abi.Memcpy2D = .{
                    .src = if (outward) dev_off else kept_chunk,
                    .dst = if (outward) kept_chunk else dev_off,
                    .src_pitch = if (outward) full_pitch else slice_bytes,
                    .dst_pitch = if (outward) slice_bytes else full_pitch,
                    .width = slice_bytes,
                    .height = swa_planes,
                };
                try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, stream.handle), "cuMemcpy2DAsync");
            }
            kept_off += chunk_bytes;
            pos += take;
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
                // Layout version (with split SWA ring metadata when enabled), logical layers, KV row elems, page rows, and context.
                const ver: u64 = if (t.m.g.swa_layers > 0)
                    (2 | (@as(u64, t.m.g.swa_layers) << 16) | (@as(u64, t.m.g.swa_window) << 32))
                else
                    1;
                return .{ ver, t.m.g.layers, t.m.g.kvRowElems(), pages.page_rows, t.m.context };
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
    m.g.kv_row_elems = 0;
    m.g.swa_layers = 0;
    m.g.swa_window = 0;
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
