//! A committed prompt state in host memory, independent of stream capacity and attention page placement.
const std = @import("std");
const mtl = @import("metal");
const kv_copy = mtl.kv_copy;
const c = @import("config.zig");
const st = @import("state.zig");
const page_tokens = @import("../../core/metal_kv_pages.zig").page_tokens;

pub const Snap = struct {
    at: u32,
    bytes: []u8,
    alloc_len: usize = 0,

    pub fn backing(s: *const Snap) []u8 {
        return s.bytes.ptr[0..if (s.alloc_len > 0) s.alloc_len else s.bytes.len];
    }

    pub fn charge(s: *const Snap) u64 {
        return s.backing().len;
    }
};

pub fn bytes(at: u32) u64 {
    return st.cacheBytes(at);
}

pub fn save(gpa: std.mem.Allocator, cache: *const st.Cache, at: u32) !*Snap {
    return savePooled(gpa, null, cache, at);
}

pub fn savePooled(gpa: std.mem.Allocator, pool: ?*kv_copy.BufferPool, cache: *const st.Cache, at: u32) !*Snap {
    if (cache.len != at or at > cache.capacity) return error.QwenSnapshotPosition;
    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    const n: usize = @intCast(bytes(at));
    const raw = if (pool) |p| try p.takeReuse(gpa, n) else try gpa.alloc(u8, n);
    snap.* = .{ .at = at, .bytes = raw[0..n], .alloc_len = raw.len };
    transfer(cache, snap, false);
    return snap;
}

pub fn restore(cache: *st.Cache, snap: *const Snap) !void {
    if (cache.len != 0 or snap.at > cache.capacity or snap.bytes.len != bytes(snap.at))
        return error.QwenSnapshotPosition;
    if (cache.paged) |p| try p.pages.cover(p.lane, snap.at);
    transfer(cache, snap, true);
    cache.len = snap.at;
    cache.last = null;
}

pub fn drop(gpa: std.mem.Allocator, snap: *Snap) void {
    dropPooled(gpa, null, snap);
}

pub fn dropPooled(gpa: std.mem.Allocator, pool: ?*kv_copy.BufferPool, snap: *Snap) void {
    const raw = snap.backing();
    if (pool) |p| p.give(gpa, raw) else gpa.free(raw);
    gpa.destroy(snap);
}

const Batch = struct {
    runs: [512]kv_copy.Run = undefined,
    n: usize = 0,
    start: usize = 0,
    off: usize = 0,

    fn flush(b: *Batch, saved: []u8, comptime restoring: bool) void {
        if (b.n == 0) return;
        const slice = saved[b.start..b.off];
        if (restoring) kv_copy.restoreRuns(b.runs[0..b.n], &.{}, slice) else kv_copy.saveRuns(b.runs[0..b.n], slice);
        b.n = 0;
        b.start = b.off;
    }

    fn push(b: *Batch, ptr: [*]u8, len: usize, saved: []u8, comptime restoring: bool) void {
        if (b.n == b.runs.len) b.flush(saved, restoring);
        b.runs[b.n] = .{ .ptr = ptr, .len = len };
        b.n += 1;
        b.off += len;
    }
};

fn transfer(cache: *const st.Cache, snap: *const Snap, comptime restoring: bool) void {
    var batch: Batch = .{};
    batch.push(cache.logits.contents(), c.vocab * 2, snap.bytes, restoring);
    var attention: usize = 0;
    for (cache.blocks) |block| switch (block) {
        .delta => |d| {
            batch.push(d.recurrence.contents(), st.delta_bytes, snap.bytes, restoring);
            batch.push(d.conv.contents(), st.conv_bytes, snap.bytes, restoring);
        },
        .attention => |kv| {
            for ([_]@TypeOf(kv.keys){ kv.keys, kv.values }, 0..) |buf, value| for (0..c.kv_heads) |h| {
                var row: usize = 0;
                while (row < snap.at) {
                    const n = if (cache.paged != null) @min(snap.at - row, page_tokens - row % page_tokens) else snap.at;
                    const start = if (cache.paged) |p| blk: {
                        const id = p.pages.ids(p.lane)[row / page_tokens];
                        break :blk id * p.pages.layout.pageBytes() + st.pagePart(attention, value == 1) +
                            (h * page_tokens + row % page_tokens) * c.head_dim * 2;
                    } else (h * cache.capacity + row) * c.head_dim * 2;
                    const size = n * c.head_dim * 2;
                    batch.push(buf.contents() + @as(usize, @intCast(start)), size, snap.bytes, restoring);
                    row += n;
                }
            };
            attention += 1;
        },
    };
    batch.flush(snap.bytes, restoring);
    std.debug.assert(batch.off == snap.bytes.len);
}
