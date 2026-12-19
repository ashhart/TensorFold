//! Exact GPU-private prompt-cache snapshots for Inkling 2 Mini.
const std = @import("std");
const mtl = @import("metal");
const state = @import("state.zig");

pub fn bytesFor(len: usize, visits: usize, ring_slots: usize) usize {
    const row_bytes = state.kv_width * 2;
    const global = state.globalVisits(visits);
    const sliding = visits - global;
    const sliding_live = @min(len, ring_slots);
    return (global * len + sliding * sliding_live) * 2 * row_bytes + state.convBytesFor(visits);
}

pub fn bytes(len: usize, visits: usize) usize {
    return bytesFor(len, visits, state.sliding_ring);
}

pub const Snap = struct {
    buf: mtl.Buffer,
    at: usize,
    bytes: usize,
    visits: usize,
    sliding_ring: usize = state.sliding_ring,
    freed: bool = false,
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn deinit(s: *Snap) void {
        if (s.freed) return;
        if (s.follow) |f| f.leave(f.ctx, s.buf);
        s.follow = null;
        s.buf.deinit();
        s.freed = true;
    }

    pub fn setResident(s: *Snap, hook: ?mtl.ResidencySet.Follow) void {
        if (s.freed) return;
        if (s.follow) |f| f.leave(f.ctx, s.buf);
        s.follow = hook;
        if (hook) |f| f.join(f.ctx, s.buf);
    }
};

fn encode(queue: mtl.Queue, cache: *const state.Cache, snap_buf: mtl.Buffer, snap: ?*const Snap, comptime what: []const u8) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    var at: usize = 0;
    const len = if (snap) |image| image.at else cache.len;
    for (0..cache.visits) |slot| {
        const ring = cache.ring(slot);
        const live = if (cache.globals[slot]) len else @min(len, ring);
        if (live == 0) continue;
        const head_stride = ring * 128 * 2;
        const n = live * 128 * 2;
        for (0..8) |h| {
            const off = h * head_stride;
            if (snap) |image| {
                e.copy(image.buf, at, cache.kv, cache.key_at[slot] + off, n);
                at += n;
                e.copy(image.buf, at, cache.kv, cache.value_at[slot] + off, n);
            } else {
                e.copy(cache.kv, cache.key_at[slot] + off, snap_buf, at, n);
                at += n;
                e.copy(cache.kv, cache.value_at[slot] + off, snap_buf, at, n);
            }
            at += n;
        }
    }
    std.debug.assert(at + cache.convBytes() == bytesFor(len, cache.visits, cache.sliding_ring_slots));
    if (snap) |image| e.copy(image.buf, at, cache.conv, 0, cache.convBytes()) else e.copy(cache.conv, 0, snap_buf, at, cache.convBytes());
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop snapshot {s}: {s}", .{ what, msg });
        return error.GpuFailed;
    }
}

/// GPU-private snapshots retain only live global and sliding prefixes, never full-capacity allocations.
pub fn save(device: mtl.Device, queue: mtl.Queue, cache: *const state.Cache) !Snap {
    if (cache.pending != null) return error.Inkling2CacheTransaction;
    const size = bytesFor(cache.len, cache.visits, cache.sliding_ring_slots);
    const buf = try device.buffer(@intCast(size), mtl.ResourceOptions.private_untracked);
    errdefer buf.deinit();
    try encode(queue, cache, buf, null, "save");
    return .{ .buf = buf, .at = cache.len, .bytes = size, .visits = cache.visits, .sliding_ring = cache.sliding_ring_slots };
}

/// Restore into an empty, large-enough cache; global capacity may grow while sliding positions stay unchanged.
pub fn restore(cache: *state.Cache, queue: mtl.Queue, snap: *const Snap) !void {
    if (snap.freed or cache.len != 0 or cache.pending != null or snap.at > cache.capacity or snap.visits != cache.visits or snap.sliding_ring != cache.sliding_ring_slots or snap.bytes < bytesFor(snap.at, cache.visits, cache.sliding_ring_slots)) return error.Inkling2SnapshotGeometry;
    try encode(queue, cache, snap.buf, snap, "restore");
    cache.len = snap.at;
}
