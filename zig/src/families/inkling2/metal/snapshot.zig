//! Compact retained snapshots: the rows the shared kept-state walk names, then all convolution states.
const std = @import("std");
const mtl = @import("metal");
const state = @import("state.zig");
const ap = @import("attention_plan.zig");
const kept = @import("../kept_state.zig");
const plan = @import("../plan.zig");

/// Minimum surviving tail tokens after the last deleted span: 1,024 (sliding/rel-bias) + 3 (conv taps).
pub const min_splice_tail: usize = state.sliding_window + 3;

/// Eight global layers keep [0, at); forty sliding ones the window less one that their next row reads.
pub fn bytes(at: usize) u64 {
    const rows = @as(u64, 8) * kept.kept(true, state.sliding_window, at) + @as(u64, 40) * kept.kept(false, state.sliding_window, at);
    return rows * @as(u64, state.kv_width) * 4 + state.conv_bytes;
}

/// A cache's visits as the shared walk reads them: a slot's K and V, each head-major, and its ring.
fn visits(cache: *const state.Cache) [state.visit_slots]kept.Visit {
    var out: [state.visit_slots]kept.Visit = undefined;
    for (&out, 0..) |*v, slot| v.* = .{ .k = cache.key_at[slot], .v = cache.value_at[slot], .heads = state.kv_width / ap.head_dim, .ring = cache.ring(slot), .row = ap.head_dim * 2, .global = cache.globals[slot] };
    return out;
}

pub const Snap = struct {
    buf: mtl.Buffer,
    at: usize,
    bytes: u64,
    freed: bool = false,
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn free(s: *Snap) void {
        if (!s.freed) {
            s.setResident(null);
            s.buf.deinit();
            s.freed = true;
        }
    }

    pub fn deinit(s: *Snap) void {
        s.free();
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
    const len = if (snap) |image| image.at else cache.len;
    // Rows go by position, so a state restores into rings of another size; a wrapped ring is two pieces a head.
    const all = visits(cache);
    var walk = kept.Walk.init(&all, state.sliding_window, len);
    while (walk.next()) |p| {
        const in_cache: usize = @intCast(p.cache);
        const in_state: usize = @intCast(p.offset);
        if (snap) |image| e.copy(image.buf, in_state, cache.kv, in_cache, @intCast(p.len)) else e.copy(cache.kv, in_cache, snap_buf, in_state, @intCast(p.len));
    }
    const at: usize = @intCast(walk.offset);
    if (snap) |image| e.copy(image.buf, at, cache.conv, 0, state.conv_bytes) else e.copy(cache.conv, 0, snap_buf, at, state.conv_bytes);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop snapshot {s}: {s}", .{ what, msg });
        return error.GpuFailed;
    }
}

/// Saves only kept rows; when `shared` is true (disk cache), allocates `.shared` storage for zero-copy NVMe I/O.
pub fn saveWithOptions(device: mtl.Device, queue: mtl.Queue, cache: *const state.Cache, shared: bool) !Snap {
    if (cache.pending != null) return error.Inkling2CacheTransaction;
    const size = bytes(cache.len);
    const opts = if (shared) mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked else mtl.ResourceOptions.private_untracked;
    const buf = try device.buffer(@intCast(size), opts);
    errdefer buf.deinit();
    try encode(queue, cache, buf, null, "save");
    return .{ .buf = buf, .at = cache.len, .bytes = size };
}

/// GPU-private snapshots keep only the rows a later row can read, never full-capacity allocations.
pub fn save(device: mtl.Device, queue: mtl.Queue, cache: *const state.Cache) !Snap {
    return saveWithOptions(device, queue, cache, false);
}

/// Allocate an empty unified-memory `.shared` snapshot at `at` tokens for direct NVMe scatter/restore.
pub fn blankShared(device: mtl.Device, at: usize) !Snap {
    const size = bytes(at);
    const buf = try device.buffer(@max(@as(usize, @intCast(size)), 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    return .{ .buf = buf, .at = at, .bytes = size };
}

/// Restore into an empty cache whose rings hold the kept rows; they may be of another size than the saver's.
pub fn restore(cache: *state.Cache, queue: mtl.Queue, snap: *const Snap) !void {
    if (snap.freed or cache.len != 0 or cache.pending != null or snap.at > cache.capacity or snap.bytes < bytes(snap.at)) return error.Inkling2SnapshotGeometry;
    if (!kept.fits(&visits(cache), state.sliding_window, snap.at)) return error.Inkling2SnapshotGeometry;
    try encode(queue, cache, snap.buf, snap, "restore");
    cache.len = snap.at;
}

/// Zero-RoPE delete-only COW KV splice: compacts 8 global visits, copies 40 sliding visits & 48 conv states verbatim.
pub fn splice(
    device: mtl.Device,
    queue: mtl.Queue,
    schedule: *const plan.Plan,
    src: *const Snap,
    holes: []const [2]u32,
) !Snap {
    if (src.freed or schedule.n_visits != state.visit_slots or src.bytes < bytes(src.at)) {
        return error.Inkling2SnapshotGeometry;
    }
    var total_del: usize = 0;
    var prev_end: usize = 0;
    for (holes) |h| {
        const start: usize = h[0];
        const end: usize = h[1];
        if (start < prev_end or end < start or end > src.at) return error.Inkling2SpliceInvalid;
        if (end > start and src.at - end < min_splice_tail) return error.Inkling2SpliceBoundary;
        total_del += end - start;
        prev_end = end;
    }
    if (total_del >= src.at) return error.Inkling2SpliceInvalid;
    const new_at = src.at - total_del;
    const dst_size = bytes(new_at);
    const dst_buf = try device.buffer(@max(@as(usize, @intCast(dst_size)), 16), mtl.ResourceOptions.private);
    errdefer dst_buf.deinit();

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    const heads: usize = state.kv_width / ap.head_dim;
    const row_bytes: usize = ap.head_dim * 2;
    const sliding_kept: usize = @intCast(kept.kept(false, state.sliding_window, src.at));
    std.debug.assert(sliding_kept == kept.kept(false, state.sliding_window, new_at));
    const sliding_visit_bytes: usize = 2 * heads * sliding_kept * row_bytes;

    var src_off: usize = 0;
    var dst_off: usize = 0;
    for (0..state.visit_slots) |slot| {
        const is_global = schedule.at(schedule.visit(@intCast(slot)).layer).kind == .global;
        if (!is_global) {
            if (sliding_visit_bytes > 0) e.copy(src.buf, src_off, dst_buf, dst_off, sliding_visit_bytes);
            src_off += sliding_visit_bytes;
            dst_off += sliding_visit_bytes;
        } else {
            for (0..2) |_| for (0..heads) |_| {
                var cur: usize = 0;
                var dst_row: usize = 0;
                for (holes) |h| {
                    const start: usize = h[0];
                    const end: usize = h[1];
                    if (start > cur) {
                        const seg_rows = start - cur;
                        e.copy(src.buf, src_off + cur * row_bytes, dst_buf, dst_off + dst_row * row_bytes, seg_rows * row_bytes);
                        dst_row += seg_rows;
                    }
                    cur = end;
                }
                if (src.at > cur) {
                    const seg_rows = src.at - cur;
                    e.copy(src.buf, src_off + cur * row_bytes, dst_buf, dst_off + dst_row * row_bytes, seg_rows * row_bytes);
                    dst_row += seg_rows;
                }
                std.debug.assert(dst_row == new_at);
                src_off += src.at * row_bytes;
                dst_off += new_at * row_bytes;
            };
        }
    }
    std.debug.assert(src_off + state.conv_bytes == bytes(src.at));
    std.debug.assert(dst_off + state.conv_bytes == dst_size);
    e.copy(src.buf, src_off, dst_buf, dst_off, state.conv_bytes);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop snapshot splice: {s}", .{msg});
        return error.GpuFailed;
    }
    return .{ .buf = dst_buf, .at = new_at, .bytes = dst_size };
}

fn miniTestPlan() plan.Plan {
    const config = @import("../config.zig");
    var p: plan.Plan = undefined;
    p.n = 24;
    p.n_visits = 0;
    for (0..24) |k| {
        const i: u32 = @intCast(k);
        p.layers[i] = .{
            .kind = if (config.isGlobal(i)) .global else .local,
            .heads = .{ .q = 24, .kv = 8, .dim = 128 },
            .extent = 1024,
            .boundary = i % 6 == 0,
            .blocks_in = (i + 5) / 6,
            .attn_queries = if (config.isGlobal(i)) 3 else 1,
            .attn_sources = 1,
            .mlp_sources = 1,
            .precision = .nvfp4,
        };
    }
    for (0..6) |i| {
        p.visits[p.n_visits] = .{ .layer = @intCast(i), .pass = 0, .cache_slot = p.n_visits, .previous_core_start = null };
        p.n_visits += 1;
    }
    for (1..4) |pass| {
        for (6..18) |i| {
            p.visits[p.n_visits] = .{ .layer = @intCast(i), .pass = @intCast(pass), .cache_slot = p.n_visits, .previous_core_start = if (pass >= 2) @intCast(6 + (pass - 2) * 12) else null };
            p.n_visits += 1;
        }
    }
    for (18..24) |i| {
        p.visits[p.n_visits] = .{ .layer = @intCast(i), .pass = 0, .cache_slot = p.n_visits, .previous_core_start = null };
        p.n_visits += 1;
    }
    p.final_sources = 5;
    return p;
}

fn copyBuf(queue: mtl.Queue, src: mtl.Buffer, dst: mtl.Buffer, nbytes: usize) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    e.copy(src, 0, dst, 0, nbytes);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
}

test "Inkling2 snapshot splice: 0-length hole bit-exact, multi-hole compacts globals and rotates sliding rings" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const schedule = miniTestPlan();
    var g_count: usize = 0;
    for (0..state.visit_slots) |slot| {
        const is_g = schedule.at(schedule.visit(@intCast(slot)).layer).kind == .global;
        try std.testing.expectEqual((slot % 6 == 5), is_g);
        if (is_g) g_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 8), g_count);

    const old_at: usize = 1600;
    const old_size: usize = @intCast(bytes(old_at));
    const src_stage = try device.buffer(old_size, mtl.ResourceOptions.shared);
    defer src_stage.deinit();
    const src_bytes = src_stage.slice(u8, old_size);
    const heads: usize = state.kv_width / ap.head_dim;
    const row_bytes: usize = ap.head_dim * 2;
    const sliding_kept: usize = state.sliding_window - 1;
    var off: usize = 0;
    for (0..state.visit_slots) |slot| {
        const is_g = schedule.at(schedule.visit(@intCast(slot)).layer).kind == .global;
        const rows = if (is_g) old_at else sliding_kept;
        for (0..2) |side| for (0..heads) |h| {
            for (0..rows) |r| {
                const logical_pos: u32 = @intCast(if (is_g) r else old_at - sliding_kept + r);
                const tag: u32 = (@as(u32, @intCast(slot)) << 24) | (@as(u32, @intCast(side)) << 23) | (@as(u32, @intCast(h)) << 19) | logical_pos;
                const row_slice = src_bytes[off .. off + row_bytes];
                @memset(row_slice, @truncate(tag ^ (tag >> 8)));
                std.mem.writeInt(u32, row_slice[0..4], tag, .little);
                off += row_bytes;
            }
        };
    }
    for (0..state.conv_bytes) |i| src_bytes[off + i] = @truncate((i * 131 + 17) & 0xff);
    off += state.conv_bytes;
    try std.testing.expectEqual(old_size, off);

    const src_priv = try device.buffer(old_size, mtl.ResourceOptions.private);
    try copyBuf(queue, src_stage, src_priv, old_size);
    var src_snap: Snap = .{ .buf = src_priv, .at = old_at, .bytes = old_size };
    defer src_snap.free();

    // 0-length hole [800, 800) produces a 100% bit-exact copy of src_snap.
    var zero_snap = try splice(device, queue, &schedule, &src_snap, &.{.{ 800, 800 }});
    defer zero_snap.free();
    try std.testing.expectEqual(old_at, zero_snap.at);
    try std.testing.expectEqual(@as(u64, old_size), zero_snap.bytes);
    const zero_read = try device.buffer(old_size, mtl.ResourceOptions.shared);
    defer zero_read.deinit();
    try copyBuf(queue, zero_snap.buf, zero_read, old_size);
    try std.testing.expectEqualSlices(u8, src_bytes, zero_read.slice(u8, old_size));

    // Boundary safety: hole ending at old_at - 1026 fails; old_at - 1027 succeeds.
    try std.testing.expectError(error.Inkling2SpliceBoundary, splice(device, queue, &schedule, &src_snap, &.{.{ 100, 574 }}));

    // Multi-hole splice: delete [100, 223) and [350, 573) -> delta = 346, new_at = 1254.
    const holes = [_][2]u32{ .{ 100, 223 }, .{ 350, 573 } };
    var spliced = try splice(device, queue, &schedule, &src_snap, &holes);
    defer spliced.free();
    const new_at: usize = old_at - 346;
    try std.testing.expectEqual(new_at, spliced.at);

    var cache = try state.Cache.init(device, 2048, &schedule);
    defer cache.deinit();
    try restore(&cache, queue, &spliced);
    try std.testing.expectEqual(new_at, cache.len);

    const kv_read = try device.buffer(cache.kv.length(), mtl.ResourceOptions.shared);
    defer kv_read.deinit();
    try copyBuf(queue, cache.kv, kv_read, cache.kv.length());
    const kv_bytes = kv_read.slice(u8, cache.kv.length());

    const conv_read = try device.buffer(state.conv_bytes, mtl.ResourceOptions.shared);
    defer conv_read.deinit();
    try copyBuf(queue, cache.conv, conv_read, state.conv_bytes);
    try std.testing.expectEqualSlices(u8, src_bytes[old_size - state.conv_bytes ..], conv_read.slice(u8, state.conv_bytes));

    for (0..state.visit_slots) |slot| {
        const is_g = schedule.at(schedule.visit(@intCast(slot)).layer).kind == .global;
        const ring = cache.ring(slot);
        for (0..2) |side| {
            const base = if (side == 0) cache.key_at[slot] else cache.value_at[slot];
            for (0..heads) |h| {
                const h_base = base + h * ring * row_bytes;
                if (is_g) {
                    for (0..new_at) |r| {
                        const old_pos: u32 = @intCast(if (r < 100) r else if (r < 100 + (350 - 223)) r + 123 else r + 346);
                        const want_tag: u32 = (@as(u32, @intCast(slot)) << 24) | (@as(u32, @intCast(side)) << 23) | (@as(u32, @intCast(h)) << 19) | old_pos;
                        const got_tag = std.mem.readInt(u32, kv_bytes[h_base + (r % ring) * row_bytes ..][0..4], .little);
                        try std.testing.expectEqual(want_tag, got_tag);
                    }
                } else {
                    for (1..sliding_kept + 1) |d| {
                        const old_pos: u32 = @intCast(old_at - d);
                        const new_pos = new_at - d;
                        const want_tag: u32 = (@as(u32, @intCast(slot)) << 24) | (@as(u32, @intCast(side)) << 23) | (@as(u32, @intCast(h)) << 19) | old_pos;
                        const got_tag = std.mem.readInt(u32, kv_bytes[h_base + (new_pos % ring) * row_bytes ..][0..4], .little);
                        try std.testing.expectEqual(want_tag, got_tag);
                    }
                }
            }
        }
    }

    // Source snapshot is never mutated.
    const src_verify = try device.buffer(old_size, mtl.ResourceOptions.shared);
    defer src_verify.deinit();
    try copyBuf(queue, src_snap.buf, src_verify, old_size);
    try std.testing.expectEqualSlices(u8, src_bytes, src_verify.slice(u8, old_size));
}
