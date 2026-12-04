//! DFlash 2 Metal scratch arenas, per-stream K/V ring buffers, and GPU-private prompt-cache snapshots.
const std = @import("std");
const mtl = @import("metal");
const w = @import("dflash2_weights.zig");
const k = @import("dflash2_kernels.zig");
const st = @import("state.zig");

pub const absorb_rows: usize = 256;
pub const max_chunks: usize = (w.window_size + w.block_size + 127) / 128;
pub const max_batch_streams: usize = k.max_batch;
pub const min_buffer_bytes: usize = 16;
pub const max_context: u64 = 1048576;
pub const tap_row_bytes: usize = st.feature_row_bytes;
pub const row_bytes: usize = w.kv_width * 2;
pub const layer_row_bytes: u64 = @as(u64, w.layers_n) * 2 * row_bytes;
pub const Tail = struct { buf: mtl.Buffer, off: usize = 0 };

pub const scratch_fields = [_][]const u8{
    "ids",  "resid", "x",  "xc",   "dyn", "q_raw", "k_raw",  "v_raw", "q",    "kb",  "vb",  "part",
    "attn", "y",     "yc", "gate", "up",  "act",   "logits", "hid",   "tval", "tid", "seq", "taps",
    "fcx",  "hctx",  "ck", "cv",
};

pub fn scratchSizes(max_streams: usize) [scratch_fields.len]usize {
    const streams = @max(@as(usize, 1), @min(max_streams, max_batch_streams));
    const n = streams * w.block_size;
    const a = absorb_rows;
    const bf = 2;
    return .{
        n * 4,
        n * w.hidden * 4,
        n * w.hidden * bf,
        n * w.hidden * bf,
        n * w.dyn_width * bf,
        n * w.query_width * bf,
        n * w.kv_width * bf,
        n * w.kv_width * bf,
        n * w.query_width * bf,
        n * w.kv_width * bf,
        n * w.kv_width * bf,
        n * w.q_heads * max_chunks * 132 * 4,
        n * w.query_width * bf,
        n * w.hidden * bf,
        n * w.hidden * bf,
        n * w.intermediate * bf,
        n * w.intermediate * bf,
        n * w.intermediate * bf,
        n * w.padded_vocab * bf,
        n * w.rank * bf,
        n * w.top_k * 4,
        n * w.top_k * 4,
        n * 4,
        if (streams > 1) a * w.taps_n * w.hidden * bf else 0,
        a * w.hidden * bf,
        a * w.hidden * bf,
        a * w.kv_width * bf,
        a * w.kv_width * bf,
    };
}

pub fn scratchBytes(max_streams: usize) u64 {
    var total: u64 = 0;
    for (scratchSizes(max_streams)) |s| total += @max(s, min_buffer_bytes);
    return total;
}

pub fn streamBytes() u64 {
    return @as(u64, w.layers_n) * 2 * w.ring_size * row_bytes;
}

pub const Scratch = struct {
    ids: mtl.Buffer,
    resid: mtl.Buffer,
    x: mtl.Buffer,
    xc: mtl.Buffer,
    dyn: mtl.Buffer,
    q_raw: mtl.Buffer,
    k_raw: mtl.Buffer,
    v_raw: mtl.Buffer,
    q: mtl.Buffer,
    kb: mtl.Buffer,
    vb: mtl.Buffer,
    part: mtl.Buffer,
    attn: mtl.Buffer,
    y: mtl.Buffer,
    yc: mtl.Buffer,
    gate: mtl.Buffer,
    up: mtl.Buffer,
    act: mtl.Buffer,
    logits: mtl.Buffer,
    hid: mtl.Buffer,
    tval: mtl.Buffer,
    tid: mtl.Buffer,
    seq: mtl.Buffer,
    /// Re-packed tap staging buffer when multi-stream absorb is non-contiguous; never indexed when max_streams == 1.
    taps: mtl.Buffer,
    fcx: mtl.Buffer,
    hctx: mtl.Buffer,
    ck: mtl.Buffer,
    cv: mtl.Buffer,

    pub fn init(device: mtl.Device, max_streams: usize) !Scratch {
        @setEvalBranchQuota(10_000);
        const ns = scratchSizes(max_streams);
        var s: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (scratch_fields, 0..) |f, i| if (i < made) @field(s, f).deinit();
        inline for (scratch_fields, 0..) |f, i| {
            @field(s, f) = try device.buffer(@max(ns[i], min_buffer_bytes), mtl.ResourceOptions.shared);
            made += 1;
        }
        return s;
    }

    pub fn bytes(s: *const Scratch) u64 {
        var total: u64 = 0;
        inline for (scratch_fields) |f| total += @field(s, f).length();
        return total;
    }

    pub fn deinit(s: *Scratch) void {
        inline for (scratch_fields) |f| @field(s, f).deinit();
        s.* = undefined;
    }
};

pub const Lane = struct {
    k: [w.layers_n]mtl.Buffer,
    v: [w.layers_n]mtl.Buffer,
    from: u64 = 0,
    end: u64 = 0,
    held: [w.block_size - 1]u32 = @splat(0),
    probs: [w.block_size - 1]f32 = @splat(0),
    held_len: u32 = 0,
    probs_valid: bool = false,
    sampled: bool = false,

    pub fn init(device: mtl.Device) !Lane {
        var l: Lane = .{ .k = undefined, .v = undefined };
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        };
        for (0..w.layers_n) |i| {
            l.k[i] = try device.buffer(w.ring_size * row_bytes, mtl.ResourceOptions.private);
            l.v[i] = device.buffer(w.ring_size * row_bytes, mtl.ResourceOptions.private) catch |err| {
                l.k[i].deinit();
                return err;
            };
            made += 1;
        }
        return l;
    }

    pub fn deinit(l: *Lane) void {
        for (0..w.layers_n) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        }
        l.* = undefined;
    }
};

pub const AbsorbSeg = struct { lane: *const Lane, src: mtl.Buffer, src_off: usize, pos0: u64, rows: usize };
pub const AbsorbWork = struct { lane: *Lane, prev_end: u64, start: u64, keep_from: u64, end: u64, src: mtl.Buffer, offset: usize };
pub const Block = struct { lane: *const Lane, pending: u32, anchor: u64 };

/// Reset a lane back to position zero with no held drafts after a reset or failed restore.
pub fn clearLane(lane: *Lane) void {
    lane.from = 0;
    lane.end = 0;
    lane.held_len = 0;
    lane.probs_valid = false;
    lane.sampled = false;
}

/// Resolve an unabsorbed prompt-end or multi-stream tail tap row when `lane_end + 1 == at_pos`.
pub fn resolveTailTap(tap: st.Tap, at_pos: u32, lane_end: u64, tap_gen: u64) !?Tail {
    if (lane_end == at_pos) return null;
    if (lane_end + 1 != at_pos) return error.SnapshotOutOfStep;
    const buf = tap.buf orelse return error.SnapshotOutOfStep;
    if (tap.gen) |g| if (g != tap_gen) return error.StaleInkling2Taps;
    if (lane_end < tap.start) return error.SnapshotOutOfStep;
    const rows_before = std.math.cast(usize, lane_end - tap.start) orelse return error.SnapshotOutOfStep;
    if (rows_before >= tap.rows) return error.SnapshotOutOfStep;
    const delta = std.math.mul(usize, rows_before, tap_row_bytes) catch return error.SnapshotOutOfStep;
    const src_off = std.math.add(usize, tap.off, delta) catch return error.SnapshotOutOfStep;
    const src_end = std.math.add(usize, src_off, tap_row_bytes) catch return error.SnapshotOutOfStep;
    if (src_end > buf.length()) return error.SnapshotOutOfStep;
    return .{ .buf = buf, .off = src_off };
}

pub fn exactSnapBytes(rows: usize, has_tail: bool) u64 {
    return @as(u64, rows) * layer_row_bytes + if (has_tail) @as(u64, tap_row_bytes) else 0;
}

/// Upper bound on GPU-private snapshot bytes at `at` tokens (includes optional unabsorbed prompt-end tap row).
pub fn snapBytes(at: usize) u64 {
    return exactSnapBytes(@min(at, w.window_size), true);
}

/// Compact GPU-private snapshot of DFlash 2's active sliding K/V window [from, end) and optional tail tap.
pub const Snap = struct {
    buf: ?mtl.Buffer = null,
    from: u64,
    end: u64,
    bytes_held: u64,
    tail_off: ?usize = null,
    freed: bool = false,
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn bytes(at: usize) u64 {
        return snapBytes(at);
    }

    pub fn free(s: *Snap) void {
        if (!s.freed) {
            s.setResident(null);
            if (s.buf) |b| b.deinit();
            s.buf = null;
            s.freed = true;
        }
    }

    pub fn deinit(s: *Snap) void {
        s.free();
    }

    pub fn setResident(s: *Snap, hook: ?mtl.ResidencySet.Follow) void {
        if (s.freed) return;
        const b = s.buf orelse return;
        if (s.follow) |f| f.leave(f.ctx, b);
        s.follow = hook;
        if (hook) |f| f.join(f.ctx, b);
    }

    pub fn save(device: mtl.Device, queue: mtl.Queue, lane: *const Lane, tail: ?Tail) !Snap {
        if (lane.from > lane.end or lane.end > max_context) return error.DFlash2SnapshotGeometry;
        for (0..w.layers_n) |i| {
            if (lane.k[i].length() < w.ring_size * row_bytes or lane.v[i].length() < w.ring_size * row_bytes) {
                return error.DFlash2SnapshotGeometry;
            }
        }
        if (tail) |t| {
            const tap_end = std.math.add(usize, t.off, tap_row_bytes) catch return error.DFlash2SnapshotGeometry;
            if (tap_end > t.buf.length()) return error.DFlash2SnapshotGeometry;
        }
        const save_from: u64 = @max(lane.from, lane.end -| w.window_size);
        const live_u64 = lane.end - save_from;
        if (live_u64 > w.window_size) return error.DFlash2SnapshotGeometry;
        const live_rows: usize = @intCast(live_u64);
        const has_tail = tail != null;
        const size = exactSnapBytes(live_rows, has_tail);
        if (size == 0) {
            return .{ .buf = null, .from = save_from, .end = lane.end, .bytes_held = 0, .tail_off = null };
        }
        const tail_off: ?usize = if (has_tail) @intCast(size - tap_row_bytes) else null;
        const buf = try device.buffer(@intCast(size), mtl.ResourceOptions.private);
        errdefer buf.deinit();
        try blitSnap(queue, lane, buf, save_from, live_rows, tail, tail_off, false, "save");
        return .{ .buf = buf, .from = save_from, .end = lane.end, .bytes_held = size, .tail_off = tail_off };
    }

    pub fn restore(lane: *Lane, queue: mtl.Queue, snap: *const Snap) !void {
        if (snap.freed or lane.end != 0 or lane.from != 0 or snap.from > snap.end or snap.end > max_context) {
            return error.DFlash2SnapshotGeometry;
        }
        const live_u64 = snap.end - snap.from;
        if (live_u64 > w.window_size) return error.DFlash2SnapshotGeometry;
        const live_rows: usize = @intCast(live_u64);
        const kv_bytes = exactSnapBytes(live_rows, false);
        const need = exactSnapBytes(live_rows, snap.tail_off != null);
        if (snap.bytes_held < need) return error.DFlash2SnapshotGeometry;
        for (0..w.layers_n) |i| {
            if (lane.k[i].length() < w.ring_size * row_bytes or lane.v[i].length() < w.ring_size * row_bytes) {
                return error.DFlash2SnapshotGeometry;
            }
        }
        if (need > 0) {
            const buf = snap.buf orelse return error.DFlash2SnapshotGeometry;
            if (buf.length() < need) return error.DFlash2SnapshotGeometry;
            if (snap.tail_off) |to| {
                if (to < kv_bytes) return error.DFlash2SnapshotGeometry;
                const tail_end = std.math.add(usize, to, tap_row_bytes) catch return error.DFlash2SnapshotGeometry;
                if (tail_end > snap.bytes_held or tail_end > buf.length()) return error.DFlash2SnapshotGeometry;
            }
            if (live_rows > 0) try blitSnap(queue, lane, buf, snap.from, live_rows, null, null, true, "restore");
        } else if (snap.tail_off != null) {
            return error.DFlash2SnapshotGeometry;
        }
        lane.from = snap.from;
        lane.end = snap.end;
        lane.held_len = 0;
    }
};

fn blitSnap(
    queue: mtl.Queue,
    lane: *const Lane,
    snap_buf: mtl.Buffer,
    save_from: u64,
    live_rows: usize,
    tail: ?Tail,
    tail_off: ?usize,
    restoring: bool,
    comptime what: []const u8,
) !void {
    if (live_rows == 0 and (restoring or tail == null)) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    var at: usize = 0;
    if (live_rows > 0) {
        const start_slot: usize = @intCast(save_from % w.ring_size);
        const first_rows = @min(live_rows, w.ring_size - start_slot);
        const second_rows = live_rows - first_rows;
        const first_off = start_slot * row_bytes;
        const first_bytes = first_rows * row_bytes;
        const second_bytes = second_rows * row_bytes;
        for (0..w.layers_n) |i| {
            for ([_]mtl.Buffer{ lane.k[i], lane.v[i] }) |ring_buf| {
                if (restoring) {
                    e.copy(snap_buf, at, ring_buf, first_off, first_bytes);
                    if (second_bytes > 0) e.copy(snap_buf, at + first_bytes, ring_buf, 0, second_bytes);
                } else {
                    e.copy(ring_buf, first_off, snap_buf, at, first_bytes);
                    if (second_bytes > 0) e.copy(ring_buf, 0, snap_buf, at + first_bytes, second_bytes);
                }
                at += first_bytes + second_bytes;
            }
        }
    }
    if (!restoring) {
        if (tail) |t| e.copy(t.buf, t.off, snap_buf, tail_off.?, tap_row_bytes);
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop DFlash2 snapshot {s}: {s}", .{ what, msg });
        return error.GpuFailed;
    }
}

comptime {
    if (w.window_size != 2048 or w.ring_size != 2176 or layer_row_bytes != 20480) {
        @compileError("DFlash2 ring geometry drift");
    }
    if (st.feature_row_bytes != tap_row_bytes) {
        @compileError("DFlash2 tail tap row bytes mismatch");
    }
}
