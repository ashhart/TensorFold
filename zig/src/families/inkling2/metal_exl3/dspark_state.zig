//! Fixed eight-row DSpark scratch and committed-only per-stream context rings.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("dspark_kernels.zig");
const host = @import("../dspark_lanes.zig");
const base = @import("../metal/dspark_state.zig");

pub const hidden = base.hidden;
pub const query = base.query;
pub const kv = base.kv;
pub const intermediate = base.intermediate;
pub const rank = base.rank;
pub const vocabulary = base.vocabulary;
pub const block = base.block;
pub const absorb_rows = base.absorb_rows;
pub const local_ring = base.local_ring;
pub const tap_row_bytes = base.tap_row_bytes;

const fields = [_][]const u8{
    "ids",    "resid", "next_resid", "x",    "y",     "q_raw", "k_raw", "v_raw", "q",     "kb",         "vb", "attn",
    "gate",   "up",    "act",        "base", "fused", "ck",    "cv",    "kappa", "state", "next_state", "z",  "lambda",
    "logits",
};

fn sizes() [fields.len]usize {
    const r = block;
    const a = absorb_rows;
    const b = 2;
    return .{
        r * 4,                r * hidden * b,     r * hidden * b,       r * hidden * b,       r * hidden * b,
        r * query * b,        r * kv * b,         r * kv * b,           r * query * b,        r * kv * b,
        r * kv * b,           r * query * b,      r * intermediate * b, r * intermediate * b, r * intermediate * b,
        (r - 1) * 201024 * b, 4 * a * hidden * b, a * kv * b,           a * kv * b,           (r - 1) * 3 * rank * 4,
        rank * b,             rank * b,           3 * rank * b,         rank * b,             vocabulary * b,
    };
}

pub fn scratchBytes() usize {
    var bytes: usize = 0;
    for (sizes()) |n| bytes += n;
    return bytes;
}

pub const Scratch = struct {
    ids: mtl.Buffer,
    resid: mtl.Buffer,
    next_resid: mtl.Buffer,
    x: mtl.Buffer,
    y: mtl.Buffer,
    q_raw: mtl.Buffer,
    k_raw: mtl.Buffer,
    v_raw: mtl.Buffer,
    q: mtl.Buffer,
    kb: mtl.Buffer,
    vb: mtl.Buffer,
    attn: mtl.Buffer,
    gate: mtl.Buffer,
    up: mtl.Buffer,
    act: mtl.Buffer,
    base: mtl.Buffer,
    fused: mtl.Buffer,
    ck: mtl.Buffer,
    cv: mtl.Buffer,
    kappa: mtl.Buffer,
    state: mtl.Buffer,
    next_state: mtl.Buffer,
    z: mtl.Buffer,
    lambda: mtl.Buffer,
    logits: mtl.Buffer,

    pub fn init(device: mtl.Device) !Scratch {
        @setEvalBranchQuota(10_000);
        const ns = sizes();
        var s: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (fields, 0..) |f, i| if (i < made) @field(s, f).deinit();
        inline for (fields, 0..) |f, i| {
            @field(s, f) = try device.buffer(@max(ns[i], 16), mtl.ResourceOptions.shared);
            made += 1;
        }
        return s;
    }

    pub fn deinit(s: *Scratch) void {
        inline for (fields) |f| @field(s, f).deinit();
        s.* = undefined;
    }
};
/// A global ring's rows come this many at a time.
pub const global_step = base.global_step;
pub const globalRing = base.globalRing;

/// The attention scratch: a score a (row, head) and key, or the tensor-unit path's partials where they need more.
pub fn scoreBytes(capacity: usize) u64 {
    const chunks = @max(capacity, 1024) / kernels.units_chunk + 2;
    return @max(@as(u64, 8 * 24 * 4) * (capacity + block), kernels.unitsBytes(chunks));
}

pub const laneFixedBytes = base.laneFixedBytes;
pub const laneTokenBytes = base.laneTokenBytes;
pub const laneBytes = base.laneBytes;

pub const Lane = struct {
    k: [3]mtl.Buffer,
    v: [3]mtl.Buffer,
    rings: [3]usize,
    newest: mtl.Buffer,
    from: u64 = 0,
    end: u64 = 0,
    held: [7]u32 = @splat(0),
    held_len: u32 = 0,
    /// TF_INK_DRAFT_CONF: each held draft's own softmax chance and its lead over the runner-up logit.
    conf: [7]f32 = @splat(0),
    lead: [7]f32 = @splat(0),
    conf_len: u32 = 0,

    pub fn init(device: mtl.Device, capacity: usize) !Lane {
        if (capacity == 0 or capacity > 1048576) return error.DSparkLaneGeometry;
        var l: Lane = .{ .k = undefined, .v = undefined, .rings = host.rings(capacity), .newest = undefined };
        try base.initLaneBuffers(device, l.rings, &l.k, &l.v, &l.newest);
        return l;
    }

    pub fn deinit(l: *Lane) void {
        base.deinitLaneBuffers(&l.k, &l.v, &l.newest);
        l.* = undefined;
    }
};

const exactSnapBytes = base.exactSnapBytes;
pub const snapBytes = base.snapBytes;

/// Compact GPU-private snapshot of a DSpark lane's live K/V rings, newest fused row, and optional tail tap.
pub const Snap = struct {
    buf: mtl.Buffer,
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

    pub fn save(device: mtl.Device, queue: mtl.Queue, lane: *const Lane, tail_tap: ?mtl.Buffer) !Snap {
        const end: usize = @intCast(lane.end);
        if (end > lane.rings[1] or lane.rings[0] != local_ring or lane.rings[2] != local_ring or lane.from > lane.end) {
            return error.DSparkSnapshotGeometry;
        }
        const has_tail = tail_tap != null;
        const size = exactSnapBytes(end, has_tail);
        const tail_off: ?usize = if (has_tail) @intCast(size - tap_row_bytes) else null;
        const buf = try device.buffer(@intCast(size), mtl.ResourceOptions.private);
        errdefer buf.deinit();
        const tail: ?base.Tail = if (tail_tap) |src| .{ .buf = src } else null;
        try base.blitSnap(queue, lane, buf, end, tail, tail_off, false, "save");
        return .{ .buf = buf, .from = lane.from, .end = lane.end, .bytes_held = size, .tail_off = tail_off };
    }

    pub fn restore(lane: *Lane, queue: mtl.Queue, snap: *const Snap) !void {
        const end: usize = @intCast(snap.end);
        const need = exactSnapBytes(end, snap.tail_off != null);
        if (snap.freed or lane.end != 0 or lane.from != 0 or end > lane.rings[1] or lane.rings[0] != local_ring or lane.rings[2] != local_ring or snap.bytes_held < need) {
            return error.DSparkSnapshotGeometry;
        }
        try base.blitSnap(queue, lane, snap.buf, end, null, null, true, "restore");
        lane.from = snap.from;
        lane.end = snap.end;
        lane.held_len = 0;
    }
};

comptime {
    if (local_ring != 1152 or laneTokenBytes() != 4096) @compileError("DSpark ring geometry drift");
}

test "DSpark stream accounting includes sliding, global and shared attention scratch" {
    try std.testing.expectEqual(@as(u64, 9_437_184 + 4608), laneFixedBytes());
    try std.testing.expectEqual(laneFixedBytes() + 128 * 4096, laneBytes(1));
    try std.testing.expectEqual(laneFixedBytes() + 1152 * 4096, laneBytes(1025));
    try std.testing.expectEqual(@as(u64, 768 * 1032), scoreBytes(1024));
    try std.testing.expect(Snap.bytes(0) >= exactSnapBytes(0, false));
    try std.testing.expect(Snap.bytes(1) >= exactSnapBytes(0, true));
    try std.testing.expect(Snap.bytes(1024) >= exactSnapBytes(1024, false));
    try std.testing.expect(Snap.bytes(2048) >= exactSnapBytes(2047, true));
    try std.testing.expectEqual(@as(u64, (2048 + 2 * local_ring) * 4096 + hidden * 2 + tap_row_bytes), Snap.bytes(2048));
    // Ring and scores bytes are reserved with the target cache before the lane opens.
}
