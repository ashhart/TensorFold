//! Prompt-state snapshots for Dory 1.0 on Metal: full layers [0..at), sliding rings live window [at-|W..at).
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const schedule = @import("schedule.zig");
const st = @import("metal_state.zig");

const Config = cfg.Config;
const Schedule = schedule.Schedule;

/// One kept target-model prompt prefix state on the GPU (private Metal buffer).
pub const Snap = struct {
    buf: mtl.Buffer,
    at: u32,
    bytes: u64,
    caches: usize,
    loops: u32,
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn setResident(self: *Snap, hook: ?mtl.ResidencySet.Follow) void {
        if (self.follow) |f| f.leave(f.ctx, self.buf);
        self.follow = hook;
        if (hook) |f| f.join(f.ctx, self.buf);
    }

    pub fn deinit(self: *Snap) void {
        self.setResident(null);
        self.buf.deinit();
    }
};

const Piece = struct {
    off: usize,
    len: usize,
    mirror_off: ?usize = null,
};

fn ringPieces(base: usize, mirror_base: ?usize, ring_len: usize, width: usize, lo: usize, hi: usize, out: *std.ArrayList(Piece), gpa: std.mem.Allocator) !void {
    if (hi <= lo) return;
    const first = lo % ring_len;
    const n = @min(hi - lo, ring_len - first);
    try out.append(gpa, .{
        .off = base + first * width,
        .len = n * width,
        .mirror_off = if (mirror_base) |mb| mb + first * width else null,
    });
    if (n < hi - lo) {
        try out.append(gpa, .{
            .off = base,
            .len = (hi - lo - n) * width,
            .mirror_off = mirror_base,
        });
    }
}

fn collectPieces(c: Config, sched: Schedule, cache: *const st.Cache, at: usize, out: *std.ArrayList(Piece), gpa: std.mem.Allocator) !void {
    const row: usize = c.kvDim() * 2;
    const mirror_r1 = cache.r1_out_start != cache.out_start and cache.r1_out_count > 0;
    for (0..sched.caches) |i| {
        const mirror_idx: ?usize = if (mirror_r1 and i >= cache.out_start and i < cache.out_start + cache.r1_out_count)
            cache.r1_out_start + (i - cache.out_start)
        else
            null;
        const k_base = cache.keys(i);
        const v_base = cache.values(i);
        const mk_base: ?usize = if (mirror_idx) |mi| cache.keys(mi) else null;
        const mv_base: ?usize = if (mirror_idx) |mi| cache.values(mi) else null;
        if (sched.cache_kind[i] == .sliding) {
            const lo = slidingLo(c, at);
            const ring_len = cache.ring(i);
            try ringPieces(k_base, mk_base, ring_len, row, lo, at, out, gpa);
            try ringPieces(v_base, mv_base, ring_len, row, lo, at, out, gpa);
        } else {
            const len = at * row;
            if (len > 0) {
                try out.append(gpa, .{ .off = k_base, .len = len, .mirror_off = mk_base });
                try out.append(gpa, .{ .off = v_base, .len = len, .mirror_off = mv_base });
            }
        }
    }
}

pub fn slidingLo(c: Config, at: usize) usize {
    const raw = at -| c.window;
    return if (c.window >= 128) raw & ~@as(usize, 127) else raw;
}

/// GPU bytes required to snapshot a Dory Cache at `at` tokens (r1_out mirrors are deduplicated).
pub fn bytes(c: Config, sched: Schedule, at: usize) u64 {
    const per_tok: u64 = st.tokenBytes(c);
    var total: u64 = 0;
    for (0..sched.caches) |i| {
        total += if (sched.cache_kind[i] == .sliding)
            @as(u64, at - slidingLo(c, at)) * per_tok
        else
            @as(u64, at) * per_tok;
    }
    return total;
}

/// Copy `cache` state at `cache.len` into a newly allocated private snapshot buffer.
pub fn save(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, c: Config, sched: Schedule, cache: *const st.Cache) !Snap {
    const at = cache.len;
    const n = bytes(c, sched, at);
    const buf = try device.buffer(@intCast(@max(n, 16)), mtl.ResourceOptions.private);
    errdefer buf.deinit();
    if (n > 0) try copy(gpa, queue, c, sched, cache, at, buf, true);
    return .{
        .buf = buf,
        .at = @intCast(at),
        .bytes = n,
        .caches = sched.caches,
        .loops = @intCast(c.loops),
    };
}

/// Restore `snap` into an empty `cache` whose capacity exceeds `snap.at`.
pub fn restore(gpa: std.mem.Allocator, queue: mtl.Queue, c: Config, sched: Schedule, snap: *const Snap, cache: *st.Cache) !void {
    if (snap.at == 0 or snap.at >= cache.capacity or snap.caches != sched.caches or snap.loops != c.loops)
        return error.DorySnapshotGeometry;
    if (snap.bytes > 0) try copy(gpa, queue, c, sched, cache, snap.at, snap.buf, false);
    cache.len = snap.at;
    cache.r1_out_synced = snap.at;
    cache.r1_len = 0;
}

fn copy(gpa: std.mem.Allocator, queue: mtl.Queue, c: Config, sched: Schedule, cache: *const st.Cache, at_pos: usize, buf: mtl.Buffer, out: bool) !void {
    var list: std.ArrayList(Piece) = .empty;
    defer list.deinit(gpa);
    try collectPieces(c, sched, cache, at_pos, &list, gpa);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    var snap_off: usize = 0;
    for (list.items) |p| {
        if (p.len == 0) continue;
        if (out) {
            e.copy(cache.kv, p.off, buf, snap_off, p.len);
        } else {
            e.copy(buf, snap_off, cache.kv, p.off, p.len);
            if (p.mirror_off) |mo| e.copy(buf, snap_off, cache.kv, mo, p.len);
        }
        snap_off += p.len;
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("dory snap blit failed: {s}", .{msg});
        return error.GpuFailed;
    }
}

test "Dory Metal snapshot piece sums match bytes across sliding wraps and 256K contexts" {
    var c: Config = .{
        .vocab = 256,
        .hidden = 2560,
        .intermediate = 7168,
        .heads = 16,
        .kv_heads = 4,
        .head_dim = 256,
        .sublayers = 36,
        .input = 4,
        .recurrent = 20,
        .output = 12,
        .loops = 2,
        .window = 1024,
        .theta_sliding = 1e4,
        .theta_full = 1e7,
        .std = 0.0177,
        .alpha_init = 0.05,
        .gate_init = @sqrt(@as(f64, 2560)),
        .positions = 262144,
        .quant = .bf16,
    };
    for (0..c.sublayers) |i| c.kinds[i] = if (i % 4 == 3) .full else .sliding;
    const sched = schedule.build(c);
    const ring = st.slidingRing(c.window, 2048);
    var cache: st.Cache = .{
        .kv = undefined,
        .logits = undefined,
        .caches = sched.caches,
        .out_start = sched.caches - st.outputCacheCount(c),
        .r1_out_start = sched.caches,
        .r1_out_count = st.outputCacheCount(c),
        .kv_dim = c.kvDim(),
        .vocab = c.vocab,
        .capacity = 262160,
    };
    var off: usize = 0;
    const per_tok = st.tokenBytes(c);
    for (0..sched.caches) |i| {
        const full = sched.cache_kind[i] == .full;
        const slots = if (full) st.fullSlots(cache.capacity) else ring;
        cache.cache_at[i] = off;
        cache.cache_slots[i] = slots;
        cache.cache_ring[i] = if (full) 0 else ring;
        off += slots * per_tok;
    }
    for (0..cache.r1_out_count) |oi| {
        const src_i = cache.out_start + oi;
        const dst_i = sched.caches + oi;
        const full = sched.cache_kind[src_i] == .full;
        const slots = if (full) st.fullSlots(cache.capacity) else ring;
        cache.cache_at[dst_i] = off;
        cache.cache_slots[dst_i] = slots;
        cache.cache_ring[dst_i] = if (full) 0 else ring;
        off += slots * per_tok;
    }
    for ([_]usize{ 5, 300, 1024, 2600, 8812, 32768, 63812, 131072, 262144 }) |at| {
        var list: std.ArrayList(Piece) = .empty;
        defer list.deinit(std.testing.allocator);
        try collectPieces(c, sched, &cache, at, &list, std.testing.allocator);
        var sum: u64 = 0;
        for (list.items) |p| sum += p.len;
        try std.testing.expectEqual(bytes(c, sched, at), sum);
    }
}
