//! Parallel double-buffered async DMA for host-RAM prompt-cache snapshots (`XPU_HOST_CACHE_FAST=1`, stock slab layout).
const std = @import("std");
const builtin = @import("builtin");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const store = @import("xpu_store.zig");
const hc = @import("xpu_host_cache.zig");

const max_tp = ld.max_tp;
const off = store.off;

/// Maximum tensors one rank transfers (linear conv/state, attention and MTP KV, ple_tail, last_streams).
pub const max_rank_ops: usize = 2 * ld.linear_n + 4 * (ld.attn_n + 1) + 2;
/// Maximum copies staged into one buffer before signalling its event on save.
pub const max_pending: usize = 256;
/// Host copies of at least this many bytes split across `copy_threads` threads.
pub const split_min: usize = 8 << 20;
pub const copy_threads: usize = 4;

/// Picks the double-buffered staging chunk cap (8/16/32 MiB) from one rank's snapshot share.
pub fn pipeChunkCap(per_rank: usize, max_cap: usize) usize {
    const want: usize = if (per_rank <= 128 << 20)
        8 << 20
    else if (per_rank <= 384 << 20)
        16 << 20
    else
        32 << 20;
    return @min(want, max_cap);
}

/// One tensor transfer: `len` bytes between device address `dev_ptr` and host slab offset `slab_off`.
pub const TransferOp = struct { dev_ptr: *anyopaque, slab_off: usize, len: usize };

/// One rank's transfers in `xpu_host_cache.slabParts` order.
pub const RankPlan = struct {
    ops: [max_rank_ops]TransferOp = undefined,
    n: usize = 0,

    pub fn slice(p: *const RankPlan) []const TransferOp {
        return p.ops[0..p.n];
    }

    fn add(p: *RankPlan, cur: *hc.SlabCursor, dev_ptr: *anyopaque, len: usize) void {
        p.ops[p.n] = .{ .dev_ptr = dev_ptr, .slab_off = cur.take(len), .len = len };
        p.n += 1;
    }
};

/// Build one transfer plan per rank matching `xpu_host_cache.slabParts` byte for byte and return total slab bytes.
pub fn buildRankPlans(shp: ld.TpShape, has_mtp: bool, at: u32, ranks: anytype, plans: []RankPlan) usize {
    std.debug.assert(plans.len == ranks.len and ranks.len > 0);
    const conv_b: usize = (ld.gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: usize = shp.nv * 128 * 128 * 4;
    const kv_b: usize = @as(usize, at) * shp.nkv * ld.head_dim * 2;
    const ik_b: usize = @as(usize, at) * ld.index_dim * 2;
    const pl_b: usize = @as(usize, (at + 3) / 4) * ld.index_dim * 2;
    const ple_b: usize = ld.ple_tail_n * shp.model.wide() * 2;
    const last_b: usize = shp.model.wide() * 2;
    var cur: hc.SlabCursor = .{};
    for (ranks, plans) |*rs, *p| {
        p.n = 0;
        for (0..shp.model.linear()) |li| {
            p.add(&cur, rs.conv[li], conv_b);
            p.add(&cur, rs.state[li], st_b);
        }
        for (0..shp.model.attention()) |ai| {
            p.add(&cur, rs.kc[ai], kv_b);
            p.add(&cur, rs.vc[ai], kv_b);
            p.add(&cur, rs.ikc[ai], ik_b);
            p.add(&cur, rs.pooled[ai], pl_b);
        }
        p.add(&cur, rs.ple_tail, ple_b);
        p.add(&cur, rs.last_streams, last_b);
        if (has_mtp) {
            p.add(&cur, rs.mtp_kc.?, kv_b);
            p.add(&cur, rs.mtp_vc.?, kv_b);
            p.add(&cur, rs.mtp_ikc.?, ik_b);
            p.add(&cur, rs.mtp_pooled.?, pl_b);
        }
    }
    return cur.total();
}

fn copyPart(dst: []u8, src: []const u8) void {
    @memcpy(dst, src);
}

/// Host memory copy; buffers of `split_min` bytes or more split across `copy_threads` threads.
pub fn hostCopy(dst: []u8, src: []const u8) void {
    std.debug.assert(dst.len == src.len);
    if (dst.len < split_min) return copyPart(dst, src);
    const part = std.mem.alignForward(usize, dst.len / copy_threads, 4096);
    var threads: [copy_threads - 1]?std.Thread = @splat(null);
    var done: usize = 0;
    for (&threads) |*th| {
        const n = @min(part, dst.len - done);
        th.* = std.Thread.spawn(.{}, copyPart, .{ dst[done..][0..n], src[done..][0..n] }) catch null;
        if (th.* == null) copyPart(dst[done..][0..n], src[done..][0..n]);
        done += n;
    }
    copyPart(dst[done..], src[done..]);
    for (threads) |th| if (th) |t| t.join();
}

fn retire(port: anytype, slot: u1) !void {
    try port.wait(slot);
    try port.reset(slot);
}

fn abandon(port: anytype) void {
    port.drain() catch {};
    port.reset(0) catch {};
    port.reset(1) catch {};
}

/// Host slab -> device. Fills one staging buffer while the card reads the other; returns with every copy done.
pub fn restoreRank(port: anytype, ops: []const TransferOp, slab: []const u8) !void {
    errdefer abandon(port);
    const cap = port.staging(0).len;
    std.debug.assert(cap > 0 and cap % 64 == 0 and port.staging(1).len == cap);
    var in_flight: [2]bool = .{ false, false };
    var slot: u1 = 0;
    var used: usize = 0;
    for (ops) |op| {
        var done: usize = 0;
        while (done < op.len) {
            if (used == 0 and in_flight[slot]) {
                try retire(port, slot);
                in_flight[slot] = false;
            }
            const n = @min(cap - used, op.len - done);
            const staged = port.staging(slot)[used..][0..n];
            hostCopy(staged, slab[op.slab_off + done ..][0..n]);
            try port.copy(off(op.dev_ptr, done), staged.ptr, n);
            done += n;
            used = std.mem.alignForward(usize, used + n, 64);
            if (used >= cap) {
                try port.signal(slot);
                in_flight[slot] = true;
                slot ^= 1;
                used = 0;
            }
        }
    }
    if (used > 0) {
        try port.signal(slot);
        in_flight[slot] = true;
        slot ^= 1;
    }
    for (0..2) |_| {
        if (in_flight[slot]) try retire(port, slot);
        slot ^= 1;
    }
}

const Batch = struct {
    const Part = struct { slab_off: usize, staged_off: usize, len: usize };
    parts: [max_pending]Part = undefined,
    n: usize = 0,
};

const Next = struct { op: usize = 0, done: usize = 0 };

fn queueSave(port: anytype, ops: []const TransferOp, next: *Next, batch: *Batch, slot: u1) !void {
    const staging = port.staging(slot);
    var used: usize = 0;
    batch.n = 0;
    while (next.op < ops.len and batch.n < max_pending and used < staging.len) {
        const op = ops[next.op];
        if (next.done >= op.len) {
            next.* = .{ .op = next.op + 1 };
            continue;
        }
        const n = @min(staging.len - used, op.len - next.done);
        try port.copy(staging.ptr + used, off(op.dev_ptr, next.done), n);
        batch.parts[batch.n] = .{ .slab_off = op.slab_off + next.done, .staged_off = used, .len = n };
        batch.n += 1;
        used = std.mem.alignForward(usize, used + n, 64);
        next.done += n;
    }
    if (batch.n > 0) try port.signal(slot);
}

/// Device -> host slab. The card fills one staging buffer while the host copies the other out.
pub fn saveRank(port: anytype, ops: []const TransferOp, slab: []u8) !void {
    errdefer abandon(port);
    const cap = port.staging(0).len;
    std.debug.assert(cap > 0 and cap % 64 == 0 and port.staging(1).len == cap);
    var batches: [2]Batch = .{ .{}, .{} };
    var next: Next = .{};
    try queueSave(port, ops, &next, &batches[0], 0);
    try queueSave(port, ops, &next, &batches[1], 1);
    var slot: u1 = 0;
    while (batches[slot].n > 0) {
        try retire(port, slot);
        const staging = port.staging(slot);
        for (batches[slot].parts[0..batches[slot].n]) |p| {
            hostCopy(slab[p.slab_off..][0..p.len], staging[p.staged_off..][0..p.len]);
        }
        try queueSave(port, ops, &next, &batches[slot], slot);
        slot ^= 1;
    }
}

pub const Direction = enum { save, restore };

/// Runs every rank's pipeline concurrently (rank 0 on the calling thread) and joins all threads.
pub fn transfer(comptime Port: type, dir: Direction, ports: []Port, plans: []const RankPlan, slab: []u8) !void {
    std.debug.assert(ports.len == plans.len and ports.len > 0 and ports.len <= max_tp);
    const Rank = struct {
        fn run(d: Direction, port: *Port, plan: *const RankPlan, host: []u8, failed: *?anyerror) void {
            const res = switch (d) {
                .save => saveRank(port, plan.slice(), host),
                .restore => restoreRank(port, plan.slice(), host),
            };
            res catch |err| {
                failed.* = err;
            };
        }
    };
    var failed: [max_tp]?anyerror = @splat(null);
    var threads: [max_tp]?std.Thread = @splat(null);
    for (1..ports.len) |rk| {
        threads[rk] = std.Thread.spawn(.{}, Rank.run, .{ dir, &ports[rk], &plans[rk], slab, &failed[rk] }) catch null;
    }
    Rank.run(dir, &ports[0], &plans[0], slab, &failed[0]);
    for (1..ports.len) |rk| {
        if (threads[rk]) |t| t.join() else Rank.run(dir, &ports[rk], &plans[rk], slab, &failed[rk]);
    }
    for (failed) |f| if (f) |err| return err;
}

const ZePort = struct {
    d: *store.Dev,
    state: *hc.fast.Slot,
    chunk_cap: usize,

    pub fn staging(p: *ZePort, slot: u1) []u8 {
        const raw = if (slot == 0) p.d.snap_staging else p.state.second;
        return raw[0..@min(raw.len, p.chunk_cap)];
    }

    pub fn copy(p: *ZePort, dst: *anyopaque, src: *const anyopaque, len: usize) !void {
        try ze.check(p.d.g.api.zeCommandListAppendMemoryCopy(p.d.list, dst, src, len, null, 0, null));
    }

    pub fn signal(p: *ZePort, slot: u1) !void {
        try ze.check(p.d.g.api.zeCommandListAppendSignalEvent(p.d.list, p.state.events[slot]));
    }

    pub fn wait(p: *ZePort, slot: u1) !void {
        try ze.check(p.d.g.api.zeEventHostSynchronize(p.state.events[slot], std.math.maxInt(u64)));
    }

    pub fn reset(p: *ZePort, slot: u1) !void {
        try ze.check(p.d.g.api.zeEventHostReset(p.state.events[slot]));
    }

    pub fn drain(p: *ZePort) !void {
        try ze.check(p.d.g.api.zeCommandListHostSynchronize(p.d.list, std.math.maxInt(u64)));
    }
};

fn openPorts(r: anytype, context: *hc.fast.Context, total: usize, out: *[max_tp]ZePort) ![]ZePort {
    const per_rank = total / @max(r.tp, 1);
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        defer r.gpus[rk] = d.g;
        try context.slots[rk].pipeline(d);
        out[rk] = .{ .d = d, .state = &context.slots[rk], .chunk_cap = pipeChunkCap(per_rank, d.snap_staging.len) };
    }
    return out[0..r.tp];
}

/// Save `s` into a page-aligned host slab via per-rank double-buffered async DMA pipelines.
pub fn saveFast(r: anytype, context: *hc.fast.Context, sn: anytype, s: anytype, at: u32) !void {
    var plans: [max_tp]RankPlan = undefined;
    const total = buildRankPlans(r.shp, r.has_mtp, at, s.ranks[0..r.tp], plans[0..r.tp]);
    var port_buf: [max_tp]ZePort = undefined;
    const ports = try openPorts(r, context, total, &port_buf);
    const slab = try std.heap.page_allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(4096), total);
    errdefer std.heap.page_allocator.free(slab);
    if (comptime builtin.os.tag == .linux) {
        if (slab.len >= 2 << 20) _ = std.os.linux.madvise(slab.ptr, slab.len, std.os.linux.MADV.HUGEPAGE);
    }
    try transfer(ZePort, .save, ports, plans[0..r.tp], slab);
    sn.host_slab = slab;
}

/// Restore `s` from `sn.host_slab` via per-rank double-buffered async DMA pipelines.
pub fn restoreFast(r: anytype, context: *hc.fast.Context, sn: anytype, s: anytype) !void {
    const slab = sn.host_slab.?;
    var plans: [max_tp]RankPlan = undefined;
    const total = buildRankPlans(r.shp, r.has_mtp, sn.at, s.ranks[0..r.tp], plans[0..r.tp]);
    if (total != slab.len) return error.SnapshotShapeMismatch;
    var port_buf: [max_tp]ZePort = undefined;
    const ports = try openPorts(r, context, total, &port_buf);
    try transfer(ZePort, .restore, ports, plans[0..r.tp], slab);
    if (r.df) |df| {
        try df.resetSeq(&r.devs[0], &s.df);
        r.gpus[0] = r.devs[0].g;
        try r.devs[0].sync();
    }
    s.pos = sn.at;
    s.history = sn.history;
    s.win_open = false;
    s.win_rows = 0;
}
