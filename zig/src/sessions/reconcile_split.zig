//! Multi-rank NVMe restart reconcile: keep only conversations whose shards every rank holds.

const std = @import("std");
const disk_mod = @import("disk.zig");
const store_mod = @import("store.zig");
const prefix_mod = @import("prefix.zig");
const format = @import("format.zig");

const Digest = prefix_mod.Digest;
const Disk = disk_mod.Disk;
const Store = store_mod.Store;
const none = store_mod.none;

/// Collective transport for split restart reconciliation (rank 0 proposes candidates; every rank votes).
pub const Peer = struct {
    ctx: *anyopaque,
    rank: u32,
    world: u32,
    /// Copies rank 0's bytes into `buf` on every rank (identical `buf.len` across all ranks).
    broadcast: *const fn (ctx: *anyopaque, buf: []u8) anyerror!void,
    /// Element-wise logical AND across all ranks (0 or 1 per byte, updated in place).
    all_and: *const fn (ctx: *anyopaque, vals: []u8) anyerror!void,
};

/// Wire-stable summary of one local shard: identical fields across every rank confirm one shared conversation.
pub const Candidate = extern struct {
    key: [16]u8,
    base: [16]u8,
    pos: u64,
    charge: u64,
    tag: u32,
    kind: u32,
    first_page: u32,
    npages: u32,

    pub fn hasBase(c: *const Candidate) bool {
        return !std.mem.allEqual(u8, &c.base, 0);
    }

    pub fn eql(a: Candidate, b: Candidate) bool {
        return std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    }

    pub fn fromFound(f: Disk.Found, charge: u64) Candidate {
        return .{
            .key = f.head.key,
            .base = f.head.base,
            .pos = f.head.pos,
            .charge = charge,
            .tag = f.head.tag,
            .kind = f.head.kind,
            .first_page = f.head.first_page,
            .npages = f.head.npages,
        };
    }
};

/// Agreed candidate list in rank 0 order, cascading drops from missing bases to their deltas.
pub fn agreeCandidates(gpa: std.mem.Allocator, local: []const Candidate, peer: Peer) ![]Candidate {
    var local_map: std.AutoHashMapUnmanaged(Digest, Candidate) = .empty;
    defer local_map.deinit(gpa);
    try local_map.ensureTotalCapacity(gpa, @intCast(local.len));
    for (local) |c| local_map.putAssumeCapacity(c.key, c);

    var hdr: [4]u8 = @splat(0);
    if (peer.rank == 0) std.mem.writeInt(u32, &hdr, @intCast(local.len), .little);
    try peer.broadcast(peer.ctx, &hdr);
    const n = std.mem.readInt(u32, &hdr, .little);
    if (n == 0) return &.{};

    const cands = try gpa.alloc(Candidate, n);
    defer gpa.free(cands);
    if (peer.rank == 0) @memcpy(cands, local[0..n]);
    try peer.broadcast(peer.ctx, std.mem.sliceAsBytes(cands));

    const have = try gpa.alloc(u8, n);
    defer gpa.free(have);
    for (cands, 0..) |c, i| {
        have[i] = if (local_map.get(c.key)) |mine| @intFromBool(mine.eql(c)) else 0;
    }
    try peer.all_and(peer.ctx, have);

    var kept_set: std.AutoHashMapUnmanaged(Digest, void) = .empty;
    defer kept_set.deinit(gpa);
    var agreed: std.ArrayList(Candidate) = .empty;
    errdefer agreed.deinit(gpa);
    for (cands, 0..) |c, i| {
        if (have[i] == 0) continue;
        if (c.hasBase() and !kept_set.contains(c.base)) continue;
        try kept_set.put(gpa, c.key, {});
        try agreed.append(gpa, c);
    }
    return agreed.toOwnedSlice(gpa);
}

/// Rebuilds NVMe entries on restart for single-rank or split tiers; split ranks agree and drop unshared shards.
pub fn reconcile(s: *Store, peer_opt: ?Peer) !u32 {
    const d = s.disk orelse return 0;
    if (d.opts.world <= 1) return s.reconcile();
    const peer = peer_opt orelse return error.SplitReconcileRequiresPeer;
    if (peer.world != d.opts.world or peer.rank != d.opts.rank) return error.InvalidRank;

    var found: std.ArrayList(Disk.Found) = .empty;
    defer {
        for (found.items) |f| s.gpa.free(f.ids);
        found.deinit(s.gpa);
    }
    try d.scan(&found);

    const local = try s.gpa.alloc(Candidate, found.items.len);
    defer s.gpa.free(local);
    var by_key: std.AutoHashMapUnmanaged(Digest, usize) = .empty;
    defer by_key.deinit(s.gpa);
    try by_key.ensureTotalCapacity(s.gpa, @intCast(found.items.len));
    for (found.items, 0..) |f, i| {
        const rec_charge = if (d.get(f.head.key)) |r| r.charge else f.head.charge;
        local[i] = Candidate.fromFound(f, rec_charge);
        by_key.putAssumeCapacity(f.head.key, i);
    }

    const agreed = try agreeCandidates(s.gpa, local, peer);
    defer s.gpa.free(agreed);

    var kept_set: std.AutoHashMapUnmanaged(Digest, void) = .empty;
    defer kept_set.deinit(s.gpa);
    try kept_set.ensureTotalCapacity(s.gpa, @intCast(agreed.len));
    for (agreed) |c| kept_set.putAssumeCapacity(c.key, {});

    // Drop unagreed shards deltas-first (reverse scan order) so bases have zero dependents when removed.
    var rev = found.items.len;
    while (rev > 0) {
        rev -= 1;
        const key = found.items[rev].head.key;
        if (!kept_set.contains(key)) try d.remove(key);
    }

    // Insert agreed shards in rank 0's canonical order so index IDs and LRU order match on every rank.
    for (agreed) |c| {
        const f = found.items[by_key.get(c.key).?];
        var anchor: u32 = none;
        if (f.head.hasBase()) {
            const b = s.index.lookup(f.head.base) orelse return error.NoBase;
            anchor = s.index.nodeAt(b, f.head.first_page) orelse return error.BadChain;
        }
        const r = try s.index.insertFrom(f.head.tag, anchor, f.ids, .{ .file = true, .kind = f.head.kind });
        s.clock += 1;
        s.index.get(r.id).extra.used = s.clock;
        d.reorder(f.head.key);
    }
    return @intCast(agreed.len);
}

// -- portable host tests: multi-rank consensus over an in-process barrier --

const testing = std.testing;

pub const TestHub = struct {
    world: u32,
    mu: std.atomic.Mutex = .unlocked,
    gen: std.atomic.Value(u64) = .init(0),
    arrived: u32 = 0,
    shared: [8192]u8 = undefined,
    acc: [8192]u8 = undefined,

    pub const Slot = struct { hub: *TestHub, rank: u32 };

    pub fn peer(slot: *Slot) Peer {
        return .{ .ctx = slot, .rank = slot.rank, .world = slot.hub.world, .broadcast = bcast, .all_and = allAnd };
    }

    fn lock(h: *TestHub) void {
        while (!h.mu.tryLock()) std.atomic.spinLoopHint();
    }

    fn barrier(h: *TestHub) !void {
        const g = h.gen.load(.acquire);
        h.arrived += 1;
        if (h.arrived == h.world) {
            h.arrived = 0;
            h.gen.store(g + 1, .release);
            h.mu.unlock();
            return;
        }
        h.mu.unlock();
        var spins: u64 = 0;
        while (h.gen.load(.acquire) == g) : (spins += 1) {
            if (spins > 1 << 32) return error.Timeout;
            std.atomic.spinLoopHint();
        }
    }

    fn bcast(ctx: *anyopaque, buf: []u8) anyerror!void {
        const slot: *Slot = @ptrCast(@alignCast(ctx));
        const h = slot.hub;
        if (buf.len > h.shared.len) return error.OutOfMemory;
        h.lock();
        if (slot.rank == 0) @memcpy(h.shared[0..buf.len], buf);
        try h.barrier();
        if (slot.rank != 0) @memcpy(buf, h.shared[0..buf.len]);
        h.lock();
        try h.barrier();
    }

    fn allAnd(ctx: *anyopaque, vals: []u8) anyerror!void {
        const slot: *Slot = @ptrCast(@alignCast(ctx));
        const h = slot.hub;
        if (vals.len > h.acc.len) return error.OutOfMemory;
        h.lock();
        if (h.arrived == 0) @memset(h.acc[0..vals.len], 1);
        for (vals, 0..) |v, i| h.acc[i] &= v;
        try h.barrier();
        @memcpy(vals, h.acc[0..vals.len]);
        h.lock();
        try h.barrier();
    }
};

fn cand(k: u8, b: u8, pos: u64, charge: u64) Candidate {
    return .{ .key = @splat(k), .base = @splat(b), .pos = pos, .charge = charge, .tag = 1, .kind = 0, .first_page = if (b == 0) 0 else 4, .npages = 8 };
}

test "split consensus: 8 ranks agree in rank 0 order, drop missing shards and cascade missing bases" {
    const gpa = testing.allocator;
    const world: u32 = 8;
    const k1 = cand(1, 0, 1024, 5000); // present on all 8 ranks
    const k2 = cand(2, 0, 2048, 8000); // missing on rank 5 -> must drop everywhere
    const k2d = cand(3, 2, 3072, 4000); // delta of k2 -> cascades drop everywhere even though present on all 8
    const k4 = cand(4, 0, 1536, 6000); // present on all 8 ranks (different local order on odd ranks)
    const k4d = cand(5, 4, 2560, 3500); // delta of k4 -> survives on all 8 ranks
    const k6 = cand(6, 0, 1024, 7000); // charge mismatch on rank 3 -> must drop everywhere
    const k6_bad = cand(6, 0, 1024, 9999);
    const k7 = cand(7, 0, 1024, 2000); // only on rank 2 -> dropped everywhere

    var lists: [world][]const Candidate = undefined;
    const all_ok = [_]Candidate{ k1, k2, k2d, k4, k4d, k6 };
    const rev_ok = [_]Candidate{ k4, k4d, k1, k2, k2d, k6 };
    const rank2 = [_]Candidate{ k7, k4, k4d, k1, k2, k2d, k6 };
    const rank3 = [_]Candidate{ k1, k2, k2d, k4, k4d, k6_bad };
    const rank5 = [_]Candidate{ k1, k2d, k4, k4d, k6 };
    lists[0] = &all_ok;
    lists[1] = &rev_ok;
    lists[2] = &rank2;
    lists[3] = &rank3;
    lists[4] = &all_ok;
    lists[5] = &rank5;
    lists[6] = &all_ok;
    lists[7] = &rev_ok;

    var hub: TestHub = .{ .world = world };
    var slots: [world]TestHub.Slot = undefined;
    var outs: [world][]Candidate = @splat(&.{});
    var errs: [world]?anyerror = @splat(null);
    var threads: [world]std.Thread = undefined;
    const Runner = struct {
        fn run(a: std.mem.Allocator, slot: *TestHub.Slot, loc: []const Candidate, out: *[]Candidate, err: *?anyerror) void {
            out.* = agreeCandidates(a, loc, TestHub.peer(slot)) catch |e| {
                err.* = e;
                return;
            };
        }
    };
    for (0..world) |r| {
        slots[r] = .{ .hub = &hub, .rank = @intCast(r) };
        threads[r] = try std.Thread.spawn(.{}, Runner.run, .{ gpa, &slots[r], lists[r], &outs[r], &errs[r] });
    }
    for (threads) |t| t.join();
    defer for (outs) |o| gpa.free(o);
    for (0..world) |r| {
        try testing.expectEqual(@as(?anyerror, null), errs[r]);
        try testing.expectEqual(@as(usize, 3), outs[r].len);
        try testing.expect(outs[r][0].eql(k1));
        try testing.expect(outs[r][1].eql(k4));
        try testing.expect(outs[r][2].eql(k4d));
    }
}

test "chargeHead preserves logical split charge and rejects zero-charge split headers" {
    const dc = @import("disk_charge.zig");
    const split_ok: format.Head = .{ .key = @splat(1), .compat = @splat(2), .tag = 1, .kind = 0, .page = 64, .world = 8, .rank = 0, .first_page = 0, .npages = 4, .nseg = 0, .ndigest = 0, .pos = 256, .total = 40960, .charge = 12345 };
    try testing.expectEqual(@as(u64, 12345), try dc.chargeHead(&split_ok, 40960));
    var split_zero = split_ok;
    split_zero.charge = 0;
    try testing.expectError(error.MissingLogicalCharge, dc.chargeHead(&split_zero, 40960));
    var single = split_zero;
    single.world = 1;
    try testing.expectEqual(@as(u64, 40960), try dc.chargeHead(&single, 40960));
}
