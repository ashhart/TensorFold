//! Prompt-sized snapshots on each rank; the existing chunk grid and the live sequence's layout do not change.
const std = @import("std");
const cuda = @import("cuda");
const types = @import("cuda_engine_types.zig");
pub const pages = @import("cuda_snapshot_pages.zig");
pub const layout = @import("cuda_snapshot_layout.zig");
pub const refs = @import("cuda_snapshot_refs.zig");
const drafter_snap = @import("cuda_drafter_snap.zig");
const prompt_cuts = @import("cuda_prompt_cuts.zig");

pub const Setup = struct { ptr: *anyopaque, run: *const fn (*anyopaque, u64) anyerror!void };

/// Let the core Store update a resident entry's charge when its slot is copied out.
pub fn link(ptr: anytype, store: ?*@import("engine_api").prompt_cache.Store) void {
    ptr.snap_store = store;
}

pub fn prepare(e: anytype, budget: u64) !void {
    if (e.local.len > 0 and budget > 0) return error.SharesKeepNoStates; // a state copy holds one share's caches
    if (e.c.kv_ranks and budget > 0) return error.KvRanksKeepNoStates; // and counts a row a position
    if (e.snap_pages != null or e.snaps.count() != 0) return error.SnapshotCacheMade;
    const count = std.math.cast(u32, budget / pages.page) orelse return error.SnapshotBudget;
    try e.snaps.ensureTotalCapacity(e.gpa, count);
    try e.dropped.ensureTotalCapacity(e.gpa, @as(usize, count) + 1);
    e.snap_pages = try pages.Pool.init(e.gpa, e.d, budget, try pages.onHost());
}

/// A failed allocation still joins the startup agreement, so a peer never waits for a missing participant.
pub fn agree(e: anytype, budget: u64) !void {
    var failed: ?anyerror = null;
    e.prepareSnapshots(budget) catch |err| {
        failed = err;
    };
    if (try e.shared(if (failed != null) 1 else 0) > 0) return failed orelse error.PeerSnapshotCache;
}

fn hasHead(e: anytype) bool {
    return if (@hasField(@TypeOf(e.*), "has_drafter")) (e.mtp and !e.has_drafter) else e.mtp;
}

pub fn bytes(e: anytype, at: usize) u64 {
    const head: ?usize = if (hasHead(e)) @min(e.capacity, std.math.add(usize, at, @import("cuda_state.zig").window_rows) catch return std.math.maxInt(u64)) else null;
    // a paged sequence holds its request's rows: its prefix is counted to the capacity, in a window's bytes
    const n = layout.Plan.size(&e.cur.st, &e.c, e.capacity, at, head, heldPages(e, at)) catch return std.math.maxInt(u64);
    return pages.rounded(std.math.add(usize, n, drafter_snap.bytes(e)) catch return std.math.maxInt(u64)) catch std.math.maxInt(u64);
}

pub fn keep(e: anytype) !u64 {
    if (e.next_snap > std.math.maxInt(u32)) return error.SnapshotIdLimit;
    const id = e.next_snap;
    try keepAs(e, id);
    e.next_snap += 1;
    e.announce = id;
    return id;
}

pub fn keepAs(e: anytype, id: u64) !void {
    if (e.snaps.contains(id)) return error.StateKept;
    if (e.cur.st.pending != 0 or e.cur.st.mtp_len > e.cur.st.pos + @import("cuda_state.zig").window_rows)
        return error.NotAtMark;
    if (e.cur.st.loop) |*k| if (!k.holds(e.cur.st.pos)) return error.NotAtMark; // GLM-5.4: its second keys moved on
    const pool = if (e.snap_pages) |*p| p else return error.NoSnapshotCache;
    const profiled = e.prompt_profs[0] != null;
    const started: i96 = if (profiled) std.Io.Clock.awake.now(e.io).toNanoseconds() else 0;
    const at = e.cur.st.pos;
    const shared = heldPages(e, at);
    const home = if (residentEligible(e, e.slot)) e.slot else null;
    var plan: layout.Plan = undefined;
    var full_len: usize = undefined;
    if (home != null) {
        const split = try layout.Plan.resident(&e.cur.st, &e.c, at, if (hasHead(e)) e.cur.st.mtp_len else null, shared);
        plan = split.small;
        full_len = split.small.len + split.latent.len;
    } else {
        plan = try layout.Plan.init(&e.cur.st, &e.c, at, if (hasHead(e)) e.cur.st.mtp_len else null, shared);
        full_len = plan.len;
    }
    const drafter_from = try drafter_snap.append(e, &plan);
    if (drafter_from != null) full_len = try std.math.add(usize, full_len, drafter_snap.bytes(e));
    const shared_ids = try refs.keep(e, plan.shared);
    errdefer refs.give(e, shared_ids);
    var lease = try pool.take(plan.len);
    errdefer {
        cuda.completion.drain(e.d, e.stream, "a failed GLM snapshot copy did not drain");
        pool.give(&lease);
    }
    const cur = try e.gpa.dupe(u1, e.cur.st.cur);
    errdefer e.gpa.free(cur);
    try pool.move(e.stream, &lease, &plan, true);
    try syncStream(e);
    e.snaps.putAssumeCapacityNoClobber(id, .{ .lease = lease, .len = plan.len, .full_len = full_len, .pos = at, .mtp_len = e.cur.st.mtp_len, .cur = cur, .bases = .{ e.cur.st.base, e.cur.st.mtp_base }, .below = prompt_cuts.below(e.cur.cuts.items, @intCast(at)), .shared = plan.shared, .drafter_from = drafter_from, .shared_ids = shared_ids, .home = home });
    if (profiled) {
        const wall_ms: f64 = @as(f64, @floatFromInt(std.Io.Clock.awake.now(e.io).toNanoseconds() - started)) / 1e6;
        std.log.info("glm prof snapshot rank={d} slot={d} id={d} pos={d} bytes={d} parts={d} wall_ms={d:.4}", .{ e.share.rank, e.slot, id, at, plan.len, plan.count, wall_ms });
    }
}

fn syncStream(e: anytype) !void {
    if (comptime @hasField(@TypeOf(e.*), "waiter")) return e.waiter.synchronize(e.stream);
    return e.stream.synchronize();
}

/// Whether an index ring of `rows` rows based at `base` holds every row up to `len`, as the image's ring bytes do.
fn ringHolds(base: usize, len: usize, rows: usize) bool {
    return base <= len and len - base <= rows;
}

/// A disk read's state: `at`'s pages leased under rank 0's id on each rank, refused by `restore` until `seal`.
pub fn blankAs(e: anytype, id: u64, at: usize) !void {
    if (e.snaps.contains(id)) return error.StateKept;
    const pool = if (e.snap_pages) |*p| p else return error.NoSnapshotCache;
    var lease = try pool.take(bytes(e, at));
    errdefer pool.give(&lease);
    const cur = try e.gpa.alloc(u1, e.cur.st.cur.len);
    @memset(cur, 0);
    e.snaps.putAssumeCapacityNoClobber(id, .{ .lease = lease, .len = 0, .pos = at, .mtp_len = 0, .cur = cur, .bases = .{ 0, 0 }, .shared = heldPages(e, at) });
}

/// A blank state made whole from its image's words, with the cuts digest they carry: a restore takes it from here.
pub fn seal(e: anytype, id: u64, mtp_len: usize, bases: [2]usize, cur: u64, below: u64) !void {
    const s = e.snaps.getPtr(id) orelse return error.NoKeptState;
    if (s.len != 0) return error.StateKept;
    if (s.cur.len > 64 or (s.cur.len < 64 and cur >> @intCast(s.cur.len) != 0)) return error.DiskWords;
    const head = if (hasHead(e)) @min(e.capacity, s.pos + @import("cuda_state.zig").window_rows) else 0;
    if (mtp_len > head) return error.DiskWords;
    const rows = e.cur.st.ring_rows;
    if (!ringHolds(bases[0], s.pos, rows) or !ringHolds(bases[1], mtp_len, rows)) return error.DiskWords;
    if (s.cur.len > 64) return error.SnapshotShape;
    var bits: [64]u1 = @splat(0);
    for (bits[0..s.cur.len], 0..) |*b, i| b.* = @intCast(cur >> @intCast(i) & 1);
    const n = try layout.Plan.sizeFor(&e.cur.st, &e.c, e.capacity, s.pos, if (hasHead(e)) mtp_len else null, s.shared, bits[0..s.cur.len]);
    if (n == 0 or n > s.lease.ids.items.len * pages.page) return error.SnapshotSize;
    @memcpy(s.cur, bits[0..s.cur.len]);
    s.len = n;
    s.full_len = n;
    s.mtp_len = mtp_len;
    s.bases = bases;
    s.below = below;
}

pub fn restore(e: anytype, id: u64) !void {
    defer if (e.cur.resume_pin == id) refs.release(e, e.cur);
    const s = e.snaps.getPtr(id) orelse return error.NoKeptState;
    if (s.len == 0) return error.UnsealedState;
    const pool = if (e.snap_pages) |*p| p else return error.NoSnapshotCache;
    try refs.mapped(e, s);
    // the kept state's own parity picks the half a live-half keep carries; the slot's dead half stays as it is
    if (s.home == e.slot) {
        copyOut(e, e.slot, s.pos);
        const kept = e.snaps.getPtr(id) orelse return error.NoKeptState;
        if (kept.home == null) return restore(e, id);
        if (e.cur.st.loop) |*k| k.hold(kept.pos);
        var split = try layout.Plan.residentFor(&e.cur.st, &e.c, kept.pos, if (hasHead(e)) kept.mtp_len else null, kept.shared, kept.cur);
        if (kept.drafter_from != null) _ = try drafter_snap.span(e, &split.small);
        if (split.small.len != kept.len) return error.SnapshotSize;
        errdefer cuda.completion.drain(e.d, e.stream, "a failed GLM resident restore did not drain");
        try pool.move(e.stream, &kept.lease, &split.small, false);
        try e.cur.st.restoreHost(e.stream, kept.pos, kept.mtp_len, kept.cur, kept.bases);
        if (kept.drafter_from) |from| try drafter_snap.restore(e, from);
        e.cur.in_head = 0;
        try syncStream(e);
        return;
    }
    if (s.home != null) {
        copyOut(e, s.home.?, null);
        return restore(e, id);
    }
    copyOut(e, e.slot, null);
    const kept = e.snaps.getPtr(id) orelse return error.NoKeptState;
    if (kept.len == 0) return error.UnsealedState;
    if (e.cur.st.loop) |*k| k.hold(kept.pos);
    var plan = try layout.Plan.initFor(&e.cur.st, &e.c, kept.pos, if (hasHead(e)) kept.mtp_len else null, kept.shared, kept.cur);
    if (kept.drafter_from != null) _ = try drafter_snap.span(e, &plan);
    if (plan.len != kept.len) return error.SnapshotSize;
    errdefer cuda.completion.drain(e.d, e.stream, "a failed GLM snapshot restore did not drain");
    try pool.move(e.stream, &kept.lease, &plan, false);
    try e.cur.st.restoreHost(e.stream, kept.pos, kept.mtp_len, kept.cur, kept.bases);
    if (kept.drafter_from) |from| try drafter_snap.restore(e, from);
    e.cur.in_head = 0;
    try syncStream(e);
}

fn residentEligible(e: anytype, slot: u32) bool {
    if (!e.resident_snaps or e.snap_pages == null) return false;
    const paged = if (e.pages) |p| p.paged(slot) else false;
    return !paged;
}

/// The new lease a save needs; the finished sequence owns the latent prefix without another allocation.
pub fn residentBytes(e: anytype, at: usize) u64 {
    if (!residentEligible(e, e.slot)) return bytes(e, at);
    const split = layout.Plan.resident(&e.cur.st, &e.c, at, if (hasHead(e)) e.cur.st.mtp_len else null, heldPages(e, at)) catch return std.math.maxInt(u64);
    return pages.rounded(std.math.add(usize, split.small.len, drafter_snap.bytes(e)) catch return std.math.maxInt(u64)) catch std.math.maxInt(u64);
}

pub fn residentAt(e: anytype, slot: u32) bool {
    var it = e.snaps.iterator();
    while (it.next()) |kv| if (kv.value_ptr.home == slot and kv.value_ptr.len != 0) return true;
    return false;
}

fn newestAbove(e: anytype, slot: u32, keep_up_to: ?usize) ?u64 {
    var best: ?u64 = null;
    var at: usize = 0;
    var it = e.snaps.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.home != slot or kv.value_ptr.len == 0) continue;
        if (keep_up_to) |lim| if (kv.value_ptr.pos <= lim) continue;
        if (best == null or kv.value_ptr.pos > at or (kv.value_ptr.pos == at and kv.key_ptr.* > best.?)) {
            best = kv.key_ptr.*;
            at = kv.value_ptr.pos;
        }
    }
    return best;
}

fn pin(e: anytype, id: u64) void {
    const s = e.snaps.get(id) orelse return;
    const store = e.snap_store orelse return;
    const owner = s.owner orelse return;
    for (store.entries.items) |entry| if (entry.saved == owner) {
        entry.borrowers += 1;
        return;
    };
}

fn unpin(e: anytype, id: u64) void {
    const s = e.snaps.get(id) orelse return;
    const store = e.snap_store orelse return;
    const owner = s.owner orelse return;
    for (store.entries.items) |entry| if (entry.saved == owner) {
        entry.borrowers -|= 1;
        return;
    };
}

/// A failed copy cannot be restored after its slot is reset. Expire it; a borrowed entry's core cleanup may lag.
fn forget(e: anytype, id: u64) void {
    const s = e.snaps.getPtr(id) orelse return;
    s.home = null;
    s.len = 0;
    const store = e.snap_store orelse {
        drop(e, id);
        return;
    };
    const owner = s.owner orelse {
        drop(e, id);
        return;
    };
    for (store.entries.items, 0..) |entry, i| if (entry.saved == owner) {
        if (entry.borrowers == 0) store.remove(i) else store.expired(owner);
        return;
    };
    drop(e, id);
}

fn materialize(e: anytype, id: u64) bool {
    const s = e.snaps.get(id) orelse return true;
    const home = s.home orelse return true;
    if (home >= e.seqs.items.len or e.seqs.items[home] == null) {
        forget(e, id);
        return false;
    }
    const pool = if (e.snap_pages) |*p| p else return false;
    const st = &e.seqs.items[home].?.st;
    var plan = layout.Plan.initFor(st, &e.c, s.pos, if (hasHead(e)) s.mtp_len else null, s.shared, s.cur) catch {
        forget(e, id);
        return false;
    };
    if (s.drafter_from != null) _ = drafter_snap.spanAt(e, home, &plan) catch {
        forget(e, id);
        return false;
    };
    if (plan.len != s.full_len) {
        forget(e, id);
        return false;
    }
    if (plan.len == s.len) {
        e.snaps.getPtr(id).?.home = null;
        return true;
    }
    var small = layout.Plan.residentFor(st, &e.c, s.pos, if (hasHead(e)) s.mtp_len else null, s.shared, s.cur) catch {
        forget(e, id);
        return false;
    };
    if (s.drafter_from != null) _ = drafter_snap.spanAt(e, home, &small.small) catch {
        forget(e, id);
        return false;
    };
    if (small.small.len != s.len) {
        forget(e, id);
        return false;
    }
    pin(e, id);
    var lease = pool.take(plan.len) catch {
        unpin(e, id);
        forget(e, id);
        return false;
    };
    var copied = true;
    pool.moveResident(e.stream, &s.lease, &lease, &plan, &small.small) catch {
        copied = false;
    };
    if (copied) syncStream(e) catch {
        copied = false;
    };
    const charged = pages.rounded(plan.len) catch 0;
    if (!copied or charged == 0) {
        cuda.completion.drain(e.d, e.stream, "a failed resident snapshot copy did not drain");
        pool.give(&lease);
        unpin(e, id);
        forget(e, id);
        return false;
    }
    if (e.snap_store) |store| if (s.owner) |owner| {
        const old_charge = pages.rounded(s.len) catch 0;
        if (!store.grow(owner, charged -| old_charge)) {
            pool.give(&lease);
            unpin(e, id);
            forget(e, id);
            return false;
        }
    };
    var old = e.snaps.getPtr(id).?.lease;
    const kept = e.snaps.getPtr(id).?;
    kept.lease = lease;
    kept.len = plan.len;
    kept.home = null;
    pool.give(&old);
    unpin(e, id);
    return true;
}

/// Copy resident cuts past `keep_up_to` (or row 0 when null) newest-first before overwrite; failure forgets.
pub fn copyOut(e: anytype, slot: u32, keep_up_to: ?usize) void {
    var id = newestAbove(e, slot, keep_up_to) orelse return;
    cuda.completion.drain(e.d, e.stream, "GLM slot reuse did not drain");
    while (true) {
        var failed: f64 = @floatFromInt(@intFromBool(!materialize(e, id)));
        if (e.share.world > 1) failed = e.shared(failed) catch 1;
        if (failed > 0) forget(e, id); // all ranks lose this cut when any rank cannot copy it
        id = newestAbove(e, slot, keep_up_to) orelse return;
    }
}

/// The pages below `at` the shared prompt store holds (TF_KV_SHARE): a kept state's copy leaves them out.
fn heldPages(e: anytype, at: usize) usize {
    return if (e.share_pages and e.cur.st.table != 0) at / @import("cuda_state.zig").page_rows else 0;
}

pub fn holds(e: anytype, id: u64) bool {
    const s = e.snaps.get(id) orelse return false;
    return s.len != 0; // an expired resident cut must take the cold-prefix fallback
}

pub fn drop(e: anytype, id: u64) void {
    if (e.snaps.getPtr(id)) |s| if (s.borrows > 0) {
        s.retired = true;
        return;
    };
    var kv = e.snaps.fetchRemove(id) orelse return;
    free(e, &kv.value);
    if (e.share.rank == 0 and e.announce == id) {
        e.announce = 0; // the store failed to publish this keep, so no follower has it yet
        return;
    }
    if (e.share.rank == 0 and e.share.world > 1) e.dropped.appendAssumeCapacity(@intCast(id));
}

pub fn free(e: anytype, s: *types.Snap) void {
    refs.give(e, s.shared_ids);
    e.snap_pages.?.give(&s.lease);
    e.gpa.free(s.cur);
}

/// Odd words release an evicted id before an even word announces its replacement; an idle gate still sends one word.
pub fn gate(e: anytype) !void {
    const leader = e.share.rank == 0;
    var dropped: usize = 0;
    while (true) {
        const word: u64 = if (!leader) 0 else if (dropped < e.dropped.items.len)
            2 * @as(u64, e.dropped.items[dropped]) + 1
        else
            2 * e.announce;
        const shared = try e.shared(@floatFromInt(word));
        if (!std.math.isFinite(shared) or shared < 0 or shared > 2 * @as(f64, std.math.maxInt(u32)) + 1 or @floor(shared) != shared)
            return error.BadSnapshotControl;
        const got: u64 = @intFromFloat(shared);
        if (got & 1 != 0) {
            if (leader) dropped += 1 else e.dropState(got / 2);
            continue;
        }
        if (leader) {
            e.dropped.clearRetainingCapacity();
            e.announce = 0;
        } else if (got > 0) try e.keepAs(got / 2);
        return;
    }
}

/// After all ranks agree to cancel, publish the last completed state before any rank releases or rebinds its slot.
pub fn interrupted(e: anytype, marks: ?types.Marks, at: u32) !void {
    if (marks) |m| if (m.interrupted) |save_prefix| save_prefix(m.ctx, at);
    try gate(e);
}
