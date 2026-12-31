//! Delta-base lineage resolution across RAM-adopted parents, sibling parks, and in-flight parent parks.

const std = @import("std");
const builtin = @import("builtin");
const disk_mod = @import("disk.zig");
const Disk = disk_mod.Disk;
const pool_mod = @import("pool.zig");
const Digest = @import("prefix.zig").Digest;
const jobs = @import("jobs.zig");
const Job = jobs.Job;
const store_mod = @import("store.zig");
const Store = store_mod.Store;

/// A parked or in-flight entry whose leading `pages` came bit-identically from `(parent, parent_gen)`.
pub const Rep = struct {
    parent: Digest = @splat(0),
    parent_gen: u64 = 0,
    base: Digest = @splat(0),
    base_gen: u64 = 0,
    pages: u32 = 0,
};

/// Generation counter and bounded sibling-representative ring kept on Store (zero heap allocations).
pub const State = struct {
    next_gen: u64 = 1,
    reps: [64]Rep = @splat(.{}),
    next: u8 = 0,

    pub fn allocGen(st: *State) u64 {
        const g = st.next_gen;
        st.next_gen += 1;
        return g;
    }
};

pub const Choice = struct {
    base: ?Digest = null,
    first_page: u32 = 0,
    depth: u32 = 1,
    base_job: ?*Job = null,
};

fn considerDisk(d: *Disk, page: u32, key: Digest, pages: u32, best: *Choice) void {
    if (pages <= best.first_page) return;
    var r = d.get(key);
    while (r) |rec| : (r = if (rec.base == disk_mod.none) null else &d.recs.items[rec.base]) {
        if (rec.first_page < pages) break;
    }
    if (r) |rec| {
        const fp = @min(pages, @as(u32, @intCast(rec.pos / page)));
        if (fp > best.first_page and rec.first_page < fp and rec.depth < d.opts.max_chain) {
            best.* = .{ .base = rec.key, .first_page = fp, .depth = rec.depth + 1, .base_job = null };
        }
    }
}

fn considerInFlight(d: *Disk, page: u32, key: Digest, job: *Job, pages: u32, best: *Choice) void {
    if (pages <= best.first_page) return;
    if (job.kind != .park or job.base_failed.load(.acquire) or job.state.load(.acquire) == .failed) return;
    const fp = @min(pages, @as(u32, @intCast(job.src.pos / page)));
    if (fp <= best.first_page) return;
    if (job.src.first_page < fp and job.depth < d.opts.max_chain) {
        best.* = .{ .base = key, .first_page = fp, .depth = job.depth + 1, .base_job = job };
    } else if (job.src.base) |b| {
        considerDisk(d, page, b, @min(fp, job.src.first_page), best);
    }
}

fn considerGenEntry(s: *Store, d: *Disk, key: Digest, gen: u64, pages: u32, best: *Choice) void {
    if (pages <= best.first_page or gen == 0) return;
    const id = s.index.lookup(key) orelse return;
    const e = s.index.get(id);
    // Prefer an already-registered file of this exact RAM generation over an in-flight park at the same boundary.
    if (e.extra.file and e.extra.file_gen == gen) considerDisk(d, s.pool.page, key, pages, best);
    if (e.extra.gen == gen) if (e.extra.job) |pj| considerInFlight(d, s.pool.page, key, pj, pages, best);
}

fn repAlive(s: *Store, d: *Disk, r: Rep) bool {
    if (r.parent_gen == 0 or r.base_gen == 0) return false;
    const id = s.index.lookup(r.base) orelse return false;
    const e = s.index.get(id);
    if (e.extra.file and e.extra.file_gen == r.base_gen and d.get(r.base) != null) return true;
    if (e.extra.gen == r.base_gen) if (e.extra.job) |pj| {
        return pj.kind == .park and !pj.base_failed.load(.acquire) and pj.state.load(.acquire) != .failed;
    };
    return false;
}

fn considerReps(s: *Store, d: *Disk, parent_key: Digest, parent_gen: u64, limit: u32, best: *Choice) void {
    if (limit <= best.first_page or parent_gen == 0) return;
    for (s.delta.reps) |r| {
        if (r.parent_gen != parent_gen or !std.mem.eql(u8, &r.parent, &parent_key)) continue;
        considerGenEntry(s, d, r.base, r.base_gen, @min(limit, r.pages), best);
    }
}

fn recordRep(s: *Store, d: *Disk, rep: Rep) void {
    for (&s.delta.reps) |*slot| {
        if (slot.parent_gen == rep.parent_gen and std.mem.eql(u8, &slot.parent, &rep.parent)) {
            if (!repAlive(s, d, slot.*) or rep.pages > slot.pages) slot.* = rep;
            return;
        }
    }
    const idx = s.delta.next % s.delta.reps.len;
    s.delta.next +%= 1;
    s.delta.reps[idx] = rep;
}

/// Deepest valid delta base along `id`'s bit-exact page-sharing lineage (on-disk, sibling rep, or in-flight park).
pub fn choose(s: *Store, d: *Disk, id: u32) Choice {
    if (!s.policy.delta) return .{};
    const e = s.index.get(id);
    var best: Choice = .{};
    if (e.extra.origin) |o| considerDisk(d, s.pool.page, o.key, o.pages, &best);

    var link = e.extra.parent;
    var limit: u32 = std.math.maxInt(u32);
    var hops: u32 = 0;
    while (link) |o| : (hops += 1) {
        if (hops >= 64) break;
        const shared = @min(limit, o.pages);
        if (shared <= best.first_page) break;
        // Direct ancestor wins ties over a sibling rep (smaller file, no private tail).
        considerGenEntry(s, d, o.key, o.gen, shared, &best);
        considerReps(s, d, o.key, o.gen, shared, &best);
        const anc_id = s.index.lookup(o.key) orelse break;
        const anc = s.index.get(anc_id);
        if (anc.extra.gen != o.gen) break;
        if (anc.extra.origin) |ao| considerDisk(d, s.pool.page, ao.key, @min(shared, ao.pages), &best);
        limit = shared;
        link = anc.extra.parent;
    }
    return best;
}

/// Publishes a newly started park as a sibling delta representative for its RAM-adopted ancestors.
pub fn notePark(s: *Store, d: *Disk, id: u32, choice: Choice) void {
    if (!s.policy.delta or choice.depth >= d.opts.max_chain) return;
    const e = s.index.get(id);
    if (e.extra.gen == 0) return;
    const npages = pool_mod.pagesFor(e.pos, s.pool.page);
    var link = e.extra.parent;
    var limit: u32 = std.math.maxInt(u32);
    var hops: u32 = 0;
    while (link) |o| : (hops += 1) {
        if (hops >= 64) break;
        const shared = @min(limit, o.pages);
        if (shared == 0) break;
        // Guard eviction pinning: only share a sibling file when at least half of it is the shared prefix.
        if (choice.first_page < shared and shared * 2 >= npages) {
            recordRep(s, d, .{ .parent = o.key, .parent_gen = o.gen, .base = e.key, .base_gen = e.extra.gen, .pages = shared });
        }
        const anc_id = s.index.lookup(o.key) orelse break;
        const anc = s.index.get(anc_id);
        if (anc.extra.gen != o.gen) break;
        limit = shared;
        link = anc.extra.parent;
    }
}

/// Settles an unsettled parent park named by `base` before settling a child delta chained off it.
pub fn settleBase(s: *Store, base: Digest) !void {
    for (s.pending.items) |p| {
        if (p.kind == .park and std.mem.eql(u8, &p.src.key, &base)) {
            _ = try s.settle(p);
            return;
        }
    }
}

/// Pins an on-disk base while `j` runs; sets `holds_base` only when a ref was actually acquired.
pub fn pinBase(d: *Disk, j: *Job) void {
    if (j.base_pending) return;
    if (j.src.base) |b| {
        d.get(b).?.refs += 1;
        j.holds_base = true;
    }
}

/// Releases the base ref only if `j` acquired one (avoids underflow if a failed-base key registers later).
pub fn unpinBase(d: *Disk, j: *Job) void {
    if (!j.holds_base) return;
    if (j.src.base) |b| if (d.get(b)) |rec| {
        rec.refs -= 1;
    };
    j.holds_base = false;
}

/// Handles a park that failed I/O or lost its in-flight base; returns true when dropped as a handled write fault.
pub fn dropFailedPark(s: *Store, d: *Disk, j: *Job) !bool {
    const spill = @import("store_spill.zig");
    if (j.err) |err| {
        failPendingChildren(s, j.src.key);
        if (!spill.isWriteFault(err) and !(err == error.NoBase and j.base_failed.load(.acquire))) return err;
        try spill.dropRefused(s, j.entry, err);
        return true;
    }
    if (j.base_failed.load(.acquire)) {
        unlinkOrphan(d, j.src.key);
        failPendingChildren(s, j.src.key);
        try spill.dropRefused(s, j.entry, error.NoBase);
        return true;
    }
    return false;
}

/// Transfers pending child pins onto a freshly registered base before `trimDisk` runs.
pub fn pinPendingChildren(s: *Store, d: *Disk, base: Digest) void {
    const rec = d.get(base) orelse return;
    for (s.pending.items) |p| {
        if (p.kind == .park and p.base_pending) if (p.src.base) |b| if (std.mem.eql(u8, &b, &base)) {
            rec.refs += 1;
            p.base_pending = false;
            p.holds_base = true;
        };
    }
}

/// Marks pending child deltas transitively when an in-flight base park fails so settlement drops them cleanly.
pub fn failPendingChildren(s: *Store, base: Digest) void {
    var changed = true;
    while (changed) {
        changed = false;
        for (s.pending.items) |p| {
            if (p.kind != .park or !p.base_pending) continue;
            const b = p.src.base orelse continue;
            if (std.mem.eql(u8, &b, &base) or hasFailedPending(s, b)) {
                p.base_pending = false;
                p.base_failed.store(true, .release);
                changed = true;
            }
        }
    }
}

fn hasFailedPending(s: *const Store, key: Digest) bool {
    for (s.pending.items) |p| {
        if (p.kind == .park and p.base_failed.load(.acquire) and std.mem.eql(u8, &p.src.key, &key)) return true;
    }
    return false;
}

/// Removes an orphan .tfs file if a child park finished I/O before its in-flight base failed registration.
pub fn unlinkOrphan(d: *Disk, key: Digest) void {
    if (builtin.os.tag != .linux) return;
    var buf: [48]u8 = undefined;
    const n = (std.fmt.bufPrint(buf[0..47], "{x}.tfs", .{&key}) catch unreachable).len;
    buf[n] = 0;
    _ = std.os.linux.unlinkat(d.dir.handle, buf[0..n :0], 0);
}
