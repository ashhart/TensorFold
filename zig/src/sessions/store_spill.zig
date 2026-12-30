//! Admission spills by entry identity, freed pages counted per residue, and parks whose file the disk refused.

const std = @import("std");
const pool_mod = @import("pool.zig");
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const none = store_mod.none;
const Want = @import("restore.zig").Want;
const Admission = @import("restore.zig").Admission;
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel

/// A file this rank's disk refused (full, read-only, gone): the entry is lost to the tier, the rank goes on.
pub fn isWriteFault(err: anyerror) bool {
    return switch (err) {
        error.NoSpaceLeft, error.WriteFailed, error.OpenFailed => true,
        error.FileNotFound, error.SyncFailed, error.RenameFailed => true,
        else => false,
    };
}

/// A park whose file the disk refused: the entry leaves the cache here (a cache miss later), the request goes on.
pub fn dropRefused(s: *Store, id: u32, err: anyerror) !void {
    s.refused_parks += 1;
    // said at the first, then ever more rarely: a full disk would otherwise only look slow
    if (!quiet and @popCount(s.refused_parks) == 1) {
        const rank = if (s.disk) |d| d.opts.rank else 0;
        const msg = "sessions: rank {d}'s disk refused a parked conversation ({t}); it leaves the cache ({d} so far)";
        std.log.warn(msg, .{ rank, err, s.refused_parks });
    }
    try s.drop(id);
}

/// Spills the entry the leader names, by identity; one this rank does not hold in RAM is out of its RAM already.
pub fn evictNamed(s: *Store, id: u32, want: Want) !void {
    const own = want.resolve(&s.index, id) orelse return;
    if (s.index.get(own).ram) _ = try s.evict(own);
}

/// An admission's spills, settled; the files restored after them count as used first, so a full tier trims others.
pub fn makeRoom(s: *Store, a: Admission) !void {
    if (s.disk) |d| for (a.files) |w| d.touch(w.key);
    for (a.spills) |x| try s.evictNamed(x.id, x.want);
    try s.settleAll();
}

/// Free pages no admission reserved, as `Pool.available` counts them: world x the scarcer residue.
fn usable(s: *const Store, free: *const [pool_mod.max_world]u32) u32 {
    const p = s.pool;
    var low: u32 = std.math.maxInt(u32);
    for (0..p.world) |r| low = @min(low, free[r] -| p.reserved[r]);
    return low * p.world;
}

/// Coldest RAM entries, never keep, until need pages are free, counting each freed page for its own residue.
pub fn planSpill(s: *Store, need: u32, keep: []const u32, out: *std.ArrayList(u32)) !bool {
    out.clearRetainingCapacity();
    if (s.pool.available() >= need) return true;
    const w = s.pool.world;
    var free: [pool_mod.max_world]u32 = undefined;
    for (0..w) |r| free[r] = s.pool.free[r].count();
    var left: std.AutoHashMapUnmanaged(u32, u16) = .empty;
    defer left.deinit(s.gpa);
    var id = s.oldest;
    while (id != none and usable(s, &free) < need) : (id = s.index.get(id).extra.newer) {
        if (std.mem.indexOfScalar(u32, keep, id) != null or s.index.get(id).extra.job != null) continue;
        try out.append(s.gpa, id);
        for (s.index.get(id).extra.pages) |pg| {
            const g = try left.getOrPut(s.gpa, pg);
            if (!g.found_existing) g.value_ptr.* = s.pool.refs[pg];
            g.value_ptr.* -= 1;
            if (g.value_ptr.* == 0) free[pg % w] += 1;
        }
    }
    return usable(s, &free) >= need;
}
