//! Prompt-cache spill pins and worker completion fences for sliced gather and SSD restore.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const policy = @import("prompt_cache_policy.zig");
const others = @import("prompt_cache_others.zig");
const rows = @import("rows_store.zig");

/// Pin an entry while disk gather, spill preservation, or restore holds a live reference to it.
pub fn pinEntry(e: *pc.Entry) void {
    std.debug.assert(e.spill_pins < std.math.maxInt(u16));
    e.spill_pins += 1;
}

/// Release one spill pin placed by `pinEntry`.
pub fn unpinEntry(e: *pc.Entry) void {
    std.debug.assert(e.spill_pins > 0);
    e.spill_pins -= 1;
}

/// Whether disk state `s` must be skipped by disk-cap eviction (flush barrier or restore target pin).
pub fn diskProtected(r: *const rows.Rows, s: *const rows.State) bool {
    if (r.flush_clock) |cut| if (s.used > cut) return true;
    if (r.pinned_disk) |pin| if (std.mem.eql(u8, &s.name, &pin)) return true;
    return false;
}

/// True when at least one unborrowed, unprotected eviction candidate is currently spill-pinned.
pub fn hasPinnedCandidate(s: *const pc.Store, skip: ?*pc.Entry, prompt: []const u32, own_only: bool) bool {
    for (s.entries.items) |e| {
        if (e.spill_pins == 0 or e.borrowers > 0 or e == skip) continue;
        if (s.reservation_guard) |g| if (g.protects(s, e)) continue;
        if (own_only and !policy.own(e, skip, prompt)) continue;
        return true;
    }
    return false;
}

/// Complete any active sliced gather and wait on the worker completion fence before evicting pinned entries.
pub fn finishAndFence(s: *pc.Store) bool {
    const r = s.disk orelse return false;
    if (r.stopped or r.sync_writes) return false;
    var progressed = false;
    while (r.worker) |w| {
        rows.write.reap(r);
        if (r.sliced.active == null and w.pending() == 0) break;
        progressed = true;
        if (r.sliced.active != null) {
            if (!rows.write.slice.gatherSlice(r, rows.write.slice.idle_slice_ns)) rows.write.io.nap();
        } else rows.write.io.nap();
    }
    if (r.worker == null and r.sliced.active != null) {
        rows.write.slice.clearActive(r);
        progressed = true;
    }
    return progressed;
}

/// Choose an eviction victim, finishing active gathers and waiting on the worker fence if all candidates are pinned.
pub fn victimBut(s: *pc.Store, skip: ?*pc.Entry, prompt: []const u32, born: u32) ?usize {
    if (policy.victimBut(s, skip, prompt, born)) |i| return i;
    if (!hasPinnedCandidate(s, skip, prompt, false)) return null;
    if (!finishAndFence(s)) return null;
    return policy.victimBut(s, skip, prompt, born);
}

/// Choose a victim honoring keep-others policy, finishing active gathers and worker fence if all candidates are pinned.
pub fn victimOthers(s: *pc.Store, skip: ?*pc.Entry, prompt: []const u32, born: u32, bytes: u64, new: usize) ?usize {
    if (others.victim(s, skip, prompt, born, bytes, new)) |i| return i;
    if (!hasPinnedCandidate(s, skip, prompt, s.keep_others)) return null;
    if (!finishAndFence(s)) return null;
    return others.victim(s, skip, prompt, born, bytes, new);
}

/// The representation-aware victim path, with the same spill-pin fence as legacy eviction.
pub fn victimOthersAt(s: *pc.Store, skip: ?*pc.Entry, prompt: []const u32, born: u32, bytes: u64, new: usize, at: ?u32, draftable: bool) ?usize {
    if (others.victimAt(s, skip, prompt, born, bytes, new, at, draftable)) |i| return i;
    if (!hasPinnedCandidate(s, skip, prompt, s.keep_others)) return null;
    if (!finishAndFence(s)) return null;
    return others.victimAt(s, skip, prompt, born, bytes, new, at, draftable);
}

/// Choose after the caller has proved room using restore credit, then fence any pinned candidate before retrying.
pub fn victimInAt(s: *pc.Store, skip: ?*pc.Entry, prompt: []const u32, born: u32, own_only: bool, at: ?u32, draftable: bool) ?usize {
    if (policy.victimInAt(s, skip, prompt, born, own_only, at, draftable)) |i| return i;
    if (!hasPinnedCandidate(s, skip, prompt, own_only)) return null;
    if (!finishAndFence(s)) return null;
    return policy.victimInAt(s, skip, prompt, born, own_only, at, draftable);
}

test {
    _ = @import("rows_pin_test.zig");
    _ = @import("lane_host_reply_keep_test.zig");
}
