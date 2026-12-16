//! Byte-exact lane preemption under KV page pool pressure with hysteresis FIFO readmission.
const std = @import("std");
const Allocator = std.mem.Allocator;
const be = @import("backend.zig");
const Engine = @import("engine.zig").Engine;
const Plan = @import("windows.zig").Plan;
const Stream = @import("stream.zig").Stream;

/// Readmission hysteresis settings that prevent eviction-readmission thrashing.
pub const Policy = struct {
    hysteresis_margin: u32 = 2,
    cooldown_rounds: u64 = 2,
};

/// One paused stream whose committed KV and recurrent state live behind a verified swap handle.
pub const Entry = struct {
    stream: *Stream,
    swap: be.SwapHandle,
    pages_needed: u32,
    evicted_at_round: u64,
};

/// Engine-owned preemption queue and counters.
pub const State = struct {
    policy: Policy = .{},
    paused: std.ArrayList(Entry) = .empty,
    evictions: u64 = 0,
    readmissions: u64 = 0,
    drops: u64 = 0,
    restore_errors: u64 = 0,
    committed_rounds: u64 = 0,
    step_committed: usize = 0,

    pub fn deinit(st: *State, gpa: Allocator, b: be.Backend) void {
        const drop = b.vtable.drop_swap;
        for (st.paused.items) |entry| {
            entry.stream.paused = false;
            if (drop) |fn_drop| fn_drop(b.ptr, entry.swap);
            st.drops += 1;
        }
        st.paused.deinit(gpa);
        st.paused = .empty;
    }

    /// True when `s` is paused by preemption: its committed state lives in a queued swap, not on its lane.
    pub fn holds(st: *const State, s: *const Stream) bool {
        for (st.paused.items) |entry| if (entry.stream == s) return true;
        return false;
    }

    pub fn dropStream(st: *State, b: be.Backend, s: *Stream) void {
        for (st.paused.items, 0..) |entry, i| {
            if (entry.stream != s) continue;
            _ = st.paused.orderedRemove(i);
            s.paused = false;
            if (b.vtable.drop_swap) |drop| drop(b.ptr, entry.swap);
            st.drops += 1;
            return;
        }
    }
};

/// Outcome of trying to relieve KV page pressure before a verify window runs.
pub const Outcome = enum { ok, paused_self, cut };

/// Active non-paused streams currently holding device pages.
pub fn activeNonPaused(e: *const Engine) usize {
    var n: usize = 0;
    for (e.live.items) |s| n += @intFromBool(!s.finished and !s.paused);
    return n;
}

/// Deterministic victim: non-paused stream with the most pages (newest admitted breaks ties); never the sole active.
pub fn selectVictim(e: *const Engine) ?*Stream {
    const stream_pages = e.backend.vtable.stream_pages orelse return null;
    if (activeNonPaused(e) <= 1) return null;
    var best: ?*Stream = null;
    var best_pages: u32 = 0;
    for (e.live.items) |s| {
        if (s.finished or s.paused) continue;
        const pages = stream_pages(e.backend.ptr, s);
        if (pages > 0 and (best == null or pages >= best_pages)) {
            best = s;
            best_pages = pages;
        }
    }
    return best;
}

/// Drop uncommitted draft state, export committed KV and recurrent state, and enqueue `s` for FIFO readmission.
pub fn evict(e: *Engine, s: *Stream) !bool {
    if (!e.backend.canPreempt() or s.finished or s.paused) return false;
    if (s.inflight != null) {
        try e.landInflight(s);
        if (s.finished) return false;
    }
    e.late.cancel(s);
    if (e.backend.vtable.unspeculate) |undo| try undo(e.backend.ptr, s);
    if (e.backend.vtable.clear_proposals) |clear| clear(e.backend.ptr, s);
    s.dropHeld(e.gpa);
    s.proposal_depth = null;
    s.held_levels = 0;
    s.priced = null;
    s.mode = null;
    const held_pages = e.backend.vtable.stream_pages.?(e.backend.ptr, s);
    try e.preempt.paused.ensureUnusedCapacity(e.gpa, 1);
    const swap = try e.backend.vtable.evict_lane.?(e.backend.ptr, s);
    const needed = if (swap.pages > 0) swap.pages else held_pages;
    s.paused = true;
    e.preempt.paused.appendAssumeCapacity(.{
        .stream = s,
        .swap = swap,
        .pages_needed = needed,
        .evicted_at_round = e.preempt.committed_rounds,
    });
    e.preempt.evictions += 1;
    return true;
}

/// Restore any forced tokens `windows.plan` popped from `s.force` before preempting `s` out of its round.
fn restoreForced(e: *Engine, s: *Stream, plan: Plan) !void {
    if (plan.forced.len == 0) return;
    try s.force.insertSlice(e.gpa, 0, plan.forced);
}

/// Relieve page pressure for a lone or sequential round before falling back to `cut`.
pub fn relieveOne(e: *Engine, s: *Stream, plan: Plan, w: be.Window) !Outcome {
    const grow = e.backend.vtable.grow orelse return .ok;
    if (!e.backend.canPreempt()) return .cut;
    while (!grow(e.backend.ptr, w)) {
        const victim = selectVictim(e) orelse return .cut;
        if (victim == s) {
            try restoreForced(e, s, plan);
            if (!try evict(e, s)) return .cut;
            return .paused_self;
        }
        if (!try evict(e, victim)) return .cut;
    }
    return .ok;
}

/// Relieve page pressure inside a shared round, compacting already-accepted entries if a victim was among them.
pub fn relieveShared(
    e: *Engine,
    s: *Stream,
    plan: Plan,
    w: be.Window,
    plans: []Plan,
    windows: []be.Window,
    out: []be.Verified,
    kept: *usize,
    remaining: []const Plan,
    total: *u64,
) !Outcome {
    const grow = e.backend.vtable.grow orelse return .ok;
    if (!e.backend.canPreempt()) return .cut;
    while (!grow(e.backend.ptr, w)) {
        const victim = selectVictim(e) orelse return .cut;
        if (victim == s) {
            try restoreForced(e, s, plan);
            if (!try evict(e, s)) return .cut;
            return .paused_self;
        }
        var found_accepted: ?usize = null;
        for (plans[0..kept.*], 0..) |ap, k| {
            if (ap.stream == victim) {
                found_accepted = k;
                break;
            }
        }
        if (found_accepted) |k| {
            try restoreForced(e, victim, plans[k]);
            total.* -= windows[k].rows();
            const tail = kept.* - 1;
            var j = k;
            while (j < tail) : (j += 1) {
                plans[j] = plans[j + 1];
                windows[j] = windows[j + 1];
                out[j] = out[j + 1];
            }
            kept.* = tail;
        } else {
            for (remaining) |rp| {
                if (rp.stream == victim) {
                    try restoreForced(e, victim, rp);
                    break;
                }
            }
        }
        if (!try evict(e, victim)) return .cut;
    }
    return .ok;
}

/// Reap a paused stream that failed swap integrity verification so it never stays live or emits corrupt tokens.
fn failPaused(e: *Engine, s: *Stream, problem: []const u8, reason: @import("stream.zig").Reason) void {
    s.paused = false;
    s.finished = true;
    s.reason = reason;
    s.problem = problem;
    for (e.live.items, 0..) |x, i| {
        if (x == s) {
            _ = e.live.orderedRemove(i);
            break;
        }
    }
    e.release(s);
}

/// Drop cancelled or finished paused entries, then readmit oldest-preempted lanes once headroom and cooldown hold.
pub fn readmit(e: *Engine) !void {
    if (!e.backend.canPreempt() or e.preempt.paused.items.len == 0) return;
    const pool_stats = e.backend.vtable.pool_stats.?;
    const restore_lane = e.backend.vtable.restore_lane.?;
    const drop_swap = e.backend.vtable.drop_swap.?;
    var i: usize = 0;
    while (i < e.preempt.paused.items.len) {
        const entry = e.preempt.paused.items[i];
        if (entry.stream.finished or entry.stream.isCancelled()) {
            _ = e.preempt.paused.orderedRemove(i);
            drop_swap(e.backend.ptr, entry.swap);
            e.preempt.drops += 1;
            if (!entry.stream.finished) {
                entry.stream.finished = true;
                entry.stream.reason = .cancelled;
            }
            entry.stream.paused = false;
            continue;
        }
        i += 1;
    }
    while (e.preempt.paused.items.len > 0) {
        const active = activeNonPaused(e);
        const stats = pool_stats(e.backend.ptr);
        var pick: usize = 0;
        if (active > 0) {
            const entry = e.preempt.paused.items[0];
            if (e.preempt.committed_rounds -| entry.evicted_at_round < e.preempt.policy.cooldown_rounds) break;
            const need = @as(u64, entry.pages_needed) + @as(u64, e.preempt.policy.hysteresis_margin);
            if (@as(u64, stats.free_pages) < need) break;
        } else {
            var found: ?usize = null;
            for (e.preempt.paused.items, 0..) |cand, idx| {
                if (cand.pages_needed <= stats.free_pages) {
                    found = idx;
                    break;
                }
            }
            if (found) |idx| {
                pick = idx;
            } else {
                // Zero active streams remain and no paused stream fits free_pages: reap instead of livelocking.
                const entry = e.preempt.paused.orderedRemove(0);
                drop_swap(e.backend.ptr, entry.swap);
                e.preempt.drops += 1;
                failPaused(e, entry.stream, "preempted lane exceeds available KV pages", .length);
                continue;
            }
        }
        const entry = e.preempt.paused.orderedRemove(pick);
        restore_lane(e.backend.ptr, entry.stream, entry.swap) catch |err| {
            drop_swap(e.backend.ptr, entry.swap);
            e.preempt.drops += 1;
            e.preempt.restore_errors += 1;
            failPaused(e, entry.stream, "preempted lane swap digest mismatch", .@"error");
            return err;
        };
        entry.stream.paused = false;
        e.preempt.readmissions += 1;
    }
}
