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

/// Immutable checkpoint provenance captured at evict time from committed KV extent and swap digest.
pub const CheckpointProvenance = struct {
    checkpoint_id: u64,
    committed_kv_len: u32,
    weight_revision_hash: [32]u8,
    kv_layout_tag: u64,
    tenant_salt_hash: u64 = 0,
    reasoning_boundary_tag: u64,
    recurrent_only: bool,
    swap_digest: [32]u8,
    stamped: bool,
};

/// Result of checking saved checkpoint provenance against an incoming readmission or edited prompt.
pub const ResumeDecision = struct {
    reuse_tokens: u32,
    recompute_tokens: u32,
    checkpoint_slot: ?u64,
    invalidated_tail: bool,
    can_restore_swap: bool,
};

/// Zero-import validator hook letting core/agent_loop/partial_resume gate real swap restores.
pub const ResumeValidator = struct {
    ctx: *anyopaque,
    validate: *const fn (
        ctx: *anyopaque,
        gpa: Allocator,
        provenance: CheckpointProvenance,
        prev_tokens: []const u32,
        new_tokens: []const u32,
        requested: @import("stream.zig").CheckpointMeta,
        utf8_boundaries: []const u32,
    ) anyerror!ResumeDecision,
};

/// Outcome of attempting partial-resume restoration for a paused stream against edited prompt tokens.
pub const EditedResumeOutcome = union(enum) {
    not_paused,
    restored: ResumeDecision,
    rebuilt: ResumeDecision,
};

/// One paused stream whose committed KV and recurrent state live behind a verified swap handle.
pub const Entry = struct {
    stream: *Stream,
    swap: be.SwapHandle,
    pages_needed: u32,
    evicted_at_round: u64,
    provenance: CheckpointProvenance,
};

/// Engine-owned preemption queue and counters.
pub const State = struct {
    policy: Policy = .{},
    paused: std.ArrayList(Entry) = .empty,
    evictions: u64 = 0,
    readmissions: u64 = 0,
    drops: u64 = 0,
    restore_errors: u64 = 0,
    provenance_rejections: u64 = 0,
    committed_rounds: u64 = 0,
    step_committed: usize = 0,
    next_checkpoint_id: u64 = 0,
    active_meta: @import("stream.zig").CheckpointMeta = .{},
    resume_validator: ?ResumeValidator = null,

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
    e.preempt.next_checkpoint_id +%= 1;
    if (e.preempt.next_checkpoint_id == 0) e.preempt.next_checkpoint_id = 1;
    const meta = if (s.checkpoint_meta.stamped) s.checkpoint_meta else e.preempt.active_meta;
    e.preempt.paused.appendAssumeCapacity(.{
        .stream = s,
        .swap = swap,
        .pages_needed = needed,
        .evicted_at_round = e.preempt.committed_rounds,
        .provenance = .{
            .checkpoint_id = e.preempt.next_checkpoint_id,
            .committed_kv_len = @intCast(@min(s.cache_len, std.math.maxInt(u32))),
            .weight_revision_hash = meta.weight_revision_hash,
            .kv_layout_tag = meta.kv_layout_tag,
            .tenant_salt_hash = s.checkpoint_meta.tenant_salt_hash,
            .reasoning_boundary_tag = meta.reasoning_boundary_tag,
            .recurrent_only = meta.recurrent_only,
            .swap_digest = swap.digest,
            .stamped = meta.stamped,
        },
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
        if (e.preempt.resume_validator) |val| {
            if (entry.provenance.stamped or e.preempt.active_meta.stamped) {
                var req_meta = if (e.preempt.active_meta.stamped) e.preempt.active_meta else entry.stream.checkpoint_meta;
                req_meta.tenant_salt_hash = entry.stream.checkpoint_meta.tenant_salt_hash;
                const committed_n: usize = @min(entry.provenance.committed_kv_len, entry.stream.context.items.len);
                const tok = entry.stream.context.items[0..committed_n];
                const dec = val.validate(val.ctx, e.gpa, entry.provenance, tok, tok, req_meta, &.{}) catch {
                    drop_swap(e.backend.ptr, entry.swap);
                    e.preempt.drops += 1;
                    e.preempt.restore_errors += 1;
                    e.preempt.provenance_rejections += 1;
                    failPaused(e, entry.stream, "preempted lane provenance validation failed", .@"error");
                    continue;
                };
                if (!dec.can_restore_swap) {
                    drop_swap(e.backend.ptr, entry.swap);
                    e.preempt.drops += 1;
                    e.preempt.restore_errors += 1;
                    e.preempt.provenance_rejections += 1;
                    failPaused(e, entry.stream, "preempted lane checkpoint provenance mismatch", .@"error");
                    continue;
                }
            }
        }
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

/// Transactionally resumes a paused stream for edited tokens via exact swap restore or fresh prefill rebuild.
pub fn resumeEdited(
    e: *Engine,
    s: *Stream,
    new_tokens: []const u32,
    requested: @import("stream.zig").CheckpointMeta,
    utf8_boundaries: []const u32,
) !EditedResumeOutcome {
    const val = e.preempt.resume_validator orelse return error.NoResumeValidator;
    const restore_lane = e.backend.vtable.restore_lane orelse return error.PreemptionUnsupported;
    const drop_swap = e.backend.vtable.drop_swap orelse return error.PreemptionUnsupported;
    const idx = for (e.preempt.paused.items, 0..) |entry, i| {
        if (entry.stream == s) break i;
    } else return .not_paused;
    const entry = e.preempt.paused.items[idx];
    const committed_n: usize = @min(entry.provenance.committed_kv_len, s.context.items.len);
    const dec = try val.validate(val.ctx, e.gpa, entry.provenance, s.context.items[0..committed_n], new_tokens, requested, utf8_boundaries);
    if (dec.can_restore_swap and dec.recompute_tokens == 0 and dec.reuse_tokens == new_tokens.len and new_tokens.len == committed_n) {
        restore_lane(e.backend.ptr, s, entry.swap) catch |err| {
            if (err == error.LaneMemory) return err;
            _ = e.preempt.paused.orderedRemove(idx);
            drop_swap(e.backend.ptr, entry.swap);
            e.preempt.drops += 1;
            e.preempt.restore_errors += 1;
            failPaused(e, s, "edited resume swap restore failed", .@"error");
            return err;
        };
        _ = e.preempt.paused.orderedRemove(idx);
        s.paused = false;
        e.preempt.readmissions += 1;
        return .{ .restored = dec };
    }
    if (new_tokens.len == 0 or s.grammar != null or s.proposer != null or s.draft_hint != null or s.logprobs != null or s.images.len > 0 or s.audios.len > 0 or s.reuse.hook != null or s.promptOnly()) {
        return error.CannotRebuildEditedStream;
    }
    if (e.preempt.active_meta.stamped and (!std.mem.eql(u8, &requested.weight_revision_hash, &e.preempt.active_meta.weight_revision_hash) or requested.kv_layout_tag != e.preempt.active_meta.kv_layout_tag)) {
        return error.EngineMetadataMismatch;
    }
    try s.context.ensureTotalCapacity(e.gpa, new_tokens.len);
    _ = e.preempt.paused.orderedRemove(idx);
    drop_swap(e.backend.ptr, entry.swap);
    e.preempt.drops += 1;
    if (dec.invalidated_tail) e.preempt.provenance_rejections += 1;
    for (e.live.items, 0..) |x, live_i| {
        if (x == s) {
            _ = e.live.orderedRemove(live_i);
            break;
        }
    }
    s.long_loop.deinit(e.gpa);
    s.long_loop = .{};
    s.answer_long_loop.deinit(e.gpa);
    s.answer_long_loop = .{};
    s.think_open = s.initial_think_open;
    s.answer_from = null;
    s.think_seen = false;
    s.loop_period = null;
    s.answer_loop_period = null;
    s.rounds = 0;
    s.drafted = 0;
    s.accepted = 0;
    s.branch_rows = 0;
    s.branch_accepted = 0;
    s.min_rows = 0;
    s.shared_round = false;
    s.settle_step = false;
    s.root_copy_miss = false;
    s.reuse = .{};
    s.cached = 0;
    s.rebuilt = null;
    s.cache_why = null;
    s.reuse_failed = false;
    s.reuse_error = null;
    s.fill_at.store(0, .release);
    s.fed = 0;
    s.force.clearRetainingCapacity();
    s.rows.clearRetainingCapacity();
    s.prompt_rows.clearRetainingCapacity();
    s.prefill_widths.clearRetainingCapacity();
    s.prefill_widths_failed = false;
    s.dropRoundState(e.gpa);
    s.context.clearRetainingCapacity();
    s.context.appendSliceAssumeCapacity(new_tokens);
    s.prompt_len = new_tokens.len;
    s.cache_len = 0;
    s.pending = null;
    s.finished = false;
    s.reason = .none;
    s.problem = "";
    s.checkpoint_meta = requested;
    s.paused = false;
    @import("open.zig").add(e, s) catch |err| {
        failPaused(e, s, "edited prompt prefill rebuild failed", .@"error");
        return err;
    };
    return .{ .rebuilt = dec };
}
