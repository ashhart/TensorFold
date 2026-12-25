//! Strict idle-only post-EOS warm prefill for DeepSeek-V4.1 with zero-GPU yield deferral.
const std = @import("std");
const lanes = @import("lanes");
const Stream = lanes.Stream;
const ln = @import("lanes.zig");
const iface = @import("iface.zig");
const retire_mod = @import("lane_retire.zig");

/// Quiet window before a background warm pass starts its first prefill chunk, matching sibling families.
pub const warm_quiet: u64 = 150 * std.time.ns_per_ms;

/// Snapshot and piece alignment grid (matches ced.grid).
pub const grid: u64 = 16;

/// Minimum prompt length eligible for a saved prompt snapshot (matches ced.session_min).
pub const session_min: u64 = 64;

/// Default maximum tokens per interruptible warm chunk so foreground arrivals preempt promptly.
pub const default_chunk_rows: u64 = 256;

pub const Outcome = enum {
    none,
    completed,
    already_warm,
    too_short,
    unsupported_no_pieces,
    yielded_idle,
    yielded_partial,
    cancelled,
    failed,
};

/// Full per-pass accounting counting attempted restore/piece/save ops and deferred vs completed retirement.
pub const Receipt = struct {
    outcome: Outcome = .none,
    prompt_len: u64 = 0,
    reused_rows: u64 = 0,
    prefilled_rows: u64 = 0,
    committed_at: u64 = 0,
    chunks_run: u32 = 0,
    partial_saved: bool = false,
    retire_deferred: bool = false,
    begin_ops: u32 = 0,
    piece_ops: u32 = 0,
    save_ops: u32 = 0,
    retire_ops: u32 = 0,

    pub fn totalGpuOps(r: Receipt) u32 {
        return r.begin_ops + r.piece_ops + r.save_ops + r.retire_ops;
    }
};

pub const Accounting = struct {
    passes: u64 = 0,
    completed: u64 = 0,
    skipped_warm: u64 = 0,
    skipped_short: u64 = 0,
    unsupported_no_pieces: u64 = 0,
    yielded_before_gpu: u64 = 0,
    yielded_partial: u64 = 0,
    partial_commits: u64 = 0,
    deferred_retires: u64 = 0,
    cancelled: u64 = 0,
    failed: u64 = 0,
    reused_rows: u64 = 0,
    prefilled_rows: u64 = 0,
    begin_ops: u64 = 0,
    piece_ops: u64 = 0,
    save_ops: u64 = 0,
    retire_ops: u64 = 0,
    warm_slots: [@import("iface.zig").max_slots]bool = @splat(false),
    last: Receipt = .{},

    pub fn record(a: *Accounting, r: Receipt) void {
        a.passes += 1;
        a.reused_rows += r.reused_rows;
        a.prefilled_rows += r.prefilled_rows;
        a.begin_ops += r.begin_ops;
        a.piece_ops += r.piece_ops;
        a.save_ops += r.save_ops;
        if (r.partial_saved) a.partial_commits += 1;
        if (r.retire_deferred) a.deferred_retires += 1;
        switch (r.outcome) {
            .none => {},
            .completed => a.completed += 1,
            .already_warm => a.skipped_warm += 1,
            .too_short => a.skipped_short += 1,
            .unsupported_no_pieces => a.unsupported_no_pieces += 1,
            .yielded_idle => a.yielded_before_gpu += 1,
            .yielded_partial => a.yielded_partial += 1,
            .cancelled => a.cancelled += 1,
            .failed => a.failed += 1,
        }
        a.last = r;
    }
};

/// Returns the LaneHost quiet window for DeepSeek-V4.1 warm turns when enabled.
pub fn quietFor(enabled: bool) u64 {
    return if (enabled) warm_quiet else 0;
}

/// Identifies a background warm-turn pass created by LaneHost (max_new == 0 with a yield hook).
pub fn isWarmPass(s: *const Stream) bool {
    return s.max_new == 0 and s.yield_check != null and s.logprobs == null and s.prompt_logprobs == null;
}

/// Last grid-aligned snapshot boundary strictly before a prompt's end (matches ced.snapshotPoint).
pub fn snapshotPoint(n: u64) u64 {
    return if (n > 0) (n - 1) / grid * grid else 0;
}

/// Snapshot position for a prompt of `n` tokens resumed at `cached`, or null when no save is needed.
pub fn savePoint(n: u64, cached: u64) ?u64 {
    const s = snapshotPoint(n);
    return if (s > cached and s >= session_min) s else null;
}

/// Grid-aligned warm chunk size capped at `default_chunk_rows` for low-latency foreground preemption.
pub fn chunkRows(step_rows: u32) u64 {
    if (step_rows == 0) return default_chunk_rows;
    const capped: u64 = @min(@as(u64, step_rows), default_chunk_rows);
    const aligned = capped / grid * grid;
    return if (aligned >= grid) aligned else grid;
}

/// Next grid-aligned chunk end in (pos, save_at], guaranteeing every boundary aligns to `grid`.
pub fn nextChunkEnd(pos: u64, save_at: u64, step: u64) u64 {
    if (pos >= save_at) return save_at;
    const aligned_step = if (step >= grid) step / grid * grid else grid;
    if (pos % grid != 0) return @min(save_at, (pos / grid + 1) * grid);
    return @min(save_at, pos + aligned_step);
}

fn note(stats: ?*Accounting, r: Receipt) void {
    if (stats) |a| a.record(r);
}

/// Runs an interruptible idle-only warm pass; defers slot retirement on detected yield for zero GPU unwind.
pub fn prefill(x: *ln.Lanes, s: *Stream, stats: ?*Accounting) anyerror!void {
    const ids = s.prompt();
    if (s.isCancelled()) {
        note(stats, .{ .outcome = .cancelled, .prompt_len = ids.len });
        return error.Cancelled;
    }
    if (s.yields() or x.streams.count() > 0) {
        note(stats, .{ .outcome = .yielded_idle, .prompt_len = ids.len });
        return error.Yielded;
    }
    if (!x.target.pieces()) {
        note(stats, .{ .outcome = .unsupported_no_pieces, .prompt_len = ids.len });
        return error.Yielded;
    }
    if (snapshotPoint(ids.len) < session_min) {
        s.fill_at.store(0, .monotonic);
        note(stats, .{ .outcome = .too_short, .prompt_len = ids.len });
        return;
    }

    retire_mod.recover(x);
    const slot = x.free.pop() orelse {
        note(stats, .{ .outcome = .yielded_idle, .prompt_len = ids.len });
        return error.Yielded;
    };
    const st = x.gpa.create(ln.St) catch |e| {
        x.free.appendAssumeCapacity(slot);
        return e;
    };
    st.* = .{ .slot = slot };
    x.by_slot[slot] = st;
    if (stats) |a| a.warm_slots[slot] = true;

    var defer_retire = false;
    var recorded = false;
    var attempted_begin: u32 = 0;
    var attempted_pieces: u32 = 0;
    var attempted_saves: u32 = 0;
    errdefer {
        // Yield/cancel unwind marks `retired` in RAM only (zero GPU sync/release); recover() drains later.
        x.retired[slot] = true;
        var did_retire: u32 = 0;
        if (!defer_retire) {
            if (retire_mod.retire(x, st)) did_retire = 1;
        }
        if (!recorded) {
            note(stats, .{
                .outcome = .failed,
                .prompt_len = ids.len,
                .retire_deferred = defer_retire,
                .begin_ops = attempted_begin,
                .piece_ops = attempted_pieces,
                .save_ops = attempted_saves,
                .retire_ops = did_retire,
            });
        }
    }

    try x.settle();
    if (s.isCancelled()) {
        defer_retire = true;
        recorded = true;
        note(stats, .{ .outcome = .cancelled, .prompt_len = ids.len, .retire_deferred = true });
        return error.Cancelled;
    }
    if (s.yields() or x.streams.count() > 0) {
        defer_retire = true;
        recorded = true;
        note(stats, .{ .outcome = .yielded_idle, .prompt_len = ids.len, .retire_deferred = true });
        return error.Yielded;
    }

    if (x.spec) |*sp| sp.forget(slot);
    x.pass.reset(slot);
    x.policy.depth.reset(slot);
    x.target.admit(slot, 0);
    if (s.images.len > 0) try x.target.setImages(slot, s.images);

    attempted_begin = 1;
    const begun = x.target.begin(slot, ids) catch |e| switch (e) {
        error.NoPieces => {
            recorded = true;
            note(stats, .{ .outcome = .unsupported_no_pieces, .prompt_len = ids.len, .begin_ops = 1, .retire_ops = 1 });
            return error.Yielded;
        },
        error.LaneMemory, error.PoolExhausted, error.SlotUnavailable => {
            recorded = true;
            note(stats, .{ .outcome = .yielded_idle, .prompt_len = ids.len, .begin_ops = 1, .retire_ops = 1 });
            return error.Yielded;
        },
        else => return e,
    };
    return runPieces(x, st, s, ids, begun, stats, &defer_retire, &recorded, &attempted_pieces, &attempted_saves);
}

fn runPieces(
    x: *ln.Lanes,
    st: *ln.St,
    s: *Stream,
    ids: []const u32,
    begun: iface.Target.Begun,
    stats: ?*Accounting,
    defer_retire: *bool,
    recorded: *bool,
    attempted_pieces: *u32,
    attempted_saves: *u32,
) anyerror!void {
    s.cached = @intCast(begun.at);
    if (begun.miss) |m| s.cache_why = iface.Target.missWhy(m);
    s.fill_at.store(@intCast(begun.at), .monotonic);

    const target_save = savePoint(ids.len, begun.at) orelse {
        st.len = begun.at;
        try x.streams.put(x.gpa, s, st);
        recorded.* = true;
        note(stats, .{
            .outcome = .already_warm,
            .prompt_len = ids.len,
            .reused_rows = begun.at,
            .committed_at = begun.at,
            .begin_ops = 1,
        });
        return;
    };

    const step = chunkRows(x.opts.step_rows);
    var pos: u64 = begun.at;
    var last_saved_at: u64 = begun.at;
    var chunks: u32 = 0;

    while (pos < target_save) {
        const cancelled = s.isCancelled();
        const yielded = !cancelled and (s.yields() or x.streams.count() > 0);
        if (cancelled or yielded) {
            // Defer slot retirement to the next idle boundary so yield unwinds with zero GPU ops.
            defer_retire.* = true;
            recorded.* = true;
            s.fill_at.store(@intCast(last_saved_at), .monotonic);
            const outcome: Outcome = if (cancelled)
                .cancelled
            else if (pos > begun.at)
                .yielded_partial
            else
                .yielded_idle;
            note(stats, .{
                .outcome = outcome,
                .prompt_len = ids.len,
                .reused_rows = begun.at,
                .prefilled_rows = pos - begun.at,
                .committed_at = last_saved_at,
                .chunks_run = chunks,
                .partial_saved = last_saved_at > begun.at,
                .retire_deferred = true,
                .begin_ops = 1,
                .piece_ops = attempted_pieces.*,
                .save_ops = attempted_saves.*,
            });
            return if (cancelled) error.Cancelled else error.Yielded;
        }

        const next = nextChunkEnd(pos, target_save, step);
        const should_save = next >= session_min and next % grid == 0;
        attempted_pieces.* += 1;
        if (should_save) attempted_saves.* += 1;
        x.target.piece(st.slot, ids, pos, next, should_save) catch |e| switch (e) {
            error.PoolExhausted => {
                defer_retire.* = s.isCancelled() or s.yields() or x.streams.count() > 0;
                recorded.* = true;
                note(stats, .{
                    .outcome = if (pos > begun.at) .yielded_partial else .yielded_idle,
                    .prompt_len = ids.len,
                    .reused_rows = begun.at,
                    .prefilled_rows = pos - begun.at,
                    .committed_at = last_saved_at,
                    .chunks_run = chunks,
                    .partial_saved = last_saved_at > begun.at,
                    .retire_deferred = defer_retire.*,
                    .begin_ops = 1,
                    .piece_ops = attempted_pieces.*,
                    .save_ops = attempted_saves.*,
                    .retire_ops = if (defer_retire.*) 0 else 1,
                });
                return error.Yielded;
            },
            else => return e,
        };
        chunks += 1;
        if (should_save) last_saved_at = next;
        pos = next;
        s.fill_at.store(@intCast(pos), .monotonic);
    }

    st.len = target_save;
    try x.streams.put(x.gpa, s, st);
    recorded.* = true;
    note(stats, .{
        .outcome = .completed,
        .prompt_len = ids.len,
        .reused_rows = begun.at,
        .prefilled_rows = target_save - begun.at,
        .committed_at = last_saved_at,
        .chunks_run = chunks,
        .begin_ops = 1,
        .piece_ops = attempted_pieces.*,
        .save_ops = attempted_saves.*,
    });
}
