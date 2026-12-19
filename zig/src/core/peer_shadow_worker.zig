//! Asynchronous background worker runtime and bounded non-blocking queue for peer shadow-prefill.
const std = @import("std");
const shadow = @import("peer_shadow_prefill.zig");

/// Default bounded token ring capacity per active shadow turn.
pub const default_ring_capacity: usize = 4096;

/// Summary returned when waiting synchronously for a turn to settle.
pub const TurnResult = struct {
    receipt: ?shadow.PublishReceipt = null,
    err: ?anyerror = null,
    stats: shadow.Stats = .{},
};

/// Per-stream non-blocking handle owned by Runtime; decode threads only append to the bounded ring.
pub const Turn = struct {
    rt: *Runtime,
    coord: shadow.Coordinator,
    ring: []u32,
    history: []u32,
    think_close_copy: []u32,
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,
    eos_requested: bool = false,
    aborted: bool = false,
    caller_released: bool = false,
    worker_done: bool = false,
    in_worker: bool = false,
    cancel_flag: std.atomic.Value(bool) = .init(false),
    last_error: ?anyerror = null,
    last_receipt: ?shadow.PublishReceipt = null,

    /// Appends newly committed GPU-0 tokens in O(tokens.len) without ever running peer callbacks here.
    pub fn enqueueTokens(t: *Turn, tokens: []const u32) void {
        if (tokens.len == 0 or t.cancel_flag.load(.acquire)) return;
        const rt = t.rt;
        rt.mutex.lockUncancelable(rt.io);
        defer rt.mutex.unlock(rt.io);
        if (t.aborted or t.eos_requested or t.worker_done) return;
        const avail = t.ring.len - t.count;
        if (tokens.len > avail) {
            // Drop shadow work rather than ever stalling GPU-0 decode when a peer lags behind.
            t.aborted = true;
            t.cancel_flag.store(true, .release);
            rt.ring_overflows += 1;
            rt.cond.signal(rt.io);
            return;
        }
        for (tokens) |tok| {
            t.ring[t.tail] = tok;
            t.tail = (t.tail + 1) % t.ring.len;
        }
        t.count += tokens.len;
        rt.enqueued_tokens += tokens.len;
        rt.cond.signal(rt.io);
    }

    /// Signals EOS publication or cancellation without blocking GPU-0 decode; worker reclaims `t`.
    pub fn finishAsync(t: *Turn, publish_eos: bool) void {
        const rt = t.rt;
        rt.mutex.lockUncancelable(rt.io);
        if (publish_eos) {
            t.eos_requested = true;
        } else {
            t.aborted = true;
            t.cancel_flag.store(true, .release);
        }
        t.caller_released = true;
        rt.cond.signal(rt.io);
        rt.mutex.unlock(rt.io);
    }

    /// Signals EOS or abort, waits for worker and full turn destruction, and returns the turn result.
    pub fn finishAndWait(t: *Turn, publish_eos: bool) TurnResult {
        const rt = t.rt;
        rt.mutex.lockUncancelable(rt.io);
        if (publish_eos) {
            t.eos_requested = true;
        } else {
            t.aborted = true;
            t.cancel_flag.store(true, .release);
        }
        rt.cond.signal(rt.io);
        while (!t.worker_done) {
            rt.drained_cond.waitUncancelable(rt.io, &rt.mutex);
        }
        const res: TurnResult = .{
            .receipt = t.last_receipt,
            .err = t.last_error,
            .stats = t.coord.stats,
        };
        removeTurnLocked(rt, t);
        rt.destroying += 1;
        rt.mutex.unlock(rt.io);
        destroyTurn(rt.gpa, t);
        rt.mutex.lockUncancelable(rt.io);
        rt.destroying -= 1;
        rt.drained_cond.broadcast(rt.io);
        rt.mutex.unlock(rt.io);
        return res;
    }
};

/// Owns the Turn-2 shadow Registry and dedicated background worker thread; zero threads on single GPU.
pub const Runtime = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: shadow.Config,
    ring_capacity: usize,
    peer: ?shadow.PeerTransport,
    registry: shadow.Registry,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    drained_cond: std.Io.Condition = .init,
    worker: ?std.Thread = null,
    stopping: bool = false,
    destroying: usize = 0,
    peer_preempt: std.atomic.Value(bool) = .init(false),
    peer_closed: std.atomic.Value(bool) = .init(false),
    turns: std.ArrayList(*Turn) = .empty,
    enqueued_tokens: u64 = 0,
    ring_overflows: u64 = 0,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        cfg: shadow.Config,
        peer: ?shadow.PeerTransport,
        max_entries: usize,
    ) !*Runtime {
        if (cfg.chunk_grid == 0) return error.InvalidChunkGrid;
        if (cfg.max_answer_tokens == 0) return error.InvalidMaxAnswerTokens;
        const rt = try gpa.create(Runtime);
        errdefer gpa.destroy(rt);
        rt.* = .{
            .gpa = gpa,
            .io = io,
            .cfg = cfg,
            .ring_capacity = default_ring_capacity,
            .peer = peer,
            .registry = shadow.Registry.init(gpa, io, max_entries),
        };
        if (peer != null) {
            rt.worker = try std.Thread.spawn(.{}, workerMain, .{rt});
        }
        return rt;
    }

    pub fn deinit(rt: *Runtime) void {
        rt.mutex.lockUncancelable(rt.io);
        rt.stopping = true;
        for (rt.turns.items) |t| {
            t.aborted = true;
            t.caller_released = true;
            t.cancel_flag.store(true, .release);
        }
        rt.cond.broadcast(rt.io);
        rt.mutex.unlock(rt.io);

        if (rt.worker) |w| w.join();
        for (rt.turns.items) |t| destroyTurn(rt.gpa, t);
        rt.turns.deinit(rt.gpa);
        rt.registry.deinit();
        rt.gpa.destroy(rt);
    }

    /// Broadcasts peer foreground arrival to cancel pending and in-flight peer slices immediately.
    pub fn notifyPeerForeground(rt: *Runtime, busy: bool) void {
        rt.peer_preempt.store(busy, .release);
        if (!busy) return;
        rt.mutex.lockUncancelable(rt.io);
        for (rt.turns.items) |t| t.cancel_flag.store(true, .release);
        rt.cond.broadcast(rt.io);
        rt.mutex.unlock(rt.io);
    }

    /// Starts async shadow tracking for a stream; returns null on single GPU or allocation failure without leaks.
    pub fn beginTurn(rt: *Runtime, history_prefix: []const u32, think_rule: shadow.ThinkRule) ?*Turn {
        return rt.createTurn(history_prefix, think_rule) catch null;
    }

    /// Fallible turn construction helper ensuring every partial allocation unwinds cleanly via errdefer.
    pub fn createTurn(rt: *Runtime, history_prefix: []const u32, think_rule: shadow.ThinkRule) !*Turn {
        const peer = rt.peer orelse return error.NoPeer;
        if (rt.peer_closed.load(.acquire) or rt.peer_preempt.load(.acquire)) return error.PeerBusy;
        if (history_prefix.len == 0 or history_prefix.len > std.math.maxInt(u32) or !think_rule.think_open) return error.Ineligible;
        if (think_rule.think_end < 0 and think_rule.think_close.len == 0) return error.Ineligible;

        const t = try rt.gpa.create(Turn);
        errdefer rt.gpa.destroy(t);
        const ring = try rt.gpa.alloc(u32, rt.ring_capacity);
        errdefer rt.gpa.free(ring);
        const hist = try rt.gpa.dupe(u32, history_prefix);
        errdefer rt.gpa.free(hist);
        const close_copy: []u32 = if (think_rule.think_close.len > 0)
            try rt.gpa.dupe(u32, think_rule.think_close)
        else
            &.{};
        errdefer if (close_copy.len > 0) rt.gpa.free(close_copy);

        var coord = try shadow.Coordinator.init(rt.gpa, rt.cfg, peer);
        errdefer coord.deinit();
        const rule: shadow.ThinkRule = .{
            .think_end = think_rule.think_end,
            .think_close = close_copy,
            .think_open = think_rule.think_open,
        };
        coord.beginTurn(hist, rule);
        t.* = .{
            .rt = rt,
            .coord = coord,
            .ring = ring,
            .history = hist,
            .think_close_copy = close_copy,
        };

        rt.mutex.lockUncancelable(rt.io);
        defer rt.mutex.unlock(rt.io);
        if (rt.stopping) return error.Stopping;
        try rt.turns.append(rt.gpa, t);
        rt.cond.signal(rt.io);
        return t;
    }

    /// Reports whether an EOS publication is still in flight on the background worker thread.
    pub fn hasPendingEos(rt: *Runtime) bool {
        rt.mutex.lockUncancelable(rt.io);
        defer rt.mutex.unlock(rt.io);
        return hasPendingEosLocked(rt);
    }

    /// Waits for any queued EOS publication to land in `rt.registry` so Turn-2 remote fill sees it at 0ms gap.
    pub fn waitPendingEos(rt: *Runtime) void {
        rt.mutex.lockUncancelable(rt.io);
        while (hasPendingEosLocked(rt)) {
            rt.drained_cond.waitUncancelable(rt.io, &rt.mutex);
        }
        rt.mutex.unlock(rt.io);
    }

    /// Waits until all released turns finish AND their snapshot drops/destructions complete, plus remote tickets.
    pub fn drain(rt: *Runtime) void {
        rt.mutex.lockUncancelable(rt.io);
        while (hasPendingReleasedLocked(rt) or rt.destroying > 0) {
            rt.drained_cond.waitUncancelable(rt.io, &rt.mutex);
        }
        rt.mutex.unlock(rt.io);
        rt.registry.waitRunningZero();
    }

    /// Halts all peer callbacks, drops buffered snapshots, and waits for claimed snapshots before peer teardown.
    pub fn quiescePeer(rt: *Runtime) void {
        rt.peer_closed.store(true, .release);
        rt.peer_preempt.store(true, .release);
        rt.mutex.lockUncancelable(rt.io);
        for (rt.turns.items) |t| {
            t.cancel_flag.store(true, .release);
            if (!t.worker_done) t.aborted = true;
        }
        rt.cond.broadcast(rt.io);
        while (hasActiveWorkerTurnLocked(rt) or rt.destroying > 0) {
            rt.drained_cond.waitUncancelable(rt.io, &rt.mutex);
        }
        rt.mutex.unlock(rt.io);
        rt.registry.clear();
        rt.registry.waitRunningZero();
    }
};

fn hasActiveWorkerTurnLocked(rt: *const Runtime) bool {
    for (rt.turns.items) |t| {
        if (!t.worker_done or t.in_worker) return true;
    }
    return false;
}

fn hasPendingEosLocked(rt: *const Runtime) bool {
    for (rt.turns.items) |t| {
        if (t.eos_requested and !t.aborted and !t.worker_done) return true;
    }
    return false;
}

fn hasPendingReleasedLocked(rt: *const Runtime) bool {
    for (rt.turns.items) |t| {
        if (t.caller_released) return true;
    }
    return false;
}

fn removeTurnLocked(rt: *Runtime, target: *Turn) void {
    for (rt.turns.items, 0..) |t, i| {
        if (t == target) {
            _ = rt.turns.orderedRemove(i);
            return;
        }
    }
}

fn destroyTurn(gpa: std.mem.Allocator, t: *Turn) void {
    t.coord.deinit();
    gpa.free(t.ring);
    gpa.free(t.history);
    if (t.think_close_copy.len > 0) gpa.free(t.think_close_copy);
    gpa.destroy(t);
}

const WorkAction = enum { none, tokens, eos, abort };

fn workerMain(rt: *Runtime) void {
    var batch: [256]u32 = undefined;
    rt.mutex.lockUncancelable(rt.io);
    defer rt.mutex.unlock(rt.io);

    while (true) {
        // Reclaim finished turns while holding `destroying > 0` so drain() never returns before drop completes.
        var reclaim_idx: usize = 0;
        while (reclaim_idx < rt.turns.items.len) {
            const candidate = rt.turns.items[reclaim_idx];
            if (candidate.worker_done and candidate.caller_released and !candidate.in_worker) {
                _ = rt.turns.orderedRemove(reclaim_idx);
                rt.destroying += 1;
                rt.mutex.unlock(rt.io);
                destroyTurn(rt.gpa, candidate);
                rt.mutex.lockUncancelable(rt.io);
                rt.destroying -= 1;
                rt.drained_cond.broadcast(rt.io);
                continue;
            }
            reclaim_idx += 1;
        }

        var chosen: ?*Turn = null;
        var action: WorkAction = .none;
        var batch_len: usize = 0;

        for (rt.turns.items) |t| {
            if (t.worker_done or t.in_worker) continue;
            if (t.aborted) {
                chosen = t;
                action = .abort;
                t.count = 0;
                t.head = t.tail;
                break;
            }
            if (t.count > 0) {
                chosen = t;
                action = .tokens;
                batch_len = @min(t.count, batch.len);
                for (0..batch_len) |i| {
                    batch[i] = t.ring[t.head];
                    t.head = (t.head + 1) % t.ring.len;
                }
                t.count -= batch_len;
                break;
            }
            if (t.eos_requested) {
                chosen = t;
                action = .eos;
                break;
            }
        }

        if (chosen) |t| {
            const drop_now = action == .abort and !t.caller_released;
            t.in_worker = true;
            rt.mutex.unlock(rt.io);

            switch (action) {
                .tokens => {
                    _ = t.coord.onTokens(batch[0..batch_len], &t.cancel_flag) catch |err| {
                        t.last_error = err;
                    };
                },
                .eos => {
                    t.last_receipt = t.coord.finishEos(&rt.registry, &t.cancel_flag) catch |err| blk: {
                        t.last_error = err;
                        break :blk null;
                    };
                },
                .abort => {
                    if (drop_now) t.coord.reset();
                },
                .none => {},
            }

            rt.mutex.lockUncancelable(rt.io);
            t.in_worker = false;
            if (action == .eos or action == .abort) {
                t.worker_done = true;
                rt.drained_cond.broadcast(rt.io);
            }
            continue;
        }

        if (rt.stopping and rt.turns.items.len == 0) break;
        rt.cond.waitUncancelable(rt.io, &rt.mutex);
    }
}
