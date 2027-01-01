//! How a lane host ends jobs it will not run on: cancellations named since the last round, a failed round, a close.
const std = @import("std");
const api = @import("engine_api.zig");
const fill = @import("lane_host_fill.zig");
const lane_halt = @import("lane_halt.zig");
const lane_stream = @import("lane_stream.zig");
const recalls = @import("lane_host_recall.zig");
const load = @import("lane_host_load.zig");
const status = @import("lane_host_status.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;

/// Whether any cancellation is waiting in the heap queue, inline OOM buffer, or cancel-all latch (lock held).
pub fn hasPendingCancels(h: anytype) bool {
    const T = @typeInfo(@TypeOf(h)).pointer.child;
    if (h.cancels.items.len > 0) return true;
    if (comptime @hasField(T, "cancel_overflow_len")) if (h.cancel_overflow_len > 0) return true;
    if (comptime @hasField(T, "cancel_all_on_oom")) if (h.cancel_all_on_oom) return true;
    return false;
}

/// Whether `id` is pending cancellation under the heap queue, inline OOM buffer, or cancel-all latch (lock held).
pub fn cancelPending(h: *const LaneHost, id: api.Id) bool {
    return h.cancel_all_on_oom or
        std.mem.indexOfScalar(api.Id, h.cancels.items, id) != null or
        std.mem.indexOfScalar(api.Id, h.cancel_overflow[0..h.cancel_overflow_len], id) != null;
}

/// Enqueues a cancellation with `h.mutex` already held, never dropping it on OOM, and wakes the host loop.
pub fn queueCancelLocked(h: *LaneHost, id: api.Id) void {
    if (h.cancels.append(h.gpa, id)) |_| {} else |_| {
        const overflow = h.cancel_overflow[0..h.cancel_overflow_len];
        if (std.mem.indexOfScalar(api.Id, overflow, id) == null) {
            if (h.cancel_overflow_len < h.cancel_overflow.len) {
                h.cancel_overflow[h.cancel_overflow_len] = id;
                h.cancel_overflow_len += 1;
            } else h.cancel_all_on_oom = true;
        }
        const count = h.oom_cancel_fallbacks.fetchAdd(1, .monotonic) + 1;
        if (!@import("builtin").is_test) std.log.scoped(.lane_host).err("cancel queue OOM for request {d}; fallback active (count={d}, cancel_all={})", .{ id, count, h.cancel_all_on_oom });
    }
    h.wake.signal(h.io);
}

/// Enqueues a cancellation without ever dropping it on OOM: falls back to an inline buffer, then a cancel-all latch.
pub fn queueCancel(h: *LaneHost, id: api.Id) void {
    h.mutex.lockUncancelable(h.io);
    defer h.mutex.unlock(h.io);
    if (h.restoration.id == id) {
        h.restoration.cancelled = true;
        return;
    }
    queueCancelLocked(h, id);
}

/// Cancels queued and admitted jobs named since the last round; the names are taken whole, so none is lost to memory.
pub fn takeCancels(h: *LaneHost) void {
    h.lock();
    var ids = h.cancels;
    h.cancels = .empty;
    var overflow: [16]api.Id = undefined;
    const overflow_len: usize = h.cancel_overflow_len;
    @memcpy(overflow[0..overflow_len], h.cancel_overflow[0..overflow_len]);
    h.cancel_overflow_len = 0;
    if (h.cancel_all_on_oom) {
        h.cancel_all_on_oom = false;
        var queued = h.queued;
        h.queued = .empty;
        var admitted = h.admitted;
        h.admitted = .empty;
        h.filling.clearRetainingCapacity();
        h.unlock();
        status.noteLive(h);
        defer ids.deinit(h.gpa);
        defer queued.deinit(h.gpa);
        defer admitted.deinit(h.gpa);
        for (admitted.items) |job| cancelOneJob(h, job);
        for (queued.items) |job| h.finish(job, .cancelled, "");
        return;
    }
    h.unlock();
    defer ids.deinit(h.gpa);
    for (ids.items) |id| cancelOneById(h, id);
    for (overflow[0..overflow_len]) |id| cancelOneById(h, id);
}

fn cancelOneById(h: *LaneHost, id: api.Id) void {
    var found: ?*Job = null;
    // the status reader walks `admitted` under this lock: the removal joins the walk's critical section
    h.lock();
    for (h.queued.items, 0..) |job, i| if (job.id == id) {
        found = h.queued.orderedRemove(i);
        break;
    };
    if (found == null) for (h.admitted.items, 0..) |job, i| if (job.id == id) {
        fill.unfill(h, job);
        found = h.admitted.orderedRemove(i);
        break;
    };
    h.unlock();
    if (found) |job| cancelOneJob(h, job);
}

fn cancelOneJob(h: *LaneHost, job: *Job) void {
    if (job.fill_began and job.prefilled == null and !job.stream.finished) {
        h.core.settleOrKeep(); // a partial prompt is kept with no pipelined round in flight
        @import("lane_host_load.zig").calling(h, job);
        if (h.core.backend.vtable.cancel_prefill) |keep_prefix| {
            keep_prefix(h.core.backend.ptr, &job.stream) catch |err| {
                _ = dropFailed(h, job, err);
                return;
            };
        } else job.stream.keepInterruptedPrefill(@import("lane_host_mem_governor.zig").progress(h, job));
    }
    if (job.started and !job.stream.finished) h.core.discard(&job.stream);
    // a cancel between two prompt calls ends the request with no call failing: this line marks the end
    if (job.fill_began) if (h.trace) |t| {
        const at = t.now();
        t.line(.{ .t0_ns = at, .t1_ns = at, .kind = .cancel, .id = job.id, .stream = job.seq, .rows_to = job.stream.fill_at.load(.monotonic) });
    };
    h.finish(job, .cancelled, "");
}

/// The backend's failure hook hears a round's or request's error; the caller chooses the message.
pub fn failed(h: *const LaneHost, err: anyerror) void {
    if (h.failure) |f| f.call(f.ctx, err);
}

/// A request the backend failed: the failure hook hears the error and the request ends with the backend's words.
pub fn dropFailed(h: *LaneHost, job: *Job, err: anyerror) bool {
    if (err == error.MemoryRestoreFailed and job.memory_snap != null and job.mongrel_kv_snap == null) return unfold(h, job);
    failed(h, err);
    load.failed(h, .backend_prompt);
    return h.drop(job, if (err == error.MemoryRestoreFailed and job.mongrel_kv_snap != null) job.refusedReason() else h.words(err));
}

/// Hands a stream the tokens its rounds committed since the last delivery (their logprob rows first).
pub fn send(h: *LaneHost, job: *Job) void {
    var total: usize = 0;
    var firsts: usize = 0;
    sendAccum(h, job, &total, &firsts);
    status.noteDecodedBatch(h, total, firsts);
}

/// Emits pending tokens without publishing status; caller batches `status.noteDecodedBatch`.
fn sendAccum(h: *LaneHost, job: *Job, total: *usize, firsts: *usize) void {
    const emitted = job.stream.emitted();
    if (emitted.len > job.delivered) {
        if (job.stream.logprobs != null) LaneHost.emit(job, .{ .logprobs = job.stream.rows.items[job.delivered..emitted.len] });
        LaneHost.emit(job, .{ .tokens = emitted[job.delivered..] });
        status.traceDecoded(h, job, emitted.len);
        if (h.auto_serve.mode != .off) @import("lane_host_latency.zig").noteDelivered(h, job, emitted.len - job.delivered);
        total.* += emitted.len - job.delivered;
        if (job.delivered == 0) firsts.* += 1;
        job.delivered = emitted.len;
    }
}

/// Sends a stream's new tokens; true once it has finished and left the lists a status read walks.
pub fn deliver(h: *LaneHost, job: *Job) bool {
    var total: usize = 0;
    var firsts: usize = 0;
    sendAccum(h, job, &total, &firsts);
    if (!job.stream.finished) {
        status.noteDecodedBatch(h, total, firsts);
        return false;
    }
    return finishDone(h, job, &total, &firsts);
}

/// Batched deliver for a round: accumulates decoded counts for one status publish per round.
fn deliverBatched(h: *LaneHost, job: *Job, total: *usize, firsts: *usize) bool {
    sendAccum(h, job, total, firsts);
    if (!job.stream.finished) return false;
    return finishDone(h, job, total, firsts);
}

/// Removes a finished job and ends it: its event reads a status with any pending decoded counts.
fn finishDone(h: *LaneHost, job: *Job, total: *usize, firsts: *usize) bool {
    h.remove(job);
    if (total.* > 0) {
        status.addDecoded(h, total.*, firsts.*); // published with the job's end
        total.* = 0;
        firsts.* = 0;
    }
    h.finish(job, switch (job.stream.reason) {
        .length => .length,
        .cancelled => .cancelled,
        .@"error" => .failed,
        else => .stop,
    }, job.stream.problem);
    return true;
}

/// Sends replies and finishes jobs only after the core has reaped terminal streams.
pub fn deliverPending(h: *LaneHost) void {
    var total: usize = 0;
    var firsts: usize = 0;
    var i: usize = 0;
    while (i < h.admitted.items.len) {
        const job = h.admitted.items[i];
        if (h.srpt.on and job.stream.finished) h.srpt.seen(&job.stream);
        if (deliverBatched(h, job, &total, &firsts)) continue;
        i += 1;
    }
    status.noteDecodedBatch(h, total, firsts);
}

/// A failed round takes the live streams (paused among them) and its unrun finals' prompts; the rest keep their places.
pub fn failRound(h: *LaneHost, err: anyerror) void {
    failed(h, err);
    std.log.warn("lane host: a round failed ({s}): the round's streams fail", .{@errorName(err)});
    h.core.sweep() catch {};
    h.lock();
    var jobs = h.admitted;
    h.admitted = .empty;
    h.unlock();
    defer jobs.deinit(h.gpa);
    var lost: usize = 0;
    for (jobs.items) |job| {
        var in_round = false;
        if (job.started) for (h.core.live.items) |x| {
            if (x == &job.stream) {
                in_round = true;
                break;
            }
        };
        // the planner has a prompt planned to its end decoding and offers it to no later plan: fail it, not strand it
        if (!in_round and !(job.started and !job.stream.finished and plannedToEnd(h, job))) {
            h.lock();
            const kept = h.admitted.append(h.gpa, job);
            h.unlock();
            // the list could not take the job back; fail it rather than leak it
            if (kept) |_| continue else |_| {}
        }
        jobs.items[lost] = job;
        lost += 1;
    }
    // the kept jobs are back first: each event's status counts them
    for (jobs.items[0..lost]) |job| endFailed(h, job, @errorName(err));
}

/// Whether the plan carried the prompt to its end: its final is listed, or a piece ends at the prompt's last row.
fn plannedToEnd(h: *const LaneHost, job: *const Job) bool {
    const key = @intFromPtr(job);
    for (h.finals.items) |at| if (at == key) return true;
    const end: u64 = job.request.prompt.len -| 1;
    if (end == 0) return false;
    for (h.pieces.items) |piece| if (piece.key == key and piece.end == end) return true;
    return false;
}

/// A failed round ends every job it admitted, with the backend's error; the list is taken whole, not copied.
pub fn failAll(h: *LaneHost, message: []const u8) void {
    std.log.warn("lane host: a round failed ({s}): every admitted stream fails", .{message});
    h.core.sweep() catch {};
    h.lock();
    var jobs = h.admitted;
    h.admitted = .empty;
    h.unlock();
    defer jobs.deinit(h.gpa);
    for (jobs.items) |job| endFailed(h, job, message);
}

/// Ends a failed job: off the filling list, its stream discarded unless already finished.
fn endFailed(h: *LaneHost, job: *Job, message: []const u8) void {
    h.lock();
    fill.unfill(h, job);
    h.load.failures[@backingInt(load.Failure.backend_round)] += 1;
    h.unlock();
    if (job.started and !job.stream.finished) h.core.discard(&job.stream);
    h.finish(job, .failed, message);
}

/// Ends every queued and admitted job cancelled (the cancellations named before it first), copying nothing.
pub fn closeAll(h: *LaneHost) void {
    if (h.halt_reason) |reason| return lane_halt.haltAll(h, reason);
    takeCancels(h);
    h.lock();
    var queued = h.queued;
    h.queued = .empty;
    var admitted = h.admitted;
    h.admitted = .empty;
    h.filling.clearRetainingCapacity();
    h.unlock();
    status.noteLive(h); // empty before any terminal job or stream is deinitialized
    defer queued.deinit(h.gpa);
    defer admitted.deinit(h.gpa);
    for (admitted.items) |job| {
        if (job.started and !job.stream.finished) h.core.discard(&job.stream);
        h.finish(job, .cancelled, "");
    }
    for (queued.items) |job| h.finish(job, .cancelled, "");
}

/// A memory prefix its backend could not restore: back to the queue's front to run its own prompt, without memory.
pub fn unfold(h: *LaneHost, job: *Job) bool {
    @import("lane_host_fill.zig").unfill(h, job);
    if (job.memory_snap) |snap| if (h.folded_memory) |fm| fm.dropSnap(fm.ctx, snap);
    job.memory_snap = null;
    h.gpa.free(job.memory_prompt);
    job.memory_prompt = &.{};
    job.memory_refused = true;
    return again(h, job, true);
}

/// No memory for another lane yet: the job waits at the queue's head, and admission holds until a job ends.
pub fn requeue(h: *LaneHost, job: *Job) bool {
    return again(h, job, false);
}

/// `job` back at the queue's front, `always` or while other jobs run (memory comes back only as they end).
fn again(h: *LaneHost, job: *Job, always: bool) bool {
    if (job.stream.pending != null or job.delivered != 0) return h.drop(job, "memory failure after first-token commit");
    h.lock();
    for (h.admitted.items, 0..) |j, i| if (j == job) {
        _ = h.admitted.orderedRemove(i);
        break;
    };
    @import("lane_host_ledger.zig").release(h, job); // it promises again when it is next taken
    const others = h.admitted.items.len;
    // with nothing else running no memory comes back: it would wait forever (a memory retry never waits on memory)
    const waits = (always or others > 0) and blk: {
        h.queued.insert(h.gpa, 0, job) catch break :blk false;
        break :blk true;
    };
    load.ended(job); // before the teardown: this attempt's time leaves with it
    if (waits) {
        h.load.requeued += 1;
        if (!always) h.memory_lanes = others; // under the lock: a publish reads it
    } else if (others == 0) h.load.failures[@backingInt(load.Failure.lane_memory_alone)] += 1;
    h.unlock();
    if (!waits) {
        h.finish(job, .failed, if (others > 0) "out of memory" else alone_words);
        return true;
    }
    job.fill_on.store(false, .release); // off the lists before the teardown a status reader could have walked into
    status.publish(h); // the fill ends here
    job.reported();
    if (job.stream.grammar) |g| g.deinit(h.gpa); // the next admission compiles its own
    job.stream.deinit(h.gpa);
    lane_stream.freeProposer(h, job);
    if (job.request.mongrel_kv != null and job.memory_prompt.len > 0) {
        h.gpa.free(job.memory_prompt);
        job.memory_prompt = &.{};
    }
    recalls.release(job);
    job.started = false;
    job.fill_began = false;
    job.reached = 0;
    job.fork_mark = false;
    job.cache_promise = .{};
    job.entry = null; // looked up again at its next admission
    job.lent = null;
    h.gpa.free(job.marks);
    job.marks = &.{};
    h.gpa.free(job.key);
    job.key = &.{};
    return false;
}

const alone_words = "the engine has no memory for this request's caches with nothing else running: lower --context or --parallel";

test {
    _ = @import("lane_host_interrupted_test.zig");
}
