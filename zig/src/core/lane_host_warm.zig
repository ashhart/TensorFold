//! A lane host's warm pass: a prompt-only request on a `warm_turns` engine, prefilled so the cache keeps its end.
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const Store = @import("prompt_cache.zig").Store;

/// A prompt-only pass on a `warm_turns` engine: the backend prefills, the cache keeps its end (a mark, if keyed on)
pub fn pass(h: *LaneHost, job: *Job, began: i96) bool {
    const be = h.core.backend;
    h.core.settleOrKeep(); // no prompt work beside a pipelined round in flight
    if (job.promptStore()) |store| if (job.marks.len == 0 and !keepsEnd(store, job)) return h.cancel(job); // it would keep nothing
    var observed: @import("lane_trace.zig").Event = .{ .t0_ns = 0, .t1_ns = 0, .kind = .warm, .id = job.id };
    if (h.trace) |t| {
        observed.t0_ns = t.now();
        t.line(observed);
    }
    defer if (h.trace) |t| t.end(&observed); // the event owns its fields after finish frees the job
    @import("lane_host_load.zig").calling(h, job);
    be.prefill(&job.stream) catch |e| { // a yield ends it like a cancel: what it prefilled is kept
        observed.failed(job.stream.fill_at.load(.monotonic));
        if (e != error.Cancelled and e != error.Yielded) return @import("lane_host_end.zig").dropFailed(h, job, e);
        if (e == error.Yielded) @import("lane_host_load.zig").yielded(h);
        be.release(&job.stream);
        return h.cancel(job);
    };
    observed.rows_to = job.request.prompt.len;
    h.prefilled(job, began);
    if (job.promptStore()) |store| {
        const previous_remote = store.keep_remote;
        store.keep_remote = job.stream.reuse.remote and !job.stream.reuse_failed;
        defer store.keep_remote = previous_remote;
        const previous_salt = store.salt;
        store.salt = job.request.cacheSalt();
        defer store.salt = previous_salt;
        if (job.request_gen == 0) {
            store.next_request += 1;
            job.request_gen = store.next_request | (if (job.request.isWarmContinuation()) Store.continuation_bit else 0);
        }
        const previous_gen = store.request_gen;
        store.request_gen = job.request_gen;
        defer store.request_gen = previous_gen;
        _ = if (keepsEnd(store, job)) store.keepBornFrame(job.cacheKey(), job.request.bornLen(), @intCast(job.request.prompt.len), &job.stream, job.request.chunks, h.spans(job.request), job.request.images, job.frame) else false;
    }
    be.release(&job.stream);
    h.remove(job);
    h.finish(job, .length, "");
    return true;
}

/// Whether the cache keeps the pass's end: not untaught, no lookahead, and with `warm_usable` a resumable row.
fn keepsEnd(store: *const Store, job: *const Job) bool {
    return !job.request.untaught and store.rules.lookahead == 0 and
        (!store.rules.warm_usable or store.usable(@intCast(job.request.prompt.len), job.request.chunks));
}

/// Work a background pass gives way to: a queued foreground request, another prompt filling, a decoding stream.
pub fn otherWork(h: *const LaneHost, job: *const Job) bool {
    for (h.filling.items) |j| if (j != job) return true; // the lane thread's own list: the pass runs on it
    return h.foregroundWaiting() or h.core.activeCount() > 0;
}
