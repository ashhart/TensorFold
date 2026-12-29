//! A lane host's warm pass: a prompt-only request on a `warm_turns` engine, prefilled so the cache keeps its end.
const std = @import("std");
const ends = @import("lane_host_end.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const Store = @import("prompt_cache.zig").Store;
const Request = @import("engine_api.zig").Request;

/// A prompt-only pass on a `warm_turns` engine: the backend prefills, the cache keeps its end (a mark, if keyed on)
pub fn pass(h: *LaneHost, job: *Job, began: i96) bool {
    if (job.request.background) {
        h.lock();
        const busy = otherWork(h, job);
        h.unlock();
        if (busy) {
            @import("lane_host_load.zig").yielded(h);
            return h.cancel(job);
        }
    }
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
            job.request_gen = store.next_request | (if (warmContinuation(job)) Store.continuation_bit else 0);
        }
        const previous_gen = store.request_gen;
        store.request_gen = job.request_gen;
        defer store.request_gen = previous_gen;
        const previous_draft_query = store.draft_query;
        store.draft_query = job.request.drafts;
        defer store.draft_query = previous_draft_query;
        if (keepsEnd(store, job)) {
            if (isWarm(job) and job.request.scope == 0)
                @import("lane_cache_queue.zig").keep(h, job, &job.stream, @intCast(job.request.prompt.len))
            else
                _ = store.keepBornFrame(job.cacheKey(), job.request.bornLen(), @intCast(job.request.prompt.len), &job.stream, job.request.chunks, h.spans(job.request), job.request.images, job.frame);
        }
    }
    be.release(&job.stream);
    h.remove(job);
    h.finish(job, .length, "");
    return true;
}

fn warmContinuation(job: *const Job) bool {
    return if (comptime @hasDecl(@TypeOf(job.request.*), "isWarmContinuation")) job.request.isWarmContinuation() else false;
}

/// Whether the cache keeps the pass's end: not untaught, no lookahead, and with `warm_usable` a resumable row.
fn keepsEnd(store: *const Store, job: *const Job) bool {
    return !job.request.untaught and store.rules.lookahead == 0 and
        (!store.rules.warm_usable or store.usable(@intCast(job.request.prompt.len), job.request.chunks));
}

/// Whether `job` is an idle-only background warm pass (`background` with `max_tokens == 0`).
pub fn isWarm(job: *const Job) bool {
    return job.request.background and job.request.max_tokens == 0;
}

/// Warm passes held at most: each keeps its conversation in memory until the engine goes idle.
pub const held_most = 32;

/// Once warm `job` is queued (lock held): cancels the held passes it extends, then the oldest beyond `held_most`.
pub fn supersede(h: *LaneHost, job: *const Job) void {
    if (!isWarm(job)) return;
    var kept: usize = 1; // `job` itself
    var i = h.queued.items.len;
    while (i > 0) {
        i -= 1;
        const old = h.queued.items[i];
        if (old == job or !isWarm(old) or ends.cancelPending(h, old.id)) continue;
        if (kept < held_most and !extends(job.request, old.request)) {
            kept += 1;
        } else h.cancels.append(h.gpa, old.id) catch return; // no memory to name it: it stays queued
    }
}

/// Whether `next` continues the conversation `old` prefills, in the same scope and under the same salt.
fn extends(next: *const Request, old: *const Request) bool {
    return next.scope == old.scope and next.cacheSalt() == old.cacheSalt() and
        std.mem.startsWith(u32, next.cacheKey(), old.cacheKey());
}

/// Whether an idle-only warm pass must stay queued until no active, filling, admitted or waiting work exists.
pub fn held(h: *const LaneHost, job: *const Job) bool {
    return isWarm(job) and otherWork(h, job);
}

/// Work a background pass gives way to: another admitted or filling job, a queued foreground request, or decoding.
pub fn otherWork(h: *const LaneHost, job: *const Job) bool {
    for (h.admitted.items) |j| if (j != job) return true;
    for (h.filling.items) |j| if (j != job) return true;
    return h.foregroundWaiting() or h.core.activeCount() > 0;
}
