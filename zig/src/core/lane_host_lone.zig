//! A lane host's lone driver: the backend's own loop runs a lone stream until a foreground request or a cancel waits.
const LaneHost = @import("lane_host.zig").LaneHost;
const status = @import("lane_host_status.zig");
const backlog = @import("lane_host_backlog.zig");
const Job = LaneHost.Job;

/// An idle driver takes a lone drafted request; plain, sampled, with logprobs, a budget or a grammar when supported.
pub fn fits(h: *LaneHost, job: *Job) bool {
    if (!takes(h, job)) return false;
    h.lock();
    defer h.unlock();
    return h.admitted.items.len == 1 and !h.foregroundWaiting() and h.cancels.items.len == 0 and h.core.activeCount() == 0;
}

fn takes(h: *LaneHost, job: *Job) bool {
    const r = job.request;
    const lone = h.lone orelse return false;
    if (r.scope != 0) return false; // #2349: a scoped job's restore must be checked before its first token, as the fill path does
    const think = lone.min_budget > 0 and (r.think_budget == 0 or r.think_budget > lone.min_budget);
    return !((r.sampling != null and !lone.sampled) or (!r.drafts and !lone.plain) or ((r.think_budget > 0 or r.loop_guard) and !think) or r.call != null or (r.structure != null and !lone.structures) or r.penalties.active() or r.logit_bias.len > 0 or (r.images.len > 0 and !lone.images) or r.audios.len > 0 or (r.logprobs != null and !lone.logprobs) or r.prompt_logprobs != null);
}

test "logit_bias: a request cannot enter a lone driver that has no bias contract" {
    const std = @import("std");
    const api = @import("engine_api.zig");
    const Driver = struct {
        fn run(_: *anyopaque, _: *@import("lanes").Stream, _: api.LoneHooks) anyerror!bool {
            return error.UnexpectedLoneRun;
        }
    };
    var h: LaneHost = undefined;
    h.lone = .{ .ctx = &h, .run = Driver.run };
    var request: api.Request = .{ .prompt = &.{1}, .max_tokens = 1 };
    var job: Job = undefined;
    job.request = &request;
    try std.testing.expect(takes(&h, &job));
    request.logit_bias = &.{.{ .token = 1, .value = 0 }};
    try std.testing.expect(!takes(&h, &job));
}

/// After a round: the lane core's last live stream goes back to the driver when nothing else waits or is due.
pub fn reclaim(h: *LaneHost) void {
    const lone = h.lone orelse return;
    if (!lone.resumes) return; // a driver that only opens streams would prefill this one again
    h.lock();
    const idle = h.admitted.items.len == 1 and h.queued.items.len == 0 and h.filling.items.len == 0 and !h.foregroundWaiting() and h.cancels.items.len == 0 and !h.closing.load(.acquire);
    const job = if (idle) h.admitted.items[0] else null;
    h.unlock();
    const j = job orelse return;
    const s = &j.stream;
    // a forced close, or a reader behind, the driver would hand straight back stays in the lane core
    if (s.paused or s.force.items.len > 0 or s.budgetWithin(lone.min_budget) or backlog.behind(h, j) or !takes(h, j) or h.core.activeCount() != 1) return;
    if (!h.core.detach(s)) return;
    j.prefill_sent = true; // the lane core sent it
    _ = run(h, j, j.began, true);
}

/// Send lone-driver tokens as they land; arrivals and cancellation return its stream to the lane core.
pub fn run(h: *LaneHost, job: *Job, began: i96, resumed: bool) bool {
    h.lone_job = job;
    if (!resumed) job.delivered = 0;
    const lone = h.lone.?;
    const Hooks = struct {
        const Context = struct { host: *LaneHost, partial: bool = false };
        fn committed(ctx: *anyopaque) void {
            const c: *Context = @ptrCast(@alignCast(ctx));
            const host = c.host;
            const j = host.lone_job.?;
            if (!j.prefill_sent) {
                j.prefill_sent = true;
                host.prefilled(j, j.began);
            }
            host.send(j);
            status.noteLive(host);
        }
        fn yield(ctx: *anyopaque) bool {
            const c: *Context = @ptrCast(@alignCast(ctx));
            const host = c.host;
            host.lock();
            defer host.unlock();
            // a reader `limit` behind hands its stream back: the host holds it until its client reads
            return host.foregroundWaiting() or host.cancels.items.len > 0 or host.closing.load(.acquire) or backlog.behind(host, host.lone_job.?);
        }
        fn prefillYield(ctx: *anyopaque) bool {
            const c: *Context = @ptrCast(@alignCast(ctx));
            @import("lane_host_progress.zig").chunk(c.host, c.host.lone_job.?); // the driver's call, as a fill queue's
            if (!yield(ctx)) return false;
            c.partial = true;
            return true;
        }
    };
    var context: Hooks.Context = .{ .host = h };
    @import("lane_host_load.zig").calling(h, job);
    const paused = lone.run(lone.ctx, &job.stream, .{ .ctx = &context, .committed = Hooks.committed, .yield = Hooks.yield, .resumed = resumed, .prefill_yield = Hooks.prefillYield });
    h.lone_job = null;
    @import("lane_host_load.zig").returned(h, job); // a hand-off keeps this call's time for the pass's later report
    const handed = paused catch |e| {
        if (!job.prefill_sent) LaneHost.emit(job, .{ .prefilled = 0 });
        if (e == error.Cancelled) return h.cancel(job);
        if (e == error.MemoryRestoreFailed) return @import("lane_host_end.zig").dropFailed(h, job, e);
        h.remove(job);
        @import("lane_host_end.zig").failed(h, e);
        h.finish(job, .failed, h.words(e));
        return true;
    };
    if (context.partial) {
        if (!handed or !h.core.fills()) return h.drop(job, "the backend cannot hand off an unfinished prompt");
        h.filling.append(h.gpa, job) catch return h.drop(job, "out of memory");
        return true;
    }
    if (!job.prefill_sent) h.prefilled(job, began);
    if (handed) {
        h.core.adopt(&job.stream) catch |e| return h.drop(job, @errorName(e));
        h.send(job);
        return true;
    }
    _ = h.deliver(job); // a finished job leaves the lists inside deliver, before finish frees it
    return true;
}
