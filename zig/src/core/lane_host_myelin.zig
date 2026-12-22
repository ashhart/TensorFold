//! LaneHost integration for TensorFold Myelin: non-disruptive idle GPU verification, instant yield, and wake.
const std = @import("std");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;

pub fn apiFn(ctx: *anyopaque) ?api.MyelinApi {
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    const hook = h.myelin orelse return null;
    return hook.api;
}

/// Wakes LaneHost's engine thread when the background Myelin compiler finishes a shader candidate.
pub fn wake(ctx: *anyopaque) void {
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    h.mutex.lockUncancelable(h.io);
    h.wake.signal(h.io);
    h.mutex.unlock(h.io);
}

/// Queued work of every kind main's idle checks know: requests, cancels, lessons, scores and memory ops.
fn waiting(h: *LaneHost) bool {
    return h.queued.items.len > 0 or @import("lane_host_end.zig").hasPendingCancels(h) or h.lessons.items.len > 0 or h.scores.asks.items.len > 0 or h.mem_ops.asks.items.len > 0;
}

fn shouldYield(ctx: ?*anyopaque) bool {
    const h: *LaneHost = @ptrCast(@alignCast(ctx orelse return false));
    h.lock();
    defer h.unlock();
    return h.closing.load(.acquire) or waiting(h);
}

/// Called with `h.mutex` held while LaneHost is idle; unlocks and runs one verify+swap step if work is ready.
pub fn idle(h: *LaneHost) bool {
    const hook = h.myelin orelse return false;
    if (waiting(h)) return false;
    if (!hook.has_work(hook.api.ctx)) return false;
    h.unlock();
    _ = hook.step(hook.api.ctx, h, shouldYield);
    return true;
}
