//! Passive LaneHost idle-hook adapter; compiles to no-ops unless built with `-Dmyelin=true`.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;

pub fn apiFn(ctx: *anyopaque) ?api.MyelinApi {
    if (comptime !myelin_opts.enabled) return null;
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    const hook = h.myelin orelse return null;
    return hook.api;
}

pub fn wake(ctx: *anyopaque) void {
    if (comptime !myelin_opts.enabled) return;
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    h.mutex.lockUncancelable(h.io);
    h.wake.signal(h.io);
    h.mutex.unlock(h.io);
}

fn waiting(h: *LaneHost) bool {
    return h.queued.items.len > 0 or @import("lane_host_end.zig").hasPendingCancels(h) or h.lessons.items.len > 0 or h.scores.asks.items.len > 0 or h.mem_ops.asks.items.len > 0;
}

fn shouldYield(ctx: ?*anyopaque) bool {
    const h: *LaneHost = @ptrCast(@alignCast(ctx orelse return false));
    h.lock();
    defer h.unlock();
    return h.closing.load(.acquire) or waiting(h);
}

pub fn idle(h: *LaneHost) bool {
    if (comptime !myelin_opts.enabled) return false;
    const hook = h.myelin orelse return false;
    if (waiting(h)) return false;
    if (!hook.has_work(hook.api.ctx)) return false;
    h.unlock();
    _ = hook.step(hook.api.ctx, h, shouldYield);
    return true;
}
