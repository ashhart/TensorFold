//! Owned Level Zero regular command queues and replay lists.
const std = @import("std");
const ze = @import("ze.zig");
const Gpu = ze.Gpu;
const H = ze.H;
const Error = ze.Error;
const check = ze.check;
const queue_in_order = ze.queue_in_order;
const list_in_order = ze.list_in_order;

pub fn regularQueue(g: *Gpu, ordinal: u32, priority: u32) Error!H {
    var q: H = null;
    try check(g.api.zeCommandQueueCreate(g.context, g.device, &.{ .ordinal = ordinal, .flags = queue_in_order, .mode = 2, .priority = priority }, &q));
    return Gpu.keep(&g.owned.queues, q, g.api.zeCommandQueueDestroy);
}

pub fn regularList(g: *Gpu, ordinal: u32) Error!H {
    var l: H = null;
    try check(g.api.zeCommandListCreate(g.context, g.device, &.{ .ordinal = ordinal, .flags = list_in_order }, &l));
    return Gpu.keep(&g.owned.reg_lists, l, g.api.zeCommandListDestroy);
}

pub fn closeList(g: *Gpu, l: H) Error!void {
    try check(g.api.zeCommandListClose(l));
}
pub fn execList(g: *Gpu, q: H, l: H) Error!void {
    var one = [1]H{l};
    try check(g.api.zeCommandQueueExecuteCommandLists(q, 1, &one, null));
}
pub fn syncQueue(g: *Gpu, q: H) Error!void {
    try check(g.api.zeCommandQueueSynchronize(q, std.math.maxInt(u64)));
}
pub fn destroyList(g: *Gpu, l: H) void {
    for (g.owned.reg_lists.items, 0..) |x, i| if (x == l) {
        _ = g.owned.reg_lists.swapRemove(i);
        break;
    };
    _ = g.api.zeCommandListDestroy(l);
}

pub fn drain(api: *const ze.Api, o: *const Gpu.Owned) bool {
    for (o.lists.items) |l| if (api.zeCommandListHostSynchronize(l, std.math.maxInt(u64)) != 0) return false;
    for (o.queues.items) |q| if (api.zeCommandQueueSynchronize(q, std.math.maxInt(u64)) != 0) return false;
    return true;
}
