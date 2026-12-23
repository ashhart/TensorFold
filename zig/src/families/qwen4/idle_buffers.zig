//! The host calls reclamation only at locked idle; allocations return before a slot becomes leased.
const std = @import("std");

pub fn reclaim(e: anytype, slots: bool) !void {
    if (!e.healthy()) return error.Qwen4EngineFailed;
    for (e.slots[0..e.created]) |slot| if (slot.leased) return error.Qwen4LiveSlots;
    try e.backend.drain();
    if (comptime @hasDecl(@TypeOf(e.backend.*), "releaseIdleStagesDrained")) e.backend.releaseIdleStagesDrained();
    if (comptime @hasDecl(@TypeOf(e.gpu), "clearDecodeGraphDrained")) e.gpu.clearDecodeGraphDrained();
    e.scratch.releaseDrained();
    for (e.slots[0..e.created]) |*slot| {
        if (slot.rows) |rows| e.backend.release(rows);
        slot.rows = null;
        slot.rows_end = 0;
        if (!slots) continue;
        if (!slot.state.isReleased()) e.backend.release(slot.last);
        slot.has_logits = false;
        slot.state.releaseIdleDrained();
    }
}

pub fn restore(e: anytype, slot: anytype) !void {
    try e.scratch.restore();
    const rows = if (e.features and slot.rows == null)
        try e.backend.allocate(try std.math.mul(usize, e.featureRows(), e.featureRowBytes()))
    else
        null;
    errdefer if (rows) |r| e.backend.release(r);
    if (slot.state.isReleased()) {
        const last = try e.backend.allocate(e.plan.last_logits);
        errdefer e.backend.release(last);
        try slot.state.restoreIdle();
        slot.last = last;
    }
    if (rows) |r| slot.rows = r;
}

pub fn dropSlot(e: anytype, slot: anytype) void {
    if (slot.rows) |rows| e.backend.release(rows);
    if (!slot.state.isReleased()) e.backend.release(slot.last);
    slot.state.deinitDrained();
}
