//! Queued one-row decode ring for GLM-5.3-Flash slots: GPU token handles, command-buffer retirement and fence order.
const std = @import("std");
const mtl = @import("metal");
const fwd = @import("forward.zig");
const Pass = @import("pass.zig").Pass;
const Fence = @import("../../core/fence.zig").Fence;
const draw_rule = @import("draw_rule.zig");
const lanes = @import("lanes");
const round_fence = @import("round_fence.zig");

/// A handle for host token `t`: its ring slot.
pub fn ringPut(sl: anytype, t: u32) u32 {
    const ring_len: u32 = @intCast(sl.ring_cb.len);
    const h = sl.ring_at;
    sl.ring_at = (h + 1) % ring_len;
    @TypeOf(sl.e.*).u32s(sl.ring, ring_len)[h] = t;
    return h;
}

/// Handle `h`'s token, once the round writing it has finished.
pub fn ringGet(sl: anytype, h: u32) !u32 {
    const ring_len: u32 = @intCast(sl.ring_cb.len);
    if (h >= ring_len) return error.HandleOutOfStep;
    if (sl.ring_cb[h]) |cb| {
        sl.ring_cb[h] = null;
        defer mtl.objc.release(cb.id);
        cb.wait();
        sl.e.gpu = .{ cb.gpuStart(), cb.gpuEnd() };
        if (cb.failure()) |msg| {
            round_fence.release(sl.e.event, sl.ring_ev[h], &sl.ring_cb, &sl.ring_ev); // its own counter only
            std.log.err("glm: a queued round failed: {s}", .{msg});
            if (sl.e.ep) |ep| ep.gpuFailed();
            return error.GpuFailed;
        }
    }
    try sl.e.checkPair();
    return @TypeOf(sl.e.*).u32s(sl.ring, ring_len)[h];
}

/// Queued rounds the host will not read (their work done): their command buffers let go.
pub fn dropRing(sl: anytype) void {
    for (&sl.ring_cb) |*cb| if (cb.*) |c| {
        c.wait();
        mtl.objc.release(c.id);
        cb.* = null;
    };
}

/// Queue `slot`'s next one-row round reading its input from ring handle `from` after caller preflight and flush.
pub fn queueRound(sl: anytype, slot: anytype, from: u32, sampling: ?lanes.Sampling, copyWords: anytype) !u32 {
    const e = sl.e;
    const ring_len: u32 = @intCast(sl.ring_cb.len);
    if (slot.s.pos + 2 > slot.s.cap) return error.ContextFull;
    if (sl.fence == null) sl.fence = try Fence.init(e.device);
    const fence = sl.fence.?;
    const to = sl.ring_at;
    if (sl.ring_cb[to] != null) return error.HandleOutOfStep; // a round 64 handles back is still unread
    sl.ring_at = (to + 1) % ring_len;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = e.queue.commandBuffer();
    var pass: Pass = .{ .cb = cb, .enc = cb.compute(.serial) };
    fence.wait(pass.enc); // after the round queued before it; synchronous work has finished before this is encoded
    var x = sl.ctx(slot);
    const draws = draw_rule.promptDraws(sampling, slot.s.pos + 1, e.c.vocab);
    x.draws = &draws;
    copyWords(&x, pass.enc, sl.ring.at(@as(usize, from) * 4), e.sc.ids, 1);
    fwd.backbone(&x, &pass, e.sc.ids, 1, slot.s.pos);
    fwd.head(&x, &pass, e.sc.hidden, e.sc.logits, sl.ring.at(@as(usize, to) * 4), 1);
    fence.update(pass.enc);
    pass.enc.end();
    e.ev += 1;
    cb.signal(e.event, e.ev); // a synchronous window after it waits for this
    cb.commit();
    if (e.ep) |ep| ep.submit();
    sl.ring_cb[to] = .{ .id = mtl.objc.retain(cb.id) };
    sl.ring_ev[to] = e.ev;
    slot.row0 = 0;
    slot.rows = 1;
    slot.width = 1;
    if (sl.prof) |p| p.queued += 1;
    sl.windows += 1;
    slot.seen = sl.windows;
    return to;
}
