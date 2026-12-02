//! Host-only exchange at a completed producer boundary, using the transport's existing ordered writes.
const std = @import("std");
const fabric = @import("fabric");
const stats = @import("tp_sync_stats.zig");
const failure = @import("../../core/peer_failure.zig");
pub const Clock = struct {
    pub const now = fabric.words.checkedNowNs;
    pub const pause = fabric.words.pause;
};

pub fn cut(t: anytype, enc: anytype, job: anytype, flag: usize, value: u64) !void {
    return cutInner(t, enc, job, flag, value) catch |err| {
        t.sync.failure = err;
        failure.note(t, err);
        std.log.warn("TP host synchronization refused: {s}", .{@errorName(err)});
        return err;
    };
}

fn cutInner(t: anytype, enc: anytype, job: anytype, flag: usize, value: u64) !void {
    try failure.checkFailed(t);
    try t.sync.check();
    const Timer = @TypeOf(t.sync).Timer;
    var span = stats.Span.begin(Timer, t.stats);
    const mode = enc.dispatchType();
    const cb = enc.commandBuffer();
    t.sync.end(enc.*);
    try t.sync.submit(cb);
    span.mark(Timer, 0);
    if (job) |j| {
        t.relay(j) catch |err| {
            t.sync.abandoned = true;
            return err;
        };
        t.rd.flush() catch |err| {
            t.sync.abandoned = true;
            return err;
        };
    }
    span.mark(Timer, 1);
    if (flag != 0) try t.hostWait(flag, value);
    span.mark(Timer, 2);
    enc.* = try t.sync.resumeAfterPublication(t.sync_queue.?, mode);
    span.mark(Timer, 3);
    const kind: stats.Kind = if (job) |j| @fromBackingInt(@intCast(@backingInt(j.kind))) else .wait;
    t.sync.metrics.record(kind, span);
    if (t.stats) t.sync.metrics.report(t.rank);
}

pub fn negotiate(t: anytype, offset: usize, enabled: bool) !void {
    const mode: u64 = if (enabled) 2 else 1;
    try t.rd.signal(t.peer, offset, mode);
    if (!enabled) {
        if (@atomicLoad(u64, @as(*const u64, @ptrCast(@alignCast(t.win.ptr + offset))), .acquire) == 2)
            return error.TpSyncModeMismatch;
        return;
    }
    try t.hostWait(offset, 1);
    if (@atomicLoad(u64, @as(*const u64, @ptrCast(@alignCast(t.win.ptr + offset))), .acquire) != mode)
        return error.TpSyncModeMismatch;
}

/// False keeps the GPU's backing for good: the process is marked to exit without freeing it (failure.retained).
pub fn prepareDrop(t: anytype, objects: anytype, queue: anytype) bool {
    const ready = prepareDropInner(t, objects, queue);
    if (!ready) failure.retained.store(true, .release);
    return ready;
}

fn prepareDropInner(t: anytype, objects: anytype, queue: anytype) bool {
    if (t.sync.abandoned) return false;
    if (t.sync.drop_ready) return true;
    // Teardown may drain a failed session, but it may never release an incomplete producer or registered source.
    t.sync.failure = null;
    const guard = t.sync.guard;
    t.sync.guard = null;
    defer t.sync.guard = guard;
    objects.drainUsing(&t.sync) catch {
        t.sync.abandoned = true;
        return false;
    };
    t.sync.submit(queue.commandBuffer()) catch {
        t.sync.abandoned = true;
        return false;
    };
    t.rd.flush() catch {
        t.sync.abandoned = true;
        return false;
    };
    t.sync.drop_ready = true;
    return true;
}

pub fn sendNow(t: anytype, writes: anytype, flag: usize, value: u64) !void {
    if (t.sync.event == null) return t.writeNow(writes, flag, value);
    try t.sync.check();
    t.writeNow(writes, flag, value) catch |err| {
        t.sync.abandoned = true;
        t.sync.failure = err;
        return err;
    };
    t.rd.flush() catch |err| {
        t.sync.abandoned = true;
        t.sync.failure = err;
        return err;
    };
}
