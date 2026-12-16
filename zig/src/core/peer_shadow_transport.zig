//! Production PeerTransport adapter driving an idle peer LaneHost with portable snapshot export.
const std = @import("std");
const lanes = @import("lanes");
const pc = @import("prompt_cache.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const shadow = @import("peer_shadow_prefill.zig");
const portable = @import("peer_shadow_portable.zig");

/// Optional per-thread GPU context binder (e.g. CUDA cuCtxSetCurrent) invoked on the shadow worker thread.
pub const ThreadBind = struct {
    ctx: *anyopaque,
    run: *const fn (*anyopaque) anyerror!void,
};

/// Atomic peer scheduler load mirror updated by PeerWatcher from live LaneHost lock transitions.
pub const PeerLoad = struct {
    peer_rank: u32 = 1,
    available: std.atomic.Value(bool) = .init(true),
    active_streams: std.atomic.Value(u32) = .init(0),
    queued_foreground: std.atomic.Value(u32) = .init(0),

    pub fn isIdle(l: *const PeerLoad) bool {
        return l.available.load(.acquire) and
            l.active_streams.load(.acquire) == 0 and
            l.queued_foreground.load(.acquire) == 0;
    }

    pub fn status(l: *const PeerLoad) shadow.PeerStatus {
        return .{
            .available = l.available.load(.acquire),
            .active_streams = l.active_streams.load(.acquire),
            .queued_foreground = l.queued_foreground.load(.acquire),
            .peer_rank = l.peer_rank,
        };
    }
};

const CancelProbe = struct {
    load: *const PeerLoad,
    cancel: *const std.atomic.Value(bool),

    fn triggered(ptr: *anyopaque) bool {
        const p: *const CancelProbe = @ptrCast(@alignCast(ptr));
        return p.cancel.load(.acquire) or !p.load.isIdle();
    }
};

/// Production PeerTransport gated by the peer LaneHost idle-park protocol and portable rows.Image export.
pub const BackendPeerTransport = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    peer_host: *LaneHost,
    backend: lanes.backend.Backend,
    snapshots: pc.Snapshots,
    load: *const PeerLoad,
    on_thread: ?ThreadBind = null,

    pub fn transport(t: *BackendPeerTransport) shadow.PeerTransport {
        return .{ .ptr = t, .vtable = &vtable };
    }

    const vtable: shadow.PeerTransport.VTable = .{
        .status = statusFn,
        .pin_history = pinHistoryFn,
        .prefill_slice = prefillSliceFn,
        .drop = dropFn,
        .export_saved = exportSavedFn,
    };

    fn self_(ptr: *anyopaque) *BackendPeerTransport {
        return @ptrCast(@alignCast(ptr));
    }

    fn bindContext(t: *const BackendPeerTransport) shadow.PeerError!void {
        if (t.on_thread) |tb| tb.run(tb.ctx) catch return error.PeerUnavailable;
    }

    fn statusFn(ptr: *anyopaque) shadow.PeerStatus {
        return self_(ptr).load.status();
    }

    /// Acquires exclusive peer GPU ownership only when the peer engine is parked idle past all maintenance.
    fn acquireIdle(t: *BackendPeerTransport, probe: *CancelProbe) shadow.PeerError!void {
        const h = t.peer_host;
        h.mutex.lockUncancelable(t.io);
        defer h.mutex.unlock(t.io);
        while (!h.handoff.peer_engine_idle or h.handoff.peer_shadow_active or h.handoff.peer_restore_waiting != 0) {
            if (CancelProbe.triggered(probe) or h.handoff.peer_engine_stopped or
                h.handoff.peer_shadow_detached or h.handoff.peer_restore_waiting != 0)
            {
                return error.Yielded;
            }
            h.handoff.peer_engine_park_cond.waitTimeout(
                t.io,
                &h.mutex,
                .{ .duration = .{ .raw = .fromMilliseconds(2), .clock = .awake } },
            ) catch {};
        }
        if (CancelProbe.triggered(probe) or h.handoff.peer_engine_stopped or
            h.handoff.peer_shadow_detached or h.handoff.peer_restore_waiting != 0)
        {
            return error.Yielded;
        }
        if (h.weight_release) |r| {
            try t.bindContext();
            r.restore(r.ctx) catch return error.PeerUnavailable;
        }
        h.handoff.peer_shadow_active = true;
    }

    fn releaseIdle(t: *BackendPeerTransport) void {
        const h = t.peer_host;
        h.mutex.lockUncancelable(t.io);
        h.handoff.peer_shadow_active = false;
        h.handoff.peer_engine_park_cond.broadcast(t.io);
        h.mutex.unlock(t.io);
    }

    /// Acquires exclusive peer GPU ownership for mandatory snapshot teardown via idle, stop, or round grant.
    fn acquireDrop(t: *BackendPeerTransport) void {
        const h = t.peer_host;
        h.mutex.lockUncancelable(t.io);
        h.handoff.peer_drop_waiting += 1;
        while (true) {
            const ready = (h.handoff.peer_engine_idle or
                h.handoff.peer_engine_stopped or
                h.handoff.peer_drop_granted or
                !h.st.engine_running.load(.acquire)) and
                !h.handoff.peer_shadow_active and
                h.handoff.peer_restore_waiting == 0;
            if (ready) break;
            h.handoff.peer_engine_park_cond.waitTimeout(
                t.io,
                &h.mutex,
                .{ .duration = .{ .raw = .fromMilliseconds(2), .clock = .awake } },
            ) catch {};
        }
        h.handoff.peer_shadow_active = true;
        h.mutex.unlock(t.io);
    }

    fn releaseDrop(t: *BackendPeerTransport) void {
        const h = t.peer_host;
        h.mutex.lockUncancelable(t.io);
        h.handoff.peer_shadow_active = false;
        h.handoff.peer_drop_waiting -= 1;
        h.handoff.peer_engine_park_cond.broadcast(t.io);
        h.mutex.unlock(t.io);
    }

    fn pinHistoryFn(
        ptr: *anyopaque,
        history_tokens: []const u32,
        history_len: u32,
        cancel: *const std.atomic.Value(bool),
    ) shadow.PeerError!?shadow.Saved {
        const t = self_(ptr);
        if (history_tokens.len != history_len or history_len == 0) return error.PinFailed;
        var probe: CancelProbe = .{ .load = t.load, .cancel = cancel };
        if (CancelProbe.triggered(&probe)) return error.Yielded;
        try t.acquireIdle(&probe);
        defer t.releaseIdle();
        try t.bindContext();

        var stream = lanes.Stream.init(t.gpa, .{
            .id = "peer-shadow-pin",
            .prompt = history_tokens,
            .max_new = 0,
            .yield_check = .{ .ptr = &probe, .check = CancelProbe.triggered },
            .cancel_check = .{ .ptr = &probe, .check = CancelProbe.triggered },
        }) catch return error.OutOfMemory;
        defer stream.deinit(t.gpa);

        t.backend.vtable.prefill(t.backend.ptr, &stream) catch |err| {
            t.backend.vtable.release(t.backend.ptr, &stream);
            return mapPeerError(err);
        };
        defer t.backend.vtable.release(t.backend.ptr, &stream);

        if (CancelProbe.triggered(&probe)) return error.Yielded;
        return t.snapshots.vtable.save(t.snapshots.ptr, &stream, history_len) catch return error.PinFailed;
    }

    fn prefillSliceFn(
        ptr: *anyopaque,
        slice: shadow.Slice,
        cancel: *const std.atomic.Value(bool),
    ) shadow.PeerError!shadow.Saved {
        const t = self_(ptr);
        if (slice.full_prefix.len != slice.end_pos or slice.end_pos <= slice.start_pos) return error.PrefillFailed;
        var probe: CancelProbe = .{ .load = t.load, .cancel = cancel };
        if (CancelProbe.triggered(&probe)) return error.Yielded;
        try t.acquireIdle(&probe);
        defer t.releaseIdle();
        try t.bindContext();

        var stream = lanes.Stream.init(t.gpa, .{
            .id = "peer-shadow-slice",
            .prompt = slice.full_prefix,
            .max_new = 0,
            .reuse = .{ .saved = slice.base_saved, .at = slice.start_pos },
            .yield_check = .{ .ptr = &probe, .check = CancelProbe.triggered },
            .cancel_check = .{ .ptr = &probe, .check = CancelProbe.triggered },
        }) catch return error.OutOfMemory;
        defer stream.deinit(t.gpa);

        t.backend.vtable.prefill(t.backend.ptr, &stream) catch |err| {
            t.backend.vtable.release(t.backend.ptr, &stream);
            return mapPeerError(err);
        };
        defer t.backend.vtable.release(t.backend.ptr, &stream);

        if (CancelProbe.triggered(&probe)) return error.Yielded;
        return t.snapshots.vtable.save(t.snapshots.ptr, &stream, slice.end_pos) catch return error.PrefillFailed;
    }

    fn exportSavedFn(
        ptr: *anyopaque,
        saved: shadow.Saved,
        at: u32,
        cancel: *const std.atomic.Value(bool),
    ) shadow.PeerError!shadow.Exported {
        const t = self_(ptr);
        var probe: CancelProbe = .{ .load = t.load, .cancel = cancel };
        if (CancelProbe.triggered(&probe)) return error.Yielded;
        try t.acquireIdle(&probe);
        defer t.releaseIdle();
        try t.bindContext();
        const img = portable.exportSaved(t.gpa, t.snapshots, saved, at) catch |err| return mapPeerError(err);
        return .{
            .payload = @ptrCast(img),
            .drop_ctx = t,
            .drop_fn = portable.PortableImage.destroyDrop,
            .portable = true,
        };
    }

    fn dropFn(ptr: *anyopaque, saved: shadow.Saved) void {
        const t = self_(ptr);
        t.acquireDrop();
        defer t.releaseDrop();
        t.bindContext() catch {};
        t.snapshots.vtable.drop(t.snapshots.ptr, saved);
    }
};

fn mapPeerError(err: anyerror) shadow.PeerError {
    return switch (err) {
        error.Yielded, error.Cancelled => error.Yielded,
        error.OutOfMemory => error.OutOfMemory,
        else => error.PrefillFailed,
    };
}
