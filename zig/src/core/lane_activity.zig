//! A backend observes owned engine work without holding an idle wait open as an operation.
pub const Activity = struct {
    ctx: *anyopaque,
    begin: *const fn (*anyopaque) void,
    end: *const fn (*anyopaque) void,

    pub const Scope = struct {
        activity: ?Activity,
        pub fn end(s: *Scope) void {
            if (s.activity) |a| a.end(a.ctx);
            s.activity = null;
        }
    };
    pub fn enter(activity: ?Activity) Scope {
        if (activity) |a| a.begin(a.ctx);
        return .{ .activity = activity };
    }
};

/// A family's optional weight owner: submission restores before queueing, and the idle engine may release.
pub const WeightRelease = struct {
    ctx: *anyopaque,
    restore: *const fn (*anyopaque) anyerror!void,
    idle: *const fn (*anyopaque) void,
    snapshot: ?Snapshot = null,
    restore_needed: ?*const fn (*anyopaque) bool = null,

    /// The engine checks readiness under the host lock, then writes without it.
    pub const Snapshot = struct {
        due: *const fn (*anyopaque) bool,
        write: *const fn (*anyopaque) void,
    };
};

/// One unlocked restore owns the released buffers. Other admissions fail fast instead of waiting for disk.
pub const Restoration = struct {
    active: bool = false,
    id: ?@import("engine_api.zig").Id = null,
    cancelled: bool = false,
    done: @import("std").Io.Condition = .init,
};

/// Called with the host lock, returned with it held. A successful unlocked restore needs revalidation.
pub fn restoreWork(h: anytype, id: ?@import("engine_api.zig").Id) error{Busy}!bool {
    if (comptime @hasField(@TypeOf(h.*), "restoration")) if (h.restoration.active) return error.Busy;
    if (comptime @hasField(@TypeOf(h.*), "idle_reclaim")) if (h.idle_reclaim) |*r| {
        r.reset();
        if (r.restore) |f| f(r.ctx) catch return error.Busy;
    };
    const r = h.weight_release orelse return false;
    var unlocked = false;
    if (comptime @hasField(@TypeOf(h.*), "restoration")) if (r.restore_needed) |needed| {
        if (needed(r.ctx)) {
            h.restoration.active = true;
            h.restoration.id = id;
            h.restoration.cancelled = false;
            h.unlock();
            unlocked = true;
        }
    };
    const result = r.restore(r.ctx);
    if (comptime @hasField(@TypeOf(h.*), "restoration")) if (unlocked) {
        h.lock();
        h.restoration.active = false;
        h.restoration.id = null;
        h.restoration.done.broadcast(h.io);
    };
    result catch |err| {
        @import("std").log.warn("lane host: weight restoration refused admission ({s})", .{@errorName(err)});
        return error.Busy;
    };
    return unlocked;
}

/// Whether any async or sync disk restore-point write or eviction spill is still pending or in flight.
pub fn hasPendingDiskWrites(h: anytype) bool {
    const T = @typeInfo(@TypeOf(h)).pointer.child;
    if (comptime !@hasField(T, "cache")) return false;
    const store = h.cache orelse return false;
    const S = @typeInfo(@TypeOf(store)).pointer.child;
    if (comptime @hasField(S, "disk")) if (store.disk) |r| {
        const R = @typeInfo(@TypeOf(r)).pointer.child;
        if (comptime @hasDecl(R, "hasPendingDiskWrites")) {
            if (r.hasPendingDiskWrites()) return true;
        } else if (@import("rows_write.zig").anyPending(r)) return true;
    };
    if (comptime @hasField(S, "imprint")) if (store.imprint) |im| {
        if (im.hasLiveWriter()) return true;
    };
    return false;
}

/// Finish owned work and service idle rows and weights. True means unlocked: restart the engine turn.
pub fn idleRows(h: anytype, activity: anytype) bool {
    activity.end();
    if (@import("lane_host_rows.zig").idle(h)) return true;
    return idle(h);
}

/// Called under the host lock; a snapshot unlocks and restarts the engine turn to recheck idle.
pub fn idle(h: anytype) bool {
    const release = h.weight_release orelse return false;
    if (h.closing.load(.acquire)) return false;
    if (comptime @hasField(@TypeOf(h.*), "restoration")) if (h.restoration.active) return false;
    const work = h.queued.items.len != 0 or h.admitted.items.len != 0 or h.filling.items.len != 0 or @import("lane_host_end.zig").hasPendingCancels(h) or h.core.activeCount() != 0;
    const extra = h.scores.asks.items.len != 0 or h.mem_ops.asks.items.len != 0 or h.lesson_open or h.lessons.items.len != 0;
    if (work or extra or hasPendingDiskWrites(h)) return false;
    if (release.snapshot) |snapshot| {
        if (snapshot.due(release.ctx)) {
            h.unlock();
            snapshot.write(release.ctx);
            return true;
        }
    }
    release.idle(release.ctx);
    return false;
}

/// A backend hears the error that failed a round or request; the message each stream receives does not depend on it.
pub const Failure = struct {
    ctx: *anyopaque,
    call: *const fn (*anyopaque, anyerror) void,
};

/// Both observers follow the same work lifetime; a family's own progress/failure policy is retained.
pub const Work = struct {
    backend: Activity.Scope,
    sentinel: Activity.Scope,
    pub fn enter(h: anytype) Work {
        const sentinel = Activity.enter(h.stall.activity());
        return .{ .backend = Activity.enter(h.activity), .sentinel = sentinel };
    }
    pub fn end(w: *Work) void {
        w.backend.end();
        w.sentinel.end();
    }
};
