//! Qwen's prepared extents leave and rejoin one residency set without changing buffer identity.
const std = @import("std");
fn Adapter(comptime H: type, comptime Owner: type) type {
    return struct {
        fn before(ctx: ?*anyopaque, buffers: []const Owner.Buffer) !void {
            const h: H = @ptrCast(@alignCast(ctx.?));
            if (h.resident) |*r| r.removeNow(buffers);
        }

        fn after(ctx: ?*anyopaque, buffers: []const Owner.Buffer) !void {
            const h: H = @ptrCast(@alignCast(ctx.?));
            if (h.resident) |*r| {
                if (!r.tryAddNow(buffers)) return error.ResidencyRejoinFailed;
            }
        }

        fn owner(ctx: *anyopaque) *Owner {
            return @ptrCast(@alignCast(ctx));
        }

        fn now(o: *Owner) i96 {
            return std.Io.Clock.awake.now(o.io).toNanoseconds();
        }

        fn restoreNeeded(ctx: *anyopaque) bool {
            return owner(ctx).isReleased();
        }

        fn restore(ctx: *anyopaque) !void {
            const o = owner(ctx);
            try o.restore(now(o));
        }

        fn snapshotDue(ctx: *anyopaque) bool {
            const o = owner(ctx);
            return o.snapshotDue(now(o));
        }

        fn writeSnapshot(ctx: *anyopaque) void {
            const o = owner(ctx);
            o.writeSnapshot(now(o));
        }

        fn idle(ctx: *anyopaque) void {
            const o = owner(ctx);
            const was_released = o.isReleased();
            o.idle(now(o));
            if (!was_released and o.isReleased()) std.log.info("qwen27: target prepared extents purgeable_bytes={d}", .{o.releasedBytes()});
        }
    };
}

/// Attach the model owner to its stable served host. Only the engine thread snapshots.
pub fn attach(h: anytype, owner: anytype) void {
    const callbacks = Adapter(@TypeOf(h), @TypeOf(owner.*));
    owner.setEvents(.{ .ctx = h, .beforeRelease = callbacks.before, .afterRestore = callbacks.after });
    h.host.weight_release = .{
        .ctx = owner,
        .restore = callbacks.restore,
        .restore_needed = callbacks.restoreNeeded,
        .idle = callbacks.idle,
        .snapshot = .{ .due = callbacks.snapshotDue, .write = callbacks.writeSnapshot },
    };
}
