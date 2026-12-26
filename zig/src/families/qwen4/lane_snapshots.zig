//! Shared prompt-cache hooks retain the actual native state and its final logits on the same inference queue.
const std = @import("std");
pub fn Hooks(comptime A: type, comptime PC: type) type {
    return struct {
        const H = @This();
        const Snap = A.Snap;
        adapter: *A,
        retained: ?*Snap = null,
        fn retain(h: *H, s: *Snap) void {
            s.retained_next = h.retained;
            h.retained = s;
            h.adapter.e.fail();
        }
        pub fn reclaimDrained(h: *H) void {
            while (h.retained) |s| {
                h.retained = s.retained_next;
                s.deinitDrained();
                h.adapter.a.destroy(s);
            }
        }
        pub fn snapshots(h: *H) PC.Snapshots {
            return .{ .ptr = h, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .charged = charged } };
        }
        fn self(p: *anyopaque) *H {
            return @ptrCast(@alignCast(p));
        }
        fn bytes(p: *anyopaque, at: u32) u64 {
            const l = self(p).adapter;
            if (at == 0 or at > l.e.o.capacity) return std.math.maxInt(u64);
            var state = l.e.slots[0].state;
            state.pos = at;
            const target = Snap.charge(&state) catch return std.math.maxInt(u64);
            const head = if (l.mtp) |m| m.bytes(m.ptr, at) else 0;
            return std.math.add(u64, target, head) catch std.math.maxInt(u64);
        }
        fn save(p: *anyopaque, owner: ?*anyopaque, at: u32) !*anyopaque {
            const l = self(p).adapter;
            const stream: *A.Stream = @ptrCast(@alignCast(owner orelse return error.Qwen4SnapshotOwner));
            const lane = try l.find(stream);
            const slot = lane.slot.?;
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (slot.state.phase == .verified) try l.e.keep(slot, slot.state.rows);
            if (slot.state.pos != at) return error.Qwen4SnapshotPhase;
            const snap = try l.a.create(Snap);
            snap.* = Snap.open(l.a, &slot.state, l.key, bytes(p, at)) catch |err| {
                l.a.destroy(snap);
                return err;
            };
            errdefer self(p).retain(snap);
            try l.e.gpu.begin();
            errdefer l.e.gpu.discard();
            if (slot.has_logits) try snap.captureWithLogits(&slot.state, l.key, l.last(lane)) else try snap.capture(&slot.state, l.key);
            try l.e.gpu.submit();
            // The cache publishes only completed states; failures leave the destination with this owner.
            try l.e.backend.drain();
            if (l.mtp) |m| try m.capture(m.ptr, stream, slot, snap);
            if (comptime @hasField(@TypeOf(l.e.gpu), "ple_diagnostics")) if (l.e.gpu.ple_diagnostics) try snap.report("save");
            return snap;
        }
        fn restore(p: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) !void {
            const l = self(p).adapter;
            const stream: *A.Stream = @ptrCast(@alignCast(owner orelse return error.Qwen4SnapshotOwner));
            const lane = try l.find(stream);
            const snap: *Snap = @ptrCast(@alignCast(saved));
            try l.restore(lane, snap);
            if (comptime @hasField(@TypeOf(l.e.gpu), "ple_diagnostics")) if (l.e.gpu.ple_diagnostics) {
                try l.e.backend.drain();
                try snap.report("restore");
                try snap.reportRestored(&lane.slot.?.state, "restore");
                if (lane.slot.?.has_logits) try l.e.reportLogits(lane.slot.?, "restore", lane.slot.?.state.pos);
            };
        }
        fn charged(_: *anyopaque, saved: *anyopaque) u64 {
            const snap: *Snap = @ptrCast(@alignCast(saved));
            return snap.charged;
        }
        fn drop(p: *anyopaque, saved: *anyopaque) void {
            const l = self(p).adapter;
            const snap: *Snap = @ptrCast(@alignCast(saved));
            snap.close() catch {
                self(p).retain(snap);
                return;
            };
            l.a.destroy(snap);
        }
    };
}
