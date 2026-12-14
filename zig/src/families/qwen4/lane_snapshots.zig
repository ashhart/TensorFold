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
            const base = Snap.charge(&state) catch return std.math.maxInt(u64);
            const rows = A.SnapRows.bytes(l.e, at, l.snap_span) catch return std.math.maxInt(u64);
            return std.math.add(u64, base, rows) catch std.math.maxInt(u64);
        }
        fn save(p: *anyopaque, owner: ?*anyopaque, at: u32) !*anyopaque {
            const l = self(p).adapter;
            const stream: *A.Stream = @ptrCast(@alignCast(owner orelse return error.Qwen4SnapshotOwner));
            const lane = try l.find(stream);
            const slot = lane.slot.?;
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (slot.state.phase == .verified) try l.e.keep(slot, slot.state.rows);
            if (slot.state.pos != at) return error.Qwen4SnapshotPhase;
            if (l.snap_span > 0) try A.SnapRows.check(l.e, slot, lane.taps_from, at, l.snap_span);
            const snap = try l.a.create(Snap);
            snap.* = Snap.open(l.a, &slot.state, l.key, bytes(p, at)) catch |err| {
                l.a.destroy(snap);
                return err;
            };
            if (l.snap_span > 0) {
                A.SnapRows.reserve(l.e, at, l.snap_span, snap) catch |err| {
                    snap.deinitDrained();
                    l.a.destroy(snap);
                    return err;
                };
            }
            errdefer self(p).retain(snap);
            try l.e.gpu.begin();
            errdefer l.e.gpu.discard();
            if (slot.has_logits) try snap.captureWithLogits(&slot.state, l.key, l.last(lane)) else try snap.capture(&slot.state, l.key);
            try l.e.gpu.submit();
            if (l.snap_span > 0) try A.SnapRows.fill(l.e, slot, snap);
            // The cache publishes only completed states; failures leave the destination with this owner.
            try l.e.backend.drain();
            return snap;
        }
        fn restore(p: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) !void {
            const l = self(p).adapter;
            const stream: *A.Stream = @ptrCast(@alignCast(owner orelse return error.Qwen4SnapshotOwner));
            try l.restore(try l.find(stream), @ptrCast(@alignCast(saved)));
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

test "Qwen4 shared prompt cache: decode-end save settles verified phase and restores after partial rollback" {
    const t = std.testing;
    const a = t.allocator;
    const Api = @import("core").api;
    const L = @import("core").lanes;
    const support = @import("lanes_adapter_test.zig");
    var f = try support.Fixture.open();
    defer f.close();
    const backend = f.adapter.backend();
    var hooks: Hooks(support.A, Api.prompt_cache) = .{ .adapter = f.adapter };
    defer hooks.reclaimDrained();
    const family = hooks.snapshots();

    var s1 = try L.Stream.init(a, .{ .id = "verified-end", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 4 });
    defer s1.deinit(a);
    try backend.prefill(&s1);
    var sampled: [2]u32 = undefined;
    var drafts: [1]u32 = undefined;
    var out = [_]L.backend.Verified{.{ .sampled = &sampled, .drafts = &drafts }};
    const wins = [_]L.backend.Window{.{ .stream = &s1, .pending = 5, .held = 0, .tokens = &.{6}, .parents = null, .positions = &.{ 5, 6 } }};
    try backend.verify(&wins, &out);
    // Fully accepted lone window leaves slot.state.phase == .verified; save must settle it and capture logits.
    const saved_full = try family.vtable.save(family.ptr, &s1, 6);
    defer family.vtable.drop(family.ptr, saved_full);
    const snap_full: *support.A.Snap = @ptrCast(@alignCast(saved_full));
    try t.expect(snap_full.last_valid);
    backend.release(&s1);

    // Partial rollback clears slot.has_logits; save must still capture exact KV/recurrence and restore on Turn 2.
    var s2 = try L.Stream.init(a, .{ .id = "rollback-end", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 4 });
    defer s2.deinit(a);
    try backend.prefill(&s2);
    const wins2 = [_]L.backend.Window{.{ .stream = &s2, .pending = 5, .held = 0, .tokens = &.{6}, .parents = null, .positions = &.{ 5, 6 } }};
    try backend.verify(&wins2, &out);
    try backend.keep(&wins2, &.{&.{0}});
    const saved_rb = try family.vtable.save(family.ptr, &s2, 5);
    defer family.vtable.drop(family.ptr, saved_rb);
    const snap_rb: *support.A.Snap = @ptrCast(@alignCast(saved_rb));
    try t.expect(!snap_rb.last_valid);
    backend.release(&s2);

    var s3 = try L.Stream.init(a, .{ .id = "turn2", .prompt = &.{ 1, 2, 3, 4, 5, 7 }, .max_new = 2, .reuse = .{ .saved = saved_rb, .at = 5 } });
    defer s3.deinit(a);
    try backend.prefill(&s3);
    try t.expectEqual(@as(u32, 5), s3.cached);
    try t.expect(!s3.reuse_failed);
    backend.release(&s3);
}
