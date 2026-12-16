//! A failed GLM queued round releases only its own event counter: a recording event and two outstanding buffers.
const std = @import("std");
const t = std.testing;
const round_fence = @import("src/families/glm/round_fence.zig");

/// The engine's shared event as Metal keeps it: a CPU set stores its value as given, even a lower one.
const Event = struct {
    signaled: u64 = 0,
    clock: u32 = 0,
    sets: [4]u64 = undefined,
    n_sets: usize = 0,
    lowered: bool = false,
    woke: [4]?u32 = @splat(null), // when a waiter on each counter was first released

    fn store(ev: *Event, v: u64) void {
        ev.lowered = ev.lowered or v < ev.signaled;
        ev.signaled = v;
        ev.clock += 1;
        for (&ev.woke, 0..) |*w, c| if (w.* == null and c <= v) {
            w.* = ev.clock;
        };
    }
    pub fn value(ev: *const Event) u64 {
        return ev.signaled;
    }
    pub fn set(ev: *Event, v: u64) void {
        ev.sets[ev.n_sets] = v;
        ev.n_sets += 1;
        ev.store(v);
    }
};

/// A committed queued round: on completion it signals its own counter unless it failed, which never signals.
const Buffer = struct {
    event: *Event,
    ev: u64,
    fails: bool,
    finished: ?u32 = null,

    pub fn wait(b: *Buffer) void {
        if (b.finished != null) return;
        if (b.fails) b.event.clock += 1 else b.event.store(b.ev);
        b.finished = b.event.clock;
    }
    pub fn failure(b: *const Buffer) ?[]const u8 {
        return if (b.finished != null and b.fails) "planted queued-round fault" else null;
    }
};

test "GLM round fence: buffer 1 fails while buffer 2 runs; only buffer 2 itself releases its waiters" {
    var event: Event = .{};
    var one: Buffer = .{ .event = &event, .ev = 1, .fails = true };
    var two: Buffer = .{ .event = &event, .ev = 2, .fails = false };
    one.wait();
    try t.expect(one.failure() != null and two.finished == null);
    round_fence.release(&event, one.ev, [_]?*Buffer{&two}, &.{two.ev});
    try t.expectEqual(two.finished, event.woke[2]);
    try t.expect(event.woke[1].? <= two.finished.?);
    for (event.sets[0..event.n_sets]) |v| try t.expect(v <= one.ev);
    try t.expectEqual(@as(u64, 2), event.value());
    try t.expect(!event.lowered);
}

test "GLM round fence: buffer 2 finished before buffer 1's failure is read; the event never goes back" {
    var event: Event = .{};
    var one: Buffer = .{ .event = &event, .ev = 1, .fails = true };
    var two: Buffer = .{ .event = &event, .ev = 2, .fails = false };
    one.wait();
    two.wait();
    round_fence.release(&event, one.ev, [_]?*Buffer{&two}, &.{two.ev});
    try t.expectEqual(@as(usize, 0), event.n_sets);
    try t.expectEqual(@as(u64, 2), event.value());
    try t.expect(!event.lowered);
}

test "GLM round fence: both buffers fail; counter 2 is released only after buffer 2 has finished" {
    var event: Event = .{};
    var one: Buffer = .{ .event = &event, .ev = 1, .fails = true };
    var two: Buffer = .{ .event = &event, .ev = 2, .fails = true };
    one.wait();
    round_fence.release(&event, one.ev, [_]?*Buffer{&two}, &.{two.ev});
    try t.expect(event.woke[2].? > two.finished.?);
    try t.expectEqualSlices(u64, &.{2}, event.sets[0..event.n_sets]);
    try t.expect(!event.lowered);
}

test "GLM round fence: the last committed round failing releases exactly its own counter" {
    var event: Event = .{};
    var one: Buffer = .{ .event = &event, .ev = 1, .fails = true };
    one.wait();
    round_fence.release(&event, one.ev, [_]?*Buffer{null}, &.{0});
    try t.expectEqualSlices(u64, &.{1}, event.sets[0..event.n_sets]);
    try t.expectEqual(@as(u64, 1), event.value());
}

fn source(path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(t.io, path, t.allocator, .limited(1 << 20));
}

test "GLM round fence: ringGet and plain rounds carry each round's own counter into the recovery" {
    _ = &@import("src/families/glm/slots.zig").Slots.ringGet;
    _ = &@import("src/families/glm/plain_rounds.zig").run;
    const slots = try source("zig/src/families/glm/slots.zig");
    defer t.allocator.free(slots);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, slots, "return slots_ring.ringGet(sl, h);"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, slots, "return slots_ring.queueRound(sl, slot, from, sampling, copyWords);"));
    try t.expect(std.mem.indexOf(u8, slots, "event.set(") == null);
    const ring = try source("zig/src/families/glm/slots_ring.zig");
    defer t.allocator.free(ring);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, ring, "round_fence.release(sl.e.event, sl.ring_ev[h], &sl.ring_cb, &sl.ring_ev);"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, ring, "sl.ring_cb[to] = .{ .id = mtl.objc.retain(cb.id) };\n    sl.ring_ev[to] = e.ev;"));
    try t.expect(std.mem.indexOf(u8, ring, "event.set(") == null);
    const plain = try source("zig/src/families/glm/plain_rounds.zig");
    defer t.allocator.free(plain);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, plain, "round_fence.release(e.event, p.ev, queued, &.{if (later) |n| n.ev else 0});"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, plain, "return .{ .cb = b.cb, .t_enc = t_enc, .committed = e.committed, .ev = e.ev };"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, plain, "try waitRound(e, cur, next);"));
    try t.expect(std.mem.indexOf(u8, plain, "event.set(") == null);
}
