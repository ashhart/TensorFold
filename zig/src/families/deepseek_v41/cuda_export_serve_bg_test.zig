//! Background-conversion pending reader lifecycle and teardown safety tests.
const std = @import("std");
const serve = @import("cuda_export_serve.zig");
const base = @import("cuda_export_serve_test.zig");

const gpa = std.testing.allocator;
const io = std.testing.io;

const PendingHarness = struct {
    entered: std.atomic.Value(bool) = .init(false),
    stop_done: std.atomic.Value(bool) = .init(false),
    read_err: ?anyerror = null,
    got_reading: ?*serve.Produce.Reading = null,

    fn onReadHook(ctx: ?*anyopaque) void {
        const h: *PendingHarness = @ptrCast(@alignCast(ctx.?));
        h.entered.store(true, .release);
    }

    fn reader(h: *PendingHarness, p: *serve.Produce, id: [16]u8) void {
        var why: []const u8 = "";
        if (p.read(id, &why)) |r| {
            h.got_reading = r;
        } else |err| {
            h.read_err = err;
        }
    }

    fn stopper(h: *PendingHarness, p: *serve.Produce) void {
        p.stop();
        h.stop_done.store(true, .release);
    }
};

test "stop waits for a reader waiting on a pending conversion even after building drops to zero" {
    const fake = try base.Fake.init(40);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .http = true, .model = base.model, .ttl_ns = std.time.ns_per_hour }, &problem);
    const id: [16]u8 = @splat(0x7a);

    while (!p.lock.tryLock()) std.atomic.spinLoopHint();
    try p.pending.put(p.gpa, id, {});
    p.lock.unlock();
    _ = p.building.fetchAdd(1, .seq_cst);

    var h: PendingHarness = .{};
    p.read_hook = PendingHarness.onReadHook;
    p.read_hook_ctx = &h;

    const rd = try std.Thread.spawn(.{}, PendingHarness.reader, .{ &h, p, id });
    while (!h.entered.load(.acquire)) std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};

    const st = try std.Thread.spawn(.{}, PendingHarness.stopper, .{ &h, p });
    std.Io.sleep(io, .fromMilliseconds(15), .awake) catch {};
    try std.testing.expect(!h.stop_done.load(.acquire));

    // Simulate converter finishing (building reaches 0) while stopping: reader must exit safely as NotHeld.
    while (!p.lock.tryLock()) std.atomic.spinLoopHint();
    _ = p.pending.remove(id);
    p.lock.unlock();
    _ = p.building.fetchSub(1, .seq_cst);

    rd.join();
    st.join();
    try std.testing.expect(h.stop_done.load(.acquire));
    try std.testing.expectEqual(@as(?anyerror, error.NotHeld), h.read_err);
    try std.testing.expect(h.got_reading == null);
    try std.testing.expectEqual(fake.taken, fake.released);
}

test "a reader waiting on a pending conversion pins the export once it completes, and stop waits for close" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const fake = try base.Fake.init(40);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .http = true, .model = base.model, .ttl_ns = std.time.ns_per_hour }, &problem);
    const id: [16]u8 = @splat(0x7b);

    while (!p.lock.tryLock()) std.atomic.spinLoopHint();
    try p.pending.put(p.gpa, id, {});
    p.lock.unlock();
    _ = p.building.fetchAdd(1, .seq_cst);

    var h: PendingHarness = .{};
    p.read_hook = PendingHarness.onReadHook;
    p.read_hook_ctx = &h;

    const rd = try std.Thread.spawn(.{}, PendingHarness.reader, .{ &h, p, id });
    while (!h.entered.load(.acquire)) std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};

    // Export publishes and clears pending; reader acquires pin before stop runs.
    p.exported(id, try base.tokensOf(arena_state.allocator(), 40), try p.save(40));
    while (!p.lock.tryLock()) std.atomic.spinLoopHint();
    _ = p.pending.remove(id);
    p.lock.unlock();
    _ = p.building.fetchSub(1, .seq_cst);

    rd.join();
    const reading = h.got_reading orelse return error.TestUnexpectedResult;
    const st = try std.Thread.spawn(.{}, PendingHarness.stopper, .{ &h, p });
    std.Io.sleep(io, .fromMilliseconds(15), .awake) catch {};
    try std.testing.expect(!h.stop_done.load(.acquire));

    reading.close();
    st.join();
    try std.testing.expect(h.stop_done.load(.acquire));
    try std.testing.expectEqual(fake.taken, fake.released);
}
