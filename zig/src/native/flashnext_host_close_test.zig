//! A Flash Next host that closes with replies still queued tells each one it finished.
const std = @import("std");
const api = @import("engine_api");
const pc = @import("engine_api").prompt_cache;
const disk = @import("flashnext_disk.zig");
const tf = @import("tensorfold");
const gpa = std.testing.allocator;
const io = std.testing.io;
const Host = @import("flashnext_host.zig").Host;

const Box = struct {
    prefills: usize = 0,
    finished: ?api.Reason = null,
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .prefilled => b.prefills += 1,
            .finished => b.finished = e.finished.reason,
            else => {},
        }
    }
};

// A close that copied the queue and failed would drop every reply unfinished: each mailbox would wait on.
test "a drained Flash Next host finishes every queued reply, even when it cannot copy the queue" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const failing_gpa = failing.allocator();
    var host: Host = .{ .gpa = failing_gpa, .io = std.testing.io, .eng = undefined, .info_ = .{} };
    const engine = host.engine();
    const request: api.Request = .{ .prompt = &.{1}, .max_tokens = 1 };
    var boxes: [3]Box = @splat(.{});
    for (&boxes, 0..) |*b, i| try engine.submit(i, &request, .{ .ctx = b, .event = Box.event });
    var jobs: [3]@TypeOf(host.queued.items[0]) = undefined;
    @memcpy(&jobs, host.queued.items);
    var ids: [3]usize = undefined;
    for (jobs, &ids) |j, *id| id.* = @intCast(j.id);
    engine.drain(); // closing before the thread starts: it takes the closing path at once, never touching the engine
    failing.fail_index = failing.alloc_index; // the close path's next allocation fails: it must need none
    try host.start();
    engine.drain();
    failing.fail_index = std.math.maxInt(usize);
    var unheard: usize = 0;
    for (jobs, ids) |j, id| if (boxes[id].finished == null) {
        unheard += 1;
        failing_gpa.destroy(j); // a close that dropped it never finished it: freed here, as finish would have
    };
    host.stop();
    try std.testing.expectEqual(@as(usize, 0), unheard);
    for (boxes) |b| try std.testing.expectEqual(api.Reason.cancelled, b.finished.?);
}

test "pair failure: Flash Next host status names quarantine and rejects the next request" {
    const Source = struct {
        fn read(_: *anyopaque) bool {
            return false;
        }
        fn name(_: *anyopaque) ?[]const u8 {
            return "TpPeerSilent";
        }
    };
    var context: u8 = 0;
    var host: Host = .{ .gpa = std.testing.allocator, .io = std.testing.io, .eng = undefined, .info_ = .{ .benchmark_ranks = 2 }, .health_source = .{ .ctx = &context, .read = Source.read, .reason = Source.name, .stop = Source.name } };
    defer host.stop();
    const engine = host.engine();
    var status: api.Status = .{};
    engine.status(&status, &.{});
    try std.testing.expect(!status.healthy);
    try std.testing.expectEqualStrings("TpPeerSilent", status.failure orelse "");
    try std.testing.expectEqualStrings("TpPeerSilent", status.stop orelse "");
    const request: api.Request = .{ .prompt = &.{1}, .max_tokens = 1 };
    var box: Box = .{};
    try std.testing.expectError(error.Closed, engine.submit(1, &request, .{ .ctx = &box, .event = Box.event }));
    try std.testing.expectEqual(@as(usize, 0), host.queued.items.len);
}

const Memory = struct {
    live: usize = 0,

    fn of(ptr: *anyopaque) *Memory {
        return @ptrCast(@alignCast(ptr));
    }
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const m = of(ptr);
        const saved = try gpa.create(u32);
        saved.* = at;
        m.live += 1;
        return saved;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        const m = of(ptr);
        gpa.destroy(@as(*u32, @ptrCast(@alignCast(saved))));
        m.live -= 1;
    }
    fn snapshots(m: *Memory) pc.Snapshots {
        return .{ .ptr = m, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
};

fn makeHost(memory: *Memory, engine: *tf.flashnext_engine.Engine) Host {
    return .{
        .gpa = gpa,
        .io = io,
        .eng = engine,
        .info_ = .{ .warm_turns = true },
        .cache = pc.Store.init(gpa, memory.snapshots(), .{ .min_prompt = 0 }, 1 << 20),
    };
}

fn deinitHost(h: *Host) void {
    h.disk.close(gpa);
    h.queued.deinit(gpa);
    h.cancels.deinit(gpa);
    h.decoded.deinit(gpa);
    if (h.cache) |*store| store.deinit();
}

fn staleWarm(comptime flush: bool, words: []const u32) !void {
    var memory: Memory = .{};
    var run: tf.flashnext_replay.Run = undefined;
    var model: tf.flashnext_replay.Model = undefined;
    var engine: tf.flashnext_engine.Engine = undefined;
    engine.r = &run;
    engine.m = &model;
    run.tp = null;
    run.window.capacity = 0;
    model.cap = 0;
    model.vis = null;
    var h = makeHost(&memory, &engine);
    defer deinitHost(&h);
    try std.testing.expect(h.cache.?.keep(words, 8, null, &.{}, &.{}));
    const e = h.engine();
    const foreground_request: api.Request = .{ .prompt = words, .max_tokens = 1 };
    const warm_request: api.Request = .{ .prompt = words[0..8], .max_tokens = 0, .background = true };
    var foreground: Box = .{};
    var warm: Box = .{};
    try e.submit(1, &foreground_request, .{ .ctx = &foreground, .event = Box.event });
    try e.submit(2, &warm_request, .{ .ctx = &warm, .event = Box.event });
    try std.testing.expectEqual(@as(usize, 2), h.queued.items.len);

    // The foreground owns the engine gate. The warm is submitted behind it, before the ask is taken.
    const foreground_job = h.queued.orderedRemove(0);
    h.running = foreground_job;
    var ask: api.ImprintAsk = .{ .op = if (flush) .flush else .drop, .prompt = words };
    try std.testing.expect(e.imprintAsk(&ask));
    Host.finish(&h, foreground_job, .length, .{}, "");
    try std.testing.expect(disk.idleStep(&h));
    try std.testing.expect(ask.done.load(.acquire));

    // Releasing the gate admits the already-submitted warm. It must not recreate the forgotten state.
    h.serve(h.queued.orderedRemove(0));
    try std.testing.expectEqual(api.Reason.cancelled, warm.finished.?);
    try std.testing.expectEqual(@as(usize, 0), warm.prefills);
    try std.testing.expectEqual(@as(usize, 0), h.cache.?.entries.items.len);
}

const x = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8 };

test "imprint forget: Flash Next cancels a queued warm after a taken drop" {
    try staleWarm(false, &x);
}

test "imprint forget: Flash Next cancels a queued warm after a taken flush" {
    try staleWarm(true, &x);
}
