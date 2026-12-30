//! A failed prompt-cache lookup: the request runs from zero, named and counted once, and the next one looks up again.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const queue = @import("lane_cache_queue.zig");
const lane_stream = @import("lane_stream.zig");
const note = @import("prompt_cache_note.zig");
const fit = @import("prompt_cache_fit.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const a = std.testing.allocator;

fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };

/// A store holding the conversation's state at 12 and a host over it, as a request's lookup sees them.
const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock,
    core: lanes.Engine,
    family: Fake,
    store: pc.Store,
    host: api.LaneHost,
    ran: bool = false, // a started host owns its job lists

    fn init(r: *Rig) !void {
        r.cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.target = .{ .gpa = a };
        r.clock = .{};
        r.core = lanes.Engine.init(a, &r.cfg, r.target.stepped(), r.clock.clock());
        r.family = .{ .gpa = a };
        r.store = pc.Store.init(a, r.family.snapshots(), .{ .min_prompt = 0, .min_gap = 0 }, 600);
        _ = r.family.pass(&r.store, words[0..12], .{});
        try std.testing.expect(r.store.keepBorn(&words, 12, 12, null, &.{}, &.{}));
        r.host = api.LaneHost.init(a, std.testing.io, &r.core, .{ .lanes = 1 });
        r.host.cache = &r.store;
        r.ran = false;
    }

    fn deinit(r: *Rig) void {
        if (!r.ran) {
            r.host.admitted.deinit(a);
            r.host.queued.deinit(a);
        }
        r.store.deinit();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(a);
    }

    /// One lookup of a job for the whole conversation, as admission and a lent state's first call make it.
    fn look(r: *Rig, job: *api.LaneHost.Job) void {
        lane_stream.lookAgain(&r.host, job);
    }

    fn release(r: *Rig, job: *api.LaneHost.Job) void {
        if (job.entry) |e| r.store.release(e);
        job.entry = null;
        a.free(job.marks);
        job.marks = &.{};
    }
};

fn count(text: []const u8, needle: []const u8) usize {
    return std.mem.count(u8, text, needle);
}

test "prompt cache lookup failure: one injected failure runs from zero, named and counted once, with no keep delta" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    var heard: note.Heard = .{};
    note.sink = &heard;
    defer note.sink = null;
    const request: api.Request = .{ .prompt = &words, .history_len = 12, .max_tokens = 1 };
    var job: api.LaneHost.Job = .{ .host = &r.host, .id = 1, .request = &request, .sink = .{ .ctx = &r.family, .event = event } };
    job.stream = try lanes.Stream.init(a, .{ .id = "fail", .prompt = &words, .max_new = 1 });
    defer job.stream.deinit(a);
    defer r.release(&job);
    queue.fail_snapshots = 1;
    r.look(&job);
    try std.testing.expect(job.stream.reuse.saved == null); // the cold fallback: from zero
    try std.testing.expectEqual(@as(u32, 0), job.stream.reuse.at);
    try std.testing.expectEqual(@as(u64, 1), r.store.counts.lookup_failed);
    try std.testing.expectEqual(@as(usize, 1), count(heard.text(), "lookup failed (OutOfMemory)"));
    try std.testing.expectEqual(r.store.counts.kept, job.kept0); // the report's kept delta is 0, not the store's total
    try std.testing.expect(job.entry == null);
    try std.testing.expectEqual(@as(u64, 0), job.cache_promise.bytes);
    try std.testing.expect(r.store.reservation_guard == null and r.store.salt == null);
}

test "prompt cache lookup failure: two failures, then the next lookup resumes as a fresh one does, two lines in all" {
    var fresh_rig: Rig = undefined;
    try fresh_rig.init();
    defer fresh_rig.deinit();
    const request: api.Request = .{ .prompt = &words, .history_len = 12, .max_tokens = 1 };
    var fresh: api.LaneHost.Job = .{ .host = &fresh_rig.host, .id = 1, .request = &request, .sink = .{ .ctx = &fresh_rig.family, .event = event } };
    fresh.stream = try lanes.Stream.init(a, .{ .id = "fresh", .prompt = &words, .max_new = 1 });
    defer fresh.stream.deinit(a);
    defer fresh_rig.release(&fresh);
    fresh_rig.look(&fresh);
    try std.testing.expectEqual(@as(u32, 12), fresh.stream.reuse.at);

    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    var heard: note.Heard = .{};
    note.sink = &heard;
    defer note.sink = null;
    var job: api.LaneHost.Job = .{ .host = &r.host, .id = 1, .request = &request, .sink = .{ .ctx = &r.family, .event = event } };
    job.stream = try lanes.Stream.init(a, .{ .id = "again", .prompt = &words, .max_new = 1 });
    defer job.stream.deinit(a);
    defer r.release(&job);
    queue.fail_snapshots = 2;
    r.look(&job);
    r.look(&job);
    try std.testing.expectEqual(@as(u64, 2), r.store.counts.lookup_failed);
    try std.testing.expectEqual(@as(usize, 1), count(heard.text(), "lookup failed")); // one line for the run
    r.look(&job); // the cause gone: the next lookup works as usual, nothing reset or disabled
    try std.testing.expectEqual(fresh.stream.reuse.at, job.stream.reuse.at);
    try std.testing.expect(job.stream.reuse.saved != null);
    try std.testing.expectEqualSlices(u32, fresh.marks, job.marks);
    try std.testing.expectEqual(@as(usize, 1), count(heard.text(), "lookups succeed again after 2 failed"));
    try std.testing.expectEqual(@as(usize, 2), count(heard.text(), "\n")); // the run's bound: two lines however long
    try std.testing.expectEqual(@as(u64, 2), r.store.counts.lookup_failed);
}

const Reply = struct {
    mutex: std.Io.Mutex = .init,
    cached: ?u32 = null,
    tokens: [4]u32 = undefined,
    count: usize = 0,
    reason: ?api.Reason = null,
    fn event(ptr: *anyopaque, _: api.Id, e: *const api.Event) void {
        const r: *Reply = @ptrCast(@alignCast(ptr));
        r.mutex.lockUncancelable(std.testing.io);
        defer r.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => |at| r.cached = at,
            .tokens => |tokens| for (tokens) |token| {
                if (r.count < r.tokens.len) r.tokens[r.count] = token;
                r.count += 1;
            },
            .finished => |done| r.reason = done.reason,
            else => {},
        }
    }
    fn wait(r: *Reply) !void {
        const began = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
        while (true) {
            r.mutex.lockUncancelable(std.testing.io);
            const done = r.reason;
            r.mutex.unlock(std.testing.io);
            if (done != null) return;
            if (std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - began > 3 * std.time.ns_per_s) return error.TimedOut;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

test "prompt cache lookup failure: a request whose lookup fails completes from zero with the plain decode's tokens" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const request: api.Request = .{ .prompt = &words, .history_len = 12, .max_tokens = 4 };
    var reply: Reply = .{};
    queue.fail_snapshots = 1;
    const engine = r.host.engine();
    try engine.submit(1, &request, .{ .ctx = &reply, .event = Reply.event });
    r.ran = true;
    try r.host.start();
    defer r.host.stop();
    try reply.wait();
    try std.testing.expectEqual(api.Reason.length, reply.reason.?);
    try std.testing.expectEqual(@as(?u32, 0), reply.cached);
    var history: [24]u32 = undefined;
    @memcpy(history[0..20], &words);
    for (20..24) |at| history[at] = lanes.fake.next(history[0..at], null, at);
    try std.testing.expectEqualSlices(u32, history[20..24], &reply.tokens);
    try std.testing.expectEqual(@as(u64, 1), r.store.counts.lookup_failed);
}

/// Marks enough to grow each planner's output past its first allocation, so a later failure holds memory.
fn planners(gpa: std.mem.Allocator, store: *pc.Store) !void {
    var prompt: [40]u32 = undefined;
    for (&prompt, 0..) |*w, i| w.* = @intCast(100 + i);
    var shared: [38]u32 = undefined;
    for (&shared, 1..) |*m, at| m.* = @intCast(at);
    const marks = try store.marks(gpa, &prompt, 0, 39, &shared, &.{}, &.{});
    const fitted = try fit.fitting(store, gpa, marks); // takes `marks`, on success or failure
    defer gpa.free(fitted);
    try std.testing.expect(fitted.len > 16);
    const again = try store.marks(gpa, &prompt, 0, 39, &shared, &.{}, &.{});
    const rewound = try fit.fittingRewind(store, gpa, again, 39, 0, 0, 1);
    try std.testing.expect(rewound.len > 16);
    gpa.free(rewound);
}

test "prompt cache lookup failure: the mark planners free what they made at every allocation failure" {
    var family: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, family.snapshots(), .{ .min_prompt = 0, .min_gap = 0 }, 1 << 40); // every mark fits
    defer store.deinit();
    // each allocation and resize fails in turn; a failed resize's fallback allocation can fail while output is held
    for (0..12) |fail| for (0..12) |resize| {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail, .resize_fail_index = resize });
        planners(failing.allocator(), &store) catch |e| if (e != error.OutOfMemory) return e;
    };
    try planners(a, &store);
}
