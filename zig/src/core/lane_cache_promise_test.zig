//! Keep-side reservations live only through the prompt pass and fallback checkpoints use unclaimed room.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const queue = @import("lane_cache_queue.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const a = std.testing.allocator;

const Mode = enum { reduce, last, prefilled, protect, fallback, fallback_room, fallback_spare, fallback_trim, cancelled, cancelled_protect, cancelled_no_fit, oom };

fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

fn exercise(mode: Mode) !void {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var family: Fake = .{ .gpa = a };
    var snapshots = if (mode == .fallback_trim) family.pooled() else family.snapshots();
    var vtable = snapshots.vtable.*;
    const Spare = struct {
        fn held(_: *anyopaque) u64 {
            return 200;
        }
        fn reuses(_: *anyopaque, _: u32) bool {
            return false;
        }
    };
    if (mode == .fallback_spare) {
        vtable.spare = Spare.held;
        snapshots.vtable = &vtable;
    }
    if (mode == .cancelled_no_fit) {
        vtable.reuses = Spare.reuses;
        snapshots.vtable = &vtable;
    }
    var store = pc.Store.init(a, snapshots, .{ .min_prompt = 0, .min_gap = 0 }, switch (mode) {
        .protect, .cancelled_protect, .cancelled_no_fit => 220,
        .fallback, .fallback_spare, .fallback_trim, .cancelled => 320,
        .prefilled => 300,
        else => 600,
    });
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    defer host.admitted.deinit(a);
    defer host.queued.deinit(a);
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    const other = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40 };
    const idle = [_]u32{ 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60 };
    const request: api.Request = .{ .prompt = &words, .history_len = 12, .max_tokens = 1 };
    const next: api.Request = .{ .prompt = &other, .history_len = 16, .max_tokens = 1 };
    var job: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &request, .sink = .{ .ctx = &family, .event = event }, .marks = &.{ 4, 8, 12 }, .cache_promise = .{ .bytes = 324, .slots = 3 } };
    var later: api.LaneHost.Job = .{ .host = &host, .id = 2, .request = &next, .sink = .{ .ctx = &family, .event = event } };
    job.stream = try lanes.Stream.init(a, .{ .id = "promise", .prompt = &words, .max_new = 1 });
    defer job.stream.deinit(a);
    try host.admitted.append(a, &job);
    if (mode == .fallback_trim) {
        _ = family.pass(&store, words[0..4], .{});
        try std.testing.expect(store.keepBorn(&words, 4, 4, null, &.{}, &.{}));
        family.spare_bytes = store.budget - store.held;
    }
    if (mode == .protect or mode == .oom or mode == .fallback or mode == .fallback_spare or mode == .cancelled or mode == .cancelled_protect or mode == .cancelled_no_fit) {
        _ = family.pass(&store, other[0..8], .{});
        try std.testing.expect(store.keepBorn(&other, 8, 8, null, &.{}, &.{}));
    }
    switch (mode) {
        .reduce => {
            _ = family.pass(&store, words[0..4], .{});
            queue.keep(&host, &job, &job.stream, 4);
            try std.testing.expectEqual(@as(u64, 220), job.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 2), job.cache_promise.slots);
        },
        .last => {
            _ = family.pass(&store, words[0..12], .{});
            queue.keep(&host, &job, &job.stream, 12);
            try std.testing.expectEqual(@as(u64, 0), job.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 0), job.cache_promise.slots);
        },
        .prefilled => {
            _ = family.pass(&store, words[0..4], .{});
            queue.keep(&host, &job, &job.stream, 4);
            // The backend skipped both later marks; the job still occupies a decode slot at the next admission.
            host.prefilled(&job, 0);
            const found = try queue.lookup(&host, &later);
            defer a.free(found.marks);
            try std.testing.expectEqualSlices(u32, &.{16}, found.marks);
            if (found.entry) |e| store.release(e);
        },
        .protect => {
            _ = family.pass(&store, idle[0..8], .{});
            try std.testing.expect(store.keepBorn(&idle, 8, 8, null, &.{}, &.{}));
            try host.queued.append(a, &later);
            _ = family.pass(&store, words[0..12], .{});
            queue.keep(&host, &job, &job.stream, 12);
            try std.testing.expect(store.find(&other, &.{}, &.{}) != null);
            try std.testing.expect(store.find(&idle, &.{}, &.{}) == null);
            try std.testing.expect(store.find(&words, &.{}, &.{}) != null);
        },
        .fallback, .fallback_room, .fallback_spare, .fallback_trim => {
            job.marks = &.{12};
            job.cache_promise = .{ .bytes = 112, .slots = 1 };
            later.cache_promise = .{ .bytes = 100, .slots = 1 };
            if (mode == .fallback_spare or mode == .fallback_trim) {
                job.cache_promise = .{};
                later.cache_promise = .{};
            }
            const promised = job.cache_promise;
            if (mode != .fallback_spare and mode != .fallback_trim) try host.admitted.append(a, &later);
            if (mode == .fallback_trim) {
                const saved = store.find(&words, &.{}, &.{}).?.saved;
                try snapshots.vtable.restore(snapshots.ptr, null, saved);
                _ = family.pass(&store, words[0..6], .{ .from = 4 });
            } else _ = family.pass(&store, words[0..6], .{});
            const held = store.held;
            queue.keep(&host, &job, &job.stream, 6);
            try std.testing.expectEqual(promised.bytes, job.cache_promise.bytes);
            try std.testing.expectEqual(promised.slots, job.cache_promise.slots);
            try std.testing.expectEqual(@as(u64, 0), store.counts.evicted);
            try std.testing.expectEqual(held + @as(u64, if (mode == .fallback_room) 106 else if (mode == .fallback_trim) 96 else 0), store.held);
        },
        .cancelled_no_fit => {
            _ = family.pass(&store, idle[0..8], .{});
            try std.testing.expect(store.keepBorn(&idle, 8, 8, null, &.{}, &.{}));
            try host.queued.append(a, &later);
            _ = family.pass(&store, words[0..16], .{});
            queue.interrupted(&host, &job, &job.stream, 16);
            try std.testing.expect(store.find(&other, &.{}, &.{}) != null);
            try std.testing.expect(store.find(&idle, &.{}, &.{}) != null);
            try std.testing.expect(store.find(&words, &.{}, &.{}) == null);
            try std.testing.expectEqual(@as(u64, 0), store.counts.evicted);
        },
        .cancelled, .cancelled_protect => {
            job.marks = &.{12};
            job.cache_promise = .{ .bytes = 112, .slots = 1 };
            later.cache_promise = .{ .bytes = if (mode == .cancelled) 100 else 112, .slots = 1 };
            try host.admitted.append(a, &later);
            _ = family.pass(&store, words[0..6], .{});
            queue.interrupted(&host, &job, &job.stream, 6);
            try std.testing.expectEqual(@as(u64, 0), job.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 0), job.cache_promise.slots);
            try std.testing.expectEqual(@as(u64, if (mode == .cancelled) 100 else 112), later.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 1), later.cache_promise.slots);
            try std.testing.expect(store.find(&other, &.{}, &.{}) != null);
            try std.testing.expectEqual(mode == .cancelled, store.find(&words, &.{}, &.{}) != null);
            try std.testing.expect(store.held + later.cache_promise.bytes <= store.budget);
            try std.testing.expectEqual(@as(u64, 0), store.counts.evicted);
        },
        .oom => {
            try host.queued.append(a, &later);
            var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
            host.gpa = failing.allocator();
            queue.keep(&host, &job, &job.stream, 12);
            try std.testing.expectEqual(@as(u64, 0), job.cache_promise.bytes);
            try std.testing.expectEqual(@as(usize, 0), job.cache_promise.slots);
            try std.testing.expectEqual(@as(u64, 1), store.counts.failed);
            try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
        },
    }
}

test "queued cache: each kept mark reduces its job's promised bytes and slots" {
    try exercise(.reduce);
}

test "queued cache: the last mark releases every remaining promised byte and slot" {
    try exercise(.last);
}

test "queued cache: a later admission ignores a finished prefill's skipped marks" {
    try exercise(.prefilled);
}

test "queued cache: a keep spares a queued conversation while evicting an idle one" {
    try exercise(.protect);
}

test "queued cache: fallback checkpoints neither evict nor spend either job's promise" {
    try exercise(.fallback);
    try exercise(.fallback_room);
    try exercise(.fallback_spare);
}

test "queued cache: failed queue snapshot releases the abandoned keep promise" {
    try exercise(.oom);
}

test "queued cache: spares: a restored pass keeps its fallback beside trimmable spare storage" {
    try exercise(.fallback_trim);
}

test "queued cache: interrupted retention abandons only its own promise and protects another restore" {
    try exercise(.cancelled);
    try exercise(.cancelled_protect);
    try exercise(.cancelled_no_fit);
}

fn replyRoom(mode: enum { bytes, slots, fits, lent, oom, scoped, private_queued, private_admitted }) !void {
    const private_next = mode == .private_queued or mode == .private_admitted;
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8 }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var family: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, family.snapshots(), .{ .min_prompt = 0 }, if (mode == .scoped) 1000 else 220);
    defer store.deinit();
    store.most = switch (mode) {
        .slots, .lent, .oom, .private_queued, .private_admitted => 1,
        .scoped => 4,
        else => 2,
    };
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    host.keep_reply = true;
    defer host.admitted.deinit(a);
    defer host.queued.deinit(a);
    defer host.scoped.deinit(a, &store);
    const request: api.Request = .{ .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .max_tokens = 2, .scope = if (mode == .scoped) 7 else 0 };
    const next: api.Request = .{ .prompt = &.{ 21, 22, 23, 24, 25, 26 }, .max_tokens = 2, .scope = if (private_next) 7 else 0 };
    const sink: api.Sink = .{ .ctx = &family, .event = event };
    var job: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &request, .sink = sink, .started = true };
    var later: api.LaneHost.Job = .{ .host = &host, .id = 2, .request = &next, .sink = sink, .started = true };
    if (mode == .scoped) job.scoped = try host.scoped.open(a, &store, request.scope);
    try host.admitted.append(a, &job);
    if (mode == .private_queued) try host.queued.append(a, &later) else try host.admitted.append(a, &later);
    if (mode == .lent or mode == .oom or private_next) {
        _ = family.pass(&store, next.prompt[0..4], .{});
        try std.testing.expect(store.keepBorn(next.prompt, 4, 4, null, &.{}, &.{}));
        if (private_next) {
            later.started = false;
        } else {
            later.entry = store.reborrow(store.entries.items[0].serial).?;
            _ = later.lending();
        }
    } else {
        // The reply needs 109 bytes and one slot. Only this job's own promise can be ignored.
        job.cache_promise = .{ .bytes = 1, .slots = 1 };
        later.cache_promise = .{ .bytes = if (mode == .bytes) 112 else 111, .slots = 1 };
    }
    const promised = later.cache_promise;
    const lent = later.lent;
    job.stream = try lanes.Stream.init(a, .{ .id = "reply", .prompt = request.prompt, .max_new = 2, .eos = &.{10} });
    defer job.stream.deinit(a);
    _ = try job.stream.commit(a, &.{ 9, 10 }, &.{});
    job.stream.cache_len = 9;
    const dest = job.promptStore().?;
    _ = family.pass(dest, job.stream.context.items[0..9], .{});
    const Outer = struct {
        fn needed(_: *anyopaque, _: *const pc.Entry) bool {
            return false;
        }
    };
    store.reservation_guard = .{ .ctx = &family, .needed = Outer.needed };
    defer store.reservation_guard = null;
    if (mode == .oom or mode == .scoped) queue.fail_snapshots = 1;
    defer queue.fail_snapshots = 0;
    @import("lane_host_reply_keep.zig").keepReply(&host, &job.stream);
    try std.testing.expectEqual(lanes.stream.Reason.stop, job.stream.reason);
    try std.testing.expectEqualSlices(u32, &.{ 9, 10 }, job.stream.emitted());
    try std.testing.expectEqual(promised, later.cache_promise);
    try std.testing.expectEqual(lent, later.lent);
    try std.testing.expect(store.reservation_guard.?.ctx == @as(*anyopaque, &family));
    try std.testing.expect(store.held + promised.bytes <= store.budget);
    try std.testing.expect(store.entries.items.len + promised.slots <= store.most);
    if (lent) |serial| {
        const entry = store.find(next.prompt, &.{}, &.{}) orelse return error.LostLentPrefix;
        try std.testing.expectEqual(serial, entry.serial);
        try std.testing.expectEqual(@as(u32, 0), entry.borrowers);
    }
    const saved = dest.find(job.stream.context.items, &.{}, &.{});
    if (mode == .fits or mode == .scoped or private_next) {
        try std.testing.expectEqual(@as(u32, 9), saved.?.at);
    } else try std.testing.expect(saved == null);
    if (mode == .oom) try std.testing.expectEqual(@as(u64, 1), store.counts.failed);
    if (mode == .scoped) try std.testing.expectEqual(@as(u64, 0), store.held);
}

test "queued cache: spares: reply keeps respect the last promised byte and still use an exact fit" {
    try replyRoom(.fits);
    try replyRoom(.bytes);
}

test "queued cache: spares: a reply cannot take the last promised slot" {
    try replyRoom(.slots);
}

test "queued cache: spares: a reply cannot evict a prefix lent to an admitted job" {
    try replyRoom(.lent);
}

test "queued cache: spares: a failed reply guard skips the save without losing the lent state" {
    try replyRoom(.oom);
}

test "queued cache: spares: a scoped reply saves without the shared queue guard" {
    try replyRoom(.scoped);
}

test "queued cache: spares: a private request cannot pin the only shared slot against a clean reply" {
    try replyRoom(.private_queued);
    try replyRoom(.private_admitted);
}
