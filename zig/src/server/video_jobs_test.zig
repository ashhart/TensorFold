//! The video store's own host tests: accounting, TTL, LRU, shutdown and cancellation windows.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const gate = @import("request_gate.zig");
const jobs = @import("video_jobs.zig");
const h = @import("videos_generations_harness.zig");

const t = std.testing;
const gpa = t.allocator;

fn create(srv: *@import("server.zig").Server, a: std.mem.Allocator) ![]const u8 {
    switch (srv.video_jobs.start(srv, h.spec(&.{'a'}), null, null, a)) {
        .queued => |v| return a.dupe(u8, v.get("id").?.str().?),
        .full => return error.QueueFull,
        .closed => return error.Closed,
        .unavailable => |why| {
            std.debug.print("start failed: {s}\n", .{why});
            return error.Unavailable;
        },
    }
}

fn status(srv: *@import("server.zig").Server, id: []const u8, a: std.mem.Allocator) !json.Value {
    return srv.video_jobs.poll(srv.io, a, id, null) orelse error.NotFound;
}

/// The stub's engine has entered submit, where it holds until a cancel; one sent before that never reaches it.
fn waitSubmitting(stub: *h.Stub) !void {
    for (0..2000) |_| {
        if (stub.calls.load(.acquire) > 0) return;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    return error.SubmitNotReached;
}

/// The worker has submitted the job, so a cancel or delete now reaches the engine rather than the queue.
fn waitRunning(srv: *@import("server.zig").Server) !void {
    for (0..2000) |_| {
        if (srv.video_jobs.stats(srv.io).running != 0) return;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    return error.JobNotRunning;
}

test "video_jobs_test. setLimits refuses zero and overflowing budgets" {
    var m: jobs.Manager = .{};
    var cfg = h.defaults();
    try m.setLimits(cfg);
    try t.expectEqual(@as(usize, 1 << 20), m.limits.bytes);
    cfg.video_store_mib = 0;
    try t.expectError(error.InvalidLimits, m.setLimits(cfg));
    cfg = h.defaults();
    cfg.video_ttl_seconds = 0;
    try t.expectError(error.InvalidLimits, m.setLimits(cfg));
    cfg = h.defaults();
    cfg.video_max_jobs = 0;
    try t.expectError(error.InvalidLimits, m.setLimits(cfg));
    cfg = h.defaults();
    cfg.video_queue_depth = 0;
    try t.expectError(error.InvalidLimits, m.setLimits(cfg));
}

/// The finished job once its worker has left run and gone idle.
fn settled(srv: *@import("server.zig").Server, id: []const u8) !*@import("video_job.zig").Job {
    const m = &srv.video_jobs;
    for (0..2000) |_| {
        const found = blk: {
            m.mutex.lockUncancelable(srv.io);
            defer m.mutex.unlock(srv.io);
            for (m.jobs.items) |j| if (std.mem.eql(u8, j.id, id) and j.ended and !j.worker_active) break :blk j;
            break :blk null;
        };
        if (found) |j| return j;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    return error.WorkerStillActive;
}

test "video_jobs_test. DELETE between finish and the worker's return uncharges the clip before replying" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{};
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const m = &srv.video_jobs;
    const id = try create(srv, a);
    const j = try settled(srv, id);
    try t.expectEqual(@as(usize, 32), m.stats(srv.io).bytes);
    // Reopen the window a loaded worker leaves: finish has run, the worker has not yet relocked the store.
    m.mutex.lockUncancelable(srv.io);
    j.worker_active = true;
    m.mutex.unlock(srv.io);
    errdefer {
        m.mutex.lockUncancelable(srv.io);
        j.worker_active = false;
        m.mutex.unlock(srv.io);
    }
    try t.expectEqual(jobs.Deleted.deleted, m.remove(srv, id, null));
    try t.expectEqual(@as(usize, 0), m.stats(srv.io).bytes);
    try t.expectEqual(@as(usize, 0), m.stats(srv.io).retained);
    try t.expectEqual(@as(?json.Value, null), m.poll(srv.io, a, id, null));
    // The worker's own tail then finds the job unlisted and only frees it.
    m.mutex.lockUncancelable(srv.io);
    j.worker_active = false;
    const unlisted = j.deleted and !j.listed;
    m.mutex.unlock(srv.io);
    try t.expect(unlisted);
    j.deinit();
}

test "video_jobs_test. an empty clip fails and keeps no bytes" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .clip_len = 0 };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const id = try create(srv, a);
    h.waitRetained(srv, 1);
    const job = try status(srv, id, a);
    try t.expectEqualStrings("failed", job.get("status").?.str().?);
    try t.expectEqualStrings("video_empty", job.get("error").?.get("code").?.str().?);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

test "video_jobs_test. a clip past the whole budget fails without retained bytes" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .clip_len = 1000 };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    srv.video_jobs.limits.bytes = 500;
    const id = try create(srv, a);
    h.waitRetained(srv, 1);
    const job = try status(srv, id, a);
    try t.expectEqualStrings("failed", job.get("status").?.str().?);
    try t.expectEqualStrings("video_too_large", job.get("error").?.get("code").?.str().?);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

test "video_jobs_test. the worker reclaims an expired artifact while the server is idle" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .clip_len = 8 };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    var clock: h.TestClock = .{ .wall_ns = 1000 * std.time.ns_per_s, .mono_ns = 1000 * std.time.ns_per_s };
    h.setClock(srv, &clock);
    srv.video_jobs.limits.ttl_ns = 5 * std.time.ns_per_ms;
    _ = try create(srv, a);
    h.waitRetained(srv, 1);
    try t.expectEqual(@as(usize, 8), srv.video_jobs.stats(srv.io).bytes);
    clock.mono_ns += 6 * std.time.ns_per_ms;
    for (0..200) |_| {
        if (srv.video_jobs.stats(srv.io).bytes == 0) return;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    return error.ExpiryNotReclaimed;
}

test "video_jobs_test. LRU keeps a read older job over an unread newer one" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .clip_len = 8 };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    srv.video_jobs.limits.max_retained = 3;
    const a_id = try create(srv, a);
    const b_id = try create(srv, a);
    const c_id = try create(srv, a);
    h.waitRetained(srv, 3);
    h.waitIdle(srv);
    _ = try status(srv, a_id, a); // A is now the most recently read
    _ = try create(srv, a);
    h.waitIdle(srv);
    try t.expectEqualStrings("completed", (try status(srv, a_id, a)).get("status").?.str().?);
    try t.expectError(error.NotFound, status(srv, b_id, a));
    _ = try status(srv, c_id, a);
}

test "video_jobs_test. shutdown joins a deleted in-flight job beside a retained terminal one" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .clip_len = 8 };
    const srv = try h.start(&stub, h.defaults());
    errdefer srv.deinit(); // a failed step must still join the worker before `stub` leaves scope
    const first = try create(srv, a);
    h.waitRetained(srv, 1);
    const first_job = try status(srv, first, a);
    try t.expectEqualStrings("completed", first_job.get("status").?.str().?);
    try t.expectEqual(@as(usize, 1), srv.video_jobs.stats(srv.io).retained);
    stub.gate_frame = 2;
    const running = try create(srv, a);
    var reached = false;
    for (0..2000) |_| {
        const job = srv.video_jobs.poll(srv.io, a, running, null) orelse return error.NotFound;
        if (std.mem.eql(u8, job.get("status").?.str().?, "in_progress") and (job.get("progress_frames").?.int64() orelse 0) >= 2) {
            reached = true;
            break;
        }
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    try t.expect(reached);
    try t.expectEqual(jobs.Deleted.deleted, srv.video_jobs.remove(srv, running, null));
    srv.video_jobs.stop(srv);
    srv.deinit();
}

test "video_jobs_test. a cancel during submit registration is re-issued once submit returns" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .register_gate = true, .drop_early_cancel = true, .async = true, .hold_until_cancel = true };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const id = try create(srv, a);
    try waitSubmitting(&stub);
    const job = srv.video_jobs.cancel(srv, a, id, null) orelse return error.NotFound;
    try t.expectEqualStrings("cancelled", job.get("status").?.str().?);
    try t.expectEqual(@as(u32, 2), stub.cancels.load(.acquire));
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

test "video_jobs_test. DELETE on a running no-progress job stops it through engine.cancel" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var caps = h.host_caps;
    caps.progress = false;
    var stub: h.Stub = .{ .caps = caps, .gate_frame = 2 };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const id = try create(srv, a);
    try waitRunning(srv);
    try t.expectEqual(jobs.Deleted.deleted, srv.video_jobs.remove(srv, id, null));
    h.waitIdle(srv);
    try t.expect(stub.cancels.load(.acquire) >= 1);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

test "video_jobs_test. a late engine completion after cancel still ends cancelled without bytes" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .late = true, .gate_frame = 1 };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const id = try create(srv, a);
    try waitRunning(srv);
    const job = srv.video_jobs.cancel(srv, a, id, null) orelse return error.NotFound;
    try t.expectEqualStrings("cancelled", job.get("status").?.str().?);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

test "video_jobs_test. a synchronous no-progress backend stops via the cancel observer" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var caps = h.host_caps;
    caps.progress = false;
    var stub: h.Stub = .{ .caps = caps, .register_gate = true, .drop_early_cancel = true };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const id = try create(srv, a);
    try waitSubmitting(&stub);
    const job = srv.video_jobs.cancel(srv, a, id, null) orelse return error.NotFound;
    try t.expectEqualStrings("cancelled", job.get("status").?.str().?);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

/// Counts frees of the watched artifact buffers; every other call passes straight to the child.
const FreeCount = struct {
    child: std.mem.Allocator = gpa,
    watched: [8]std.atomic.Value(usize) = @splat(.init(0)),
    frees: [8]std.atomic.Value(usize) = @splat(.init(0)),

    fn allocator(f: *FreeCount) std.mem.Allocator {
        return .{ .ptr = f, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn of(ctx: *anyopaque) *FreeCount {
        return @ptrCast(@alignCast(ctx));
    }
    fn alloc(ctx: *anyopaque, n: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        return of(ctx).child.rawAlloc(n, al, ra);
    }
    fn resize(ctx: *anyopaque, old: []u8, al: std.mem.Alignment, n: usize, ra: usize) bool {
        return of(ctx).child.rawResize(old, al, n, ra);
    }
    fn remap(ctx: *anyopaque, old: []u8, al: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        return of(ctx).child.rawRemap(old, al, n, ra);
    }
    fn free(ctx: *anyopaque, old: []u8, al: std.mem.Alignment, ra: usize) void {
        const f = of(ctx);
        for (&f.watched, &f.frees) |*w, *n| if (w.load(.acquire) == @intFromPtr(old.ptr)) {
            _ = n.fetchAdd(1, .acq_rel);
        };
        f.child.rawFree(old, al, ra);
    }
    fn watch(f: *FreeCount, slot: usize, bytes: []const u8) void {
        f.watched[slot].store(@intFromPtr(bytes.ptr), .release);
    }
    fn count(f: *FreeCount, slot: usize) usize {
        return f.frees[slot].load(.acquire);
    }
};

fn pinned(srv: *@import("server.zig").Server, id: []const u8, a: std.mem.Allocator) !*@import("video_jobs_types.zig").Artifact {
    return switch (srv.video_jobs.content(srv.io, a, id, null)) {
        .ok => |file| file.artifact,
        else => error.NotReady,
    };
}

test "video_jobs_test. a pinned download survives delete and stays charged until its final unpin" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var counter: FreeCount = .{};
    var stub: h.Stub = .{ .clip_len = 8 };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    srv.gpa = counter.allocator();
    const id = try create(srv, a);
    h.waitRetained(srv, 1);
    const artifact = try pinned(srv, id, a);
    counter.watch(0, artifact.bytes);
    try t.expectEqual(jobs.Deleted.deleted, srv.video_jobs.remove(srv, id, null));
    try t.expectError(error.NotFound, status(srv, id, a));
    try t.expectEqual(@as(usize, 8), artifact.bytes.len);
    try t.expectEqualStrings("YUV4MPEG", artifact.bytes[0..8]);
    try t.expectEqual(@as(usize, 8), srv.video_jobs.stats(srv.io).bytes);
    try t.expectEqual(@as(usize, 0), counter.count(0));
    srv.video_jobs.unpin(srv, artifact);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
    try t.expectEqual(@as(usize, 1), counter.count(0));
}

test "video_jobs_test. pinned deleted clips keep the store budget: a new clip evicts unpinned LRU data or is refused" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var counter: FreeCount = .{};
    const len = 100;
    var stub: h.Stub = .{ .clip_len = len };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    srv.gpa = counter.allocator();
    srv.video_jobs.limits.bytes = 3 * len;
    var held: [3]*@import("video_jobs_types.zig").Artifact = undefined;
    for (&held, 0..) |*slot, i| { // three clips, each read by a stalled download and then deleted
        const id = try create(srv, a);
        h.waitIdle(srv);
        slot.* = try pinned(srv, id, a);
        counter.watch(i, slot.*.bytes);
        try t.expectEqual(jobs.Deleted.deleted, srv.video_jobs.remove(srv, id, null));
        try t.expectEqual((i + 1) * len, srv.video_jobs.stats(srv.io).bytes);
    }
    const refused = try create(srv, a); // nothing reclaimable: the clip is not retained
    h.waitIdle(srv);
    const job = try status(srv, refused, a);
    try t.expectEqualStrings("failed", job.get("status").?.str().?);
    try t.expectEqualStrings("video_store_full", job.get("error").?.get("code").?.str().?);
    try t.expectEqual(@as(usize, 3 * len), srv.video_jobs.stats(srv.io).bytes);
    for (0..3) |i| try t.expectEqual(@as(usize, 0), counter.count(i));
    srv.video_jobs.unpin(srv, held[0]);
    try t.expectEqual(@as(usize, 2 * len), srv.video_jobs.stats(srv.io).bytes);
    try t.expectEqual(@as(usize, 1), counter.count(0));
    const first = try create(srv, a); // fits in the freed room
    h.waitIdle(srv);
    try t.expectEqualStrings("completed", (try status(srv, first, a)).get("status").?.str().?);
    const first_bytes = try pinned(srv, first, a);
    counter.watch(3, first_bytes.bytes);
    srv.video_jobs.unpin(srv, first_bytes);
    const second = try create(srv, a); // replaces the unpinned LRU clip
    h.waitIdle(srv);
    try t.expectEqualStrings("completed", (try status(srv, second, a)).get("status").?.str().?);
    try t.expectError(error.NotFound, status(srv, first, a));
    try t.expectEqual(@as(usize, 1), counter.count(3));
    try t.expectEqual(@as(usize, 3 * len), srv.video_jobs.stats(srv.io).bytes);
    srv.video_jobs.unpin(srv, held[1]);
    srv.video_jobs.unpin(srv, held[2]);
    try t.expectEqual(@as(usize, len), srv.video_jobs.stats(srv.io).bytes);
    try t.expectEqual(jobs.Deleted.deleted, srv.video_jobs.remove(srv, second, null));
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
    for (0..4) |i| try t.expectEqual(@as(usize, 1), counter.count(i));
}

test "video_jobs_test. the artifact's container chooses its content type" {
    try t.expectEqualStrings("video/x-yuv4mpeg", jobs.contentType("YUV4MPEG2 W64 H64 F24:1"));
    try t.expectEqualStrings("video/webm", jobs.contentType("\x1a\x45\xdf\xa3rest"));
    try t.expectEqualStrings("video/mp4", jobs.contentType("....ftypisom"));
    try t.expectEqualStrings("video/ogg", jobs.contentType("OggS...."));
    try t.expectEqualStrings("video/x-msvideo", jobs.contentType("RIFF....AVI "));
    try t.expectEqualStrings("application/octet-stream", jobs.contentType("plain"));
}

test "video_jobs_test. the store's flags parse with defaults and refuse zero or past their bounds" {
    const cli = @import("cli.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const plain = try cli.parse(a, &.{"m"}, &u);
    try t.expectEqual(@as(u64, 512), plain.video_store_mib);
    try t.expectEqual(@as(u64, 3600), plain.video_ttl_seconds);
    try t.expectEqual(@as(u32, 32), plain.video_max_jobs);
    try t.expectEqual(@as(u32, 4), plain.video_queue_depth);
    const given = try cli.parse(a, &.{ "m", "--video-store-mib", "64", "--video-ttl-seconds", "60", "--video-max-jobs", "4", "--video-queue-depth", "2" }, &u);
    try t.expectEqual(@as(u64, 64), given.video_store_mib);
    try t.expectEqual(@as(u64, 60), given.video_ttl_seconds);
    try t.expectEqual(@as(u32, 4), given.video_max_jobs);
    try t.expectEqual(@as(u32, 2), given.video_queue_depth);
    for ([_][]const u8{ "--video-store-mib", "--video-ttl-seconds", "--video-max-jobs", "--video-queue-depth" }) |flag|
        try t.expectError(error.Usage, cli.parse(a, &.{ "m", flag, "0" }, &u));
}
