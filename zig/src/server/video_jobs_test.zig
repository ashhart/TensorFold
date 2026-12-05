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
    const first = try create(srv, a);
    h.waitRetained(srv, 1);
    const first_job = try status(srv, first, a);
    try t.expectEqualStrings("completed", first_job.get("status").?.str().?);
    try t.expectEqual(@as(usize, 1), srv.video_jobs.stats(srv.io).retained);
    stub.gate_frame = 2;
    const running = try create(srv, a);
    var reached = false;
    for (0..200) |_| {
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
    var stub: h.Stub = .{ .register_gate = true, .drop_early_cancel = true, .async = true };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const id = try create(srv, a);
    for (0..200) |_| {
        if (stub.calls.load(.acquire) > 0) break;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    const job = srv.video_jobs.cancel(srv, a, id, null) orelse return error.NotFound;
    try t.expectEqualStrings("cancelled", job.get("status").?.str().?);
    try t.expect(stub.cancels.load(.acquire) >= 2);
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
    for (0..200) |_| {
        if (srv.video_jobs.stats(srv.io).running != 0) break;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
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
    for (0..200) |_| {
        if (srv.video_jobs.stats(srv.io).running != 0) break;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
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
    for (0..200) |_| {
        if (stub.calls.load(.acquire) > 0) break;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    const job = srv.video_jobs.cancel(srv, a, id, null) orelse return error.NotFound;
    try t.expectEqualStrings("cancelled", job.get("status").?.str().?);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

test "video_jobs_test. a pinned download survives delete and frees only when unpinned" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .clip_len = 8 };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const id = try create(srv, a);
    h.waitRetained(srv, 1);
    const got = srv.video_jobs.content(srv.io, a, id, null);
    const artifact = switch (got) {
        .ok => |file| file.artifact,
        else => return error.NotReady,
    };
    try t.expectEqual(jobs.Deleted.deleted, srv.video_jobs.remove(srv, id, null));
    try t.expectEqual(@as(usize, 8), artifact.bytes.len);
    try t.expectEqualStrings("YUV4MPEG", artifact.bytes[0..8]);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
    srv.video_jobs.unpin(srv, artifact);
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
