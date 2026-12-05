//! Async /v1/videos over Unix socket pairs: lifecycle, queue, cancellation, TTL, eviction and ownership.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server = @import("root.zig");
const routes = @import("routes.zig");
const scope = @import("auth_scope.zig");
const Conn = @import("http_conn.zig").Conn;
const Bytes = @import("speech_stream_test.zig").Bytes;

const t = std.testing;
const gpa = t.allocator;
const create_route = "POST /v1/videos";

/// The host's stated bounds, wide enough that only the route's checks and the budget bind.
const host_caps: api.VideoInfo = .{
    .max_width = 2048,
    .max_height = 2048,
    .min_frames = 1,
    .max_frames = 64,
    .frame_stride = 1,
    .frame_offset = 0,
    .min_fps = 1,
    .max_fps = 60,
    .max_pixel_frames = 2048 * 2048 * 64,
    .max_prompt_tokens = 4096,
    .max_negative_tokens = 4096,
    .progress = true,
};

const body = "{\"model\":\"m\",\"prompt\":\"waves\",\"width\":64,\"height\":64,\"frames\":4,\"fps\":24}";

/// A fake video engine: appends a fixed clip, reports each frame, and can hold inside one.
const Stub = struct {
    caps: ?api.VideoInfo = host_caps,
    clip_len: usize = 32,
    prefix: []const u8 = "YUV4MPEG2",
    reason: api.Reason = .stop,
    message: []const u8 = "",
    gate_frame: u32 = 0,
    release: std.atomic.Value(bool) = .init(false),
    cancelled: std.atomic.Value(bool) = .init(false),
    calls: std.atomic.Value(u32) = .init(0),
    text: Bytes = .{},

    fn engine(s: *Stub) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .submit_video = video } };
    }
    fn cast(ctx: *anyopaque) *Stub {
        return @ptrCast(@alignCast(ctx));
    }
    fn info(ctx: *anyopaque) api.Info {
        return .{ .text_generation = false, .video = cast(ctx).caps };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }
    fn cancel(ctx: *anyopaque, _: api.Id) void {
        const s = cast(ctx);
        s.cancelled.store(true, .release);
        s.release.store(true, .release);
    }
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn video(ctx: *anyopaque, id: api.Id, request: *const api.VideoRequest, sink: api.Sink) api.VideoSubmitError!void {
        const s = cast(ctx);
        _ = s.calls.fetchAdd(1, .monotonic);
        var frame: u32 = 0;
        while (frame < request.frames) {
            frame += 1;
            if (s.cancelled.load(.acquire)) return finish(s, id, request, sink, .cancelled);
            if (frame == 1) appendClip(s, request) catch {};
            if (!request.report(frame)) return finish(s, id, request, sink, .cancelled);
            if (frame == s.gate_frame) while (!s.release.load(.acquire) and !s.cancelled.load(.acquire)) std.Thread.yield() catch {};
            if (s.cancelled.load(.acquire)) return finish(s, id, request, sink, .cancelled);
        }
        finish(s, id, request, sink, s.reason);
    }
    fn appendClip(s: *Stub, request: *const api.VideoRequest) !void {
        const prefix = s.prefix[0..@min(s.prefix.len, s.clip_len)];
        try request.clip.appendSlice(request.alloc, prefix);
        var left = s.clip_len - prefix.len;
        while (left > 0) : (left -= 1) try request.clip.append(request.alloc, 'x');
    }
    fn finish(s: *Stub, id: api.Id, request: *const api.VideoRequest, sink: api.Sink, reason: api.Reason) void {
        request.result.* = .{ .bytes = request.clip.items.len, .frames = request.frames, .reason = reason };
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = reason, .message = s.message } });
    }
};

fn start(stub: *Stub, config: server.Config) !*server.Server {
    return server.Server.init(gpa, t.io, stub.engine(), stub.text.text(), config, null);
}

fn defaults() server.Config {
    return .{ .served_name = "m", .model_ids = &.{"m"}, .video_store_mib = 1, .video_ttl_seconds = 3600, .video_max_jobs = 8, .video_queue_depth = 4 };
}

/// A controllable clock: tests move it to expire finished jobs.
const TestClock = struct {
    ns: i96,
    fn now(ctx: ?*anyopaque, _: std.Io) i96 {
        const self: *TestClock = @ptrCast(@alignCast(ctx.?));
        return self.ns;
    }
};

const Reply = struct {
    head: []const u8,
    body: []const u8,

    fn code(r: Reply) u16 {
        const space = std.mem.indexOfScalar(u8, r.head, ' ') orelse return 0;
        return std.fmt.parseInt(u16, r.head[space + 1 ..][0..3], 10) catch 0;
    }
    fn header(r: Reply, name: []const u8) ?[]const u8 {
        var lines = std.mem.splitSequence(u8, r.head, "\r\n");
        _ = lines.next();
        while (lines.next()) |header_line| {
            const colon = std.mem.indexOfScalar(u8, header_line, ':') orelse continue;
            if (std.ascii.eqlIgnoreCase(header_line[0..colon], name)) return std.mem.trim(u8, header_line[colon + 1 ..], " ");
        }
        return null;
    }
    fn value(r: Reply, a: std.mem.Allocator) !json.Value {
        return (try json.parse(a, r.body)).ok;
    }
};

fn writeAll(fd: std.c.fd_t, data: []const u8) !void {
    const flags: u32 = if (@hasDecl(std.posix.MSG, "NOSIGNAL")) std.posix.MSG.NOSIGNAL else 0;
    var sent: usize = 0;
    while (sent < data.len) {
        const n = std.c.send(fd, data[sent..].ptr, data.len - sent, flags);
        if (n <= 0) return error.Closed;
        sent += @intCast(n);
    }
}

/// One request through the real dispatcher, its whole reply copied into `a`.
fn ask(srv: *server.Server, key: ?[32]u8, request_line: []const u8, payload: []const u8, a: std.mem.Allocator) !Reply {
    var pair: [2]std.c.fd_t = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
    defer _ = std.c.close(pair[0]);
    const tv: std.c.timeval = .{ .sec = 10, .usec = 0 };
    _ = std.c.setsockopt(pair[0], std.c.SOL.SOCKET, std.c.SO.SNDTIMEO, &tv, @sizeOf(std.c.timeval));
    var head_buf: [256]u8 = undefined;
    try writeAll(pair[0], try std.fmt.bufPrint(&head_buf, "{s} HTTP/1.1\r\nHost: t\r\nContent-Length: {d}\r\n\r\n", .{ request_line, payload.len }));
    try writeAll(pair[0], payload);
    var conn = try Conn.init(gpa, pair[1], "test");
    defer conn.deinit();
    conn.timeouts = .{ .idle_ms = 2000, .read_ms = 2000, .write_ms = 2000 };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const outcome = conn.readRequest(arena.allocator(), false) catch return error.Read;
    if (outcome == .ready) {
        conn.key_digest = key;
        conn.auth_enabled = key != null;
        routes.dispatch(srv, &conn, arena.allocator());
    }
    _ = std.c.close(pair[1]);
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(gpa);
    while (true) {
        var fds = [_]std.posix.pollfd{.{ .fd = pair[0], .events = std.posix.POLL.IN, .revents = 0 }};
        if (try std.posix.poll(&fds, 2000) == 0) break;
        var buf: [8192]u8 = undefined;
        const n = std.posix.read(pair[0], &buf) catch 0;
        if (n == 0) break;
        try got.appendSlice(gpa, buf[0..n]);
    }
    const split = std.mem.indexOf(u8, got.items, "\r\n\r\n") orelse return error.NoHead;
    return .{ .head = try a.dupe(u8, got.items[0..split]), .body = try a.dupe(u8, got.items[split + 4 ..]) };
}

fn routeLine(a: std.mem.Allocator, method: []const u8, id: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{s} /v1/videos/{s}{s}", .{ method, id, tail });
}

fn idOf(reply: Reply, a: std.mem.Allocator) ![]const u8 {
    return a.dupe(u8, (try reply.value(a)).get("id").?.str().?);
}

/// Polls the job until its status (and completed frame count) is reached.
fn waitFor(srv: *server.Server, key: ?[32]u8, id: []const u8, want: []const u8, frames: u32, a: std.mem.Allocator) !void {
    for (0..400) |_| {
        const reply = try ask(srv, key, try routeLine(a, "GET", id, ""), "", a);
        const job = try reply.value(a);
        if (std.mem.eql(u8, job.get("status").?.str().?, want) and (job.get("progress_frames").?.int64() orelse 0) >= frames) return;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    return error.Timeout;
}

fn refusal(reply: Reply, want: []const u8, a: std.mem.Allocator) !void {
    const err = (try reply.value(a)).get("error").?;
    const got = err.get("message").?.str().?;
    if (std.mem.indexOf(u8, got, want) == null) {
        std.debug.print("refusal want={s} got={s}\n", .{ want, got });
        return error.TestUnexpectedResult;
    }
}

test "videos_generations_test. lifecycle: queued, running, completed content, delete" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .gate_frame = 1 };
    defer stub.release.store(true, .release);
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    const created = try ask(srv, null, create_route, body, a);
    try t.expectEqual(@as(u16, 202), created.code());
    try t.expectEqualStrings("queued", (try created.value(a)).get("status").?.str().?);
    const id = try idOf(created, a);
    try t.expect(created.header("Location") != null);
    try waitFor(srv, null, id, "in_progress", 1, a);
    const early = try ask(srv, null, try routeLine(a, "GET", id, "/content"), "", a);
    try t.expectEqual(@as(u16, 409), early.code());
    try refusal(early, "not completed", a);
    stub.release.store(true, .release);
    try waitFor(srv, null, id, "completed", 4, a);
    const done = try ask(srv, null, try routeLine(a, "GET", id, ""), "", a);
    const job = try done.value(a);
    try t.expectEqual(@as(i64, 100), job.get("progress").?.int64().?);
    try t.expect(job.get("completed_at").? != .null and job.get("expires_at").? != .null);
    const content = try ask(srv, null, try routeLine(a, "GET", id, "/content"), "", a);
    try t.expectEqual(@as(u16, 200), content.code());
    try t.expectEqualStrings("video/x-yuv4mpeg", content.header("Content-Type").?);
    try t.expectEqualStrings("YUV4MPEG2", content.body[0..9]);
    try t.expectEqual(@as(usize, 32), content.body.len);
    const gone = try ask(srv, null, try routeLine(a, "DELETE", id, ""), "", a);
    try t.expectEqual(@as(u16, 204), gone.code());
    try t.expectEqual(@as(u16, 404), (try ask(srv, null, try routeLine(a, "GET", id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try ask(srv, null, try routeLine(a, "GET", id, "/content"), "", a)).code());
    const stats = srv.video_jobs.stats(srv.io);
    try t.expectEqual(@as(usize, 0), stats.bytes);
    try t.expectEqual(@as(usize, 0), stats.active);
}

test "videos_generations_test. a queued job cancels before submit_video, a running one cooperatively" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .gate_frame = 2 };
    defer stub.release.store(true, .release);
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    srv.video_jobs.limits.queue_depth = 2;
    const first = try ask(srv, null, create_route, body, a);
    const first_id = try idOf(first, a);
    try waitFor(srv, null, first_id, "in_progress", 1, a);
    const second = try ask(srv, null, create_route, body, a);
    try t.expectEqual(@as(u16, 202), second.code());
    const second_id = try idOf(second, a);
    try waitFor(srv, null, second_id, "queued", 0, a);
    const cancelled = try ask(srv, null, try routeLine(a, "POST", second_id, "/cancel"), "", a);
    try t.expectEqual(@as(u16, 200), cancelled.code());
    try t.expectEqualStrings("cancelled", (try cancelled.value(a)).get("status").?.str().?);
    try t.expectEqual(@as(u32, 1), stub.calls.load(.acquire));
    try t.expectEqual(@as(u16, 409), (try ask(srv, null, try routeLine(a, "GET", second_id, "/content"), "", a)).code());
    try t.expectEqual(@as(u16, 204), (try ask(srv, null, try routeLine(a, "DELETE", second_id, ""), "", a)).code());
    stub.release.store(true, .release);
    try waitFor(srv, null, first_id, "completed", 4, a);
    try t.expectEqual(@as(u16, 204), (try ask(srv, null, try routeLine(a, "DELETE", first_id, ""), "", a)).code());
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

test "videos_generations_test. cancelling a running clip discards its partial bytes" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .gate_frame = 2 };
    defer stub.release.store(true, .release);
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    const created = try ask(srv, null, create_route, body, a);
    const id = try idOf(created, a);
    try waitFor(srv, null, id, "in_progress", 1, a);
    const cancelled = try ask(srv, null, try routeLine(a, "POST", id, "/cancel"), "", a);
    try t.expectEqual(@as(u16, 200), cancelled.code());
    try t.expectEqualStrings("cancelled", (try cancelled.value(a)).get("status").?.str().?);
    try t.expectEqual(@as(u16, 409), (try ask(srv, null, try routeLine(a, "GET", id, "/content"), "", a)).code());
    const again = try ask(srv, null, try routeLine(a, "POST", id, "/cancel"), "", a);
    try t.expectEqual(@as(u16, 200), again.code());
    try t.expectEqualStrings("cancelled", (try again.value(a)).get("status").?.str().?);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
    try t.expectEqual(@as(u16, 204), (try ask(srv, null, try routeLine(a, "DELETE", id, ""), "", a)).code());
}

test "videos_generations_test. a full queue is 503 with Retry-After" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .gate_frame = 2 };
    defer stub.release.store(true, .release);
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    srv.video_jobs.limits.queue_depth = 1;
    const held = try ask(srv, null, create_route, body, a);
    try t.expectEqual(@as(u16, 202), held.code());
    const held_id = try idOf(held, a);
    try waitFor(srv, null, held_id, "in_progress", 1, a);
    const refused = try ask(srv, null, create_route, body, a);
    try t.expectEqual(@as(u16, 503), refused.code());
    try t.expectEqualStrings("1", refused.header("Retry-After").?);
    const err = (try refused.value(a)).get("error").?;
    try t.expectEqualStrings("video_queue_full", err.get("code").?.str().?);
    stub.release.store(true, .release);
    try waitFor(srv, null, held_id, "completed", 4, a);
    try t.expectEqual(@as(u16, 204), (try ask(srv, null, try routeLine(a, "DELETE", held_id, ""), "", a)).code());
}

test "videos_generations_test. the byte budget and TTL free the oldest finished jobs" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .clip_len = 1000 };
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    var clock: TestClock = .{ .ns = 1000 * std.time.ns_per_s };
    srv.video_jobs.clock = .{ .ctx = &clock, .now_fn = TestClock.now };
    srv.video_jobs.limits.bytes = 2500;
    srv.video_jobs.limits.max_retained = 10;
    srv.video_jobs.limits.ttl_ns = 10 * std.time.ns_per_s;
    var ids: [3][]const u8 = undefined;
    for (&ids) |*id| {
        const created = try ask(srv, null, create_route, body, a);
        id.* = try idOf(created, a);
        try waitFor(srv, null, id.*, "completed", 4, a);
    }
    try t.expectEqual(@as(usize, 2000), srv.video_jobs.stats(srv.io).bytes);
    try t.expectEqual(@as(u16, 404), (try ask(srv, null, try routeLine(a, "GET", ids[0], ""), "", a)).code());
    try t.expectEqual(@as(u16, 200), (try ask(srv, null, try routeLine(a, "GET", ids[1], ""), "", a)).code());
    clock.ns += 11 * std.time.ns_per_s;
    try t.expectEqual(@as(u16, 404), (try ask(srv, null, try routeLine(a, "GET", ids[1], ""), "", a)).code());
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

test "videos_generations_test. max retained jobs evicts the oldest finished one" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .clip_len = 8 };
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    srv.video_jobs.limits.max_retained = 2;
    var ids: [3][]const u8 = undefined;
    for (&ids) |*id| {
        const created = try ask(srv, null, create_route, body, a);
        id.* = try idOf(created, a);
        try waitFor(srv, null, id.*, "completed", 4, a);
    }
    try t.expectEqual(@as(usize, 2), srv.video_jobs.stats(srv.io).retained);
    try t.expectEqual(@as(u16, 404), (try ask(srv, null, try routeLine(a, "GET", ids[0], ""), "", a)).code());
    try t.expectEqual(@as(u16, 200), (try ask(srv, null, try routeLine(a, "GET", ids[2], ""), "", a)).code());
}

test "videos_generations_test. one artifact past the whole budget fails without retained bytes" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .clip_len = 1000 };
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    srv.video_jobs.limits.bytes = 500;
    const created = try ask(srv, null, create_route, body, a);
    const id = try idOf(created, a);
    try waitFor(srv, null, id, "failed", 4, a);
    try refusal(try ask(srv, null, try routeLine(a, "GET", id, ""), "", a), "larger than the video store budget", a);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
    try t.expectEqual(@as(u16, 409), (try ask(srv, null, try routeLine(a, "GET", id, "/content"), "", a)).code());
    try t.expectEqual(@as(u16, 204), (try ask(srv, null, try routeLine(a, "DELETE", id, ""), "", a)).code());
}

test "videos_generations_test. a job belongs to its key: another key sees 404 on every verb" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{};
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    var key_a: [32]u8 = undefined;
    var key_b: [32]u8 = undefined;
    @memset(&key_a, 1);
    @memset(&key_b, 2);
    const created = try ask(srv, key_a, create_route, body, a);
    const id = try idOf(created, a);
    try t.expectEqual(@as(u16, 200), (try ask(srv, key_a, try routeLine(a, "GET", id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try ask(srv, key_b, try routeLine(a, "GET", id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try ask(srv, key_b, try routeLine(a, "GET", id, "/content"), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try ask(srv, key_b, try routeLine(a, "POST", id, "/cancel"), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try ask(srv, key_b, try routeLine(a, "DELETE", id, ""), "", a)).code());
    const anon = try ask(srv, null, create_route, body, a);
    const anon_id = try idOf(anon, a);
    try t.expectEqual(@as(u16, 404), (try ask(srv, key_a, try routeLine(a, "GET", anon_id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 200), (try ask(srv, null, try routeLine(a, "GET", anon_id, ""), "", a)).code());
}

test "videos_generations_test. the store's flags parse with defaults and refuse values past their bounds" {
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
    for ([_][]const u8{ "--video-store-mib", "--video-ttl-seconds", "--video-max-jobs", "--video-queue-depth" }) |flag| {
        const bad = if (std.mem.eql(u8, flag, "--video-store-mib")) "-1" else "0";
        try t.expectError(error.Usage, cli.parse(a, &.{ "m", flag, bad }, &u));
    }
}

test "videos_generations_test. the artifact's container chooses its content type" {
    const jobs = @import("video_jobs.zig");
    try t.expectEqualStrings("video/x-yuv4mpeg", jobs.contentType("YUV4MPEG2 W64 H64 F24:1"));
    try t.expectEqualStrings("video/webm", jobs.contentType("\x1a\x45\xdf\xa3rest"));
    try t.expectEqualStrings("video/mp4", jobs.contentType("....ftypisom"));
    try t.expectEqualStrings("video/ogg", jobs.contentType("OggS...."));
    try t.expectEqualStrings("video/x-msvideo", jobs.contentType("RIFF....AVI "));
    try t.expectEqualStrings("application/octet-stream", jobs.contentType("plain"));
}

test "videos_generations_test. the inference scope reaches every video verb, read does not" {
    const inference: scope.Scopes = .{ .inference = true };
    const reading: scope.Scopes = .{ .read = true };
    try t.expect(scope.allows(inference, "POST", "/v1/videos"));
    try t.expect(scope.allows(inference, "GET", "/v1/videos/video_1"));
    try t.expect(scope.allows(inference, "GET", "/v1/videos/video_1/content"));
    try t.expect(scope.allows(inference, "POST", "/v1/videos/video_1/cancel"));
    try t.expect(scope.allows(inference, "DELETE", "/v1/videos/video_1"));
    try t.expect(scope.allows(scope.full, "DELETE", "/v1/videos/video_1"));
    try t.expect(!scope.allows(reading, "POST", "/v1/videos"));
    try t.expect(!scope.allows(reading, "GET", "/v1/videos/video_1"));
    try t.expect(!scope.allows(inference, "PUT", "/v1/videos/video_1"));
    try t.expect(!scope.allows(inference, "DELETE", "/v1/chat/completions"));
}

test "videos_generations_test. strict refusals name the field and the capability" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{};
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    const cases = [_]struct { body: []const u8, want: []const u8 }{
        .{ .body = "{\"model\":\"m\",\"prompt\":\"x\",\"top_p\":1}", .want = "unknown videos request field: top_p" },
        .{ .body = "{\"model\":\"m\",\"prompt\":\"x\",\"stream\":true}", .want = "stream is not supported" },
        .{ .body = "{\"model\":\"m\",\"prompt\":\"x\",\"seconds\":4}", .want = "seconds is not supported" },
        .{ .body = "{\"model\":\"m\",\"prompt\":\"x\",\"width\":0}", .want = "width must be from 1 to 2048" },
        .{ .body = "{\"model\":\"m\",\"prompt\":\"x\",\"frames\":65}", .want = "frames must be from 1 to 64" },
        .{ .body = "{\"model\":\"m\",\"prompt\":\"x\",\"fps\":0}", .want = "fps must be a finite number above 0" },
        .{ .body = "{\"model\":\"m\",\"prompt\":\"\"}", .want = "prompt must be a non-empty string" },
        .{ .body = "{\"model\":\"n\",\"prompt\":\"x\"}", .want = "model 'n' is not served here" },
        .{ .body = "{\"model\":\"m\",\"prompt\":\"x\",\"first_frame\":\"data:image/png;base64,AA==\"}", .want = "first_frame is not supported" },
        .{ .body = "{\"model\":\"m\",\"prompt\":\"x\",\"loras\":[\"default\"]}", .want = "loras is not supported" },
    };
    for (cases) |case| {
        const reply = try ask(srv, null, create_route, case.body, a);
        try t.expectEqual(@as(u16, 400), reply.code());
        try refusal(reply, case.want, a);
    }
    var plain: Stub = .{ .caps = null };
    const text_only = try start(&plain, defaults());
    defer text_only.deinit();
    const no_video = try ask(text_only, null, create_route, body, a);
    try t.expectEqual(@as(u16, 501), no_video.code());
    try t.expectEqualStrings("video_not_supported", (try no_video.value(a)).get("error").?.get("code").?.str().?);
}

test "videos_generations_test. deleting a running job hides it at once and frees it at its end" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .gate_frame = 2 };
    defer stub.release.store(true, .release);
    const srv = try start(&stub, defaults());
    defer srv.deinit();
    const created = try ask(srv, null, create_route, body, a);
    const id = try idOf(created, a);
    try waitFor(srv, null, id, "in_progress", 1, a);
    try t.expectEqual(@as(u16, 204), (try ask(srv, null, try routeLine(a, "DELETE", id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try ask(srv, null, try routeLine(a, "GET", id, ""), "", a)).code());
    stub.release.store(true, .release);
    for (0..200) |_| {
        if (srv.video_jobs.stats(srv.io).active == 0) break;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    const stats = srv.video_jobs.stats(srv.io);
    try t.expectEqual(@as(usize, 0), stats.active);
    try t.expectEqual(@as(usize, 0), stats.bytes);
}
