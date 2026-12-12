//! Shared fake video engine and socket client for the /v1/videos host tests.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server = @import("server.zig");
const routes = @import("routes.zig");
const Conn = @import("http_conn.zig").Conn;
const jobs = @import("video_jobs.zig");

const t = std.testing;
const gpa = t.allocator;

/// A byte-per-token tokenizer, enough for prompts and ids.
const Text = struct {
    pub fn text(_: *Text) @import("model_text.zig").Text {
        return .{ .ctx = undefined, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource } };
    }
    fn encode(_: *anyopaque, a: std.mem.Allocator, input: []const u8, _: bool) @import("model_text.zig").Error![]u32 {
        const out = try a.alloc(u32, input.len);
        for (input, out) |byte, *id| id.* = byte;
        return out;
    }
    fn decode(_: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        const out = try a.alloc(u8, ids.len);
        for (ids, out) |id, *byte| byte.* = @intCast(id);
        return out;
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(_: *anyopaque, a: std.mem.Allocator, id: u32) std.mem.Allocator.Error![]u8 {
        return std.fmt.allocPrint(a, "{d}", .{id});
    }
    fn vocabSize(_: *anyopaque) u32 {
        return 256;
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, _: std.mem.Allocator, _: json.Value, _: @import("model_text.zig").RenderOptions, _: *[]const u8) @import("model_text.zig").Error!@import("model_text.zig").Rendered {
        return error.Template;
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

pub const host_caps: api.VideoInfo = .{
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

pub const body = "{\"model\":\"m\",\"prompt\":\"waves\",\"width\":64,\"height\":64,\"frames\":4,\"fps\":24}";
pub const create_route = "POST /v1/videos";

pub const Stub = struct {
    caps: ?api.VideoInfo = host_caps,
    clip_len: usize = 32,
    prefix: []const u8 = "YUV4MPEG2",
    reason: api.Reason = .stop,
    message: []const u8 = "",
    gate_frame: u32 = 0,
    register_gate: bool = false,
    drop_early_cancel: bool = false,
    hold_until_cancel: bool = false, // an async engine makes no frame, so stops on no report, until a cancel reaches it
    late: bool = false,
    async: bool = false,
    release: std.atomic.Value(bool) = .init(false),
    cancelled: std.atomic.Value(bool) = .init(false),
    registered: std.atomic.Value(bool) = .init(false),
    calls: std.atomic.Value(u32) = .init(0),
    cancels: std.atomic.Value(u32) = .init(0),
    text: Text = .{},

    pub fn engine(s: *Stub) api.Engine {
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
        _ = s.cancels.fetchAdd(1, .monotonic);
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
        if (s.register_gate) {
            while (!s.release.load(.acquire)) std.Thread.yield() catch {};
            s.registered.store(true, .release);
            if (s.drop_early_cancel) s.cancelled.store(false, .release);
        }
        if (!s.async) return loop(s, id, request, sink);
        const thread = std.Thread.spawn(.{}, loop, .{ s, id, request, sink }) catch return error.Busy;
        thread.detach();
    }
    fn loop(s: *Stub, id: api.Id, request: *const api.VideoRequest, sink: api.Sink) void {
        if (s.hold_until_cancel) while (!s.cancelled.load(.acquire)) std.Thread.yield() catch {};
        var frame: u32 = 0;
        while (frame < request.frames) {
            frame += 1;
            if (!s.late and s.cancelled.load(.acquire)) return finish(s, id, request, sink, .cancelled);
            if (frame == 1) appendClip(s, request) catch {};
            if (!request.report(frame)) return finish(s, id, request, sink, .cancelled);
            if (frame == s.gate_frame) while (!s.release.load(.acquire) and (s.late or !s.cancelled.load(.acquire))) std.Thread.yield() catch {};
            if (!s.late and s.cancelled.load(.acquire)) return finish(s, id, request, sink, .cancelled);
        }
        finish(s, id, request, sink, if (s.late and s.cancelled.load(.acquire)) .stop else s.reason);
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

pub fn defaults() server.Config {
    return .{ .served_name = "m", .model_ids = &.{"m"}, .video_store_mib = 1, .video_ttl_seconds = 3600, .video_max_jobs = 8, .video_queue_depth = 4 };
}

pub fn start(stub: *Stub, config: server.Config) !*server.Server {
    return server.Server.init(gpa, t.io, stub.engine(), stub.text.text(), config, null);
}

pub const TestClock = struct {
    wall_ns: i96,
    mono_ns: i96,
    pub fn wall(ctx: ?*anyopaque, _: std.Io) i96 {
        const self: *TestClock = @ptrCast(@alignCast(ctx.?));
        return self.wall_ns;
    }
    pub fn mono(ctx: ?*anyopaque, _: std.Io) i96 {
        const self: *TestClock = @ptrCast(@alignCast(ctx.?));
        return self.mono_ns;
    }
};

pub fn setClock(srv: *server.Server, clock: *TestClock) void {
    srv.video_jobs.clock = .{ .wall_ctx = clock, .wall_fn = TestClock.wall, .mono_ctx = clock, .mono_fn = TestClock.mono };
}

pub const Reply = struct {
    head: []const u8,
    body: []const u8,

    pub fn code(r: Reply) u16 {
        const space = std.mem.indexOfScalar(u8, r.head, ' ') orelse return 0;
        return std.fmt.parseInt(u16, r.head[space + 1 ..][0..3], 10) catch 0;
    }
    pub fn header(r: Reply, name: []const u8) ?[]const u8 {
        var lines = std.mem.splitSequence(u8, r.head, "\r\n");
        _ = lines.next();
        while (lines.next()) |header_line| {
            const colon = std.mem.indexOfScalar(u8, header_line, ':') orelse continue;
            if (std.ascii.eqlIgnoreCase(header_line[0..colon], name)) return std.mem.trim(u8, header_line[colon + 1 ..], " ");
        }
        return null;
    }
    pub fn value(r: Reply, a: std.mem.Allocator) !json.Value {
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
pub fn ask(srv: *server.Server, key: ?[32]u8, request_line: []const u8, payload: []const u8, a: std.mem.Allocator) !Reply {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest else return askUnix(srv, key, request_line, payload, a);
}

fn askUnix(srv: *server.Server, key: ?[32]u8, request_line: []const u8, payload: []const u8, a: std.mem.Allocator) !Reply {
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

pub fn routeLine(a: std.mem.Allocator, method: []const u8, id: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{s} /v1/videos/{s}{s}", .{ method, id, tail });
}

pub fn idOf(reply: Reply, a: std.mem.Allocator) ![]const u8 {
    return a.dupe(u8, (try reply.value(a)).get("id").?.str().?);
}

pub fn waitFor(srv: *server.Server, key: ?[32]u8, id: []const u8, want: []const u8, frames: u32, a: std.mem.Allocator) !void {
    for (0..400) |_| {
        const reply = try ask(srv, key, try routeLine(a, "GET", id, ""), "", a);
        const job = try reply.value(a);
        if (std.mem.eql(u8, job.get("status").?.str().?, want) and (job.get("progress_frames").?.int64() orelse 0) >= frames) return;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
    return error.Timeout;
}

pub fn refusal(reply: Reply, want: []const u8, a: std.mem.Allocator) !void {
    const err = (try reply.value(a)).get("error").?;
    const got = err.get("message").?.str().?;
    if (std.mem.indexOf(u8, got, want) == null) {
        std.debug.print("refusal want={s} got={s}\n", .{ want, got });
        return error.TestUnexpectedResult;
    }
}

pub fn spec(prompt: []const u32) jobs.Spec {
    return .{ .prompt = prompt, .model = "m", .width = 64, .height = 64, .frames = 4, .fps = 24, .seed = 1 };
}

pub fn waitIdle(srv: *server.Server) void {
    for (0..400) |_| {
        if (srv.video_jobs.stats(srv.io).active == 0) return;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
}

pub fn waitRetained(srv: *server.Server, n: usize) void {
    for (0..400) |_| {
        if (srv.video_jobs.stats(srv.io).retained >= n) return;
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
    }
}
