//! POST /v1/videos and its job reads, artifact, cancel and delete routes.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const openai = @import("openai.zig");
const pyrepr = @import("pyrepr.zig");
const reply_text = @import("reply_text.zig");
const log = @import("log.zig");
const versions = @import("ids.zig");
const images = @import("images.zig");
const jobs = @import("video_jobs.zig");
const route_mod = @import("video_route.zig");
const gate = @import("request_gate.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

/// The most bytes one prompt may hold.
const max_prompt_bytes = 16 * 1024;
/// The most bytes one encoded first frame may hold.
const max_first_frame = 16 << 20;
/// The defaults a request with no size asks for, clipped to the engine's own bounds.
const default_width: u16 = 1024;
const default_height: u16 = 576;
/// The seed of a request that names none, as on the image route.
const default_seed: u64 = 42;
/// The most runtime LoRAs one request stacks.
const max_loras = 8;

/// The fields this route answers; every other key is refused by name.
const served_fields = [_][]const u8{ "model", "prompt", "negative_prompt", "width", "height", "frames", "fps", "seed", "first_frame", "loras" };
/// Keys with a documented image/video API meaning this slice does not serve.
const named_unsupported = [_][]const u8{ "size", "seconds", "duration", "n", "response_format", "quality", "style", "user" };

pub const Kind = route_mod.Kind;
pub const Node = route_mod.Node;

/// The id and verb behind `/v1/videos/{id}[/content|/cancel]`, or null for an invalid shape.
pub fn path(route: []const u8) ?Node {
    return route_mod.node(route);
}

/// POST /v1/videos/{id}/cancel names one job.
pub fn cancelPath(route: []const u8) ?[]const u8 {
    return route_mod.cancelPath(route);
}

/// Every `/v1/videos` path, including malformed ones that must not reach generic dispatch.
pub fn looksLike(route: []const u8) bool {
    return route_mod.looksLike(route);
}

/// A malformed video path is the same 404 as a missing job, never a fall-through to /v1/models.
pub fn reject(c: *Conn, a: Allocator) void {
    notFound(c, a);
}

/// A confidential server refuses video before admission or body reading; the connection closes.
pub fn refuseConfidential(c: *Conn, a: Allocator) void {
    c.close = true;
    problem(c, a, 403, "permission_error", "confidential", "this server is --confidential and keeps no video jobs");
}

/// A server without video refuses before admission, gate model-kind refusals or body reading.
pub fn refuseNotSupported(c: *Conn, a: Allocator) void {
    c.close = true;
    problem(c, a, 501, "server_error", "video_not_supported", "this server does not serve video generation");
}

/// Accepts every frame; only used to let `VideoInfo.admit` see a real observer.
fn accept(_: *anyopaque, _: api.VideoProgress) bool {
    return true;
}

fn listed(names: []const []const u8, key: []const u8) bool {
    for (names) |name| if (std.mem.eql(u8, name, key)) return true;
    return false;
}

/// POST /v1/videos: the queued job object, or a named refusal before any engine work.
pub fn post(srv: *Server, c: *Conn, a: Allocator, held: *gate.Held) void {
    if (srv.config.confidential) {
        _ = http_body.read(c, a, http_body.limit) catch {};
        return problem(c, a, 403, "permission_error", "confidential", "this server is --confidential and keeps no video jobs");
    }
    const cap = srv.info.video orelse {
        _ = http_body.read(c, a, http_body.limit) catch {};
        return problem(c, a, 501, "server_error", "video_not_supported", "this server does not serve video generation");
    };
    var cx: Cx = .{ .a = a };
    const id = versions.make(a, "videos-", 32) catch return problem(c, a, 503, "server_error", "out_of_memory", "out of memory");
    c.id = id;
    const raw = http_body.readJson(c, &cx) catch |e| return refused(c, a, &cx, id, e);
    const spec = prepare(srv, &cx, cap, raw) catch |e| return refused(c, a, &cx, id, e);
    switch (srv.video_jobs.start(srv, spec, c.key_digest, held, a)) {
        .queued => |job| {
            const body = json.stringify(a, job, .{}) catch return;
            const job_id = job.get("id").?.str().?;
            const location = std.fmt.allocPrint(a, "/v1/videos/{s}", .{job_id}) catch return;
            c.sendJsonWith(202, body, &.{ .{ "Location", location }, .{ "Retry-After", "1" } });
            log.line("videos created={s} prompt={d} frames={d} width={d} height={d}", .{ job_id, spec.prompt.len, spec.frames, spec.width, spec.height });
        },
        .full => |why| problemWithRetry(c, a, 503, "rate_limit_error", "video_queue_full", why),
        .closed => routes.draining(c, false),
        .unavailable => |why| problem(c, a, 503, "server_error", "video_unavailable", why),
    }
}

/// GET /v1/videos/{id}, its artifact, or a 405 for the cancel verb.
pub fn get(srv: *Server, c: *Conn, a: Allocator, node: Node) void {
    switch (node.kind) {
        .status => {
            const job = srv.video_jobs.poll(srv.io, a, node.id, c.key_digest) orelse return notFound(c, a);
            routes.sendValue(c, a, 200, job);
        },
        .content => switch (srv.video_jobs.content(srv.io, a, node.id, c.key_digest)) {
            .ok => |file| {
                defer srv.video_jobs.unpin(srv, file.artifact);
                sendArtifact(c, file.artifact.bytes, file.mime);
            },
            .not_found => notFound(c, a),
            .not_ready => |status| problem(c, a, 409, "invalid_request_error", "video_not_ready", notReadyMessage(a, status)),
        },
        .cancel => problem(c, a, 405, "invalid_request_error", "video_method", "cancel is a POST route"),
    }
}

/// POST /v1/videos/{id}/cancel: the job as it stands; terminal states are idempotent 200s.
pub fn cancel(srv: *Server, c: *Conn, a: Allocator, id: []const u8) void {
    const job = srv.video_jobs.cancel(srv, a, id, c.key_digest) orelse return notFound(c, a);
    routes.sendValue(c, a, 200, job);
}

/// DELETE /v1/videos/{id}: 204 once gone; a running job stops and frees at its end.
pub fn delete(srv: *Server, c: *Conn, a: Allocator, node: Node) void {
    if (node.kind != .status) return problem(c, a, 405, "invalid_request_error", "video_method", "only the job itself can be deleted");
    switch (srv.video_jobs.remove(srv, node.id, c.key_digest)) {
        .deleted => {
            c.startResponse(204, null) catch return;
            c.addHeader("Content-Length", "0") catch return;
            if (c.close) c.addHeader("Connection", "close") catch return;
            c.finish("") catch {};
        },
        .not_found => notFound(c, a),
    }
}

fn notReadyMessage(a: Allocator, status: jobs.Status) []const u8 {
    return std.fmt.allocPrint(a, "the video job is not completed (status {s})", .{@tagName(status)}) catch "the video job is not completed";
}

/// One checked request: exactly what the engine's video host needs.
fn prepare(srv: *Server, cx: *Cx, cap: api.VideoInfo, raw: Value) errors.Refused!jobs.Spec {
    if (raw != .object) return cx.refuse("videos request body must be a JSON object");
    for (raw.object.keys()) |key| {
        if (listed(&served_fields, key)) continue;
        if (std.mem.eql(u8, key, "stream")) return cx.refuse("stream is not supported: SSE video progress is a separate review");
        if (listed(&named_unsupported, key)) return cx.fail(.request, "{s} is not supported: send width, height, frames and fps", .{key});
        return cx.fail(.request, "unknown videos request field: {s}", .{key});
    }
    const model = raw.strField("model") orelse return cx.fail(.request, "model is required: send {s}", .{srv.config.served_name});
    if (!listed(srv.config.model_ids, model))
        return cx.fail(.request, "model {s} is not served here: send {s}", .{ try pyrepr.repr(cx.a, .{ .string = model }), srv.config.served_name });
    const asked = raw.strField("prompt") orelse return cx.refuse("prompt must be a non-empty string");
    if (!std.unicode.utf8ValidateSlice(asked)) return cx.refuse("prompt must be valid UTF-8 text");
    const prompt = reply_text.pyStrip(asked);
    if (prompt.len == 0) return cx.refuse("prompt must be a non-empty string");
    if (prompt.len > max_prompt_bytes) return cx.fail(.request, "prompt must be at most {d} bytes", .{max_prompt_bytes});
    const prompt_ids = try encode(cx, srv, prompt);
    const negative: []const u8 = if (raw.get("negative_prompt")) |v| switch (v) {
        .string => |s| s,
        else => return cx.fail(.request, "negative_prompt must be a string", .{}),
    } else "";
    if (!std.unicode.utf8ValidateSlice(negative)) return cx.refuse("negative_prompt must be valid UTF-8 text");
    const excluded = reply_text.pyStrip(negative);
    if (excluded.len > max_prompt_bytes) return cx.fail(.request, "prompt must be at most {d} bytes", .{max_prompt_bytes});
    const negative_ids = if (excluded.len == 0) &[_]u32{} else try encode(cx, srv, excluded);
    const width = try sideOf(cx, raw, "width", defaultSide(default_width, cap.max_width, cap.side_align));
    const height = try sideOf(cx, raw, "height", defaultSide(default_height, cap.max_height, cap.side_align));
    const frames = if (raw.get("frames")) |v| blk: {
        const n = v.int64() orelse return cx.refuse("frames must be an integer from 1 through 4294967295");
        if (n < 1 or n > std.math.maxInt(u32)) return cx.refuse("frames must be an integer from 1 through 4294967295");
        break :blk @as(u32, @intCast(n));
    } else defaultFrames(cap);
    const fps: f32 = if (raw.get("fps")) |v| blk: {
        const n = v.float64() orelse return cx.refuse("fps must be a number");
        if (!std.math.isFinite(n) or n <= 0 or n > std.math.floatMax(f32)) return cx.refuse("fps must be a finite number above 0");
        break :blk @floatCast(n);
    } else cap.min_fps;
    var seed: u64 = default_seed;
    if (raw.get("seed")) |v| {
        const message = "seed must be an integer from 0 through 18446744073709551615";
        if (v != .int) return cx.refuse(message);
        seed = std.fmt.parseInt(u64, v.int, 10) catch return cx.refuse(message);
    }
    var first_frame: ?[]const u8 = null;
    if (raw.field("first_frame")) |v| {
        if (!cap.image_to_video) return cx.refuse("first_frame is not supported by this video engine");
        const text = v.str() orelse return cx.refuse("first_frame must be a data URL string");
        first_frame = try images.dataBytesOf(cx, text, max_first_frame, "first frame");
    }
    const loras = try lorasOf(cx, cap, raw);
    const spec: jobs.Spec = .{ .prompt = prompt_ids, .negative = negative_ids, .width = width, .height = height, .frames = frames, .fps = fps, .seed = seed, .model = model, .first_frame = first_frame, .loras = loras };
    var observer_ctx: u8 = 0;
    var result: api.VideoResult = .{};
    var clip: std.ArrayList(u8) = .empty;
    const probe: api.VideoRequest = .{
        .prompt = prompt_ids,
        .negative = negative_ids,
        .width = width,
        .height = height,
        .frames = frames,
        .fps = fps,
        .seed = seed,
        .result = &result,
        .clip = &clip,
        .alloc = cx.a,
        .observer = if (cap.progress) .{ .ctx = &observer_ctx, .publish = accept } else null,
        .first_frame = first_frame,
        .loras = loras,
    };
    cap.admit(&probe) catch |e| return refuseAdmit(cx, cap, &probe, e);
    return spec;
}

/// The smallest frame count the engine's lattice admits at or above its minimum.
fn defaultFrames(cap: api.VideoInfo) u32 {
    const lo = @max(cap.min_frames, cap.frame_offset);
    const rem = (lo - cap.frame_offset) % cap.frame_stride;
    const first = @as(u64, lo) + (cap.frame_stride - rem) % cap.frame_stride;
    return if (first > cap.max_frames) cap.max_frames else @intCast(first);
}

/// Largest multiple of `side_align` at or below `min(preferred, max)` (falls back to `side_align`).
fn defaultSide(preferred: u16, max: u16, side_align: u16) u16 {
    const capped = @min(preferred, max);
    if (side_align <= 1) return capped;
    const aligned = (capped / side_align) * side_align;
    return if (aligned > 0) aligned else side_align;
}

fn sideOf(cx: *Cx, raw: Value, name: []const u8, default: u16) errors.Refused!u16 {
    const v = raw.get(name) orelse return default;
    const n = v.int64() orelse return cx.fail(.request, "{s} must be an integer from 0 through 65535", .{name});
    if (n < 0 or n > std.math.maxInt(u16)) return cx.fail(.request, "{s} must be an integer from 0 through 65535", .{name});
    return @intCast(n);
}

/// `loras`: a list of adapter names, or of {"name": ..., "scale": ...} (scale 1 when left out).
fn lorasOf(cx: *Cx, cap: api.VideoInfo, raw: Value) errors.Refused![]const api.LoraPick {
    const v = raw.field("loras") orelse return &.{};
    if (!cap.loras) return cx.refuse("loras is not supported by this video engine");
    const message = "loras must be a list of adapter names or of {\"name\": ..., \"scale\": ...} objects";
    if (v != .array) return cx.refuse(message);
    if (v.array.len > max_loras) return cx.fail(.request, "loras takes at most {d} adapters", .{max_loras});
    const out = try cx.a.alloc(api.LoraPick, v.array.len);
    for (v.array, out) |item, *pick| {
        switch (item) {
            .string => |s| pick.* = .{ .name = s },
            .object => {
                for (item.object.keys()) |key| if (!std.mem.eql(u8, key, "name") and !std.mem.eql(u8, key, "scale"))
                    return cx.fail(.request, "unknown loras field: {s}", .{key});
                const name = item.strField("name") orelse return cx.refuse(message);
                var scale: f32 = 1;
                if (item.field("scale")) |s| {
                    const given = s.float64() orelse return cx.refuse("a lora's scale must be a number");
                    if (!std.math.isFinite(given) or @abs(given) > 16) return cx.refuse("a lora's scale must be a finite number from -16 to 16");
                    scale = @floatCast(given);
                }
                pick.* = .{ .name = name, .scale = scale };
            },
            else => return cx.refuse(message),
        }
        if (pick.name.len == 0 or pick.name.len > 128 or pick.name[0] == '.') return cx.refuse("a lora's name must be a file name in the server's LoRA folder");
        for (pick.name) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '_' or ch == '-'))
            return cx.refuse("a lora's name must be a file name in the server's LoRA folder (letters, digits, '.', '_' and '-')");
    }
    return out;
}

fn encode(cx: *Cx, srv: *Server, text: []const u8) errors.Refused![]const u32 {
    return srv.text.encodePlain(cx.a, text) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Template => cx.other("the tokenizer cannot encode this prompt"),
    };
}

/// P1-1's admission verdict, in the route's own named refusals.
fn refuseAdmit(cx: *Cx, cap: api.VideoInfo, request: *const api.VideoRequest, e: api.VideoError) errors.Refused {
    return switch (e) {
        error.Width => if (cap.side_align > 1)
            cx.fail(.request, "width must be a multiple of {d} from {d} to {d}", .{ cap.side_align, cap.side_align, cap.max_width })
        else
            cx.fail(.request, "width must be from 1 to {d}", .{cap.max_width}),
        error.Height => if (cap.side_align > 1)
            cx.fail(.request, "height must be a multiple of {d} from {d} to {d}", .{ cap.side_align, cap.side_align, cap.max_height })
        else
            cx.fail(.request, "height must be from 1 to {d}", .{cap.max_height}),
        error.FrameCount => cx.fail(.request, "frames must be from {d} to {d} and land every {d} frames after {d}", .{ cap.min_frames, cap.max_frames, cap.frame_stride, cap.frame_offset }),
        error.Fps => cx.fail(.request, "fps must be a finite number from {d} to {d}", .{ cap.min_fps, cap.max_fps }),
        error.PixelFrames => cx.fail(.request, "width x height x frames is past the {d} pixel-frame limit", .{cap.max_pixel_frames}),
        error.PromptTokens => cx.fail(.request, "a prompt of {d} tokens exceeds the maximum allowed length of {d} tokens", .{ request.prompt.len, cap.max_prompt_tokens }),
        error.NegativeTokens => cx.fail(.request, "a prompt of {d} tokens exceeds the maximum allowed length of {d} tokens", .{ request.negative.len, cap.max_negative_tokens }),
        error.Observer => cx.refuse("this video engine does not report frame progress"),
        error.Loras => cx.refuse("loras is not supported by this video engine"),
        error.ImageToVideo => cx.refuse("first_frame is not supported by this video engine"),
        error.Limits => cx.refuse("this video engine's limits are unusable"),
    };
}

fn refused(c: *Conn, a: Allocator, cx: *Cx, id: []const u8, e: errors.Refused) void {
    if (e == error.OutOfMemory) {
        cx.kind = .server;
        cx.message = "out of memory";
    }
    send(c, a, cx, id);
}

/// The API's error shape at the refusal's status, logged first; a capacity refusal also carries Retry-After.
fn send(c: *Conn, a: Allocator, cx: *Cx, id: []const u8) void {
    log.refusedLine(id, cx.message);
    const err = openai.errorBody(a, cx, null) catch return;
    const wrapped = openai.wrapError(a, err) catch return;
    if (cx.kind == .capacity) return routes.sendDraining(c, json.stringify(a, wrapped, .{}) catch return);
    routes.sendValue(c, a, cx.status(), wrapped);
}

fn problem(c: *Conn, a: Allocator, status: u16, kind: []const u8, code: []const u8, message: []const u8) void {
    const body = std.fmt.allocPrint(a, "{{\"error\": {{\"message\": {s}, \"type\": \"{s}\", \"code\": \"{s}\"}}}}", .{ json.quote(a, message, .{}) catch return, kind, code }) catch return;
    c.sendJson(status, body);
}

fn problemWithRetry(c: *Conn, a: Allocator, status: u16, kind: []const u8, code: []const u8, message: []const u8) void {
    const body = std.fmt.allocPrint(a, "{{\"error\": {{\"message\": {s}, \"type\": \"{s}\", \"code\": \"{s}\"}}}}", .{ json.quote(a, message, .{}) catch return, kind, code }) catch return;
    c.sendJsonWith(status, body, &.{.{ "Retry-After", "1" }});
}

fn notFound(c: *Conn, a: Allocator) void {
    problem(c, a, 404, "invalid_request_error", "video_not_found", "video job not found");
}

fn sendArtifact(c: *Conn, bytes: []const u8, mime: []const u8) void {
    c.startResponse(200, null) catch return;
    c.addHeader("Content-Type", mime) catch return;
    var len: [24]u8 = undefined;
    c.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{bytes.len}) catch return) catch return;
    c.addHeader("Cache-Control", "no-store") catch return;
    if (c.close) c.addHeader("Connection", "close") catch return;
    const http09 = std.mem.eql(u8, c.version, "HTTP/0.9");
    if (!http09) c.out.appendSlice(c.gpa, "\r\n") catch return;
    c.writeAll(c.out.items) catch return;
    c.out.clearRetainingCapacity();
    var off: usize = 0;
    while (off < bytes.len) {
        const end = @min(off + 64 * 1024, bytes.len);
        c.writeAll(bytes[off..end]) catch return;
        off = end;
    }
    c.response_complete = true;
}
