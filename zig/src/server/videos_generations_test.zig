//! Async /v1/videos over the real dispatcher: lifecycle, queue, cancellation and strict routing.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const scope = @import("auth_scope.zig");
const route_mod = @import("video_route.zig");
const h = @import("videos_generations_harness.zig");

const t = std.testing;
const gpa = t.allocator;

const ImageOnly = struct {
    fn engine(s: *ImageOnly) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .text_generation = false, .image = .{ .max_side = 1024, .max_pixels = 1048576, .max_steps = 50, .max_prompt_tokens = 1024 } };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const ReadoutOnly = struct {
    fn engine(s: *ReadoutOnly) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .text_generation = false, .readouts = .{ .max_rows = 8, .max_questions = 1, .max_options = 1 } };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

test "videos_generations_test. lifecycle: queued, running, completed content, delete" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .gate_frame = 1 };
    defer stub.release.store(true, .release);
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const created = try h.ask(srv, null, h.create_route, h.body, a);
    try t.expectEqual(@as(u16, 202), created.code());
    try t.expectEqualStrings("queued", (try created.value(a)).get("status").?.str().?);
    const id = try h.idOf(created, a);
    try t.expect(created.header("Location") != null);
    try h.waitFor(srv, null, id, "in_progress", 1, a);
    const early = try h.ask(srv, null, try h.routeLine(a, "GET", id, "/content"), "", a);
    try t.expectEqual(@as(u16, 409), early.code());
    try h.refusal(early, "not completed", a);
    stub.release.store(true, .release);
    try h.waitFor(srv, null, id, "completed", 4, a);
    const done = try h.ask(srv, null, try h.routeLine(a, "GET", id, ""), "", a);
    const job = try done.value(a);
    try t.expectEqual(@as(i64, 100), job.get("progress").?.int64().?);
    try t.expect(job.get("completed_at").? != .null and job.get("expires_at").? != .null);
    const content = try h.ask(srv, null, try h.routeLine(a, "GET", id, "/content"), "", a);
    try t.expectEqual(@as(u16, 200), content.code());
    try t.expectEqualStrings("video/x-yuv4mpeg", content.header("Content-Type").?);
    try t.expectEqualStrings("YUV4MPEG2", content.body[0..9]);
    try t.expectEqual(@as(usize, 32), content.body.len);
    try t.expectEqual(@as(u16, 204), (try h.ask(srv, null, try h.routeLine(a, "DELETE", id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try h.ask(srv, null, try h.routeLine(a, "GET", id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try h.ask(srv, null, try h.routeLine(a, "GET", id, "/content"), "", a)).code());
    const stats = srv.video_jobs.stats(srv.io);
    try t.expectEqual(@as(usize, 0), stats.bytes);
    try t.expectEqual(@as(usize, 0), stats.active);
}

test "videos_generations_test. a queued job cancels before submit_video, a running one cooperatively" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .gate_frame = 2 };
    defer stub.release.store(true, .release);
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    srv.video_jobs.limits.queue_depth = 2;
    const first = try h.ask(srv, null, h.create_route, h.body, a);
    const first_id = try h.idOf(first, a);
    try h.waitFor(srv, null, first_id, "in_progress", 1, a);
    const second = try h.ask(srv, null, h.create_route, h.body, a);
    try t.expectEqual(@as(u16, 202), second.code());
    const second_id = try h.idOf(second, a);
    try h.waitFor(srv, null, second_id, "queued", 0, a);
    const cancelled = try h.ask(srv, null, try h.routeLine(a, "POST", second_id, "/cancel"), "", a);
    try t.expectEqual(@as(u16, 200), cancelled.code());
    try t.expectEqualStrings("cancelled", (try cancelled.value(a)).get("status").?.str().?);
    try t.expectEqual(@as(u32, 1), stub.calls.load(.acquire));
    try t.expectEqual(@as(u16, 409), (try h.ask(srv, null, try h.routeLine(a, "GET", second_id, "/content"), "", a)).code());
    try t.expectEqual(@as(u16, 204), (try h.ask(srv, null, try h.routeLine(a, "DELETE", second_id, ""), "", a)).code());
    stub.release.store(true, .release);
    try h.waitFor(srv, null, first_id, "completed", 4, a);
    try t.expectEqual(@as(u16, 204), (try h.ask(srv, null, try h.routeLine(a, "DELETE", first_id, ""), "", a)).code());
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
}

test "videos_generations_test. repeated complete-then-DELETE cycles leave no charged bytes when the reply returns" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{};
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    for (0..64) |_| {
        const id = try h.idOf(try h.ask(srv, null, h.create_route, h.body, a), a);
        try h.waitFor(srv, null, id, "completed", 4, a);
        try t.expectEqual(@as(u16, 204), (try h.ask(srv, null, try h.routeLine(a, "DELETE", id, ""), "", a)).code());
        const stats = srv.video_jobs.stats(srv.io);
        try t.expectEqual(@as(usize, 0), stats.bytes);
        try t.expectEqual(@as(usize, 0), stats.retained);
    }
}

test "videos_generations_test. cancelling a running clip discards its partial bytes and is idempotent" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .gate_frame = 2 };
    defer stub.release.store(true, .release);
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const created = try h.ask(srv, null, h.create_route, h.body, a);
    const id = try h.idOf(created, a);
    try h.waitFor(srv, null, id, "in_progress", 1, a);
    const cancelled = try h.ask(srv, null, try h.routeLine(a, "POST", id, "/cancel"), "", a);
    try t.expectEqual(@as(u16, 200), cancelled.code());
    try t.expectEqualStrings("cancelled", (try cancelled.value(a)).get("status").?.str().?);
    try t.expectEqual(@as(u16, 409), (try h.ask(srv, null, try h.routeLine(a, "GET", id, "/content"), "", a)).code());
    const again = try h.ask(srv, null, try h.routeLine(a, "POST", id, "/cancel"), "", a);
    try t.expectEqual(@as(u16, 200), again.code());
    try t.expectEqualStrings("cancelled", (try again.value(a)).get("status").?.str().?);
    try t.expectEqual(@as(usize, 0), srv.video_jobs.stats(srv.io).bytes);
    try t.expectEqual(@as(u16, 204), (try h.ask(srv, null, try h.routeLine(a, "DELETE", id, ""), "", a)).code());
}

test "videos_generations_test. a full queue is 503 with Retry-After" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .gate_frame = 2 };
    defer stub.release.store(true, .release);
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    srv.video_jobs.limits.queue_depth = 1;
    const held = try h.ask(srv, null, h.create_route, h.body, a);
    try t.expectEqual(@as(u16, 202), held.code());
    const held_id = try h.idOf(held, a);
    try h.waitFor(srv, null, held_id, "in_progress", 1, a);
    const refused = try h.ask(srv, null, h.create_route, h.body, a);
    try t.expectEqual(@as(u16, 503), refused.code());
    try t.expectEqualStrings("1", refused.header("Retry-After").?);
    const err = (try refused.value(a)).get("error").?;
    try t.expectEqualStrings("video_queue_full", err.get("code").?.str().?);
    stub.release.store(true, .release);
    try h.waitFor(srv, null, held_id, "completed", 4, a);
    try t.expectEqual(@as(u16, 204), (try h.ask(srv, null, try h.routeLine(a, "DELETE", held_id, ""), "", a)).code());
}

test "videos_generations_test. a job belongs to its key: another key sees 404 on every verb" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{};
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    var key_a: [32]u8 = undefined;
    var key_b: [32]u8 = undefined;
    @memset(&key_a, 1);
    @memset(&key_b, 2);
    const created = try h.ask(srv, key_a, h.create_route, h.body, a);
    const id = try h.idOf(created, a);
    try t.expectEqual(@as(u16, 200), (try h.ask(srv, key_a, try h.routeLine(a, "GET", id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try h.ask(srv, key_b, try h.routeLine(a, "GET", id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try h.ask(srv, key_b, try h.routeLine(a, "GET", id, "/content"), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try h.ask(srv, key_b, try h.routeLine(a, "POST", id, "/cancel"), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try h.ask(srv, key_b, try h.routeLine(a, "DELETE", id, ""), "", a)).code());
    const anon = try h.ask(srv, null, h.create_route, h.body, a);
    const anon_id = try h.idOf(anon, a);
    try t.expectEqual(@as(u16, 404), (try h.ask(srv, key_a, try h.routeLine(a, "GET", anon_id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 200), (try h.ask(srv, null, try h.routeLine(a, "GET", anon_id, ""), "", a)).code());
}

test "videos_generations_test. the inference scope reaches only the five exact video shapes" {
    const inference: scope.Scopes = .{ .inference = true };
    const reading: scope.Scopes = .{ .read = true };
    const id = "video_0123456789abcdef0123456789abcdef";
    try t.expect(scope.allows(inference, "POST", "/v1/videos"));
    try t.expect(scope.allows(inference, "GET", "/v1/videos/" ++ id));
    try t.expect(scope.allows(inference, "GET", "/v1/videos/" ++ id ++ "/content"));
    try t.expect(scope.allows(inference, "POST", "/v1/videos/" ++ id ++ "/cancel"));
    try t.expect(scope.allows(inference, "DELETE", "/v1/videos/" ++ id));
    try t.expect(scope.allows(scope.full, "DELETE", "/v1/videos/" ++ id));
    try t.expect(!scope.allows(reading, "POST", "/v1/videos"));
    try t.expect(!scope.allows(reading, "GET", "/v1/videos/" ++ id));
    try t.expect(!scope.allows(inference, "PUT", "/v1/videos/" ++ id));
    try t.expect(!scope.allows(inference, "DELETE", "/v1/chat/completions"));
    for ([_][]const u8{ "/v1/videos/x/models", "/v1/videos/a/b/c", "/v1/videos/../models", "/v1/videos/video_zz" }) |path|
        try t.expect(!scope.allows(inference, "GET", path));
    for ([_][]const u8{ "/v1/videos/", "/v1/videos/" ++ id ++ "/", "/v1/videos/" ++ id ++ "/content/", "/v1/videos/" ++ id ++ "/cancel/" }) |path| {
        try t.expect(!scope.allows(inference, "GET", path));
        try t.expect(!scope.allows(inference, "POST", path));
        try t.expect(!scope.allows(inference, "DELETE", path));
    }
}

test "videos_generations_test. malformed video shapes never fall through to models or chat" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{};
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    for ([_][]const u8{ "GET /v1/videos/x/models", "GET /v1/videos/a/b/c", "GET /v1/videos/../models", "GET /v1/videos/video_zz", "GET /v1/videos/", "GET /v1/videos/video_0123456789abcdef0123456789abcdef/", "GET /v1/videos/video_0123456789abcdef0123456789abcdef/content/" }) |line| {
        const reply = try h.ask(srv, null, line, "", a);
        try t.expectEqual(@as(u16, 404), reply.code());
        try t.expect(std.mem.indexOf(u8, reply.body, "video_not_found") != null);
    }
    const slash_cancel = try h.ask(srv, null, "POST /v1/videos/video_0123456789abcdef0123456789abcdef/cancel/", "", a);
    try t.expectEqual(@as(u16, 404), slash_cancel.code());
    const slash_create = try h.ask(srv, null, "POST /v1/videos/", h.body, a);
    try t.expectEqual(@as(u16, 404), slash_create.code());
    const post = try h.ask(srv, null, "POST /v1/videos/video_0123456789abcdef0123456789abcdef/models", "{}", a);
    try t.expectEqual(@as(u16, 404), post.code());
    const del = try h.ask(srv, null, "DELETE /v1/videos/video_0123456789abcdef0123456789abcdef/content", "", a);
    try t.expectEqual(@as(u16, 405), del.code());
}

test "videos_generations_test. strict refusals name the field, the nested field and the capability" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{};
    const srv = try h.start(&stub, h.defaults());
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
        .{ .body = "{\"model\":\"m\",\"prompt\":\"x\",\"loras\":[{\"name\":\"a\",\"scale\":1,\"nope\":true}]}", .want = "loras is not supported" },
    };
    for (cases) |case| {
        const reply = try h.ask(srv, null, h.create_route, case.body, a);
        try t.expectEqual(@as(u16, 400), reply.code());
        try h.refusal(reply, case.want, a);
    }
    var lora: h.Stub = .{ .caps = blk: {
        var c = h.host_caps;
        c.loras = true;
        break :blk c;
    } };
    const lora_srv = try h.start(&lora, h.defaults());
    defer lora_srv.deinit();
    const nested = try h.ask(lora_srv, null, h.create_route, "{\"model\":\"m\",\"prompt\":\"x\",\"loras\":[{\"name\":\"a\",\"scale\":1,\"nope\":true}]}", a);
    try t.expectEqual(@as(u16, 400), nested.code());
    try h.refusal(nested, "unknown loras field: nope", a);
    var plain: h.Stub = .{ .caps = null };
    const text_only = try h.start(&plain, h.defaults());
    defer text_only.deinit();
    const no_video = try h.ask(text_only, null, h.create_route, h.body, a);
    try t.expectEqual(@as(u16, 501), no_video.code());
    try t.expectEqualStrings("video_not_supported", (try no_video.value(a)).get("error").?.get("code").?.str().?);
}

test "videos_generations_test. an image-only engine still refuses video with video_not_supported" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{};
    const cfg = h.defaults();
    var image: ImageOnly = .{};
    const srv = try @import("root.zig").Server.init(gpa, t.io, image.engine(), stub.text.text(), cfg, null);
    defer srv.deinit();
    const reply = try h.ask(srv, null, h.create_route, h.body, a);
    try t.expectEqual(@as(u16, 501), reply.code());
    try t.expectEqualStrings("video_not_supported", (try reply.value(a)).get("error").?.get("code").?.str().?);
}

test "videos_generations_test. confidential refuses before store entry, admission, idle wake or engine call" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{};
    var cfg = h.defaults();
    cfg.confidential = true;
    const srv = try h.start(&stub, cfg);
    defer srv.deinit();
    var manager: @import("idle_unload.zig").Manager = .{
        .gpa = gpa,
        .io = t.io,
        .args = .{},
        .re = undefined,
        .dir = "private-model",
        .model_type = "private-family",
        .idle_s = 60,
        .parked = true,
        .state = .unloaded,
        .last_activity_ns = 77,
    };
    srv.idle_manager = &manager;
    defer srv.idle_manager = null;
    const reply = try h.ask(srv, null, h.create_route, h.body, a);
    try t.expectEqual(@as(u16, 403), reply.code());
    try t.expectEqualStrings("confidential", (try reply.value(a)).get("error").?.get("code").?.str().?);
    try t.expectEqual(@as(u32, 0), stub.calls.load(.acquire));
    try t.expectEqual(@as(u32, 0), srv.generating.load(.acquire));
    try t.expectEqual(@import("idle_unload.zig").State.unloaded, manager.state);
    try t.expectEqual(@as(u32, 0), manager.active);
    try t.expectEqual(@as(i64, 77), manager.last_activity_ns);
    const stats = srv.video_jobs.stats(srv.io);
    try t.expectEqual(@as(usize, 0), stats.active);
    try t.expectEqual(@as(usize, 0), stats.retained);
}

test "videos_generations_test. a readout-only non-video engine returns 501 before the gate's 400" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{};
    var readout: ReadoutOnly = .{};
    const srv = try @import("server.zig").Server.init(gpa, t.io, readout.engine(), stub.text.text(), h.defaults(), null);
    defer srv.deinit();
    const reply = try h.ask(srv, null, h.create_route, h.body, a);
    try t.expectEqual(@as(u16, 501), reply.code());
    try t.expectEqualStrings("video_not_supported", (try reply.value(a)).get("error").?.get("code").?.str().?);
    try t.expectEqual(@as(u32, 0), srv.generating.load(.acquire));
}

test "videos_generations_test. deleting a running job hides it at once and frees it at its end" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .gate_frame = 2 };
    defer stub.release.store(true, .release);
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const created = try h.ask(srv, null, h.create_route, h.body, a);
    const id = try h.idOf(created, a);
    try h.waitFor(srv, null, id, "in_progress", 1, a);
    try t.expectEqual(@as(u16, 204), (try h.ask(srv, null, try h.routeLine(a, "DELETE", id, ""), "", a)).code());
    try t.expectEqual(@as(u16, 404), (try h.ask(srv, null, try h.routeLine(a, "GET", id, ""), "", a)).code());
    stub.release.store(true, .release);
    h.waitIdle(srv);
    const stats = srv.video_jobs.stats(srv.io);
    try t.expectEqual(@as(usize, 0), stats.active);
    try t.expectEqual(@as(usize, 0), stats.bytes);
}

test "videos_generations_test. side_align refuses unaligned width and height at HTTP admission" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .caps = blk: {
        var c = h.host_caps;
        c.max_width = 1280;
        c.max_height = 768;
        c.side_align = 32;
        break :blk c;
    } };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const bad_w = try h.ask(srv, null, h.create_route, "{\"model\":\"m\",\"prompt\":\"x\",\"width\":500,\"height\":288,\"frames\":9,\"fps\":24}", a);
    try t.expectEqual(@as(u16, 400), bad_w.code());
    try h.refusal(bad_w, "width must be a multiple of 32 from 32 to 1280", a);
    const bad_h = try h.ask(srv, null, h.create_route, "{\"model\":\"m\",\"prompt\":\"x\",\"width\":512,\"height\":300,\"frames\":9,\"fps\":24}", a);
    try t.expectEqual(@as(u16, 400), bad_h.code());
    try h.refusal(bad_h, "height must be a multiple of 32 from 32 to 768", a);
    const ok = try h.ask(srv, null, h.create_route, "{\"model\":\"m\",\"prompt\":\"x\",\"width\":512,\"height\":288,\"frames\":9,\"fps\":24}", a);
    try t.expectEqual(@as(u16, 202), ok.code());
    h.waitIdle(srv);
}

test "videos_generations_test. /v1/models surfaces video side_align and bounds in capabilities.limits.video" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: h.Stub = .{ .caps = .{
        .max_width = 1280,
        .max_height = 768,
        .side_align = 32,
        .min_frames = 9,
        .max_frames = 257,
        .frame_stride = 8,
        .frame_offset = 1,
        .min_fps = 1.0,
        .max_fps = 60.0,
        .max_pixel_frames = 1280 * 768 * 257,
        .max_prompt_tokens = 1023,
        .max_negative_tokens = 0,
    } };
    const srv = try h.start(&stub, h.defaults());
    defer srv.deinit();
    const reply = try h.ask(srv, null, "GET /v1/models", "", a);
    try t.expectEqual(@as(u16, 200), reply.code());
    const entry = (try reply.value(a)).get("data").?.array[0];
    const video = entry.get("capabilities").?.get("limits").?.get("video").?;
    try t.expectEqual(@as(i64, 32), video.get("side_align").?.int64().?);
    try t.expectEqual(@as(i64, 1280), video.get("max_width").?.int64().?);
    try t.expectEqual(@as(i64, 768), video.get("max_height").?.int64().?);
    try t.expectEqual(@as(i64, 9), video.get("min_frames").?.int64().?);
    try t.expectEqual(@as(i64, 257), video.get("max_frames").?.int64().?);
    try t.expectEqual(@as(i64, 8), video.get("frame_stride").?.int64().?);
    try t.expectEqual(@as(i64, 1), video.get("frame_offset").?.int64().?);
    try t.expectEqual(@as(i64, 1023), video.get("max_prompt_tokens").?.int64().?);
    try t.expectEqual(@as(i64, 0), video.get("max_negative_tokens").?.int64().?);
    try t.expect(!video.get("image_to_video").?.bool);

    var plain: h.Stub = .{ .caps = null };
    const text_only = try h.start(&plain, h.defaults());
    defer text_only.deinit();
    const plain_reply = try h.ask(text_only, null, "GET /v1/models", "", a);
    try t.expectEqual(@as(u16, 200), plain_reply.code());
    const plain_limits = (try plain_reply.value(a)).get("data").?.array[0].get("capabilities").?.get("limits").?;
    try t.expect(plain_limits.get("video") == null);
}
