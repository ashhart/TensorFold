//! POST /v1/images/generations and /v1/images/edits capability checks: supports_cfg refusal and edits parsing.
const std = @import("std");
const platform = @import("sys");
const api = @import("engine_api");
const server = @import("root.zig");
const errors = @import("errors.zig");
const images = @import("images_generations.zig");
const routes = @import("routes.zig");
const Conn = @import("http_conn.zig").Conn;
const Bytes = @import("test_text_bytes.zig").Bytes;

const t = std.testing;
const gpa = t.allocator;

const png_bytes = "\x89PNG\r\n\x1a\n";
const id46_caps: api.ImageInfo = .{
    .max_side = 1536,
    .max_pixels = 1572864,
    .max_steps = 50,
    .max_prompt_tokens = 2048,
    .default_steps = 12,
    .default_guidance = 1.0,
    .supports_cfg = false,
    .edits = true,
};
const qi_caps: api.ImageInfo = .{
    .max_side = 1536,
    .max_pixels = 1572864,
    .max_steps = 50,
    .max_prompt_tokens = 1024,
    .default_steps = 25,
    .default_guidance = 5.0,
    .supports_cfg = true,
    .edits = false,
};

const EditStub = struct {
    caps: api.ImageInfo,
    calls: usize = 0,
    last_refs: usize = 0,
    last_guidance: f32 = 0,

    fn engine(s: *EditStub) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .submit_image = image } };
    }
    fn cast(ctx: *anyopaque) *EditStub {
        return @ptrCast(@alignCast(ctx));
    }
    fn info(ctx: *anyopaque) api.Info {
        return .{ .name = "diffusion-stub", .text_generation = false, .image = cast(ctx).caps };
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
    fn image(ctx: *anyopaque, id: api.Id, r: *const api.ImageRequest, sink: api.Sink) api.ImageSubmitError!void {
        const s = cast(ctx);
        s.calls += 1;
        s.last_refs = r.reference_images.len;
        s.last_guidance = r.guidance;
        r.png.appendSlice(r.alloc, png_bytes) catch return error.InvalidRequest;
        r.result.* = .{ .bytes = r.png.items.len, .reason = .stop };
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop, .message = "" } });
    }
};

fn captureReply(ctx: *anyopaque, data: []const u8) error{Closed}!void {
    const wire: *std.ArrayList(u8) = @ptrCast(@alignCast(ctx));
    wire.appendSlice(gpa, data) catch return error.Closed;
}

fn dispatch(stub: *EditStub, route: []const u8, content_type: []const u8, body: []const u8) ![]u8 {
    var pair: [2]platform.posix.socket_t = undefined;
    if (@import("builtin").os.tag == .windows) {
        try platform.posix.socketpair(&pair);
    } else if (platform.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) {
        return error.SocketPair;
    }
    defer _ = platform.posix.system.close(pair[0]);
    defer _ = platform.posix.system.close(pair[1]);
    var text: Bytes = .{};
    const srv = try server.Server.init(gpa, t.io, stub.engine(), text.text(), .{ .served_name = "test-model", .model_ids = &.{"test-model"} }, null);
    defer srv.deinit();

    const input = try std.fmt.allocPrint(
        gpa,
        "{s} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ route, content_type, body.len, body },
    );
    var conn: Conn = .{ .fd = pair[1], .peer = "test", .buf = input, .end = input.len, .gpa = gpa };
    defer conn.deinit();
    conn.timeouts = .{ .idle_ms = 2000, .read_ms = 2000, .write_ms = 2000 };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    if (try conn.readRequest(a, false) != .ready) return error.BadRequest;
    var wire: std.ArrayList(u8) = .empty;
    errdefer wire.deinit(gpa);
    conn.write_hooks = .{ .ctx = &wire, .write = captureReply };
    routes.dispatch(srv, &conn, a);
    return wire.toOwnedSlice(gpa);
}

test "images cfg capability: rejects f64 guidance slightly above 1.0 before narrowing" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    try t.expectEqual(@as(f32, 1.0), try images.parseGuidance(&cx, id46_caps, 1.0));
    try t.expectError(error.Refused, images.parseGuidance(&cx, id46_caps, 1.0 + 1e-12));
    try t.expectError(error.Refused, images.parseGuidance(&cx, id46_caps, 5.0));
    try t.expectEqual(@as(f32, 5.0), try images.parseGuidance(&cx, qi_caps, 5.0));
    try images.checkNegative(&cx, id46_caps, "");
    try t.expectError(error.Refused, images.checkNegative(&cx, id46_caps, "blurry"));
    try images.checkNegative(&cx, qi_caps, "blurry");
}

test "images edits and generations HTTP: Ideogram refuses CFG, Qwen refuses edits" {
    var id_stub: EditStub = .{ .caps = id46_caps };
    const r1 = try dispatch(&id_stub, "POST /v1/images/generations", "application/json", "{\"prompt\":\"cat\",\"guidance\":5}");
    defer gpa.free(r1);
    try t.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 400 "));
    try t.expectEqual(@as(usize, 0), id_stub.calls);

    const r2 = try dispatch(&id_stub, "POST /v1/images/generations", "application/json", "{\"prompt\":\"cat\",\"negative_prompt\":\"blurry\"}");
    defer gpa.free(r2);
    try t.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 400 "));
    try t.expectEqual(@as(usize, 0), id_stub.calls);

    const r3 = try dispatch(&id_stub, "POST /v1/images/edits", "application/json", "{\"prompt\":\"make red\",\"image\":\"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC\",\"size\":\"512x512\",\"guidance\":1,\"negative_prompt\":\"  \"}");
    defer gpa.free(r3);
    try t.expect(std.mem.startsWith(u8, r3, "HTTP/1.1 200 "));
    try t.expectEqual(@as(usize, 1), id_stub.calls);
    try t.expectEqual(@as(usize, 1), id_stub.last_refs);

    const r4 = try dispatch(&id_stub, "POST /v1/images/edits", "application/json", "{\"prompt\":\"make red\",\"image\":\"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC\",\"guidance\":1.0000000001}");
    defer gpa.free(r4);
    try t.expect(std.mem.startsWith(u8, r4, "HTTP/1.1 400 "));
    try t.expectEqual(@as(usize, 1), id_stub.calls);

    // Multipart edit with duplicate prompt field is refused with HTTP 400
    const mp_dup = "--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na\r\n--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nb\r\n--b\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\n\r\n\x89PNG\r\n\x1a\n\r\n--b--\r\n";
    const r5 = try dispatch(&id_stub, "POST /v1/images/edits", "multipart/form-data; boundary=b", mp_dup);
    defer gpa.free(r5);
    try t.expect(std.mem.startsWith(u8, r5, "HTTP/1.1 400 "));
    try t.expectEqual(@as(usize, 1), id_stub.calls);

    var qi_stub: EditStub = .{ .caps = qi_caps };
    const r6 = try dispatch(&qi_stub, "POST /v1/images/edits", "application/json", "{\"prompt\":\"make red\",\"image\":\"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC\"}");
    defer gpa.free(r6);
    try t.expect(std.mem.startsWith(u8, r6, "HTTP/1.1 400 "));
    try t.expectEqual(@as(usize, 0), qi_stub.calls);
}

test "images edits: malformed references return 400 before engine work and a later edit succeeds" {
    var stub: EditStub = .{ .caps = id46_caps };
    for ([_][]const u8{ "bm90IGFuIGltYWdl", "iVBORw0KGgo=", "R0lGODlh", "/9j/" }) |bad| {
        const body = try std.fmt.allocPrint(gpa, "{{\"prompt\":\"red\",\"image\":\"{s}\"}}", .{bad});
        defer gpa.free(body);
        const reply = try dispatch(&stub, "POST /v1/images/edits", "application/json", body);
        defer gpa.free(reply);
        try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 400 "));
        try t.expectEqual(@as(usize, 0), stub.calls);
    }
    const reply = try dispatch(&stub, "POST /v1/images/edits", "application/json", "{\"prompt\":\"red\",\"image\":\"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC\"}");
    defer gpa.free(reply);
    try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 200 "));
    try t.expectEqual(@as(usize, 1), stub.calls);
}

test "images edits: reference decode allocation failures remain HTTP 500" {
    const b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC";
    var bytes: [69]u8 = undefined;
    try std.base64.standard.Decoder.decode(&bytes, b64);
    const edits = @import("images_edits.zig");
    var counting = t.FailingAllocator.init(gpa, .{});
    var counted: errors.Cx = .{ .a = counting.allocator() };
    try edits.validateReferences(t.io, &counted, &.{&bytes});
    try t.expect(counting.alloc_index > 0);
    for (0..counting.alloc_index) |fail_index| {
        var failing = t.FailingAllocator.init(gpa, .{ .fail_index = fail_index });
        var cx: errors.Cx = .{ .a = failing.allocator() };
        const outcome = edits.validateReferences(t.io, &cx, &.{&bytes});
        try t.expect(failing.has_induced_failure);
        var conn = try Conn.init(gpa, -1, "test");
        defer conn.deinit();
        conn.version = "HTTP/1.1";
        var wire: std.ArrayList(u8) = .empty;
        defer wire.deinit(gpa);
        conn.write_hooks = .{ .ctx = &wire, .write = captureReply };
        var reply_arena = std.heap.ArenaAllocator.init(gpa);
        defer reply_arena.deinit();
        if (outcome) |_| return error.ExpectedAllocationFailure else |e| images.refused(&conn, reply_arena.allocator(), &cx, "images-test", e);
        try t.expectEqualStrings("HTTP/1.1 500 ", wire.items[0..@min(13, wire.items.len)]);
        try t.expectError(error.OutOfMemory, outcome);
    }
    var stub: EditStub = .{ .caps = id46_caps };
    const reply = try dispatch(&stub, "POST /v1/images/edits", "application/json", "{\"prompt\":\"red\",\"image\":\"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC\"}");
    defer gpa.free(reply);
    try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 200 "));
    try t.expectEqual(@as(usize, 1), stub.calls);
}

test "images edits: CMYK JPEG is HTTP 400 before engine submission" {
    const raw = try std.Io.Dir.cwd().readFileAlloc(t.io, "zig/tests/fixtures/picture/edges.json", gpa, .limited(4 << 20));
    defer gpa.free(raw);
    const fixture = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer fixture.deinit();
    for (fixture.value.object.get("cases").?.array.items) |entry| {
        if (!std.mem.eql(u8, entry.object.get("name").?.string, "jpeg_cmyk")) continue;
        const body = try std.fmt.allocPrint(gpa, "{{\"prompt\":\"red\",\"image\":\"{s}\"}}", .{entry.object.get("b64").?.string});
        defer gpa.free(body);
        var stub: EditStub = .{ .caps = id46_caps };
        const reply = try dispatch(&stub, "POST /v1/images/edits", "application/json", body);
        defer gpa.free(reply);
        try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 400 "));
        try t.expectEqual(@as(usize, 0), stub.calls);
        return;
    }
    return error.MissingCmykFixture;
}
