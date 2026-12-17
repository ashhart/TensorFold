//! POST /v1/images/generations and /v1/images/edits capability checks: supports_cfg refusal and edits parsing.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const errors = @import("errors.zig");
const images = @import("images_generations.zig");
const routes = @import("routes.zig");
const Conn = @import("http_conn.zig").Conn;
const Bytes = @import("speech_stream_test.zig").Bytes;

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

fn writeAll(fd: std.c.fd_t, data: []const u8) !void {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = std.c.write(fd, data.ptr + sent, data.len - sent);
        if (n <= 0) return error.WriteFailed;
        sent += @intCast(n);
    }
}

fn dispatch(stub: *EditStub, route: []const u8, content_type: []const u8, body: []const u8) ![]u8 {
    var pair: [2]std.c.fd_t = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
    defer _ = std.c.close(pair[0]);
    var text: Bytes = .{};
    const srv = server.Server.init(gpa, t.io, stub.engine(), text.text(), .{ .served_name = "test-model", .model_ids = &.{"test-model"} }, null) catch |e| {
        _ = std.c.close(pair[1]);
        return e;
    };
    defer srv.deinit();

    const Worker = struct {
        fn run(s: *server.Server, fd: std.c.fd_t) void {
            defer _ = std.c.close(fd);
            var conn = Conn.init(gpa, fd, "test") catch return;
            defer conn.deinit();
            var arena = std.heap.ArenaAllocator.init(gpa);
            defer arena.deinit();
            conn.timeouts = .{ .idle_ms = 2000, .read_ms = 2000, .write_ms = 2000 };
            const got = conn.readRequest(arena.allocator(), false) catch return;
            if (got == .ready) routes.dispatch(s, &conn, arena.allocator());
            if (conn.close) _ = std.c.shutdown(fd, 1);
        }
    };
    const th = try std.Thread.spawn(.{}, Worker.run, .{ srv, pair[1] });
    defer th.join();

    var head: [256]u8 = undefined;
    try writeAll(pair[0], try std.fmt.bufPrint(&head, "{s} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n\r\n", .{ route, content_type, body.len }));
    try writeAll(pair[0], body);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.read(pair[0], &buf, buf.len);
        if (n <= 0) break;
        try out.appendSlice(gpa, buf[0..@intCast(n)]);
    }
    return out.toOwnedSlice(gpa);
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

    const r3 = try dispatch(&id_stub, "POST /v1/images/edits", "application/json", "{\"prompt\":\"make red\",\"image\":\"iVBORw0KGgo=\",\"size\":\"512x512\",\"guidance\":1,\"negative_prompt\":\"  \"}");
    defer gpa.free(r3);
    try t.expect(std.mem.startsWith(u8, r3, "HTTP/1.1 200 "));
    try t.expectEqual(@as(usize, 1), id_stub.calls);
    try t.expectEqual(@as(usize, 1), id_stub.last_refs);

    const r4 = try dispatch(&id_stub, "POST /v1/images/edits", "application/json", "{\"prompt\":\"make red\",\"image\":\"iVBORw0KGgo=\",\"guidance\":1.0000000001}");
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
    const r6 = try dispatch(&qi_stub, "POST /v1/images/edits", "application/json", "{\"prompt\":\"make red\",\"image\":\"iVBORw0KGgo=\"}");
    defer gpa.free(r6);
    try t.expect(std.mem.startsWith(u8, r6, "HTTP/1.1 400 "));
    try t.expectEqual(@as(usize, 0), qi_stub.calls);
}
