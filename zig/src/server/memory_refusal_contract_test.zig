//! Fail-closed HTTP 500/503 JSON refusal contracts for chat, responses, embeddings and switch routes.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const http = @import("http_conn.zig");
const routes = @import("routes.zig");
const sw = @import("model_switch.zig");
const wait = @import("wait_reason.zig");
const Server = @import("server.zig").Server;
const model_text = @import("model_text.zig");
const ByteText = @import("embedding_protocol_test.zig").ByteText;

const ChatText = struct {
    fn model() model_text.Text {
        return .{ .ctx = undefined, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocab, .eos_ids = eos, .render = render, .template_source = source } };
    }
    fn encode(_: *anyopaque, a: std.mem.Allocator, input: []const u8, _: bool) model_text.Error![]u32 {
        const ids = try a.alloc(u32, input.len);
        for (ids, input) |*id, b| id.* = b;
        return ids;
    }
    fn decode(_: *anyopaque, a: std.mem.Allocator, _: []const u32) ![]u8 {
        return a.dupe(u8, "");
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(_: *anyopaque, a: std.mem.Allocator, _: u32) ![]u8 {
        return a.dupe(u8, "");
    }
    fn vocab(_: *anyopaque) u32 {
        return 256;
    }
    fn eos(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, a: std.mem.Allocator, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        return .{ .text = try a.dupe(u8, "hi") };
    }
    fn source(_: *anyopaque) []const u8 {
        return "{{ messages }}";
    }
};
const t = std.testing;

const Wire = struct {
    a: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

const PressureEngine = struct {
    embeddings: bool = false,
    fn engine(p: *PressureEngine) api.Engine {
        return .{ .ctx = p, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(ptr: *anyopaque) api.Info {
        const p: *PressureEngine = @ptrCast(@alignCast(ptr));
        if (p.embeddings) return .{
            .text_generation = false,
            .context_window = 64,
            .embeddings = .{ .dimensions = 4, .vocabulary = 256, .max_batch_tokens = 32, .max_inputs = 8 },
        };
        return .{ .text_generation = true, .context_window = 64 };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.MemoryPressure;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

fn makeServer(p: *PressureEngine) !*Server {
    return Server.init(t.allocator, t.io, p.engine(), if (p.embeddings) ByteText.model() else ChatText.model(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
}

fn dispatchOnce(srv: *Server, path: []const u8, body: []const u8, req_alloc: std.mem.Allocator, out_alloc: std.mem.Allocator) !struct { status: u16, head: []const u8, body: []const u8, complete: bool, close: bool } {
    var wire: Wire = .{ .a = out_alloc };
    var conn = try http.Conn.init(out_alloc, -1, "127.0.0.1");
    defer conn.deinit();
    conn.write_hooks = .{ .ctx = &wire, .write = Wire.write };
    conn.method = "POST";
    conn.path = path;
    conn.version = "HTTP/1.1";
    conn.close = false;
    conn.quiet_log = true;
    var len_buf: [24]u8 = undefined;
    var headers = [_]http.Header{
        .{ .name = "Host", .value = "localhost" },
        .{ .name = "Content-Type", .value = "application/json" },
        .{ .name = "Content-Length", .value = try std.fmt.bufPrint(&len_buf, "{d}", .{body.len}) },
    };
    conn.headers = &headers;
    @memcpy(conn.buf[0..body.len], body);
    conn.end = body.len;
    srv.dispatch(&conn, req_alloc);
    const raw = wire.bytes.items;
    const split = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingResponse;
    const code = try std.fmt.parseInt(u16, raw[9..12], 10);
    return .{ .status = code, .head = raw[0..split], .body = raw[split + 4 ..], .complete = conn.response_complete, .close = conn.close };
}

fn expectOomJson(a: std.mem.Allocator, body: []const u8) !void {
    const parsed = try json.parse(a, body);
    const root = switch (parsed) {
        .ok => |v| v,
        .err => return error.InvalidJson,
    };
    const err = root.get("error") orelse return error.MissingError;
    try t.expectEqualStrings("out of memory", err.strField("message").?);
    try t.expectEqualStrings("server_error", err.strField("type").?);
    try t.expectEqualStrings("out_of_memory", err.strField("code").?);
}

test "memory refusal contract: /v1/chat/completions, /v1/responses and /v1/embeddings return 500 JSON on OOM" {
    var gen_p: PressureEngine = .{ .embeddings = false };
    const gen_srv = try makeServer(&gen_p);
    defer gen_srv.deinit();
    var emb_p: PressureEngine = .{ .embeddings = true };
    const emb_srv = try makeServer(&emb_p);
    defer emb_srv.deinit();

    const cases = [_]struct { srv: *Server, path: []const u8, body: []const u8 }{
        .{ .srv = gen_srv, .path = "/v1/chat/completions", .body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
        .{ .srv = gen_srv, .path = "/v1/responses", .body = "{\"model\":\"m\",\"input\":\"hi\"}" },
        .{ .srv = emb_srv, .path = "/v1/embeddings", .body = "{\"model\":\"m\",\"input\":\"hi\"}" },
    };

    for (cases) |c| {
        for ([_]usize{ 0, 1, 3, 6 }) |fail_at| {
            var out_arena = std.heap.ArenaAllocator.init(t.allocator);
            defer out_arena.deinit();
            var req_arena = std.heap.ArenaAllocator.init(t.allocator);
            defer req_arena.deinit();
            var failing = t.FailingAllocator.init(req_arena.allocator(), .{ .fail_index = fail_at });
            const res = try dispatchOnce(c.srv, c.path, c.body, failing.allocator(), out_arena.allocator());
            try t.expect(failing.has_induced_failure);
            try t.expect(res.complete);
            try t.expect(res.close);
            try t.expectEqual(@as(u16, 500), res.status);
            try expectOomJson(out_arena.allocator(), res.body);
        }
    }
}

test "memory refusal contract: /v1/chat/completions, /v1/responses and /v1/embeddings return 503 memory_pressure" {
    var gen_p: PressureEngine = .{ .embeddings = false };
    const gen_srv = try makeServer(&gen_p);
    defer gen_srv.deinit();
    var emb_p: PressureEngine = .{ .embeddings = true };
    const emb_srv = try makeServer(&emb_p);
    defer emb_srv.deinit();

    const cases = [_]struct { srv: *Server, path: []const u8, body: []const u8 }{
        .{ .srv = gen_srv, .path = "/v1/chat/completions", .body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" },
        .{ .srv = gen_srv, .path = "/v1/responses", .body = "{\"model\":\"m\",\"input\":\"hi\"}" },
        .{ .srv = emb_srv, .path = "/v1/embeddings", .body = "{\"model\":\"m\",\"input\":\"hi\"}" },
    };

    for (cases) |c| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const res = try dispatchOnce(c.srv, c.path, c.body, a, a);
        try t.expect(res.complete);
        try t.expectEqual(@as(u16, 503), res.status);
        const parsed = (try json.parse(a, res.body)).ok;
        const err = parsed.get("error").?;
        try t.expectEqualStrings(wait.memory_pressure, err.strField("code").?);
    }

    // Fallback helper emits zero-allocation 503 + Retry-After for memory_pressure and 500 for other OOM refusals.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var wire: Wire = .{ .a = a };
    var conn = try http.Conn.init(a, -1, "127.0.0.1");
    defer conn.deinit();
    conn.write_hooks = .{ .ctx = &wire, .write = Wire.write };
    conn.version = "HTTP/1.1";
    conn.quiet_log = true;
    const cx_p: errors.Cx = .{ .a = a, .kind = .capacity, .code = wait.memory_pressure };
    routes.sendRefusalFallback(&conn, &cx_p);
    try t.expect(conn.response_complete and conn.close);
    try t.expect(std.mem.startsWith(u8, wire.bytes.items, "HTTP/1.1 503 "));
    try t.expect(std.mem.indexOf(u8, wire.bytes.items, "Retry-After: 30\r\n") != null);
    try t.expect(std.mem.indexOf(u8, wire.bytes.items, "\"code\":\"memory_pressure\"") != null);
}

test "memory refusal contract: POST /v1/switch and routes.sendValue fail closed with 500 JSON on OOM" {
    var h: @import("idle_unload_test.zig").Harness = .{};
    defer h.deinit();
    try h.setup(3600);
    const srv = h.srv.?;
    var state: sw.Switch = .{ .re = h.reopen() };
    srv.switch_state = &state;
    defer srv.switch_state = null;

    var out_arena = std.heap.ArenaAllocator.init(t.allocator);
    defer out_arena.deinit();
    var req_arena = std.heap.ArenaAllocator.init(t.allocator);
    defer req_arena.deinit();
    var failing = t.FailingAllocator.init(req_arena.allocator(), .{ .fail_index = 0 });
    const res = try dispatchOnce(srv, "/v1/switch", "{\"model\":\"other\"}", failing.allocator(), out_arena.allocator());
    try t.expect(failing.has_induced_failure);
    try t.expect(res.complete);
    try t.expect(res.close);
    try t.expectEqual(@as(u16, 500), res.status);
    try expectOomJson(out_arena.allocator(), res.body);
    try t.expect(state.mutex.tryLock());
    state.mutex.unlock(t.io);

    // Direct routes.sendValue under exhausted allocator also emits 500 JSON cleanly.
    var wire: Wire = .{ .a = out_arena.allocator() };
    var conn = try http.Conn.init(out_arena.allocator(), -1, "127.0.0.1");
    defer conn.deinit();
    conn.write_hooks = .{ .ctx = &wire, .write = Wire.write };
    conn.version = "HTTP/1.1";
    conn.quiet_log = true;
    var failing2 = t.FailingAllocator.init(req_arena.allocator(), .{ .fail_index = 0 });
    routes.sendValue(&conn, failing2.allocator(), 200, .{ .string = "hello" });
    try t.expect(failing2.has_induced_failure);
    try t.expect(conn.response_complete and conn.close);
    try t.expect(std.mem.startsWith(u8, wire.bytes.items, "HTTP/1.1 500 "));
    const split = std.mem.indexOf(u8, wire.bytes.items, "\r\n\r\n").?;
    try expectOomJson(out_arena.allocator(), wire.bytes.items[split + 4 ..]);
}
