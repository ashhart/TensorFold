//! Gemini v1beta HTTP routes over a loopback socket: discovery, generation, streams, tools, auth and exactness.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server = @import("server.zig");
const auth = @import("auth.zig");
const listener = @import("listener.zig");
const model_text = @import("model_text.zig");
const KeyFile = @import("auth_scope_test.zig").KeyFile;
const ByteText = @import("embedding_protocol_test.zig").ByteText;
const posix = @import("sys").posix;
const t = std.testing;
const Allocator = std.mem.Allocator;

const Text = struct {
    const table = blk: {
        var base = ByteText.model().vtable.*;
        base.render = render;
        base.decode = decode;
        base.token_id = tokenId;
        break :blk base;
    };
    fn model() model_text.Text {
        return .{ .ctx = undefined, .vtable = &table };
    }
    fn tokenId(_: *anyopaque, s: []const u8) ?u32 {
        if (std.mem.eql(u8, s, "</think>")) return 254;
        if (std.mem.eql(u8, s, "<think>")) return 253;
        return null;
    }
    fn render(_: *anyopaque, a: Allocator, messages: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        var prompt: []const u8 = "prompt";
        if (messages == .array) for (messages.array) |m| if (m.strField("content")) |content| {
            prompt = content;
        };
        return .{ .text = try a.dupe(u8, prompt) };
    }
    fn decode(_: *anyopaque, a: Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (ids) |id| {
            if (id == 253) {
                try out.appendSlice(a, "<think>");
            } else if (id == 254) {
                try out.appendSlice(a, "</think>");
            } else {
                try out.append(a, @intCast(id & 0xff));
            }
        }
        return out.toOwnedSlice(a);
    }
};

const FakeEngine = struct {
    reply_text: []const u8 = "hello world",
    think_text: ?[]const u8 = null,
    finish_reason: api.Reason = .stop,
    cached_tokens: u32 = 0,
    chunk_size: usize = 3,

    fn engine(e: *FakeEngine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn cast(ptr: *anyopaque) *FakeEngine {
        return @ptrCast(@alignCast(ptr));
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .name = "fake-model" };
    }
    fn submit(ptr: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e = cast(ptr);
        sink.event(sink.ctx, id, &.{ .prefilled = e.cached_tokens });
        var ids: [512]u32 = undefined;
        var n: usize = 0;
        if (e.think_text) |th| {
            ids[n] = 253;
            n += 1;
            for (th) |b| {
                ids[n] = b;
                n += 1;
            }
            ids[n] = 254;
            n += 1;
        }
        for (e.reply_text) |b| {
            if (n >= ids.len) break;
            ids[n] = b;
            n += 1;
        }
        const step = if (e.chunk_size > 0) e.chunk_size else n;
        var off: usize = 0;
        while (off < n) {
            const end = @min(n, off + step);
            sink.event(sink.ctx, id, &.{ .tokens = ids[off..end] });
            off = end;
        }
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = e.finish_reason } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Harness = struct {
    srv: *server.Server = undefined,
    listener: listener.Listener = undefined,
    accept: std.Thread = undefined,
    stop: std.atomic.Value(bool) = .init(false),
    enable_thinking: bool = false,
    cors_origins: []const []const u8 = &.{},

    fn start(h: *Harness, eng: *FakeEngine, keys: ?*auth.Store) !void {
        h.srv = try server.Server.init(t.allocator, t.io, eng.engine(), Text.model(), .{
            .served_name = "fake-model",
            .model_ids = &.{ "fake-model", "org/alias-1" },
            .enable_thinking = h.enable_thinking,
            .use_drafts = false,
            .keep_warm_s = 0,
            .browser = .{ .cors_origins = h.cors_origins },
        }, keys);
        errdefer h.srv.deinit();
        h.listener = try listener.Listener.open(.{ .ip4 = .loopback(0) });
        errdefer h.listener.close();
        h.accept = try std.Thread.spawn(.{}, server.Server.serve, .{ h.srv, h.listener, &h.stop });
    }
    fn deinit(h: *Harness) void {
        h.stop.store(true, .release);
        h.accept.join();
        var waited: usize = 0;
        while (h.srv.open_connections.load(.acquire) > 0) : (waited += 1) {
            if (waited == 30000) @panic("gemini fixture did not quiesce");
            std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        }
        h.listener.close();
        h.srv.deinit();
    }
    fn exchange(h: *Harness, a: Allocator, raw: []const u8) ![]const u8 {
        const address: std.Io.net.IpAddress = .{ .ip4 = .loopback(h.listener.port()) };
        var storage: std.Io.Threaded.PosixAddress = undefined;
        const len = std.Io.Threaded.addressToPosix(&address, &storage);
        const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (posix.errno(rc) != .SUCCESS) return error.Socket;
        const fd: posix.socket_t = @intCast(rc);
        defer _ = posix.system.close(fd);
        if (posix.errno(posix.system.connect(fd, &storage.any, len)) != .SUCCESS) return error.Connect;
        var sent: usize = 0;
        while (sent < raw.len) {
            const n = posix.system.write(fd, raw[sent..].ptr, raw.len - sent);
            if (posix.errno(n) != .SUCCESS or n == 0) return error.Write;
            sent += @intCast(n);
        }
        var out: std.ArrayList(u8) = .empty;
        var buffer: [4096]u8 = undefined;
        while (true) {
            var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
            if (try posix.poll(&fds, 30000) == 0) return error.Timeout;
            const n = posix.system.read(fd, &buffer, buffer.len);
            if (posix.errno(n) != .SUCCESS) return error.Read;
            if (n == 0) return out.items;
            try out.appendSlice(a, buffer[0..@intCast(n)]);
        }
    }
    fn send(h: *Harness, a: Allocator, method: []const u8, path: []const u8, extra_headers: []const u8, body: ?[]const u8) ![]const u8 {
        if (body) |b| {
            const raw = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ method, path, extra_headers, b.len, b });
            return h.exchange(a, raw);
        }
        const raw = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\n{s}Connection: close\r\n\r\n", .{ method, path, extra_headers });
        return h.exchange(a, raw);
    }
};

fn bodyOf(reply: []const u8) []const u8 {
    const at = std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return "";
    return reply[at + 4 ..];
}

fn statusIs(reply: []const u8, code: u16) bool {
    var buf: [32]u8 = undefined;
    const want = std.fmt.bufPrint(&buf, "HTTP/1.1 {d} ", .{code}) catch return false;
    return std.mem.startsWith(u8, reply, want);
}

fn sseEvents(a: Allocator, body: []const u8) ![]json.Value {
    var out: std.ArrayList(json.Value) = .empty;
    var it = std.mem.splitScalar(u8, body, '\n');
    while (it.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const parsed = try json.parse(a, line["data: ".len..]);
        if (parsed != .ok) return error.BadSseJson;
        try out.append(a, parsed.ok);
    }
    return out.items;
}

const simple_req = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"Hi\"}]}]}";

test "gemini HTTP: model list and single lookup advertise generateContent methods and return 404/400 on bad ids" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{};
    var h: Harness = .{};
    try h.start(&eng, null);
    defer h.deinit();

    const list_reply = try h.send(a, "GET", "/v1beta/models", "", null);
    try t.expect(statusIs(list_reply, 200));
    const list_json = (try json.parse(a, bodyOf(list_reply))).ok;
    const models = list_json.get("models").?.array;
    try t.expectEqual(@as(usize, 2), models.len);
    try t.expectEqualStrings("models/fake-model", models[0].strField("name").?);
    const methods = models[0].get("supportedGenerationMethods").?.array;
    try t.expectEqual(@as(usize, 2), methods.len);
    try t.expectEqualStrings("generateContent", methods[0].string);
    try t.expectEqualStrings("streamGenerateContent", methods[1].string);
    try t.expectEqualStrings("4096", models[0].get("inputTokenLimit").?.int);

    const one_reply = try h.send(a, "GET", "/v1beta/models/org%2Falias-1", "", null);
    try t.expect(statusIs(one_reply, 200));
    const one_json = (try json.parse(a, bodyOf(one_reply))).ok;
    try t.expectEqualStrings("models/org/alias-1", one_json.strField("name").?);

    const missing = try h.send(a, "GET", "/v1beta/models/does-not-exist", "", null);
    try t.expect(statusIs(missing, 404));
    const missing_err = (try json.parse(a, bodyOf(missing))).ok.get("error").?;
    try t.expectEqualStrings("404", missing_err.get("code").?.int);
    try t.expectEqualStrings("NOT_FOUND", missing_err.strField("status").?);

    const bad_path = try h.send(a, "GET", "/v1beta/models/bad%ZZ", "", null);
    try t.expect(statusIs(bad_path, 400));
    try t.expectEqualStrings("INVALID_ARGUMENT", (try json.parse(a, bodyOf(bad_path))).ok.get("error").?.strField("status").?);
}

test "gemini HTTP: generateContent returns text, thought parts, usageMetadata and MAX_TOKENS finishReason" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{
        .think_text = "plan",
        .reply_text = "answer",
        .finish_reason = .length,
        .cached_tokens = 2,
    };
    var h: Harness = .{ .enable_thinking = true };
    try h.start(&eng, null);
    defer h.deinit();

    const reply = try h.send(a, "POST", "/v1beta/models/fake-model:generateContent", "", simple_req);
    try t.expect(statusIs(reply, 200));
    const doc = (try json.parse(a, bodyOf(reply))).ok;
    const cand = doc.get("candidates").?.array[0];
    try t.expectEqualStrings("MAX_TOKENS", cand.strField("finishReason").?);
    const parts = cand.get("content").?.get("parts").?.array;
    try t.expectEqual(@as(usize, 2), parts.len);
    try t.expectEqualStrings("plan", parts[0].strField("text").?);
    try t.expect(parts[0].get("thought").?.bool);
    try t.expectEqualStrings("answer", parts[1].strField("text").?);
    const meta = doc.get("usageMetadata").?;
    try t.expect(meta.get("promptTokenCount") != null);
    try t.expect(meta.get("candidatesTokenCount") != null);
    try t.expect(meta.get("totalTokenCount") != null);
    try t.expect(meta.get("cachedContentTokenCount") != null);
}

test "gemini HTTP: streamGenerateContent supports ?alt=sse and default JSON array streaming" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{ .reply_text = "streamed text", .chunk_size = 4 };
    var h: Harness = .{};
    try h.start(&eng, null);
    defer h.deinit();

    const sse_reply = try h.send(a, "POST", "/v1beta/models/fake-model:streamGenerateContent?alt=sse", "", simple_req);
    try t.expect(statusIs(sse_reply, 200));
    try t.expect(std.mem.indexOf(u8, sse_reply, "Content-Type: text/event-stream") != null);
    try t.expect(std.mem.indexOf(u8, bodyOf(sse_reply), "[DONE]") == null);
    const frames = try sseEvents(a, bodyOf(sse_reply));
    try t.expect(frames.len >= 2);
    var joined: std.ArrayList(u8) = .empty;
    for (frames) |f| {
        const parts = f.get("candidates").?.array[0].get("content").?.get("parts").?.array;
        for (parts) |p| if (p.strField("text")) |txt| try joined.appendSlice(a, txt);
    }
    try t.expectEqualStrings("streamed text", joined.items);
    const last_sse = frames[frames.len - 1];
    try t.expectEqualStrings("STOP", last_sse.get("candidates").?.array[0].strField("finishReason").?);
    try t.expect(last_sse.get("usageMetadata") != null);

    const json_reply = try h.send(a, "POST", "/v1beta/models/fake-model:streamGenerateContent", "", simple_req);
    try t.expect(statusIs(json_reply, 200));
    try t.expect(std.mem.indexOf(u8, json_reply, "Content-Type: application/json") != null);
    const arr = (try json.parse(a, bodyOf(json_reply))).ok;
    try t.expect(arr == .array and arr.array.len >= 2);
    var joined_arr: std.ArrayList(u8) = .empty;
    for (arr.array) |item| {
        const parts = item.get("candidates").?.array[0].get("content").?.get("parts").?.array;
        for (parts) |p| if (p.strField("text")) |txt| try joined_arr.appendSlice(a, txt);
    }
    try t.expectEqualStrings("streamed text", joined_arr.items);
}

test "gemini HTTP: tool call emission works in both generateContent and ?alt=sse stream" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{
        .reply_text = "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": \"zig\"}}\n</tool_call>",
        .chunk_size = 16,
    };
    var h: Harness = .{};
    try h.start(&eng, null);
    defer h.deinit();

    const req =
        \\{"contents":[{"role":"user","parts":[{"text":"find zig"}]}],"tools":[{"functionDeclarations":[{"name":"lookup","parameters":{"type":"OBJECT","properties":{"q":{"type":"STRING"}}}}]}]}
    ;
    const whole = try h.send(a, "POST", "/v1beta/models/fake-model:generateContent", "", req);
    try t.expect(statusIs(whole, 200));
    const whole_doc = (try json.parse(a, bodyOf(whole))).ok;
    const fc = whole_doc.get("candidates").?.array[0].get("content").?.get("parts").?.array[0].get("functionCall").?;
    try t.expectEqualStrings("lookup", fc.strField("name").?);
    try t.expectEqualStrings("zig", fc.get("args").?.strField("q").?);

    const streamed = try h.send(a, "POST", "/v1beta/models/fake-model:streamGenerateContent?alt=sse", "", req);
    try t.expect(statusIs(streamed, 200));
    const frames = try sseEvents(a, bodyOf(streamed));
    var saw_call = false;
    for (frames) |f| {
        for (f.get("candidates").?.array[0].get("content").?.get("parts").?.array) |p| {
            if (p.get("functionCall")) |call| {
                try t.expectEqualStrings("lookup", call.strField("name").?);
                try t.expectEqualStrings("zig", call.get("args").?.strField("q").?);
                saw_call = true;
            }
        }
    }
    try t.expect(saw_call);
}

test "gemini HTTP: auth enforces x-goog-api-key and Bearer equally, respects scopes, Host and CORS" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var kf = try KeyFile.init("reader[read]: key-read\napp[inference]: key-infer\n");
    defer kf.deinit();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{}, "", kf.path, false, &problem);
    defer keys.deinit();
    var eng: FakeEngine = .{ .reply_text = "ok" };
    var h: Harness = .{ .cors_origins = &.{"https://app.invalid"} };
    try h.start(&eng, &keys);
    defer h.deinit();

    // Missing, wrong, and duplicate x-goog-api-key all fail with 401 UNAUTHENTICATED
    for ([_][]const u8{
        "",
        "x-goog-api-key: wrong\r\n",
        "x-goog-api-key: key-infer\r\nx-goog-api-key: key-infer\r\n",
        "Authorization: Bearer wrong\r\n",
    }) |hdr| {
        const r1 = try h.send(a, "GET", "/v1beta/models", hdr, null);
        try t.expect(statusIs(r1, 401));
        try t.expectEqualStrings("UNAUTHENTICATED", (try json.parse(a, bodyOf(r1))).ok.get("error").?.strField("status").?);
        const r2 = try h.send(a, "POST", "/v1beta/models/fake-model:generateContent", hdr, simple_req);
        try t.expect(statusIs(r2, 401));
        try t.expectEqualStrings("UNAUTHENTICATED", (try json.parse(a, bodyOf(r2))).ok.get("error").?.strField("status").?);
    }

    // Valid x-goog-api-key and Authorization: Bearer succeed; [read] key gets 403 PERMISSION_DENIED on POST
    try t.expect(statusIs(try h.send(a, "GET", "/v1beta/models", "x-goog-api-key: key-read\r\n", null), 200));
    try t.expect(statusIs(try h.send(a, "GET", "/v1beta/models/fake-model", "x-goog-api-key: key-read\r\n", null), 200));
    const denied = try h.send(a, "POST", "/v1beta/models/fake-model:generateContent", "x-goog-api-key: key-read\r\n", simple_req);
    try t.expect(statusIs(denied, 403));
    try t.expectEqualStrings("PERMISSION_DENIED", (try json.parse(a, bodyOf(denied))).ok.get("error").?.strField("status").?);
    try t.expect(statusIs(try h.send(a, "POST", "/v1beta/models/fake-model:generateContent", "x-goog-api-key: key-infer\r\n", simple_req), 200));
    try t.expect(statusIs(try h.send(a, "POST", "/v1beta/models/fake-model:generateContent", "Authorization: Bearer key-infer\r\n", simple_req), 200));

    // Host guard is never bypassed by a valid x-goog-api-key
    const bad_host = try h.exchange(a, "GET /v1beta/models HTTP/1.1\r\nHost: evil.invalid\r\nx-goog-api-key: key-infer\r\nConnection: close\r\n\r\n");
    try t.expect(statusIs(bad_host, 403));

    // CORS preflight with x-goog-api-key passes on listed origin and fails on unlisted origin
    const good_cors = try h.exchange(a, "OPTIONS /v1beta/models/fake-model:generateContent HTTP/1.1\r\nHost: localhost\r\nOrigin: https://app.invalid\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: x-goog-api-key, content-type\r\nConnection: close\r\n\r\n");
    try t.expect(statusIs(good_cors, 204));
    try t.expect(std.mem.indexOf(u8, good_cors, "x-goog-api-key") != null);
    const bad_cors = try h.exchange(a, "OPTIONS /v1beta/models/fake-model:generateContent HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.invalid\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: x-goog-api-key\r\nConnection: close\r\n\r\n");
    try t.expect(statusIs(bad_cors, 403));
}

test "gemini HTTP: malformed payloads and paths return 400/404 and existing OpenAI/Anthropic/Ollama routes stay intact" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: FakeEngine = .{ .reply_text = "exact-ok" };
    var h: Harness = .{};
    try h.start(&eng, null);
    defer h.deinit();

    const bad_json = try h.send(a, "POST", "/v1beta/models/fake-model:generateContent", "", "{not-json");
    try t.expect(statusIs(bad_json, 400));
    try t.expectEqualStrings("INVALID_ARGUMENT", (try json.parse(a, bodyOf(bad_json))).ok.get("error").?.strField("status").?);

    const bad_alt = try h.send(a, "POST", "/v1beta/models/fake-model:streamGenerateContent?alt=xml", "", simple_req);
    try t.expect(statusIs(bad_alt, 400));

    const empty_model = try h.send(a, "POST", "/v1beta/models/:generateContent", "", simple_req);
    try t.expect(statusIs(empty_model, 400));

    const unknown_act = try h.send(a, "POST", "/v1beta/models/fake-model:nope", "", simple_req);
    try t.expect(statusIs(unknown_act, 404));
    try t.expectEqualStrings("NOT_FOUND", (try json.parse(a, bodyOf(unknown_act))).ok.get("error").?.strField("status").?);

    // Existing routes remain unchanged and produce identical text
    const oa_models = try h.send(a, "GET", "/v1/models", "", null);
    try t.expect(statusIs(oa_models, 200));
    try t.expectEqualStrings("list", (try json.parse(a, bodyOf(oa_models))).ok.strField("object").?);

    const oa_chat = try h.send(a, "POST", "/v1/chat/completions", "", "{\"model\":\"fake-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
    try t.expect(statusIs(oa_chat, 200));
    try t.expectEqualStrings("exact-ok", (try json.parse(a, bodyOf(oa_chat))).ok.get("choices").?.array[0].get("message").?.strField("content").?);

    const anth = try h.send(a, "POST", "/v1/messages", "", "{\"model\":\"fake-model\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
    try t.expect(statusIs(anth, 200));
    try t.expectEqualStrings("exact-ok", (try json.parse(a, bodyOf(anth))).ok.get("content").?.array[0].strField("text").?);

    const ol_tags = try h.send(a, "GET", "/api/tags", "", null);
    try t.expect(statusIs(ol_tags, 200));
    try t.expect((try json.parse(a, bodyOf(ol_tags))).ok.get("models") != null);
}
