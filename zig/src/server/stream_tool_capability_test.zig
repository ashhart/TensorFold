//! Incremental tool SSE only for a tokenizer giving every token exact bytes; any other keeps the decode path.
const std = @import("std");
const json = @import("json");
const api = @import("engine_api");
const http = @import("http_conn.zig");
const chat = @import("chat.zig");
const model_text = @import("model_text.zig");
const reply_text = @import("reply_text.zig");
const HfText = @import("hf_text.zig").HfText;
const Server = @import("server.zig").Server;
const endpoint = @import("stream_tool_endpoint_test.zig");
const bridge = @import("stream_tool_bridge.zig");
const A = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqualStrings = std.testing.expectEqualStrings;

const reply = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}</tool_call>";
const template = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}<tool_call>{\"name\":\"\",\"arguments\":{}}</tool_call>";
const llama = "{\"type\":\"Replace\",\"pattern\":{\"String\":\"\\u2581\"},\"content\":\" \"},{\"type\":\"ByteFallback\"},{\"type\":\"Fuse\"}";

/// A decoder, whether each token's own bytes are exact under it, and whether its decoded text spaces tokens.
const Decoder = struct { json: []const u8, exact: bool, spaced: bool = false };
const decoders = [_]Decoder{
    .{ .json = ",\"decoder\":{\"type\":\"ByteLevel\"}", .exact = true },
    .{ .json = ",\"decoder\":{\"type\":\"Fuse\"}", .exact = true },
    .{ .json = ",\"decoder\":{\"type\":\"ByteFallback\"}", .exact = true },
    .{ .json = ",\"decoder\":{\"type\":\"Sequence\",\"decoders\":[" ++ llama ++ "]}", .exact = true },
    .{ .json = ",\"decoder\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"always\"}", .exact = false },
    .{ .json = ",\"decoder\":{\"type\":\"WordPiece\",\"prefix\":\"##\"}", .exact = false, .spaced = true },
    .{ .json = ",\"decoder\":{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}", .exact = false },
    .{ .json = ",\"decoder\":{\"type\":\"Sequence\",\"decoders\":[" ++ llama ++ ",{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}]}", .exact = false },
    .{ .json = "", .exact = false, .spaced = true },
};

/// Printable ASCII, each byte its own id, under `decoder`; a tool-call template.
const Files = struct {
    tmp: std.testing.TmpDir,
    path: []u8,

    fn init(a: A, decoder: []const u8) !Files {
        var vocab: std.ArrayList(u8) = .empty;
        for (33..127) |b| try vocab.print(a, "{s}\"\\u{x:0>4}\":{d}", .{ if (b == 33) "" else ",", b, b });
        const tokenizer = try std.fmt.allocPrint(a, "{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{s}}},\"merges\":[]}},\"added_tokens\":[]{s}}}", .{ vocab.items, decoder });
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tokenizer.json", .data = tokenizer });
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "chat_template.jinja", .data = template });
        return .{ .tmp = tmp, .path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a) };
    }
};

const Fake = struct {
    const Srv = struct { text: model_text.Text, markers: reply_text.Markers = reply_text.think_markers };
    const Stops = struct { strings: []const []const u8 = &.{} };
    sink: ?chat.Sink,
    tools: []const json.Value,
    single: bool = false,
    thinking: bool = false,
    lp: ?u8 = null,
    recipient: ?u8 = null,
    srv: *const Srv,
    stops: Stops = .{},
};

fn ignore(_: *anyopaque, _: json.Value) error{Closed}!void {}
fn ignoreEvent(_: *anyopaque, _: @import("core").stream_tool.StreamEvent) error{Closed}!void {}

test "stream tool serving: exact token bytes follow the real decoder, and only exact decoders select incremental tool SSE" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    var ctx: u8 = 0;
    for (decoders) |d| {
        var files = try Files.init(a, d.json);
        defer files.tmp.cleanup();
        var problem: []const u8 = "";
        const hf = try HfText.load(std.testing.allocator, std.testing.io, files.path, null, a, &problem);
        defer hf.deinit();
        const text = hf.text();
        try std.testing.expectEqual(d.exact, text.exact_token_bytes);
        for (33..127) |id| try std.testing.expectEqual(d.exact, try text.tokenBytes(a, @intCast(id)) != null);
        const srv: Fake.Srv = .{ .text = text };
        const sink: chat.Sink = .{ .ctx = &ctx, .call = ignore, .stream_event = ignoreEvent };
        try std.testing.expectEqual(d.exact, bridge.eligible(&Fake{ .sink = sink, .tools = tools, .srv = &srv }));
    }
}

const Script = struct {
    ids: []const u32,
    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 1 << 16 };
    }
    fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        for (0..s.ids.len) |i| sink.event(sink.ctx, id, &.{ .tokens = s.ids[i..][0..1] });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

fn serve(a: A, decoder: []const u8, messages: bool) !endpoint.Seen {
    var files = try Files.init(a, decoder);
    defer files.tmp.cleanup();
    var problem: []const u8 = "";
    const hf = try HfText.load(std.testing.allocator, std.testing.io, files.path, null, a, &problem);
    defer hf.deinit();
    const ids = try a.alloc(u32, reply.len);
    for (reply, ids) |b, *id| id.* = b;
    var script: Script = .{ .ids = ids };
    var key: @import("ids.zig").Key = .of(@import("ids.zig").test_key_text);
    const srv = try Server.init(std.testing.allocator, std.testing.io, script.engine(), hf.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .tool_id_key = &key,
    }, null);
    defer srv.deinit();
    const tools = if (messages)
        "[{\"name\":\"lookup\",\"input_schema\":{\"type\":\"object\"}}]"
    else
        "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]";
    const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"stream\":true,\"max_tokens\":4096,\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}],\"tools\":{s}}}", .{tools});
    var headers = [_]http.Header{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }};
    var capture: endpoint.Capture = .{ .a = a };
    var conn: http.Conn = .{
        .fd = -1,
        .peer = "",
        .buf = try a.dupe(u8, body),
        .end = body.len,
        .gpa = std.testing.allocator,
        .version = "HTTP/1.1",
        .method = "POST",
        .path = if (messages) "/v1/messages" else "/v1/chat/completions",
        .headers = &headers,
        .write_hooks = .{ .ctx = &capture, .write = endpoint.Capture.write },
    };
    defer conn.out.deinit(conn.gpa);
    @import("routes.zig").dispatch(srv, &conn, a);
    return endpoint.inspect(a, messages, capture.bytes.items);
}

test "stream tool serving: a context-dependent decoder keeps the decode path and an exact one streams, on both endpoints" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |messages| for (decoders) |d| if (!d.spaced) {
        const seen = try serve(a, d.json, messages);
        try expect(seen.done and !seen.failed);
        try std.testing.expectEqual(@as(usize, 1), seen.calls);
        try expectEqualStrings("{\"q\":\"x\"}", seen.args.items);
        try expectEqualStrings(if (messages) "tool_use" else "tool_calls", seen.finish);
    };
}

test "responses tool/thinking: thinking uses deferred parsing while ordinary exact-byte tools retain incremental SSE" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var files = try Files.init(a, decoders[0].json);
    defer files.tmp.cleanup();
    var problem: []const u8 = "";
    const hf = try HfText.load(std.testing.allocator, std.testing.io, files.path, null, a, &problem);
    defer hf.deinit();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    var ctx: u8 = 0;
    const srv: Fake.Srv = .{ .text = hf.text() };
    var g: Fake = .{ .sink = .{ .ctx = &ctx, .call = ignore, .stream_event = ignoreEvent }, .tools = tools, .srv = &srv };
    try expect(bridge.eligible(&g));
    g.thinking = true;
    try expect(!bridge.eligible(&g));
}
