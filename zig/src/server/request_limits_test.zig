//! Request limits: /v1/models lists the limits the refusals enforce; --check-request refuses as a live request does.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const model_text = @import("model_text.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const openai = @import("openai.zig");
const request_check = @import("request_check.zig");
const TestText = @import("stream_preflight_test.zig").TestText;
const Got = @import("logprobs_test.zig").Got;
const listed = @import("models_input_types_test.zig").listed;
const t = std.testing;

var dummy: u8 = 0;

/// An engine with `window` tokens of context and image input, `images` a request at most.
const Script = struct {
    window: u32,
    images: u32,
    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = undefined, .cancel = undefined, .status = undefined, .memory = undefined } };
    }
    fn info(ctx: *anyopaque) api.Info {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        return .{ .context_window = s.window, .vision = .{ .ctx = &dummy, .prepare = oneToken, .image_token = '#', .image_tokens = 8, .max_images = s.images } };
    }
};

fn oneToken(_: *anyopaque, a: std.mem.Allocator, bytes: []const u8, _: u32) anyerror!api.PreparedImage {
    return .{ .pixels = try a.alloc(f32, 0), .gh = 1, .gw = 1, .tokens = 1, .hash = bytes.len };
}

/// Bytes as tokens: a prompt is one '#' (an added token, the image placeholder) per content part, or "a" without parts.
const PartText = struct {
    fn text() model_text.Text {
        return .{ .ctx = undefined, .vtable = &.{ .encode = TestText.encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource, .added = added } };
    }
    fn decode(_: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        const out = try a.alloc(u8, ids.len);
        for (ids, out) |id, *b| b.* = @intCast(id);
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
    fn render(_: *anyopaque, a: std.mem.Allocator, messages: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        var parts: usize = 0;
        if (messages == .array) for (messages.array) |m| if (m.get("content")) |c| if (c == .array) {
            parts += c.array.len;
        };
        if (parts == 0) return .{ .text = try a.dupe(u8, "a") };
        const out = try a.alloc(u8, parts);
        @memset(out, '#');
        return .{ .text = out };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
    fn added(_: *anyopaque, id: u32) bool {
        return id == '#';
    }
};

fn parse(a: std.mem.Allocator, text: []const u8) !json.Value {
    return switch (try json.parseText(a, text)) {
        .ok => |v| v,
        .err => error.TestUnexpectedResult,
    };
}

/// A chat body of `n` image parts in one user message.
fn imagesBody(a: std.mem.Allocator, n: usize, stream: bool) !json.Value {
    var parts: std.ArrayList(u8) = .empty;
    for (0..n) |i| try parts.print(a, "{s}{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:,%FF%D8%FF{d}\"}}}}", .{ if (i > 0) "," else "", i });
    return parse(a, try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"stream\":{},\"messages\":[{{\"role\":\"user\",\"content\":[{s}]}}]}}", .{ stream, parts.items }));
}

/// A one-token chat prompt asking `max_tokens` reply tokens.
fn textBody(a: std.mem.Allocator, max_tokens: i64, stream: bool) !json.Value {
    return parse(a, try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"stream\":{},\"max_tokens\":{d},\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}]}}", .{ stream, max_tokens }));
}

fn open(script: *Script) !*Server {
    return Server.init(t.allocator, t.io, script.engine(), PartText.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
}

fn int(v: ?json.Value) !i64 {
    return (v orelse return error.TestUnexpectedResult).int64() orelse error.TestUnexpectedResult;
}

test "request limits: /v1/models lists the image and reply limits the refusals enforce, and both move with the config" {
    for ([_][2]u32{ .{ 2, 64 }, .{ 3, 128 } }) |case| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var script: Script = .{ .images = case[0], .window = case[1] };
        const srv = try open(&script);
        defer srv.deinit();
        const limits = (try listed(a, srv))[0].get("capabilities").?.get("limits").?;
        const images = try int(limits.get("max_images_per_request"));
        const most = try int(limits.get("max_output_tokens"));
        try t.expectEqual(@as(i64, case[0]), images);
        try t.expectEqual(@as(i64, case[1]), try int(limits.get("context_window")));
        try t.expect(limits.get("tools").?.bool);
        try t.expect(!limits.get("tool_choice_required").?.bool);
        // the listed image limit is the refusal's: at it admitted, one past it refused in its words
        try t.expect(try request_check.check(srv, a, true, try imagesBody(a, @intCast(images), false)) == .admitted);
        const over = (try request_check.check(srv, a, true, try imagesBody(a, @intCast(images + 1), false))).refused;
        try t.expectEqual(@as(u16, 400), over.status);
        const words = try std.fmt.allocPrint(a, "a request may hold at most {d} images (--vision-max-images); it has {d}", .{ images, images + 1 });
        try t.expectEqualStrings(words, over.body.get("error").?.get("message").?.string);
        // the listed reply limit is the most a one-token prompt may ask
        const at = try request_check.check(srv, a, true, try textBody(a, most, false));
        try t.expectEqual(@as(u32, @intCast(most)), at.admitted.max_tokens);
        const past = (try request_check.check(srv, a, true, try textBody(a, most + 1, false))).refused;
        try t.expectEqualStrings("context_length_exceeded", past.body.get("error").?.get("code").?.string);
        // tool_choice "required" is listed as refused here, and refused
        const tools = try parse(a, "{\"model\":\"m\",\"tool_choice\":\"required\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]," ++
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}]}");
        try t.expect(try request_check.check(srv, a, true, tools) == .refused);
    }
}

/// The live reply to `raw`: openai.run as the HTTP route calls it.
fn live(srv: *Server, a: std.mem.Allocator, raw: json.Value) Got {
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var got: Got = .{};
    openai.run(srv, a, got.out(), .{ .conn = &conn }, true, raw);
    return got;
}

test "request limits: --check-request refuses a 5-image body with a live request's status and body, whole and streamed" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var script: Script = .{ .images = 4, .window = 64 };
    const srv = try open(&script);
    defer srv.deinit();
    for ([_]bool{ false, true }) |stream| {
        const raw = try imagesBody(a, 5, stream);
        var got = live(srv, a, raw);
        defer got.deinit();
        const verdict = (try request_check.check(srv, a, true, raw)).refused;
        try t.expectEqual(got.status, verdict.status);
        try t.expectEqualStrings(got.body, try json.stringify(a, verdict.body, .{ .ascii = false }));
        try t.expect(std.mem.indexOf(u8, got.body, "at most 4 images (--vision-max-images); it has 5") != null);
        // the dry run's report: the verdict line, then the body as the server sends it
        var out: std.Io.Writer.Allocating = .init(a);
        try request_check.write(&out.writer, a, "five.json", true, .{ .refused = verdict });
        const want = try std.fmt.allocPrint(a, "five.json as /v1/chat/completions: refused, HTTP 400\n{s}\n", .{got.body});
        try t.expectEqualStrings(want, out.written());
    }
    // a stream's context refusal is HTTP 400 before its head, as the dry run says; TF_CONTEXT_LENGTH_HTTP=0 streams it
    const raw = try textBody(a, 64, true);
    for ([_]?[:0]const u8{ null, "0" }) |value| {
        const setting = try @import("stream_context_http_test.zig").Setting.set(value);
        defer setting.restore();
        var got = live(srv, a, raw);
        defer got.deinit();
        const verdict = (try request_check.check(srv, a, true, raw)).refused;
        try t.expectEqual(value != null, verdict.streamed);
        const body = try json.stringify(a, verdict.body, .{ .ascii = false });
        if (verdict.streamed) try t.expectEqualStrings(got.events.items[got.events.items.len - 1], body) else {
            try t.expectEqual(@as(u16, 400), verdict.status);
            try t.expectEqual(got.status, verdict.status);
            try t.expectEqualStrings(got.body, body);
            try t.expectEqual(@as(usize, 0), got.events.items.len);
        }
    }
}
