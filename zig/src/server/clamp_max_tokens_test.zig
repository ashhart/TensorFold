//! --clamp-max-tokens: cap explicit max_tokens to remaining context room when a reply fits; off by default.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const cli = @import("cli.zig");
const cli_config = @import("cli_config.zig");
const errors = @import("errors.zig");
const openai = @import("openai.zig");
const anthropic_translate = @import("anthropic_translate.zig");
const responses_translate = @import("responses_translate.zig");
const request_check = @import("request_check.zig");
const Server = @import("server.zig").Server;
const Config = @import("server_config.zig").Config;
const Conn = @import("http_conn.zig").Conn;
const witness_parts = @import("witness_parts.zig");
const TestText = @import("stream_preflight_test.zig").TestText;
const Got = @import("logprobs_test.zig").Got;
const t = std.testing;

/// A stub engine with a configurable context window that records the admitted max_tokens.
const ClampEngine = struct {
    window: u32,
    seen_max_tokens: ?u32 = null,

    fn engine(e: *@This()) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(ctx: *anyopaque) api.Info {
        const e: *@This() = @ptrCast(@alignCast(ctx));
        return .{ .context_window = e.window };
    }
    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *@This() = @ptrCast(@alignCast(ctx));
        e.seen_max_tokens = request.max_tokens;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{'A'} });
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

fn parseJson(a: std.mem.Allocator, text: []const u8) !json.Value {
    return switch (try json.parseText(a, text)) {
        .ok => |v| v,
        .err => error.TestUnexpectedResult,
    };
}

fn openServer(e: *ClampEngine, text: *TestText, clamp: bool) !*Server {
    return Server.init(t.allocator, t.io, e.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .default_max_tokens = 4,
        .clamp_max_tokens = clamp,
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
}

test "--clamp-max-tokens: CLI and --config default off and parse true" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    try t.expect(!(try cli.parse(a, &.{"m"}, &u)).clamp_max_tokens);
    try t.expect((try cli.parse(a, &.{ "m", "--clamp-max-tokens" }, &u)).clamp_max_tokens);
    try t.expect(!(Config{ .served_name = "m", .model_ids = &.{"m"} }).clamp_max_tokens);
    const argv: []const []const u8 = &.{ "--config", "serve.toml" };
    const found = (try cli_config.locate(a, argv, &u)).?;
    const merged = try cli_config.merge(a, argv, found, "model = \"m\"\nclamp-max-tokens = true\n", &u);
    try t.expect((try cli.parse(a, merged.argv, &u)).clamp_max_tokens);
}

test "--clamp-max-tokens: off refuses max_tokens past room, on clamps to room and still refuses when prompt fills window" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: TestText = .{};
    const body = try parseJson(a, "{\"model\":\"m\",\"max_tokens\":100,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}");

    // TestText renders 6 tokens ("prompt"); window 10 leaves room = 4.
    var off_engine: ClampEngine = .{ .window = 10 };
    const off_srv = try openServer(&off_engine, &text, false);
    defer off_srv.deinit();
    const refused = (try request_check.check(off_srv, a, true, body)).refused;
    try t.expectEqual(@as(u16, 400), refused.status);
    try t.expectEqualStrings("context_length_exceeded", refused.body.get("error").?.get("code").?.string);

    var on_engine: ClampEngine = .{ .window = 10 };
    const on_srv = try openServer(&on_engine, &text, true);
    defer on_srv.deinit();
    const clamped = (try request_check.check(on_srv, a, true, body)).admitted;
    try t.expectEqual(@as(u32, 4), clamped.max_tokens);

    // Explicit max_tokens within room stays unchanged.
    const small = try parseJson(a, "{\"model\":\"m\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}");
    const kept = (try request_check.check(on_srv, a, true, small)).admitted;
    try t.expectEqual(@as(u32, 2), kept.max_tokens);

    // When the rendered prompt fills or exceeds the window (room < 1), clamping still refuses.
    var full_engine: ClampEngine = .{ .window = 6 };
    const full_srv = try openServer(&full_engine, &text, true);
    defer full_srv.deinit();
    const full = (try request_check.check(full_srv, a, true, body)).refused;
    try t.expectEqual(@as(u16, 400), full.status);
    try t.expectEqualStrings("context_length_exceeded", full.body.get("error").?.get("code").?.string);
}

test "--clamp-max-tokens: chat, completions, messages and responses routes clamp explicit reply limits to remaining room" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: TestText = .{};

    // Window 10: chat/messages/responses render 6 tokens (room = 4); raw completion "abcd" is 4 tokens (room = 6).
    const chat_body = try parseJson(a, "{\"model\":\"m\",\"max_tokens\":100,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}");
    const completion_body = try parseJson(a, "{\"model\":\"m\",\"max_tokens\":100,\"prompt\":\"abcd\"}");
    var cx: errors.Cx = .{ .a = a };
    const messages_raw = try parseJson(a, "{\"model\":\"m\",\"max_tokens\":100,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}");
    const messages_body = try anthropic_translate.translate(&cx, messages_raw, false);
    const NoHistory = struct {
        pub fn conversation(_: @This(), _: *errors.Cx, _: json.Value) errors.Refused![]json.Value {
            return &.{};
        }
    };
    const responses_raw = try parseJson(a, "{\"model\":\"m\",\"max_output_tokens\":100,\"input\":\"x\"}");
    const responses_body = (try responses_translate.translate(&cx, responses_raw, NoHistory{})).chat;

    for ([_]struct { is_chat: bool, body: json.Value, expected_max: u32 }{
        .{ .is_chat = true, .body = chat_body, .expected_max = 4 },
        .{ .is_chat = false, .body = completion_body, .expected_max = 6 },
        .{ .is_chat = true, .body = messages_body, .expected_max = 4 },
        .{ .is_chat = true, .body = responses_body, .expected_max = 4 },
    }) |case| {
        var engine: ClampEngine = .{ .window = 10 };
        const srv = try openServer(&engine, &text, true);
        defer srv.deinit();
        var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
        var got: Got = .{};
        defer got.deinit();
        openai.run(srv, a, got.out(), .{ .conn = &conn }, case.is_chat, case.body);
        try t.expectEqual(@as(?u16, 200), got.status);
        try t.expectEqual(@as(?u32, case.expected_max), engine.seen_max_tokens);
    }
}

test "--clamp-max-tokens: execution witness preparation digest changes only when enabled" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: TestText = .{};
    const off: Config = .{ .served_name = "m", .model_ids = &.{"m"}, .clamp_max_tokens = false };
    const on: Config = .{ .served_name = "m", .model_ids = &.{"m"}, .clamp_max_tokens = true };
    const d_off = try witness_parts.preparation(a, off, text.text());
    const d_on = try witness_parts.preparation(a, on, text.text());
    try t.expect(!std.mem.eql(u8, &d_off, &d_on));
}
