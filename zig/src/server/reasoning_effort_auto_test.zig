//! reasoning_effort "auto" names no effort: each route serves it as the same request without the field.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const fields = @import("fields.zig");
const Server = @import("server.zig").Server;
const fixture = @import("hf_eos_fixture.zig");
const HfText = @import("hf_text.zig").HfText;
const exchange = @import("late_system_test.zig").exchange;
const t = std.testing;

const Script = struct {
    seen: bool = false,
    prompt: [64]u32 = undefined,
    count: usize = 0,

    fn engine(s: *Script) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096 };
    }
    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const s: *Script = @ptrCast(@alignCast(ctx));
        s.seen = true;
        s.count = request.prompt.len;
        @memcpy(s.prompt[0..s.count], request.prompt);
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{2} });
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

const tokenizer =
    \\{"model":{"type":"BPE","vocab":{"H":0,"O":1,"K":2,"L":3,"X":4,"A":5,"T":6,"F":7,"<|im_end|>":127906},"merges":[]},
    \\ "decoder":{"type":"Fuse"},"added_tokens":[{"id":127906,"content":"<|im_end|>","special":true}]}
;

/// Names levels low and high; any other effort that reached it would render A, and the switch renders T or F.
const template = "H{% if reasoning_effort == 'low' %}L{% elif reasoning_effort == 'high' %}X{% elif reasoning_effort %}A{% endif %}" ++
    "{% if enable_thinking is defined %}{% if enable_thinking %}T{% else %}F{% endif %}{% endif %}";

const Route = enum { chat, responses };

/// The prompt ids one request on `route` sent the engine, under a server started with `configured` as its effort.
fn served(a: std.mem.Allocator, configured: ?[]const u8, thinking: bool, route: Route, extra: []const u8) ![]const u32 {
    var f = try fixture.Fixture.init(t.allocator, t.io, null);
    defer f.deinit();
    try f.tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = tokenizer });
    try f.tmp.dir.writeFile(t.io, .{ .sub_path = "chat_template.jinja", .data = template });
    var problem: []const u8 = "";
    const text = try HfText.load(t.allocator, t.io, f.path, null, a, &problem);
    defer text.deinit();
    var script: Script = .{};
    const config: @FieldType(Server, "config") = .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = thinking, .reasoning_effort = configured, .use_drafts = false };
    const srv = try Server.init(t.allocator, t.io, script.engine(), text.text(), config, null);
    defer srv.deinit();
    const body = switch (route) {
        .chat => try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":1,\"messages\":[{{\"role\":\"user\",\"content\":\"H\"}}]{s}}}", .{extra}),
        .responses => try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_output_tokens\":1,\"store\":false,\"input\":\"H\"{s}}}", .{extra}),
    };
    const sent = try exchange(srv, if (route == .chat) "/v1/chat/completions" else "/v1/responses", body);
    defer t.allocator.free(sent.body);
    if (sent.status != 200) std.debug.print("refused {s}: {s}\n", .{ extra, sent.body });
    try t.expectEqual(@as(u16, 200), sent.status);
    try t.expect(script.seen);
    return a.dupe(u32, script.prompt[0..script.count]);
}

test "thinking request: reasoning_effort auto is served as the request without it, on chat and Responses" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { route: Route, auto: []const u8, unset: []const u8 }{
        .{ .route = .chat, .auto = ",\"reasoning_effort\":\"auto\"", .unset = "" },
        .{ .route = .chat, .auto = ",\"chat_template_kwargs\":{\"reasoning_effort\":\"auto\"}", .unset = "" },
        .{ .route = .chat, .auto = ",\"reasoning_effort\":\"auto\",\"chat_template_kwargs\":{\"enable_thinking\":false}", .unset = ",\"chat_template_kwargs\":{\"enable_thinking\":false}" },
        .{ .route = .chat, .auto = ",\"reasoning_effort\":\"auto\",\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}", .unset = ",\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}" },
        .{ .route = .responses, .auto = ",\"reasoning\":{\"effort\":\"auto\"}", .unset = "" },
    };
    for ([_]?[]const u8{ null, "high" }) |configured| for ([_]bool{ false, true }) |thinking| for (cases) |c| {
        const unset = try served(a, configured, thinking, c.route, c.unset);
        try t.expectEqualSlices(u32, unset, try served(a, configured, thinking, c.route, c.auto));
        try t.expect(std.mem.indexOfScalar(u32, unset, 5) == null);
    };
}

test "thinking request: reasoning_effort auto leaves the server's effort, and named efforts still reach the template" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const auto = ",\"reasoning_effort\":\"auto\"";
    try t.expectEqualSlices(u32, &.{ 0, 4, 6 }, try served(a, "high", true, .chat, auto));
    try t.expectEqualSlices(u32, &.{ 0, 6 }, try served(a, null, true, .chat, auto));
    try t.expectEqualSlices(u32, &.{ 0, 3, 6 }, try served(a, "high", true, .chat, ",\"reasoning_effort\":\"low\""));
    try t.expectEqualSlices(u32, &.{ 0, 3, 6 }, try served(a, null, false, .chat, ",\"reasoning_effort\":\"low\""));
    try t.expectEqualSlices(u32, &.{ 0, 4, 6 }, try served(a, null, false, .chat, ",\"reasoning_effort\":\"high\""));
    try t.expectEqualSlices(u32, &.{ 0, 7 }, try served(a, "high", true, .chat, ",\"reasoning_effort\":\"none\""));
    try t.expectEqualSlices(u32, &.{ 0, 3, 6 }, try served(a, null, false, .responses, ",\"reasoning\":{\"effort\":\"low\"}"));
}

test "thinking request: reasoning_effort auto parses as no effort, and other unknown names are still refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const levels = [_][]const u8{ "high", "low" };
    var cx: @import("errors.zig").Cx = .{ .a = a };
    for ([_][]const u8{
        "{\"reasoning_effort\":\"auto\"}",
        "{\"chat_template_kwargs\":{\"reasoning_effort\":\"auto\"}}",
        "{\"reasoning_effort\":\"auto\",\"chat_template_kwargs\":{\"reasoning_effort\":\"auto\"}}",
    }) |body| {
        const got = try fields.thinkingFields(&cx, (try json.parse(a, body)).ok, &levels);
        try t.expectEqual(@as(?[]const u8, null), got.effort);
        try t.expectEqual(@as(?bool, null), got.enable);
    }
    const kwargs = try fields.thinkingFields(&cx, (try json.parse(a, "{\"reasoning_effort\":\"auto\",\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}")).ok, &levels);
    try t.expectEqualStrings("low", kwargs.effort.?);
    for ([_][]const u8{ "\"Auto\"", "\"AUTO\"", "\"automatic\"", "\"\"", "1", "true" }) |bad| {
        const body = try std.fmt.allocPrint(a, "{{\"reasoning_effort\":{s}}}", .{bad});
        try t.expectError(error.Refused, fields.thinkingFields(&cx, (try json.parse(a, body)).ok, &levels));
        try t.expectEqualStrings("reasoning_effort must be none, minimal, low, medium, high, xhigh or max", cx.message);
    }
}
