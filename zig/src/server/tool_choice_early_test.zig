//! A required or named tool_choice on a backend with no token grammar: its 400 comes before any prompt work.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const model_text = @import("model_text.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const openai = @import("openai.zig");
const chat = @import("chat.zig");
const Cx = @import("errors.zig").Cx;
const TestText = @import("stream_preflight_test.zig").TestText;
const Got = @import("logprobs_test.zig").Got;
const t = std.testing;

var renders: usize = 0;

/// Bytes as tokens; every render counted, the prompt "ab".
const Counting = struct {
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
    fn render(_: *anyopaque, a: std.mem.Allocator, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        renders += 1;
        return .{ .text = try a.dupe(u8, "ab") };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
    fn added(_: *anyopaque, _: u32) bool {
        return false;
    }
};

/// An engine with no token grammar (Info.structures false); nothing here may reach submit.
const NoGrammar = struct {
    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = undefined, .cancel = undefined, .status = undefined, .memory = undefined } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 64 };
    }
};

const tools = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]";

fn body(a: std.mem.Allocator, choice: []const u8, stream: bool) !json.Value {
    const text = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"stream\":{},\"tool_choice\":{s},\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}],{s}}}", .{ stream, choice, tools });
    return (try json.parse(a, text)).ok;
}

fn open(engine: *NoGrammar) !*Server {
    return Server.init(t.allocator, t.io, engine.engine(), Counting.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
}

test "tool choice admission: required and named tool choices without a grammar get 400 with no render, whole and streamed" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var engine: NoGrammar = .{};
    const srv = try open(&engine);
    defer srv.deinit();
    const choices = [_][]const u8{ "\"required\"", "{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}" };
    for (choices) |choice| for ([_]bool{ false, true }) |stream| {
        renders = 0;
        var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
        var got: Got = .{};
        defer got.deinit();
        openai.run(srv, a, got.out(), .{ .conn = &conn }, true, try body(a, choice, stream));
        try t.expectEqual(@as(u16, 400), got.status);
        try t.expect(std.mem.indexOf(u8, got.body, "cannot enforce tool_choice") != null);
        try t.expect(std.mem.indexOf(u8, got.body, srv.backendName()) != null);
        try t.expectEqual(@as(usize, 0), renders); // refused before the prompt renders, tokenizes or compiles
        try t.expectEqual(@as(usize, 0), got.events.items.len); // and before a stream opens
    };
}

test "tool choice admission: auto and none still render and prepare as before" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var engine: NoGrammar = .{};
    const srv = try open(&engine);
    defer srv.deinit();
    const Gone = struct {
        pub fn check(_: @This()) bool {
            return false;
        }
    };
    for ([_][]const u8{ "\"auto\"", "\"none\"" }) |choice| {
        renders = 0;
        var cx: Cx = .{ .a = a };
        const p = try openai.plan(srv, &cx, true, try body(a, choice, false), null, true);
        const prepared = try chat.prepare(srv, &cx, p.input, Gone{});
        defer srv.release(prepared.preparing, prepared.request);
        try t.expect(renders > 0); // the prompt still renders (prepare renders it more than once, as on main)
        try t.expect(prepared.request.structure == null); // no grammar: unconstrained, as today
    }
}
