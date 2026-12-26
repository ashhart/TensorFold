//! Whole streamed replies from the OpenAI routes, their engine scripted.
const std = @import("std");
const json = @import("json");
const ids = @import("../ids.zig");
const http = @import("../http_conn.zig");
const model_text = @import("../model_text.zig");
const openai = @import("../openai.zig");
const ClientOut = @import("../openai_client.zig").ClientOut;
const scan = @import("../stream_scan_text.zig");
const wire = @import("../stream_memory_wire_test.zig");
const Server = @import("../server.zig").Server;
const Allocator = std.mem.Allocator;

const Ask = struct {
    stride: usize = 1, // tokens in each engine chunk
    chat: bool = true,
    more: []const u8 = "", // further request fields
    trees: bool = false, // every chunk built as a tree, as an output that takes no text frames has them
    gpa: ?Allocator = null, // the connection's own allocator
};
/// The tool the bench's reply calls; the loop guard keeps its text on the chat sink.
const tools = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\"}}}],\"tool_loop_threshold\":3";

/// The bytes a client gets for one streamed reply of `tokens`.
fn reply(a: Allocator, text: model_text.Text, tokens: []const u32, ask: Ask) ![]const u8 {
    var script: wire.Script = .{ .ids = tokens, .stride = ask.stride };
    const srv = try Server.init(a, std.testing.io, script.engine(), text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = true, .use_drafts = false }, null);
    defer srv.deinit();
    srv.tool_ids = .of(ids.test_key_text); // so two servers name a call alike
    const input = if (ask.chat) "\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]" else "\"prompt\":\"x\"";
    const body = (try json.parse(a, try std.fmt.allocPrint(a, "{{\"model\":\"m\",{s},\"max_tokens\":4096,\"stream\":true{s}}}", .{ input, ask.more }))).ok;
    var got: wire.Capture = .{ .a = a };
    var conn: http.Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = ask.gpa orelse a, .version = "HTTP/1.1", .write_hooks = .{ .ctx = &got, .write = wire.Capture.write } };
    var client: ClientOut = .{ .conn = &conn, .a = a };
    var out = client.out();
    var table = out.vt.*;
    if (ask.trees) table.text = null;
    out.vt = &table;
    openai.run(srv, a, out, .{ .conn = &conn }, ask.chat, body);
    try std.testing.expect(std.mem.startsWith(u8, got.bytes.items, "HTTP/1.1 200") and std.mem.endsWith(u8, got.bytes.items, "data: [DONE]\n\n"));
    return got.bytes.items;
}

/// The bench's tokenizer, counting its decodes.
const Counted = struct {
    bench: scan.Text = .{},
    table: model_text.Text.VTable = undefined,
    decodes: usize = 0,

    fn text(c: *Counted) model_text.Text {
        var t = c.bench.text();
        c.table = t.vtable.*;
        c.table.decode = decode;
        t.vtable = &c.table;
        t.ctx = c;
        return t;
    }

    fn decode(ctx: *anyopaque, a: Allocator, tokens: []const u32) Allocator.Error![]u8 {
        const c: *Counted = @ptrCast(@alignCast(ctx));
        c.decodes += 1;
        return c.bench.text().decode(a, tokens);
    }
};

test "Server recovery: a chat stream decodes as often for a long reply as for a short one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var decodes: [2]usize = undefined;
    for (&decodes, [_]usize{ 6, 40 }) |*n, words| {
        const r = try scan.reply(a, .none, .{ .reasoning = words, .content = words, .value = 0 }, null);
        var once: Counted = .{};
        const sent = try reply(a, once.text(), r.ids, .{});
        n.* = once.decodes;
        // a tokenizer that lends no bytes decodes twice a token, and the client gets as many frames
        var twice: Counted = .{};
        var text = twice.text();
        text.raw = null;
        const before = try reply(a, text, r.ids, .{});
        try std.testing.expect(twice.decodes >= 2 * r.ids.len);
        try std.testing.expectEqual(std.mem.count(u8, before, "data: "), std.mem.count(u8, sent, "data: "));
    }
    try std.testing.expectEqual(decodes[0], decodes[1]);
}

/// A stream's frames up to its last chunk, which times the reply, with the reply's id and clock blanked.
fn steady(a: Allocator, sent: []const u8) ![]const u8 {
    const from = std.mem.indexOf(u8, sent, "data: ") orelse return error.NoFrames;
    const all = sent[from..std.mem.lastIndexOf(u8, sent, "data: {").?];
    const first = (try json.parse(a, all["data: ".len..std.mem.indexOfScalar(u8, all, '\n').?])).ok;
    const unnamed = try std.mem.replaceOwned(u8, a, all, first.strField("id").?, "ID");
    const clock = try std.fmt.allocPrint(a, "\"created\": {s},", .{first.get("created").?.int});
    return std.mem.replaceOwned(u8, a, unnamed, clock, "\"created\": 0,");
}

test "Server recovery: text frames send a stream the bytes its trees would, on both routes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var bench: scan.Text = .{};
    const spoken = try scan.reply(a, .none, .{ .reasoning = 12, .content = 12, .value = 0 }, null);
    const calling = try scan.reply(a, .qwen, .{ .reasoning = 6, .content = 6, .value = 6 }, null);
    // quotes, a newline, a control byte, an emoji token by token, a byte no text holds, and the frame's own mark
    const odd = try std.mem.concat(a, u32, &.{ spoken.ids[0..3], &.{scan.think_end}, try bench.text().encode(a, "\"\\\n\x01\u{1f600}\xff@\"@\" end", false), &.{scan.eos} });
    for ([_]struct { []const u32, Ask }{
        .{ spoken.ids, .{} },
        .{ spoken.ids, .{ .stride = 5 } },
        .{ odd, .{} },
        .{ odd, .{ .chat = false } },
        .{ calling.ids, .{ .more = tools } },
        .{ spoken.ids, .{ .more = ",\"stream_options\":{\"tensorfold_token_stream_version\":1}" } },
    }) |case| {
        const frames = try steady(a, try reply(a, bench.text(), case[0], case[1]));
        var ask = case[1];
        ask.trees = true;
        try std.testing.expectEqualStrings(try steady(a, try reply(a, bench.text(), case[0], ask)), frames);
        try std.testing.expect(std.mem.count(u8, frames, "data: {") > 4);
    }
}

test "Server recovery: a longer stream asks the connection's allocator for no more memory calls" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var bench: scan.Text = .{};
    for ([_]Ask{ .{}, .{ .chat = false }, .{ .more = tools } }) |plain| {
        var calls: [2]usize = undefined;
        for (&calls, [_]usize{ 4, 40 }) |*n, words| {
            const r = try scan.reply(a, .none, .{ .reasoning = words, .content = words, .value = 0 }, null);
            var counted: std.testing.FailingAllocator = .init(a, .{});
            var ask = plain;
            ask.gpa = counted.allocator();
            _ = try reply(a, bench.text(), r.ids, ask);
            n.* = counted.allocations;
        }
        // a tree's frame has an arena of its own: 72 more words in trees would be 72 more calls or more
        try std.testing.expect(calls[0] > 0 and calls[1] < calls[0] + 9);
    }
}
