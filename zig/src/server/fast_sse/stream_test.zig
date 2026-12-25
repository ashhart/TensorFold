//! Whole streamed replies from the OpenAI routes, their engine scripted.
const std = @import("std");
const http = @import("../http_conn.zig");
const model_text = @import("../model_text.zig");
const openai = @import("../openai.zig");
const scan = @import("../stream_scan_text.zig");
const wire = @import("../stream_memory_wire_test.zig");
const Server = @import("../server.zig").Server;
const Allocator = std.mem.Allocator;

/// The bytes a client gets for one streamed chat reply of `ids`, `stride` of them in each engine chunk.
fn reply(a: Allocator, text: model_text.Text, ids: []const u32, stride: usize) ![]const u8 {
    var script: wire.Script = .{ .ids = ids, .stride = stride };
    const srv = try Server.init(a, std.testing.io, script.engine(), text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = true, .use_drafts = false }, null);
    defer srv.deinit();
    const body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":4096,\"stream\":true}";
    var headers = [_]http.Header{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }};
    var got: wire.Capture = .{ .a = a };
    var conn: http.Conn = .{ .fd = -1, .peer = "", .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = "/v1/chat/completions", .headers = &headers, .write_hooks = .{ .ctx = &got, .write = wire.Capture.write } };
    openai.post(srv, &conn, a, true);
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

    fn decode(ctx: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        const c: *Counted = @ptrCast(@alignCast(ctx));
        c.decodes += 1;
        return c.bench.text().decode(a, ids);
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
        const sent = try reply(a, once.text(), r.ids, 1);
        n.* = once.decodes;
        // a tokenizer that lends no bytes decodes twice a token, and the client gets as many frames
        var twice: Counted = .{};
        var text = twice.text();
        text.raw = null;
        const before = try reply(a, text, r.ids, 1);
        try std.testing.expect(twice.decodes >= 2 * r.ids.len);
        try std.testing.expectEqual(std.mem.count(u8, before, "data: "), std.mem.count(u8, sent, "data: "));
    }
    try std.testing.expectEqual(decodes[0], decodes[1]);
}
