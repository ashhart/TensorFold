//! The shared Qwen reply split and Inkling's token-aware channel parser, with thinking on and off.
const std = @import("std");
const json = @import("json");
const fx = @import("inkling2_fake.zig");
const inkling = @import("inkling2_reply.zig");
const samples = @import("tool_schema_normalize_test.zig");
const reply = @import("reply_text.zig");
const tool_parse = @import("tool_parse.zig");

test "schema normalization: Qwen4 and Qwen3.8 shared thinking split preserves normalized calls" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const offered = try samples.offered(a, true);
    // Both families use the same think delimiter and JSON tool envelope in the shared reply path.
    for ([_][]const u8{ "qwen4", "qwen3.8" }) |_| for ([_]bool{ false, true }) |thinking| {
        const body = "<tool_call>" ++ samples.payload ++ "</tool_call>";
        const raw = if (thinking) "plan</think>" ++ body else body;
        const split = try reply.splitThinking(a, raw, true, .{ .open = "", .close = "</think>", .optional = !thinking });
        try std.testing.expectEqualStrings(if (thinking) "plan" else "", split.reasoning);
        const parsed = try tool_parse.parse(a, split.answer, offered, null);
        const args = parsed.calls.?[0].get("function").?.get("arguments").?.string;
        try std.testing.expectEqualStrings(samples.expected, try json.stringify(a, (try json.parse(a, args)).ok, .{ .compact = true }));
    };
}

test "Inkling 2 parse: schema normalization: thinking on/off and token-prefix streaming parity" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |thinking| for ([_]bool{ false, true }) |on| {
        var pieces: std.ArrayList(fx.Piece) = .empty;
        if (thinking) try pieces.appendSlice(a, &.{ fx.message_model, fx.content_thinking, fx.plain(50, "plan"), fx.end_message });
        try pieces.appendSlice(a, &.{ fx.message_model, fx.content_tool_json });
        const payload = "{\"name\":\"lookup\",\"args\":{\"n\":\"10\",\"yes\":\"true\",\"xs\":\"[\\\"1\\\",2]\"}}";
        for (payload, 0..) |_, i| try pieces.append(a, fx.plain(@intCast(1000 + i), payload[i .. i + 1]));
        try pieces.append(a, fx.end_message);
        const tools = try samples.offered(a, on);
        const whole = try fx.parse(a, pieces.items, tools);
        try std.testing.expectEqualStrings(if (thinking) "plan" else "", whole.reasoning);
        const want = if (on) samples.expected else "{\"n\":\"10\",\"yes\":\"true\",\"xs\":\"[\\\"1\\\",2]\"}";
        try fx.expectCall(whole.calls, 0, "lookup", want);
        var fake: fx.Fake = .{ .pieces = pieces.items };
        var stream = try inkling.Stream.init(a, fake.text());
        const ids = try a.alloc(u32, pieces.items.len);
        for (pieces.items, ids) |piece, *id| id.* = piece.id;
        for (1..ids.len + 1) |end| {
            const partial = try stream.extend(ids[0..end], tools);
            if (end < ids.len) try std.testing.expect(partial.calls == null or partial.calls.?.len == 0);
        }
        const done = try stream.done();
        try fx.expectCall(done.calls, 0, "lookup", want);
    };
}
