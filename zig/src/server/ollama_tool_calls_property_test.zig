//! Ollama tool-call streaming across varying response and fragment sizes.
const std = @import("std");
const e2e = @import("ollama_e2e_test.zig");
const t = std.testing;

test "ollama HTTP: generated chunk sizes preserve nested call arguments and exactly one terminal row" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var engine: e2e.Engine = .{};
    var h: e2e.Harness = .{};
    try h.start(&engine, null);
    defer h.deinit();
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}}]";
    const values = [_][]const u8{ "New York", "Lima", "Z" };
    for (1..values.len + 1) |count| {
        var text: std.ArrayList(u8) = .empty;
        try text.appendSlice(a, "<think>plan</think>\nChecking.");
        for (values[0..count]) |v| try text.print(a, "<tool_call>{{\"name\":\"lookup\",\"arguments\":{{\"q\":\"{s}\"}}}}</tool_call>", .{v});
        engine.reply_text = text.items;
        for ([_]usize{ 1, 3, 11, 31 }) |chunk| for ([_]bool{ false, true }) |streamed| {
            engine.chunk_size = chunk;
            const request = try std.fmt.allocPrint(a, "{{\"model\":\"fake-model\",\"messages\":[{{\"role\":\"user\",\"content\":\"H\"}}],\"think\":true,\"stream\":{},\"tools\":{s}}}", .{ streamed, tools });
            const reply = try h.ask(a, "/api/chat", null, request);
            try t.expect(e2e.statusIs(reply, 200));
            const rows = try e2e.lines(a, e2e.bodyOf(reply));
            var seen: usize = 0;
            var thoughts: std.ArrayList(u8) = .empty;
            for (rows, 0..) |row, i| {
                try t.expectEqual(i + 1 == rows.len, row.get("done").?.bool);
                const message = row.get("message").?;
                try thoughts.appendSlice(a, message.strField("thinking") orelse "");
                if (message.get("tool_calls")) |calls| for (calls.array) |call| {
                    try t.expect(seen < count);
                    const f = call.get("function").?;
                    try t.expectEqualStrings("lookup", f.strField("name").?);
                    try t.expectEqualStrings(values[seen], f.get("arguments").?.strField("q").?);
                    seen += 1;
                };
            }
            if (seen != count) return error.GeneratedOllamaCallsLost;
            try t.expectEqualStrings("plan", thoughts.items);
            const last = rows[rows.len - 1];
            try t.expectEqualStrings("tool_calls", last.strField("done_reason").?);
            try t.expect((last.get("eval_count").?.int64() orelse 0) > 0);
        };
    }
}
