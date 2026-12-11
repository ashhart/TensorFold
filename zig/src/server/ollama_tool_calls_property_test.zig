//! Ollama tool-call streaming across varying response and fragment sizes.
const std = @import("std");
const json = @import("json");
const e2e = @import("ollama_e2e_test.zig");
const t = std.testing;

test "ollama HTTP: chat tools and thinking work in whole and streaming modes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var engine: e2e.Engine = .{
        .reply_text = "<think>plan</think>\nChecking.<tool_call><function=lookup><parameter=city>Rome</parameter></function></tool_call><tool_call><function=weather><parameter=unit>C</parameter></function></tool_call>",
        .chunk_size = 7,
    };
    var h: e2e.Harness = .{};
    try h.start(&engine, null);
    defer h.deinit();
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}},{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"unit\":{\"type\":\"string\"}}}}}]";

    const whole_req = try std.fmt.allocPrint(a, "{{\"model\":\"fake-model\",\"messages\":[{{\"role\":\"user\",\"content\":\"H\"}}],\"think\":true,\"stream\":false,\"tools\":{s}}}", .{tools});
    const whole_reply = try h.ask(a, "/api/chat", null, whole_req);
    try t.expect(e2e.statusIs(whole_reply, 200));
    const whole_rows = try e2e.lines(a, e2e.bodyOf(whole_reply));
    try t.expectEqual(@as(usize, 1), whole_rows.len);
    const wr = whole_rows[0];
    try t.expect(wr.get("done").?.bool);
    try t.expectEqualStrings("tool_calls", wr.strField("done_reason").?);
    const wm = wr.get("message").?;
    try t.expectEqualStrings("plan", wm.strField("thinking") orelse return error.MissingThinking);
    try t.expectEqualStrings("Checking.", wm.strField("content").?);
    const wc = wm.get("tool_calls").?.array;
    try t.expectEqual(@as(usize, 2), wc.len);
    try t.expectEqualStrings("0", wc[0].get("function").?.get("index").?.int);
    try t.expectEqualStrings("lookup", wc[0].get("function").?.strField("name").?);
    try t.expectEqualStrings("Rome", wc[0].get("function").?.get("arguments").?.strField("city").?);
    try t.expectEqualStrings("1", wc[1].get("function").?.get("index").?.int);
    try t.expectEqualStrings("weather", wc[1].get("function").?.strField("name").?);
    try t.expectEqualStrings("C", wc[1].get("function").?.get("arguments").?.strField("unit").?);
    for ([_][]const u8{ "prompt_eval_count", "eval_count", "prompt_eval_duration", "eval_duration", "token_ids" }) |key|
        try t.expect(wr.get(key) != null);

    const stream_req = try std.fmt.allocPrint(a, "{{\"model\":\"fake-model\",\"messages\":[{{\"role\":\"user\",\"content\":\"H\"}}],\"think\":true,\"stream\":true,\"tools\":{s}}}", .{tools});
    const stream_reply = try h.ask(a, "/api/chat", null, stream_req);
    try t.expect(e2e.statusIs(stream_reply, 200));
    const stream_rows = try e2e.lines(a, e2e.bodyOf(stream_reply));
    try t.expect(stream_rows.len >= 3);
    var thought: std.ArrayList(u8) = .empty;
    var prose: std.ArrayList(u8) = .empty;
    var sc: []json.Value = &.{};
    for (stream_rows[0 .. stream_rows.len - 1]) |row| {
        try t.expect(!row.get("done").?.bool);
        const msg = row.get("message").?;
        try thought.appendSlice(a, msg.strField("thinking") orelse "");
        try prose.appendSlice(a, msg.strField("content") orelse "");
        if (msg.get("tool_calls")) |tc| sc = tc.array;
    }
    try t.expectEqualStrings("plan", thought.items);
    try t.expectEqualStrings("Checking.", prose.items);
    try t.expectEqual(@as(usize, 2), sc.len);
    try t.expectEqualStrings("0", sc[0].get("function").?.get("index").?.int);
    try t.expectEqualStrings("lookup", sc[0].get("function").?.strField("name").?);
    try t.expectEqualStrings("Rome", sc[0].get("function").?.get("arguments").?.strField("city").?);
    try t.expectEqualStrings("1", sc[1].get("function").?.get("index").?.int);
    try t.expectEqualStrings("weather", sc[1].get("function").?.strField("name").?);
    try t.expectEqualStrings("C", sc[1].get("function").?.get("arguments").?.strField("unit").?);
    const final = stream_rows[stream_rows.len - 1];
    try t.expect(final.get("done").?.bool);
    try t.expectEqualStrings("", final.get("message").?.strField("content").?);
    try t.expectEqualStrings("tool_calls", final.strField("done_reason").?);
    for ([_][]const u8{ "prompt_eval_count", "eval_count", "prompt_eval_duration", "eval_duration", "token_ids" }) |key|
        try t.expect(final.get(key) != null);
}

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
