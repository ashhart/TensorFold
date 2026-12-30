//! Ollama translation host tests: options, refusals, body shapes and NDJSON framing.
const std = @import("std");
const json = @import("json");
const ollama = @import("ollama.zig");
const errors = @import("errors.zig");
const t = std.testing;

fn body(a: std.mem.Allocator, text: []const u8) json.Value {
    return (json.parse(a, text) catch unreachable).ok;
}

const Capture = struct {
    a: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const c: *Capture = @ptrCast(@alignCast(ctx));
        c.buf.appendSlice(c.a, bytes) catch return error.Closed;
    }

    fn sink(c: *Capture) ollama.Sink {
        return .{ .ctx = c, .write = write };
    }

    fn lines(c: *const Capture) ![]json.Value {
        var out: std.ArrayList(json.Value) = .empty;
        var it = std.mem.splitScalar(u8, c.buf.items, '\n');
        while (it.next()) |line| {
            if (line.len == 0) continue;
            const parsed = try json.parse(c.a, line);
            if (parsed != .ok) return error.BadNdjson;
            try out.append(c.a, parsed.ok);
        }
        return out.items;
    }
};

test "ollama options map onto the chat request and think becomes a template kwarg" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    const raw = body(a,
        \\{"model":"m","messages":[{"role":"user","content":"H"}],"think":true,"options":{"temperature":0.3,"top_k":20,"top_p":0.9,"min_p":0.1,"num_predict":7,"seed":4,"presence_penalty":0.2,"frequency_penalty":0.3}}
    );
    const chat = try ollama.chatBody(a, "local-model", 4096, raw, &cx);
    try t.expectEqualStrings("local-model", chat.get("model").?.string);
    try t.expect(chat.get("return_token_ids").?.bool);
    try t.expectApproxEqAbs(@as(f64, 0.3), chat.get("temperature").?.float, 1e-9);
    try t.expectEqualStrings("7", chat.get("max_tokens").?.int);
    try t.expect(chat.get("chat_template_kwargs").?.get("enable_thinking").?.bool);
}

test "ollama refuses unsupported options by name and a num_ctx past the window" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    for ([_][]const u8{ "mirostat", "repeat_penalty", "tfs_z", "num_ctx" }) |option| {
        cx.message = "";
        const text = std.fmt.allocPrint(a, "{{\"prompt\":\"H\",\"options\":{{\"{s}\":{s}}}}}", .{ option, if (std.mem.eql(u8, option, "num_ctx")) "8192" else "1" }) catch unreachable;
        try t.expectError(error.Refused, ollama.chatBody(a, "local-model", 4096, body(a, text), &cx));
        if (std.mem.eql(u8, option, "num_ctx"))
            try t.expect(std.mem.indexOf(u8, cx.message, "context window") != null)
        else
            try t.expect(std.mem.indexOf(u8, cx.message, option) != null);
    }
}

test "ollama generate prompt and system become chat messages" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    const raw = body(a, "{\"prompt\":\"H\",\"system\":\"rules\"}");
    const chat = try ollama.chatBody(a, "local-model", 4096, raw, &cx);
    const messages = chat.get("messages").?.array;
    try t.expectEqual(@as(usize, 2), messages.len);
    try t.expectEqualStrings("system", messages[0].get("role").?.string);
    try t.expectEqualStrings("rules", messages[0].get("content").?.string);
    try t.expectEqualStrings("user", messages[1].get("role").?.string);
    try t.expectEqualStrings("H", messages[1].get("content").?.string);
}

test "ollama whole reply translates reasoning to thinking, preserves content, and parses multiple tool calls" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cap: Capture = .{ .a = a };
    var wire: ollama.Wire = .{ .sink = cap.sink(), .a = a, .model = "local-model", .created = 1700000000 };
    const reply = body(a,
        \\{"choices":[{"index":0,"message":{"role":"assistant","content":"Checking both now.","reasoning_content":"Need Rome weather and status.","tool_calls":[{"id":"call_0","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Rome\",\"days\":3,\"metrics\":true,\"nested\":{\"lang\":\"it\"}}"}},{"id":"call_1","type":"function","function":{"name":"ping","arguments":""}},{"id":"call_2","type":"function","function":{"name":"status","arguments":{"region":"eu"}}},{"id":"call_3","type":"function","function":{"name":"broken","arguments":"{truncated"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":18,"completion_tokens":4},"tensorfold":{"prefill_seconds":0.02,"seconds":0.05,"token_ids":[10,20,30,40]}}
    );
    wire.feedReply(200, reply);
    const rows = try cap.lines();
    try t.expectEqual(@as(usize, 1), rows.len);
    const row = rows[0];
    try t.expect(row.get("done").?.bool);
    try t.expectEqualStrings("tool_calls", row.strField("done_reason").?);
    try t.expectEqualStrings("18", row.get("prompt_eval_count").?.int);
    try t.expectEqualStrings("4", row.get("eval_count").?.int);
    try t.expectEqual(@as(usize, 4), row.get("token_ids").?.array.len);
    try t.expectEqualStrings("20000000", row.get("prompt_eval_duration").?.int);
    try t.expectEqualStrings("50000000", row.get("eval_duration").?.int);
    const msg = row.get("message").?;
    try t.expectEqualStrings("assistant", msg.strField("role").?);
    try t.expectEqualStrings("Checking both now.", msg.strField("content").?);
    try t.expectEqualStrings("Need Rome weather and status.", msg.strField("thinking").?);
    const calls = msg.get("tool_calls").?.array;
    try t.expectEqual(@as(usize, 3), calls.len);
    for (calls, [_][]const u8{ "0", "1", "2" }) |call, want_idx| {
        try t.expect(call.get("type") == null);
        const f = call.get("function").?;
        try t.expectEqualStrings(want_idx, f.get("index").?.int);
        try t.expect(f.get("arguments").? == .object);
    }
    try t.expectEqualStrings("call_0", calls[0].strField("id").?);
    try t.expectEqualStrings("lookup", calls[0].get("function").?.strField("name").?);
    const args0 = calls[0].get("function").?.get("arguments").?;
    try t.expectEqualStrings("Rome", args0.strField("city").?);
    try t.expectEqualStrings("3", args0.get("days").?.int);
    try t.expect(args0.get("metrics").?.bool);
    try t.expectEqualStrings("it", args0.get("nested").?.strField("lang").?);
    try t.expectEqualStrings("ping", calls[1].get("function").?.strField("name").?);
    try t.expectEqual(@as(usize, 0), calls[1].get("function").?.get("arguments").?.object.count());
    try t.expectEqualStrings("status", calls[2].get("function").?.strField("name").?);
    try t.expectEqualStrings("eu", calls[2].get("function").?.get("arguments").?.strField("region").?);
}

test "ollama whole reply handles null content, plain replies without optional fields, and generate thinking" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var cap_null: Capture = .{ .a = a };
    var w_null: ollama.Wire = .{ .sink = cap_null.sink(), .a = a, .model = "m", .created = 0 };
    w_null.feedReply(200, body(a,
        \\{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c0","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"a\"}"}}]},"finish_reason":"tool_calls"}]}
    ));
    const null_msg = (try cap_null.lines())[0].get("message").?;
    try t.expectEqualStrings("", null_msg.strField("content").?);
    try t.expect(null_msg.get("thinking") == null);
    try t.expectEqualStrings("a", null_msg.get("tool_calls").?.array[0].get("function").?.get("arguments").?.strField("q").?);

    var cap_plain: Capture = .{ .a = a };
    var w_plain: ollama.Wire = .{ .sink = cap_plain.sink(), .a = a, .model = "m", .created = 0 };
    w_plain.feedReply(200, body(a,
        \\{"choices":[{"message":{"role":"assistant","content":"Hello"},"finish_reason":"stop"}]}
    ));
    const plain_msg = (try cap_plain.lines())[0].get("message").?;
    try t.expectEqualStrings("Hello", plain_msg.strField("content").?);
    try t.expect(plain_msg.get("thinking") == null);
    try t.expect(plain_msg.get("tool_calls") == null);

    var cap_gen: Capture = .{ .a = a };
    var w_gen: ollama.Wire = .{ .sink = cap_gen.sink(), .a = a, .model = "m", .created = 0, .generate = true };
    w_gen.feedReply(200, body(a,
        \\{"choices":[{"message":{"role":"assistant","content":"42","reasoning_content":"step 1"},"finish_reason":"stop"}]}
    ));
    const gen_row = (try cap_gen.lines())[0];
    try t.expectEqualStrings("42", gen_row.strField("response").?);
    try t.expectEqualStrings("step 1", gen_row.strField("thinking").?);
    try t.expect(gen_row.get("message") == null);
}

test "ollama stream assembles multi-fragment interleaved tool calls with thinking, content and metadata" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cap: Capture = .{ .a = a };
    var wire: ollama.Wire = .{ .sink = cap.sink(), .a = a, .model = "local-model", .created = 1700000000, .streaming = true };
    const chunks = [_][]const u8{
        \\{"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{"reasoning_content":"First "},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{"reasoning":"plan."},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{"reasoning_content":" Done.","content":"Looking "},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{"content":"up Rome."},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"lookup","arguments":"{\"city\":"}}]},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"weather","arguments":"{\"unit\":"}}]},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Ro"}}]},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"C\",\"days\":2}"}}]},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"me\",\"exact\":true}"}}]},"finish_reason":null}]}
        ,
        \\{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"tensorfold":{"prefill_seconds":0.01,"seconds":0.03,"token_ids":[1,2,3,4,5]}}
        ,
        \\{"choices":[],"usage":{"prompt_tokens":21,"completion_tokens":5}}
        ,
    };
    for (chunks) |raw| try wire.feedEvent(body(a, raw));
    try wire.feedEvent(null);

    const rows = try cap.lines();
    try t.expectEqual(@as(usize, 6), rows.len);
    var thinking: std.ArrayList(u8) = .empty;
    var content: std.ArrayList(u8) = .empty;
    var call_rows: usize = 0;
    var calls: []json.Value = &.{};
    for (rows[0 .. rows.len - 1]) |row| {
        try t.expect(!row.get("done").?.bool);
        const msg = row.get("message").?;
        try content.appendSlice(a, msg.strField("content") orelse "");
        try thinking.appendSlice(a, msg.strField("thinking") orelse "");
        if (msg.get("tool_calls")) |tc| {
            call_rows += 1;
            calls = tc.array;
        }
    }
    try t.expectEqualStrings("First plan. Done.", thinking.items);
    try t.expectEqualStrings("Looking up Rome.", content.items);
    try t.expectEqual(@as(usize, 1), call_rows);
    try t.expectEqual(@as(usize, 2), calls.len);
    try t.expectEqualStrings("call_a", calls[0].strField("id").?);
    try t.expectEqualStrings("0", calls[0].get("function").?.get("index").?.int);
    try t.expectEqualStrings("lookup", calls[0].get("function").?.strField("name").?);
    const args0 = calls[0].get("function").?.get("arguments").?;
    try t.expectEqualStrings("Rome", args0.strField("city").?);
    try t.expect(args0.get("exact").?.bool);
    try t.expectEqualStrings("call_b", calls[1].strField("id").?);
    try t.expectEqualStrings("1", calls[1].get("function").?.get("index").?.int);
    try t.expectEqualStrings("weather", calls[1].get("function").?.strField("name").?);
    const args1 = calls[1].get("function").?.get("arguments").?;
    try t.expectEqualStrings("C", args1.strField("unit").?);
    try t.expectEqualStrings("2", args1.get("days").?.int);

    const final = rows[rows.len - 1];
    try t.expect(final.get("done").?.bool);
    try t.expectEqualStrings("", final.get("message").?.strField("content").?);
    try t.expect(final.get("message").?.get("thinking") == null);
    try t.expect(final.get("message").?.get("tool_calls") == null);
    try t.expectEqualStrings("tool_calls", final.strField("done_reason").?);
    try t.expectEqualStrings("21", final.get("prompt_eval_count").?.int);
    try t.expectEqualStrings("5", final.get("eval_count").?.int);
    try t.expectEqual(@as(usize, 5), final.get("token_ids").?.array.len);
    try t.expectEqualStrings("10000000", final.get("prompt_eval_duration").?.int);
    try t.expectEqualStrings("30000000", final.get("eval_duration").?.int);
}

test "ollama stream error drops partial tool calls and ends with error line" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cap: Capture = .{ .a = a };
    var wire: ollama.Wire = .{ .sink = cap.sink(), .a = a, .model = "m", .created = 0, .streaming = true };
    try wire.feedEvent(body(a,
        \\{"choices":[{"delta":{"reasoning_content":"step"},"finish_reason":null}]}
    ));
    try wire.feedEvent(body(a,
        \\{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"lookup","arguments":"{\"city\":"}}]},"finish_reason":null}]}
    ));
    try wire.feedEvent(body(a,
        \\{"error":{"message":"boom"}}
    ));
    try wire.feedEvent(null);
    const rows = try cap.lines();
    try t.expectEqual(@as(usize, 2), rows.len);
    try t.expectEqualStrings("step", rows[0].get("message").?.strField("thinking").?);
    try t.expectEqualStrings("boom", rows[1].strField("error").?);
    for (rows) |row| {
        if (row.get("done")) |d| try t.expect(!d.bool);
        if (row.get("message")) |m| try t.expect(m.get("tool_calls") == null);
    }
}

test "ollama truncated stream only returns calls with complete argument objects" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cap: Capture = .{ .a = a };
    var wire: ollama.Wire = .{ .sink = cap.sink(), .a = a, .model = "m", .created = 0, .streaming = true };
    try wire.feedEvent(body(a,
        \\{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"ok","arguments":"{}"}},{"index":1,"function":{"name":"broken","arguments":"{\"key\":"}},{"index":2,"function":{"name":"cut","arguments":""}},{"index":3,"function":{"name":"array","arguments":"[]"}}]},"finish_reason":"length"}]}
    ));
    try wire.feedEvent(null);
    const rows = try cap.lines();
    try t.expectEqual(@as(usize, 2), rows.len);
    const calls = rows[0].get("message").?.get("tool_calls").?.array;
    try t.expectEqual(@as(usize, 1), calls.len);
    try t.expectEqualStrings("ok", calls[0].get("function").?.strField("name").?);
    try t.expectEqualStrings("length", rows[1].strField("done_reason").?);
}

test "ollama stops and seed pass through unchanged" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    const raw = body(a, "{\"prompt\":\"H\",\"options\":{\"stop\":[\"END\"],\"seed\":9,\"top_k\":40}}");
    const chat = try ollama.chatBody(a, "local-model", 4096, raw, &cx);
    try t.expectEqual(@as(usize, 1), chat.get("stop").?.array.len);
    try t.expectEqualStrings("9", chat.get("seed").?.int);
    try t.expectEqualStrings("40", chat.get("top_k").?.int);
}

test "ollama maps json format and tools, and refuses unknown fields by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    const mapped = body(a,
        \\{"prompt":"H","format":"json","tools":[{"type":"function","function":{"name":"lookup"}}],"tool_choice":"auto","stream":false}
    );
    const chat = try ollama.chatBody(a, "local-model", 4096, mapped, &cx);
    try t.expectEqualStrings("json_object", chat.get("response_format").?.get("type").?.string);
    try t.expectEqual(@as(usize, 1), chat.get("tools").?.array.len);
    try t.expect(chat.get("stream").?.bool == false);
    for ([_][]const u8{ "format", "tools", "images", "stream" }) |field| {
        cx.message = "";
        const raw = body(a, try std.fmt.allocPrint(a, "{{\"prompt\":\"H\",\"{s}\":{s}}}", .{ field, if (std.mem.eql(u8, field, "format")) "\"xml\"" else if (std.mem.eql(u8, field, "tools")) "{}" else if (std.mem.eql(u8, field, "images")) "[]" else "\"yes\"" }));
        try t.expectError(error.Refused, ollama.chatBody(a, "local-model", 4096, raw, &cx));
        try t.expect(std.mem.indexOf(u8, cx.message, field) != null);
    }
}

test "ollama legacy /api/embeddings translates prompt and refuses unknown fields by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    const mapped = try ollama.legacyEmbedBody(a, body(a, "{\"model\":\"bge-m3\",\"prompt\":\"hello\"}"), &cx);
    try t.expectEqualStrings("hello", mapped.get("input").?.string);
    try t.expectEqualStrings("bge-m3", mapped.get("model").?.string);
    try t.expectError(error.Refused, ollama.legacyEmbedBody(a, body(a, "{\"model\":\"bge-m3\"}"), &cx));
    try t.expectError(error.Refused, ollama.legacyEmbedBody(a, body(a, "{\"prompt\":123}"), &cx));
    try t.expectError(error.Refused, ollama.legacyEmbedBody(a, body(a, "{\"model\":123,\"prompt\":\"hi\"}"), &cx));
    for ([_][]const u8{ "options", "keep_alive", "truncate" }) |field| {
        cx.message = "";
        const raw = try std.fmt.allocPrint(a, "{{\"prompt\":\"hi\",\"{s}\":1}}", .{field});
        try t.expectError(error.Refused, ollama.legacyEmbedBody(a, body(a, raw), &cx));
        try t.expect(std.mem.indexOf(u8, cx.message, field) != null);
    }
}

test "security: ollama refuses overflowing num_ctx past the context window" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "{\"prompt\":\"H\",\"options\":{\"num_ctx\":999999999999999999999999999999}}",
        "{\"prompt\":\"H\",\"options\":{\"num_ctx\":1e20}}",
    }) |raw| {
        var cx: errors.Cx = .{ .a = a };
        try t.expectError(error.Refused, ollama.chatBody(a, "local-model", 4096, body(a, raw), &cx));
        try t.expect(std.mem.indexOf(u8, cx.message, "context window") != null);
    }
}

test "security: ollama clamps non-finite or huge durations without panicking" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cap: Capture = .{ .a = a };
    var wire: ollama.Wire = .{ .sink = cap.sink(), .a = a, .model = "m", .created = 0 };
    const reply = body(a, "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"tensorfold\":{\"prefill_seconds\":1e20,\"seconds\":10000000000}}");
    wire.feedReply(200, reply);
    const row = (try cap.lines())[0];
    try t.expectEqualStrings("9223372036854775807", row.get("prompt_eval_duration").?.int);
    try t.expectEqualStrings("9223372036854775807", row.get("eval_duration").?.int);
    var cap2: Capture = .{ .a = a };
    var wire2: ollama.Wire = .{ .sink = cap2.sink(), .a = a, .model = "m", .created = 0 };
    const obj = try json.newObject(a);
    const tf = try json.newObject(a);
    try tf.put(a, "prefill_seconds", .{ .float = std.math.nan(f64) });
    try tf.put(a, "seconds", .{ .float = std.math.inf(f64) });
    try obj.put(a, "tensorfold", .{ .object = tf });
    wire2.feedReply(200, .{ .object = obj });
    const row2 = (try cap2.lines())[0];
    try t.expectEqualStrings("0", row2.get("prompt_eval_duration").?.int);
    try t.expectEqualStrings("0", row2.get("eval_duration").?.int);
}

test "ollama tool history converts only assistant calls and links unique tool names" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    const raw = body(a,
        \\{"messages":[
        \\{"role":"assistant","tool_calls":[
        \\{"id":"c1","function":{"name":"paint","index":0,"arguments":{"color": "GREEN","opts": [true,null]}}},
        \\{"id":"c2","type":"function","function":{"name":"ping","arguments":"{ }"}},
        \\{"id":"c3","type":null,"function":{"name":"ping","arguments":[1,2]}}]},
        \\{"role":"tool","tool_name":"paint","content":"painted"},
        \\{"role":"tool","tool_name":"paint","tool_call_id":"explicit","content":"painted"},
        \\{"role":"tool","tool_name":"ping","content":"ambiguous"},
        \\{"role":"user","content":"again"},
        \\{"role":"tool","tool_name":"paint","content":"stale"}]}
    );
    const translated = try ollama.chatBody(a, "local-model", 4096, raw, &cx);
    const msgs = translated.get("messages").?.array;
    const calls = msgs[0].get("tool_calls").?.array;
    try t.expectEqualStrings("function", calls[0].strField("type").?);
    try t.expectEqualStrings("c1", calls[0].strField("id").?);
    const func = calls[0].get("function").?;
    try t.expectEqualStrings("paint", func.strField("name").?);
    try t.expectEqualStrings("0", func.get("index").?.int);
    try t.expectEqualStrings("{\"color\":\"GREEN\",\"opts\":[true,null]}", func.strField("arguments").?);
    try t.expectEqualStrings("{ }", calls[1].get("function").?.strField("arguments").?);
    try t.expect(calls[2].get("type").? == .null);
    try t.expect(calls[2].get("function").?.get("arguments").? == .array);
    try t.expectEqualStrings("c1", msgs[1].strField("tool_call_id").?);
    try t.expectEqualStrings("explicit", msgs[2].strField("tool_call_id").?);
    try t.expect(msgs[3].get("tool_call_id") == null and msgs[5].get("tool_call_id") == null);
}
