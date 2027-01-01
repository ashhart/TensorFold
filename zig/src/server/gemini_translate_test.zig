//! Gemini v1beta path parsing, request/response translation and SSE/JSON streaming host tests.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const gemini_route = @import("gemini_route.zig");
const translate_mod = @import("gemini_translate.zig");
const response_mod = @import("gemini_response.zig");
const t = std.testing;

fn parseJson(a: std.mem.Allocator, text: []const u8) json.Value {
    return (json.parse(a, text) catch unreachable).ok;
}

const Capture = struct {
    a: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const c: *Capture = @ptrCast(@alignCast(ctx));
        c.buf.appendSlice(c.a, bytes) catch return error.Closed;
    }

    fn sink(c: *Capture) response_mod.Sink {
        return .{ .ctx = c, .write = write };
    }
};

test "gemini: path parsing accepts valid model ids and rejects traversal, bad escapes and unknown actions" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try t.expect(gemini_route.isGeminiPath("/v1beta/models"));
    try t.expect(gemini_route.isGeminiPath("/v1beta/models/m:generateContent?alt=sse"));
    try t.expect(!gemini_route.isGeminiPath("/v1/models"));

    const l1 = try gemini_route.parseLookup(a, "/v1beta/models/gemini-2.5-pro");
    try t.expectEqualStrings("gemini-2.5-pro", l1.ok);
    const l2 = try gemini_route.parseLookup(a, "/v1beta/models/org%2Fmodel-1");
    try t.expectEqualStrings("org/model-1", l2.ok);
    try t.expect((try gemini_route.parseLookup(a, "/v1beta/models/..")) == .invalid);
    try t.expect((try gemini_route.parseLookup(a, "/v1beta/models/a/../b")) == .invalid);
    try t.expect((try gemini_route.parseLookup(a, "/v1beta/models/bad%ZZ")) == .invalid);
    try t.expect((try gemini_route.parseLookup(a, "/v1beta/models/m:generateContent")) == .invalid);

    const p1 = try gemini_route.parsePost(a, "/v1beta/models/gemini-2.5-flash:generateContent");
    try t.expectEqualStrings("gemini-2.5-flash", p1.ok.model);
    try t.expectEqual(gemini_route.Action.generate_content, p1.ok.action);

    const p2 = try gemini_route.parsePost(a, "/v1beta/models/org%2Fmodel:streamGenerateContent");
    try t.expectEqualStrings("org/model", p2.ok.model);
    try t.expectEqual(gemini_route.Action.stream_generate_content, p2.ok.action);

    try t.expect((try gemini_route.parsePost(a, "/v1beta/models/:generateContent")) == .invalid);
    try t.expect((try gemini_route.parsePost(a, "/v1beta/models/bad%2:generateContent")) == .invalid);
    try t.expect((try gemini_route.parsePost(a, "/v1beta/models/a/../b:generateContent")) == .invalid);
    try t.expect((try gemini_route.parsePost(a, "/v1beta/models/m:unknownMethod")) == .unknown_action);
    try t.expect((try gemini_route.parsePost(a, "/v1beta/models/m")) == .invalid);
    try t.expect((try gemini_route.parsePost(a, "/v1/chat/completions")) == .none);

    try t.expectEqual(gemini_route.ScopeKind.read_or_infer, gemini_route.scopeKind("GET", "/v1beta/models"));
    try t.expectEqual(gemini_route.ScopeKind.read_or_infer, gemini_route.scopeKind("GET", "/v1beta/models/org%2Fm"));
    try t.expectEqual(gemini_route.ScopeKind.none, gemini_route.scopeKind("GET", "/v1beta/models/.."));
    try t.expectEqual(gemini_route.ScopeKind.infer, gemini_route.scopeKind("POST", "/v1beta/models/m:generateContent"));
    try t.expectEqual(gemini_route.ScopeKind.infer, gemini_route.scopeKind("POST", "/v1beta/models/m:streamGenerateContent"));
    try t.expectEqual(gemini_route.ScopeKind.none, gemini_route.scopeKind("POST", "/v1beta/models/m:other"));
    try t.expectEqual(gemini_route.ScopeKind.none, gemini_route.scopeKind("DELETE", "/v1beta/models/m"));
}

test "gemini: request translation maps multi-turn contents, systemInstruction and generationConfig" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };

    const raw = parseJson(a,
        \\{
        \\  "systemInstruction": {"parts": [{"text": "Be concise."}, {"text": "Stay exact."}]},
        \\  "contents": [
        \\    {"parts": [{"text": "Hello"}]},
        \\    {"role": "model", "parts": [{"text": "thinking...", "thought": true}, {"text": "Hi there!"}]},
        \\    {"role": "user", "parts": [{"text": "Sum 2+2"}]}
        \\  ],
        \\  "generationConfig": {
        \\    "temperature": 0.25,
        \\    "topP": 0.9,
        \\    "topK": 32,
        \\    "maxOutputTokens": 64,
        \\    "stopSequences": ["END", "STOP"],
        \\    "seed": 42,
        \\    "responseMimeType": "application/json",
        \\    "responseSchema": {
        \\      "type": "OBJECT",
        \\      "properties": {
        \\        "answer": {"type": "INTEGER"},
        \\        "note": {"type": "STRING", "nullable": true},
        \\        "items": {"type": "ARRAY", "items": {"type": "NUMBER"}}
        \\      },
        \\      "required": ["answer"]
        \\    }
        \\  }
        \\}
    );
    const out = try translate_mod.translate(&cx, raw, "my-model", false);
    const chat = out.chat;
    try t.expectEqualStrings("my-model", chat.get("model").?.string);
    try t.expect(!chat.get("stream").?.bool);
    try t.expectApproxEqAbs(@as(f64, 0.25), chat.get("temperature").?.float, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.9), chat.get("top_p").?.float, 1e-9);
    try t.expectEqualStrings("32", chat.get("top_k").?.int);
    try t.expectEqualStrings("64", chat.get("max_tokens").?.int);
    try t.expectEqualStrings("42", chat.get("seed").?.int);
    try t.expectEqual(@as(usize, 2), chat.get("stop").?.array.len);

    const msgs = chat.get("messages").?.array;
    try t.expectEqual(@as(usize, 4), msgs.len);
    try t.expectEqualStrings("system", msgs[0].strField("role").?);
    try t.expectEqualStrings("Be concise.\nStay exact.", msgs[0].strField("content").?);
    try t.expectEqualStrings("user", msgs[1].strField("role").?);
    try t.expectEqualStrings("Hello", msgs[1].strField("content").?);
    try t.expectEqualStrings("assistant", msgs[2].strField("role").?);
    try t.expectEqualStrings("Hi there!", msgs[2].strField("content").?);
    try t.expectEqualStrings("thinking...", msgs[2].strField("reasoning_content").?);
    try t.expectEqualStrings("user", msgs[3].strField("role").?);

    const rf = chat.get("response_format").?;
    try t.expectEqualStrings("json_schema", rf.strField("type").?);
    const schema = rf.get("json_schema").?.get("schema").?;
    try t.expectEqualStrings("object", schema.strField("type").?);
    const props = schema.get("properties").?;
    try t.expectEqualStrings("integer", props.get("answer").?.strField("type").?);
    const note_type = props.get("note").?.get("type").?.array;
    try t.expectEqual(@as(usize, 2), note_type.len);
    try t.expectEqualStrings("string", note_type[0].string);
    try t.expectEqualStrings("null", note_type[1].string);
    try t.expect(props.get("note").?.get("nullable") == null);
    try t.expectEqualStrings("array", props.get("items").?.strField("type").?);
    try t.expectEqualStrings("number", props.get("items").?.get("items").?.strField("type").?);
}

test "gemini: snake_case system_instruction and json_object without responseSchema translate cleanly" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    const raw = parseJson(a,
        \\{
        \\  "system_instruction": {"parts": [{"text": "JSON only"}]},
        \\  "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        \\  "generationConfig": {"responseMimeType": "application/json"}
        \\}
    );
    const out = try translate_mod.translate(&cx, raw, "m", true);
    try t.expect(out.chat.get("stream").?.bool);
    try t.expectEqualStrings("system", out.chat.get("messages").?.array[0].strField("role").?);
    try t.expectEqualStrings("json_object", out.chat.get("response_format").?.strField("type").?);
}

test "gemini: tools, toolConfig AUTO/ANY/NONE and functionCall/functionResponse FIFO id correlation" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };

    const raw = parseJson(a,
        \\{
        \\  "contents": [
        \\    {"role": "user", "parts": [{"text": "Check weather in Paris"}]},
        \\    {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]},
        \\    {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp_c": 18}}}]}
        \\  ],
        \\  "tools": [{
        \\    "functionDeclarations": [
        \\      {"name": "get_weather", "description": "Fetch weather", "parameters": {"type": "OBJECT", "properties": {"city": {"type": "STRING"}}, "required": ["city"]}},
        \\      {"name": "get_time", "description": "Fetch time"}
        \\    ]
        \\  }],
        \\  "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["get_weather"]}}
        \\}
    );
    const out = try translate_mod.translate(&cx, raw, "m", false);
    const msgs = out.chat.get("messages").?.array;
    try t.expectEqual(@as(usize, 3), msgs.len);
    const assistant_tc = msgs[1].get("tool_calls").?.array[0];
    const call_id = assistant_tc.strField("id").?;
    try t.expectEqualStrings("call_1", call_id);
    try t.expectEqualStrings("get_weather", assistant_tc.get("function").?.strField("name").?);
    try t.expectEqualStrings("tool", msgs[2].strField("role").?);
    try t.expectEqualStrings(call_id, msgs[2].strField("tool_call_id").?);
    try t.expect(std.mem.indexOf(u8, msgs[2].strField("content").?, "18") != null);

    const tools = out.chat.get("tools").?.array;
    try t.expectEqual(@as(usize, 1), tools.len);
    try t.expectEqualStrings("object", tools[0].get("function").?.get("parameters").?.strField("type").?);
    const tc = out.chat.get("tool_choice").?;
    try t.expectEqualStrings("function", tc.strField("type").?);
    try t.expectEqualStrings("get_weather", tc.get("function").?.strField("name").?);

    // NONE and AUTO modes
    const raw_none = parseJson(a,
        \\{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f"}]}],"toolConfig":{"functionCallingConfig":{"mode":"NONE"}}}
    );
    try t.expectEqualStrings("none", (try translate_mod.translate(&cx, raw_none, "m", false)).chat.strField("tool_choice").?);

    const raw_auto = parseJson(a,
        \\{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f"}]}],"toolConfig":{"functionCallingConfig":{"mode":"AUTO"}}}
    );
    try t.expectEqualStrings("auto", (try translate_mod.translate(&cx, raw_auto, "m", false)).chat.strField("tool_choice").?);
}

test "gemini: invalid request payloads are refused with 400" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bad_cases = [_][]const u8{
        "[]",
        "{}",
        "{\"contents\":[]}",
        "{\"contents\":[{\"role\":\"admin\",\"parts\":[{\"text\":\"x\"}]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{}]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"functionCall\":{\"name\":\"f\"}}]}]}",
        "{\"contents\":[{\"role\":\"model\",\"parts\":[{\"functionResponse\":{\"name\":\"f\",\"response\":{}}}]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\",\"thought\":true}]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}],\"generationConfig\":{\"maxOutputTokens\":0}}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}],\"generationConfig\":{\"maxOutputTokens\":9223372036854775808}}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}],\"generationConfig\":{\"responseSchema\":{\"type\":\"OBJECT\"}}}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}],\"generationConfig\":{\"responseMimeType\":\"text/xml\"}}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"googleSearch\":{}}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}],\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"ANY\"}}}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"functionDeclarations\":[{\"name\":\"f\"}]}],\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"AUTO\",\"allowedFunctionNames\":[\"f\"]}}}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}],\"systemInstruction\":{\"parts\":[{\"text\":\"a\"}]},\"system_instruction\":{\"parts\":[{\"text\":\"b\"}]}}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}],\"execution_witness\":true}",
    };
    for (bad_cases) |raw_text| {
        var cx: errors.Cx = .{ .a = a };
        try t.expectError(error.Refused, translate_mod.translate(&cx, parseJson(a, raw_text), "m", false));
        try t.expectEqual(@as(u16, 400), cx.status());
    }
}

test "gemini: non-streaming completion maps thought, text, functionCall, finishReason and usageMetadata" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const openai_reply = parseJson(a,
        \\{
        \\  "choices": [{
        \\    "index": 0,
        \\    "finish_reason": "tool_calls",
        \\    "message": {
        \\      "role": "assistant",
        \\      "reasoning_content": "Need weather first.",
        \\      "content": "Checking...",
        \\      "tool_calls": [{"id": "call_9", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]
        \\    }
        \\  }],
        \\  "usage": {
        \\    "prompt_tokens": 120,
        \\    "completion_tokens": 30,
        \\    "total_tokens": 150,
        \\    "prompt_tokens_details": {"cached_tokens": 80}
        \\  }
        \\}
    );
    var problem: ?[]const u8 = null;
    const out = try response_mod.completion(a, "fake-model", openai_reply, &problem);
    const cand = out.get("candidates").?.array[0];
    try t.expectEqualStrings("STOP", cand.strField("finishReason").?);
    const parts = cand.get("content").?.get("parts").?.array;
    try t.expectEqual(@as(usize, 3), parts.len);
    try t.expectEqualStrings("Need weather first.", parts[0].strField("text").?);
    try t.expect(parts[0].get("thought").?.bool);
    try t.expectEqualStrings("Checking...", parts[1].strField("text").?);
    const fc = parts[2].get("functionCall").?;
    try t.expectEqualStrings("get_weather", fc.strField("name").?);
    try t.expectEqualStrings("Paris", fc.get("args").?.strField("city").?);

    const meta = out.get("usageMetadata").?;
    try t.expectEqualStrings("120", meta.get("promptTokenCount").?.int);
    try t.expectEqualStrings("30", meta.get("candidatesTokenCount").?.int);
    try t.expectEqualStrings("150", meta.get("totalTokenCount").?.int);
    try t.expectEqualStrings("80", meta.get("cachedContentTokenCount").?.int);

    try t.expectEqualStrings("MAX_TOKENS", response_mod.finishReason("length"));
    try t.expectEqualStrings("OTHER", response_mod.finishReason("content_filter"));
}

test "gemini: StreamWriter emits SSE frames without [DONE] and valid JSON array streams" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    for ([_]response_mod.WireFormat{ .sse, .json_array }) |fmt| {
        var cap: Capture = .{ .a = a };
        var sw: response_mod.StreamWriter = .{ .sink = cap.sink(), .a = a, .model = "m", .format = fmt };
        try sw.feedEvent(parseJson(a, "{\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"},\"finish_reason\":null}]}"));
        try sw.feedEvent(parseJson(a, "{\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}"));
        try sw.feedEvent(parseJson(a, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\\\"x\\\"}\"}}]},\"finish_reason\":null}]}"));
        try sw.feedEvent(parseJson(a, "{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":4}}}"));
        try sw.feedEvent(null);

        if (fmt == .sse) {
            try t.expect(std.mem.indexOf(u8, cap.buf.items, "data: [DONE]") == null);
            try t.expect(std.mem.startsWith(u8, cap.buf.items, "data: "));
            try t.expect(std.mem.indexOf(u8, cap.buf.items, "\"thought\": true") != null);
            try t.expect(std.mem.indexOf(u8, cap.buf.items, "\"functionCall\"") != null);
            try t.expect(std.mem.indexOf(u8, cap.buf.items, "\"cachedContentTokenCount\": 4") != null);
        } else {
            const parsed = (try json.parse(a, cap.buf.items)).ok;
            try t.expect(parsed == .array);
            try t.expectEqual(@as(usize, 3), parsed.array.len);
            const final = parsed.array[2];
            try t.expectEqualStrings("STOP", final.get("candidates").?.array[0].strField("finishReason").?);
            try t.expectEqualStrings("lookup", final.get("candidates").?.array[0].get("content").?.get("parts").?.array[0].get("functionCall").?.strField("name").?);
            try t.expectEqualStrings("4", final.get("usageMetadata").?.get("cachedContentTokenCount").?.int);
        }
    }
}
