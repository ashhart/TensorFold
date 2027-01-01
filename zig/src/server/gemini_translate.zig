//! Translates Gemini v1beta GenerateContentRequest bodies onto TensorFold's chat request seam.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

pub const max_schema_depth: usize = 64;

pub const Translated = struct {
    chat: Value,
    format_name: ?[]const u8 = null,
    thinking_sent: bool = false,
};

const PendingCall = struct { name: []const u8, id: []const u8, used: bool = false };

fn eitherField(cx: *Cx, obj: Value, camel: []const u8, snake: []const u8) errors.Refused!?Value {
    const a = obj.field(camel);
    const b = obj.field(snake);
    if (a != null and b != null) return cx.fail(.request, "specify only one of {s} or {s}", .{ camel, snake });
    return a orelse b;
}

fn requireString(cx: *Cx, v: ?Value, name: []const u8, allow_empty: bool) errors.Refused![]const u8 {
    const x = v orelse Value.null;
    if (x != .string or (!allow_empty and x.string.len == 0))
        return cx.fail(.request, "{s} must be a {s}string", .{ name, if (allow_empty) "" else "nonempty " });
    return x.string;
}

fn requireFiniteNumber(cx: *Cx, v: Value, name: []const u8) errors.Refused!Value {
    if (v == .bool) return cx.fail(.request, "{s} must be a finite number", .{name});
    const f = v.float64() orelse return cx.fail(.request, "{s} must be a finite number", .{name});
    if (!std.math.isFinite(f)) return cx.fail(.request, "{s} must be a finite number", .{name});
    return v;
}

fn requireInt(cx: *Cx, v: Value, name: []const u8) errors.Refused!i64 {
    if (v != .int) return cx.fail(.request, "{s} must be an integer", .{name});
    return v.int64() orelse cx.fail(.request, "{s} is out of integer range", .{name});
}

fn normalizeSchemaType(raw: []const u8) []const u8 {
    if (std.mem.eql(u8, raw, "OBJECT")) return "object";
    if (std.mem.eql(u8, raw, "STRING")) return "string";
    if (std.mem.eql(u8, raw, "INTEGER")) return "integer";
    if (std.mem.eql(u8, raw, "NUMBER")) return "number";
    if (std.mem.eql(u8, raw, "BOOLEAN")) return "boolean";
    if (std.mem.eql(u8, raw, "ARRAY")) return "array";
    if (std.mem.eql(u8, raw, "NULL")) return "null";
    return raw;
}

/// Normalizes Gemini OpenAPI-style uppercase types and nullable flags into standard JSON Schema.
pub fn normalizeSchema(cx: *Cx, v: Value, depth: usize) errors.Refused!Value {
    if (depth > max_schema_depth) return cx.refuse("schema nesting exceeds maximum depth");
    const a = cx.a;
    return switch (v) {
        .array => |items| blk: {
            const out = try a.alloc(Value, items.len);
            for (items, out) |item, *slot| slot.* = try normalizeSchema(cx, item, depth + 1);
            break :blk .{ .array = out };
        },
        .object => |obj| blk: {
            const out = try json.newObject(a);
            var nullable = false;
            if (obj.get("nullable")) |nb| {
                if (nb == .bool) nullable = nb.bool;
            }
            for (obj.keys(), obj.values()) |k, val| {
                if (std.mem.eql(u8, k, "nullable") and val == .bool) continue;
                if (std.mem.eql(u8, k, "type") and val == .string) {
                    const mapped = normalizeSchemaType(val.string);
                    if (nullable and !std.mem.eql(u8, mapped, "null")) {
                        const pair = try a.alloc(Value, 2);
                        pair[0] = .{ .string = mapped };
                        pair[1] = .{ .string = "null" };
                        try out.put(a, "type", .{ .array = pair });
                    } else {
                        try out.put(a, "type", .{ .string = mapped });
                    }
                    continue;
                }
                try out.put(a, k, try normalizeSchema(cx, val, depth + 1));
            }
            break :blk .{ .object = out };
        },
        else => v,
    };
}

fn translateSystem(cx: *Cx, sys: Value, out: *std.ArrayList(Value)) errors.Refused!void {
    const a = cx.a;
    if (sys != .object) return cx.refuse("systemInstruction must be an object");
    const parts = sys.get("parts") orelse return cx.refuse("systemInstruction.parts must be an array");
    if (parts != .array) return cx.refuse("systemInstruction.parts must be an array");
    var texts: std.ArrayList([]const u8) = .empty;
    for (parts.array) |part| {
        if (part != .object) return cx.refuse("systemInstruction.parts entries must be objects");
        if (part.field("functionCall") != null or part.field("functionResponse") != null)
            return cx.refuse("systemInstruction accepts text parts only");
        const text = try requireString(cx, part.get("text"), "systemInstruction.parts[].text", true);
        try texts.append(a, text);
    }
    if (texts.items.len == 0) return;
    const msg = try json.newObject(a);
    try msg.put(a, "role", .{ .string = "system" });
    try msg.put(a, "content", .{ .string = try std.mem.join(a, "\n", texts.items) });
    try out.append(a, .{ .object = msg });
}

fn nextCallId(a: Allocator, seq: *usize) Allocator.Error![]const u8 {
    seq.* += 1;
    return std.fmt.allocPrint(a, "call_{d}", .{seq.*});
}

fn matchPendingCall(calls: []PendingCall, name: []const u8) ?[]const u8 {
    for (calls) |*c| {
        if (!c.used and std.mem.eql(u8, c.name, name)) {
            c.used = true;
            return c.id;
        }
    }
    return null;
}

fn translateContents(cx: *Cx, body: Value) errors.Refused!Value {
    const a = cx.a;
    var out: std.ArrayList(Value) = .empty;
    if (try eitherField(cx, body, "systemInstruction", "system_instruction")) |sys| {
        try translateSystem(cx, sys, &out);
    }
    const contents = body.get("contents") orelse return cx.refuse("contents must be a nonempty array");
    if (contents != .array or contents.array.len == 0) return cx.refuse("contents must be a nonempty array");

    var pending_calls: std.ArrayList(PendingCall) = .empty;
    var call_seq: usize = 0;

    for (contents.array) |content| {
        if (content != .object) return cx.refuse("each entry in contents must be an object");
        const role_raw = if (content.field("role")) |r| blk: {
            if (r != .string) return cx.refuse("content.role must be a string");
            break :blk r.string;
        } else "user";
        const is_user = std.mem.eql(u8, role_raw, "user");
        const is_model = std.mem.eql(u8, role_raw, "model");
        const is_fn = std.mem.eql(u8, role_raw, "function");
        if (!is_user and !is_model and !is_fn)
            return cx.refuse("content.role must be user, model or function");

        const parts = content.get("parts") orelse return cx.refuse("content.parts must be a nonempty array");
        if (parts != .array or parts.array.len == 0) return cx.refuse("content.parts must be a nonempty array");

        var texts: std.ArrayList([]const u8) = .empty;
        var thoughts: std.ArrayList([]const u8) = .empty;
        var calls: std.ArrayList(Value) = .empty;

        for (parts.array) |part| {
            if (part != .object) return cx.refuse("content.parts entries must be objects");
            const has_text = part.get("text") != null;
            const has_call = part.field("functionCall") != null;
            const has_resp = part.field("functionResponse") != null;
            const kind_count: u8 = @as(u8, @intFromBool(has_text)) + @as(u8, @intFromBool(has_call)) + @as(u8, @intFromBool(has_resp));
            if (kind_count == 0) return cx.refuse("unsupported or empty content part; expected text, functionCall or functionResponse");
            if (kind_count > 1) return cx.refuse("a content part must contain only one of text, functionCall or functionResponse");

            if (has_text) {
                if (is_fn) return cx.refuse("function role supports functionResponse parts only");
                const txt = try requireString(cx, part.get("text"), "part.text", true);
                var is_thought = false;
                if (part.get("thought")) |th| {
                    if (th != .bool) return cx.refuse("part.thought must be a boolean");
                    is_thought = th.bool;
                }
                if (is_thought) {
                    if (!is_model) return cx.refuse("thought parts are allowed on model turns only");
                    try thoughts.append(a, txt);
                } else {
                    try texts.append(a, txt);
                }
            } else if (has_call) {
                if (!is_model) return cx.refuse("functionCall parts are allowed on model turns only");
                const fc = part.field("functionCall").?;
                if (fc != .object) return cx.refuse("functionCall must be an object");
                const name = try requireString(cx, fc.get("name"), "functionCall.name", false);
                const args = fc.field("args") orelse Value{ .object = try json.newObject(a) };
                if (args != .object) return cx.refuse("functionCall.args must be an object");
                const call_id = if (fc.field("id")) |id_v|
                    try requireString(cx, id_v, "functionCall.id", false)
                else
                    try nextCallId(a, &call_seq);
                try pending_calls.append(a, .{ .name = name, .id = call_id });

                const func = try json.newObject(a);
                try func.put(a, "name", .{ .string = name });
                try func.put(a, "arguments", .{ .string = try json.stringify(a, args, .{ .ascii = false }) });
                const tc = try json.newObject(a);
                try tc.put(a, "id", .{ .string = call_id });
                try tc.put(a, "type", .{ .string = "function" });
                try tc.put(a, "function", .{ .object = func });
                try calls.append(a, .{ .object = tc });
            } else {
                if (is_model) return cx.refuse("functionResponse parts are allowed on user or function turns only");
                const fr = part.field("functionResponse").?;
                if (fr != .object) return cx.refuse("functionResponse must be an object");
                const name = try requireString(cx, fr.get("name"), "functionResponse.name", false);
                const resp = fr.get("response") orelse return cx.refuse("functionResponse.response must be an object");
                if (resp != .object) return cx.refuse("functionResponse.response must be an object");
                const call_id = if (fr.field("id")) |id_v|
                    try requireString(cx, id_v, "functionResponse.id", false)
                else
                    matchPendingCall(pending_calls.items, name) orelse try nextCallId(a, &call_seq);
                const tool_msg = try json.newObject(a);
                try tool_msg.put(a, "role", .{ .string = "tool" });
                try tool_msg.put(a, "tool_call_id", .{ .string = call_id });
                try tool_msg.put(a, "name", .{ .string = name });
                try tool_msg.put(a, "content", .{ .string = try json.stringify(a, resp, .{ .ascii = false }) });
                try out.append(a, .{ .object = tool_msg });
            }
        }

        if (texts.items.len > 0 or calls.items.len > 0 or thoughts.items.len > 0) {
            const msg = try json.newObject(a);
            try msg.put(a, "role", .{ .string = if (is_model) "assistant" else "user" });
            const joined = try std.mem.join(a, "\n", texts.items);
            try msg.put(a, "content", .{ .string = joined });
            if (calls.items.len > 0) try msg.put(a, "tool_calls", .{ .array = calls.items });
            if (thoughts.items.len > 0) try msg.put(a, "reasoning_content", .{ .string = try std.mem.join(a, "", thoughts.items) });
            try out.append(a, .{ .object = msg });
        }
    }
    return .{ .array = out.items };
}

fn translateGenerationConfig(cx: *Cx, cfg: Value, chat: *json.Object, format_name: *?[]const u8, thinking_sent: *bool) errors.Refused!void {
    const a = cx.a;
    if (cfg != .object) return cx.refuse("generationConfig must be an object");
    if (cfg.field("temperature")) |v| try chat.put(a, "temperature", try requireFiniteNumber(cx, v, "generationConfig.temperature"));
    if (try eitherField(cx, cfg, "topP", "top_p")) |v| try chat.put(a, "top_p", try requireFiniteNumber(cx, v, "generationConfig.topP"));
    if (try eitherField(cx, cfg, "topK", "top_k")) |v| {
        const k = try requireInt(cx, v, "generationConfig.topK");
        if (k < 0) return cx.refuse("generationConfig.topK must be a non-negative integer");
        try chat.put(a, "top_k", v);
    }
    if (try eitherField(cx, cfg, "maxOutputTokens", "max_output_tokens")) |v| {
        const n = try requireInt(cx, v, "generationConfig.maxOutputTokens");
        if (n <= 0) return cx.refuse("generationConfig.maxOutputTokens must be a positive integer");
        try chat.put(a, "max_tokens", v);
    }
    if (cfg.field("seed")) |v| {
        _ = try requireInt(cx, v, "generationConfig.seed");
        try chat.put(a, "seed", v);
    }
    if (try eitherField(cx, cfg, "presencePenalty", "presence_penalty")) |v|
        try chat.put(a, "presence_penalty", try requireFiniteNumber(cx, v, "generationConfig.presencePenalty"));
    if (try eitherField(cx, cfg, "frequencyPenalty", "frequency_penalty")) |v|
        try chat.put(a, "frequency_penalty", try requireFiniteNumber(cx, v, "generationConfig.frequencyPenalty"));
    if (try eitherField(cx, cfg, "candidateCount", "candidate_count")) |v| {
        const n = try requireInt(cx, v, "generationConfig.candidateCount");
        if (n != 1) return cx.refuse("generationConfig.candidateCount must be 1");
    }
    if (try eitherField(cx, cfg, "stopSequences", "stop_sequences")) |stops| {
        if (stops != .array) return cx.refuse("generationConfig.stopSequences must be an array of nonempty strings");
        if (stops.array.len > 64) return cx.refuse("generationConfig.stopSequences is limited to 64 strings");
        for (stops.array) |s| if (s != .string or s.string.len == 0)
            return cx.refuse("generationConfig.stopSequences must be an array of nonempty strings");
        if (stops.array.len > 0) try chat.put(a, "stop", stops);
    }
    const mime_val = try eitherField(cx, cfg, "responseMimeType", "response_mime_type");
    const mime = if (mime_val) |m| try requireString(cx, m, "generationConfig.responseMimeType", false) else null;
    const schema_a = try eitherField(cx, cfg, "responseSchema", "response_schema");
    const schema_b = cfg.field("responseJsonSchema");
    if (schema_a != null and schema_b != null) return cx.refuse("specify only one of responseSchema or responseJsonSchema");
    const schema = schema_a orelse schema_b;
    if (mime) |m| {
        if (std.mem.eql(u8, m, "application/json")) {
            const rf = try json.newObject(a);
            if (schema) |sc| {
                if (sc != .object) return cx.refuse("generationConfig.responseSchema must be an object");
                const normalized = try normalizeSchema(cx, sc, 0);
                const js = try json.newObject(a);
                try js.put(a, "name", .{ .string = "response" });
                try js.put(a, "schema", normalized);
                try js.put(a, "strict", .{ .bool = true });
                try rf.put(a, "type", .{ .string = "json_schema" });
                try rf.put(a, "json_schema", .{ .object = js });
                format_name.* = "generationConfig.responseSchema";
            } else {
                try rf.put(a, "type", .{ .string = "json_object" });
                format_name.* = "generationConfig.responseMimeType";
            }
            try chat.put(a, "response_format", .{ .object = rf });
        } else if (std.mem.eql(u8, m, "text/plain")) {
            if (schema != null) return cx.refuse("generationConfig.responseSchema requires responseMimeType \"application/json\"");
        } else {
            return cx.refuse("unsupported generationConfig.responseMimeType; expected \"text/plain\" or \"application/json\"");
        }
    } else if (schema != null) {
        return cx.refuse("generationConfig.responseSchema requires responseMimeType \"application/json\"");
    }
    if (try eitherField(cx, cfg, "thinkingConfig", "thinking_config")) |tc| {
        if (tc != .object) return cx.refuse("generationConfig.thinkingConfig must be an object");
        if (try eitherField(cx, tc, "includeThoughts", "include_thoughts")) |inc| {
            if (inc != .bool) return cx.refuse("thinkingConfig.includeThoughts must be a boolean");
        }
        if (try eitherField(cx, tc, "thinkingBudget", "thinking_budget")) |bv| {
            const budget = try requireInt(cx, bv, "thinkingConfig.thinkingBudget");
            if (budget < 0) return cx.refuse("thinkingConfig.thinkingBudget must be non-negative");
            const kwargs = try json.newObject(a);
            try kwargs.put(a, "enable_thinking", .{ .bool = budget > 0 });
            try chat.put(a, "chat_template_kwargs", .{ .object = kwargs });
            if (budget == 0) {
                try chat.put(a, "reasoning_effort", .{ .string = "none" });
            } else {
                try chat.put(a, "thinking_budget", bv);
            }
            thinking_sent.* = true;
        }
    }
}

fn translateToolsAndConfig(cx: *Cx, body: Value, chat: *json.Object) errors.Refused!void {
    const a = cx.a;
    var declared: std.ArrayList(Value) = .empty;
    var names: std.ArrayList([]const u8) = .empty;

    if (body.field("tools")) |tools_val| {
        if (tools_val != .array) return cx.refuse("tools must be an array");
        for (tools_val.array) |tool| {
            if (tool != .object) return cx.refuse("each entry in tools must be an object");
            for (tool.object.keys()) |k| {
                if (!std.mem.eql(u8, k, "functionDeclarations") and !std.mem.eql(u8, k, "function_declarations"))
                    return cx.fail(.request, "unsupported tool field \"{s}\"; only functionDeclarations are supported", .{k});
            }
            const decls = (try eitherField(cx, tool, "functionDeclarations", "function_declarations")) orelse continue;
            if (decls != .array) return cx.refuse("tools[].functionDeclarations must be an array");
            for (decls.array) |decl| {
                if (decl != .object) return cx.refuse("each functionDeclaration must be an object");
                const name = try requireString(cx, decl.get("name"), "functionDeclaration.name", false);
                const params_raw = decl.field("parameters") orelse decl.field("parametersJsonSchema");
                const params: Value = if (params_raw) |p| blk: {
                    if (p != .object) return cx.refuse("functionDeclaration.parameters must be an object");
                    break :blk try normalizeSchema(cx, p, 0);
                } else blk: {
                    const empty = try json.newObject(a);
                    try empty.put(a, "type", .{ .string = "object" });
                    try empty.put(a, "properties", .{ .object = try json.newObject(a) });
                    break :blk .{ .object = empty };
                };
                const func = try json.newObject(a);
                try func.put(a, "name", .{ .string = name });
                if (decl.field("description")) |d|
                    try func.put(a, "description", .{ .string = try requireString(cx, d, "functionDeclaration.description", true) });
                try func.put(a, "parameters", params);
                const entry = try json.newObject(a);
                try entry.put(a, "type", .{ .string = "function" });
                try entry.put(a, "function", .{ .object = func });
                try declared.append(a, .{ .object = entry });
                try names.append(a, name);
            }
        }
    }

    if (try eitherField(cx, body, "toolConfig", "tool_config")) |tc| {
        if (tc != .object) return cx.refuse("toolConfig must be an object");
        if (try eitherField(cx, tc, "functionCallingConfig", "function_calling_config")) |fcc| {
            if (fcc != .object) return cx.refuse("toolConfig.functionCallingConfig must be an object");
            const mode_raw = if (fcc.field("mode")) |m| try requireString(cx, m, "functionCallingConfig.mode", false) else "AUTO";
            const is_auto = std.ascii.eqlIgnoreCase(mode_raw, "AUTO");
            const is_any = std.ascii.eqlIgnoreCase(mode_raw, "ANY");
            const is_none = std.ascii.eqlIgnoreCase(mode_raw, "NONE");
            if (!is_auto and !is_any and !is_none)
                return cx.refuse("functionCallingConfig.mode must be AUTO, ANY or NONE");

            const allowed_val = try eitherField(cx, fcc, "allowedFunctionNames", "allowed_function_names");
            var allowed: []const []const u8 = &.{};
            if (allowed_val) |av| {
                if (av != .array) return cx.refuse("functionCallingConfig.allowedFunctionNames must be an array of nonempty strings");
                const list = try a.alloc([]const u8, av.array.len);
                for (av.array, list) |item, *slot| slot.* = try requireString(cx, item, "allowedFunctionNames[]", false);
                allowed = list;
            }
            if (allowed.len > 0 and !is_any)
                return cx.refuse("allowedFunctionNames is only valid when functionCallingConfig.mode is ANY");

            if (is_none) {
                try chat.put(a, "tool_choice", .{ .string = "none" });
            } else if (is_auto) {
                if (declared.items.len > 0) try chat.put(a, "tool_choice", .{ .string = "auto" });
            } else {
                if (declared.items.len == 0) return cx.refuse("functionCallingConfig.mode ANY requires declared tools");
                if (allowed.len == 0) {
                    try chat.put(a, "tool_choice", .{ .string = "required" });
                } else {
                    var filtered: std.ArrayList(Value) = .empty;
                    for (allowed) |want| {
                        var found = false;
                        for (declared.items, names.items) |tool_entry, tool_name| {
                            if (std.mem.eql(u8, tool_name, want)) {
                                try filtered.append(a, tool_entry);
                                found = true;
                                break;
                            }
                        }
                        if (!found) return cx.fail(.request, "allowedFunctionNames requested unknown tool '{s}'", .{want});
                    }
                    declared = filtered;
                    if (allowed.len == 1) {
                        const fn_obj = try json.newObject(a);
                        try fn_obj.put(a, "name", .{ .string = allowed[0] });
                        const choice = try json.newObject(a);
                        try choice.put(a, "type", .{ .string = "function" });
                        try choice.put(a, "function", .{ .object = fn_obj });
                        try chat.put(a, "tool_choice", .{ .object = choice });
                    } else {
                        try chat.put(a, "tool_choice", .{ .string = "required" });
                    }
                }
            }
        }
    }

    if (declared.items.len > 0) try chat.put(a, "tools", .{ .array = declared.items });
}

/// Translates a Gemini GenerateContentRequest into a TensorFold chat request.
pub fn translate(cx: *Cx, body: Value, model: []const u8, stream: bool) errors.Refused!Translated {
    const a = cx.a;
    if (body != .object) return cx.refuse("request body must be an object");
    if (json.truthyField(body, "execution_witness"))
        return cx.refuse("execution_witness is supported on /v1/chat/completions and /v1/completions only");
    const chat = try json.newObject(a);
    try chat.put(a, "model", .{ .string = model });
    try chat.put(a, "messages", try translateContents(cx, body));
    try chat.put(a, "stream", .{ .bool = stream });

    var format_name: ?[]const u8 = null;
    var thinking_sent = false;
    if (try eitherField(cx, body, "generationConfig", "generation_config")) |cfg| {
        try translateGenerationConfig(cx, cfg, chat, &format_name, &thinking_sent);
    }
    try translateToolsAndConfig(cx, body, chat);
    return .{ .chat = .{ .object = chat }, .format_name = format_name, .thinking_sent = thinking_sent };
}
