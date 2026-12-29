//! Anthropic Messages requests as the chat requests that run them (``anthropic_translate.translate``).
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const pyrepr = @import("pyrepr.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

fn string(cx: *Cx, value: ?Value, name: []const u8, empty: bool) errors.Refused![]const u8 {
    const v = value orelse Value.null;
    if (v != .string or (!empty and v.string.len == 0)) return cx.fail(.request, "{s} must be a {s}string", .{ name, if (empty) "" else "nonempty " });
    return v.string;
}

fn parts(cx: *Cx, value: ?Value) errors.Refused![]const Value {
    const v = value orelse Value.null;
    if (v == .string) {
        const one = try cx.a.alloc(Value, 1);
        one[0] = try textPart(cx.a, v.string);
        return one;
    }
    if (v != .array) return cx.refuse("content must be a string or an array of content blocks");
    for (v.array) |p| if (p != .object) return cx.refuse("content must be a string or an array of content blocks");
    return v.array;
}

const textPart = @import("messages.zig").textPart;

fn image(cx: *Cx, block: Value) errors.Refused!Value {
    const a = cx.a;
    const source = block.get("source") orelse Value.null;
    if (source != .object) return cx.refuse("image.source must be an object");
    var url: []const u8 = undefined;
    if (source.typeIs("base64")) {
        const media = try string(cx, source.get("media_type"), "image.source.media_type", false);
        const ok = for ([_][]const u8{ "image/jpeg", "image/png", "image/gif", "image/webp", "image/bmp", "image/tiff" }) |m| {
            if (std.mem.eql(u8, m, media)) break true;
        } else false;
        if (!ok) return cx.refuse("unsupported image media_type");
        url = try std.fmt.allocPrint(a, "data:{s};base64,{s}", .{ media, try string(cx, source.get("data"), "image.source.data", false) });
    } else if (source.typeIs("url")) {
        url = try string(cx, source.get("url"), "image.source.url", false);
    } else return cx.refuse("image.source.type must be base64 or url; file IDs are unsupported");
    const inner = try json.newObject(a);
    try inner.put(a, "url", .{ .string = url });
    const o = try json.newObject(a);
    try o.put(a, "type", .{ .string = "image_url" });
    try o.put(a, "image_url", .{ .object = inner });
    return .{ .object = o };
}

fn document(cx: *Cx, block: Value) errors.Refused!Value {
    const a = cx.a;
    const source = block.get("source") orelse Value.null;
    if (source != .object) return cx.refuse("document.source must be an object");
    var file_data: []const u8 = undefined;
    if (source.typeIs("base64")) {
        const media = try string(cx, source.get("media_type"), "document.source.media_type", false);
        if (!std.mem.eql(u8, media, "application/pdf")) return cx.refuse("unsupported document media_type; only application/pdf is supported");
        file_data = try std.fmt.allocPrint(a, "data:{s};base64,{s}", .{ media, try string(cx, source.get("data"), "document.source.data", false) });
    } else if (source.typeIs("url")) {
        const u = try string(cx, source.get("url"), "document.source.url", false);
        if (!std.ascii.startsWithIgnoreCase(std.mem.trim(u8, u, " \t\r\n"), "data:"))
            return cx.refuse("URLs are not accepted for PDF inputs; send inline base64 or a data:application/pdf;base64,... URL");
        file_data = u;
    } else return cx.refuse("document.source.type must be base64 or url; file IDs are unsupported");
    const inner = try json.newObject(a);
    try inner.put(a, "file_data", .{ .string = file_data });
    const o = try json.newObject(a);
    try o.put(a, "type", .{ .string = "file" });
    try o.put(a, "file", .{ .object = inner });
    return .{ .object = o };
}

fn roleIs(v: Value, names: []const []const u8) bool {
    const r = v.get("role") orelse return false;
    if (r != .string) return false;
    for (names) |n| if (std.mem.eql(u8, n, r.string)) return true;
    return false;
}

/// Attach only a suffix of complete reminder blocks after the final tool result in this user turn.
fn attachReminders(a: std.mem.Allocator, result: Value, parts_in: []const Value) !bool {
    const open = "<system-reminder>";
    const close = "</system-reminder>";
    var texts: std.ArrayList([]const u8) = .empty;
    for (parts_in) |part| {
        if (!part.typeIs("text")) return false;
        const t = std.mem.trim(u8, part.get("text").?.string, " \t\r\n");
        if (t.len == 0) continue;
        if (!std.mem.startsWith(u8, t, open) or !std.mem.endsWith(u8, t, close)) return false;
        if (std.mem.indexOf(u8, t, close).? != t.len - close.len) return false;
        try texts.append(a, t);
    }
    if (texts.items.len == 0) return false;
    const joined = try std.mem.join(a, "\n\n", texts.items);
    const prev = result.get("content").?;
    switch (prev) {
        .string => |text| {
            const merged = if (text.len == 0) joined else try std.mem.concat(a, u8, &.{ text, "\n\n", joined });
            try result.object.put(a, "content", .{ .string = merged });
        },
        .array => |items| {
            var arr: std.ArrayList(Value) = .empty;
            try arr.appendSlice(a, items);
            const piece = if (items.len == 0) joined else try std.mem.concat(a, u8, &.{ "\n\n", joined });
            try arr.append(a, try textPart(a, piece));
            try result.object.put(a, "content", .{ .array = arr.items });
        },
        else => return false,
    }
    return true;
}

fn messages(cx: *Cx, value: ?Value, system: ?Value) errors.Refused!Value {
    const a = cx.a;
    const list = value orelse Value.null;
    if (list != .array or list.array.len == 0) return cx.refuse("messages must be a nonempty array");
    var out: std.ArrayList(Value) = .empty;
    if (system) |sys| if (sys != .null) {
        const ps = try parts(cx, sys);
        for (ps) |p| if (!p.typeIs("text")) return cx.refuse("system accepts text blocks only");
        var joined: std.ArrayList(u8) = .empty;
        for (ps, 0..) |p, i| {
            if (i > 0) try joined.appendSlice(a, "\n\n");
            try joined.appendSlice(a, try string(cx, p.get("text"), "system.text", true));
        }
        const m = try json.newObject(a);
        try m.put(a, "role", .{ .string = "system" });
        try m.put(a, "content", .{ .string = joined.items });
        try out.append(a, .{ .object = m });
    };
    for (list.array, 0..) |message, index| {
        if (message != .object or !roleIs(message, &.{ "user", "assistant", "system", "developer" }))
            return cx.refuse("message role must be user, assistant, system or developer");
        const role = message.get("role").?.string;
        if (std.mem.eql(u8, role, "system")) {
            const previous: Value = if (index > 0) list.array[index - 1] else .{ .object = try json.newObject(a) };
            const following: Value = if (index + 1 < list.array.len) list.array[index + 1] else blk: {
                const f = try json.newObject(a);
                try f.put(a, "role", .{ .string = "assistant" });
                break :blk .{ .object = f };
            };
            if (previous != .object or !roleIs(previous, &.{ "user", "system" }) or following != .object or !roleIs(following, &.{ "assistant", "system" }))
                return cx.refuse("mid-conversation system messages must follow a user turn and precede an assistant or end");
        }
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            const clear = message.get("clear_at");
            const clear_ok = clear == null or clear.? == .null or (clear.? == .string and std.mem.eql(u8, clear.?.string, "never"));
            if (!clear_ok or json.truthyField(message, "output_config")) return cx.refuse("turn-scoped system messages and per-message output_config are unsupported");
        }
        var content: std.ArrayList(Value) = .empty;
        var calls: std.ArrayList(Value) = .empty;
        var thoughts: std.ArrayList(u8) = .empty;
        var any_thought = false;
        var trailing_result: ?Value = null;
        const blocks = try parts(cx, message.get("content"));
        for (blocks) |block| {
            const kind = block.get("type");
            const k = if (kind != null and kind.? == .string) kind.?.string else "";
            const user = std.mem.eql(u8, role, "user");
            const assistant = std.mem.eql(u8, role, "assistant");
            if (std.mem.eql(u8, k, "text")) {
                try content.append(a, try textPart(a, try string(cx, block.get("text"), "text", true)));
            } else if (std.mem.eql(u8, k, "image") and user) {
                try content.append(a, try image(cx, block));
            } else if (std.mem.eql(u8, k, "document") and user) {
                try content.append(a, try document(cx, block));
            } else if (std.mem.eql(u8, k, "thinking") and assistant) {
                try thoughts.appendSlice(a, try string(cx, block.get("thinking"), "thinking", true));
                any_thought = true;
            } else if (std.mem.eql(u8, k, "redacted_thinking") and assistant) {
                return cx.refuse("redacted thinking cannot be decoded by this local model; send plaintext thinking");
            } else if (std.mem.eql(u8, k, "tool_use") and assistant) {
                const arguments = block.get("input") orelse Value.null;
                if (arguments != .object) return cx.refuse("tool_use.input must be an object");
                const id = try string(cx, block.get("id"), "tool_use.id", false);
                const name = try string(cx, block.get("name"), "tool_use.name", false);
                const function = try json.newObject(a);
                try function.put(a, "name", .{ .string = name });
                try function.put(a, "arguments", .{ .string = try json.stringify(a, arguments, .{ .ascii = false }) });
                const call = try json.newObject(a);
                try call.put(a, "id", .{ .string = id });
                try call.put(a, "type", .{ .string = "function" });
                try call.put(a, "function", .{ .object = function });
                try calls.append(a, .{ .object = call });
            } else if (std.mem.eql(u8, k, "tool_result") and user) {
                var texts: std.ArrayList([]const u8) = .empty;
                var result_parts: std.ArrayList(Value) = .empty;
                var has_image = false;
                var has_reference = false;
                for (try parts(cx, block.get("content") orelse Value{ .string = "" })) |part| {
                    if (part.typeIs("text")) {
                        const t = try string(cx, part.get("text"), "tool_result.text", true);
                        try texts.append(a, t);
                        try result_parts.append(a, try textPart(a, t));
                    } else if (part.typeIs("image")) {
                        try result_parts.append(a, try image(cx, part));
                        has_image = true;
                    } else if (part.typeIs("document")) {
                        try result_parts.append(a, try document(cx, part));
                        has_image = true;
                    } else if (part.typeIs("tool_reference")) {
                        const name = try string(cx, part.get("tool_name"), "tool_reference.tool_name", false);
                        const ref = try json.newObject(a);
                        try ref.put(a, "type", .{ .string = "tool_reference" });
                        try ref.put(a, "name", .{ .string = name });
                        try result_parts.append(a, .{ .object = ref });
                        has_reference = true;
                    } else return cx.fail(.request, "unsupported tool_result content type {s}", .{try pyrepr.repr(a, part.get("type"))});
                }
                var text = try std.mem.join(a, "\n", texts.items);
                if (json.truthyField(block, "is_error")) {
                    text = try std.mem.concat(a, u8, &.{ "Tool error: ", text });
                    try result_parts.insert(a, 0, try textPart(a, "Tool error: "));
                }
                const m = try json.newObject(a);
                try m.put(a, "role", .{ .string = "tool" });
                try m.put(a, "tool_call_id", .{ .string = try string(cx, block.get("tool_use_id"), "tool_use_id", false) });
                try m.put(a, "content", if (has_image or has_reference) .{ .array = result_parts.items } else .{ .string = text });
                try out.append(a, .{ .object = m });
                trailing_result = if (content.items.len == 0) .{ .object = m } else null;
            } else return cx.fail(.request, "unsupported {s} content block type {s}", .{ role, try pyrepr.repr(a, kind) });
        }
        if (trailing_result) |result| {
            if (try attachReminders(a, result, content.items)) continue;
        }
        if (content.items.len > 0 or calls.items.len > 0 or any_thought) {
            const item = try json.newObject(a);
            try item.put(a, "role", .{ .string = role });
            try item.put(a, "content", if (content.items.len > 0) .{ .array = content.items } else .{ .string = "" });
            if (calls.items.len > 0) try item.put(a, "tool_calls", .{ .array = calls.items });
            if (any_thought) try item.put(a, "reasoning_content", .{ .string = thoughts.items });
            try out.append(a, .{ .object = item });
        } else if (blocks.len == 0) {
            const item = try json.newObject(a);
            try item.put(a, "role", .{ .string = role });
            try item.put(a, "content", .{ .string = "" });
            try out.append(a, .{ .object = item });
        }
    }
    return .{ .array = out.items };
}

fn positiveInt(v: ?Value) ?i64 {
    const x = v orelse return null;
    if (x != .int) return null;
    const n = x.int64() orelse return null;
    return if (n > 0) n else null;
}

/// The chat request a Messages request runs as; ``count`` for count_tokens (max_tokens is not required).
pub fn translate(cx: *Cx, body: Value, count: bool) errors.Refused!Value {
    const a = cx.a;
    if (body != .object) return cx.refuse("request body must be an object");
    if (json.truthyField(body, "execution_witness")) return cx.refuse("execution_witness is supported on /v1/chat/completions and /v1/completions only");
    const model = try string(cx, body.get("model"), "model", false);
    const chat = try json.newObject(a);
    try chat.put(a, "model", .{ .string = model });
    const turns = try messages(cx, body.get("messages"), body.get("system"));
    try chat.put(a, "messages", turns);
    if (try @import("prefill.zig").continues(cx, turns)) try chat.put(a, "continue_final_message", .{ .bool = true });
    if (!count) {
        _ = positiveInt(body.get("max_tokens")) orelse return cx.refuse("max_tokens must be a positive integer");
        try chat.put(a, "max_tokens", body.get("max_tokens").?);
    } else try chat.put(a, "max_tokens", .{ .int = "1" });
    if (body.get("stream")) |s| {
        if (s != .bool) return cx.refuse("stream must be a boolean");
        try chat.put(a, "stream", s);
    }
    for ([_][]const u8{ "temperature", "top_p", "top_k", "repetition_penalty", "cache_salt", "keep_seconds", "wsp" }) |k| if (body.get(k)) |v| try chat.put(a, k, v);
    for ([_][]const u8{ "tool_loop_threshold", "tool_boilerplate_draft" }) |k| if (body.get(k)) |v| try chat.put(a, k, v);
    if (body.get("stop_sequences")) |stops| {
        const ok = stops == .array and for (stops.array) |s| {
            if (s != .string or s.string.len == 0) break false;
        } else true;
        if (!ok) return cx.refuse("stop_sequences must be an array of nonempty strings");
        try chat.put(a, "stop", stops);
    }
    var keep_thinking_all = false;
    if (body.field("context_management")) |context| {
        const allowed = (try json.parse(a, "{\"type\": \"clear_thinking_20251015\", \"keep\": \"all\"}")).ok;
        const edits = context.get("edits") orelse Value{ .array = &.{} };
        const ok = context == .object and edits == .array and for (edits.array) |e| {
            if (!json.equal(e, allowed)) break false;
        } else true;
        if (!ok) return cx.refuse("context_management supports clear_thinking with keep: all only");
        keep_thinking_all = edits.array.len > 0;
    }
    for ([_][]const u8{ "container", "mcp_servers", "service_tier" }) |name| if (body.field(name)) |v| {
        const fine = (v == .array and v.array.len == 0) or (v == .string and std.mem.eql(u8, v.string, "auto"));
        if (!fine) return cx.fail(.request, "{s} is not supported by this server", .{name});
    };
    const tools = body.get("tools") orelse Value{ .array = &.{} };
    if (tools != .array) return cx.refuse("tools must be an array");
    var translated: std.ArrayList(Value) = .empty;
    var deferred: usize = 0;
    for (tools.array) |tool| {
        const kind = if (tool == .object) tool.get("type") orelse Value{ .string = "custom" } else Value.null;
        if (tool != .object or kind != .string or !std.mem.eql(u8, kind.string, "custom")) return cx.refuse("only client-defined function tools are supported");
        const name = try string(cx, tool.get("name"), "tool.name", false);
        const schema = tool.get("input_schema") orelse Value.null;
        if (schema != .object) return cx.refuse("tool.input_schema must be an object");
        const function = try json.newObject(a);
        try function.put(a, "name", .{ .string = name });
        try function.put(a, "parameters", schema);
        if (tool.has("description")) try function.put(a, "description", .{ .string = try string(cx, tool.get("description"), "tool.description", true) });
        if (tool.get("defer_loading")) |d| {
            if (d != .bool) return cx.refuse("tool.defer_loading must be a boolean");
            if (d.bool) { // false is the default: the tool translates as it does without the field
                try function.put(a, "defer_loading", d);
                deferred += 1;
            }
        }
        const t = try json.newObject(a);
        try t.put(a, "type", .{ .string = "function" });
        try t.put(a, "function", .{ .object = function });
        try translated.append(a, .{ .object = t });
    }
    if (deferred > 0 and deferred == translated.items.len) return cx.refuse("At least one tool must have defer_loading=false. All tools cannot be deferred.");
    if (translated.items.len > 0) try chat.put(a, "tools", .{ .array = translated.items });
    if (body.field("tool_choice")) |choice| {
        if (choice != .object) return cx.refuse("tool_choice must be an object");
        const kind = choice.get("type");
        const k = if (kind != null and kind.? == .string) kind.?.string else "";
        if (std.mem.eql(u8, k, "auto") or std.mem.eql(u8, k, "none") or std.mem.eql(u8, k, "any")) {
            try chat.put(a, "tool_choice", .{ .string = if (std.mem.eql(u8, k, "any")) "required" else k });
        } else if (std.mem.eql(u8, k, "tool")) {
            const function = try json.newObject(a);
            try function.put(a, "name", .{ .string = try string(cx, choice.get("name"), "tool_choice.name", false) });
            const c = try json.newObject(a);
            try c.put(a, "type", .{ .string = "function" });
            try c.put(a, "function", .{ .object = function });
            try chat.put(a, "tool_choice", .{ .object = c });
        } else return cx.refuse("tool_choice.type must be auto, none, any or tool");
        if (choice.get("disable_parallel_tool_use")) |d| {
            if (d != .bool) return cx.refuse("disable_parallel_tool_use must be a boolean");
            try chat.put(a, "parallel_tool_calls", .{ .bool = !d.bool });
        }
    }
    const config = body.field("output_config") orelse Value{ .object = try json.newObject(a) };
    if (config != .object) return cx.refuse("output_config must be an object");
    if (config.get("effort")) |e| {
        const known = e == .string and for (fields.efforts) |name| {
            if (std.mem.eql(u8, name, e.string)) break true;
        } else false;
        if (!known) return cx.refuse("unsupported output_config.effort");
        try chat.put(a, "reasoning_effort", e);
    }
    if (config.field("format")) |fmt| {
        const schema = fmt.get("schema");
        if (fmt != .object or !fmt.typeIs("json_schema") or schema == null or schema.? != .object) return cx.refuse("output_config.format must be json_schema with a schema object");
        const js = try json.newObject(a);
        try js.put(a, "name", .{ .string = "response" });
        try js.put(a, "schema", schema.?);
        try js.put(a, "strict", .{ .bool = true });
        const rf = try json.newObject(a);
        try rf.put(a, "type", .{ .string = "json_schema" });
        try rf.put(a, "json_schema", .{ .object = js });
        try chat.put(a, "response_format", .{ .object = rf });
    }
    const thinking = body.field("thinking") orelse blk: {
        const d = try json.newObject(a);
        try d.put(a, "type", .{ .string = "disabled" });
        break :blk Value{ .object = d };
    };
    const tk = if (thinking == .object) thinking.get("type") else null;
    const t = if (tk != null and tk.? == .string) tk.?.string else "";
    if (thinking != .object or !(std.mem.eql(u8, t, "disabled") or std.mem.eql(u8, t, "enabled") or std.mem.eql(u8, t, "adaptive")))
        return cx.refuse("thinking.type must be disabled, enabled or adaptive");
    const enabled = !std.mem.eql(u8, t, "disabled");
    const kwargs = try json.newObject(a);
    try kwargs.put(a, "enable_thinking", .{ .bool = enabled });
    if (keep_thinking_all) try kwargs.put(a, "clear_thinking", .{ .bool = false });
    try chat.put(a, "chat_template_kwargs", .{ .object = kwargs });
    if (!enabled) try chat.put(a, "reasoning_effort", .{ .string = "none" });
    if (std.mem.eql(u8, t, "enabled")) {
        const budget = positiveInt(thinking.get("budget_tokens"));
        const limit = if (body.get("max_tokens")) |m| m.int64() orelse std.math.maxInt(i64) else 0;
        if (budget == null or (!count and budget.? >= limit)) return cx.refuse("thinking.budget_tokens must be positive and less than max_tokens");
        try chat.put(a, "thinking_budget", thinking.get("budget_tokens").?);
    }
    return .{ .object = chat };
}

/// Whether the client sent `thinking`; translation fills an absent field as disabled.
pub fn thinkingSent(body: Value) bool {
    return body.field("thinking") != null;
}

/// The refusal field for an output_config.format structure; call after translate.
pub fn formatName(body: Value) ?[]const u8 {
    const config = body.field("output_config") orelse return null;
    if (config != .object) return null;
    return if (config.field("format") != null) "output_config.format" else null;
}

test "document block refuses remote url source" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const body = (try json.parse(cx.a,
        \\{"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "url", "url": "https://example.com/doc.pdf"}}]}]}
    )).ok;
    try std.testing.expectError(error.Refused, translate(&cx, body, false));
    try std.testing.expect(std.mem.indexOf(u8, cx.message, "URLs are not accepted") != null);
}

test "max_tokens rejects overflow and nonpositive boundaries" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const invalid = [_][]const u8{ "9223372036854775808", "-9223372036854775809", "-9223372036854775808", "0", "-1" };
    for (invalid) |limit| {
        const text = try std.fmt.allocPrint(cx.a, "{{\"model\":\"m\",\"max_tokens\":{s},\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}", .{limit});
        const body = (try json.parse(cx.a, text)).ok;
        try std.testing.expectError(error.Refused, translate(&cx, body, false));
        try std.testing.expect(std.mem.indexOf(u8, cx.message, "max_tokens") != null);
    }
    for ([_][]const u8{ "1", "9223372036854775807" }) |limit| {
        const text = try std.fmt.allocPrint(cx.a, "{{\"model\":\"m\",\"max_tokens\":{s},\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}", .{limit});
        const result = try translate(&cx, (try json.parse(cx.a, text)).ok, false);
        try std.testing.expectEqualStrings(limit, result.get("max_tokens").?.int);
    }
    for ([_][]const u8{ "5", "9223372036854775808" }) |budget| {
        const text = try std.fmt.allocPrint(cx.a, "{{\"model\":\"m\",\"max_tokens\":5,\"thinking\":{{\"type\":\"enabled\",\"budget_tokens\":{s}}},\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}", .{budget});
        try std.testing.expectError(error.Refused, translate(&cx, (try json.parse(cx.a, text)).ok, false));
    }
}

test "trailing system-reminder text blocks attach to last tool_result" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };

    const body =
        \\{"model":"m","max_tokens":64,"messages":[
        \\  {"role":"user","content":"list files"},
        \\  {"role":"assistant","content":[
        \\    {"type":"thinking","thinking":"check dir"},
        \\    {"type":"tool_use","id":"t1","name":"ls","input":{}}
        \\  ]},
        \\  {"role":"user","content":[
        \\    {"type":"tool_result","tool_use_id":"t1","content":"a.py\nb.py"},
        \\    {"type":"text","text":"   "},
        \\    {"type":"text","text":"<system-reminder>Keep going.</system-reminder>"}
        \\  ]}
        \\]}
    ;
    const chat = try translate(&cx, (try json.parse(a, body)).ok, false);
    const msgs = chat.get("messages").?.array;
    try std.testing.expectEqual(@as(usize, 3), msgs.len);
    try std.testing.expectEqualStrings("tool", msgs[2].get("role").?.string);
    const tool_text = msgs[2].get("content").?.string;
    try std.testing.expect(std.mem.indexOf(u8, tool_text, "a.py\nb.py") != null);
    try std.testing.expect(std.mem.indexOf(u8, tool_text, "<system-reminder>Keep going.</system-reminder>") != null);

    // Real user text alongside tool_result must still emit a separate user turn.
    const mixed_body =
        \\{"model":"m","max_tokens":64,"messages":[
        \\  {"role":"user","content":[
        \\    {"type":"tool_result","tool_use_id":"t1","content":"ok"},
        \\    {"type":"text","text":"Now do step 2."},
        \\    {"type":"text","text":"<system-reminder>Note</system-reminder>"}
        \\  ]}
        \\]}
    ;
    const mixed_chat = try translate(&cx, (try json.parse(a, mixed_body)).ok, false);
    const mixed_msgs = mixed_chat.get("messages").?.array;
    try std.testing.expectEqual(@as(usize, 2), mixed_msgs.len);
    try std.testing.expectEqualStrings("tool", mixed_msgs[0].get("role").?.string);
    try std.testing.expectEqualStrings("user", mixed_msgs[1].get("role").?.string);

    // Array-content tool_result (e.g. with tool_reference) also absorbs trailing system-reminder.
    const ref_body =
        \\{"model":"m","max_tokens":64,"messages":[
        \\  {"role":"user","content":[
        \\    {"type":"tool_result","tool_use_id":"t2","content":[{"type":"text","text":"found"},{"type":"tool_reference","tool_name":"grep"}]},
        \\    {"type":"text","text":"<system-reminder>stay focused</system-reminder>"}
        \\  ]}
        \\]}
    ;
    const ref_chat = try translate(&cx, (try json.parse(a, ref_body)).ok, false);
    const ref_msgs = ref_chat.get("messages").?.array;
    try std.testing.expectEqual(@as(usize, 1), ref_msgs.len);
    try std.testing.expectEqualStrings("tool", ref_msgs[0].get("role").?.string);
    const ref_parts = ref_msgs[0].get("content").?.array;
    try std.testing.expectEqual(@as(usize, 3), ref_parts.len);
    try std.testing.expect(std.mem.indexOf(u8, ref_parts[2].get("text").?.string, "<system-reminder>stay focused</system-reminder>") != null);
}

test "a reminder before the result or surrounding ordinary text keeps the user turn" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const reminder =
        \\{"type":"text","text":"<system-reminder>prior</system-reminder>"}
    ;
    const result =
        \\{"type":"tool_result","tool_use_id":"a","content":"ok"}
    ;
    const mixed =
        \\{"type":"text","text":"<system-reminder>x</system-reminder>user text<system-reminder>y</system-reminder>"}
    ;
    for ([_][]const u8{ reminder ++ "," ++ result, result ++ "," ++ mixed }) |blocks| {
        const body = try std.fmt.allocPrint(cx.a, "{{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{s}]}}]}}", .{blocks});
        const chat = try translate(&cx, (try json.parse(cx.a, body)).ok, false);
        const msgs = chat.get("messages").?.array;
        try std.testing.expectEqual(@as(usize, 2), msgs.len);
        try std.testing.expectEqualStrings("ok", msgs[0].get("content").?.string);
        try std.testing.expectEqualStrings("user", msgs[1].get("role").?.string);
    }
}
