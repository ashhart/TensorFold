//! Translates TensorFold chat replies and stream chunks into Gemini v1beta GenerateContentResponse payloads.
const std = @import("std");
const json = @import("json");
const tool_args_close = @import("tool_args_close.zig");
const gemini_route = @import("gemini_route.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const WireFormat = enum { sse, json_array };

pub const Sink = struct {
    ctx: *anyopaque,
    write: *const fn (ctx: *anyopaque, bytes: []const u8) error{Closed}!void,
};

const PendingCall = struct {
    index: i64,
    id: []const u8 = "",
    name: []const u8 = "",
    args: std.ArrayList(u8) = .empty,
    supplied: ?Value = null,
};

pub fn finishReason(reason: []const u8) []const u8 {
    if (std.mem.eql(u8, reason, "stop") or std.mem.eql(u8, reason, "tool_calls")) return "STOP";
    if (std.mem.eql(u8, reason, "length")) return "MAX_TOKENS";
    return "OTHER";
}

fn nonEmptyStr(v: ?Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string and x.string.len > 0) x.string else null;
}

fn reasoningOf(v: Value) ?[]const u8 {
    if (v != .object) return null;
    return nonEmptyStr(v.get("reasoning_content")) orelse nonEmptyStr(v.get("reasoning"));
}

pub fn usageMetadata(a: Allocator, u: ?Value, fallback_prompt: usize) Allocator.Error!Value {
    var prompt: i64 = @intCast(fallback_prompt);
    var candidates: i64 = 0;
    var cached: i64 = 0;
    var thoughts: ?i64 = null;
    if (u) |uv| if (uv == .object) {
        if (uv.get("prompt_tokens")) |p| if (p.int64()) |n| {
            prompt = @max(0, n);
        };
        if (uv.get("completion_tokens")) |c| if (c.int64()) |n| {
            candidates = @max(0, n);
        };
        if (uv.get("prompt_tokens_details")) |d| if (d == .object) {
            if (d.get("cached_tokens")) |ct| if (ct.int64()) |n| {
                cached = @min(prompt, @max(0, n));
            };
        };
        if (uv.get("completion_tokens_details")) |d| if (d == .object) {
            if (d.get("reasoning_tokens")) |rt| if (rt.int64()) |n| if (n > 0) {
                thoughts = n;
            };
        };
    };
    const o = try json.newObject(a);
    try o.put(a, "promptTokenCount", try json.intValue(a, prompt));
    try o.put(a, "candidatesTokenCount", try json.intValue(a, candidates));
    try o.put(a, "totalTokenCount", try json.intValue(a, prompt + candidates));
    try o.put(a, "cachedContentTokenCount", try json.intValue(a, cached));
    if (thoughts) |t| try o.put(a, "thoughtsTokenCount", try json.intValue(a, t));
    return .{ .object = o };
}

fn thoughtPart(a: Allocator, text: []const u8) Allocator.Error!Value {
    const p = try json.newObject(a);
    try p.put(a, "text", .{ .string = text });
    try p.put(a, "thought", .{ .bool = true });
    return .{ .object = p };
}

fn textPart(a: Allocator, text: []const u8) Allocator.Error!Value {
    const p = try json.newObject(a);
    try p.put(a, "text", .{ .string = text });
    return .{ .object = p };
}

fn functionCallPart(a: Allocator, id: []const u8, name: []const u8, args: Value) Allocator.Error!Value {
    const fc = try json.newObject(a);
    if (id.len > 0) try fc.put(a, "id", .{ .string = id });
    try fc.put(a, "name", .{ .string = name });
    try fc.put(a, "args", args);
    const p = try json.newObject(a);
    try p.put(a, "functionCall", .{ .object = fc });
    return .{ .object = p };
}

fn buildResponse(a: Allocator, model: []const u8, parts: []Value, finish: ?[]const u8, usage: ?Value) Allocator.Error!Value {
    const content = try json.newObject(a);
    try content.put(a, "role", .{ .string = "model" });
    try content.put(a, "parts", .{ .array = parts });

    const candidate = try json.newObject(a);
    try candidate.put(a, "content", .{ .object = content });
    if (finish) |f| try candidate.put(a, "finishReason", .{ .string = f });
    try candidate.put(a, "index", .{ .int = "0" });

    const cands = try a.alloc(Value, 1);
    cands[0] = .{ .object = candidate };

    const out = try json.newObject(a);
    try out.put(a, "candidates", .{ .array = cands });
    if (usage) |u| try out.put(a, "usageMetadata", u);
    try out.put(a, "modelVersion", .{ .string = model });
    return .{ .object = out };
}

fn parseArgsObject(a: Allocator, raw: Value, cut: bool, problem: *?[]const u8) !Value {
    const args: Value = if (raw == .string) blk: {
        const trimmed = std.mem.trim(u8, raw.string, " \t\r\n");
        if (trimmed.len == 0) {
            if (cut) return error.InvalidResponse;
            break :blk .{ .object = try json.newObject(a) };
        }
        break :blk switch (try json.parseText(a, trimmed)) {
            .ok => |v| v,
            .err => |m| {
                if (cut) if (try tool_args_close.close(a, raw.string)) |closed| break :blk closed;
                problem.* = m;
                return error.InvalidResponse;
            },
        };
    } else raw;
    if (args != .object) {
        problem.* = "model tool arguments are not a JSON object";
        return error.InvalidResponse;
    }
    return args;
}

/// Converts one whole OpenAI chat completion into a Gemini GenerateContentResponse.
pub fn completion(a: Allocator, model: []const u8, data: Value, problem: *?[]const u8) !Value {
    const choices = data.get("choices") orelse return error.InvalidResponse;
    if (choices != .array or choices.array.len == 0) return error.InvalidResponse;
    const choice = choices.array[0];
    const message = choice.get("message") orelse return error.InvalidResponse;
    const raw_finish = json.strOr(choice.get("finish_reason"));
    const cut = std.mem.eql(u8, raw_finish, "length");

    var parts: std.ArrayList(Value) = .empty;
    if (reasoningOf(message)) |thought| try parts.append(a, try thoughtPart(a, thought));
    if (nonEmptyStr(message.get("content"))) |txt| try parts.append(a, try textPart(a, txt));

    if (message.get("tool_calls")) |calls| if (calls == .array) for (calls.array, 0..) |call, i| {
        const func = call.get("function") orelse continue;
        const name = nonEmptyStr(func.get("name")) orelse continue;
        const raw_args = func.get("arguments") orelse Value{ .string = "{}" };
        const args = try parseArgsObject(a, raw_args, cut and i + 1 == calls.array.len, problem);
        try parts.append(a, try functionCallPart(a, json.strOr(call.get("id")), name, args));
    };

    const meta = try usageMetadata(a, data.get("usage"), 0);
    return buildResponse(a, model, parts.items, finishReason(raw_finish), meta);
}

/// Streams OpenAI chunks as Gemini SSE frames (data: {...}\n\n) or a streaming JSON array.
pub const StreamWriter = struct {
    sink: Sink,
    a: Allocator,
    model: []const u8,
    format: WireFormat,
    prompt_len: usize = 0,
    usage: ?Value = null,
    raw_finish: []const u8 = "stop",
    calls: std.ArrayList(PendingCall) = .empty,
    emitted: usize = 0,
    finished: bool = false,

    fn emitValue(w: *StreamWriter, value: Value) error{Closed}!void {
        const text = json.stringify(w.a, value, .{}) catch return error.Closed;
        switch (w.format) {
            .sse => {
                try w.sink.write(w.sink.ctx, "data: ");
                try w.sink.write(w.sink.ctx, text);
                try w.sink.write(w.sink.ctx, "\n\n");
            },
            .json_array => {
                try w.sink.write(w.sink.ctx, if (w.emitted == 0) "[\n" else ",\n");
                try w.sink.write(w.sink.ctx, text);
                try w.sink.write(w.sink.ctx, "\n");
            },
        }
        w.emitted += 1;
    }

    fn closeArray(w: *StreamWriter) error{Closed}!void {
        if (w.format != .json_array) return;
        try w.sink.write(w.sink.ctx, if (w.emitted == 0) "[]\n" else "]\n");
    }

    fn callSlot(w: *StreamWriter, index: i64) Allocator.Error!*PendingCall {
        for (w.calls.items) |*c| if (c.index == index) return c;
        var pos: usize = w.calls.items.len;
        while (pos > 0 and w.calls.items[pos - 1].index > index) : (pos -= 1) {}
        try w.calls.insert(w.a, pos, .{ .index = index });
        return &w.calls.items[pos];
    }

    fn addCalls(w: *StreamWriter, list: []const Value) Allocator.Error!void {
        for (list, 0..) |call, i| {
            const func = call.get("function") orelse continue;
            const idx_v = call.get("index") orelse func.get("index");
            const index = if (idx_v) |v| v.int64() orelse continue else @as(i64, @intCast(i));
            if (index < 0) continue;
            const slot = try w.callSlot(index);
            if (nonEmptyStr(call.get("id"))) |id| slot.id = try w.a.dupe(u8, id);
            if (nonEmptyStr(func.get("name"))) |name| {
                slot.name = try std.mem.concat(w.a, u8, &.{ slot.name, name });
            }
            if (func.get("arguments")) |args| {
                if (args == .string) {
                    try slot.args.appendSlice(w.a, args.string);
                    slot.supplied = .{ .string = slot.args.items };
                } else slot.supplied = args;
            }
        }
    }

    fn completedCallParts(w: *StreamWriter) Allocator.Error![]Value {
        var list: std.ArrayList(Value) = .empty;
        const cut = std.mem.eql(u8, w.raw_finish, "length");
        var ignored: ?[]const u8 = null;
        for (w.calls.items, 0..) |call, i| {
            if (call.name.len == 0) continue;
            const raw = call.supplied orelse Value{ .string = "{}" };
            const args = parseArgsObject(w.a, raw, cut and i + 1 == w.calls.items.len, &ignored) catch continue;
            try list.append(w.a, try functionCallPart(w.a, call.id, call.name, args));
        }
        return list.items;
    }

    pub fn feedEvent(w: *StreamWriter, payload: ?Value) error{Closed}!void {
        if (w.finished) return;
        const p = payload orelse {
            w.finished = true;
            const call_parts = w.completedCallParts() catch return error.Closed;
            const meta = usageMetadata(w.a, w.usage, w.prompt_len) catch return error.Closed;
            const final = buildResponse(w.a, w.model, call_parts, finishReason(w.raw_finish), meta) catch return error.Closed;
            try w.emitValue(final);
            try w.closeArray();
            return;
        };
        if (p != .object) return;
        if (p.get("error")) |err_val| {
            w.finished = true;
            const msg = if (err_val == .object) (err_val.strField("message") orelse "generation failed") else (err_val.str() orelse "generation failed");
            const kind = if (err_val == .object) err_val.strField("type") else null;
            const code: u16 = if (kind != null and std.mem.eql(u8, kind.?, "invalid_request_error")) 400 else 500;
            const env = gemini_route.errorValue(w.a, code, msg) catch return error.Closed;
            try w.emitValue(env);
            try w.closeArray();
            return;
        }
        if (p.get("usage")) |u| if (u == .object) {
            w.usage = u;
        };
        const choices = p.get("choices") orelse return;
        if (choices != .array or choices.array.len == 0) return;
        const choice = choices.array[0];
        if (nonEmptyStr(choice.get("finish_reason"))) |fr| w.raw_finish = fr;
        const delta = choice.get("delta") orelse return;
        if (delta != .object) return;
        if (delta.get("tool_calls")) |tc| if (tc == .array) {
            w.addCalls(tc.array) catch return error.Closed;
        };
        var parts: std.ArrayList(Value) = .empty;
        if (reasoningOf(delta)) |thought| parts.append(w.a, thoughtPart(w.a, thought) catch return error.Closed) catch return error.Closed;
        if (nonEmptyStr(delta.get("content"))) |txt| parts.append(w.a, textPart(w.a, txt) catch return error.Closed) catch return error.Closed;
        if (parts.items.len == 0) return;
        const chunk = buildResponse(w.a, w.model, parts.items, null, null) catch return error.Closed;
        try w.emitValue(chunk);
    }

    pub fn keepalive(w: *StreamWriter) error{Closed}!void {
        return switch (w.format) {
            .sse => w.sink.write(w.sink.ctx, ": keepalive\n\n"),
            .json_array => w.sink.write(w.sink.ctx, "\n"),
        };
    }
};
