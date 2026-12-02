//! Tool calls in a finished reply, each family's markup as OpenAI tool_calls (``tools.parse_tool_calls_from_content``).
const std = @import("std");
const json = @import("json");
const ids = @import("ids.zig");
const reply_code = @import("reply_code.zig");
const reply_text = @import("reply_text.zig");
const tool_closers = @import("tool_closers.zig");
const tool_dsml = @import("tool_dsml.zig");
const tool_params = @import("tool_params.zig");
const tool_specs = @import("tool_specs.zig");
const tool_streaming = @import("tool_streaming.zig");
const tool_json_close = @import("tool_json_close.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
pub const putBack = @import("tool_string_marks.zig").putBack;
const strip = reply_text.pyStrip;

// the streaming half (deltas and the wrapper) is beside this file, in tool_streaming.zig.
pub const deltas = tool_streaming.deltas;
pub const wrapCalls = tool_streaming.wrapCalls;

const Error = tool_dsml.Error;
const Call = tool_dsml.Call;
pub const Envelope = struct { start: usize, end: usize, payload: []const u8, complete: bool = true };

pub const Parsed = struct {
    content: []const u8,
    calls: ?[]Value,
    rejected_envelopes: usize = 0,
    kept_unoffered: usize = 0,
    kept_malformed: usize = 0,
    /// The names the model wrote for kept calls that named an unoffered tool: eight at most, 64 bytes each.
    unoffered_names: []const []const u8 = &.{},
};

fn findCI(hay: []const u8, needle: []const u8, from: usize) ?usize {
    if (from > hay.len) return null;
    return std.ascii.findIgnoreCasePos(hay, from, needle);
}

fn find(hay: []const u8, needle: []const u8, from: usize) ?usize {
    if (from > hay.len) return null;
    return std.mem.indexOfPos(u8, hay, from, needle);
}

/// A GLM/XML value span opening at `at`: its content's start and matching close tag.
fn dataSpan(text: []const u8, at: usize) ?struct { past_open: usize, close: []const u8 } {
    if (std.ascii.startsWithIgnoreCase(text[at..], "<arg_value>")) return .{ .past_open = at + 11, .close = "</arg_value>" };
    if (std.ascii.startsWithIgnoreCase(text[at..], "<arg_key>")) return .{ .past_open = at + 9, .close = "</arg_key>" };
    if (std.ascii.startsWithIgnoreCase(text[at..], "<parameter=")) {
        const g = find(text, ">", at + 11) orelse return null;
        return .{ .past_open = g + 1, .close = "</parameter>" };
    }
    return null;
}

/// A same-family opener between `from` and `closer` claims that closer; the earlier
/// opener then never closed (#6031). `ci` matches the family's own opener check, and the
/// `code` scanner shared with `envelopes` keeps openers quoted in code spans prose.
/// Openers inside a JSON-led payload's strings or inside an argument's value span are the
/// call's own text, as `tool_json_close` and the value parsers already read them.
fn openedBefore(text: []const u8, from: usize, closer: usize, opener: []const u8, ci: bool, code: *reply_code.Scanner) ?usize {
    var i = from;
    while (i < closer and (text[i] == ' ' or text[i] == '\t' or text[i] == '\r' or text[i] == '\n')) i += 1;
    const json_led = i < closer and (text[i] == '{' or text[i] == '[');
    var in_string = false;
    var escaped = false;
    while (i < closer) : (i += 1) {
        const ch = text[i];
        if (json_led and in_string) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_string = false;
            }
            continue;
        }
        if (ch != '<') {
            if (json_led and ch == '"') in_string = true;
            continue;
        }
        if (code.check(text, i, true) == .skip) {
            i = code.skip_end -| 1;
            continue;
        }
        if (dataSpan(text, i)) |span| {
            const end = findCI(text, span.close, span.past_open) orelse return null;
            i = end + span.close.len - 1;
            continue;
        }
        if (if (ci) std.ascii.startsWithIgnoreCase(text[i..], opener) else std.mem.startsWith(u8, text[i..], opener)) return i;
    }
    return null;
}

/// The next `<name:tool_call>` opener before `closer`, by the same test `envelopes` applies.
fn nsOpenedBefore(text: []const u8, from: usize, closer: usize, code: *reply_code.Scanner) ?usize {
    var at = from;
    while (at < closer and (std.mem.indexOfScalarPos(u8, text, at, '<') orelse return null) < closer) {
        const s = std.mem.indexOfScalarPos(u8, text, at, '<').?;
        if (code.check(text, s, true) == .skip) {
            at = code.skip_end;
            continue;
        }
        if (dataSpan(text, s)) |span| {
            at = (findCI(text, span.close, span.past_open) orelse return null) + span.close.len;
            continue;
        }
        var j = s + 1;
        if (j < text.len and (std.ascii.isAlphabetic(text[j]) or text[j] == '_')) {
            j += 1;
            while (j < text.len and tool_closers.nameByte(text[j])) j += 1;
            if (std.ascii.startsWithIgnoreCase(text[j..], ":tool_call>")) return s;
        }
        at = s + 1;
    }
    return null;
}

/// Python's ``\w`` on one byte, non-ASCII bytes counting as letters.
fn word(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_' or ch >= 0x80;
}

const space = reply_text.isSpaceByte;

fn allSpace(s: []const u8) bool {
    return strip(s).len == 0;
}

/// (start, end, payload) of each tool-call block in order; a block inside an earlier one is part of it.
pub fn envelopes(a: Allocator, text: []const u8) Allocator.Error![]Envelope {
    var kept: std.ArrayList(Envelope) = .empty;
    var pos: usize = 0;
    var code: reply_code.Scanner = .{};
    var closers: tool_closers.Closers = .{ .text = text };
    var no_tc = false;
    var no_gemma = false;
    while (std.mem.indexOfScalarPos(u8, text, pos, '<')) |s| {
        if (code.check(text, s, true) == .skip) {
            pos = code.skip_end;
            continue;
        }
        const env: ?Envelope = blk: {
            if (tool_dsml.openedBy(text[s..])) |sp| {
                const e = tool_dsml.blockEnd(text, .{ .at = s, .spelling = sp });
                const end = e orelse text.len;
                break :blk .{ .start = s, .end = end, .payload = text[s..end], .complete = e != null };
            }
            if (!no_tc and std.ascii.startsWithIgnoreCase(text[s..], "<tool_call>")) {
                if (tool_json_close.find(text, s + 11)) |e| {
                    // the closer a nearer opener claims belongs to it: this one never closed (#6031)
                    if (openedBefore(text, s + 11, e, "<tool_call>", true, &code)) |n| {
                        break :blk .{ .start = s, .end = n, .payload = "", .complete = false };
                    }
                    break :blk .{ .start = s, .end = e + 12, .payload = strip(text[s + 11 .. e]) };
                }
                no_tc = true;
            }
            if (!no_gemma and std.mem.startsWith(u8, text[s..], "<|tool_call>")) {
                if (find(text, "<tool_call|>", s + 12)) |e| {
                    if (openedBefore(text, s + 12, e, "<|tool_call>", false, &code)) |n| {
                        break :blk .{ .start = s, .end = n, .payload = "", .complete = false };
                    }
                    break :blk .{ .start = s, .end = e + 12, .payload = strip(text[s + 12 .. e]) };
                }
                no_gemma = true;
            }
            var j = s + 1;
            if (j >= text.len or !(std.ascii.isAlphabetic(text[j]) or text[j] == '_')) break :blk null;
            j += 1;
            while (j < text.len and tool_closers.nameByte(text[j])) j += 1;
            if (!std.ascii.startsWithIgnoreCase(text[j..], ":tool_call>")) break :blk null;
            const e = (try closers.next(a, text[s + 1 .. j], j + 11)) orelse break :blk null;
            if (nsOpenedBefore(text, j + 11, e, &code)) |n| {
                break :blk .{ .start = s, .end = n, .payload = "", .complete = false };
            }
            break :blk .{ .start = s, .end = e + j - s + 12, .payload = strip(text[j + 11 .. e]) };
        };
        if (env) |item| {
            try kept.append(a, item);
            pos = item.end;
            code.jumpTo(pos);
        } else pos = s + 1;
    }
    return kept.items;
}

/// ``parse_tool_calls_from_content``: the reply's content and its calls (null when it makes none).
pub fn parse(a: Allocator, text: []const u8, tools: []const Value, max_calls: ?usize) Allocator.Error!Parsed {
    if (tools.len == 0) return .{ .content = text, .calls = null };
    var known: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    for (tools) |tool| {
        const name = try tool_specs.toolName(a, tool);
        try known.put(a, try std.ascii.allocLowerString(a, name), name);
    }
    if (try bareCalls(a, text, &known, max_calls)) |calls| return .{ .content = "", .calls = calls };
    const schemas = try tool_params.schemas(a, tools);
    const envs = try envelopes(a, text);
    if (envs.len == 0) return .{ .content = text, .calls = null };
    var calls: std.ArrayList(Value) = .empty;
    var residue: std.ArrayList(u8) = .empty;
    var kept_names: std.ArrayList([]const u8) = .empty;
    var cursor: usize = 0;
    var rejected: usize = 0;
    var kept_unoffered: usize = 0;
    var kept_malformed: usize = 0;
    next_envelope: for (envs) |env| {
        try residue.appendSlice(a, text[cursor..env.start]);
        cursor = env.end;
        if (!env.complete) {
            try residue.appendSlice(a, text[env.start..env.end]);
            continue;
        }
        if (max_calls) |m| if (calls.items.len >= m) continue;
        const parsed: ?[]Call = blk: {
            if (tool_dsml.whole(env.payload)) |b| {
                break :blk tool_dsml.calls(a, b.inner, b.spelling) catch |e| switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Invalid => null,
                };
            }
            const one = payload(a, env.payload, &schemas, max_calls != null) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Invalid => break :blk null,
            };
            if (one) |c| {
                const list = try a.alloc(Call, 1);
                list[0] = c;
                break :blk list;
            }
            break :blk null;
        };
        const reject: enum { none, unoffered, malformed } = blk: {
            const list = parsed orelse break :blk .malformed;
            if (list.len == 0) break :blk .malformed;
            var unoffered = false;
            for (list) |c| if ((try callName(a, c, &known)) == null) {
                unoffered = true;
                try keepName(a, &kept_names, strip(c.name));
            };
            break :blk if (unoffered) .unoffered else .none;
        };
        if (reject != .none) {
            try residue.appendSlice(a, text[env.start..env.end]);
            rejected += 1;
            if (reject == .unoffered) kept_unoffered += 1 else kept_malformed += 1;
            continue;
        }
        for (parsed.?) |c| {
            if (max_calls != null and calls.items.len >= max_calls.?) continue;
            const call = (try openaiCall(a, (try callName(a, c, &known)).?, c.arguments)) orelse {
                try residue.appendSlice(a, text[env.start..env.end]);
                rejected += 1;
                kept_malformed += 1;
                continue :next_envelope;
            };
            try calls.append(a, call);
        }
    }
    try residue.appendSlice(a, text[cursor..]);
    return .{
        .content = strip(residue.items),
        .calls = if (calls.items.len > 0) calls.items else null,
        .rejected_envelopes = rejected,
        .kept_unoffered = kept_unoffered,
        .kept_malformed = kept_malformed,
        .unoffered_names = kept_names.items,
    };
}

/// Keeps one unoffered name as the model wrote it: once, eight names at most, 64 UTF-8 bytes each.
fn keepName(a: Allocator, names: *std.ArrayList([]const u8), raw: []const u8) Allocator.Error!void {
    var end = @min(raw.len, 64);
    while (end > 0 and end < raw.len and (raw[end] & 0xc0) == 0x80) end -= 1;
    const name = raw[0..end];
    if (name.len == 0 or names.items.len >= 8) return;
    for (names.items) |kept| if (std.mem.eql(u8, kept, name)) return;
    try names.append(a, name);
}

/// What closes the call ``text`` ends inside (the model's end token came before its ``
pub fn closeCall(a: Allocator, text: []const u8, tools: []const Value) Allocator.Error![]const u8 {
    const start = openCall(text) orelse return "";
    const block = text[start + 11 ..];
    const tail = try argumentsClose(a, strip(block));
    const closed = try std.mem.concat(a, u8, &.{ "<tool_call>", block, tail, "</tool_call>" });
    // the strict reading: one whole call to an offered tool, nothing but its markup
    if ((try parse(a, closed, tools, 1)).calls == null) return "";
    return std.mem.concat(a, u8, &.{ tail, "</tool_call>" });
}

/// Where the reply's open call starts: the opener ``envelopes`` leaves without a closer, so one appended pairs with it.
pub fn openCall(text: []const u8) ?usize {
    var pos: usize = 0;
    var code: reply_code.Scanner = .{};
    var dsml = tool_dsml.findOpen(text, 0); // as in ``envelopes``
    return while (findCI(text, "<tool_call>", pos)) |s| {
        if (dsml != null and dsml.?.at < pos) dsml = tool_dsml.findOpen(text, pos);
        if (dsml) |outer| if (outer.at < s) {
            if (code.check(text, outer.at, true) == .skip) {
                pos = code.skip_end;
                continue;
            }
            pos = tool_dsml.blockEnd(text, outer) orelse return null;
            code.jumpTo(pos);
            continue;
        };
        if (code.check(text, s, true) == .skip) {
            pos = code.skip_end;
            continue;
        }
        pos = (tool_json_close.find(text, s + 11) orelse break s) + 12;
        code.jumpTo(pos);
    } else null;
}

/// What a call's arguments lack to close: XML's ``
fn argumentsClose(a: Allocator, body: []const u8) Allocator.Error![]const u8 {
    if (std.ascii.startsWithIgnoreCase(body, "<function=")) return if (std.ascii.endsWithIgnoreCase(body, "</function>")) "" else "</function>";
    // GLM's value the end token left open closes as #285 closed it; the strict parse then decides
    if (std.mem.lastIndexOf(u8, body, "<arg_value>")) |v| {
        const closed = std.mem.lastIndexOf(u8, body, "</arg_value>");
        if (closed == null or closed.? < v) return "</arg_value>";
    }
    if (body.len == 0 or (body[0] != '{' and body[0] != '[')) return "";
    const closed = try tool_params.closedJson(a, body) orelse return "";
    return closed[body.len..];
}

/// The offered tool's spelling, or null when the request did not declare that name.
fn callName(a: Allocator, c: Call, known: *const std.StringArrayHashMapUnmanaged([]const u8)) Allocator.Error!?[]const u8 {
    const name = strip(c.name);
    return if (known.get(try std.ascii.allocLowerString(a, name))) |offered| offered else null;
}

/// A named ``_openai_tool_call`` with compact JSON arguments, or null when arguments are non-finite.
fn openaiCall(a: Allocator, name: []const u8, arguments: Value) Allocator.Error!?Value {
    if (!tool_params.finiteDecoded(arguments)) return null;
    const function = try json.newObject(a);
    try function.put(a, "name", .{ .string = name });
    try function.put(a, "arguments", .{ .string = try json.stringify(a, arguments, .{ .ascii = false, .compact = true }) });
    const call = try json.newObject(a);
    try call.put(a, "id", .{ .string = try ids.make(a, "call_", 24) });
    try call.put(a, "type", .{ .string = "function" });
    try call.put(a, "function", .{ .object = function });
    return .{ .object = call };
}

fn bareCalls(a: Allocator, text: []const u8, known: *const std.StringArrayHashMapUnmanaged([]const u8), max_calls: ?usize) Allocator.Error!?[]Value {
    const stripped = stripFence(strip(text));
    if (!tool_params.finiteJson(stripped)) return null;
    if (stripped.len == 0 or (stripped[0] != '[' and stripped[0] != '{')) return null;
    const value = switch (try json.parseText(a, stripped)) {
        .ok => |v| v,
        .err => return null,
    };
    const items: []const Value = if (value == .array) value.array else &.{value};
    var calls: std.ArrayList(Value) = .empty;
    for (items) |item| {
        if (max_calls) |m| if (calls.items.len >= m) break;
        if (item != .object) return null;
        const doc = try json.stringify(a, item, .{ .ascii = false });
        const parsed = payload(a, doc, null, max_calls != null) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Invalid => {
                if (max_calls == null) return null; // JSON that is not a call (a structured answer) is the reply's content
                continue;
            },
        };
        const c = parsed orelse return null;
        // bare JSON naming a tool the request did not offer is a structured answer, the reply's content
        const name = known.get(try std.ascii.allocLowerString(a, c.name)) orelse return null;
        const call = (try openaiCall(a, name, c.arguments)) orelse {
            if (max_calls == null) return null;
            continue;
        };
        try calls.append(a, call);
    }
    return if (calls.items.len > 0) calls.items else null;
}

/// ``_strip_json_fence``: the inside of a ```json fence, else the text.
fn stripFence(text: []const u8) []const u8 {
    var i: usize = 0;
    while (i < text.len and space(text[i])) i += 1;
    if (!std.mem.startsWith(u8, text[i..], "```")) return text;
    i += 3;
    if (std.ascii.startsWithIgnoreCase(text[i..], "json")) i += 4;
    var at = i;
    while (find(text, "```", at)) |f| : (at = f + 1) {
        if (allSpace(text[f + 3 ..])) return strip(text[i..f]);
    }
    return text;
}

/// ``_parse_tool_call_payload``: one call from a block; null when it is not one, Invalid where Python raises.
fn payload(a: Allocator, block: []const u8, schemas: ?*const tool_params.Schemas, complete: bool) Error!?Call {
    if (std.mem.startsWith(u8, block, "call:") or std.mem.startsWith(u8, block, ":")) {
        if (try gemmaCall(a, block)) |c| return c;
    }
    const decoded: ?Value = switch (try json.parseText(a, block)) {
        .ok => |v| v,
        .err => null,
    };
    // JSON's NaN and Infinity literals refuse a block read as JSON; XML, GLM and Gemma values are text
    if (decoded != null and !tool_params.finiteJson(block)) return error.Invalid;
    if (decoded) |v| {
        if (v == .array) {
            for (v.array) |item| {
                if (try payload(a, try json.stringify(a, item, .{ .ascii = false }), null, complete)) |c| return c;
            }
            return null;
        }
        if (v == .object) {
            const function = v.get("function");
            const holder = if (function != null and function.? == .object) function.? else v;
            const name_keys: []const []const u8 = if (holder.object == v.object) &.{ "name", "tool", "function", "call" } else &.{ "name", "tool", "function" };
            const name = if (holder.firstTruthy(name_keys)) |n| strip(try tool_specs.pyStr(a, n)) else "";
            var arguments: ?Value = null;
            for ([_][]const u8{ "arguments", "args", "parameters" }) |k| if (holder.has(k)) {
                arguments = holder.get(k).?;
                break;
            };
            const args = arguments orelse blk: {
                const loose = try json.newObject(a);
                for (holder.object.keys(), holder.object.values()) |k, item| {
                    const skip = for ([_][]const u8{ "name", "tool", "function", "call", "type" }) |x| {
                        if (std.mem.eql(u8, x, k)) break true;
                    } else false;
                    if (!skip) try loose.put(a, k, item);
                }
                break :blk Value{ .object = loose };
            };
            if (name.len == 0) return error.Invalid;
            const object = try jsonObject(a, args);
            if (!tool_params.finiteDecoded(object)) return error.Invalid;
            return .{ .name = name, .arguments = object };
        }
    }
    if (try functionBlock(a, block, schemas, complete)) |c| return c;
    if (decoded == null) {
        const lead = std.mem.trimStart(u8, block, " \t\r\n\x0b\x0c");
        if (lead.len == 0 or (lead[0] != '{' and lead[0] != '[' and lead[0] != '<')) return glmCall(a, block, schemas, complete);
    }
    return null;
}

/// ``_tool_json_object``: arguments as an object, Invalid where Python raises.
fn jsonObject(a: Allocator, v: Value) Error!Value {
    switch (v) {
        .object => return v,
        .null => return .{ .object = try json.newObject(a) },
        .string => |s| {
            const doc = strip(s);
            if (doc.len == 0) return .{ .object = try json.newObject(a) };
            return try tool_params.parseObject(a, doc) orelse error.Invalid;
        },
        else => return error.Invalid,
    }
}

/// ``<function=NAME> <parameter=K>V</parameter> </function>`` (Qwen3-Coder's XML).
fn functionBlock(a: Allocator, block: []const u8, schemas: ?*const tool_params.Schemas, complete: bool) Error!?Call {
    var i: usize = 0;
    while (i < block.len and space(block[i])) i += 1;
    if (!std.ascii.startsWithIgnoreCase(block[i..], "<function=")) return null;
    i += 10;
    const name_start = i;
    while (i < block.len and block[i] != '>' and !space(block[i])) i += 1;
    if (i == name_start or i >= block.len or block[i] != '>') return null;
    const name = block[name_start..i];
    const body_start = i + 1;
    var at = body_start;
    const close = while (findCI(block, "</function>", at)) |f| : (at = f + 1) {
        if (allSpace(block[f + 11 ..])) break f;
    } else return null;
    const body = strip(block[body_start..close]);
    const params = try parameterBlocks(a, body);
    if (complete and !allSpace(params.residue)) return null;
    const arguments = try json.newObject(a);
    for (params.items) |p| {
        const key = strip(p.key);
        const schema: tool_params.Schema = if (schemas) |s| try tool_params.schemaOf(s, name, key, a) else try tool_params.emptySchema(a);
        try arguments.put(a, key, try tool_params.decode(a, p.value, schema, true));
    }
    return .{ .name = name, .arguments = .{ .object = arguments } };
}

const Param = struct { key: []const u8, value: []const u8 };
const Params = struct { items: []Param, residue: []const u8 };

/// ``<parameter=K>\n?(.*?)\n?</parameter>`` matches, and the body without them.
fn parameterBlocks(a: Allocator, body: []const u8) Allocator.Error!Params {
    var items: std.ArrayList(Param) = .empty;
    var residue: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    var kept: usize = 0;
    while (findCI(body, "<parameter=", pos)) |s| {
        pos = s + 1;
        var i = s + 11;
        const key_start = i;
        while (i < body.len and body[i] != '>' and !space(body[i])) i += 1;
        if (i == key_start or i >= body.len or body[i] != '>') continue;
        const key = body[key_start..i];
        i += 1;
        if (i < body.len and body[i] == '\n') i += 1;
        const e = findCI(body, "</parameter>", i) orelse break;
        var value = body[i..e];
        if (std.mem.endsWith(u8, value, "\n")) value = value[0 .. value.len - 1];
        try items.append(a, .{ .key = key, .value = value });
        try residue.appendSlice(a, body[kept..s]);
        kept = e + 12;
        pos = kept;
    }
    try residue.appendSlice(a, body[kept..]);
    return .{ .items = items.items, .residue = residue.items };
}

const GlmTag = enum { key_open, key_close, value_open, value_close };
const glm_tags = [_]struct { GlmTag, []const u8 }{ .{ .key_open, "<arg_key>" }, .{ .key_close, "</arg_key>" }, .{ .value_open, "<arg_value>" }, .{ .value_close, "</arg_value>" } };

/// The next GLM argument tag at or after `from`: which, and where it starts and ends.
fn nextGlmTag(block: []const u8, from: usize) ?struct { tag: GlmTag, start: usize, end: usize } {
    var i = std.mem.indexOfScalarPos(u8, block, from, '<') orelse return null;
    while (true) : (i = std.mem.indexOfScalarPos(u8, block, i + 1, '<') orelse return null) {
        for (glm_tags) |t| if (std.mem.startsWith(u8, block[i..], t[1])) return .{ .tag = t[0], .start = i, .end = i + t[1].len };
    }
}

/// A GLM call whose ``<arg_key>`` the model wrote as whitespace gets it back before the word ahead of each lone tag.
pub fn repairGlmKeys(a: Allocator, block: []const u8) Allocator.Error![]const u8 {
    if (std.mem.count(u8, block, "</arg_key>") <= std.mem.count(u8, block, "<arg_key>")) return block;
    var out: std.ArrayList(u8) = .empty;
    var copied: usize = 0;
    var prev: ?GlmTag = null;
    var prev_end: usize = 0;
    var pos: usize = 0;
    while (nextGlmTag(block, pos)) |t| : (pos = t.end) {
        if (t.tag == .key_close and (prev == null or prev.? == .value_close)) {
            const seg = prev_end; // 0 before the first tag: the call's name lives there
            var e = t.start;
            while (e > seg and space(block[e - 1])) e -= 1;
            var w = e;
            while (w > seg and !space(block[w - 1])) w -= 1;
            // no word, or (before any tag) no name left ahead of the word: not a key we can put back
            if (w == e or (prev == null and allSpace(block[seg..w]))) return block;
            try out.appendSlice(a, block[copied..w]);
            try out.appendSlice(a, "<arg_key>");
            copied = w;
        }
        prev = t.tag;
        prev_end = t.end;
    }
    try out.appendSlice(a, block[copied..]);
    return out.items;
}

/// GLM's ``NAME<arg_key>K</arg_key><arg_value>V</arg_value>...``, values decoded as Qwen's (without Python spellings).
fn glmCall(a: Allocator, written: []const u8, schemas: ?*const tool_params.Schemas, complete: bool) Error!?Call {
    const block = try repairGlmKeys(a, written);
    const cut = std.mem.indexOf(u8, block, "<arg_key>") orelse block.len;
    const name = strip(block[0..cut]);
    if (name.len == 0) return null;
    // any one-line name, spaces included: parse keeps a name the request did not declare as text
    for (name) |ch| if (ch == '<' or ch == '>' or ch == '\n' or ch == '\r') return null;
    const rest = block[cut..];
    var pairs: std.ArrayList(Param) = .empty;
    var residue: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    var kept: usize = 0;
    var key_end = valueKey(rest, 9); // the first </arg_key> an <arg_value> follows, searched again only once passed
    var value_end = find(rest, "</arg_value>", 0); // likewise the first </arg_value>
    while (find(rest, "<arg_key>", pos)) |s| {
        pos = s + 1;
        if (key_end != null and key_end.?[0] < s + 9) key_end = valueKey(rest, s + 9);
        const k = key_end orelse continue;
        if (value_end != null and value_end.? < k[1]) value_end = find(rest, "</arg_value>", k[1]);
        const ve = value_end orelse return null; // the value never closes: no call (#2801)
        if (find(rest, "<arg_key>", k[1])) |next| if (next < ve) return null; // nor for one that ran into the next pair
        try pairs.append(a, .{ .key = rest[s + 9 .. k[0]], .value = rest[k[1]..ve] });
        try residue.appendSlice(a, rest[kept..s]);
        kept = ve + 12;
        pos = kept;
    }
    try residue.appendSlice(a, rest[kept..]);
    if (complete and !allSpace(residue.items)) return null;
    const arguments = try json.newObject(a);
    for (pairs.items) |p| {
        const key = strip(p.key);
        const schema: tool_params.Schema = if (schemas) |s| try tool_params.schemaOf(s, name, key, a) else try tool_params.emptySchema(a);
        try arguments.put(a, key, try tool_params.decode(a, p.value, schema, false));
    }
    return .{ .name = name, .arguments = .{ .object = arguments } };
}

/// The first ``</arg_key>`` at or after `from` that an ``<arg_value>`` follows, and where that value starts.
fn valueKey(rest: []const u8, from: usize) ?[2]usize {
    var at = from;
    while (find(rest, "</arg_key>", at)) |ke| : (at = ke + 1) {
        var j = ke + 10;
        while (j < rest.len and space(rest[j])) j += 1;
        if (std.mem.startsWith(u8, rest[j..], "<arg_value>")) return .{ ke, j + 11 };
    }
    return null;
}

/// Gemma 4's ``call:NAME{key:value,...}`` (or bare ``:NAME{...}``): strings between ``<|"|>``, keys bare.
fn gemmaCall(a: Allocator, block: []const u8) Error!?Call {
    var i: usize = 0;
    if (std.mem.startsWith(u8, block, "call:")) i = 4;
    if (i >= block.len or block[i] != ':') return null;
    i += 1;
    const name_start = i;
    while (i < block.len and (word(block[i]) or block[i] == '.' or block[i] == '-')) i += 1;
    if (i == name_start) return null;
    const name = block[name_start..i];
    while (i < block.len and space(block[i])) i += 1;
    if (i >= block.len or block[i] != '{') return null;
    var end = block.len;
    if (std.mem.endsWith(u8, block, "}\n")) end -= 1;
    if (end <= i or block[end - 1] != '}') return null;
    const inner = block[i..end];
    if (try tool_params.parseObject(a, inner)) |arguments| return .{ .name = name, .arguments = arguments };
    var strings: std.ArrayList([]const u8) = .empty;
    var marked: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    while (find(inner, "<|\"|>", pos)) |s| {
        const e = find(inner, "<|\"|>", s + 5) orelse break;
        try marked.appendSlice(a, inner[pos..s]);
        try marked.print(a, "\x00{d}\x00", .{strings.items.len});
        try strings.append(a, inner[s + 5 .. e]);
        pos = e + 5;
    }
    try marked.appendSlice(a, inner[pos..]);
    const src = marked.items;
    var keyed: std.ArrayList(u8) = .empty;
    var p: usize = 0;
    var copied: usize = 0;
    while (p < src.len) : (p += 1) {
        if (p == 0 or (src[p - 1] != '{' and src[p - 1] != ',')) continue;
        var j = p;
        while (j < src.len and space(src[j])) j += 1;
        if (j >= src.len or !(std.ascii.isAlphabetic(src[j]) or src[j] == '_')) continue;
        const k_start = j;
        while (j < src.len and (word(src[j]) or src[j] == '-')) j += 1;
        const key = src[k_start..j];
        while (j < src.len and space(src[j])) j += 1;
        if (j >= src.len or src[j] != ':') continue;
        try keyed.appendSlice(a, src[copied..p]);
        try keyed.print(a, "\"{s}\":", .{key});
        copied = j + 1;
        p = j;
    }
    try keyed.appendSlice(a, src[copied..]);
    const quoted = try a.alloc([]const u8, strings.items.len);
    for (strings.items, quoted) |value, *q| q.* = try json.quote(a, value, .{ .ascii = false });
    return .{ .name = name, .arguments = try jsonObject(a, .{ .string = try putBack(a, keyed.items, quoted) }) };
}

test {
    _ = @import("tool_protocol_security_test.zig");
    _ = @import("tool_json_close.zig");
}
