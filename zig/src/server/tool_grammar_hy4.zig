//! Hy4-flash native tool-call grammar using its actual `:opensource>` special tokens.
const std = @import("std");
const json = @import("json");
const hf_hy4 = @import("hf_hy4.zig");
const reply_text = @import("reply_text.zig");
const tg = @import("tool_grammar.zig");
const tool_kinds = @import("tool_kinds.zig");
const tool_schema_normalize = @import("tool_schema_normalize.zig");
const tool_specs = @import("tool_specs.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const calls_open = "<tool_calls:opensource>";
pub const calls_close = "</tool_calls:opensource>";
pub const call_open = "<tool_call:opensource>";
pub const call_close = "</tool_call:opensource>";
pub const key_open = "<arg_key:opensource>";
pub const key_close = "</arg_key:opensource>";
pub const val_open = "<arg_value:opensource>";
pub const val_close = "</arg_value:opensource>";

pub const TestHooks = if (@import("builtin").is_test) struct {
    pub var required_steps: usize = 0;
} else struct {};

/// GLM and envelope tags whose presence inside a literal can split, close, or rewrite a call.
const unsafe_tags = [_][]const u8{
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<tool_call>",
    "</tool_call>",
    "<parameter=",
};

/// Whether `text` holds Hy4-flash's `:opensource>` tool markers and `rendered` wrote its GLM-shaped call.
pub fn isNative(text: anytype, rendered: []const u8, comptime probe: []const u8, comptime key: []const u8) bool {
    if (text.tokenId(calls_open) == null or text.tokenId(calls_close) == null or
        text.tokenId(call_open) == null or text.tokenId(call_close) == null or
        text.tokenId(key_open) == null or text.tokenId(key_close) == null or
        text.tokenId(val_open) == null or text.tokenId(val_close) == null) return false;
    return std.mem.indexOf(u8, rendered, "<tool_call>" ++ probe ++ "<arg_key>" ++ key ++ "</arg_key>") != null;
}

/// Required/named structural tag in Hy4-flash's native special tokens; null if a schema needs fallback.
pub fn build(a: Allocator, tools: []const Value, parallel: bool) Allocator.Error!?[]const u8 {
    const format = (try buildFormat(a, tools, true, parallel)) orelse return null;
    return try json.stringify(a, try tg.node(a, "structural_tag", &.{.{ "format", format }}), .{ .ascii = false, .compact = true });
}

/// Native Hy4-flash call-block format node for required calls (`all=true`) or auto calls alongside a response format.
pub fn buildFormat(a: Allocator, tools: []const Value, all: bool, parallel: bool) Allocator.Error!?Value {
    const one = (try anyCall(a, tools, all)) orelse return null;
    var elems: std.ArrayList(Value) = .empty;
    try elems.append(a, try tg.constant(a, calls_open));
    try elems.append(a, one);
    if (parallel) try elems.append(a, try tg.node(a, "star", &.{.{ "content", one }}));
    try elems.append(a, try tg.constant(a, calls_close));
    return try tg.node(a, "sequence", &.{.{ "elements", .{ .array = elems.items } }});
}

/// Optional (tool_choice "auto") structural tag triggered on `<tool_calls:opensource>` with native tokens.
pub fn optional(a: Allocator, tools: []const Value, all: bool, parallel: bool) Allocator.Error!?[]const u8 {
    const one = (try anyCall(a, tools, all)) orelse return null;
    const content = if (!parallel) one else try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{
        one,
        try tg.node(a, "star", &.{.{ "content", one }}),
    }) }});
    const tag = try tg.node(a, "tag", &.{
        .{ "begin", .{ .string = calls_open } },
        .{ "content", content },
        .{ "end", .{ .string = calls_close } },
    });
    const format = try tg.node(a, "triggered_tags", &.{
        .{ "triggers", try tg.list(a, &.{.{ .string = calls_open }}) },
        .{ "tags", try tg.list(a, &.{tag}) },
        .{ "stop_after_first", .{ .bool = !parallel } },
    });
    return try json.stringify(a, try tg.node(a, "structural_tag", &.{.{ "format", format }}), .{ .ascii = false, .compact = true });
}

fn strict(tool: Value) bool {
    const function = if (tool.get("function")) |f| (if (f == .object) f else tool) else tool;
    const s = function.get("strict") orelse return false;
    return s == .bool and s.bool;
}

/// Whether `text` contains a Hy4 marker rewritten by `hf_hy4.decode` or a GLM/envelope delimiter tag.
fn hasUnsafeTag(text: []const u8) bool {
    if (hf_hy4.hasMarker(text)) return true;
    if (std.mem.indexOfScalar(u8, text, '<') == null) return false;
    for (unsafe_tags) |tag| if (std.ascii.findIgnoreCase(text, tag) != null) return true;
    return false;
}

/// Tool name admitted by GLM whole and streaming parsers without stripping, rerouting, or JSON capture.
fn validToolName(a: Allocator, name: []const u8) Allocator.Error!bool {
    if (name.len == 0) return false;
    if (!std.mem.eql(u8, reply_text.pyStrip(name), name)) return false;
    if (std.mem.indexOfAny(u8, name, "<>\n\r`~") != null) return false;
    if (name[0] == '{' or name[0] == '[' or name[0] == ':' or std.mem.startsWith(u8, name, "call:")) return false;
    return switch (try json.parseText(a, name)) {
        .ok => false,
        .err => true,
    };
}

/// Property name preserved verbatim by `glmCall` and `tool_glm_stream` (`pyStrip` and delimiter rules).
fn validPropName(name: []const u8) bool {
    if (!std.mem.eql(u8, reply_text.pyStrip(name), name)) return false;
    return !hasUnsafeTag(name);
}

/// Reject `$ref` (isolated property schemas lack root defs) and schema literals carrying unsafe tags.
fn safeJsonSchema(v: Value, depth: usize) bool {
    if (depth > 32) return false;
    return switch (v) {
        .object => |obj| {
            if (obj.contains("$ref")) return false;
            for (obj.keys(), obj.values()) |k, val| {
                if (hasUnsafeTag(k)) return false;
                if (std.mem.eql(u8, k, "const") or std.mem.eql(u8, k, "enum")) {
                    if (!safeJsonLiteral(val, depth + 1)) return false;
                } else if (std.mem.eql(u8, k, "properties") or std.mem.eql(u8, k, "patternProperties") or
                    std.mem.eql(u8, k, "$defs") or std.mem.eql(u8, k, "definitions"))
                {
                    if (val != .object) return false;
                    for (val.object.keys(), val.object.values()) |pk, pv| {
                        if (hasUnsafeTag(pk) or !safeJsonSchema(pv, depth + 1)) return false;
                    }
                } else if (val == .object or val == .array) {
                    if (!safeJsonSchema(val, depth + 1)) return false;
                }
            }
            return true;
        },
        .array => |items| {
            for (items) |item| if (!safeJsonSchema(item, depth + 1)) return false;
            return true;
        },
        else => true,
    };
}

fn safeJsonLiteral(v: Value, depth: usize) bool {
    if (depth > 32) return false;
    return switch (v) {
        .string => |s| !hasUnsafeTag(s),
        .array => |items| {
            for (items) |item| if (!safeJsonLiteral(item, depth + 1)) return false;
            return true;
        },
        .object => |obj| {
            for (obj.keys(), obj.values()) |k, val| {
                if (hasUnsafeTag(k) or !safeJsonLiteral(val, depth + 1)) return false;
            }
            return true;
        },
        else => true,
    };
}

fn anyCall(a: Allocator, tools: []const Value, all: bool) Allocator.Error!?Value {
    if (tools.len == 0) return null;
    const calls = try a.alloc(Value, tools.len);
    var seen_lower: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_lower.deinit(a);
    const cap = std.math.cast(u32, tools.len) orelse return null;
    try seen_lower.ensureTotalCapacity(a, cap);
    for (tools, calls) |tool, *c| {
        if (tool != .object or tool.typeIs("custom")) return null;
        const function = if (tool.get("function")) |f| (if (f == .object) f else tool) else tool;
        if (tool_schema_normalize.enabled(function)) return null;
        const name = try tool_specs.toolName(a, tool);
        if (!try validToolName(a, name)) return null;
        const lower = try std.ascii.allocLowerString(a, name);
        if (seen_lower.fetchPutAssumeCapacity(lower, {}) != null) return null;
        if (all or strict(tool)) {
            c.* = (try call(a, name, try tg.parameters(a, tool))) orelse return null;
        } else {
            const head = try std.mem.concat(a, u8, &.{ call_open, name });
            c.* = try tg.node(a, "tag", &.{
                .{ "begin", .{ .string = head } },
                .{ "content", try tg.node(a, "any_text", &.{}) },
                .{ "end", .{ .string = call_close } },
            });
        }
    }
    if (calls.len == 1) return calls[0];
    return try tg.node(a, "or", &.{.{ "elements", .{ .array = calls } }});
}

fn onlyAllowedKeys(obj: Value, allowed: []const []const u8) bool {
    if (obj != .object) return false;
    for (obj.object.keys()) |k| {
        var ok = false;
        for (allowed) |a| if (std.mem.eql(u8, k, a)) {
            ok = true;
            break;
        };
        if (!ok) return false;
    }
    return true;
}

const allowed_string_keys = [_][]const u8{ "type", "enum", "title", "description", "default", "examples", "$comment" };
const allowed_root_keys = [_][]const u8{ "type", "properties", "required", "additionalProperties", "title", "description", "default", "examples", "$comment", "$schema", "$id" };

fn paramRule(a: Allocator, prop_name: []const u8, prop: Value, root: Value) Allocator.Error!?Value {
    if (prop != .object or !validPropName(prop_name)) return null;
    const key_part = try std.mem.concat(a, u8, &.{ key_open, prop_name, key_close });
    const ty = prop.strField("type") orelse return null;
    const kind = std.meta.stringToEnum(tool_kinds.Kind, ty) orelse return null;
    if (kind == .string) {
        if (!onlyAllowedKeys(prop, &allowed_string_keys)) return null;
        if (prop.get("enum")) |en| {
            if (en != .array or en.array.len == 0) return null;
            const opts = try a.alloc(Value, en.array.len);
            for (en.array, opts) |v, *o| {
                if (v != .string or hasUnsafeTag(v.string)) return null;
                o.* = try tg.constant(a, v.string);
            }
            const val = if (opts.len == 1) opts[0] else try tg.node(a, "or", &.{.{ "elements", .{ .array = opts } }});
            return try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{
                try tg.constant(a, try std.mem.concat(a, u8, &.{ key_part, val_open })),
                val,
                try tg.constant(a, val_close),
            }) }});
        }
        return try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{
            try tg.constant(a, key_part),
            try tg.node(a, "tag", &.{
                .{ "begin", .{ .string = val_open } },
                .{ "content", try tg.node(a, "any_text", &.{}) },
                .{ "end", .{ .string = val_close } },
            }),
        }) }});
    }
    const kinds = (try tool_kinds.schemaKinds(a, prop, root)) orelse return null;
    if (!tool_kinds.takesJson(kinds) or kinds.contains(.string)) return null;
    if (!safeJsonSchema(prop, 0)) return null;
    return try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{
        try tg.constant(a, try std.mem.concat(a, u8, &.{ key_part, val_open })),
        try tg.arguments(a, prop, "json"),
        try tg.constant(a, val_close),
    }) }});
}

fn call(a: Allocator, name: []const u8, schema: Value) Allocator.Error!?Value {
    if (!onlyAllowedKeys(schema, &allowed_root_keys)) return null;
    if (schema.get("type")) |ty| if (ty != .string or !std.mem.eql(u8, ty.string, "object")) return null;
    if (schema.get("additionalProperties")) |ap| if (ap != .bool or ap.bool) return null;
    const props_val = schema.get("properties");
    var required: std.StringHashMapUnmanaged(void) = .empty;
    defer required.deinit(a);
    if (schema.get("required")) |req| {
        if (req != .array) return null;
        if (req.array.len > 0) {
            const po = if (props_val) |pv| (if (pv == .object) pv.object else return null) else return null;
            const cap = std.math.cast(u32, @min(req.array.len, po.count())) orelse return null;
            try required.ensureTotalCapacity(a, cap);
            for (req.array) |item| {
                if (@import("builtin").is_test) TestHooks.required_steps += 1;
                if (item != .string or !po.contains(item.string)) return null;
                required.putAssumeCapacity(item.string, {});
            }
        }
    }
    var elems: std.ArrayList(Value) = .empty;
    try elems.append(a, try tg.constant(a, try std.mem.concat(a, u8, &.{ call_open, name })));
    if (props_val) |pv| {
        if (pv != .object) return null;
        for (pv.object.keys(), pv.object.values()) |prop_key, prop_val| {
            const pr = (try paramRule(a, prop_key, prop_val, schema)) orelse return null;
            if (@import("builtin").is_test) TestHooks.required_steps += 1;
            if (required.contains(prop_key)) {
                try elems.append(a, pr);
            } else {
                try elems.append(a, try tg.node(a, "or", &.{.{ "elements", try tg.list(a, &.{ try tg.constant(a, ""), pr }) }}));
            }
        }
    }
    try elems.append(a, try tg.constant(a, call_close));
    return try tg.node(a, "sequence", &.{.{ "elements", .{ .array = elems.items } }});
}

test "Hy4-flash native tool grammar uses :opensource> tokens for required, parallel, and optional calls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a,
        \\[{"type":"function","function":{"name":"book_flight","strict":true,"parameters":{"type":"object","additionalProperties":false,"properties":{"from":{"type":"string"},"to":{"type":"string"},"cabin":{"type":"string","enum":["economy","business","first"]},"passengers":{"type":"array","minItems":1,"items":{"type":"object","additionalProperties":false,"properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}}},"required":["from","to","cabin","passengers"]}}},{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
    )).ok;
    const single = (try build(a, tools.array[0..1], false)).?;
    for ([_][]const u8{
        calls_open,
        call_open ++ "book_flight",
        key_open ++ "from" ++ key_close,
        key_open ++ "cabin" ++ key_close ++ val_open,
        "\"business\"",
        key_open ++ "passengers" ++ key_close ++ val_open,
        call_close,
        calls_close,
    }) |needle| try std.testing.expect(std.mem.indexOf(u8, single, needle) != null);
    try std.testing.expect(std.mem.indexOf(u8, single, "\"type\":\"star\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, (try build(a, tools.array, true)).?, "\"type\":\"star\"") != null);

    const opt = (try optional(a, tools.array, false, true)).?;
    for ([_][]const u8{ "\"triggered_tags\"", "\"begin\":\"<tool_calls:opensource>\"", "\"end\":\"</tool_calls:opensource>\"", call_open ++ "get_weather" }) |needle|
        try std.testing.expect(std.mem.indexOf(u8, opt, needle) != null);

    const MockText = struct {
        has_hy4: bool,
        pub fn tokenId(self: @This(), piece: []const u8) ?u32 {
            if (!self.has_hy4) return null;
            return if (std.mem.endsWith(u8, piece, ":opensource>")) 120033 else null;
        }
    };
    const rendered = "<tool_call>tfprobe_fn<arg_key>tfprobe_k</arg_key><arg_value>v</arg_value></tool_call>";
    try std.testing.expect(isNative(MockText{ .has_hy4 = true }, rendered, "tfprobe_fn", "tfprobe_k"));
    try std.testing.expect(!isNative(MockText{ .has_hy4 = false }, rendered, "tfprobe_fn", "tfprobe_k"));
}
