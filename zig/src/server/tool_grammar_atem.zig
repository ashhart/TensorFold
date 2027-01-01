//! Muse-Glimmer ATEM required/named tool-call grammar (`to=NAME<|message|><atem:function_calls>...`).
const std = @import("std");
const json = @import("json");
const tg = @import("tool_grammar.zig");
const tool_specs = @import("tool_specs.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

const blanks = "[ \\t\\r\\n]{0,4}";
const self_open = " to=self<|message|>";
const eom = "<|eom|>";
const next_asst = "<|start|>assistant";

/// Whether `rendered`, the template's turn calling `probe` with `key`, writes ATEM recipient calls.
pub fn isNative(rendered: []const u8, comptime probe: []const u8, comptime key: []const u8) bool {
    return std.mem.indexOf(u8, rendered, "to=" ++ probe ++ "<|message|><atem:function_calls>") != null and
        std.mem.indexOf(u8, rendered, "<atem:invoke name=\"" ++ probe ++ "\">") != null and
        std.mem.indexOf(u8, rendered, "<atem:parameter name=\"" ++ key ++ "\">") != null;
}

/// ATEM call block: strict (or `all`) tools hold their schema, loose ones any parameters; null past ATEM.
pub fn callsFormat(a: Allocator, tools: []const Value, all: bool, parallel: bool) Allocator.Error!?Value {
    const calls = try a.alloc(Value, tools.len);
    for (tools, calls) |tool, *c| {
        const name = try tool_specs.toolName(a, tool);
        c.* = if (all or tg.strict(tool)) (try call(a, name, try tg.parameters(a, tool))) orelse return null else try looseCall(a, name);
    }
    const one = if (calls.len == 1) calls[0] else try tg.node(a, "or", &.{.{ "elements", .{ .array = calls } }});
    if (!parallel) return one;
    const repeat = try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{ try tg.constant(a, eom ++ next_asst), one }) }});
    return try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{ one, try tg.node(a, "star", &.{.{ "content", repeat }}) }) }});
}

/// Native ATEM structural tag for required/named tool calls; null when a schema needs JSON fallback.
pub fn build(a: Allocator, tools: []const Value, parallel: bool, thinking: bool) Allocator.Error!?[]const u8 {
    const body_fmt = (try callsFormat(a, tools, true, parallel)) orelse return null;
    var elems: std.ArrayList(Value) = .empty;
    if (thinking) {
        const thought = try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{
            try tg.node(a, "tag", &.{
                .{ "begin", .{ .string = self_open } },
                .{ "content", try tg.node(a, "any_text", &.{}) },
                .{ "end", .{ .string = eom } },
            }),
            try tg.constant(a, next_asst),
        }) }});
        try elems.append(a, try tg.node(a, "or", &.{.{ "elements", try tg.list(a, &.{ try tg.constant(a, ""), thought }) }}));
    }
    try elems.append(a, body_fmt);
    const format = if (elems.items.len == 1) elems.items[0] else try tg.node(a, "sequence", &.{.{ "elements", .{ .array = elems.items } }});
    return try json.stringify(a, try tg.node(a, "structural_tag", &.{.{ "format", format }}), .{ .ascii = false, .compact = true });
}

fn isRequired(schema: Value, name: []const u8) bool {
    const req = schema.get("required") orelse return false;
    if (req != .array) return false;
    for (req.array) |item| if (item == .string and std.mem.eql(u8, item.string, name)) return true;
    return false;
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

fn paramRule(a: Allocator, prop_name: []const u8, prop: Value, ws: Value) Allocator.Error!?Value {
    if (prop != .object) return null;
    const open = try std.fmt.allocPrint(a, "<atem:parameter name=\"{s}\">", .{prop_name});
    const close = "</atem:parameter>";
    const ty = prop.strField("type") orelse return null;
    if (std.mem.eql(u8, ty, "string")) {
        if (!onlyAllowedKeys(prop, &allowed_string_keys)) return null;
        if (prop.get("enum")) |en| {
            if (en != .array or en.array.len == 0) return null;
            const opts = try a.alloc(Value, en.array.len);
            for (en.array, opts) |v, *o| {
                if (v != .string or std.mem.indexOf(u8, v.string, close) != null) return null;
                o.* = try tg.constant(a, v.string);
            }
            const val = if (opts.len == 1) opts[0] else try tg.node(a, "or", &.{.{ "elements", .{ .array = opts } }});
            return try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{ try tg.constant(a, open), val, try tg.constant(a, close), ws }) }});
        }
        return try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{
            try tg.node(a, "tag", &.{
                .{ "begin", .{ .string = open } },
                .{ "content", try tg.node(a, "any_text", &.{}) },
                .{ "end", .{ .string = close } },
            }),
            ws,
        }) }});
    }
    return try tg.node(a, "sequence", &.{.{ "elements", try tg.list(a, &.{
        try tg.constant(a, open),
        try tg.arguments(a, prop, "json"),
        try tg.constant(a, close),
        ws,
    }) }});
}

/// A loose tool's call: any parameter text, one invoke in one block (no second opener, no message markers inside).
fn looseCall(a: Allocator, name: []const u8) Allocator.Error!Value {
    const excludes = try tg.list(a, &.{ .{ .string = "<atem:invoke" }, .{ .string = "<atem:function_calls>" }, .{ .string = "<|start|>" }, .{ .string = "<|eot|>" }, .{ .string = eom } });
    return try tg.node(a, "tag", &.{
        .{ "begin", .{ .string = try head(a, name) } },
        .{ "content", try tg.node(a, "any_text", &.{.{ "excludes", excludes }}) },
        .{ "end", .{ .string = tail } },
    });
}

const tail = "</atem:invoke>\n</atem:function_calls>";

fn head(a: Allocator, name: []const u8) Allocator.Error![]const u8 {
    return std.fmt.allocPrint(a, " to={s}<|message|><atem:function_calls>\n<atem:invoke name=\"{s}\">\n", .{ name, name });
}

fn call(a: Allocator, name: []const u8, schema: Value) Allocator.Error!?Value {
    if (!onlyAllowedKeys(schema, &allowed_root_keys)) return null;
    if (schema.get("type")) |ty| if (ty != .string or !std.mem.eql(u8, ty.string, "object")) return null;
    if (schema.get("additionalProperties")) |ap| if (ap != .bool or ap.bool) return null;
    const props_val = schema.get("properties");
    if (schema.get("required")) |req| {
        if (req != .array) return null;
        if (req.array.len > 0) {
            const po = if (props_val) |pv| (if (pv == .object) pv.object else return null) else return null;
            for (req.array) |item| if (item != .string or !po.contains(item.string)) return null;
        }
    }
    const ws = try tg.node(a, "regex", &.{.{ "pattern", .{ .string = blanks } }});
    var elems: std.ArrayList(Value) = .empty;
    try elems.append(a, try tg.constant(a, try head(a, name)));
    if (props_val) |pv| {
        if (pv != .object) return null;
        for (pv.object.keys(), pv.object.values()) |prop_key, prop_val| {
            const pr = (try paramRule(a, prop_key, prop_val, ws)) orelse return null;
            if (isRequired(schema, prop_key)) {
                try elems.append(a, pr);
            } else {
                try elems.append(a, try tg.node(a, "or", &.{.{ "elements", try tg.list(a, &.{ try tg.constant(a, ""), pr }) }}));
            }
        }
    }
    try elems.append(a, try tg.constant(a, tail));
    return try tg.node(a, "sequence", &.{.{ "elements", .{ .array = elems.items } }});
}

test "ATEM native grammar: emits Muse-Glimmer recipient call with optional to=self thinking" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"book_flight\",\"parameters\":{\"type\":\"object\",\"properties\":{\"from\":{\"type\":\"string\"},\"cabin\":{\"type\":\"string\",\"enum\":[\"economy\",\"business\"]},\"passengers\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"}},\"required\":[\"name\",\"age\"]}}},\"required\":[\"from\",\"cabin\",\"passengers\"]}}}]")).ok;
    const g_off = (try build(a, tools.array, false, false)).?;
    for ([_][]const u8{ "to=book_flight<|message|><atem:function_calls>", "<atem:invoke name=\\\"book_flight\\\">", "<atem:parameter name=\\\"from\\\">", "economy", "business", "<atem:parameter name=\\\"passengers\\\">", "</atem:invoke>" }) |s|
        try std.testing.expect(std.mem.indexOf(u8, g_off, s) != null);
    try std.testing.expect(std.mem.indexOf(u8, g_off, "to=self") == null);
    const g_on = (try build(a, tools.array, false, true)).?;
    try std.testing.expect(std.mem.indexOf(u8, g_on, "to=self<|message|>") != null);
    try std.testing.expect(isNative("to=tfprobe_fn<|message|><atem:function_calls>\n<atem:invoke name=\"tfprobe_fn\">\n<atem:parameter name=\"tfprobe_k\">v</atem:parameter>", "tfprobe_fn", "tfprobe_k"));

    // Schemas with constraints ATEM does not enforce must fall back to null (schema-preserving JSON path).
    const fallbacks = [_][]const u8{
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"enum\":[\"a\",\"bb\"],\"minLength\":2}},\"required\":[\"x\"]}}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"minProperties\":1,\"properties\":{\"x\":{\"type\":\"string\"}}}}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"additionalProperties\":true,\"properties\":{\"x\":{\"type\":\"string\"}}}}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"const\":{\"x\":\"allowed\"},\"properties\":{\"x\":{\"type\":\"string\"}},\"required\":[\"x\"]}}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"enum\":[{\"x\":\"allowed\"}],\"properties\":{\"x\":{\"type\":\"string\"}},\"required\":[\"x\"]}}}]",
    };
    for (fallbacks) |spec| {
        const parsed = (try json.parse(a, spec)).ok;
        try std.testing.expect((try build(a, parsed.array, false, false)) == null);
    }
}
