//! Sanitize JSON Schema string constraints that make xgrammar XML tool formats skip tag-closing exclusions.
const std = @import("std");
const json = @import("json");
const grammar = @import("grammar.zig");
const tool_grammar = @import("tool_grammar.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// XML structural-tag styles whose string rule loses its closing-tag exclusion on length bounds or unknown formats.
pub fn isXmlStyle(style_name: []const u8) bool {
    return std.mem.endsWith(u8, style_name, "_xml");
}

/// JSON Schema formats natively mapped by xgrammar to strict grammars that cannot match XML closing tags.
const safe_xml_formats = [_][]const u8{
    "date",
    "time",
    "date-time",
    "duration",
    "uuid",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "uri",
    "uri-reference",
};

fn isSafeXmlFormat(name: []const u8) bool {
    for (safe_xml_formats) |allowed| if (std.mem.eql(u8, name, allowed)) return true;
    return false;
}

fn isLiteralKeyword(k: []const u8) bool {
    return std.mem.eql(u8, k, "const") or std.mem.eql(u8, k, "enum") or
        std.mem.eql(u8, k, "default") or std.mem.eql(u8, k, "examples");
}

fn isSchemaMapKeyword(k: []const u8) bool {
    return std.mem.eql(u8, k, "properties") or std.mem.eql(u8, k, "$defs") or
        std.mem.eql(u8, k, "definitions") or std.mem.eql(u8, k, "patternProperties") or
        std.mem.eql(u8, k, "dependentSchemas");
}

fn isSingleSchemaKeyword(k: []const u8) bool {
    return std.mem.eql(u8, k, "items") or std.mem.eql(u8, k, "additionalItems") or
        std.mem.eql(u8, k, "prefixItems") or std.mem.eql(u8, k, "contains") or
        std.mem.eql(u8, k, "additionalProperties") or std.mem.eql(u8, k, "unevaluatedProperties") or
        std.mem.eql(u8, k, "unevaluatedItems") or std.mem.eql(u8, k, "propertyNames") or
        std.mem.eql(u8, k, "not") or std.mem.eql(u8, k, "if") or
        std.mem.eql(u8, k, "then") or std.mem.eql(u8, k, "else") or
        std.mem.eql(u8, k, "contentSchema");
}

fn isSchemaListKeyword(k: []const u8) bool {
    return std.mem.eql(u8, k, "allOf") or std.mem.eql(u8, k, "anyOf") or std.mem.eql(u8, k, "oneOf");
}

/// Copy `schema` without string length bounds or unsafe formats, leaving caller memory and literals intact.
pub fn sanitize(a: Allocator, schema: Value) Allocator.Error!Value {
    return sanitizeNode(a, schema, 0);
}

fn sanitizeNode(a: Allocator, v: Value, depth: usize) Allocator.Error!Value {
    if (depth > grammar.max_nesting or v != .object) return v;
    const out = try json.newObject(a);
    for (v.object.keys(), v.object.values()) |k, item| {
        if (std.mem.eql(u8, k, "minLength") or std.mem.eql(u8, k, "maxLength")) continue;
        if (std.mem.eql(u8, k, "format")) {
            if (item == .string and isSafeXmlFormat(item.string)) try out.put(a, k, item);
            continue;
        }
        if (isLiteralKeyword(k)) {
            try out.put(a, k, item);
        } else if (isSchemaMapKeyword(k)) {
            if (item == .object) {
                const sub = try json.newObject(a);
                for (item.object.keys(), item.object.values()) |pk, pv| {
                    try sub.put(a, pk, try sanitizeNode(a, pv, depth + 1));
                }
                try out.put(a, k, .{ .object = sub });
            } else {
                try out.put(a, k, item);
            }
        } else if (std.mem.eql(u8, k, "dependencies")) {
            if (item == .object) {
                const sub = try json.newObject(a);
                for (item.object.keys(), item.object.values()) |dk, dv| {
                    try sub.put(a, dk, if (dv == .object) try sanitizeNode(a, dv, depth + 1) else dv);
                }
                try out.put(a, k, .{ .object = sub });
            } else {
                try out.put(a, k, item);
            }
        } else if (isSingleSchemaKeyword(k)) {
            if (item == .object) {
                try out.put(a, k, try sanitizeNode(a, item, depth + 1));
            } else if (item == .array and (std.mem.eql(u8, k, "items") or std.mem.eql(u8, k, "prefixItems"))) {
                try out.put(a, k, try sanitizeArray(a, item.array, depth + 1));
            } else {
                try out.put(a, k, item);
            }
        } else if (isSchemaListKeyword(k)) {
            if (item == .array) {
                try out.put(a, k, try sanitizeArray(a, item.array, depth + 1));
            } else {
                try out.put(a, k, item);
            }
        } else {
            try out.put(a, k, item);
        }
    }
    return .{ .object = out };
}

fn sanitizeArray(a: Allocator, items: []const Value, depth: usize) Allocator.Error!Value {
    const out = try a.alloc(Value, items.len);
    for (items, out) |el, *dst| dst.* = try sanitizeNode(a, el, depth);
    return .{ .array = out };
}

test "xml schema sanitize: strips minLength, maxLength, and unknown formats across combinators and $defs without mutating input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw_text =
        \\{"type":"object","properties":{"plain":{"type":"string"},"bounded":{"type":"string","minLength":1,"maxLength":200},"custom_fmt":{"type":"string","format":"custom-id"},"safe_fmt":{"type":"string","format":"date-time"},"ptr_fmt":{"type":"string","format":"json-pointer"},"opt":{"anyOf":[{"type":"string","minLength":1},{"type":"null"}]},"one":{"oneOf":[{"type":"string","maxLength":50},{"type":"integer"}]},"all":{"allOf":[{"type":"string"},{"minLength":2,"format":"slug"}]},"arr":{"type":"array","items":{"type":"string","minLength":1,"format":"custom-tag"}},"minLength":{"type":"integer","minimum":1},"format":{"type":"string","minLength":1,"format":"unknown"},"lit":{"type":"object","const":{"minLength":5,"format":"custom"},"default":{"maxLength":9}}},"$defs":{"S":{"type":"string","minLength":3,"maxLength":9,"format":"custom-ref"}},"required":["plain","bounded"]}
    ;
    const raw = (try json.parse(a, raw_text)).ok;
    const clean = try sanitize(a, raw);
    const props = clean.get("properties").?;
    // Caller memory must remain untouched.
    try std.testing.expect(raw.get("properties").?.get("bounded").?.get("minLength") != null);
    try std.testing.expect(raw.get("$defs").?.get("S").?.get("format") != null);
    // Stripped on direct string properties.
    try std.testing.expectEqualStrings("string", props.get("plain").?.strField("type").?);
    try std.testing.expect(props.get("bounded").?.get("minLength") == null);
    try std.testing.expect(props.get("bounded").?.get("maxLength") == null);
    try std.testing.expect(props.get("custom_fmt").?.get("format") == null);
    // Safe recognized format preserved; unsafe json-pointer stripped.
    try std.testing.expectEqualStrings("date-time", props.get("safe_fmt").?.strField("format").?);
    try std.testing.expect(props.get("ptr_fmt").?.get("format") == null);
    // Combinators, items, and $defs sanitized recursively.
    try std.testing.expect(props.get("opt").?.get("anyOf").?.array[0].get("minLength") == null);
    try std.testing.expect(props.get("one").?.get("oneOf").?.array[0].get("maxLength") == null);
    try std.testing.expect(props.get("all").?.get("allOf").?.array[1].get("minLength") == null);
    try std.testing.expect(props.get("all").?.get("allOf").?.array[1].get("format") == null);
    try std.testing.expect(props.get("arr").?.get("items").?.get("minLength") == null);
    try std.testing.expect(props.get("arr").?.get("items").?.get("format") == null);
    const def_s = clean.get("$defs").?.get("S").?;
    try std.testing.expect(def_s.get("minLength") == null and def_s.get("maxLength") == null and def_s.get("format") == null);
    // Property names literally called "minLength" and "format" stay intact while their values are sanitized.
    try std.testing.expectEqualStrings("integer", props.get("minLength").?.strField("type").?);
    try std.testing.expectEqualStrings("string", props.get("format").?.strField("type").?);
    try std.testing.expect(props.get("format").?.get("minLength") == null and props.get("format").?.get("format") == null);
    // Literal data under const/default is preserved verbatim.
    try std.testing.expect(props.get("lit").?.get("const").?.get("minLength") != null);
    try std.testing.expect(props.get("lit").?.get("default").?.get("maxLength") != null);
}

test "xml schema sanitize: applied to all XML tool styles and never alters JSON/Gemma/Mistral schemas" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a,
        \\[{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object","properties":{"a":{"type":"string","minLength":1,"maxLength":200,"format":"custom-id"},"b":{"anyOf":[{"type":"string","minLength":1},{"type":"null"}]},"ts":{"type":"string","format":"uuid"}},"required":["a"]}}}]
    )).ok.array;
    for ([_]tool_grammar.Style{ .deepseek, .xml, .glm, .minimax }) |s| {
        for ([_][]const u8{ try tool_grammar.build(a, s, tools, false), try tool_grammar.optional(a, s, tools, false, false) }) |text| {
            try std.testing.expect(std.mem.indexOf(u8, text, "\"minLength\"") == null);
            try std.testing.expect(std.mem.indexOf(u8, text, "\"maxLength\"") == null);
            try std.testing.expect(std.mem.indexOf(u8, text, "custom-id") == null);
            try std.testing.expect(std.mem.indexOf(u8, text, "\"format\":\"uuid\"") != null);
        }
    }
    for ([_]tool_grammar.Style{ .json, .gemma, .mistral }) |s| {
        const text = try tool_grammar.build(a, s, tools, false);
        try std.testing.expect(std.mem.indexOf(u8, text, "\"minLength\":1") != null);
        try std.testing.expect(std.mem.indexOf(u8, text, "\"maxLength\":200") != null);
        try std.testing.expect(std.mem.indexOf(u8, text, "\"format\":\"custom-id\"") != null);
    }
}
