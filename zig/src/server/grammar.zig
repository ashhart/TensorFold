//! Structured-output fields checked as ``engine.grammar.request_spec`` checks them; the engine enforces them.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const pyrepr = @import("pyrepr.zig");
const tool_specs = @import("tool_specs.zig");
const structural_tag = @import("structural_tag.zig");
const Value = json.Value;
const Cx = errors.Cx;

pub const fields = [_][]const u8{ "response_format", "guided_json", "guided_regex", "guided_choice", "guided_grammar", "structured_outputs" };

/// The most bytes a grammar's text may be: xgrammar compiles it under one lock, in time that grows with its square.
pub const max_text = 512 * 1024;
pub const max_nesting = 128;

fn isDepthError(msg: []const u8) bool {
    return std.mem.startsWith(u8, msg, "maximum recursion depth exceeded");
}

/// Reject recursive-descent inputs before they reach xgrammar's fixed-size compile-thread stack.
pub fn checkNesting(cx: *Cx, kind: Kind, text_value: []const u8, field: []const u8) errors.Refused!void {
    const deep = if (kind == .grammar or kind == .regex)
        tooNested(kind == .regex, text_value)
    else if (kind == .json_schema) switch (try json.parseText(cx.a, text_value)) {
        .ok => |schema| schemaTooNested(schema, 0),
        .err => |msg| isDepthError(msg),
    } else if (kind == .structural_tag) switch (try json.parseText(cx.a, text_value)) {
        .ok => |tag| try structuralTagTooNested(cx.a, tag, 0),
        .err => |msg| isDepthError(msg),
    } else false;
    if (deep) return cx.fail(.request, "{s}: nesting exceeds the {d}-level limit", .{ field, max_nesting });
}

fn isSchemaMapKeyword(k: []const u8) bool {
    return std.mem.eql(u8, k, "properties") or std.mem.eql(u8, k, "$defs") or std.mem.eql(u8, k, "definitions") or
        std.mem.eql(u8, k, "dependentSchemas") or std.mem.eql(u8, k, "dependencies");
}

fn isSingleSchemaKeyword(k: []const u8) bool {
    return std.mem.eql(u8, k, "items") or std.mem.eql(u8, k, "additionalItems") or std.mem.eql(u8, k, "prefixItems") or
        std.mem.eql(u8, k, "contains") or std.mem.eql(u8, k, "additionalProperties") or std.mem.eql(u8, k, "unevaluatedProperties") or
        std.mem.eql(u8, k, "unevaluatedItems") or std.mem.eql(u8, k, "propertyNames") or std.mem.eql(u8, k, "not") or
        std.mem.eql(u8, k, "if") or std.mem.eql(u8, k, "then") or std.mem.eql(u8, k, "else") or std.mem.eql(u8, k, "contentSchema");
}

fn isSchemaListKeyword(k: []const u8) bool {
    return std.mem.eql(u8, k, "allOf") or std.mem.eql(u8, k, "anyOf") or std.mem.eql(u8, k, "oneOf");
}

/// Checks schema-recognized regex and subschema positions, skipping literal data under const/enum/default/examples.
fn schemaTooNested(v: Value, depth: usize) bool {
    if (depth > max_nesting) return true;
    if (v != .object) return false;
    const o = v.object;
    for (o.keys(), o.values()) |k, item| {
        if (std.mem.eql(u8, k, "pattern")) {
            if (item == .string and tooNested(true, item.string)) return true;
        } else if (std.mem.eql(u8, k, "patternProperties")) {
            if (item == .object) for (item.object.keys(), item.object.values()) |pk, pv| {
                if (tooNested(true, pk) or schemaTooNested(pv, depth + 1)) return true;
            };
        } else if (isSchemaMapKeyword(k)) {
            if (item == .object) for (item.object.values()) |sv| if (schemaTooNested(sv, depth + 1)) return true;
        } else if (isSingleSchemaKeyword(k)) {
            if (item == .object and schemaTooNested(item, depth + 1)) return true;
            if (item == .array and (std.mem.eql(u8, k, "items") or std.mem.eql(u8, k, "prefixItems"))) {
                for (item.array) |el| if (schemaTooNested(el, depth + 1)) return true;
            }
        } else if (isSchemaListKeyword(k)) {
            if (item == .array) for (item.array) |el| if (schemaTooNested(el, depth + 1)) return true;
        }
    }
    return false;
}

fn schemaValueTooNested(a: std.mem.Allocator, sv: Value, depth: usize) std.mem.Allocator.Error!bool {
    if (sv == .object) return schemaTooNested(sv, depth);
    if (sv == .string) return switch (try json.parseText(a, sv.string)) {
        .ok => |parsed| schemaTooNested(parsed, depth),
        .err => |msg| isDepthError(msg),
    };
    return false;
}

/// Walks structural_tag nodes by type so regex/grammar/schema children stay bounded and literals stay free.
fn structuralTagTooNested(a: std.mem.Allocator, v: Value, depth: usize) std.mem.Allocator.Error!bool {
    if (depth > max_nesting) return true;
    if (v != .object) return false;
    const o = v.object;
    const kind = if (o.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
    if (std.mem.eql(u8, kind, "regex")) {
        for ([_][]const u8{ "pattern", "regex" }) |rk| if (o.get(rk)) |rv| if (rv == .string and tooNested(true, rv.string)) return true;
        return false;
    }
    if (std.mem.eql(u8, kind, "grammar") or std.mem.eql(u8, kind, "ebnf")) {
        if (o.get("grammar")) |gv| if (gv == .string and tooNested(false, gv.string)) return true;
        return false;
    }
    if (std.mem.eql(u8, kind, "json_schema")) {
        for ([_][]const u8{ "json_schema", "schema" }) |sk| if (o.get(sk)) |sv| {
            if (try schemaValueTooNested(a, sv, depth + 1)) return true;
        };
        return false;
    }
    if (std.mem.eql(u8, kind, "const_string") or std.mem.eql(u8, kind, "any_text")) return false;
    if (std.mem.eql(u8, kind, "structural_tag") or std.mem.eql(u8, kind, "triggered_tags") or std.mem.eql(u8, kind, "tag") or
        std.mem.eql(u8, kind, "sequence") or std.mem.eql(u8, kind, "or") or std.mem.eql(u8, kind, "tags_with_separator") or
        std.mem.eql(u8, kind, "star") or std.mem.eql(u8, kind, "plus") or std.mem.eql(u8, kind, "optional") or
        std.mem.eql(u8, kind, "qwen_xml_parameter"))
    {
        for ([_][]const u8{ "format", "content", "inner", "child" }) |ck| if (o.get(ck)) |cv| {
            if (try structuralTagTooNested(a, cv, depth + 1)) return true;
        };
        for ([_][]const u8{ "elements", "tags", "formats", "options", "structures" }) |ak| if (o.get(ak)) |av| {
            if (av == .array) for (av.array) |el| if (try structuralTagTooNested(a, el, depth + 1)) return true;
        };
        for ([_][]const u8{ "schema", "json_schema" }) |sk| if (o.get(sk)) |sv| {
            if (try schemaValueTooNested(a, sv, depth + 1)) return true;
        };
        return false;
    }
    return schemaTooNested(v, depth);
}

/// Whether `text_value` nests past max_nesting: open groups plus, in a regex, quantifiers stacked on one element.
fn tooNested(regex: bool, text_value: []const u8) bool {
    var depth: usize = 0;
    var stacked: usize = 0;
    var quote: ?u8 = null;
    var escaped = false;
    var character_class = false;
    var counted = false;
    var opened = false;
    for (text_value) |ch| {
        const after_open = opened;
        opened = false;
        if (escaped) {
            escaped = false;
            stacked = 0;
            continue;
        }
        if (ch == '\\') {
            escaped = true;
            continue;
        }
        if (quote) |q| {
            if (ch == q) quote = null;
            continue;
        }
        if (!regex and (ch == '"' or ch == '\'')) {
            quote = ch;
            continue;
        }
        if (regex) {
            if (ch == '[' and !character_class) {
                character_class = true;
                stacked = 0;
                continue;
            }
            if (ch == ']' and character_class) {
                character_class = false;
                continue;
            }
            if (character_class) continue;
            if (counted) {
                counted = ch != '}';
                continue;
            }
            // a quantifier wraps the element before it, so a run of them nests as groups do; `(?` opens a group kind
            if (ch == '*' or ch == '+' or ch == '{' or (ch == '?' and !after_open)) {
                counted = ch == '{';
                stacked += 1;
                if (depth + stacked > max_nesting) return true;
                continue;
            }
            stacked = 0;
        }
        if (ch == '(') {
            depth += 1;
            opened = true;
            if (depth > max_nesting) return true;
        } else if (ch == ')') {
            depth -|= 1;
        }
    }
    return false;
}

pub const Kind = @FieldType(api.Structure, "kind");
pub const Spec = struct { kind: Kind, text: []const u8 = "", field: []const u8 = "response_format" };

/// The text vocabulary within the grammar ABI range: text_config, llm_config, then root.
pub fn vocabSize(cfg: Value) ?u32 {
    for ([_]?Value{ cfg.get("text_config"), cfg.get("llm_config"), cfg }) |part| if (part) |p| {
        const v = p.get("vocab_size") orelse continue;
        const n = v.int64() orelse continue;
        if (n > 0 and n <= std.math.maxInt(c_int)) return @intCast(n);
    };
    return null;
}

/// The JSON decoder's own message, without its position.
fn bareMessage(full: []const u8) []const u8 {
    const at = std.mem.lastIndexOf(u8, full, ": line ") orelse return full;
    return full[0..at];
}

fn schemaText(cx: *Cx, raw: Value, where: []const u8) errors.Refused![]const u8 {
    return json.stringify(cx.a, try schemaValue(cx, raw, where), .{ .ascii = false });
}

/// A schema field as its object: JSON text parsed, true as {}, anything else but an object refused.
pub fn schemaValue(cx: *Cx, raw: Value, where: []const u8) errors.Refused!Value {
    var value = raw;
    if (raw == .string) value = switch (try json.parseText(cx.a, raw.string)) {
        .ok => |v| v,
        .err => |e| return cx.fail(.request, "{s} is not valid JSON: {s}", .{ where, bareMessage(e) }),
    };
    if (value == .bool) value = if (value.bool) .{ .object = try json.newObject(cx.a) } else .null;
    if (value != .object) return cx.fail(.request, "{s} must be a JSON schema object", .{where});
    return value;
}

fn text(cx: *Cx, v: Value, where: []const u8) errors.Refused![]const u8 {
    if (v != .string or v.string.len == 0) return cx.fail(.request, "{s} must be a non-empty string", .{where});
    return v.string;
}

fn choices(cx: *Cx, v: Value, where: []const u8) errors.Refused![]const u8 {
    const ok = v == .array and v.array.len > 0 and for (v.array) |c| {
        if (c != .string or c.string.len == 0) break false;
    } else true;
    if (!ok) return cx.fail(.request, "{s} must be a non-empty list of non-empty strings", .{where});
    return json.stringify(cx.a, v, .{ .ascii = false });
}

fn read(cx: *Cx, kind: Kind, v: Value, where: []const u8) errors.Refused![]const u8 {
    return switch (kind) {
        .json_schema => schemaText(cx, v, where),
        .choice => choices(cx, v, where),
        else => text(cx, v, where),
    };
}

/// The body's structured-output request, null for plain text; a refusal when it is malformed.
pub fn spec(cx: *Cx, body: Value) errors.Refused!?Spec {
    if (body.field("response_format")) |rf| {
        if (rf != .object) return cx.refuse("response_format must be an object such as {\"type\": \"json_object\"}");
        const kind = rf.get("type");
        const name = if (kind != null and kind.? == .string) kind.?.string else "";
        if (kind != null and kind.? == .string and std.mem.eql(u8, name, "json_object")) return .{ .kind = .json };
        if (kind != null and kind.? == .string and std.mem.eql(u8, name, "json_schema")) {
            const js = rf.get("json_schema");
            if (js == null or js.? != .object or js.?.field("schema") == null) return cx.refuse("response_format json_schema needs json_schema.schema (a JSON schema object)");
            return .{ .kind = .json_schema, .text = try schemaText(cx, js.?.get("schema").?, "response_format json_schema.schema") };
        }
        if (kind != null and kind.? == .string and std.mem.eql(u8, name, "structural_tag")) return .{ .kind = .structural_tag, .text = try structural_tag.build(cx, rf) };
        if (!(kind != null and kind.? == .string and std.mem.eql(u8, name, "text")))
            return cx.fail(.request, "response_format type must be text, json_object or json_schema, not {s}", .{try pyrepr.repr(cx.a, kind)});
    }
    const guided = [_]struct { []const u8, Kind }{ .{ "guided_json", .json_schema }, .{ "guided_regex", .regex }, .{ "guided_choice", .choice }, .{ "guided_grammar", .grammar } };
    for (guided) |g| if (body.field(g[0])) |v| return .{ .kind = g[1], .text = try read(cx, g[1], v, g[0]), .field = g[0] };
    const so = body.field("structured_outputs") orelse return null;
    if (so != .object) return cx.refuse("structured_outputs must be an object such as {\"json\": {...}}");
    var given: std.ArrayList([]const u8) = .empty;
    for (so.object.keys(), so.object.values()) |k, v| if (v != .null and !(v == .bool and !v.bool)) try given.append(cx.a, k);
    std.mem.sort([]const u8, given.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.less);
    const known = [_]struct { []const u8, Kind }{ .{ "json", .json_schema }, .{ "regex", .regex }, .{ "choice", .choice }, .{ "grammar", .grammar } };
    var other: std.ArrayList([]const u8) = .empty;
    for (given.items) |k| {
        const is_known = for (known) |kn| {
            if (std.mem.eql(u8, kn[0], k)) break true;
        } else std.mem.eql(u8, k, "json_object");
        if (!is_known) try other.append(cx.a, k);
    }
    if (other.items.len > 0) return cx.fail(.request, "structured_outputs {s} is not supported: use json, json_object, regex, choice or grammar", .{try std.mem.join(cx.a, ", ", other.items)});
    for (given.items) |k| for (known) |kn| if (std.mem.eql(u8, kn[0], k))
        return .{ .kind = kn[1], .text = try read(cx, kn[1], so.get(k).?, try std.fmt.allocPrint(cx.a, "structured_outputs.{s}", .{k})), .field = "structured_outputs" };
    if (json.truthyField(so, "json_object")) return .{ .kind = .json, .field = "structured_outputs" };
    return null;
}

/// Reads `config.json` from `model_dir` and extracts its vocabulary size, setting `problem` on failure.
pub fn configVocab(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, problem: *[]const u8) ?u32 {
    const path = std.fs.path.join(a, &.{ model_dir, "config.json" }) catch {
        problem.* = "out of memory";
        return null;
    };
    const text_bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch {
        problem.* = "the checkpoint has no config.json";
        return null;
    };
    const cfg = switch (json.parse(a, text_bytes) catch {
        problem.* = "out of memory";
        return null;
    }) {
        .ok => |v| v,
        .err => {
            problem.* = "config.json is not JSON";
            return null;
        },
    };
    return vocabSize(cfg) orelse {
        problem.* = "structured output needs the checkpoint's config.json vocab_size";
        return null;
    };
}

/// ``grammar.refusal``: a malformed grammar, or one beside a required call, refused before any header.
pub fn refusal(cx: *Cx, body: Value) errors.Refused!void {
    const s = try spec(cx, body) orelse return;
    const tools = body.get("tools");
    if (tools != null and tools.?.truthy() and try tool_specs.choiceRequiresCall(cx.a, body.get("tool_choice")))
        return cx.fail(.request, "{s} cannot be combined with tool_choice \"required\" or a named function: send one", .{s.field});
}

test "grammar vocabulary reads Nemotron Omni's text model" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = (try json.parse(a,
        \\{"model_type":"nemotron_h_omni","llm_config":{"model_type":"nemotron_h","vocab_size":131072}}
    )).ok;
    try std.testing.expectEqual(@as(?u32, 131072), vocabSize(cfg));
}

test "grammar vocabulary preserves nested text and root precedence" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { []const u8, ?u32 }{
        .{ "{\"vocab_size\":32000}", 32000 },
        .{ "{\"text_config\":{\"vocab_size\":32001},\"vocab_size\":32000}", 32001 },
        .{ "{\"text_config\":{},\"vocab_size\":32000}", 32000 },
        .{ "{\"text_config\":null,\"vocab_size\":32000}", 32000 },
        .{ "{\"llm_config\":{\"vocab_size\":131072},\"vocab_size\":32000}", 131072 },
        .{ "{\"llm_config\":null,\"vocab_size\":32000}", 32000 },
        .{ "{\"text_config\":{\"vocab_size\":-1},\"llm_config\":{\"vocab_size\":131072}}", 131072 },
        .{ "{\"vocab_size\":2147483647}", 2147483647 },
        .{ "{\"vocab_size\":2147483648}", null },
        .{ "{\"vocab_size\":4294967295}", null },
        .{ "{\"text_config\":{\"vocab_size\":2147483648},\"llm_config\":{\"vocab_size\":131072}}", 131072 },
        .{ "{\"text_config\":{\"vocab_size\":32001},\"llm_config\":{\"vocab_size\":131072},\"vocab_size\":32000}", 32001 },
        .{ "{}", null },
        .{ "{\"vocab_size\":-1}", null },
        .{ "{\"vocab_size\":0}", null },
        .{ "{\"vocab_size\":4294967296}", null },
        .{ "{\"vocab_size\":\"131072\"}", null },
        .{ "{\"vocab_size\":true}", null },
    };
    for (cases) |c| {
        const cfg = (try json.parse(a, c[0])).ok;
        try std.testing.expectEqual(c[1], vocabSize(cfg));
    }
}

test "grammar and regex nesting is refused before compiler recursion" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    var deep: [max_nesting + 1]u8 = @splat('(');
    try std.testing.expectError(error.Refused, checkNesting(&cx, .grammar, &deep, "grammar"));
    try checkNesting(&cx, .json_schema, &deep, "schema");
    var bounded: [max_nesting]u8 = @splat('(');
    try checkNesting(&cx, .regex, &bounded, "regex");
    const literals = "root ::= \"((((((((\"";
    try checkNesting(&cx, .grammar, literals, "grammar");
    const regex_class = "[()\\\\(]{2}";
    try checkNesting(&cx, .regex, regex_class, "regex");
}

/// `unit` written `n` times.
fn times(a: std.mem.Allocator, unit: []const u8, n: usize) ![]const u8 {
    const out = try a.alloc(u8, unit.len * n);
    for (0..n) |i| @memcpy(out[i * unit.len ..][0..unit.len], unit);
    return out;
}

test "security: a regex inside a schema, and quantifiers stacked on one element, meet the same nesting limit" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    const deep = try std.mem.concat(a, u8, &.{ try times(a, "(", max_nesting + 1), "a", try times(a, ")", max_nesting + 1) });
    const most = try std.mem.concat(a, u8, &.{ try times(a, "(?:", max_nesting), "a", try times(a, ")", max_nesting) });
    const stars = try times(a, "*", max_nesting + 1);
    // wherever a schema carries a regex: a pattern, a patternProperties key, under $defs and anyOf, in a tool's tag
    const carriers = [_][]const []const u8{
        &.{ "{\"type\":\"string\",\"pattern\":\"", deep, "\"}" },
        &.{ "{\"type\":\"object\",\"patternProperties\":{\"", deep, "\":{\"type\":\"string\"}}}" },
        &.{ "{\"$defs\":{\"x\":{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"string\",\"pattern\":\"", deep, "\"}]}},\"$ref\":\"#/$defs/x\"}" },
        &.{ "{\"type\":\"string\",\"pattern\":\"a", stars, "\"}" },
    };
    for (carriers) |parts| {
        const text_value = try std.mem.concat(a, u8, parts);
        try std.testing.expectError(error.Refused, checkNesting(&cx, .json_schema, text_value, "schema"));
        try std.testing.expectError(error.Refused, checkNesting(&cx, .structural_tag, text_value, "tools"));
    }
    // at the limit, and where the same text is no regex, nothing changes
    try checkNesting(&cx, .json_schema, try std.mem.concat(a, u8, &.{ "{\"type\":\"string\",\"pattern\":\"", most, "\"}" }), "schema");
    const plain = &.{ "{\"properties\":{\"pattern\":{\"type\":\"string\",\"description\":\"", deep, "\"}},\"enum\":[\"", deep, "\"]}" };
    try checkNesting(&cx, .json_schema, try std.mem.concat(a, u8, plain), "schema");
    // literal objects under const, enum, default and examples are data, not regex rules
    const literal_data = [_][]const []const u8{
        &.{ "{\"type\":\"object\",\"const\":{\"pattern\":\"", deep, "\",\"patternProperties\":{\"", deep, "\":{\"type\":\"string\"}}}}" },
        &.{ "{\"type\":\"object\",\"enum\":[{\"pattern\":\"", deep, "\"}]}" },
        &.{ "{\"type\":\"object\",\"default\":{\"pattern\":\"", deep, "\"}}" },
        &.{ "{\"type\":\"object\",\"examples\":[{\"pattern\":\"", deep, "\"}]}" },
    };
    for (literal_data) |parts| {
        const text_value = try std.mem.concat(a, u8, parts);
        try checkNesting(&cx, .json_schema, text_value, "schema");
        const wrapped = try std.mem.concat(a, u8, &.{ "{\"type\":\"structural_tag\",\"format\":{\"type\":\"triggered_tags\",\"triggers\":[\"<a\"],\"tags\":[{\"type\":\"tag\",\"begin\":\"<a>\",\"content\":{\"type\":\"json_schema\",\"json_schema\":", text_value, "},\"end\":\"</a>\"}]}}" });
        try checkNesting(&cx, .structural_tag, wrapped, "tools");
    }
    const tag_regex = try std.mem.concat(a, u8, &.{ "{\"type\":\"structural_tag\",\"format\":{\"type\":\"regex\",\"pattern\":\"", deep, "\"}}" });
    try std.testing.expectError(error.Refused, checkNesting(&cx, .structural_tag, tag_regex, "tools"));
    try checkNesting(&cx, .regex, most, "regex");
    try checkNesting(&cx, .regex, try std.mem.concat(a, u8, &.{ "(a+?|b{2,3}?|[*+?{]*)", try times(a, "x?", 400) }), "regex");
    const stacked = [_][]const []const u8{ &.{ "a", stars }, &.{ "a", try times(a, "{1}", max_nesting + 1) }, &.{ try times(a, "(", 100), "a", try times(a, "+?", 15) } };
    for (stacked) |parts| try std.testing.expectError(error.Refused, checkNesting(&cx, .regex, try std.mem.concat(a, u8, parts), "regex"));
    try checkNesting(&cx, .grammar, try std.mem.concat(a, u8, &.{ "root ::= \"a\"", try times(a, "*", 400) }), "grammar");
}

test "security: deeply nested JSON schemas, structural tags, and stringified tag schemas meet the nesting limit" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    const deep_items = try std.mem.concat(a, u8, &.{ try times(a, "{\"items\":", max_nesting + 1), "{\"type\":\"string\"}", try times(a, "}", max_nesting + 1) });
    try std.testing.expectError(error.Refused, checkNesting(&cx, .json_schema, deep_items, "schema"));
    const ok_items = try std.mem.concat(a, u8, &.{ try times(a, "{\"items\":", max_nesting), "{\"type\":\"string\"}", try times(a, "}", max_nesting) });
    try checkNesting(&cx, .json_schema, ok_items, "schema");
    const deep_any = try std.mem.concat(a, u8, &.{ try times(a, "{\"anyOf\":[", max_nesting + 1), "{\"type\":\"string\"}", try times(a, "]}", max_nesting + 1) });
    try std.testing.expectError(error.Refused, checkNesting(&cx, .json_schema, deep_any, "schema"));
    const deep_tag = try std.mem.concat(a, u8, &.{ try times(a, "{\"type\":\"optional\",\"content\":", max_nesting + 1), "{\"type\":\"const_string\",\"value\":\"x\"}", try times(a, "}", max_nesting + 1) });
    try std.testing.expectError(error.Refused, checkNesting(&cx, .structural_tag, deep_tag, "tools"));
    const ok_tag = try std.mem.concat(a, u8, &.{ try times(a, "{\"type\":\"optional\",\"content\":", max_nesting), "{\"type\":\"const_string\",\"value\":\"x\"}", try times(a, "}", max_nesting) });
    try checkNesting(&cx, .structural_tag, ok_tag, "tools");
    const deep_re = try std.mem.concat(a, u8, &.{ try times(a, "(", max_nesting + 1), "a", try times(a, ")", max_nesting + 1) });
    const qwen_str_schema = try std.mem.concat(a, u8, &.{ "{\"type\":\"qwen_xml_parameter\",\"schema\":\"{\\\"type\\\":\\\"string\\\",\\\"pattern\\\":\\\"", deep_re, "\\\"}\"}" });
    try std.testing.expectError(error.Refused, checkNesting(&cx, .structural_tag, qwen_str_schema, "tools"));
    const over_900 = try std.mem.concat(a, u8, &.{ try times(a, "{\"items\":", 901), "{\"type\":\"string\"}", try times(a, "}", 901) });
    try std.testing.expectError(error.Refused, checkNesting(&cx, .json_schema, over_900, "schema"));
    const over_900_json_str = try json.stringify(a, .{ .string = over_900 }, .{ .ascii = false });
    const over_900_tag = try std.mem.concat(a, u8, &.{ "{\"type\":\"json_schema\",\"json_schema\":", over_900_json_str, "}" });
    try std.testing.expectError(error.Refused, checkNesting(&cx, .structural_tag, over_900_tag, "tools"));
}
