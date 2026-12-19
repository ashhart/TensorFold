//! Completed LFM2 arguments checked against the schema constraints its grammar cannot express.
const std = @import("std");
const json = @import("json");
const tool_kinds = @import("tool_kinds.zig");
const tool_params = @import("tool_params.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// Keywords this small post-validator deliberately refuses instead of pretending to enforce.
const unsupported = [_][]const u8{
    "pattern",           "format",        "multipleOf",            "uniqueItems",      "contains",     "minContains", "maxContains",
    "patternProperties", "propertyNames", "dependentRequired",     "dependentSchemas", "dependencies", "if",          "then",
    "else",              "not",           "unevaluatedProperties", "unevaluatedItems", "prefixItems",
};

/// Keys whose value maps names (a property's, a definition's) to subschemas: the names are never keywords.
const named = [_][]const u8{ "properties", "$defs", "definitions", "patternProperties" };
/// Keys whose value is data, not a schema: nothing inside them is a keyword.
const data = [_][]const u8{ "enum", "const", "default", "examples" };

fn listed(key: []const u8, names: []const []const u8) bool {
    for (names) |name| if (std.mem.eql(u8, key, name)) return true;
    return false;
}

/// Whether every constraint in this schema has a post-validation implementation, judged at keyword positions only.
pub fn supported(schema: Value) bool {
    if (schema == .array) {
        for (schema.array) |item| if (!supported(item)) return false;
        return true;
    }
    if (schema != .object) return true;
    for (schema.object.keys(), schema.object.values()) |key, value| {
        if (listed(key, &unsupported)) return false;
        if (listed(key, &data)) continue;
        if (listed(key, &named)) {
            if (value == .object) for (value.object.values()) |sub| if (!supported(sub)) return false;
            continue;
        }
        if (!supported(value)) return false;
    }
    return true;
}

const max_steps: usize = 65_536;

const MemoKey = struct {
    schema: *const json.Object,
    value: *const Value,
    depth_one: bool,
};

const MemoEntry = union(enum) {
    in_progress,
    done: bool,
};

/// Whether `value` satisfies `schema`, including required children and local references.
pub fn valid(a: Allocator, value: Value, schema: Value) Allocator.Error!bool {
    if (!supported(schema) or !tool_params.finiteDecoded(value)) return false;
    var v: Validator = .{ .a = a, .root = schema };
    defer v.memo.deinit(a);
    var hit_limit = false;
    const ok = try node(&v, &value, schema, 0, &hit_limit);
    return ok and !v.exhausted;
}

const Validator = struct {
    a: Allocator,
    root: Value,
    memo: std.AutoHashMapUnmanaged(MemoKey, MemoEntry) = .empty,
    steps: usize = 0,
    exhausted: bool = false,
};

fn node(v: *Validator, value: *const Value, schema: Value, depth: usize, hit_limit: *bool) Allocator.Error!bool {
    if (depth > 64) {
        hit_limit.* = true;
        return false;
    }
    if (schema != .object) return true;
    if (v.steps >= max_steps) {
        v.exhausted = true;
        hit_limit.* = true;
        return false;
    }
    v.steps += 1;
    const key: MemoKey = .{ .schema = schema.object, .value = value, .depth_one = depth == 1 };
    if (v.memo.get(key)) |entry| switch (entry) {
        .in_progress => {
            hit_limit.* = true;
            return false;
        },
        .done => |ok| return ok,
    };
    try v.memo.put(v.a, key, .in_progress);
    var sub_limit = false;
    const ok = try checkObject(v, value, schema, depth, &sub_limit);
    if (sub_limit or v.exhausted) {
        hit_limit.* = true;
        _ = v.memo.remove(key);
    } else try v.memo.put(v.a, key, .{ .done = ok });
    return ok;
}

fn checkObject(v: *Validator, value: *const Value, schema: Value, depth: usize, hit_limit: *bool) Allocator.Error!bool {
    const a = v.a;
    const root = v.root;
    if (schema.get("$ref") != null) {
        const target = (try tool_kinds.resolved(a, schema, root)) orelse return false;
        if (!try node(v, value, target, depth + 1, hit_limit)) return false;
        if (schema.object.count() == 1) return true;
        var own = try json.copyObject(a, schema.object);
        _ = own.orderedRemove("$ref");
        return node(v, value, .{ .object = own }, depth + 1, hit_limit);
    }
    if (try tool_kinds.schemaKinds(a, schema, root)) |kinds| {
        const scalar_fallback = depth == 1 and value.* != .object and value.* != .array and !kinds.contains(.object) and !kinds.contains(.array);
        if (!scalar_fallback and !accepts(kinds, value.*)) return false;
    }
    if (schema.get("const")) |fixed| if (!equal(value.*, fixed)) return false;
    if (schema.get("enum")) |choices| {
        if (choices != .array) return false;
        var any = false;
        for (choices.array) |choice| {
            any = any or equal(value.*, choice);
        }
        if (!any) return false;
    }
    for ([_][]const u8{ "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum" }) |key| if (schema.get(key)) |limit| {
        const n = number(value.*) orelse return false;
        const bound = number(limit) orelse return false;
        const below = std.mem.startsWith(u8, key, "minimum") or std.mem.startsWith(u8, key, "exclusiveMinimum");
        const exclusive = std.mem.startsWith(u8, key, "exclusive");
        if (below and (n < bound or (exclusive and n == bound))) return false;
        if (!below and (n > bound or (exclusive and n == bound))) return false;
    };
    if (value.* == .string) {
        const len = std.unicode.utf8CountCodepoints(value.string) catch return false;
        if (schema.get("minLength")) |limit| if (try integer(limit)) |n| if (len < n) return false;
        if (schema.get("maxLength")) |limit| if (try integer(limit)) |n| if (len > n) return false;
    }
    if (value.* == .array) {
        if (schema.get("minItems")) |limit| if (try integer(limit)) |n| if (value.array.len < n) return false;
        if (schema.get("maxItems")) |limit| if (try integer(limit)) |n| if (value.array.len > n) return false;
        if (schema.get("items")) |items| for (value.array) |*item| if (!try node(v, item, items, depth + 1, hit_limit)) return false;
    }
    if (value.* == .object) {
        const properties = schema.get("properties");
        if (schema.get("minProperties")) |limit| if (try integer(limit)) |n| if (value.object.count() < n) return false;
        if (schema.get("maxProperties")) |limit| if (try integer(limit)) |n| if (value.object.count() > n) return false;
        if (schema.get("required")) |required| {
            if (required != .array) return false;
            for (required.array) |key| if (key != .string or value.object.get(key.string) == null) return false;
        }
        if (properties != null and properties.? == .object) for (properties.?.object.keys(), properties.?.object.values()) |key, child| {
            if (value.object.getPtr(key)) |item| if (!try node(v, item, child, depth + 1, hit_limit)) return false;
        };
        if (schema.get("additionalProperties")) |additional| for (value.object.keys(), value.object.values()) |key, *item| {
            if (properties != null and properties.? == .object and properties.?.object.get(key) != null) continue;
            if (additional == .bool and !additional.bool) return false;
            if (additional == .object and !try node(v, item, additional, depth + 1, hit_limit)) return false;
        };
    }
    if (schema.get("anyOf")) |branches| {
        var any = false;
        if (branches == .array) for (branches.array) |branch| {
            if (try node(v, value, branch, depth + 1, hit_limit)) {
                any = true;
                break;
            }
            if (v.exhausted) return false;
        };
        if (!any) return false;
    }
    if (schema.get("oneOf")) |branches| {
        if (branches != .array) return false;
        var matches: usize = 0;
        for (branches.array) |branch| {
            matches += @intFromBool(try node(v, value, branch, depth + 1, hit_limit));
            if (v.exhausted or matches > 1) return false;
        }
        if (matches != 1) return false;
    }
    if (schema.get("allOf")) |branches| {
        if (branches != .array) return false;
        for (branches.array) |branch| if (!try node(v, value, branch, depth + 1, hit_limit)) return false;
    }
    return true;
}

fn accepts(kinds: tool_kinds.Kinds, value: Value) bool {
    return switch (value) {
        .array => kinds.contains(.array),
        .object => kinds.contains(.object),
        .bool => kinds.contains(.boolean),
        .int => kinds.contains(.integer),
        .float => |f| kinds.contains(.number) or (kinds.contains(.integer) and @trunc(f) == f),
        .null => kinds.contains(.null),
        .string => kinds.contains(.string),
    };
}

fn integer(value: Value) Allocator.Error!?usize {
    if (value != .int) return null;
    const n = value.int64() orelse return null;
    return if (n >= 0) @intCast(n) else null;
}

fn number(value: Value) ?f64 {
    return switch (value) {
        .int => |text| std.fmt.parseFloat(f64, text) catch null,
        .float => |f| if (std.math.isFinite(f)) f else null,
        else => null,
    };
}

fn equal(left: Value, right: Value) bool {
    if (std.meta.activeTag(left) != std.meta.activeTag(right)) return false;
    return switch (left) {
        .null => true,
        .bool => |b| b == right.bool,
        .int => |text| std.mem.eql(u8, text, right.int),
        .float => |f| f == right.float,
        .string => |s| std.mem.eql(u8, s, right.string),
        .array => |items| array_equal: {
            if (items.len != right.array.len) break :array_equal false;
            for (items, right.array) |a, b| {
                if (!equal(a, b)) break :array_equal false;
            }
            break :array_equal true;
        },
        .object => |obj| object_equal: {
            if (obj.count() != right.object.count()) break :object_equal false;
            for (obj.keys(), obj.values()) |key, item| {
                const other = right.object.get(key) orelse break :object_equal false;
                if (!equal(item, other)) break :object_equal false;
            }
            break :object_equal true;
        },
    };
}

test "security: tool_schema validates diamond definitions in linear work" {
    const gpa = std.testing.allocator;
    var parse_arena: std.heap.ArenaAllocator = .init(gpa);
    defer parse_arena.deinit();
    const pa = parse_arena.allocator();
    const depth = 24;
    var src: std.ArrayList(u8) = .empty;
    try src.appendSlice(pa, "{\"$defs\":{");
    for (0..depth) |i| {
        if (i > 0) try src.append(pa, ',');
        try src.print(pa, "\"D{d}\":{{\"anyOf\":[{{\"$ref\":\"#/$defs/D{d}\"}},{{\"$ref\":\"#/$defs/D{d}\"}}]}}", .{ i, i + 1, i + 1 });
    }
    try src.print(pa, ",\"D{d}\":{{\"type\":\"integer\",\"minimum\":100}}}},\"$ref\":\"#/$defs/D0\"}}", .{depth});
    const schema = (try json.parse(pa, src.items)).ok;
    const mismatch = (try json.parse(pa, "42")).ok;
    const match = (try json.parse(pa, "100")).ok;
    const cap_buf = try gpa.alloc(u8, 2 << 20);
    defer gpa.free(cap_buf);
    var fba = std.heap.FixedBufferAllocator.init(cap_buf);
    var arena: std.heap.ArenaAllocator = .init(fba.allocator());
    defer arena.deinit();
    try std.testing.expect(!try valid(arena.allocator(), mismatch, schema));
    try std.testing.expect(try valid(arena.allocator(), match, schema));
    const cyclic = (try json.parse(pa, "{\"$defs\":{\"c\":{\"anyOf\":[{\"$ref\":\"#/$defs/c\"},{\"type\":\"string\"}]}},\"$ref\":\"#/$defs/c\"}")).ok;
    const text_val = (try json.parse(pa, "\"ok\"")).ok;
    try std.testing.expect(try valid(arena.allocator(), text_val, cyclic));
    try std.testing.expect(!try valid(arena.allocator(), match, cyclic));
    const tree = (try json.parse(pa, "{\"$defs\":{\"n\":{\"type\":\"object\",\"properties\":{\"next\":{\"$ref\":\"#/$defs/n\"}},\"additionalProperties\":false}},\"$ref\":\"#/$defs/n\"}")).ok;
    const nested_ok = (try json.parse(pa, "{\"next\":{\"next\":{}}}")).ok;
    const nested_bad = (try json.parse(pa, "{\"next\":{\"extra\":1}}")).ok;
    try std.testing.expect(try valid(arena.allocator(), nested_ok, tree));
    try std.testing.expect(!try valid(arena.allocator(), nested_bad, tree));
}

test "security: tool_schema oneOf fails closed when a later branch exhausts the step budget" {
    const gpa = std.testing.allocator;
    var parse_arena: std.heap.ArenaAllocator = .init(gpa);
    defer parse_arena.deinit();
    const pa = parse_arena.allocator();
    var val_src: std.ArrayList(u8) = .empty;
    try val_src.append(pa, '[');
    for (0..260) |i| {
        if (i > 0) try val_src.append(pa, ',');
        try val_src.append(pa, '0');
    }
    try val_src.append(pa, ']');
    const arr_val = (try json.parse(pa, val_src.items)).ok;
    var sch_src: std.ArrayList(u8) = .empty;
    try sch_src.appendSlice(pa, "{\"oneOf\":[{\"type\":\"array\"},{\"allOf\":[");
    for (0..260) |i| {
        if (i > 0) try sch_src.append(pa, ',');
        try sch_src.appendSlice(pa, "{\"items\":{\"type\":\"integer\"}}");
    }
    try sch_src.appendSlice(pa, "]}]}");
    const schema = (try json.parse(pa, sch_src.items)).ok;
    try std.testing.expect(!try valid(gpa, arr_val, schema));
}
