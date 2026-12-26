//! Opt-in, bounded normalization of quoted JSON values under direct, union, combinator and local-ref schemas.
const std = @import("std");
const json = @import("json");
const tool_kinds = @import("tool_kinds.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Error = Allocator.Error || error{Limit};
pub const option = "x-tensorfold-normalize-arguments";

pub fn enabled(function: Value) bool {
    const flag = function.get(option) orelse return false;
    return flag == .bool and flag.bool;
}

pub fn normalize(a: Allocator, value: Value, schema: Value) Allocator.Error!Value {
    var pass = Pass{ .a = a, .root = schema };
    return pass.walk(value, schema, 0) catch |e| switch (e) {
        error.Limit => value,
        error.OutOfMemory => error.OutOfMemory,
    };
}

/// Property `value` under its `schema`, normalized only where `normalize` would reach it from the tool's `root`.
pub fn member(a: Allocator, value: Value, root: Value, schema: Value) Allocator.Error!Value {
    const admitted = (try admits(a, root, root)) orelse return value;
    if (!admitted.acceptsObject()) return value;
    _ = (try objectProperties(a, root, admitted.target, root, 0)) orelse return value;
    var pass = Pass{ .a = a, .root = root, .nodes = 1 };
    return pass.walk(value, schema, 1) catch |e| switch (e) {
        error.Limit => value,
        error.OutOfMemory => error.OutOfMemory,
    };
}

const Admitted = struct {
    kinds: ?tool_kinds.Kinds,
    target: Value,

    fn acceptsObject(self: Admitted) bool {
        if (self.kinds) |k| return k.contains(.object);
        return self.target == .object and self.target.has("properties");
    }

    fn acceptsArray(self: Admitted) bool {
        return if (self.kinds) |k| k.contains(.array) else false;
    }
};

fn hasForbidden(schema: Value) bool {
    if (schema != .object) return true;
    for ([_][]const u8{ "not", "if", "then", "else", "prefixItems", "additionalItems" }) |key|
        if (schema.has(key)) return true;
    if (schema.get("items")) |items| if (items == .array) return true;
    return false;
}

fn hasForbiddenTree(a: Allocator, schema: Value, root: Value, depth: usize, steps: *usize) Allocator.Error!bool {
    if (depth > 16 or steps.* >= 256) return true;
    steps.* += 1;
    if (hasForbidden(schema)) return true;
    const target = if (schema.has("$ref"))
        (try tool_kinds.resolved(a, schema, root)) orelse return true
    else
        schema;
    if (hasForbidden(target)) return true;
    const nodes = if (schema.has("$ref")) [_]Value{ schema, target } else [_]Value{ schema, .null };
    for (nodes) |node| {
        if (node != .object) continue;
        for ([_][]const u8{ "oneOf", "anyOf", "allOf" }) |key| {
            const branches = node.get(key) orelse continue;
            if (branches != .array) return true;
            for (branches.array) |branch| {
                if (try hasForbiddenTree(a, branch, root, depth + 1, steps)) return true;
            }
        }
    }
    return false;
}

/// Admitted JSON kinds for `schema` (with local refs and combiners resolved); null for refused schemas.
fn admits(a: Allocator, schema: Value, root: Value) Allocator.Error!?Admitted {
    var steps: usize = 0;
    if (try hasForbiddenTree(a, schema, root, 0, &steps)) return null;
    const target = if (schema.has("$ref"))
        (try tool_kinds.resolved(a, schema, root)) orelse return null
    else
        schema;
    const kinds = try tool_kinds.schemaKinds(a, schema, root);
    if (kinds == null) {
        if (schema.has("type") or schema.has("oneOf") or schema.has("anyOf") or schema.has("allOf")) return null;
        if (target.has("type") or target.has("oneOf") or target.has("anyOf") or target.has("allOf")) return null;
    }
    return .{ .kinds = kinds, .target = target };
}

fn couldMatchKind(kinds: tool_kinds.Kinds, text: []const u8) bool {
    if (text.len == 0) return false;
    return switch (text[0]) {
        'n' => kinds.contains(.null) and std.mem.eql(u8, text, "null"),
        't' => kinds.contains(.boolean) and std.mem.eql(u8, text, "true"),
        'f' => kinds.contains(.boolean) and std.mem.eql(u8, text, "false"),
        '{' => kinds.contains(.object),
        '[' => kinds.contains(.array),
        '-', '0'...'9' => kinds.contains(.integer) or kinds.contains(.number),
        else => false,
    };
}

fn objectProperties(a: Allocator, schema: Value, target: Value, root: Value, depth: usize) Allocator.Error!?Value {
    if (depth > 16) return null;
    if (schema.get("properties")) |props| if (props == .object) return props;
    if (target.get("properties")) |props| if (props == .object) return props;
    const nodes = if (schema.has("$ref")) [_]Value{ schema, target } else [_]Value{ schema, .null };
    for (nodes) |node| {
        if (node != .object) continue;
        for ([_][]const u8{ "oneOf", "anyOf", "allOf" }) |key| {
            const branches = node.get(key) orelse continue;
            if (branches != .array) continue;
            const is_all = std.mem.eql(u8, key, "allOf");
            var found: ?Value = null;
            var obj_branches: usize = 0;
            for (branches.array) |branch| {
                const sub = (try admits(a, branch, root)) orelse continue;
                const props = if (sub.acceptsObject()) try objectProperties(a, branch, sub.target, root, depth + 1) else null;
                if (is_all) {
                    if (props) |p| {
                        if (found != null) return null;
                        found = p;
                    }
                } else if (sub.acceptsObject()) {
                    obj_branches += 1;
                    if (obj_branches > 1) return null;
                    found = props;
                }
            }
            if (found) |p| return p;
        }
    }
    return null;
}

fn arrayItems(a: Allocator, schema: Value, target: Value, root: Value, depth: usize) Allocator.Error!?Value {
    if (depth > 16) return null;
    if (schema.get("items")) |items| if (items == .object) return items;
    if (target.get("items")) |items| if (items == .object) return items;
    const nodes = if (schema.has("$ref")) [_]Value{ schema, target } else [_]Value{ schema, .null };
    for (nodes) |node| {
        if (node != .object) continue;
        for ([_][]const u8{ "oneOf", "anyOf", "allOf" }) |key| {
            const branches = node.get(key) orelse continue;
            if (branches != .array) continue;
            const is_all = std.mem.eql(u8, key, "allOf");
            var found: ?Value = null;
            var arr_branches: usize = 0;
            for (branches.array) |branch| {
                const sub = (try admits(a, branch, root)) orelse continue;
                const items = if (sub.acceptsArray()) try arrayItems(a, branch, sub.target, root, depth + 1) else null;
                if (is_all) {
                    if (items) |it| {
                        if (found != null) return null;
                        found = it;
                    }
                } else if (sub.acceptsArray()) {
                    arr_branches += 1;
                    if (arr_branches > 1) return null;
                    found = items;
                }
            }
            if (found) |it| return it;
        }
    }
    return null;
}

const Pass = struct {
    a: Allocator,
    root: Value,
    nodes: usize = 0,
    bytes: usize = 0,

    fn tick(p: *Pass, depth: usize) Error!void {
        p.nodes += 1;
        if (depth > 16 or p.nodes > 4096) return error.Limit;
    }

    fn walk(p: *Pass, original: Value, schema: Value, depth: usize) Error!Value {
        try p.tick(depth);
        const admitted = (try admits(p.a, schema, p.root)) orelse return original;
        var value = original;
        if (value == .string) {
            const kinds = admitted.kinds orelse return original;
            if (!tool_kinds.takesJson(kinds) or !couldMatchKind(kinds, value.string)) return original;
            value = (try p.quoted(value.string, depth)) orelse return original;
            if (!tool_kinds.accepts(kinds, value)) return original;
        }
        if (value == .object and admitted.acceptsObject()) {
            const properties = (try objectProperties(p.a, schema, admitted.target, p.root, 0)) orelse return value;
            if (value.object.count() > 4096 - p.nodes) return error.Limit;
            const out = try json.newObject(p.a);
            for (value.object.keys(), value.object.values()) |key, item| {
                const normalized = if (properties.get(key)) |s| try p.walk(item, s, depth + 1) else item;
                try out.put(p.a, key, normalized);
            }
            return .{ .object = out };
        }
        if (value == .array and admitted.acceptsArray()) {
            const items = (try arrayItems(p.a, schema, admitted.target, p.root, 0)) orelse return value;
            if (value.array.len > 4096 - p.nodes) return error.Limit;
            const out = try p.a.alloc(Value, value.array.len);
            for (value.array, out) |item, *v| v.* = try p.walk(item, items, depth + 1);
            return .{ .array = out };
        }
        return value;
    }

    fn quoted(p: *Pass, text: []const u8, depth: usize) Error!?Value {
        if (text.len == 0) return null;
        if (text.len > 65536 - p.bytes) return error.Limit;
        p.bytes += text.len;
        if (!std.mem.eql(u8, text, std.mem.trim(u8, text, " \t\n\r"))) return null;
        var nesting = depth;
        var string = false;
        var escape = false;
        var tokens: usize = 1;
        for (text) |ch| {
            if (string) {
                if (escape) escape = false else if (ch == '\\') escape = true else if (ch == '"') string = false;
            } else switch (ch) {
                '"' => string = true,
                '[', '{' => {
                    nesting += 1;
                    if (nesting > 16) return error.Limit;
                },
                ']', '}' => {
                    if (nesting == 0) return null;
                    nesting -= 1;
                },
                ',', ':' => {
                    tokens += 1;
                    if (tokens > 4096 - p.nodes) return error.Limit;
                },
                else => {},
            }
        }
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, p.a, text, .{ .parse_numbers = false, .duplicate_field_behavior = .@"error", .allocate = .alloc_always, .max_value_len = 65536 }) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        return p.convert(parsed, depth) catch |e| switch (e) {
            error.Invalid => null,
            error.Limit => error.Limit,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    fn convert(p: *Pass, v: std.json.Value, depth: usize) (Error || error{Invalid})!Value {
        try p.tick(depth);
        return switch (v) {
            .null => .null,
            .bool => |b| .{ .bool = b },
            .string => |s| .{ .string = s },
            .number_string => |s| number(s) orelse error.Invalid,
            .array => |items| blk: {
                const out = try p.a.alloc(Value, items.items.len);
                for (items.items, out) |item, *o| o.* = try p.convert(item, depth + 1);
                break :blk .{ .array = out };
            },
            .object => |obj| blk: {
                const out = try json.newObject(p.a);
                for (obj.keys(), obj.values()) |key, item| try out.put(p.a, key, try p.convert(item, depth + 1));
                break :blk .{ .object = out };
            },
            else => error.Invalid,
        };
    }
};

fn number(text: []const u8) ?Value {
    if (text.len > 128) return null;
    if (std.mem.indexOfAny(u8, text, ".eE") == null) {
        _ = std.fmt.parseInt(i64, text, 10) catch return null;
        if (std.mem.eql(u8, text, "-0")) return null;
        return .{ .int = text };
    }
    const value = std.fmt.parseFloat(f64, text) catch return null;
    if (!std.math.isFinite(value)) return null;
    var buffer: [40]u8 = undefined;
    const rendered = json.floatRepr(&buffer, value);
    const before = Decimal.parse(text) orelse return null;
    const after = Decimal.parse(rendered) orelse return null;
    if (before.negative != after.negative or before.exponent != after.exponent or !std.mem.eql(u8, before.digits[0..before.len], after.digits[0..after.len])) return null;
    return .{ .float = value };
}

const Decimal = struct {
    digits: [128]u8 = undefined,
    len: usize = 0,
    exponent: i32 = 0,
    negative: bool = false,

    fn parse(text: []const u8) ?Decimal {
        if (text.len == 0 or text.len > 128) return null;
        var d = Decimal{};
        d.negative = text[0] == '-';
        const mantissa = if (d.negative) text[1..] else text;
        const end = std.mem.indexOfAny(u8, mantissa, "eE") orelse mantissa.len;
        if (end < mantissa.len) d.exponent = std.fmt.parseInt(i32, mantissa[end + 1 ..], 10) catch return null;
        var fraction = false;
        for (mantissa[0..end]) |ch| {
            if (ch == '.') {
                fraction = true;
                continue;
            }
            if (!std.ascii.isDigit(ch)) return null;
            d.digits[d.len] = ch;
            d.len += 1;
            if (fraction) d.exponent = std.math.sub(i32, d.exponent, 1) catch return null;
        }
        const start = for (d.digits[0..d.len], 0..) |ch, i| {
            if (ch != '0') break i;
        } else d.len;
        std.mem.copyForwards(u8, &d.digits, d.digits[start..d.len]);
        d.len -= start;
        while (d.len > 0 and d.digits[d.len - 1] == '0') {
            d.len -= 1;
            d.exponent = std.math.add(i32, d.exponent, 1) catch return null;
        }
        if (d.len == 0) d.exponent = 0;
        return d;
    }
};
