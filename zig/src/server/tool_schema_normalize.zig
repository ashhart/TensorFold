//! Opt-in, bounded normalization of quoted JSON values under direct schema types.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Error = Allocator.Error || error{Limit};
pub const option = "x-tensorfold-normalize-arguments";

pub fn enabled(function: Value) bool {
    const flag = function.get(option) orelse return false;
    return flag == .bool and flag.bool;
}

pub fn normalize(a: Allocator, value: Value, schema: Value) Allocator.Error!Value {
    var pass = Pass{ .a = a };
    return pass.walk(value, schema, 0) catch |e| switch (e) {
        error.Limit => value,
        error.OutOfMemory => error.OutOfMemory,
    };
}

/// Property `value` under its `schema`, normalized only where `normalize` would reach it from the tool's `root`.
pub fn member(a: Allocator, value: Value, root: Value, schema: Value) Allocator.Error!Value {
    const kind = admits(root) orelse return value;
    const properties = root.get("properties") orelse return value;
    if (!std.mem.eql(u8, kind, "object") or properties != .object) return value;
    var pass = Pass{ .a = a, .nodes = 1 };
    return pass.walk(value, schema, 1) catch |e| switch (e) {
        error.Limit => value,
        error.OutOfMemory => error.OutOfMemory,
    };
}

/// The one direct type ("object" if absent); null for refs, combinators, enums, type lists and tuples.
fn admits(schema: Value) ?[]const u8 {
    if (schema != .object) return null;
    for ([_][]const u8{ "$ref", "oneOf", "anyOf", "allOf", "not", "if", "then", "else", "enum", "const", "prefixItems", "additionalItems" }) |key|
        if (schema.has(key)) return null;
    if (schema.get("items")) |items| {
        if (items == .array) return null;
    }
    const kind = schema.get("type") orelse return "object";
    return if (kind == .string) kind.string else null;
}

const Pass = struct {
    a: Allocator,
    nodes: usize = 0,
    bytes: usize = 0,

    fn tick(p: *Pass, depth: usize) Error!void {
        p.nodes += 1;
        if (depth > 16 or p.nodes > 4096) return error.Limit;
    }

    fn walk(p: *Pass, original: Value, schema: Value, depth: usize) Error!Value {
        try p.tick(depth);
        const type_name = admits(schema) orelse return original;
        const kind = schema.get("type");
        var value = original;
        if (value == .string and !std.mem.eql(u8, type_name, "string")) {
            value = (try p.quoted(value.string, depth)) orelse return original;
            const matches = if (std.mem.eql(u8, type_name, "integer")) value == .int else if (std.mem.eql(u8, type_name, "number")) value == .int or value == .float else if (std.mem.eql(u8, type_name, "boolean")) value == .bool else if (std.mem.eql(u8, type_name, "null")) value == .null else if (std.mem.eql(u8, type_name, "array")) value == .array else if (std.mem.eql(u8, type_name, "object")) value == .object else false;
            if (!matches or kind == null) return original;
        }
        if (value == .object and std.mem.eql(u8, type_name, "object")) {
            const properties = schema.get("properties") orelse return value;
            if (properties != .object) return value;
            if (value.object.count() > 4096 - p.nodes) return error.Limit;
            const out = try json.newObject(p.a);
            for (value.object.keys(), value.object.values()) |key, item| {
                const normalized = if (properties.get(key)) |s| try p.walk(item, s, depth + 1) else item;
                try out.put(p.a, key, normalized);
            }
            return .{ .object = out };
        }
        if (value == .array and std.mem.eql(u8, type_name, "array")) {
            const items = schema.get("items") orelse return value;
            if (items != .object) return value;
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
