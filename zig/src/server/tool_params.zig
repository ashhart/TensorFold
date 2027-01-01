//! Typed tool parameters: XML parameter text decoded by the offered schema (``tool_parameters.py``).
const std = @import("std");
const json = @import("json");
const reply_text = @import("reply_text.zig");
const tool_specs = @import("tool_specs.zig");
const tool_kinds = @import("tool_kinds.zig");
const normalize = @import("tool_schema_normalize.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);

fn findAny(text: []const u8, start: usize, comptime needles: []const u8) ?usize {
    var i = start;
    while (text.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = text[i..][0..simd_lanes].*;
        var bits: u16 = 0;
        inline for (needles) |needle| {
            bits |= @as(u16, @bitCast(blk == @as(SimdVec, @splat(needle))));
        }
        if (bits != 0) return i + @ctz(bits);
    }
    while (i < text.len) : (i += 1) {
        const ch = text[i];
        inline for (needles) |needle| {
            if (ch == needle) return i;
        }
    }
    return null;
}

fn lookupTool(s: *const Schemas, a: Allocator, name: []const u8) Allocator.Error!?Tool {
    var lower_buf: [128]u8 = undefined;
    const lower = if (name.len <= lower_buf.len)
        std.ascii.lowerString(lower_buf[0..name.len], name)
    else
        try std.ascii.allocLowerString(a, name);
    defer if (name.len > lower_buf.len) a.free(lower);
    return s.get(lower);
}

/// Valid JSON object arguments, before any legacy markup conversion can rewrite their string contents.
pub fn parseObject(a: Allocator, text: []const u8) Allocator.Error!?Value {
    const v = switch (try json.parseText(a, text)) {
        .ok => |v| v,
        .err => return null,
    };
    return if (v == .object) v else null;
}

/// One offered tool's parameter schemas: its properties, and the root its references point into.
pub const Tool = struct {
    properties: *const json.Object,
    root: Value,
    normalize_arguments: bool = false,
};

/// Each offered tool's parameter schemas by lowercase name.
pub const Schemas = std.StringHashMapUnmanaged(Tool);

pub fn schemas(a: Allocator, tools: []const Value) Allocator.Error!Schemas {
    var out: Schemas = .empty;
    const empty = try json.newObject(a);
    for (tools) |tool| {
        if (tool != .object) continue;
        const function = if (tool.get("function")) |f| (if (f == .object) f else tool) else tool;
        var parameters: Value = .{ .object = empty };
        if (function.get("parameters")) |p| if (p.truthy()) {
            parameters = p;
        };
        if (!parameters.truthy()) if (function.get("input_schema")) |p| if (p.truthy()) {
            parameters = p;
        };
        var properties: Value = .{ .object = empty };
        if (parameters == .object) if (parameters.get("properties")) |p| if (p.truthy()) {
            properties = p;
        };
        const kept = try json.newObject(a);
        if (properties == .object) for (properties.object.keys(), properties.object.values()) |k, v| {
            if (v == .object) try kept.put(a, k, v);
        };
        const name = try tool_specs.toolName(a, tool);
        try out.put(a, try std.ascii.allocLowerString(a, name), .{ .properties = kept, .root = parameters, .normalize_arguments = normalize.enabled(function) });
    }
    return out;
}

/// One parameter's schema, with the root its references point into.
pub const Schema = struct {
    value: Value,
    root: Value,
    normalize_arguments: bool = false,
};

/// The schema of ``key`` in tool ``name``, or an empty one.
pub fn schemaOf(s: *const Schemas, name: []const u8, key: []const u8, a: Allocator) Allocator.Error!Schema {
    const tool = (try lookupTool(s, a, name)) orelse return try emptySchema(a);
    return .{ .value = tool.properties.get(key) orelse .{ .object = try json.newObject(a) }, .root = tool.root, .normalize_arguments = tool.normalize_arguments };
}

/// The schema of a parameter no tool declares.
pub fn emptySchema(a: Allocator) Allocator.Error!Schema {
    const empty = try json.newObject(a);
    return .{ .value = .{ .object = empty }, .root = .{ .object = empty } };
}

/// The schema takes a value that is not a string: a union of them, a list of types, or a plain typed schema.
pub fn schemaTakesJson(a: Allocator, schema: Schema) Allocator.Error!bool {
    const kinds = (try tool_kinds.schemaKinds(a, schema.value, schema.root)) orelse return false;
    return tool_kinds.takesJson(kinds);
}

/// ``json.dumps(v, allow_nan=False)`` succeeds: no NaN or infinity anywhere.
pub fn finite(v: Value) bool {
    return switch (v) {
        .float => |f| std.math.isFinite(f),
        .array => |items| for (items) |i| {
            if (!finite(i)) break false;
        } else true,
        .object => |o| for (o.values()) |i| {
            if (!finite(i)) break false;
        } else true,
        else => true,
    };
}

/// Reject JSON's non-finite keywords outside strings; numeric overflow such as 1e400 keeps its legacy decoded form.
pub fn finiteJson(text: []const u8) bool {
    var string = false;
    var escaped = false;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (string) {
            if (escaped) {
                escaped = false;
                continue;
            }
            i = findAny(text, i, "\"\\") orelse return true;
            if (text[i] == '\\') escaped = true else string = false;
            continue;
        }
        i = findAny(text, i, "\"NI") orelse return true;
        if (text[i] == '"') {
            string = true;
        } else if (std.mem.startsWith(u8, text[i..], "NaN") or std.mem.startsWith(u8, text[i..], "Infinity")) {
            return false;
        }
    }
    return true;
}

/// Whether `schema` reads a value's text only as JSON (no string form): where a NaN or Infinity literal refuses it.
pub fn jsonOnly(a: Allocator, schema: Schema) Allocator.Error!bool {
    const kinds = (try tool_kinds.schemaKinds(a, schema.value, schema.root)) orelse return false;
    return !kinds.contains(.string) and tool_kinds.takesJson(kinds);
}

/// Values admitted after ``finiteJson``: overflow may decode as infinity; NaN never survives the JSON decoder path.
pub fn finiteDecoded(v: Value) bool {
    return switch (v) {
        .float => |f| !std.math.isNan(f),
        .array => |items| for (items) |item| {
            if (!finiteDecoded(item)) break false;
        } else true,
        .object => |obj| for (obj.values()) |item| {
            if (!finiteDecoded(item)) break false;
        } else true,
        else => true,
    };
}

/// ``closed_json``: the arrays and objects ``text`` left open, closed; null unless it only stops short of them.
pub fn closedJson(a: Allocator, text: []const u8) Allocator.Error!?[]const u8 {
    var stack_buf: [64]u8 = undefined;
    var stack_len: usize = 0;
    var heap_closers: std.ArrayList(u8) = .empty;
    defer heap_closers.deinit(a);
    var spilled = false;
    var in_string = false;
    var escaped = false;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (in_string) {
            if (escaped) {
                escaped = false;
                continue;
            }
            i = findAny(text, i, "\"\\") orelse return null;
            if (text[i] == '\\') escaped = true else in_string = false;
            continue;
        }
        i = findAny(text, i, "\"[{}]") orelse break;
        const ch = text[i];
        if (ch == '"') {
            in_string = true;
        } else if (ch == '[' or ch == '{') {
            const closer: u8 = if (ch == '[') ']' else '}';
            if (!spilled and stack_len < stack_buf.len) {
                stack_buf[stack_len] = closer;
                stack_len += 1;
            } else {
                if (!spilled) {
                    try heap_closers.ensureTotalCapacity(a, stack_buf.len * 2);
                    heap_closers.appendSliceAssumeCapacity(stack_buf[0..stack_len]);
                    spilled = true;
                }
                try heap_closers.append(a, closer);
            }
        } else {
            if (spilled) {
                if (heap_closers.items.len == 0 or heap_closers.pop().? != ch) return null;
            } else {
                if (stack_len == 0 or stack_buf[stack_len - 1] != ch) return null;
                stack_len -= 1;
            }
        }
    }
    const closers = if (spilled) heap_closers.items else stack_buf[0..stack_len];
    if (closers.len == 0 or in_string) return null;
    std.mem.reverse(u8, closers);
    return try std.mem.concat(a, u8, &.{ reply_text.pyRstrip(text), closers });
}

/// ``decode_parameter``: the schema's type if the text spells one, else the text; ``python`` reads Python's spellings.
pub fn decode(a: Allocator, value: []const u8, schema: Schema, python: bool) Allocator.Error!Value {
    if (schema.normalize_arguments) return normalize.member(a, .{ .string = value }, schema.root, schema.value);
    const kinds = (try tool_kinds.schemaKinds(a, schema.value, schema.root)) orelse return .{ .string = value };
    if (!tool_kinds.takesJson(kinds)) return .{ .string = value };
    const closed: ?[]const u8 = if (kinds.contains(.array) or kinds.contains(.object)) try closedJson(a, value) else null;
    for ([_]?[]const u8{ value, closed }) |candidate| {
        const text = candidate orelse continue;
        if (!finiteJson(text)) continue;
        const parsed = switch (try json.parseText(a, text)) {
            .ok => |v| v,
            .err => continue,
        };
        if (!finiteDecoded(parsed)) continue;
        return if (tool_kinds.accepts(kinds, parsed)) parsed else .{ .string = value };
    }
    if (!python) return .{ .string = value };
    const parsed = (try pythonLiteral(a, value)) orelse return .{ .string = value };
    if (!finite(parsed)) return .{ .string = value };
    return if (tool_kinds.accepts(kinds, parsed)) parsed else .{ .string = value };
}

/// ``_python_literal``: True, None, quoted strings, numbers, lists, tuples and dicts; null if ``text`` is not one.
pub fn pythonLiteral(a: Allocator, text: []const u8) Allocator.Error!?Value {
    const stripped = reply_text.pyStrip(text);
    var lower_buf: [8]u8 = undefined;
    if (stripped.len <= 5) {
        const lower = std.ascii.lowerString(&lower_buf, stripped);
        if (std.mem.eql(u8, lower, "true")) return .{ .bool = true };
        if (std.mem.eql(u8, lower, "false")) return .{ .bool = false };
        if (std.mem.eql(u8, lower, "none") or std.mem.eql(u8, lower, "null")) return .null;
    }
    var p: Literal = .{ .a = a, .s = stripped };
    const v = p.expr(0) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Invalid => return null,
    };
    p.space();
    return if (p.i == p.s.len) v else null;
}

const Literal = struct {
    a: Allocator,
    s: []const u8,
    i: usize = 0,

    const Error = error{ Invalid, OutOfMemory };

    fn space(p: *Literal) void {
        while (p.i < p.s.len and (p.s[p.i] == ' ' or p.s[p.i] == '\t' or p.s[p.i] == '\n' or p.s[p.i] == '\r')) p.i += 1;
    }

    fn peek(p: *Literal) ?u8 {
        p.space();
        return if (p.i < p.s.len) p.s[p.i] else null;
    }

    fn expr(p: *Literal, depth: usize) Error!Value {
        if (depth > 200) return error.Invalid;
        const c = p.peek() orelse return error.Invalid;
        switch (c) {
            '[' => return p.sequence(']', depth),
            '(' => return p.sequence(')', depth),
            '{' => return p.dict(depth),
            '\'', '"' => return p.strings(),
            'r', 'R', 'u', 'U' => if (p.i + 1 < p.s.len and (p.s[p.i + 1] == '\'' or p.s[p.i + 1] == '"')) return p.strings(),
            else => {},
        }
        if (std.mem.startsWith(u8, p.s[p.i..], "None") and !p.wordAt(p.i + 4)) return p.word(4, .null);
        if (std.mem.startsWith(u8, p.s[p.i..], "True") and !p.wordAt(p.i + 4)) return p.word(4, .{ .bool = true });
        if (std.mem.startsWith(u8, p.s[p.i..], "False") and !p.wordAt(p.i + 5)) return p.word(5, .{ .bool = false });
        return p.number();
    }

    fn wordAt(p: *Literal, at: usize) bool {
        return at < p.s.len and (std.ascii.isAlphanumeric(p.s[at]) or p.s[at] == '_');
    }

    fn word(p: *Literal, n: usize, v: Value) Value {
        p.i += n;
        return v;
    }

    fn sequence(p: *Literal, close: u8, depth: usize) Error!Value {
        p.i += 1;
        var items: std.ArrayList(Value) = .empty;
        var commas: usize = 0;
        while (true) {
            if (p.peek() == close) {
                p.i += 1;
                if (close == ')' and items.items.len == 1 and commas == 0) return items.items[0]; // (x) is x
                return .{ .array = items.items };
            }
            try items.append(p.a, try p.expr(depth + 1));
            const next = p.peek() orelse return error.Invalid;
            if (next == ',') {
                p.i += 1;
                commas += 1;
            } else if (next != close) return error.Invalid;
        }
    }

    fn dict(p: *Literal, depth: usize) Error!Value {
        p.i += 1;
        const o = try json.newObject(p.a);
        if (p.peek() == '}') {
            p.i += 1;
            return .{ .object = o };
        }
        while (true) {
            const key = try p.expr(depth + 1);
            if (p.peek() != ':') return error.Invalid; // a set is no JSON value
            p.i += 1;
            const v = try p.expr(depth + 1);
            const name: []const u8 = switch (key) {
                .string => |s| s,
                .int => |t| t,
                .bool => |b| if (b) "true" else "false",
                .null => "null",
                .float => |f| blk: {
                    var buf: [40]u8 = undefined;
                    break :blk try p.a.dupe(u8, json.floatRepr(&buf, f));
                },
                else => return error.Invalid,
            };
            try o.put(p.a, name, v);
            const next = p.peek() orelse return error.Invalid;
            if (next == ',') {
                p.i += 1;
                if (p.peek() == '}') {
                    p.i += 1;
                    return .{ .object = o };
                }
            } else if (next == '}') {
                p.i += 1;
                return .{ .object = o };
            } else return error.Invalid;
        }
    }

    /// One or more adjacent string literals, joined as Python's parser joins them.
    fn strings(p: *Literal) Error!Value {
        var out: std.ArrayList(u8) = .empty;
        var any = false;
        while (p.peek()) |c| {
            var raw = false;
            if (c == 'r' or c == 'R' or c == 'u' or c == 'U') {
                if (p.i + 1 >= p.s.len or (p.s[p.i + 1] != '\'' and p.s[p.i + 1] != '"')) break;
                raw = c == 'r' or c == 'R';
                p.i += 1;
            } else if (c != '\'' and c != '"') break;
            try p.string(&out, raw);
            any = true;
        }
        if (!any) return error.Invalid;
        return .{ .string = out.items };
    }

    fn string(p: *Literal, out: *std.ArrayList(u8), raw: bool) Error!void {
        const q = p.s[p.i];
        const triple = p.i + 2 < p.s.len and p.s[p.i + 1] == q and p.s[p.i + 2] == q;
        p.i += if (triple) 3 else 1;
        while (true) {
            if (p.i >= p.s.len) return error.Invalid;
            const c = p.s[p.i];
            if (c == q and (!triple or (p.i + 2 < p.s.len and p.s[p.i + 1] == q and p.s[p.i + 2] == q))) {
                p.i += if (triple) 3 else 1;
                return;
            }
            if (c == '\n' and !triple) return error.Invalid;
            if (c != '\\') {
                try out.append(p.a, c);
                p.i += 1;
                continue;
            }
            if (p.i + 1 >= p.s.len) return error.Invalid;
            const e = p.s[p.i + 1];
            if (raw) {
                try out.appendSlice(p.a, p.s[p.i .. p.i + 2]);
                p.i += 2;
                continue;
            }
            p.i += 2;
            const simple: ?u8 = switch (e) {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                '\\' => '\\',
                '\'' => '\'',
                '"' => '"',
                'a' => 7,
                'b' => 8,
                'f' => 12,
                'v' => 11,
                '0'...'7' => blk: {
                    var v: u21 = e - '0';
                    var n: usize = 1;
                    while (n < 3 and p.i < p.s.len and p.s[p.i] >= '0' and p.s[p.i] <= '7') : (n += 1) {
                        v = v * 8 + (p.s[p.i] - '0');
                        p.i += 1;
                    }
                    try appendCode(p.a, out, v);
                    break :blk null;
                },
                'x', 'u', 'U' => blk: {
                    const n: usize = if (e == 'x') 2 else if (e == 'u') 4 else 8;
                    if (p.i + n > p.s.len) return error.Invalid;
                    const hex = p.s[p.i .. p.i + n];
                    for (hex) |digit| if (!std.ascii.isHex(digit)) return error.Invalid;
                    const v = std.fmt.parseInt(u21, hex, 16) catch return error.Invalid;
                    p.i += n;
                    try appendCode(p.a, out, v);
                    break :blk null;
                },
                '\n' => null,
                else => blk: {
                    try out.appendSlice(p.a, &.{ '\\', e });
                    break :blk null;
                },
            };
            if (simple) |ch| try out.append(p.a, ch);
        }
    }

    fn appendCode(a: Allocator, out: *std.ArrayList(u8), v: u21) Error!void {
        if (v > 0x10ffff) return error.Invalid;
        var buf: [4]u8 = undefined;
        const n = @import("json").wtf8Encode(v, &buf);
        try out.appendSlice(a, buf[0..n]);
    }

    fn number(p: *Literal) Error!Value {
        var negative = false;
        while (p.peek()) |c| {
            if (c == '-') negative = !negative else if (c != '+') break;
            p.i += 1;
        }
        const start = p.i;
        while (p.i < p.s.len and (std.ascii.isAlphanumeric(p.s[p.i]) or p.s[p.i] == '_' or p.s[p.i] == '.' or
            ((p.s[p.i] == '+' or p.s[p.i] == '-') and p.i > start and (p.s[p.i - 1] == 'e' or p.s[p.i - 1] == 'E')))) p.i += 1;
        const text = p.s[start..p.i];
        if (text.len == 0) return error.Invalid;
        // Check the whole token so a single underscore after a base prefix stays valid.
        if (text[0] == '_' or text[text.len - 1] == '_' or std.mem.indexOf(u8, text, "__") != null) return error.Invalid;
        const sign: []const u8 = if (negative) "-" else "";
        if (text.len > 2 and text[0] == '0' and std.ascii.findIgnoreCase("xob", text[1..2]) != null) {
            const base: u8 = switch (std.ascii.toLower(text[1])) {
                'x' => 16,
                'o' => 8,
                else => 2,
            };
            const digits = std.mem.replaceOwned(u8, p.a, text[2..], "_", "") catch return error.OutOfMemory;
            const v = std.fmt.parseInt(i128, digits, base) catch return error.Invalid;
            return .{ .int = try std.fmt.allocPrint(p.a, "{s}{d}", .{ sign, v }) };
        }
        if (std.mem.indexOfAny(u8, text, ".eE") == null) {
            const digits = std.mem.replaceOwned(u8, p.a, text, "_", "") catch return error.OutOfMemory;
            for (digits) |ch| if (!std.ascii.isDigit(ch)) return error.Invalid;
            if (digits.len > 1 and digits[0] == '0' and std.mem.trimStart(u8, digits, "0").len > 0) return error.Invalid;
            const trimmed = std.mem.trimStart(u8, digits, "0");
            if (trimmed.len == 0) return .{ .int = "0" };
            return .{ .int = try std.mem.concat(p.a, u8, &.{ sign, trimmed }) };
        }
        if (std.mem.indexOfAny(u8, text, "jJ") != null) return error.Invalid; // complex
        const f = @import("fields.zig").pyFloat(text) orelse return error.Invalid;
        if (std.mem.indexOfAny(u8, text, "infaINFA") != null and !std.ascii.isDigit(text[0]) and text[0] != '.') return error.Invalid;
        return .{ .float = if (negative) -f else f };
    }
};

/// The schema of a parameter, with the root its references point into.
fn parseSchema(a: Allocator, text: []const u8) Allocator.Error!Schema {
    const value = (try json.parse(a, text)).ok;
    return .{ .value = value, .root = value };
}

test "invalid Python integer separators keep the original parameter text" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = try parseSchema(a, "{\"type\":\"integer\"}");
    for ([_][]const u8{ "_", "_12", "1__2", "12_", "0x__F", "0b_", "0o__1", "0x1_", "0_xF", " -_12 " }) |text| {
        try std.testing.expect(try pythonLiteral(a, text) == null);
        try std.testing.expectEqualStrings(text, (try decode(a, text, schema, true)).string);
    }
}

test "Python integers allow one separator between digits or after the base prefix" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = try parseSchema(a, "{\"type\":\"integer\"}");
    const cases = [_][2][]const u8{
        .{ "1_000", "1000" },
        .{ "0x_F", "15" },
        .{ "0b_1010", "10" },
        .{ "0o_77", "63" },
        .{ "12", "12" },
        .{ "-1_000", "-1000" },
        .{ "0X_A_B", "171" },
        .{ "0_0", "0" },
    };
    for (cases) |c| {
        try std.testing.expectEqualStrings(c[1], (try pythonLiteral(a, c[0])).?.int);
        try std.testing.expectEqualStrings(c[1], (try decode(a, c[0], schema, true)).int);
    }
}

test "decode parameters" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const int_schema = try parseSchema(a, "{\"type\": \"integer\"}");
    try std.testing.expectEqualStrings("5", (try decode(a, "5", int_schema, true)).int);
    try std.testing.expectEqualStrings("5.5", (try decode(a, "5.5", int_schema, true)).string);
    const arr = try parseSchema(a, "{\"type\": \"array\"}");
    const closed = try decode(a, "[1, [2]", arr, true);
    try std.testing.expectEqual(@as(usize, 2), closed.array.len);
    const py = try decode(a, "['a', None, True]", arr, true);
    try std.testing.expectEqualStrings("[\"a\", null, true]", try json.stringify(a, py, .{}));
    try std.testing.expectEqual(Value.null, (try decode(a, " None ", try parseSchema(a, "{\"type\": \"null\"}"), true)));
}

pub fn normalizeArguments(a: Allocator, s: *const Schemas, name: []const u8, args: Value) Allocator.Error!Value {
    if (args != .object) return args;
    const tool = (try lookupTool(s, a, name)) orelse return args;
    return if (tool.normalize_arguments) normalize.normalize(a, args, tool.root) else args;
}

test "invalid Python hex escapes keep the original array text" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = try parseSchema(a, "{\"type\":\"array\"}");
    for ([_][]const u8{ "['\\x+1']", "['\\u0_41']", "['\\U0000_041']" }) |text| {
        try std.testing.expect(try pythonLiteral(a, text) == null);
        try std.testing.expectEqualStrings(text, (try decode(a, text, schema, true)).string);
    }
    const valid = try decode(a, "['\\x41\\u00e9\\U0001F600']", schema, true);
    try std.testing.expectEqualStrings("Aé😀", valid.array[0].string);
}

test "tool_params SIMD finiteJson, stack closedJson, and zero-alloc schema lookup" {
    var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const balanced = "{\"msg\":\"0123456789abcdefNaNInfinity\\\"quoted\\\"\\\\[{\" ,\"nested\":[1,2,3]}";
    try std.testing.expect(finiteJson(balanced));
    try std.testing.expect(!finiteJson("{\"pad\":\"0123456789abcdef\",\"bad\":NaN}"));
    try std.testing.expect(!finiteJson("{\"pad\":\"0123456789abcdef\",\"bad\":-Infinity}"));
    try std.testing.expectEqual(@as(?[]const u8, null), try closedJson(fail.allocator(), balanced));
    try std.testing.expectEqual(@as(usize, 0), fail.alloc_index);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("{\"k\":\"0123456789abcdef\",\"a\":[1]}", (try closedJson(a, "{\"k\":\"0123456789abcdef\",\"a\":[1  ")).?);
    const deep_open: [65]u8 = @splat('[');
    const deep_closed = (try closedJson(a, &deep_open)).?;
    try std.testing.expectEqual(@as(usize, 130), deep_closed.len);
    try std.testing.expectEqual(@as(u8, ']'), deep_closed[129]);
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"Write_File\",\"parameters\":{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}}}}}]")).ok.array;
    const sc = try schemas(a, tools);
    const got = try schemaOf(&sc, "WRITE_FILE", "n", fail.allocator());
    try std.testing.expectEqualStrings("integer", got.value.strField("type").?);
    try std.testing.expectEqual(@as(usize, 0), fail.alloc_index);
}
