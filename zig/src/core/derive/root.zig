//! Comptime reflection over a plain config struct: one definition yields its flags, env table, docs and schema.
const std = @import("std");

pub const FieldKind = enum { bool, int, uint, float, string, enum_val, optional };

/// Set as `pub const meta = .{ .x = FieldMeta{...} };`. `flag` replaces `--kebab-name`; `applyEnv` reads `env`.
pub const FieldMeta = struct {
    flag: ?[]const u8 = null,
    env: ?[]const u8 = null,
    doc: []const u8 = "",
    /// Forces a field without a default to be given; a field with a default cannot be required.
    required: bool = false,
};

/// `negation` is `--no-<flag>` on bools, `inner` the kind under an optional, `json_type` schema JSON text.
pub const FieldDesc = struct {
    name: []const u8,
    flag: []const u8,
    negation: ?[]const u8,
    env: ?[]const u8,
    kind: FieldKind,
    inner: FieldKind,
    type_name: []const u8,
    json_type: []const u8,
    choices: []const [:0]const u8,
    has_default: bool,
    required: bool,
    doc: []const u8,
};

pub const ParseError = error{ UnknownFlag, MissingValue, InvalidValue, MissingRequired, DuplicateFlag };

/// Last-wins lets a wrapper script append overrides; reject turns a repeated flag into `error.DuplicateFlag`.
pub const ParseOptions = struct { duplicates: enum { last_wins, reject } = .last_wins };

/// True for `--` followed by lowercase letters, digits and inner single dashes.
pub fn isValidFlag(flag: []const u8) bool {
    if (flag.len < 3 or !std.mem.startsWith(u8, flag, "--")) return false;
    const body = flag[2..];
    if (body[0] == '-' or body[body.len - 1] == '-' or std.mem.indexOf(u8, body, "--") != null) return false;
    for (body) |c| if (!(std.ascii.isLower(c) or std.ascii.isDigit(c) or c == '-')) return false;
    return true;
}

/// True for an uppercase letter or underscore, then uppercase letters, digits or underscores.
pub fn isValidEnvName(name: []const u8) bool {
    if (name.len == 0 or std.ascii.isDigit(name[0])) return false;
    for (name) |c| if (!(std.ascii.isUpper(c) or std.ascii.isDigit(c) or c == '_')) return false;
    return true;
}

fn fail(comptime S: type, comptime fmt: []const u8, comptime args: anytype) noreturn {
    @compileError("derive(" ++ @typeName(S) ++ "): " ++ std.fmt.comptimePrint(fmt, args));
}

fn fields(comptime S: type) std.builtin.Type.Struct {
    const info = @typeInfo(S);
    if (info != .@"struct" or info.@"struct".is_tuple) fail(S, "not a plain struct", .{});
    return info.@"struct";
}

fn Base(comptime T: type) type {
    return if (@typeInfo(T) == .optional) @typeInfo(T).optional.child else T;
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn listed(comptime list: []const u8, comptime item: []const u8) []const u8 {
    return list ++ (if (list.len == 0) "" else ",") ++ item;
}

fn scalar(comptime T: type) ?struct { FieldKind, []const u8, []const u8 } {
    return switch (@typeInfo(T)) {
        .bool => .{ .bool, "bool", "boolean" },
        .int => |i| .{ if (i.signedness == .signed) .int else .uint, @typeName(T), "integer" },
        .float => .{ .float, @typeName(T), "number" },
        .@"enum" => |e| blk: {
            var tags: []const u8 = "";
            for (e.field_names) |n| tags = listed(tags, n);
            break :blk .{ .enum_val, "enum{" ++ tags ++ "}", "string" };
        },
        else => if (T == []const u8) .{ .string, "string", "string" } else null,
    };
}

fn build(comptime S: type) [fields(S).field_names.len]FieldDesc {
    const st = fields(S);
    @setEvalBranchQuota(20_000 + 400 * st.field_names.len * st.field_names.len);
    const has_meta = @hasDecl(S, "meta");
    var out: [st.field_names.len]FieldDesc = undefined;
    for (st.field_names, st.field_types, st.field_attrs, 0..) |name, T, attrs, i| {
        if (attrs.@"comptime") fail(S, "field {s} is comptime", .{name});
        const sc = scalar(Base(T)) orelse fail(S, "field {s}: unsupported type {s}", .{ name, @typeName(T) });
        const m: FieldMeta = if (has_meta and @hasField(@TypeOf(S.meta), name)) @field(S.meta, name) else .{};
        var dashed = name[0..name.len].*;
        std.mem.replaceScalar(u8, &dashed, '_', '-');
        const flag = m.flag orelse "--" ++ dashed;
        if (!isValidFlag(flag)) fail(S, "field {s}: flag \"{s}\" is not --lower-kebab", .{ name, flag });
        if (m.env) |e| if (!isValidEnvName(e)) fail(S, "field {s}: env \"{s}\" is not UPPER_SNAKE", .{ name, e });
        if (std.mem.indexOfAny(u8, m.doc, "\r\n") != null) fail(S, "field {s}: doc must be one line", .{name});
        const has_default = attrs.default_value_ptr != null;
        if (m.required and has_default) fail(S, "field {s} is required but has a default", .{name});
        const optional = Base(T) != T;
        out[i] = .{
            .name = name,
            .flag = flag,
            .negation = if (sc[0] == .bool) "--no-" ++ flag[2..] else null,
            .env = m.env,
            .kind = if (optional) .optional else sc[0],
            .inner = sc[0],
            .type_name = (if (optional) "?" else "") ++ sc[1],
            .json_type = if (optional) "[\"" ++ sc[2] ++ "\",\"null\"]" else "\"" ++ sc[2] ++ "\"",
            .choices = if (sc[0] == .enum_val) @typeInfo(Base(T)).@"enum".field_names else &.{},
            .has_default = has_default,
            .required = m.required or (!has_default and !optional),
            .doc = m.doc,
        };
    }
    if (has_meta) for (fields(@TypeOf(S.meta)).field_names) |key| {
        if (!@hasField(S, key)) fail(S, "meta.{s} names no field", .{key});
    };
    var taken: []const []const u8 = &.{};
    for (out) |d| for ([_]?[]const u8{ d.flag, d.negation, if (d.env) |e| "$" ++ e else null }) |k| if (k) |n| {
        for (taken) |t| if (eql(t, n)) fail(S, "{s} is used twice (field {s})", .{ n, d.name });
        taken = taken ++ [_][]const u8{n};
    };
    return out;
}

/// The validated field table of `S`, in declaration order; every rule break is a compile error.
pub fn describe(comptime S: type) []const FieldDesc {
    return comptime &build(S);
}

/// Defaults, null for optionals without one, and undefined for the rest, which parsing must then see.
fn start(comptime S: type) S {
    return comptime blk: {
        var out: S = undefined;
        for (describe(S), fields(S).field_attrs) |d, a| {
            const v = a.defaultValue(@FieldType(S, d.name));
            @field(out, d.name) = v orelse if (d.kind == .optional) null else continue;
        }
        break :blk out;
    };
}

/// Every field at its default, optionals without one at null; a required field is a compile error.
pub fn defaults(comptime S: type) S {
    inline for (comptime describe(S)) |d| if (d.required) fail(S, "field {s} is required", .{d.name});
    return comptime start(S);
}

/// One value: bools `true`/`false`/`1`/`0`, base-10 ints with std.fmt sign and `_` rules, finite floats only.
pub fn parseValue(comptime T: type, raw: []const u8) error{InvalidValue}!T {
    return switch (@typeInfo(T)) {
        .optional => |o| try parseValue(o.child, raw),
        .bool => for ([_][]const u8{ "false", "0", "true", "1" }, 0..) |word, i| {
            if (eql(raw, word)) break i >= 2;
        } else error.InvalidValue,
        .int => std.fmt.parseInt(T, raw, 10) catch error.InvalidValue,
        .float => {
            const v = std.fmt.parseFloat(T, raw) catch return error.InvalidValue;
            return if (std.math.isFinite(v)) v else error.InvalidValue;
        },
        .@"enum" => std.meta.stringToEnum(T, raw) orelse error.InvalidValue,
        else => raw,
    };
}

/// Flags only (no argv[0], positionals or `--`); bools take `=v` only; `--f v` refuses a v starting with `--`.
pub fn parseArgs(comptime S: type, args: []const []const u8) ParseError!S {
    return parseArgsWith(S, args, .{});
}

/// As `parseArgs`, with a duplicate-flag policy. Values borrow from `args`; nothing is allocated.
pub fn parseArgsWith(comptime S: type, args: []const []const u8, opts: ParseOptions) ParseError!S {
    var out = start(S);
    var seen: [describe(S).len]bool = @splat(false);
    try scan(S, &out, args, opts, &seen);
    inline for (comptime describe(S), 0..) |d, i| if (d.required and !seen[i]) return error.MissingRequired;
    return out;
}

/// Overlays flags onto a complete `dst` (say, defaults then `applyEnv`) so flags win; on error `dst` is untouched.
pub fn parseArgsOnto(comptime S: type, dst: *S, args: []const []const u8, opts: ParseOptions) ParseError!void {
    var seen: [describe(S).len]bool = @splat(false);
    var next = dst.*;
    try scan(S, &next, args, opts, &seen);
    dst.* = next;
}

fn scan(comptime S: type, dst: *S, args: []const []const u8, opts: ParseOptions, seen: []bool) ParseError!void {
    var at: usize = 0;
    next: while (at < args.len) : (at += 1) {
        const eq = std.mem.indexOfScalar(u8, args[at], '=');
        const key = args[at][0 .. eq orelse args[at].len];
        const given: ?[]const u8 = if (eq) |e| args[at][e + 1 ..] else null;
        inline for (comptime describe(S), 0..) |d, i| {
            const negated = if (d.negation) |n| eql(key, n) else false;
            if (negated or eql(key, d.flag)) {
                if (seen[i] and opts.duplicates == .reject) return error.DuplicateFlag;
                seen[i] = true;
                if (d.inner == .bool and (given == null or negated)) {
                    if (given != null) return error.InvalidValue;
                    @field(dst, d.name) = !negated;
                } else {
                    const raw = given orelse blk: {
                        const none = at + 1 >= args.len or std.mem.startsWith(u8, args[at + 1], "--");
                        if (none) return error.MissingValue;
                        at += 1;
                        break :blk args[at];
                    };
                    @field(dst, d.name) = try parseValue(@FieldType(S, d.name), raw);
                }
                continue :next;
            }
        }
        return error.UnknownFlag;
    }
}

/// Sets each field whose env name `lookup.get(name) ?[]const u8` finds; on any error `dst` is left untouched.
pub fn applyEnv(comptime S: type, dst: *S, lookup: anytype) ParseError!void {
    var next = dst.*;
    inline for (comptime describe(S)) |d| if (d.env) |name| {
        if (lookup.get(name)) |raw| @field(next, d.name) = try parseValue(@FieldType(S, d.name), raw);
    };
    dst.* = next;
}

/// Comptime escaping: a quoted JSON string (`\u00XX` for control bytes and DEL), or a literal Markdown cell.
pub fn escape(comptime text: []const u8, comptime json: bool) []const u8 {
    return comptime blk: {
        @setEvalBranchQuota(1000 + 400 * text.len);
        var out: []const u8 = "";
        for (text, 0..) |c, i| out = out ++ if (json) switch (c) {
            '"', '\\' => &[_]u8{ '\\', c },
            0...0x1f, 0x7f => std.fmt.comptimePrint("\\u{x:0>4}", .{c}),
            else => &[_]u8{c},
        } else switch (c) {
            // Entities stay literal text under CommonMark and GFM tables, unlike `\|` which eats a prior `\`.
            '&' => "&amp;",
            '<' => "&lt;",
            '>' => "&gt;",
            '\\', '|', '`', '*', '_', '[', ']', '~' => std.fmt.comptimePrint("&#{d};", .{c}),
            ' ' => if (i == 0 or i == text.len - 1) "&#32;" else " ",
            '\t' => "&#92;t",
            '\n' => "&#92;n",
            '\r' => "&#92;r",
            0...8, 11, 12, 14...0x1f, 0x7f => std.fmt.comptimePrint("&#92;x{x:0>2}", .{c}),
            else => &[_]u8{c},
        };
        break :blk if (json) "\"" ++ out ++ "\"" else out;
    };
}

/// A code span keeps `\` literal and needs only `\|`; text a span cannot hold falls back to `escape`.
fn code(comptime text: []const u8) []const u8 {
    @setEvalBranchQuota(1000 + 200 * text.len);
    if (text.len == 0 or text[0] == ' ' or text[text.len - 1] == ' ') return escape(text, false);
    var out: []const u8 = "";
    for (text) |c| out = out ++ switch (c) {
        '`', 0...0x1f, 0x7f => return escape(text, false),
        '|' => "\\|",
        else => &[_]u8{c},
    };
    return "`" ++ out ++ "`";
}

/// The GitHub table of every field in declaration order, built at comptime.
pub fn markdownTable(comptime S: type) []const u8 {
    return comptime blk: {
        var out: []const u8 = "| Field | Flag | Env | Type | Required | Description |\n" ++
            "| --- | --- | --- | --- | --- | --- |\n";
        for (describe(S)) |d| {
            const flag = "`" ++ d.flag ++ "`" ++ if (d.negation) |n| " / `" ++ n ++ "`" else "";
            const env = if (d.env) |e| "`" ++ e ++ "`" else "";
            const req = if (d.required) "yes" else "no";
            out = out ++ "| " ++ code(d.name) ++ " | " ++ flag ++ " | " ++ env ++ " | " ++ code(d.type_name) ++
                " | " ++ req ++ " | " ++ escape(d.doc, false) ++ " |\n";
        }
        break :blk out;
    };
}

pub fn renderMarkdownTable(comptime S: type, writer: anytype) !void {
    try writer.writeAll(comptime markdownTable(S));
}

/// JSON Schema built at comptime: types (null joins optionals), int bounds, enum lists, descriptions, required.
pub fn jsonSchema(comptime S: type) []const u8 {
    return comptime blk: {
        var props: []const u8 = "";
        var req: []const u8 = "";
        for (describe(S)) |d| {
            var p: []const u8 = escape(d.name, true) ++ ":{\"type\":" ++ d.json_type;
            if (d.inner == .int or d.inner == .uint) {
                const I = Base(@FieldType(S, d.name));
                const lo, const hi = .{ std.math.minInt(I), std.math.maxInt(I) };
                p = p ++ std.fmt.comptimePrint(",\"minimum\":{d},\"maximum\":{d}", .{ lo, hi });
            }
            if (d.inner == .enum_val) {
                var tags: []const u8 = "";
                for (d.choices) |c| tags = listed(tags, escape(c, true));
                p = p ++ ",\"enum\":[" ++ tags ++ (if (d.kind == .optional) ",null]" else "]");
            }
            props = listed(props, p ++ ",\"description\":" ++ escape(d.doc, true) ++ "}");
            if (d.required) req = listed(req, escape(d.name, true));
        }
        break :blk "{\"type\":\"object\",\"properties\":{" ++ props ++ "},\"required\":[" ++ req ++
            "],\"additionalProperties\":false}";
    };
}

pub fn renderJsonSchema(comptime S: type, writer: anytype) !void {
    try writer.writeAll(comptime jsonSchema(S));
}

test {
    _ = @import("derive_test.zig");
}
