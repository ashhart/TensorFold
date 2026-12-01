//! Independent schema/JSON and prefix checks; this module never sees the matcher's permitted strings.
const std = @import("std");
const json = @import("json");
const V = json.Value;
const A = std.mem.Allocator;

pub const Oracle = struct {
    a: A,
    kind: enum { grammar, schema, tool, plain },
    schema: V = .null,

    pub fn prefix(o: Oracle, tokens: []const u32, complete: bool) !void {
        if (o.kind == .plain) return;
        var buf: [512]u8 = undefined;
        var n: usize = 0;
        for (tokens, 0..) |token, i| {
            if (token == 96) {
                if (i + 1 != tokens.len) return error.GrammarPrefixViolation;
                continue;
            }
            if (token > 95 or n == buf.len) return error.GrammarPrefixViolation;
            buf[n] = if (token == 95) '\n' else @intCast(token + 32);
            n += 1;
        }
        const bytes = buf[0..n];
        if (o.kind == .grammar) {
            if (bytes.len > 3 or (complete and bytes.len == 0)) return error.GrammarPrefixViolation;
            for (bytes) |ch| if (ch < 'a' or ch > 'c') return error.GrammarPrefixViolation;
            return;
        }
        var reader: Reader = .{ .a = o.a, .bytes = bytes };
        reader.check(o.schema, o.kind == .tool) catch |err| {
            if (err == error.NeedMore and !complete) return;
            return error.GrammarPrefixViolation;
        };
        if (!complete) return;
        const body = if (o.kind == .tool) bytes["<tool_call>".len .. bytes.len - "</tool_call>".len] else bytes;
        var parsed = std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{}) catch
            return error.InvalidCompletedJson;
        defer parsed.deinit();
        if (!valid(parsed.value, o.schema)) return error.SchemaViolation;
    }
};

fn scalar(v: std.json.Value, want: V) bool {
    return switch (want) {
        .null => v == .null,
        .bool => |b| v == .bool and v.bool == b,
        .string => |s| v == .string and std.mem.eql(u8, v.string, s),
        .int => |s| v == .integer and v.integer == (std.fmt.parseInt(i64, s, 10) catch return false),
        else => false,
    };
}

fn valid(v: std.json.Value, s: V) bool {
    if (s.get("const")) |c| return scalar(v, c);
    if (s.get("enum")) |choices| {
        for (choices.array) |c| if (scalar(v, c)) return true;
        return false;
    }
    if (s.typeIs("boolean")) return v == .bool;
    if (!s.typeIs("object") or v != .object) return false;
    const props = s.get("properties") orelse return v.object.count() == 0;
    if (s.get("required")) |required| for (required.array) |key| {
        if (!v.object.contains(key.string)) return false;
    };
    var it = v.object.iterator();
    while (it.next()) |kv| {
        const child = props.get(kv.key_ptr.*) orelse return false;
        if (!valid(kv.value_ptr.*, child)) return false;
    }
    return true;
}

const Reader = struct {
    a: A,
    bytes: []const u8,
    at: usize = 0,

    fn literal(r: *Reader, wanted: []const u8) !void {
        const rest = r.bytes[r.at..];
        const n = @min(rest.len, wanted.len);
        if (!std.mem.eql(u8, rest[0..n], wanted[0..n])) return error.InvalidPrefix;
        if (rest.len < wanted.len) return error.NeedMore;
        r.at += wanted.len;
    }
    fn check(r: *Reader, s: V, tool: bool) !void {
        if (tool) try r.literal("<tool_call>");
        try r.value(s);
        if (tool) try r.literal("</tool_call>");
        if (r.at != r.bytes.len) return error.InvalidPrefix;
    }
    fn choices(r: *Reader, values: []const V) !void {
        const rest = r.bytes[r.at..];
        var partial = false;
        for (values) |v| {
            const text = try json.stringify(r.a, v, .{ .compact = true });
            if (std.mem.startsWith(u8, rest, text)) {
                r.at += text.len;
                return;
            }
            partial = partial or std.mem.startsWith(u8, text, rest);
        }
        return if (partial) error.NeedMore else error.InvalidPrefix;
    }
    fn value(r: *Reader, s: V) anyerror!void {
        if (s.get("const")) |c| return r.choices(&.{c});
        if (s.get("enum")) |v| return r.choices(v.array);
        if (s.typeIs("boolean")) return r.choices(&.{ .{ .bool = true }, .{ .bool = false } });
        if (!s.typeIs("object")) return error.UnsupportedOracleSchema;
        try r.literal("{");
        const props = s.get("properties") orelse return r.literal("}");
        var seen: u64 = 0;
        var count: usize = 0;
        while (true) {
            if (r.at == r.bytes.len) return error.NeedMore;
            if (r.bytes[r.at] == '}') {
                r.at += 1;
                if (s.get("required")) |required| for (required.array) |key| {
                    const i = props.object.getIndex(key.string) orelse return error.InvalidPrefix;
                    if (seen & (@as(u64, 1) << @intCast(i)) == 0) return error.InvalidPrefix;
                };
                return;
            }
            if (count > 0) try r.literal(",");
            var matched: ?usize = null;
            var partial = false;
            for (props.object.keys(), 0..) |key, i| {
                if (i >= 64 or seen & (@as(u64, 1) << @intCast(i)) != 0) continue;
                const quoted = try json.quote(r.a, key, .{});
                const rest = r.bytes[r.at..];
                if (std.mem.startsWith(u8, rest, quoted)) {
                    matched = i;
                    r.at += quoted.len;
                    break;
                }
                partial = partial or std.mem.startsWith(u8, quoted, rest);
            }
            const i = matched orelse return if (partial) error.NeedMore else error.InvalidPrefix;
            seen |= @as(u64, 1) << @intCast(i);
            try r.literal(":");
            try r.value(props.object.values()[i]);
            count += 1;
        }
    }
};

test "structured fuzz oracle: independently reject bad keys, types, enums, markup and impossible prefixes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = (try json.parse(a, "{\"type\":\"object\",\"properties\":{\"n\":{\"enum\":[0,1]},\"ok\":{\"type\":\"boolean\"}},\"required\":[\"n\",\"ok\"],\"additionalProperties\":false}")).ok;
    const cases = [_]struct { []const u8, bool }{
        .{ "", true },                       .{ "{", true },                .{ "{\"n\":", true },   .{ "{\"n\":0,\"ok\":f", true },
        .{ "{\"n\":0,\"ok\":false}", true }, .{ "{\"bad\":", false },       .{ "{\"n\":2", false }, .{ "{\"n\":0}", false },
        .{ "{\"n\":0,\"ok\":4", false },     .{ "{\"n\":0,\"n\":", false },
    };
    for (cases) |c| {
        var reader: Reader = .{ .a = a, .bytes = c[0] };
        const ok = if (reader.check(s, false)) true else |err| err == error.NeedMore;
        try std.testing.expectEqual(c[1], ok);
    }
    var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"n\":0,\"ok\":false}", .{});
    defer parsed.deinit();
    try std.testing.expect(valid(parsed.value, s));
    var wrong = try std.json.parseFromSlice(std.json.Value, a, "{\"n\":2,\"ok\":true}", .{});
    defer wrong.deinit();
    try std.testing.expect(!valid(wrong.value, s));
    var markup: Reader = .{ .a = a, .bytes = "<tool_call>{\"n\":0,\"ok\":true}</wrong>" };
    try std.testing.expectError(error.InvalidPrefix, markup.check(s, true));
    var tag_prefix: Reader = .{ .a = a, .bytes = "<tool_call>{\"n\":0,\"ok\":true}</tool_" };
    try std.testing.expectError(error.NeedMore, tag_prefix.check(s, true));
}
