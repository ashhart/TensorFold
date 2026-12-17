//! A whole JSON text as a value tree, with bounded depth and the same string and number grammar as the assembler.
const std = @import("std");
const lex = @import("json_lex.zig");

pub const Value = union(enum) {
    null,
    bool: bool,
    /// The number's exact lexeme; compare with `lex.Decimal`, never through a float.
    number: []const u8,
    string: []const u8,
    array: []const Value,
    object: []const Member,
};

pub const Member = struct { key: []const u8, value: Value };

pub const Error = lex.LexError || error{
    OutOfMemory,
    UnexpectedByte,
    UnexpectedEnd,
    BadLiteral,
    DuplicateKey,
    TrailingBytes,
    DepthExceeded,
    StringLimitExceeded,
    NodeLimitExceeded,
    ExponentOutOfRange,
};

pub const Limits = struct {
    max_depth: u16 = 64,
    max_string_bytes: usize = 64 * 1024,
    max_nodes: u32 = 65536,
};

pub const Failure = struct { err: Error, offset: usize };

/// Parses `src` into `arena`. On error, `fail` holds the error and the byte offset where it was found.
pub fn parse(arena: std.mem.Allocator, src: []const u8, max_depth: u16, fail: *Failure) Error!Value {
    return parseLimited(arena, src, .{ .max_depth = max_depth }, fail);
}

/// Keys count as nodes; strings and numeric lexemes have allocator-owned backing.
pub fn parseLimited(arena: std.mem.Allocator, src: []const u8, limits: Limits, fail: *Failure) Error!Value {
    var p = Parser{ .arena = arena, .src = src, .limits = limits };
    const v = p.value(0) catch |e| return p.fails(fail, e);
    p.skip();
    if (p.i < src.len) return p.fails(fail, error.TrailingBytes);
    return v;
}

const Parser = struct {
    arena: std.mem.Allocator,
    src: []const u8,
    i: usize = 0,
    limits: Limits,
    nodes: u32 = 0,

    fn fails(p: *Parser, fail: *Failure, e: Error) Error {
        fail.* = .{ .err = e, .offset = p.i };
        return e;
    }

    fn skip(p: *Parser) void {
        while (p.i < p.src.len and lex.isSpace(p.src[p.i])) p.i += 1;
    }

    fn peek(p: *Parser) Error!u8 {
        p.skip();
        if (p.i >= p.src.len) return error.UnexpectedEnd;
        return p.src[p.i];
    }

    fn count(p: *Parser) Error!void {
        if (p.nodes >= p.limits.max_nodes) return error.NodeLimitExceeded;
        p.nodes += 1;
    }

    fn value(p: *Parser, depth: u16) Error!Value {
        try p.count();
        const b = try p.peek();
        switch (b) {
            '{' => return p.object(depth + 1),
            '[' => return p.array(depth + 1),
            '"' => return .{ .string = try p.string() },
            '-', '0'...'9' => return .{ .number = try p.number() },
            't' => return p.literal("true", .{ .bool = true }),
            'f' => return p.literal("false", .{ .bool = false }),
            'n' => return p.literal("null", .null),
            else => return error.UnexpectedByte,
        }
    }

    fn literal(p: *Parser, word: []const u8, v: Value) Error!Value {
        for (word) |c| {
            if (p.i >= p.src.len) return error.UnexpectedEnd;
            if (p.src[p.i] != c) return error.BadLiteral;
            p.i += 1;
        }
        return v;
    }

    fn number(p: *Parser) Error![]const u8 {
        const start = p.i;
        var n: lex.Num = .{};
        while (p.i < p.src.len and try n.byte(p.src[p.i])) p.i += 1;
        if (!n.complete()) return if (p.i >= p.src.len) error.UnexpectedEnd else error.BadNumber;
        const text = p.src[start..p.i];
        if (!lex.Decimal.parse(text).supported) return error.ExponentOutOfRange;
        return p.arena.dupe(u8, text);
    }

    fn string(p: *Parser) Error![]const u8 {
        p.i += 1;
        var s: lex.Str = .{};
        var out: std.ArrayList(u8) = .empty;
        while (p.i < p.src.len) {
            const o = try s.byte(p.src[p.i]);
            p.i += 1;
            const n: usize = switch (o) {
                .raw => 1,
                .char => |cp| if (cp < 0x80) 1 else if (cp < 0x800) 2 else if (cp < 0x10000) 3 else 4,
                else => 0,
            };
            if (n > p.limits.max_string_bytes -| out.items.len) return error.StringLimitExceeded;
            if (try lex.decodeInto(p.arena, &out, o)) return out.items;
        }
        return error.UnexpectedEnd;
    }

    fn array(p: *Parser, depth: u16) Error!Value {
        if (depth > @min(p.limits.max_depth, 128)) return error.DepthExceeded;
        p.i += 1;
        var items: std.ArrayList(Value) = .empty;
        if (try p.peek() == ']') {
            p.i += 1;
            return .{ .array = items.items };
        }
        while (true) {
            try items.append(p.arena, try p.value(depth));
            const b = try p.peek();
            p.i += 1;
            if (b == ']') return .{ .array = items.items };
            if (b != ',') {
                p.i -= 1;
                return error.UnexpectedByte;
            }
        }
    }

    fn object(p: *Parser, depth: u16) Error!Value {
        if (depth > @min(p.limits.max_depth, 128)) return error.DepthExceeded;
        p.i += 1;
        var members: std.ArrayList(Member) = .empty;
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        if (try p.peek() == '}') {
            p.i += 1;
            return .{ .object = members.items };
        }
        while (true) {
            if (try p.peek() != '"') return error.UnexpectedByte;
            const at = p.i;
            try p.count();
            const key = try p.string();
            const slot = try seen.getOrPut(p.arena, key);
            if (slot.found_existing) {
                p.i = at;
                return error.DuplicateKey;
            }
            if (try p.peek() != ':') return error.UnexpectedByte;
            p.i += 1;
            try members.append(p.arena, .{ .key = key, .value = try p.value(depth) });
            const b = try p.peek();
            p.i += 1;
            if (b == '}') return .{ .object = members.items };
            if (b != ',') {
                p.i -= 1;
                return error.UnexpectedByte;
            }
        }
    }
};

/// JSON equality: numbers by exact decimal value, objects regardless of member order.
pub fn equal(a: Value, b: Value) bool {
    if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
    switch (a) {
        .null => return true,
        .bool => |x| return x == b.bool,
        .number => |x| return lex.Decimal.parse(x).eql(lex.Decimal.parse(b.number)),
        .string => |x| return std.mem.eql(u8, x, b.string),
        .array => |x| {
            if (x.len != b.array.len) return false;
            for (x, b.array) |l, r| if (!equal(l, r)) return false;
            return true;
        },
        .object => |x| {
            if (x.len != b.object.len) return false;
            outer: for (x) |m| {
                for (b.object) |n| if (std.mem.eql(u8, m.key, n.key)) {
                    if (!equal(m.value, n.value)) return false;
                    continue :outer;
                };
                return false;
            }
            return true;
        },
    }
}

/// The member named `key`, if any.
pub fn get(members: []const Member, key: []const u8) ?Value {
    for (members) |m| if (std.mem.eql(u8, m.key, key)) return m.value;
    return null;
}

test "parse failures carry the offset" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f: Failure = undefined;
    try std.testing.expectError(error.DuplicateKey, parse(arena.allocator(), "{\"a\":1, \"a\":2}", 8, &f));
    try std.testing.expectEqual(@as(usize, 8), f.offset);
    try std.testing.expectError(error.TrailingBytes, parse(arena.allocator(), "{} x", 8, &f));
    try std.testing.expectEqual(@as(usize, 3), f.offset);
    try std.testing.expectError(error.DepthExceeded, parse(arena.allocator(), "[[[]]]", 2, &f));
    try std.testing.expectEqual(@as(usize, 2), f.offset);
    const esc = try parse(arena.allocator(), "\"\\\"\\\\\\/\\b\\f\\n\\r\\t\\u00e9\\ud83d\\ude00\"", 1, &f);
    try std.testing.expectEqualStrings("\"\\/\x08\x0c\n\r\t\u{e9}\u{1f600}", esc.string);
    const v = try parse(arena.allocator(), " {\"k\":[1.0,\"\\u00e9\"]} ", 2, &f);
    try std.testing.expect(equal(v, try parse(arena.allocator(), "{\"k\":[1,\"\xc3\xa9\"]}", 2, &f)));
}
