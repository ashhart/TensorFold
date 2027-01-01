//! Python's ``repr`` of decoded JSON, for refusal messages that quote a request's value.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);
const hex_digits = "0123456789abcdef";

fn chooseQuote(s: []const u8) u8 {
    var has_sq = false;
    var i: usize = 0;
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const dq: u16 = @bitCast(blk == @as(SimdVec, @splat('"')));
        if (dq != 0) return '\'';
        const sq: u16 = @bitCast(blk == @as(SimdVec, @splat('\'')));
        if (sq != 0) has_sq = true;
    }
    for (s[i..]) |c| {
        if (c == '"') return '\'';
        if (c == '\'') has_sq = true;
    }
    return if (has_sq) '"' else '\'';
}

fn scanPlainAsciiEnd(s: []const u8, start: usize, q: u8) usize {
    var i = start;
    const qv: SimdVec = @splat(q);
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const hit = (blk < @as(SimdVec, @splat(0x20))) |
            (blk >= @as(SimdVec, @splat(0x7f))) |
            (blk == @as(SimdVec, @splat('\\'))) |
            (blk == qv);
        const bits: u16 = @bitCast(hit);
        if (bits != 0) return i + @ctz(bits);
    }
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (c < 0x20 or c >= 0x7f or c == '\\' or c == q) return i;
    }
    return s.len;
}

pub fn repr(a: Allocator, v: ?Value) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try write(a, &out, v orelse .null);
    return out.items;
}

fn write(a: Allocator, out: *std.ArrayList(u8), v: Value) Allocator.Error!void {
    switch (v) {
        .null => try out.appendSlice(a, "None"),
        .bool => |b| try out.appendSlice(a, if (b) "True" else "False"),
        .int => |t| try out.appendSlice(a, t),
        .float => |f| {
            var buf: [40]u8 = undefined;
            if (std.math.isNan(f)) try out.appendSlice(a, "nan") else if (std.math.isInf(f)) try out.appendSlice(a, if (f > 0) "inf" else "-inf") else try out.appendSlice(a, json.floatRepr(&buf, f));
        },
        .string => |s| try str(a, out, s),
        .array => |items| {
            try out.append(a, '[');
            for (items, 0..) |item, i| {
                if (i > 0) try out.appendSlice(a, ", ");
                try write(a, out, item);
            }
            try out.append(a, ']');
        },
        .object => |o| {
            try out.append(a, '{');
            for (o.keys(), o.values(), 0..) |k, item, i| {
                if (i > 0) try out.appendSlice(a, ", ");
                try str(a, out, k);
                try out.appendSlice(a, ": ");
                try write(a, out, item);
            }
            try out.append(a, '}');
        },
    }
}

/// A str's repr: quotes chosen as Python chooses them, non-printable characters escaped.
pub fn str(a: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    const q = chooseQuote(s);
    try out.ensureUnusedCapacity(a, s.len + 2);
    out.appendAssumeCapacity(q);
    var i: usize = 0;
    while (i < s.len) {
        const plain_end = scanPlainAsciiEnd(s, i, q);
        if (plain_end > i) try out.appendSlice(a, s[i..plain_end]);
        i = plain_end;
        if (i >= s.len) break;
        const c = s[i];
        if (c < 0x80) {
            switch (c) {
                '\\' => try out.appendSlice(a, "\\\\"),
                '\t' => try out.appendSlice(a, "\\t"),
                '\n' => try out.appendSlice(a, "\\n"),
                '\r' => try out.appendSlice(a, "\\r"),
                else => if (c == q) {
                    try out.appendSlice(a, &.{ '\\', c });
                } else {
                    try out.appendSlice(a, &.{ '\\', 'x', hex_digits[c >> 4], hex_digits[c & 0xf] });
                },
            }
            i += 1;
            continue;
        }
        const n = std.unicode.utf8ByteSequenceLength(c) catch 1;
        const end = @min(s.len, i + n);
        const cp: u21 = decode(s[i..end]);
        if (printable(cp)) {
            try out.appendSlice(a, s[i..end]);
        } else if (cp <= 0xff) {
            const b: u8 = @intCast(cp);
            try out.appendSlice(a, &.{ '\\', 'x', hex_digits[b >> 4], hex_digits[b & 0xf] });
        } else if (cp <= 0xffff) {
            try out.appendSlice(a, &.{
                '\\',                         'u',
                hex_digits[(cp >> 12) & 0xf], hex_digits[(cp >> 8) & 0xf],
                hex_digits[(cp >> 4) & 0xf],  hex_digits[cp & 0xf],
            });
        } else {
            try out.appendSlice(a, &.{
                '\\',                         'U',
                '0',                          '0',
                hex_digits[(cp >> 20) & 0xf], hex_digits[(cp >> 16) & 0xf],
                hex_digits[(cp >> 12) & 0xf], hex_digits[(cp >> 8) & 0xf],
                hex_digits[(cp >> 4) & 0xf],  hex_digits[cp & 0xf],
            });
        }
        i = end;
    }
    try out.append(a, q);
}

fn decode(b: []const u8) u21 {
    return switch (b.len) {
        2 => (@as(u21, b[0] & 0x1f) << 6) | (b[1] & 0x3f),
        3 => (@as(u21, b[0] & 0x0f) << 12) | (@as(u21, b[1] & 0x3f) << 6) | (b[2] & 0x3f),
        4 => (@as(u21, b[0] & 0x07) << 18) | (@as(u21, b[1] & 0x3f) << 12) | (@as(u21, b[2] & 0x3f) << 6) | (b[3] & 0x3f),
        else => 0xfffd,
    };
}

/// ``str.isprintable`` for the characters requests carry: controls, format marks, separators and surrogates are not.
fn printable(cp: u21) bool {
    return switch (cp) {
        0x80...0xa0, 0xad, 0x600...0x605, 0x61c, 0x6dd, 0x70f, 0x180e, 0x2000...0x200f, 0x2028...0x202f, 0x205f...0x2064, 0x2066...0x206f, 0x3000, 0xd800...0xdfff, 0xe000...0xf8ff, 0xfeff, 0xfff9...0xfffb, 0xf0000...0x10ffff => false,
        else => true,
    };
}

test "reprs" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = (try json.parse(a, "{\"a\": [1, 2.5, null, true, \"it's\"]}")).ok;
    try std.testing.expectEqualStrings("{'a': [1, 2.5, None, True, \"it's\"]}", try repr(a, v));
}

test "pyrepr SIMD quote selection, plain-span single alloc, and Unicode escapes match Python repr" {
    const a = std.testing.allocator;
    // Plain long ASCII string makes exactly one output allocation via ensureUnusedCapacity.
    var one = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
    var plain_out: std.ArrayList(u8) = .empty;
    defer plain_out.deinit(one.allocator());
    const long_plain = "0123456789abcdef0123456789abcdef0123456789abcdef";
    try str(one.allocator(), &plain_out, long_plain);
    try std.testing.expectEqual(@as(usize, 1), one.alloc_index);
    try std.testing.expectEqualStrings("'" ++ long_plain ++ "'", plain_out.items);

    // Quote choice across SIMD lanes: single-only -> double quote; both -> single quote with escaped '.
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try str(a, &out, "0123456789abcdef'tail");
    try std.testing.expectEqualStrings("\"0123456789abcdef'tail\"", out.items);
    out.clearRetainingCapacity();
    try str(a, &out, "0123456789abcdef'0123456789abcdef\"end");
    try std.testing.expectEqualStrings("'0123456789abcdef\\'0123456789abcdef\"end'", out.items);

    // Controls, DEL, \x80..\xa0, \u2028, \U000f0000, and printable UTF-8 match exact hex spelling.
    out.clearRetainingCapacity();
    try str(a, &out, "0123456789abcdef\x00\t\n\r\\\x7f\u{0085}\u{2028}\u{f0001}é界");
    try std.testing.expectEqualStrings(
        "'0123456789abcdef\\x00\\t\\n\\r\\\\\\x7f\\x85\\u2028\\U000f0001é界'",
        out.items,
    );
}
