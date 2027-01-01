//! Query parameters of a request path, decoded as form fields are (`+` is a space, `%XX` a byte).
const std = @import("std");
const Allocator = std.mem.Allocator;

/// What a query read refuses: a bad `%` escape in the value, or the name sent more than once.
pub const Error = error{ Malformed, Repeated, OutOfMemory };

/// The value of `name` after the `?` (`""` without `=`), or null; a name sent twice is error.Repeated.
pub fn get(a: Allocator, raw_path: []const u8, name: []const u8) Error!?[]const u8 {
    const q = std.mem.indexOfScalar(u8, raw_path, '?') orelse return null;
    var it = std.mem.splitScalar(u8, raw_path[q + 1 ..], '&');
    var value: ?[]const u8 = null;
    while (it.next()) |field| {
        const eq = std.mem.indexOfScalar(u8, field, '=') orelse field.len;
        if (!named(field[0..eq], name)) continue;
        if (value != null) return error.Repeated;
        value = if (eq == field.len) "" else field[eq + 1 ..];
    }
    return if (value) |v| try decode(a, v) else null;
}

/// A query word as pydantic reads a boolean (`true/t/yes/y/on/1` and `false/f/no/n/off/0`, any case), else null.
pub fn boolean(text: []const u8) ?bool {
    for ([_][]const u8{ "true", "t", "yes", "y", "on", "1" }) |word| if (std.ascii.eqlIgnoreCase(text, word)) return true;
    for ([_][]const u8{ "false", "f", "no", "n", "off", "0" }) |word| if (std.ascii.eqlIgnoreCase(text, word)) return false;
    return null;
}

const hex_lut: [256]u8 = blk: {
    var tbl: [256]u8 = @splat(0xff);
    for ('0'..'9' + 1) |c| tbl[c] = @intCast(c - '0');
    for ('a'..'f' + 1) |c| tbl[c] = @intCast(c - 'a' + 10);
    for ('A'..'F' + 1) |c| tbl[c] = @intCast(c - 'A' + 10);
    break :blk tbl;
};

/// Whether an encoded key decodes to `name`, without allocating; a key with a malformed escape never matches.
fn named(key: []const u8, name: []const u8) bool {
    if (std.mem.indexOfAny(u8, key, "+%") == null) return std.mem.eql(u8, key, name);
    var i: usize = 0;
    var n: usize = 0;
    while (i < key.len) : (n += 1) {
        const ch = (byte(key, &i) catch return false);
        if (n == name.len or name[n] != ch) return false;
    }
    return n == name.len;
}

/// The byte at `i.*`, decoded, with `i.*` moved past it.
fn byte(text: []const u8, i: *usize) error{Malformed}!u8 {
    const ch = text[i.*];
    if (ch == '+') {
        i.* += 1;
        return ' ';
    }
    if (ch != '%') {
        i.* += 1;
        return ch;
    }
    if (i.* + 2 >= text.len) return error.Malformed;
    const hi = hex_lut[text[i.* + 1]];
    const lo = hex_lut[text[i.* + 2]];
    if ((hi | lo) & 0xf0 != 0) return error.Malformed;
    i.* += 3;
    return (hi << 4) | lo;
}

/// The decoded value: a slice of `text` when nothing is escaped, else a copy from `a`.
fn decode(a: Allocator, text: []const u8) error{ Malformed, OutOfMemory }![]const u8 {
    const first = std.mem.indexOfAny(u8, text, "+%") orelse return text;
    var decoded_len: usize = first;
    var scan: usize = first;
    while (scan < text.len) {
        if (text[scan] == '%') {
            if (scan + 2 >= text.len) return error.Malformed;
            if ((hex_lut[text[scan + 1]] | hex_lut[text[scan + 2]]) & 0xf0 != 0) return error.Malformed;
            scan += 3;
            decoded_len += 1;
        } else {
            const next = std.mem.indexOfScalarPos(u8, text, scan + 1, '%') orelse text.len;
            decoded_len += next - scan;
            scan = next;
        }
    }
    const out = try a.alloc(u8, decoded_len);
    @memcpy(out[0..first], text[0..first]);
    var src: usize = first;
    var dst: usize = first;
    while (src < text.len) {
        const ch = text[src];
        if (ch == '+') {
            out[dst] = ' ';
            src += 1;
            dst += 1;
        } else if (ch == '%') {
            out[dst] = (hex_lut[text[src + 1]] << 4) | hex_lut[text[src + 2]];
            src += 3;
            dst += 1;
        } else {
            const next = std.mem.indexOfAnyPos(u8, text, src + 1, "+%") orelse text.len;
            const span = next - src;
            @memcpy(out[dst..][0..span], text[src..next]);
            src = next;
            dst += span;
        }
    }
    return out;
}
