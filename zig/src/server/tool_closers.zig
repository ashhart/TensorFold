//! Where a reply's namespaced tool-call closers ``</NAME:tool_call>`` are, found in one pass and kept by NAME.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// A byte a namespaced opener's name may hold after its first.
pub fn nameByte(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_' or ch >= 0x80 or ch == '.' or ch == '-';
}

/// One name's closers in order, and how many of them the searches have passed.
const Seen = struct { at: std.ArrayList(usize) = .empty, passed: usize = 0 };

pub const Closers = struct {
    text: []const u8,
    by_name: ?std.StringHashMapUnmanaged(Seen) = null, // read at the first lookup: none without a namespaced opener

    /// Every ``</NAME:tool_call>`` in `text`, NAME lowered (ASCII only, as ``findIgnoreCasePos`` compares).
    fn read(a: Allocator, text: []const u8) Allocator.Error!std.StringHashMapUnmanaged(Seen) {
        var by_name: std.StringHashMapUnmanaged(Seen) = .empty;
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, text, pos, "</")) |s| {
            pos = s + 1;
            var j = s + 2;
            while (j < text.len and nameByte(text[j])) j += 1;
            if (!std.ascii.startsWithIgnoreCase(text[j..], ":tool_call>")) continue;
            const got = try by_name.getOrPut(a, try std.ascii.allocLowerString(a, text[s + 2 .. j]));
            if (!got.found_existing) got.value_ptr.* = .{};
            try got.value_ptr.at.append(a, s);
        }
        return by_name;
    }

    /// Where ``</name:tool_call>`` (any case) first starts at or after `from`; `from` must not go down between calls.
    pub fn next(c: *Closers, a: Allocator, name: []const u8, from: usize) Allocator.Error!?usize {
        if (c.by_name == null) c.by_name = try read(a, c.text);
        const seen = c.by_name.?.getPtr(try std.ascii.allocLowerString(a, name)) orelse return null;
        while (seen.passed < seen.at.items.len and seen.at.items[seen.passed] < from) seen.passed += 1;
        return if (seen.passed < seen.at.items.len) seen.at.items[seen.passed] else null;
    }
};

/// Where a closer search past value spans ended: at the closer, inside a value still open, or with no closer.
pub const Past = union(enum) { at: usize, open, none };

/// The first `closer` from `from` outside `open`..`close` values; one left open waits, or if `final` is read past.
pub fn pastValues(text: []const u8, from: usize, closer: []const u8, open: []const u8, close: []const u8, final: bool) Past {
    var pos = @min(from, text.len);
    var c = std.mem.indexOfPos(u8, text, pos, closer);
    while (std.mem.indexOfPos(u8, text, pos, open)) |v| {
        if (c != null and c.? < v) break;
        const e = std.mem.indexOfPos(u8, text, v + open.len, close) orelse
            return if (!final) .open else if (c) |at| .{ .at = at } else .none;
        pos = e + close.len;
        if (c != null and c.? < pos) c = std.mem.indexOfPos(u8, text, pos, closer);
    }
    return if (c) |at| .{ .at = at } else .none;
}

/// The closer's start, when the search found one.
pub fn found(p: Past) ?usize {
    return if (p == .at) p.at else null;
}

/// The first `closer` from `from` outside single or triple quotes; one left open waits, or if `final` is read past.
pub fn pastQuotes(text: []const u8, from: usize, closer: []const u8, final: bool) Past {
    var i = @min(from, text.len);
    var quote: u8 = 0;
    var triple = false;
    var opened: usize = 0;
    while (i < text.len) : (i += 1) {
        if (quote != 0) {
            if (text[i] == '\\') {
                i += 1;
            } else if (text[i] == quote and (!triple or (i + 2 < text.len and text[i + 1] == quote and text[i + 2] == quote))) {
                if (triple) i += 2;
                quote = 0;
                triple = false;
            }
        } else if (text[i] == '"' or text[i] == '\'') {
            quote = text[i];
            triple = i + 2 < text.len and text[i + 1] == quote and text[i + 2] == quote;
            opened = i;
            if (triple) i += 2;
        } else if (std.mem.startsWith(u8, text[i..], closer)) return .{ .at = i };
    }
    if (quote == 0) return .none;
    if (!final) return .open;
    return if (std.mem.indexOfPos(u8, text, opened, closer)) |at| .{ .at = at } else .none;
}
