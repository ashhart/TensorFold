//! SentencePiece's PrecompiledCharsmap: a Darts double-array trie over UTF-8 bytes plus NUL-terminated replacements.
const std = @import("std");
const unicode = @import("unicode.zig");
const Allocator = std.mem.Allocator;

pub const Error = error{InvalidTokenizer} || Allocator.Error;

/// The blob's replacements are NUL-terminated strings; `apply` never reads past either slice.
pub const Map = struct {
    trie: []const u8,
    normalized: []const u8,

    /// Splits `[u32 little-endian trie size][trie][NUL-terminated replacements]` and checks its bounds.
    pub fn parse(blob: []const u8) Error!Map {
        if (blob.len < 8) return error.InvalidTokenizer;
        const size = std.mem.readInt(u32, blob[0..4], .little);
        if (size == 0 or size % 4 != 0) return error.InvalidTokenizer;
        const start = std.math.add(usize, 4, @as(usize, size)) catch return error.InvalidTokenizer;
        if (start >= blob.len) return error.InvalidTokenizer;
        const normalized = blob[start..];
        if (normalized[normalized.len - 1] != 0) return error.InvalidTokenizer;
        return .{ .trie = blob[4..start], .normalized = normalized };
    }

    pub fn decodeBase64(a: Allocator, text: []const u8) Error![]u8 {
        const size = std.base64.standard.Decoder.calcSizeForSlice(text) catch return error.InvalidTokenizer;
        const out = try a.alloc(u8, size);
        std.base64.standard.Decoder.decode(out, text) catch {
            a.free(out);
            return error.InvalidTokenizer;
        };
        return out;
    }

    fn unit(m: *const Map, pos: usize) Error!u32 {
        if (pos >= m.trie.len / 4) return error.InvalidTokenizer;
        return std.mem.readInt(u32, m.trie[pos * 4 ..][0..4], .little);
    }

    inline fn unitUnchecked(m: *const Map, pos: usize) u32 {
        return std.mem.readInt(u32, m.trie[pos * 4 ..][0..4], .little);
    }

    /// Darts' label(): a leaf unit's MSB keeps it from ever matching an input byte.
    inline fn label(u: u32) u32 {
        return u & ((1 << 31) | 0xff);
    }

    inline fn hasLeaf(u: u32) bool {
        return (u & (1 << 8)) != 0;
    }

    inline fn offset(u: u32) u32 {
        const shift: u5 = if (u & (1 << 9) != 0) 8 else 0;
        return (u >> 10) << shift;
    }

    inline fn value(u: u32) u32 {
        return u & 0x7fffffff;
    }

    pub const Hit = struct { len: usize, value: u32 };

    /// The longest trie key that prefixes `s` from `at`, in Darts' traversal order.
    pub fn longest(m: *const Map, s: []const u8, at: usize) Error!?Hit {
        return m.longestFromRoot(offset(try m.unit(0)), s, at);
    }

    fn longestFromRoot(m: *const Map, root_base: u32, s: []const u8, at: usize) Error!?Hit {
        var base = root_base;
        var best: ?Hit = null;
        var i = at;
        while (i < s.len) : (i += 1) {
            const b = s[i];
            if (b == 0) break;
            const pos = base ^ b;
            const u = try m.unit(pos);
            if (label(u) != @as(u32, b)) break;
            base = pos ^ offset(u);
            if (!hasLeaf(u)) continue;
            const leaf = try m.unit(base);
            best = .{ .len = i + 1 - at, .value = value(leaf) };
        }
        return best;
    }

    fn replacement(m: *const Map, at: u32) Error![]const u8 {
        if (@as(usize, at) >= m.normalized.len) return error.InvalidTokenizer;
        const end = std.mem.indexOfScalarPos(u8, m.normalized, at, 0) orelse return error.InvalidTokenizer;
        const text = m.normalized[at..end];
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidTokenizer;
        return text;
    }

    /// Replaces longest-prefix matches; text with no match is copied in bulk spans where possible.
    pub fn apply(m: *const Map, a: Allocator, s: []const u8) Error![]const u8 {
        if (s.len == 0) return a.dupe(u8, s);
        const root_base = offset(try m.unit(0));
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.ensureTotalCapacity(a, s.len);

        const num_units = m.trie.len / 4;
        const use_table = s.len >= 128;
        var root_state: [256]u8 = undefined;
        if (use_table) {
            root_state[0] = 0;
            for (1..256) |b| {
                const pos = root_base ^ @as(u32, @intCast(b));
                if (pos >= num_units) {
                    root_state[b] = 2;
                } else if (label(m.unitUnchecked(pos)) == @as(u32, @intCast(b))) {
                    root_state[b] = 1;
                } else {
                    root_state[b] = if (b < 0x80) 0 else 3;
                }
            }
        }

        var i: usize = 0;
        while (i < s.len) {
            if (use_table) {
                switch (root_state[s[i]]) {
                    0 => {
                        const start = i;
                        i += 1;
                        while (i < s.len and root_state[s[i]] == 0) : (i += 1) {}
                        try out.appendSlice(a, s[start..i]);
                        continue;
                    },
                    3 => {
                        const step = unicode.scan(s, i);
                        if (step.cp == null) try out.appendSlice(a, "\u{fffd}") else try out.appendSlice(a, s[i..][0..step.len]);
                        i += step.len;
                        continue;
                    },
                    2 => return error.InvalidTokenizer,
                    else => {},
                }
            } else {
                const b0 = s[i];
                if (b0 == 0) {
                    try out.append(a, 0);
                    i += 1;
                    continue;
                }
                const pos0 = root_base ^ @as(u32, b0);
                if (pos0 >= num_units) return error.InvalidTokenizer;
                if (label(m.unitUnchecked(pos0)) != @as(u32, b0)) {
                    if (b0 < 0x80) {
                        const start = i;
                        i += 1;
                        while (i < s.len) {
                            const b = s[i];
                            if (b == 0) {
                                i += 1;
                                continue;
                            }
                            if (b >= 0x80) break;
                            const pos = root_base ^ @as(u32, b);
                            if (pos >= num_units or label(m.unitUnchecked(pos)) == @as(u32, b)) break;
                            i += 1;
                        }
                        try out.appendSlice(a, s[start..i]);
                        continue;
                    }
                    const step = unicode.scan(s, i);
                    if (step.cp == null) try out.appendSlice(a, "\u{fffd}") else try out.appendSlice(a, s[i..][0..step.len]);
                    i += step.len;
                    continue;
                }
            }
            if (try m.longestFromRoot(root_base, s, i)) |hit| {
                if (hit.len == 0) return error.InvalidTokenizer;
                try out.appendSlice(a, try m.replacement(hit.value));
                i += hit.len;
                continue;
            }
            const step = unicode.scan(s, i);
            if (step.cp == null) try out.appendSlice(a, "\u{fffd}") else try out.appendSlice(a, s[i..][0..step.len]);
            i += step.len;
        }
        return out.toOwnedSlice(a);
    }
};

/// SentencePiece's NormalizerSpec: the charsmap (or NFKC), then space removal, escaping and the dummy prefix.
pub const SentencePiece = struct {
    map: ?Map = null,
    nfkc: bool = false,
    add_dummy_prefix: bool = true,
    remove_extra_whitespaces: bool = true,
    escape_whitespaces: bool = true,

    pub fn apply(n: *const SentencePiece, a: Allocator, s: []const u8) Error![]const u8 {
        if (s.len == 0) return a.dupe(u8, s);
        if (n.map == null and !std.unicode.utf8ValidateSlice(s)) return error.InvalidTokenizer;
        var owned = false;
        const text = if (n.map) |m| blk: {
            owned = true;
            break :blk try m.apply(a, s);
        } else if (n.nfkc) blk: {
            owned = true;
            break :blk try unicode.normalize(a, s, .nfkc);
        } else s;
        defer if (owned) a.free(text);
        if (text.len == 0) return a.dupe(u8, "");

        const space_str: []const u8 = if (n.escape_whitespaces) "\u{2581}" else " ";
        if (n.remove_extra_whitespaces) {
            var i: usize = 0;
            while (i < text.len and text[i] == ' ') : (i += 1) {}
            if (i == text.len) return a.dupe(u8, "");
            const first = i;
            var total: usize = if (n.add_dummy_prefix) space_str.len else 0;
            while (i < text.len) {
                const sp = std.mem.indexOfScalarPos(u8, text, i, ' ') orelse text.len;
                total = std.math.add(usize, total, sp - i) catch return error.OutOfMemory;
                i = sp;
                while (i < text.len and text[i] == ' ') : (i += 1) {}
                if (i < text.len) total = std.math.add(usize, total, space_str.len) catch return error.OutOfMemory;
            }
            const out = try a.alloc(u8, total);
            var at: usize = 0;
            if (n.add_dummy_prefix) {
                @memcpy(out[0..space_str.len], space_str);
                at = space_str.len;
            }
            i = first;
            while (i < text.len) {
                const sp = std.mem.indexOfScalarPos(u8, text, i, ' ') orelse text.len;
                const span = sp - i;
                @memcpy(out[at..][0..span], text[i..sp]);
                at += span;
                i = sp;
                while (i < text.len and text[i] == ' ') : (i += 1) {}
                if (i < text.len) {
                    @memcpy(out[at..][0..space_str.len], space_str);
                    at += space_str.len;
                }
            }
            return out;
        }
        const spaces = countSpaces(text);
        const extra = if (n.escape_whitespaces) std.math.mul(usize, spaces, 2) catch return error.OutOfMemory else 0;
        const base = std.math.add(usize, text.len, extra) catch return error.OutOfMemory;
        const total = if (n.add_dummy_prefix) std.math.add(usize, base, space_str.len) catch return error.OutOfMemory else base;
        const out = try a.alloc(u8, total);
        var at: usize = 0;
        if (n.add_dummy_prefix) {
            @memcpy(out[0..space_str.len], space_str);
            at = space_str.len;
        }
        var i: usize = 0;
        while (i < text.len) {
            const sp = std.mem.indexOfScalarPos(u8, text, i, ' ') orelse text.len;
            if (sp > i) {
                const span = sp - i;
                @memcpy(out[at..][0..span], text[i..sp]);
                at += span;
            }
            i = sp;
            while (i < text.len and text[i] == ' ') : (i += 1) {
                @memcpy(out[at..][0..space_str.len], space_str);
                at += space_str.len;
            }
        }
        return out;
    }
};

fn countSpaces(text: []const u8) usize {
    var count: usize = 0;
    var i: usize = 0;
    const Vec = @Vector(16, u8);
    const sp: Vec = @splat(' ');
    while (i + 16 <= text.len) : (i += 16) {
        const chunk: Vec = text[i..][0..16].*;
        count += @popCount(@as(u16, @bitCast(chunk == sp)));
    }
    while (i < text.len) : (i += 1) count += @intFromBool(text[i] == ' ');
    return count;
}

test "SentencePiece.apply allocates once and matches reference across all flag combinations" {
    const t = std.testing;
    const samples = [_][]const u8{
        "",
        "   ",
        "hello",
        "  hello   world  from  sentencepiece  normalizer  ",
        "0123456789abcdef 0123456789abcdef  tail ",
    };
    for ([_]bool{ false, true }) |prefix| {
        for ([_]bool{ false, true }) |rm| {
            for ([_]bool{ false, true }) |esc| {
                const sp: SentencePiece = .{ .add_dummy_prefix = prefix, .remove_extra_whitespaces = rm, .escape_whitespaces = esc };
                for (samples) |s| {
                    var tracked = t.FailingAllocator.init(t.allocator, .{});
                    const got = try sp.apply(tracked.allocator(), s);
                    defer tracked.allocator().free(got);
                    try t.expect(tracked.allocations <= 1);
                    // Verify against reference semantics.
                    const space_str: []const u8 = if (esc) "\u{2581}" else " ";
                    var want: std.ArrayList(u8) = .empty;
                    defer want.deinit(t.allocator);
                    if (s.len > 0) {
                        if (prefix) try want.appendSlice(t.allocator, space_str);
                        const body_start = want.items.len;
                        var j: usize = 0;
                        if (rm) {
                            while (j < s.len and s[j] == ' ') : (j += 1) {}
                            while (j < s.len) {
                                const p = std.mem.indexOfScalarPos(u8, s, j, ' ') orelse s.len;
                                try want.appendSlice(t.allocator, s[j..p]);
                                j = p;
                                while (j < s.len and s[j] == ' ') : (j += 1) {}
                                if (j < s.len) try want.appendSlice(t.allocator, space_str);
                            }
                        } else {
                            while (j < s.len) : (j += 1) {
                                if (s[j] == ' ') try want.appendSlice(t.allocator, space_str) else try want.append(t.allocator, s[j]);
                            }
                        }
                        if (want.items.len == body_start) want.clearRetainingCapacity();
                    }
                    try t.expectEqualStrings(want.items, got);
                }
            }
        }
    }
}
