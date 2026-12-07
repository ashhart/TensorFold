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

    /// Darts' label(): a leaf unit's MSB keeps it from ever matching an input byte.
    fn label(u: u32) u32 {
        return u & ((1 << 31) | 0xff);
    }

    fn hasLeaf(u: u32) bool {
        return (u & (1 << 8)) != 0;
    }

    fn offset(u: u32) u32 {
        const shift: u5 = if (u & (1 << 9) != 0) 8 else 0;
        return (u >> 10) << shift;
    }

    fn value(u: u32) u32 {
        return u & 0x7fffffff;
    }

    pub const Hit = struct { len: usize, value: u32 };

    /// The longest trie key that prefixes `s` from `at`, in Darts' traversal order.
    pub fn longest(m: *const Map, s: []const u8, at: usize) Error!?Hit {
        const root = try m.unit(0);
        var base = offset(root);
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

    /// Replaces longest-prefix matches; text with no match is copied one character at a time.
    pub fn apply(m: *const Map, a: Allocator, s: []const u8) Error![]const u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var i: usize = 0;
        while (i < s.len) {
            if (try m.longest(s, i)) |hit| {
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
        if (n.map == null and !n.nfkc and !std.unicode.utf8ValidateSlice(s)) return error.InvalidTokenizer;
        var owned = false;
        const text = if (n.map) |m| blk: {
            owned = true;
            break :blk try m.apply(a, s);
        } else if (n.nfkc) blk: {
            owned = true;
            break :blk try unicode.normalize(a, s, .nfkc);
        } else s;
        defer if (owned) a.free(text);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var previous_space = n.remove_extra_whitespaces;
        var i: usize = 0;
        while (i < text.len) {
            const d = unicode.decodeAt(text, i);
            if (d.cp != ' ') {
                try out.appendSlice(a, text[i..][0..d.len]);
                previous_space = false;
            } else {
                if (!(previous_space and n.remove_extra_whitespaces)) {
                    if (n.escape_whitespaces) try out.appendSlice(a, "\u{2581}") else try out.append(a, ' ');
                }
                previous_space = true;
            }
            i += d.len;
        }
        if (n.remove_extra_whitespaces and previous_space) {
            const space = if (n.escape_whitespaces) "\u{2581}" else " ";
            if (out.items.len >= space.len and std.mem.endsWith(u8, out.items, space)) out.shrinkRetainingCapacity(out.items.len - space.len);
        }
        if (n.add_dummy_prefix and out.items.len > 0) try out.insertSlice(a, 0, if (n.escape_whitespaces) "\u{2581}" else " ");
        return out.toOwnedSlice(a);
    }
};
