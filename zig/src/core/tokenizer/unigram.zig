//! SentencePiece Unigram: the best path in f64 through a byte trie of scored pieces, with unknown and byte fallback.
const std = @import("std");
const unicode = @import("unicode.zig");
const Allocator = std.mem.Allocator;

pub const Error = error{ InvalidTokenizer, UnknownTokenMissing } || Allocator.Error;

/// The penalty tokenizers and SentencePiece subtract from the lowest score for an unknown character.
const unk_penalty = 10.0;

pub const Options = struct {
    unk_id: ?u32 = null,
    byte_fallback: bool = false,
    fuse_unk: bool = false,
    byte_ids: [256]?u32 = @splat(null),
};

/// A byte trie over the matchable pieces; a terminal node holds the piece's vocabulary id.
const Trie = struct {
    edges: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    ends: std.ArrayListUnmanaged(?u32) = .empty,

    fn insert(t: *Trie, a: Allocator, s: []const u8, id: u32) Allocator.Error!void {
        if (s.len == 0) return;
        if (t.ends.items.len == 0) try t.ends.append(a, null);
        var node: u32 = 0;
        for (s) |b| {
            const gop = try t.edges.getOrPut(a, @as(u64, node) << 8 | b);
            if (!gop.found_existing) {
                try t.ends.append(a, null);
                gop.value_ptr.* = @intCast(t.ends.items.len - 1);
            }
            node = gop.value_ptr.*;
        }
        if (t.ends.items[node] == null) t.ends.items[node] = id;
    }

    fn deinit(t: *Trie, a: Allocator) void {
        t.edges.deinit(a);
        t.ends.deinit(a);
        t.* = .{};
    }

    /// The child of `node` on `b`, null when no piece continues with that byte.
    fn child(t: *const Trie, node: u32, b: u8) ?u32 {
        return t.edges.get(@as(u64, node) << 8 | b);
    }

    /// The piece id a node completes, null when no piece ends there.
    fn endId(t: *const Trie, node: u32) ?u32 {
        return t.ends.items[node];
    }
};

/// `byteOf` reads a byte-fallback piece such as "<0xE4>"; null for any other piece.
pub fn byteOf(piece: []const u8) ?u8 {
    if (piece.len != 6 or !std.mem.startsWith(u8, piece, "<0x") or piece[5] != '>') return null;
    return std.fmt.parseInt(u8, piece[3..5], 16) catch null;
}

/// Fills a line's byte-fallback slots from the vocabulary's "<0xNN>" pieces.
pub fn byteIds(vocab: *const std.StringHashMap(u32)) [256]?u32 {
    var ids: [256]?u32 = @splat(null);
    var name: [6]u8 = undefined;
    for (&ids, 0..) |*slot, b| {
        _ = std.fmt.bufPrint(&name, "<0x{X:0>2}>", .{b}) catch unreachable;
        slot.* = vocab.get(&name);
    }
    return ids;
}

pub const Unigram = struct {
    /// Piece ids are indices: scores, pieces and ids all line up.
    pieces: []const []const u8,
    scores: []const f64,
    trie: Trie,
    unk_id: ?u32,
    unk_score: f64,
    byte_ids: [256]?u32,
    byte_fallback: bool,
    fuse_unk: bool,

    /// `match[id]` is false for special, control and byte pieces, which no text may spell.
    pub fn create(a: Allocator, pieces: []const []const u8, scores: []const f64, match: []const bool, opts: Options) Error!Unigram {
        if (pieces.len == 0 or pieces.len != scores.len or pieces.len != match.len) return error.InvalidTokenizer;
        if (opts.unk_id) |id| {
            if (@as(usize, id) >= pieces.len) return error.InvalidTokenizer;
        }
        for (scores) |score| if (!std.math.isFinite(score)) return error.InvalidTokenizer;
        const owned_pieces = try a.dupe([]const u8, pieces);
        errdefer a.free(owned_pieces);
        const owned_scores = try a.dupe(f64, scores);
        errdefer a.free(owned_scores);
        var u = Unigram{
            .pieces = owned_pieces,
            .scores = owned_scores,
            .trie = .{},
            .unk_id = opts.unk_id,
            .unk_score = 0,
            .byte_ids = opts.byte_ids,
            .byte_fallback = opts.byte_fallback,
            .fuse_unk = opts.fuse_unk,
        };
        errdefer u.trie.deinit(a);
        var lowest = u.scores[0];
        for (u.scores) |score| lowest = @min(lowest, score);
        u.unk_score = lowest - unk_penalty;
        for (u.pieces, 0..) |piece, id| if (match[id]) try u.trie.insert(a, piece, @intCast(id));
        return u;
    }

    pub fn deinit(u: *Unigram, a: Allocator) void {
        a.free(u.pieces);
        a.free(u.scores);
        u.trie.deinit(a);
        u.* = undefined;
    }

    const Node = struct { start: usize = 0, id: u32 = invalid, unknown: bool = false };
    const invalid = std.math.maxInt(u32);
    const minus_inf = -std.math.inf(f64);

    /// Appends the best path's ids to `out`. A tie keeps the longest piece.
    pub fn encode(u: *const Unigram, a: Allocator, text: []const u8, out: *std.ArrayList(u32)) Error!void {
        if (text.len == 0) return;
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidTokenizer;
        const best = try a.alloc(f64, text.len + 1);
        defer a.free(best);
        const from = try a.alloc(Node, text.len + 1);
        defer a.free(from);
        @memset(best, minus_inf);
        for (from) |*node| node.* = .{};
        best[0] = 0;
        var next: usize = 0;
        for (0..text.len) |start| {
            if (start != next) continue; // a byte inside a character is not a lattice position
            const cp_len = unicode.decodeAt(text, start).len;
            next = start + cp_len;
            if (best[start] == minus_inf) continue;
            var node: u32 = 0;
            var single = false;
            var end = start;
            while (end < text.len) : (end += 1) {
                node = u.trie.child(node, text[end]) orelse break;
                const id = u.trie.endId(node) orelse continue;
                const at = end + 1;
                if (at - start == cp_len) single = true;
                const score = best[start] + u.scores[id];
                if (score > best[at]) {
                    best[at] = score;
                    from[at] = .{ .start = start, .id = id };
                }
            }
            if (single) continue;
            // One unknown edge per uncovered character, never a zero-cost byte edge: those would tie whole pieces.
            const at = start + cp_len;
            const score = best[start] + u.unk_score;
            if (score > best[at]) {
                best[at] = score;
                from[at] = .{ .start = start, .unknown = true };
            }
        }
        if (best[text.len] == minus_inf) return error.InvalidTokenizer;
        const mark = out.items.len;
        var at = text.len;
        while (at > 0) {
            const step = from[at];
            if (step.start >= at) {
                out.shrinkRetainingCapacity(mark);
                return error.InvalidTokenizer;
            }
            if (!step.unknown) {
                try out.append(a, step.id);
                at = step.start;
                continue;
            }
            const span = text[step.start..at];
            if (u.byte_fallback and u.hasBytes(span)) {
                var i = span.len;
                while (i > 0) {
                    i -= 1;
                    try out.append(a, u.byte_ids[span[i]].?);
                }
            } else if (u.unk_id) |id| {
                const fuse = u.fuse_unk and !u.byte_fallback;
                if (!(fuse and out.items.len > mark and out.items[out.items.len - 1] == id)) try out.append(a, id);
            } else {
                out.shrinkRetainingCapacity(mark);
                return error.UnknownTokenMissing;
            }
            at = step.start;
        }
        std.mem.reverse(u32, out.items[mark..]);
    }

    fn hasBytes(u: *const Unigram, s: []const u8) bool {
        for (s) |b| if (u.byte_ids[b] == null) return false;
        return true;
    }

    pub const Decode = struct { strip_leading_space: bool = true };

    /// Appends `ids` as text: Metaspace's U+2581 becomes a space, and byte runs are decoded with U+FFFD.
    pub fn decode(u: *const Unigram, a: Allocator, ids: []const u32, out: *std.ArrayList(u8), opts: Decode) Error!void {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(a);
        var first = true;
        for (ids) |id| {
            const piece = if (id < u.pieces.len) u.pieces[id] else continue;
            if (byteOf(piece)) |b| {
                try bytes.append(a, b);
                continue;
            }
            if (bytes.items.len > 0) {
                try unicode.appendLossy(out, a, bytes.items);
                bytes.clearRetainingCapacity();
                first = false;
            }
            var i: usize = 0;
            while (i < piece.len) {
                const d = unicode.decodeAt(piece, i);
                if (d.cp != 0x2581) try out.appendSlice(a, piece[i..][0..d.len]) else if (!(first and opts.strip_leading_space)) try out.append(a, ' ');
                first = false;
                i += d.len;
            }
        }
        if (bytes.items.len > 0) try unicode.appendLossy(out, a, bytes.items);
    }
};
