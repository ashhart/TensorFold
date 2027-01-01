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

/// Compact static CSR byte trie with a 256-entry root jump table; terminal nodes hold their vocabulary id.
const Trie = struct {
    const no_node = std.math.maxInt(u32);
    const no_id = std.math.maxInt(u32);
    const linear_limit = 16;

    const WideEdges = struct {
        masks: [4]u64 = @splat(0),
        starts: [4]u32 = undefined,

        fn init(bytes: []const u8, base: u32) WideEdges {
            var edges: WideEdges = .{};
            for (bytes) |b| edges.masks[b >> 6] |= bitFor(b);
            var at = base;
            for (&edges.starts, edges.masks) |*start, mask| {
                start.* = at;
                at += @popCount(mask);
            }
            return edges;
        }

        inline fn child(edges: *const WideEdges, b: u8) ?u32 {
            const group = b >> 6;
            const mask = edges.masks[group];
            const bit = bitFor(b);
            return if (mask & bit == 0) null else edges.starts[group] + @popCount(mask & (bit - 1));
        }

        inline fn bitFor(b: u8) u64 {
            return @as(u64, 1) << @as(u6, @truncate(b));
        }
    };

    const Entry = struct {
        end_id: u32 = no_id,
        edge_start: u32 = 0,
        edge_len: u16 = 0,
    };

    root: [256]u32 = @splat(no_node),
    root_count: u32 = 0,
    nodes: []Entry = &.{},
    edge_bytes: []u8 = &.{},
    wide_edges: []WideEdges = &.{},

    fn build(a: Allocator, pieces: []const []const u8, match: []const bool) Allocator.Error!Trie {
        var count: usize = 0;
        for (pieces, match) |piece, ok| {
            if (ok and piece.len > 0) count += 1;
        }
        if (count == 0) return .{};

        const order = try a.alloc(u32, count);
        defer a.free(order);
        var k: usize = 0;
        for (pieces, match, 0..) |piece, ok, id| {
            if (ok and piece.len > 0) {
                order[k] = @intCast(id);
                k += 1;
            }
        }
        std.mem.sort(u32, order, pieces, struct {
            fn less(ps: []const []const u8, lhs: u32, rhs: u32) bool {
                const ord = std.mem.order(u8, ps[lhs], ps[rhs]);
                return if (ord != .eq) ord == .lt else lhs < rhs;
            }
        }.less);

        const Range = struct { node: u32, lo: u32, hi: u32 };
        var nodes: std.ArrayListUnmanaged(Entry) = .empty;
        errdefer nodes.deinit(a);
        try nodes.ensureTotalCapacity(a, count);
        var edge_bytes: std.ArrayListUnmanaged(u8) = .empty;
        errdefer edge_bytes.deinit(a);
        try edge_bytes.ensureTotalCapacity(a, count);
        var wide_edges: std.ArrayList(WideEdges) = .empty;
        errdefer wide_edges.deinit(a);

        var curr: std.ArrayListUnmanaged(Range) = .empty;
        defer curr.deinit(a);
        var next: std.ArrayListUnmanaged(Range) = .empty;
        defer next.deinit(a);

        var root: [256]u32 = @splat(no_node);
        var i: u32 = 0;
        while (i < order.len) {
            const b = pieces[order[i]][0];
            const sub_lo = i;
            i += 1;
            while (i < order.len and pieces[order[i]][0] == b) : (i += 1) {}
            const child_idx: u32 = @intCast(nodes.items.len);
            try nodes.append(a, .{});
            root[b] = child_idx;
            try curr.append(a, .{ .node = child_idx, .lo = sub_lo, .hi = i });
        }
        const root_count: u32 = @intCast(nodes.items.len);

        var depth: usize = 1;
        while (curr.items.len > 0) : (depth += 1) {
            next.clearRetainingCapacity();
            for (curr.items) |r| {
                var cur = r.lo;
                var end_id: u32 = no_id;
                while (cur < r.hi and pieces[order[cur]].len == depth) : (cur += 1) {
                    if (end_id == no_id) end_id = order[cur];
                }
                const edge_start: u32 = @intCast(edge_bytes.items.len);
                var edge_len: u16 = 0;
                while (cur < r.hi) {
                    const b = pieces[order[cur]][depth];
                    const sub_lo = cur;
                    cur += 1;
                    while (cur < r.hi and pieces[order[cur]][depth] == b) : (cur += 1) {}
                    const child_idx: u32 = @intCast(nodes.items.len);
                    try nodes.append(a, .{});
                    try edge_bytes.append(a, b);
                    try next.append(a, .{ .node = child_idx, .lo = sub_lo, .hi = cur });
                    edge_len += 1;
                }
                const start = if (edge_len > linear_limit) blk: {
                    const index: u32 = @intCast(wide_edges.items.len);
                    try wide_edges.append(a, .init(edge_bytes.items[edge_start..], root_count + edge_start));
                    break :blk index;
                } else edge_start;
                nodes.items[r.node] = .{ .end_id = end_id, .edge_start = start, .edge_len = edge_len };
            }
            std.mem.swap(std.ArrayListUnmanaged(Range), &curr, &next);
        }

        const owned_nodes = try nodes.toOwnedSlice(a);
        errdefer a.free(owned_nodes);
        // Trailing padding lets `child` load a 16-byte SIMD vector from any non-empty edge slice safely.
        if (edge_bytes.items.len > 0) try edge_bytes.appendNTimes(a, 0, linear_limit);
        const owned_bytes = try edge_bytes.toOwnedSlice(a);
        errdefer a.free(owned_bytes);
        return .{
            .root = root,
            .root_count = root_count,
            .nodes = owned_nodes,
            .edge_bytes = owned_bytes,
            .wide_edges = try wide_edges.toOwnedSlice(a),
        };
    }

    fn deinit(t: *Trie, a: Allocator) void {
        a.free(t.nodes);
        a.free(t.edge_bytes);
        a.free(t.wide_edges);
        t.* = .{};
    }

    /// The child of `node` on `b`, null when no piece continues with that byte.
    inline fn child(t: *const Trie, node: u32, b: u8) ?u32 {
        const entry = t.nodes[node];
        const len: usize = entry.edge_len;
        if (len == 0) return null;
        const start = entry.edge_start;
        if (len > linear_limit) return t.wide_edges[start].child(b);
        const base = t.root_count + start;
        if (len == 1) return if (t.edge_bytes[start] == b) base else null;
        const Vec = @Vector(16, u8);
        const chunk: Vec = t.edge_bytes[start..][0..16].*;
        const target: Vec = @splat(b);
        const valid: u16 = @truncate((@as(u32, 1) << @as(u5, @intCast(len))) - 1);
        const mask: u16 = @as(u16, @bitCast(chunk == target)) & valid;
        return if (mask != 0) base + @as(u32, @ctz(mask)) else null;
    }

    /// The piece id a node completes, null when no piece ends there.
    inline fn endId(t: *const Trie, node: u32) ?u32 {
        const id = t.nodes[node].end_id;
        return if (id == no_id) null else id;
    }
};

test "wide Unigram trie edges agree with a byte-indexed oracle" {
    const a = std.testing.allocator;
    var spellings: [512][2]u8 = undefined;
    var pieces: [512][]const u8 = undefined;
    var match: [512]bool = undefined;
    for (0..2) |root| {
        for (0..256) |b| {
            const id = root * 256 + (255 - b);
            spellings[id] = .{ @intCast(root + 'a'), @intCast(b) };
            pieces[id] = &spellings[id];
            match[id] = b % (root + 3) != 1;
        }
    }
    var trie = try Trie.build(a, &pieces, &match);
    defer trie.deinit(a);
    for (0..2) |root| {
        const parent = trie.root[root + 'a'];
        for (0..256) |b| {
            const id = root * 256 + (255 - b);
            const got = if (trie.child(parent, @intCast(b))) |node| trie.endId(node) else null;
            try std.testing.expectEqual(if (match[id]) @as(?u32, @intCast(id)) else null, got);
        }
    }
}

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
        u.trie = try Trie.build(a, u.pieces, match);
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
        const stack_cap = 512;
        var stack_best: [stack_cap + 1]f64 = undefined;
        var stack_from: [stack_cap + 1]Node = undefined;
        const heap = text.len > stack_cap;
        const best = if (heap) try a.alloc(f64, text.len + 1) else stack_best[0 .. text.len + 1];
        defer if (heap) a.free(best);
        const from = if (heap) try a.alloc(Node, text.len + 1) else stack_from[0 .. text.len + 1];
        defer if (heap) a.free(from);
        @memset(best, minus_inf);
        from[0] = .{};
        best[0] = 0;
        var start: usize = 0;
        while (start < text.len) {
            const first_byte = text[start];
            const cp_len: usize = if (first_byte < 0x80) 1 else (std.unicode.utf8ByteSequenceLength(first_byte) catch unreachable);
            const next_start = start + cp_len;
            defer start = next_start;
            if (best[start] == minus_inf) continue;
            var single = false;
            var node = u.trie.root[first_byte];
            if (node != Trie.no_node) {
                var end = start;
                while (true) {
                    if (u.trie.endId(node)) |id| {
                        const at = end + 1;
                        if (at - start == cp_len) single = true;
                        const score = best[start] + u.scores[id];
                        if (score > best[at]) {
                            best[at] = score;
                            from[at] = .{ .start = start, .id = id };
                        }
                    }
                    end += 1;
                    if (end >= text.len) break;
                    node = u.trie.child(node, text[end]) orelse break;
                }
            }
            if (single) continue;
            // One unknown edge per uncovered character, never a zero-cost byte edge: those would tie whole pieces.
            const at = next_start;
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
        const metaspace = "\xe2\x96\x81";
        var upper: usize = 0;
        for (ids) |id| {
            if (id < u.pieces.len) upper = std.math.add(usize, upper, u.pieces[id].len) catch return error.OutOfMemory;
        }
        if (upper > 0) try out.ensureUnusedCapacity(a, upper);
        var byte_stack: [64]u8 = undefined;
        var byte_len: usize = 0;
        var byte_heap: std.ArrayList(u8) = .empty;
        defer byte_heap.deinit(a);
        var first = true;
        for (ids) |id| {
            const piece = if (id < u.pieces.len) u.pieces[id] else continue;
            if (byteOf(piece)) |b| {
                if (byte_heap.items.len == 0 and byte_len < byte_stack.len) {
                    byte_stack[byte_len] = b;
                    byte_len += 1;
                } else {
                    if (byte_heap.items.len == 0) {
                        try byte_heap.ensureTotalCapacity(a, byte_stack.len * 2);
                        byte_heap.appendSliceAssumeCapacity(byte_stack[0..byte_len]);
                        byte_len = 0;
                    }
                    try byte_heap.append(a, b);
                }
                continue;
            }
            const pending = if (byte_heap.items.len > 0) byte_heap.items else byte_stack[0..byte_len];
            if (pending.len > 0) {
                try unicode.appendLossy(out, a, pending);
                byte_len = 0;
                byte_heap.clearRetainingCapacity();
                first = false;
            }
            var i: usize = 0;
            while (i < piece.len) {
                const hit = std.mem.indexOfPos(u8, piece, i, metaspace) orelse piece.len;
                if (hit > i) {
                    try out.appendSlice(a, piece[i..hit]);
                    first = false;
                }
                if (hit == piece.len) break;
                if (!(first and opts.strip_leading_space)) try out.append(a, ' ');
                first = false;
                i = hit + metaspace.len;
            }
        }
        const tail = if (byte_heap.items.len > 0) byte_heap.items else byte_stack[0..byte_len];
        if (tail.len > 0) try unicode.appendLossy(out, a, tail);
    }
};

test "unigram: SIMD trie child matches scalar across len 1..16 and decode avoids scratch allocs" {
    const a = std.testing.allocator;
    // Test SIMD child lookup for every linear edge count 1..16.
    for (1..Trie.linear_limit + 1) |deg| {
        var spellings: [16][2]u8 = undefined;
        var pieces: [16][]const u8 = undefined;
        var match: [16]bool = @splat(true);
        for (0..deg) |k| {
            spellings[k] = .{ 'x', @intCast(10 + k * 7) };
            pieces[k] = &spellings[k];
        }
        var trie = try Trie.build(a, pieces[0..deg], match[0..deg]);
        defer trie.deinit(a);
        const parent = trie.root['x'];
        for (0..256) |b| {
            const want: ?u32 = blk: {
                for (0..deg) |k| if (10 + k * 7 == b) break :blk @intCast(k);
                break :blk null;
            };
            const got = if (trie.child(parent, @intCast(b))) |node| trie.endId(node) else null;
            try std.testing.expectEqual(want, got);
        }
    }
    // Decode uses zero heap allocations into pre-sized out for <=64-byte byte-fallback runs and matches spill >64.
    const pieces = [_][]const u8{ "\xe2\x96\x81hello", "\xe2\x96\x81world", "<0xE2>", "<0x82>", "<0xAC>", "<0x41>" };
    const scores = [_]f64{ -1.0, -1.0, -2.0, -2.0, -2.0, -2.0 };
    const match = [_]bool{ true, true, false, false, false, false };
    var u = try Unigram.create(a, &pieces, &scores, &match, .{});
    defer u.deinit(a);
    var out_buf: [64]u8 = undefined;
    var out: std.ArrayList(u8) = .initBuffer(&out_buf);
    var zero_alloc = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try u.decode(zero_alloc.allocator(), &.{ 0, 1, 2, 3, 4 }, &out, .{ .strip_leading_space = true });
    try std.testing.expectEqual(@as(usize, 0), zero_alloc.allocations);
    try std.testing.expectEqualStrings("hello world\u{20ac}", out.items);

    var spill_ids: [70]u32 = @splat(5);
    var spill_out: std.ArrayList(u8) = .empty;
    defer spill_out.deinit(a);
    try u.decode(a, &spill_ids, &spill_out, .{});
    try std.testing.expectEqual(@as(usize, 70), spill_out.items.len);
    for (spill_out.items) |ch| try std.testing.expectEqual(@as(u8, 'A'), ch);
}
