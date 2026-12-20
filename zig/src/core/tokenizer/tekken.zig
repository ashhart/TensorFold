//! Mistral Tekken v15 tokenizer (`tekken.json`): 1000 special tokens (IDs 0..999) + 261,144 byte-BPE tokens (IDs
const std = @import("std");
const unicode = @import("unicode.zig");
const Allocator = std.mem.Allocator;

const Cat = unicode.Category;

fn inCats(cp: u21, mask: u32) bool {
    return unicode.bit(unicode.category(cp)) & mask != 0;
}

const upper_mask = unicode.bit(Cat.Lu) | unicode.bit(Cat.Lt) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;
const lower_mask = unicode.bit(Cat.Ll) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;

fn upperish(cp: u21) bool {
    return inCats(cp, upper_mask);
}

fn lowerish(cp: u21) bool {
    return inCats(cp, lower_mask);
}

fn isNumber(cp: u21) bool {
    return inCats(cp, unicode.number);
}

/// [^\r\n\p{L}\p{N}]
fn lead(cp: u21) bool {
    return cp != '\r' and cp != '\n' and !inCats(cp, unicode.letter | unicode.number);
}

/// [^\s\p{L}\p{N}]
fn punct(cp: u21) bool {
    return !unicode.isSpace(cp) and !inCats(cp, unicode.letter | unicode.number);
}

fn isCrLfSlash(cp: u21) bool {
    return cp == '\r' or cp == '\n' or cp == '/';
}

const Text = struct {
    s: []const u8,

    fn at(t: Text, i: usize) ?struct { cp: u21, len: usize } {
        if (i >= t.s.len) return null;
        const r = unicode.scan(t.s, i);
        return .{ .cp = r.cp orelse 0xFFFD, .len = r.len };
    }

    fn run(t: Text, i: usize, comptime f: fn (u21) bool) usize {
        var j = i;
        while (t.at(j)) |c| {
            if (!f(c.cp)) break;
            j += c.len;
        }
        return j;
    }

    fn is(t: Text, i: usize, comptime f: fn (u21) bool) ?usize {
        const c = t.at(i) orelse return null;
        return if (f(c.cp)) i + c.len else null;
    }
};

/// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
fn upperThenLower(t: Text, j: usize) ?usize {
    var p = j;
    var last_both: ?usize = null;
    while (t.at(p)) |c| {
        if (!upperish(c.cp)) break;
        if (lowerish(c.cp)) last_both = p + c.len;
        p += c.len;
    }
    if (t.is(p, lowerish) != null) return t.run(p, lowerish);
    return last_both;
}

/// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
fn upperRun(t: Text, j: usize) ?usize {
    const e = t.run(j, upperish);
    return if (e == j) null else t.run(e, lowerish);
}

/// Exact Tekken v15 regex piece boundary at byte offset `i`
pub fn nextPiece(s: []const u8, i: usize) ?usize {
    const t = Text{ .s = s };
    const c = t.at(i) orelse return null;

    // Alt 1 & Alt 2: optional lead + word
    inline for (.{ upperThenLower, upperRun }) |word| {
        if (lead(c.cp)) if (word(t, i + c.len)) |e| return e;
        if (word(t, i)) |e| return e;
    }

    // Alt 3 & Alt 4: right-to-left 3-digit grouping \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
    if (isNumber(c.cp)) {
        var cnt: usize = 0;
        var p = i;
        while (t.at(p)) |nc| {
            if (!isNumber(nc.cp)) break;
            cnt += 1;
            p += nc.len;
        }
        const take: usize = if (cnt % 3 == 0) 3 else (cnt % 3);
        var e = i;
        for (0..take) |_| {
            const nc = t.at(e).?;
            e += nc.len;
        }
        return e;
    }

    // Alt 5: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    {
        const p0 = if (c.cp == ' ') i + c.len else i;
        const p1 = t.run(p0, punct);
        if (p1 > p0) return t.run(p1, isCrLfSlash);
    }

    // Alt 6, 7, 8: `\s*[\r\n]+|\s+(?!\S)|\s+`
    if (unicode.isSpace(c.cp)) {
        var p = i;
        var last_nl: ?usize = null;
        var prev_space: usize = i;
        var count: usize = 0;
        while (t.at(p)) |sc| {
            if (!unicode.isSpace(sc.cp)) break;
            prev_space = p;
            p += sc.len;
            count += 1;
            if (sc.cp == '\r' or sc.cp == '\n') last_nl = p;
        }
        if (last_nl) |nl| return nl; // Alt 6: \s*[\r\n]+
        if (p < s.len and count > 1) return prev_space; // Alt 7: \s+(?!\S)
        return p; // Alt 7 at EOF or Alt 8: \s+
    }

    return i + c.len;
}

pub const Special = struct {
    rank: u32,
    str: []const u8,
    is_control: bool,
};

pub const Tekken = struct {
    arena: std.heap.ArenaAllocator,
    num_special: u32,
    vocab_size: u32,
    /// ID `num_special + rank` -> raw token bytes.
    vocab_bytes: [][]const u8,
    /// Raw token bytes -> BPE rank (`0 .. vocab_bytes.len - 1`).
    ranks: std.StringHashMapUnmanaged(u32),
    /// ID `0 .. num_special - 1` -> special token string & control flag.
    specials: []Special,
    /// Named (non-`<SPECIAL_*>`) specials sorted longest-first for greedy matching.
    named_specials: []Special,
    special_lookup: std.StringHashMapUnmanaged(u32),
    digest: [32]u8,

    pub fn load(gpa: Allocator, io: std.Io, path: []const u8) !Tekken {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(128 * 1024 * 1024));
        defer gpa.free(raw);
        return parse(gpa, raw);
    }

    const max_tokens: u32 = 1 << 24;

    pub fn parse(gpa: Allocator, raw: []const u8) !Tekken {
        const depth = @import("json_depth.zig");
        if (depth.deeperThan(raw, depth.max_depth)) return error.InvalidTekken;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(raw, &digest, .{});

        var num_special: u32 = 1000;
        var vocab_size: u32 = 262144;
        var vocab_list: std.ArrayList(struct { rank: u32, bytes: []const u8 }) = .empty;
        defer vocab_list.deinit(gpa);
        var special_list: std.ArrayList(Special) = .empty;
        defer special_list.deinit(gpa);

        var scanner = std.json.Scanner.initCompleteInput(gpa, raw);
        defer scanner.deinit();

        if (try scanner.next() != .object_begin) return error.InvalidTekken;
        while (true) {
            const tok = try scanner.next();
            if (tok == .object_end) break;
            if (tok != .string) return error.InvalidTekken;
            const key = tok.string;
            if (std.mem.eql(u8, key, "config")) {
                if (try scanner.next() != .object_begin) return error.InvalidTekken;
                while (true) {
                    const ck = try scanner.next();
                    if (ck == .object_end) break;
                    if (ck != .string) return error.InvalidTekken;
                    if (std.mem.eql(u8, ck.string, "default_num_special_tokens")) {
                        const v = try scanner.next();
                        if (v == .number) num_special = try std.fmt.parseInt(u32, v.number, 10);
                    } else if (std.mem.eql(u8, ck.string, "default_vocab_size")) {
                        const v = try scanner.next();
                        if (v == .number) vocab_size = try std.fmt.parseInt(u32, v.number, 10);
                    } else {
                        try scanner.skipValue();
                    }
                }
            } else if (std.mem.eql(u8, key, "special_tokens")) {
                if (try scanner.next() != .array_begin) return error.InvalidTekken;
                while (true) {
                    const peek = try scanner.peekNextTokenType();
                    if (peek == .array_end) {
                        _ = try scanner.next();
                        break;
                    }
                    if (try scanner.next() != .object_begin) return error.InvalidTekken;
                    var sp = Special{ .rank = 0, .str = "", .is_control = true };
                    while (true) {
                        const sk = try scanner.next();
                        if (sk == .object_end) break;
                        if (sk != .string) return error.InvalidTekken;
                        if (std.mem.eql(u8, sk.string, "rank")) {
                            const v = try scanner.next();
                            if (v == .number) sp.rank = try std.fmt.parseInt(u32, v.number, 10);
                        } else if (std.mem.eql(u8, sk.string, "token_str")) {
                            const v = try scanner.nextAlloc(a, .alloc_if_needed);
                            sp.str = switch (v) {
                                .string => |s| try a.dupe(u8, s),
                                .allocated_string => |s| s,
                                else => "",
                            };
                        } else if (std.mem.eql(u8, sk.string, "is_control")) {
                            const v = try scanner.next();
                            sp.is_control = (v == .true);
                        } else {
                            try scanner.skipValue();
                        }
                    }
                    try special_list.append(gpa, sp);
                }
            } else if (std.mem.eql(u8, key, "vocab")) {
                if (try scanner.next() != .array_begin) return error.InvalidTekken;
                try vocab_list.ensureTotalCapacity(gpa, @min(@as(usize, 261144), raw.len / 16 + 16));
                while (true) {
                    const peek = try scanner.peekNextTokenType();
                    if (peek == .array_end) {
                        _ = try scanner.next();
                        break;
                    }
                    if (try scanner.next() != .object_begin) return error.InvalidTekken;
                    var rank: u32 = 0;
                    var b64: []const u8 = "";
                    while (true) {
                        const vk = try scanner.next();
                        if (vk == .object_end) break;
                        if (vk != .string) return error.InvalidTekken;
                        if (std.mem.eql(u8, vk.string, "rank")) {
                            const v = try scanner.next();
                            if (v == .number) rank = try std.fmt.parseInt(u32, v.number, 10);
                        } else if (std.mem.eql(u8, vk.string, "token_bytes")) {
                            const v = try scanner.nextAlloc(a, .alloc_if_needed);
                            b64 = switch (v) {
                                .string => |s| s,
                                .allocated_string => |s| s,
                                else => return error.InvalidTekken,
                            };
                        } else {
                            try scanner.skipValue();
                        }
                    }
                    const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(b64);
                    const dst = try a.alloc(u8, dec_len);
                    try std.base64.standard.Decoder.decode(dst, b64);
                    try vocab_list.append(gpa, .{ .rank = rank, .bytes = dst });
                }
            } else {
                try scanner.skipValue();
            }
        }

        if (num_special > max_tokens or vocab_size > max_tokens or vocab_list.items.len > max_tokens) return error.InvalidTekken;
        const n_vocab: u32 = if (vocab_size > num_special) vocab_size - num_special else @intCast(vocab_list.items.len);
        const total_vocab = std.math.add(u32, num_special, n_vocab) catch return error.InvalidTekken;
        if (total_vocab > max_tokens) return error.InvalidTekken;
        const vocab_bytes = try a.alloc([]const u8, n_vocab);
        @memset(vocab_bytes, "");
        var ranks: std.StringHashMapUnmanaged(u32) = .empty;
        try ranks.ensureTotalCapacity(a, n_vocab);
        for (vocab_list.items) |it| {
            if (it.rank < n_vocab) {
                vocab_bytes[it.rank] = it.bytes;
                try ranks.put(a, it.bytes, it.rank);
            }
        }

        const specials = try a.alloc(Special, num_special);
        for (specials, 0..) |*s, idx| s.* = .{ .rank = @intCast(idx), .str = "", .is_control = true };
        var special_lookup: std.StringHashMapUnmanaged(u32) = .empty;
        var named_list: std.ArrayList(Special) = .empty;
        defer named_list.deinit(gpa);
        for (special_list.items) |sp| {
            if (sp.rank < num_special) {
                specials[sp.rank] = sp;
                if (sp.str.len > 0) {
                    try special_lookup.put(a, sp.str, sp.rank);
                    if (!std.mem.startsWith(u8, sp.str, "<SPECIAL_")) {
                        try named_list.append(gpa, sp);
                    }
                }
            }
        }
        // Sort named specials longest-first so `[TOOL_RESULTS]` matches before shorter prefixes.
        std.mem.sort(Special, named_list.items, {}, struct {
            fn less(_: void, lhs: Special, rhs: Special) bool {
                return lhs.str.len > rhs.str.len;
            }
        }.less);
        const named_specials = try a.dupe(Special, named_list.items);

        return .{
            .arena = arena,
            .num_special = num_special,
            .vocab_size = num_special + n_vocab,
            .vocab_bytes = vocab_bytes,
            .ranks = ranks,
            .specials = specials,
            .named_specials = named_specials,
            .special_lookup = special_lookup,
            .digest = digest,
        };
    }

    pub fn deinit(t: *Tekken) void {
        t.arena.deinit();
    }

    pub fn identity(t: *const Tekken) [32]u8 {
        return t.digest;
    }

    pub fn tokenId(t: *const Tekken, piece: []const u8) ?u32 {
        if (t.special_lookup.get(piece)) |id| return id;
        if (t.ranks.get(piece)) |rank| return t.num_special + rank;
        return null;
    }

    pub fn tokenBytes(t: *const Tekken, id: u32) ?[]const u8 {
        if (id < t.num_special) {
            const sp = t.specials[id];
            return if (sp.str.len > 0 and !sp.is_control) sp.str else null;
        }
        const rank = id - t.num_special;
        return if (rank < t.vocab_bytes.len) t.vocab_bytes[rank] else null;
    }

    /// Reply-visible bytes include the control markers rendered by the Mistral tool protocol.
    pub fn replyBytes(t: *const Tekken, id: u32) ?[]const u8 {
        if (t.tokenBytes(id)) |bytes| return bytes;
        if (id >= t.num_special) return null;
        const marker = t.specials[id].str;
        for ([_][]const u8{ "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]" }) |name| {
            if (std.mem.eql(u8, marker, name)) return marker;
        }
        return null;
    }

    pub fn grammarTokenizerJson(t: *const Tekken, a: Allocator) ![]u8 {
        return @import("tekken_grammar.zig").grammarTokenizerJson(t, a);
    }

    pub fn tokenString(t: *const Tekken, a: Allocator, id: u32) Allocator.Error![]u8 {
        if (id < t.num_special) return a.dupe(u8, t.specials[id].str);
        const rank = id - t.num_special;
        if (rank < t.vocab_bytes.len) return a.dupe(u8, t.vocab_bytes[rank]);
        return a.dupe(u8, "");
    }

    pub fn isSpecial(t: *const Tekken, id: u32) bool {
        return id < t.num_special and t.specials[id].is_control;
    }

    pub fn isAdded(t: *const Tekken, id: u32) bool {
        return id < t.num_special;
    }

    fn bpeMerge(t: *const Tekken, a: Allocator, piece: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
        if (piece.len == 0) return;
        if (t.ranks.get(piece)) |r| {
            try out.append(a, t.num_special + r);
            return;
        }
        if (piece.len == 1) {
            try out.append(a, t.num_special + piece[0]);
            return;
        }
        if (piece.len > 64) return t.bpeMergeHeap(a, piece, out);
        // Short words stay stack-only; pieces past 64 bytes use bpeMergeHeap to avoid O(N^2) shifts.
        const Part = struct { start: usize, rank: u32 };
        var stack_parts: [65]Part = undefined;
        const parts = stack_parts[0 .. piece.len + 1];

        const INF: u32 = std.math.maxInt(u32);
        var n: usize = piece.len;
        for (0..n) |i| {
            const pair_rank = if (i + 1 < n) (t.ranks.get(piece[i .. i + 2]) orelse INF) else INF;
            parts[i] = .{ .start = i, .rank = pair_rank };
        }
        parts[n] = .{ .start = piece.len, .rank = INF };

        while (n > 1) {
            var best_r: u32 = INF;
            var best_i: usize = 0;
            for (0..n - 1) |i| {
                if (parts[i].rank < best_r) {
                    best_r = parts[i].rank;
                    best_i = i;
                }
            }
            if (best_r == INF) break;

            // Merge best_i and best_i + 1 by deleting parts[best_i + 1].
            for (best_i + 1..n) |k| parts[k] = parts[k + 1];
            n -= 1;

            // Recompute pair ranks for best_i - 1 and best_i.
            if (best_i > 0) {
                const s0 = parts[best_i - 1].start;
                const e0 = parts[best_i + 1].start;
                parts[best_i - 1].rank = t.ranks.get(piece[s0..e0]) orelse INF;
            }
            if (best_i + 1 < n) {
                const s1 = parts[best_i].start;
                const e1 = parts[best_i + 2].start;
                parts[best_i].rank = t.ranks.get(piece[s1..e1]) orelse INF;
            } else {
                parts[best_i].rank = INF;
            }
        }

        for (0..n) |i| {
            const seg = piece[parts[i].start..parts[i + 1].start];
            const r = t.ranks.get(seg) orelse seg[0];
            try out.append(a, t.num_special + r);
        }
    }

    fn bpeMergeHeap(t: *const Tekken, a: Allocator, piece: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
        const Node = struct { end: usize, prev: usize, next: usize, alive: bool = true };
        const Cand = struct { rank: u32, left: usize, right: usize, end: usize };
        const Cmp = struct {
            fn order(_: void, x: Cand, y: Cand) std.math.Order {
                return if (x.rank != y.rank) std.math.order(x.rank, y.rank) else std.math.order(x.left, y.left);
            }
        };
        const none = std.math.maxInt(usize);
        const nodes = try a.alloc(Node, piece.len);
        defer a.free(nodes);
        for (nodes, 0..) |*nd, i| nd.* = .{ .end = i + 1, .prev = if (i == 0) none else i - 1, .next = if (i + 1 < piece.len) i + 1 else none };
        var queue: std.PriorityQueue(Cand, void, Cmp.order) = .empty;
        defer queue.deinit(a);
        for (0..piece.len - 1) |i| if (t.ranks.get(piece[i .. i + 2])) |r| try queue.push(a, .{ .rank = r, .left = i, .right = i + 1, .end = i + 2 });
        while (queue.pop()) |top| {
            if (!nodes[top.left].alive or nodes[top.left].next != top.right or nodes[top.right].end != top.end) continue;
            const next_idx = nodes[top.right].next;
            nodes[top.left].end = top.end;
            nodes[top.left].next = next_idx;
            nodes[top.right].alive = false;
            if (next_idx != none) nodes[next_idx].prev = top.left;
            const prev_idx = nodes[top.left].prev;
            if (prev_idx != none) if (t.ranks.get(piece[prev_idx..top.end])) |r| try queue.push(a, .{ .rank = r, .left = prev_idx, .right = top.left, .end = top.end });
            if (next_idx != none) {
                const merged_end = nodes[next_idx].end;
                if (t.ranks.get(piece[top.left..merged_end])) |r| try queue.push(a, .{ .rank = r, .left = top.left, .right = next_idx, .end = merged_end });
            }
        }
        var cur: usize = 0;
        while (cur != none) : (cur = nodes[cur].next) {
            const seg = piece[cur..nodes[cur].end];
            const r = t.ranks.get(seg) orelse seg[0];
            try out.append(a, t.num_special + r);
        }
    }

    fn encodePlain(t: *const Tekken, a: Allocator, text: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
        var i: usize = 0;
        while (i < text.len) {
            const end = nextPiece(text, i) orelse break;
            try t.bpeMerge(a, text[i..end], out);
            i = end;
        }
    }

    pub fn encodeAlloc(t: *const Tekken, a: Allocator, text: []const u8, allow_special: bool) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        if (!allow_special or t.named_specials.len == 0) {
            try t.encodePlain(a, text, &out);
            return out.toOwnedSlice(a);
        }
        var pos: usize = 0;
        var scan: usize = 0;
        while (scan < text.len) {
            const b = text[scan];
            if (b == '[' or b == '<') {
                var matched: ?Special = null;
                for (t.named_specials) |sp| {
                    if (std.mem.startsWith(u8, text[scan..], sp.str)) {
                        matched = sp;
                        break;
                    }
                }
                if (matched) |sp| {
                    if (scan > pos) try t.encodePlain(a, text[pos..scan], &out);
                    try out.append(a, sp.rank);
                    scan += sp.str.len;
                    pos = scan;
                    continue;
                }
            }
            scan += 1;
        }
        if (pos < text.len) try t.encodePlain(a, text[pos..], &out);
        return out.toOwnedSlice(a);
    }

    pub fn decodeAlloc(t: *const Tekken, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (ids) |id| {
            if (t.tokenBytes(id)) |bytes| try out.appendSlice(a, bytes);
        }
        return out.toOwnedSlice(a);
    }
};

test "Tekken v15 exact regex splitting including RTL 3-digit grouping" {
    const cases = [_]struct { in: []const u8, want: []const []const u8 }{
        .{ .in = "The capital of France is", .want = &.{ "The", " capital", " of", " France", " is" } },
        .{ .in = "Numbers: 1, 12, 123, 1234, 12345, 123456, 1234567, 3.14159", .want = &.{
            "Numbers", ":",   " ", "1", ",",   " ",   "12", ",", " ", "123", ",",   " ", "1", "234", ",", " ",
            "12",      "345", ",", " ", "123", "456", ",",  " ", "1", "234", "567", ",", " ", "3",   ".", "14",
            "159",
        } },
        .{ .in = "def fib(n: int) -> int:\n    return n\n", .want = &.{
            "def", " fib", "(n", ":", " int", ")", " ->", " int", ":\n", "   ", " return", " n", "\n",
        } },
        .{ .in = "Hello   world!\n\n  foo/bar\r\n   日本語テスト 🚀 café naïve", .want = &.{
            "Hello", "  ", " world", "!\n\n", " ", " foo", "/bar", "\r\n", "  ",
            " 日本語テスト",
            " 🚀",
            " café",
            " naïve",
        } },
        .{ .in = "{\"reasoning_effort\":\"high\"}", .want = &.{ "{\"", "reasoning", "_effort", "\":\"", "high", "\"}" } },
    };
    for (cases) |c| {
        var idx: usize = 0;
        var pos: usize = 0;
        while (pos < c.in.len) : (idx += 1) {
            const end = nextPiece(c.in, pos).?;
            try std.testing.expect(idx < c.want.len);
            try std.testing.expectEqualStrings(c.want[idx], c.in[pos..end]);
            pos = end;
        }
        try std.testing.expectEqual(c.want.len, idx);
    }
}

test {
    _ = @import("tekken_grammar.zig");
}
