//! Kimi's tiktoken tokenizer: tiktoken.model's byte ranks, Kimi's split pattern by hand, specials matched anywhere.
const std = @import("std");
const unicode = @import("unicode.zig");
const Allocator = std.mem.Allocator;

/// Script=Han ranges (Unicode 17), for the pattern's \p{Han}.
const han = [_][2]u21{
    .{ 0x2E80, 0x2E99 },   .{ 0x2E9B, 0x2EF3 },   .{ 0x2F00, 0x2FD5 },   .{ 0x3005, 0x3005 },   .{ 0x3007, 0x3007 },
    .{ 0x3021, 0x3029 },   .{ 0x3038, 0x303B },   .{ 0x3400, 0x4DBF },   .{ 0x4E00, 0x9FFF },   .{ 0xF900, 0xFA6D },
    .{ 0xFA70, 0xFAD9 },   .{ 0x16FE2, 0x16FE3 }, .{ 0x16FF0, 0x16FF6 }, .{ 0x20000, 0x2A6DF }, .{ 0x2A700, 0x2B81D },
    .{ 0x2B820, 0x2CEAD }, .{ 0x2CEB0, 0x2EBE0 }, .{ 0x2EBF0, 0x2EE5D }, .{ 0x2F800, 0x2FA1D }, .{ 0x30000, 0x3134A },
    .{ 0x31350, 0x33479 },
};

fn isHan(cp: u21) bool {
    if (cp < han[0][0]) return false;
    for (han) |r| if (cp >= r[0] and cp <= r[1]) return true;
    return false;
}

const Cat = unicode.Category;

fn inCats(cp: u21, mask: u32) bool {
    return unicode.bit(unicode.category(cp)) & mask != 0;
}

const upper_mask = unicode.bit(Cat.Lu) | unicode.bit(Cat.Lt) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;
const lower_mask = unicode.bit(Cat.Ll) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;

inline fn isAsciiAlphaNum(cp: u21) bool {
    return (cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z') or (cp >= '0' and cp <= '9');
}

/// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]
fn upperish(cp: u21) bool {
    if (cp < 0x80) return cp >= 'A' and cp <= 'Z';
    return inCats(cp, upper_mask) and !isHan(cp);
}

/// [\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]
fn lowerish(cp: u21) bool {
    if (cp < 0x80) return cp >= 'a' and cp <= 'z';
    return inCats(cp, lower_mask) and !isHan(cp);
}

fn isNumber(cp: u21) bool {
    if (cp < 0x80) return cp >= '0' and cp <= '9';
    return inCats(cp, unicode.number);
}

/// [^\r\n\p{L}\p{N}]
fn lead(cp: u21) bool {
    if (cp < 0x80) return cp != '\r' and cp != '\n' and !isAsciiAlphaNum(cp);
    return !inCats(cp, unicode.letter | unicode.number);
}

/// [^\s\p{L}\p{N}]
fn punct(cp: u21) bool {
    if (cp < 0x80) return !((cp >= 9 and cp <= 13) or cp == ' ') and !isAsciiAlphaNum(cp);
    return !unicode.isSpace(cp) and !inCats(cp, unicode.letter | unicode.number);
}

const Text = struct {
    s: []const u8,

    inline fn at(t: Text, i: usize) ?struct { cp: u21, len: usize } {
        if (i >= t.s.len) return null;
        const b = t.s[i];
        if (b < 0x80) return .{ .cp = b, .len = 1 };
        const r = unicode.scan(t.s, i);
        return .{ .cp = r.cp orelse 0xFFFD, .len = r.len };
    }

    /// End of the longest run from i of code points satisfying f.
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

/// (?i:'s|'t|'re|'ve|'m|'ll|'d)? after a word: the first alternative that matches, case-insensitively.
fn contraction(t: Text, i: usize) usize {
    if (i >= t.s.len or t.s[i] != '\'') return i;
    for ([_][]const u8{ "s", "t", "re", "ve", "m", "ll", "d" }) |alt| {
        var j = i + 1;
        const ok = for (alt) |ch| {
            const c = t.at(j) orelse break false;
            var buf: [4]u21 = undefined;
            const variants = unicode.asciiCaseVariants(ch, &buf);
            if (std.mem.indexOfScalar(u21, variants, c.cp) == null) break false;
            j += c.len;
        } else true;
        if (ok) return j;
    }
    return i;
}

/// U* L+ from j as the regex backtracks: past the U run if an L follows, else up to the run's last char that is also L.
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

/// U+ L* from j; null when no U starts it.
fn upperRun(t: Text, j: usize) ?usize {
    const e = t.run(j, upperish);
    return if (e == j) null else t.run(e, lowerish);
}

/// The end of the piece Kimi's pattern matches at i (alternatives in pattern order), or null.
fn piece(t: Text, i: usize) ?usize {
    const c = t.at(i) orelse return null;
    if (isHan(c.cp)) return t.run(i, isHan);
    inline for (.{ upperThenLower, upperRun }) |word| {
        if (lead(c.cp)) if (word(t, i + c.len)) |e| return contraction(t, e);
        if (word(t, i)) |e| return contraction(t, e);
    }
    if (isNumber(c.cp)) {
        var j = i;
        for (0..3) |_| j = t.is(j, isNumber) orelse break;
        return j;
    }
    const nl = struct {
        fn f(cp: u21) bool {
            return cp == '\r' or cp == '\n';
        }
    }.f;
    if (c.cp == ' ') if (t.is(i + 1, punct) != null) return t.run(t.run(i + 1, punct), nl);
    if (punct(c.cp)) return t.run(t.run(i, punct), nl);
    if (!unicode.isSpace(c.cp)) return null;
    const w = t.run(i, unicode.isSpace);
    var last: ?usize = null;
    var j = i;
    while (j < w) {
        const d = t.at(j).?;
        if (nl(d.cp)) last = j + d.len;
        j += d.len;
    }
    if (last) |e| return e;
    if (w == t.s.len) return w;
    var prev = i;
    j = i;
    while (j < w) {
        prev = j;
        j += t.at(j).?.len;
    }
    return if (prev > i) prev else w;
}

const SpecialEntry = struct { name: []const u8, id: u32 };

fn setBit(mask: *[4]u64, b: u8) void {
    mask[b >> 6] |= @as(u64, 1) << @intCast(b & 63);
}

inline fn hasBit(mask: [4]u64, b: u8) bool {
    return (mask[b >> 6] & (@as(u64, 1) << @intCast(b & 63))) != 0;
}

pub const TikToken = struct {
    a: Allocator,
    ranks: std.StringHashMapUnmanaged(u32) = .empty,
    tokens: std.ArrayList([]const u8) = .empty,
    specials: std.ArrayList([]const u8) = .empty,
    indexed_specials: usize = 0,
    special_lt: []SpecialEntry = &.{},
    special_lb: []SpecialEntry = &.{},
    lt_second_mask: [4]u64 = .{ 0, 0, 0, 0 },
    lb_second_mask: [4]u64 = .{ 0, 0, 0, 0 },
    lt_has_len1: bool = false,
    lb_has_len1: bool = false,
    first_special: u32 = 0,
    bytes: []u8 = &.{},

    /// tiktoken.model (base64 token, rank a line) and tokenizer_config.json's special names, from `dir`.
    pub fn load(io: std.Io, a: Allocator, dir: []const u8) !TikToken {
        var t = TikToken{ .a = a };
        errdefer t.deinit();
        const model = try std.fs.path.join(a, &.{ dir, "tiktoken.model" });
        defer a.free(model);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, model, a, .limited(1 << 30));
        defer a.free(text);
        var size: usize = 0;
        var line_count: usize = 0;
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        while (lines.next()) |line| {
            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse return error.BadModel;
            const n = std.base64.standard.Decoder.calcSizeForSlice(line[0..sp]) catch return error.BadModel;
            size = std.math.add(usize, size, n) catch return error.BadModel;
            line_count += 1;
            if (line_count > (1 << 24)) return error.BadModel;
        }
        t.bytes = try a.alloc(u8, size);
        try t.tokens.ensureTotalCapacity(a, line_count);
        try t.ranks.ensureTotalCapacity(a, @intCast(line_count));
        var at: usize = 0;
        lines = std.mem.tokenizeScalar(u8, text, '\n');
        while (lines.next()) |line| {
            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse return error.BadModel;
            const n = std.base64.standard.Decoder.calcSizeForSlice(line[0..sp]) catch return error.BadModel;
            std.base64.standard.Decoder.decode(t.bytes[at .. at + n], line[0..sp]) catch return error.BadModel;
            const rank = std.fmt.parseInt(u32, std.mem.trim(u8, line[sp + 1 ..], " \r"), 10) catch return error.BadModel;
            if (rank != t.tokens.items.len) return error.BadModel;
            if (t.ranks.contains(t.bytes[at .. at + n])) return error.BadModel;
            try t.tokens.append(a, t.bytes[at .. at + n]);
            try t.ranks.put(a, t.bytes[at .. at + n], rank);
            at += n;
        }
        t.first_special = @intCast(t.tokens.items.len);
        for (0..256) |b| if (!t.ranks.contains(&.{@as(u8, @intCast(b))})) return error.BadModel;
        const cfg_path = try std.fs.path.join(a, &.{ dir, "tokenizer_config.json" });
        defer a.free(cfg_path);
        const cfg = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 26));
        defer a.free(cfg);
        const depth = @import("json_depth.zig");
        if (depth.deeperThan(cfg, depth.max_depth)) return error.BadModel;
        const parsed = std.json.parseFromSlice(std.json.Value, a, cfg, .{}) catch return error.BadModel;
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadModel;
        const named: ?std.json.ObjectMap = if (parsed.value.object.get("added_tokens_decoder")) |v| switch (v) {
            .object => |o| o,
            .null => null,
            else => return error.BadModel,
        } else null;
        try t.specials.ensureTotalCapacity(a, 256);
        for (0..256) |k| {
            const id = std.math.add(u32, t.first_special, @intCast(k)) catch return error.BadModel;
            var buf: [16]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "{d}", .{id});
            const name: ?[]const u8 = if (named) |m| blk: {
                const e = m.get(key) orelse break :blk null;
                if (e != .object) return error.BadModel;
                const c = e.object.get("content") orelse return error.BadModel;
                if (c != .string) return error.BadModel;
                break :blk c.string;
            } else null;
            try t.specials.append(a, if (name) |s| try a.dupe(u8, s) else try std.fmt.allocPrint(a, "<|reserved_token_{d}|>", .{id}));
        }
        try t.indexSpecials();
        return t;
    }

    /// Call after populating specials, before encoding structural tokens.
    pub fn indexSpecials(t: *TikToken) !void {
        t.lt_second_mask = @splat(0);
        t.lb_second_mask = @splat(0);
        t.lt_has_len1 = false;
        t.lb_has_len1 = false;
        t.indexed_specials = 0;
        var lt: std.ArrayList(SpecialEntry) = .empty;
        defer lt.deinit(t.a);
        var lb: std.ArrayList(SpecialEntry) = .empty;
        defer lb.deinit(t.a);
        for (t.specials.items, 0..) |name, k| {
            if (name.len == 0) continue;
            const id = t.first_special + @as(u32, @intCast(k));
            if (name[0] == '<') {
                try lt.append(t.a, .{ .name = name, .id = id });
                if (name.len == 1) t.lt_has_len1 = true else setBit(&t.lt_second_mask, name[1]);
            } else if (name[0] == '[') {
                try lb.append(t.a, .{ .name = name, .id = id });
                if (name.len == 1) t.lb_has_len1 = true else setBit(&t.lb_second_mask, name[1]);
            }
        }
        const order = struct {
            fn less(_: void, x: SpecialEntry, y: SpecialEntry) bool {
                return if (x.name.len != y.name.len) x.name.len > y.name.len else x.id < y.id;
            }
        }.less;
        std.mem.sort(SpecialEntry, lt.items, {}, order);
        std.mem.sort(SpecialEntry, lb.items, {}, order);
        const new_lt = try lt.toOwnedSlice(t.a);
        errdefer t.a.free(new_lt);
        const new_lb = try lb.toOwnedSlice(t.a);
        t.a.free(t.special_lt);
        t.a.free(t.special_lb);
        t.special_lt = new_lt;
        t.special_lb = new_lb;
        t.indexed_specials = t.specials.items.len;
    }

    pub fn deinit(t: *TikToken) void {
        t.a.free(t.special_lt);
        t.a.free(t.special_lb);
        for (t.specials.items) |s| t.a.free(s);
        t.specials.deinit(t.a);
        t.ranks.deinit(t.a);
        t.tokens.deinit(t.a);
        t.a.free(t.bytes);
    }

    /// tiktoken's byte-pair merge of one piece: repeatedly the leftmost lowest-ranked adjacent pair.
    fn bpe(t: *const TikToken, p: []const u8, out: *std.ArrayList(u32)) !void {
        if (p.len == 0) return;
        if (t.ranks.get(p)) |r| return out.append(t.a, r);
        if (p.len > 64) return t.bpeHeap(p, out);
        const none = std.math.maxInt(u32);
        var starts: [65]usize = undefined;
        var rank: [64]u32 = undefined;
        var n: usize = p.len;
        for (0..n + 1) |i| starts[i] = i;
        for (0..n - 1) |i| rank[i] = t.ranks.get(p[i .. i + 2]) orelse none;
        rank[n - 1] = none;
        while (n > 1) {
            var best: u32 = none;
            var at: usize = 0;
            for (rank[0 .. n - 1], 0..) |r, i| if (r < best) {
                best = r;
                at = i;
            };
            if (best == none) break;
            std.mem.copyForwards(usize, starts[at + 1 .. n], starts[at + 2 .. n + 1]);
            std.mem.copyForwards(u32, rank[at + 1 .. n - 1], rank[at + 2 .. n]);
            n -= 1;
            rank[at] = if (at + 1 < n) (t.ranks.get(p[starts[at]..starts[at + 2]]) orelse none) else none;
            if (at > 0) rank[at - 1] = t.ranks.get(p[starts[at - 1]..starts[at + 1]]) orelse none;
        }
        for (0..n) |i| {
            try out.append(t.a, t.ranks.get(p[starts[i]..starts[i + 1]]) orelse return error.UnknownPiece);
        }
    }

    fn bpeHeap(t: *const TikToken, p: []const u8, out: *std.ArrayList(u32)) !void {
        const Node = struct { end: usize, prev: usize, next: usize, alive: bool = true };
        const Cand = struct { rank: u32, left: usize, right: usize, end: usize };
        const Cmp = struct {
            fn order(_: void, x: Cand, y: Cand) std.math.Order {
                return if (x.rank != y.rank) std.math.order(x.rank, y.rank) else std.math.order(x.left, y.left);
            }
        };
        const none = std.math.maxInt(usize);
        const nodes = try t.a.alloc(Node, p.len);
        defer t.a.free(nodes);
        for (nodes, 0..) |*nd, i| nd.* = .{ .end = i + 1, .prev = if (i == 0) none else i - 1, .next = if (i + 1 < p.len) i + 1 else none };
        var queue: std.PriorityQueue(Cand, void, Cmp.order) = .empty;
        defer queue.deinit(t.a);
        for (0..p.len - 1) |i| if (t.ranks.get(p[i .. i + 2])) |r| try queue.push(t.a, .{ .rank = r, .left = i, .right = i + 1, .end = i + 2 });
        while (queue.pop()) |top| {
            if (!nodes[top.left].alive or nodes[top.left].next != top.right or nodes[top.right].end != top.end) continue;
            const next_idx = nodes[top.right].next;
            nodes[top.left].end = top.end;
            nodes[top.left].next = next_idx;
            nodes[top.right].alive = false;
            if (next_idx != none) nodes[next_idx].prev = top.left;
            const prev_idx = nodes[top.left].prev;
            if (prev_idx != none) if (t.ranks.get(p[prev_idx..top.end])) |r| try queue.push(t.a, .{ .rank = r, .left = prev_idx, .right = top.left, .end = top.end });
            if (next_idx != none) {
                const merged_end = nodes[next_idx].end;
                if (t.ranks.get(p[top.left..merged_end])) |r| try queue.push(t.a, .{ .rank = r, .left = top.left, .right = next_idx, .end = merged_end });
            }
        }
        var cur: usize = 0;
        while (cur != none) : (cur = nodes[cur].next) {
            try out.append(t.a, t.ranks.get(p[cur..nodes[cur].end]) orelse return error.UnknownPiece);
        }
    }

    fn ordinary(t: *const TikToken, s: []const u8, out: *std.ArrayList(u32)) !void {
        const txt = Text{ .s = s };
        var i: usize = 0;
        while (i < s.len) {
            if (piece(txt, i)) |e| {
                try t.bpe(s[i..e], out);
                i = e;
            } else i += txt.at(i).?.len;
        }
    }

    /// tiktoken's encode with every special allowed: the leftmost (then longest) special splits the text.
    fn withSpecials(t: *const TikToken, s: []const u8, out: *std.ArrayList(u32)) !void {
        std.debug.assert(t.indexed_specials == t.specials.items.len);
        const has_lt = t.special_lt.len > 0;
        const has_lb = t.special_lb.len > 0;
        if (!has_lt and !has_lb) return t.ordinary(s, out);
        var i: usize = 0;
        while (i < s.len) {
            var hit: ?struct { at: usize, id: u32, len: usize } = null;
            var j = i;
            search: while (j < s.len) {
                const found = if (has_lt and has_lb)
                    std.mem.indexOfAnyPos(u8, s, j, "<[")
                else if (has_lt)
                    std.mem.indexOfScalarPos(u8, s, j, '<')
                else
                    std.mem.indexOfScalarPos(u8, s, j, '[');
                j = found orelse break;
                const is_lt = s[j] == '<';
                const has_len1 = if (is_lt) t.lt_has_len1 else t.lb_has_len1;
                const mask = if (is_lt) t.lt_second_mask else t.lb_second_mask;
                if (has_len1 or (j + 1 < s.len and hasBit(mask, s[j + 1]))) {
                    const list = if (is_lt) t.special_lt else t.special_lb;
                    for (list) |sp| {
                        if (std.mem.startsWith(u8, s[j..], sp.name)) {
                            hit = .{ .at = j, .id = sp.id, .len = sp.name.len };
                            break :search;
                        }
                    }
                }
                j += 1;
            }
            const end = if (hit) |h| h.at else s.len;
            try t.ordinary(s[i..end], out);
            if (hit) |h| try out.append(t.a, h.id);
            i = if (hit) |h| h.at + h.len else s.len;
        }
    }

    /// Kimi's encode: 400k-character chunks, runs of over 25k spaces or non-spaces split, specials allowed.
    pub fn encode(t: *const TikToken, s: []const u8) ![]u32 {
        return t.encodeMode(s, true);
    }

    /// Request-local allocation, with the same chunking for ordinary text and structural special tokens.
    pub fn encodeAlloc(t: *const TikToken, a: Allocator, s: []const u8, allow_special: bool) ![]u32 {
        var view = t.*;
        view.a = a;
        return view.encodeMode(s, allow_special);
    }

    fn encodeMode(t: *const TikToken, s: []const u8, allow_special: bool) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(t.a);
        if (s.len <= 25_000) {
            if (allow_special) try t.withSpecials(s, &out) else try t.ordinary(s, &out);
            return out.toOwnedSlice(t.a);
        }
        const txt = Text{ .s = s };
        var chunk: usize = 0;
        while (chunk < s.len) {
            var end = chunk;
            var chars: usize = 0;
            while (end < s.len and chars < 400_000) : (chars += 1) end += txt.at(end).?.len;
            var start = chunk;
            var i = chunk;
            var run: usize = 0;
            var space = if (txt.at(chunk)) |c| unicode.isSpace(c.cp) else false;
            while (i < end) {
                const c = txt.at(i).?;
                const now = unicode.isSpace(c.cp);
                if (now != space) {
                    run = 1;
                    space = now;
                } else {
                    run += 1;
                    if (run > 25_000) {
                        if (allow_special) try t.withSpecials(s[start..i], &out) else try t.ordinary(s[start..i], &out);
                        start = i;
                        run = 1;
                    }
                }
                i += c.len;
            }
            if (allow_special) try t.withSpecials(s[start..end], &out) else try t.ordinary(s[start..end], &out);
            chunk = end;
        }
        return out.toOwnedSlice(t.a);
    }

    pub fn decode(t: *const TikToken, ids: []const u32) ![]u8 {
        var total: usize = 0;
        for (ids) |id| {
            const bytes = t.tokenBytes(id) orelse return error.UnknownToken;
            total = std.math.add(usize, total, bytes.len) catch return error.OutOfMemory;
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(t.a);
        try out.ensureTotalCapacity(t.a, total);
        for (ids) |id| out.appendSliceAssumeCapacity(t.tokenBytes(id).?);
        return out.toOwnedSlice(t.a);
    }

    /// The server's decoded text replaces incomplete UTF-8; tokenBytes keeps logprob pieces lossless.
    pub fn decodeAlloc(t: *const TikToken, a: Allocator, ids: []const u32) ![]u8 {
        var view = t.*;
        view.a = a;
        const raw = try view.decode(ids);
        defer a.free(raw);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try unicode.appendLossy(&out, a, raw);
        return out.toOwnedSlice(a);
    }

    pub fn tokenBytes(t: *const TikToken, id: u32) ?[]const u8 {
        if (id < t.first_special) return t.tokens.items[id];
        return if (id - t.first_special < t.specials.items.len) t.specials.items[id - t.first_special] else null;
    }

    /// HF's vocabulary strings use the byte alphabet, while added control tokens keep their literal names.
    pub fn tokenString(t: *const TikToken, a: Allocator, id: u32) ![]u8 {
        const bytes = t.tokenBytes(id) orelse return a.dupe(u8, "");
        if (id >= t.first_special) return a.dupe(u8, bytes);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (bytes) |b| try unicode.appendCodepoint(&out, a, @import("steps.zig").byte_chars[b]);
        return out.toOwnedSlice(a);
    }
};

test "pieces follow Kimi's pattern" {
    const cases = .{
        .{ " hello", 6 }, .{ "Hello's x", 7 },
        .{ "中文abc", 6 },
        .{ "12345", 3 },  .{ "  \n\nx", 4 },
        .{ "   x", 2 },   .{ " !!\n\nx", 5 },
    };
    inline for (cases) |c| try std.testing.expectEqual(@as(?usize, c[1]), piece(.{ .s = c[0] }, 0));
}

test "ASCII fast-path character classes match Unicode 16 tables for all 128 code points" {
    for (0..128) |raw| {
        const cp: u21 = @intCast(raw);
        try std.testing.expectEqual(false, isHan(cp));
        try std.testing.expectEqual(inCats(cp, upper_mask), upperish(cp));
        try std.testing.expectEqual(inCats(cp, lower_mask), lowerish(cp));
        try std.testing.expectEqual(inCats(cp, unicode.number), isNumber(cp));
        try std.testing.expectEqual(cp != '\r' and cp != '\n' and !inCats(cp, unicode.letter | unicode.number), lead(cp));
        try std.testing.expectEqual(!unicode.isSpace(cp) and !inCats(cp, unicode.letter | unicode.number), punct(cp));
    }
}

test {
    _ = @import("tiktoken_test.zig");
}
