//! Mistral Tekken (v15) BPE tokenizer: parses tekken.json (special_tokens + base64 vocab ranks),
//! splits with the Tekken v15 regex by hand, and encodes/decodes matching mistral_common.
const std = @import("std");
const unicode = @import("unicode.zig");
const Allocator = std.mem.Allocator;

const Cat = unicode.Category;

fn inCats(cp: u21, mask: u32) bool {
    return unicode.bit(unicode.category(cp)) & mask != 0;
}

const upper_mask = unicode.bit(Cat.Lu) | unicode.bit(Cat.Lt) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;
const lower_mask = unicode.bit(Cat.Ll) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;

fn isUpperish(cp: u21) bool {
    return inCats(cp, upper_mask);
}

fn isLowerish(cp: u21) bool {
    return inCats(cp, lower_mask);
}

fn isDigit(cp: u21) bool {
    return inCats(cp, unicode.number);
}

fn isLead(cp: u21) bool {
    return cp != '\r' and cp != '\n' and !inCats(cp, unicode.letter | unicode.number);
}

fn isPunct(cp: u21) bool {
    return !unicode.isSpace(cp) and !inCats(cp, unicode.letter | unicode.number);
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

/// Hand-coded Tekken v15 split pattern:
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
/// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
/// | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
/// |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
pub fn nextPiece(s: []const u8, i: usize) ?usize {
    const t = Text{ .s = s };
    if (i >= s.len) return null;

    // Alt 1 & 2: optional lead + upperish/lowerish word
    const after_lead = t.is(i, isLead) orelse i;
    {
        const u_end = t.run(after_lead, isUpperish);
        const l_end = t.run(u_end, isLowerish);
        if (l_end > u_end) return l_end; // Alt 1: upperish* lowerish+
        if (u_end > after_lead) return u_end; // Alt 2: upperish+ lowerish*
    }

    // Alt 3 & 4: right-aligned 3-digit grouping (\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})))
    if (t.is(i, isDigit) != null) {
        var count: usize = 0;
        var j = i;
        while (t.at(j)) |c| {
            if (!isDigit(c.cp)) break;
            count += 1;
            j += c.len;
        }
        const take = ((count - 1) % 3) + 1;
        var k = i;
        for (0..take) |_| {
            const c = t.at(k).?;
            k += c.len;
        }
        return k;
    }

    // Alt 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        const p0 = if (s[i] == ' ') i + 1 else i;
        const p1 = t.run(p0, isPunct);
        if (p1 > p0) {
            var p2 = p1;
            while (p2 < s.len and (s[p2] == '\r' or s[p2] == '\n' or s[p2] == '/')) p2 += 1;
            return p2;
        }
    }

    // Alt 6, 7, 8: whitespace variants
    if (t.at(i)) |c0| {
        if (unicode.isSpace(c0.cp)) {
            // Alt 6: \s*[\r\n]+
            var last_nl: ?usize = null;
            var j = i;
            while (t.at(j)) |c| {
                if (!unicode.isSpace(c.cp)) break;
                j += c.len;
                if (c.cp == '\r' or c.cp == '\n') last_nl = j;
            }
            if (last_nl) |nl| return nl;

            // Alt 7: \s+(?!\S) — stop one space char before a non-space if len > 1
            if (j < s.len) {
                var prev = i;
                var cur = i;
                while (cur < j) {
                    prev = cur;
                    cur += t.at(cur).?.len;
                }
                if (prev > i) return prev;
            }
            // Alt 8: \s+
            return j;
        }
    }

    return i + t.at(i).?.len;
}

pub const SpecialToken = struct {
    id: u32,
    content: []const u8,
    is_control: bool,
};

pub const Tekken = struct {
    a: Allocator,
    num_special_tokens: u32 = 1000,
    vocab_size: u32 = 0,
    ranks: std.StringHashMapUnmanaged(u32) = .empty,
    tokens: std.ArrayList([]const u8) = .empty,
    specials: std.ArrayList(SpecialToken) = .empty,
    special_by_id: std.AutoHashMapUnmanaged(u32, usize) = .empty,
    bytes: []u8 = &.{},

    pub fn load(io: std.Io, a: Allocator, dir: []const u8) !Tekken {
        const path = try std.fs.path.join(a, &.{ dir, "tekken.json" });
        defer a.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 << 20));
        defer a.free(text);
        return parse(a, text);
    }

    pub fn parse(a: Allocator, json_bytes: []const u8) !Tekken {
        var t = Tekken{ .a = a };
        errdefer t.deinit();

        const parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadTekken;
        const root = parsed.value.object;

        if (root.get("config")) |cfg_val| {
            if (cfg_val == .object) {
                if (cfg_val.object.get("default_num_special_tokens")) |v| {
                    if (v == .integer and v.integer >= 0) t.num_special_tokens = @intCast(v.integer);
                }
                if (cfg_val.object.get("default_vocab_size")) |v| {
                    if (v == .integer and v.integer > 0) t.vocab_size = @intCast(v.integer);
                }
            }
        }

        // Load special_tokens (IDs 0 .. num_special_tokens - 1)
        if (root.get("special_tokens")) |st_val| {
            if (st_val == .array) {
                for (st_val.array.items) |entry| {
                    if (entry != .object) continue;
                    const rank_v = entry.object.get("rank") orelse continue;
                    const str_v = entry.object.get("token_str") orelse continue;
                    if (rank_v != .integer or str_v != .string) continue;
                    const id: u32 = @intCast(rank_v.integer);
                    const is_ctrl = if (entry.object.get("is_control")) |cv| (cv == .bool and cv.bool) else true;
                    const dup = try a.dupe(u8, str_v.string);
                    const idx = t.specials.items.len;
                    try t.specials.append(a, .{ .id = id, .content = dup, .is_control = is_ctrl });
                    try t.special_by_id.put(a, id, idx);
                }
            }
        }

        // Load vocab (base64 token_bytes, rank 0..N-1 -> token ID = rank + num_special_tokens)
        const vocab_val = root.get("vocab") orelse return error.BadTekken;
        if (vocab_val != .array) return error.BadTekken;
        const items = vocab_val.array.items;

        var total_bytes: usize = 0;
        for (items) |entry| {
            if (entry != .object) return error.BadTekken;
            const b64 = (entry.object.get("token_bytes") orelse return error.BadTekken);
            if (b64 != .string) return error.BadTekken;
            total_bytes += std.base64.standard.Decoder.calcSizeForSlice(b64.string) catch return error.BadTekken;
        }
        t.bytes = try a.alloc(u8, total_bytes);
        try t.tokens.ensureTotalCapacity(a, items.len);
        try t.ranks.ensureTotalCapacity(a, @intCast(items.len));

        var at: usize = 0;
        for (items) |entry| {
            const rank_v = entry.object.get("rank") orelse return error.BadTekken;
            const b64 = entry.object.get("token_bytes") orelse return error.BadTekken;
            if (rank_v != .integer or b64 != .string) return error.BadTekken;
            const rank: u32 = @intCast(rank_v.integer);
            if (rank != t.tokens.items.len) return error.BadTekken;
            const n = std.base64.standard.Decoder.calcSizeForSlice(b64.string) catch return error.BadTekken;
            try std.base64.standard.Decoder.decode(t.bytes[at .. at + n], b64.string);
            const slice = t.bytes[at .. at + n];
            try t.tokens.append(a, slice);
            try t.ranks.put(a, slice, rank);
            at += n;
        }

        if (t.vocab_size == 0) {
            t.vocab_size = t.num_special_tokens + @as(u32, @intCast(t.tokens.items.len));
        }
        return t;
    }

    pub fn deinit(t: *Tekken) void {
        for (t.specials.items) |s| t.a.free(s.content);
        t.specials.deinit(t.a);
        t.special_by_id.deinit(t.a);
        t.ranks.deinit(t.a);
        t.tokens.deinit(t.a);
        t.a.free(t.bytes);
        t.* = undefined;
    }

    pub fn specialId(t: *const Tekken, name: []const u8) ?u32 {
        for (t.specials.items) |s| {
            if (std.mem.eql(u8, s.content, name)) return s.id;
        }
        return null;
    }

    fn bpe(t: *const Tekken, piece: []const u8, out: *std.ArrayList(u32)) !void {
        if (t.ranks.get(piece)) |r| return out.append(t.a, r + t.num_special_tokens);
        const none = std.math.maxInt(u32);
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(t.a);
        var rank: std.ArrayList(u32) = .empty;
        defer rank.deinit(t.a);

        for (0..piece.len + 1) |i| try starts.append(t.a, i);
        const get = struct {
            fn f(tk: *const Tekken, pp: []const u8, st: []const usize, i: usize) u32 {
                return if (i + 2 < st.len) tk.ranks.get(pp[st[i]..st[i + 2]]) orelse none else none;
            }
        }.f;
        for (0..piece.len) |i| try rank.append(t.a, get(t, piece, starts.items, i));

        while (true) {
            var best: u32 = none;
            var at: usize = 0;
            for (rank.items[0 .. starts.items.len - 2], 0..) |r, i| {
                if (r < best) {
                    best = r;
                    at = i;
                }
            }
            if (best == none) break;
            _ = starts.orderedRemove(at + 1);
            _ = rank.orderedRemove(at + 1);
            rank.items[at] = get(t, piece, starts.items, at);
            if (at > 0) rank.items[at - 1] = get(t, piece, starts.items, at - 1);
        }

        for (0..starts.items.len - 1) |i| {
            const r = t.ranks.get(piece[starts.items[i]..starts.items[i + 1]]) orelse return error.UnknownPiece;
            try out.append(t.a, r + t.num_special_tokens);
        }
    }

    pub fn encodeOrdinary(t: *const Tekken, s: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < s.len) {
            const e = nextPiece(s, i) orelse break;
            try t.bpe(s[i..e], out);
            i = e;
        }
    }

    pub fn encode(t: *const Tekken, s: []const u8, allow_specials: bool) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(t.a);
        if (!allow_specials) {
            try t.encodeOrdinary(s, &out);
            return out.toOwnedSlice(t.a);
        }
        var i: usize = 0;
        while (i < s.len) {
            var hit: ?struct { at: usize, id: u32, len: usize } = null;
            var j = i;
            search: while (j < s.len) : (j += 1) {
                if (s[j] != '<' and s[j] != '[') continue;
                for (t.specials.items) |sp| {
                    if (sp.content.len == 0) continue;
                    if (std.mem.startsWith(u8, s[j..], sp.content)) {
                        if (hit == null or sp.content.len > hit.?.len) {
                            hit = .{ .at = j, .id = sp.id, .len = sp.content.len };
                        }
                    }
                }
                if (hit != null) break :search;
            }
            const end = if (hit) |h| h.at else s.len;
            try t.encodeOrdinary(s[i..end], &out);
            if (hit) |h| try out.append(t.a, h.id);
            i = if (hit) |h| h.at + h.len else s.len;
        }
        return out.toOwnedSlice(t.a);
    }

    pub fn decode(t: *const Tekken, ids: []const u32, skip_specials: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(t.a);
        for (ids) |id| {
            if (id < t.num_special_tokens) {
                if (!skip_specials) {
                    if (t.special_by_id.get(id)) |idx| {
                        try out.appendSlice(t.a, t.specials.items[idx].content);
                    }
                }
            } else {
                const rank = id - t.num_special_tokens;
                if (rank < t.tokens.items.len) {
                    try out.appendSlice(t.a, t.tokens.items[rank]);
                }
            }
        }
        return out.toOwnedSlice(t.a);
    }
};

test "tekken: digit grouping and round-trip encode/decode" {
    const a = std.testing.allocator;
    // Verify right-aligned 3-digit grouping: "12345" -> "12", "345"
    try std.testing.expectEqual(@as(?usize, 2), nextPiece("12345", 0));
    try std.testing.expectEqual(@as(?usize, 5), nextPiece("12345", 2));

    // Minimal synthetic tekken.json with specials + 256 single bytes + merged "hi"
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"config\":{\"default_num_special_tokens\":4,\"default_vocab_size\":261},");
    try buf.appendSlice(a, "\"special_tokens\":[{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true},{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true},{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true}],");
    try buf.appendSlice(a, "\"vocab\":[");
    for (0..256) |b| {
        var b64: [4]u8 = undefined;
        const enc = std.base64.standard.Encoder.encode(&b64, &.{@as(u8, @intCast(b))});
        const entry = try std.fmt.allocPrint(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}},", .{ b, enc });
        defer a.free(entry);
        try buf.appendSlice(a, entry);
    }
    // rank 256 = "hi" ("aGk=")
    try buf.appendSlice(a, "{\"rank\":256,\"token_bytes\":\"aGk=\"}]}");

    var tk = try Tekken.parse(a, buf.items);
    defer tk.deinit();

    const ids = try tk.encode("<s>[INST]hi</s>", true);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 260, 2 }, ids);

    const decoded = try tk.decode(ids, true);
    defer a.free(decoded);
    try std.testing.expectEqualStrings("hi", decoded);
}
