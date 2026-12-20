//! Mistral Tekken v15 BPE tokenizer (tekken.json special_tokens, base64 vocab ranks, Tekken split rules).
const std = @import("std");
const unicode = @import("unicode.zig");
const Allocator = std.mem.Allocator;

const Cat = unicode.Category;

fn inCats(cp: u21, mask: u32) bool {
    return unicode.bit(unicode.category(cp)) & mask != 0;
}

const upper_mask = unicode.bit(Cat.Lu) | unicode.bit(Cat.Lt) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;
const lower_mask = unicode.bit(Cat.Ll) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;

const flag_upper: u8 = 1 << 0;
const flag_lower: u8 = 1 << 1;
const flag_digit: u8 = 1 << 2;
const flag_lead: u8 = 1 << 3;
const flag_punct: u8 = 1 << 4;
const flag_space: u8 = 1 << 5;

const ascii_flags: [128]u8 = blk: {
    @setEvalBranchQuota(10_000);
    var tbl: [128]u8 = @splat(0);
    for (0..128) |b| {
        const cp: u21 = @intCast(b);
        var f: u8 = 0;
        if (inCats(cp, upper_mask)) f |= flag_upper;
        if (inCats(cp, lower_mask)) f |= flag_lower;
        if (inCats(cp, unicode.number)) f |= flag_digit;
        if (cp != '\r' and cp != '\n' and !inCats(cp, unicode.letter | unicode.number)) f |= flag_lead;
        if (!unicode.isSpace(cp) and !inCats(cp, unicode.letter | unicode.number)) f |= flag_punct;
        if (unicode.isSpace(cp)) f |= flag_space;
        tbl[b] = f;
    }
    break :blk tbl;
};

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
        if (t.s[i] < 0x80) return .{ .cp = t.s[i], .len = 1 };
        const r = unicode.scan(t.s, i);
        return .{ .cp = r.cp orelse 0xFFFD, .len = r.len };
    }

    fn runFlag(t: Text, i: usize, comptime flag: u8, comptime f: fn (u21) bool) usize {
        var j = i;
        while (j < t.s.len) {
            const b = t.s[j];
            if (b < 0x80) {
                if ((ascii_flags[b] & flag) == 0) break;
                j += 1;
            } else {
                const r = unicode.scan(t.s, j);
                if (!f(r.cp orelse 0xFFFD)) break;
                j += r.len;
            }
        }
        return j;
    }

    fn isFlag(t: Text, i: usize, comptime flag: u8, comptime f: fn (u21) bool) ?usize {
        if (i >= t.s.len) return null;
        const b = t.s[i];
        if (b < 0x80) return if ((ascii_flags[b] & flag) != 0) i + 1 else null;
        const r = unicode.scan(t.s, i);
        return if (f(r.cp orelse 0xFFFD)) i + r.len else null;
    }
};

/// Returns end byte offset of the next Tekken v15 split piece starting at `i`.
pub fn nextPiece(s: []const u8, i: usize) ?usize {
    const t = Text{ .s = s };
    if (i >= s.len) return null;

    // Alt 1 & 2: optional lead + upperish/lowerish word.
    const after_lead = t.isFlag(i, flag_lead, isLead) orelse i;
    {
        const u_end = t.runFlag(after_lead, flag_upper, isUpperish);
        const l_end = t.runFlag(u_end, flag_lower, isLowerish);
        if (l_end > u_end) return l_end;
        if (u_end > after_lead) return u_end;
    }

    // Alt 3 & 4: right-aligned 3-digit grouping.
    if (t.isFlag(i, flag_digit, isDigit) != null) {
        var count: usize = 0;
        var j = i;
        while (j < s.len) {
            const b = s[j];
            if (b < 0x80) {
                if ((ascii_flags[b] & flag_digit) == 0) break;
                count += 1;
                j += 1;
            } else {
                const r = unicode.scan(s, j);
                if (!isDigit(r.cp orelse 0xFFFD)) break;
                count += 1;
                j += r.len;
            }
        }
        const take = ((count - 1) % 3) + 1;
        var k = i;
        for (0..take) |_| k += if (s[k] < 0x80) 1 else unicode.scan(s, k).len;
        return k;
    }

    // Alt 5: optional space + punctuation run + trailing newlines/slashes.
    {
        const p0 = if (s[i] == ' ') i + 1 else i;
        const p1 = t.runFlag(p0, flag_punct, isPunct);
        if (p1 > p0) {
            var p2 = p1;
            while (p2 < s.len and (s[p2] == '\r' or s[p2] == '\n' or s[p2] == '/')) p2 += 1;
            return p2;
        }
    }

    // Alt 6, 7, 8: whitespace variants.
    if (t.isFlag(i, flag_space, unicode.isSpace) != null) {
        var last_nl: ?usize = null;
        var j = i;
        while (j < s.len) {
            const b = s[j];
            if (b < 0x80) {
                if ((ascii_flags[b] & flag_space) == 0) break;
                j += 1;
                if (b == '\r' or b == '\n') last_nl = j;
            } else {
                const r = unicode.scan(s, j);
                const cp = r.cp orelse 0xFFFD;
                if (!unicode.isSpace(cp)) break;
                j += r.len;
                if (cp == '\r' or cp == '\n') last_nl = j;
            }
        }
        if (last_nl) |nl| return nl;

        if (j < s.len) {
            var prev = i;
            var cur = i;
            while (cur < j) {
                prev = cur;
                cur += if (s[cur] < 0x80) 1 else unicode.scan(s, cur).len;
            }
            if (prev > i) return prev;
        }
        return j;
    }

    return i + (if (s[i] < 0x80) 1 else unicode.scan(s, i).len);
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

    fn bpeAlloc(t: *const Tekken, alloc: Allocator, piece: []const u8, out: *std.ArrayList(u32)) !void {
        if (t.ranks.get(piece)) |r| return out.append(alloc, r + t.num_special_tokens);
        const none = std.math.maxInt(u32);
        if (piece.len <= 128) {
            var st: [129]u16 = undefined;
            var rk: [128]u32 = undefined;
            var n_st: usize = piece.len + 1;
            for (0..n_st) |i| st[i] = @intCast(i);
            for (0..piece.len) |i| {
                rk[i] = if (i + 2 < n_st) (t.ranks.get(piece[st[i]..st[i + 2]]) orelse none) else none;
            }
            while (n_st > 2) {
                var best: u32 = none;
                var at: usize = 0;
                for (rk[0 .. n_st - 2], 0..) |r, i| {
                    if (r < best) {
                        best = r;
                        at = i;
                    }
                }
                if (best == none) break;
                std.mem.copyForwards(u16, st[at + 1 .. n_st - 1], st[at + 2 .. n_st]);
                std.mem.copyForwards(u32, rk[at + 1 .. n_st - 2], rk[at + 2 .. n_st - 1]);
                n_st -= 1;
                rk[at] = if (at + 2 < n_st) (t.ranks.get(piece[st[at]..st[at + 2]]) orelse none) else none;
                if (at > 0) rk[at - 1] = if (at + 1 < n_st) (t.ranks.get(piece[st[at - 1]..st[at + 1]]) orelse none) else none;
            }
            for (0..n_st - 1) |i| {
                const r = t.ranks.get(piece[st[i]..st[i + 1]]) orelse return error.UnknownPiece;
                try out.append(alloc, r + t.num_special_tokens);
            }
            return;
        }
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(alloc);
        var rank: std.ArrayList(u32) = .empty;
        defer rank.deinit(alloc);

        try starts.ensureTotalCapacity(alloc, piece.len + 1);
        try rank.ensureTotalCapacity(alloc, piece.len);
        for (0..piece.len + 1) |i| starts.appendAssumeCapacity(i);
        const get = struct {
            fn f(tk: *const Tekken, pp: []const u8, st: []const usize, i: usize) u32 {
                return if (i + 2 < st.len) tk.ranks.get(pp[st[i]..st[i + 2]]) orelse none else none;
            }
        }.f;
        for (0..piece.len) |i| rank.appendAssumeCapacity(get(t, piece, starts.items, i));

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
            try out.append(alloc, r + t.num_special_tokens);
        }
    }

    pub fn encodeOrdinaryAlloc(t: *const Tekken, alloc: Allocator, s: []const u8, out: *std.ArrayList(u32)) !void {
        if (s.len == 0) return;
        try out.ensureUnusedCapacity(alloc, s.len / 3 + 4);
        var i: usize = 0;
        while (i < s.len) {
            const e = nextPiece(s, i) orelse break;
            try t.bpeAlloc(alloc, s[i..e], out);
            i = e;
        }
    }

    pub fn encodeOrdinary(t: *const Tekken, s: []const u8, out: *std.ArrayList(u32)) !void {
        return t.encodeOrdinaryAlloc(t.a, s, out);
    }

    pub fn tokenBytes(t: *const Tekken, id: u32, skip_specials: bool) []const u8 {
        if (id < t.num_special_tokens) {
            if (skip_specials) return "";
            if (t.special_by_id.get(id)) |idx| return t.specials.items[idx].content;
            return "";
        }
        const rank = id - t.num_special_tokens;
        return if (rank < t.tokens.items.len) t.tokens.items[rank] else "";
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

test "tekken: digit grouping, specials, vision tokens, and round-trip encode/decode" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(?usize, 2), nextPiece("12345", 0));
    try std.testing.expectEqual(@as(?usize, 5), nextPiece("12345", 2));
    try std.testing.expectEqual(@as(?usize, 1), nextPiece("1234", 0));
    try std.testing.expectEqual(@as(?usize, 4), nextPiece("1234", 1));

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"config\":{\"default_num_special_tokens\":40,\"default_vocab_size\":297},");
    try buf.appendSlice(
        a,
        "\"special_tokens\":[" ++
            "{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true}," ++
            "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true}," ++
            "{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true}," ++
            "{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true}," ++
            "{\"rank\":4,\"token_str\":\"[/INST]\",\"is_control\":true}," ++
            "{\"rank\":10,\"token_str\":\"[IMG]\",\"is_control\":true}," ++
            "{\"rank\":12,\"token_str\":\"[IMG_BREAK]\",\"is_control\":true}," ++
            "{\"rank\":13,\"token_str\":\"[IMG_END]\",\"is_control\":true}," ++
            "{\"rank\":34,\"token_str\":\"[THINK]\",\"is_control\":true}," ++
            "{\"rank\":35,\"token_str\":\"[/THINK]\",\"is_control\":true}]," ++
            "\"vocab\":[",
    );
    for (0..256) |b| {
        var b64: [4]u8 = undefined;
        const enc = std.base64.standard.Encoder.encode(&b64, &.{@as(u8, @intCast(b))});
        const entry = try std.fmt.allocPrint(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}},", .{ b, enc });
        defer a.free(entry);
        try buf.appendSlice(a, entry);
    }
    try buf.appendSlice(a, "{\"rank\":256,\"token_bytes\":\"aGk=\"}]}");

    var tk = try Tekken.parse(a, buf.items);
    defer tk.deinit();

    try std.testing.expectEqual(@as(?u32, 10), tk.specialId("[IMG]"));
    try std.testing.expectEqual(@as(?u32, 12), tk.specialId("[IMG_BREAK]"));
    try std.testing.expectEqual(@as(?u32, 13), tk.specialId("[IMG_END]"));

    const ids = try tk.encode("<s>[INST][IMG][IMG_END]hi[/INST][THINK]hi[/THINK]</s>", true);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 10, 13, 296, 4, 34, 296, 35, 2 }, ids);

    const decoded = try tk.decode(ids, true);
    defer a.free(decoded);
    try std.testing.expectEqualStrings("hihi", decoded);
}

test "tekken: ASCII LUT, stack BPE, encodeOrdinaryAlloc, and zero-alloc tokenBytes parity" {
    const a = std.testing.allocator;
    // Verify comptime ASCII LUT agrees with unicode.category/isSpace on every ASCII byte.
    for (0..128) |b| {
        const cp: u21 = @intCast(b);
        const f = ascii_flags[b];
        try std.testing.expectEqual(isUpperish(cp), (f & flag_upper) != 0);
        try std.testing.expectEqual(isLowerish(cp), (f & flag_lower) != 0);
        try std.testing.expectEqual(isDigit(cp), (f & flag_digit) != 0);
        try std.testing.expectEqual(isLead(cp), (f & flag_lead) != 0);
        try std.testing.expectEqual(isPunct(cp), (f & flag_punct) != 0);
        try std.testing.expectEqual(unicode.isSpace(cp), (f & flag_space) != 0);
    }
    // Verify mixed ASCII + UTF-8 + whitespace + punctuation piece boundaries.
    const sample = "Hello, café 12345  \n  world!!/";
    var i: usize = 0;
    var pieces: usize = 0;
    while (nextPiece(sample, i)) |e| {
        try std.testing.expect(e > i and e <= sample.len);
        i = e;
        pieces += 1;
    }
    try std.testing.expectEqual(sample.len, i);
    try std.testing.expect(pieces >= 7);

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"config\":{\"default_num_special_tokens\":40,\"default_vocab_size\":299},\"special_tokens\":[{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true}],\"vocab\":[");
    for (0..256) |b| {
        var b64: [4]u8 = undefined;
        const enc = std.base64.standard.Encoder.encode(&b64, &.{@as(u8, @intCast(b))});
        const entry = try std.fmt.allocPrint(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}},", .{ b, enc });
        defer a.free(entry);
        try buf.appendSlice(a, entry);
    }
    try buf.appendSlice(a, "{\"rank\":256,\"token_bytes\":\"aGk=\"},{\"rank\":257,\"token_bytes\":\"aGl0\"},{\"rank\":258,\"token_bytes\":\"aGl0aA==\"}]}");

    var tk = try Tekken.parse(a, buf.items);
    defer tk.deinit();

    var direct: std.ArrayList(u32) = .empty;
    defer direct.deinit(a);
    try tk.encodeOrdinaryAlloc(a, "hithere hith 1234", &direct);
    const via_enc = try tk.encode("hithere hith 1234", false);
    defer a.free(via_enc);
    try std.testing.expectEqualSlices(u32, via_enc, direct.items);
    try std.testing.expectEqualStrings("hith", tk.tokenBytes(298, true));
    try std.testing.expectEqualStrings("", tk.tokenBytes(1, true));
    try std.testing.expectEqualStrings("<s>", tk.tokenBytes(1, false));
}
