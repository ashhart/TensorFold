//! Pure-Zig Tekken v15 tokenizer (tekken.json) for Mistral 5 NemoChonk.
//! Zero Python, exact match to mistral_common Tekkenizer v15 (specials 0..999 + 261,144 byte-BPE).
const std = @import("std");
const tokenizer = @import("tokenizer");
const unicode = tokenizer.unicode;
const config = @import("config.zig");
const Allocator = std.mem.Allocator;

const Cat = unicode.Category;

fn inCats(cp: u21, mask: u32) bool {
    return (unicode.bit(unicode.category(cp)) & mask) != 0;
}

const upper_mask = unicode.bit(Cat.Lu) | unicode.bit(Cat.Lt) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;
const lower_mask = unicode.bit(Cat.Ll) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;

fn isUpperish(cp: u21) bool {
    return inCats(cp, upper_mask);
}
fn isLowerish(cp: u21) bool {
    return inCats(cp, lower_mask);
}
fn isLead(cp: u21) bool {
    return cp != '\r' and cp != '\n' and !inCats(cp, unicode.letter | unicode.number);
}
fn isPunct(cp: u21) bool {
    return !unicode.isSpace(cp) and !inCats(cp, unicode.letter | unicode.number);
}
fn isNumber(cp: u21) bool {
    return inCats(cp, unicode.number);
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

// U* L+ from j
fn upperThenLower(t: Text, j: usize) ?usize {
    var p = j;
    var last_both: ?usize = null;
    while (t.at(p)) |c| {
        if (!isUpperish(c.cp)) break;
        if (isLowerish(c.cp)) last_both = p + c.len;
        p += c.len;
    }
    if (t.is(p, isLowerish) != null) return t.run(p, isLowerish);
    return last_both;
}

// U+ L* from j
fn upperRun(t: Text, j: usize) ?usize {
    const e = t.run(j, isUpperish);
    return if (e == j) null else t.run(e, isLowerish);
}

/// Exact Tekken v15 regex pretokenizer:
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
/// |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
/// |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
/// |\p{N}{1,2}
/// | ?[^\s\p{L}\p{N}]+[\r\n/]*
/// |\s*[\r\n]+
/// |\s+(?!\S)
/// |\s+
fn nextPiece(t: Text, i: usize) usize {
    const c = t.at(i) orelse return i;

    // 1. [^\r\n\p{L}\p{N}]? U* L+
    if (isLead(c.cp)) {
        if (upperThenLower(t, i + c.len)) |e| return e;
    }
    if (upperThenLower(t, i)) |e| return e;

    // 2. [^\r\n\p{L}\p{N}]? U+ L*
    if (isLead(c.cp)) {
        if (upperRun(t, i + c.len)) |e| return e;
    }
    if (upperRun(t, i)) |e| return e;

    // 3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) — right-to-left groups of 3 digits!
    if (isNumber(c.cp)) {
        // Count total contiguous numeric codepoints starting at i
        var count: usize = 0;
        var p = i;
        while (t.at(p)) |nc| {
            if (!isNumber(nc.cp)) break;
            count += 1;
            p += nc.len;
        }
        const take: usize = if (count % 3 == 0) 3 else (count % 3);
        var j = i;
        for (0..take) |_| {
            const nc = t.at(j).?;
            j += nc.len;
        }
        return j;
    }

    // 4. " ?[^\s\p{L}\p{N}]+[\r\n/]*"
    {
        var start = i;
        if (c.cp == ' ') {
            start = i + c.len;
        }
        if (t.is(start, isPunct)) |_| {
            var e = t.run(start, isPunct);
            while (t.at(e)) |nc| {
                if (nc.cp == '\r' or nc.cp == '\n' or nc.cp == '/') {
                    e += nc.len;
                } else break;
            }
            return e;
        }
    }

    // 5. \s*[\r\n]+
    if (unicode.isSpace(c.cp)) {
        var j = i;
        var last_nl: ?usize = null;
        while (t.at(j)) |nc| {
            if (!unicode.isSpace(nc.cp)) break;
            if (nc.cp == '\r' or nc.cp == '\n') {
                last_nl = j + nc.len;
            }
            j += nc.len;
        }
        if (last_nl) |nl_end| return nl_end;

        // 6. \s+(?!\S) — all trailing whitespace except the last char before a non-space
        if (j < t.s.len) {
            // Backtrack one space codepoint if we consumed >= 2 spaces
            var prev = i;
            var cur = i;
            while (cur < j) {
                prev = cur;
                cur += t.at(cur).?.len;
            }
            if (prev > i) return prev;
        }
        // 7. \s+
        return j;
    }

    return i + c.len;
}

pub const Tekken = struct {
    gpa: Allocator,
    num_special: u32,
    vocab_size: u32,
    bos_id: u32,
    eos_id: u32,
    // id -> decoded bytes (for id < num_special: special token str; for id >= num_special: raw bytes)
    id_to_bytes: [][]u8,
    // raw bytes -> merge rank (0 .. vocab.len-1); token_id = num_special + rank
    bytes_to_rank: std.StringHashMapUnmanaged(u32),
    // special token str -> id
    special_to_id: std.StringHashMapUnmanaged(u32),

    pub fn load(gpa: Allocator, model_dir: []const u8) !Tekken {
        const path = try std.fs.path.join(gpa, &.{ model_dir, "tekken.json" });
        defer gpa.free(path);
        const raw = try config.readFileAlloc(gpa, path);
        defer gpa.free(raw);

        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        const cfg = root.get("config").?.object;
        const num_special: u32 = @intCast(cfg.get("default_num_special_tokens").?.integer);
        const vocab_size: u32 = @intCast(cfg.get("default_vocab_size").?.integer);

        const id_to_bytes = try gpa.alloc([]u8, vocab_size);
        @memset(id_to_bytes, &.{});
        var bytes_to_rank: std.StringHashMapUnmanaged(u32) = .empty;
        try bytes_to_rank.ensureTotalCapacity(gpa, vocab_size);
        var special_to_id: std.StringHashMapUnmanaged(u32) = .empty;

        if (root.get("special_tokens")) |st_val| {
            for (st_val.array.items) |item| {
                const obj = item.object;
                const r: u32 = @intCast(obj.get("rank").?.integer);
                const s = obj.get("token_str").?.string;
                if (r < vocab_size) {
                    const dup = try gpa.dupe(u8, s);
                    id_to_bytes[r] = dup;
                    try special_to_id.put(gpa, dup, r);
                }
            }
        }

        const vocab_arr = root.get("vocab").?.array.items;
        const b64 = std.base64.standard.Decoder;
        for (vocab_arr) |item| {
            const obj = item.object;
            const rank: u32 = @intCast(obj.get("rank").?.integer);
            const id = num_special + rank;
            if (id >= vocab_size) continue;
            const b64_str = obj.get("token_bytes").?.string;
            const dec_len = try b64.calcSizeForSlice(b64_str);
            const dec = try gpa.alloc(u8, dec_len);
            try b64.decode(dec, b64_str);
            id_to_bytes[id] = dec;
            try bytes_to_rank.put(gpa, dec, rank);
        }

        return .{
            .gpa = gpa,
            .num_special = num_special,
            .vocab_size = vocab_size,
            .bos_id = 1,
            .eos_id = 2,
            .id_to_bytes = id_to_bytes,
            .bytes_to_rank = bytes_to_rank,
            .special_to_id = special_to_id,
        };
    }

    pub fn deinit(self: *Tekken) void {
        for (self.id_to_bytes) |s| {
            if (s.len > 0) self.gpa.free(s);
        }
        self.gpa.free(self.id_to_bytes);
        self.bytes_to_rank.deinit(self.gpa);
        self.special_to_id.deinit(self.gpa);
        self.* = undefined;
    }

    fn encodePiece(self: *const Tekken, piece: []const u8, out: *std.ArrayListUnmanaged(u32)) !void {
        if (piece.len == 0) return;
        if (self.bytes_to_rank.get(piece)) |rank| {
            try out.append(self.gpa, self.num_special + rank);
            return;
        }
        // Standard Tiktoken byte-pair merge: parts[i] = byte offset of i-th part
        const max_parts = piece.len + 1;
        var offsets = try self.gpa.alloc(usize, max_parts);
        defer self.gpa.free(offsets);
        var ranks = try self.gpa.alloc(u32, max_parts);
        defer self.gpa.free(ranks);

        const INF: u32 = std.math.maxInt(u32);
        var n_parts: usize = piece.len + 1;
        for (0..n_parts) |i| offsets[i] = i;

        for (0..n_parts - 2) |i| {
            ranks[i] = self.bytes_to_rank.get(piece[offsets[i]..offsets[i + 2]]) orelse INF;
        }
        ranks[n_parts - 2] = INF;
        ranks[n_parts - 1] = INF;

        while (n_parts > 2) {
            var best_rank: u32 = INF;
            var best_i: usize = 0;
            for (0..n_parts - 2) |i| {
                if (ranks[i] < best_rank) {
                    best_rank = ranks[i];
                    best_i = i;
                }
            }
            if (best_rank == INF) break;

            // Merge best_i and best_i + 1 by removing offsets[best_i + 1]
            std.mem.copyForwards(usize, offsets[best_i + 1 .. n_parts - 1], offsets[best_i + 2 .. n_parts]);
            std.mem.copyForwards(u32, ranks[best_i + 1 .. n_parts - 1], ranks[best_i + 2 .. n_parts]);
            n_parts -= 1;

            // Recompute ranks around best_i
            if (best_i > 0) {
                ranks[best_i - 1] = self.bytes_to_rank.get(piece[offsets[best_i - 1]..offsets[best_i + 1]]) orelse INF;
            }
            if (best_i + 2 < n_parts) {
                ranks[best_i] = self.bytes_to_rank.get(piece[offsets[best_i]..offsets[best_i + 2]]) orelse INF;
            } else {
                ranks[best_i] = INF;
            }
        }

        for (0..n_parts - 1) |i| {
            const sub = piece[offsets[i]..offsets[i + 1]];
            const rank = self.bytes_to_rank.get(sub) orelse return error.MissingByteToken;
            try out.append(self.gpa, self.num_special + rank);
        }
    }

    pub fn encode(self: *const Tekken, text: []const u8, add_bos: bool) ![]u32 {
        var out: std.ArrayListUnmanaged(u32) = .empty;
        errdefer out.deinit(self.gpa);
        if (add_bos) try out.append(self.gpa, self.bos_id);

        const t: Text = .{ .s = text };
        var i: usize = 0;
        while (i < text.len) {
            const e = nextPiece(t, i);
            try self.encodePiece(text[i..e], &out);
            i = e;
        }
        return try out.toOwnedSlice(self.gpa);
    }

    pub fn decode(self: *const Tekken, ids: []const u32, skip_special: bool) ![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(self.gpa);
        for (ids) |id| {
            if (skip_special and id < self.num_special) continue;
            if (id < self.id_to_bytes.len) {
                try out.appendSlice(self.gpa, self.id_to_bytes[id]);
            }
        }
        return try out.toOwnedSlice(self.gpa);
    }

    pub fn tokenBytes(self: *const Tekken, id: u32) []const u8 {
        if (id < self.id_to_bytes.len) return self.id_to_bytes[id];
        return "";
    }

    pub const ChatMessage = struct {
        role: []const u8,
        content: []const u8,
    };

    pub fn encodeMessages(self: *const Tekken, messages: []const ChatMessage, reasoning_effort: ?[]const u8) ![]u32 {
        var out: std.ArrayListUnmanaged(u32) = .empty;
        errdefer out.deinit(self.gpa);
        try out.append(self.gpa, self.bos_id); // <s> = 1

        // 1. Optional system prompt(s) first
        for (messages) |msg| {
            if (std.mem.eql(u8, msg.role, "system") and msg.content.len > 0) {
                try out.append(self.gpa, 17); // [SYSTEM_PROMPT]
                const s_ids = try self.encode(msg.content, false);
                defer self.gpa.free(s_ids);
                try out.appendSlice(self.gpa, s_ids);
                try out.append(self.gpa, 18); // [/SYSTEM_PROMPT]
            }
        }

        // 2. [MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS] (exact mistral-common v15!)
        const eff = reasoning_effort orelse "high";
        if (!std.mem.eql(u8, eff, "none")) {
            try out.append(self.gpa, 36); // [MODEL_SETTINGS]
            var buf: [64]u8 = undefined;
            const json_s = try std.fmt.bufPrint(&buf, "{{\"reasoning_effort\": \"{s}\"}}", .{eff});
            const m_ids = try self.encode(json_s, false);
            defer self.gpa.free(m_ids);
            try out.appendSlice(self.gpa, m_ids);
            try out.append(self.gpa, 37); // [/MODEL_SETTINGS]
        }

        // 3. Conversation turns (user -> [INST]...[/INST], assistant -> text + </s>)
        for (messages) |msg| {
            if (std.mem.eql(u8, msg.role, "user")) {
                try out.append(self.gpa, 3); // [INST]
                const u_ids = try self.encode(msg.content, false);
                defer self.gpa.free(u_ids);
                try out.appendSlice(self.gpa, u_ids);
                try out.append(self.gpa, 4); // [/INST]
            } else if (std.mem.eql(u8, msg.role, "assistant")) {
                const a_ids = try self.encode(msg.content, false);
                defer self.gpa.free(a_ids);
                try out.appendSlice(self.gpa, a_ids);
                try out.append(self.gpa, self.eos_id); // </s> = 2
            }
        }
        return try out.toOwnedSlice(self.gpa);
    }

    pub fn encodeChat(self: *const Tekken, system: ?[]const u8, user: []const u8) ![]u32 {
        var msgs: [2]ChatMessage = undefined;
        var n: usize = 0;
        if (system) |sys| {
            if (sys.len > 0) {
                msgs[n] = .{ .role = "system", .content = sys };
                n += 1;
            }
        }
        msgs[n] = .{ .role = "user", .content = user };
        n += 1;
        return try self.encodeMessages(msgs[0..n], "low");
    }

    pub fn buildDraftShortlist(self: *const Tekken, gpa: Allocator, max_n: usize) ![]u32 {
        const cap = @min(max_n, @as(usize, self.vocab_size));
        var list: std.ArrayListUnmanaged(u32) = .empty;
        errdefer list.deinit(gpa);
        try list.ensureTotalCapacity(gpa, cap);

        // Always keep all special tokens (0..num_special-1) and 256 raw byte tokens
        const base_keep = @min(@as(usize, self.num_special) + 256, cap);
        for (0..base_keep) |id| {
            try list.append(gpa, @intCast(id));
        }

        // Add frequency-ordered Latin/ASCII/European/Code/Math BPE merges up to cap
        var id: usize = base_keep;
        while (id < self.vocab_size and list.items.len < cap) : (id += 1) {
            const bytes = self.id_to_bytes[id];
            var ok = true;
            var bi: usize = 0;
            while (bi < bytes.len) {
                const b = bytes[bi];
                if (b < 0x80) {
                    bi += 1;
                } else if (b >= 0xC2 and b <= 0xC9 and bi + 1 < bytes.len and (bytes[bi + 1] & 0xC0) == 0x80) {
                    // Latin-1 Supplement / Latin Extended-A/B (German umlauts, French/Spanish/etc.)
                    bi += 2;
                } else if (b == 0xE2 and bi + 2 < bytes.len and (bytes[bi + 1] & 0xC0) == 0x80 and (bytes[bi + 2] & 0xC0) == 0x80) {
                    // General punctuation, Euro sign, arrows, math operators (U+2000..U+2FFF)
                    bi += 3;
                } else {
                    ok = false;
                    break;
                }
            }
            if (ok) try list.append(gpa, @intCast(id));
        }
        // If still under cap, fill with lowest remaining ranks
        if (list.items.len < cap) {
            var present = try gpa.alloc(bool, self.vocab_size);
            defer gpa.free(present);
            @memset(present, false);
            for (list.items) |v| present[v] = true;
            var rid: usize = base_keep;
            while (rid < self.vocab_size and list.items.len < cap) : (rid += 1) {
                if (!present[rid]) try list.append(gpa, @intCast(rid));
            }
            std.mem.sort(u32, list.items, {}, std.sort.asc(u32));
        }
        return try list.toOwnedSlice(gpa);
    }
};
