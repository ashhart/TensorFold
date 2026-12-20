//! Pure-Zig GGUF tokenizer encoding routines: ByteLevel BPE, SPM merge/score BPE and Unigram Viterbi.
const std = @import("std");
const tok = @import("gguf_tokenizer.zig");
const Allocator = std.mem.Allocator;

const Sym = struct { id: u32, start: usize, len: usize, prev: i32, next: i32, alive: bool = true };
const RankCand = struct { rank: u32, pos: u32, id: u32 };
const ScoreCand = struct { score: f32, pos: u32, id: u32 };

fn rankOrder(_: void, x: RankCand, y: RankCand) std.math.Order {
    if (x.rank != y.rank) return std.math.order(x.rank, y.rank);
    return std.math.order(x.pos, y.pos);
}

fn scoreOrder(_: void, x: ScoreCand, y: ScoreCand) std.math.Order {
    if (x.score != y.score) return std.math.order(y.score, x.score);
    return std.math.order(x.pos, y.pos);
}

/// Encodes plain text without matching special/added tokens into `out`.
pub fn encodePlainInto(self: *const tok.Tokenizer, a: Allocator, text: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
    if (text.len == 0) return;
    switch (self.meta.model_kind) {
        .gpt2 => try encodeGpt2(self, a, text, out),
        .llama_merges, .llama_scores => try encodeSpm(self, a, text, out),
        .t5 => try encodeUnigram(self, a, text, out),
    }
}

fn runRankBpe(self: *const tok.Tokenizer, a: Allocator, syms: []Sym, out: *std.ArrayList(u32)) Allocator.Error!void {
    if (syms.len == 0) return;
    for (syms, 0..) |*s, k| {
        s.prev = @as(i32, @intCast(k)) - 1;
        s.next = if (k + 1 < syms.len) @intCast(k + 1) else -1;
    }
    var pq = std.PriorityQueue(RankCand, void, rankOrder).empty;
    defer pq.deinit(a);
    for (0..syms.len -| 1) |k| {
        const key = (@as(u64, syms[k].id) << 32) | syms[k + 1].id;
        if (self.merges.get(key)) |mv| try pq.push(a, .{ .rank = mv.rank, .pos = @intCast(k), .id = mv.id });
    }
    while (pq.pop()) |top| {
        const s = &syms[top.pos];
        if (!s.alive or s.next < 0) continue;
        const r: usize = @intCast(s.next);
        const mv = self.merges.get((@as(u64, s.id) << 32) | syms[r].id) orelse continue;
        if (mv.id != top.id) continue;
        s.id = top.id;
        s.len += syms[r].len;
        s.next = syms[r].next;
        syms[r].alive = false;
        if (s.next >= 0) syms[@intCast(s.next)].prev = @intCast(top.pos);
        if (s.prev >= 0) {
            const p: usize = @intCast(s.prev);
            if (self.merges.get((@as(u64, syms[p].id) << 32) | s.id)) |m|
                try pq.push(a, .{ .rank = m.rank, .pos = @intCast(p), .id = m.id });
        }
        if (s.next >= 0) {
            const n: usize = @intCast(s.next);
            if (self.merges.get((@as(u64, s.id) << 32) | syms[n].id)) |m|
                try pq.push(a, .{ .rank = m.rank, .pos = top.pos, .id = m.id });
        }
    }
    for (syms) |s| if (s.alive) try out.append(a, s.id);
}

fn runScoreBpe(self: *const tok.Tokenizer, a: Allocator, buf: []const u8, syms: []Sym, out: *std.ArrayList(u32)) Allocator.Error!void {
    if (syms.len == 0) return;
    for (syms, 0..) |*s, k| {
        s.prev = @as(i32, @intCast(k)) - 1;
        s.next = if (k + 1 < syms.len) @intCast(k + 1) else -1;
    }
    var pq = std.PriorityQueue(ScoreCand, void, scoreOrder).empty;
    defer pq.deinit(a);
    for (0..syms.len -| 1) |k| {
        const span = buf[syms[k].start .. syms[k].start + syms[k].len + syms[k + 1].len];
        if (self.vocab.get(span)) |mid| {
            if (self.token_types[mid] != 3) try pq.push(a, .{ .score = self.scores[mid], .pos = @intCast(k), .id = mid });
        }
    }
    while (pq.pop()) |top| {
        const s = &syms[top.pos];
        if (!s.alive or s.next < 0) continue;
        const r: usize = @intCast(s.next);
        const span = buf[s.start .. s.start + s.len + syms[r].len];
        const mid = self.vocab.get(span) orelse continue;
        if (mid != top.id) continue;
        s.id = mid;
        s.len += syms[r].len;
        s.next = syms[r].next;
        syms[r].alive = false;
        if (s.next >= 0) syms[@intCast(s.next)].prev = @intCast(top.pos);
        if (s.prev >= 0) {
            const p: usize = @intCast(s.prev);
            const ps = buf[syms[p].start .. syms[p].start + syms[p].len + s.len];
            if (self.vocab.get(ps)) |pm| if (self.token_types[pm] != 3)
                try pq.push(a, .{ .score = self.scores[pm], .pos = @intCast(p), .id = pm });
        }
        if (s.next >= 0) {
            const n: usize = @intCast(s.next);
            const ns = buf[s.start .. s.start + s.len + syms[n].len];
            if (self.vocab.get(ns)) |nm| if (self.token_types[nm] != 3)
                try pq.push(a, .{ .score = self.scores[nm], .pos = top.pos, .id = nm });
        }
    }
    for (syms) |s| if (s.alive) try out.append(a, s.id);
}

fn nextGpt2Chunk(text: []const u8, start: usize, max_digits: usize) usize {
    var i = start;
    if (i >= text.len) return i;
    if (text[i] == '\'' and i + 1 < text.len) {
        const c = std.ascii.toLower(text[i + 1]);
        if (c == 's' or c == 't' or c == 'm' or c == 'd') return i + 2;
        if (i + 2 < text.len) {
            const c2 = std.ascii.toLower(text[i + 2]);
            if ((c == 'r' and c2 == 'e') or (c == 'v' and c2 == 'e') or (c == 'l' and c2 == 'l')) return i + 3;
        }
    }
    if (text[i] == ' ' and i + 1 < text.len and (std.ascii.isAlphabetic(text[i + 1]) or text[i + 1] >= 0x80)) {
        i += 1;
        while (i < text.len and (std.ascii.isAlphabetic(text[i]) or text[i] >= 0x80)) : (i += 1) {}
        return i;
    }
    if (std.ascii.isAlphabetic(text[i]) or text[i] >= 0x80) {
        while (i < text.len and (std.ascii.isAlphabetic(text[i]) or text[i] >= 0x80)) : (i += 1) {}
        return i;
    }
    if (std.ascii.isDigit(text[i])) {
        var count: usize = 0;
        while (i < text.len and std.ascii.isDigit(text[i]) and (max_digits == 0 or count < max_digits)) : ({
            i += 1;
            count += 1;
        }) {}
        return i;
    }
    if (std.ascii.isWhitespace(text[i])) {
        while (i < text.len and std.ascii.isWhitespace(text[i])) : (i += 1) {}
        return i;
    }
    while (i < text.len and !std.ascii.isAlphanumeric(text[i]) and !std.ascii.isWhitespace(text[i]) and text[i] < 0x80) : (i += 1) {}
    return i;
}

fn encodeGpt2(self: *const tok.Tokenizer, a: Allocator, text: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
    var pos: usize = 0;
    var syms: std.ArrayList(Sym) = .empty;
    defer syms.deinit(a);
    while (pos < text.len) {
        const end = nextGpt2Chunk(text, pos, self.max_digit_run);
        const chunk = text[pos..end];
        pos = end;
        syms.clearRetainingCapacity();
        for (chunk) |b| {
            const id = self.byte_ids[b] orelse self.meta.unk_id orelse 0;
            try syms.append(a, .{ .id = id, .start = 0, .len = 1, .prev = -1, .next = -1 });
        }
        try runRankBpe(self, a, syms.items, out);
    }
}

fn prepareMetaspace(self: *const tok.Tokenizer, a: Allocator, text: []const u8) Allocator.Error![]u8 {
    const meta_sp = "\xE2\x96\x81";
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    const add_prefix = self.meta.add_space_prefix and text.len > 0 and text[0] != ' ';
    if (add_prefix) try buf.appendSlice(a, meta_sp);
    for (text) |c| {
        if (c == ' ') try buf.appendSlice(a, meta_sp) else try buf.append(a, c);
    }
    return buf.toOwnedSlice(a);
}

fn encodeSpm(self: *const tok.Tokenizer, a: Allocator, text: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
    const buf = try prepareMetaspace(self, a, text);
    defer a.free(buf);
    var syms: std.ArrayList(Sym) = .empty;
    defer syms.deinit(a);
    var i: usize = 0;
    while (i < buf.len) {
        const clen = std.unicode.utf8ByteSequenceLength(buf[i]) catch 1;
        const slen = @min(clen, buf.len - i);
        const slice = buf[i .. i + slen];
        if (self.vocab.get(slice)) |id| {
            try syms.append(a, .{ .id = id, .start = i, .len = slen, .prev = -1, .next = -1 });
        } else {
            for (0..slen) |bi| {
                const bid = self.byte_ids[buf[i + bi]] orelse self.meta.unk_id orelse 0;
                try syms.append(a, .{ .id = bid, .start = i + bi, .len = 1, .prev = -1, .next = -1 });
            }
        }
        i += slen;
    }
    if (self.meta.model_kind == .llama_merges) {
        try runRankBpe(self, a, syms.items, out);
    } else {
        try runScoreBpe(self, a, buf, syms.items, out);
    }
}

fn encodeUnigram(self: *const tok.Tokenizer, a: Allocator, text: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
    const buf = try prepareMetaspace(self, a, text);
    defer a.free(buf);
    const n = buf.len;
    const best_score = try a.alloc(f64, n + 1);
    defer a.free(best_score);
    const best_prev = try a.alloc(usize, n + 1);
    defer a.free(best_prev);
    const best_id = try a.alloc(u32, n + 1);
    defer a.free(best_id);
    @memset(best_score, -std.math.inf(f64));
    best_score[0] = 0.0;
    for (0..n) |i| {
        if (!std.math.isFinite(best_score[i])) continue;
        const clen = @min(std.unicode.utf8ByteSequenceLength(buf[i]) catch 1, n - i);
        var matched = false;
        var j = i + clen;
        while (j <= n) {
            if (self.vocab.get(buf[i..j])) |id| {
                if (self.token_types[id] != 3) {
                    const cand = best_score[i] + @as(f64, self.scores[id]);
                    if (cand > best_score[j]) {
                        best_score[j] = cand;
                        best_prev[j] = i;
                        best_id[j] = id;
                    }
                    matched = true;
                }
            }
            if (j == n) break;
            j += @min(std.unicode.utf8ByteSequenceLength(buf[j]) catch 1, n - j);
        }
        if (!matched) {
            const unk = self.byte_ids[buf[i]] orelse self.meta.unk_id orelse 0;
            const cand = best_score[i] - 100.0;
            if (cand > best_score[i + 1]) {
                best_score[i + 1] = cand;
                best_prev[i + 1] = i;
                best_id[i + 1] = unk;
            }
        }
    }
    var rev: std.ArrayList(u32) = .empty;
    defer rev.deinit(a);
    var cur = n;
    while (cur > 0) {
        try rev.append(a, best_id[cur]);
        cur = best_prev[cur];
    }
    std.mem.reverse(u32, rev.items);
    try out.appendSlice(a, rev.items);
}
