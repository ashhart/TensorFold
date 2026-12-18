//! Score-ranked Metaspace merges: the heap path gives the ids the quadratic scan gave, NaN and ties included.
const std = @import("std");
const tokenizer = @import("tokenizer.zig");
const Tokenizer = tokenizer.Tokenizer;
const bpe = @import("tokenizer_bpe.zig");
const os = @import("os.zig");

// encodeMetaspaceBpe as it was before the heap path, kept verbatim as the exactness reference.
fn legacyMetaspace(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
    if (text.len == 0) return;
    const meta = "\xE2\x96\x81";
    const spaces = std.mem.count(u8, text, " ");
    const add_prefix = self.add_prefix_space and text[0] != ' ';
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.ensureTotalCapacity(a, text.len + spaces * 2 + @as(usize, if (add_prefix) meta.len else 0));
    if (add_prefix) buf.appendSliceAssumeCapacity(meta);
    for (text) |c| {
        if (c == ' ') {
            buf.appendSliceAssumeCapacity(meta);
        } else {
            buf.appendAssumeCapacity(c);
        }
    }
    var syms: std.ArrayList(bpe.Sym) = .empty;
    defer syms.deinit(a);
    try syms.ensureTotalCapacity(a, buf.items.len);
    var i: usize = 0;
    while (i < buf.items.len) {
        const clen = std.unicode.utf8ByteSequenceLength(buf.items[i]) catch 1;
        const slen = @min(clen, buf.items.len - i);
        const slice = buf.items[i .. i + slen];
        if (self.piece_to_id.get(slice)) |id| {
            syms.appendAssumeCapacity(.{ .id = id, .start = i, .len = slen });
        } else {
            for (0..slen) |bi| {
                syms.appendAssumeCapacity(.{ .id = self.byte_token_id[buf.items[i + bi]], .start = i + bi, .len = 1 });
            }
        }
        i += slen;
    }
    const use_scores = self.merges.count() == 0 and self.scores.len > 0 and self.scores.len == self.vocab_size;
    if (!use_scores) {
        if (syms.items.len <= bpe.small_threshold) {
            try bpe.mergeSmall(a, buf.items, syms.items, &self.merges, &self.piece_to_id, out);
        } else {
            try bpe.mergeHeap(a, buf.items, syms.items, &self.merges, &self.piece_to_id, out);
        }
        return;
    }
    while (syms.items.len >= 2) {
        var best_score: f32 = -std.math.inf(f32);
        var best_idx: usize = std.math.maxInt(usize);
        var best_id: u32 = 0;
        for (0..syms.items.len - 1) |k| {
            const m_start = syms.items[k].start;
            const m_len = syms.items[k].len + syms.items[k + 1].len;
            if (self.piece_to_id.get(buf.items[m_start .. m_start + m_len])) |mid| {
                if (mid < self.scores.len) {
                    const sc = self.scores[mid];
                    if (best_idx == std.math.maxInt(usize) or sc > best_score) {
                        best_score = sc;
                        best_idx = k;
                        best_id = mid;
                    }
                }
            }
        }
        if (best_idx == std.math.maxInt(usize)) break;
        const merged_start = syms.items[best_idx].start;
        const merged_len = syms.items[best_idx].len + syms.items[best_idx + 1].len;
        syms.items[best_idx] = .{ .id = best_id, .start = merged_start, .len = merged_len };
        _ = syms.orderedRemove(best_idx + 1);
    }
    for (syms.items) |s| try out.append(a, s.id);
}

const pieces = [_][]const u8{ "a", "b", "\xE2\x96\x81" };

/// A Metaspace vocabulary: every string of up to `max_n` symbols over a, b and the space mark, some dropped.
fn scoreTokenizer(a: std.mem.Allocator, rng: std.Random, drop_pct: u8, max_n: usize) !Tokenizer {
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try body.appendSlice(a, "{\"pre_tokenizer\":{\"type\":\"Metaspace\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0");
    var id: u32 = 1;
    var word: [16]u8 = undefined;
    for (1..max_n + 1) |n| {
        var count: usize = 1;
        for (0..n) |_| count *= pieces.len;
        for (0..count) |code| {
            var len: usize = 0;
            var c = code;
            for (0..n) |_| {
                const p = pieces[c % pieces.len];
                @memcpy(word[len..][0..p.len], p);
                len += p.len;
                c /= pieces.len;
            }
            if (n > 1 and rng.uintLessThan(u8, 100) < drop_pct) continue;
            var line: [48]u8 = undefined;
            try body.appendSlice(a, try std.fmt.bufPrint(&line, ",\"{s}\":{d}", .{ word[0..len], id }));
            id += 1;
        }
    }
    try body.appendSlice(a, "},\"merges\":[]}}");
    var tok = try Tokenizer.loadFromSlice(a, body.items);
    errdefer tok.deinit();
    tok.add_prefix_space = false;
    tok.scores = try a.alloc(f32, tok.vocab_size);
    return tok;
}

const score_pool = [_]f32{ std.math.nan(f32), -std.math.inf(f32), std.math.inf(f32), -1.0, 0.0, -0.0, 1.0, 2.0, 2.0 };

fn expectParity(tok: *const Tokenizer, a: std.mem.Allocator, text: []const u8) !void {
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    try legacyMetaspace(tok, a, text, &want);
    try tok.encodeMetaspaceBpe(a, text, &got);
    try std.testing.expectEqualSlices(u32, want.items, got.items);
}

fn setScore(tok: *Tokenizer, piece: []const u8, value: f32) void {
    tok.scores[tok.piece_to_id.get(piece).?] = value;
}

/// 40 unmergeable bytes so the input takes the heap path, then the given tail.
fn padded(comptime tail: []const u8) []const u8 {
    return "cccccccccccccccccccccccccccccccccccccccc" ++ tail;
}

test "score merges: a NaN on the leftmost mergeable pair wins and a later NaN never does" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(1);
    var tok = try scoreTokenizer(a, prng.random(), 0, 2);
    defer tok.deinit();
    @memset(tok.scores, 0.0);
    setScore(&tok, "ab", std.math.nan(f32));
    setScore(&tok, "ba", 5.0);
    setScore(&tok, "bb", std.math.nan(f32));
    for ([_][]const u8{ padded("abab"), padded("bbab"), padded("baba"), padded("aabb"), padded("ba") }) |text| {
        try expectParity(&tok, a, text);
    }
    const id = struct {
        fn of(t: *const Tokenizer, piece: []const u8) u32 {
            return t.piece_to_id.get(piece).?;
        }
    }.of;
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    try tok.encodeMetaspaceBpe(a, padded("aba"), &got);
    try std.testing.expectEqualSlices(u32, &.{ id(&tok, "ab"), id(&tok, "a") }, got.items[got.items.len - 2 ..]);
    got.clearRetainingCapacity();
    try tok.encodeMetaspaceBpe(a, padded("bab"), &got);
    try std.testing.expectEqualSlices(u32, &.{ id(&tok, "ba"), id(&tok, "b") }, got.items[got.items.len - 2 ..]);
}

test "score merges: equal scores, signed zeros and infinities merge leftmost first" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(2);
    var tok = try scoreTokenizer(a, prng.random(), 0, 4);
    defer tok.deinit();
    for (tok.scores, 0..) |*sc, i| sc.* = score_pool[1 + i % (score_pool.len - 1)];
    setScore(&tok, "aa", -0.0);
    setScore(&tok, "bb", 0.0);
    for ([_][]const u8{ padded("aabb"), padded("bbaa"), padded("a b a b"), padded("abba abba") }) |text| {
        try expectParity(&tok, a, text);
    }
}

test "score merges: random vocabularies, scores and texts match the quadratic scan" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5C0E_2026);
    const rng = prng.random();
    var text: [320]u8 = undefined;
    for (0..60) |round| {
        var tok = try scoreTokenizer(a, rng, @intCast(round % 4 * 15), 4);
        defer tok.deinit();
        tok.add_prefix_space = round % 2 == 0;
        for (tok.scores) |*sc| {
            sc.* = if (round % 3 == 0) rng.float(f32) else score_pool[rng.uintLessThan(usize, score_pool.len)];
        }
        for (0..50) |_| {
            const n = rng.uintLessThan(usize, text.len);
            for (text[0..n]) |*ch| ch.* = "ab ac"[rng.uintLessThan(usize, 5)];
            try expectParity(&tok, a, text[0..n]);
        }
    }
}

fn encodeOnce(a: std.mem.Allocator, tok: *const Tokenizer, text: []const u8) !void {
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try tok.encodeMetaspaceBpe(a, text, &out);
}

test "score merges: every allocation refusal releases the heap path's scratch" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    var tok = try scoreTokenizer(a, prng.random(), 10, 4);
    defer tok.deinit();
    for (tok.scores, 0..) |*sc, i| sc.* = @floatFromInt(i % 7);
    var refused: usize = 0;
    for (0..256) |fail_at| {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_at });
        encodeOnce(failing.allocator(), &tok, padded("abab ba ab bbaa")) catch {
            refused += 1;
        };
    }
    try std.testing.expect(refused > 0);
}

test "score merges: a 16 KiB prompt stays within a linearithmic time budget" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(4);
    var tok = try scoreTokenizer(a, prng.random(), 0, 4);
    defer tok.deinit();
    for (tok.scores, 0..) |*sc, i| sc.* = @floatFromInt(i);
    const text = try a.alloc(u8, 16 * 1024);
    defer a.free(text);
    for (text, 0..) |*ch, i| ch.* = "abab ba"[i % 7];
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    // os.nowNs: QueryPerformanceCounter on Windows, where std.c has no clock_gettime clock ids
    const t0 = os.nowNs();
    try tok.encodeMetaspaceBpe(a, text, &out);
    try std.testing.expect(os.nowNs() - t0 < 1500 * std.time.ns_per_ms);
    try std.testing.expect(out.items.len > 0 and out.items.len < text.len);
}
