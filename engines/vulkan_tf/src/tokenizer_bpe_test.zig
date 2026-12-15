//! BPE encode checks: exact parity with the quadratic reference, allocation counts, and the unchanged score path.
const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

const LegacySym = struct { id: u32, start: usize, len: usize };

// Quadratic rank merge copied from the previous tokenizer_encode.zig, used as the exactness reference.
fn legacyMergeBpe(
    a: std.mem.Allocator,
    bytes: []const u8,
    initial: []const LegacySym,
    merges: *const std.AutoHashMapUnmanaged(u64, u32),
    piece_to_id: *const std.StringHashMapUnmanaged(u32),
    out: *std.ArrayList(u32),
) !void {
    var syms: std.ArrayList(LegacySym) = .empty;
    defer syms.deinit(a);
    try syms.appendSlice(a, initial);

    while (syms.items.len >= 2) {
        var best_rank: u32 = std.math.maxInt(u32);
        var best_idx: usize = std.math.maxInt(usize);
        for (0..syms.items.len - 1) |k| {
            const key = (@as(u64, syms.items[k].id) << 32) | @as(u64, syms.items[k + 1].id);
            if (merges.get(key)) |rank| {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_idx = k;
                }
            }
        }
        if (best_idx == std.math.maxInt(usize)) break;
        const merged_start = syms.items[best_idx].start;
        const merged_len = syms.items[best_idx].len + syms.items[best_idx + 1].len;
        const merged_id = piece_to_id.get(bytes[merged_start .. merged_start + merged_len]) orelse break;
        syms.items[best_idx] = .{ .id = merged_id, .start = merged_start, .len = merged_len };
        _ = syms.orderedRemove(best_idx + 1);
    }
    for (syms.items) |s| try out.append(a, s.id);
}

fn legacyEncodeChunk(
    tok: *const Tokenizer,
    a: std.mem.Allocator,
    chunk: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (chunk.len == 0) return;
    var bl_buf: std.ArrayList(u8) = .empty;
    defer bl_buf.deinit(a);
    for (chunk) |b| try bl_buf.appendSlice(a, tok.byte_to_u8[b][0..tok.byte_to_len[b]]);
    if (tok.piece_to_id.get(bl_buf.items)) |whole_id| {
        try out.append(a, whole_id);
        return;
    }
    var syms: std.ArrayList(LegacySym) = .empty;
    defer syms.deinit(a);
    var off: usize = 0;
    for (chunk) |b| {
        const l = tok.byte_to_len[b];
        try syms.append(a, .{ .id = tok.byte_token_id[b], .start = off, .len = l });
        off += l;
    }
    try legacyMergeBpe(a, bl_buf.items, syms.items, &tok.merges, &tok.piece_to_id, out);
}

fn legacyEncodeMetaspace(
    tok: *const Tokenizer,
    a: std.mem.Allocator,
    text: []const u8,
    out: *std.ArrayList(u32),
) !void {
    if (text.len == 0) return;
    const meta = "\xE2\x96\x81";
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    if (tok.add_prefix_space and text[0] != ' ') try buf.appendSlice(a, meta);
    for (text) |c| {
        if (c == ' ') try buf.appendSlice(a, meta) else try buf.append(a, c);
    }
    var syms: std.ArrayList(LegacySym) = .empty;
    defer syms.deinit(a);
    var i: usize = 0;
    while (i < buf.items.len) {
        const clen = std.unicode.utf8ByteSequenceLength(buf.items[i]) catch 1;
        const slen = @min(clen, buf.items.len - i);
        const slice = buf.items[i .. i + slen];
        if (tok.piece_to_id.get(slice)) |id| {
            try syms.append(a, .{ .id = id, .start = i, .len = slen });
        } else {
            for (0..slen) |bi| {
                try syms.append(a, .{ .id = tok.byte_token_id[buf.items[i + bi]], .start = i + bi, .len = 1 });
            }
        }
        i += slen;
    }
    try legacyMergeBpe(a, buf.items, syms.items, &tok.merges, &tok.piece_to_id, out);
}

const byte_level_json =
    \\{
    \\  "pre_tokenizer": {"type": "ByteLevel"},
    \\  "model": {
    \\    "type": "BPE",
    \\    "vocab": {
    \\      "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "Ġ": 6, "x": 7,
    \\      "aa": 8, "ab": 9, "bc": 10, "cd": 11, "aab": 12, "abcd": 13,
    \\      "aaaa": 14, "Ġab": 15, "Ġabcd": 16, "ef": 17, "def": 18, "abcdef": 19,
    \\      "xx": 20, "xxxx": 21, "xxxxxxxx": 22
    \\    },
    \\    "merges": [
    \\      ["a", "a"],
    \\      ["a", "b"],
    \\      ["c", "d"],
    \\      ["aa", "aa"],
    \\      ["ab", "cd"],
    \\      ["Ġ", "ab"],
    \\      ["Ġ", "abcd"],
    \\      ["aa", "b"],
    \\      ["e", "f"],
    \\      ["abcd", "ef"],
    \\      ["x", "x"],
    \\      ["xx", "xx"],
    \\      ["xxxx", "xxxx"],
    \\      ["b", "c"],
    \\      ["c", "e"]
    \\    ]
    \\  }
    \\}
;

const metaspace_json =
    \\{
    \\  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
    \\  "pre_tokenizer": {"type": "Metaspace"},
    \\  "model": {
    \\    "type": "BPE",
    \\    "vocab": {
    \\      "<0x0A>": 0, "<0x7A>": 1, "▁": 2, "a": 3, "b": 4, "c": 5, "d": 6,
    \\      "aa": 7, "ab": 8, "bc": 9, "▁a": 10, "▁ab": 11, "▁abc": 12,
    \\      "aaaa": 13, "cd": 14, "abcd": 15, "▁abcd": 16, "aaa": 17
    \\    },
    \\    "merges": [
    \\      ["a", "a"],
    \\      ["a", "b"],
    \\      ["▁", "a"],
    \\      ["▁", "ab"],
    \\      ["aa", "aa"],
    \\      ["c", "d"],
    \\      ["ab", "cd"],
    \\      ["▁", "abcd"],
    \\      ["▁ab", "c"],
    \\      ["a", "aa"]
    \\    ]
    \\  }
    \\}
;

fn expectChunkParity(tok: *const Tokenizer, a: std.mem.Allocator, chunk: []const u8) !void {
    var ref: std.ArrayList(u32) = .empty;
    defer ref.deinit(a);
    var opt: std.ArrayList(u32) = .empty;
    defer opt.deinit(a);
    try legacyEncodeChunk(tok, a, chunk, &ref);
    try tok.encodeChunkBpe(a, chunk, &opt);
    try std.testing.expectEqualSlices(u32, ref.items, opt.items);
}

fn expectMetaspaceParity(tok: *const Tokenizer, a: std.mem.Allocator, text: []const u8) !void {
    var ref: std.ArrayList(u32) = .empty;
    defer ref.deinit(a);
    var opt: std.ArrayList(u32) = .empty;
    defer opt.deinit(a);
    try legacyEncodeMetaspace(tok, a, text, &ref);
    try tok.encodeMetaspaceBpe(a, text, &opt);
    try std.testing.expectEqualSlices(u32, ref.items, opt.items);
}

test "bpe: short ByteLevel chunks encode without heap allocation" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, byte_level_json);
    defer tok.deinit();
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try out.ensureTotalCapacity(a, 64);
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try tok.encodeChunkBpe(failing.allocator(), " abcd", &out);
    try tok.encodeChunkBpe(failing.allocator(), "aaabbcdefaaabbcdef", &out);
    try tok.encodeChunkBpe(failing.allocator(), "abcdefxabcdefxabcdefxabcdefxabcd", &out);
    try std.testing.expectEqual(@as(usize, 0), failing.allocations);
    try std.testing.expect(out.items.len >= 3);
}

test "bpe: a 4 KiB Metaspace prompt sizes its buffers once" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, metaspace_json);
    defer tok.deinit();
    const pattern = "abcd aaaaa abc z\naaaa ab cd ";
    var text: [4096]u8 = undefined;
    for (&text, 0..) |*ch, i| ch.* = pattern[i % pattern.len];
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try out.ensureTotalCapacity(a, text.len);
    var counting = std.testing.FailingAllocator.init(a, .{});
    try tok.encodeMetaspaceBpe(counting.allocator(), &text, &out);
    try std.testing.expect(counting.allocations <= 4);
    try std.testing.expect(out.items.len > 0 and out.items.len < text.len);
}

test "bpe: ByteLevel chunks match the quadratic reference across stack and heap sizes" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, byte_level_json);
    defer tok.deinit();
    const samples = [_][]const u8{ "", "a", "aa", "aaa", "aaaa", "aaaaa", " abcd", "abcdef", "aaabbcdefaaabbcdef", "ce", "abceab" };
    for (samples) |chunk| try expectChunkParity(&tok, a, chunk);
    const alphabet = "abcdefx";
    for ([_]usize{ 31, 32, 33, 64, 127, 128, 129, 256, 512 }) |n| {
        const buf = try a.alloc(u8, n);
        defer a.free(buf);
        for (buf, 0..) |*ch, idx| ch.* = alphabet[(idx * 7 + (idx >> 2)) % alphabet.len];
        try expectChunkParity(&tok, a, buf);
        @memset(buf, 'x');
        try expectChunkParity(&tok, a, buf);
    }
}

test "bpe: random ByteLevel and Metaspace inputs match the quadratic reference" {
    const a = std.testing.allocator;
    var btok = try Tokenizer.loadFromSlice(a, byte_level_json);
    defer btok.deinit();
    var mtok = try Tokenizer.loadFromSlice(a, metaspace_json);
    defer mtok.deinit();
    var prng = std.Random.DefaultPrng.init(0x5A6E_2026);
    const rng = prng.random();
    var buf: [300]u8 = undefined;
    for (0..400) |round| {
        const n = rng.uintLessThan(usize, buf.len);
        const alphabet: []const u8 = if (round % 2 == 0) "abcdefx \xff" else "abcdz \n";
        for (buf[0..n]) |*ch| ch.* = alphabet[rng.uintLessThan(usize, alphabet.len)];
        mtok.add_prefix_space = round % 3 != 0;
        try expectChunkParity(&btok, a, buf[0..n]);
        try expectMetaspaceParity(&mtok, a, buf[0..n]);
    }
}

test "bpe: equal ranks merge leftmost first and an absent merged piece stops merging" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, metaspace_json);
    defer tok.deinit();
    tok.add_prefix_space = false;
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    try tok.encodeMetaspaceBpe(a, "aaa", &got);
    try std.testing.expectEqualSlices(u32, &.{ 7, 3 }, got.items);
    var btok = try Tokenizer.loadFromSlice(a, byte_level_json);
    defer btok.deinit();
    var ce: std.ArrayList(u32) = .empty;
    defer ce.deinit(a);
    try btok.encodeChunkBpe(a, "ce", &ce);
    try std.testing.expectEqualSlices(u32, &.{ 2, 4 }, ce.items);
    try expectChunkParity(&btok, a, "cecececececececececececececececececece");
}

test "bpe: maxInt merge ranks are never taken, as in the quadratic reference" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, byte_level_json);
    defer tok.deinit();
    const max_r: u32 = std.math.maxInt(u32);
    const id = struct {
        fn of(t: *const Tokenizer, piece: []const u8) u64 {
            return t.piece_to_id.get(piece).?;
        }
    }.of;
    try tok.merges.put(a, (id(&tok, "a") << 32) | id(&tok, "b"), max_r);
    try tok.merges.put(a, (id(&tok, "aa") << 32) | id(&tok, "b"), max_r);
    try tok.merges.put(a, (id(&tok, "c") << 32) | id(&tok, "d"), max_r - 1);
    try expectChunkParity(&tok, a, "abaabcd");
    try expectChunkParity(&tok, a, "abaabcdabaabcdabaabcdabaabcdabaabcdabaabcd");
}

test "bpe: score-ranked Metaspace vocabularies keep their merge order" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, metaspace_json);
    defer tok.deinit();
    tok.merges.clearRetainingCapacity();
    tok.scores = try a.alloc(f32, tok.vocab_size);
    for (tok.scores, 0..) |*sc, i| sc.* = @floatFromInt(i);
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    try tok.encodeMetaspaceBpe(a, "abcd", &got);
    try std.testing.expectEqualSlices(u32, &.{16}, got.items);
    got.clearRetainingCapacity();
    try tok.encodeMetaspaceBpe(a, "aaaaa", &got);
    try std.testing.expectEqualSlices(u32, &.{ 10, 13 }, got.items);
}
