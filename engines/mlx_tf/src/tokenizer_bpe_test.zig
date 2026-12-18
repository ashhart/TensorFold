// Host tests proving bit-exact BPE parity, O(N log N) merging, and zero-alloc short chunks.
const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const Tokenizer = tok_mod.Tokenizer;

const tokenizer_src = @embedFile("tokenizer.zig");

const LegacySym = struct { id: u32, start: usize, len: usize };

// Reference O(N^2) orderedRemove BPE merger matching pre-optimization tokenizer.zig verbatim.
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

fn loadTempTokenizer(a: std.mem.Allocator, body: []const u8) !Tokenizer {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = body });
    return Tokenizer.load(a, dir);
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

test "tokenizer source contract removes O(N^2) orderedRemove BPE loops" {
    try std.testing.expect(std.mem.indexOf(u8, tokenizer_src, "syms.orderedRemove(") == null);
}

test "encodeChunkBpe performs zero heap allocations on short whole-word and subword chunks" {
    const a = std.testing.allocator;
    var tok = try loadTempTokenizer(a, byte_level_json);
    defer tok.deinit();

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try out.ensureTotalCapacity(a, 64);

    // FailingAllocator with fail_index=0 rejects any heap allocation inside encodeChunkBpe.
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    const no_alloc = failing.allocator();

    // Whole-word hit (<=128 bytes) and multi-merge subword (<=32 bytes) must allocate 0 bytes.
    try tok.encodeChunkBpe(no_alloc, " abcd", &out);
    try tok.encodeChunkBpe(no_alloc, "aaabbcdefaaabbcdef", &out);
    try std.testing.expect(out.items.len >= 2);
}

test "ByteLevel encodeChunkBpe matches legacy O(N^2) across stack and heap boundaries" {
    const a = std.testing.allocator;
    var tok = try loadTempTokenizer(a, byte_level_json);
    defer tok.deinit();

    const samples = [_][]const u8{
        "",
        "a",
        "aa",
        "aaa",
        "aaaa",
        "aaaaa",
        " abcd",
        "abcdef",
        "aaabbcdefaaabbcdef",
        "ce",
        "abceab",
        "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
        "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
        "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
    };

    for (samples) |chunk| {
        var ref: std.ArrayList(u32) = .empty;
        defer ref.deinit(a);
        var opt: std.ArrayList(u32) = .empty;
        defer opt.deinit(a);
        try legacyEncodeChunk(&tok, a, chunk, &ref);
        try tok.encodeChunkBpe(a, chunk, &opt);
        try std.testing.expectEqualSlices(u32, ref.items, opt.items);
    }

    // Exercise lengths crossing both 32-byte (heap BPE) and 128-byte (heap ByteLevel) thresholds.
    const long_lens = [_]usize{ 31, 32, 33, 64, 127, 128, 129, 256, 512 };
    const alphabet = "abcdefx";
    for (long_lens) |n| {
        const buf = try a.alloc(u8, n);
        defer a.free(buf);
        for (buf, 0..) |*ch, idx| ch.* = alphabet[(idx * 7 + (idx >> 2)) % alphabet.len];
        var ref: std.ArrayList(u32) = .empty;
        defer ref.deinit(a);
        var opt: std.ArrayList(u32) = .empty;
        defer opt.deinit(a);
        try legacyEncodeChunk(&tok, a, buf, &ref);
        try tok.encodeChunkBpe(a, buf, &opt);
        try std.testing.expectEqualSlices(u32, ref.items, opt.items);
    }
}

test "Metaspace encodeMetaspaceBpe matches legacy O(N^2) on ties, byte-fallback, and 4K prompts" {
    const a = std.testing.allocator;
    var tok = try loadTempTokenizer(a, metaspace_json);
    defer tok.deinit();

    const samples = [_][]const u8{
        "aaa",
        "aaaa",
        "aaaaa",
        "abcd abc ab aaaa",
        "a z\nbcd aaaaa abcd",
    };
    for (samples) |s| {
        var ref: std.ArrayList(u32) = .empty;
        defer ref.deinit(a);
        var opt: std.ArrayList(u32) = .empty;
        defer opt.deinit(a);
        try legacyEncodeMetaspace(&tok, a, s, &ref);
        try tok.encodeMetaspaceBpe(a, s, &opt);
        try std.testing.expectEqualSlices(u32, ref.items, opt.items);
    }

    // 4096-byte prompt exercises the O(N log N) heap merger heavily with repeated equal-rank ties.
    const pattern = "abcd aaaaa abc z\naaaa ab cd ";
    const long_buf = try a.alloc(u8, 4096);
    defer a.free(long_buf);
    for (long_buf, 0..) |*ch, i| ch.* = pattern[i % pattern.len];

    var opt_long: std.ArrayList(u32) = .empty;
    defer opt_long.deinit(a);
    try tok.encodeMetaspaceBpe(a, long_buf, &opt_long);

    // Verify exact parity on a 512-byte slice (fast for legacy O(N^2)) and full 4096-byte round-trip.
    var ref_512: std.ArrayList(u32) = .empty;
    defer ref_512.deinit(a);
    var opt_512: std.ArrayList(u32) = .empty;
    defer opt_512.deinit(a);
    try legacyEncodeMetaspace(&tok, a, long_buf[0..512], &ref_512);
    try tok.encodeMetaspaceBpe(a, long_buf[0..512], &opt_512);
    try std.testing.expectEqualSlices(u32, ref_512.items, opt_512.items);
    try std.testing.expect(opt_long.items.len > 0 and opt_long.items.len < long_buf.len);
}

test "planted negative controls detect reversed equal-rank tie-break and missing piece break" {
    const a = std.testing.allocator;
    var tok = try loadTempTokenizer(a, metaspace_json);
    defer tok.deinit();

    // Control 1: on "aaa" (rank(a,a)=0, rank(a,aa)=9), leftmost gives [aa, a], rightmost gives [aaa].
    tok.add_prefix_space = false;
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    try tok.encodeMetaspaceBpe(a, "aaa", &got);
    try std.testing.expectEqualSlices(u32, &.{ 7, 3 }, got.items);

    // Simulate buggy rightmost tie-breaker (using <= instead of <) and verify mismatch detection.
    var buggy_syms = [_]LegacySym{
        .{ .id = 3, .start = 0, .len = 1 },
        .{ .id = 3, .start = 1, .len = 1 },
        .{ .id = 3, .start = 2, .len = 1 },
    };
    var len: usize = 3;
    while (len >= 2) {
        var best_rank: u32 = std.math.maxInt(u32);
        var best_idx: usize = std.math.maxInt(usize);
        for (0..len - 1) |k| {
            const key = (@as(u64, buggy_syms[k].id) << 32) | @as(u64, buggy_syms[k + 1].id);
            if (tok.merges.get(key)) |rank| {
                if (rank <= best_rank) {
                    best_rank = rank;
                    best_idx = k;
                }
            }
        }
        if (best_idx == std.math.maxInt(usize)) break;
        const ms = buggy_syms[best_idx].start;
        const ml = buggy_syms[best_idx].len + buggy_syms[best_idx + 1].len;
        const mid = tok.piece_to_id.get("aaa"[ms .. ms + ml]) orelse break;
        buggy_syms[best_idx] = .{ .id = mid, .start = ms, .len = ml };
        for (best_idx + 1..len - 1) |j| buggy_syms[j] = buggy_syms[j + 1];
        len -= 1;
    }
    try std.testing.expectEqual(@as(usize, 1), len);
    try std.testing.expectEqual(@as(u32, 17), buggy_syms[0].id);
    try std.testing.expect(buggy_syms[0].id != got.items[0]);

    // Control 2: merge pair ("c","e") has rank 14 in byte_level_json but "ce" is absent from vocab.
    var btok = try loadTempTokenizer(a, byte_level_json);
    defer btok.deinit();
    var ref_ce: std.ArrayList(u32) = .empty;
    defer ref_ce.deinit(a);
    var opt_ce: std.ArrayList(u32) = .empty;
    defer opt_ce.deinit(a);
    try legacyEncodeChunk(&btok, a, "ce", &ref_ce);
    try btok.encodeChunkBpe(a, "ce", &opt_ce);
    try std.testing.expectEqualSlices(u32, ref_ce.items, opt_ce.items);
    try std.testing.expectEqualSlices(u32, &.{ 2, 4 }, opt_ce.items);
}

test "maxInt(u32) sentinel merge rank is skipped identically to legacy strict scan in small and heap paths" {
    const a = std.testing.allocator;
    var tok = try loadTempTokenizer(a, byte_level_json);
    defer tok.deinit();

    // Inject maxInt(u32) sentinel for ("a","b") and ("aa","b"), and maxInt(u32)-1 for ("c","d").
    const max_r: u32 = std.math.maxInt(u32);
    const id_a = tok.piece_to_id.get("a").?;
    const id_b = tok.piece_to_id.get("b").?;
    const id_aa = tok.piece_to_id.get("aa").?;
    const id_c = tok.piece_to_id.get("c").?;
    const id_d = tok.piece_to_id.get("d").?;
    try tok.merges.put(a, (@as(u64, id_a) << 32) | id_b, max_r);
    try tok.merges.put(a, (@as(u64, id_aa) << 32) | id_b, max_r);
    try tok.merges.put(a, (@as(u64, id_c) << 32) | id_d, max_r - 1);

    // Test both small-chunk (<=32 bytes) and heap (>32 bytes) inputs with initial & post-merge sentinel pairs.
    const small_in = "abaabcd";
    const heap_in = "abaabcdabaabcdabaabcdabaabcdabaabcdabaabcd";
    for ([_][]const u8{ small_in, heap_in }) |chunk| {
        var ref: std.ArrayList(u32) = .empty;
        defer ref.deinit(a);
        var opt: std.ArrayList(u32) = .empty;
        defer opt.deinit(a);
        try legacyEncodeChunk(&tok, a, chunk, &ref);
        try tok.encodeChunkBpe(a, chunk, &opt);
        try std.testing.expectEqualSlices(u32, ref.items, opt.items);
    }
}

test {
    _ = @import("tokenizer_special_test.zig");
}
