//! Security and parity regressions for Tekken, TikToken and Unicode normalization.
const std = @import("std");
const tekken = @import("tekken.zig");
const tiktoken = @import("tiktoken.zig");
const unicode = @import("unicode.zig");

fn parseDuplicateRankTekken() !void {
    const a = std.testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(a);
    try src.appendSlice(a, "{\"config\":{\"default_num_special_tokens\":4,\"default_vocab_size\":6},\"vocab\":[");
    for (0..16) |i| {
        if (i > 0) try src.append(a, ',');
        var b64: [4]u8 = undefined;
        const raw = [_]u8{@intCast('a' + i)};
        const enc = std.base64.standard.Encoder.encode(&b64, &raw);
        try src.print(a, "{{\"rank\":0,\"token_bytes\":\"{s}\"}}", .{enc});
    }
    try src.appendSlice(a, "]}");
    var tok = try tekken.Tekken.parse(a, src.items);
    defer tok.deinit();
}

fn parseOverflowTekken() !void {
    const a = std.testing.allocator;
    const bad = "{\"config\":{\"default_num_special_tokens\":4294967295,\"default_vocab_size\":0},\"vocab\":[{\"rank\":0,\"token_bytes\":\"YQ==\"}]}";
    try std.testing.expectError(error.InvalidTekken, tekken.Tekken.parse(a, bad));
    const huge = "{\"config\":{\"default_num_special_tokens\":1000,\"default_vocab_size\":4294967295},\"vocab\":[]}";
    try std.testing.expectError(error.InvalidTekken, tekken.Tekken.parse(a, huge));
}

test "security: Tekken.parse handles duplicate ranks, oversized headers, and deep JSON without panicking" {
    const isolate = @import("sys").isolate;
    try std.testing.expectEqual(isolate.Outcome.passed, try isolate.run(parseDuplicateRankTekken, .{}));
    try std.testing.expectEqual(isolate.Outcome.passed, try isolate.run(parseOverflowTekken, .{}));
    const a = std.testing.allocator;
    const depth = 950;
    var deep = try a.alloc(u8, depth * 2 + 12);
    defer a.free(deep);
    @memcpy(deep[0..5], "{\"a\":");
    @memset(deep[5 .. 5 + depth], '[');
    @memset(deep[5 + depth .. 5 + depth * 2], ']');
    deep[5 + depth * 2] = '}';
    try std.testing.expectError(error.InvalidTekken, tekken.Tekken.parse(a, deep[0 .. 6 + depth * 2]));
}

fn refBpe(a: std.mem.Allocator, ranks: *const std.StringHashMapUnmanaged(u32), base: u32, piece: []const u8) ![]u32 {
    const inf: u32 = std.math.maxInt(u32);
    var starts: std.ArrayList(usize) = .empty;
    defer starts.deinit(a);
    for (0..piece.len + 1) |i| try starts.append(a, i);
    while (starts.items.len > 2) {
        var best_r: u32 = inf;
        var best_i: usize = 0;
        for (0..starts.items.len - 2) |i| {
            const r = ranks.get(piece[starts.items[i]..starts.items[i + 2]]) orelse inf;
            if (r < best_r) {
                best_r = r;
                best_i = i;
            }
        }
        if (best_r == inf) break;
        _ = starts.orderedRemove(best_i + 1);
    }
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    for (0..starts.items.len - 1) |i| {
        const seg = piece[starts.items[i]..starts.items[i + 1]];
        try out.append(a, base + (ranks.get(seg) orelse seg[0]));
    }
    return out.toOwnedSlice(a);
}

test "security: Tekken heap BPE matches reference bit-identically across long and tied pieces" {
    const a = std.testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(a);
    try src.appendSlice(a, "{\"config\":{\"default_num_special_tokens\":4,\"default_vocab_size\":270},\"vocab\":[");
    for (0..256) |b| {
        if (b > 0) try src.append(a, ',');
        var buf: [4]u8 = undefined;
        const raw = [_]u8{@intCast(b)};
        try src.print(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, std.base64.standard.Encoder.encode(&buf, &raw) });
    }
    const merges = [_][]const u8{ "aa", "ab", "ba", "bb", "aaa", "aab", "aba", "baa", "aaaa", "abab" };
    for (merges, 0..) |m, idx| {
        var buf: [16]u8 = undefined;
        try src.print(a, ",{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ 256 + idx, std.base64.standard.Encoder.encode(&buf, m) });
    }
    try src.appendSlice(a, "]}");
    var tok = try tekken.Tekken.parse(a, src.items);
    defer tok.deinit();
    var prng = std.Random.DefaultPrng.init(0x7e44e11);
    const rng = prng.random();
    var buf: [160]u8 = undefined;
    for ([_]usize{ 1, 2, 17, 64, 65, 96, 160 }) |len| {
        for (0..12) |_| {
            for (buf[0..len]) |*c| c.* = if (rng.boolean()) 'a' else 'b';
            const got = try tok.encodeAlloc(a, buf[0..len], false);
            defer a.free(got);
            const want = try refBpe(a, &tok.ranks, tok.num_special, buf[0..len]);
            defer a.free(want);
            try std.testing.expectEqualSlices(u32, want, got);
        }
    }
    const long_word = try a.alloc(u8, 4096);
    defer a.free(long_word);
    @memset(long_word, 'a');
    const long_ids = try tok.encodeAlloc(a, long_word, false);
    defer a.free(long_ids);
    try std.testing.expectEqual(@as(usize, 1024), long_ids.len);
    for (long_ids) |id| try std.testing.expectEqual(@as(u32, 4 + 264), id);
}

fn loadBadTikToken(cfg_json: []const u8) !void {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var model_buf: std.ArrayList(u8) = .empty;
    defer model_buf.deinit(a);
    for (0..256) |b| {
        var b64: [4]u8 = undefined;
        const raw = [_]u8{@intCast(b)};
        try model_buf.print(a, "{s} {d}\n", .{ std.base64.standard.Encoder.encode(&b64, &raw), b });
    }
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tiktoken.model", .data = model_buf.items });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tokenizer_config.json", .data = cfg_json });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    try std.testing.expectError(error.BadModel, tiktoken.TikToken.load(std.testing.io, a, dir));
}

test "security: TikToken.load rejects malformed config JSON without panicking and matches long BPE merges" {
    const isolate = @import("sys").isolate;
    const bad_cfgs = [_][]const u8{
        "null",
        "[]",
        "{\"added_tokens_decoder\":123}",
        "{\"added_tokens_decoder\":{\"256\":null}}",
        "{\"added_tokens_decoder\":{\"256\":{}}}",
        "{\"added_tokens_decoder\":{\"256\":{\"content\":42}}}",
    };
    for (bad_cfgs) |cfg| {
        try std.testing.expectEqual(isolate.Outcome.passed, try isolate.run(loadBadTikToken, .{cfg}));
    }
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var model_buf: std.ArrayList(u8) = .empty;
    defer model_buf.deinit(a);
    for (0..256) |b| {
        var b64: [4]u8 = undefined;
        const raw = [_]u8{@intCast(b)};
        try model_buf.print(a, "{s} {d}\n", .{ std.base64.standard.Encoder.encode(&b64, &raw), b });
    }
    const merges = [_][]const u8{ "aa", "ab", "ba", "aaaa" };
    for (merges, 0..) |m, idx| {
        var b64: [16]u8 = undefined;
        try model_buf.print(a, "{s} {d}\n", .{ std.base64.standard.Encoder.encode(&b64, m), 256 + idx });
    }
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tiktoken.model", .data = model_buf.items });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tokenizer_config.json", .data = "{\"added_tokens_decoder\":null}" });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    var tok = try tiktoken.TikToken.load(std.testing.io, a, dir);
    defer tok.deinit();
    var word: [128]u8 = undefined;
    for (&word, 0..) |*c, i| c.* = if (i % 3 == 0) 'b' else 'a';
    const got = try tok.encodeAlloc(a, &word, false);
    defer a.free(got);
    const want = try refBpe(a, &tok.ranks, 0, &word);
    defer a.free(want);
    try std.testing.expectEqualSlices(u32, want, got);
}

test "security: Unicode normalization preserves exact combining-mark stability on large runs" {
    const a = std.testing.allocator;
    // Equal-ccc ties (230: U+0300/U+0301, 220: U+0323/U+0324) mixed with ccc 216 and ccc 1.
    const marks = [_][]const u8{ "\u{0300}", "\u{0301}", "\u{0323}", "\u{0324}", "\u{031B}", "\u{0334}" };
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(a);
    try input.append(a, 'x');
    for (0..600) |_| for (marks) |m| try input.appendSlice(a, m);
    const got = try unicode.normalize(a, input.items, .nfd);
    defer a.free(got);
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(a);
    try expected.append(a, 'x');
    for (0..600) |_| try expected.appendSlice(a, "\u{0334}");
    for (0..600) |_| try expected.appendSlice(a, "\u{031B}");
    for (0..600) |_| try expected.appendSlice(a, "\u{0323}\u{0324}");
    for (0..600) |_| try expected.appendSlice(a, "\u{0300}\u{0301}");
    try std.testing.expectEqualStrings(expected.items, got);
}

test "tekken_specials: build uses zero scratch allocations and SIMD findNext matches scalar offsets" {
    const specials_mod = @import("tekken_specials.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const named = [_]tekken.Special{
        .{ .rank = 1, .str = "<s>", .is_control = true },
        .{ .rank = 2, .str = "</s>", .is_control = true },
        .{ .rank = 3, .str = "[INST]", .is_control = true },
        .{ .rank = 4, .str = "[/INST]", .is_control = true },
    };
    const idx = try specials_mod.Index.build(arena.allocator(), fail.allocator(), &named);
    try std.testing.expectEqual(@as(usize, 0), fail.alloc_index);
    try std.testing.expect(!idx.isEmpty());

    // Empty index fails safe with null.
    const empty_idx: specials_mod.Index = .{};
    try std.testing.expect(empty_idx.findNext("<s>[INST]", 0) == null);

    // SIMD boundary offsets 0..40 for both '<' and '[' specials, plus decoy '<x' and '[y'.
    var buf: [64]u8 = undefined;
    for (0..40) |off| {
        @memset(&buf, 'a');
        if (off >= 2) {
            buf[off - 2] = '<';
            buf[off - 1] = 'x';
        }
        @memcpy(buf[off..][0..6], "[INST]");
        const m1 = idx.findNext(buf[0 .. off + 10], 0).?;
        try std.testing.expectEqual(off, m1.at);
        try std.testing.expectEqual(@as(u32, 3), m1.special.rank);

        @memset(&buf, 'z');
        if (off >= 2) {
            buf[off - 2] = '[';
            buf[off - 1] = 'y';
        }
        @memcpy(buf[off..][0..4], "</s>");
        const m2 = idx.findNext(buf[0 .. off + 8], 0).?;
        try std.testing.expectEqual(off, m2.at);
        try std.testing.expectEqual(@as(u32, 2), m2.special.rank);
    }
    try std.testing.expect(idx.findNext("plain text without any brackets across multiple simd lanes!", 0) == null);
}
