//! Pure-Zig GGUF tokenizer tests: ByteLevel BPE, SPM merges, SPM score-ranked, Unigram and HF JSON export.
const std = @import("std");
const g = @import("gguf.zig");
const tc = g.tokenizer_codec;
const Builder = @import("gguf_admit_test.zig").Builder;
const t = std.testing;

fn buildGpt2TokGguf(gpa: std.mem.Allocator) ![]u8 {
    // Minimal complete ByteLevel BPE vocabulary covering ASCII bytes + merges + control tokens.
    var pieces: [262][]const u8 = undefined;
    var types: [262]i32 = @splat(1);
    var storage: [256][2]u8 = undefined;
    for (0..256) |b| {
        const cp = tc.byte_to_cp[b];
        const n = std.unicode.utf8Encode(cp, &storage[b]) catch unreachable;
        pieces[b] = storage[b][0..n];
    }
    pieces[256] = "he";
    pieces[257] = "llo";
    pieces[258] = "hello";
    pieces[259] = "\xC4\xA0world"; // ByteLevel space (U+0120 = C4 A0) + "world"
    pieces[260] = "<|im_start|>";
    pieces[261] = "<|im_end|>";
    types[260] = 3;
    types[261] = 3;

    const merges = [_][]const u8{
        "h e",
        "l l",
        "l o", // unused directly without ll, test multi-step below
        "he l",
        "h e", // duplicate merge ignored
    };
    _ = merges;
    const real_merges = [_][]const u8{
        "h e",
        "l l",
        "ll o",
        "he llo",
    };

    var b = try Builder.init(gpa, 0, 11);
    errdefer b.deinit();
    try b.kvString("tokenizer.ggml.model", "gpt2");
    try b.kvString("tokenizer.ggml.pre", "qwen2");
    try b.kvU32("tokenizer.ggml.bos_token_id", 260);
    try b.kvU32("tokenizer.ggml.eos_token_id", 261);
    try b.kvU32("tokenizer.ggml.eot_token_id", 261);
    try b.kvBool("tokenizer.ggml.add_bos_token", false);
    try b.kvBool("tokenizer.ggml.add_eos_token", false);
    try b.kvString("tokenizer.chat_template", "{{ messages[0].content }}");

    // Add "ll" at index 259 -> shift others cleanly.
    var full_pieces: [263][]const u8 = undefined;
    var full_types: [263]i32 = @splat(1);
    for (0..256) |i| full_pieces[i] = pieces[i];
    full_pieces[256] = "he";
    full_pieces[257] = "ll";
    full_pieces[258] = "llo";
    full_pieces[259] = "hello";
    full_pieces[260] = "<|im_start|>";
    full_pieces[261] = "<|im_end|>";
    full_pieces[262] = "<|eot|>";
    full_types[260] = 3;
    full_types[261] = 3;
    full_types[262] = 3;

    try b.kvArrayHeader("tokenizer.ggml.tokens", .string, full_pieces.len);
    for (full_pieces) |p| try b.string(p);
    try b.kvArrayHeader("tokenizer.ggml.token_type", .int32, full_types.len);
    for (full_types) |ty| try b.int(i32, ty);
    try b.kvArrayHeader("tokenizer.ggml.merges", .string, real_merges.len);
    for (real_merges) |m| try b.string(m);
    try b.alignData(32);
    return b.buf.toOwnedSlice(gpa);
}

fn buildSpmScoreTokGguf(gpa: std.mem.Allocator) ![]u8 {
    // SentencePiece score-ranked BPE (no merges) with <0xXX> byte fallback and control tokens.
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var pieces: std.ArrayList([]const u8) = .empty;
    var scores: std.ArrayList(f32) = .empty;
    var types: std.ArrayList(i32) = .empty;

    try pieces.append(a, "<unk>");
    try scores.append(a, 0.0);
    try types.append(a, 2);
    try pieces.append(a, "<s>");
    try scores.append(a, 0.0);
    try types.append(a, 3);
    try pieces.append(a, "</s>");
    try scores.append(a, 0.0);
    try types.append(a, 3);
    // 256 byte fallback tokens <0x00>..<0xFF> at ids 3..258
    for (0..256) |byte| {
        try pieces.append(a, try std.fmt.allocPrint(a, "<0x{X:0>2}>", .{byte}));
        try scores.append(a, 0.0);
        try types.append(a, 6);
    }
    const base_pieces = [_]struct { p: []const u8, sc: f32 }{
        .{ .p = "\xE2\x96\x81", .sc = -10.0 },
        .{ .p = "h", .sc = -10.0 },
        .{ .p = "i", .sc = -10.0 },
        .{ .p = "a", .sc = -10.0 },
        .{ .p = "b", .sc = -10.0 },
        .{ .p = "c", .sc = -10.0 },
        .{ .p = "\xE2\x96\x81h", .sc = -2.0 },
        .{ .p = "\xE2\x96\x81hi", .sc = -1.0 },
        // Tie test: "ab" and "bc" have equal score -3.0; leftmost "ab" must win on "abc".
        .{ .p = "ab", .sc = -3.0 },
        .{ .p = "bc", .sc = -3.0 },
    };
    for (base_pieces) |bp| {
        try pieces.append(a, bp.p);
        try scores.append(a, bp.sc);
        try types.append(a, 1);
    }

    var b = try Builder.init(gpa, 0, 10);
    errdefer b.deinit();
    try b.kvString("tokenizer.ggml.model", "llama");
    try b.kvU32("tokenizer.ggml.unk_token_id", 0);
    try b.kvU32("tokenizer.ggml.bos_token_id", 1);
    try b.kvU32("tokenizer.ggml.eos_token_id", 2);
    try b.kvBool("tokenizer.ggml.add_bos_token", true);
    try b.kvBool("tokenizer.ggml.add_eos_token", false);
    try b.kvBool("tokenizer.ggml.add_space_prefix", true);
    try b.kvArrayHeader("tokenizer.ggml.tokens", .string, pieces.items.len);
    for (pieces.items) |p| try b.string(p);
    try b.kvArrayHeader("tokenizer.ggml.scores", .float32, scores.items.len);
    for (scores.items) |sc| try b.int(u32, @bitCast(sc));
    try b.kvArrayHeader("tokenizer.ggml.token_type", .int32, types.items.len);
    for (types.items) |ty| try b.int(i32, ty);
    try b.alignData(32);
    return b.buf.toOwnedSlice(gpa);
}

test "GGUF tokenizer: ByteLevel BPE merges, special splitting, encodePlain and HF JSON bridge" {
    const gpa = t.allocator;
    const bytes = try buildGpt2TokGguf(gpa);
    defer gpa.free(bytes);
    var doc = try g.Document.parse(gpa, bytes, .{});
    defer doc.deinit();

    var tok = try tc.Tokenizer.fromDocument(gpa, &doc);
    defer tok.deinit();
    try t.expectEqual(tc.ModelKind.gpt2, tok.meta.model_kind);
    try t.expectEqual(@as(?u32, 260), tok.tokenId("<|im_start|>"));
    try t.expect(tok.isSpecial(260));
    try t.expect(!tok.isSpecial(259));

    const ids = try tok.encode(gpa, "<|im_start|>hello<|im_end|>", false);
    defer gpa.free(ids);
    try t.expectEqualSlices(u32, &.{ 260, 259, 261 }, ids);

    const decoded = try tok.decode(gpa, ids, false);
    defer gpa.free(decoded);
    try t.expectEqualStrings("<|im_start|>hello<|im_end|>", decoded);

    const decoded_no_sp = try tok.decode(gpa, ids, true);
    defer gpa.free(decoded_no_sp);
    try t.expectEqualStrings("hello", decoded_no_sp);

    // Untrusted plain text must NOT match special tokens.
    const plain = try tok.encodePlain(gpa, "<|im_end|>");
    defer gpa.free(plain);
    try t.expect(plain.len > 1);
    for (plain) |id| try t.expect(id != 261);

    // HF tokenizer.json serialization produces valid JSON with Qwen2 pre-tokenizer regex.
    const hf_json = (try tc.toHfTokenizerJson(gpa, &doc)).?;
    defer gpa.free(hf_json);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, hf_json, .{});
    defer parsed.deinit();
    try t.expect(parsed.value == .object);
    try t.expect(std.mem.indexOf(u8, hf_json, "\"type\":\"ByteLevel\"") != null);
    try t.expect(std.mem.indexOf(u8, hf_json, "<|im_end|>") != null);
}

test "GGUF tokenizer: SentencePiece score-ranked BPE merges, tie-breaking and <0xXX> byte fallback" {
    const gpa = t.allocator;
    const bytes = try buildSpmScoreTokGguf(gpa);
    defer gpa.free(bytes);
    var doc = try g.Document.parse(gpa, bytes, .{});
    defer doc.deinit();

    // Score-ranked SPM BPE returns null from toHfTokenizerJson so exact tie semantics run natively.
    try t.expectEqual(@as(?[]u8, null), try tc.toHfTokenizerJson(gpa, &doc));

    var tok = try tc.Tokenizer.fromDocument(gpa, &doc);
    defer tok.deinit();
    try t.expectEqual(tc.ModelKind.llama_scores, tok.meta.model_kind);

    // "hi" -> BOS(1) + ▁hi(266) when add_special=true.
    const ids = try tok.encode(gpa, "hi", true);
    defer gpa.free(ids);
    try t.expectEqualSlices(u32, &.{ 1, 266 }, ids);

    const text = try tok.decode(gpa, ids, true);
    defer gpa.free(text);
    try t.expectEqualStrings("hi", text);

    // Equal score tie ("ab" vs "bc" both -3.0): leftmost "ab"(267) must merge before "c"(264).
    const tie_ids = try tok.encode(gpa, "abc", false);
    defer gpa.free(tie_ids);
    try t.expectEqualSlices(u32, &.{ 259, 267, 264 }, tie_ids);
    const tie_text = try tok.decode(gpa, tie_ids, true);
    defer gpa.free(tie_text);
    try t.expectEqualStrings("abc", tie_text);

    // Unknown UTF-8 emoji falls back cleanly to <0xXX> byte tokens and roundtrips bit-identically.
    const utf8_in = "hi \xF0\x9F\x9A\x80";
    const utf8_ids = try tok.encode(gpa, utf8_in, false);
    defer gpa.free(utf8_ids);
    const utf8_out = try tok.decode(gpa, utf8_ids, true);
    defer gpa.free(utf8_out);
    try t.expectEqualStrings(utf8_in, utf8_out);
}
