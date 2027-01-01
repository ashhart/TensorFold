//! HuggingFace tokenizer.json serializer for GGUF BPE and Unigram vocabularies.
const std = @import("std");
const g = @import("gguf.zig");
const tok = @import("gguf_tokenizer.zig");
const Allocator = std.mem.Allocator;

const llama3_regex = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const qwen2_regex = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const gpt2_regex = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

const pre_regex_map = std.StaticStringMap([]const u8).initComptime(.{
    .{ "llama3", llama3_regex },
    .{ "llama-bpe", llama3_regex },
    .{ "falcon3", llama3_regex },
    .{ "pixtral", llama3_regex },
    .{ "dbrx", llama3_regex },
    .{ "smaug-bpe", llama3_regex },
    .{ "qwen2", qwen2_regex },
    .{ "qwen35", qwen2_regex },
    .{ "deepseek-llm", qwen2_regex },
    .{ "deepseek-coder", qwen2_regex },
    .{ "deepseek-v3", qwen2_regex },
});

const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);
const hex_digits = "0123456789abcdef";

fn findJsonSpecial(s: []const u8, start: usize) usize {
    var i = start;
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const hit = (blk < @as(SimdVec, @splat(0x20))) |
            (blk == @as(SimdVec, @splat('"'))) |
            (blk == @as(SimdVec, @splat('\\')));
        const bits: u16 = @bitCast(hit);
        if (bits != 0) return i + @ctz(bits);
    }
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (c < 0x20 or c == '"' or c == '\\') return i;
    }
    return s.len;
}

fn appendU32Dec(a: Allocator, out: *std.ArrayList(u8), v: u32) Allocator.Error!void {
    var tmp: [10]u8 = undefined;
    var n: usize = 0;
    var x = v;
    while (true) {
        tmp[n] = @intCast('0' + (x % 10));
        n += 1;
        x /= 10;
        if (x == 0) break;
    }
    try out.ensureUnusedCapacity(a, n);
    var i = n;
    while (i > 0) {
        i -= 1;
        out.appendAssumeCapacity(tmp[i]);
    }
}

/// Maps GGUF tokenizer.ggml.pre preset names to exact HuggingFace Split regex patterns.
pub fn preTokenizerRegex(pre: ?[]const u8) []const u8 {
    return pre_regex_map.get(pre orelse "default") orelse gpt2_regex;
}

fn writeJsonString(a: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.ensureUnusedCapacity(a, s.len + 2);
    out.appendAssumeCapacity('"');
    var i: usize = 0;
    while (i < s.len) {
        const next = findJsonSpecial(s, i);
        if (next > i) try out.appendSlice(a, s[i..next]);
        if (next == s.len) break;
        const c = s[next];
        switch (c) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                try out.appendSlice(a, &.{ '\\', 'u', '0', '0', hex_digits[c >> 4], hex_digits[c & 0xf] });
            },
            else => unreachable,
        }
        i = next + 1;
    }
    try out.append(a, '"');
}

test "JSON string spans retain non-ASCII bytes and the existing escape spelling" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try writeJsonString(a, &out, "");
    try std.testing.expectEqualStrings("\"\"", out.items);
    out.clearRetainingCapacity();
    try writeJsonString(a, &out, "\x00abc\"é\\\t\n\r\x08\x0b\x1f世界");
    try std.testing.expectEqualStrings("\"\\u0000abc\\\"é\\\\\\t\\n\\r\\u0008\\u000b\\u001f世界\"", out.items);
    out.clearRetainingCapacity();
    const long: [513]u8 = @splat('x');
    try writeJsonString(a, &out, &long);
    try std.testing.expectEqual(@as(usize, long.len + 2), out.items.len);
    try std.testing.expectEqual(@as(u8, '"'), out.items[0]);
    try std.testing.expectEqualSlices(u8, &long, out.items[1 .. out.items.len - 1]);
    try std.testing.expectEqual(@as(u8, '"'), out.items[out.items.len - 1]);
}

test "gguf_tokenizer_json preTokenizerRegex map, SIMD writeJsonString single alloc, and appendU32Dec" {
    try std.testing.expectEqualStrings(llama3_regex, preTokenizerRegex("llama3"));
    try std.testing.expectEqualStrings(llama3_regex, preTokenizerRegex("smaug-bpe"));
    try std.testing.expectEqualStrings(qwen2_regex, preTokenizerRegex("qwen35"));
    try std.testing.expectEqualStrings(qwen2_regex, preTokenizerRegex("deepseek-v3"));
    try std.testing.expectEqualStrings(gpt2_regex, preTokenizerRegex("unknown"));
    try std.testing.expectEqualStrings(gpt2_regex, preTokenizerRegex(null));

    var one = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
    var plain: std.ArrayList(u8) = .empty;
    defer plain.deinit(one.allocator());
    try writeJsonString(one.allocator(), &plain, "0123456789abcdef0123456789abcdef");
    try std.testing.expectEqual(@as(usize, 1), one.alloc_index);
    try std.testing.expectEqualStrings("\"0123456789abcdef0123456789abcdef\"", plain.items);

    var dec: std.ArrayList(u8) = .empty;
    defer dec.deinit(std.testing.allocator);
    for ([_]struct { u32, []const u8 }{
        .{ 0, "0" },
        .{ 9, "9" },
        .{ 10, "10" },
        .{ 262144, "262144" },
        .{ std.math.maxInt(u32), "4294967295" },
    }) |case| {
        dec.clearRetainingCapacity();
        try appendU32Dec(std.testing.allocator, &dec, case[0]);
        try std.testing.expectEqualStrings(case[1], dec.items);
    }
}

/// Serializes GGUF tokenizer metadata to HuggingFace tokenizer.json, or null for score-ranked SPM BPE.
pub fn toHfTokenizerJson(a: Allocator, doc: *const g.Document) !?[]u8 {
    const meta = try tok.readMetadata(doc);
    if (meta.model_kind == .llama_scores) return null;
    const view = try doc.tokenizer();
    const tokens_arr = view.tokens.?;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const est_cap = @min(@as(usize, meta.vocab_size) *| 24 +| 1024, 32 * 1024 * 1024);
    try out.ensureTotalCapacity(a, est_cap);

    try out.appendSlice(a, "{\"version\":\"1.0\",\"added_tokens\":[");
    if (view.types) |ty_arr| {
        var tok_it = tokens_arr.iterator();
        var ty_it = ty_arr.iterator();
        var id: u32 = 0;
        var first = true;
        while (try tok_it.next()) |tv| : (id += 1) {
            const ty = (try ty_it.next()).?.int32;
            if ((ty == 3 or ty == 4) and tv.string.len > 0) {
                if (!first) try out.append(a, ',');
                first = false;
                try out.appendSlice(a, "{\"id\":");
                try appendU32Dec(a, &out, id);
                try out.appendSlice(a, ",\"content\":");
                try writeJsonString(a, &out, tv.string);
                try out.appendSlice(a, if (ty == 3) ",\"special\":true}" else ",\"special\":false}");
            }
        }
    }
    try out.appendSlice(a, "],\"normalizer\":null,\"pre_tokenizer\":");
    if (meta.model_kind == .gpt2) {
        try out.appendSlice(a, "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":");
        try writeJsonString(a, &out, preTokenizerRegex(meta.pre));
        try out.appendSlice(a, "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}]},\"decoder\":{\"type\":\"ByteLevel\"},");
    } else {
        const scheme = if (meta.add_space_prefix) "always" else "never";
        try out.appendSlice(a, "{\"type\":\"Metaspace\",\"replacement\":\"\xE2\x96\x81\",\"prepend_scheme\":\"");
        try out.appendSlice(a, scheme);
        try out.appendSlice(a, "\",\"split\":false},\"decoder\":{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"Replace\",\"pattern\":{\"String\":\"\xE2\x96\x81\"},\"content\":\" \"},{\"type\":\"ByteFallback\"},{\"type\":\"Fuse\"},{\"type\":\"Strip\",\"content\":\" \",\"start\":");
        try out.appendSlice(a, if (meta.add_space_prefix) "1" else "0");
        try out.appendSlice(a, ",\"stop\":0}]},");
    }

    if (meta.model_kind == .t5) {
        try out.appendSlice(a, "\"model\":{\"type\":\"Unigram\"");
        if (meta.unk_id) |uid| {
            try out.appendSlice(a, ",\"unk_id\":");
            try appendU32Dec(a, &out, uid);
        }
        try out.appendSlice(a, ",\"vocab\":[");
        var tok_it = tokens_arr.iterator();
        var sc_it = view.scores.?.iterator();
        var first = true;
        while (try tok_it.next()) |tv| {
            const sv = (try sc_it.next()).?.float32;
            if (!first) try out.append(a, ',');
            first = false;
            try out.append(a, '[');
            try writeJsonString(a, &out, tv.string);
            var sb: [48]u8 = undefined;
            try out.appendSlice(a, std.fmt.bufPrint(&sb, ",{d}]", .{if (std.math.isFinite(sv)) sv else 0.0}) catch unreachable);
        }
        try out.appendSlice(a, "]}}");
        return try out.toOwnedSlice(a);
    }

    try out.appendSlice(a, "\"model\":{\"type\":\"BPE\",\"byte_fallback\":");
    try out.appendSlice(a, if (meta.model_kind == .llama_merges) "true" else "false");
    if (meta.unk_id) |uid| {
        const unk_piece = (try tokens_arr.at(uid)).string;
        try out.appendSlice(a, ",\"unk_token\":");
        try writeJsonString(a, &out, unk_piece);
    }
    try out.appendSlice(a, ",\"vocab\":{");
    var tok_it = tokens_arr.iterator();
    var id: u32 = 0;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(a);
    try seen.ensureTotalCapacity(a, meta.vocab_size);
    var first = true;
    while (try tok_it.next()) |tv| : (id += 1) {
        const gop = seen.getOrPutAssumeCapacity(tv.string);
        if (gop.found_existing) continue;
        gop.value_ptr.* = {};
        if (!first) try out.append(a, ',');
        first = false;
        try writeJsonString(a, &out, tv.string);
        try out.append(a, ':');
        try appendU32Dec(a, &out, id);
    }
    try out.appendSlice(a, "},\"merges\":[");
    if (view.merges) |m_arr| {
        var m_it = m_arr.iterator();
        var first_m = true;
        while (try m_it.next()) |mv| {
            const line = mv.string;
            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
            if (!seen.contains(line[0..sp]) or !seen.contains(line[sp + 1 ..])) continue;
            if (!first_m) try out.append(a, ',');
            first_m = false;
            try writeJsonString(a, &out, line);
        }
    }
    try out.appendSlice(a, "]}}");
    return try out.toOwnedSlice(a);
}
