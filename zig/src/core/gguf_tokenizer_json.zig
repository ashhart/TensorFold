//! HuggingFace tokenizer.json serializer for GGUF BPE and Unigram vocabularies.
const std = @import("std");
const g = @import("gguf.zig");
const tok = @import("gguf_tokenizer.zig");
const Allocator = std.mem.Allocator;

/// Maps GGUF tokenizer.ggml.pre preset names to exact HuggingFace Split regex patterns.
pub fn preTokenizerRegex(pre: ?[]const u8) []const u8 {
    const p = pre orelse "default";
    const llama3 = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    const qwen2 = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    const gpt2 = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";
    if (std.mem.eql(u8, p, "llama3") or std.mem.eql(u8, p, "llama-bpe") or
        std.mem.eql(u8, p, "falcon3") or std.mem.eql(u8, p, "pixtral") or
        std.mem.eql(u8, p, "dbrx") or std.mem.eql(u8, p, "smaug-bpe")) return llama3;
    if (std.mem.eql(u8, p, "qwen2") or std.mem.eql(u8, p, "qwen35") or
        std.mem.eql(u8, p, "deepseek-llm") or std.mem.eql(u8, p, "deepseek-coder") or
        std.mem.eql(u8, p, "deepseek-v3")) return qwen2;
    return gpt2;
}

fn writeJsonString(a: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.append(a, '"');
    var start: usize = 0;
    for (s, 0..) |c, i| {
        if (c >= 0x20 and c != '"' and c != '\\') continue;
        try out.appendSlice(a, s[start..i]);
        switch (c) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                var esc: [6]u8 = undefined;
                const hex = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{c}) catch unreachable;
                try out.appendSlice(a, hex);
            },
            else => unreachable,
        }
        start = i + 1;
    }
    try out.ensureUnusedCapacity(a, s.len - start + 1);
    out.appendSliceAssumeCapacity(s[start..]);
    out.appendAssumeCapacity('"');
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

/// Serializes GGUF tokenizer metadata to HuggingFace tokenizer.json, or null for score-ranked SPM BPE.
pub fn toHfTokenizerJson(a: Allocator, doc: *const g.Document) !?[]u8 {
    const meta = try tok.readMetadata(doc);
    if (meta.model_kind == .llama_scores) return null;
    const view = try doc.tokenizer();
    const tokens_arr = view.tokens.?;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);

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
                var id_buf: [32]u8 = undefined;
                try out.appendSlice(a, "{\"id\":");
                try out.appendSlice(a, std.fmt.bufPrint(&id_buf, "{d}", .{id}) catch unreachable);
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
            var ub: [32]u8 = undefined;
            try out.appendSlice(a, std.fmt.bufPrint(&ub, ",\"unk_id\":{d}", .{uid}) catch unreachable);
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
        if (seen.contains(tv.string)) continue;
        seen.putAssumeCapacity(tv.string, {});
        if (!first) try out.append(a, ',');
        first = false;
        try writeJsonString(a, &out, tv.string);
        var ib: [24]u8 = undefined;
        try out.appendSlice(a, std.fmt.bufPrint(&ib, ":{d}", .{id}) catch unreachable);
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
