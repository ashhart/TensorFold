//! Byte-stable prompt formatting, plan YAML parsing, ABC cutting, and DiT text conditions.
const std = @import("std");
const tokenizer = @import("tokenizer");

pub const system_prompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
pub const music_vocab: u32 = 32768;
pub const music_rate_hz: u32 = 25;
pub const min_auto_duration_s: f64 = 30.0;
pub const max_duration_s: f64 = 600.0;
pub const cot_retry_seed_stride: u64 = 1_000_003;

pub const Vocab = struct {
    first_music: u32,
    last_music: u32,
    eos_id: u32,
    im_end_id: u32,
    endoftext_id: u32,
    think_close_id: u32,

    pub fn isStop(self: Vocab, id: u32) bool {
        return id == self.eos_id or id == self.im_end_id;
    }
};

/// Validates that the LM tokenizer exposes 32,768 contiguous music tokens and stage markers.
pub fn validateVocab(tok: *const tokenizer.Tokenizer) !Vocab {
    const first = tok.specialTokenId("<|00000|>") orelse return error.MissingMusicVocab;
    const last = tok.specialTokenId("<|32767|>") orelse return error.MissingMusicVocab;
    if (last < first or last - first + 1 != music_vocab) return error.NonContiguousMusicVocab;
    const checks = [_]struct { []const u8, u32 }{
        .{ "<|00001|>", 1 },
        .{ "<|00017|>", 17 },
        .{ "<|01024|>", 1024 },
    };
    for (checks) |c| {
        const id = tok.specialTokenId(c[0]) orelse return error.NonContiguousMusicVocab;
        if (id != first + c[1]) return error.NonContiguousMusicVocab;
    }
    const endoftext = tok.specialTokenId("<|endoftext|>") orelse return error.MissingSpecialToken;
    const im_end = tok.specialTokenId("<|im_end|>") orelse endoftext;
    const think_close = tok.specialTokenId("</think>") orelse return error.MissingSpecialToken;
    return .{
        .first_music = first,
        .last_music = last,
        .eos_id = endoftext,
        .im_end_id = im_end,
        .endoftext_id = endoftext,
        .think_close_id = think_close,
    };
}

/// Returns true when lyrics are empty or contain only bracketed section tags like `[Verse]` or `[*]`.
pub fn isInstrumental(lyrics: []const u8) bool {
    var it = std.mem.splitScalar(u8, lyrics, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        var pos: usize = 0;
        var only_tags = true;
        while (pos < line.len) {
            while (pos < line.len and (line[pos] == ' ' or line[pos] == '\t')) pos += 1;
            if (pos >= line.len) break;
            if (line[pos] != '[') {
                only_tags = false;
                break;
            }
            const close = std.mem.indexOfScalarPos(u8, line, pos + 1, ']') orelse {
                only_tags = false;
                break;
            };
            if (close == pos + 1) {
                only_tags = false;
                break;
            }
            pos = close + 1;
        }
        if (!only_tags) return false;
    }
    return true;
}

/// Formats `# Caption` and `# Lyric` exactly as the ACE-Music LM contract specifies.
pub fn prepareUserPrompt(a: std.mem.Allocator, caption: []const u8, lyrics: []const u8) ![]u8 {
    const cap = std.mem.trim(u8, caption, " \t\r\n");
    if (cap.len == 0) return error.EmptyCaption;
    var norm_lyrics: std.ArrayList(u8) = .empty;
    defer norm_lyrics.deinit(a);
    if (isInstrumental(lyrics)) {
        try norm_lyrics.appendSlice(a, "[Instrumental]");
    } else {
        var first_line = true;
        var i: usize = 0;
        while (i <= lyrics.len) {
            const start = i;
            while (i < lyrics.len and lyrics[i] != '\n' and lyrics[i] != '\r') i += 1;
            const seg = std.mem.trim(u8, lyrics[start..i], " \t");
            if (!first_line) try norm_lyrics.append(a, '\n');
            try norm_lyrics.appendSlice(a, seg);
            first_line = false;
            if (i >= lyrics.len) break;
            if (lyrics[i] == '\r' and i + 1 < lyrics.len and lyrics[i + 1] == '\n') i += 2 else i += 1;
        }
    }
    const full = try std.fmt.allocPrint(a, "# Caption\n{s}\n\n# Lyric\n{s}\n", .{ cap, norm_lyrics.items });
    return truncateUtf8Codepoints(a, full, 4096);
}

fn truncateUtf8Codepoints(a: std.mem.Allocator, text: []u8, max_cp: usize) ![]u8 {
    var count: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        if (count == max_cp) {
            const out = try a.dupe(u8, text[0..i]);
            a.free(text);
            return out;
        }
        const n = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        i = @min(i + n, text.len);
        count += 1;
    }
    return text;
}

/// Builds the Qwen3.5 chat prompt without the default empty think block.
pub fn buildChatPrompt(a: std.mem.Allocator, user_prompt: []const u8, use_abc: bool) ![]u8 {
    const abc_str = if (use_abc) "true" else "false";
    return std.fmt.allocPrint(
        a,
        "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{s}\n\n# Reference\nnone\nuse_abc: {s}<|im_end|>\n<|im_start|>assistant\n",
        .{ system_prompt, user_prompt, abc_str },
    );
}

pub const PlanMeta = struct {
    bpm: ?[]const u8 = null,
    caption: ?[]const u8 = null,
    duration: ?f64 = null,
    keyscale: ?[]const u8 = null,
    language: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
};

pub const GivenPlan = struct {
    bpm: ?[]const u8 = null,
    duration: ?[]const u8 = null,
    keyscale: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
};

pub const Condition = struct {
    caption: []const u8,
    lyrics: []const u8,
    duration_seconds: f64,
    bpm: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
    keyscale: ?[]const u8 = null,
    vocal_language: ?[]const u8 = null,
};

fn isMissingVal(s: []const u8) bool {
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0) return true;
    for ([_][]const u8{ "n/a", "none", "null", "-1" }) |w| {
        if (std.ascii.eqlIgnoreCase(t, w)) return true;
    }
    return false;
}

fn stripYamlQuotes(s: []const u8) []const u8 {
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len >= 2 and ((t[0] == '"' and t[t.len - 1] == '"') or (t[0] == '\'' and t[t.len - 1] == '\'')))
        return t[1 .. t.len - 1];
    return t;
}

/// Extracts `<think>...</think>` prefix and whether `</think>` was found.
pub fn extractCot(text: []const u8) struct { text: []const u8, complete: bool } {
    const marker = "</think>";
    if (std.mem.indexOf(u8, text, marker)) |pos| {
        return .{ .text = text[0 .. pos + marker.len], .complete = true };
    }
    return .{ .text = text, .complete = false };
}

/// Parses the LM plan YAML fields inside `<think>...</think>`.
pub fn parsePlanMeta(a: std.mem.Allocator, cot_text: []const u8) !PlanMeta {
    var body = cot_text;
    if (std.mem.indexOf(u8, body, "<think>")) |s| body = body[s + "<think>".len ..];
    if (std.mem.indexOf(u8, body, "</think>")) |e| body = body[0..e];
    var meta: PlanMeta = .{};
    var current_key: ?[]const u8 = null;
    var val_buf: std.ArrayList(u8) = .empty;
    defer val_buf.deinit(a);
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0) continue;
        const is_cont = (line[0] == ' ' or line[0] == '\t');
        if (!is_cont) {
            if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
                if (current_key) |k| try assignMeta(a, &meta, k, val_buf.items);
                val_buf.clearRetainingCapacity();
                current_key = std.mem.trim(u8, line[0..colon], " \t");
                const rhs = std.mem.trim(u8, line[colon + 1 ..], " \t");
                try val_buf.appendSlice(a, rhs);
                continue;
            }
        }
        if (current_key != null) {
            const trimmed = std.mem.trim(u8, line, " \t");
            if (trimmed.len > 0) {
                if (val_buf.items.len > 0) try val_buf.append(a, ' ');
                try val_buf.appendSlice(a, trimmed);
            }
        }
    }
    if (current_key) |k| try assignMeta(a, &meta, k, val_buf.items);
    if (meta.duration == null) return error.MissingPlanDuration;
    return meta;
}

fn assignMeta(a: std.mem.Allocator, meta: *PlanMeta, key: []const u8, raw_val: []const u8) !void {
    const val = stripYamlQuotes(raw_val);
    if (isMissingVal(val)) return;
    if (std.mem.eql(u8, key, "bpm")) {
        meta.bpm = try a.dupe(u8, val);
    } else if (std.mem.eql(u8, key, "caption")) {
        meta.caption = try a.dupe(u8, val);
    } else if (std.mem.eql(u8, key, "keyscale")) {
        meta.keyscale = try a.dupe(u8, val);
    } else if (std.mem.eql(u8, key, "language")) {
        meta.language = try a.dupe(u8, val);
    } else if (std.mem.eql(u8, key, "timesignature")) {
        meta.timesignature = try a.dupe(u8, val);
    } else if (std.mem.eql(u8, key, "duration")) {
        const d = std.fmt.parseFloat(f64, val) catch return error.BadPlanDuration;
        if (!std.math.isFinite(d) or d <= 0) return error.BadPlanDuration;
        meta.duration = d;
    }
}

/// Checks if any requested plan field differs from what the model wrote; returns forced prefix to resume from.
pub fn givenPlanPrefix(a: std.mem.Allocator, plan: []const u8, given: GivenPlan) !?[]u8 {
    const field_order = [_]struct { []const u8, ?[]const u8 }{
        .{ "bpm", given.bpm },
        .{ "duration", given.duration },
        .{ "keyscale", given.keyscale },
        .{ "timesignature", given.timesignature },
    };
    const all_order = [_][]const u8{ "bpm", "caption", "duration", "keyscale", "language", "timesignature" };
    for (field_order) |entry| {
        const key = entry[0];
        const want = entry[1] orelse continue;
        if (findPlanLine(plan, key)) |found| {
            if (std.mem.eql(u8, found.val, want)) continue;
            return try std.fmt.allocPrint(a, "{s}{s}: {s}\n", .{ plan[0..found.start], key, want });
        }
        const key_rank = fieldRank(&all_order, key);
        var cut = std.mem.indexOf(u8, plan, "</think>") orelse plan.len;
        for (all_order, 0..) |other, r| {
            if (r > key_rank) {
                if (findPlanLine(plan, other)) |f| cut = @min(cut, f.start);
            }
        }
        return try std.fmt.allocPrint(a, "{s}{s}: {s}\n", .{ plan[0..cut], key, want });
    }
    return null;
}

fn fieldRank(order: []const []const u8, key: []const u8) usize {
    for (order, 0..) |k, i| if (std.mem.eql(u8, k, key)) return i;
    return order.len;
}

const LineSpan = struct { start: usize, val: []const u8 };

fn findPlanLine(plan: []const u8, key: []const u8) ?LineSpan {
    var pos: usize = 0;
    while (pos < plan.len) {
        const nl = std.mem.indexOfScalarPos(u8, plan, pos, '\n') orelse plan.len;
        const line = std.mem.trimEnd(u8, plan[pos..nl], "\r");
        if (std.mem.startsWith(u8, line, key) and line.len > key.len and line[key.len] == ':') {
            return .{ .start = pos, .val = std.mem.trim(u8, line[key.len + 1 ..], " \t") };
        }
        pos = if (nl < plan.len) nl + 1 else plan.len;
    }
    return null;
}

/// Replaces the `duration:` value inside `<think>...</think>` when clamped to `max_duration`.
pub fn replacePlanDuration(a: std.mem.Allocator, plan: []const u8, duration_s: f64) ![]u8 {
    var num_buf: [32]u8 = undefined;
    const rounded = @round(duration_s);
    const val = if (@abs(duration_s - rounded) < 1e-9)
        try std.fmt.bufPrint(&num_buf, "{d}", .{@as(i64, @intFromFloat(rounded))})
    else
        try std.fmt.bufPrint(&num_buf, "{d:.3}", .{duration_s});
    if (findPlanLine(plan, "duration")) |found| {
        const nl = std.mem.indexOfScalarPos(u8, plan, found.start, '\n') orelse plan.len;
        return std.fmt.allocPrint(a, "{s}duration: {s}{s}", .{ plan[0..found.start], val, plan[nl..] });
    }
    const end = std.mem.indexOf(u8, plan, "</think>") orelse return error.BadPlan;
    return std.fmt.allocPrint(a, "{s}\nduration: {s}\n{s}", .{ std.mem.trimEnd(u8, plan[0..end], " \t\r\n"), val, plan[end..] });
}

/// Computes the music-token decode ceiling: floor(duration_seconds * 25).
pub fn codeBudget(duration_s: f64) !u32 {
    if (!std.math.isFinite(duration_s) or duration_s <= 0 or duration_s > max_duration_s) return error.InvalidDuration;
    const b: u32 = @intFromFloat(@floor(duration_s * @as(f64, music_rate_hz)));
    if (b < 2) return error.InvalidDuration;
    return b;
}

/// Resolves condition language for the DiT lyrics encoder (`zxx` for instrumental, else planned or `en`).
pub fn ditLanguage(planned: ?[]const u8, lyrics: []const u8) []const u8 {
    if (isInstrumental(lyrics)) return "zxx";
    if (planned) |p| {
        const first = std.mem.trim(u8, std.mem.sliceTo(p, ','), " \t\r\n");
        if (first.len > 0 and !isMissingVal(first) and
            !std.ascii.eqlIgnoreCase(first, "unknown") and
            !std.ascii.eqlIgnoreCase(first, "und") and
            !std.ascii.eqlIgnoreCase(first, "zxx"))
            return first;
    }
    return "en";
}

fn metaOrNa(v: ?[]const u8) []const u8 {
    const s = v orelse return "N/A";
    const t = std.mem.trim(u8, s, " \t\r\n");
    return if (isMissingVal(t)) "N/A" else t;
}

/// Formats the exact caption and lyric strings fed into the two DiT causal text encoders.
pub fn formatDitCondition(a: std.mem.Allocator, cond: Condition) !struct { prompt: []u8, lyric: []u8 } {
    var ts_raw = metaOrNa(cond.timesignature);
    if (!std.mem.eql(u8, ts_raw, "N/A")) {
        if (std.mem.indexOf(u8, ts_raw, "time signature")) |idx| {
            ts_raw = std.mem.trim(u8, ts_raw[0..idx], " \t");
            if (ts_raw.len == 0) ts_raw = "N/A";
        }
    }
    const dur_i: u64 = @intFromFloat(@ceil(@max(cond.duration_seconds, 1.0)));
    const prompt_text = try std.fmt.allocPrint(
        a,
        "# Instruction\n{s}\n\n# Caption\n{s}\n\n# Metas\n- bpm: {s}\n- timesignature: {s}\n- keyscale: {s}\n- duration: {d} seconds\n<|endoftext|>\n",
        .{
            "Generate audio semantic tokens based on the given conditions:",
            cond.caption,
            metaOrNa(cond.bpm),
            ts_raw,
            metaOrNa(cond.keyscale),
            dur_i,
        },
    );
    const lyric_text = try std.fmt.allocPrint(
        a,
        "# Languages\n{s}\n\n# Lyric\n{s}<|endoftext|>\n",
        .{ ditLanguage(cond.vocal_language, cond.lyrics), cond.lyrics },
    );
    return .{ .prompt = prompt_text, .lyric = lyric_text };
}

test "prompt formatting matches ACE-Music contract byte for byte" {
    const a = std.testing.allocator;
    const u = try prepareUserPrompt(a, "upbeat synthwave track", "");
    defer a.free(u);
    try std.testing.expectEqualStrings("# Caption\nupbeat synthwave track\n\n# Lyric\n[Instrumental]\n", u);
    const chat = try buildChatPrompt(a, u, false);
    defer a.free(chat);
    try std.testing.expect(std.mem.startsWith(u8, chat, "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"));
    try std.testing.expect(std.mem.endsWith(u8, chat, "\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n"));
}

test "plan YAML parsing and DiT condition formatting" {
    const a = std.testing.allocator;
    const cot = "<think>\nbpm: 120\ncaption: warm acoustic folk\nduration: 45\nkeyscale: C major\nlanguage: en\ntimesignature: 4\n</think>";
    const m = try parsePlanMeta(a, cot);
    defer {
        if (m.bpm) |x| a.free(x);
        if (m.caption) |x| a.free(x);
        if (m.keyscale) |x| a.free(x);
        if (m.language) |x| a.free(x);
        if (m.timesignature) |x| a.free(x);
    }
    try std.testing.expectEqualStrings("120", m.bpm.?);
    try std.testing.expectEqual(@as(f64, 45.0), m.duration.?);
    const d = try formatDitCondition(a, .{
        .caption = m.caption.?,
        .lyrics = "[Verse]\nHello world",
        .duration_seconds = 45.0,
        .bpm = m.bpm,
        .timesignature = m.timesignature,
        .keyscale = m.keyscale,
        .vocal_language = m.language,
    });
    defer a.free(d.prompt);
    defer a.free(d.lyric);
    try std.testing.expect(std.mem.indexOf(u8, d.prompt, "- duration: 45 seconds\n<|endoftext|>\n") != null);
    try std.testing.expectEqualStrings("# Languages\nen\n\n# Lyric\n[Verse]\nHello world<|endoftext|>\n", d.lyric);
}
