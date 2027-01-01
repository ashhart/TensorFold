//! Drama 3's default-voice prompt as the reference builds it; each literal is tokenized alone to keep seam ids.
const std = @import("std");
const model_text = @import("model_text.zig");
const pyrepr = @import("pyrepr.zig");
const Allocator = std.mem.Allocator;

/// ``REQUEST_ERROR_PREFIX``: every refusal the model's request lowering writes starts with it.
pub const error_prefix = "Drama 3 request:";

pub const tts_instruction = "convert the provided text to speech";
pub const message_end = "<|im_end|>\n";
pub const generation_start = "<|im_start|>assistant\n<|voice|>";

/// Only the builder writes these; other special-token text in the caller's input is content.
pub const structural_tokens = [_][]const u8{ "<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>", "<|interleave|>", "<|semantic:" };

/// The tokenizer spells <|speaker:0|> to <|speaker:15|>.
pub const max_speaker_id = 15;

/// The model's sampling defaults (``speech_request.py``), not the generic chat defaults.
pub const temperature: f32 = 1.0;
pub const top_p: f32 = 0.9;
pub const top_k: u32 = 30;

/// The segments one prompt is encoded from, in order.
pub const segment_count = 7;

/// One frame row a prompt token, the token in the text column.
pub fn rows(a: Allocator, prompt: []const u32) error{ OutOfMemory, InvalidToken }![]const [11]i32 {
    const frames = try a.alloc([11]i32, prompt.len);
    for (frames, prompt) |*row, token| {
        row.* = @splat(0);
        row[0] = std.math.cast(i32, token) orelse return error.InvalidToken;
    }
    return frames;
}

/// The Unicode White_Space property (``UNICODE_WHITE_SPACE``); U+001C..U+001F are not in it.
pub fn isWhiteSpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0d, 0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

/// ``text.lstrip(UNICODE_WHITE_SPACE)``; ``text`` is valid UTF-8.
pub fn trimStart(text: []const u8) []const u8 {
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c == ' ' or (c >= 0x09 and c <= 0x0d)) continue;
        if (c < 0x80) return text[i..];
        var it = std.unicode.Utf8View.initUnchecked(text[i..]).iterator();
        while (true) {
            const at = it.i;
            const cp = it.nextCodepoint() orelse return text[text.len..];
            if (!isWhiteSpace(cp)) return text[i + at ..];
        }
    }
    return text[text.len..];
}

const Tag = struct { digits: []const u8, end: usize };

/// ``SPEAKER_TAG_PATTERN.match(text, start)``: ``<|speaker:`` one or more ASCII digits ``|>``.
fn tagAt(text: []const u8, start: usize) ?Tag {
    const open = "<|speaker:";
    if (!std.mem.startsWith(u8, text[start..], open)) return null;
    const first = start + open.len;
    var i = first;
    while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
    if (i == first or !std.mem.startsWith(u8, text[i..], "|>")) return null;
    return .{ .digits = text[first..i], .end = i + 2 };
}

/// ``SPEAKER_IDS``: the decimal spellings 0..15, no leading zero.
fn speakerId(digits: []const u8) ?u8 {
    if (digits.len == 0 or digits.len > 2 or (digits.len == 2 and digits[0] == '0')) return null;
    const n = std.fmt.parseInt(u8, digits, 10) catch return null;
    return if (n <= max_speaker_id) n else null;
}

/// Why input cannot be spoken; canonical speaker tags 0..15 are accepted in requests and references.
pub fn problem(a: Allocator, input: []const u8) Allocator.Error!?[]const u8 {
    // prompt.py's validate_caller_text(text, "input")
    if (trimStart(input).len == 0) return error_prefix ++ " input: text must not be empty";
    const first_tag = std.mem.indexOf(u8, input, "<|") orelse return null;
    for (structural_tokens) |token| if (std.mem.indexOfPos(u8, input, first_tag, token) != null)
        return try std.fmt.allocPrint(a, error_prefix ++ " input: {s} is written by the prompt builder and must not appear in caller text", .{token});
    var at = first_tag;
    while (std.mem.indexOfPos(u8, input, at, "<|speaker")) |start| {
        const tag = tagAt(input, start);
        if (tag == null or speakerId(tag.?.digits) == null)
            return try std.fmt.allocPrint(a, error_prefix ++ " input: speaker tags must be written <|speaker:N|> with N in 0..{d} and no leading zero; got {s}", .{ max_speaker_id, try pyrepr.repr(a, .{ .string = input }) });
        at = start + "<|speaker".len;
    }
    return null;
}

/// ``with_speaker_tag(text, 0)``: speaker 0 speaks unless a tag leads the text after white space.
pub fn tagged(a: Allocator, input: []const u8) Allocator.Error![]const u8 {
    if (tagAt(trimStart(input), 0) != null) return input;
    return std.mem.concat(a, u8, &.{ "<|speaker:0|> ", input });
}

/// The index in ``segments`` of the request's own segment, its speaker-tagged text.
pub const request_segment = 4;

/// The prompt's segments for a checked ``input`` (``problem`` returned null), each tokenized on its own.
pub fn segments(a: Allocator, input: []const u8) Allocator.Error![segment_count][]const u8 {
    return .{ "<|im_start|>system\n", tts_instruction, message_end, "<|im_start|>user\n", try tagged(a, input), message_end, generation_start };
}

/// The prompt's ids: each segment encoded with the server's tokenizer as ``tokenizer.encode(segment).ids`` encodes it.
pub fn encode(a: Allocator, text: model_text.Text, input: []const u8) model_text.Error![]u32 {
    return (try encodeCounted(a, text, input)).ids;
}

/// A prompt's ids and how many of them the request segment encoded to, special tokens included.
pub const Counted = struct { ids: []u32, text_tokens: usize };

/// ``encode``, also counting the request text's share of the ids as the prompt encodes it.
pub fn encodeCounted(a: Allocator, text: model_text.Text, input: []const u8) model_text.Error!Counted {
    const segs = try segments(a, input);
    var parts: [segment_count][]u32 = undefined;
    var total: usize = 0;
    for (segs, 0..) |segment, i| {
        parts[i] = try text.encode(a, segment, true);
        total += parts[i].len;
    }
    const ids = try a.alloc(u32, total);
    var at: usize = 0;
    for (parts) |part| {
        @memcpy(ids[at..][0..part.len], part);
        at += part.len;
    }
    return .{ .ids = ids, .text_tokens = parts[request_segment].len };
}

test "the request segment is the speaker-tagged input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "hello", "  hello", "\u{3000}<|speaker:1|> hi" }) |input|
        try std.testing.expectEqualStrings(try tagged(a, input), (try segments(a, input))[request_segment]);
}

test "white space is the Unicode property, not Python's str.strip set" {
    try std.testing.expect(isWhiteSpace(0x3000) and isWhiteSpace(0x85) and isWhiteSpace(0x0d) and isWhiteSpace(0x200a));
    for ([_]u21{ 0x1c, 0x1f, 0x200b, 0x180e, 0xfeff }) |cp| try std.testing.expect(!isWhiteSpace(cp));
    try std.testing.expectEqualStrings("x \u{3000}", trimStart("\u{3000}\n x \u{3000}"));
    try std.testing.expectEqualStrings("\x1cx", trimStart(" \x1cx"));
}

test "speaker 0 tags untagged text; a leading tag after white space is kept" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "hello", "<|speaker:0|> hello" },
        .{ "<|speaker:0|> hi", "<|speaker:0|> hi" },
        .{ "\n<|speaker:0|> hi", "\n<|speaker:0|> hi" },
        .{ "\u{3000}<|speaker:0|> hi", "\u{3000}<|speaker:0|> hi" },
        .{ "a <|speaker:0|> b", "<|speaker:0|> a <|speaker:0|> b" },
        .{ "a <|speaker:15|> b", "<|speaker:0|> a <|speaker:15|> b" },
        .{ "\x1c<|speaker:0|> hi", "<|speaker:0|> \x1c<|speaker:0|> hi" },
        .{ "\x1f", "<|speaker:0|> \x1f" },
    };
    for (cases) |c| {
        try std.testing.expect(try problem(a, c[0]) == null);
        try std.testing.expectEqualStrings(c[1], try tagged(a, c[0]));
    }
    for (0..16) |id| {
        const dialogue = try std.fmt.allocPrint(a, "\u{3000}<|speaker:{d}|> First. <|speaker:0|> Reply.", .{id});
        try std.testing.expect(try problem(a, dialogue) == null);
        try std.testing.expectEqualStrings(dialogue, try tagged(a, dialogue));
    }
}

test "empty input, malformed speaker tags and structural tokens are refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const malformed = [_][]const u8{ "<|speaker:99|> x", "<|speaker:16|> x", "a <|speaker:99|> b", "<|speaker:01|> x", "<|speaker:00|> x", "<|speaker:|> x", "<|speaker0|> x", "hi <|speaker", "<|speaker:abc|> x", "<|speaker:0> x", "  <|speaker:abc|> hi", "<|speaker:2|> x <|speaker:01|>" };
    for (malformed) |text| {
        const message = (try problem(a, text)) orelse return error.TestUnexpectedResult;
        try std.testing.expect(std.mem.startsWith(u8, message, "Drama 3 request: input: speaker tags must be written <|speaker:N|> with N in 0..15 and no leading zero; got "));
    }
    for ([_][]const u8{ "", " ", "\u{3000}\u{2028}\t" }) |blank|
        try std.testing.expectEqualStrings("Drama 3 request: input: text must not be empty", (try problem(a, blank)).?);
    for (structural_tokens) |token| {
        const message = (try problem(a, try std.mem.concat(a, u8, &.{ "say ", token, " it" }))).?;
        try std.testing.expect(std.mem.indexOf(u8, message, " is written by the prompt builder and must not appear in caller text") != null);
    }
    for ([_][]const u8{ "<|semantic:", "<|semantic:12|>" }) |text| try std.testing.expect(try problem(a, text) != null);
    for ([_][]const u8{ "hi <|audio_separator|> there", "<|fim_prefix|> hi", "<|speaker:0|> current part<|endofturn|>next part" }) |content|
        try std.testing.expect(try problem(a, content) == null);
}

fn scalarTrimStart(text: []const u8) []const u8 {
    var it = std.unicode.Utf8View.initUnchecked(text).iterator();
    while (true) {
        const at = it.i;
        const cp = it.nextCodepoint() orelse return text[text.len..];
        if (!isWhiteSpace(cp)) return text[at..];
    }
}

test "fast trimStart, single-gate problem priority, and exact encodeCounted match scalar oracle under OOM" {
    const t = std.testing;
    const trim_cases = [_][]const u8{
        "",
        "   \t\n\r\x0b\x0c",
        " \x1cfoo",
        " \x1ffoo",
        "\t\n\r hello",
        " \u{3000}\u{0085}\u{00a0}\u{200a}ok",
        "\u{200b}zwsp",
        "\u{feff}bom",
        "plain",
    };
    for (trim_cases) |c| try t.expectEqualStrings(scalarTrimStart(c), trimStart(c));
    var byte_buf: [2]u8 = .{ 0, 'x' };
    for (0..128) |b| {
        byte_buf[0] = @intCast(b);
        try t.expectEqualStrings(scalarTrimStart(&byte_buf), trimStart(&byte_buf));
    }

    const Dummy = struct {
        fn enc(_: *anyopaque, a: Allocator, s: []const u8, _: bool) model_text.Error![]u32 {
            const out = try a.alloc(u32, s.len);
            for (out, s) |*d, c| d.* = c;
            return out;
        }
        var unused: u8 = 0;
        const vt: model_text.Text.VTable = .{ .encode = enc, .decode = undefined, .token_id = undefined, .token_string = undefined, .vocab_size = undefined, .eos_ids = undefined, .render = undefined, .template_source = undefined };
        fn text() model_text.Text {
            return .{ .ctx = &unused, .vtable = &vt };
        }
    };

    const Run = struct {
        fn go(alloc: Allocator) !void {
            var arena: std.heap.ArenaAllocator = .init(alloc);
            defer arena.deinit();
            const a = arena.allocator();
            try t.expect(try problem(a, "plain ascii without angle tags") == null);
            const both = "prefix <|speaker:99|> mid <|voice|> tail";
            const msg = (try problem(a, both)).?;
            try t.expect(std.mem.indexOf(u8, msg, "<|voice|>") != null);
            const counted = try encodeCounted(a, Dummy.text(), "hi");
            try t.expectEqual("<|speaker:0|> hi".len, counted.text_tokens);
            const segs = try segments(a, "hi");
            var want_len: usize = 0;
            for (segs) |s| want_len += s.len;
            try t.expectEqual(want_len, counted.ids.len);
            const rs = try rows(a, counted.ids[0..4]);
            try t.expectEqual(@as(usize, 4), rs.len);
        }
    };
    try t.checkAllAllocationFailures(t.allocator, Run.go, .{});
}
