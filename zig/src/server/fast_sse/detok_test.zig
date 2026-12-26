//! A stream that reads each token once against the two decodes it replaces, chunk by chunk.
const std = @import("std");
const tokenizer = @import("tokenizer");
const reply_text = @import("../reply_text.zig");
const model_text = @import("../model_text.zig");
const HfText = @import("../hf_text.zig").HfText;
const GgufText = @import("../gguf_text.zig").GgufText;
const NemochonkText = @import("../nemochonk_text.zig").NemochonkText;
const detok = @import("detok.zig");
const Source = @import("source.zig").Source;
const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

/// Streams `ids` in chunks of up to four, through `source` and by decoding twice: every chunk must agree.
fn agree(a: Allocator, rng: std.Random, source: Source, ctx: anytype, decode: anytype, ids: []const u32) !void {
    var once: detok.Incremental = .{ .source = source };
    var twice: detok.Incremental = .{};
    var at: usize = 0;
    while (at < ids.len) {
        const end = @min(ids.len, at + rng.uintLessThan(usize, 5)); // a chunk may bring no token
        const got = try once.extend(a, ctx, decode, ids[at..end]);
        try std.testing.expectEqualStrings(try twice.extend(a, ctx, decode, ids[at..end]), got);
        try expectEqual(twice.pending(), once.pending());
        try expectEqual(twice.prefix, once.prefix);
        try expectEqual(twice.read, once.read);
        at = end;
    }
}

/// `n` random ids below `limit`; every other one follows the id before it, so split characters often come whole.
fn draw(a: Allocator, rng: std.Random, n: usize, limit: u32) ![]u32 {
    const ids = try a.alloc(u32, n);
    var last: u32 = 0;
    for (ids) |*id| {
        id.* = if (rng.boolean() and last + 1 < limit) last + 1 else rng.uintLessThan(u32, limit);
        last = id.*;
    }
    return ids;
}

/// A vocabulary of any bytes. An id it lacks adds nothing, or if `strict` turns the whole text into U+FFFD.
const Pieces = struct {
    list: []const []const u8,
    strict: bool,

    fn decode(t: *const Pieces, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var raw: std.ArrayList(u8) = .empty;
        for (ids) |id| {
            if (id < t.list.len) try raw.appendSlice(a, t.list[id]) else if (t.strict) return a.dupe(u8, "\u{fffd}");
        }
        var out: std.ArrayList(u8) = .empty;
        try tokenizer.unicode.appendLossy(&out, a, raw.items);
        return out.items;
    }

    fn append(ctx: *const anyopaque, out: *std.ArrayList(u8), a: Allocator, id: u32) Allocator.Error!bool {
        const t: *const Pieces = @ptrCast(@alignCast(ctx));
        if (id >= t.list.len) return !t.strict;
        try out.appendSlice(a, t.list[id]);
        return true;
    }
};

/// Tokens of whole characters, one of them U+FFFD, and a token of none.
const whole = [_][]const u8{ "a", " the", "", "\u{e9}", "\u{20ac}!", "\u{1f600}", "\u{fffd}" };
/// Characters cut in every way, each piece followed by its rest; the last pair is U+FFFD itself.
const cut = [_][]const u8{ "\xe2", "\x82", "\xac", "\xe2\x82", "\xac ", "\xf0", "\x9f\x98", "\x80", "\xf0\x9f\x98", "\x80b", "\xc3", "\xa9", "\xef\xbf", "\xbd" };
/// Bytes no UTF-8 text holds: a lone continuation, a surrogate, a lead past U+10FFFF and two that never occur.
const never = [_][]const u8{ "\xbf", "\xed\xa0\x80", "\xf4\x90", "\xc0", "\xff" };
const pieces = whole ++ cut ++ never;

test "Server recovery: a stream that reads each token once sends the text two decodes gave, whatever bytes its tokens hold" {
    var prng: std.Random.DefaultPrng = .init(52);
    const rng = prng.random();
    for ([_]bool{ false, true }) |strict| {
        const t: Pieces = .{ .list = &pieces, .strict = strict };
        for (0..500) |round| {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const ids = try draw(a, rng, 24, pieces.len);
            if (round % 4 == 0) ids[rng.uintLessThan(usize, ids.len)] = pieces.len; // an id the vocabulary lacks
            try agree(a, rng, .{ .ctx = &t, .append = Pieces.append }, &t, Pieces.decode, ids);
        }
    }
}

test "Server recovery: bytes end whole exactly when their lossy text ends in a character that is not U+FFFD" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const edges = "A\x80\x90\xa0\xbd\xbf\xc2\xe0\xef\xf0\xf4"; // where UTF-8's byte ranges start and end
    var text: std.ArrayList(u8) = .empty;
    var bytes: [5]u8 = undefined;
    for (0..bytes.len + 1) |len| {
        for (0..std.math.pow(usize, edges.len, len)) |n| {
            var rest = n;
            for (bytes[0..len]) |*b| {
                b.* = edges[rest % edges.len];
                rest /= edges.len;
            }
            text.clearRetainingCapacity();
            try tokenizer.unicode.appendLossy(&text, arena.allocator(), bytes[0..len]);
            const own = len > 0 and !std.mem.endsWith(u8, text.items, "\u{fffd}");
            try expectEqual(own, detok.endsWhole(bytes[0..len]));
        }
    }
}

/// GPT-2's character for a byte: printable bytes stand for themselves, the others count up from U+0100.
fn letter(byte: u8) u21 {
    var next: u21 = 0x100;
    for (0..256) |b| {
        const printable = (b >= '!' and b <= '~') or (b >= 0xa1 and b <= 0xac) or b >= 0xae;
        if (b == byte) return if (printable) @intCast(b) else next;
        if (!printable) next += 1;
    }
    unreachable;
}

/// A tokenizer.json holding every byte, then `words`, then `added` as added tokens, under `decoder`.
fn tokenizerJson(a: Allocator, added: []const []const u8, decoder: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"added_tokens\":[");
    for (added, 256 + words.len..) |name, id| {
        if (id > 256 + words.len) try out.append(a, ',');
        try out.print(a, "{{\"id\":{d},\"content\":{f},\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}", .{ id, std.json.fmt(name, .{}) });
    }
    try out.print(a, "],\"decoder\":{s},\"model\":{{\"type\":\"BPE\",\"merges\":[],\"vocab\":{{", .{decoder});
    for (0..256) |b| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(letter(@intCast(b)), &buf);
        try out.print(a, "{s}{f}:{d}", .{ if (b > 0) "," else "", std.json.fmt(buf[0..n], .{}), b });
    }
    for (words, 256..) |word, id| try out.print(a, ",{f}:{d}", .{ std.json.fmt(word, .{}), id });
    try out.appendSlice(a, "}}}");
    return out.items;
}

/// Byte-level tokens: a word, a euro sign in two tokens, half an emoji, and one character no byte stands for.
const words = [_][]const u8{ "\u{120}the", "\u{e2}\u{124}", "\u{ac}\u{120}", "\u{f0}\u{141}", "\u{4f60}\u{120}" };
const byte_level = "{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true}";

/// Random replies streamed both ways, every fourth with an id that `text` lacks.
fn agreeAll(rng: std.Random, text: model_text.Text) !void {
    const source = text.raw orelse return error.NoSource;
    for (0..60) |round| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const ids = try draw(arena.allocator(), rng, 32, text.vocabSize());
        if (round % 4 == 0) ids[rng.uintLessThan(usize, ids.len)] = text.vocabSize();
        try agree(arena.allocator(), rng, source, text, reply_text.decodeText, ids);
    }
}

test "Server recovery: each server text that lends its tokens' bytes streams what its own decode gives" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng: std.Random.DefaultPrng = .init(0x55e);
    const rng = prng.random();
    // markers whose characters all stand for bytes, some of them or, in DeepSeek's, none
    const added = [_][]const u8{ "<|im_end|>", "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>", "<|\u{e9}|>", "</think>" };
    for ([_][]const u8{ byte_level, "{\"type\":\"Sequence\",\"decoders\":[" ++ byte_level ++ ",{\"type\":\"Fuse\"}]}" }) |decoder| {
        const file = try tokenizerJson(a, &added, decoder);
        var hf: HfText = .{ .gpa = gpa, .arena = .init(gpa), .tok = try tokenizer.parse(gpa, file) };
        defer hf.arena.deinit();
        defer hf.tok.deinit();
        try agreeAll(rng, hf.text());
        var gguf: GgufText = .{ .gpa = gpa, .arena = .init(gpa), .hf_tok = hf.tok };
        defer gguf.arena.deinit();
        try agreeAll(rng, gguf.text());
    }
    var file: std.ArrayList(u8) = .empty;
    try file.appendSlice(a, "{\"vocab\":[");
    var rank: usize = 0;
    for (pieces) |piece| if (piece.len > 0) {
        var buf: [16]u8 = undefined;
        const coded = std.base64.standard.Encoder.encode(&buf, piece);
        try file.print(a, "{s}{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ if (rank > 0) "," else "", rank, coded });
        rank += 1;
    };
    try file.print(a, "],\"config\":{{\"default_num_special_tokens\":4,\"default_vocab_size\":{d}}},\"special_tokens\":[", .{4 + rank});
    for ([_][]const u8{ "<unk>", "[TOOL_CALLS]", "[THINK]", "</s>" }, 0..) |name, id| {
        const shape = "{s}{{\"rank\":{d},\"token_str\":\"{s}\",\"is_control\":{}}}";
        try file.print(a, shape, .{ if (id > 0) "," else "", id, name, id != 2 });
    }
    try file.appendSlice(a, "]}");
    var tekken: NemochonkText = .{ .gpa = gpa, .tok = try tokenizer.tekken.Tekken.parse(gpa, file.items) };
    defer tekken.tok.deinit();
    try agreeAll(rng, tekken.text());
    const kimi = try @import("../kimi_text_test.zig").synthetic(gpa);
    defer kimi.deinit();
    try agreeAll(rng, kimi.text());
    var bench: @import("../stream_scan_text.zig").Text = .{};
    try agreeAll(rng, bench.text());
}

test "Server recovery: a decoder that reads tokens together, or markers the server respells, keep the two decodes" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    for ([_]struct { []const []const u8, []const u8 }{
        .{ &.{}, "{\"type\":\"ByteFallback\"}" },
        .{ &.{}, "null" },
        .{ &.{ "</think:opensource>", "<tool_call:opensource>" }, byte_level },
        .{ &.{ "</ernie:think>", "<ernie:tool_call>" }, byte_level },
    }) |case| {
        const file = try tokenizerJson(arena.allocator(), case[0], case[1]);
        var hf: HfText = .{ .gpa = gpa, .arena = .init(gpa), .tok = try tokenizer.parse(gpa, file) };
        defer hf.arena.deinit();
        defer hf.tok.deinit();
        try expect(hf.text().raw == null);
    }
}

test "Server recovery: once its lists have room, a stream reads every token without a heap call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng: std.Random.DefaultPrng = .init(7);
    const t: Pieces = .{ .list = &pieces, .strict = false };
    const ids = try draw(a, prng.random(), 2000, pieces.len);
    var inc: detok.Incremental = .{ .source = .{ .ctx = &t, .append = Pieces.append } };
    try inc.tokens.ensureTotalCapacity(a, ids.len);
    try inc.held.ensureTotalCapacity(a, 4 * ids.len);
    try inc.text.ensureTotalCapacity(a, 12 * ids.len); // each byte may show as U+FFFD, three bytes
    for (ids) |*id| _ = try inc.extend(std.testing.failing_allocator, &t, Pieces.decode, id[0..1]);
    try std.testing.expectEqualStrings(try t.decode(a, ids[0..inc.read]), inc.text.items);
}
