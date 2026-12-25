//! Byte-level decode a token at a time: ``decode`` is every token's bytes joined, then read as lossy UTF-8.
const std = @import("std");
const steps = @import("steps.zig");
const unicode = @import("unicode.zig");
const tokenizer = @import("tokenizer.zig");
const Tokenizer = tokenizer.Tokenizer;
const Allocator = std.mem.Allocator;

/// Whether that holds for `t`: its decoder is the byte-level step alone, or that step and then only a fuse.
pub fn holds(t: *const Tokenizer) bool {
    return if (t.decoder) |*d| byteLevel(d) else false;
}

fn byteLevel(d: *const steps.Decoder) bool {
    if (d.* != .sequence) return d.* == .byte_level;
    for (d.sequence, 0..) |*step, i| {
        const fits = if (i == 0) byteLevel(step) else step.* == .fuse;
        if (!fits) return false;
    }
    return d.sequence.len > 0;
}

/// Appends token `id`'s bytes; an id the vocabulary lacks adds none, as ``decode`` skips it.
pub fn append(t: *const Tokenizer, out: *std.ArrayList(u8), a: Allocator, id: u32) Allocator.Error!void {
    const token = t.id_to_token.get(id) orelse return;
    return steps.appendBytes(out, a, token);
}

/// A tokenizer.json of every byte as a token, then `more`, with `decoder` as its decoder's JSON.
fn sample(a: Allocator, more: []const []const u8, decoder: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"added_tokens\":[],\"decoder\":");
    try out.appendSlice(a, decoder);
    try out.appendSlice(a, ",\"model\":{\"type\":\"BPE\",\"merges\":[],\"vocab\":{");
    for (steps.byte_chars, 0..) |cp, id| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(cp, &buf);
        try out.print(a, "{f}:{d},", .{ std.json.fmt(buf[0..n], .{}), id });
    }
    for (more, 256..) |piece, id| try out.print(a, "{f}:{d},", .{ std.json.fmt(piece, .{}), id });
    out.items.len -= 1; // the last comma
    try out.appendSlice(a, "}}}");
    return out.items;
}

test "byte-level decode is its tokens' bytes joined, whatever the tokens" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // whole and split characters, an escape's look-alike, and tokens with a character that stands for no byte
    const more = [_][]const u8{ "\u{120}the", "\u{e2}\u{124}", "\u{ac}", "<|im_end|>", "<\u{ff5c}end\u{2581}of\u{ff5c}>", "<|\u{e9}|>", "\u{120}\u{4f60}" };
    for ([_][]const u8{ "{\"type\":\"ByteLevel\"}", "{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"ByteLevel\"},{\"type\":\"Fuse\"}]}" }) |decoder| {
        var t = try tokenizer.parse(std.testing.allocator, try sample(a, &more, decoder));
        defer t.deinit();
        try std.testing.expect(holds(&t));
        // alone, a token is its characters' bytes, or its own text once one of them stands for no byte
        const alone = [_][]const u8{ " the", "\xe2\x82", "\xac", "<|im_end|>", "<\u{ff5c}end\u{2581}of\u{ff5c}>", "<|\xe9|>", "\u{120}\u{4f60}" };
        for (alone, 256..) |want, id| {
            var bytes: std.ArrayList(u8) = .empty;
            try append(&t, &bytes, a, @intCast(id));
            try std.testing.expectEqualStrings(want, bytes.items);
        }
        var prng: std.Random.DefaultPrng = .init(52);
        const rng = prng.random();
        for (0..400) |round| {
            var ids: [12]u32 = undefined;
            const n = round % (ids.len + 1);
            for (ids[0..n]) |*id| id.* = if (rng.boolean()) rng.uintLessThan(u32, 256 + more.len + 2) else 256 + rng.uintLessThan(u32, more.len);
            var bytes: std.ArrayList(u8) = .empty;
            for (ids[0..n]) |id| try append(&t, &bytes, a, id);
            var joined: std.ArrayList(u8) = .empty;
            try unicode.appendLossy(&joined, a, bytes.items);
            try std.testing.expectEqualStrings(try t.decode(a, ids[0..n], false), joined.items);
        }
    }
}

test "a decoder that reads its tokens together is not a byte join" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "null",
        "{\"type\":\"ByteFallback\"}",
        "{\"type\":\"Fuse\"}",
        "{\"type\":\"Metaspace\",\"replacement\":\"\u{2581}\",\"prepend_scheme\":\"always\",\"split\":true}",
        "{\"type\":\"Sequence\",\"decoders\":[]}",
        "{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"Fuse\"},{\"type\":\"ByteLevel\"}]}",
        "{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"ByteLevel\"},{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}]}",
    }) |decoder| {
        var t = try tokenizer.parse(std.testing.allocator, try sample(a, &.{"ab"}, decoder));
        defer t.deinit();
        try std.testing.expect(!holds(&t));
    }
}
