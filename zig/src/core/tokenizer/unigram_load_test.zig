//! tokenizer.json Unigram loading, Metaspace schemes, a Precompiled normalizer, and spiece.model discovery.
const std = @import("std");
const tokenizer = @import("tokenizer.zig");
const fixture = @import("precompiled_fixture.zig");
const spiece = @import("spiece_fixture.zig");

const base =
    \\{"model":{"type":"Unigram","unk_id":0,"byte_fallback":false,
    \\ "vocab":[["<unk>",0.0],["▁",-3.0],["▁Hello",-1.0],["Hello",-2.0],["▁world",-1.0],["world",-2.5]]},
    \\ "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"SCHEME","split":true},
    \\ "decoder":{"type":"Sequence","decoders":[{"type":"Metaspace","replacement":"▁","prepend_scheme":"never"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]}}
;

fn withScheme(a: std.mem.Allocator, scheme: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, a, base, "SCHEME", scheme);
}

fn expectEncode(t: *const tokenizer.Tokenizer, a: std.mem.Allocator, text: []const u8, want: []const u32) !void {
    const ids = try t.encode(a, text);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, want, ids);
}

test "a Unigram tokenizer.json encodes and decodes through Metaspace" {
    const a = std.testing.allocator;
    const json = try withScheme(a, "always");
    defer a.free(json);
    var t = try tokenizer.parse(a, json);
    defer t.deinit();
    try std.testing.expectEqual(tokenizer.Kind.unigram, t.model.kind);
    try expectEncode(&t, a, "Hello world", &.{ 2, 4 });
    const text = try t.decode(a, &.{ 2, 4 }, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("Hello world", text);
}

test "a Metaspace decoder drops the first dummy space for always and first" {
    const a = std.testing.allocator;
    const json =
        \\{"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁",-3.0],["▁Hello",-1.0],["▁world",-1.0]]},
        \\ "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
        \\ "decoder":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always"}}
    ;
    var t = try tokenizer.parse(a, json);
    defer t.deinit();
    const text = try t.decode(a, &.{ 2, 3 }, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("Hello world", text);
    const never =
        \\{"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁",-3.0],["▁Hello",-1.0],["▁world",-1.0]]},
        \\ "decoder":{"type":"Metaspace","replacement":"▁","prepend_scheme":"never"}}
    ;
    var u = try tokenizer.parse(a, never);
    defer u.deinit();
    const kept = try u.decode(a, &.{ 2, 3 }, false);
    defer a.free(kept);
    try std.testing.expectEqualStrings(" Hello world", kept);
}

test "Metaspace prepend_scheme always, first and never select the dummy prefix" {
    const a = std.testing.allocator;
    inline for (.{ .{ "never", &[_]u32{ 3, 4 } }, .{ "always", &[_]u32{ 2, 4 } } }) |case| {
        const json = try withScheme(a, case[0]);
        defer a.free(json);
        var t = try tokenizer.parse(a, json);
        defer t.deinit();
        try expectEncode(&t, a, "Hello world", case[1]);
    }
    const first =
        \\{"added_tokens":[{"id":6,"content":"<sep>","special":true}],
        \\ "model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁",-3.0],["▁Hello",-1.0],["Hello",-2.0],["▁world",-1.0],["world",-2.5]]},
        \\ "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":true}}
    ;
    var t = try tokenizer.parse(a, first);
    defer t.deinit();
    try expectEncode(&t, a, "Hello<sep>world", &.{ 2, 6, 5 });
}

test "a Precompiled normalizer applies the charsmap before Metaspace" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{.{ .key = "Ａ", .text = "A" }};
    const charsmap = try fixture.buildMap(a, &entries);
    defer a.free(charsmap);
    const encoder = std.base64.standard.Encoder;
    const b64 = try a.alloc(u8, encoder.calcSize(charsmap.len));
    defer a.free(b64);
    _ = encoder.encode(b64, charsmap);
    const json = try std.fmt.allocPrint(a,
        \\{{"normalizer":{{"type":"Precompiled","precompiled_charsmap":"{s}"}},
        \\ "model":{{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁A",-1.0],["A",-1.0]]}},
        \\ "pre_tokenizer":{{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}},
        \\ "decoder":{{"type":"Sequence","decoders":[{{"type":"Metaspace","replacement":"▁","prepend_scheme":"never"}},{{"type":"Fuse"}},{{"type":"Strip","content":" ","start":1,"stop":0}}]}}}}
    , .{b64});
    defer a.free(json);
    var t = try tokenizer.parse(a, json);
    defer t.deinit();
    try expectEncode(&t, a, "Ａ", &.{1});
    const text = try t.decode(a, &.{1}, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("A", text);
}

test "a tokenizer.json Unigram falls back to <0xNN> bytes for an unknown character" {
    const a = std.testing.allocator;
    const json =
        \\{"model":{"type":"Unigram","unk_id":0,"byte_fallback":true,
        \\ "vocab":[["<unk>",0.0],["▁",-2.0],["<0x41>",0.0]]},
        \\ "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
        \\ "decoder":{"type":"Sequence","decoders":[{"type":"Metaspace","replacement":"▁","prepend_scheme":"never"},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]}}
    ;
    var t = try tokenizer.parse(a, json);
    defer t.deinit();
    try expectEncode(&t, a, "A", &.{ 1, 2 });
    const text = try t.decode(a, &.{ 1, 2 }, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("A", text);
}

test "a tokenizer.json Unigram segments emoji and punctuation without an unknown" {
    const a = std.testing.allocator;
    const json =
        \\{"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁",-3.0],["▁Hello",-1.0],[",",-1.0],["▁world",-1.0],["!",-1.0],["😀",-1.0]]},
        \\ "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
        \\ "decoder":{"type":"Sequence","decoders":[{"type":"Metaspace","replacement":"▁","prepend_scheme":"never"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]}}
    ;
    var t = try tokenizer.parse(a, json);
    defer t.deinit();
    try expectEncode(&t, a, "Hello, world! 😀", &.{ 2, 3, 4, 5, 1, 6 });
}

test "a <0xNN> spelling is literal text unless byte fallback claims it" {
    const a = std.testing.allocator;
    const literal =
        \\{"model":{"type":"Unigram","unk_id":0,"byte_fallback":false,
        \\ "vocab":[["<unk>",0.0],["▁",-2.0],["<0x41>",-1.0]]},
        \\ "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}}
    ;
    var t = try tokenizer.parse(a, literal);
    defer t.deinit();
    try expectEncode(&t, a, "<0x41>", &.{ 1, 2 });
    const fallback =
        \\{"model":{"type":"Unigram","unk_id":0,"byte_fallback":true,
        \\ "vocab":[["<unk>",0.0],["▁",-2.0],["<0x41>",-1.0]]},
        \\ "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}}
    ;
    var u = try tokenizer.parse(a, fallback);
    defer u.deinit();
    try expectEncode(&u, a, "<0x41>", &.{ 1, 0, 0, 0, 0, 0, 0 });
}

test "an empty Precompiled charsmap is the identity normalizer" {
    const a = std.testing.allocator;
    var t = try tokenizer.parse(a,
        \\{"normalizer":{"type":"Precompiled","precompiled_charsmap":""},
        \\ "model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0}}}
    );
    defer t.deinit();
    try expectEncode(&t, a, "a", &.{0});
}

test "a Unigram without unk_id loads but cannot spell an unknown character" {
    const a = std.testing.allocator;
    var t = try tokenizer.parse(a, "{\"model\":{\"type\":\"Unigram\",\"vocab\":[[\"a\",0.0],[\"▁\",-1.0]]}}");
    defer t.deinit();
    try expectEncode(&t, a, "a", &.{0});
    try std.testing.expectError(error.UnknownTokenMissing, t.encode(a, "b"));
}

test "an invalid Unigram document is refused" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parse(a, "{\"model\":{\"type\":\"Unigram\",\"vocab\":[]}}"));
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parse(a, "{\"model\":{\"type\":\"Unigram\",\"unk_id\":9,\"vocab\":[[\"a\",0.0]]}}"));
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parse(a, "{\"model\":{\"type\":\"Unigram\",\"vocab\":[[\"a\"]]}}"));
    try std.testing.expectError(error.SyntaxError, tokenizer.parse(a, "not json"));
}

test "a directory's spiece.model loads directly and never shadows tokenizer.json" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pieces = [_]spiece.Piece{
        .{ .text = "<unk>", .kind = 2 },
        .{ .text = "▁", .score = -2 },
        .{ .text = "hi", .score = -1 },
    };
    const model_bytes = try spiece.buildModel(a, &pieces, .{}, .{});
    defer a.free(model_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "spiece.model", .data = model_bytes });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    var t = try tokenizer.loadTokenizer(io, a, dir);
    defer t.deinit();
    try expectEncode(&t, a, "hi", &.{ 1, 2 });
    const direct = try std.fmt.allocPrint(a, "{s}/spiece.model", .{dir});
    defer a.free(direct);
    var u = try tokenizer.loadTokenizer(io, a, direct);
    defer u.deinit();
    const text = try u.decode(a, &.{ 1, 2 }, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("hi", text);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"WordLevel\",\"unk_token\":\"?\",\"vocab\":{\"?\":0,\"hi\":1}}}" });
    var json = try tokenizer.loadTokenizer(io, a, dir);
    defer json.deinit();
    try std.testing.expectEqual(tokenizer.Kind.wordlevel, json.model.kind);
    try expectEncode(&json, a, "hi", &.{1});
}

test "security: a tokenizer.json or spiece.model of 128 MiB or more is refused, not read whole" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const cap: u64 = 128 << 20;
    // sparse files: the length is the test, no byte of either is written
    for ([_][]const u8{ "tokenizer.json", "spiece.model" }, [_][]const u8{ "", "/spiece.model" }) |name, suffix| {
        var file = try tmp.dir.createFile(io, name, .{});
        try file.setLength(io, cap);
        file.close(io);
        const path = try std.fmt.allocPrint(a, "{s}{s}", .{ dir, suffix });
        defer a.free(path);
        try std.testing.expectError(error.StreamTooLong, tokenizer.loadTokenizer(io, a, path));
    }
    // one byte less is read and then refused for what it holds, not for its size
    var file = try tmp.dir.openFile(io, "tokenizer.json", .{ .mode = .read_write });
    try file.setLength(io, cap - 1);
    file.close(io);
    if (tokenizer.loadTokenizer(io, a, dir)) |opened| {
        var t = opened;
        t.deinit();
        return error.TestUnexpectedResult;
    } else |err| try std.testing.expect(err != error.StreamTooLong);
}

test "tokenizer model rejects non-finite unigram scores and negative or non-finite BPE dropout" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parse(a, "{\"model\":{\"type\":\"Unigram\",\"vocab\":[[\"a\",1e999]]}}"));
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parse(a, "{\"model\":{\"type\":\"Unigram\",\"vocab\":[[\"a\",-1e999]]}}"));
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parse(a, "{\"model\":{\"type\":\"BPE\",\"dropout\":-0.5,\"vocab\":{\"a\":0},\"merges\":[]}}"));
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parse(a, "{\"model\":{\"type\":\"BPE\",\"dropout\":-1e999,\"vocab\":{\"a\":0},\"merges\":[]}}"));
    try std.testing.expectError(error.UnsupportedModel, tokenizer.parse(a, "{\"model\":{\"type\":\"BPE\",\"dropout\":0.1,\"vocab\":{\"a\":0},\"merges\":[]}}"));
    var ok = try tokenizer.parse(a, "{\"model\":{\"type\":\"BPE\",\"dropout\":0.0,\"vocab\":{\"a\":0},\"merges\":[]}}");
    ok.deinit();
}
