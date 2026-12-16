//! Operations moved from tokenizer.zig; bodies are unchanged.
const owner = @import("tokenizer.zig");
const std = @import("std");
const Tokenizer = owner.Tokenizer;

test "tokenizer.json malformed shapes refuse instead of panicking" {
    if (comptime !owner.st.maps_files) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const writeTok = struct {
        fn write(d: std.Io.Dir, wio: std.Io, body: []const u8) !void {
            try d.writeFile(wio, .{ .sub_path = "tokenizer.json", .data = body });
        }
    }.write;

    // A well-formed tokenizer.json still loads end to end.
    try writeTok(tmp.dir, io, "{\"model\":{\"vocab\":{\"a\":0,\"b\":1},\"merges\":[[\"a\",\"b\"],[\"a\",5]]},\"added_tokens\":[{\"id\":2,\"content\":\"<s>\",\"special\":true}]}");
    var tok = try Tokenizer.load(a, dir);
    try std.testing.expectEqual(@as(?u32, 2), tok.bos_id);
    tok.deinit();

    // Missing "merges" is tolerated.
    try writeTok(tmp.dir, io, "{\"model\":{\"vocab\":{\"a\":0}}}");
    var tok2 = try Tokenizer.load(a, dir);
    tok2.deinit();

    const bad = [_][]const u8{
        // Top level is not an object.
        "[1,2,3]",
        // "model" missing / wrong type.
        "{\"vocab\":{\"a\":0}}",
        "{\"model\":\"x\"}",
        // "vocab" missing / wrong type.
        "{\"model\":{}}",
        "{\"model\":{\"vocab\":\"nope\"}}",
        // Vocab id is not an integer, negative, or wider than u32.
        "{\"model\":{\"vocab\":{\"a\":1.5}}}",
        "{\"model\":{\"vocab\":{\"a\":-3}}}",
        "{\"model\":{\"vocab\":{\"a\":4294967296}}}",
        // added_tokens entries that are not objects or lack fields.
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[\"x\"]}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"content\":\"<s>\"}]}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"id\":1}]}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"id\":18446744073709551615,\"content\":\"x\"}]}",
    };
    for (bad) |body| {
        try writeTok(tmp.dir, io, body);
        try std.testing.expectError(error.InvalidTokenizer, Tokenizer.load(a, dir));
    }
}

test {
    _ = @import("tokenizer_scratch_test.zig");
}
