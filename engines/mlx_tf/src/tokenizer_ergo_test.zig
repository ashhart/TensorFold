//! Host regression tests for Ergo metaspace dummy-prefix handling (#6924) and whitespace-run added tokens (#6926).
const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const ws = @import("tokenizer_ws.zig");

fn writeFixture(dir_path: []const u8, json_text: []const u8) !void {
    const io = std.testing.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    const full = try std.fs.path.join(std.testing.allocator, &.{ dir_path, "tokenizer.json" });
    defer std.testing.allocator.free(full);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = full, .data = json_text });
}

test "hfAddsDummyPrefix returns false only for bare Replace normalizer with null pre_tokenizer" {
    const a = std.testing.allocator;
    const ergo_p = try std.json.parseFromSlice(std.json.Value, a, "{\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"▁\"},\"pre_tokenizer\":null}", .{});
    defer ergo_p.deinit();
    try std.testing.expect(!ws.hfAddsDummyPrefix(ergo_p.value.object));

    const llama_p = try std.json.parseFromSlice(std.json.Value, a, "{\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Prepend\"}]},\"pre_tokenizer\":null}", .{});
    defer llama_p.deinit();
    try std.testing.expect(ws.hfAddsDummyPrefix(llama_p.value.object));

    const meta_p = try std.json.parseFromSlice(std.json.Value, a, "{\"normalizer\":{\"type\":\"Replace\"},\"pre_tokenizer\":{\"type\":\"Metaspace\"}}", .{});
    defer meta_p.deinit();
    try std.testing.expect(ws.hfAddsDummyPrefix(meta_p.value.object));
}

test "Ergo tokenizer omits dummy prefix (#6924), splits whitespace-run added tokens and decodes space runs (#6926)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp_buf: [128]u8 = undefined;
    const tmp_dir = try std.fmt.bufPrint(&tmp_buf, "/tmp/tf-ergo-tok-test-{d}", .{std.testing.random_seed});
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    const ergo_json =
        \\{
        \\  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        \\  "pre_tokenizer": null,
        \\  "added_tokens": [
        \\    {"id": 10, "content": "<ctrl0>", "special": true},
        \\    {"id": 11, "content": "<ctrl100>", "special": true},
        \\    {"id": 12, "content": "\n", "special": false, "normalized": true},
        \\    {"id": 13, "content": "\t\t\t", "special": false, "normalized": true},
        \\    {"id": 14, "content": "▁▁▁▁", "special": false, "normalized": true},
        \\    {"id": 15, "content": "▁▁▁", "special": false, "normalized": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "<0x09>": 1, "S": 2, "y": 3, "s": 4, "Sys": 5, "▁Sys": 6,
        \\      "H": 7, "i": 8, "Hi": 9, "▁Hi": 16, "▁": 17, "x": 18, "▁x": 19
        \\    },
        \\    "merges": [["S", "y"], ["H", "i"], ["▁", "x"]]
        \\  }
        \\}
    ;
    try writeFixture(tmp_dir, ergo_json);
    var tok = try tok_mod.Tokenizer.load(a, tmp_dir);
    defer tok.deinit();

    // #6924: no dummy prefix after start or control tokens
    try std.testing.expect(!tok.add_prefix_space);
    const ids = try tok.encode(a, "Hi<ctrl0>Hi<ctrl100>\n\t\t\tx       x");
    defer a.free(ids);
    // Expected: Hi(9), <ctrl0>(10), Hi(9), <ctrl100>(11), \n(12), \t\t\t(13), x(18), 4-spaces(14), 3-spaces(15), x(18)
    try std.testing.expectEqualSlices(u32, &.{ 9, 10, 9, 11, 12, 13, 18, 14, 15, 18 }, ids);

    // #6926: non-special space-run added tokens decode to ASCII spaces, not literal metaspace glyphs
    try std.testing.expectEqualStrings("    ", tok.decodeToken(14));
    try std.testing.expectEqualStrings("   ", tok.decodeToken(15));
    try std.testing.expectEqualStrings("<ctrl0>", tok.decodeToken(10));
}

test "Tokenizer.load cleans up without double-free or leaks across OOM sweep" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);

    const json_text =
        \\{
        \\  "added_tokens": [
        \\    {"id": 1, "content": "<override>", "special": true},
        \\    {"id": 3, "content": "<eos>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"a": 0, "b": 1, "c": 2},
        \\    "merges": [["a", "b"]]
        \\  }
        \\}
    ;
    try writeFixture(dir, json_text);

    var fail_idx: usize = 0;
    var succeeded = false;
    while (fail_idx < 128) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        var tok = tok_mod.Tokenizer.load(fa.allocator(), dir) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer tok.deinit();
        try std.testing.expectEqualStrings("<override>", tok.decodeToken(1));
        try std.testing.expectEqualStrings("<eos>", tok.decodeToken(3));
        succeeded = true;
        break;
    }
    try std.testing.expect(succeeded);
}

test "Tokenizer.load replaces duplicate vocab IDs without leaking previous decoded bytes" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);

    const json_text =
        \\{
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"hello": 0, "world": 0},
        \\    "merges": []
        \\  }
        \\}
    ;
    try writeFixture(dir, json_text);
    var tok = try tok_mod.Tokenizer.load(a, dir);
    defer tok.deinit();
    try std.testing.expectEqual(@as(usize, 2), tok.vocab_size);
}

test "Tokenizer.load rejects added_tokens IDs exceeding u32 range as InvalidTokenizer" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);

    const json_text =
        \\{
        \\  "added_tokens": [{"id": 4294967296, "content": "<wide>", "special": true}],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"a": 0},
        \\    "merges": []
        \\  }
        \\}
    ;
    try writeFixture(dir, json_text);
    try std.testing.expectError(error.InvalidTokenizer, tok_mod.Tokenizer.load(a, dir));
}
