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

test "Tekken v15 loader and Mistral 5 chat template (enable_thinking=false + [TOOL_RESULTS])" {
    const a = std.testing.allocator;
    // "Hi" = SGk=, "!" = IQ==
    const tekken_json =
        \\{
        \\  "config": {"default_num_special_tokens": 1000, "default_vocab_size": 1024},
        \\  "special_tokens": [
        \\    {"rank": 1, "token_str": "<s>"},
        \\    {"rank": 2, "token_str": "</s>"},
        \\    {"rank": 3, "token_str": "[INST]"},
        \\    {"rank": 4, "token_str": "[/INST]"},
        \\    {"rank": 5, "token_str": "[TOOL_CALLS]"},
        \\    {"rank": 6, "token_str": "[TOOL_RESULTS]"},
        \\    {"rank": 7, "token_str": "[CALL_ID]"},
        \\    {"rank": 8, "token_str": "[TOOL_CONTENT]"},
        \\    {"rank": 17, "token_str": "[SYSTEM_PROMPT]"},
        \\    {"rank": 18, "token_str": "[/SYSTEM_PROMPT]"},
        \\    {"rank": 35, "token_str": "[THINK]"},
        \\    {"rank": 36, "token_str": "[/THINK]"},
        \\    {"rank": 40, "token_str": "[MODEL_SETTINGS]"},
        \\    {"rank": 41, "token_str": "[/MODEL_SETTINGS]"}
        \\  ],
        \\  "vocab": [
        \\    {"rank": 0, "token_bytes": "SGk="},
        \\    {"rank": 1, "token_bytes": "IQ=="}
        \\  ]
        \\}
    ;
    var tok = try tok_mod.Tokenizer.loadTekkenJson(a, tekken_json);
    defer tok.deinit();
    try std.testing.expectEqual(tok_mod.ChatStyle.mistral5, tok.chat_style);
    try std.testing.expectEqual(@as(?u32, 35), tok.specialId("[THINK]"));
    try std.testing.expectEqualStrings("Hi", tok.decodeToken(1000));
    try std.testing.expectEqualStrings("!", tok.decodeToken(1001));

    const msgs = [_]tok_mod.Tokenizer.ChatMessage{
        .{ .role = "system", .content = "Be brief." },
        .{ .role = "user", .content = "Run tool" },
        .{ .role = "assistant", .content = "[TOOL_CALLS]ls[ARGS]{}" },
        .{ .role = "tool", .content = "ok", .tool_call_id = "c1" },
    };
    const no_think = try tok.formatChatStyleMessages(a, &msgs, true, false);
    defer a.free(no_think);
    try std.testing.expect(std.mem.indexOf(u8, no_think, "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]") != null);
    try std.testing.expect(std.mem.indexOf(u8, no_think, "[TOOL_RESULTS]ok[/TOOL_RESULTS]") != null);
    try std.testing.expect(std.mem.indexOf(u8, no_think, "[TOOL_CONTENT]") == null);
    try std.testing.expect(std.mem.endsWith(u8, no_think, "[THINK][/THINK]"));

    const with_think = try tok.formatChatStyleMessages(a, &msgs, true, true);
    defer a.free(with_think);
    try std.testing.expect(std.mem.indexOf(u8, with_think, "[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]") != null);
    try std.testing.expect(!std.mem.endsWith(u8, with_think, "[THINK][/THINK]"));
}

test "Tekken v15 encode initializes byte_token_id, special_index, and BPE merge ranks" {
    const a = std.testing.allocator;
    const tekken_json =
        \\{
        \\  "config": {"default_num_special_tokens": 1000, "default_vocab_size": 1024},
        \\  "special_tokens": [
        \\    {"rank": 1, "token_str": "<s>"},
        \\    {"rank": 3, "token_str": "[INST]"},
        \\    {"rank": 4, "token_str": "[/INST]"},
        \\    {"rank": 35, "token_str": "[THINK]"},
        \\    {"rank": 36, "token_str": "[/THINK]"}
        \\  ],
        \\  "vocab": [
        \\    {"rank": 0, "token_bytes": "YQ=="},
        \\    {"rank": 1, "token_bytes": "Yg=="},
        \\    {"rank": 2, "token_bytes": "YWI="},
        \\    {"rank": 3, "token_bytes": "IA=="},
        \\    {"rank": 4, "token_bytes": "IGE="}
        \\  ]
        \\}
    ;
    var tok = try tok_mod.Tokenizer.loadTekkenJson(a, tekken_json);
    defer tok.deinit();

    try std.testing.expectEqual(@as(?u32, 1), tok.bos_id);
    try std.testing.expectEqual(@as(?u32, 4), tok.turnEndId());
    try std.testing.expectEqual(@as(u32, 1000), tok.byte_token_id['a']);
    try std.testing.expectEqual(@as(u32, 1001), tok.byte_token_id['b']);
    try std.testing.expectEqual(@as(u32, 1003), tok.byte_token_id[' ']);

    const aba = try tok.encode(a, "aba");
    defer a.free(aba);
    try std.testing.expectEqualSlices(u32, &.{ 1002, 1000 }, aba);

    const with_specials = try tok.encode(a, "<s>[INST]aba[/INST][THINK]ab[/THINK]");
    defer a.free(with_specials);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 1002, 1000, 4, 35, 1002, 36 }, with_specials);

    // Lower rank ("ab"=2) merges before higher rank (" a"=4); " aa" merges " a" + "a".
    const space_rank = try tok.encode(a, " ab aa");
    defer a.free(space_rank);
    try std.testing.expectEqualSlices(u32, &.{ 1003, 1002, 1004, 1000 }, space_rank);
}
