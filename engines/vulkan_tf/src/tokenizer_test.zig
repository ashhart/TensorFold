//! Operations moved from tokenizer.zig; bodies are unchanged.
const owner = @import("tokenizer.zig");
const std = @import("std");
const os = @import("os.zig");
const gguf = @import("gguf.zig");
const ChatStyle = owner.ChatStyle;
const Tokenizer = owner.Tokenizer;

pub fn testAppendInt(a: std.mem.Allocator, buf: *std.ArrayList(u8), comptime T: type, val: T) !void {
    var raw: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &raw, val, .little);
    try buf.appendSlice(a, &raw);
}

pub fn testAppendGgufStr(a: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
    try testAppendInt(a, buf, u64, s.len);
    try buf.appendSlice(a, s);
}

test "inkling2 chat formatting and turn end token" {
    const a = std.testing.allocator;
    var tok = Tokenizer{
        .a = a,
        .vocab_size = 0,
        .chat_style = .inkling2,
        .id_to_bytes = try a.alloc([]u8, 0),
    };
    defer tok.deinit();

    try std.testing.expectEqualStrings("<|content_model_end_sampling|>", tok.turnEndToken());

    const think_prompt = try tok.formatChat(a, "What is 2+2?", true);
    defer a.free(think_prompt);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is 2+2?<|end_message|>",
        think_prompt,
    );

    const no_think_prompt = try tok.formatChat(a, "What is 2+2?", false);
    defer a.free(no_think_prompt);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>What is 2+2?<|end_message|>",
        no_think_prompt,
    );

    const msgs = [_]Tokenizer.ChatMessage{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Hi" },
        .{ .role = "assistant", .content = "Hello!" },
        .{ .role = "user", .content = "Next" },
    };
    const multi = try tok.formatChatStyleMessages(a, &msgs, true, true);
    defer a.free(multi);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Be concise.\nThinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_text|>Hello!<|end_message|><|message_user|><|content_text|>Next<|end_message|>",
        multi,
    );
}

test "tokenizer loadFromGguf with inkling2 specials, bpe merges, and 3-digit splits" {
    const a = std.testing.allocator;

    // Build ByteLevel single-byte vocab plus merged pieces and Inkling2 control tokens.
    var helper = Tokenizer{
        .a = a,
        .vocab_size = 0,
        .id_to_bytes = try a.alloc([]u8, 0),
    };
    defer helper.deinit();
    helper.initByteTables();

    var tokens: std.ArrayList([]const u8) = .empty;
    defer tokens.deinit(a);
    var ttypes: std.ArrayList(i32) = .empty;
    defer ttypes.deinit(a);

    for (0..256) |b| {
        try tokens.append(a, helper.byte_to_u8[b][0..helper.byte_to_len[b]]);
        try ttypes.append(a, 1);
    }

    const extra_tokens = [_][]const u8{
        "he",
        "ll",
        "llo",
        "hello",
        "\xC4\xA0w",
        "\xC4\xA0wo",
        "\xC4\xA0wor",
        "\xC4\xA0worl",
        "\xC4\xA0world",
        "12",
        "123",
        "45",
        "<|message_system|>",
        "<|message_user|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|content_thinking|>",
        "<|custom_ctrl|>",
    };
    const extra_types = [_]i32{
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        3, 1, 3, 4, 3, 3, 4,
    };
    for (extra_tokens, extra_types) |s, tt| {
        try tokens.append(a, s);
        try ttypes.append(a, tt);
    }

    const merges = [_][]const u8{
        "h e",
        "l l",
        "ll o",
        "he llo",
        "\xC4\xA0 w",
        "\xC4\xA0w o",
        "\xC4\xA0wo r",
        "\xC4\xA0wor l",
        "\xC4\xA0worl d",
        "1 2",
        "12 3",
        "4 5",
    };

    const id_hello: u32 = 259;
    const id_world: u32 = 264;
    const id_123: u32 = 266;
    const id_45: u32 = 267;
    const id_msg_sys: u32 = 268;
    const id_msg_usr: u32 = 269;
    const id_cnt_txt: u32 = 270;
    const id_end_msg: u32 = 271;
    const id_eos: u32 = 272;
    const id_custom: u32 = 274;

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.appendSlice(a, "GGUF");
    try testAppendInt(a, &buf, u32, 3);
    try testAppendInt(a, &buf, u64, 0);
    try testAppendInt(a, &buf, u64, 6);

    try testAppendGgufStr(a, &buf, "general.architecture");
    try testAppendInt(a, &buf, u32, 8);
    try testAppendGgufStr(a, &buf, "inkling2_loop");

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.pre");
    try testAppendInt(a, &buf, u32, 8);
    try testAppendGgufStr(a, &buf, "o200k");

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.eos_token_id");
    try testAppendInt(a, &buf, u32, 4);
    try testAppendInt(a, &buf, u32, id_eos);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.tokens");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 8);
    try testAppendInt(a, &buf, u64, tokens.items.len);
    for (tokens.items) |t| try testAppendGgufStr(a, &buf, t);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.token_type");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 5);
    try testAppendInt(a, &buf, u64, ttypes.items.len);
    for (ttypes.items) |tt| try testAppendInt(a, &buf, i32, tt);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.merges");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 8);
    try testAppendInt(a, &buf, u64, merges.len);
    for (merges) |m| try testAppendGgufStr(a, &buf, m);

    while (buf.items.len % 32 != 0) try buf.append(a, 0);

    const cache_dir = try os.getCacheDir(a);
    defer a.free(cache_dir);
    os.ensureDir(a, cache_dir);
    const tmp_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_tokenizer_gguf_test.gguf" });
    defer a.free(tmp_path);
    try os.writeFile(a, tmp_path, buf.items);
    defer {
        const z = a.dupeSentinel(u8, tmp_path, 0) catch null;
        if (z) |zp| {
            defer a.free(zp);
            if (@import("builtin").os.tag != .windows) _ = std.c.unlink(zp.ptr);
        }
    }

    var gf = try gguf.GgufFile.open(a, tmp_path);
    defer gf.close();

    var tok = try Tokenizer.loadFromGguf(a, &gf);
    defer tok.deinit();

    try std.testing.expectEqual(ChatStyle.inkling2, tok.chat_style);
    try std.testing.expectEqual(@as(u8, 3), tok.max_digit_run);
    try std.testing.expect(!tok.is_metaspace);
    try std.testing.expect(tok.has_think_token);
    try std.testing.expectEqual(@as(?u32, id_eos), tok.eos_id);

    const ids_bpe = try tok.encode(a, "hello world 12345<|custom_ctrl|>");
    defer a.free(ids_bpe);
    try std.testing.expectEqualSlices(u32, &.{ id_hello, id_world, ' ', id_123, id_45, id_custom }, ids_bpe);

    const dec_bpe = try tok.decode(a, ids_bpe);
    defer a.free(dec_bpe);
    try std.testing.expectEqualStrings("hello world 12345<|custom_ctrl|>", dec_bpe);

    const chat_txt = try tok.formatChat(a, "hello world", false);
    defer a.free(chat_txt);
    const chat_ids = try tok.encode(a, chat_txt);
    defer a.free(chat_ids);
    try std.testing.expectEqual(id_msg_sys, chat_ids[0]);
    try std.testing.expectEqual(id_cnt_txt, chat_ids[1]);
    try std.testing.expectEqual(id_end_msg, chat_ids[chat_ids.len - 1]);
    try std.testing.expect(std.mem.indexOfScalar(u32, chat_ids, id_msg_usr) != null);

    const chat_dec = try tok.decode(a, chat_ids);
    defer a.free(chat_dec);
    try std.testing.expectEqualStrings(chat_txt, chat_dec);
}

test "tokenizer SentencePiece Metaspace GGUF with scores, byte fallback, and loadAuto" {
    const a = std.testing.allocator;

    var tokens: std.ArrayList([]const u8) = .empty;
    defer tokens.deinit(a);
    var ttypes: std.ArrayList(i32) = .empty;
    defer ttypes.deinit(a);
    var scores: std.ArrayList(f32) = .empty;
    defer scores.deinit(a);

    const base_tokens = [_]struct { s: []const u8, tt: i32, sc: f32 }{
        .{ .s = "<unk>", .tt = 2, .sc = 0.0 },
        .{ .s = "<s>", .tt = 3, .sc = 0.0 },
        .{ .s = "</s>", .tt = 3, .sc = 0.0 },
        .{ .s = "[INST]", .tt = 4, .sc = 0.0 },
        .{ .s = "[/INST]", .tt = 4, .sc = 0.0 },
        .{ .s = "\xE2\x96\x81", .tt = 1, .sc = -10.0 },
        .{ .s = "h", .tt = 1, .sc = -10.0 },
        .{ .s = "e", .tt = 1, .sc = -10.0 },
        .{ .s = "l", .tt = 1, .sc = -10.0 },
        .{ .s = "o", .tt = 1, .sc = -10.0 },
        .{ .s = "a", .tt = 1, .sc = -10.0 },
        .{ .s = "b", .tt = 1, .sc = -10.0 },
        .{ .s = "c", .tt = 1, .sc = -10.0 },
        .{ .s = "he", .tt = 1, .sc = -3.0 },
        .{ .s = "ll", .tt = 1, .sc = -2.0 },
        .{ .s = "llo", .tt = 1, .sc = -1.0 },
        .{ .s = "\xE2\x96\x81he", .tt = 1, .sc = -1.5 },
        .{ .s = "\xE2\x96\x81hello", .tt = 1, .sc = -0.5 },
        .{ .s = "\xE2\x96\x81a", .tt = 1, .sc = -2.0 },
        .{ .s = "ab", .tt = 1, .sc = -2.0 },
        .{ .s = "bc", .tt = 1, .sc = -2.0 },
        .{ .s = "\xE2\x96\x81ab", .tt = 1, .sc = -1.0 },
        .{ .s = "<0x0A>", .tt = 6, .sc = 0.0 },
        .{ .s = "<0xC3>", .tt = 6, .sc = 0.0 },
        .{ .s = "<0xA9>", .tt = 6, .sc = 0.0 },
    };
    for (base_tokens) |bt| {
        try tokens.append(a, bt.s);
        try ttypes.append(a, bt.tt);
        try scores.append(a, bt.sc);
    }

    const id_bos: u32 = 1;
    const id_eos: u32 = 2;
    const id_inst: u32 = 3;
    const id_hello: u32 = 17;
    const id_sp_ab: u32 = 21;
    const id_c: u32 = 12;
    const id_nl: u32 = 22;
    const id_c3: u32 = 23;
    const id_a9: u32 = 24;

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.appendSlice(a, "GGUF");
    try testAppendInt(a, &buf, u32, 3);
    try testAppendInt(a, &buf, u64, 0);
    try testAppendInt(a, &buf, u64, 7);

    try testAppendGgufStr(a, &buf, "general.architecture");
    try testAppendInt(a, &buf, u32, 8);
    try testAppendGgufStr(a, &buf, "mistral");

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.model");
    try testAppendInt(a, &buf, u32, 8);
    try testAppendGgufStr(a, &buf, "llama");

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.bos_token_id");
    try testAppendInt(a, &buf, u32, 4);
    try testAppendInt(a, &buf, u32, id_bos);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.eos_token_id");
    try testAppendInt(a, &buf, u32, 4);
    try testAppendInt(a, &buf, u32, id_eos);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.tokens");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 8);
    try testAppendInt(a, &buf, u64, tokens.items.len);
    for (tokens.items) |t| try testAppendGgufStr(a, &buf, t);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.token_type");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 5);
    try testAppendInt(a, &buf, u64, ttypes.items.len);
    for (ttypes.items) |tt| try testAppendInt(a, &buf, i32, tt);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.scores");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 6);
    try testAppendInt(a, &buf, u64, scores.items.len);
    for (scores.items) |sc| try testAppendInt(a, &buf, u32, @bitCast(sc));

    while (buf.items.len % 32 != 0) try buf.append(a, 0);

    const cache_dir = try os.getCacheDir(a);
    defer a.free(cache_dir);
    os.ensureDir(a, cache_dir);
    const spm_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_tokenizer_spm_test.gguf" });
    defer a.free(spm_path);
    try os.writeFile(a, spm_path, buf.items);
    defer {
        const z = a.dupeSentinel(u8, spm_path, 0) catch null;
        if (z) |zp| {
            defer a.free(zp);
            if (@import("builtin").os.tag != .windows) _ = std.c.unlink(zp.ptr);
        }
    }

    var tok = try Tokenizer.loadAuto(a, spm_path);
    defer tok.deinit();

    try std.testing.expect(tok.is_metaspace);
    try std.testing.expect(tok.add_prefix_space);
    try std.testing.expectEqual(ChatStyle.mistral, tok.chat_style);
    try std.testing.expectEqual(@as(usize, tokens.items.len), tok.scores.len);
    try std.testing.expectEqual(@as(?u32, id_bos), tok.bos_id);
    try std.testing.expectEqual(@as(?u32, id_eos), tok.eos_id);
    try std.testing.expectEqual(id_nl, tok.byte_token_id[0x0A]);
    try std.testing.expectEqual(id_c3, tok.byte_token_id[0xC3]);
    try std.testing.expectEqual(id_a9, tok.byte_token_id[0xA9]);

    // Verify greedy highest-score merge, tie-break smallest k (sp_a ties ab and bc at -2.0 -> sp_ab + c), and byte fallback.
    const ids = try tok.encode(a, "<s>[INST]hello abc\n\xC3\xA9</s>");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ id_bos, id_inst, id_hello, id_sp_ab, id_c, id_nl, id_c3, id_a9, id_eos }, ids);

    const dec = try tok.decode(a, ids);
    defer a.free(dec);
    try std.testing.expectEqualStrings("<s>[INST] hello abc\n\xC3\xA9</s>", dec);

    // Verify heuristic SPM detection (no model_type, no merges, metaspace tokens) and Gemma add_prefix_space == false.
    var gbuf: std.ArrayList(u8) = .empty;
    defer gbuf.deinit(a);
    try gbuf.appendSlice(a, "GGUF");
    try testAppendInt(a, &gbuf, u32, 3);
    try testAppendInt(a, &gbuf, u64, 0);
    try testAppendInt(a, &gbuf, u64, 3);

    try testAppendGgufStr(a, &gbuf, "tokenizer.ggml.tokens");
    try testAppendInt(a, &gbuf, u32, 9);
    try testAppendInt(a, &gbuf, u32, 8);
    try testAppendInt(a, &gbuf, u64, 5);
    try testAppendGgufStr(a, &gbuf, "<bos>");
    try testAppendGgufStr(a, &gbuf, "<start_of_turn>");
    try testAppendGgufStr(a, &gbuf, "\xE2\x96\x81hi");
    try testAppendGgufStr(a, &gbuf, "h");
    try testAppendGgufStr(a, &gbuf, "i");

    try testAppendGgufStr(a, &gbuf, "tokenizer.ggml.token_type");
    try testAppendInt(a, &gbuf, u32, 9);
    try testAppendInt(a, &gbuf, u32, 5);
    try testAppendInt(a, &gbuf, u64, 5);
    try testAppendInt(a, &gbuf, i32, 3);
    try testAppendInt(a, &gbuf, i32, 3);
    try testAppendInt(a, &gbuf, i32, 1);
    try testAppendInt(a, &gbuf, i32, 1);
    try testAppendInt(a, &gbuf, i32, 1);

    try testAppendGgufStr(a, &gbuf, "tokenizer.ggml.scores");
    try testAppendInt(a, &gbuf, u32, 9);
    try testAppendInt(a, &gbuf, u32, 6);
    try testAppendInt(a, &gbuf, u64, 5);
    for ([_]f32{ 0.0, 0.0, -1.0, -5.0, -5.0 }) |sc| try testAppendInt(a, &gbuf, u32, @bitCast(sc));

    while (gbuf.items.len % 32 != 0) try gbuf.append(a, 0);

    const gemma_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_tokenizer_gemma_spm_test.gguf" });
    defer a.free(gemma_path);
    try os.writeFile(a, gemma_path, gbuf.items);
    defer {
        const z = a.dupeSentinel(u8, gemma_path, 0) catch null;
        if (z) |zp| {
            defer a.free(zp);
            if (@import("builtin").os.tag != .windows) _ = std.c.unlink(zp.ptr);
        }
    }

    var gtok = try Tokenizer.loadAuto(a, gemma_path);
    defer gtok.deinit();
    try std.testing.expect(gtok.is_metaspace);
    try std.testing.expectEqual(ChatStyle.gemma, gtok.chat_style);
    try std.testing.expect(!gtok.add_prefix_space);

    const gids = try gtok.encode(a, "hi");
    defer a.free(gids);
    try std.testing.expectEqualSlices(u32, &.{ 3, 4 }, gids);

    // Verify loadAuto dispatches directory path to HuggingFace tokenizer.json loader.
    const hf_dir = try std.fs.path.join(a, &.{ cache_dir, "vktf_tok_hf_auto_test" });
    defer a.free(hf_dir);
    os.ensureDir(a, hf_dir);
    const hf_tok_path = try std.fs.path.join(a, &.{ hf_dir, "tokenizer.json" });
    defer a.free(hf_tok_path);
    defer {
        const z = a.dupeSentinel(u8, hf_tok_path, 0) catch null;
        if (z) |zp| {
            defer a.free(zp);
            if (@import("builtin").os.tag != .windows) _ = std.c.unlink(zp.ptr);
        }
    }
    try os.writeFile(a, hf_tok_path,
        \\{"model":{"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},"added_tokens":[{"id":3,"content":"<|im_end|>"}]}
    );
    var hftok = try Tokenizer.loadAuto(a, hf_dir);
    defer hftok.deinit();
    try std.testing.expect(!hftok.is_metaspace);
    const hf_ids = try hftok.encode(a, "ab<|im_end|>");
    defer a.free(hf_ids);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, hf_ids);
}

test "tokenizer.json vocabulary names do not override ByteLevel" {
    const a = std.testing.allocator;
    const raw =
        \\{"pre_tokenizer":{"type":"Sequence","pretokenizers":[
        \\   {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]},
        \\ "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
        \\ "model":{"type":"BPE","vocab":{"Metaspace":0,"Ġ":1,"▁":2},"merges":[]}}
    ;
    var tok = try Tokenizer.loadFromSlice(a, raw);
    defer tok.deinit();
    const ids = try tok.encode(a, " ");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{1}, ids);
    try std.testing.expectEqualStrings(" ", tok.decodeToken(1));
    try std.testing.expectEqualStrings("▁", tok.decodeToken(2));
}

test "tokenizer.json infers Metaspace from decoded vocabulary pieces" {
    const a = std.testing.allocator;
    const raw =
        \\{"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"\u2581"},
        \\ "decoder":{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},
        \\ "model":{"type":"BPE","vocab":{"ByteLevel":0,"\u2581":1,"a":2},"merges":[]}}
    ;
    var tok = try Tokenizer.loadFromSlice(a, raw);
    defer tok.deinit();
    const ids = try tok.encode(a, " a");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, ids);
    try std.testing.expectEqualStrings(" ", tok.decodeToken(1));
}

test "tokenizer.json decoder sequence selects Metaspace without a space piece" {
    const a = std.testing.allocator;
    const raw =
        \\{"decoder":{"type":"Sequence","decoders":[{"type":"ByteFallback"},
        \\   {"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":true}]},
        \\ "model":{"type":"BPE","vocab":{"<0x41>":0},"merges":[]}}
    ;
    var tok = try Tokenizer.loadFromSlice(a, raw);
    defer tok.deinit();
    try std.testing.expectEqualStrings("A", tok.decodeToken(0));
}

test "tokenizer.json malformed shapes refuse instead of panicking" {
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
    try std.testing.expectEqual(@as(u32, 2), tok.bos_id);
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
    _ = @import("tokenizer_gguf_test.zig");
}

fn loadAddedTokensWithFailures(a: std.mem.Allocator, dir: []const u8) !void {
    var tok = try Tokenizer.load(a, dir);
    defer tok.deinit();
    try std.testing.expectEqualStrings("<s>", tok.decodeToken(0));
    try std.testing.expectEqualStrings("<|im_end|>", tok.decodeToken(3));
    const ids = try tok.encode(a, "ab<|im_end|>");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, ids);
}

test "tokenizer.json added-token ownership survives every allocation failure" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{
        .sub_path = "tokenizer.json",
        .data = "{\"model\":{\"vocab\":{\"a\":0,\"b\":1,\"ab\":2},\"merges\":[\"a b\"]}," ++
            "\"added_tokens\":[{\"id\":0,\"content\":\"<s>\"},{\"id\":3,\"content\":\"<|im_end|>\"}]}",
    });
    try std.testing.checkAllAllocationFailures(a, loadAddedTokensWithFailures, .{dir});
}

test {
    _ = @import("tokenizer_scratch_test.zig");
}

test "DeepSeek chat puts its system prompt right after BOS with no separator before the first turn" {
    const a = std.testing.allocator;
    var tok = Tokenizer{ .a = a, .vocab_size = 0, .chat_style = .deepseek, .id_to_bytes = try a.alloc([]u8, 0) };
    defer tok.deinit();
    const bos = "<\xEF\xBD\x9Cbegin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
    const user = "<\xEF\xBD\x9CUser\xEF\xBD\x9C>";
    const asst = "<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>";
    const eos = "<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
    const cases = [_]struct { msgs: []const Tokenizer.ChatMessage, want: []const u8 }{
        .{ .msgs = &.{ .{ .role = "system", .content = "Be brief." }, .{ .role = "user", .content = "Hi" } }, .want = bos ++ "Be brief." ++ user ++ "Hi" ++ asst },
        .{ .msgs = &.{
            .{ .role = "system", .content = "Be brief." },
            .{ .role = "user", .content = "Hi" },
            .{ .role = "assistant", .content = "Hello" },
            .{ .role = "system", .content = "Use English." },
            .{ .role = "user", .content = "Bye" },
        }, .want = bos ++ "Be brief.\n\nUse English." ++ user ++ "Hi" ++ asst ++ "Hello" ++ eos ++ user ++ "Bye" ++ asst },
        .{ .msgs = &.{.{ .role = "user", .content = "Hi" }}, .want = bos ++ user ++ "Hi" ++ asst },
    };
    for (cases) |c| {
        const out = try tok.formatChatStyleMessages(a, c.msgs, true, false);
        defer a.free(out);
        try std.testing.expectEqualStrings(c.want, out);
    }
}
