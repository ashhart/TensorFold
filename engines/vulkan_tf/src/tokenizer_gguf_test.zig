const std = @import("std");
const gguf = @import("gguf.zig");
const os = @import("os.zig");
const tokenizer = @import("tokenizer.zig");
const Tokenizer = tokenizer.Tokenizer;
const ChatStyle = tokenizer.ChatStyle;

fn appendInt(a: std.mem.Allocator, buf: *std.ArrayList(u8), comptime T: type, v: T) !void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, v, .little);
    try buf.appendSlice(a, &b);
}

fn appendGgufStr(a: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
    try appendInt(a, buf, u64, s.len);
    try buf.appendSlice(a, s);
}

const QwenFixture = struct {
    const id_eos: u32 = 256;
    const id_im_start: u32 = 257;
    const id_im_end: u32 = 258;
    const id_think: u32 = 259;
    const id_end_think: u32 = 260;
    const id_user: u32 = 261;
    const id_assistant: u32 = 262;
    const id_hi: u32 = 263;
    const id_nl: u32 = 0x0A;

    fn load(a: std.mem.Allocator, tmpl: ?[]const u8, file_tag: []const u8) !Tokenizer {
        var tokens: std.ArrayList([]const u8) = .empty;
        defer tokens.deinit(a);
        var ttypes: std.ArrayList(i32) = .empty;
        defer ttypes.deinit(a);

        var byte_strs: [256][2]u8 = undefined;
        var byte_lens: [256]usize = undefined;
        var b_to_u: [256]u21 = undefined;
        var next_extra: u21 = 256;
        for (0..256) |i| {
            const is_direct = (i >= 0x21 and i <= 0x7E) or (i >= 0xA1 and i <= 0xAC) or (i >= 0xAE and i <= 0xFF);
            b_to_u[i] = if (is_direct) @intCast(i) else blk: {
                const v = next_extra;
                next_extra += 1;
                break :blk v;
            };
            byte_lens[i] = std.unicode.utf8Encode(b_to_u[i], &byte_strs[i]) catch unreachable;
            try tokens.append(a, byte_strs[i][0..byte_lens[i]]);
            try ttypes.append(a, 1);
        }

        const extras = [_]struct { s: []const u8, tt: i32 }{
            .{ .s = "<|endoftext|>", .tt = 3 },
            .{ .s = "<|im_start|>", .tt = 3 },
            .{ .s = "<|im_end|>", .tt = 3 },
            .{ .s = "<think>", .tt = 3 },
            .{ .s = "</think>", .tt = 3 },
            .{ .s = "user", .tt = 1 },
            .{ .s = "assistant", .tt = 1 },
            .{ .s = "hi", .tt = 1 },
        };
        for (extras) |ex| {
            try tokens.append(a, ex.s);
            try ttypes.append(a, ex.tt);
        }
        const merges = [_][]const u8{ "u s", "us e", "use r", "a s", "as s", "ass i", "assi s", "assis t", "assist a", "assista n", "assistan t", "h i" };

        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        const kv_count: u64 = if (tmpl != null) 7 else 6;
        try buf.appendSlice(a, "GGUF");
        try appendInt(a, &buf, u32, 3);
        try appendInt(a, &buf, u64, 0);
        try appendInt(a, &buf, u64, kv_count);

        try appendGgufStr(a, &buf, "general.architecture");
        try appendInt(a, &buf, u32, 8);
        try appendGgufStr(a, &buf, "qwen3");

        try appendGgufStr(a, &buf, "tokenizer.ggml.model");
        try appendInt(a, &buf, u32, 8);
        try appendGgufStr(a, &buf, "gpt2");

        try appendGgufStr(a, &buf, "tokenizer.ggml.eos_token_id");
        try appendInt(a, &buf, u32, 4);
        try appendInt(a, &buf, u32, id_eos);

        if (tmpl) |t| {
            try appendGgufStr(a, &buf, "tokenizer.chat_template");
            try appendInt(a, &buf, u32, 8);
            try appendGgufStr(a, &buf, t);
        }

        try appendGgufStr(a, &buf, "tokenizer.ggml.tokens");
        try appendInt(a, &buf, u32, 9);
        try appendInt(a, &buf, u32, 8);
        try appendInt(a, &buf, u64, tokens.items.len);
        for (tokens.items) |t| try appendGgufStr(a, &buf, t);

        try appendGgufStr(a, &buf, "tokenizer.ggml.token_type");
        try appendInt(a, &buf, u32, 9);
        try appendInt(a, &buf, u32, 5);
        try appendInt(a, &buf, u64, ttypes.items.len);
        for (ttypes.items) |tt| try appendInt(a, &buf, i32, tt);

        try appendGgufStr(a, &buf, "tokenizer.ggml.merges");
        try appendInt(a, &buf, u32, 9);
        try appendInt(a, &buf, u32, 8);
        try appendInt(a, &buf, u64, merges.len);
        for (merges) |m| try appendGgufStr(a, &buf, m);

        while (buf.items.len % 32 != 0) try buf.append(a, 0);

        const cache_dir = try os.getCacheDir(a);
        defer a.free(cache_dir);
        os.ensureDir(a, cache_dir);
        const tmp_path = try std.fs.path.join(a, &.{ cache_dir, file_tag });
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
        return Tokenizer.loadFromGguf(a, &gf);
    }

    fn expectFormatAndEncode(a: std.mem.Allocator, tok: *const Tokenizer, expect_think: bool) !void {
        try std.testing.expectEqual(ChatStyle.qwen, tok.chat_style);
        try std.testing.expectEqual(expect_think, tok.has_think_token);

        const p_no_think = try tok.formatChat(a, "hi", false);
        defer a.free(p_no_think);
        const ids_no_think = try tok.encode(a, p_no_think);
        defer a.free(ids_no_think);

        const p_think = try tok.formatChat(a, "hi", true);
        defer a.free(p_think);
        const ids_think = try tok.encode(a, p_think);
        defer a.free(ids_think);

        if (!expect_think) {
            const want_bytes = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
            const want_ids = [_]u32{ id_im_start, id_user, id_nl, id_hi, id_im_end, id_nl, id_im_start, id_assistant, id_nl };
            try std.testing.expectEqualStrings(want_bytes, p_no_think);
            try std.testing.expectEqualSlices(u32, &want_ids, ids_no_think);
            try std.testing.expectEqualStrings(want_bytes, p_think);
            try std.testing.expectEqualSlices(u32, &want_ids, ids_think);
        } else {
            const want_off = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            const want_off_ids = [_]u32{
                id_im_start,  id_user,      id_nl, id_hi,    id_im_end, id_nl,
                id_im_start,  id_assistant, id_nl, id_think, id_nl,     id_nl,
                id_end_think, id_nl,        id_nl,
            };
            const want_on = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n";
            const want_on_ids = [_]u32{
                id_im_start, id_user,      id_nl, id_hi,    id_im_end, id_nl,
                id_im_start, id_assistant, id_nl, id_think, id_nl,
            };
            try std.testing.expectEqualStrings(want_off, p_no_think);
            try std.testing.expectEqualSlices(u32, &want_off_ids, ids_no_think);
            try std.testing.expectEqualStrings(want_on, p_think);
            try std.testing.expectEqualSlices(u32, &want_on_ids, ids_think);
        }
    }
};

test "GGUF load through format and encode honors verified Qwen non-thinking templates" {
    const a = std.testing.allocator;
    const history_only_2507 =
        "{%- for message in messages %}{%- if '</think>' in message.content %}" ++
        "{%- set reasoning_content = message.content.split('</think>')[0].split('<think>')[-1] %}{%- endif %}{%- endfor %}" ++
        "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n{%- endif %}";
    var tok1 = try QwenFixture.load(a, history_only_2507, "vktf_qwen_tmpl_2507.gguf");
    defer tok1.deinit();
    try QwenFixture.expectFormatAndEncode(a, &tok1, false);

    const with_comment =
        "{# enable_thinking is not used here #}" ++
        "{%- if add_generation_prompt %}{# enable_thinking #}{{- \"<|im_start|>assistant\\n\" }}{%- endif %}{# trailing #}";
    var tok2 = try QwenFixture.load(a, with_comment, "vktf_qwen_tmpl_comment.gguf");
    defer tok2.deinit();
    try QwenFixture.expectFormatAndEncode(a, &tok2, false);
}

test "GGUF load through format and encode preserves thinking fallback for variable, literal, and unknown templates" {
    const a = std.testing.allocator;
    const cases = [_]struct { tmpl: ?[]const u8, tag: []const u8 }{
        .{
            .tmpl = "{%- set thinking_prefix = '<think>\\n' %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{{- thinking_prefix }}{%- endif %}",
            .tag = "vktf_qwen_tmpl_var_prefix.gguf",
        },
        .{
            .tmpl = "{%- set thinking_prefix = '<|im_start|>assistant\\n<think>\\n' %}{%- if add_generation_prompt %}{{- thinking_prefix }}{%- endif %}",
            .tag = "vktf_qwen_tmpl_var_only.gguf",
        },
        .{
            .tmpl = "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}",
            .tag = "vktf_qwen_tmpl_literal_think.gguf",
        },
        .{
            .tmpl = "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}",
            .tag = "vktf_qwen_tmpl_enable_thinking.gguf",
        },
        .{
            .tmpl = null,
            .tag = "vktf_qwen_tmpl_missing.gguf",
        },
        .{
            .tmpl = "   \n\t  ",
            .tag = "vktf_qwen_tmpl_blank.gguf",
        },
        .{
            .tmpl = "{%- for m in messages %}{{ m.content }}{%- endfor %}",
            .tag = "vktf_qwen_tmpl_unknown.gguf",
        },
        .{
            .tmpl = "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}{%- if add_generation_prompt %}{{- '<think>\\n' }}{%- endif %}",
            .tag = "vktf_qwen_tmpl_double_gen.gguf",
        },
    };
    for (cases) |c| {
        var tok = try QwenFixture.load(a, c.tmpl, c.tag);
        defer tok.deinit();
        try QwenFixture.expectFormatAndEncode(a, &tok, true);
    }
}
