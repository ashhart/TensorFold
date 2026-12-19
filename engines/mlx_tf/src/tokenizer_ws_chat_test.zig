//! Standalone host tests for tokenizer_ws bounds/ID-0 handling and single-alloc tokenizer_chat formatting.
const std = @import("std");
const ws = @import("tokenizer_ws.zig");
const tok_mod = @import("tokenizer.zig");
const Tokenizer = tok_mod.Tokenizer;
const ChatStyle = tok_mod.ChatStyle;
const ChatMessage = Tokenizer.ChatMessage;
const DeepSeekSystem = @import("tokenizer_chat.zig").DeepSeekSystem;

test "tokenizer ws/chat: WsRuns handles pos >= text.len, token ID 0, and exact longest-run parity" {
    var runs = ws.WsRuns{};

    // Out-of-range pos must return null safely instead of indexing OOB.
    try std.testing.expect(runs.matchAt("", 0) == null);
    try std.testing.expect(runs.matchAt("abc", 3) == null);
    try std.testing.expect(runs.matchAt("abc", 99) == null);

    // A run recorded as ID 0 stays absent, as before: "\n\nx" falls through to the encoder's own pieces.
    runs.record("\n\n", 0, false);
    try std.testing.expect(runs.matchAt("\n\nx", 0) == null);
    try std.testing.expect(legacyMatchAt(&runs.table, "\n\nx", 0) == null);
    runs.record("\n", 1, false);
    const m1 = runs.matchAt("\n\nx", 0) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 1), m1.id);
    try std.testing.expectEqual(@as(usize, 1), m1.len);

    // Exact longest-run matching for spaces/metaspace, newlines, and tabs.
    runs.record("\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81", 15, true);
    runs.record("\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81", 14, true);
    runs.record("\t\t\t", 13, false);
    const ms = runs.matchAt("     x", 0) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 14), ms.id);
    try std.testing.expectEqual(@as(usize, 4), ms.len);
    const mt = runs.matchAt("\t\t\t\tx", 0) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 13), mt.id);
    try std.testing.expectEqual(@as(usize, 3), mt.len);
    try std.testing.expect(runs.matchAt("  x", 0) == null);
}

/// The matcher before the fast exit and per-kind bounds, verbatim but for its table argument: ID 0 is none.
fn legacyMatchAt(table: *const [3][ws.ws_run_cap + 1]u32, text: []const u8, pos: usize) ?ws.WsMatch {
    const c = text[pos];
    const kind: usize = switch (c) {
        ' ', 0xE2 => 0,
        '\n' => 1,
        '\t' => 2,
        else => return null,
    };
    var ends: [ws.ws_run_cap + 1]usize = undefined;
    var n: usize = 0;
    var p = pos;
    while (n < ws.ws_run_cap and p < text.len) {
        if (kind == 0) {
            if (text[p] == ' ') {
                p += 1;
            } else if (std.mem.startsWith(u8, text[p..], "\xE2\x96\x81")) {
                p += 3;
            } else break;
        } else if (text[p] == c) {
            p += 1;
        } else break;
        n += 1;
        ends[n] = p;
    }
    while (n > 0) : (n -= 1) {
        const id = table[kind][n];
        if (id != 0) return .{ .id = id, .len = ends[n] - pos };
    }
    return null;
}

test "tokenizer ws/chat: WsRuns matches the legacy matcher on every short text, ID 0 and overwrites included" {
    const pieces = [_][]const u8{ " ", "\xE2\x96\x81", "\n", "\t", "x", "\xE2" };
    const plans = [_][]const struct { []const u8, u32, bool }{
        &.{},
        &.{.{ "\n\n", 0, false }},
        &.{ .{ "\n\n", 0, false }, .{ "\n", 1, false }, .{ "x", 2, false } },
        &.{ .{ "\n\n\n", 7, false }, .{ "\n\n\n", 0, false }, .{ "\n", 3, false } },
        &.{ .{ "\xE2\x96\x81\xE2\x96\x81", 0, true }, .{ "\xE2\x96\x81", 9, true }, .{ "\t\t", 0, false } },
        &.{ .{ "\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81", 5, true }, .{ "\t", 6, false }, .{ "\t\t\t\t", 8, false } },
    };
    var buf: [5 * 3]u8 = undefined;
    for (plans) |plan| {
        var runs = ws.WsRuns{};
        for (plan) |r| runs.record(r[0], r[1], r[2]);
        var code: usize = 0;
        while (code < 6 * 6 * 6 * 6 * 6) : (code += 1) {
            var len: usize = 0;
            var k = code;
            for (0..5) |_| {
                const piece = pieces[k % 6];
                k /= 6;
                @memcpy(buf[len..][0..piece.len], piece);
                len += piece.len;
            }
            for (0..len) |pos| {
                const want = legacyMatchAt(&runs.table, buf[0..len], pos);
                const got = runs.matchAt(buf[0..len], pos);
                try std.testing.expectEqual(want == null, got == null);
                if (want) |w| try std.testing.expectEqual(w, got.?);
            }
        }
    }
}

test "tokenizer ws/chat: formatChatStyleMessages and formatChatMessages pre-size to 1 allocation across all styles" {
    const a = std.testing.allocator;
    const big = try a.alloc(u8, 4096);
    defer a.free(big);
    @memset(big, 'x');
    const msgs = [_]ChatMessage{
        .{ .role = "system", .content = "You are concise." },
        .{ .role = "user", .content = big },
        .{ .role = "assistant", .content = big },
        .{ .role = "system", .content = big },
        .{ .role = "user", .content = "Summarize." },
    };

    const styles = [_]ChatStyle{ .qwen, .llama3, .mistral, .mistral5, .gemma, .gemma4, .deepseek, .glm, .lfm2 };
    for (styles) |style| {
        var tok: Tokenizer = undefined;
        tok.chat_style = style;
        tok.has_think_token = true;
        for (0..6) |i| {
            const think = i % 2 == 1;
            tok.deepseek_system = std.enums.values(DeepSeekSystem)[i / 2];
            var counting = std.testing.FailingAllocator.init(a, .{});
            const out = try tok.formatChatStyleMessages(counting.allocator(), &msgs, true, think);
            defer counting.allocator().free(out);
            try std.testing.expectEqual(@as(usize, 1), counting.alloc_index);
            try std.testing.expectEqual(@as(usize, 0), counting.resize_index);
            try std.testing.expectEqual(@as(usize, 0), counting.deallocations);
            try std.testing.expect(out.len > 2 * big.len);
        }
    }

    var counting2 = std.testing.FailingAllocator.init(a, .{});
    const out2 = try Tokenizer.formatChatMessages(counting2.allocator(), &msgs, true, false);
    defer counting2.allocator().free(out2);
    try std.testing.expectEqual(@as(usize, 1), counting2.alloc_index);
    try std.testing.expectEqual(@as(usize, 0), counting2.resize_index);
    try std.testing.expectEqual(@as(usize, 0), counting2.deallocations);
    try std.testing.expect(std.mem.endsWith(u8, out2, "<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

const ds_bos = "<\xEF\xBD\x9Cbegin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
const ds_eos = "<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
const ds_user = "<\xEF\xBD\x9CUser\xEF\xBD\x9C>";
const ds_asst = "<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>";
const ds_tokenizer = "{\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}," ++
    "\"added_tokens\":[{\"id\":1,\"content\":\"" ++ ds_bos ++ "\",\"special\":true},{\"id\":2,\"content\":\"" ++ ds_eos ++
    "\",\"special\":true},{\"id\":3,\"content\":\"" ++ ds_user ++ "\"},{\"id\":4,\"content\":\"" ++ ds_asst ++ "\"}]}";
// System handling as the DeepSeek-V3 and R1 templates write it: every system message, joined by a blank line.
const full_template = "{%- for message in messages %}{%- if message['role'] == 'system' %}{%- if ns.is_first_sp %}" ++
    "{% set ns.system_prompt = ns.system_prompt + message['content'] %}{% set ns.is_first_sp = false %}{%- else %}" ++
    "{% set ns.system_prompt = ns.system_prompt + '\\n\\n' + message['content'] %}{%- endif %}{%- endif %}{%- endfor %}" ++
    "{{ bos_token }}{{ ns.system_prompt }}";
// System handling as the R1 distill templates write it: each system message replaces the one before it.
const distill_template = "{%- for message in messages %}{%- if message['role'] == 'system' %}" ++
    "{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}";
// System handling as older DeepSeek templates write it: each system message in place, then a blank line.
const inline_template = "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}" ++
    "{{ '" ++ ds_user ++ "' + message['content'] }}{% elif message['role'] == 'system' %}{{ message['content'] + '\\n\\n' }}" ++
    "{% endif %}{% endfor %}";

fn loadDeepSeek(a: std.mem.Allocator, config_template: ?[]const u8, jinja: ?[]const u8) !Tokenizer {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = ds_tokenizer });
    if (config_template) |t| {
        const escaped = try std.mem.replaceOwned(u8, a, t, "\\", "\\\\");
        defer a.free(escaped);
        const body = try std.mem.concat(a, u8, &.{ "{\"add_bos_token\":true,\"chat_template\":\"", escaped, "\"}" });
        defer a.free(body);
        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = body });
    }
    if (jinja) |t| try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = t });
    return Tokenizer.load(a, dir);
}

const DsCase = struct { msgs: []const ChatMessage, gen: bool, full: []const u8, distill: []const u8, inline_: []const u8 };
const ds_cases = [_]DsCase{
    .{ .msgs = &.{ .{ .role = "system", .content = "A" }, .{ .role = "system", .content = "B" }, .{ .role = "user", .content = "Q" } }, .gen = false, .full = ds_bos ++ "A\n\nB" ++ ds_user ++ "Q", .distill = ds_bos ++ "B" ++ ds_user ++ "Q", .inline_ = ds_bos ++ "A\n\nB\n\n" ++ ds_user ++ "Q" },
    .{ .msgs = &.{
        .{ .role = "system", .content = "Be brief." },
        .{ .role = "user", .content = "Hi" },
        .{ .role = "assistant", .content = "Hello" },
        .{ .role = "system", .content = "Use English." },
        .{ .role = "user", .content = "Bye" },
    }, .gen = true, .full = ds_bos ++ "Be brief.\n\nUse English." ++ ds_user ++ "Hi" ++ ds_asst ++ "Hello" ++ ds_eos ++ ds_user ++ "Bye" ++ ds_asst, .distill = ds_bos ++ "Use English." ++ ds_user ++ "Hi" ++ ds_asst ++ "Hello" ++ ds_eos ++ ds_user ++ "Bye" ++ ds_asst, .inline_ = ds_bos ++ "Be brief.\n\n" ++ ds_user ++ "Hi" ++ ds_asst ++ "Hello" ++ ds_eos ++ "Use English.\n\n" ++ ds_user ++ "Bye" ++ ds_asst },
    .{ .msgs = &.{ .{ .role = "system", .content = "" }, .{ .role = "system", .content = "B" }, .{ .role = "user", .content = "Q" } }, .gen = true, .full = ds_bos ++ "\n\nB" ++ ds_user ++ "Q" ++ ds_asst, .distill = ds_bos ++ "B" ++ ds_user ++ "Q" ++ ds_asst, .inline_ = ds_bos ++ "\n\nB\n\n" ++ ds_user ++ "Q" ++ ds_asst },
    .{ .msgs = &.{ .{ .role = "system", .content = "A" }, .{ .role = "user", .content = "Q" }, .{ .role = "system", .content = "" } }, .gen = true, .full = ds_bos ++ "A\n\n" ++ ds_user ++ "Q" ++ ds_asst, .distill = ds_bos ++ ds_user ++ "Q" ++ ds_asst, .inline_ = ds_bos ++ "A\n\n" ++ ds_user ++ "Q\n\n" ++ ds_asst },
    .{ .msgs = &.{ .{ .role = "system", .content = "Be brief." }, .{ .role = "user", .content = "Hi" } }, .gen = true, .full = ds_bos ++ "Be brief." ++ ds_user ++ "Hi" ++ ds_asst, .distill = ds_bos ++ "Be brief." ++ ds_user ++ "Hi" ++ ds_asst, .inline_ = ds_bos ++ "Be brief.\n\n" ++ ds_user ++ "Hi" ++ ds_asst },
    .{ .msgs = &.{.{ .role = "user", .content = "Hi" }}, .gen = false, .full = ds_bos ++ ds_user ++ "Hi", .distill = ds_bos ++ ds_user ++ "Hi", .inline_ = ds_bos ++ ds_user ++ "Hi" },
};

fn expectDeepSeek(tok: *const Tokenizer, policy: DeepSeekSystem) !void {
    const a = std.testing.allocator;
    try std.testing.expectEqual(ChatStyle.deepseek, tok.chat_style);
    try std.testing.expectEqual(policy, tok.deepseek_system);
    for (ds_cases) |c| {
        const out = try tok.formatChatStyleMessages(a, c.msgs, c.gen, false);
        defer a.free(out);
        try std.testing.expectEqualStrings(switch (policy) {
            .join => c.full,
            .last => c.distill,
            .in_place => c.inline_,
        }, out);
    }
}

test "tokenizer ws/chat: DeepSeek V3/R1 templates join every system message right after BOS" {
    const a = std.testing.allocator;
    var tok = try loadDeepSeek(a, full_template, null);
    defer tok.deinit();
    try expectDeepSeek(&tok, .join);
    var jinja = try loadDeepSeek(a, distill_template, full_template);
    defer jinja.deinit();
    try expectDeepSeek(&jinja, .join);
}

test "tokenizer ws/chat: DeepSeek R1 distill templates keep only the last system message" {
    const a = std.testing.allocator;
    var tok = try loadDeepSeek(a, distill_template, null);
    defer tok.deinit();
    try expectDeepSeek(&tok, .last);
    var jinja = try loadDeepSeek(a, full_template, distill_template);
    defer jinja.deinit();
    try expectDeepSeek(&jinja, .last);
}

test "tokenizer ws/chat: DeepSeek templates that write system messages in place, or no template, render as before" {
    const a = std.testing.allocator;
    var tok = try loadDeepSeek(a, inline_template, null);
    defer tok.deinit();
    try expectDeepSeek(&tok, .in_place);
    var bare = try loadDeepSeek(a, null, null);
    defer bare.deinit();
    try expectDeepSeek(&bare, .in_place);
}
