//! Standalone host tests for tokenizer_ws bounds/ID-0 handling and single-alloc tokenizer_chat formatting.
const std = @import("std");
const ws = @import("tokenizer_ws.zig");
const tok_mod = @import("tokenizer.zig");
const Tokenizer = tok_mod.Tokenizer;
const ChatStyle = tok_mod.ChatStyle;
const ChatMessage = Tokenizer.ChatMessage;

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
        .{ .role = "user", .content = "Summarize." },
    };

    const styles = [_]ChatStyle{ .qwen, .llama3, .mistral, .gemma, .gemma4, .deepseek, .glm, .lfm2 };
    for (styles) |style| {
        var tok: Tokenizer = undefined;
        tok.chat_style = style;
        tok.has_think_token = true;
        for ([_]bool{ false, true }) |think| {
            var counting = std.testing.FailingAllocator.init(a, .{});
            const out = try tok.formatChatStyleMessages(counting.allocator(), &msgs, true, think);
            defer counting.allocator().free(out);
            try std.testing.expectEqual(@as(usize, 1), counting.alloc_index);
            try std.testing.expect(out.len > 2 * big.len);
        }
    }

    var counting2 = std.testing.FailingAllocator.init(a, .{});
    const out2 = try Tokenizer.formatChatMessages(counting2.allocator(), &msgs, true, false);
    defer counting2.allocator().free(out2);
    try std.testing.expectEqual(@as(usize, 1), counting2.alloc_index);
    try std.testing.expect(std.mem.endsWith(u8, out2, "<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}
