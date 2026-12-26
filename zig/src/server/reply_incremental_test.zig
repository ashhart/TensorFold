//! Incremental reply text: a character split across tokens is held whole, and each decode reads only the new window.
const std = @import("std");
const reply_text = @import("reply_text.zig");

/// A byte tokenizer whose decode, like model_text's, spells a trailing partial UTF-8 sequence as U+FFFD.
const Bytes = struct {
    pieces: []const []const u8,
    longest: usize = 0,
    fn decode(t: *Bytes, a: std.mem.Allocator, tokens: []const u32) ![]u8 {
        t.longest = @max(t.longest, tokens.len);
        var out: std.ArrayList(u8) = .empty;
        for (tokens) |id| try out.appendSlice(a, t.pieces[id]);
        var cut = out.items.len;
        while (cut > 0 and out.items[cut - 1] & 0xc0 == 0x80) cut -= 1;
        if (cut > 0 and out.items[cut - 1] >= 0xc0) {
            const need = std.unicode.utf8ByteSequenceLength(out.items[cut - 1]) catch 1;
            if (out.items.len - (cut - 1) < need) {
                out.shrinkRetainingCapacity(cut - 1);
                try out.appendSlice(a, "\u{fffd}");
            }
        }
        return out.items;
    }
};

test "incremental reply text: a character split across tokens streams only once it is whole" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var t: Bytes = .{ .pieces = &.{ "a", "\xe2\x82", "\xac", "b" } };
    var inc: reply_text.Incremental = .{};
    try std.testing.expectEqualStrings("a", try inc.extend(a, &t, Bytes.decode, &.{0}));
    try std.testing.expect(!inc.pending());
    try std.testing.expectEqualStrings("a", try inc.extend(a, &t, Bytes.decode, &.{1}));
    try std.testing.expect(inc.pending());
    try std.testing.expectEqualStrings("a\u{20ac}", try inc.extend(a, &t, Bytes.decode, &.{2}));
    try std.testing.expect(!inc.pending());
    const all = try inc.extend(a, &t, Bytes.decode, &.{3});
    try std.testing.expectEqualStrings(try t.decode(a, &.{ 0, 1, 2, 3 }), all);
}

test "incremental reply text: a long reply decodes the previous chunk and the new tokens, never the whole reply" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var t: Bytes = .{ .pieces = &.{ "x", "\xc3", "\xa9" } };
    var inc: reply_text.Incremental = .{};
    var want: std.ArrayList(u8) = .empty;
    for (0..300) |i| {
        if (i % 50 == 49) {
            _ = try inc.extend(a, &t, Bytes.decode, &.{ 1, 2 }); // one character in two tokens, in one chunk
            try want.appendSlice(a, "\u{e9}");
        } else {
            _ = try inc.extend(a, &t, Bytes.decode, &.{0});
            try want.append(a, 'x');
        }
    }
    try std.testing.expectEqualStrings(want.items, inc.text.items);
    try std.testing.expect(t.longest <= 4);
}

test "reply text: hold the longest proper tag prefix, even across a partial UTF-8 character" {
    const partial = reply_text.partialTag;
    try std.testing.expectEqual(0, partial("prose", ""));
    try std.testing.expectEqual(0, partial("<", "<"));
    try std.testing.expectEqual(4, partial("ababab", "ababab"));
    try std.testing.expectEqual(5, partial("a<b <tool", "<tool_call>"));
    for (reply_text.calls) |call| {
        const tag = call[0];
        for (0..tag.len) |n| try std.testing.expectEqual(n, partial(tag[0..n], tag));
        try std.testing.expectEqual(0, partial(tag, tag));
    }
}

test "reply text: an optional think block, a reply that opens one splits, a bare reply is all answer" {
    const m: reply_text.Markers = .{ .open = "", .close = "</think>", .optional = true };
    for ([_]struct { []const u8, bool, []const u8, []const u8 }{
        .{ "<think>\nAdd them.\n</think>\n\n42", true, "Add them.\n", "42" },
        .{ "17 * 23 = 391.", true, "", "17 * 23 = 391." },
        .{ "Sure. <tool_ca", false, "", "Sure. " },
    }) |case| {
        const got = try reply_text.splitThinking(std.testing.allocator, case[0], case[1], m);
        try std.testing.expectEqualStrings(case[2], got.reasoning);
        try std.testing.expectEqualStrings(case[3], got.answer);
    }
}

test "reply text: Mistral optional [THINK] splits close-without-open while preserving direct answers and calls" {
    const a = std.testing.allocator;
    const m = reply_text.mistral_markers;
    for ([_]bool{ true, false }) |finished| {
        // Close-without-open splits reasoning and strips [/THINK] for both spelled and token closes.
        const planned = "Plan it.\n[/THINK]\n\nDone.";
        const s_plan = try reply_text.splitThinking(a, planned, finished, m);
        try std.testing.expectEqualStrings("Plan it.\n", s_plan.reasoning);
        try std.testing.expectEqualStrings("Done.", s_plan.answer);
        const t_plan = try reply_text.splitThinkingAt(a, planned, finished, m, .{ .token = "Plan it.\n".len }, null);
        try std.testing.expectEqualStrings("Plan it.\n", t_plan.reasoning);
        try std.testing.expectEqualStrings("Done.", t_plan.answer);

        const bare_close = "[/THINK]Done.";
        const s_bare = try reply_text.splitThinking(a, bare_close, finished, m);
        try std.testing.expectEqualStrings("", s_bare.reasoning);
        try std.testing.expectEqualStrings("Done.", s_bare.answer);
        const t_bare = try reply_text.splitThinkingAt(a, bare_close, finished, m, .{ .token = 0 }, null);
        try std.testing.expectEqualStrings("", t_bare.reasoning);
        try std.testing.expectEqualStrings("Done.", t_bare.answer);

        // Plain text holds while streaming (in case [/THINK] follows) and answers on finish; direct calls stream.
        const direct_text = try reply_text.splitThinking(a, "Done.", finished, m);
        try std.testing.expectEqualStrings("", direct_text.reasoning);
        try std.testing.expectEqualStrings(if (finished) "Done." else "", direct_text.answer);
        const direct_call = try reply_text.splitThinkingAt(a, " \n[TOOL_CALLS]read[ARGS]{}", finished, m, .pending, null);
        try std.testing.expectEqualStrings("", direct_call.reasoning);
        try std.testing.expectEqualStrings("[TOOL_CALLS]read[ARGS]{}", direct_call.answer);
    }

    // Streaming skipped-[THINK] text holds prefixes until [/THINK] arrives, then splits with zero content leak.
    const planned_stream = "Plan it.\n[/THINK]\n\nDone.";
    var plan_scan: reply_text.SplitScan = .{};
    const close_end = "Plan it.\n[/THINK]".len;
    for (1..planned_stream.len + 1) |n| {
        const part = try reply_text.splitThinkingAt(a, planned_stream[0..n], false, m, .spelled, &plan_scan);
        if (n < close_end) {
            try std.testing.expectEqualStrings("", part.reasoning);
            try std.testing.expectEqualStrings("", part.answer);
        } else {
            try std.testing.expectEqualStrings("Plan it.\n", part.reasoning);
            const tail = std.mem.trimStart(u8, planned_stream[close_end..n], "\n");
            try std.testing.expectEqualStrings(tail, part.answer);
        }
    }

    // Incremental scan holds every partial [/THINK] prefix so [/THINK]Done. never leaks into answer while streaming.
    const bare_close = "[/THINK]Done.";
    var scan: reply_text.SplitScan = .{};
    for (1..bare_close.len + 1) |n| {
        const part = try reply_text.splitThinkingAt(a, bare_close[0..n], false, m, .spelled, &scan);
        try std.testing.expectEqualStrings("", part.reasoning);
        if (n <= m.close.len) {
            try std.testing.expectEqualStrings("", part.answer);
        } else {
            try std.testing.expectEqualStrings(bare_close[m.close.len..n], part.answer);
        }
    }
}
