//! A whole reply the thinking budget cut, then the model closed itself, splits and counts at the model's close.
const std = @import("std");
const split = @import("think_split_test.zig");
const t = std.testing;

const end = split.think_end;
const nl: u32 = '\n';
const forced = [_]u32{ nl, end, nl, nl }; // the byte tokenizer's budget close: "\n", `</think>`, "\n\n"
const ask = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":32";
const budget4 = ask ++ ",\"thinking_budget\":4";

/// The budget of 4 cuts at reply index 3; the model reasons on, then writes its own close.
const recut = split.tokensOf("abc") ++ forced ++ split.tokensOf("more") ++ [_]u32{end} ++ split.tokensOf(" done") ++ [_]u32{split.eos};

const Message = struct { reasoning: []const u8, content: []const u8, reasoning_tokens: i64 };

fn expectReply(reply: []const u32, body: []const u8, want: Message) !void {
    var got = try split.sendText(reply, true, body, .{}, null);
    defer got.deinit();
    try t.expectEqual(@as(u16, 200), got.status);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, got.body, .{});
    defer parsed.deinit();
    const m = parsed.value.object.get("choices").?.array.items[0].object.get("message").?.object;
    try t.expectEqualStrings(want.reasoning, m.get("reasoning_content").?.string);
    try t.expectEqualStrings(want.content, m.get("content").?.string);
    const usage = parsed.value.object.get("usage").?.object;
    const details = usage.get("completion_tokens_details").?.object;
    try t.expectEqual(want.reasoning_tokens, details.get("reasoning_tokens").?.integer);
}

test "a budget-cut reply the model closes again keeps its reasoning out of the content and counts it" {
    try expectReply(&recut, budget4 ++ "}", .{ .reasoning = "abc\n\n\nmore", .content = " done", .reasoning_tokens = 12 });
}

test "a budget-cut reply with one close splits and counts at the forced close" {
    const once = split.tokensOf("abc") ++ forced ++ split.tokensOf("answer") ++ [_]u32{split.eos};
    try expectReply(&once, budget4 ++ "}", .{ .reasoning = "abc", .content = "answer", .reasoning_tokens = 5 });
}

test "an uncut reply that quotes the close token in its answer splits at its first close" {
    const quoted = split.tokensOf("abc") ++ [_]u32{end} ++ split.tokensOf("say ") ++ [_]u32{end} ++ split.tokensOf(" ok") ++ [_]u32{split.eos};
    const want: Message = .{ .reasoning = "abc", .content = "say </think> ok", .reasoning_tokens = 4 };
    try expectReply(&quoted, ask ++ "}", want);
    try expectReply(&quoted, ask ++ ",\"thinking_budget\":8}", want); // the model closed before the budget's cut
}

test "a reply the model closed before the budget's cut index splits at its first close despite the cut's tokens there" {
    const early = split.tokensOf("abc") ++ [_]u32{end} ++ split.tokensOf("def") ++ forced ++ split.tokensOf("more") ++ [_]u32{end} ++ split.tokensOf(" done") ++ [_]u32{split.eos};
    const want: Message = .{ .reasoning = "abc", .content = "def\n</think>\n\nmore</think> done", .reasoning_tokens = 4 };
    try expectReply(&early, ask ++ ",\"thinking_budget\":8}", want); // the cut index is 7, where `forced` begins
}

test "a streamed budget-cut reply streams as before" {
    var got = try split.sendText(&recut, true, budget4 ++ ",\"stream\":true}", .{}, null);
    defer got.deinit();
    var reasoning: std.ArrayList(u8) = .empty;
    defer reasoning.deinit(t.allocator);
    var content: std.ArrayList(u8) = .empty;
    defer content.deinit(t.allocator);
    for (got.events.items) |e| {
        const chunk = try std.json.parseFromSlice(std.json.Value, t.allocator, e, .{});
        defer chunk.deinit();
        const choices = chunk.value.object.get("choices") orelse continue;
        if (choices.array.items.len == 0) continue;
        const delta = choices.array.items[0].object.get("delta").?.object;
        if (delta.get("reasoning_content")) |r| try reasoning.appendSlice(t.allocator, r.string);
        if (delta.get("content")) |c| try content.appendSlice(t.allocator, c.string);
    }
    try t.expectEqualStrings("abc", reasoning.items);
    try t.expectEqualStrings("more</think> done", content.items);
}
