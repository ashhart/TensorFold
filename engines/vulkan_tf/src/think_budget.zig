//! Inkling 2's request-level thinking budget: past it, the reply's next tokens close the thought as main's server does.
const std = @import("std");

/// The thought's tokens a reply may draw, and the close that ends it: the thought's end, a model message, its text.
pub const Budget = struct {
    limit: u32,
    thinking: u32, // <|content_thinking|>
    close: [3]u32, // <|end_message|>, <|message_model|>, <|content_text|>
    in_thought: bool = false,
    drawn: u32 = 0, // thought tokens committed in this reply
    forced: u8 = 0, // close tokens committed by the budget (3: closed)

    /// The token to commit in place of the model's draw `t`: `t`, or the close's next token once the budget is spent.
    pub fn pick(b: *const Budget, t: u32) u32 {
        if (b.forced > 0 and b.forced < 3) return b.close[b.forced];
        if (b.in_thought and b.forced == 0 and b.drawn >= b.limit) return b.close[0];
        return t;
    }

    /// `t` was committed: the thought's count and the close's progress follow it.
    pub fn commit(b: *Budget, t: u32) void {
        if (b.forced > 0 and b.forced < 3) {
            b.forced += 1;
            return;
        }
        if (t == b.thinking) {
            b.in_thought = true;
            if (b.forced == 3) b.forced = 0; // a later thought is closed at once: the budget is the reply's
            return;
        }
        if (t == b.close[0] and b.in_thought) {
            if (b.forced == 0 and b.drawn >= b.limit) b.forced = 1;
            b.in_thought = false;
            return;
        }
        if (b.in_thought) b.drawn += 1;
    }
};

/// `thinking_budget` (tokens, > 0) for an Inkling 2 model whose markers `tok` encodes, enforced by the plain decode
/// loop; null when the request sends none, the model is not Inkling 2, or the DSpark drafter decodes (logged).
pub fn ofRequest(a: std.mem.Allocator, obj: std.json.ObjectMap, tok: anytype, inkling2: bool, dspark: bool) ?Budget {
    const v = obj.get("thinking_budget") orelse return null;
    if (v != .integer or v.integer <= 0 or !inkling2) return null;
    if (dspark) {
        std.debug.print("vulkan_tf: thinking_budget is not enforced while the DSpark drafter decodes (--dspark)\n", .{});
        return null;
    }
    var ids: [4]u32 = undefined;
    for ([_][]const u8{ "<|content_thinking|>", "<|end_message|>", "<|message_model|>", "<|content_text|>" }, &ids) |piece, *id| {
        const got = tok.encode(a, piece) catch return null;
        defer a.free(got);
        if (got.len != 1) return null;
        id.* = got[0];
    }
    return .{ .limit = @intCast(@min(v.integer, std.math.maxInt(u32))), .thinking = ids[0], .close = ids[1..4].* };
}

const Fake = struct {
    const thinking = 7;
    const end = 8;
    const message = 9;
    const text = 10;
    const word = 11;
    fn budget(limit: u32) Budget {
        return .{ .limit = limit, .thinking = thinking, .close = .{ end, message, text } };
    }
};

/// The tokens a plain decode loop commits when the model draws `draws` (each draw read once, as the loop does).
fn run(b: *Budget, draws: []const u32, out: []u32) []u32 {
    for (draws, 0..) |d, i| {
        const t = b.pick(d);
        b.commit(t);
        out[i] = t;
    }
    return out[0..draws.len];
}

test "a thought past the budget is closed with the thought's end, a model message and its text, then the model goes on" {
    var b = Fake.budget(3);
    var out: [16]u32 = undefined;
    const draws = [_]u32{ Fake.message, Fake.thinking, Fake.word, Fake.word, Fake.word, Fake.word, Fake.word, Fake.word, 42, 43 };
    const got = run(&b, &draws, &out);
    try std.testing.expectEqualSlices(u32, &.{ Fake.message, Fake.thinking, Fake.word, Fake.word, Fake.word, Fake.end, Fake.message, Fake.text, 42, 43 }, got);
}

test "a thought that ends within the budget, and a reply without one, are committed as drawn" {
    var b = Fake.budget(3);
    var out: [16]u32 = undefined;
    const draws = [_]u32{ Fake.message, Fake.thinking, Fake.word, Fake.end, Fake.message, Fake.text, Fake.word, Fake.word, Fake.word, Fake.word };
    try std.testing.expectEqualSlices(u32, &draws, run(&b, &draws, &out));
    var plain = Fake.budget(1);
    const words = [_]u32{ Fake.message, Fake.text, Fake.word, Fake.word, Fake.word };
    try std.testing.expectEqualSlices(u32, &words, run(&plain, &words, &out));
}

test "a request's budget is read only when it is a positive count for an Inkling 2 model on the plain loop" {
    const T = struct {
        fn encode(_: @This(), a: std.mem.Allocator, piece: []const u8) ![]u32 {
            const ids = [_][]const u8{ "<|content_thinking|>", "<|end_message|>", "<|message_model|>", "<|content_text|>" };
            for (ids, 0..) |p, i| if (std.mem.eql(u8, p, piece)) return a.dupe(u32, &.{@intCast(100 + i)});
            return a.dupe(u32, &.{ 1, 2 });
        }
    };
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"thinking_budget\": 64}", .{});
    defer parsed.deinit();
    const b = ofRequest(a, parsed.value.object, T{}, true, false).?;
    try std.testing.expectEqual(@as(u32, 64), b.limit);
    try std.testing.expectEqual(@as(u32, 100), b.thinking);
    try std.testing.expectEqualSlices(u32, &.{ 101, 102, 103 }, &b.close);
    try std.testing.expect(ofRequest(a, parsed.value.object, T{}, false, false) == null); // another model: ignored
    try std.testing.expect(ofRequest(a, parsed.value.object, T{}, true, true) == null);
    const none = try std.json.parseFromSlice(std.json.Value, a, "{\"thinking_budget\": 0}", .{});
    defer none.deinit();
    try std.testing.expect(ofRequest(a, none.value.object, T{}, true, false) == null);
}
