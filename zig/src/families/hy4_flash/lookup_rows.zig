//! A prompt's chunks and the lookup window of each row, and when rows read ahead are the ones a pass needs.
const std = @import("std");
const engram = @import("engram.zig");
const prompt_rows = @import("cache_slots.zig").prompt_rows;

pub const Window = [engram.order]u32;

/// Each row's token and those before it: from its own pass, then `before` (the tokens up to it), then padding.
pub fn windows(out: []Window, before: []const []const u32, tokens: []const u32, pad: u32) void {
    for (tokens, out[0..tokens.len], 0..) |tk, *w, r| {
        w[0] = tk;
        for (1..engram.order) |lag| w[lag] = if (lag <= r) tokens[r - lag] else back(before, lag - r) orelse pad;
    }
}

/// The token `lag` places before the end of `runs` laid end to end.
fn back(runs: []const []const u32, lag: usize) ?u32 {
    var left = lag;
    var i = runs.len;
    while (i > 0) {
        i -= 1;
        if (left <= runs[i].len) return runs[i][runs[i].len - left];
        left -= runs[i].len;
    }
    return null;
}

/// Lookup rows read before their pass: their first slot, the tokens their windows reach back to, and their own.
pub const Ahead = struct {
    start: u32,
    before: [engram.order - 1]?u32,
    tokens: [prompt_rows]u32,
    n: u32,

    pub fn of(start: u32, before: []const []const u32, tokens: []const u32) Ahead {
        var out: Ahead = .{ .start = start, .before = reach(before), .tokens = undefined, .n = @intCast(tokens.len) };
        @memcpy(out.tokens[0..tokens.len], tokens);
        return out;
    }

    /// Whether a pass of `tokens` from `start` looks up exactly these rows.
    pub fn serves(self: *const Ahead, start: u32, before: []const []const u32, tokens: []const u32) bool {
        return self.start == start and std.meta.eql(self.before, reach(before)) and std.mem.eql(u32, self.tokens[0..self.n], tokens);
    }
};

/// The tokens before a pass that its rows' windows read, nearest first.
fn reach(runs: []const []const u32) [engram.order - 1]?u32 {
    var out: [engram.order - 1]?u32 = undefined;
    for (&out, 1..) |*x, lag| x.* = back(runs, lag);
    return out;
}

/// Where the prompt chunk from `at` ends: a full chunk, the first mark inside it, or the prompt's end.
pub fn chunkEnd(chunk: u32, len: usize, marks: []const u32, at: usize) usize {
    var end = @min(len, at + chunk);
    for (marks) |mark| if (mark > at and mark < end) {
        end = mark;
    };
    return end;
}

test "Hy4 rows: a token's place back crosses from the pass before into the history, then runs out" {
    const runs = [_][]const u32{ &.{ 1, 2, 3 }, &.{ 4, 5 } };
    for ([_]usize{ 1, 2, 3, 5 }, [_]u32{ 5, 4, 3, 1 }) |lag, want| try std.testing.expectEqual(@as(?u32, want), back(&runs, lag));
    try std.testing.expectEqual(@as(?u32, null), back(&runs, 6));
}

test "Hy4 rows: rows read ahead have the windows their own pass would read, wherever the chunks end" {
    var text: [24]u32 = undefined;
    for (&text, 0..) |*t, i| t.* = @intCast(100 + i);
    var ahead: [text.len]Window = undefined;
    var own: [text.len]Window = undefined;
    for (0..8) |held| for (held + 1..12) |from| for (from + 1..text.len + 1) |end| {
        const next = text[from..end];
        windows(&ahead, &.{ text[0..held], text[held..from] }, next, 7);
        windows(&own, &.{text[0..from]}, next, 7);
        try std.testing.expectEqualSlices(Window, own[0..next.len], ahead[0..next.len]);
        for (own[0..next.len], from..) |w, at| for (w, 0..) |tk, lag| {
            try std.testing.expectEqual(if (lag <= at) text[at - lag] else 7, tk);
        };
    };
}

test "Hy4 rows: rows read ahead serve only the same tokens at the same place after the same tokens" {
    const text = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const a: Ahead = .of(5, &.{ text[0..2], text[2..5] }, text[5..8]);
    try std.testing.expect(a.serves(5, &.{text[0..5]}, text[5..8]));
    try std.testing.expect(!a.serves(4, &.{text[0..5]}, text[5..8]));
    try std.testing.expect(!a.serves(5, &.{text[0..5]}, text[5..7])); // a mark cut the chunk short
    try std.testing.expect(!a.serves(5, &.{text[0..5]}, &.{ 6, 7, 9 }));
    try std.testing.expect(!a.serves(5, &.{&.{ 1, 2, 3, 9, 5 }}, text[5..8])); // a token its windows read
    try std.testing.expect(!a.serves(5, &.{text[4..5]}, text[5..8])); // a shorter history
}

test "Hy4 rows: a prompt chunk ends at the first mark inside it, a full chunk or the prompt's end" {
    const marks = [_]u32{ 0, 700, 1024, 1500 };
    for ([_][2]usize{ .{ 0, 700 }, .{ 700, 1024 }, .{ 1024, 1500 }, .{ 1500, 2524 }, .{ 2524, 3000 } }) |c| {
        try std.testing.expectEqual(c[1], chunkEnd(1024, 3000, &marks, c[0]));
    }
}
