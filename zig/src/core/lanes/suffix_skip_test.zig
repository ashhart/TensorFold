//! The skip-the-drafter bar ported from bare-engine's crates/bare-model/src/lookup.rs.
const std = @import("std");
const SuffixLookup = @import("proposer.zig").SuffixLookup;

test "skip_drafter: a 10-token verbatim match with a long continuation stands alone" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    const block = [10]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const cont = [8]u32{ 20, 21, 22, 23, 24, 25, 26, 27 };
    var history: [28]u32 = undefined;
    @memcpy(history[0..10], &block);
    @memcpy(history[10..18], &cont);
    @memcpy(history[18..28], &block);
    const got = try s.propose(&history, 16);
    try std.testing.expectEqualSlices(u32, history[10..26], got);
    try std.testing.expect(s.skipsDrafter(&history, 16));
    // Asking for less still fires; the bar is min(asked, 6) copied tokens.
    try std.testing.expect(s.skipsDrafter(&history, 3));
}

test "skip_drafter: a shorter match or a shorter copy does not fire" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    // Nine tokens of verbatim context: one short of the bar.
    var short: [23]u32 = undefined;
    const block9 = [9]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const cont = [8]u32{ 20, 21, 22, 23, 24, 25, 26, 27 };
    @memcpy(short[0..9], &block9);
    @memcpy(short[9..17], &cont);
    @memcpy(short[17..23], block9[0..6]);
    _ = try s.propose(&short, 16);
    try std.testing.expect(!s.skipsDrafter(&short, 16));
    // No proposal at all: nothing to skip for.
    try std.testing.expect(!s.skipsDrafter(&short, 0));
}

test "skip_drafter: single-token loops never fire" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    // All-same-token context and continuation: a loop, not a copy.
    var loop: [30]u32 = undefined;
    @memset(&loop, 3);
    _ = try s.propose(&loop, 16);
    try std.testing.expect(!s.skipsDrafter(&loop, 16));
    // A real match behind an all-same-token tail: the suffix guard still declines.
    var tail: [22]u32 = undefined;
    const block = [10]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    @memcpy(tail[0..10], &block);
    @memset(tail[10..22], 7);
    _ = try s.propose(&tail, 16);
    try std.testing.expect(!s.skipsDrafter(&tail, 16));
}

test "skip_drafter: opt-out and non-verbatim sources stay off" {
    const gpa = std.testing.allocator;
    var off = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4, .skip_match = 0 });
    defer off.deinit();
    const block = [10]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const cont = [8]u32{ 20, 21, 22, 23, 24, 25, 26, 27 };
    var history: [28]u32 = undefined;
    @memcpy(history[0..10], &block);
    @memcpy(history[10..18], &cont);
    @memcpy(history[18..28], &block);
    _ = try off.propose(&history, 16);
    try std.testing.expect(!off.skipsDrafter(&history, 16));
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    try std.testing.expect(!s.skipsDrafter(&history, 16)); // nothing proposed yet
}

test "skip_drafter parity: bare-engine's identifier vector copies the same tokens" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 5 });
    defer s.deinit();
    // lookup.rs's identifier vector: the longest-match rule lands the same continuation.
    const definition = [16]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 10, 11, 5, 7, 12, 13 };
    var history: [22]u32 = undefined;
    @memcpy(history[0..16], &definition);
    @memcpy(history[16..22], &[_]u32{ 99, 1, 2, 3, 4, 5 });
    const got = try s.propose(&history, 7);
    try std.testing.expectEqualSlices(u32, definition[5..12], got);
}
