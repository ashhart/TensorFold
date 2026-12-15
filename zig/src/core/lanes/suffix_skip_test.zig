//! SuffixLookup.skipsDrafter: when a verbatim copy may carry the window without the neural draft.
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
    try std.testing.expectEqualSlices(u32, history[10..13], try s.propose(&history, 3));
    try std.testing.expect(s.skipsDrafter(&history, 3));
    try std.testing.expect(!s.skipsDrafter(&history, 4)); // three copied tokens fall short of min(4, 6)
    try std.testing.expect(!s.skipsDrafter(&history, 0)); // nothing asked: nothing to carry
}

test "skip_drafter: a shorter match or a shorter copy does not fire" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    // Nine tokens of verbatim context: one short of the bar.
    var short: [26]u32 = undefined;
    const block9 = [9]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const cont = [8]u32{ 20, 21, 22, 23, 24, 25, 26, 27 };
    @memcpy(short[0..9], &block9);
    @memcpy(short[9..17], &cont);
    @memcpy(short[17..26], &block9);
    try std.testing.expectEqualSlices(u32, short[9..25], try s.propose(&short, 16));
    try std.testing.expectEqual(@as(i64, 9), s.last_match);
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
    // A 10-token match whose context is one repeated token declines even when its copy is new text.
    var run: [32]u32 = undefined;
    run[0] = 5;
    run[1] = 6;
    @memset(run[2..12], 7);
    const cont = [10]u32{ 20, 21, 22, 23, 24, 25, 26, 27, 28, 29 };
    @memcpy(run[12..22], &cont);
    @memset(run[22..32], 7);
    try std.testing.expectEqualSlices(u32, cont[0..8], try s.propose(&run, 8));
    try std.testing.expectEqual(@as(i64, 10), s.last_match);
    try std.testing.expect(!s.skipsDrafter(&run, 8));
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
    off.params.skip_match = -1;
    try std.testing.expect(!off.skipsDrafter(&history, 16)); // a negative bar is off too
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    try std.testing.expect(!s.skipsDrafter(&history, 16)); // nothing proposed yet
    _ = try s.propose(&history, 16);
    try std.testing.expect(s.skipsDrafter(&history, 16));
    // The same copy and match from a voted, JSON or replayed source is not verbatim and keeps the draft.
    inline for (.{ .vote, .json, .replay }) |source| {
        s.last_source = source;
        try std.testing.expect(!s.skipsDrafter(&history, 16));
    }
}

test "skip_drafter: a five-token match copies the asked continuation and leaves the draft on" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 5 });
    defer s.deinit();
    const block = [5]u32{ 40, 41, 42, 43, 44 };
    const cont = [8]u32{ 50, 51, 52, 53, 54, 55, 56, 57 };
    var history: [19]u32 = undefined;
    @memcpy(history[0..5], &block);
    @memcpy(history[5..13], &cont);
    history[13] = 60;
    @memcpy(history[14..19], &block);
    const got = try s.propose(&history, 7);
    try std.testing.expectEqualSlices(u32, cont[0..7], got);
    try std.testing.expect(!s.skipsDrafter(&history, 7));
}

test "skip_drafter: the loop guard compares against the context's last token, not any repeated token" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    const block = [10]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var history: [28]u32 = undefined;
    @memcpy(history[0..10], &block);
    @memset(history[10..18], 10);
    @memcpy(history[18..28], &block);
    try std.testing.expectEqualSlices(u32, history[10..18], (try s.propose(&history, 8))[0..8]);
    try std.testing.expect(!s.skipsDrafter(&history, 8));
    @memset(history[10..18], 42);
    try std.testing.expectEqualSlices(u32, history[10..18], (try s.propose(&history, 8))[0..8]);
    try std.testing.expect(s.skipsDrafter(&history, 8));
}
