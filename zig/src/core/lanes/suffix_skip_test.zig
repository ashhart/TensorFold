//! The skip-the-drafter bar, derived from this lookup's own contract: a verbatim suffix
//! copy past `skip_match` with `min(asked, skip_span)` copied tokens carries the window
//! alone, while shorter matches, loops, opt-outs and unfired lookups never skip. Every
//! vector below is constructed here for those rules, not taken from another engine.
const std = @import("std");
const SuffixLookup = @import("proposer.zig").SuffixLookup;

test "skip_drafter: a 10-token verbatim match with a long continuation stands alone" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    const block = [10]u32{ 101, 102, 103, 104, 105, 106, 107, 108, 109, 110 };
    const cont = [8]u32{ 201, 202, 203, 204, 205, 206, 207, 208 };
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
    const block9 = [9]u32{ 101, 102, 103, 104, 105, 106, 107, 108, 109 };
    const cont = [8]u32{ 201, 202, 203, 204, 205, 206, 207, 208 };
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
    @memset(&loop, 55);
    _ = try s.propose(&loop, 16);
    try std.testing.expect(!s.skipsDrafter(&loop, 16));
    // A real match behind an all-same-token tail: the suffix guard still declines.
    var tail: [22]u32 = undefined;
    const block = [10]u32{ 101, 102, 103, 104, 105, 106, 107, 108, 109, 110 };
    @memcpy(tail[0..10], &block);
    @memset(tail[10..22], 88);
    _ = try s.propose(&tail, 16);
    try std.testing.expect(!s.skipsDrafter(&tail, 16));
}

test "skip_drafter: opt-out and non-verbatim sources stay off" {
    const gpa = std.testing.allocator;
    var off = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4, .skip_match = 0 });
    defer off.deinit();
    const block = [10]u32{ 101, 102, 103, 104, 105, 106, 107, 108, 109, 110 };
    const cont = [8]u32{ 201, 202, 203, 204, 205, 206, 207, 208 };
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

test "skip_drafter: the longest earlier occurrence's continuation wins" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 5 });
    defer s.deinit();
    // Derived for this test: the six-token tail 11..16 last occurred at history[7..13]
    // followed by 42,43,44,45; its five-token sub-suffix 12..16 also occurred at
    // history[0..5] followed by 77,78. Only the longest match may answer, so the
    // proposal must start 42,43,44,45 — never 77,78.
    const history = [23]u32{
        12, 13, 14, 15, 16, // five-token distractor match
        77, 78, // the distractor's continuation
        11, 12, 13, 14, 15, 16, // the longest match, positions 7..13
        42, 43, 44, 45, // the continuation the longest match earns
        11, 12, 13, 14, 15, 16, // the tail being continued
    };
    const got = try s.propose(&history, 8);
    try std.testing.expectEqualSlices(u32, &.{ 42, 43, 44, 45, 11, 12, 13, 14 }, got);
}
