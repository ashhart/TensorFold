//! Non-streamed stop detection: the tail-only scan stops on exactly the token a full rescan of the text stops on.
const std = @import("std");
const StopMatcher = @import("server.zig").StopMatcher;

const Run = struct { stopped_at: ?usize, text_len: usize };

// The decode loop's stop check before this change: search all text generated so far after every token.
fn fullRescan(a: std.mem.Allocator, sm: StopMatcher, pieces: []const []const u8) !Run {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (pieces, 0..) |p, i| {
        try text.appendSlice(a, p);
        if (sm.findEarliest(text.items) != null) return .{ .stopped_at = i, .text_len = text.items.len };
    }
    return .{ .stopped_at = null, .text_len = text.items.len };
}

fn tailScan(a: std.mem.Allocator, sm: StopMatcher, pieces: []const []const u8) !Run {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (pieces, 0..) |p, i| {
        const old_len = text.items.len;
        try text.appendSlice(a, p);
        if (sm.endsAfter(text.items, old_len)) return .{ .stopped_at = i, .text_len = text.items.len };
    }
    return .{ .stopped_at = null, .text_len = text.items.len };
}

fn matcher(stops: []const []const u8) StopMatcher {
    var sm: StopMatcher = .{};
    for (stops) |st| {
        sm.stops[sm.count] = st;
        sm.count += 1;
        sm.max_len = @max(sm.max_len, st.len);
    }
    return sm;
}

test "stop scan: only the tail a new stop could touch is searched" {
    const sm = matcher(&.{ "END", "x" });
    try std.testing.expect(!sm.endsAfter("ENDab" ++ "cd", 5));
    try std.testing.expect(!sm.endsAfter("xabcd" ++ "ef", 5));
    try std.testing.expect(sm.endsAfter("abcEN" ++ "D", 5));
    try std.testing.expect(sm.endsAfter("abcdE" ++ "ND", 5));
    try std.testing.expect(sm.endsAfter("abcde" ++ "x", 5));
    try std.testing.expect(!matcher(&.{}).endsAfter("END", 0));
}

test "stop scan: tokens straddling, empty pieces and multi-byte stops stop where a full rescan does" {
    const a = std.testing.allocator;
    const sm = matcher(&.{ "</a\xC3\xA9>", "\n\n" });
    const cases = [_][]const []const u8{
        &.{ "ab", "</", "", "a\xC3", "\xA9", ">", "zz" },
        &.{ "a\n", "", "\n", "b" },
        &.{ "</a\xC3\xA9", "", "", "x>" },
        &.{"</a\xC3\xA9>"},
        &.{},
    };
    for (cases) |pieces| {
        try std.testing.expectEqual(try fullRescan(a, sm, pieces), try tailScan(a, sm, pieces));
    }
}

test "stop scan: random generations and stop sets stop on the same token as a full rescan" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5709_2026);
    const rng = prng.random();
    const alphabet = "ab\n<>\xC3\xA9";
    var stop_bytes: [8][8]u8 = undefined;
    var stops: [8][]const u8 = undefined;
    var piece_bytes: [96][6]u8 = undefined;
    var pieces: [96][]const u8 = undefined;
    for (0..3000) |_| {
        const n_stops = 1 + rng.uintLessThan(usize, 8);
        for (0..n_stops) |k| {
            const len = 1 + rng.uintLessThan(usize, 8);
            for (stop_bytes[k][0..len]) |*c| c.* = alphabet[rng.uintLessThan(usize, alphabet.len)];
            stops[k] = stop_bytes[k][0..len];
        }
        const n_pieces = rng.uintLessThan(usize, pieces.len);
        for (0..n_pieces) |k| {
            const len = rng.uintLessThan(usize, 6);
            for (piece_bytes[k][0..len]) |*c| c.* = alphabet[rng.uintLessThan(usize, alphabet.len)];
            pieces[k] = piece_bytes[k][0..len];
        }
        const sm = matcher(stops[0..n_stops]);
        try std.testing.expectEqual(try fullRescan(a, sm, pieces[0..n_pieces]), try tailScan(a, sm, pieces[0..n_pieces]));
    }
}

test "stop scan: zero max_len, oversized count, and empty stop entries never panic or falsely match" {
    var zero_max: StopMatcher = .{ .count = 1, .max_len = 0 };
    zero_max.stops[0] = "END";
    try std.testing.expect(!zero_max.endsAfter("hello", 2));
    try std.testing.expect(zero_max.endsAfter("hiEND", 2));

    var empty_stop: StopMatcher = .{ .count = 1, .max_len = 1 };
    empty_stop.stops[0] = "";
    try std.testing.expectEqual(@as(?usize, null), empty_stop.findEarliest("abc"));
    try std.testing.expect(!empty_stop.endsAfter("abc", 1));

    var wide_count: StopMatcher = .{ .count = 12, .max_len = 3 };
    for (&wide_count.stops) |*slot| slot.* = "";
    wide_count.stops[0] = "END";
    try std.testing.expectEqual(@as(?usize, 3), wide_count.findEarliest("abcEND"));
    try std.testing.expect(wide_count.endsAfter("abcEND", 4));
}
