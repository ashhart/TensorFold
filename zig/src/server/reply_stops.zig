//! Request stop strings: the visible text ends before the first, and a possible start is held while streaming.
const std = @import("std");
const reply_text = @import("reply_text.zig");

/// Request stop strings: the visible text ends before the first, and a possible start is held while streaming.
pub const Stops = struct {
    strings: []const []const u8,

    /// ``visible``'s progress on a text that only grows: where it stopped, and the found stop.
    pub const Scan = struct {
        at: ?usize = null,
        scanned: usize = 0,
    };

    pub fn visible(s: Stops, text: []const u8, partial: bool) []const u8 {
        var first: ?usize = null;
        for (s.strings) |stop| if (std.mem.indexOf(u8, text, stop)) |at| {
            if (first == null or at < first.?) first = at;
        };
        if (first) |at| return text[0..at];
        return tailVisible(s, text, partial);
    }

    /// ``visible`` on a buffer that only grows: resumes each search where the last chunk left it.
    pub fn visibleScan(s: Stops, text: []const u8, partial: bool, scan: *Scan) []const u8 {
        if (scan.at) |at| if (at <= text.len) return text[0..at];
        var longest: usize = 1;
        for (s.strings) |stop| longest = @max(longest, stop.len);
        const from = @min(scan.scanned, text.len) -| (longest - 1); // a stop can start this far inside what was searched
        var first: ?usize = null;
        for (s.strings) |stop| if (std.mem.indexOfPos(u8, text, from, stop)) |at| {
            if (first == null or at < first.?) first = at;
        };
        if (first) |at| {
            scan.at = at;
            return text[0..at];
        }
        scan.scanned = text.len;
        return tailVisible(s, text, partial);
    }

    fn tailVisible(s: Stops, text: []const u8, partial: bool) []const u8 {
        if (!partial) return text;
        var held: usize = 0;
        for (s.strings) |stop| {
            var size: usize = 1;
            while (size < stop.len and size <= text.len) : (size += 1) {
                if (std.mem.endsWith(u8, text, stop[0..size])) held = @max(held, size);
            }
        }
        return text[0 .. text.len - held];
    }

    /// The first stop the text holds, ties in request order (``matched_stop``).
    pub fn matched(s: Stops, text: []const u8) ?[]const u8 {
        var best: ?usize = null;
        var which: []const u8 = "";
        for (s.strings) |stop| if (std.mem.indexOf(u8, text, stop)) |at| {
            if (best == null or at < best.?) {
                best = at;
                which = stop;
            }
        };
        return if (best != null) which else null;
    }

    /// Tokens the engine's stop check decodes: the longest stop's bytes plus 8.
    pub fn tail(s: Stops) usize {
        var longest: usize = 0;
        for (s.strings) |stop| longest = @max(longest, stop.len);
        return longest + 8;
    }
};

test "a resuming scan finds and holds the same visible prefix" {
    const stops: Stops = .{ .strings = &.{ "END OF ANSWER", "STOP" } };
    const reply = "some prose STO being written and more prose then END OF ANSWER and the rest";
    var scan: Stops.Scan = .{};
    for (0..reply.len + 1) |n| {
        const text = reply[0..n];
        const got = stops.visibleScan(text, true, &scan);
        const want = stops.visible(text, true);
        try std.testing.expectEqualStrings(want, got);
        try std.testing.expectEqualStrings(want, got); // the memoized cut repeats
    }
    try std.testing.expect(scan.at != null);
    var empty: Stops.Scan = .{};
    const no_stops: Stops = .{ .strings = &.{} };
    for (0..reply.len + 1) |n|
        try std.testing.expectEqualStrings(no_stops.visible(reply[0..n], true), no_stops.visibleScan(reply[0..n], true, &empty));
}

test "split scan: resuming searches return the streamed split a fresh search does" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const reply = "<think>\nfirst half of a plan and the rest of it\n</think>\n\nNow the answer, which goes on.";
    var scan: reply_text.SplitScan = .{};
    for (0..reply.len + 1) |n| {
        const text = reply[0..n];
        const want = try reply_text.splitThinkingAt(a, text, false, reply_text.think_markers, .spelled, null);
        const got = try reply_text.splitThinkingAt(a, text, false, reply_text.think_markers, .spelled, &scan);
        try std.testing.expectEqualStrings(want.reasoning, got.reasoning);
        try std.testing.expectEqualStrings(want.answer, got.answer);
    }
}

test "stop lookback keeps main's byte budget for Unicode stops" {
    const stops: Stops = .{ .strings = &.{ "é終", "ok" } };
    try std.testing.expectEqual(@as(usize, 13), stops.tail());
    const empty: Stops = .{ .strings = &.{} };
    try std.testing.expectEqual(@as(usize, 8), empty.tail());
}
