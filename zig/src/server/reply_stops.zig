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
        held: usize = 0, // bytes `tailVisible` held back on the last chunk — a stop may start inside them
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
        const scanned = @min(scan.scanned, text.len);
        var first: ?usize = null;
        for (s.strings) |stop| {
            // Earlier starts would have ended inside the already searched text.
            const from = scanned -| (stop.len -| 1);
            if (std.mem.indexOfPos(u8, text, from, stop)) |at| {
                if (first == null or at < first.?) first = at;
            }
        }
        if (first) |at| {
            scan.at = at;
            return text[0..at];
        }
        scan.scanned = text.len;
        scan.held = if (partial) tailHeld(s, text) else 0;
        return text[0 .. text.len - scan.held];
    }

    /// Suffix bytes a stream must hold: the longest tail that could still grow into a stop.
    fn tailHeld(s: Stops, text: []const u8) usize {
        if (text.len == 0) return 0;
        const last = text[text.len - 1];
        var held: usize = 0;
        for (s.strings) |stop| {
            var size = @min(stop.len -| 1, text.len);
            while (size > held) : (size -= 1) {
                if (stop[size - 1] != last or !std.mem.endsWith(u8, text, stop[0..size])) continue;
                held = size;
                break;
            }
        }
        return held;
    }

    fn tailVisible(s: Stops, text: []const u8, partial: bool) []const u8 {
        if (!partial) return text;
        return text[0 .. text.len - tailHeld(s, text)];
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

    /// Tokens the engine's stop check decodes: the longest stop's bytes plus 8, as a token may carry one byte.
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

test "resumed stops agree with fresh scans across every chunk boundary" {
    const cases: []const struct { text: []const u8, stops: []const []const u8 } = &.{
        .{ .text = "words aba-ababa then a", .stops = &.{ "ababa", "ba", "a much longer stop" } },
        .{ .text = "first a and then stop", .stops = &.{ "stop", "a", "a and then" } },
        .{ .text = "words 日本語 tail", .stops = &.{ "日本語", "語", "elsewhere" } },
        .{ .text = "plain text with a partial endST", .stops = &.{ "STOP", "STILL", "other" } },
        .{ .text = "before empty stop", .stops = &.{ "", "stop" } },
        .{ .text = "no stops requested", .stops = &.{} },
    };
    for (cases) |c| {
        const stops: Stops = .{ .strings = c.stops };
        for (0..c.text.len + 1) |cut| {
            var scan: Stops.Scan = .{};
            try std.testing.expectEqualStrings(stops.visible(c.text[0..cut], true), stops.visibleScan(c.text[0..cut], true, &scan));
            for (cut..c.text.len + 1) |end| {
                const text = c.text[0..end];
                try std.testing.expectEqualStrings(stops.visible(text, true), stops.visibleScan(text, true, &scan));
                try std.testing.expectEqualStrings(stops.visible(text, false), stops.visibleScan(text, false, &scan));
            }
        }
    }
}

test "a resuming scan tracks and re-searches its held-back suffix" {
    const stops: Stops = .{ .strings = &.{"END OF ANSWER"} };
    var scan: Stops.Scan = .{};
    // "END" at the tail is a proper prefix of the stop: three bytes held
    _ = stops.visibleScan("reply END", true, &scan);
    try std.testing.expectEqual(@as(usize, 3), scan.held);
    // the held prefix grows with the text
    _ = stops.visibleScan("reply END OF", true, &scan);
    try std.testing.expectEqual(@as(usize, 6), scan.held);
    // a stop completing across the held boundary is found at its true position
    const full = "reply END OF ANSWER and the rest";
    try std.testing.expectEqualStrings("reply ", stops.visibleScan(full, true, &scan));
    try std.testing.expectEqual(@as(?usize, 6), scan.at);

    // every streamed split agrees with a fresh scan — overlapping held prefixes included
    const stops2: Stops = .{ .strings = &.{ "HALT NOW", "HALT" } };
    const reply = "prose HALT and HALT NOW together";
    var scan2: Stops.Scan = .{};
    for (0..reply.len + 1) |n| {
        const text = reply[0..n];
        try std.testing.expectEqualStrings(stops2.visible(text, true), stops2.visibleScan(text, true, &scan2));
    }
    // with partial=false nothing is held
    var scan3: Stops.Scan = .{};
    _ = stops.visibleScan("reply END", false, &scan3);
    try std.testing.expectEqual(@as(usize, 0), scan3.held);
}
