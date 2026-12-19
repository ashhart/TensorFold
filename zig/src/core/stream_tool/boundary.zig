//! Earliest-boundary hold: bytes stay held only while they may still begin an active tag or stop sequence.

const std = @import("std");

/// Longest tag or stop sequence the hold can wait on; longer stops are refused at parser init.
pub const max_pattern = 64;

pub const Hold = struct {
    buf: [max_pattern]u8 = undefined,
    len: usize = 0,

    pub fn bytes(self: *const Hold) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn push(self: *Hold, b: u8) void {
        std.debug.assert(self.len < max_pattern);
        self.buf[self.len] = b;
        self.len += 1;
    }

    pub fn drop(self: *Hold, n: usize) void {
        std.mem.copyForwards(u8, self.buf[0 .. self.len - n], self.buf[n..self.len]);
        self.len -= n;
    }
};

pub const Verdict = union(enum) {
    /// The first held byte cannot begin any active pattern, so it is ordinary content.
    content,
    /// A pattern starting at the first held byte is still possible: wait for more input.
    wait,
    /// The pattern at this slot starts at the first held byte and is complete.
    fire: usize,
};

/// Earliest start wins; at one start the first pattern to complete fires, before any longer one still alive.
pub fn decide(held: []const u8, patterns: []const []const u8, work: *u64) Verdict {
    var alive = false;
    var best: ?usize = null;
    for (patterns, 0..) |p, i| {
        const n = @min(p.len, held.len);
        work.* += n + 1;
        if (!std.mem.eql(u8, p[0..n], held[0..n])) continue;
        if (n < p.len) {
            alive = true;
        } else if (best == null or p.len < patterns[best.?].len) {
            best = i;
        }
    }
    if (best) |i| return .{ .fire = i };
    return if (alive) .wait else .content;
}

test "decide waits on a live prefix, fires the shortest complete pattern, and releases dead bytes" {
    var work: u64 = 0;
    const pats = [_][]const u8{ "<tool_call>", "<to", "abc" };
    try std.testing.expectEqual(Verdict.wait, decide("<t", &pats, &work));
    try std.testing.expectEqual(Verdict{ .fire = 1 }, decide("<to", &pats, &work));
    try std.testing.expectEqual(Verdict.content, decide("x", &pats, &work));
    try std.testing.expectEqual(Verdict.content, decide("<x", &pats, &work));
    try std.testing.expectEqual(Verdict{ .fire = 2 }, decide("abcd", &pats, &work));
    const nested = [_][]const u8{ "<tool", "<to", "<t" };
    try std.testing.expectEqual(Verdict{ .fire = 2 }, decide("<to", &nested, &work));
    try std.testing.expect(work > 0);
}

test "hold drops from the front and keeps order" {
    var h: Hold = .{};
    for ("abcd") |b| h.push(b);
    h.drop(1);
    try std.testing.expectEqualStrings("bcd", h.bytes());
    h.drop(3);
    try std.testing.expectEqual(@as(usize, 0), h.len);
}
