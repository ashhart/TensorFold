const std = @import("std");

pub const Match = struct { end: usize, count: usize };

pub const Evidence = struct {
    ends: [16]usize = undefined,
    len: usize = 0,

    pub fn add(self: *Evidence, end: usize) void {
        if (self.len == self.ends.len) return;
        self.ends[self.len] = end;
        self.len += 1;
    }

    pub fn choose(self: *const Evidence, history: []const u32, room: usize) ?Match {
        if (self.len < 3 or room < 2) return null;
        const need = @max(3, (self.len * 3 + 3) / 4);
        const cap = @min(room, 8);
        var winner: ?Match = null;
        for (self.ends[0..self.len]) |end| {
            const candidate = history[end..][0..@min(history.len - end, cap)];
            if (candidate.len < 2) continue;
            var support: [8]usize = @splat(0);
            for (self.ends[0..self.len]) |other| {
                const available = history[other..];
                for (candidate[0..@min(candidate.len, available.len)], 0..) |token, i| {
                    if (available[i] != token) break;
                    support[i] += 1;
                }
            }
            var count = candidate.len;
            while (count > 1 and support[count - 1] < need) count -= 1;
            if (count < 2 or (winner != null and winner.?.count >= count)) continue;
            winner = .{ .end = end, .count = count };
            if (count == cap) break;
        }
        return winner;
    }
};

test "suffix vote: recent minority, divergent tails, short rows and bounded evidence" {
    var votes = Evidence{};
    for ([_]usize{ 9, 6, 3, 0 }) |end| votes.add(end);
    const history = [_]u32{ 4, 5, 1, 4, 5, 2, 4, 5, 3, 6, 7, 8 };
    const picked = votes.choose(&history, 8).?;
    try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, history[picked.end..][0..picked.count]);
    try std.testing.expect(votes.choose(&history, 1) == null);
    votes.add(11);
    try std.testing.expect(votes.choose(&history, 2) == null);
    for (0..40) |_| votes.add(0);
    try std.testing.expectEqual(@as(usize, 16), votes.len);
}
