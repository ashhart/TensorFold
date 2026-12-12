const std = @import("std");

pub const Match = struct { tokens: []const u32, matched: usize };

pub const Replay = struct {
    width: usize = 8,
    checked: u64 = 0,
    kept: u64 = 0,
    misses: u8 = 0,

    pub fn observe(self: *Replay, count: usize, kept: usize) void {
        self.checked += count;
        self.kept += kept;
        self.misses = if (kept == 0) self.misses +| 1 else 0;
        self.width = if (count == kept) @min(32, self.width * 2) else @max(2, kept + 1);
    }

    pub fn propose(self: Replay, prior: []const u32, emitted: []const u32, tail: []const u32, limit: usize) ?Match {
        if (self.misses >= 3 or prior.len < 3 or limit < 2) return null;
        const n = emitted.len + tail.len;
        if (n == 0 or n > prior.len + 256) return null;
        const lo = @max(1, n -| 256);
        const hi = @min(prior.len - 2, n + 256);
        if (lo > hi) return null;
        const need = @min(4, n);
        var best: usize = 0;
        var pos: usize = 0;
        var ambiguous = false;
        for (lo..hi + 1) |end| {
            if (end < need or (n < 4 and n != end)) continue;
            var match: usize = 0;
            while (match < @min(n, end, 32)) : (match += 1) {
                const i = n - 1 - match;
                const token = if (i < emitted.len) emitted[i] else tail[i - emitted.len];
                if (prior[end - 1 - match] != token) break;
            }
            if (match < need or match < best) continue;
            if (match == best) {
                ambiguous = true;
                continue;
            }
            best = match;
            pos = end;
            ambiguous = false;
            if (best == @min(n, 32) and pos == n) break;
        }
        if (best == 0 or ambiguous) return null;
        return .{ .tokens = prior[pos..][0..@min(self.width, limit, prior.len - pos)], .matched = best };
    }
};

test "earlier answer realigns across insertions without committing its query tail" {
    const p = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var r = Replay{};
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, r.propose(&p, &.{}, &.{1}, 2).?.tokens);
    try std.testing.expectEqualSlices(u32, &.{ 7, 8 }, r.propose(&p, &.{ 1, 99, 3, 4, 5 }, &.{6}, 6).?.tokens);
    try std.testing.expect(r.propose(&p, &.{3}, &.{}, 4) == null);
    try std.testing.expect(r.propose(&p, &.{1}, &.{}, 1) == null);
    try std.testing.expect(r.propose(&.{ 1, 2, 3, 4, 7, 7, 1, 2, 3, 4, 8, 8 }, &.{ 5, 1, 2, 3, 4 }, &.{}, 3) == null);
    r.observe(4, 4);
    try std.testing.expectEqual(@as(usize, 16), r.width);
    for (0..3) |_| r.observe(2, 0);
    try std.testing.expect(r.propose(&p, &.{1}, &.{}, 4) == null);
}
