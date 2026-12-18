//! A stream's own token history for Path B drafts: the longest recent match, its budget priced by past acceptance.
const std = @import("std");

const bins = 4096;
const ring = 8192;
const none = std.math.maxInt(u32);
const Evidence = struct {
    misses: u8 = 0,
    pause: u8 = 0,

    fn accept(self: *Evidence, kept: i64) void {
        if (kept != 0) {
            self.misses = 0;
            self.pause = 0;
            return;
        }
        self.misses +|= 1;
        if (self.misses >= 3) self.pause = @min(16, self.misses *| 2);
    }
};

pub const History = struct {
    heads: [bins]u32 = @splat(none),
    older: [ring]u32 = undefined,
    indexed: usize = 0,
    prompt: usize = 0,
    match: usize = 0,
    lane: usize = 0,
    confidence: [3]Evidence = @splat(.{}),
    out: [63]u32 = undefined,

    fn key(a: u32, b: u32) usize {
        return ((a *% 0x9e3779b9) ^ (b *% 0x85ebca6b)) >> 20;
    }

    fn extend(self: *History, tokens: []const u32) void {
        if (self.indexed > tokens.len) {
            @memset(&self.heads, none);
            self.indexed = 0;
        }
        const first = @max(2, self.indexed, tokens.len -| ring);
        for (first..tokens.len) |i| {
            const h = key(tokens[i - 2], tokens[i - 1]);
            self.older[i % ring] = self.heads[h];
            self.heads[h] = @intCast(i);
        }
        self.indexed = tokens.len;
    }

    pub fn observe(self: *History, proposed: i64, kept: i64) void {
        if (proposed > 0 and self.match > 0) self.confidence[self.lane].accept(kept);
    }

    pub fn predictShared(self: *History, tokens: []const u32, limit: usize) []const u32 {
        const proposal = self.predict(tokens, @min(limit, 15));
        if (proposal.len == 0) return &.{};
        const misses = self.confidence[self.lane].misses;
        const width = sharedWidth(self.match, misses, proposal.len);
        if (width == 0) self.match = 0;
        return proposal[0..width];
    }

    pub fn predict(self: *History, tokens: []const u32, limit: usize) []const u32 {
        self.match = 0;
        const n = tokens.len;
        if (n < 3 or n >= none or limit == 0) return &.{};
        self.extend(tokens);
        var end: usize = self.heads[key(tokens[n - 2], tokens[n - 1])];
        var best: usize = 0;
        var votes: usize = 0;
        var scans: usize = 0;
        while (end >= 2 and end < n and n - end <= ring and scans < 512) : (scans += 1) {
            var count: usize = 0;
            while (count < @min(64, end) and tokens[n - 1 - count] == tokens[end - 1 - count]) count += 1;
            if (count >= 2) {
                if (count > self.match) {
                    best = end;
                    self.match = count;
                    votes = 1;
                } else if (count == self.match and tokens[best] == tokens[end]) votes += 1;
            }
            if (count == 64 or count >= 24 and votes > 1) break;
            end = self.older[end % ring];
        }
        if (self.match < 2) return &.{};
        self.lane = if (self.match >= 7) 2 else if (self.match >= 4) 1 else 0;
        const bucket = &self.confidence[self.lane];
        if (bucket.pause > 0 and self.match < 12) {
            bucket.pause -= 1;
            return &.{};
        }
        const period = n - best;
        const advancing = period <= 7 and best >= self.prompt and best >= 3 * period and extrapolate(tokens, best, period, 1) != null;
        const budget: usize = if (self.match >= 7 or self.match >= period) 63 else if (self.match >= 4) 7 else if (votes > 1 or advancing) 4 else 2;
        const count = @min(limit, self.out.len, budget);
        for (self.out[0..count], 0..) |*v, i| {
            const at = best + i % period;
            v.* = tokens[at];
            if (at >= self.prompt and at >= 3 * period) v.* = extrapolate(tokens, at, period, 1 + i / period) orelse v.*;
        }
        return self.out[0..count];
    }
};

fn extrapolate(ids: []const u32, i: usize, stride: usize, steps: usize) ?u32 {
    const last: i64 = ids[i];
    const delta = last - ids[i - stride];
    if (delta == 0 or @abs(delta) > 8) return null;
    for (2..4) |k| if (last - delta * @as(i64, @intCast(k)) != ids[i - k * stride]) return null;
    const next = last + delta * @as(i64, @intCast(steps));
    if (next < 0 or next >= 248320) return null;
    return @intCast(next);
}

test "a short period can extend past the stored suffix" {
    var h = History{};
    try std.testing.expectEqualSlices(u32, &.{ 7, 8, 7, 8, 7 }, h.predict(&.{ 7, 8, 7, 8 }, 5));
    try std.testing.expectEqualSlices(u32, &.{8}, h.predict(&.{ 7, 8, 7, 8, 7 }, 1));
    try std.testing.expectEqual(@as(usize, 0), h.predict(&.{ 1, 2, 3 }, 4).len);
}

test "successive values require three supporting differences" {
    var h = History{};
    const ids = [_]u32{ 6, 9, 21, 6, 9, 22, 6, 9, 23, 6, 9, 24, 6, 9 };
    try std.testing.expectEqual(@as(u32, 25), h.predict(&ids, 2)[0]);
    try std.testing.expect(extrapolate(&.{ 6, 8, 9, 10 }, 3, 1, 1) == null);
}

test "an older unambiguous source beats frequent recent continuations" {
    var ids: [600]u32 = undefined;
    for (&ids, 0..) |*item, i| item.* = if (i % 3 == 0) @intCast(i) else @intCast(i % 3);
    @memcpy(ids[597..], ids[0..3]);
    var h = History{ .prompt = 597 };
    try std.testing.expectEqualSlices(u32, ids[3..5], h.predict(&ids, 2));
}

test "a proposed cycle advances on each repetition" {
    var h = History{};
    const ids = [_]u32{ 6, 9, 21, 6, 9, 22, 6, 9, 23, 6, 9, 24, 6, 9 };
    try std.testing.expectEqualSlices(u32, &.{ 25, 6, 9, 26 }, h.predict(&ids, 4));
    var from_prompt = History{ .prompt = 12 };
    try std.testing.expectEqual(@as(u32, 24), from_prompt.predict(&ids, 4)[0]);
}

fn sharedWidth(matched: usize, misses: u8, available: usize) usize {
    if (matched < 6 or (misses >= 2 and matched < 12)) return 0;
    const budget: usize = if (matched >= 12) 15 else if (matched >= 8 and misses == 0) 7 else 3;
    return @min(available, budget);
}

test "shared windows decline weak evidence and can return to solo immediately" {
    var h = History{};
    const seq = [_]u32{ 1, 2, 3, 1, 2, 3 };
    try std.testing.expectEqual(0, h.predictShared(&seq, 15).len);
    try std.testing.expectEqual(0, h.match);
    try std.testing.expectEqual(15, h.predict(&seq, 15).len);
    try std.testing.expectEqual(0, sharedWidth(7, 2, 15));
    try std.testing.expectEqual(3, sharedWidth(6, 0, 15));
    try std.testing.expectEqual(7, sharedWidth(9, 0, 15));
    try std.testing.expectEqual(15, sharedWidth(21, 0, 63));
    try std.testing.expectEqual(2, sharedWidth(21, 0, 2));
}
