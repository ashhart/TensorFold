//! O(1) epoch-stamped 3-gram suffix matcher for lossless copy-lookahead speculation.
const std = @import("std");

pub const Proposal = struct {
    tokens: [127]u32 = @splat(0),
    len: usize = 0,
    match_len: usize = 0,
};

pub const SuffixIndex = struct {
    pub const num_buckets = 16384;
    pub const bucket_cap = 8;

    const Bucket = struct {
        pos: [bucket_cap]u32 = @splat(0),
        epoch: u32 = 0,
        count: u8 = 0,
        head: u8 = 0,
    };

    a: std.mem.Allocator,
    history: std.ArrayList(u32) = .empty,
    buckets: []Bucket,
    epoch: u32 = 1,

    pub fn init(a: std.mem.Allocator) !SuffixIndex {
        const buckets = try a.alloc(Bucket, num_buckets);
        @memset(buckets, .{});
        return .{ .a = a, .buckets = buckets, .epoch = 1 };
    }

    pub fn deinit(self: *SuffixIndex) void {
        self.history.deinit(self.a);
        self.a.free(self.buckets);
    }

    pub fn reset(self: *SuffixIndex) void {
        self.history.clearRetainingCapacity();
        self.epoch +%= 1;
        if (self.epoch == 0) {
            self.epoch = 1;
            @memset(self.buckets, .{});
        }
    }

    inline fn hash3(t0: u32, t1: u32, t2: u32) usize {
        var h: u64 = t0;
        h = (h *% 0x9E3779B97F4A7C15) ^ t1;
        h = (h *% 0xBF58476D1CE4E5B9) ^ t2;
        h ^= h >> 30;
        return @intCast(h & (num_buckets - 1));
    }

    pub fn append(self: *SuffixIndex, tok: u32) !void {
        const idx: u32 = @intCast(self.history.items.len);
        try self.history.append(self.a, tok);
        if (idx >= 2) {
            const h = hash3(self.history.items[idx - 2], self.history.items[idx - 1], tok);
            const b = &self.buckets[h];
            if (b.epoch != self.epoch) {
                b.epoch = self.epoch;
                b.count = 0;
                b.head = 0;
            }
            b.pos[b.head] = idx;
            b.head = (b.head + 1) % bucket_cap;
            if (b.count < bucket_cap) b.count += 1;
        }
    }

    pub fn appendSlice(self: *SuffixIndex, toks: []const u32) !void {
        try self.history.ensureUnusedCapacity(self.a, toks.len);
        for (toks) |t| try self.append(t);
    }

    pub fn propose(self: *const SuffixIndex, pending: u32, max_drafts: usize) Proposal {
        var prop = Proposal{};
        const h = self.history.items;
        if (h.len < 3 or max_drafts == 0) return prop;

        const t0 = h[h.len - 2];
        const t1 = h[h.len - 1];
        const t2 = pending;
        const b = &self.buckets[hash3(t0, t1, t2)];
        if (b.epoch != self.epoch or b.count == 0) return prop;

        var best_match: usize = 0;
        var best_end: usize = 0;
        var best_avail: usize = 0;

        for (0..b.count) |i| {
            const end_idx: usize = b.pos[i];
            if (end_idx + 1 >= h.len or end_idx < 2) continue;
            if (h[end_idx] != t2 or h[end_idx - 1] != t1 or h[end_idx - 2] != t0) continue;

            var mlen: usize = 3;
            const max_back = @min(end_idx - 2, h.len - 2);
            while (mlen < 32 and mlen - 3 < max_back) {
                if (h[end_idx - mlen] != h[h.len - mlen]) break;
                mlen += 1;
            }
            const avail = h.len - (end_idx + 1);
            if (mlen > best_match or (mlen == best_match and end_idx > best_end)) {
                best_match = mlen;
                best_end = end_idx;
                best_avail = avail;
            }
        }

        if (best_match < 3 or best_avail == 0) return prop;
        const take = @min(@min(max_drafts, best_avail), prop.tokens.len);
        @memcpy(prop.tokens[0..take], h[best_end + 1 ..][0..take]);
        prop.len = take;
        prop.match_len = best_match;
        return prop;
    }
};

test "suffix index O(1) epoch reset isolates requests and handles u32 wraparound" {
    const a = std.testing.allocator;
    var sx = try SuffixIndex.init(a);
    defer sx.deinit();

    try sx.appendSlice(&.{ 10, 20, 30, 40, 50, 60, 10, 20 });
    const p1 = sx.propose(30, 3);
    try std.testing.expectEqual(@as(usize, 3), p1.len);
    try std.testing.expectEqualSlices(u32, &.{ 40, 50, 60 }, p1.tokens[0..p1.len]);

    // Reset bumps epoch without zeroing the 16384 buckets, hiding stale entries.
    const h = SuffixIndex.hash3(10, 20, 30);
    const old_epoch = sx.buckets[h].epoch;
    sx.reset();
    try std.testing.expectEqual(old_epoch, sx.buckets[h].epoch);
    try std.testing.expectEqual(@as(u32, 2), sx.epoch);

    try sx.appendSlice(&.{ 10, 20, 99, 10, 20 });
    const p2 = sx.propose(30, 3);
    try std.testing.expectEqual(@as(usize, 0), p2.len);

    // Force u32 epoch wraparound: buckets must be zeroed and epoch restarted at 1.
    sx.epoch = std.math.maxInt(u32);
    try sx.appendSlice(&.{ 1, 2, 3, 4, 5, 1, 2 });
    const h2 = SuffixIndex.hash3(1, 2, 3);
    try std.testing.expectEqual(std.math.maxInt(u32), sx.buckets[h2].epoch);
    sx.reset();
    try std.testing.expectEqual(@as(u32, 1), sx.epoch);
    try std.testing.expectEqual(@as(u32, 0), sx.buckets[h2].epoch);
    try std.testing.expectEqual(@as(u8, 0), sx.buckets[h2].count);
}

test "suffix index epoch reset matches naive full-sweep parity across 64 randomized rounds" {
    const a = std.testing.allocator;
    var fast = try SuffixIndex.init(a);
    defer fast.deinit();
    var ref = try SuffixIndex.init(a);
    defer ref.deinit();

    var prng = std.Random.DefaultPrng.init(0x5EED_CAFE_BEEF_1234);
    const rng = prng.random();
    var seq: [48]u32 = undefined;

    for (0..64) |_| {
        fast.reset();
        ref.history.clearRetainingCapacity();
        @memset(ref.buckets, .{});
        ref.epoch = 1;

        const len = 6 + rng.uintLessThan(usize, 42);
        for (0..len) |i| seq[i] = rng.uintLessThan(u32, 6);
        try fast.appendSlice(seq[0..len]);
        try ref.appendSlice(seq[0..len]);

        for (0..6) |pend| {
            const pf = fast.propose(@intCast(pend), 8);
            const pr = ref.propose(@intCast(pend), 8);
            try std.testing.expectEqual(pr.len, pf.len);
            try std.testing.expectEqual(pr.match_len, pf.match_len);
            try std.testing.expectEqualSlices(u32, pr.tokens[0..pr.len], pf.tokens[0..pf.len]);
        }
    }
}
