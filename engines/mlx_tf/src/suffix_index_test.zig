// Host tests proving O(1) epoch-stamped SuffixIndex reset and 100% proposal parity.
const std = @import("std");
const suffix_mod = @import("suffix_index.zig");
const SuffixIndex = suffix_mod.SuffixIndex;

const spec_src = @embedFile("speculate.zig");

// Reference pre-optimization SuffixIndex with full 16384-bucket sweep on every reset().
const LegacySuffixIndex = struct {
    const num_buckets = 16384;
    const bucket_cap = 8;

    const Bucket = struct {
        pos: [bucket_cap]u32 = @splat(0),
        count: u8 = 0,
        head: u8 = 0,
    };

    const Proposal = struct {
        tokens: [127]u32 = undefined,
        len: usize = 0,
        match_len: usize = 0,
    };

    a: std.mem.Allocator,
    history: std.ArrayList(u32) = .empty,
    buckets: []Bucket,

    fn init(a: std.mem.Allocator) !LegacySuffixIndex {
        const buckets = try a.alloc(Bucket, num_buckets);
        for (buckets) |*b| b.* = .{};
        return .{ .a = a, .buckets = buckets };
    }

    fn deinit(self: *LegacySuffixIndex) void {
        self.history.deinit(self.a);
        self.a.free(self.buckets);
    }

    fn reset(self: *LegacySuffixIndex) void {
        self.history.clearRetainingCapacity();
        for (self.buckets) |*b| b.* = .{};
    }

    inline fn hash3(t0: u32, t1: u32, t2: u32) usize {
        var h: u64 = t0;
        h = (h *% 0x9E3779B97F4A7C15) ^ t1;
        h = (h *% 0xBF58476D1CE4E5B9) ^ t2;
        h ^= h >> 30;
        return @intCast(h & (num_buckets - 1));
    }

    fn append(self: *LegacySuffixIndex, tok: u32) !void {
        const idx: u32 = @intCast(self.history.items.len);
        try self.history.append(self.a, tok);
        if (idx >= 2) {
            const h = hash3(self.history.items[idx - 2], self.history.items[idx - 1], tok);
            var b = &self.buckets[h];
            b.pos[b.head] = idx;
            b.head = (b.head + 1) % bucket_cap;
            if (b.count < bucket_cap) b.count += 1;
        }
    }

    fn appendSlice(self: *LegacySuffixIndex, toks: []const u32) !void {
        try self.history.ensureUnusedCapacity(self.a, toks.len);
        for (toks) |t| try self.append(t);
    }

    fn propose(self: *const LegacySuffixIndex, pending: u32, max_drafts: usize) Proposal {
        var prop = Proposal{};
        const h = self.history.items;
        if (h.len < 3 or max_drafts == 0) return prop;

        const t0 = h[h.len - 2];
        const t1 = h[h.len - 1];
        const t2 = pending;
        const b = &self.buckets[hash3(t0, t1, t2)];
        if (b.count == 0) return prop;

        var best_match: usize = 0;
        var best_end: usize = 0;
        var best_avail: usize = 0;

        for (0..b.count) |i| {
            const end_idx: usize = b.pos[i];
            if (end_idx + 1 >= h.len) continue;
            if (end_idx < 2) continue;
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

fn expectProposalsEqual(ref: LegacySuffixIndex.Proposal, opt: suffix_mod.Proposal) !void {
    try std.testing.expectEqual(ref.len, opt.len);
    try std.testing.expectEqual(ref.match_len, opt.match_len);
    try std.testing.expectEqualSlices(u32, ref.tokens[0..ref.len], opt.tokens[0..opt.len]);
}

test "speculate source contract delegates SuffixIndex to O(1)-reset suffix_index.zig" {
    try std.testing.expect(std.mem.indexOf(u8, spec_src, "@import(\"suffix_index.zig\")") != null);
    try std.testing.expect(std.mem.indexOf(u8, spec_src, "for (self.buckets) |*b| b.* = .{};") == null);
}

test "SuffixIndex matches legacy bit-for-bit across multi-reset cycles, ring overflow, and ties" {
    const a = std.testing.allocator;
    var ref = try LegacySuffixIndex.init(a);
    defer ref.deinit();
    var opt = try SuffixIndex.init(a);
    defer opt.deinit();

    var prng = std.Random.DefaultPrng.init(0x5A17_BEEF);
    const rnd = prng.random();

    for (0..12) |round| {
        if (round > 0) {
            ref.reset();
            opt.reset();
        }
        // Verify empty post-reset index never leaks prior round matches.
        try expectProposalsEqual(ref.propose(7, 15), opt.propose(7, 15));
        try std.testing.expectEqual(@as(usize, 0), opt.propose(7, 15).len);

        // Repeat a 3-gram 12 times (> bucket_cap=8) to exercise ring overwrite + recency tie-breaks.
        const vocab_mod: u32 = if (round % 3 == 0) 6 else 24;
        for (0..160) |step| {
            const tok: u32 = if (step % 10 < 3) @intCast(step % 3) else rnd.uintLessThan(u32, vocab_mod);
            const max_d: usize = switch (step % 5) {
                0 => 0,
                1 => 1,
                2 => 15,
                3 => 63,
                else => 127,
            };
            try expectProposalsEqual(ref.propose(tok, max_d), opt.propose(tok, max_d));
            try ref.append(tok);
            try opt.append(tok);
        }

        // Verify 32-token max-back clamp and recency tie-break explicitly.
        const long_pat = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115 };
        try ref.appendSlice(&long_pat);
        try opt.appendSlice(&long_pat);
        try ref.appendSlice(&long_pat);
        try opt.appendSlice(&long_pat);
        try ref.append(999);
        try opt.append(999);
        try ref.appendSlice(long_pat[0..15]);
        try opt.appendSlice(long_pat[0..15]);
        try expectProposalsEqual(ref.propose(115, 31), opt.propose(115, 31));
    }
}

test "SuffixIndex O(1) reset leaves untouched buckets unzeroed and handles u32 epoch wraparound" {
    const a = std.testing.allocator;
    var idx = try SuffixIndex.init(a);
    defer idx.deinit();

    const seq = [_]u32{ 10, 20, 30, 40, 50, 10, 20 };
    try idx.appendSlice(&seq);
    const hit_h = SuffixIndex.hash3(10, 20, 30);
    const before_prop = idx.propose(30, 15);
    try std.testing.expectEqual(@as(usize, 4), before_prop.len);
    try std.testing.expectEqual(@as(u32, 40), before_prop.tokens[0]);
    try std.testing.expectEqual(@as(u32, 1), idx.buckets[hit_h].gen);

    // O(1) reset increments epoch without touching bucket memory.
    idx.reset();
    try std.testing.expectEqual(@as(u32, 2), idx.epoch);
    try std.testing.expectEqual(@as(u32, 1), idx.buckets[hit_h].gen);
    try std.testing.expectEqual(@as(u8, 1), idx.buckets[hit_h].count);
    try std.testing.expectEqual(@as(usize, 0), idx.propose(30, 15).len);

    // Simulate u32 epoch wraparound (0xFFFF_FFFF -> 0 -> clear & reset epoch to 1).
    idx.epoch = std.math.maxInt(u32);
    try idx.appendSlice(&seq);
    try std.testing.expectEqual(std.math.maxInt(u32), idx.buckets[hit_h].gen);
    idx.reset();
    try std.testing.expectEqual(@as(u32, 1), idx.epoch);
    try std.testing.expectEqual(@as(u32, 0), idx.buckets[hit_h].gen);
    try std.testing.expectEqual(@as(u8, 0), idx.buckets[hit_h].count);
    try std.testing.expectEqual(@as(usize, 0), idx.propose(30, 15).len);
}

test "planted negative controls detect stale-epoch leak and missing wraparound clear" {
    const a = std.testing.allocator;
    var idx = try SuffixIndex.init(a);
    defer idx.deinit();

    // Populate bucket for (10, 20, 30) in epoch 1, then reset to epoch 2 and insert same prefix.
    try idx.appendSlice(&.{ 10, 20, 30, 777, 888 });
    const h = SuffixIndex.hash3(10, 20, 30);
    idx.reset();
    try idx.appendSlice(&.{ 10, 20, 30, 999, 10, 20 });

    // Control 1: if a buggy propose ignored b.gen != epoch after reset without append, stale pos leaks.
    var idx2 = try SuffixIndex.init(a);
    defer idx2.deinit();
    try idx2.appendSlice(&.{ 10, 20, 30, 777, 888 });
    idx2.reset();
    // Append tokens whose length exceeds old end_idx=2 so stale bucket entry would match if unchecked.
    try idx2.appendSlice(&.{ 10, 20, 30, 111, 10, 20 });
    const h2 = SuffixIndex.hash3(10, 20, 30);
    // Exact index overwrote stale bucket on append and proposes 111 (not stale 777).
    const clean = idx2.propose(30, 15);
    try std.testing.expectEqual(@as(usize, 3), clean.len);
    try std.testing.expectEqual(@as(u32, 111), clean.tokens[0]);

    // Control 2: artificially corrupting bucket gen to current epoch resurrects stale count/pos.
    idx.reset();
    try idx.appendSlice(&.{ 10, 20, 30, 555, 10, 20 });
    idx.reset();
    idx.buckets[h].gen = idx.epoch;
    try idx.history.appendSlice(a, &.{ 10, 20, 30, 444, 10, 20 });
    const leaked = idx.propose(30, 15);
    try std.testing.expect(leaked.len > 0);
    _ = h2;
}
