//! O(1)-reset epoch-stamped 3-gram suffix index for lossless speculative copy lookahead.
const std = @import("std");

pub const Proposal = struct {
    tokens: [127]u32 = undefined,
    len: usize = 0,
    match_len: usize = 0,
};

/// Fast O(1) 3-gram hash index storing up to 8 most-recent occurrences per bucket with O(1) reset.
pub const SuffixIndex = struct {
    pub const num_buckets = 16384;
    pub const bucket_cap = 8;

    pub const Bucket = struct {
        pos: [bucket_cap]u32 = @splat(0),
        gen: u32 = 0,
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
            @memset(self.buckets, .{});
            self.epoch = 1;
        }
    }

    pub inline fn hash3(t0: u32, t1: u32, t2: u32) usize {
        var h: u64 = t0;
        h = (h *% 0x9E3779B97F4A7C15) ^ t1;
        h = (h *% 0xBF58476D1CE4E5B9) ^ t2;
        h ^= h >> 30;
        return @intCast(h & (num_buckets - 1));
    }

    pub fn append(self: *SuffixIndex, tok: u32) !void {
        if (self.history.items.len >= std.math.maxInt(u32)) return error.OutOfMemory;
        const idx: u32 = @intCast(self.history.items.len);
        try self.history.append(self.a, tok);
        if (idx >= 2) {
            const h = hash3(self.history.items[idx - 2], self.history.items[idx - 1], tok);
            var b = &self.buckets[h];
            if (b.gen != self.epoch) {
                b.gen = self.epoch;
                b.count = 0;
                b.head = 0;
            }
            b.pos[b.head] = idx;
            b.head = (b.head + 1) & (bucket_cap - 1);
            if (b.count < bucket_cap) b.count += 1;
        }
    }

    pub fn appendSlice(self: *SuffixIndex, toks: []const u32) !void {
        try self.history.ensureUnusedCapacity(self.a, toks.len);
        for (toks) |t| try self.append(t);
    }

    /// Propose up to `max_drafts` continuation tokens after `pending` (which is NOT yet appended to history).
    pub fn propose(self: *const SuffixIndex, pending: u32, max_drafts: usize) Proposal {
        var prop = Proposal{};
        const h = self.history.items;
        if (h.len < 3 or max_drafts == 0) return prop;

        const t0 = h[h.len - 2];
        const t1 = h[h.len - 1];
        const t2 = pending;
        const b = &self.buckets[hash3(t0, t1, t2)];
        if (b.gen != self.epoch or b.count == 0) return prop;

        var best_match: usize = 0;
        var best_end: usize = 0;
        var best_avail: usize = 0;

        for (0..b.count) |i| {
            const end_idx: usize = b.pos[i];
            if (end_idx + 1 >= h.len) continue;
            if (end_idx < 2) continue;
            if (h[end_idx] != t2 or h[end_idx - 1] != t1 or h[end_idx - 2] != t0) continue;

            // Measure exact suffix match length backwards.
            var mlen: usize = 3;
            const max_back = @min(end_idx - 2, h.len - 2);
            while (mlen < 32 and mlen - 3 < max_back) {
                if (h[end_idx - mlen] != h[h.len - mlen]) break;
                mlen += 1;
            }
            const avail = h.len - (end_idx + 1);
            // Prefer longer match; break ties by more recent occurrence.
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
