//! The prefix cache's metadata: token hashes and the LRU slot index, testable without a GPU.
const std = @import("std");

pub const CacheStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    saves: u64 = 0,
    evictions: u64 = 0,
    saved_tokens_total: u64 = 0,
};

pub const HashPair = struct {
    fnv: u64,
    wy: u64,

    pub fn eql(a: HashPair, b: HashPair) bool {
        return a.fnv == b.fnv and a.wy == b.wy;
    }
};

pub fn fnv1aTokens(tokens: []const u32) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (tokens) |tok| {
        const bytes = std.mem.asBytes(&tok);
        for (bytes) |b| {
            h ^= @as(u64, b);
            h *%= 0x100000001b3;
        }
    }
    return h;
}

pub fn wyhashTokens(tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(0x9E3779B97F4A7C15, std.mem.sliceAsBytes(tokens));
}

pub fn hashTokenPrefix(tokens: []const u32) HashPair {
    return .{
        .fnv = fnv1aTokens(tokens),
        .wy = wyhashTokens(tokens),
    };
}

pub const IndexMatch = struct {
    slot_idx: usize,
    matched_len: u32,
    exact_slot: bool,
};

pub const PrefixSlotMeta = struct {
    valid: bool = false,
    has_recurrent: bool = false,
    last_used_tick: u64 = 0,
    hash: HashPair = .{ .fnv = 0, .wy = 0 },
    kv_len: u32 = 0,
    next_tok: u32 = 0,
    has_next_tok: bool = false,
    tokens: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *PrefixSlotMeta, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
    }

    pub fn clear(self: *PrefixSlotMeta) void {
        self.valid = false;
        self.has_recurrent = false;
        self.kv_len = 0;
        self.next_tok = 0;
        self.has_next_tok = false;
        self.tokens.clearRetainingCapacity();
    }
};

// Pure metadata LRU index so matching and eviction logic is testable without a GPU.
pub const PrefixIndex = struct {
    a: std.mem.Allocator,
    slots: []PrefixSlotMeta,
    clock: u64 = 0,
    stats: CacheStats = .{},

    pub fn init(a: std.mem.Allocator, max_slots: usize) !PrefixIndex {
        const cap = @max(@as(usize, 1), max_slots);
        const slots = try a.alloc(PrefixSlotMeta, cap);
        for (slots) |*s| s.* = .{};
        return .{ .a = a, .slots = slots };
    }

    pub fn deinit(self: *PrefixIndex) void {
        for (self.slots) |*s| s.deinit(self.a);
        self.a.free(self.slots);
    }

    pub fn clear(self: *PrefixIndex) void {
        for (self.slots) |*s| s.clear();
    }

    /// Drops a slot from matching before its saved state is overwritten; a save that then fails leaves it empty.
    pub fn invalidate(self: *PrefixIndex, slot_idx: usize) void {
        self.slots[slot_idx].clear();
    }

    pub fn selectSlotForSave(self: *PrefixIndex, tokens: []const u32, hash: HashPair) usize {
        for (self.slots, 0..) |*s, i| {
            if (s.valid and s.kv_len == tokens.len and s.hash.eql(hash) and std.mem.eql(u32, s.tokens.items, tokens)) {
                return i;
            }
        }
        for (self.slots, 0..) |*s, i| {
            if (!s.valid) return i;
        }
        var victim: usize = 0;
        var oldest: u64 = self.slots[0].last_used_tick;
        for (self.slots[1..], 1..) |*s, i| {
            if (s.last_used_tick < oldest) {
                oldest = s.last_used_tick;
                victim = i;
            }
        }
        self.stats.evictions += 1;
        return victim;
    }

    pub fn commitMeta(
        self: *PrefixIndex,
        slot_idx: usize,
        tokens: []const u32,
        hash: HashPair,
        has_recurrent: bool,
        next_tok: ?u32,
    ) !void {
        const s = &self.slots[slot_idx];
        s.clear(); // invalid until the copy below lands: a failed append must not leave old kv_len over empty tokens
        try s.tokens.appendSlice(self.a, tokens);
        self.clock += 1;
        s.valid = true;
        s.has_recurrent = has_recurrent;
        s.last_used_tick = self.clock;
        s.hash = hash;
        s.kv_len = @intCast(tokens.len);
        if (next_tok) |nt| {
            s.next_tok = nt;
            s.has_next_tok = true;
        } else {
            s.next_tok = 0;
            s.has_next_tok = false;
        }
        self.stats.saves += 1;
    }

    pub fn findLongest(self: *PrefixIndex, tokens: []const u32, allow_exact: bool, allow_partial_kv: bool) ?IndexMatch {
        if (tokens.len == 0) return null;
        const max_usable: usize = if (!allow_exact) tokens.len - 1 else tokens.len;
        if (max_usable == 0) return null;

        var best: ?IndexMatch = null;
        for (self.slots, 0..) |*s, i| {
            if (!s.valid or s.kv_len == 0) continue;
            const slen: usize = s.kv_len;
            if (slen <= max_usable) {
                const sub = tokens[0..slen];
                const servable = slen < tokens.len or s.has_next_tok; // else no suffix is left to prefill
                if (servable and fnv1aTokens(sub) == s.hash.fnv and wyhashTokens(sub) == s.hash.wy and std.mem.eql(u32, sub, s.tokens.items[0..slen])) {
                    if (best == null or s.kv_len > best.?.matched_len or (s.kv_len == best.?.matched_len and !best.?.exact_slot)) {
                        best = .{ .slot_idx = i, .matched_len = s.kv_len, .exact_slot = true };
                    }
                    continue;
                }
            }
            if (allow_partial_kv and !s.has_recurrent) {
                var lcp: usize = 0;
                const lim = @min(tokens.len - 1, slen);
                while (lcp < lim and tokens[lcp] == s.tokens.items[lcp]) : (lcp += 1) {}
                if (lcp > 0 and (best == null or lcp > best.?.matched_len)) {
                    best = .{ .slot_idx = i, .matched_len = @intCast(lcp), .exact_slot = (lcp == slen) };
                }
            }
        }
        if (best) |m| {
            self.clock += 1;
            self.slots[m.slot_idx].last_used_tick = self.clock;
            self.stats.hits += 1;
            self.stats.saved_tokens_total += m.matched_len;
        } else {
            self.stats.misses += 1;
        }
        return best;
    }
};

test "prefix index fnv1a wyhash lru eviction and longest match" {
    const a = std.testing.allocator;
    var idx = try PrefixIndex.init(a, 4);
    defer idx.deinit();

    const p1 = [_]u32{ 1, 2, 3, 4 };
    const p2 = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
    const p3 = [_]u32{ 10, 20, 30 };
    const p4 = [_]u32{ 40, 50, 60 };
    const p5 = [_]u32{ 70, 80, 90 };

    const s1 = idx.selectSlotForSave(&p1, hashTokenPrefix(&p1));
    try idx.commitMeta(s1, &p1, hashTokenPrefix(&p1), true, 99);
    const s2 = idx.selectSlotForSave(&p2, hashTokenPrefix(&p2));
    try idx.commitMeta(s2, &p2, hashTokenPrefix(&p2), true, 100);
    const s3 = idx.selectSlotForSave(&p3, hashTokenPrefix(&p3));
    try idx.commitMeta(s3, &p3, hashTokenPrefix(&p3), false, 101);
    const s4 = idx.selectSlotForSave(&p4, hashTokenPrefix(&p4));
    try idx.commitMeta(s4, &p4, hashTokenPrefix(&p4), false, 102);

    // Query matching both p1 and p2 must select longest prefix p2.
    const q = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const hit = idx.findLongest(&q, false, false).?;
    try std.testing.expectEqual(@as(u32, 7), hit.matched_len);
    try std.testing.expectEqual(s2, hit.slot_idx);

    // Touch p1 so p3 becomes LRU victim.
    const hit1 = idx.findLongest(&p1, true, false).?;
    try std.testing.expectEqual(@as(u32, 4), hit1.matched_len);

    // Inserting p5 must evict p3 (oldest unused).
    const s5 = idx.selectSlotForSave(&p5, hashTokenPrefix(&p5));
    try std.testing.expectEqual(s3, s5);
    try idx.commitMeta(s5, &p5, hashTokenPrefix(&p5), false, 103);
    try std.testing.expectEqual(@as(u64, 1), idx.stats.evictions);

    // Pure attention slot p4 allows partial LCP reuse.
    const q_part = [_]u32{ 40, 50, 999 };
    const hit_part = idx.findLongest(&q_part, false, true).?;
    try std.testing.expectEqual(@as(u32, 2), hit_part.matched_len);
    try std.testing.expect(!hit_part.exact_slot);
}

test "prefix index: a slot whose save fails is not offered for reuse" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var idx = try PrefixIndex.init(failing.allocator(), 1);
    defer idx.deinit();
    const old = [_]u32{ 1, 2, 3 };
    var longer: [40]u32 = undefined; // past the slot's first capacity, so the append must allocate
    for (&longer, 0..) |*t, i| t.* = @intCast(i + 7);
    try idx.commitMeta(0, &old, hashTokenPrefix(&old), false, 4);
    failing.fail_index = failing.alloc_index;
    failing.resize_fail_index = failing.resize_index;
    try std.testing.expectError(error.OutOfMemory, idx.commitMeta(0, &longer, hashTokenPrefix(&longer), false, 24));
    try std.testing.expect(!idx.slots[0].valid);
    const query = [_]u32{ 1, 2, 3, 5 };
    try std.testing.expectEqual(@as(?IndexMatch, null), idx.findLongest(&query, false, true));
    try std.testing.expectEqual(@as(?IndexMatch, null), idx.findLongest(&old, true, false));
    try idx.commitMeta(0, &old, hashTokenPrefix(&old), false, 4);
    try std.testing.expectEqual(@as(u32, 3), idx.findLongest(&query, false, false).?.matched_len);
}

test "prefix index: invalidate drops a slot before its buffers are rewritten" {
    var idx = try PrefixIndex.init(std.testing.allocator, 2);
    defer idx.deinit();
    const p = [_]u32{ 5, 6, 7 };
    const slot = idx.selectSlotForSave(&p, hashTokenPrefix(&p));
    try idx.commitMeta(slot, &p, hashTokenPrefix(&p), true, 8);
    try std.testing.expectEqual(slot, idx.selectSlotForSave(&p, hashTokenPrefix(&p)));
    idx.invalidate(slot);
    try std.testing.expectEqual(@as(?IndexMatch, null), idx.findLongest(&p, true, false));
    try std.testing.expect(idx.selectSlotForSave(&p, hashTokenPrefix(&p)) == slot);
}

test "prefix index: partial KV match leaves a suffix token and never shadows exact hits" {
    var idx = try PrefixIndex.init(std.testing.allocator, 2);
    defer idx.deinit();

    const long = [_]u32{ 1, 2, 3, 4, 5 };
    const short = [_]u32{ 1, 2, 3 };
    const single = [_]u32{1};
    const ext = [_]u32{ 1, 2, 3, 9 };

    try idx.commitMeta(0, &long, hashTokenPrefix(&long), false, 6);

    const partial = idx.findLongest(&short, true, true).?;
    try std.testing.expectEqual(@as(usize, 0), partial.slot_idx);
    try std.testing.expectEqual(@as(u32, 2), partial.matched_len);
    try std.testing.expect(!partial.exact_slot);
    try std.testing.expectEqual(@as(?IndexMatch, null), idx.findLongest(&single, true, true));

    try idx.commitMeta(1, &short, hashTokenPrefix(&short), false, 7);

    const exact = idx.findLongest(&short, true, true).?;
    try std.testing.expectEqual(@as(usize, 1), exact.slot_idx);
    try std.testing.expectEqual(@as(u32, 3), exact.matched_len);
    try std.testing.expect(exact.exact_slot);

    const tie = idx.findLongest(&ext, false, true).?;
    try std.testing.expectEqual(@as(usize, 1), tie.slot_idx);
    try std.testing.expectEqual(@as(u32, 3), tie.matched_len);
    try std.testing.expect(tie.exact_slot);
}

test "prefix index: a whole-prompt slot without a next token yields to a shorter snapshot or a partial match" {
    var idx = try PrefixIndex.init(std.testing.allocator, 2);
    defer idx.deinit();
    const short = [_]u32{ 1, 2 };
    const full = [_]u32{ 1, 2, 3, 4 };
    const longer = full ++ [_]u32{9};
    try idx.commitMeta(0, &short, hashTokenPrefix(&short), true, 3);
    try idx.commitMeta(1, &full, hashTokenPrefix(&full), true, null);
    try std.testing.expectEqual(IndexMatch{ .slot_idx = 0, .matched_len = 2, .exact_slot = true }, idx.findLongest(&full, true, true).?);
    try std.testing.expectEqual(IndexMatch{ .slot_idx = 1, .matched_len = 4, .exact_slot = true }, idx.findLongest(&longer, true, true).?);
    try idx.commitMeta(1, &full, hashTokenPrefix(&full), false, null);
    try std.testing.expectEqual(IndexMatch{ .slot_idx = 1, .matched_len = 3, .exact_slot = false }, idx.findLongest(&full, true, true).?);
    try idx.commitMeta(1, &full, hashTokenPrefix(&full), true, 0);
    try std.testing.expectEqual(IndexMatch{ .slot_idx = 1, .matched_len = 4, .exact_slot = true }, idx.findLongest(&full, true, true).?);
    try std.testing.expectEqual(@as(u32, 0), idx.slots[1].next_tok);
    idx.invalidate(0);
    try idx.commitMeta(1, &full, hashTokenPrefix(&full), true, null);
    try std.testing.expectEqual(@as(?IndexMatch, null), idx.findLongest(&full, true, true));
}
