//! Bounded-memory rolling n-gram (n=3..8) suffix index with exact longest-suffix verification and rollback.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Token = u32;
pub const min_ngram: usize = 3;
pub const max_ngram: usize = 8;
pub const num_orders: usize = max_ngram - min_ngram + 1;
pub const absent: u64 = std.math.maxInt(u64);
pub const no_bucket: u32 = std.math.maxInt(u32);
pub const scale_bps: u32 = 10_000;

const hash_base: u64 = 0x517cc1b727220a95;
const base_pow: [num_orders]u64 = computeBasePowers();

fn computeBasePowers() [num_orders]u64 {
    var powers: [num_orders]u64 = undefined;
    var p: u64 = 1;
    for (0..min_ngram) |_| p *%= hash_base;
    for (0..num_orders) |i| {
        powers[i] = p;
        p *%= hash_base;
    }
    return powers;
}

pub const Error = error{
    InvalidConfig,
    BudgetExceeded,
    OutputTooSmall,
    InvalidRollbackLength,
    RollbackBeyondRetainedWindow,
    Overflow,
    OutOfMemory,
};

pub const Config = struct {
    ring_capacity: usize = 65_536,
    bucket_count: usize = 16_384,
    memory_budget: usize = 8 * 1024 * 1024,
    max_candidates_per_order: u32 = 16,
    max_verify_len: usize = 32,

    pub fn validate(self: Config) error{InvalidConfig}!void {
        if (self.ring_capacity < max_ngram) return error.InvalidConfig;
        if (self.bucket_count == 0 or self.bucket_count >= no_bucket) return error.InvalidConfig;
        if (self.memory_budget == 0) return error.InvalidConfig;
        if (self.max_candidates_per_order == 0) return error.InvalidConfig;
        if (self.max_verify_len < max_ngram) return error.InvalidConfig;
    }

    pub fn memoryRequired(self: Config) error{InvalidConfig}!usize {
        try self.validate();
        const tok_bytes = std.math.mul(usize, self.ring_capacity, @sizeOf(Token)) catch return error.InvalidConfig;
        const b_slots = std.math.mul(usize, num_orders, self.bucket_count) catch return error.InvalidConfig;
        const b_bytes = std.math.mul(usize, b_slots, @sizeOf(u64)) catch return error.InvalidConfig;
        const r_slots = std.math.mul(usize, num_orders, self.ring_capacity) catch return error.InvalidConfig;
        const prev_bytes = std.math.mul(usize, r_slots, @sizeOf(u64)) catch return error.InvalidConfig;
        const sb_bytes = std.math.mul(usize, r_slots, @sizeOf(u32)) catch return error.InvalidConfig;
        const s1 = std.math.add(usize, tok_bytes, b_bytes) catch return error.InvalidConfig;
        const s2 = std.math.add(usize, prev_bytes, sb_bytes) catch return error.InvalidConfig;
        const arr = std.math.add(usize, s1, s2) catch return error.InvalidConfig;
        return std.math.add(usize, arr, @sizeOf(SuffixIndex)) catch return error.InvalidConfig;
    }
};

pub const MatchProposal = struct {
    tokens: []const Token = &.{},
    matched_suffix_len: usize = 0,
    matched_order: u8 = 0,
    match_end_pos: u64 = absent,
    candidates_scanned: u32 = 0,
    confidence_bps: u16 = 0,
};

pub const IndexCounters = struct {
    appended_tokens: u64 = 0,
    rollbacks: u64 = 0,
    rolled_back_tokens: u64 = 0,
    lookups: u64 = 0,
    lookup_hits: u64 = 0,
    candidates_scanned: u64 = 0,
    evicted_tokens: u64 = 0,
};

const BestMatch = struct {
    match_len: usize = 0,
    matched_order: u8 = 0,
    match_end_pos: u64 = absent,
    candidates_scanned: u32 = 0,
};

const QueryView = union(enum) {
    self_tail: struct {
        index: *const SuffixIndex,
        end_pos: u64,
        avail: usize,
    },
    external: []const Token,

    fn len(self: QueryView) usize {
        return switch (self) {
            .self_tail => |s| s.avail,
            .external => |slice| slice.len,
        };
    }

    fn revAt(self: QueryView, offset_from_end: usize) Token {
        return switch (self) {
            .self_tail => |s| s.index.tokens[@intCast((s.end_pos - offset_from_end) % s.index.config.ring_capacity)],
            .external => |slice| slice[slice.len - 1 - offset_from_end],
        };
    }

    fn orderHash(self: QueryView, order_idx: usize) u64 {
        const n = min_ngram + order_idx;
        return switch (self) {
            .self_tail => |s| s.index.rolling[order_idx],
            .external => |slice| directHash(slice[slice.len - n .. slice.len]),
        };
    }
};

pub fn mixToken(token: Token) u64 {
    var x: u64 = @as(u64, token) +% 0x9e3779b97f4a7c15;
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

pub fn directHash(tokens: []const Token) u64 {
    var h: u64 = 0;
    for (tokens) |tok| h = h *% hash_base +% mixToken(tok);
    return h;
}

pub fn bucketIndex(hash: u64, bucket_count: usize) u32 {
    var x = hash;
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    x ^= x >> 31;
    return @intCast(x % bucket_count);
}

pub fn confidenceForMatch(matched_suffix_len: usize, continuation_len: usize) u16 {
    if (continuation_len == 0 or matched_suffix_len < min_ngram) return 0;
    return switch (matched_suffix_len) {
        3 => 4_500,
        4 => 6_000,
        5 => 7_200,
        6 => 8_200,
        7 => 9_000,
        else => blk: {
            const extra: u32 = @intCast(@min(@as(usize, 600), (matched_suffix_len - 8) * 75));
            break :blk @intCast(@min(scale_bps, @as(u32, 9_400) + extra));
        },
    };
}

/// Fixed-capacity rolling n-gram suffix ring with O(1) append, O(1) lookup, and exact LIFO rollback.
pub const SuffixIndex = struct {
    allocator: Allocator,
    config: Config,
    tokens: []Token,
    buckets: []u64,
    prev: []u64,
    slot_bucket: []u32,
    rolling: [num_orders]u64 = @splat(0),
    total_len: u64 = 0,
    retained_start: u64 = 0,
    counters: IndexCounters = .{},

    pub fn init(allocator: Allocator, config: Config) Error!SuffixIndex {
        const required = try config.memoryRequired();
        if (required > config.memory_budget) return error.BudgetExceeded;
        const tokens = try allocator.alloc(Token, config.ring_capacity);
        errdefer allocator.free(tokens);
        const buckets = try allocator.alloc(u64, num_orders * config.bucket_count);
        errdefer allocator.free(buckets);
        const prev = try allocator.alloc(u64, num_orders * config.ring_capacity);
        errdefer allocator.free(prev);
        const slot_bucket = try allocator.alloc(u32, num_orders * config.ring_capacity);
        @memset(tokens, 0);
        @memset(buckets, absent);
        @memset(prev, absent);
        @memset(slot_bucket, no_bucket);
        return .{
            .allocator = allocator,
            .config = config,
            .tokens = tokens,
            .buckets = buckets,
            .prev = prev,
            .slot_bucket = slot_bucket,
        };
    }

    pub fn deinit(self: *SuffixIndex) void {
        self.allocator.free(self.slot_bucket);
        self.allocator.free(self.prev);
        self.allocator.free(self.buckets);
        self.allocator.free(self.tokens);
        self.* = undefined;
    }

    /// Clear ring and index state for reuse across requests with zero heap allocations.
    pub fn reset(self: *SuffixIndex) void {
        @memset(self.tokens, 0);
        @memset(self.buckets, absent);
        @memset(self.prev, absent);
        @memset(self.slot_bucket, no_bucket);
        self.rolling = @splat(0);
        self.total_len = 0;
        self.retained_start = 0;
    }

    pub fn len(self: *const SuffixIndex) u64 {
        return self.total_len;
    }

    pub fn retainedStart(self: *const SuffixIndex) u64 {
        return self.retained_start;
    }

    pub fn retainedLen(self: *const SuffixIndex) usize {
        return @intCast(self.total_len - self.retained_start);
    }

    pub fn tokenAt(self: *const SuffixIndex, pos: u64) ?Token {
        if (pos < self.retained_start or pos >= self.total_len) return null;
        return self.tokens[@intCast(pos % self.config.ring_capacity)];
    }

    pub fn rollingHashForOrder(self: *const SuffixIndex, order_len: usize) u64 {
        std.debug.assert(order_len >= min_ngram and order_len <= max_ngram);
        return self.rolling[order_len - min_ngram];
    }

    pub fn appendToken(self: *SuffixIndex, token: Token) error{Overflow}!void {
        const one = [_]Token{token};
        return self.appendSlice(&one);
    }

    /// Append tokens with atomic u64 overflow preflight and zero allocations.
    pub fn appendSlice(self: *SuffixIndex, tokens: []const Token) error{Overflow}!void {
        const count: u64 = @intCast(tokens.len);
        const new_total = std.math.add(u64, self.total_len, count) catch return error.Overflow;
        if (new_total == absent) return error.Overflow;
        const new_appended = std.math.add(u64, self.counters.appended_tokens, count) catch return error.Overflow;
        const cap: u64 = @intCast(self.config.ring_capacity);
        const final_retained = if (new_total > cap)
            @max(self.retained_start, new_total - cap)
        else
            self.retained_start;
        const evicted_delta = final_retained - self.retained_start;
        const new_evicted = std.math.add(u64, self.counters.evicted_tokens, evicted_delta) catch return error.Overflow;
        for (tokens) |tok| self.appendUnchecked(tok);
        self.counters.appended_tokens = new_appended;
        self.counters.evicted_tokens = new_evicted;
    }

    fn appendUnchecked(self: *SuffixIndex, token: Token) void {
        const cap = self.config.ring_capacity;
        const pos = self.total_len;
        const slot: usize = @intCast(pos % cap);
        const avail_before = self.total_len - self.retained_start;
        const tok_mix = mixToken(token);
        for (0..num_orders) |o| {
            const n: u64 = @intCast(min_ngram + o);
            var h = self.rolling[o] *% hash_base +% tok_mix;
            if (avail_before >= n) {
                const old_tok = self.tokens[@intCast((pos - n) % cap)];
                h -%= mixToken(old_tok) *% base_pow[o];
            }
            self.rolling[o] = h;
        }
        self.tokens[slot] = token;
        if (pos >= cap) {
            const evicted_end = pos - cap + 1;
            if (evicted_end > self.retained_start) self.retained_start = evicted_end;
        }
        self.total_len = pos + 1;
        const avail_after = self.total_len - self.retained_start;
        for (0..num_orders) |o| {
            const n: u64 = @intCast(min_ngram + o);
            const s_off = o * cap + slot;
            if (avail_after >= n) {
                const b = bucketIndex(self.rolling[o], self.config.bucket_count);
                const b_off = o * self.config.bucket_count + b;
                self.prev[s_off] = self.buckets[b_off];
                self.slot_bucket[s_off] = b;
                self.buckets[b_off] = pos;
            } else {
                self.prev[s_off] = absent;
                self.slot_bucket[s_off] = no_bucket;
            }
        }
    }

    /// Rewind speculatively appended tokens back to target_len with exact LIFO bucket restoration.
    pub fn rollbackTo(
        self: *SuffixIndex,
        target_len: u64,
    ) error{ InvalidRollbackLength, RollbackBeyondRetainedWindow, Overflow }!void {
        if (target_len > self.total_len) return error.InvalidRollbackLength;
        if (target_len < self.retained_start) return error.RollbackBeyondRetainedWindow;
        if (target_len == self.total_len) return;
        const delta = self.total_len - target_len;
        const new_rollbacks = std.math.add(u64, self.counters.rollbacks, 1) catch return error.Overflow;
        const new_rolled = std.math.add(u64, self.counters.rolled_back_tokens, delta) catch return error.Overflow;
        const cap = self.config.ring_capacity;
        var pos = self.total_len;
        while (pos > target_len) {
            pos -= 1;
            const slot: usize = @intCast(pos % cap);
            for (0..num_orders) |o| {
                const s_off = o * cap + slot;
                const b = self.slot_bucket[s_off];
                if (b != no_bucket) {
                    const b_off = o * self.config.bucket_count + b;
                    std.debug.assert(self.buckets[b_off] == pos);
                    self.buckets[b_off] = self.prev[s_off];
                    self.prev[s_off] = absent;
                    self.slot_bucket[s_off] = no_bucket;
                }
            }
        }
        self.total_len = target_len;
        self.recomputeRolling();
        self.counters.rollbacks = new_rollbacks;
        self.counters.rolled_back_tokens = new_rolled;
    }

    fn recomputeRolling(self: *SuffixIndex) void {
        const avail = self.total_len - self.retained_start;
        for (0..num_orders) |o| {
            const n = min_ngram + o;
            const span: usize = @intCast(@min(avail, @as(u64, n)));
            var h: u64 = 0;
            const start = self.total_len - span;
            for (0..span) |i| {
                const tok = self.tokens[@intCast((start + i) % self.config.ring_capacity)];
                h = h *% hash_base +% mixToken(tok);
            }
            self.rolling[o] = h;
        }
    }

    /// Propose up to max_draft_len continuation tokens matching the live context suffix.
    pub fn propose(
        self: *SuffixIndex,
        max_draft_len: usize,
        out_buf: []Token,
    ) error{ OutputTooSmall, Overflow }!MatchProposal {
        if (max_draft_len > out_buf.len) return error.OutputTooSmall;
        const avail = self.retainedLen();
        if (max_draft_len == 0 or avail < min_ngram + 1) {
            return self.commitLookup(.{}, max_draft_len, out_buf);
        }
        const query = QueryView{ .self_tail = .{ .index = self, .end_pos = self.total_len - 1, .avail = avail } };
        const best = self.findBestMatch(query);
        return self.commitLookup(best, max_draft_len, out_buf);
    }

    /// Propose up to max_draft_len continuation tokens matching an explicit external tail slice.
    pub fn proposeForTail(
        self: *SuffixIndex,
        tail: []const Token,
        max_draft_len: usize,
        out_buf: []Token,
    ) error{ OutputTooSmall, Overflow }!MatchProposal {
        if (max_draft_len > out_buf.len) return error.OutputTooSmall;
        if (max_draft_len == 0 or tail.len < min_ngram or self.retainedLen() < min_ngram + 1) {
            return self.commitLookup(.{}, max_draft_len, out_buf);
        }
        const best = self.findBestMatch(.{ .external = tail });
        return self.commitLookup(best, max_draft_len, out_buf);
    }

    fn commitLookup(
        self: *SuffixIndex,
        best: BestMatch,
        max_draft_len: usize,
        out_buf: []Token,
    ) error{Overflow}!MatchProposal {
        const hit: u64 = if (best.match_len >= min_ngram and best.match_end_pos != absent) 1 else 0;
        const new_lookups = std.math.add(u64, self.counters.lookups, 1) catch return error.Overflow;
        const new_hits = std.math.add(u64, self.counters.lookup_hits, hit) catch return error.Overflow;
        const scanned: u64 = best.candidates_scanned;
        const new_scanned = std.math.add(u64, self.counters.candidates_scanned, scanned) catch return error.Overflow;
        self.counters.lookups = new_lookups;
        self.counters.lookup_hits = new_hits;
        self.counters.candidates_scanned = new_scanned;
        if (hit == 0 or max_draft_len == 0) {
            return .{ .tokens = out_buf[0..0], .candidates_scanned = best.candidates_scanned };
        }
        const cont_start = best.match_end_pos + 1;
        const cont_avail: usize = @intCast(self.total_len - cont_start);
        const cont_len = @min(max_draft_len, cont_avail);
        for (0..cont_len) |i| {
            out_buf[i] = self.tokens[@intCast((cont_start + i) % self.config.ring_capacity)];
        }
        return .{
            .tokens = out_buf[0..cont_len],
            .matched_suffix_len = best.match_len,
            .matched_order = best.matched_order,
            .match_end_pos = best.match_end_pos,
            .candidates_scanned = best.candidates_scanned,
            .confidence_bps = confidenceForMatch(best.match_len, cont_len),
        };
    }

    fn findBestMatch(self: *const SuffixIndex, query: QueryView) BestMatch {
        const cap = self.config.ring_capacity;
        const ring_avail = self.retainedLen();
        const query_avail = query.len();
        const max_possible = @min(self.config.max_verify_len, @min(query_avail, ring_avail - 1));
        var best: BestMatch = .{};
        var o_rev: usize = num_orders;
        while (o_rev > 0) {
            o_rev -= 1;
            const n = min_ngram + o_rev;
            if (query_avail < n or ring_avail < n + 1) continue;
            const b = bucketIndex(query.orderHash(o_rev), self.config.bucket_count);
            var cand = self.buckets[o_rev * self.config.bucket_count + b];
            const min_valid_pos = self.retained_start + n - 1;
            const end_limit = self.total_len - 1;
            var probed: u32 = 0;
            while (cand != absent and probed < self.config.max_candidates_per_order) {
                if (cand < min_valid_pos) break;
                const next_cand = self.prev[o_rev * cap + @as(usize, @intCast(cand % cap))];
                if (cand >= end_limit) {
                    if (next_cand >= cand and next_cand != absent) break;
                    cand = next_cand;
                    continue;
                }
                probed += 1;
                best.candidates_scanned += 1;
                const mlen = self.verifyCandidate(query, cand, n, max_possible);
                if (mlen >= n) {
                    const better = mlen > best.match_len or
                        (mlen == best.match_len and (best.match_end_pos == absent or cand > best.match_end_pos));
                    if (better) {
                        best.match_len = mlen;
                        best.matched_order = @intCast(n);
                        best.match_end_pos = cand;
                    }
                    if (best.match_len == max_possible) return best;
                }
                if (next_cand >= cand and next_cand != absent) break;
                cand = next_cand;
            }
            if (best.match_len >= n) break;
        }
        return best;
    }

    fn verifyCandidate(
        self: *const SuffixIndex,
        query: QueryView,
        cand_pos: u64,
        min_required: usize,
        max_possible: usize,
    ) usize {
        const cap = self.config.ring_capacity;
        const cand_avail: usize = @intCast(cand_pos - self.retained_start + 1);
        const limit = @min(max_possible, cand_avail);
        if (limit < min_required) return 0;
        for (0..min_required) |k| {
            if (self.tokens[@intCast((cand_pos - k) % cap)] != query.revAt(k)) return 0;
        }
        var matched: usize = min_required;
        while (matched < limit) : (matched += 1) {
            if (self.tokens[@intCast((cand_pos - matched) % cap)] != query.revAt(matched)) break;
        }
        return matched;
    }

    /// Verify all ring, bucket-chain, and rolling-hash invariants without mutating state.
    pub fn checkInvariants(self: *const SuffixIndex) bool {
        if (self.retained_start > self.total_len) return false;
        if (self.total_len - self.retained_start > self.config.ring_capacity) return false;
        const avail = self.total_len - self.retained_start;
        for (0..num_orders) |o| {
            const n = min_ngram + o;
            const span: usize = @intCast(@min(avail, @as(u64, n)));
            var h: u64 = 0;
            const start = self.total_len - span;
            for (0..span) |i| {
                const tok = self.tokens[@intCast((start + i) % self.config.ring_capacity)];
                h = h *% hash_base +% mixToken(tok);
            }
            if (h != self.rolling[o]) return false;
            const b_base = o * self.config.bucket_count;
            for (0..self.config.bucket_count) |b| {
                var p = self.buckets[b_base + b];
                if (p == absent) continue;
                if (p >= self.total_len) return false;
                var steps: usize = 0;
                while (p != absent and p >= self.retained_start and steps <= self.config.ring_capacity) : (steps += 1) {
                    const slot: usize = @intCast(p % self.config.ring_capacity);
                    if (self.slot_bucket[o * self.config.ring_capacity + slot] != @as(u32, @intCast(b))) return false;
                    const nxt = self.prev[o * self.config.ring_capacity + slot];
                    if (nxt != absent and nxt >= p) return false;
                    p = nxt;
                }
                if (steps > self.config.ring_capacity) return false;
            }
        }
        return true;
    }
};
