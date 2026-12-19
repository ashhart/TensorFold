const std = @import("std");
const shortlist = @import("shortlist.zig");

pub const NOT_HOT: u32 = std.math.maxInt(u32);

pub const AdaptiveError = error{
    InvalidVocabSize,
    InvalidCapacity,
    CapacityExceedsVocab,
    VocabSizeMismatch,
    TokenIdOutOfBounds,
    VocabOverflow,
    LengthMismatch,
    UnsortedOrDuplicateCandidate,
    InvalidTopK,
    InvalidUpperBound,
    NonFiniteLogit,
    NonFiniteInput,
    OutOfMemory,
};

pub const SessionHotSet = struct {
    session_id: u64,
    vocab_size: u32,
    capacity: u32,
    count: u32,
    clock_hand: u32,
    hot_ids: []u32,
    slot_of: []u32,
    second_chance: []bool,
    promotions: u64,
    hits: u64,
    evictions: u64,

    pub fn init(
        allocator: std.mem.Allocator,
        session_id: u64,
        vocab_size: u32,
        capacity: u32,
    ) AdaptiveError!SessionHotSet {
        if (vocab_size == 0) return error.InvalidVocabSize;
        if (vocab_size > shortlist.MAX_SUPPORTED_VOCAB) return error.VocabOverflow;
        if (capacity == 0) return error.InvalidCapacity;
        if (capacity > vocab_size) return error.CapacityExceedsVocab;

        const hot_ids = try allocator.alloc(u32, @as(usize, capacity));
        errdefer allocator.free(hot_ids);
        @memset(hot_ids, 0);

        const slot_of = try allocator.alloc(u32, @as(usize, vocab_size));
        errdefer allocator.free(slot_of);
        @memset(slot_of, NOT_HOT);

        const second_chance = try allocator.alloc(bool, @as(usize, capacity));
        errdefer allocator.free(second_chance);
        @memset(second_chance, false);

        return .{
            .session_id = session_id,
            .vocab_size = vocab_size,
            .capacity = capacity,
            .count = 0,
            .clock_hand = 0,
            .hot_ids = hot_ids,
            .slot_of = slot_of,
            .second_chance = second_chance,
            .promotions = 0,
            .hits = 0,
            .evictions = 0,
        };
    }

    pub fn deinit(self: *SessionHotSet, allocator: std.mem.Allocator) void {
        allocator.free(self.hot_ids);
        allocator.free(self.slot_of);
        allocator.free(self.second_chance);
        self.* = undefined;
    }

    /// Clears all session tokens and counters to guarantee zero cross-tenant leakage.
    pub fn reset(self: *SessionHotSet, new_session_id: u64) void {
        @memset(self.hot_ids, 0);
        @memset(self.slot_of, NOT_HOT);
        @memset(self.second_chance, false);
        self.session_id = new_session_id;
        self.count = 0;
        self.clock_hand = 0;
        self.promotions = 0;
        self.hits = 0;
        self.evictions = 0;
    }

    pub fn activeSlice(self: SessionHotSet) []const u32 {
        return self.hot_ids[0..@as(usize, self.count)];
    }

    pub fn contains(self: SessionHotSet, token_id: u32) bool {
        if (token_id >= self.vocab_size) return false;
        return self.slot_of[@as(usize, token_id)] != NOT_HOT;
    }

    pub fn slotOf(self: SessionHotSet, token_id: u32) ?u32 {
        if (token_id >= self.vocab_size) return null;
        const slot = self.slot_of[@as(usize, token_id)];
        if (slot == NOT_HOT) return null;
        return slot;
    }

    pub fn promote(self: *SessionHotSet, token_id: u32) AdaptiveError!bool {
        if (token_id >= self.vocab_size) return error.TokenIdOutOfBounds;
        const idx = @as(usize, token_id);
        if (self.slot_of[idx] != NOT_HOT) {
            self.second_chance[@as(usize, self.slot_of[idx])] = true;
            self.hits += 1;
            return false;
        }

        if (self.count < self.capacity) {
            const slot = self.count;
            self.hot_ids[@as(usize, slot)] = token_id;
            self.slot_of[idx] = slot;
            self.second_chance[@as(usize, slot)] = true;
            self.count += 1;
            self.promotions += 1;
            return true;
        }

        while (true) {
            const slot = self.clock_hand;
            self.clock_hand = if (slot + 1 == self.capacity) 0 else slot + 1;
            if (self.second_chance[@as(usize, slot)]) {
                self.second_chance[@as(usize, slot)] = false;
                continue;
            }
            const evicted_id = self.hot_ids[@as(usize, slot)];
            self.slot_of[@as(usize, evicted_id)] = NOT_HOT;
            self.hot_ids[@as(usize, slot)] = token_id;
            self.slot_of[idx] = slot;
            self.second_chance[@as(usize, slot)] = true;
            self.evictions += 1;
            self.promotions += 1;
            return true;
        }
    }

    pub fn promoteDynamic(
        self: *SessionHotSet,
        static_sl: *const shortlist.StaticShortlist,
        token_id: u32,
    ) AdaptiveError!bool {
        if (static_sl.vocab_size != self.vocab_size) return error.VocabSizeMismatch;
        if (token_id >= self.vocab_size) return error.TokenIdOutOfBounds;
        if (static_sl.contains(token_id)) return false;
        return self.promote(token_id);
    }

    /// Validates all token IDs before mutating so out-of-bounds input never leaves partial state.
    pub fn promotePrompt(
        self: *SessionHotSet,
        static_sl: ?*const shortlist.StaticShortlist,
        prompt_tokens: []const u32,
    ) AdaptiveError!u32 {
        if (static_sl) |sl| {
            if (sl.vocab_size != self.vocab_size) return error.VocabSizeMismatch;
        }
        for (prompt_tokens) |tid| {
            if (tid >= self.vocab_size) return error.TokenIdOutOfBounds;
        }
        var inserted: u32 = 0;
        for (prompt_tokens) |tid| {
            const added = if (static_sl) |sl|
                try self.promoteDynamic(sl, tid)
            else
                try self.promote(tid);
            if (added) inserted += 1;
        }
        return inserted;
    }

    pub fn validateInvariants(self: SessionHotSet) bool {
        if (self.count > self.capacity or self.clock_hand >= self.capacity) return false;
        if (self.hot_ids.len != @as(usize, self.capacity)) return false;
        if (self.second_chance.len != @as(usize, self.capacity)) return false;
        if (self.slot_of.len != @as(usize, self.vocab_size)) return false;

        for (self.hot_ids[0..@as(usize, self.count)], 0..) |tid, slot| {
            if (tid >= self.vocab_size) return false;
            if (self.slot_of[@as(usize, tid)] != @as(u32, @intCast(slot))) return false;
        }

        var mapped: u32 = 0;
        for (self.slot_of, 0..) |slot, tid_u| {
            if (slot == NOT_HOT) continue;
            if (slot >= self.count) return false;
            if (self.hot_ids[@as(usize, slot)] != @as(u32, @intCast(tid_u))) return false;
            mapped += 1;
        }
        return mapped == self.count;
    }
};

pub fn collectEffectiveIds(
    allocator: std.mem.Allocator,
    static_sl: *const shortlist.StaticShortlist,
    hot_set: *const SessionHotSet,
) AdaptiveError![]u32 {
    if (static_sl.vocab_size != hot_set.vocab_size) return error.VocabSizeMismatch;
    const hot_active = hot_set.activeSlice();

    var extra: usize = 0;
    for (hot_active) |tid| {
        if (!static_sl.contains(tid)) extra += 1;
    }

    const total = static_sl.token_ids.len + extra;
    const merged = try allocator.alloc(u32, total);
    @memcpy(merged[0..static_sl.token_ids.len], static_sl.token_ids);

    var cursor = static_sl.token_ids.len;
    for (hot_active) |tid| {
        if (!static_sl.contains(tid)) {
            merged[cursor] = tid;
            cursor += 1;
        }
    }
    std.debug.assert(cursor == total);
    std.mem.sort(u32, merged, {}, std.sort.asc(u32));
    return merged;
}

pub const CertificateStatus = enum {
    certified_full_coverage,
    certified_bound,
    fallback_full_vocab,
};

pub const ScoredToken = struct {
    token_id: u32,
    logit: f32,

    pub fn betterThan(a: ScoredToken, b: ScoredToken) bool {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.token_id < b.token_id;
    }
};

pub const ArgmaxCertificate = struct {
    token_id: u32,
    logit: f32,
    status: CertificateStatus,
    fallback_used: bool,
    shortlist_best_id: ?u32,
    shortlist_best_logit: f32,
    outside_upper_bound: f32,
};

pub const TopKCertificate = struct {
    k: usize,
    status: CertificateStatus,
    fallback_used: bool,
    kth_shortlist_logit: f32,
    outside_upper_bound: f32,
};

fn upF64(x: f64) f64 {
    return std.math.nextAfter(f64, x, std.math.inf(f64));
}

/// Computes a strict Higham FP32-dot Cauchy-Schwarz upper bound with directed upward rounding.
pub fn cauchySchwarzBound(hidden: []const f32, max_outside_row_l2: f32) AdaptiveError!f32 {
    @setFloatMode(.strict);
    if (!std.math.isFinite(max_outside_row_l2) or max_outside_row_l2 < 0.0) {
        return error.NonFiniteInput;
    }
    var sum_sq: f64 = 0.0;
    for (hidden) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteInput;
        const xf: f64 = @floatCast(x);
        if (xf != 0.0) sum_sq = upF64(sum_sq + upF64(xf * xf));
    }
    if (sum_sq == 0.0 or max_outside_row_l2 == 0.0) return 0.0;
    if (hidden.len >= (@as(usize, 1) << 24)) return std.math.inf(f32);
    const norm_h: f64 = upF64(@sqrt(sum_sq));
    const raw: f64 = upF64(norm_h * @as(f64, @floatCast(max_outside_row_l2)));
    const u_f32: f64 = 0x1p-24;
    const d: f64 = @floatFromInt(hidden.len);
    const du: f64 = d * u_f32;
    const denom: f64 = 1.0 - du;
    const gamma: f64 = upF64(du / denom);
    const underflow: f64 = upF64(upF64(2.0 * d * 0x1p-149) / denom);
    const err_term: f64 = upF64(upF64(gamma * raw) + underflow);
    const bound_f64: f64 = upF64(raw + err_term);
    if (!std.math.isFinite(bound_f64) or bound_f64 >= std.math.floatMax(f32)) {
        return std.math.inf(f32);
    }
    const cast_f32: f32 = @floatCast(bound_f64);
    if (!std.math.isFinite(cast_f32)) return std.math.inf(f32);
    return std.math.nextAfter(f32, cast_f32, std.math.inf(f32));
}

fn validateCandidateStream(
    vocab_size: u32,
    candidate_ids: []const u32,
    candidate_logits: []const f32,
    outside_upper_bound: f32,
    full_logits: []const f32,
) AdaptiveError!void {
    if (vocab_size == 0) return error.InvalidVocabSize;
    if (full_logits.len != @as(usize, vocab_size)) return error.LengthMismatch;
    if (candidate_ids.len != candidate_logits.len) return error.LengthMismatch;
    if (std.math.isNan(outside_upper_bound)) return error.InvalidUpperBound;

    var prev: u32 = 0;
    for (candidate_ids, candidate_logits, 0..) |tid, z, i| {
        if (tid >= vocab_size) return error.TokenIdOutOfBounds;
        if (i > 0 and tid <= prev) return error.UnsortedOrDuplicateCandidate;
        if (std.math.isNan(z)) return error.NonFiniteLogit;
        prev = tid;
    }
}

/// Guarantees 0% argmax error: accepts shortlist only on full coverage or strict `best > upper_bound`.
pub fn verifyOrFallback(
    vocab_size: u32,
    candidate_ids: []const u32,
    candidate_logits: []const f32,
    outside_upper_bound: f32,
    full_logits: []const f32,
) AdaptiveError!ArgmaxCertificate {
    try validateCandidateStream(
        vocab_size,
        candidate_ids,
        candidate_logits,
        outside_upper_bound,
        full_logits,
    );

    var best: ?ScoredToken = null;
    for (candidate_ids, candidate_logits) |tid, z| {
        const cur = ScoredToken{ .token_id = tid, .logit = z };
        if (best == null or cur.betterThan(best.?)) {
            best = cur;
        }
    }

    if (candidate_ids.len == @as(usize, vocab_size)) {
        const b = best.?;
        return .{
            .token_id = b.token_id,
            .logit = b.logit,
            .status = .certified_full_coverage,
            .fallback_used = false,
            .shortlist_best_id = b.token_id,
            .shortlist_best_logit = b.logit,
            .outside_upper_bound = outside_upper_bound,
        };
    }

    if (best) |b| {
        if (b.logit > outside_upper_bound) {
            return .{
                .token_id = b.token_id,
                .logit = b.logit,
                .status = .certified_bound,
                .fallback_used = false,
                .shortlist_best_id = b.token_id,
                .shortlist_best_logit = b.logit,
                .outside_upper_bound = outside_upper_bound,
            };
        }
    }

    var full_best: ?ScoredToken = null;
    for (full_logits, 0..) |z, idx| {
        if (std.math.isNan(z)) return error.NonFiniteLogit;
        const cur = ScoredToken{ .token_id = @intCast(idx), .logit = z };
        if (full_best == null or cur.betterThan(full_best.?)) {
            full_best = cur;
        }
    }

    const fb = full_best.?;
    return .{
        .token_id = fb.token_id,
        .logit = fb.logit,
        .status = .fallback_full_vocab,
        .fallback_used = true,
        .shortlist_best_id = if (best) |b| b.token_id else null,
        .shortlist_best_logit = if (best) |b| b.logit else -std.math.inf(f32),
        .outside_upper_bound = outside_upper_bound,
    };
}

fn insertTopK(buf: []ScoredToken, filled: *usize, item: ScoredToken) void {
    const k = buf.len;
    if (filled.* == k and !item.betterThan(buf[k - 1])) return;

    var pos = if (filled.* < k) blk: {
        const idx = filled.*;
        filled.* += 1;
        break :blk idx;
    } else k - 1;

    buf[pos] = item;
    while (pos > 0 and buf[pos].betterThan(buf[pos - 1])) {
        const tmp = buf[pos - 1];
        buf[pos - 1] = buf[pos];
        buf[pos] = tmp;
        pos -= 1;
    }
}

/// Guarantees 0% Top-K error: accepts shortlist only on full coverage or strict `kth > upper_bound`.
pub fn verifyTopKOrFallback(
    vocab_size: u32,
    candidate_ids: []const u32,
    candidate_logits: []const f32,
    outside_upper_bound: f32,
    full_logits: []const f32,
    out_topk: []ScoredToken,
) AdaptiveError!TopKCertificate {
    try validateCandidateStream(
        vocab_size,
        candidate_ids,
        candidate_logits,
        outside_upper_bound,
        full_logits,
    );
    if (out_topk.len == 0 or out_topk.len > @as(usize, vocab_size)) {
        return error.InvalidTopK;
    }

    var filled: usize = 0;
    for (candidate_ids, candidate_logits) |tid, z| {
        insertTopK(out_topk, &filled, .{ .token_id = tid, .logit = z });
    }

    const kth_logit = if (filled == out_topk.len)
        out_topk[out_topk.len - 1].logit
    else
        -std.math.inf(f32);

    if (candidate_ids.len == @as(usize, vocab_size)) {
        return .{
            .k = out_topk.len,
            .status = .certified_full_coverage,
            .fallback_used = false,
            .kth_shortlist_logit = kth_logit,
            .outside_upper_bound = outside_upper_bound,
        };
    }

    if (filled == out_topk.len and kth_logit > outside_upper_bound) {
        return .{
            .k = out_topk.len,
            .status = .certified_bound,
            .fallback_used = false,
            .kth_shortlist_logit = kth_logit,
            .outside_upper_bound = outside_upper_bound,
        };
    }

    var full_filled: usize = 0;
    for (full_logits, 0..) |z, idx| {
        if (std.math.isNan(z)) return error.NonFiniteLogit;
        insertTopK(out_topk, &full_filled, .{ .token_id = @intCast(idx), .logit = z });
    }
    std.debug.assert(full_filled == out_topk.len);

    return .{
        .k = out_topk.len,
        .status = .fallback_full_vocab,
        .fallback_used = true,
        .kth_shortlist_logit = kth_logit,
        .outside_upper_bound = outside_upper_bound,
    };
}

pub fn verifyBoundSoundness(
    candidate_ids: []const u32,
    outside_upper_bound: f32,
    full_logits: []const f32,
) bool {
    if (std.math.isNan(outside_upper_bound)) return false;
    var c_idx: usize = 0;
    for (full_logits, 0..) |z, idx| {
        if (std.math.isNan(z)) return false;
        if (c_idx < candidate_ids.len and @as(usize, candidate_ids[c_idx]) == idx) {
            c_idx += 1;
            continue;
        }
        if (z > outside_upper_bound) return false;
    }
    return c_idx == candidate_ids.len;
}
