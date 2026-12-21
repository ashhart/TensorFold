//! Explicit packed prefill shape catalog and two-pass greedy cohort packer with strict fail-closed guards.
const std = @import("std");
const Allocator = std.mem.Allocator;
const cost_mod = @import("cost.zig");

pub const min_batch: u16 = 2;
pub const max_batch: u16 = 16;

/// One supported packed prefill execution geometry (B >= 2 lanes, per-request cap W_req, total packed budget P).
pub const PackedShape = struct {
    id: u16,
    max_lanes: u16,
    max_req_tokens: u32,
    packed_tokens: u32,
    text_only: bool = true,
    allows_resumed: bool = true,

    pub fn isValid(self: PackedShape) bool {
        return self.max_lanes >= min_batch and
            self.max_lanes <= max_batch and
            self.max_req_tokens > 0 and
            self.packed_tokens >= self.max_req_tokens and
            self.packed_tokens >= self.max_lanes;
    }

    pub fn accepts(self: PackedShape, lane_count: usize, max_lane_len: u32, sum_len: u32, any_resumed: bool) bool {
        if (!self.isValid()) return false;
        if (lane_count < min_batch or lane_count > self.max_lanes) return false;
        if (max_lane_len == 0 or max_lane_len > self.max_req_tokens) return false;
        if (sum_len == 0 or sum_len > self.packed_tokens) return false;
        if (any_resumed and !self.allows_resumed) return false;
        return true;
    }
};

/// Default MoE bandwidth-amortization shape catalog spanning micro warm-prefix bursts through 16-way agent swarms.
pub const default_shapes = [_]PackedShape{
    .{ .id = 0, .max_lanes = 2, .max_req_tokens = 128, .packed_tokens = 128 },
    .{ .id = 1, .max_lanes = 4, .max_req_tokens = 128, .packed_tokens = 256 },
    .{ .id = 2, .max_lanes = 4, .max_req_tokens = 256, .packed_tokens = 512 },
    .{ .id = 3, .max_lanes = 8, .max_req_tokens = 128, .packed_tokens = 512 },
    .{ .id = 4, .max_lanes = 8, .max_req_tokens = 256, .packed_tokens = 1024 },
    .{ .id = 5, .max_lanes = 16, .max_req_tokens = 64, .packed_tokens = 512 },
    .{ .id = 6, .max_lanes = 16, .max_req_tokens = 128, .packed_tokens = 1024 },
    .{ .id = 7, .max_lanes = 4, .max_req_tokens = 512, .packed_tokens = 1024 },
    .{ .id = 8, .max_lanes = 2, .max_req_tokens = 512, .packed_tokens = 1024 },
};

/// Pending request offer presented to the packed prefill cohort planner.
pub const PrefillOffer = struct {
    offer_index: u32,
    request_id: u64,
    total_prompt_tokens: u32,
    cached_prefix_tokens: u32 = 0,
    uncached_tokens: u32,
    has_vision: bool = false,
    has_audio: bool = false,
    is_background: bool = false,
    prompt_only: bool = false,
    cancelled: bool = false,
    arrival_seq: u64 = 0,
    age_ticks: u32 = 0,

    pub fn isWarmPrefix(self: PrefillOffer) bool {
        return self.cached_prefix_tokens > 0;
    }
};

pub const RejectReason = enum {
    none,
    concurrency_disabled,
    vision_fallback,
    audio_fallback,
    prompt_only_fallback,
    cancelled,
    empty_uncached,
    resumed_unsupported,
    exceeds_shape_limits,
    padding_inefficient,
    skew_rejected,
    cost_unprofitable,
    insufficient_peers,
};

pub const SoloFallback = struct {
    offer_index: u32,
    request_id: u64,
    reason: RejectReason,
};

pub const Cohort = struct {
    shape: PackedShape,
    lane_count: u16,
    offer_indices: [max_batch]u32,
    request_ids: [max_batch]u64,
    uncached_lens: [max_batch]u32,
    cached_lens: [max_batch]u32,
    total_tokens: u32,
    max_lane_tokens: u32,
    efficiency_bps: u16,
    pass_kind: PassKind,

    pub const PassKind = enum { interactive_priority, residual_balanced };

    pub fn offers(self: *const Cohort) []const u32 {
        return self.offer_indices[0..self.lane_count];
    }

    pub fn uncached(self: *const Cohort) []const u32 {
        return self.uncached_lens[0..self.lane_count];
    }

    pub fn cached(self: *const Cohort) []const u32 {
        return self.cached_lens[0..self.lane_count];
    }
};

pub const Plan = struct {
    cohorts: std.ArrayList(Cohort) = .empty,
    solo: std.ArrayList(SoloFallback) = .empty,

    pub fn deinit(self: *Plan, gpa: Allocator) void {
        self.cohorts.deinit(gpa);
        self.solo.deinit(gpa);
    }

    pub fn packedOfferCount(self: *const Plan) usize {
        var total: usize = 0;
        for (self.cohorts.items) |c| total += c.lane_count;
        return total;
    }
};

pub const PackerConfig = struct {
    enabled: bool = true,
    max_concurrency: u32 = max_batch,
    allow_resumed: bool = true,
    max_token_budget: u32 = 1024,
    interactive_tokens: u32 = 128,
    min_efficiency_bps: u16 = 5000,
    max_skew_ratio: u16 = 8,
    long_solo_floor: u32 = 256,
    aging_threshold: u32 = 8,
    enforce_padded_efficiency: bool = true,

    pub fn effectiveConcurrency(self: PackerConfig) u16 {
        if (!self.enabled or self.max_concurrency < min_batch) return 1;
        return @intCast(@min(self.max_concurrency, max_batch));
    }
};

/// Computes active-token packing utilization in basis points [0..10000].
pub fn efficiencyBps(active_tokens: u32, denom_tokens: u32) u16 {
    if (denom_tokens == 0 or active_tokens == 0) return 0;
    if (active_tokens >= denom_tokens) return 10000;
    const scaled = (@as(u64, active_tokens) * 10000) / @as(u64, denom_tokens);
    return @intCast(@min(scaled, 10000));
}

/// Checks whether a candidate set's length skew is bounded so a single long prompt is never dragged or degraded.
pub fn withinSkewBound(min_len: u32, max_len: u32, cfg: PackerConfig) bool {
    if (min_len == 0 or max_len == 0) return false;
    if (cfg.max_skew_ratio == 0) return true;
    if (max_len < cfg.long_solo_floor) return true;
    const limit = std.math.mul(u64, min_len, cfg.max_skew_ratio) catch std.math.maxInt(u64);
    return max_len <= limit;
}

/// Selects the tightest valid shape from `shapes` minimizing wasted padded tokens, breaking ties by smaller B.
pub fn selectTightShape(
    shapes: []const PackedShape,
    lane_count: usize,
    max_lane_len: u32,
    sum_len: u32,
    any_resumed: bool,
    cfg: PackerConfig,
) ?PackedShape {
    const eff_b = cfg.effectiveConcurrency();
    if (eff_b < min_batch or lane_count < min_batch or lane_count > eff_b) return null;
    var best: ?PackedShape = null;
    for (shapes) |shape| {
        if (shape.packed_tokens > cfg.max_token_budget) continue;
        if (!shape.accepts(lane_count, max_lane_len, sum_len, any_resumed)) continue;
        if (best) |cur| {
            const better_pad = shape.packed_tokens < cur.packed_tokens;
            const same_pad = shape.packed_tokens == cur.packed_tokens;
            const better_b = same_pad and shape.max_lanes < cur.max_lanes;
            const better_w = same_pad and shape.max_lanes == cur.max_lanes and shape.max_req_tokens < cur.max_req_tokens;
            if (better_pad or better_b or better_w) best = shape;
        } else best = shape;
    }
    return best;
}

/// Two-pass greedy cohort packer: Pass 1 packs warm-prefix and short interactive turns; Pass 2 packs residuals.
pub fn planCohorts(
    gpa: Allocator,
    offers: []const PrefillOffer,
    shapes: []const PackedShape,
    cfg: PackerConfig,
    tracker: ?*const cost_mod.CostTracker,
) Allocator.Error!Plan {
    var plan: Plan = .{};
    errdefer plan.deinit(gpa);
    if (offers.len == 0) return plan;

    const eff_b = cfg.effectiveConcurrency();
    if (eff_b < min_batch) {
        try plan.solo.ensureUnusedCapacity(gpa, offers.len);
        for (offers) |o| {
            const reason: RejectReason = if (o.cancelled) .cancelled else .concurrency_disabled;
            plan.solo.appendAssumeCapacity(.{ .offer_index = o.offer_index, .request_id = o.request_id, .reason = reason });
        }
        return plan;
    }

    var max_shape_w: u32 = 0;
    var max_shape_p: u32 = 0;
    for (shapes) |s| {
        if (!s.isValid() or s.packed_tokens > cfg.max_token_budget) continue;
        max_shape_w = @max(max_shape_w, s.max_req_tokens);
        max_shape_p = @max(max_shape_p, s.packed_tokens);
    }

    var eligible: std.ArrayList(usize) = .empty;
    defer eligible.deinit(gpa);
    for (offers, 0..) |o, idx| {
        if (preFilter(o, cfg, max_shape_w, max_shape_p)) |reason| {
            try plan.solo.append(gpa, .{ .offer_index = o.offer_index, .request_id = o.request_id, .reason = reason });
            continue;
        }
        try eligible.append(gpa, idx);
    }
    if (eligible.items.len < min_batch) {
        for (eligible.items) |idx| {
            const o = offers[idx];
            try plan.solo.append(gpa, .{ .offer_index = o.offer_index, .request_id = o.request_id, .reason = .insufficient_peers });
        }
        return plan;
    }

    const SortCtx = struct {
        offers: []const PrefillOffer,
        cfg: PackerConfig,
        pub fn lessThan(ctx: @This(), a_idx: usize, b_idx: usize) bool {
            return higherPriority(ctx.offers[a_idx], ctx.offers[b_idx], ctx.cfg);
        }
    };
    std.mem.sort(usize, eligible.items, SortCtx{ .offers = offers, .cfg = cfg }, SortCtx.lessThan);

    const assigned = try gpa.alloc(bool, offers.len);
    defer gpa.free(assigned);
    @memset(assigned, false);
    const reject_hint = try gpa.alloc(RejectReason, offers.len);
    defer gpa.free(reject_hint);
    @memset(reject_hint, .insufficient_peers);

    try runGreedyPass(gpa, offers, eligible.items, assigned, reject_hint, shapes, cfg, tracker, .interactive_priority, &plan);
    try runGreedyPass(gpa, offers, eligible.items, assigned, reject_hint, shapes, cfg, tracker, .residual_balanced, &plan);

    for (eligible.items) |idx| {
        if (assigned[idx]) continue;
        const o = offers[idx];
        try plan.solo.append(gpa, .{ .offer_index = o.offer_index, .request_id = o.request_id, .reason = reject_hint[idx] });
    }
    return plan;
}

fn preFilter(o: PrefillOffer, cfg: PackerConfig, max_shape_w: u32, max_shape_p: u32) ?RejectReason {
    if (o.cancelled) return .cancelled;
    if (o.has_vision) return .vision_fallback;
    if (o.has_audio) return .audio_fallback;
    if (o.prompt_only) return .prompt_only_fallback;
    if (o.uncached_tokens == 0) return .empty_uncached;
    const end = std.math.add(u32, o.cached_prefix_tokens, o.uncached_tokens) catch return .empty_uncached;
    if (end > o.total_prompt_tokens) return .empty_uncached;
    if (o.isWarmPrefix() and !cfg.allow_resumed) return .resumed_unsupported;
    if (max_shape_w == 0 or max_shape_p == 0) return .exceeds_shape_limits;
    if (o.uncached_tokens > max_shape_w or o.uncached_tokens > max_shape_p) return .exceeds_shape_limits;
    if (o.uncached_tokens > cfg.max_token_budget) return .exceeds_shape_limits;
    return null;
}

fn isInteractive(o: PrefillOffer, cfg: PackerConfig) bool {
    return !o.is_background and o.uncached_tokens <= cfg.interactive_tokens;
}

fn higherPriority(a: PrefillOffer, b: PrefillOffer, cfg: PackerConfig) bool {
    const a_aged = a.age_ticks >= cfg.aging_threshold;
    const b_aged = b.age_ticks >= cfg.aging_threshold;
    if (a_aged != b_aged) return a_aged;
    if (a_aged and b_aged) {
        if (a.arrival_seq != b.arrival_seq) return a.arrival_seq < b.arrival_seq;
        return a.request_id < b.request_id;
    }
    if (a.is_background != b.is_background) return !a.is_background;
    const a_warm_short = a.isWarmPrefix() and a.uncached_tokens <= cfg.interactive_tokens;
    const b_warm_short = b.isWarmPrefix() and b.uncached_tokens <= cfg.interactive_tokens;
    if (a_warm_short != b_warm_short) return a_warm_short;
    const a_short = a.uncached_tokens <= cfg.interactive_tokens;
    const b_short = b.uncached_tokens <= cfg.interactive_tokens;
    if (a_short != b_short) return a_short;
    if (a.uncached_tokens != b.uncached_tokens) return a.uncached_tokens < b.uncached_tokens;
    if (a.arrival_seq != b.arrival_seq) return a.arrival_seq < b.arrival_seq;
    return a.request_id < b.request_id;
}

fn runGreedyPass(
    gpa: Allocator,
    offers: []const PrefillOffer,
    ordered: []const usize,
    assigned: []bool,
    reject_hint: []RejectReason,
    shapes: []const PackedShape,
    cfg: PackerConfig,
    tracker: ?*const cost_mod.CostTracker,
    pass_kind: Cohort.PassKind,
    plan: *Plan,
) Allocator.Error!void {
    const eff_b: usize = cfg.effectiveConcurrency();
    var cursor: usize = 0;
    while (cursor < ordered.len) : (cursor += 1) {
        const seed_idx = ordered[cursor];
        if (assigned[seed_idx]) continue;
        const seed = offers[seed_idx];
        if (pass_kind == .interactive_priority and !isInteractive(seed, cfg)) continue;

        var group: [max_batch]usize = undefined;
        var count: usize = 1;
        group[0] = seed_idx;
        var sum_len: u32 = seed.uncached_tokens;
        var min_len: u32 = seed.uncached_tokens;
        var max_len: u32 = seed.uncached_tokens;
        var any_resumed = seed.isWarmPrefix();
        var saw_skew = false;

        var probe = cursor + 1;
        while (probe < ordered.len and count < eff_b) : (probe += 1) {
            const cand_idx = ordered[probe];
            if (assigned[cand_idx]) continue;
            const cand = offers[cand_idx];
            if (pass_kind == .interactive_priority and !isInteractive(cand, cfg)) continue;
            const next_sum = std.math.add(u32, sum_len, cand.uncached_tokens) catch continue;
            if (next_sum > cfg.max_token_budget) continue;
            const next_min = @min(min_len, cand.uncached_tokens);
            const next_max = @max(max_len, cand.uncached_tokens);
            if (!withinSkewBound(next_min, next_max, cfg)) {
                saw_skew = true;
                if (reject_hint[cand_idx] == .insufficient_peers) reject_hint[cand_idx] = .skew_rejected;
                continue;
            }
            const next_resumed = any_resumed or cand.isWarmPrefix();
            if (selectTightShape(shapes, count + 1, next_max, next_sum, next_resumed, cfg) == null) continue;
            group[count] = cand_idx;
            count += 1;
            sum_len = next_sum;
            min_len = next_min;
            max_len = next_max;
            any_resumed = next_resumed;
        }

        if (count < min_batch) {
            if (saw_skew and reject_hint[seed_idx] == .insufficient_peers) reject_hint[seed_idx] = .skew_rejected;
            continue;
        }

        const chosen = selectBestAcceptedPrefix(offers, group[0..count], shapes, cfg, tracker);
        if (chosen.accepted) |cohort| {
            var out = cohort;
            out.pass_kind = pass_kind;
            try plan.cohorts.append(gpa, out);
            for (group[0..out.lane_count]) |g_idx| assigned[g_idx] = true;
        } else if (chosen.reason != .none) {
            for (group[0..count]) |g_idx| {
                if (reject_hint[g_idx] == .insufficient_peers or reject_hint[g_idx] == .skew_rejected) {
                    reject_hint[g_idx] = chosen.reason;
                }
            }
        }
    }
}

const PrefixChoice = struct {
    accepted: ?Cohort = null,
    reason: RejectReason = .none,
};

fn selectBestAcceptedPrefix(
    offers: []const PrefillOffer,
    group: []const usize,
    shapes: []const PackedShape,
    cfg: PackerConfig,
    tracker: ?*const cost_mod.CostTracker,
) PrefixChoice {
    var best_cohort: ?Cohort = null;
    var best_speedup: f64 = -1.0;
    var saw_cost = false;
    var saw_eff = false;
    var saw_skew = false;
    var saw_limits = false;
    var k: usize = group.len;
    while (k >= min_batch) : (k -= 1) {
        var sum_len: u32 = 0;
        var min_len: u32 = std.math.maxInt(u32);
        var max_len: u32 = 0;
        var any_resumed = false;
        var lens: [max_batch]u32 = @splat(0);
        var cached: [max_batch]u32 = @splat(0);
        var ids: [max_batch]u64 = @splat(0);
        var off_idx: [max_batch]u32 = @splat(0);
        for (group[0..k], 0..) |idx, j| {
            const o = offers[idx];
            sum_len += o.uncached_tokens;
            min_len = @min(min_len, o.uncached_tokens);
            max_len = @max(max_len, o.uncached_tokens);
            any_resumed = any_resumed or o.isWarmPrefix();
            lens[j] = o.uncached_tokens;
            cached[j] = o.cached_prefix_tokens;
            ids[j] = o.request_id;
            off_idx[j] = o.offer_index;
        }
        if (!withinSkewBound(min_len, max_len, cfg)) {
            saw_skew = true;
            continue;
        }
        const shape = selectTightShape(shapes, k, max_len, sum_len, any_resumed, cfg) orelse {
            saw_limits = true;
            continue;
        };
        const denom: u32 = if (cfg.enforce_padded_efficiency) shape.packed_tokens else sum_len;
        const eff = efficiencyBps(sum_len, denom);
        if (eff < cfg.min_efficiency_bps) {
            saw_eff = true;
            continue;
        }
        var speedup: f64 = @as(f64, @floatFromInt(k));
        if (tracker) |tr| {
            const dec = tr.evaluate(shape, lens[0..k], cached[0..k]);
            if (!dec.should_pack) {
                saw_cost = true;
                continue;
            }
            speedup = dec.speedup_ratio;
        }
        const cand: Cohort = .{
            .shape = shape,
            .lane_count = @intCast(k),
            .offer_indices = off_idx,
            .request_ids = ids,
            .uncached_lens = lens,
            .cached_lens = cached,
            .total_tokens = sum_len,
            .max_lane_tokens = max_len,
            .efficiency_bps = eff,
            .pass_kind = .interactive_priority,
        };
        if (best_cohort == null or cand.lane_count > best_cohort.?.lane_count or
            (cand.lane_count == best_cohort.?.lane_count and speedup > best_speedup))
        {
            best_cohort = cand;
            best_speedup = speedup;
        }
    }
    const reason: RejectReason = if (best_cohort != null)
        .none
    else if (saw_cost)
        .cost_unprofitable
    else if (saw_eff)
        .padding_inefficient
    else if (saw_skew)
        .skew_rejected
    else if (saw_limits)
        .exceeds_shape_limits
    else
        .insufficient_peers;
    return .{ .accepted = best_cohort, .reason = reason };
}
