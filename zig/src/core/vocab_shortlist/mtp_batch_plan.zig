const std = @import("std");

pub const MAX_STREAMS: usize = 8;
pub const MAX_EMA_BPS: u16 = 10_000;
pub const DEFAULT_GRAPH_BUCKETS = [_]u16{ 8, 16, 32, 64 };
const GAIN_SCALE: u64 = 1_000_000_000;

pub const PlanError = error{
    EmptyBatch,
    BatchTooLarge,
    DuplicateStreamId,
    InvalidAcceptanceEma,
    InvalidBudget,
    InvalidBuckets,
    BudgetBelowSmallestBucket,
    BudgetBelowActiveStreams,
};

pub const StreamDemand = struct {
    stream_id: u32,
    accept_ema_bps: u16,
    context_headroom: u32,
    max_draft_depth: u16 = 8,
};

pub const BatchMtpConfig = struct {
    max_verify_tokens: u16 = 32,
    global_max_draft_depth: u16 = 8,
    min_draft_ema_bps: u16 = 1500,
    fair_base_round: bool = true,
    buckets: []const u16 = &DEFAULT_GRAPH_BUCKETS,
};

pub const StreamPlan = struct {
    stream_id: u32 = 0,
    draft_depth: u16 = 0,
    verify_tokens: u16 = 0,
    token_offset: u16 = 0,
    capped_by_context: bool = false,
};

pub const BatchMtpPlan = struct {
    stream_count: u8 = 0,
    active_stream_count: u8 = 0,
    slots: [MAX_STREAMS]StreamPlan = @splat(.{}),
    active_verify_tokens: u16 = 0,
    graph_bucket_tokens: u16 = 0,
    pad_tokens: u16 = 0,
    expected_accepted_milli: u64 = 0,

    pub fn slice(self: *const BatchMtpPlan) []const StreamPlan {
        return self.slots[0..@as(usize, self.stream_count)];
    }

    pub fn slotFor(self: BatchMtpPlan, stream_id: u32) ?StreamPlan {
        for (self.slots[0..@as(usize, self.stream_count)]) |slot| {
            if (slot.stream_id == stream_id) return slot;
        }
        return null;
    }

    pub fn validateInvariants(
        self: BatchMtpPlan,
        streams: []const StreamDemand,
        config: BatchMtpConfig,
    ) bool {
        if (@as(usize, self.stream_count) != streams.len) return false;
        if (self.active_verify_tokens > self.graph_bucket_tokens) return false;
        if (self.graph_bucket_tokens > config.max_verify_tokens) return false;
        if (self.active_verify_tokens + self.pad_tokens != self.graph_bucket_tokens) return false;

        if (self.active_verify_tokens == 0) {
            if (self.active_stream_count != 0 or self.graph_bucket_tokens != 0 or self.pad_tokens != 0) {
                return false;
            }
        } else {
            var bucket_ok = false;
            for (config.buckets) |b| {
                if (b == self.graph_bucket_tokens) {
                    bucket_ok = true;
                    break;
                }
                if (b >= self.active_verify_tokens) return false;
            }
            if (!bucket_ok) return false;
        }

        var sum_tokens: u32 = 0;
        var active_seen: u8 = 0;
        var prev_id: u32 = 0;
        for (self.slots[0..@as(usize, self.stream_count)], 0..) |slot, i| {
            if (i > 0 and slot.stream_id <= prev_id) return false;
            prev_id = slot.stream_id;

            var matched: ?StreamDemand = null;
            for (streams) |s| {
                if (s.stream_id == slot.stream_id) {
                    matched = s;
                    break;
                }
            }
            const demand = matched orelse return false;
            if (demand.context_headroom == 0) {
                if (slot.verify_tokens != 0 or slot.draft_depth != 0 or !slot.capped_by_context) {
                    return false;
                }
            } else {
                if (slot.verify_tokens != 1 + slot.draft_depth) return false;
                if (@as(u32, slot.verify_tokens) > demand.context_headroom) return false;
                if (slot.draft_depth > demand.max_draft_depth) return false;
                if (slot.draft_depth > config.global_max_draft_depth) return false;
                if (slot.token_offset != @as(u16, @intCast(sum_tokens))) return false;
                active_seen += 1;
            }
            sum_tokens += slot.verify_tokens;
        }
        return active_seen == self.active_stream_count and
            sum_tokens == @as(u32, self.active_verify_tokens);
    }
};

pub fn emaFromFloat(ema: f32) PlanError!u16 {
    if (!std.math.isFinite(ema) or ema < 0.0 or ema > 1.0) {
        return error.InvalidAcceptanceEma;
    }
    const scaled = @round(@as(f64, ema) * @as(f64, MAX_EMA_BPS));
    return @intFromFloat(@min(@max(scaled, 0.0), @as(f64, MAX_EMA_BPS)));
}

const WorkItem = struct {
    stream_id: u32,
    accept_ema_bps: u16,
    context_headroom: u32,
    cap_depth: u16,
    draft_depth: u16,
    marginal_gain: u64,
    active: bool,
};

fn workByIdAsc(_: void, a: WorkItem, b: WorkItem) bool {
    return a.stream_id < b.stream_id;
}

fn nextGain(current: u64, ema_bps: u16) u64 {
    return (current * @as(u64, ema_bps)) / MAX_EMA_BPS;
}

fn validateBuckets(buckets: []const u16, max_verify_tokens: u16) PlanError!u16 {
    if (max_verify_tokens == 0) return error.InvalidBudget;
    if (buckets.len == 0) return error.InvalidBuckets;

    var prev: u16 = 0;
    var best_fit: u16 = 0;
    for (buckets, 0..) |b, i| {
        if (b == 0) return error.InvalidBuckets;
        if (i > 0 and b <= prev) return error.InvalidBuckets;
        if (b <= max_verify_tokens) best_fit = b;
        prev = b;
    }
    if (best_fit == 0) return error.BudgetBelowSmallestBucket;
    return best_fit;
}

fn smallestBucketFor(buckets: []const u16, tokens: u16) u16 {
    for (buckets) |b| {
        if (b >= tokens) return b;
    }
    unreachable;
}

pub fn planBatchMtpSteps(
    streams: []const StreamDemand,
    config: BatchMtpConfig,
) PlanError!BatchMtpPlan {
    if (streams.len == 0) return error.EmptyBatch;
    if (streams.len > MAX_STREAMS) return error.BatchTooLarge;

    const effective_budget = try validateBuckets(config.buckets, config.max_verify_tokens);

    var work: [MAX_STREAMS]WorkItem = undefined;
    var active_count: u8 = 0;
    for (streams, 0..) |s, i| {
        if (s.accept_ema_bps > MAX_EMA_BPS) return error.InvalidAcceptanceEma;
        const active = s.context_headroom > 0;
        const max_from_ctx: u16 = if (active)
            @intCast(@min(s.context_headroom - 1, std.math.maxInt(u16)))
        else
            0;
        const raw_cap = @min(@min(s.max_draft_depth, config.global_max_draft_depth), max_from_ctx);
        const cap_depth: u16 = if (active and s.accept_ema_bps >= config.min_draft_ema_bps)
            raw_cap
        else
            0;
        if (active) active_count += 1;
        work[i] = .{
            .stream_id = s.stream_id,
            .accept_ema_bps = s.accept_ema_bps,
            .context_headroom = s.context_headroom,
            .cap_depth = cap_depth,
            .draft_depth = 0,
            .marginal_gain = if (cap_depth > 0) nextGain(GAIN_SCALE, s.accept_ema_bps) else 0,
            .active = active,
        };
    }

    const active_slice = work[0..streams.len];
    std.mem.sort(WorkItem, active_slice, {}, workByIdAsc);
    for (active_slice, 0..) |w, i| {
        if (i > 0 and w.stream_id == active_slice[i - 1].stream_id) {
            return error.DuplicateStreamId;
        }
    }

    var plan = BatchMtpPlan{
        .stream_count = @intCast(streams.len),
        .active_stream_count = active_count,
    };
    if (active_count == 0) {
        for (active_slice, 0..) |w, i| {
            plan.slots[i] = .{
                .stream_id = w.stream_id,
                .draft_depth = 0,
                .verify_tokens = 0,
                .token_offset = 0,
                .capped_by_context = true,
            };
        }
        return plan;
    }

    if (@as(u16, active_count) > effective_budget) {
        return error.BudgetBelowActiveStreams;
    }

    var remaining: u16 = effective_budget - @as(u16, active_count);
    var expected_gain_scaled: u64 = 0;

    if (config.fair_base_round and remaining > 0) {
        var order: [MAX_STREAMS]usize = undefined;
        for (0..streams.len) |i| order[i] = i;
        var a: usize = 0;
        while (a < streams.len) : (a += 1) {
            var best = a;
            var b: usize = a + 1;
            while (b < streams.len) : (b += 1) {
                const wa = active_slice[order[best]];
                const wb = active_slice[order[b]];
                if (wb.accept_ema_bps > wa.accept_ema_bps or
                    (wb.accept_ema_bps == wa.accept_ema_bps and wb.stream_id < wa.stream_id))
                {
                    best = b;
                }
            }
            const tmp = order[a];
            order[a] = order[best];
            order[best] = tmp;
        }

        for (order[0..streams.len]) |idx| {
            if (remaining == 0) break;
            var w = &active_slice[idx];
            if (w.draft_depth < w.cap_depth and w.marginal_gain > 0) {
                w.draft_depth += 1;
                expected_gain_scaled += w.marginal_gain;
                w.marginal_gain = nextGain(w.marginal_gain, w.accept_ema_bps);
                remaining -= 1;
            }
        }
    }

    while (remaining > 0) {
        var best_idx: ?usize = null;
        for (active_slice, 0..) |w, idx| {
            if (w.draft_depth >= w.cap_depth or w.marginal_gain == 0) continue;
            if (best_idx == null) {
                best_idx = idx;
                continue;
            }
            const cur = active_slice[best_idx.?];
            const better = if (w.marginal_gain != cur.marginal_gain)
                w.marginal_gain > cur.marginal_gain
            else if (w.accept_ema_bps != cur.accept_ema_bps)
                w.accept_ema_bps > cur.accept_ema_bps
            else if (w.draft_depth != cur.draft_depth)
                w.draft_depth < cur.draft_depth
            else
                w.stream_id < cur.stream_id;
            if (better) best_idx = idx;
        }
        const winner = best_idx orelse break;
        var w = &active_slice[winner];
        w.draft_depth += 1;
        expected_gain_scaled += w.marginal_gain;
        w.marginal_gain = nextGain(w.marginal_gain, w.accept_ema_bps);
        remaining -= 1;
    }

    var offset: u16 = 0;
    for (active_slice, 0..) |w, i| {
        const verify_tokens: u16 = if (w.active) 1 + w.draft_depth else 0;
        const capped = !w.active or (@as(u32, verify_tokens) == w.context_headroom);
        plan.slots[i] = .{
            .stream_id = w.stream_id,
            .draft_depth = w.draft_depth,
            .verify_tokens = verify_tokens,
            .token_offset = if (w.active) offset else 0,
            .capped_by_context = capped,
        };
        offset += verify_tokens;
    }

    plan.active_verify_tokens = offset;
    plan.graph_bucket_tokens = smallestBucketFor(config.buckets, offset);
    plan.pad_tokens = plan.graph_bucket_tokens - offset;
    plan.expected_accepted_milli = expected_gain_scaled / (GAIN_SCALE / 1000);
    return plan;
}
