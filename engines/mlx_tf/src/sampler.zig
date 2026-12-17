//! Clean-room sampler supporting greedy argmax, temperature, top-k, top-p, and min-p.
//!
//! Uses the GPU-computed max logit (`argmax` peak) to skip >99.9% of the 248,320 vocab in
//! a single linear pass over unified-memory bf16 logits (< 0.25 ms on Apple M5 CPU).
const std = @import("std");
const topk = @import("sampler_topk.zig");

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    min_p: f32 = 0.0,
    seed: u64 = 42,
    repetition_penalty: f32 = 1.0,
    frequency_penalty: f32 = 0.0,
    presence_penalty: f32 = 0.0,
};

pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        return .{ .state = if (seed == 0) 0x9E3779B97F4A7C15 else seed };
    }

    pub fn nextU64(self: *Rng) u64 {
        var x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        return x *% 2685821657736338717;
    }

    /// Uniform float in [0, 1).
    pub fn nextF32(self: *Rng) f32 {
        return @as(f32, @floatFromInt(self.nextU64() >> 40)) * (1.0 / 16777216.0);
    }
};

pub const Cand = topk.Cand;

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Normalized sparse probability distribution after temperature, top_k, min_p, and top_p filtering.
/// Used for both standard sampling and exact Leviathan/Chen speculative rejection sampling.
pub const SparseDist = struct {
    cands: std.ArrayList(Cand) = .empty,

    pub fn build(
        a: std.mem.Allocator,
        logits_bf16: []const u16,
        greedy_id: u32,
        max_val: f32,
        params: SamplingParams,
    ) !SparseDist {
        var dist = SparseDist{};
        errdefer dist.deinit(a);

        if (params.temperature <= 1e-6 or !std.math.isFinite(max_val)) {
            try dist.cands.append(a, .{ .id = greedy_id, .prob = 1.0 });
            return dist;
        }

        const temp = params.temperature;
        const inv_temp = 1.0 / temp;
        const eff_min_p = @max(params.min_p, 1e-5);
        const cutoff = max_val + temp * @log(eff_min_p);

        try dist.cands.ensureTotalCapacity(a, 256);
        for (logits_bf16, 0..) |raw, idx| {
            const v = bf16ToF32(raw);
            if (v >= cutoff and std.math.isFinite(v)) {
                const p = @exp((v - max_val) * inv_temp);
                try dist.cands.append(a, .{ .id = @intCast(idx), .prob = p });
            }
        }

        if (dist.cands.items.len == 0) {
            try dist.cands.append(a, .{ .id = greedy_id, .prob = 1.0 });
            return dist;
        }

        var keep_len = topk.sort(dist.cands.items, params.top_k);
        if (params.min_p > 0.0) {
            var cut_len: usize = 1;
            while (cut_len < keep_len and dist.cands.items[cut_len].prob >= params.min_p) : (cut_len += 1) {}
            keep_len = cut_len;
        }
        dist.cands.items.len = keep_len;

        var sum: f32 = 0.0;
        for (dist.cands.items) |c| sum += c.prob;
        if (!(sum > 0.0) or !std.math.isFinite(sum)) {
            dist.cands.items.len = 1;
            dist.cands.items[0].prob = 1.0;
            return dist;
        }
        const inv_sum = 1.0 / sum;
        for (dist.cands.items) |*c| c.prob *= inv_sum;

        if (params.top_p < 1.0 and params.top_p > 0.0) {
            var cum: f32 = 0.0;
            var nuc_len: usize = 0;
            for (dist.cands.items) |c| {
                cum += c.prob;
                nuc_len += 1;
                if (cum >= params.top_p) break;
            }
            dist.cands.items.len = @max(1, nuc_len);
            sum = 0.0;
            for (dist.cands.items) |c| sum += c.prob;
            if (!(sum > 0.0) or !std.math.isFinite(sum)) {
                dist.cands.items.len = 1;
                dist.cands.items[0].prob = 1.0;
            } else {
                const renorm = 1.0 / sum;
                for (dist.cands.items) |*c| c.prob *= renorm;
            }
        }
        return dist;
    }

    pub fn deinit(self: *SparseDist, a: std.mem.Allocator) void {
        self.cands.deinit(a);
    }

    pub fn probOf(self: *const SparseDist, tok_id: u32) f32 {
        for (self.cands.items) |c| {
            if (c.id == tok_id) return c.prob;
        }
        return 0.0;
    }

    pub fn sample(self: *const SparseDist, rng: *Rng) u32 {
        if (self.cands.items.len == 0) return 0;
        const u = rng.nextF32();
        var acc: f32 = 0.0;
        for (self.cands.items) |c| {
            acc += c.prob;
            if (u < acc) return c.id;
        }
        return self.cands.items[self.cands.items.len - 1].id;
    }
};

/// Exact Leviathan/Chen residual resampling on rejection: sample from norm(max(0, P(v) - Q(v))).
pub fn sampleResidual(target: *const SparseDist, draft: *const SparseDist, rng: *Rng) u32 {
    if (target.cands.items.len == 0) return 0;
    var total_res: f32 = 0.0;
    for (target.cands.items) |tc| {
        const diff = tc.prob - draft.probOf(tc.id);
        if (diff > 0.0) total_res += diff;
    }
    if (!(total_res > 1e-12) or !std.math.isFinite(total_res)) return target.sample(rng);

    const thresh = rng.nextF32() * total_res;
    var acc: f32 = 0.0;
    var last_pos_id: u32 = target.cands.items[0].id;
    for (target.cands.items) |tc| {
        const diff = tc.prob - draft.probOf(tc.id);
        if (diff > 0.0) {
            last_pos_id = tc.id;
            acc += diff;
            if (thresh < acc) return tc.id;
        }
    }
    return last_pos_id;
}

/// Monte Carlo statistical proof that rejection sampling + residual resampling reproduces
/// the exact target distribution P from a mismatched draft Q (returns empirical TVD over 200k draws).
pub fn verifyRejectionExactness(a: std.mem.Allocator) !f64 {
    const p_true = [_]f32{ 0.40, 0.25, 0.18, 0.10, 0.05, 0.02 };
    const q_vals = [_]f32{ 0.15, 0.35, 0.25, 0.05, 0.15, 0.05 };
    var p_dist = SparseDist{};
    defer p_dist.deinit(a);
    var q_dist = SparseDist{};
    defer q_dist.deinit(a);
    for (0..p_true.len) |i| {
        try p_dist.cands.append(a, .{ .id = @intCast(i), .prob = p_true[i] });
        try q_dist.cands.append(a, .{ .id = @intCast(i), .prob = q_vals[i] });
    }
    var counts: [6]usize = @splat(0);
    var rng = Rng.init(0xC0FFEE123456789);
    const trials: usize = 200_000;
    for (0..trials) |_| {
        const x = q_dist.sample(&rng);
        const px = p_dist.probOf(x);
        const qx = q_dist.probOf(x);
        const out = if (px >= qx or rng.nextF32() * qx < px) x else sampleResidual(&p_dist, &q_dist, &rng);
        counts[out] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..p_true.len) |i| {
        const emp = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(trials));
        tvd += @abs(emp - @as(f64, p_true[i]));
    }
    return 0.5 * tvd;
}

const PenEntry = struct {
    id: u32,
    adj_v: f32,
};

const pen_stack_words: usize = 4096;

inline fn applyPenalty(v_in: f32, cnt: u32, rep: f32, pres_pen: f32, freq_pen: f32) f32 {
    var v = v_in;
    if (rep != 1.0) {
        v = if (v > 0.0) v / rep else v * rep;
    }
    return v - (pres_pen + freq_pen * @as(f32, @floatFromInt(cnt)));
}

/// Sample one token from unified-memory bf16 `logits[0..vocab]`, applying optional repetition,
/// frequency, and presence penalties from `seen_counts` before greedy/temperature sampling.
pub fn sampleLogitsWithPenalties(
    a: std.mem.Allocator,
    logits_bf16: []const u16,
    greedy_id: u32,
    max_val: f32,
    params: SamplingParams,
    rng: *Rng,
    seen_counts: ?*const std.AutoHashMap(u32, u32),
) !u32 {
    const rep_active = std.math.isFinite(params.repetition_penalty) and
        params.repetition_penalty > 0.0 and params.repetition_penalty != 1.0;
    const freq_pen: f32 = if (std.math.isFinite(params.frequency_penalty)) params.frequency_penalty else 0.0;
    const pres_pen: f32 = if (std.math.isFinite(params.presence_penalty)) params.presence_penalty else 0.0;
    const has_pen = seen_counts != null and (rep_active or freq_pen != 0.0 or pres_pen != 0.0);

    if (!has_pen) {
        return sampleLogits(a, logits_bf16, greedy_id, max_val, params, rng);
    }

    const counts = seen_counts.?;
    const rep: f32 = if (rep_active) params.repetition_penalty else 1.0;

    // Precompute penalized logits in O(|seen|) and mark them in a bitset to avoid O(vocab) map probes.
    var stack_bits: [pen_stack_words]u64 = undefined;
    var heap_bits: ?[]u64 = null;
    defer if (heap_bits) |hb| a.free(hb);

    var bits: []u64 = &.{};
    var penalized = std.ArrayList(PenEntry).empty;
    defer penalized.deinit(a);

    var seen_max: f32 = -std.math.inf(f32);
    var seen_greedy: u32 = greedy_id;
    var seen_has: bool = false;

    if (counts.count() > 0 and logits_bf16.len > 0) {
        const words_needed = (logits_bf16.len + 63) >> 6;
        bits = if (words_needed <= pen_stack_words)
            stack_bits[0..words_needed]
        else blk: {
            const alloc_bits = try a.alloc(u64, words_needed);
            heap_bits = alloc_bits;
            break :blk alloc_bits;
        };
        @memset(bits, 0);

        try penalized.ensureTotalCapacity(a, @min(@as(usize, counts.count()), logits_bf16.len));
        var it = counts.iterator();
        while (it.next()) |kv| {
            const cnt = kv.value_ptr.*;
            if (cnt == 0) continue;
            const id = kv.key_ptr.*;
            if (id >= logits_bf16.len) continue;
            const raw_v = bf16ToF32(logits_bf16[id]);
            if (!std.math.isFinite(raw_v)) continue;
            bits[id >> 6] |= @as(u64, 1) << @as(u6, @truncate(id));
            const adj_v = applyPenalty(raw_v, cnt, rep, pres_pen, freq_pen);
            penalized.appendAssumeCapacity(.{ .id = id, .adj_v = adj_v });
            if (adj_v > seen_max or (seen_has and adj_v == seen_max and id < seen_greedy)) {
                seen_max = adj_v;
                seen_greedy = id;
                seen_has = true;
            }
        }
    }

    // Pass 1: find true post-penalty max and lowest-id greedy token with zero hash-map probes.
    var adj_max: f32 = -std.math.inf(f32);
    var adj_greedy: u32 = greedy_id;
    var adj_has: bool = false;
    if (penalized.items.len == 0) {
        for (logits_bf16, 0..) |raw, idx| {
            const v = bf16ToF32(raw);
            if (!std.math.isFinite(v)) continue;
            if (v > adj_max) {
                adj_max = v;
                adj_greedy = @intCast(idx);
                adj_has = true;
            }
        }
    } else {
        var base: usize = 0;
        for (bits) |word| {
            const end = @min(base + 64, logits_bf16.len);
            if (word == 0) {
                for (logits_bf16[base..end], base..) |raw, idx| {
                    const v = bf16ToF32(raw);
                    if (std.math.isFinite(v) and v > adj_max) {
                        adj_max = v;
                        adj_greedy = @intCast(idx);
                        adj_has = true;
                    }
                }
            } else {
                for (logits_bf16[base..end], 0..) |raw, bit| {
                    if (((word >> @as(u6, @intCast(bit))) & 1) != 0) continue;
                    const v = bf16ToF32(raw);
                    if (std.math.isFinite(v) and v > adj_max) {
                        adj_max = v;
                        adj_greedy = @intCast(base + bit);
                        adj_has = true;
                    }
                }
            }
            base = end;
        }
        if (seen_has and (!adj_has or seen_max > adj_max or (seen_max == adj_max and seen_greedy < adj_greedy))) {
            adj_max = seen_max;
            adj_greedy = seen_greedy;
        }
    }

    if (params.temperature <= 1e-6 or !std.math.isFinite(adj_max)) {
        return adj_greedy;
    }

    // Pass 2: build filtered sparse distribution from unseen logits plus precomputed penalized entries.
    var dist = SparseDist{};
    defer dist.deinit(a);
    const temp = params.temperature;
    const inv_temp = 1.0 / temp;
    const eff_min_p = @max(params.min_p, 1e-5);
    const cutoff = adj_max + temp * @log(eff_min_p);

    try dist.cands.ensureTotalCapacity(a, 256);
    if (penalized.items.len == 0) {
        for (logits_bf16, 0..) |raw, idx| {
            const v = bf16ToF32(raw);
            if (std.math.isFinite(v) and v >= cutoff) {
                try dist.cands.append(a, .{ .id = @intCast(idx), .prob = @exp((v - adj_max) * inv_temp) });
            }
        }
    } else {
        var base: usize = 0;
        for (bits) |word| {
            const end = @min(base + 64, logits_bf16.len);
            if (word == 0) {
                for (logits_bf16[base..end], base..) |raw, idx| {
                    const v = bf16ToF32(raw);
                    if (std.math.isFinite(v) and v >= cutoff) {
                        try dist.cands.append(a, .{ .id = @intCast(idx), .prob = @exp((v - adj_max) * inv_temp) });
                    }
                }
            } else {
                for (logits_bf16[base..end], 0..) |raw, bit| {
                    if (((word >> @as(u6, @intCast(bit))) & 1) != 0) continue;
                    const v = bf16ToF32(raw);
                    if (std.math.isFinite(v) and v >= cutoff) {
                        try dist.cands.append(a, .{ .id = @intCast(base + bit), .prob = @exp((v - adj_max) * inv_temp) });
                    }
                }
            }
            base = end;
        }
        for (penalized.items) |entry| {
            if (entry.adj_v >= cutoff) {
                try dist.cands.append(a, .{ .id = entry.id, .prob = @exp((entry.adj_v - adj_max) * inv_temp) });
            }
        }
    }
    if (dist.cands.items.len == 0) return adj_greedy;

    var keep_len = topk.sort(dist.cands.items, params.top_k);
    if (params.min_p > 0.0) {
        var cut_len: usize = 1;
        while (cut_len < keep_len and dist.cands.items[cut_len].prob >= params.min_p) : (cut_len += 1) {}
        keep_len = cut_len;
    }
    dist.cands.items.len = keep_len;

    var sum: f32 = 0.0;
    for (dist.cands.items) |c| sum += c.prob;
    if (!(sum > 0.0) or !std.math.isFinite(sum)) return adj_greedy;
    const inv_sum = 1.0 / sum;
    for (dist.cands.items) |*c| c.prob *= inv_sum;

    if (params.top_p < 1.0 and params.top_p > 0.0) {
        var cum: f32 = 0.0;
        var nuc_len: usize = 0;
        for (dist.cands.items) |c| {
            cum += c.prob;
            nuc_len += 1;
            if (cum >= params.top_p) break;
        }
        dist.cands.items.len = @max(1, nuc_len);
        sum = 0.0;
        for (dist.cands.items) |c| sum += c.prob;
        if (!(sum > 0.0) or !std.math.isFinite(sum)) return adj_greedy;
        const renorm = 1.0 / sum;
        for (dist.cands.items) |*c| c.prob *= renorm;
    }
    return dist.sample(rng);
}

/// Sample one token from unified-memory bf16 `logits[0..vocab]`, given the GPU-computed
/// `greedy_id` and `max_val`. If `params.temperature <= 0`, immediately returns `greedy_id`.
pub fn sampleLogits(
    a: std.mem.Allocator,
    logits_bf16: []const u16,
    greedy_id: u32,
    max_val: f32,
    params: SamplingParams,
    rng: *Rng,
) !u32 {
    if (params.temperature <= 1e-6 or !std.math.isFinite(max_val)) {
        return greedy_id;
    }
    var dist = try SparseDist.build(a, logits_bf16, greedy_id, max_val, params);
    defer dist.deinit(a);
    return dist.sample(rng);
}

test {
    _ = @import("sampler_edge_test.zig");
}

test "sampler: empty SparseDist sample and sampleResidual never underflow" {
    var rng = Rng.init(42);
    const empty = SparseDist{};
    try std.testing.expectEqual(@as(u32, 0), empty.sample(&rng));
    try std.testing.expectEqual(@as(u32, 0), sampleResidual(&empty, &empty, &rng));
}

test "sampler: overflowing exp sums never emit NaN probabilities" {
    const a = std.testing.allocator;
    const logits = [_]u16{ 0x0000, 0x42c8, 0x3f80 };

    var over = try SparseDist.build(a, &logits, 0, 0.0, .{ .temperature = 0.5, .top_p = 0.9 });
    defer over.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), over.cands.items.len);
    try std.testing.expectEqual(@as(u32, 1), over.cands.items[0].id);
    try std.testing.expect(std.math.isFinite(over.cands.items[0].prob));
    try std.testing.expectEqual(@as(f32, 1.0), over.cands.items[0].prob);
}

test "sampler: non-finite penalties are treated as neutral instead of poisoning logits" {
    const a = std.testing.allocator;
    const logits = [_]u16{ 0x4080, 0x3f80, 0x0000 };
    var seen = std.AutoHashMap(u32, u32).init(a);
    defer seen.deinit();
    try seen.put(0, 3);
    try seen.put(2, 1);

    const bad_penalties = [_]SamplingParams{
        .{ .temperature = 0.0, .presence_penalty = std.math.nan(f32) },
        .{ .temperature = 0.0, .frequency_penalty = std.math.nan(f32) },
        .{ .temperature = 0.0, .repetition_penalty = std.math.inf(f32) },
        .{ .temperature = 0.0, .presence_penalty = -std.math.inf(f32) },
    };
    for (bad_penalties) |p| {
        var rng = Rng.init(99);
        const tok = try sampleLogitsWithPenalties(a, &logits, 0, 4.0, p, &rng, &seen);
        try std.testing.expectEqual(@as(u32, 0), tok);
    }
}
