// Sampler supporting greedy argmax, temperature, top-k, top-p, min-p, and repetition penalties.
const std = @import("std");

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

    // SplitMix64 generator.
    pub fn nextU64(self: *Rng) u64 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    pub fn nextF32(self: *Rng) f32 {
        return @as(f32, @floatFromInt(self.nextU64() >> 40)) * (1.0 / 16777216.0);
    }
};

pub const Cand = struct {
    id: u32,
    prob: f32,
};

pub const ArgmaxResult = struct {
    id: u32,
    max_val: f32,
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn isGreedyTemp(temp: f32) bool {
    return !std.math.isFinite(temp) or temp <= 1e-6;
}

inline fn sanitizeRepPenalty(rep: f32) f32 {
    return if (std.math.isFinite(rep) and rep > 0.0) rep else 1.0;
}

inline fn sanitizeLinearPenalty(pen: f32) f32 {
    return if (std.math.isFinite(pen)) pen else 0.0;
}

inline fn toF32(comptime T: type, raw: T) f32 {
    if (T == f32) return raw;
    if (T == u16) return bf16ToF32(raw);
    @compileError("unsupported logit type");
}

pub fn argmaxF32(logits: []const f32) ArgmaxResult {
    var best_id: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, idx| {
        if (std.math.isFinite(v) and v > best_val) {
            best_val = v;
            best_id = @intCast(idx);
        }
    }
    return .{ .id = best_id, .max_val = best_val };
}

pub fn argmaxBf16(logits_bf16: []const u16) ArgmaxResult {
    var best_id: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (logits_bf16, 0..) |raw, idx| {
        const v = bf16ToF32(raw);
        if (std.math.isFinite(v) and v > best_val) {
            best_val = v;
            best_id = @intCast(idx);
        }
    }
    return .{ .id = best_id, .max_val = best_val };
}

fn filterAndNormalize(cands: *std.ArrayList(Cand), params: SamplingParams) bool {
    if (cands.items.len == 0) return false;

    std.mem.sort(Cand, cands.items, {}, struct {
        fn lessThan(_: void, lhs: Cand, rhs: Cand) bool {
            if (lhs.prob != rhs.prob) return lhs.prob > rhs.prob;
            return lhs.id < rhs.id;
        }
    }.lessThan);

    var keep_len = cands.items.len;
    if (params.top_k > 0 and keep_len > params.top_k) {
        keep_len = params.top_k;
    }
    if (std.math.isFinite(params.min_p) and params.min_p > 0.0) {
        var cut_len: usize = 1;
        while (cut_len < keep_len and cands.items[cut_len].prob >= params.min_p) : (cut_len += 1) {}
        keep_len = cut_len;
    }
    cands.items.len = keep_len;

    var sum: f32 = 0.0;
    for (cands.items) |c| sum += c.prob;
    if (!std.math.isFinite(sum) or sum <= 0.0) {
        cands.items.len = 1;
        cands.items[0].prob = 1.0;
        return true;
    }
    const inv_sum = 1.0 / sum;
    for (cands.items) |*c| c.prob *= inv_sum;

    if (std.math.isFinite(params.top_p) and params.top_p < 1.0 and params.top_p > 0.0) {
        var cum: f32 = 0.0;
        var nuc_len: usize = 0;
        for (cands.items) |c| {
            cum += c.prob;
            nuc_len += 1;
            if (cum >= params.top_p) break;
        }
        cands.items.len = @max(1, nuc_len);
        sum = 0.0;
        for (cands.items) |c| sum += c.prob;
        if (std.math.isFinite(sum) and sum > 0.0) {
            const renorm = 1.0 / sum;
            for (cands.items) |*c| c.prob *= renorm;
        } else {
            cands.items.len = 1;
            cands.items[0].prob = 1.0;
        }
    }
    return true;
}

pub const SparseDist = struct {
    cands: std.ArrayList(Cand) = .empty,

    pub fn build(
        a: std.mem.Allocator,
        logits: []const f32,
        greedy_id: u32,
        max_val: f32,
        params: SamplingParams,
    ) !SparseDist {
        return buildTyped(f32, a, logits, greedy_id, max_val, params);
    }

    pub fn buildBf16(
        a: std.mem.Allocator,
        logits_bf16: []const u16,
        greedy_id: u32,
        max_val: f32,
        params: SamplingParams,
    ) !SparseDist {
        return buildTyped(u16, a, logits_bf16, greedy_id, max_val, params);
    }

    fn buildTyped(
        comptime T: type,
        a: std.mem.Allocator,
        logits: []const T,
        greedy_id: u32,
        max_val: f32,
        params: SamplingParams,
    ) !SparseDist {
        var dist = SparseDist{};
        errdefer dist.deinit(a);

        if (isGreedyTemp(params.temperature) or !std.math.isFinite(max_val)) {
            try dist.cands.append(a, .{ .id = greedy_id, .prob = 1.0 });
            return dist;
        }

        const temp = params.temperature;
        const inv_temp = 1.0 / temp;
        const clean_min_p = if (std.math.isFinite(params.min_p)) params.min_p else 0.0;
        const eff_min_p = @max(clean_min_p, 1e-5);
        const cutoff = max_val + temp * @log(eff_min_p);

        try dist.cands.ensureTotalCapacity(a, 256);
        for (logits, 0..) |raw, idx| {
            const v = toF32(T, raw);
            if (v >= cutoff and std.math.isFinite(v)) {
                const p = @exp((v - max_val) * inv_temp);
                if (std.math.isFinite(p) and p > 0.0) {
                    try dist.cands.append(a, .{ .id = @intCast(idx), .prob = p });
                }
            }
        }

        if (dist.cands.items.len == 0) {
            try dist.cands.append(a, .{ .id = greedy_id, .prob = 1.0 });
            return dist;
        }

        _ = filterAndNormalize(&dist.cands, params);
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

// Residual resampling from norm(max(0, P(v) - Q(v))).
pub fn sampleResidual(target: *const SparseDist, draft: *const SparseDist, rng: *Rng) u32 {
    if (target.cands.items.len == 0) return 0;
    var total_res: f32 = 0.0;
    for (target.cands.items) |tc| {
        const diff = tc.prob - draft.probOf(tc.id);
        if (diff > 0.0) total_res += diff;
    }
    if (!std.math.isFinite(total_res) or total_res <= 1e-12) return target.sample(rng);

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

fn sampleTypedWithPenalties(
    comptime T: type,
    a: std.mem.Allocator,
    logits: []const T,
    greedy_id: u32,
    max_val: f32,
    params: SamplingParams,
    rng: *Rng,
    seen_counts: ?*const std.AutoHashMap(u32, u32),
) !u32 {
    if (logits.len == 0) return 0;

    const rep = sanitizeRepPenalty(params.repetition_penalty);
    const freq_pen = sanitizeLinearPenalty(params.frequency_penalty);
    const pres_pen = sanitizeLinearPenalty(params.presence_penalty);
    const has_pen = seen_counts != null and (rep != 1.0 or freq_pen != 0.0 or pres_pen != 0.0);

    if (!has_pen) {
        if (isGreedyTemp(params.temperature) or !std.math.isFinite(max_val)) {
            return greedy_id;
        }
        var dist = try SparseDist.buildTyped(T, a, logits, greedy_id, max_val, params);
        defer dist.deinit(a);
        return dist.sample(rng);
    }

    const counts = seen_counts.?;

    var adj_max: f32 = -std.math.inf(f32);
    var adj_greedy: u32 = greedy_id;
    for (logits, 0..) |raw, idx| {
        var v = toF32(T, raw);
        if (!std.math.isFinite(v)) continue;
        if (counts.get(@intCast(idx))) |cnt| {
            if (cnt > 0) {
                if (rep != 1.0) {
                    v = if (v > 0.0) v / rep else v * rep;
                }
                v -= pres_pen + freq_pen * @as(f32, @floatFromInt(cnt));
            }
        }
        if (std.math.isFinite(v) and v > adj_max) {
            adj_max = v;
            adj_greedy = @intCast(idx);
        }
    }

    if (isGreedyTemp(params.temperature) or !std.math.isFinite(adj_max)) {
        return adj_greedy;
    }

    var dist = SparseDist{};
    defer dist.deinit(a);
    const temp = params.temperature;
    const inv_temp = 1.0 / temp;
    const clean_min_p = if (std.math.isFinite(params.min_p)) params.min_p else 0.0;
    const eff_min_p = @max(clean_min_p, 1e-5);
    const cutoff = adj_max + temp * @log(eff_min_p);

    try dist.cands.ensureTotalCapacity(a, 256);
    for (logits, 0..) |raw, idx| {
        var v = toF32(T, raw);
        if (!std.math.isFinite(v)) continue;
        if (counts.get(@intCast(idx))) |cnt| {
            if (cnt > 0) {
                if (rep != 1.0) {
                    v = if (v > 0.0) v / rep else v * rep;
                }
                v -= pres_pen + freq_pen * @as(f32, @floatFromInt(cnt));
            }
        }
        if (std.math.isFinite(v) and v >= cutoff) {
            const p = @exp((v - adj_max) * inv_temp);
            if (std.math.isFinite(p) and p > 0.0) {
                try dist.cands.append(a, .{ .id = @intCast(idx), .prob = p });
            }
        }
    }
    if (!filterAndNormalize(&dist.cands, params)) return adj_greedy;
    return dist.sample(rng);
}

pub fn sampleLogits(
    a: std.mem.Allocator,
    logits: []const f32,
    greedy_id: u32,
    max_val: f32,
    params: SamplingParams,
    rng: *Rng,
) !u32 {
    if (isGreedyTemp(params.temperature) or !std.math.isFinite(max_val)) {
        return greedy_id;
    }
    var dist = try SparseDist.build(a, logits, greedy_id, max_val, params);
    defer dist.deinit(a);
    return dist.sample(rng);
}

pub fn sampleLogitsWithPenalties(
    a: std.mem.Allocator,
    logits: []const f32,
    greedy_id: u32,
    max_val: f32,
    params: SamplingParams,
    rng: *Rng,
    seen_counts: ?*const std.AutoHashMap(u32, u32),
) !u32 {
    return sampleTypedWithPenalties(f32, a, logits, greedy_id, max_val, params, rng, seen_counts);
}

pub fn sampleF32(
    a: std.mem.Allocator,
    logits: []const f32,
    params: SamplingParams,
    rng: *Rng,
    seen_counts: ?*const std.AutoHashMap(u32, u32),
) !u32 {
    if (logits.len == 0) return 0;
    const rep = sanitizeRepPenalty(params.repetition_penalty);
    const freq_pen = sanitizeLinearPenalty(params.frequency_penalty);
    const pres_pen = sanitizeLinearPenalty(params.presence_penalty);
    const has_pen = seen_counts != null and (rep != 1.0 or freq_pen != 0.0 or pres_pen != 0.0);
    if (has_pen) {
        return sampleTypedWithPenalties(f32, a, logits, 0, -std.math.inf(f32), params, rng, seen_counts);
    }
    const top = argmaxF32(logits);
    return sampleLogits(a, logits, top.id, top.max_val, params, rng);
}

pub fn sampleLogitsBf16(
    a: std.mem.Allocator,
    logits_bf16: []const u16,
    greedy_id: u32,
    max_val: f32,
    params: SamplingParams,
    rng: *Rng,
) !u32 {
    if (isGreedyTemp(params.temperature) or !std.math.isFinite(max_val)) {
        return greedy_id;
    }
    var dist = try SparseDist.buildBf16(a, logits_bf16, greedy_id, max_val, params);
    defer dist.deinit(a);
    return dist.sample(rng);
}

pub fn sampleLogitsWithPenaltiesBf16(
    a: std.mem.Allocator,
    logits_bf16: []const u16,
    greedy_id: u32,
    max_val: f32,
    params: SamplingParams,
    rng: *Rng,
    seen_counts: ?*const std.AutoHashMap(u32, u32),
) !u32 {
    return sampleTypedWithPenalties(u16, a, logits_bf16, greedy_id, max_val, params, rng, seen_counts);
}
test {
    _ = @import("sampler_edge_test.zig");
}
