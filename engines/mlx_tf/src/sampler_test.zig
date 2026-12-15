// Host tests proving bit-exact parity and O(|seen|) penalty lookup for sampler.zig.
const std = @import("std");
const sampler = @import("sampler.zig");

const sampler_src = @embedFile("sampler.zig");

fn f32ToBf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const SampleOutcome = struct {
    tok: u32,
    rng_state: u64,
};

// Reference pre-optimization implementation scanning logits with counts.get on every token.
fn legacySampleLogitsWithPenalties(
    a: std.mem.Allocator,
    logits_bf16: []const u16,
    greedy_id: u32,
    max_val: f32,
    params: sampler.SamplingParams,
    rng: *sampler.Rng,
    seen_counts: ?*const std.AutoHashMap(u32, u32),
) !u32 {
    const has_pen = seen_counts != null and
        ((params.repetition_penalty != 1.0 and params.repetition_penalty > 0.0) or
            params.frequency_penalty != 0.0 or params.presence_penalty != 0.0);

    if (!has_pen) {
        return sampler.sampleLogits(a, logits_bf16, greedy_id, max_val, params, rng);
    }

    const counts = seen_counts.?;
    const rep = if (params.repetition_penalty > 0.0) params.repetition_penalty else 1.0;

    var adj_max: f32 = -std.math.inf(f32);
    var adj_greedy: u32 = greedy_id;
    for (logits_bf16, 0..) |raw, idx| {
        var v = bf16ToF32(raw);
        if (!std.math.isFinite(v)) continue;
        if (counts.get(@intCast(idx))) |cnt| {
            if (cnt > 0) {
                if (rep != 1.0) {
                    v = if (v > 0.0) v / rep else v * rep;
                }
                v -= params.presence_penalty + params.frequency_penalty * @as(f32, @floatFromInt(cnt));
            }
        }
        if (v > adj_max) {
            adj_max = v;
            adj_greedy = @intCast(idx);
        }
    }

    if (params.temperature <= 1e-6 or !std.math.isFinite(adj_max)) {
        return adj_greedy;
    }

    var dist = sampler.SparseDist{};
    defer dist.deinit(a);
    const temp = params.temperature;
    const inv_temp = 1.0 / temp;
    const eff_min_p = @max(params.min_p, 1e-5);
    const cutoff = adj_max + temp * @log(eff_min_p);

    try dist.cands.ensureTotalCapacity(a, 256);
    for (logits_bf16, 0..) |raw, idx| {
        var v = bf16ToF32(raw);
        if (!std.math.isFinite(v)) continue;
        if (counts.get(@intCast(idx))) |cnt| {
            if (cnt > 0) {
                if (rep != 1.0) {
                    v = if (v > 0.0) v / rep else v * rep;
                }
                v -= params.presence_penalty + params.frequency_penalty * @as(f32, @floatFromInt(cnt));
            }
        }
        if (v >= cutoff) {
            try dist.cands.append(a, .{ .id = @intCast(idx), .prob = @exp((v - adj_max) * inv_temp) });
        }
    }
    if (dist.cands.items.len == 0) return adj_greedy;

    std.mem.sort(sampler.Cand, dist.cands.items, {}, struct {
        fn lessThan(_: void, lhs: sampler.Cand, rhs: sampler.Cand) bool {
            if (lhs.prob != rhs.prob) return lhs.prob > rhs.prob;
            return lhs.id < rhs.id;
        }
    }.lessThan);

    var keep_len = dist.cands.items.len;
    if (params.top_k > 0 and keep_len > params.top_k) keep_len = params.top_k;
    if (params.min_p > 0.0) {
        var cut_len: usize = 1;
        while (cut_len < keep_len and dist.cands.items[cut_len].prob >= params.min_p) : (cut_len += 1) {}
        keep_len = cut_len;
    }
    dist.cands.items.len = keep_len;

    var sum: f32 = 0.0;
    for (dist.cands.items) |c| sum += c.prob;
    if (sum <= 0.0) return adj_greedy;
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
        const renorm = 1.0 / sum;
        for (dist.cands.items) |*c| c.prob *= renorm;
    }
    return dist.sample(rng);
}

fn checkParity(
    a: std.mem.Allocator,
    logits: []const u16,
    greedy_id: u32,
    max_val: f32,
    params: sampler.SamplingParams,
    seed: u64,
    seen: ?*const std.AutoHashMap(u32, u32),
) !SampleOutcome {
    var rng_ref = sampler.Rng.init(seed);
    var rng_opt = sampler.Rng.init(seed);
    const ref_tok = try legacySampleLogitsWithPenalties(a, logits, greedy_id, max_val, params, &rng_ref, seen);
    const opt_tok = try sampler.sampleLogitsWithPenalties(a, logits, greedy_id, max_val, params, &rng_opt, seen);
    try std.testing.expectEqual(ref_tok, opt_tok);
    try std.testing.expectEqual(rng_ref.state, rng_opt.state);
    return .{ .tok = opt_tok, .rng_state = rng_opt.state };
}

fn fillLogits(logits: []u16, seed: u64) struct { greedy: u32, max_v: f32 } {
    var rng = sampler.Rng.init(seed);
    var best_id: u32 = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |*slot, idx| {
        const raw_f = (rng.nextF32() - 0.5) * 16.0;
        const bits = f32ToBf16(raw_f);
        slot.* = bits;
        const v = bf16ToF32(bits);
        if (v > best_v) {
            best_v = v;
            best_id = @intCast(idx);
        }
    }
    return .{ .greedy = best_id, .max_v = best_v };
}

test "sampler source contract avoids per-vocab counts.get lookups in sampleLogitsWithPenalties" {
    const start_marker = "pub fn sampleLogitsWithPenalties(";
    const end_marker = "pub fn sampleLogits(";
    const start = std.mem.indexOf(u8, sampler_src, start_marker) orelse return error.MissingFn;
    const end = std.mem.indexOfPos(u8, sampler_src, start, end_marker) orelse return error.MissingEnd;
    const body = sampler_src[start..end];
    try std.testing.expect(std.mem.indexOf(u8, body, "counts.get(") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "counts.iterator()") != null);
}

test "sampler parity across word boundaries and penalty combinations" {
    const a = std.testing.allocator;
    const sizes = [_]usize{ 0, 1, 16, 63, 64, 65, 127, 128, 129, 1024, 8192 };
    const param_sets = [_]sampler.SamplingParams{
        .{ .temperature = 0.0, .repetition_penalty = 1.25 },
        .{ .temperature = 0.0, .repetition_penalty = 0.7, .frequency_penalty = -0.2, .presence_penalty = -0.3 },
        .{ .temperature = 0.7, .top_k = 40, .top_p = 0.9, .min_p = 0.05, .repetition_penalty = 1.15, .frequency_penalty = 0.2, .presence_penalty = 0.4 },
        .{ .temperature = 1.2, .top_k = 0, .top_p = 1.0, .min_p = 0.0, .repetition_penalty = 0.8, .frequency_penalty = 0.1, .presence_penalty = 0.0 },
        .{ .temperature = 0.4, .top_k = 5, .top_p = 0.5, .min_p = 0.1, .repetition_penalty = 1.0, .frequency_penalty = 0.0, .presence_penalty = 1.5 },
        .{ .temperature = 0.8, .top_k = 32, .top_p = 0.95, .min_p = 0.02, .repetition_penalty = 1.0, .frequency_penalty = 0.0, .presence_penalty = 0.0 },
    };

    for (sizes, 0..) |vocab_len, s_idx| {
        const logits = try a.alloc(u16, vocab_len);
        defer a.free(logits);
        const info = fillLogits(logits, 0x1000 + s_idx * 97);

        var seen = std.AutoHashMap(u32, u32).init(a);
        defer seen.deinit();
        if (vocab_len > 0) {
            try seen.put(info.greedy, 3);
            try seen.put(0, 1);
            try seen.put(@intCast(vocab_len - 1), 5);
            if (vocab_len > 64) try seen.put(64, 2);
            if (vocab_len > 63) try seen.put(63, 0);
        }
        // Include out-of-range ids to verify safe bounds filtering.
        try seen.put(@intCast(vocab_len + 17), 4);
        try seen.put(std.math.maxInt(u32), 2);

        for (param_sets, 0..) |params, p_idx| {
            _ = try checkParity(a, logits, info.greedy, info.max_v, params, 0x55AA + s_idx * 13 + p_idx, &seen);
            _ = try checkParity(a, logits, info.greedy, info.max_v, params, 0x9933 + s_idx * 13 + p_idx, null);
        }

        // Empty seen_counts map with active penalties must match legacy scan exactly.
        var empty_seen = std.AutoHashMap(u32, u32).init(a);
        defer empty_seen.deinit();
        _ = try checkParity(a, logits, info.greedy, info.max_v, param_sets[2], 0xCAFE + s_idx, &empty_seen);
    }
}

test "sampler parity on heap-bitset fallback above 262144 vocab" {
    const a = std.testing.allocator;
    const vocab_len: usize = 262_200;
    const logits = try a.alloc(u16, vocab_len);
    defer a.free(logits);
    @memset(logits, f32ToBf16(-12.0));

    // Place competing peaks both below and above the 262,144 stack-bitset boundary.
    logits[42] = f32ToBf16(6.0);
    logits[262_143] = f32ToBf16(5.5);
    logits[262_144] = f32ToBf16(6.5);
    logits[262_199] = f32ToBf16(6.25);

    var seen = std.AutoHashMap(u32, u32).init(a);
    defer seen.deinit();
    try seen.put(262_144, 4);
    try seen.put(42, 1);
    try seen.put(262_199, 2);
    try seen.put(300_000, 9);

    const greedy_params = sampler.SamplingParams{
        .temperature = 0.0,
        .repetition_penalty = 1.4,
        .frequency_penalty = 0.3,
        .presence_penalty = 0.5,
    };
    _ = try checkParity(a, logits, 262_144, 6.5, greedy_params, 101, &seen);

    const samp_params = sampler.SamplingParams{
        .temperature = 0.8,
        .top_k = 16,
        .top_p = 0.9,
        .min_p = 0.05,
        .repetition_penalty = 1.4,
        .frequency_penalty = 0.3,
        .presence_penalty = 0.5,
    };
    for (0..8) |draw| {
        _ = try checkParity(a, logits, 262_144, 6.5, samp_params, 1000 + draw, &seen);
    }
}

test "sampler exact tie-breaking between seen and unseen tokens and zero signs" {
    const a = std.testing.allocator;
    var logits: [16]u16 = undefined;
    @memset(&logits, f32ToBf16(-10.0));

    // Seen ids 10, 4, 7 all become 3.0 after subtracting presence_penalty=1.0; lowest id 4 must win.
    logits[10] = f32ToBf16(4.0);
    logits[4] = f32ToBf16(4.0);
    logits[7] = f32ToBf16(4.0);
    // Unseen id 6 also equals 3.0; seen id 4 < 6 so 4 wins.
    logits[6] = f32ToBf16(3.0);

    var seen = std.AutoHashMap(u32, u32).init(a);
    defer seen.deinit();
    try seen.put(10, 1);
    try seen.put(7, 1);
    try seen.put(4, 1);

    const p_greedy = sampler.SamplingParams{ .temperature = 0.0, .presence_penalty = 1.0 };
    const out_a = try checkParity(a, &logits, 10, 4.0, p_greedy, 7, &seen);
    try std.testing.expectEqual(@as(u32, 4), out_a.tok);

    // Unseen id 2 equals 3.0; unseen id 2 < seen id 4 so 2 wins.
    logits[2] = f32ToBf16(3.0);
    const out_b = try checkParity(a, &logits, 10, 4.0, p_greedy, 7, &seen);
    try std.testing.expectEqual(@as(u32, 2), out_b.tok);

    // Sampled tie-breaking with top_k=2 must match sorted (prob desc, id asc) exactly.
    const p_samp = sampler.SamplingParams{ .temperature = 0.7, .top_k = 2, .presence_penalty = 1.0 };
    for (0..12) |seed| {
        _ = try checkParity(a, &logits, 10, 4.0, p_samp, 500 + seed, &seen);
    }

    // Signed zero tie: -0.0 at id 1 (seen) vs +0.0 at id 3 (unseen).
    @memset(&logits, f32ToBf16(-5.0));
    logits[1] = f32ToBf16(-0.0);
    logits[3] = f32ToBf16(0.0);
    seen.clearRetainingCapacity();
    try seen.put(1, 1);
    const out_z = try checkParity(a, &logits, 3, 0.0, .{ .temperature = 0.0, .repetition_penalty = 1.5 }, 11, &seen);
    try std.testing.expectEqual(@as(u32, 1), out_z.tok);
}

test "sampler non-finite logits and penalty overflow/underflow parity" {
    const a = std.testing.allocator;
    const nan_bf16: u16 = 0x7FC0;
    const pos_inf_bf16: u16 = 0x7F80;
    const neg_inf_bf16: u16 = 0xFF80;

    // All non-finite logits must return caller greedy_id without advancing RNG.
    const all_bad = [_]u16{ nan_bf16, pos_inf_bf16, neg_inf_bf16, nan_bf16 };
    var seen = std.AutoHashMap(u32, u32).init(a);
    defer seen.deinit();
    try seen.put(0, 2);
    try seen.put(1, 1);
    const p = sampler.SamplingParams{ .temperature = 0.8, .repetition_penalty = 1.2, .presence_penalty = 0.5 };
    const out_bad = try checkParity(a, &all_bad, 2, -std.math.inf(f32), p, 99, &seen);
    try std.testing.expectEqual(@as(u32, 2), out_bad.tok);

    // Penalty underflow to -inf on the only finite token must not overwrite fallback greedy_id.
    const underflow_logits = [_]u16{ nan_bf16, f32ToBf16(-3.0e38), nan_bf16 };
    seen.clearRetainingCapacity();
    try seen.put(1, 1);
    const p_under = sampler.SamplingParams{ .temperature = 0.8, .presence_penalty = 3.0e38 };
    const out_under = try checkParity(a, &underflow_logits, 2, -3.0e38, p_under, 77, &seen);
    try std.testing.expectEqual(@as(u32, 2), out_under.tok);

    // Penalty overflow to +inf on two seen tokens must return lowest id without advancing RNG.
    const over_logits = [_]u16{ f32ToBf16(1.0), f32ToBf16(1.0e30), f32ToBf16(1.0e30) };
    seen.clearRetainingCapacity();
    try seen.put(2, 1);
    try seen.put(1, 1);
    const p_over = sampler.SamplingParams{ .temperature = 0.8, .repetition_penalty = 1.0e-20 };
    const out_over = try checkParity(a, &over_logits, 0, 1.0e30, p_over, 88, &seen);
    try std.testing.expectEqual(@as(u32, 1), out_over.tok);
}

test "planted negative controls detect missing tie-break and missing bitset skip" {
    const a = std.testing.allocator;

    // Control 1: buggy seen max that forgets lowest-id tie-break fails on descending tie order.
    const PenEntry = struct { id: u32, adj_v: f32 };
    const entries = [_]PenEntry{ .{ .id = 9, .adj_v = 3.0 }, .{ .id = 2, .adj_v = 3.0 } };
    var buggy_max: f32 = -std.math.inf(f32);
    var buggy_id: u32 = 0;
    var exact_max: f32 = -std.math.inf(f32);
    var exact_id: u32 = 0;
    var exact_has = false;
    for (entries) |e| {
        if (e.adj_v > buggy_max) {
            buggy_max = e.adj_v;
            buggy_id = e.id;
        }
        if (e.adj_v > exact_max or (exact_has and e.adj_v == exact_max and e.id < exact_id)) {
            exact_max = e.adj_v;
            exact_id = e.id;
            exact_has = true;
        }
    }
    try std.testing.expectEqual(@as(u32, 2), exact_id);
    try std.testing.expect(buggy_id != exact_id);

    // Control 2: forgetting to skip bitset-marked seen tokens duplicates candidates in SparseDist.
    const logits = [_]u16{ f32ToBf16(5.0), f32ToBf16(4.5), f32ToBf16(4.0) };
    var seen = std.AutoHashMap(u32, u32).init(a);
    defer seen.deinit();
    try seen.put(0, 2);
    const params = sampler.SamplingParams{ .temperature = 0.8, .presence_penalty = 3.0 };
    var ref_rng = sampler.Rng.init(42);
    const ref_tok = try legacySampleLogitsWithPenalties(a, &logits, 0, 5.0, params, &ref_rng, &seen);
    var opt_rng = sampler.Rng.init(42);
    const opt_tok = try sampler.sampleLogitsWithPenalties(a, &logits, 0, 5.0, params, &opt_rng, &seen);
    try std.testing.expectEqual(ref_tok, opt_tok);
    // Without bitset skip, token 0 retains raw logit 5.0 > adj_max 4.5 and dominates prob mass.
    var buggy_dist = try sampler.SparseDist.build(a, &logits, 1, 4.5, params);
    defer buggy_dist.deinit(a);
    try std.testing.expect(buggy_dist.probOf(0) > 0.45);
    try std.testing.expect(opt_tok != 0);
}

test "sampler verifyRejectionExactness stays well below TVD bound" {
    const tvd = try sampler.verifyRejectionExactness(std.testing.allocator);
    try std.testing.expect(tvd < 0.01);
}
