//! Stage vocabulary masks, window frequency-powered repetition penalty, and deterministic sampling.
const std = @import("std");
const prompt = @import("prompt.zig");

pub const Stage = enum { plan, abc, music };

pub const StageSampling = struct {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    penalty: f32,
    window: u32,
};

pub const Sampling = struct {
    plan: StageSampling = .{ .temperature = 1.0, .top_k = 30, .top_p = 0.9, .penalty = 1.0, .window = 0 },
    abc: StageSampling = .{ .temperature = 0.7, .top_k = 30, .top_p = 0.9, .penalty = 1.005, .window = 100 },
    music: StageSampling = .{ .temperature = 1.0, .top_k = 100, .top_p = 0.95, .penalty = 1.2, .window = 50 },

    pub fn forStage(self: Sampling, stage: Stage) StageSampling {
        return switch (stage) {
            .plan => self.plan,
            .abc => self.abc,
            .music => self.music,
        };
    }
};

/// Masks disallowed vocabulary IDs in full-vocabulary logits for the plan and ABC stages.
pub fn maskTextStage(logits: []f32, stage: Stage, vocab: prompt.Vocab) void {
    const start: usize = switch (stage) {
        .plan => vocab.first_music,
        .abc => vocab.endoftext_id,
        .music => return,
    };
    const end: usize = @min(@as(usize, vocab.last_music) + 1, logits.len);
    if (start < end) @memset(logits[start..end], -std.math.inf(f32));
}

/// Applies ACE-Music's frequency-powered window repetition penalty over the last `window` tokens of the stage.
pub fn applyWindowPenalty(logits: []f32, history: []const u32, window: u32, penalty: f32, id_base: u32) void {
    if (window == 0 or penalty <= 1.0 or history.len == 0) return;
    const n = @min(history.len, @as(usize, window));
    const slice = history[history.len - n ..];
    var seen_ids: [100]u32 = undefined;
    var seen_counts: [100]u32 = undefined;
    var uniq: usize = 0;
    for (slice) |tok| {
        if (tok < id_base) continue;
        const idx = tok - id_base;
        if (idx >= logits.len) continue;
        var found = false;
        for (seen_ids[0..uniq], 0..) |s, j| {
            if (s == idx) {
                seen_counts[j] += 1;
                found = true;
                break;
            }
        }
        if (!found and uniq < seen_ids.len) {
            seen_ids[uniq] = idx;
            seen_counts[uniq] = 1;
            uniq += 1;
        }
    }
    for (seen_ids[0..uniq], seen_counts[0..uniq]) |idx, cnt| {
        const v = logits[idx];
        if (!std.math.isFinite(v)) continue;
        const factor = std.math.pow(f32, penalty, @floatFromInt(cnt));
        logits[idx] = if (v < 0) v * factor else v / factor;
    }
}

/// Deterministic splitmix64 PRNG keyed by seed and step for reproducible sampled generation.
pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        return .{ .state = seed ^ 0x9E3779B97F4A7C15 };
    }

    pub fn nextU64(self: *Rng) u64 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    pub fn uniform01(self: *Rng) f64 {
        return @as(f64, @floatFromInt(self.nextU64() >> 11)) * (1.0 / 9007199254740992.0);
    }
};

pub const Candidate = struct { idx: u32, logit: f32, prob: f32 };

/// Computes top-k / top-p filtered probabilities over `logits` into `cands`, returning the active slice.
pub fn filterDistribution(logits: []const f32, cfg: StageSampling, cands: []Candidate) []Candidate {
    const k = @min(@as(usize, @max(cfg.top_k, 1)), @min(cands.len, logits.len));
    var count: usize = 0;
    var min_val: f32 = -std.math.inf(f32);
    var min_pos: usize = 0;
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) continue;
        if (count < k) {
            cands[count] = .{ .idx = @intCast(i), .logit = v, .prob = 0 };
            count += 1;
            if (count == k) {
                min_pos = 0;
                min_val = cands[0].logit;
                for (cands[1..k], 1..) |c, j| {
                    if (c.logit < min_val) {
                        min_val = c.logit;
                        min_pos = j;
                    }
                }
            }
        } else if (v > min_val) {
            cands[min_pos] = .{ .idx = @intCast(i), .logit = v, .prob = 0 };
            min_pos = 0;
            min_val = cands[0].logit;
            for (cands[1..k], 1..) |c, j| {
                if (c.logit < min_val) {
                    min_val = c.logit;
                    min_pos = j;
                }
            }
        }
    }
    if (count == 0) {
        cands[0] = .{ .idx = 0, .logit = 0, .prob = 1.0 };
        return cands[0..1];
    }
    std.mem.sort(Candidate, cands[0..count], {}, struct {
        fn gt(_: void, a: Candidate, b: Candidate) bool {
            return if (a.logit != b.logit) a.logit > b.logit else a.idx < b.idx;
        }
    }.gt);
    if (cfg.temperature <= 0.0) {
        cands[0].prob = 1.0;
        return cands[0..1];
    }
    const max_l = cands[0].logit;
    const inv_t: f64 = 1.0 / @as(f64, cfg.temperature);
    var sum: f64 = 0;
    for (cands[0..count]) |*c| {
        const p = @exp((@as(f64, c.logit) - @as(f64, max_l)) * inv_t);
        c.prob = @floatCast(p);
        sum += p;
    }
    const inv_sum: f64 = if (sum > 0) 1.0 / sum else 1.0;
    var cum: f64 = 0;
    var keep: usize = 0;
    for (cands[0..count], 0..) |*c, i| {
        const p = @as(f64, c.prob) * inv_sum;
        c.prob = @floatCast(p);
        cum += p;
        keep = i + 1;
        if (cfg.top_p < 1.0 and cum >= @as(f64, cfg.top_p)) break;
    }
    var renorm: f64 = 0;
    for (cands[0..keep]) |c| renorm += c.prob;
    const inv_r: f64 = if (renorm > 0) 1.0 / renorm else 1.0;
    for (cands[0..keep]) |*c| c.prob = @floatCast(@as(f64, c.prob) * inv_r);
    return cands[0..keep];
}

/// Samples one index from `logits` (greedy argmax when `temperature <= 0`).
pub fn sample(logits: []const f32, cfg: StageSampling, rng: *Rng) u32 {
    if (cfg.temperature <= 0.0) return argmax(logits);
    var buf: [1024]Candidate = undefined;
    const active = filterDistribution(logits, cfg, &buf);
    const u = rng.uniform01();
    var cum: f64 = 0;
    for (active) |c| {
        cum += c.prob;
        if (u < cum) return c.idx;
    }
    return active[active.len - 1].idx;
}

/// Greedy argmax breaking ties toward the lowest index.
pub fn argmax(logits: []const f32) u32 {
    var best_idx: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = @intCast(i);
        }
    }
    return best_idx;
}

/// Exact speculative accept/reject step: preserves target distribution for both greedy and sampled decoding.
pub fn verifyDraftToken(target_logits: []const f32, draft_cands: []const Candidate, draft_idx: u32, cfg: StageSampling, rng: *Rng) struct { accepted: bool, token: u32 } {
    if (cfg.temperature <= 0.0) {
        const want = argmax(target_logits);
        return .{ .accepted = (want == draft_idx), .token = want };
    }
    var t_buf: [1024]Candidate = undefined;
    const target_active = filterDistribution(target_logits, cfg, &t_buf);
    var p_t: f64 = 0;
    for (target_active) |c| if (c.idx == draft_idx) {
        p_t = c.prob;
        break;
    };
    var p_d: f64 = 0;
    for (draft_cands) |c| if (c.idx == draft_idx) {
        p_d = c.prob;
        break;
    };
    if (p_d > 0 and (p_t >= p_d or rng.uniform01() * p_d < p_t)) {
        return .{ .accepted = true, .token = draft_idx };
    }
    var res_sum: f64 = 0;
    var res_probs: [1024]f64 = undefined;
    for (target_active, 0..) |tc, i| {
        var q: f64 = 0;
        for (draft_cands) |dc| if (dc.idx == tc.idx) {
            q = dc.prob;
            break;
        };
        const r = @max(0.0, @as(f64, tc.prob) - q);
        res_probs[i] = r;
        res_sum += r;
    }
    if (res_sum <= 0) return .{ .accepted = false, .token = target_active[0].idx };
    const u = rng.uniform01() * res_sum;
    var cum: f64 = 0;
    for (target_active, 0..) |tc, i| {
        cum += res_probs[i];
        if (u < cum) return .{ .accepted = false, .token = tc.idx };
    }
    return .{ .accepted = false, .token = target_active[target_active.len - 1].idx };
}

test "window repetition penalty divides positive logits and multiplies negative logits by penalty^count" {
    var logits = [_]f32{ 4.0, -2.0, 1.0, 3.0 };
    const hist = [_]u32{ 0, 1, 0 };
    applyWindowPenalty(&logits, &hist, 50, 2.0, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -4.0), logits[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[2], 1e-6);
}

test "greedy verify accepts exact argmax match and rejects mismatch" {
    const logits = [_]f32{ 0.1, 2.5, 1.0, -0.5 };
    var rng = Rng.init(42);
    const greedy: StageSampling = .{ .temperature = 0, .top_k = 1, .top_p = 1, .penalty = 1, .window = 0 };
    const hit = verifyDraftToken(&logits, &.{}, 1, greedy, &rng);
    try std.testing.expect(hit.accepted and hit.token == 1);
    const miss = verifyDraftToken(&logits, &.{}, 2, greedy, &rng);
    try std.testing.expect(!miss.accepted and miss.token == 1);
}
