//! GPU top-k candidate sampling (temperature/top_k/top_p/min_p) and lossless stochastic MTP rejection sampling.
const std = @import("std");
const mtp_mod = @import("mtp.zig");

pub const gpu_topk_k: usize = 64;
pub const max_merged_cands: usize = gpu_topk_k * 2;

pub const Cand = struct {
    id: u32,
    val: f32,
};

pub const TopKDist = struct {
    len: usize = 0,
    ids: [max_merged_cands]u32 = @splat(0),
    probs: [max_merged_cands]f32 = @splat(0.0),

    pub fn probOf(self: *const TopKDist, token_id: u32) f32 {
        for (0..self.len) |i| {
            if (self.ids[i] == token_id) return self.probs[i];
        }
        return 0.0;
    }

    pub fn sample(self: *const TopKDist, rng: *std.Random.DefaultPrng) u32 {
        if (self.len == 0) return 0;
        const u = rng.random().float(f32);
        var acc: f32 = 0.0;
        for (0..self.len) |i| {
            acc += self.probs[i];
            if (u <= acc) return self.ids[i];
        }
        return self.ids[self.len - 1];
    }
};

fn finalizeSortedCands(
    cands: []const Cand,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) TopKDist {
    var out: TopKDist = .{};
    const n = cands.len;
    if (n == 0) return out;
    if (temperature <= 0.0) {
        out.len = 1;
        out.ids[0] = cands[0].id;
        out.probs[0] = 1.0;
        return out;
    }

    const eff_k: usize = if (top_k > 0 and top_k < n) @intCast(top_k) else n;
    const inv_t: f32 = 1.0 / temperature;
    const max_v = cands[0].val;
    var weights: [max_merged_cands]f32 = undefined;
    var sum_w: f32 = 0.0;
    var active_k: usize = 0;
    for (0..eff_k) |i| {
        const d = (cands[i].val - max_v) * inv_t;
        if (i > 0 and d < -24.0) break;
        const w = @exp(d);
        weights[i] = w;
        sum_w += w;
        active_k = i + 1;
    }
    if (sum_w <= 0.0 or !std.math.isFinite(sum_w)) {
        out.len = 1;
        out.ids[0] = cands[0].id;
        out.probs[0] = 1.0;
        return out;
    }

    const inv_sum: f32 = 1.0 / sum_w;
    const min_thresh: f32 = if (min_p > 0.0) (weights[0] * inv_sum) * min_p else 0.0;
    var keep: usize = 0;
    var cum_p: f32 = 0.0;
    var kept_sum: f32 = 0.0;
    for (0..active_k) |i| {
        const p = weights[i] * inv_sum;
        if (keep > 0 and p < min_thresh) break;
        out.ids[keep] = cands[i].id;
        out.probs[keep] = weights[i];
        kept_sum += weights[i];
        cum_p += p;
        keep += 1;
        if (top_p > 0.0 and top_p < 1.0 and cum_p >= top_p) break;
    }
    const inv_kept: f32 = 1.0 / kept_sum;
    for (0..keep) |i| out.probs[i] *= inv_kept;
    out.len = keep;
    return out;
}

fn candBefore(a: Cand, b: Cand) bool {
    return if (a.val != b.val) a.val > b.val else a.id < b.id;
}

fn sortCandsDesc(cands: []Cand) void {
    std.mem.sort(Cand, cands, {}, struct {
        fn less(_: void, a: Cand, b: Cand) bool { return candBefore(a, b); }
    }.less);
}

pub fn buildTopKDist(
    vals: []const f32,
    ids: []const i32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) TopKDist {
    const lim = @min(@min(vals.len, ids.len), max_merged_cands);
    if (temperature <= 0.0) {
        var out: TopKDist = .{};
        var best_v: f32 = -std.math.inf(f32);
        var best_id: u32 = 0;
        var found = false;
        for (0..lim) |i| {
            if (ids[i] < 0 or !std.math.isFinite(vals[i])) continue;
            if (!found or vals[i] > best_v) {
                best_v = vals[i];
                best_id = @intCast(ids[i]);
                found = true;
            }
        }
        if (found) {
            out.len = 1;
            out.ids[0] = best_id;
            out.probs[0] = 1.0;
        }
        return out;
    }
    var cands: [max_merged_cands]Cand = undefined;
    var n: usize = 0;
    var sorted = true;
    for (0..lim) |i| {
        if (ids[i] < 0 or !std.math.isFinite(vals[i])) continue;
        const c = Cand{ .id = @intCast(ids[i]), .val = vals[i] };
        if (n > 0 and candBefore(c, cands[n - 1])) sorted = false;
        cands[n] = c;
        n += 1;
    }
    if (n == 0) return .{};
    if (!sorted) sortCandsDesc(cands[0..n]);
    return finalizeSortedCands(cands[0..n], temperature, top_k, top_p, min_p);
}

/// O(k0+k1) 2-way merge of two per-rank top-k slices directly from pinned memory (fallback sort if unsorted).
pub fn buildTopKDistMerged2(
    vals0: []const f32,
    ids0: []const i32,
    vals1: []const f32,
    ids1: []const i32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) TopKDist {
    const lim0 = @min(@min(vals0.len, ids0.len), gpu_topk_k);
    const lim1 = @min(@min(vals1.len, ids1.len), gpu_topk_k);
    if (temperature <= 0.0) {
        var out: TopKDist = .{};
        var best_v: f32 = -std.math.inf(f32);
        var best_id: u32 = 0;
        var found = false;
        inline for (.{ .{ vals0, ids0, lim0 }, .{ vals1, ids1, lim1 } }) |s| {
            for (0..s[2]) |i| {
                if (s[1][i] < 0 or !std.math.isFinite(s[0][i])) continue;
                if (!found or s[0][i] > best_v) {
                    best_v = s[0][i];
                    best_id = @intCast(s[1][i]);
                    found = true;
                }
            }
        }
        if (found) {
            out.len = 1;
            out.ids[0] = best_id;
            out.probs[0] = 1.0;
        }
        return out;
    }
    var a: [gpu_topk_k]Cand = undefined;
    var b: [gpu_topk_k]Cand = undefined;
    var na: usize = 0;
    var nb: usize = 0;
    var sa = true;
    var sb = true;
    for (0..lim0) |i| {
        if (ids0[i] < 0 or !std.math.isFinite(vals0[i])) continue;
        const c = Cand{ .id = @intCast(ids0[i]), .val = vals0[i] };
        if (na > 0 and candBefore(c, a[na - 1])) sa = false;
        a[na] = c;
        na += 1;
    }
    for (0..lim1) |i| {
        if (ids1[i] < 0 or !std.math.isFinite(vals1[i])) continue;
        const c = Cand{ .id = @intCast(ids1[i]), .val = vals1[i] };
        if (nb > 0 and candBefore(c, b[nb - 1])) sb = false;
        b[nb] = c;
        nb += 1;
    }
    const n = na + nb;
    if (n == 0) return .{};
    var merged: [max_merged_cands]Cand = undefined;
    if (sa and sb) {
        var ia: usize = 0;
        var ib: usize = 0;
        var o: usize = 0;
        while (ia < na and ib < nb) : (o += 1) {
            if (candBefore(a[ia], b[ib])) {
                merged[o] = a[ia];
                ia += 1;
            } else {
                merged[o] = b[ib];
                ib += 1;
            }
        }
        while (ia < na) : ({ ia += 1; o += 1; }) merged[o] = a[ia];
        while (ib < nb) : ({ ib += 1; o += 1; }) merged[o] = b[ib];
    } else {
        @memcpy(merged[0..na], a[0..na]);
        @memcpy(merged[na .. na + nb], b[0..nb]);
        sortCandsDesc(merged[0..n]);
    }
    return finalizeSortedCands(merged[0..n], temperature, top_k, top_p, min_p);
}

/// Evaluates one stochastic rejection step (100% bit-identical to `verifyStochasticDrafts`); returns null if accepted.
pub fn checkStochasticDraftStep(
    tok: u32,
    draft_dist: *const TopKDist,
    target_dist: *const TopKDist,
    rng: *std.Random.DefaultPrng,
) ?u32 {
    const p = target_dist.probOf(tok);
    const q = draft_dist.probOf(tok);
    const accept = if (q <= 0.0) (p > 0.0) else (p >= q or rng.random().float(f32) < (p / q));
    if (accept) return null;
    return sampleResidual(target_dist, draft_dist, rng);
}

/// Lossless speculative rejection sampling (Leviathan et al. 2023): exact target distribution at temperature > 0.
pub fn verifyStochasticDrafts(
    draft_tokens: []const u32,
    draft_dists: []const TopKDist,
    target_dists: []const TopKDist,
    rng: *std.Random.DefaultPrng,
) !mtp_mod.VerifyResult {
    if (draft_tokens.len > mtp_mod.max_mtp_depth) return error.MtpDepthTooLarge;
    if (draft_dists.len != draft_tokens.len or target_dists.len != draft_tokens.len + 1) {
        return error.MtpVerifyLengthMismatch;
    }

    var res = mtp_mod.VerifyResult{
        .accepted_drafts = 0,
        .rollback_index = 0,
        .proposed_drafts = draft_tokens.len,
        .emitted_count = 0,
        .emitted = @splat(0),
    };

    for (0..draft_tokens.len) |k| {
        const tok = draft_tokens[k];
        const p = target_dists[k].probOf(tok);
        const q = draft_dists[k].probOf(tok);
        const accept = if (q <= 0.0) (p > 0.0) else (p >= q or rng.random().float(f32) < (p / q));
        if (accept) {
            res.emitted[res.emitted_count] = tok;
            res.emitted_count += 1;
            res.accepted_drafts += 1;
        } else {
            res.emitted[res.emitted_count] = sampleResidual(&target_dists[k], &draft_dists[k], rng);
            res.emitted_count += 1;
            res.rollback_index = k;
            return res;
        }
    }

    res.emitted[res.emitted_count] = target_dists[draft_tokens.len].sample(rng);
    res.emitted_count += 1;
    res.rollback_index = draft_tokens.len;
    return res;
}

fn sampleResidual(p_dist: *const TopKDist, q_dist: *const TopKDist, rng: *std.Random.DefaultPrng) u32 {
    var diff: [max_merged_cands]f32 = undefined;
    var sum: f32 = 0.0;
    for (0..p_dist.len) |i| {
        const d = @max(0.0, p_dist.probs[i] - q_dist.probOf(p_dist.ids[i]));
        diff[i] = d;
        sum += d;
    }
    if (sum <= 0.0) return p_dist.sample(rng);
    const u = rng.random().float(f32) * sum;
    var acc: f32 = 0.0;
    for (0..p_dist.len) |i| {
        acc += diff[i];
        if (u <= acc) return p_dist.ids[i];
    }
    return p_dist.ids[p_dist.len - 1];
}

test "hip_sampling: top-k merge, filtering, and lossless stochastic rejection sampling" {
    const vals = [_]f32{ 5.0, 2.0, 4.0, 1.0 };
    const ids = [_]i32{ 10, 20, 30, 40 };
    const d = buildTopKDist(&vals, &ids, 0.7, 2, 0.95, 0.0);
    try std.testing.expectEqual(@as(usize, 2), d.len);
    try std.testing.expectEqual(@as(u32, 10), d.ids[0]);
    try std.testing.expectEqual(@as(u32, 30), d.ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), d.probs[0] + d.probs[1], 1e-5);

    var rng = std.Random.DefaultPrng.init(42);
    const identical = [_]TopKDist{ d, d };
    const targets = [_]TopKDist{ d, d, d };
    const vr = try verifyStochasticDrafts(&.{ 10, 30 }, &identical, &targets, &rng);
    try std.testing.expectEqual(@as(usize, 2), vr.accepted_drafts);
    try std.testing.expectEqual(@as(usize, 3), vr.emitted_count);
    try std.testing.expectEqual(@as(usize, 2), vr.rollback_index);
}

test "hip_sampling: Wave 40C exact target parity and deterministic tie-break under stochastic drafting" {
    // 1) Deterministic ID tie-breaking matches GPU bitonic sort (w16e_better / w17_better).
    const tie_vals = [_]f32{ 4.0, 4.0, 4.0 };
    const tie_ids = [_]i32{ 30, 10, 20 };
    const td = buildTopKDist(&tie_vals, &tie_ids, 0.7, 2, 1.0, 0.0);
    try std.testing.expectEqual(@as(usize, 2), td.len);
    try std.testing.expectEqual(@as(u32, 10), td.ids[0]);
    try std.testing.expectEqual(@as(u32, 20), td.ids[1]);

    // 2) Monte Carlo proof: Leviathan sampling recovers exact target p(x) and beats greedy drafting at T=0.7.
    const p_vals = [_]f32{ 12.0, 11.4, 10.9, 10.4, 10.0, 9.6 };
    const q_vals = [_]f32{ 11.7, 11.2, 10.8, 10.3, 10.1, 9.5 };
    const ids = [_]i32{ 0, 1, 2, 3, 4, 5 };
    const p_dist = buildTopKDist(&p_vals, &ids, 0.7, 0, 0.95, 0.005);
    const q_stoch = buildTopKDist(&q_vals, &ids, 0.7, 0, 0.95, 0.005);
    const q_greedy = buildTopKDist(&q_vals, &ids, 0.0, 0, 0.95, 0.005);

    var rng = std.Random.DefaultPrng.init(0x40c12345);
    var counts: [6]u64 = @splat(0);
    var acc_stoch: u64 = 0;
    var acc_greedy: u64 = 0;
    const trials: usize = 60_000;
    for (0..trials) |_| {
        const d_tok = q_stoch.sample(&rng);
        const vr = try verifyStochasticDrafts(&.{d_tok}, &.{q_stoch}, &.{ p_dist, p_dist }, &rng);
        counts[vr.emitted[0]] += 1;
        acc_stoch += vr.accepted_drafts;
        const g_tok = q_greedy.ids[0];
        const vg = try verifyStochasticDrafts(&.{g_tok}, &.{q_greedy}, &.{ p_dist, p_dist }, &rng);
        acc_greedy += vg.accepted_drafts;
    }
    var tv_dist: f64 = 0.0;
    for (0..6) |i| {
        const emp = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(trials));
        const exact = @as(f64, p_dist.probOf(@intCast(i)));
        tv_dist += 0.5 * @abs(emp - exact);
    }
    try std.testing.expect(tv_dist < 0.01);
    const rate_stoch = @as(f64, @floatFromInt(acc_stoch)) / @as(f64, @floatFromInt(trials));
    const rate_greedy = @as(f64, @floatFromInt(acc_greedy)) / @as(f64, @floatFromInt(trials));
    try std.testing.expect(rate_stoch > 0.85);
    try std.testing.expect(rate_stoch > rate_greedy + 0.30);
}
