// Speculative decoding verifier, lossless rejection sampler, adaptive lookahead, and suffix matcher.
const std = @import("std");
const samp_mod = @import("sampler.zig");
const suffix_mod = @import("suffix_index.zig");

pub const max_draft_len: usize = 128;

pub const SpecStats = struct {
    tokens_generated: usize = 0,
    rounds: usize = 0,
    spec_rounds: usize = 0,
    drafts_proposed: usize = 0,
    drafts_accepted: usize = 0,
    bonus_tokens: usize = 0,
    draft_ms: f64 = 0.0,
    verify_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,

    pub fn acceptanceRate(self: SpecStats) f64 {
        return if (self.drafts_proposed > 0)
            @as(f64, @floatFromInt(self.drafts_accepted)) / @as(f64, @floatFromInt(self.drafts_proposed))
        else
            0.0;
    }

    pub fn avgTokensPerRound(self: SpecStats) f64 {
        return if (self.rounds > 0)
            @as(f64, @floatFromInt(self.tokens_generated)) / @as(f64, @floatFromInt(self.rounds))
        else
            0.0;
    }

    pub fn tokPerSec(self: SpecStats) f64 {
        return if (self.decode_ms > 0.0)
            @as(f64, @floatFromInt(self.tokens_generated)) / (self.decode_ms / 1e3)
        else
            0.0;
    }

    pub fn recordRound(self: *SpecStats, proposed: usize, accepted: usize, emitted: usize, is_spec: bool) void {
        const clamped = @min(accepted, proposed);
        self.rounds += 1;
        if (is_spec) self.spec_rounds += 1;
        self.drafts_proposed += proposed;
        self.drafts_accepted += clamped;
        if (emitted > clamped) self.bonus_tokens += 1;
        self.tokens_generated += emitted;
    }
};

pub const VerifyResult = struct {
    accepted_drafts: usize = 0,
    emitted_count: usize = 0,
    emitted: [max_draft_len + 1]u32 = @splat(0),
    kept_count: usize = 0,
    kept_rows: [max_draft_len + 1]u32 = @splat(0),
    next_pending: u32 = 0,
    all_accepted: bool = false,

    pub fn emittedSlice(self: *const VerifyResult) []const u32 {
        return self.emitted[0..self.emitted_count];
    }

    pub fn keptSlice(self: *const VerifyResult) []const u32 {
        return self.kept_rows[0..self.kept_count];
    }
};

pub const RejectionStep = struct {
    accepted: bool,
    token: u32,
};

// Exact speculative verification and adaptive lookahead controller.
pub const SpecVerifier = struct {
    lookahead: usize = 8,
    min_lookahead: usize = 2,
    max_lookahead: usize = 16,
    ema_accept_rate: f64 = 0.5,
    consecutive_low: u32 = 0,
    consecutive_high: u32 = 0,
    stats: SpecStats = .{},

    pub fn init(min_k: usize, max_k: usize) SpecVerifier {
        const lo = @max(@as(usize, 1), @min(min_k, max_draft_len));
        const hi = @max(lo, @min(max_k, max_draft_len));
        const start = @min(hi, @max(lo, @min(@as(usize, 8), hi)));
        return .{
            .lookahead = start,
            .min_lookahead = lo,
            .max_lookahead = hi,
            .ema_accept_rate = 0.5,
        };
    }

    pub fn reset(self: *SpecVerifier) void {
        self.lookahead = @min(self.max_lookahead, @max(self.min_lookahead, @min(@as(usize, 8), self.max_lookahead)));
        self.ema_accept_rate = 0.5;
        self.consecutive_low = 0;
        self.consecutive_high = 0;
        self.stats = .{};
    }

    pub fn recommendedLookahead(self: *const SpecVerifier, remaining_budget: usize, ctx_room: usize) usize {
        if (remaining_budget <= 1 or ctx_room <= 1) return 0;
        return @min(self.lookahead, @min(remaining_budget - 1, ctx_room - 1));
    }

    pub fn updateLookahead(self: *SpecVerifier, proposed: usize, accepted: usize) void {
        if (proposed == 0) return;
        const clamped = @min(accepted, proposed);
        const rate = @as(f64, @floatFromInt(clamped)) / @as(f64, @floatFromInt(proposed));
        self.ema_accept_rate = 0.75 * self.ema_accept_rate + 0.25 * rate;

        if (clamped == proposed or rate >= 0.75) {
            self.consecutive_high += 1;
            self.consecutive_low = 0;
            if (clamped == proposed or self.consecutive_high >= 2) {
                const next_k = @min(self.max_lookahead, self.lookahead + @max(@as(usize, 1), self.lookahead / 2));
                self.lookahead = next_k;
                self.consecutive_high = 0;
            }
        } else if (rate < 0.35) {
            self.consecutive_low += 1;
            self.consecutive_high = 0;
            if (self.consecutive_low >= 2 or clamped == 0) {
                const step = @max(@as(usize, 1), self.lookahead / 3);
                self.lookahead = if (self.lookahead > self.min_lookahead + step) self.lookahead - step else self.min_lookahead;
                self.consecutive_low = 0;
            }
        } else {
            self.consecutive_low = 0;
            self.consecutive_high = 0;
        }
    }

    // Verify K drafted tokens against target_argmax[0..K+1] with 100% bit-exact greedy parity.
    pub fn verifyGreedyChain(self: *SpecVerifier, draft_tokens: []const u32, target_argmax: []const u32) VerifyResult {
        if (target_argmax.len == 0) return .{};
        const k = @min(@min(draft_tokens.len, max_draft_len), target_argmax.len - 1);

        var res = VerifyResult{};
        res.kept_rows[0] = 0;
        res.kept_count = 1;

        var accepted: usize = 0;
        var diverged = false;
        for (0..k) |i| {
            const pick = target_argmax[i];
            res.emitted[res.emitted_count] = pick;
            res.emitted_count += 1;
            if (pick == draft_tokens[i]) {
                accepted += 1;
                res.kept_rows[res.kept_count] = @intCast(i + 1);
                res.kept_count += 1;
            } else {
                res.next_pending = pick;
                diverged = true;
                break;
            }
        }

        if (!diverged) {
            const bonus = target_argmax[k];
            res.emitted[res.emitted_count] = bonus;
            res.emitted_count += 1;
            res.next_pending = bonus;
            res.all_accepted = true;
        }

        res.accepted_drafts = accepted;
        self.stats.recordRound(k, accepted, res.emitted_count, k > 0);
        self.updateLookahead(k, accepted);
        return res;
    }

    // Walk the winning target path from root row 0 down an arbitrary speculative draft tree.
    pub fn verifyGreedyTree(
        self: *SpecVerifier,
        row_tokens: []const u32,
        row_parents: []const i32,
        target_argmax: []const u32,
    ) VerifyResult {
        const n_rows = @min(@min(row_tokens.len, row_parents.len), @min(target_argmax.len, max_draft_len + 1));
        if (n_rows == 0) return .{};

        var res = VerifyResult{};
        res.kept_rows[0] = 0;
        res.kept_count = 1;

        var visited: [max_draft_len + 1]bool = @splat(false);
        visited[0] = true;
        var cur_row: usize = 0;
        var accepted: usize = 0;
        while (res.emitted_count < max_draft_len + 1) {
            const pick = target_argmax[cur_row];
            res.emitted[res.emitted_count] = pick;
            res.emitted_count += 1;
            res.next_pending = pick;

            var matched_child: ?usize = null;
            for (1..n_rows) |r| {
                if (visited[r]) continue;
                if (row_parents[r] == @as(i32, @intCast(cur_row)) and row_tokens[r] == pick) {
                    matched_child = r;
                    break;
                }
            }
            if (matched_child) |child_row| {
                if (res.kept_count >= res.kept_rows.len) break;
                visited[child_row] = true;
                res.kept_rows[res.kept_count] = @intCast(child_row);
                res.kept_count += 1;
                accepted += 1;
                cur_row = child_row;
            } else {
                break;
            }
        }

        const proposed = n_rows - 1;
        res.accepted_drafts = accepted;
        res.all_accepted = (proposed > 0 and accepted == proposed);
        self.stats.recordRound(proposed, accepted, res.emitted_count, proposed > 0);
        self.updateLookahead(proposed, accepted);
        return res;
    }

    // Single-position lossless rejection sampling step (exact target marginal distribution).
    pub fn verifySampledSingle(
        draft_tok: u32,
        target_dist: *const samp_mod.SparseDist,
        draft_dist: *const samp_mod.SparseDist,
        rng: *samp_mod.Rng,
    ) RejectionStep {
        const p = target_dist.probOf(draft_tok);
        const q = draft_dist.probOf(draft_tok);
        if (q > 0.0 and (p >= q or rng.nextF32() * q < p)) {
            return .{ .accepted = true, .token = draft_tok };
        }
        return .{ .accepted = false, .token = samp_mod.sampleResidual(target_dist, draft_dist, rng) };
    }

    // Lossless rejection sampling over K drafted tokens given prebuilt SparseDist distributions.
    pub fn verifySampledChainDists(
        self: *SpecVerifier,
        draft_tokens: []const u32,
        draft_dists: []const samp_mod.SparseDist,
        target_dists: []const samp_mod.SparseDist,
        rng: *samp_mod.Rng,
    ) VerifyResult {
        if (target_dists.len == 0) return .{};
        const k = @min(@min(draft_tokens.len, max_draft_len), @min(draft_dists.len, target_dists.len - 1));

        var res = VerifyResult{};
        res.kept_rows[0] = 0;
        res.kept_count = 1;

        var accepted: usize = 0;
        var diverged = false;
        for (0..k) |i| {
            const step = verifySampledSingle(draft_tokens[i], &target_dists[i], &draft_dists[i], rng);
            res.emitted[res.emitted_count] = step.token;
            res.emitted_count += 1;
            if (step.accepted) {
                accepted += 1;
                res.kept_rows[res.kept_count] = @intCast(i + 1);
                res.kept_count += 1;
            } else {
                res.next_pending = step.token;
                diverged = true;
                break;
            }
        }

        if (!diverged) {
            const bonus = target_dists[k].sample(rng);
            res.emitted[res.emitted_count] = bonus;
            res.emitted_count += 1;
            res.next_pending = bonus;
            res.all_accepted = true;
        }

        res.accepted_drafts = accepted;
        self.stats.recordRound(k, accepted, res.emitted_count, k > 0);
        self.updateLookahead(k, accepted);
        return res;
    }

    // Lossless verification from raw FP32 draft and target logit rows (supports temp == 0 and temp > 0).
    pub fn verifySampledChain(
        self: *SpecVerifier,
        a: std.mem.Allocator,
        draft_tokens: []const u32,
        draft_logits: []const []const f32,
        target_logits: []const []const f32,
        params: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
    ) !VerifyResult {
        if (target_logits.len == 0) return .{};
        const k = @min(@min(draft_tokens.len, max_draft_len), @min(draft_logits.len, target_logits.len - 1));

        if (params.temperature <= 1e-6) {
            var argmaxes: [max_draft_len + 1]u32 = undefined;
            for (0..k + 1) |i| {
                argmaxes[i] = samp_mod.argmaxF32(target_logits[i]).id;
            }
            return self.verifyGreedyChain(draft_tokens[0..k], argmaxes[0 .. k + 1]);
        }

        var d_dists: [max_draft_len]samp_mod.SparseDist = undefined;
        var t_dists: [max_draft_len + 1]samp_mod.SparseDist = undefined;
        var d_built: usize = 0;
        var t_built: usize = 0;
        defer {
            for (0..d_built) |i| d_dists[i].deinit(a);
            for (0..t_built) |i| t_dists[i].deinit(a);
        }

        for (0..k) |i| {
            const dm = samp_mod.argmaxF32(draft_logits[i]);
            d_dists[i] = try samp_mod.SparseDist.build(a, draft_logits[i], dm.id, dm.max_val, params);
            d_built += 1;
        }
        for (0..k + 1) |i| {
            const tm = samp_mod.argmaxF32(target_logits[i]);
            t_dists[i] = try samp_mod.SparseDist.build(a, target_logits[i], tm.id, tm.max_val, params);
            t_built += 1;
        }
        return self.verifySampledChainDists(draft_tokens[0..k], d_dists[0..k], t_dists[0 .. k + 1], rng);
    }

    // Lossless verification when drafter supplies sparse top-K distributions and target supplies FP32 logits.
    pub fn verifySampledChainSparse(
        self: *SpecVerifier,
        a: std.mem.Allocator,
        draft_tokens: []const u32,
        draft_dists: []const samp_mod.SparseDist,
        target_logits: []const []const f32,
        params: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
    ) !VerifyResult {
        if (target_logits.len == 0) return .{};
        const k = @min(@min(draft_tokens.len, max_draft_len), @min(draft_dists.len, target_logits.len - 1));

        if (params.temperature <= 1e-6) {
            var argmaxes: [max_draft_len + 1]u32 = undefined;
            for (0..k + 1) |i| {
                argmaxes[i] = samp_mod.argmaxF32(target_logits[i]).id;
            }
            return self.verifyGreedyChain(draft_tokens[0..k], argmaxes[0 .. k + 1]);
        }

        var t_dists: [max_draft_len + 1]samp_mod.SparseDist = undefined;
        var t_built: usize = 0;
        defer {
            for (0..t_built) |i| t_dists[i].deinit(a);
        }
        for (0..k + 1) |i| {
            const tm = samp_mod.argmaxF32(target_logits[i]);
            t_dists[i] = try samp_mod.SparseDist.build(a, target_logits[i], tm.id, tm.max_val, params);
            t_built += 1;
        }
        return self.verifySampledChainDists(draft_tokens[0..k], draft_dists[0..k], t_dists[0 .. k + 1], rng);
    }
};

pub const Proposal = suffix_mod.Proposal;
pub const SuffixIndex = suffix_mod.SuffixIndex;

test "spec verifier greedy chain tree and adaptive lookahead" {
    var v = SpecVerifier.init(2, 16);

    const drafts = [_]u32{ 10, 20, 30, 40 };
    const tgt_partial = [_]u32{ 10, 20, 99, 40, 50 };
    const r1 = v.verifyGreedyChain(&drafts, &tgt_partial);
    try std.testing.expectEqual(@as(usize, 2), r1.accepted_drafts);
    try std.testing.expectEqual(@as(usize, 3), r1.emitted_count);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 99 }, r1.emittedSlice());
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, r1.keptSlice());
    try std.testing.expectEqual(@as(u32, 99), r1.next_pending);
    try std.testing.expect(!r1.all_accepted);

    const tgt_full = [_]u32{ 10, 20, 30, 40, 55 };
    const r2 = v.verifyGreedyChain(&drafts, &tgt_full);
    try std.testing.expectEqual(@as(usize, 4), r2.accepted_drafts);
    try std.testing.expectEqual(@as(usize, 5), r2.emitted_count);
    try std.testing.expectEqual(@as(u32, 55), r2.next_pending);
    try std.testing.expect(r2.all_accepted);
    try std.testing.expect(v.lookahead > 8);

    // Tree verification walks matching branch down tree.
    const row_toks = [_]u32{ 5, 11, 12, 21, 22 };
    const row_pars = [_]i32{ -1, 0, 0, 1, 2 };
    const tree_arg = [_]u32{ 12, 99, 22, 77, 88 };
    const r3 = v.verifyGreedyTree(&row_toks, &row_pars, &tree_arg);
    try std.testing.expectEqual(@as(usize, 2), r3.accepted_drafts);
    try std.testing.expectEqualSlices(u32, &.{ 12, 22, 88 }, r3.emittedSlice());
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 4 }, r3.keptSlice());
}

test "spec verifier lossless rejection sampling marginal distribution" {
    const a = std.testing.allocator;
    const p_true = [_]f32{ 0.45, 0.25, 0.15, 0.10, 0.05 };
    const q_vals = [_]f32{ 0.10, 0.40, 0.25, 0.15, 0.10 };
    var p_dist = samp_mod.SparseDist{};
    defer p_dist.deinit(a);
    var q_dist = samp_mod.SparseDist{};
    defer q_dist.deinit(a);
    for (0..p_true.len) |i| {
        try p_dist.cands.append(a, .{ .id = @intCast(i), .prob = p_true[i] });
        try q_dist.cands.append(a, .{ .id = @intCast(i), .prob = q_vals[i] });
    }

    var counts: [5]usize = @splat(0);
    var rng = samp_mod.Rng.init(0x123456789ABCDEF);
    const trials: usize = 100_000;
    for (0..trials) |_| {
        const d_tok = q_dist.sample(&rng);
        const step = SpecVerifier.verifySampledSingle(d_tok, &p_dist, &q_dist, &rng);
        counts[step.token] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..p_true.len) |i| {
        const emp = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(trials));
        tvd += @abs(emp - @as(f64, p_true[i]));
    }
    try std.testing.expect(0.5 * tvd < 0.01);
}

test "suffix index exact match proposal" {
    const a = std.testing.allocator;
    var sx = try SuffixIndex.init(a);
    defer sx.deinit();

    try sx.appendSlice(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3 });
    const prop = sx.propose(4, 4);
    try std.testing.expectEqual(@as(usize, 4), prop.len);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 7, 8 }, prop.tokens[0..prop.len]);
}

test {
    _ = suffix_mod;
}
