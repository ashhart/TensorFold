//! Exact FP64-promoted speculative rejection sampling for linear draft chains and multi-branch draft trees.
const std = @import("std");

pub const max_block_len: usize = 64;
pub const draft_sum_tol: f64 = 1e-3;
const inv_two_pow_53: f64 = 1.0 / 9007199254740992.0;

pub const Error = error{
    EmptyVocab,
    VocabTooLarge,
    VocabMismatch,
    InvalidBlockLength,
    TargetCountMismatch,
    DraftCountMismatch,
    MissingDraftDistribution,
    InvalidSamplingConfig,
    NonFiniteLogit,
    NonFiniteProbability,
    InvalidDraftDistribution,
    ZeroMassDraftToken,
    TokenOutOfRange,
    InvalidParentIndex,
    TreeCycleDetected,
    InvalidUniformDraw,
    ZeroTotalMass,
    OutOfMemory,
};

pub const DeterministicRng = struct {
    state: u64,
    draws: u64 = 0,

    /// Initializes a deterministic SplitMix64 generator from a 64-bit seed.
    pub fn init(seed: u64) DeterministicRng {
        return .{ .state = seed, .draws = 0 };
    }

    /// Derives an independent stream seed from base seed, stream identifier and step index.
    pub fn fromStreamStep(base_seed: u64, stream_id: u64, step_index: u64) DeterministicRng {
        var mixer = init(base_seed ^ (stream_id *% 0x9e3779b97f4a7c15));
        const mixed = mixer.nextU64() ^ (step_index *% 0xbf58476d1ce4e5b9);
        return init(mixed);
    }

    /// Advances the SplitMix64 state and returns the next 64-bit unsigned value.
    pub fn nextU64(self: *DeterministicRng) u64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        self.draws += 1;
        return z ^ (z >> 31);
    }

    /// Draws a canonical 53-bit uniform IEEE-754 double in `[0.0, 1.0)`.
    pub fn nextUniformF64(self: *DeterministicRng) f64 {
        @setFloatMode(.strict);
        const bits53: u64 = self.nextU64() >> 11;
        return @as(f64, @floatFromInt(bits53)) * inv_two_pow_53;
    }
};

pub const SamplingConfig = struct {
    temperature: f32 = 1.0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
};

pub const TreeNode = struct {
    token: u32,
    parent: i32,
};

pub const LinearBlockSpec = struct {
    draft_tokens: []const u32,
    target_logits: []const []const f32,
    draft_probs: ?[]const []const f32 = null,
};

pub const TreeBlockSpec = struct {
    nodes: []const TreeNode,
    target_logits: []const []const f32,
    draft_probs: ?[]const []const f32 = null,
};

pub const VerifyOutcome = struct {
    accepted_len: usize = 0,
    accepted_tokens: [max_block_len]u32 = @splat(0),
    accepted_nodes: [max_block_len]u32 = @splat(0),
    bonus_token: u32 = 0,
    rejected_at: ?usize = null,
    rng_after: DeterministicRng,

    /// Returns the slice of accepted draft tokens in emission order.
    pub fn acceptedSlice(self: *const VerifyOutcome) []const u32 {
        return self.accepted_tokens[0..self.accepted_len];
    }

    /// Returns the slice of accepted draft node indices in emission order.
    pub fn acceptedNodesSlice(self: *const VerifyOutcome) []const u32 {
        return self.accepted_nodes[0..self.accepted_len];
    }

    /// Checks bit-for-bit equality across tokens, node path, rejection point and RNG state.
    pub fn eql(a: VerifyOutcome, b: VerifyOutcome) bool {
        if (a.accepted_len != b.accepted_len) return false;
        if (a.bonus_token != b.bonus_token) return false;
        if (a.rejected_at != b.rejected_at) return false;
        if (a.rng_after.state != b.rng_after.state or a.rng_after.draws != b.rng_after.draws) return false;
        return std.mem.eql(u32, a.acceptedSlice(), b.acceptedSlice()) and
            std.mem.eql(u32, a.acceptedNodesSlice(), b.acceptedNodesSlice());
    }
};

/// Validates sampling hyperparameters for finiteness and domain bounds.
pub fn validateSampling(sampling: SamplingConfig) Error!void {
    if (!std.math.isFinite(sampling.temperature) or sampling.temperature < 0.0) {
        return error.InvalidSamplingConfig;
    }
    if (!std.math.isFinite(sampling.top_p) or sampling.top_p <= 0.0 or sampling.top_p > 1.0) {
        return error.InvalidSamplingConfig;
    }
    if (!std.math.isFinite(sampling.min_p) or sampling.min_p < 0.0 or sampling.min_p > 1.0) {
        return error.InvalidSamplingConfig;
    }
}

/// Computes exact greedy argmax in strict FP64 with lowest-token-ID tie-breaking (`-0.0 == +0.0`).
pub fn greedyArgmaxF64(logits: []const f32) Error!u32 {
    @setFloatMode(.strict);
    if (logits.len == 0) return error.EmptyVocab;
    if (logits.len > std.math.maxInt(u32)) return error.VocabTooLarge;
    var best_id: u32 = 0;
    var best_val: f64 = @as(f64, logits[0]);
    if (!std.math.isFinite(best_val)) return error.NonFiniteLogit;
    for (logits[1..], 1..) |raw, idx| {
        const val: f64 = @as(f64, raw);
        if (!std.math.isFinite(val)) return error.NonFiniteLogit;
        if (val > best_val) {
            best_val = val;
            best_id = @intCast(idx);
        }
    }
    return best_id;
}

const ProbSortCtx = struct {
    probs: []const f64,

    fn lessThan(ctx: ProbSortCtx, a: u32, b: u32) bool {
        @setFloatMode(.strict);
        const pa = ctx.probs[a];
        const pb = ctx.probs[b];
        if (pa != pb) return pa > pb;
        return a < b;
    }
};

/// Promotes finite `f32` logits to a normalized strict-FP64 target distribution with optional filters.
pub fn logitsToProbsF64(
    allocator: std.mem.Allocator,
    logits: []const f32,
    sampling: SamplingConfig,
    out_probs: []f64,
) Error!void {
    @setFloatMode(.strict);
    if (logits.len == 0) return error.EmptyVocab;
    if (logits.len > std.math.maxInt(u32)) return error.VocabTooLarge;
    if (out_probs.len != logits.len) return error.VocabMismatch;
    try validateSampling(sampling);
    if (sampling.temperature == 0.0) {
        const winner = try greedyArgmaxF64(logits);
        @memset(out_probs, 0.0);
        out_probs[winner] = 1.0;
        return;
    }

    var max_logit: f64 = @as(f64, logits[0]);
    if (!std.math.isFinite(max_logit)) return error.NonFiniteLogit;
    for (logits[1..]) |raw| {
        const val: f64 = @as(f64, raw);
        if (!std.math.isFinite(val)) return error.NonFiniteLogit;
        if (val > max_logit) max_logit = val;
    }

    const temp: f64 = @as(f64, sampling.temperature);
    var sum_w: f64 = 0.0;
    for (logits, 0..) |raw, idx| {
        const scaled = (@as(f64, raw) - max_logit) / temp;
        const w = @exp(scaled);
        if (!std.math.isFinite(w)) return error.NonFiniteProbability;
        out_probs[idx] = w;
        sum_w += w;
    }
    if (!(sum_w > 0.0) or !std.math.isFinite(sum_w)) return error.ZeroTotalMass;
    for (out_probs) |*p| p.* /= sum_w;

    const need_top_k = sampling.top_k > 0 and sampling.top_k < logits.len;
    const need_min_p = sampling.min_p > 0.0;
    const need_top_p = sampling.top_p < 1.0;
    if (!need_top_k and !need_min_p and !need_top_p) return;

    if (need_top_k or need_top_p) {
        const order = try allocator.alloc(u32, logits.len);
        defer allocator.free(order);
        for (order, 0..) |*slot, i| slot.* = @intCast(i);
        std.mem.sort(u32, order, ProbSortCtx{ .probs = out_probs }, ProbSortCtx.lessThan);

        if (need_top_k) {
            for (order[sampling.top_k..]) |tok| out_probs[tok] = 0.0;
        }
        if (need_min_p) {
            applyMinP(out_probs, order[0], @as(f64, sampling.min_p));
        }
        if (need_top_p) {
            var surviving: f64 = 0.0;
            for (out_probs) |p| surviving += p;
            const limit: f64 = @as(f64, sampling.top_p) * surviving;
            var cum: f64 = 0.0;
            var cutoff: usize = order.len;
            for (order, 0..) |tok, rank| {
                cum += out_probs[tok];
                if (cum >= limit and rank + 1 < order.len) {
                    cutoff = rank + 1;
                    break;
                }
            }
            for (order[cutoff..]) |tok| out_probs[tok] = 0.0;
        }
    } else if (need_min_p) {
        const winner = try greedyArgmaxF64(logits);
        applyMinP(out_probs, winner, @as(f64, sampling.min_p));
    }

    var kept_sum: f64 = 0.0;
    for (out_probs) |p| kept_sum += p;
    if (!(kept_sum > 0.0) or !std.math.isFinite(kept_sum)) return error.ZeroTotalMass;
    for (out_probs) |*p| p.* /= kept_sum;
}

fn applyMinP(probs: []f64, anchor_id: u32, min_p: f64) void {
    @setFloatMode(.strict);
    const max_p = probs[anchor_id];
    const threshold = min_p * max_p;
    for (probs, 0..) |*p, idx| {
        if (idx != anchor_id and p.* < threshold) p.* = 0.0;
    }
}

/// Validates a finite normalized `f32` draft distribution, promotes it to FP64 and checks drafted token mass.
pub fn validateAndNormalizeDraftProbsF64(
    raw: []const f32,
    drafted_token: u32,
    out_probs: []f64,
) Error!void {
    @setFloatMode(.strict);
    if (raw.len == 0) return error.EmptyVocab;
    if (out_probs.len != raw.len) return error.VocabMismatch;
    if (drafted_token >= raw.len) return error.TokenOutOfRange;

    var sum_q: f64 = 0.0;
    for (raw, 0..) |q_raw, idx| {
        const q: f64 = @as(f64, q_raw);
        if (!std.math.isFinite(q) or q < 0.0) return error.InvalidDraftDistribution;
        const clean_q = if (q == 0.0) 0.0 else q;
        out_probs[idx] = clean_q;
        sum_q += clean_q;
    }
    if (!(sum_q > 0.0) or !std.math.isFinite(sum_q)) return error.InvalidDraftDistribution;
    if (@abs(sum_q - 1.0) > draft_sum_tol) return error.InvalidDraftDistribution;
    for (out_probs) |*q| q.* /= sum_q;
    if (!(out_probs[drafted_token] > 0.0)) return error.ZeroMassDraftToken;
}

fn validateProbsSliceF64(probs: []const f64, check_token: ?u32) Error!void {
    @setFloatMode(.strict);
    if (probs.len == 0) return error.EmptyVocab;
    if (probs.len > std.math.maxInt(u32)) return error.VocabTooLarge;
    var sum: f64 = 0.0;
    for (probs) |p| {
        if (!std.math.isFinite(p) or p < 0.0) return error.NonFiniteProbability;
        sum += p;
    }
    if (!(sum > 0.0) or !std.math.isFinite(sum) or @abs(sum - 1.0) > draft_sum_tol) {
        return error.InvalidDraftDistribution;
    }
    if (check_token) |tok| {
        if (tok >= probs.len) return error.TokenOutOfRange;
        if (!(probs[tok] > 0.0)) return error.ZeroMassDraftToken;
    }
}

/// Evaluates the exact strict-FP64 speculative acceptance test `u < p_target(x) / p_draft(x)`.
pub fn acceptStepF64(p_target_x: f64, p_draft_x: f64, u: f64) Error!bool {
    @setFloatMode(.strict);
    if (!std.math.isFinite(p_target_x) or p_target_x < 0.0) return error.NonFiniteProbability;
    if (!std.math.isFinite(p_draft_x) or p_draft_x < 0.0) return error.NonFiniteProbability;
    if (!std.math.isFinite(u) or u < 0.0 or u >= 1.0) return error.InvalidUniformDraw;
    if (!(p_draft_x > 0.0)) return error.ZeroMassDraftToken;
    if (p_target_x == 0.0) return false;
    if (p_target_x >= p_draft_x) return true;
    return u < (p_target_x / p_draft_x);
}

/// Computes unnormalized residual weights `max(0, p_target - p_draft)` in strict FP64 and returns their sum.
pub fn computeResidualF64(p_target: []const f64, p_draft: []const f64, out_residual: []f64) Error!f64 {
    @setFloatMode(.strict);
    if (p_target.len == 0) return error.EmptyVocab;
    if (p_draft.len != p_target.len or out_residual.len != p_target.len) return error.VocabMismatch;
    var total: f64 = 0.0;
    for (p_target, p_draft, out_residual) |pt, pd, *res| {
        const diff = if (pt > pd) pt - pd else 0.0;
        res.* = diff;
        total += diff;
    }
    return total;
}

/// Samples a token index from nonnegative FP64 weights with a positive-mass boundary guard.
pub fn sampleFromWeightsF64(weights: []const f64, total_weight: f64, u: f64) Error!u32 {
    @setFloatMode(.strict);
    if (weights.len == 0) return error.EmptyVocab;
    if (weights.len > std.math.maxInt(u32)) return error.VocabTooLarge;
    if (!std.math.isFinite(u) or u < 0.0 or u >= 1.0) return error.InvalidUniformDraw;
    if (!(total_weight > 0.0) or !std.math.isFinite(total_weight)) return error.ZeroTotalMass;

    const target = u * total_weight;
    var cdf: f64 = 0.0;
    var last_pos: ?u32 = null;
    for (weights, 0..) |w, idx| {
        if (!std.math.isFinite(w) or w < 0.0) return error.NonFiniteProbability;
        if (w == 0.0) continue;
        last_pos = @intCast(idx);
        cdf += w;
        if (cdf > target) return @intCast(idx);
    }
    return last_pos orelse error.ZeroTotalMass;
}

/// Samples a replacement token from `norm(max(0, p_target - p_draft))` using `scratch`.
pub fn sampleResidualF64(
    p_target: []const f64,
    p_draft: []const f64,
    u: f64,
    scratch: []f64,
) Error!u32 {
    @setFloatMode(.strict);
    const total = try computeResidualF64(p_target, p_draft, scratch);
    if (total > 0.0 and std.math.isFinite(total)) {
        return sampleFromWeightsF64(scratch, total, u);
    }
    var fallback_sum: f64 = 0.0;
    for (p_target) |pt| fallback_sum += pt;
    return sampleFromWeightsF64(p_target, fallback_sum, u);
}

/// Validates tree size, token range, parent indices and acyclicity across all nodes.
pub fn validateTreeTopology(nodes: []const TreeNode, vocab: usize) Error!void {
    if (vocab == 0) return error.EmptyVocab;
    if (vocab > std.math.maxInt(u32)) return error.VocabTooLarge;
    if (nodes.len == 0 or nodes.len > max_block_len) return error.InvalidBlockLength;

    for (nodes) |node| {
        if (node.token >= vocab) return error.TokenOutOfRange;
        if (node.parent < -1 or node.parent >= @as(i32, @intCast(nodes.len))) {
            return error.InvalidParentIndex;
        }
    }
    for (0..nodes.len) |start| {
        var cur: i32 = @intCast(start);
        var steps: usize = 0;
        while (cur != -1) {
            steps += 1;
            if (steps > nodes.len) return error.TreeCycleDetected;
            cur = nodes[@intCast(cur)].parent;
        }
    }
}

/// Verifies a linear draft chain directly over pre-normalized strict-FP64 target and draft distributions.
pub fn verifyLinearProbsF64(
    draft_tokens: []const u32,
    target_probs: []const []const f64,
    draft_probs: []const []const f64,
    rng_in: DeterministicRng,
    scratch: []f64,
) Error!VerifyOutcome {
    @setFloatMode(.strict);
    const k = draft_tokens.len;
    if (k == 0 or k > max_block_len) return error.InvalidBlockLength;
    if (target_probs.len != k + 1) return error.TargetCountMismatch;
    if (draft_probs.len != k) return error.DraftCountMismatch;
    const vocab = target_probs[0].len;
    if (vocab == 0) return error.EmptyVocab;
    if (scratch.len != vocab) return error.VocabMismatch;

    for (target_probs) |row| {
        if (row.len != vocab) return error.VocabMismatch;
        try validateProbsSliceF64(row, null);
    }
    for (draft_probs, draft_tokens) |row, tok| {
        if (row.len != vocab) return error.VocabMismatch;
        try validateProbsSliceF64(row, tok);
    }

    var rng = rng_in;
    var out = VerifyOutcome{ .rng_after = rng };
    for (draft_tokens, 0..) |tok, pos| {
        const u = rng.nextUniformF64();
        if (try acceptStepF64(target_probs[pos][tok], draft_probs[pos][tok], u)) {
            out.accepted_tokens[out.accepted_len] = tok;
            out.accepted_nodes[out.accepted_len] = @intCast(pos);
            out.accepted_len += 1;
        } else {
            const u_res = rng.nextUniformF64();
            out.bonus_token = try sampleResidualF64(target_probs[pos], draft_probs[pos], u_res, scratch);
            out.rejected_at = pos;
            out.rng_after = rng;
            return out;
        }
    }
    const u_bonus = rng.nextUniformF64();
    var sum_bonus: f64 = 0.0;
    for (target_probs[k]) |pt| sum_bonus += pt;
    out.bonus_token = try sampleFromWeightsF64(target_probs[k], sum_bonus, u_bonus);
    out.rng_after = rng;
    return out;
}

/// Verifies a linear draft chain (`k = 1..64`) from `f32` target logits and optional `f32` draft distributions.
pub fn verifyLinearBlock(
    allocator: std.mem.Allocator,
    spec: LinearBlockSpec,
    sampling: SamplingConfig,
    rng_in: DeterministicRng,
) Error!VerifyOutcome {
    const k = spec.draft_tokens.len;
    if (k == 0 or k > max_block_len) return error.InvalidBlockLength;
    var nodes: [max_block_len]TreeNode = undefined;
    for (spec.draft_tokens, 0..) |tok, i| {
        nodes[i] = .{
            .token = tok,
            .parent = if (i == 0) -1 else @as(i32, @intCast(i - 1)),
        };
    }
    return verifyTreeBlock(allocator, .{
        .nodes = nodes[0..k],
        .target_logits = spec.target_logits,
        .draft_probs = spec.draft_probs,
    }, sampling, rng_in);
}

/// Verifies an arbitrary multi-branch draft tree (`1..64` nodes) with exact FP64 residual updates.
pub fn verifyTreeBlock(
    allocator: std.mem.Allocator,
    spec: TreeBlockSpec,
    sampling: SamplingConfig,
    rng_in: DeterministicRng,
) Error!VerifyOutcome {
    @setFloatMode(.strict);
    try validateSampling(sampling);
    const n = spec.nodes.len;
    if (n == 0 or n > max_block_len) return error.InvalidBlockLength;
    if (spec.target_logits.len != n + 1) return error.TargetCountMismatch;
    const vocab = spec.target_logits[0].len;
    try validateTreeTopology(spec.nodes, vocab);

    for (spec.target_logits) |row| {
        if (row.len != vocab) return error.VocabMismatch;
        for (row) |raw| {
            if (!std.math.isFinite(raw)) return error.NonFiniteLogit;
        }
    }

    if (sampling.temperature == 0.0) {
        if (spec.draft_probs) |dp| {
            if (dp.len != n) return error.DraftCountMismatch;
            const tmp = try allocator.alloc(f64, vocab);
            defer allocator.free(tmp);
            for (dp, spec.nodes) |row, node| {
                try validateAndNormalizeDraftProbsF64(row, node.token, tmp);
            }
        }
        return verifyTreeGreedy(spec.nodes, spec.target_logits, rng_in);
    }

    const draft_probs = spec.draft_probs orelse return error.MissingDraftDistribution;
    if (draft_probs.len != n) return error.DraftCountMismatch;

    const p_cur = try allocator.alloc(f64, vocab);
    defer allocator.free(p_cur);
    const p_draft = try allocator.alloc(f64, vocab);
    defer allocator.free(p_draft);
    const next_res = try allocator.alloc(f64, vocab);
    defer allocator.free(next_res);

    for (draft_probs, spec.nodes) |row, node| {
        try validateAndNormalizeDraftProbsF64(row, node.token, p_draft);
    }

    var rng = rng_in;
    var out = VerifyOutcome{ .rng_after = rng };
    var cur_parent: i32 = -1;
    var target_row: usize = 0;

    while (true) {
        try logitsToProbsF64(allocator, spec.target_logits[target_row], sampling, p_cur);
        var accepted_child: ?usize = null;
        var first_rejected: ?usize = null;

        for (spec.nodes, 0..) |node, idx| {
            if (node.parent != cur_parent) continue;
            try validateAndNormalizeDraftProbsF64(draft_probs[idx], node.token, p_draft);
            const u = rng.nextUniformF64();
            if (try acceptStepF64(p_cur[node.token], p_draft[node.token], u)) {
                accepted_child = idx;
                break;
            }
            if (first_rejected == null) first_rejected = idx;
            const res_sum = try computeResidualF64(p_cur, p_draft, next_res);
            if (res_sum > 0.0 and std.math.isFinite(res_sum)) {
                for (p_cur, next_res) |*dst, r| dst.* = r / res_sum;
            }
        }

        if (accepted_child) |child_idx| {
            out.accepted_tokens[out.accepted_len] = spec.nodes[child_idx].token;
            out.accepted_nodes[out.accepted_len] = @intCast(child_idx);
            out.accepted_len += 1;
            cur_parent = @intCast(child_idx);
            target_row = child_idx + 1;
            continue;
        }

        const u_final = rng.nextUniformF64();
        var sum_final: f64 = 0.0;
        for (p_cur) |p| sum_final += p;
        out.bonus_token = try sampleFromWeightsF64(p_cur, sum_final, u_final);
        out.rejected_at = first_rejected;
        out.rng_after = rng;
        return out;
    }
}

fn verifyTreeGreedy(
    nodes: []const TreeNode,
    target_logits: []const []const f32,
    rng_in: DeterministicRng,
) Error!VerifyOutcome {
    var out = VerifyOutcome{ .rng_after = rng_in };
    var cur_parent: i32 = -1;
    var target_row: usize = 0;

    while (true) {
        const winner = try greedyArgmaxF64(target_logits[target_row]);
        var accepted_child: ?usize = null;
        var first_child: ?usize = null;
        for (nodes, 0..) |node, idx| {
            if (node.parent != cur_parent) continue;
            if (first_child == null) first_child = idx;
            if (node.token == winner) {
                accepted_child = idx;
                break;
            }
        }
        if (accepted_child) |child_idx| {
            out.accepted_tokens[out.accepted_len] = winner;
            out.accepted_nodes[out.accepted_len] = @intCast(child_idx);
            out.accepted_len += 1;
            cur_parent = @intCast(child_idx);
            target_row = child_idx + 1;
            continue;
        }
        out.bonus_token = winner;
        out.rejected_at = first_child;
        return out;
    }
}
