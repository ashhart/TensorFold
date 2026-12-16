//! The confidence head's correction per draft position, the siblings' per rank, and the acceptance report.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const decay = 0.97; // evidence at a position fades by this each round that reaches it
pub const prior = 2.0; // the factor's prior weight, in units of summed probability
pub const f_min = 0.2;
pub const f_max = 3.0;
pub const q_max = 0.995; // a calibrated chance never reaches 1
pub const m_bins = 4;
pub const m_prior = 2.5;
pub const m_group_lambda = 8.0; // hierarchical shrinkage weight of anchor(j=0)/tail(j>=1) toward pooled bin factor
pub const m_min = 0.30;
pub const m_max = 2.20;

/// Coupled-Gumbel score margin bin (s_(1) - s_(2)): [0, 0.4), [0.4, 1.2), [1.2, 2.5), [2.5, +inf).
pub fn marginBin(m: f64) usize {
    if (m < 0.4) return 0;
    if (m < 1.2) return 1;
    if (m < 2.5) return 2;
    return 3;
}

/// Per draft position: decayed kept drafts and summed confidences, plus residual coupled-Gumbel margin bins.
pub const Calibration = struct {
    kept: []f64,
    prob: []f64,
    m_kept: [m_bins]f64 = @splat(0.0),
    m_pred: [m_bins]f64 = @splat(0.0),
    /// Split anchor (group 0: j==0) vs tail (group 1: j>=1) residual margin accumulators (0049-E).
    group_kept: [2][m_bins]f64 = @splat(@splat(0.0)),
    group_pred: [2][m_bins]f64 = @splat(@splat(0.0)),
    margin_on: bool = true,

    pub fn init(gpa: Allocator, positions: usize) !Calibration {
        const kept = try gpa.alloc(f64, positions);
        errdefer gpa.free(kept);
        const prob = try gpa.alloc(f64, positions);
        @memset(kept, 0.0);
        @memset(prob, 0.0);
        return .{ .kept = kept, .prob = prob, .margin_on = @import("sys").environment.read(bool, "TF_DSV41_MARGIN_CAL", true) catch true };
    }

    pub fn deinit(c: *Calibration, gpa: Allocator) void {
        gpa.free(c.kept);
        gpa.free(c.prob);
    }

    pub fn factor(c: Calibration, j: usize) f64 {
        const at = @min(j, c.kept.len - 1);
        return @min(@max((c.kept[at] + prior) / (c.prob[at] + prior), f_min), f_max);
    }

    /// Draft j's chance to be kept given the ones before it were, from the head's confidence `p`.
    pub fn q(c: Calibration, j: usize, p: f64) f64 {
        return @min(@max(p, 0.0) * c.factor(j), q_max);
    }

    pub fn marginFactor(c: Calibration, j: usize, m: f64) f64 {
        if (!c.margin_on or !std.math.isFinite(m) or m < 0.0) return 1.0;
        const b = marginBin(m);
        const f_pool = (c.m_kept[b] + m_prior) / (c.m_pred[b] + m_prior);
        const g: usize = @intFromBool(j != 0);
        const f_grp = (c.group_kept[g][b] + m_group_lambda * f_pool) / (c.group_pred[g][b] + m_group_lambda);
        return @min(@max(f_grp, m_min), m_max);
    }

    /// Draft j's calibrated chance incorporating the realized coupled-Gumbel margin `m` (m < 0: unchanged).
    pub fn qWithMargin(c: Calibration, j: usize, p: f64, m: f64) f64 {
        return @min(c.q(j, p) * c.marginFactor(j, m), q_max);
    }

    /// A verified window: its drafts' confidences, `keep` the rows committed (1 + drafts kept).
    pub fn record(c: *Calibration, probs: []const f64, keep: usize) void {
        c.recordWithMargin(probs, &.{}, keep);
    }

    /// Like `record`, also updating residual coupled-Gumbel margin bins on verified prefix positions only.
    pub fn recordWithMargin(c: *Calibration, probs: []const f64, margins: []const f64, keep: usize) void {
        for (probs[0..@min(probs.len, c.kept.len)], 0..) |p, j| {
            if (j >= keep) break;
            const m: f64 = if (j < margins.len) margins[j] else -1.0;
            c.recordAt(j, p, m, j + 1 < keep);
        }
    }

    /// Record a single verified or counterfactual observation at draft position `j` (with optional margin `m >= 0`).
    pub fn recordAt(c: *Calibration, j: usize, p: f64, m: f64, kept: bool) void {
        if (j >= c.kept.len) return;
        const hit: f64 = if (kept) 1.0 else 0.0;
        const base_pred = c.q(j, p);
        c.kept[j] = c.kept[j] * decay + hit;
        c.prob[j] = c.prob[j] * decay + @max(p, 0.0);
        if (c.margin_on and std.math.isFinite(m) and m >= 0.0) {
            const b = marginBin(m);
            const g: usize = @intFromBool(j != 0);
            c.m_kept[b] = c.m_kept[b] * decay + hit;
            c.m_pred[b] = c.m_pred[b] * decay + base_pred;
            c.group_kept[g][b] = c.group_kept[g][b] * decay + hit;
            c.group_pred[g][b] = c.group_pred[g][b] * decay + base_pred;
        }
    }
};

/// Per sibling rank (2nd, 3rd... first token): decayed kept and summed draft probabilities.
pub const SibCal = struct {
    pub const s_prior = 2.0;
    pub const s_min = 0.05;
    pub const s_max = 4.0;
    pub const s_q_max = 0.95;
    kept: [3]f64 = @splat(0.0),
    prob: [3]f64 = @splat(0.0),

    pub fn factor(c: SibCal, j: usize) f64 {
        return @min(@max((c.kept[j] + s_prior) / (c.prob[j] + s_prior), s_min), s_max);
    }

    pub fn q(c: SibCal, j: usize, p: f64) f64 {
        return @min(@max(p, 0.0) * c.factor(j), s_q_max);
    }

    pub fn record(c: *SibCal, j: usize, p: f64, kept: bool) void {
        c.kept[j] = c.kept[j] * decay + @as(f64, @floatFromInt(@intFromBool(kept)));
        c.prob[j] = c.prob[j] * decay + @max(p, 0.0);
    }
};

/// Acceptance evidence for reports: per position the verified / kept drafts, first drafts kept by calibrated q bin.
pub const Stats = struct {
    pub const bins = 10;
    reached: [16]u64 = @splat(0),
    kept: [16]u64 = @splat(0),
    positions: usize,
    q1: [bins][2]u64 = @splat(.{ 0, 0 }),
    rounds: u64 = 0,
    zero: u64 = 0,
    joint: [4]u64 = @splat(0), // joint rounds, their rows, their drafts verified, zero-depth slots

    pub fn add(s: *Stats, q1: ?f64, verified: usize, keep: usize, first_kept: ?bool) void {
        for (0..@min(@min(verified, keep), s.positions)) |j| {
            s.reached[j] += 1;
            s.kept[j] += @intFromBool(j + 1 < keep);
        }
        if (q1) |q| if (first_kept) |k| {
            const b: usize = @min(@as(usize, @intFromFloat(q * bins)), bins - 1);
            s.q1[b][0] += 1;
            s.q1[b][1] += @intFromBool(k);
        };
    }
};

/// Dual calibrator separating greedy (T=0) and sampled (T>0) streams deterministically across TP ranks.
pub const SplitCal = struct {
    greedy: Calibration,
    sampled: Calibration,

    pub fn init(gpa: Allocator, positions: usize) !SplitCal {
        var greedy = try Calibration.init(gpa, positions);
        errdefer greedy.deinit(gpa);
        const sampled = try Calibration.init(gpa, positions);
        return .{ .greedy = greedy, .sampled = sampled };
    }

    pub fn deinit(c: *SplitCal, gpa: Allocator) void {
        c.greedy.deinit(gpa);
        c.sampled.deinit(gpa);
    }

    pub fn forRegime(c: *SplitCal, is_sampled: bool) *Calibration {
        return if (is_sampled) &c.sampled else &c.greedy;
    }

    pub fn forRegimeConst(c: *const SplitCal, is_sampled: bool) *const Calibration {
        return if (is_sampled) &c.sampled else &c.greedy;
    }

    pub fn factor(c: *const SplitCal, j: usize, is_sampled: bool) f64 {
        return c.forRegimeConst(is_sampled).factor(j);
    }

    pub fn q(c: *const SplitCal, j: usize, p: f64, is_sampled: bool) f64 {
        return c.forRegimeConst(is_sampled).q(j, p);
    }

    pub fn record(c: *SplitCal, probs: []const f64, keep: usize, is_sampled: bool) void {
        c.forRegime(is_sampled).record(probs, keep);
    }
};

test "the factor moves toward kept over summed confidence" {
    const gpa = std.testing.allocator;
    var c = try Calibration.init(gpa, 5);
    defer c.deinit(gpa);
    try std.testing.expectEqual(@as(f64, 1.0), c.factor(0));
    for (0..50) |_| c.record(&.{ 0.5, 0.5 }, 3); // both drafts kept every time at confidence 0.5
    try std.testing.expect(c.factor(0) > 1.5 and c.factor(9) == c.factor(4));
    try std.testing.expectEqual(q_max, c.q(0, 0.9));
}

test "split calibration isolates greedy and sampled regimes" {
    const gpa = std.testing.allocator;
    var sc = try SplitCal.init(gpa, 5);
    defer sc.deinit(gpa);
    for (0..40) |_| {
        sc.record(&.{ 0.5, 0.5 }, 3, false); // greedy keeps every draft
        sc.record(&.{ 0.5, 0.5 }, 1, true); // sampled rejects the first draft
    }
    try std.testing.expect(sc.factor(0, false) > 1.5);
    try std.testing.expect(sc.factor(0, true) < 0.4);
    try std.testing.expect(sc.q(0, 0.5, false) > sc.q(0, 0.5, true));
}
