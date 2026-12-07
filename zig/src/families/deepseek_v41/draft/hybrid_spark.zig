//! Opt-in 32/64-row Hybrid Spark copy-draft prior, concave verify pricing, Contains tail, and prediction sentinel.
const std = @import("std");
const Allocator = std.mem.Allocator;
const lookup = @import("lookup.zig");

pub const default_max_rows: usize = 16;
pub const hybrid_max_rows: usize = 32; // 1 warp: 31 copy drafts + 1 pending row
pub const hybrid_wide_max_rows: usize = 64; // reuses 48/64 CUDA row-graph buckets
pub const concave_knee_1: usize = 16;
pub const concave_knee_2: usize = 32;
pub const concave_hi_scale: f64 = 0.65;
pub const concave_wide_scale: f64 = 0.50;
pub const extend_max: usize = 256;
pub const prediction_sentinel: u32 = lookup.vbase + 1; // disjoint >= vbase separator for OpenAI prediction tokens

// Cohere Hybrid Spark (arXiv:2611.05611 Eq. 1) logistic prior coefficients; positions > 15 reuse beta_15[14].
const beta_15 = [_]f64{
    -0.220, 0.210, 0.360, 0.460, 0.530,
    0.585,  0.630, 0.670, 0.700, 0.725,
    0.748,  0.768, 0.785, 0.799, 0.811,
};
const w_first: f64 = -0.0893;
const w_rest: f64 = -0.0001;
const delta_agree: f64 = 1.2455;
const l_first: f64 = 1.1998;
const l_rest: f64 = 0.1322;
const kappa_first: f64 = 2.0118;
const kappa_rest: f64 = 1.8333;
pub const q_min: f64 = 0.01;
pub const q_max: f64 = 0.995;

/// Opt-in Hybrid Spark switches (default off, zero behavior change when unset).
pub const Settings = struct {
    enabled: bool = false,
    max_rows: usize = default_max_rows,
    concave_copy: bool = false,
    copy_logistic: bool = false,
    contains: bool = false,

    pub fn parse(get: *const fn ([*:0]const u8) ?[]const u8) !Settings {
        const on = try @import("sys").environment.value(bool, "TF_DSV41_HYBRID_SPARK", get("TF_DSV41_HYBRID_SPARK"), false);
        const max_rows = try @import("sys").environment.value(usize, "TF_DSV41_HYBRID_MAX_ROWS", get("TF_DSV41_HYBRID_MAX_ROWS"), if (on) hybrid_max_rows else default_max_rows);
        if (!on and max_rows > default_max_rows) return error.HybridMaxRowsRequiresEnable;
        return .{
            .enabled = on,
            .max_rows = max_rows,
            .concave_copy = try @import("sys").environment.value(bool, "TF_DSV41_C1_CONCAVE_COPY", get("TF_DSV41_C1_CONCAVE_COPY"), on),
            .copy_logistic = try @import("sys").environment.value(bool, "TF_DSV41_COPY_LOGISTIC", get("TF_DSV41_COPY_LOGISTIC"), on),
            .contains = try @import("sys").environment.value(bool, "TF_DSV41_HYBRID_CONTAINS", get("TF_DSV41_HYBRID_CONTAINS"), on),
        };
    }

    pub fn validateBoot(s: Settings, max_graph_rows: usize, graphs_on: bool, tree_branches: usize) !void {
        if (s.enabled and graphs_on and max_graph_rows < s.max_rows) return error.GraphRowsTooSmall;
        if (s.contains and tree_branches > 0) return error.ContainsIncompatibleWithTree;
    }
};

fn sigmoid(x: f64) f64 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const z = @exp(x);
    return z / (1.0 + z);
}

fn clampQ(v: f64) f64 {
    return @min(@max(v, q_min), q_max);
}

/// Extrapolate past measured verify[0..R-1] using piecewise-concave slopes (measured entries stay verbatim).
pub fn concaveVerifyTable(gpa: Allocator, base_verify: []const f64, target_rows: usize) ![]f64 {
    if (base_verify.len == 0) return error.EmptyVerifyTable;
    const need = @max(target_rows, base_verify.len);
    const out = try gpa.alloc(f64, need);
    @memcpy(out[0..base_verify.len], base_verify);
    if (need <= base_verify.len) return out;
    var base_slope: f64 = 0.0;
    if (base_verify.len >= 2) {
        const lo_i = @min(@as(usize, 7), base_verify.len - 2);
        const hi_i = @min(concave_knee_1 - 1, base_verify.len - 1);
        if (hi_i > lo_i) {
            base_slope = @max(0.0, (base_verify[hi_i] - base_verify[lo_i]) / @as(f64, @floatFromInt(hi_i - lo_i)));
        } else {
            base_slope = @max(0.0, base_verify[base_verify.len - 1] - base_verify[base_verify.len - 2]);
        }
    }
    var len = base_verify.len;
    while (len < need) : (len += 1) {
        const next_row = len + 1;
        const slope = if (next_row <= concave_knee_1)
            base_slope
        else if (next_row <= concave_knee_2)
            concave_hi_scale * base_slope
        else
            concave_wide_scale * base_slope;
        out[len] = out[len - 1] + slope;
    }
    return out;
}

/// Fill `out` with Cohere Hybrid Spark Eq. (1) per-position conditional acceptance priors h_1..h_k.
pub fn ngramConditionalProbs(match_len: usize, runner_up_agree: bool, copy_len_m: usize, out: []f64) void {
    const n_clamped: f64 = @floatFromInt(@max(@as(usize, 1), @min(match_len, 15)));
    const n_term = n_clamped - 5.0;
    const a: f64 = if (runner_up_agree) 1.0 else 0.0;
    const long_match = match_len >= 15;
    const m_clamped: f64 = @floatFromInt(@max(@as(usize, 15), @min(copy_len_m, extend_max)));
    const log_m: f64 = if (long_match) @log(m_clamped / 15.0) else 0.0;
    for (out, 0..) |*dst, pos| {
        const beta = if (pos < beta_15.len) beta_15[pos] else beta_15[beta_15.len - 1];
        var logit = beta + (if (pos == 0) w_first else w_rest) * n_term + delta_agree * a;
        if (long_match) logit += if (pos == 0) l_first + kappa_first * log_m else l_rest + kappa_rest * log_m;
        dst.* = clampQ(sigmoid(logit));
    }
}

/// Blend Eq. (1) logistic prior with online per-band Beta-Binomial (acc, tri) evidence.
pub fn bayesShrinkProbs(prior: []const f64, acc: f64, tri: f64, prior_weight: f64, out: []f64) void {
    const t = @max(0.0, tri);
    const w = @max(1e-6, prior_weight);
    const n = @min(prior.len, out.len);
    if (t <= 0.0) {
        for (prior[0..n], out[0..n]) |h, *dst| dst.* = clampQ(h);
        return;
    }
    const a = @max(0.0, @min(acc, t));
    const denom = t + w;
    for (prior[0..n], out[0..n]) |h, *dst| dst.* = clampQ((a + w * h) / denom);
}

/// Optimal extra copy-tail length t >= 0 maximizing E_tail(t) - rate * (verify[d_cap + t] - verify[d_cap]) > 0.
pub fn priceContainsTail(hs: []const f64, d_cap: usize, verify: []const f64, rate: f64) usize {
    if (d_cap == 0 or rate <= 0.0 or hs.len <= d_cap or verify.len <= d_cap + 1) return 0;
    const tail = hs[d_cap..];
    const max_t = @min(tail.len, verify.len - 1 - d_cap);
    const base_ms = verify[d_cap];
    var best_t: usize = 0;
    var best_v: f64 = 0.0;
    var exp_tail: f64 = 0.0;
    var prod: f64 = 1.0;
    for (1..max_t + 1) |t| {
        prod *= @min(@max(tail[t - 1], 0.0), q_max);
        exp_tail += prod;
        const delta_ms = @max(0.0, verify[d_cap + t] - base_ms);
        const val = exp_tail - rate * delta_ms;
        if (val > best_v + 1e-12) {
            best_v = val;
            best_t = t;
        }
    }
    return best_t;
}

pub const ContainsResult = struct { drafts: []const u32, extended: bool };

/// Contains-rule prefix check: when copy matches all of dspark_drafts and extends past it, graft the copy tail.
pub fn containsExtend(dspark_drafts: []const u32, copy_drafts: []const u32, max_drafts: usize) ContainsResult {
    const cap = @max(dspark_drafts.len, max_drafts);
    const g = copy_drafts[0..@min(copy_drafts.len, cap)];
    if (dspark_drafts.len > 0 and g.len > dspark_drafts.len and std.mem.eql(u32, g[0..dspark_drafts.len], dspark_drafts)) {
        return .{ .drafts = g, .extended = true };
    }
    return .{ .drafts = dspark_drafts, .extended = false };
}

/// Seed OpenAI `prediction` tokens into a SuffixIndex behind disjoint >= vbase sentinels.
pub fn seedPrediction(idx: *lookup.SuffixIndex, prediction_tokens: []const u32) !void {
    if (prediction_tokens.len == 0) return;
    try idx.extend(&.{prediction_sentinel});
    for (prediction_tokens) |tok| {
        if (tok < lookup.vbase) try idx.extend(&.{tok});
    }
    try idx.extend(&.{prediction_sentinel});
}

test "concave verify table keeps measured entries verbatim and scales slopes past 16 and 32 rows" {
    const gpa = std.testing.allocator;
    var base: [16]f64 = undefined;
    for (&base, 0..) |*v, i| v.* = 20.0 + 3.0 * @as(f64, @floatFromInt(i));
    const ext = try concaveVerifyTable(gpa, &base, 64);
    defer gpa.free(ext);
    try std.testing.expectEqual(@as(usize, 64), ext.len);
    for (base, ext[0..16]) |b, e| try std.testing.expectEqual(b, e);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0 * concave_hi_scale), ext[16] - ext[15], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0 * concave_wide_scale), ext[32] - ext[31], 1e-12);
}

test "logistic prior rewards runner-up agreement and Bayesian shrinkage adapts to evidence" {
    var agree: [8]f64 = undefined;
    var disagree: [8]f64 = undefined;
    ngramConditionalProbs(16, true, 32, &agree);
    ngramConditionalProbs(16, false, 32, &disagree);
    try std.testing.expect(agree[0] > disagree[0]);
    var shrunk: [8]f64 = undefined;
    bayesShrinkProbs(&agree, 0.0, 20.0, 2.0, &shrunk);
    try std.testing.expect(shrunk[0] < 0.15);
    bayesShrinkProbs(&agree, 0.0, 0.0, 2.0, &shrunk);
    try std.testing.expectApproxEqAbs(agree[0], shrunk[0], 1e-12);
}

test "Contains-rule grafting and priced tail selection stay bounded and rank-deterministic" {
    const d = [_]u32{ 10, 11, 12 };
    const g = [_]u32{ 10, 11, 12, 13, 14, 15, 16 };
    const res = containsExtend(&d, &g, 5);
    try std.testing.expect(res.extended);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12, 13, 14 }, res.drafts);
    const miss = containsExtend(&d, &.{ 10, 99, 12, 13 }, 5);
    try std.testing.expect(!miss.extended);
    var verify: [16]f64 = undefined;
    for (&verify, 0..) |*v, i| v.* = 20.0 + 2.0 * @as(f64, @floatFromInt(i));
    const hs = [_]f64{ 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95 };
    try std.testing.expect(priceContainsTail(&hs, 3, &verify, 0.1) > 0);
}

test "prediction sentinel isolates OpenAI prediction tokens from prompt n-grams and halts copy at boundary" {
    const gpa = std.testing.allocator;
    var idx = lookup.SuffixIndex.init(gpa, 3);
    defer idx.deinit();
    try seedPrediction(&idx, &.{ 100, 101, 102, 103, 104, 105 });
    try idx.extend(&.{ 200, 201, 100, 101, 102 });
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    const m = try idx.proposeWithFeatures(10, 3, extend_max, &out);
    try std.testing.expectEqual(@as(i64, 3), m.len);
    try std.testing.expect(m.runner_up_agree);
    try std.testing.expectEqualSlices(u32, &.{ 103, 104, 105 }, out.items);
}

test "hybrid spark settings default off, enable cleanly, and reject invalid values" {
    const Env = struct {
        var pairs: []const [2][]const u8 = &.{};
        fn get(name: [*:0]const u8) ?[]const u8 {
            for (pairs) |kv| if (std.mem.eql(u8, kv[0], std.mem.span(name))) return kv[1];
            return null;
        }
    };
    Env.pairs = &.{};
    const off = try Settings.parse(&Env.get);
    try std.testing.expect(!off.enabled and off.max_rows == default_max_rows and !off.contains);
    Env.pairs = &.{.{ "TF_DSV41_HYBRID_SPARK", "on" }};
    const on = try Settings.parse(&Env.get);
    try std.testing.expect(on.enabled and on.max_rows == hybrid_max_rows and on.concave_copy and on.copy_logistic and on.contains);
    Env.pairs = &.{.{ "TF_DSV41_HYBRID_MAX_ROWS", "32" }};
    try std.testing.expectError(error.HybridMaxRowsRequiresEnable, Settings.parse(&Env.get));
    Env.pairs = &.{ .{ "TF_DSV41_HYBRID_SPARK", "on" }, .{ "TF_DSV41_HYBRID_MAX_ROWS", "128" } };
    try std.testing.expectError(error.InvalidEnvironment, Settings.parse(&Env.get));
    Env.pairs = &.{};
}
