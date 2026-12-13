//! Opt-in 32/64-row Hybrid Spark copy-draft prior, concave verify pricing, Contains tail, and prediction sentinel.
const std = @import("std");
const Allocator = std.mem.Allocator;
const lookup = @import("lookup.zig");
const calib = @import("calib.zig");
pub const max_linear: usize = hybrid_wide_max_rows;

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
        if (s.enabled and s.contains and tree_branches > 0) return error.ContainsIncompatibleWithTree; // extend skips a disabled parent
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

/// Per-stream post-MTP copy-tail tracker (non-displacing: only appends after DSpark MTP rows).
pub const State = struct {
    last_len: u32 = 0,
    last_mtp: u32 = 0,
    last_from_ctx: bool = false,
    ctx_kept: f64 = 0.0,
    ctx_tried: f64 = 0.0,

    pub fn recordWindow(s: *State, tokens_len: usize, parents: ?[]const i32, mtp_n: u32) void {
        if (parents == null and tokens_len <= max_linear) {
            s.last_len = @intCast(tokens_len);
            s.last_mtp = mtp_n;
        } else {
            s.last_len = 0;
        }
    }

    pub fn consumeLast(s: *State, kept_rows: usize) void {
        if (s.last_len == 0) return;
        const total: usize = s.last_len;
        const mtp: usize = s.last_mtp;
        const from_ctx = s.last_from_ctx;
        s.last_len = 0;
        if (from_ctx and total > 1 + mtp and kept_rows >= 1 + mtp) {
            const tail_total = total - (1 + mtp);
            const tail_kept = kept_rows - (1 + mtp);
            const tail_obs = @min(tail_total, tail_kept + 1);
            s.ctx_kept = s.ctx_kept * 0.85 + @as(f64, @floatFromInt(tail_kept));
            s.ctx_tried = s.ctx_tried * 0.85 + @as(f64, @floatFromInt(tail_obs));
        }
    }

    fn tailProb(s: *const State) f64 {
        return @min(0.95, (s.ctx_kept + 2.0 * 0.78) / (s.ctx_tried + 2.0));
    }

    /// Append matched context suffix tokens after DSpark MTP rows with logistic + Bayes shrunk confidences.
    pub fn extend(
        s: *State,
        hybrid: Settings,
        ctx_all: []const u32,
        anchor: u32,
        held: *[max_linear]u32,
        conf: *[max_linear]f64,
        n_held: *u32,
        depth_cap: u32,
        cal: *const calib.Calibration,
    ) void {
        s.last_from_ctx = false;
        const base_n = n_held.*;
        if (!hybrid.enabled or !hybrid.contains or base_n == 0) return;
        const max_total: u32 = @min(depth_cap, @as(u32, @intCast(hybrid.max_rows - 1)));
        if (max_total <= base_n) return;
        const room: usize = @min(max_total - base_n, max_linear - base_n);
        if (room == 0) return;

        var qbuf: [default_max_rows]u32 = undefined;
        var qlen: usize = 0;
        const tail_need: usize = 1 + @min(base_n, default_max_rows - 1);
        const ctx = if (ctx_all.len > 0 and ctx_all[ctx_all.len - 1] == anchor) ctx_all[0 .. ctx_all.len - 1] else ctx_all;
        const ctx_take: usize = @min(ctx.len, default_max_rows -| tail_need);
        if (ctx_take > 0) {
            @memcpy(qbuf[0..ctx_take], ctx[ctx.len - ctx_take ..]);
            qlen += ctx_take;
        }
        qbuf[qlen] = anchor;
        qlen += 1;
        const take_b: usize = @min(base_n, default_max_rows - qlen);
        @memcpy(qbuf[qlen .. qlen + take_b], held[0..take_b]);
        qlen += take_b;
        const query = qbuf[0..qlen];
        if (ctx.len < 4 or qlen < 3) return;

        const scan_start: usize = if (ctx.len > 8192) ctx.len - 8192 else 0;
        const last0 = query[qlen - 1];
        const last1 = query[qlen - 2];
        const last2 = query[qlen - 3];
        var best_mlen: usize = 0;
        var best_idx: usize = 0;
        var runner_mlen: usize = 0;
        var runner_next: u32 = 0;
        var i: usize = ctx.len - 1;
        while (i > scan_start + 2) {
            i -= 1;
            if (ctx[i] != last0 or ctx[i - 1] != last1 or ctx[i - 2] != last2) continue;
            var mlen: usize = 3;
            const max_m = @min(@as(usize, 15), @min(qlen, i + 1));
            while (mlen < max_m and ctx[i - mlen] == query[qlen - 1 - mlen]) : (mlen += 1) {}
            if (i + 1 < ctx.len) {
                if (mlen > best_mlen) {
                    if (best_mlen > 0) {
                        runner_mlen = best_mlen;
                        runner_next = ctx[best_idx];
                    }
                    best_mlen = mlen;
                    best_idx = i + 1;
                } else if (mlen > runner_mlen) {
                    runner_mlen = mlen;
                    runner_next = ctx[i + 1];
                }
            }
        }
        if (best_mlen < 3 or best_idx >= ctx.len) return;

        const ext_len: usize = @min(room, ctx.len - best_idx);
        if (hybrid.copy_logistic) {
            var hs: [max_linear]f64 = undefined;
            var qs: [max_linear]f64 = undefined;
            const total_k = @min(@as(usize, base_n) + ext_len, max_linear);
            const agree = runner_mlen >= 3 and runner_next == ctx[best_idx];
            ngramConditionalProbs(best_mlen, agree, total_k, hs[0..total_k]);
            bayesShrinkProbs(hs[base_n..total_k], s.ctx_kept, s.ctx_tried, 2.0, qs[0..ext_len]);
            for (0..ext_len) |j| {
                const idx = base_n + @as(u32, @intCast(j));
                held[idx] = ctx[best_idx + j];
                const fac = @max(cal.factor(idx), 0.05);
                conf[idx] = @min(0.99, qs[j] / fac);
            }
        } else {
            const q_tail = s.tailProb();
            for (0..ext_len) |j| {
                const idx = base_n + @as(u32, @intCast(j));
                held[idx] = ctx[best_idx + j];
                const fac = @max(cal.factor(idx), 0.05);
                conf[idx] = @min(0.95, q_tail / fac);
            }
        }
        n_held.* = base_n + @as(u32, @intCast(ext_len));
        s.last_from_ctx = true;
    }
};

test "State.extend appends non-displacing copy tail after MTP drafts and tracks acceptance" {
    const gpa = std.testing.allocator;
    var cal = try calib.Calibration.init(gpa, 5);
    defer cal.deinit(gpa);
    const ctx = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 10, 20 };
    var held: [max_linear]u32 = @splat(0);
    var conf: [max_linear]f64 = @splat(0.0);
    held[0] = 40;
    held[1] = 50;
    conf[0] = 0.9;
    conf[1] = 0.85;
    var n: u32 = 2;
    var st: State = .{};
    st.extend(.{ .enabled = true, .max_rows = 32, .concave_copy = true, .copy_logistic = true, .contains = true }, &ctx, 30, &held, &conf, &n, 31, &cal);
    try std.testing.expect(st.last_from_ctx);
    try std.testing.expectEqual(@as(u32, 11), n);
    try std.testing.expectEqualSlices(u32, &.{ 40, 50, 60, 70, 80, 90, 100, 110, 120, 10, 20 }, held[0..n]);
    var n_off: u32 = 2;
    var st_off: State = .{};
    st_off.extend(.{}, &ctx, 30, &held, &conf, &n_off, 31, &cal);
    try std.testing.expect(!st_off.last_from_ctx and n_off == 2);
    st.recordWindow(1 + n, null, 2);
    st.consumeLast(1 + n);
    try std.testing.expect(st.ctx_kept > 0.0 and st.ctx_tried > 0.0);
}

test "State.extend does not underflow when ctx[0..2] matches the query tail" {
    const gpa = std.testing.allocator;
    var cal = try calib.Calibration.init(gpa, 5);
    defer cal.deinit(gpa);
    const ctx = [_]u32{ 40, 50, 99, 100 };
    var held: [max_linear]u32 = @splat(0);
    var conf: [max_linear]f64 = @splat(0.0);
    held[0] = 40;
    held[1] = 50;
    conf[0] = 0.9;
    conf[1] = 0.85;
    var n: u32 = 2;
    var st: State = .{};
    st.extend(.{ .enabled = true, .max_rows = 32, .concave_copy = true, .copy_logistic = true, .contains = true }, &ctx, 30, &held, &conf, &n, 31, &cal);
    try std.testing.expect(!st.last_from_ctx and n == 2);
}
