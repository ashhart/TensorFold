//! Hybrid Layer-39 MTP + DFlash2 depth-0 fusion and Bayesian Gumbel-race tree pruning.
const std = @import("std");
const op = @import("qwen27_dflash").operators;

pub const default_mtp_weight: f64 = 0.75;
pub const default_rate_tau: f64 = 1.5;
pub const default_rate_gamma: f64 = 0.95;
pub const default_rate_min: u32 = 1;
const top_p_slack: f64 = 0.03;

/// Optional Layer-39 MTP head assist fused with DFlash2 on single-stream decode rounds.
pub fn MtpAssist(comptime L: type) type {
    const dr = L.drafter;
    return struct {
        ptr: *anyopaque,
        open: *const fn (ptr: *anyopaque, s: *L.Stream) anyerror!void,
        release: *const fn (ptr: *anyopaque, s: *L.Stream) void,
        absorb: *const fn (ptr: *anyopaque, item: dr.Absorb) anyerror!void,
        arm_step1: *const fn (ptr: *anyopaque, s: *L.Stream, logical_start: u64, ring_base: u64, rows_opt: ?[]const u32, follow: []const u32, ids: []u32, vals: []f32, succeeded: *bool) anyerror!bool,
        clear_step1: *const fn (ptr: *anyopaque) void,
        step1_topk: *const fn (ptr: *anyopaque, s: *L.Stream, logical_start: u64, ring_base: u64, rows_opt: ?[]const u32, follow: []const u32, kk: u32, ids: []u32, vals: []f32) anyerror!bool,
        readout_topk: *const fn (ptr: *anyopaque, s: *L.Stream, kk: u32, ids: []u32, vals: []f32) anyerror!bool,
    };
}

/// Fuses Layer-39 MTP depth-0 top-K into DFlash2 lattice row 0 via scale-preserving log-softmax blend.
pub fn fuseDepth0(candidates: []u32, unary: []f32, topk: u32, m_ids: []const u32, m_vals: []const f32, w: f64) void {
    const k: usize = @min(@as(usize, topk), 16);
    if (k == 0 or candidates.len < k or unary.len < k or m_ids.len < k or m_vals.len < k) return;
    if (w >= 0.999) {
        @memcpy(candidates[0..k], m_ids[0..k]);
        @memcpy(unary[0..k], m_vals[0..k]);
        return;
    }
    if (w <= 0.001) return;
    var m_max: f64 = -std.math.inf(f64);
    var d_max: f64 = -std.math.inf(f64);
    for (0..k) |i| {
        m_max = @max(m_max, @as(f64, m_vals[i]));
        d_max = @max(d_max, @as(f64, unary[i]));
    }
    var m_sum: f64 = 0.0;
    var d_sum: f64 = 0.0;
    for (0..k) |i| {
        m_sum += @exp(@as(f64, m_vals[i]) - m_max);
        d_sum += @exp(@as(f64, unary[i]) - d_max);
    }
    const m_lse = m_max + @log(m_sum);
    const d_lse = d_max + @log(d_sum);
    var u_ids: [32]u32 = undefined;
    var u_sc: [32]f64 = undefined;
    var u_n: usize = 0;
    const floor_lp: f64 = -14.0;
    for (0..k) |i| {
        const tok = m_ids[i];
        const lp_m = @as(f64, m_vals[i]) - m_lse;
        var lp_d: f64 = floor_lp;
        for (0..k) |j| {
            if (candidates[j] == tok) {
                lp_d = @as(f64, unary[j]) - d_lse;
                break;
            }
        }
        u_ids[u_n] = tok;
        u_sc[u_n] = w * lp_m + (1.0 - w) * lp_d;
        u_n += 1;
    }
    for (0..k) |j| {
        const tok = candidates[j];
        var seen = false;
        for (0..u_n) |q| if (u_ids[q] == tok) {
            seen = true;
            break;
        };
        if (seen) continue;
        const lp_d = @as(f64, unary[j]) - d_lse;
        u_ids[u_n] = tok;
        u_sc[u_n] = w * floor_lp + (1.0 - w) * lp_d;
        u_n += 1;
    }
    for (1..u_n) |i| {
        const tid = u_ids[i];
        const tsc = u_sc[i];
        var j = i;
        while (j > 0 and tsc > u_sc[j - 1]) : (j -= 1) {
            u_ids[j] = u_ids[j - 1];
            u_sc[j] = u_sc[j - 1];
        }
        u_ids[j] = tid;
        u_sc[j] = tsc;
    }
    for (0..k) |i| {
        candidates[i] = u_ids[i];
        unary[i] = @floatCast(u_sc[i]);
    }
}

/// Computes calibrated Bayesian Gumbel-race win probabilities for one draft lattice row.
pub fn rowWinProbs(
    comptime L: type,
    ids: []const u32,
    logits: []const f32,
    pos: u64,
    sampling: ?L.Sampling,
    tau_cal: f64,
    out_probs: *[16]f64,
) void {
    const k = @min(ids.len, 16);
    var zs: [16]f64 = undefined;
    var ord: [16]u8 = undefined;
    var is_greedy = true;
    var inv_t: f64 = 1.0;
    var eff_top_p: f64 = 1.0;
    var top_k: usize = k;
    var min_log: f64 = -std.math.inf(f64);
    var seed: u64 = 0;
    if (sampling) |smp| {
        if (smp.temperature > 0.0) {
            is_greedy = false;
            inv_t = 1.0 / smp.temperature;
            if (smp.top_p > 0.0 and smp.top_p < 1.0) eff_top_p = @min(1.0, smp.top_p + top_p_slack);
            if (smp.top_k > 0 and smp.top_k < top_k) top_k = smp.top_k;
            min_log = smp.minLog();
            seed = smp.seed;
        }
    }
    for (0..k) |i| {
        ord[i] = @intCast(i);
        zs[i] = @as(f64, logits[i]) * inv_t;
    }
    for (1..k) |i| {
        const oi = ord[i];
        const zi = zs[oi];
        var j = i;
        while (j > 0 and zi > zs[ord[j - 1]]) : (j -= 1) ord[j] = ord[j - 1];
        ord[j] = oi;
    }
    var keep: usize = if (is_greedy) k else top_k;
    const z0 = zs[ord[0]];
    if (!is_greedy and eff_top_p < 1.0) {
        var w: [16]f64 = undefined;
        var total: f64 = 0.0;
        for (0..keep) |j| {
            w[j] = @exp(zs[ord[j]] - z0);
            total += w[j];
        }
        if (total > 0.0 and std.math.isFinite(total)) {
            var cum: f64 = 0.0;
            var below: usize = 0;
            for (0..keep) |j| {
                cum += w[j] / total;
                if (cum < eff_top_p) below += 1;
            }
            keep = @min(keep, below + 1);
        }
    }
    if (!is_greedy and std.math.isFinite(min_log)) {
        const fl = z0 + min_log;
        var m: usize = 0;
        for (0..keep) |j| {
            if (zs[ord[j]] >= fl) m += 1 else break;
        }
        keep = @max(1, m);
    }
    var in_nuc: u16 = 0;
    for (0..keep) |j| in_nuc |= (@as(u16, 1) << @intCast(ord[j]));
    var sc: [16]f64 = undefined;
    var smax: f64 = -std.math.inf(f64);
    const eff_tau = if (tau_cal > 0.01) tau_cal else 1.0;
    const use_gumbel = (!is_greedy and tau_cal > 0.01);
    const max_u: f32 = @bitCast(@as(u32, 0x3F7FFFFF));
    for (0..k) |i| {
        if ((in_nuc & (@as(u16, 1) << @intCast(i))) == 0) {
            sc[i] = -1e9;
        } else {
            var v = zs[i];
            if (use_gumbel) {
                const u_raw = L.gpu_rule.uniform24(seed, @intCast(pos), ids[i]);
                const u: f64 = @as(f64, @min(u_raw, max_u));
                v += -@log(-@log(u));
            }
            sc[i] = v / eff_tau;
        }
        if (sc[i] > smax) smax = sc[i];
    }
    var denom: f64 = 0.0;
    for (0..k) |i| {
        const ex = if (sc[i] > -1e8) @exp(sc[i] - smax) else 0.0;
        out_probs[i] = ex;
        denom += ex;
    }
    if (denom > 0.0 and std.math.isFinite(denom)) {
        for (0..k) |i| out_probs[i] /= denom;
    }
}

/// Prunes a candidate draft tree to the prefix maximizing expected accepted tokens per millisecond.
pub fn ratePruneTree(
    comptime L: type,
    held: *[15]u32,
    parents: *[15]i32,
    probs: *[15]f64,
    count: *u32,
    is_tree: bool,
    lattice: op.Lattice,
    have_mtp: bool,
    m0_ids: []const u32,
    m0_vals: []const f32,
    first_pos: u64,
    sampling: ?L.Sampling,
) void {
    if (!is_tree or count.* <= 1) return;
    const n = @as(usize, count.*);
    const depth_max = @min(@as(usize, lattice.depth), 16);
    const tk = @min(@as(usize, lattice.topk), 16);
    if (depth_max == 0 or tk == 0) return;
    var row_p: [16][16]f64 = undefined;
    for (0..depth_max) |d| {
        if (d == 0 and have_mtp) {
            rowWinProbs(L, m0_ids[0..tk], m0_vals[0..tk], first_pos, sampling, default_rate_tau, &row_p[0]);
        } else {
            const off = d * @as(usize, lattice.topk);
            rowWinProbs(L, lattice.candidates[off .. off + tk], lattice.unary[off .. off + tk], first_pos + d, sampling, default_rate_tau, &row_p[d]);
        }
    }
    var dep: [15]usize = undefined;
    var q: [15]f64 = undefined;
    for (0..n) |i| {
        const par = parents[i];
        const d_i: usize = if (par < 0) 0 else dep[@intCast(par)] + 1;
        dep[i] = d_i;
        var p_cond: f64 = 0.02;
        if (d_i < depth_max) {
            const ids_row = if (d_i == 0 and have_mtp) m0_ids[0..tk] else lattice.candidates[d_i * @as(usize, lattice.topk) ..][0..tk];
            for (0..tk) |j| {
                if (ids_row[j] == held[i]) {
                    p_cond = row_p[d_i][j];
                    break;
                }
            }
        }
        q[i] = if (par < 0) p_cond else q[@intCast(par)] * p_cond * default_rate_gamma;
        probs[i] = q[i];
    }
    const base_ms = [_]f64{ 0.0, 7.1, 9.24, 10.05, 10.86, 11.19, 11.74, 12.20, 12.67, 13.30, 13.85, 14.40, 14.95, 15.50, 16.05, 16.60, 17.15 };
    const mtp_add: f64 = if (have_mtp) 0.50 else 0.0;
    const min_k: usize = @min(n, @max(@as(usize, 1), @as(usize, default_rate_min)));
    var best_k: usize = min_k;
    var best_rate: f64 = -1.0;
    var expected: f64 = 1.0;
    for (0..n) |i| {
        expected += q[i];
        const k = i + 1;
        if (k < min_k) continue;
        const m = k + 1;
        const cost = base_ms[@min(m, 16)] + mtp_add;
        const rate = expected / cost;
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    count.* = @intCast(best_k);
}

test "dflash2_hybrid: fuseDepth0 blends MTP and DFlash2 top-K in log-softmax space" {
    var cands = [_]u32{ 10, 20, 30, 40 };
    var unary = [_]f32{ 10.0, 8.0, 2.0, 1.0 };
    const m_ids = [_]u32{ 20, 99, 10, 50 };
    const m_vals = [_]f32{ 12.0, 9.0, 6.0, 1.0 };
    fuseDepth0(&cands, &unary, 4, &m_ids, &m_vals, 0.75);
    try std.testing.expectEqual(@as(u32, 20), cands[0]);
    try std.testing.expect(unary[0] > unary[1] and unary[1] > unary[2]);
}
