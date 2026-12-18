//! Clean-room tree-head candidate scorer and best-first verification tree builder for SoloSpec.
const std = @import("std");
const weights = @import("weights.zig");
const schedule = @import("schedule.zig");

pub const max_nodes = schedule.max_window;
pub const default_branch: usize = 4;

/// Draft candidate table over `rows` positions, each holding `topk` token ids and unary logits.
pub const Candidates = struct {
    rows: usize,
    topk: usize,
    ids: []const u32,
    logits: []const f32,
    hidden: ?[]const f32 = null,
    d_h: usize = 0,
    embed_ctx: ?*const anyopaque = null,
    embed_fn: ?*const fn (ctx: *const anyopaque, token_id: u32, out: []f32) bool = null,

    pub fn idAt(self: Candidates, row: usize, col: usize) u32 {
        return self.ids[row * self.topk + col];
    }

    pub fn logitAt(self: Candidates, row: usize, col: usize) f32 {
        return self.logits[row * self.topk + col];
    }

    pub fn validate(self: Candidates) !void {
        if (self.rows == 0 or self.rows > max_nodes or self.topk == 0 or self.topk > 64) {
            return error.InvalidCandidates;
        }
        const need = try std.math.mul(usize, self.rows, self.topk);
        if (self.ids.len < need or self.logits.len < need) return error.InvalidCandidates;
        for (self.logits[0..need]) |v| {
            if (!std.math.isFinite(v)) return error.ProposalNonfinite;
        }
        if (self.hidden) |h| {
            const h_need = try std.math.mul(usize, self.rows, self.d_h);
            if (self.d_h == 0 or h.len < h_need) return error.InvalidCandidates;
        }
    }
};

/// Selected speculative verification tree compatible with core/lanes draft_tree parent DAG invariants.
pub const Proposal = struct {
    len: usize = 0,
    tokens: [max_nodes]u32 = @splat(0),
    parents: [max_nodes]i32 = @splat(-1),
    depths: [max_nodes]u32 = @splat(0),
    own_logp: [max_nodes]f64 = @splat(0.0),
    path_logp: [max_nodes]f64 = @splat(0.0),

    pub fn validate(self: *const Proposal, max_allowed: usize) !void {
        if (self.len == 0 or self.len > max_allowed or self.len > max_nodes) return error.InvalidProposalTree;
        if (self.parents[0] != -1 or self.depths[0] != 0) return error.InvalidProposalTree;
        for (0..self.len) |i| {
            const p = self.parents[i];
            if (p == -1) {
                if (self.depths[i] != 0) return error.InvalidProposalTree;
            } else {
                if (p < 0 or p >= @as(i32, @intCast(i))) return error.InvalidProposalTree;
                if (self.depths[i] != self.depths[@intCast(p)] + 1) return error.InvalidProposalTree;
            }
            if (!std.math.isFinite(self.own_logp[i]) or !std.math.isFinite(self.path_logp[i])) {
                return error.ProposalNonfinite;
            }
        }
    }

    /// Shift proposal parents under pending root row 0 for a verify window of length len + 1.
    pub fn toVerifyParents(self: *const Proposal, out: []i32) !usize {
        const total = self.len + 1;
        if (self.len == 0 or total > max_nodes or out.len < total) return error.InvalidProposalTree;
        out[0] = -1;
        for (0..self.len) |i| {
            const p = self.parents[i];
            out[i + 1] = if (p < 0) 0 else p + 1;
        }
        return total;
    }
};

/// Score candidate transitions with optional 17-tensor tree head and grow a best-first verification tree.
pub fn selectTree(
    gpa: std.mem.Allocator,
    head_opt: ?*const weights.LoadedTreeHead,
    cands: Candidates,
    carry: ?*const schedule.CarryState,
    pending_token: u32,
    max_tree_nodes: usize,
    branch_limit: usize,
) !Proposal {
    try cands.validate();
    if (max_tree_nodes == 0 or max_tree_nodes > max_nodes or branch_limit == 0) return error.InvalidTreeBudget;
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const a = scratch.allocator();
    var work: HeadWork = try HeadWork.init(a, head_opt, cands);
    const Open = struct {
        path_score: f64,
        own_logp: f64,
        parent: i32,
        token: u32,
        row: usize,
        rank: usize,
    };
    var open: [max_nodes * 8]Open = undefined;
    var n_open: usize = 0;
    var row_logp: [64]f64 = undefined;
    try scoreRow(head_opt, &work, cands, carry, 0, pending_token, cands.topk, &row_logp);
    const root_take = @min(cands.topk, branch_limit);
    var top_idx: [64]usize = undefined;
    topIndices(row_logp[0..cands.topk], root_take, &top_idx);
    for (0..root_take) |slot| {
        const j = top_idx[slot];
        open[n_open] = .{
            .path_score = row_logp[j],
            .own_logp = row_logp[j],
            .parent = -1,
            .token = cands.idAt(0, j),
            .row = 0,
            .rank = j,
        };
        n_open += 1;
    }
    var prop: Proposal = .{};
    while (prop.len < max_tree_nodes and n_open > 0) {
        var best_i: usize = 0;
        for (1..n_open) |i| {
            if (open[i].path_score > open[best_i].path_score) best_i = i;
        }
        const chosen = open[best_i];
        n_open -= 1;
        open[best_i] = open[n_open];
        const node_idx = prop.len;
        prop.tokens[node_idx] = chosen.token;
        prop.parents[node_idx] = chosen.parent;
        prop.depths[node_idx] = @intCast(chosen.row);
        prop.own_logp[node_idx] = chosen.own_logp;
        prop.path_logp[node_idx] = chosen.path_score;
        prop.len += 1;
        const next_row = chosen.row + 1;
        if (next_row >= cands.rows or prop.len >= max_tree_nodes) continue;
        try scoreRow(head_opt, &work, cands, null, next_row, chosen.token, chosen.rank, &row_logp);
        const child_take = @min(cands.topk, branch_limit);
        topIndices(row_logp[0..cands.topk], child_take, &top_idx);
        for (0..child_take) |slot| {
            if (n_open >= open.len) break;
            const j = top_idx[slot];
            open[n_open] = .{
                .path_score = chosen.path_score + row_logp[j],
                .own_logp = row_logp[j],
                .parent = @intCast(node_idx),
                .token = cands.idAt(next_row, j),
                .row = next_row,
                .rank = j,
            };
            n_open += 1;
        }
    }
    try prop.validate(max_tree_nodes);
    return prop;
}

const HeadWork = struct {
    enabled: bool = false,
    r: usize = 0,
    d_e: usize = 0,
    m_h: usize = 0,
    hid: usize = 0,
    emb_u: []f32 = &.{},
    emb_v: []f32 = &.{},
    proj_u: []f32 = &.{},
    proj_v: []f32 = &.{},
    proj_h: []f32 = &.{},
    m_u: []f32 = &.{},
    h_summary: []f32 = &.{},
    mlp_in: []f32 = &.{},
    mlp_h: []f32 = &.{},
    mlp_out: []f32 = &.{},

    fn init(a: std.mem.Allocator, head_opt: ?*const weights.LoadedTreeHead, cands: Candidates) !HeadWork {
        const head = head_opt orelse return .{};
        if (cands.hidden == null or cands.embed_fn == null or cands.embed_ctx == null) return .{};
        if (cands.d_h != head.config.d_h or cands.topk != head.config.k) return error.TreeHeadShapeMismatch;
        if (cands.rows > head.config.depth) return error.TreeHeadDepthExceeded;
        const r: usize = head.config.r;
        const d_e: usize = head.config.d_embed;
        const m_h: usize = head.config.m_h;
        const hid: usize = head.config.hid;
        return .{
            .enabled = true,
            .r = r,
            .d_e = d_e,
            .m_h = m_h,
            .hid = hid,
            .emb_u = try a.alloc(f32, d_e),
            .emb_v = try a.alloc(f32, d_e),
            .proj_u = try a.alloc(f32, r),
            .proj_v = try a.alloc(f32, r),
            .proj_h = try a.alloc(f32, r),
            .m_u = try a.alloc(f32, r),
            .h_summary = try a.alloc(f32, m_h),
            .mlp_in = try a.alloc(f32, head.config.mlpIn()),
            .mlp_h = try a.alloc(f32, hid),
            .mlp_out = try a.alloc(f32, head.config.mlpOut()),
        };
    }
};

fn scoreRow(
    head_opt: ?*const weights.LoadedTreeHead,
    work: *HeadWork,
    cands: Candidates,
    carry: ?*const schedule.CarryState,
    row: usize,
    parent_token: u32,
    parent_rank: usize,
    out_logp: *[64]f64,
) !void {
    const k = cands.topk;
    var raw: [64]f64 = undefined;
    var base_max: f64 = -std.math.inf(f64);
    for (0..k) |j| {
        const v: f64 = cands.logitAt(row, j);
        raw[j] = v;
        base_max = @max(base_max, v);
    }
    var centered: [64]f64 = undefined;
    var base_probs: [64]f64 = undefined;
    var base_sum: f64 = 0.0;
    for (0..k) |j| {
        centered[j] = raw[j] - base_max;
        const e = @exp(centered[j]);
        base_probs[j] = e;
        base_sum += e;
    }
    if (!std.math.isFinite(base_sum) or base_sum <= 0.0) return error.ProposalNonfinite;
    for (0..k) |j| base_probs[j] /= base_sum;
    if (!work.enabled or head_opt == null) {
        for (0..k) |j| {
            var s = centered[j];
            if (carry) |cs| {
                const cp = cs.probOf(cands.idAt(row, j));
                if (cp > 0.0) s += @log(@as(f64, cp) + 1e-6) * 0.25;
            }
            raw[j] = s;
        }
        return logSoftmax(raw[0..k], out_logp[0..k]);
    }
    const head = head_opt.?;
    const embed_fn = cands.embed_fn.?;
    const embed_ctx = cands.embed_ctx.?;
    if (!embed_fn(embed_ctx, parent_token, work.emb_u)) return error.MissingTokenEmbedding;
    matvecF32(head.wu_weight, work.emb_u, work.proj_u, work.r, work.d_e);
    matvecF32(head.m_weight, work.proj_u, work.m_u, work.r, work.r);
    const h_row = cands.hidden.?[row * cands.d_h ..][0..cands.d_h];
    matvecF32(head.wh_weight, h_row, work.proj_h, work.r, cands.d_h);
    const gh_row = head.gh[row * work.r ..][0..work.r];
    for (0..work.r) |idx| work.proj_h[idx] *= gh_row[idx];
    matvecF32(head.wm_weight, work.proj_h, work.h_summary, work.m_h, work.r);
    const g_row = head.g[row * work.r ..][0..work.r];
    const p_slot = @min(parent_rank, k);
    const t_base = (row * (k + 1) + p_slot) * k;
    var bil_vec: [64]f64 = undefined;
    var unary_vec: [64]f64 = undefined;
    var prior_vec: [64]f64 = undefined;
    var has_repeat = false;
    var carry_mass: f64 = 0.0;
    for (0..k) |j| {
        const tok = cands.idAt(row, j);
        if (!embed_fn(embed_ctx, tok, work.emb_v)) return error.MissingTokenEmbedding;
        matvecF32(head.wv_weight, work.emb_v, work.proj_v, work.r, work.d_e);
        var bil: f64 = 0.0;
        for (0..work.r) |idx| bil += @as(f64, work.m_u[idx]) * @as(f64, g_row[idx]) * @as(f64, work.proj_v[idx]);
        var unary: f64 = 0.0;
        for (0..work.d_e) |idx| unary += @as(f64, head.w_weight[idx]) * @as(f64, work.emb_v[idx]);
        const eq_bonus: f64 = if (tok == parent_token) head.eq[row] else 0.0;
        if (tok == parent_token) has_repeat = true;
        if (carry) |cs| carry_mass += cs.probOf(tok);
        bil_vec[j] = bil;
        unary_vec[j] = unary;
        prior_vec[j] = @as(f64, head.t_table[t_base + j]) + unary + eq_bonus;
    }
    const q_bias = evalDistSummary(head.q_weight, centered[0..k], base_probs[0..k]);
    const scale_a: f64 = @exp(@as(f64, head.log_a[row]));
    evalPositionMlp(head, work, .{
        .row = row,
        .centered = centered[0..k],
        .probs = base_probs[0..k],
        .bil = bil_vec[0..k],
        .unary = unary_vec[0..k],
        .prior = prior_vec[0..k],
        .parent_rank = parent_rank,
        .scale_a = scale_a,
        .q_bias = q_bias,
        .has_repeat = has_repeat,
        .carry_mass = carry_mass,
    });
    const temp_mod: f64 = std.math.clamp(@as(f64, work.mlp_out[k + 1]), -4.0, 4.0);
    const scale_eff = @exp(@as(f64, head.log_a[row]) + temp_mod);
    if (!std.math.isFinite(scale_eff)) return error.ProposalNonfinite;
    for (0..k) |j| {
        var score = scale_eff * centered[j] + prior_vec[j] + bil_vec[j] + @as(f64, work.mlp_out[j]);
        if (carry) |cs| {
            const cp = cs.probOf(cands.idAt(row, j));
            if (cp > 0.0) score += @log(@as(f64, cp) + 1e-6) * 0.25;
        }
        if (!std.math.isFinite(score)) return error.ProposalNonfinite;
        raw[j] = score;
    }
    try logSoftmax(raw[0..k], out_logp[0..k]);
    const c_logit = @as(f64, head.bn[row]) + q_bias + @as(f64, work.mlp_out[k]);
    const log_accept = logSigmoid(c_logit);
    if (!std.math.isFinite(log_accept)) return error.ProposalNonfinite;
    for (0..k) |j| out_logp[j] += log_accept;
}

const MlpFeatures = struct {
    row: usize,
    centered: []const f64,
    probs: []const f64,
    bil: []const f64,
    unary: []const f64,
    prior: []const f64,
    parent_rank: usize,
    scale_a: f64,
    q_bias: f64,
    has_repeat: bool,
    carry_mass: f64,
};

fn evalDistSummary(q_weight: []const f32, centered: []const f64, probs: []const f64) f64 {
    const k = centered.len;
    var ent: f64 = 0.0;
    for (probs) |p| {
        if (p > 1e-12) ent -= p * @log(p);
    }
    const margin = if (k >= 2) centered[0] - centered[1] else 0.0;
    var acc: f64 = 0.0;
    for (0..k) |i| {
        acc += @as(f64, q_weight[i]) * centered[i];
        acc += @as(f64, q_weight[k + i]) * probs[i];
    }
    acc += @as(f64, q_weight[2 * k]) * ent;
    acc += @as(f64, q_weight[2 * k + 1]) * margin;
    return acc;
}

fn evalPositionMlp(head: *const weights.LoadedTreeHead, work: *HeadWork, f: MlpFeatures) void {
    const k = f.centered.len;
    @memcpy(work.mlp_in[0..work.m_h], work.h_summary);
    var off = work.m_h;
    for (0..k) |i| work.mlp_in[off + i] = @floatCast(f.centered[i]);
    off += k;
    var cdf: f64 = 0.0;
    for (0..k) |i| work.mlp_in[off + i] = @floatCast(f.probs[i]);
    off += k;
    for (0..k) |i| {
        cdf += f.probs[i];
        work.mlp_in[off + i] = @floatCast(cdf);
    }
    off += k;
    for (0..k) |i| work.mlp_in[off + i] = @floatCast(f.bil[i]);
    off += k;
    for (0..k) |i| work.mlp_in[off + i] = @floatCast(f.prior[i]);
    off += k;
    var ent: f64 = 0.0;
    for (f.probs) |p| {
        if (p > 1e-12) ent -= p * @log(p);
    }
    var bil_sum: f64 = 0.0;
    var bil_max: f64 = -std.math.inf(f64);
    var unary_sum: f64 = 0.0;
    for (0..k) |i| {
        bil_sum += f.bil[i];
        bil_max = @max(bil_max, f.bil[i]);
        unary_sum += f.unary[i];
    }
    const inv_k = 1.0 / @as(f64, @floatFromInt(k));
    const depth_f: f64 = @floatFromInt(@max(head.config.depth, 1));
    const scalars = [15]f64{
        @as(f64, @floatFromInt(f.row)) / depth_f,
        @as(f64, @floatFromInt(f.parent_rank)) / @as(f64, @floatFromInt(@max(k, 1))),
        if (f.row == 0) 1.0 else 0.0,
        f.probs[0],
        if (k >= 2) f.probs[1] else 0.0,
        if (k >= 2) f.centered[0] - f.centered[1] else 0.0,
        ent,
        f.scale_a,
        f.q_bias,
        head.bn[f.row],
        bil_sum * inv_k,
        if (std.math.isFinite(bil_max)) bil_max else 0.0,
        unary_sum * inv_k,
        if (f.has_repeat) 1.0 else 0.0,
        f.carry_mass,
    };
    for (scalars, 0..) |sv, si| work.mlp_in[off + si] = @floatCast(sv);
    const in_dim = work.mlp_in.len;
    for (0..work.hid) |h_i| {
        var acc: f32 = head.mlp0_bias[h_i];
        const w_row = head.mlp0_weight[h_i * in_dim ..][0..in_dim];
        for (work.mlp_in, w_row) |xv, wv| acc += xv * wv;
        work.mlp_h[h_i] = if (acc > 0.0) acc else 0.0;
    }
    const out_dim = work.mlp_out.len;
    for (0..out_dim) |o_i| {
        var acc: f32 = head.mlp2_bias[o_i];
        const w_row = head.mlp2_weight[o_i * work.hid ..][0..work.hid];
        for (work.mlp_h, w_row) |hv, wv| acc += hv * wv;
        work.mlp_out[o_i] = acc;
    }
}

fn logSigmoid(x: f64) f64 {
    if (x >= 0.0) return -std.math.log1p(@exp(-x));
    return x - std.math.log1p(@exp(x));
}

fn matvecF32(w: []const f32, x: []const f32, out: []f32, rows: usize, cols: usize) void {
    for (0..rows) |r| {
        var acc: f32 = 0.0;
        const w_row = w[r * cols ..][0..cols];
        for (x, w_row) |xv, wv| acc += xv * wv;
        out[r] = acc;
    }
}

fn logSoftmax(scores: []const f64, out: []f64) !void {
    var most: f64 = -std.math.inf(f64);
    for (scores) |s| {
        if (!std.math.isFinite(s)) return error.ProposalNonfinite;
        most = @max(most, s);
    }
    var total: f64 = 0.0;
    for (scores) |s| total += @exp(s - most);
    if (!std.math.isFinite(total) or total <= 0.0) return error.ProposalNonfinite;
    const lse = most + @log(total);
    for (scores, out) |s, *dst| dst.* = s - lse;
}

fn topIndices(values: []const f64, count: usize, out: *[64]usize) void {
    var taken: [64]bool = @splat(false);
    for (0..count) |slot| {
        var best_idx: usize = 0;
        var best_val: f64 = -std.math.inf(f64);
        var found = false;
        for (0..values.len) |j| {
            if (!taken[j] and (!found or values[j] > best_val)) {
                best_val = values[j];
                best_idx = j;
                found = true;
            }
        }
        taken[best_idx] = true;
        out[slot] = best_idx;
    }
}
