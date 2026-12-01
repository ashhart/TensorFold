//! Fixed-budget calibrated best-first DFlash2 draft tree and target tree-verify geometry/ABI.
const std = @import("std");

pub const env_enable = "TF_INK_DF2_TREE";
pub const env_budget = "TF_INK_DF2_TREE_BUDGET";
pub const env_slope = "TF_INK_DF2_TREE_SLOPE";
pub const env_gumbel_couple = "TF_INK_DF2_GUMBEL_COUPLE";
pub const env_gumbel_alpha = "TF_INK_DF2_GUMBEL_ALPHA";

pub const max_width: usize = 16;
pub const default_budget: u32 = 8;
pub const default_shared_budget: u32 = 6;
pub const default_slope: f32 = 0.85;
pub const default_gumbel_couple: bool = true;
pub const default_gumbel_alpha: f32 = 0.85;
/// Slack added to top_p over the renormalized top-k draft subset so boundary tokens inside full-vocab top_p stay
pub const coupled_top_p_slack: f64 = 0.03;
/// Minimum marginal expected acceptance for adding extra coupled tree nodes beyond the root draft.
pub const min_coupled_branch_score: f64 = 0.10;
pub const max_slots: usize = 7;
pub const max_k: usize = 16;
pub const max_children: usize = 6;
pub const max_visits: usize = 72;
pub const min_branch_score: f64 = 0.04;
pub const default_spine_floor: f64 = 0.5;

pub fn enabled() !bool {
    return @import("sys").environment.read(bool, env_enable, false);
}

pub fn budget() !u32 {
    return @import("sys").environment.read(u32, env_budget, default_budget);
}

pub fn initSlope() !f32 {
    return @import("sys").environment.read(f32, env_slope, default_slope);
}

pub fn resolveSharedBudget(raw: u32) u32 {
    return if (raw == 0) 0 else if (raw == 1) default_shared_budget else @min(raw, @as(u32, max_width));
}

pub fn gumbelCouple() !bool {
    return @import("sys").environment.read(bool, env_gumbel_couple, default_gumbel_couple);
}

pub fn gumbelAlpha() !f32 {
    return @import("sys").environment.read(f32, env_gumbel_alpha, default_gumbel_alpha);
}

const gumbel_below_one: f32 = @bitCast(@as(u32, 0x3f7f_ffff));

/// SplitMix64 matching core `lanes.gpu_full` keyed draw bit-for-bit.
pub fn splitmix64(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xbf58_476d_1ce4_e5b9;
    x ^= x >> 27;
    x *%= 0x94d0_49bb_1331_11eb;
    return x ^ (x >> 31);
}

/// Position key base matching core `lanes.gpu_full` keyed draw bit-for-bit.
pub fn keyBase(seed: u64, pos: u32) u64 {
    return splitmix64(splitmix64(seed +% 0x9e37_79b9_7f4a_7c15) ^ (@as(u64, pos) *% 0xd1b5_4a32_d192_ed03));
}

/// 24-bit uniform matching core `lanes.gpu_full` keyed draw bit-for-bit.
pub fn raceUniform(kb: u64, id: u32) f32 {
    const x = splitmix64(kb ^ @as(u64, id));
    const top: u32 = @intCast(x >> 40);
    const u: f32 = (@as(f32, @floatFromInt(top)) + 0.5) * (1.0 / 16777216.0);
    return @min(u, gumbel_below_one);
}

pub fn gumbelNoise(kb: u64, id: u32) f64 {
    const u: f64 = @as(f64, raceUniform(kb, id));
    return -@log(-@log(u));
}

/// Stream sampling parameters for keyed Gumbel-coupled DFlash2 drafting (depth r uses pos0 + r).
pub const GumbelCtx = struct {
    seed: u64,
    pos0: u32,
    inv_t: f64,
    top_p: f64,
    min_log: f64,
    top_k: u32,
    alpha: f64 = default_gumbel_alpha,
};

pub const EdgesSlot = extern struct {
    row_base: u32,
    slots: u32,
    seq_off: u32,
    pad: u32 = 0,
};

pub const EdgesArgs = extern struct {
    n_blocks: u32,
    rank: u32,
    k: u32,
    vocab: u32,
    ustride: u32,
    softcap: f32,
};

pub const TreeSeg = extern struct {
    row0: u32,
    rows: u32,
    base_pos: u32,
    pad: u32 = 0,
    depths: [max_width]u32,
    conv_taps: [max_width][4]u32,
    anc_row: [max_width][max_width]u8,
};

pub const PrepTreeArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    n_segs: u32,
    global: u32,
    qk_clip: f32,
    rel_clip: f32,
    floor_pos: f32,
    alpha: f32,
    eps: f32,
    pad: u32 = 0,
};

pub const StaticKvConvPrepTreeArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    global: u32,
    write_rel: u32,
    n_segs: u32,
    qk_clip: f32,
    rel_clip: f32,
    floor_pos: f32,
    alpha: f32,
    eps: f32,
};

pub const AttnTreeGqaArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    n_segs: u32,
    window: u32,
    chunk: u32,
    chunks: u32,
    scale: f32,
    rows: u32,
    chunk_max: u32 = 0,
    pad: u32 = 0,
};

pub const StageConvStaticTreeArgs = extern struct {
    width: u32,
    n_segs: u32,
    pairs: u32,
    pad: u32 = 0,
};

pub const PostConvTreeArgs = extern struct {
    raw_base: u64,
    width: u32,
    n_segs: u32,
    boundary: u32,
    pad: u32 = 0,
};

pub const ConvDynamicTreeArgs = extern struct {
    n_segs: u32,
    total_rows: u32,
    channels: u32,
    pad: u32 = 0,
};

pub const CommitTreeHistoriesArgs = extern struct {
    idx0: u32,
    idx1: u32,
    idx2: u32,
    slots: u32,
    tap_rows: u32,
};

pub const CommitTreeKvArgs = extern struct {
    base_pos: u32,
    path_len: u32,
    visits: u32,
    kv_width: u32,
    path: [max_width]u32,
    key_off: [max_visits]u64,
    val_off: [max_visits]u64,
    rings: [max_visits]u32,
};

comptime {
    if (@sizeOf(EdgesSlot) != 16 or @sizeOf(EdgesArgs) != 24) @compileError("df_edges ABI drift");
    if (@sizeOf(TreeSeg) != 592 or @offsetOf(TreeSeg, "conv_taps") != 80 or @offsetOf(TreeSeg, "anc_row") != 336) @compileError("InkTreeSeg ABI drift");
    if (@sizeOf(PrepTreeArgs) != 40 or @sizeOf(StaticKvConvPrepTreeArgs) != 40 or @sizeOf(AttnTreeGqaArgs) != 40) @compileError("tree attention args ABI drift");
    if (@sizeOf(StageConvStaticTreeArgs) != 16 or @sizeOf(PostConvTreeArgs) != 24 or @sizeOf(ConvDynamicTreeArgs) != 16) @compileError("tree conv args ABI drift");
    if (@sizeOf(CommitTreeHistoriesArgs) != 20 or @sizeOf(CommitTreeKvArgs) != 1520) @compileError("tree commit args ABI drift");
}

/// Deferred tree-path conv-history and KV compaction carried into the next command buffer under fuse_cb.
pub const DeferredTreeCommit = struct {
    conv_idx: [3]u32,
    base_pos: u32,
    path_len: u32,
    path: [max_width]u32,
    compact_kv: bool,
};

// Per-stream online logistic calibration: logit(p) = slope * logit(q) + intercepts[pos].
pub const Calib = struct {
    slope: f32 = default_slope,
    intercepts: [max_slots]f32 = .{ 0.0, -0.15, -0.30, -0.40, -0.45, -0.50, -0.50 },

    pub fn init(slope: f32) Calib {
        return .{ .slope = std.math.clamp(slope, 0.25, 4.0) };
    }

    pub fn estProb(c: *const Calib, q: f32, pos: usize) f32 {
        const qc = std.math.clamp(q, 1e-6, 1.0 - 1e-6);
        const lq = @log(qc / (1.0 - qc));
        const inter = c.intercepts[@min(pos, max_slots - 1)];
        const z = c.slope * lq + inter;
        return 1.0 / (1.0 + @exp(-z));
    }

    pub fn observe(c: *Calib, pos: usize, q: f32, accepted: bool) void {
        if (pos >= max_slots or !(q > 0.0) or !(q < 1.0)) return;
        const qc = std.math.clamp(q, 1e-6, 1.0 - 1e-6);
        const lq = @log(qc / (1.0 - qc));
        const p = 1.0 / (1.0 + @exp(-(c.slope * lq + c.intercepts[pos])));
        const err = @as(f32, if (accepted) 1.0 else 0.0) - p;
        const lr: f32 = 0.05;
        c.intercepts[pos] = std.math.clamp(c.intercepts[pos] + lr * err, -3.5, 2.5);
        c.slope = std.math.clamp(c.slope + (lr * 0.25) * err * lq, 0.25, 4.0);
    }

    // Update calibration on every offered node whose parent row landed in kept_rows.
    pub fn observeRound(
        c: *Calib,
        parents: []const i32,
        depths: []const u8,
        probs: []const f32,
        offered: usize,
        kept_rows: []const u32,
    ) void {
        const n = @min(offered, @min(parents.len, @min(depths.len, probs.len)));
        for (0..n) |i| {
            const parent_row: u32 = if (parents[i] < 0) 0 else @intCast(parents[i] + 1);
            if (std.mem.indexOfScalar(u32, kept_rows, parent_row) == null) continue;
            const hit = std.mem.indexOfScalar(u32, kept_rows, @intCast(i + 1)) != null;
            c.observe(depths[i], probs[i], hit);
        }
    }
};

pub const BuiltTree = struct {
    len: usize = 0,
    spine_len: usize = 0,
    tokens: [max_width - 1]u32 = @splat(0),
    parents: [max_width - 1]i32 = @splat(-1),
    depths: [max_width - 1]u8 = @splat(0),
    node_q: [max_width - 1]f32 = @splat(0),
    node_p: [max_width - 1]f64 = @splat(0),
};

pub const HeapEntry = struct {
    score: f64,
    parent: i32,
    pos: u8,
    idx: u8,
    tok: u32,
    q: f32,
};

const no_edge_idx: u8 = 255;

pub fn heapBetter(a: HeapEntry, b: HeapEntry) bool {
    if (a.score != b.score) return a.score > b.score;
    if (a.parent != b.parent) return a.parent < b.parent;
    if (a.pos != b.pos) return a.pos < b.pos;
    return a.idx < b.idx;
}

pub fn heapPush(h: *[max_children * max_width]HeapEntry, sz: *usize, e: HeapEntry) void {
    if (sz.* >= h.len) return;
    var cur = sz.*;
    sz.* += 1;
    while (cur > 0) {
        const p = (cur - 1) >> 1;
        if (!heapBetter(e, h[p])) break;
        h[cur] = h[p];
        cur = p;
    }
    h[cur] = e;
}

pub fn heapPop(h: *[max_children * max_width]HeapEntry, sz: *usize) HeapEntry {
    const top = h[0];
    sz.* -= 1;
    if (sz.* > 0) {
        const last = h[sz.*];
        var cur: usize = 0;
        while (true) {
            const l = cur * 2 + 1;
            if (l >= sz.*) break;
            const r = l + 1;
            const best = if (r < sz.* and heapBetter(h[r], h[l])) r else l;
            if (!heapBetter(h[best], last)) break;
            h[cur] = h[best];
            cur = best;
        }
        h[cur] = last;
    }
    return top;
}

fn expandParent(
    h: *[max_children * max_width]HeapEntry,
    sz: *usize,
    cs: []const u32,
    ps: []const f32,
    cal: *const Calib,
    kk: usize,
    us: usize,
    vcb: u32,
    parent: i32,
    pos: usize,
    pred_i: usize,
    path_score: f64,
    skip_tok: ?u32,
    init_left: f64,
    min_score: f64,
) void {
    if (kk == 0) return;
    const p_off = (pos * kk + pred_i) * kk;
    const c_off = pos * us;
    var taken: u16 = 0;
    var placed_toks: [max_children]u32 = undefined;
    var placed_n: usize = 0;
    if (skip_tok) |st| {
        placed_toks[0] = st;
        placed_n = 1;
    }
    var left: f64 = @max(0.0, init_left);
    var bound: f64 = path_score;
    const ch_lim = @min(max_children, kk);
    while (placed_n < ch_lim) {
        var picked: ?usize = null;
        var best_q: f32 = 0.0;
        for (0..kk) |i| {
            if ((taken & (@as(u16, 1) << @intCast(i))) != 0) continue;
            const q = ps[p_off + i];
            if (!(q > 0.0) or !std.math.isFinite(q)) continue;
            const tok = cs[c_off + i];
            if (tok >= vcb) continue;
            if (picked == null or q > best_q) {
                picked = i;
                best_q = q;
            }
        }
        const idx = picked orelse break;
        taken |= (@as(u16, 1) << @intCast(idx));
        const tok = cs[c_off + idx];
        if (std.mem.indexOfScalar(u32, placed_toks[0..placed_n], tok) != null) continue;
        placed_toks[placed_n] = tok;
        placed_n += 1;
        const own = @min(@as(f64, cal.estProb(best_q, pos)), @max(left, 0.0));
        left = @max(0.0, left - own);
        bound = @min(bound, path_score * own);
        if (bound < min_score) break;
        heapPush(h, sz, .{
            .score = bound,
            .parent = parent,
            .pos = @intCast(pos),
            .idx = @intCast(idx),
            .tok = tok,
            .q = best_q,
        });
    }
}

// Primary df_walk spine anchored first (matching Controls.prefix on chain_conf), then best-first sibling expansion.
pub fn buildAnchoredTree(
    chain: []const u32,
    chain_conf: []const f32,
    spine_floor: ?f64,
    cands: []const u32,
    probs: []const f32,
    calib: *const Calib,
    slots: usize,
    k: usize,
    ustride: usize,
    want_drafts: usize,
    vocab: u32,
) BuiltTree {
    var out: BuiltTree = .{};
    const limit = @min(want_drafts, max_width - 1);
    const r_lim = @min(slots, @min(max_slots, chain.len));
    const k_lim = @min(k, max_k);
    if (limit == 0 or r_lim == 0) return out;

    const floor = spine_floor orelse default_spine_floor;
    var anchor_len: usize = 1;
    var run: f64 = if (chain_conf.len > 0) @as(f64, chain_conf[0]) else 0.5;
    while (anchor_len < @min(r_lim, limit)) : (anchor_len += 1) {
        const cp: f64 = if (anchor_len < chain_conf.len) @as(f64, chain_conf[anchor_len]) else 0.5;
        run *= cp;
        if (!(run >= floor)) break;
    }

    var spine_idx: [max_slots]?u8 = @splat(null);
    var spine_own: [max_slots]f64 = @splat(0.0);
    var parent_score: f64 = 1.0;
    for (0..anchor_len) |pos| {
        const tok = chain[pos];
        if (tok >= vocab) break;
        var found: ?u8 = null;
        if (k_lim > 0) {
            const row = cands[pos * ustride ..][0..k_lim];
            for (row, 0..) |cand, i| {
                if (cand == tok) {
                    found = @intCast(i);
                    break;
                }
            }
        }
        spine_idx[pos] = found;
        const fallback_q: f32 = if (pos < chain_conf.len) chain_conf[pos] else 0.5;
        const q: f32 = if (pos == 0 and found != null)
            probs[found.?]
        else if (pos > 0 and spine_idx[pos - 1] != null and found != null)
            probs[(pos * k_lim + spine_idx[pos - 1].?) * k_lim + found.?]
        else
            fallback_q;
        const q_safe: f32 = if (q > 0.0 and std.math.isFinite(q)) q else fallback_q;
        const own: f64 = @as(f64, calib.estProb(q_safe, pos));
        spine_own[pos] = own;
        const score = parent_score * own;
        const d = out.len;
        out.tokens[d] = tok;
        out.parents[d] = if (pos == 0) -1 else @as(i32, @intCast(d - 1));
        out.depths[d] = @intCast(pos);
        out.node_q[d] = q_safe;
        out.node_p[d] = score;
        out.len += 1;
        parent_score = score;
    }
    out.spine_len = out.len;
    if (out.len == 0 or out.len >= limit) return out;

    var heap: [max_children * max_width]HeapEntry = undefined;
    var h_size: usize = 0;

    if (k_lim > 0) {
        expandParent(&heap, &h_size, cands, probs, calib, k_lim, ustride, vocab, -1, 0, 0, 1.0, out.tokens[0], 1.0 - spine_own[0], min_branch_score);
        for (0..out.spine_len - 1) |d| {
            const pidx = spine_idx[d] orelse continue;
            expandParent(&heap, &h_size, cands, probs, calib, k_lim, ustride, vocab, @intCast(d), d + 1, pidx, out.node_p[d], out.tokens[d + 1], 1.0 - spine_own[d + 1], min_branch_score);
        }
    }
    if (out.spine_len < r_lim) {
        const tip = out.spine_len - 1;
        if (k_lim > 0 and spine_idx[tip] != null) {
            expandParent(&heap, &h_size, cands, probs, calib, k_lim, ustride, vocab, @intCast(tip), out.spine_len, spine_idx[tip].?, out.node_p[tip], null, 1.0, min_branch_score);
        } else if (chain[out.spine_len] < vocab) {
            const fq: f32 = if (out.spine_len < chain_conf.len) chain_conf[out.spine_len] else 0.5;
            const sc = out.node_p[tip] * @as(f64, calib.estProb(fq, out.spine_len));
            if (sc >= min_branch_score) {
                heapPush(&heap, &h_size, .{ .score = sc, .parent = @intCast(tip), .pos = @intCast(out.spine_len), .idx = no_edge_idx, .tok = chain[out.spine_len], .q = fq });
            }
        }
    }

    while (h_size > 0 and out.len < limit) {
        const top = heapPop(&heap, &h_size);
        if (top.score < min_branch_score) break;
        const d = out.len;
        out.tokens[d] = top.tok;
        out.parents[d] = top.parent;
        out.depths[d] = top.pos;
        out.node_q[d] = top.q;
        out.node_p[d] = top.score;
        out.len += 1;
        if (@as(usize, top.pos) + 1 < r_lim and top.idx < k_lim) {
            expandParent(&heap, &h_size, cands, probs, calib, k_lim, ustride, vocab, @intCast(d), @as(usize, top.pos) + 1, top.idx, top.score, null, 1.0, min_branch_score);
        }
    }
    return out;
}

// Grow up to want_drafts nodes purely best-first from the [slots][k][k] conditional lattice using calib.
pub fn buildTree(
    cands: []const u32,
    probs: []const f32,
    calib: *const Calib,
    slots: usize,
    k: usize,
    ustride: usize,
    want_drafts: usize,
    vocab: u32,
) BuiltTree {
    var out: BuiltTree = .{};
    const limit = @min(want_drafts, max_width - 1);
    const r_lim = @min(slots, max_slots);
    const k_lim = @min(k, max_k);
    if (limit == 0 or r_lim == 0 or k_lim == 0) return out;
    var heap: [max_children * max_width]HeapEntry = undefined;
    var h_size: usize = 0;
    expandParent(&heap, &h_size, cands, probs, calib, k_lim, ustride, vocab, -1, 0, 0, 1.0, null, 1.0, 0.0);
    while (h_size > 0 and out.len < limit) {
        const top = heapPop(&heap, &h_size);
        const d = out.len;
        out.tokens[d] = top.tok;
        out.parents[d] = top.parent;
        out.depths[d] = top.pos;
        out.node_q[d] = top.q;
        out.node_p[d] = top.score;
        out.len += 1;
        if (@as(usize, top.pos) + 1 < r_lim) {
            expandParent(&heap, &h_size, cands, probs, calib, k_lim, ustride, vocab, @intCast(d), @as(usize, top.pos) + 1, top.idx, top.score, null, 1.0, 0.0);
        }
    }
    return out;
}

const coupled = @import("dflash2_tree_coupled.zig");
pub const coupledRowProbs = coupled.coupledRowProbs;
pub const coupledUnaryConf = coupled.coupledUnaryConf;
pub const buildCoupledTree = coupled.buildCoupledTree;
pub const TreeMeta = coupled.TreeMeta;
pub const linearMeta = coupled.linearMeta;
pub const buildMeta = coupled.buildMeta;
pub const validatePath = coupled.validatePath;
pub const isLinearPrefix = coupled.isLinearPrefix;
pub const commitConvIndices = coupled.commitConvIndices;
