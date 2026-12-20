//! Calibrated greedy and keyed Gumbel-coupled Tree-DFlash2 draft construction and tree geometry for Muse Glimmer 1.5.
const std = @import("std");

pub const max_width: usize = 16;
pub const max_tree_drafts: usize = 15;
pub const max_slots: usize = 15;
pub const max_k: usize = 16;
pub const max_children: usize = 6;
pub const default_slope: f32 = 0.90;
pub const default_gumbel_alpha: f64 = 0.85;
pub const coupled_top_p_slack: f64 = 0.03;
pub const min_branch_score: f64 = 0.02;
pub const min_coupled_branch_score: f64 = 0.04;
pub const default_spine_floor: f64 = 0.20;
const gumbel_below_one: f32 = @bitCast(@as(u32, 0x3f7f_ffff));
const no_edge_idx: u8 = 255;

pub const TreeRowMeta = extern struct {
    slot: u32,
    rope_pos: u32,
    cache_pos: u32,
    anc_mask: u32,
};

comptime {
    if (@sizeOf(TreeRowMeta) != 16) @compileError("TreeRowMeta ABI drift");
}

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

pub const GumbelCtx = struct {
    seed: u64,
    pos0: u32,
    inv_t: f64,
    top_p: f64,
    min_log: f64,
    top_k: u32,
    alpha: f64 = default_gumbel_alpha,
};

pub const TreeMeta = struct {
    rows: u32,
    base_pos: u32,
    max_depth: u32,
    depths: [max_width]u32 = @splat(0),
    anc_mask: [max_width]u32 = @splat(0),
};

pub fn buildMeta(parents: []const i32, base_pos: u32) !TreeMeta {
    if (parents.len == 0 or parents.len > max_width or parents[0] != -1) return error.MuseGlimmerInvalidTree;
    var m = TreeMeta{ .rows = @intCast(parents.len), .base_pos = base_pos, .max_depth = 0 };
    m.depths[0] = 0;
    m.anc_mask[0] = 1;
    for (1..parents.len) |r| {
        const p = parents[r];
        if (p < 0 or p >= @as(i32, @intCast(r))) return error.MuseGlimmerInvalidTree;
        const pu: usize = @intCast(p);
        const dep = m.depths[pu] + 1;
        if (dep > max_slots) return error.MuseGlimmerInvalidTree;
        m.depths[r] = dep;
        if (dep > m.max_depth) m.max_depth = dep;
        m.anc_mask[r] = m.anc_mask[pu] | (@as(u32, 1) << @intCast(r));
    }
    return m;
}

pub fn validatePath(parents: []const i32, path: []const u32) !void {
    if (path.len == 0 or path.len > parents.len or path[0] != 0) return error.MuseGlimmerInvalidTreePath;
    for (1..path.len) |i| {
        const r = path[i];
        const prev = path[i - 1];
        if (r <= prev or r >= parents.len) return error.MuseGlimmerInvalidTreePath;
        if (parents[r] != @as(i32, @intCast(prev))) return error.MuseGlimmerInvalidTreePath;
    }
}

pub fn isLinearPrefix(path: []const u32) bool {
    for (path, 0..) |r, i| if (r != i) return false;
    return true;
}

pub fn isChainParents(parents: []const i32) bool {
    for (parents, 0..) |p, r| if (p != @as(i32, @intCast(r)) - 1) return false;
    return true;
}

/// Per-stream online logistic calibration: logit(p) = slope * logit(q) + intercepts[depth].
pub const Calib = struct {
    slope: f32 = default_slope,
    intercepts: [max_slots]f32 = .{
        0.00,  -0.05, -0.10, -0.14, -0.18,
        -0.20, -0.22, -0.24, -0.25, -0.26,
        -0.27, -0.28, -0.29, -0.30, -0.30,
    },

    pub fn estProb(c: *const Calib, q: f32, pos: usize) f32 {
        const qc = std.math.clamp(q, 1e-6, 1.0 - 1e-6);
        const lq = @log(qc / (1.0 - qc));
        const z = c.slope * lq + c.intercepts[@min(pos, max_slots - 1)];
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
    tokens: [max_tree_drafts]u32 = @splat(0),
    parents: [max_tree_drafts]i32 = @splat(-1),
    depths: [max_tree_drafts]u8 = @splat(0),
    node_q: [max_tree_drafts]f32 = @splat(0),
    node_p: [max_tree_drafts]f64 = @splat(0),
};

const HeapEntry = struct {
    score: f64,
    parent: i32,
    pos: u8,
    idx: u8,
    tok: u32,
    q: f32,
};

fn heapBetter(a: HeapEntry, b: HeapEntry) bool {
    if (a.score != b.score) return a.score > b.score;
    if (a.parent != b.parent) return a.parent < b.parent;
    if (a.pos != b.pos) return a.pos < b.pos;
    return a.idx < b.idx;
}

fn heapPush(h: *[max_children * max_width]HeapEntry, sz: *usize, e: HeapEntry) void {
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

fn heapPop(h: *[max_children * max_width]HeapEntry, sz: *usize) HeapEntry {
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

const ExpandCtx = struct { cal: *const Calib, vcb: u32, parent: i32, pos: usize, path_score: f64, skip_tok: ?u32 = null, init_left: f64 = 1.0, min_score: f64 };

fn expandRow(h: *[max_children * max_width]HeapEntry, sz: *usize, cands_row: []const u32, probs_row: []const f32, x: ExpandCtx) void {
    const kk = @min(cands_row.len, probs_row.len);
    if (kk == 0) return;
    var taken: u16 = 0;
    var placed_toks: [max_children]u32 = undefined;
    var placed_n: usize = 0;
    if (x.skip_tok) |st| {
        placed_toks[0] = st;
        placed_n = 1;
    }
    var left: f64 = @max(0.0, x.init_left);
    var bound: f64 = x.path_score;
    const ch_lim = @min(max_children, kk);
    while (placed_n < ch_lim) {
        var picked: ?usize = null;
        var best_q: f32 = 0.0;
        for (0..kk) |i| {
            if ((taken & (@as(u16, 1) << @intCast(i))) != 0) continue;
            const q = probs_row[i];
            if (!(q > 0.0) or !std.math.isFinite(q) or cands_row[i] >= x.vcb) continue;
            if (picked == null or q > best_q) {
                picked = i;
                best_q = q;
            }
        }
        const idx = picked orelse break;
        taken |= (@as(u16, 1) << @intCast(idx));
        const tok = cands_row[idx];
        if (std.mem.indexOfScalar(u32, placed_toks[0..placed_n], tok) != null) continue;
        placed_toks[placed_n] = tok;
        placed_n += 1;
        const own = @min(@as(f64, x.cal.estProb(best_q, x.pos)), @max(left, 0.0));
        left = @max(0.0, left - own);
        bound = @min(bound, x.path_score * own);
        if (bound < x.min_score) break;
        heapPush(h, sz, .{ .score = bound, .parent = x.parent, .pos = @intCast(x.pos), .idx = @intCast(idx), .tok = tok, .q = best_q });
    }
}

fn expandParent(h: *[max_children * max_width]HeapEntry, sz: *usize, cs: []const u32, ps: []const f32, kk: usize, pred_i: usize, x: ExpandCtx) void {
    if (kk == 0) return;
    expandRow(h, sz, cs[x.pos * kk ..][0..kk], ps[(x.pos * kk + pred_i) * kk ..][0..kk], x);
}

/// Anchors the confident prefix of `mg_df_walk` spine, then expands remaining budget best-first on `edge_probs`.
pub fn buildAnchoredTree(
    chain: []const u32,
    cands: []const u32,
    probs: []const f32,
    calib: *const Calib,
    slots: usize,
    k: usize,
    want_drafts: usize,
    vocab: u32,
) BuiltTree {
    var out: BuiltTree = .{};
    const limit = @min(want_drafts, max_tree_drafts);
    const r_lim = @min(slots, @min(max_slots, chain.len));
    const k_lim = @min(k, max_k);
    if (limit == 0 or r_lim == 0) return out;

    // Resolve spine candidate indices & conditional probabilities from edge_probs.
    var spine_idx: [max_slots]?u8 = @splat(null);
    var spine_q: [max_slots]f32 = @splat(0.5);
    for (0..r_lim) |pos| {
        const tok = chain[pos];
        if (tok >= vocab) break;
        var found: ?u8 = null;
        if (k_lim > 0) {
            const row = cands[pos * k_lim ..][0..k_lim];
            for (row, 0..) |cand, i| {
                if (cand == tok) {
                    found = @intCast(i);
                    break;
                }
            }
        }
        spine_idx[pos] = found;
        const raw_q: f32 = if (pos == 0 and found != null)
            probs[found.?]
        else if (pos > 0 and spine_idx[pos - 1] != null and found != null)
            probs[(pos * k_lim + spine_idx[pos - 1].?) * k_lim + found.?]
        else
            0.5;
        spine_q[pos] = if (raw_q > 0.0 and std.math.isFinite(raw_q)) raw_q else 0.5;
    }

    var anchor_len: usize = 1;
    var run: f64 = @as(f64, calib.estProb(spine_q[0], 0));
    while (anchor_len < @min(r_lim, limit)) : (anchor_len += 1) {
        run *= @as(f64, calib.estProb(spine_q[anchor_len], anchor_len));
        if (!(run >= default_spine_floor)) break;
    }

    var spine_own: [max_slots]f64 = @splat(0.0);
    var parent_score: f64 = 1.0;
    for (0..anchor_len) |pos| {
        const tok = chain[pos];
        if (tok >= vocab) break;
        const own: f64 = @as(f64, calib.estProb(spine_q[pos], pos));
        spine_own[pos] = own;
        const score = parent_score * own;
        const d = out.len;
        out.tokens[d] = tok;
        out.parents[d] = if (pos == 0) -1 else @as(i32, @intCast(d - 1));
        out.depths[d] = @intCast(pos);
        out.node_q[d] = spine_q[pos];
        out.node_p[d] = score;
        out.len += 1;
        parent_score = score;
    }
    out.spine_len = out.len;
    if (out.len == 0 or out.len >= limit) return out;

    var heap: [max_children * max_width]HeapEntry = undefined;
    var h_size: usize = 0;

    if (k_lim > 0) {
        expandParent(&heap, &h_size, cands, probs, k_lim, 0, .{ .cal = calib, .vcb = vocab, .parent = -1, .pos = 0, .path_score = 1.0, .skip_tok = out.tokens[0], .init_left = 1.0 - spine_own[0], .min_score = min_branch_score });
        for (0..out.spine_len - 1) |d| {
            const pidx = spine_idx[d] orelse continue;
            expandParent(&heap, &h_size, cands, probs, k_lim, pidx, .{ .cal = calib, .vcb = vocab, .parent = @intCast(d), .pos = d + 1, .path_score = out.node_p[d], .skip_tok = out.tokens[d + 1], .init_left = 1.0 - spine_own[d + 1], .min_score = min_branch_score });
        }
    }
    if (out.spine_len < r_lim) {
        const tip = out.spine_len - 1;
        if (k_lim > 0 and spine_idx[tip] != null) {
            expandParent(&heap, &h_size, cands, probs, k_lim, spine_idx[tip].?, .{ .cal = calib, .vcb = vocab, .parent = @intCast(tip), .pos = out.spine_len, .path_score = out.node_p[tip], .min_score = min_branch_score });
        } else if (chain[out.spine_len] < vocab) {
            const sc = out.node_p[tip] * @as(f64, calib.estProb(spine_q[out.spine_len], out.spine_len));
            if (sc >= min_branch_score) {
                heapPush(&heap, &h_size, .{ .score = sc, .parent = @intCast(tip), .pos = @intCast(out.spine_len), .idx = no_edge_idx, .tok = chain[out.spine_len], .q = spine_q[out.spine_len] });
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
            expandParent(&heap, &h_size, cands, probs, k_lim, top.idx, .{ .cal = calib, .vcb = vocab, .parent = @intCast(d), .pos = @as(usize, top.pos) + 1, .path_score = top.score, .min_score = min_branch_score });
        }
    }
    return out;
}

/// Computes keyed Gumbel-coupled posterior probabilities over top-k candidates for one parent row at draft depth `pos`.
pub fn coupledRowProbs(
    gctx: GumbelCtx,
    cands_row: []const u32,
    probs_row: []const f32,
    gumbel_row: []const f64,
    k: usize,
    vocab: u32,
    out_probs: *[max_k]f32,
) void {
    @memset(out_probs, 0.0);
    const kk = @min(k, max_k);
    if (kk == 0) return;

    const Entry = struct { idx: u8, tok: u32, l: f64, z: f64, raw_q: f32 };
    var entries: [max_k]Entry = undefined;
    var n: usize = 0;

    for (0..kk) |i| {
        const q = probs_row[i];
        if (!(q > 0.0) or !std.math.isFinite(q)) continue;
        const tok = cands_row[i];
        if (tok >= vocab) continue;
        var dup = false;
        for (entries[0..n]) |e| if (e.tok == tok) {
            dup = true;
            break;
        };
        if (dup) continue;
        const l = @log(@as(f64, q));
        const z = l * gctx.inv_t;
        if (!std.math.isFinite(l) or !std.math.isFinite(z)) continue;
        entries[n] = .{ .idx = @intCast(i), .tok = tok, .l = l, .z = z, .raw_q = q };
        n += 1;
    }
    if (n == 0) return;

    for (1..n) |i| {
        const cur = entries[i];
        var j = i;
        while (j > 0) : (j -= 1) {
            const prev = entries[j - 1];
            const better = cur.z > prev.z or (cur.z == prev.z and cur.tok < prev.tok);
            if (!better) break;
            entries[j] = prev;
        }
        entries[j] = cur;
    }

    var keep: usize = n;
    if (gctx.top_k > 0 and gctx.top_k < keep) keep = gctx.top_k;
    const eff_top_p = if (gctx.top_p > 0.0 and gctx.top_p < 1.0) @min(1.0, gctx.top_p + coupled_top_p_slack) else gctx.top_p;
    if (eff_top_p > 0.0 and eff_top_p < 1.0) {
        var w: [max_k]f64 = undefined;
        var total: f64 = 0.0;
        for (0..keep) |j| {
            w[j] = @exp(entries[j].z - entries[0].z);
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
    if (std.math.isFinite(gctx.min_log)) {
        const fl = entries[0].z + gctx.min_log;
        var m: usize = 0;
        for (0..keep) |j| {
            if (entries[j].z >= fl) m += 1 else break;
        }
        keep = @max(1, m);
    }

    if (keep == 1) {
        out_probs[entries[0].idx] = @min(entries[0].raw_q, 0.995);
        return;
    }

    var scores: [max_k]f64 = undefined;
    var max_s: f64 = -std.math.inf(f64);
    for (0..keep) |j| {
        const s = entries[j].z + gctx.alpha * gumbel_row[entries[j].idx];
        scores[j] = s;
        if (s > max_s) max_s = s;
    }
    var mass: f64 = 0.0;
    var post: [max_k]f64 = undefined;
    for (0..keep) |j| {
        post[j] = if (std.math.isFinite(scores[j]) and std.math.isFinite(max_s)) @exp(scores[j] - max_s) else 0.0;
        mass += post[j];
    }
    if (mass > 0.0 and std.math.isFinite(mass)) {
        for (0..keep) |j| out_probs[entries[j].idx] = @floatCast(@min(post[j] / mass, 0.995));
    } else {
        out_probs[entries[0].idx] = @min(entries[0].raw_q, 0.995);
    }
}

fn expandParentCoupled(h: *[max_children * max_width]HeapEntry, sz: *usize, gctx: GumbelCtx, gumbel_row: []const f64, cs: []const u32, ps: []const f32, kk: usize, pred_i: usize, x: ExpandCtx) void {
    if (kk == 0) return;
    var row_q: [max_k]f32 = undefined;
    coupledRowProbs(gctx, cs[x.pos * kk ..][0..kk], ps[(x.pos * kk + pred_i) * kk ..][0..kk], gumbel_row, kk, x.vcb, &row_q);
    expandRow(h, sz, cs[x.pos * kk ..][0..kk], row_q[0..kk], x);
}

/// Best-first fixed-budget draft tree coupled to the target verifier's keyed Gumbel-Max race.
pub fn buildCoupledTree(
    gctx: GumbelCtx,
    cands: []const u32,
    probs: []const f32,
    calib: *const Calib,
    slots: usize,
    k: usize,
    want_drafts: usize,
    vocab: u32,
) BuiltTree {
    var out: BuiltTree = .{};
    const limit = @min(want_drafts, max_tree_drafts);
    const r_lim = @min(slots, max_slots);
    const k_lim = @min(k, max_k);
    if (limit == 0 or r_lim == 0 or k_lim == 0) return out;

    var gumbel: [max_slots][max_k]f64 = undefined;
    for (0..r_lim) |pos| {
        const kb = keyBase(gctx.seed, gctx.pos0 + @as(u32, @intCast(pos)));
        const c_off = pos * k_lim;
        for (0..k_lim) |s| {
            const tok = cands[c_off + s];
            gumbel[pos][s] = if (tok < vocab) gumbelNoise(kb, tok) else -std.math.inf(f64);
        }
    }

    var heap: [max_children * max_width]HeapEntry = undefined;
    var h_size: usize = 0;

    // Anchor confident prefix of the keyed Gumbel-coupled spine (down to default_spine_floor), then expand branches.
    var pred_i: usize = 0;
    var parent_score: f64 = 1.0;
    var spine_idx: [max_slots]?u8 = @splat(null);
    var spine_own: [max_slots]f64 = @splat(0.0);
    for (0..@min(r_lim, limit)) |pos| {
        const p_off = (pos * k_lim + pred_i) * k_lim;
        const c_off = pos * k_lim;
        var row_q: [max_k]f32 = undefined;
        coupledRowProbs(gctx, cands[c_off..][0..k_lim], probs[p_off..][0..k_lim], gumbel[pos][0..k_lim], k_lim, vocab, &row_q);
        var best_i: ?usize = null;
        var best_q: f32 = 0.0;
        for (0..k_lim) |i| {
            if (row_q[i] > best_q and cands[c_off + i] < vocab) {
                best_q = row_q[i];
                best_i = i;
            }
        }
        const bi = best_i orelse break;
        const own: f64 = @as(f64, calib.estProb(best_q, pos));
        const sc = parent_score * own;
        if (pos > 0 and !(sc >= default_spine_floor)) break;
        const d = out.len;
        out.tokens[d] = cands[c_off + bi];
        out.parents[d] = if (pos == 0) -1 else @as(i32, @intCast(d - 1));
        out.depths[d] = @intCast(pos);
        out.node_q[d] = best_q;
        out.node_p[d] = sc;
        out.len += 1;
        spine_idx[pos] = @intCast(bi);
        spine_own[pos] = own;
        parent_score = sc;
        pred_i = bi;
    }
    out.spine_len = out.len;
    if (out.len == 0 or out.len >= limit) return out;
    expandParentCoupled(&heap, &h_size, gctx, gumbel[0][0..k_lim], cands, probs, k_lim, 0, .{ .cal = calib, .vcb = vocab, .parent = -1, .pos = 0, .path_score = 1.0, .skip_tok = out.tokens[0], .init_left = 1.0 - spine_own[0], .min_score = min_coupled_branch_score });
    for (0..out.spine_len - 1) |d| {
        const pidx = spine_idx[d] orelse continue;
        expandParentCoupled(&heap, &h_size, gctx, gumbel[d + 1][0..k_lim], cands, probs, k_lim, pidx, .{ .cal = calib, .vcb = vocab, .parent = @intCast(d), .pos = d + 1, .path_score = out.node_p[d], .skip_tok = out.tokens[d + 1], .init_left = 1.0 - spine_own[d + 1], .min_score = min_coupled_branch_score });
    }
    if (out.spine_len < r_lim) {
        const tip = out.spine_len - 1;
        if (spine_idx[tip]) |tidx| {
            expandParentCoupled(&heap, &h_size, gctx, gumbel[out.spine_len][0..k_lim], cands, probs, k_lim, tidx, .{ .cal = calib, .vcb = vocab, .parent = @intCast(tip), .pos = out.spine_len, .path_score = out.node_p[tip], .min_score = min_coupled_branch_score });
        }
    }

    while (h_size > 0 and out.len < limit) {
        const top = heapPop(&heap, &h_size);
        if (out.len > 0 and top.score < min_coupled_branch_score) break;
        const d = out.len;
        out.tokens[d] = top.tok;
        out.parents[d] = top.parent;
        out.depths[d] = top.pos;
        out.node_q[d] = top.q;
        out.node_p[d] = top.score;
        out.len += 1;
        if (@as(usize, top.pos) + 1 < r_lim) {
            const next_pos = @as(usize, top.pos) + 1;
            expandParentCoupled(&heap, &h_size, gctx, gumbel[next_pos][0..k_lim], cands, probs, k_lim, top.idx, .{ .cal = calib, .vcb = vocab, .parent = @intCast(d), .pos = next_pos, .path_score = top.score, .min_score = min_coupled_branch_score });
        }
    }
    return out;
}
