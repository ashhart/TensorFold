//! Keyed Gumbel-coupled sampled tree construction and tree metadata helpers.
const std = @import("std");
const root = @import("dflash2_tree.zig");
const max_width = root.max_width;
const max_slots = root.max_slots;
const max_k = root.max_k;
const max_children = root.max_children;
const coupled_top_p_slack = root.coupled_top_p_slack;
const min_coupled_branch_score = root.min_coupled_branch_score;
const gumbelNoise = root.gumbelNoise;
const keyBase = root.keyBase;
const Calib = root.Calib;
const GumbelCtx = root.GumbelCtx;
const TreeSeg = root.TreeSeg;
const BuiltTree = root.BuiltTree;
const HeapEntry = root.HeapEntry;
const no_edge_idx = root.no_edge_idx;
const heapPush = root.heapPush;
const heapPop = root.heapPop;

/// Compute keyed Gumbel-coupled posterior probabilities over top-k candidates for one parent row at draft depth `pos`.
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

    const t_scale = 1.0 / @max(gctx.inv_t, 1e-6);
    var scores: [max_k]f64 = undefined;
    var max_s: f64 = -std.math.inf(f64);
    for (0..keep) |j| {
        const s = entries[j].l + gctx.alpha * t_scale * gumbel_row[entries[j].idx];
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
        for (0..keep) |j| {
            const p = @min(post[j] / mass, 0.995);
            out_probs[entries[j].idx] = @floatCast(p);
        }
    } else {
        out_probs[entries[0].idx] = @min(entries[0].raw_q, 0.995);
    }
}

/// Keyed Gumbel-coupled confidence of `picked` among top-32 unary logits at draft depth `pos`.
pub fn coupledUnaryConf(
    gctx: GumbelCtx,
    pos: usize,
    uv: []const f32,
    ids: []const u32,
    softcap: f32,
    vocab: u32,
    picked: u32,
) f32 {
    const Entry = struct { tok: u32, sc: f64, z: f64 };
    var entries: [32]Entry = undefined;
    var n: usize = 0;
    const lim = @min(@as(usize, 32), @min(uv.len, ids.len));
    for (0..lim) |i| {
        const tok = ids[i];
        if (tok >= vocab) continue;
        const raw: f64 = @as(f64, uv[i]);
        if (!std.math.isFinite(raw)) continue;
        const sc: f64 = if (softcap > 0.0) @as(f64, softcap) * std.math.tanh(raw / @as(f64, softcap)) else raw;
        const z = sc * gctx.inv_t;
        if (!std.math.isFinite(z)) continue;
        var dup = false;
        for (entries[0..n]) |e| if (e.tok == tok) {
            dup = true;
            break;
        };
        if (dup) continue;
        entries[n] = .{ .tok = tok, .sc = sc, .z = z };
        n += 1;
    }
    if (n == 0) return 0.0;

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
        var w: [32]f64 = undefined;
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

    const kb = keyBase(gctx.seed, gctx.pos0 + @as(u32, @intCast(pos)));
    const t_scale = 1.0 / @max(gctx.inv_t, 1e-6);
    var scores: [32]f64 = undefined;
    var max_s: f64 = -std.math.inf(f64);
    for (0..keep) |j| {
        const s = entries[j].sc + gctx.alpha * t_scale * gumbelNoise(kb, entries[j].tok);
        scores[j] = s;
        if (s > max_s) max_s = s;
    }
    var mass: f64 = 0.0;
    var mine: f64 = 0.0;
    for (0..keep) |j| {
        const ex = if (std.math.isFinite(scores[j]) and std.math.isFinite(max_s)) @exp(scores[j] - max_s) else 0.0;
        mass += ex;
        if (entries[j].tok == picked) mine = ex;
    }
    return if (mass > 0.0 and std.math.isFinite(mass)) @floatCast(mine / mass) else 0.0;
}

fn expandParentCoupled(
    h: *[max_children * max_width]HeapEntry,
    sz: *usize,
    gctx: GumbelCtx,
    gumbel_row: []const f64,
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
    min_score: f64,
) void {
    if (kk == 0) return;
    const p_off = (pos * kk + pred_i) * kk;
    const c_off = pos * us;
    var row_q: [max_k]f32 = undefined;
    coupledRowProbs(gctx, cs[c_off..][0..kk], ps[p_off..][0..kk], gumbel_row, kk, vcb, &row_q);

    var taken: u16 = 0;
    var placed_toks: [max_children]u32 = undefined;
    var placed_n: usize = 0;
    var left: f64 = 1.0;
    var bound: f64 = path_score;
    const ch_lim = @min(max_children, kk);
    while (placed_n < ch_lim) {
        var picked: ?usize = null;
        var best_q: f32 = 0.0;
        for (0..kk) |i| {
            if ((taken & (@as(u16, 1) << @intCast(i))) != 0) continue;
            const q = row_q[i];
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

/// Best-first fixed-budget draft tree coupled to the target verifier's keyed Gumbel-Max race.
pub fn buildCoupledTree(
    gctx: GumbelCtx,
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

    var gumbel: [max_slots][max_k]f64 = undefined;
    for (0..r_lim) |pos| {
        const kb = keyBase(gctx.seed, gctx.pos0 + @as(u32, @intCast(pos)));
        const c_off = pos * ustride;
        for (0..k_lim) |s| {
            const tok = cands[c_off + s];
            gumbel[pos][s] = if (tok < vocab) gumbelNoise(kb, tok) else -std.math.inf(f64);
        }
    }

    var heap: [max_children * max_width]HeapEntry = undefined;
    var h_size: usize = 0;
    expandParentCoupled(&heap, &h_size, gctx, gumbel[0][0..k_lim], cands, probs, calib, k_lim, ustride, vocab, -1, 0, 0, 1.0, 0.0);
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
            expandParentCoupled(&heap, &h_size, gctx, gumbel[next_pos][0..k_lim], cands, probs, calib, k_lim, ustride, vocab, @intCast(d), next_pos, top.idx, top.score, min_coupled_branch_score);
        }
    }
    return out;
}

// Target verify tree geometry derived from row parents (row 0 = root with parent -1).
pub const TreeMeta = struct {
    rows: u32,
    base_pos: u32,
    max_depth: u32,
    depths: [max_width]u32 = @splat(0),
    anc_mask: [max_width]u32 = @splat(0),
    anc_row: [max_width][max_width]u8 = @splat(@splat(0)),
    conv_taps: [max_width][4]u32 = @splat(.{ 0, 1, 2, 3 }),

    pub fn toSeg(m: *const TreeMeta, row0: u32) TreeSeg {
        return .{
            .row0 = row0,
            .rows = m.rows,
            .base_pos = m.base_pos,
            .depths = m.depths,
            .conv_taps = m.conv_taps,
            .anc_row = m.anc_row,
        };
    }
};

pub fn linearMeta(rows: u32, base_pos: u32) TreeMeta {
    std.debug.assert(rows > 0 and rows <= max_width);
    var m: TreeMeta = .{ .rows = rows, .base_pos = base_pos, .max_depth = rows - 1 };
    for (0..rows) |r| {
        const ru: u32 = @intCast(r);
        m.depths[r] = ru;
        m.anc_mask[r] = (@as(u32, 1) << @intCast(r + 1)) - 1;
        for (0..r + 1) |d| m.anc_row[r][d] = @intCast(d);
        m.conv_taps[r] = .{ ru, ru + 1, ru + 2, ru + 3 };
    }
    return m;
}

pub fn buildMeta(parents: []const i32, base_pos: u32) !TreeMeta {
    if (parents.len == 0 or parents.len > max_width) return error.InvalidInklingTree;
    if (parents[0] != -1) return error.InvalidInklingTree;
    var m: TreeMeta = .{ .rows = @intCast(parents.len), .base_pos = base_pos, .max_depth = 0 };
    m.depths[0] = 0;
    m.anc_mask[0] = 1;
    m.anc_row[0][0] = 0;
    m.conv_taps[0] = .{ 0, 1, 2, 3 };
    for (1..parents.len) |r| {
        const p = parents[r];
        if (p < 0 or p >= @as(i32, @intCast(r))) return error.InvalidInklingTree;
        const pu: usize = @intCast(p);
        const dep = m.depths[pu] + 1;
        if (dep >= max_width) return error.InvalidInklingTree;
        m.depths[r] = dep;
        if (dep > m.max_depth) m.max_depth = dep;
        m.anc_mask[r] = m.anc_mask[pu] | (@as(u32, 1) << @intCast(r));
        @memcpy(m.anc_row[r][0..dep], m.anc_row[pu][0..dep]);
        m.anc_row[r][dep] = @intCast(r);
        m.conv_taps[r] = .{ m.conv_taps[pu][1], m.conv_taps[pu][2], m.conv_taps[pu][3], @intCast(3 + r) };
    }
    return m;
}

pub fn validatePath(parents: []const i32, path: []const u32) !void {
    if (path.len == 0 or path.len > parents.len or path[0] != 0) return error.InvalidInklingTreePath;
    for (1..path.len) |i| {
        const r = path[i];
        const prev = path[i - 1];
        if (r <= prev or r >= parents.len) return error.InvalidInklingTreePath;
        if (parents[r] != @as(i32, @intCast(prev))) return error.InvalidInklingTreePath;
    }
}

pub fn isLinearPrefix(path: []const u32) bool {
    for (path, 0..) |r, i| if (r != i) return false;
    return true;
}

// Staged row indices [idx0, idx1, idx2] of the 3 final conv history rows after accepting path.
pub fn commitConvIndices(path: []const u32) ![3]u32 {
    if (path.len == 0 or path[0] != 0) return error.InvalidInklingTreePath;
    var out: [3]u32 = undefined;
    const k = path.len;
    for (0..3) |slot_row| {
        const seq_pos = k + slot_row;
        out[slot_row] = if (seq_pos < 3) @intCast(seq_pos) else 3 + path[seq_pos - 3];
    }
    return out;
}

test {
    _ = @import("dflash2_tree_test.zig");
}
