//! NemoChonk Adaptive Cost-Model Speculative Tree-MTP Planner (prune + DFS 7-slot GDP stack + copy drafter).
const std = @import("std");

pub const MAX_TREE_NODES: usize = 16;

// Calibrated RDNA 3.5 exact BF16 + native MXFP4 target verify latency (ms) by rows = 1..16.
// Used for throughput-optimal cost-model pruning: max_m (1 + cal * sum(cum_p)) / (t_draft + verify_ms[m + 1]).
pub const verify_cost_ms = [17]f32{
    48.8, 48.8,  53.0,  56.8,  59.7,  62.3,  65.0,  68.2,  71.5,
    98.5, 101.5, 104.5, 107.6, 111.0, 114.3, 117.6, 120.9,
};

/// Full-context (prompt + generated) N-gram copy drafter proposing up to 11 tokens!
pub fn proposeCopyDraft(hist: []const u32, out_draft: *[11]u32, max_k: usize) u32 {
    const n = hist.len;
    if (n < 6 or max_k < 2) return 0;
    const scan_back: usize = @min(n, 8192);
    const lo = n - scan_back;
    for ([_]usize{ 4, 3, 2 }) |mlen| {
        if (n < mlen + 2) continue;
        const suf = hist[n - mlen .. n];
        var pos: usize = n - mlen - 1;
        while (pos >= lo) : (pos -= 1) {
            if (std.mem.eql(u32, hist[pos .. pos + mlen], suf)) {
                const avail = n - mlen - pos;
                const take = @min(avail, @min(max_k, 11));
                if (take >= 2) {
                    for (0..take) |j| out_draft[j] = hist[pos + mlen + j];
                    return @intCast(take);
                }
            }
            if (pos == 0) break;
        }
    }
    return 0;
}

pub const TreeNode = struct {
    tok: u32,
    parent: i8,
    depth: u8,
    cum_p: f32,
    mtp_mask: u32,
};

pub const DfsPlan = struct {
    n: u32,
    toks: [MAX_TREE_NODES]u32,
    parent: [MAX_TREE_NODES]i8,
    masks: [MAX_TREE_NODES]u32,
    tree_ops_lo: u64,
    tree_ops_hi: u64,
};

/// Throughput-optimal cost-model pruning: any prefix of (cum_p desc, depth asc) is parent-closed!
pub fn pruneOptimalTree(
    nodes_in: []const TreeNode,
    out_nodes: *[MAX_TREE_NODES]TreeNode,
    max_nodes: usize,
    cal: f32,
    t_draft_ms: f32,
) usize {
    const n_in = nodes_in.len;
    if (n_in <= 2) {
        @memcpy(out_nodes[0..n_in], nodes_in);
        return n_in;
    }
    const n_draft = n_in - 1;
    const max_m: usize = @min(max_nodes - 1, n_draft);
    var ord: [32]usize = undefined;
    for (0..n_draft) |i| ord[i] = i + 1;
    for (0..max_m) |i| {
        var best = i;
        for (i + 1..n_draft) |j| {
            const ca = nodes_in[ord[j]];
            const cb = nodes_in[ord[best]];
            if (ca.cum_p > cb.cum_p or (ca.cum_p == cb.cum_p and ca.depth < cb.depth)) best = j;
        }
        const tmp = ord[i];
        ord[i] = ord[best];
        ord[best] = tmp;
    }

    var best_m: usize = 1;
    var best_tps: f32 = -1.0;
    var ev: f32 = 0.0;
    for (0..max_m) |i| {
        ev += cal * nodes_in[ord[i]].cum_p;
        const m = i + 1;
        const tps = (1.0 + ev) / (t_draft_ms + verify_cost_ms[m + 1]);
        if (tps > best_tps) {
            best_tps = tps;
            best_m = m;
        }
    }

    // Sort chosen draft nodes topologically (depth asc, cum_p desc) and remap parent indices cleanly!
    var chosen: [MAX_TREE_NODES]usize = undefined;
    for (0..best_m) |i| chosen[i] = ord[i];
    for (1..best_m) |i| {
        const key = chosen[i];
        const ck = nodes_in[key];
        var j: usize = i;
        while (j > 0) : (j -= 1) {
            const cj = nodes_in[chosen[j - 1]];
            if (cj.depth > ck.depth or (cj.depth == ck.depth and cj.cum_p < ck.cum_p)) {
                chosen[j] = chosen[j - 1];
            } else break;
        }
        chosen[j] = key;
    }

    out_nodes[0] = nodes_in[0];
    var old_to_new: [32]i8 = @splat(-1);
    old_to_new[0] = 0;
    var out_n: usize = 1;
    for (0..best_m) |i| {
        const oid = chosen[i];
        const par_old: usize = @intCast(nodes_in[oid].parent);
        const par_new = old_to_new[par_old];
        if (par_new < 0) continue; // safety guard
        out_nodes[out_n] = nodes_in[oid];
        out_nodes[out_n].parent = par_new;
        old_to_new[oid] = @intCast(out_n);
        out_n += 1;
    }
    return out_n;
}

pub fn buildDfsPlan(nodes: []const TreeNode) DfsPlan {
    const n = nodes.len;
    var order: [MAX_TREE_NODES]u8 = undefined;
    var ord_len: usize = 0;

    var stk: [MAX_TREE_NODES]u8 = undefined;
    var sp: usize = 0;
    stk[sp] = 0;
    sp += 1;

    while (sp > 0) {
        sp -= 1;
        const u = stk[sp];
        order[ord_len] = u;
        ord_len += 1;

        var kids: [MAX_TREE_NODES]u8 = undefined;
        var nk: usize = 0;
        for (1..n) |ci| {
            if (nodes[ci].parent == @as(i8, @intCast(u))) {
                kids[nk] = @intCast(ci);
                nk += 1;
            }
        }
        for (0..nk) |i| {
            for (i + 1..nk) |j| {
                if (nodes[kids[j]].cum_p < nodes[kids[i]].cum_p) {
                    const tmp = kids[i];
                    kids[i] = kids[j];
                    kids[j] = tmp;
                }
            }
        }
        for (0..nk) |i| {
            stk[sp] = kids[i];
            sp += 1;
        }
    }

    var old_to_dfs: [MAX_TREE_NODES]u8 = undefined;
    for (0..n) |di| old_to_dfs[order[di]] = @intCast(di);

    var plan = DfsPlan{
        .n = @intCast(n),
        .toks = @splat(0),
        .parent = @splat(-1),
        .masks = @splat(0),
        .tree_ops_lo = 0,
        .tree_ops_hi = 0,
    };
    var child_cnt: [MAX_TREE_NODES]u8 = @splat(0);
    for (0..n) |di| {
        const u = order[di];
        plan.toks[di] = nodes[u].tok;
        if (di == 0) {
            plan.parent[0] = -1;
            plan.masks[0] = 1;
        } else {
            const pd = old_to_dfs[@intCast(nodes[u].parent)];
            plan.parent[di] = @intCast(pd);
            child_cnt[pd] += 1;
            plan.masks[di] = plan.masks[pd] | (@as(u32, 1) << @intCast(di));
        }
    }

    // Compile 7-slot DFS GDP state stack (8 bits/step across tree_ops_lo & tree_ops_hi!)
    const Frame = struct { dfs_idx: u8, slot: u8, rem: u8 };
    var fstk: [8]Frame = undefined;
    var fsp: usize = 0;

    for (0..n) |di| {
        var load_slot: u32 = 0;
        if (di > 0) {
            const p: u8 = @intCast(plan.parent[di]);
            if (p != di - 1) {
                std.debug.assert(fsp > 0 and fstk[fsp - 1].dfs_idx == p);
                load_slot = @as(u32, fstk[fsp - 1].slot) + 1;
                fstk[fsp - 1].rem -= 1;
                if (fstk[fsp - 1].rem == 0) fsp -= 1;
            }
        }
        var save_slot: u32 = 0;
        if (child_cnt[di] >= 2) {
            const slot: u8 = @intCast(fsp);
            std.debug.assert(slot < 7);
            fstk[fsp] = .{ .dfs_idx = @intCast(di), .slot = slot, .rem = child_cnt[di] - 1 };
            fsp += 1;
            save_slot = @as(u32, slot) + 1;
        }
        const op: u64 = @as(u64, load_slot | (save_slot << 4));
        if (di < 8) {
            plan.tree_ops_lo |= op << @intCast(di * 8);
        } else {
            plan.tree_ops_hi |= op << @intCast((di - 8) * 8);
        }
    }
    return plan;
}
