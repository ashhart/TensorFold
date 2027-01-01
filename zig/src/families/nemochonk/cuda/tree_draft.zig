// 100% bit-exact adaptive cost-pruned GPU Speculative Tree-MTP drafter & DSA path compactor for CUDA SM12.1.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const forward = @import("forward.zig");
const tp_mod = @import("tp.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;

const Stream = cuda.Stream;
const Ref = kernels.Ref;

// Measured target verify latency (ms) by rows = 1 + M_draft (bit-exact LBF11 + MXFP4 + CUDA Graphs).
pub const verify_ms = [17]f32{
    26.61, 26.61, 30.25, 32.66, 34.62, 37.84, 40.30, 42.50, 44.50,
    51.00, 54.50, 58.00, 61.31, 62.60, 63.80, 65.00, 66.20,
};

pub const TreeConfig = struct {
    max_nodes: u32 = 7, // max draft nodes M (rows = M + 1; <= 7 keeps 0-ULP register-exact verify!)
    beam0: u32 = 4, // children kept at root (depth 0)
    beam: u32 = 3, // children kept per expanded deep node
    max_depth: u32 = 3, // adaptive max speculative depth (early-stops when frontier collapses!)
    expand_max: u32 = 2, // max frontier nodes expanded per deep MTP call (<= 4)
    node_prune: f32 = 0.04, // minimum cumulative probability to keep a candidate
    stop_thresh: f32 = 0.22, // minimum frontier probability to pay another deep MTP draft level
    cal: f32 = 1.12, // draft-to-target acceptance calibration factor
    use_cost_prune: bool = true,
};

pub const TreePlan = struct {
    len: u32 = 0, // number of draft nodes M (0..15)
    tokens: [16]u32 = @splat(0),
    parents: [16]i32 = @splat(-1), // draft-indexed parents: -1 = pending row 0, 0..i-1 = draft parent
    probs: [16]f32 = @splat(0),
    levels_run: u32 = 0,
};

const NodeMeta = struct {
    token: u32,
    cand_idx: i32,
    prob: f32,
    h_slot: u32,
    anc_mask: u32,
};

pub const TreeCand = struct {
    token: u32,
    parent_cand: i32, // -1 for root children, or index into all_cands
    depth: u32,
    cum_p: f32,
    h_slot: u32,
    anc_mask: u32,
};

// Throughput-optimal CPU tree selection (<2us); any prefix of (cum_p desc, depth asc) is parent-closed.
pub fn selectOptimalTree(cands: []const TreeCand, max_nodes: u32, cal: f32, draft_ms: f32, levels_run: u32) TreePlan {
    var plan = TreePlan{ .levels_run = levels_run };
    const nc = @min(cands.len, 64);
    const max_m = @min(@as(usize, @min(max_nodes, 15)), nc);
    if (max_m == 0) return plan;

    var ord: [64]u32 = undefined;
    for (0..nc) |i| ord[i] = @intCast(i);
    for (0..max_m) |i| {
        var best = i;
        for (i + 1..nc) |j| {
            const ca = cands[ord[j]];
            const cb = cands[ord[best]];
            if (ca.cum_p > cb.cum_p or (ca.cum_p == cb.cum_p and ca.depth < cb.depth)) best = j;
        }
        const tmp = ord[i];
        ord[i] = ord[best];
        ord[best] = tmp;
    }

    var best_m: usize = 1;
    var best_tps: f32 = 1.0 / (draft_ms + verify_ms[1]);
    var ev: f32 = 0.0;
    for (0..max_m) |i| {
        ev += cal * cands[ord[i]].cum_p;
        const m = i + 1;
        const tps = (1.0 + ev) / (draft_ms + verify_ms[m + 1]);
        if (tps > best_tps) {
            best_tps = tps;
            best_m = m;
        }
    }
    if (best_m == 0) return plan;

    // Topological sort: depth asc, then cum_p desc (guarantees parent index < child index).
    var ch: [16]u32 = undefined;
    for (0..best_m) |i| ch[i] = ord[i];
    for (1..best_m) |i| {
        const key = ch[i];
        const ck = cands[key];
        var j: usize = i;
        while (j > 0) : (j -= 1) {
            const cj = cands[ch[j - 1]];
            if (cj.depth > ck.depth or (cj.depth == ck.depth and cj.cum_p < ck.cum_p)) {
                ch[j] = ch[j - 1];
            } else break;
        }
        ch[j] = key;
    }

    plan.len = @intCast(best_m);
    for (0..best_m) |i| {
        const ci = cands[ch[i]];
        plan.tokens[i] = ci.token;
        plan.probs[i] = ci.cum_p;
        var np: i32 = -1;
        if (ci.parent_cand >= 0) {
            const up: u32 = @intCast(ci.parent_cand);
            for (0..i) |k_idx| {
                if (ch[k_idx] == up) {
                    np = @intCast(k_idx);
                    break;
                }
            }
        }
        plan.parents[i] = np;
    }
    return plan;
}

// Absorb `sync_rows - 1` accepted target rows and grow an adaptive cost-pruned speculative tree.
pub fn absorbAndDraftTree(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *Scratch,
    s: Stream,
    slot: u32,
    sync_ids: []const u32,
    mtp_start: u32,
    cfg: TreeConfig,
    graphs: *forward.GraphCache,
    tp: tp_mod.TpGroup,
) !TreePlan {
    var plan = TreePlan{};
    const sync_rows: u32 = @intCast(sync_ids.len);
    const max_nodes: u32 = @min(cfg.max_nodes, 15);
    if (sync_rows == 0 or max_nodes == 0 or m.mtp == null or m.head.draft_lm_head == null) return plan;
    if (mtp_start + sync_rows + max_nodes + 1 > st.limits.max_ctx) return plan;

    const H: usize = m.c.hidden;
    const h_bytes: usize = H * 2;
    const d = sc.d;

    // Single CUDA-graphed absorb + root top-4 pass over all `sync_rows` committed rows in sc.h_final!
    const mtp_root: u32 = mtp_start + sync_rows - 1;
    const mtp_base: u32 = mtp_root + 1;
    const mr = sc.h_mtp_mrows.slice(kernels.DsaRow)[0..sync_rows];
    for (0..sync_rows) |i| mr[i] = .{ .slot = slot, .pos = mtp_start + @as(u32, @intCast(i)) };
    try sc.uploadMtpMeta(sync_ids[0..sync_rows], mr, s);
    try graphs.runMtpTop4(m, k, st, sc, s, sync_rows, mtp_root, true, tp);
    if (cfg.max_depth > 1) {
        try d.check(d.api.cuMemcpyDtoDAsync_v2(
            sc.mtp_h_pool.ptr,
            sc.mtp_h_out.ptr + @as(usize, sync_rows - 1) * h_bytes,
            h_bytes,
            s.handle,
        ), "cuMemcpyDtoDAsync");
    }

    const h_top = sc.h_draft_top4.slice(kernels.DraftTop4Out);
    try d.check(d.api.cuMemcpyDtoHAsync_v2(h_top.ptr, sc.draft_top4.ptr, @sizeOf(kernels.DraftTop4Out), s.handle), "cuMemcpyDtoHAsync");
    try s.synchronize();
    plan.levels_run = 1;

    var all_cands: [64]TreeCand = undefined;
    var n_all: usize = 0;
    var frontier: [8]NodeMeta = undefined;
    var f_len: u32 = 0;

    const b0: u32 = @min(cfg.beam0, 4);
    for (0..b0) |j| {
        const tok = h_top[0].ids[j];
        const prob = h_top[0].probs[j];
        if (tok >= m.c.vocab) continue;
        if (j > 0 and prob < cfg.node_prune) break;
        const ci: usize = n_all;
        all_cands[ci] = .{ .token = tok, .parent_cand = -1, .depth = 0, .cum_p = prob, .h_slot = 0, .anc_mask = 0 };
        n_all += 1;
        if (prob >= cfg.stop_thresh and f_len < frontier.len) {
            frontier[f_len] = .{ .token = tok, .cand_idx = @intCast(ci), .prob = prob, .h_slot = 0, .anc_mask = 0 };
            f_len += 1;
        }
    }

    var next_kv_slot: u32 = 0;
    var next_h_slot: u32 = 1;
    var depth: u32 = 1;
    var draft_ms: f32 = 1.65;
    const exp_cap: u32 = @min(@max(cfg.expand_max, 1), 4);

    while (depth < cfg.max_depth and f_len > 0 and next_kv_slot < 15 and next_h_slot < 16) : (depth += 1) {
        const max_here: u32 = if (depth >= 3) 1 else exp_cap;
        const expand_n: u32 = @min(f_len, @min(max_here, @min(15 - next_kv_slot, 16 - next_h_slot)));
        if (expand_n == 0) break;

        var exp_ids: [4]u32 = undefined;
        var exp_mr: [4]kernels.DsaRow = undefined;
        var exp_anc: [4]u32 = undefined;
        var exp_h_out: [4]u32 = undefined;
        for (0..expand_n) |i| {
            const fn_node = frontier[i];
            const kv_s = next_kv_slot;
            next_kv_slot += 1;
            const anc = fn_node.anc_mask | (@as(u32, 1) << @intCast(kv_s));
            exp_ids[i] = fn_node.token;
            exp_mr[i] = .{ .slot = slot, .pos = mtp_base + kv_s, .anc_mask = anc, .base_pos = mtp_base };
            exp_anc[i] = anc;
            exp_h_out[i] = next_h_slot;
            next_h_slot += 1;
            try d.check(d.api.cuMemcpyDtoDAsync_v2(
                sc.mtp_h_in.ptr + i * h_bytes,
                sc.mtp_h_pool.ptr + @as(usize, fn_node.h_slot) * h_bytes,
                h_bytes,
                s.handle,
            ), "cuMemcpyDtoDAsync");
        }

        try sc.uploadMtpMeta(exp_ids[0..expand_n], exp_mr[0..expand_n], s);
        try graphs.runMtpTop4(m, k, st, sc, s, expand_n, mtp_base + next_kv_slot - 1, false, tp);
        if (depth + 1 < cfg.max_depth and next_kv_slot < 15 and next_h_slot < 16) {
            try d.check(d.api.cuMemcpyDtoDAsync_v2(
                sc.mtp_h_pool.ptr + @as(usize, exp_h_out[0]) * h_bytes,
                sc.mtp_h_out.ptr,
                @as(usize, expand_n) * h_bytes,
                s.handle,
            ), "cuMemcpyDtoDAsync");
        }
        try d.check(d.api.cuMemcpyDtoHAsync_v2(h_top.ptr, sc.draft_top4.ptr, expand_n * @sizeOf(kernels.DraftTop4Out), s.handle), "cuMemcpyDtoHAsync");
        try s.synchronize();
        plan.levels_run += 1;
        draft_ms += 1.45;

        var nxt: [16]NodeMeta = undefined;
        var n_nxt: usize = 0;
        const per_node: u32 = @min(cfg.beam, 4);
        for (0..expand_n) |i| {
            const par = frontier[i];
            for (0..per_node) |j| {
                const tok = h_top[i].ids[j];
                const cp = par.prob * h_top[i].probs[j];
                if (tok >= m.c.vocab or cp < cfg.node_prune or n_all >= all_cands.len) continue;
                const ci: usize = n_all;
                all_cands[ci] = .{
                    .token = tok,
                    .parent_cand = par.cand_idx,
                    .depth = depth,
                    .cum_p = cp,
                    .h_slot = exp_h_out[i],
                    .anc_mask = exp_anc[i],
                };
                n_all += 1;
                if (cp >= cfg.stop_thresh and n_nxt < nxt.len) {
                    nxt[n_nxt] = .{
                        .token = tok,
                        .cand_idx = @intCast(ci),
                        .prob = cp,
                        .h_slot = exp_h_out[i],
                        .anc_mask = exp_anc[i],
                    };
                    n_nxt += 1;
                }
            }
        }
        if (n_nxt == 0) break;

        for (0..n_nxt) |a| {
            var best = a;
            for (a + 1..n_nxt) |b| if (nxt[b].prob > nxt[best].prob) {
                best = b;
            };
            if (best != a) {
                const tmp = nxt[a];
                nxt[a] = nxt[best];
                nxt[best] = tmp;
            }
        }
        f_len = @intCast(@min(n_nxt, frontier.len));
        for (0..f_len) |i| frontier[i] = nxt[i];
    }

    if (cfg.use_cost_prune) {
        return selectOptimalTree(all_cands[0..n_all], max_nodes, cfg.cal, draft_ms, plan.levels_run);
    }
    return selectOptimalTree(all_cands[0..n_all], max_nodes, 100.0, 0.0, plan.levels_run);
}

// Compact DSA KV + IX caches along a non-contiguous accepted tree path (no-op for contiguous chains!).
pub fn compactDsaPath(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    s: Stream,
    slot: u32,
    base_pos: u32,
    path: []const u32,
    packed_path: u64,
) !void {
    var contiguous = true;
    for (path, 0..) |r, idx| {
        if (r != idx) {
            contiguous = false;
            break;
        }
    }
    if (contiguous or path.len <= 1) return;
    for (m.blocks) |*blk| {
        if (blk.mixer == .dsa) {
            const arena = st.dsa[blk.spec.dsa_idx];
            try k.dsaCompactPath(
                s,
                Ref.fromBuf(arena.kv),
                Ref.fromBuf(arena.ix),
                slot,
                st.limits.max_ctx,
                base_pos,
                @intCast(path.len),
                packed_path,
                blk.mixer.dsa.indexer != null,
            );
        }
    }
}

// Run adaptive cost-pruned speculative tree drafting (lone stream, depth >= 2) or graphed linear draft chain.
pub fn runDraftSlot(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *Scratch,
    s: Stream,
    slot: u32,
    rec: anytype,
    sync_ids: []const u32,
    mtp_start: u32,
    depth: u32,
    use_tree: bool,
    graphs: *forward.GraphCache,
    tp: tp_mod.TpGroup,
) !void {
    const sync_rows: u32 = @intCast(sync_ids.len);
    if (mtp_start + sync_rows + depth > st.limits.max_ctx) {
        rec.held_count = 0;
        rec.held_is_tree = false;
        return;
    }
    if (use_tree and depth >= 2 and m.head.draft_lm_head != null) {
        const plan = try absorbAndDraftTree(m, k, st, sc, s, slot, sync_ids, mtp_start, .{
            .max_nodes = @min(depth, 7),
        }, graphs, tp);
        rec.mtp_pos = mtp_start + sync_rows;
        rec.held_count = plan.len;
        rec.held_is_tree = (plan.len > 1);
        @memcpy(rec.held[0..plan.len], plan.tokens[0..plan.len]);
        @memcpy(rec.held_parents[0..plan.len], plan.parents[0..plan.len]);
        return;
    }

    const extra_steps: u32 = if (depth > 1) depth - 1 else 0;
    const mr = sc.h_mtp_mrows.slice(kernels.DsaRow)[0 .. sync_rows + extra_steps];
    for (0..sync_rows) |j| mr[j] = .{ .slot = slot, .pos = mtp_start + @as(u32, @intCast(j)) };
    for (0..extra_steps) |j| mr[sync_rows + j] = .{ .slot = slot, .pos = mtp_start + sync_rows + @as(u32, @intCast(j)) };
    try sc.uploadMtpMeta(sync_ids, mr, s);
    try graphs.runDraftChain(m, k, st, sc, s, sync_rows, depth, mtp_start, tp);

    if (depth > 0) {
        const dst = sc.h_ids.slice(u32)[1 .. depth + 1];
        try sc.d.check(sc.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, sc.ids.ptr + 4, depth * 4, s.handle), "cuMemcpyDtoHAsync");
        try s.synchronize();
        @memcpy(rec.held[0..depth], dst);
    } else {
        try s.synchronize();
    }
    rec.mtp_pos = mtp_start + sync_rows;
    rec.held_count = depth;
    rec.held_is_tree = false;
}
