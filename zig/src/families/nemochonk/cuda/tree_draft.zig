// 100% bit-exact GPU Beam-3 Speculative Tree MTP drafter & DSA path compactor for NemoChonk CUDA SM12.1.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const forward = @import("forward.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;

const Stream = cuda.Stream;
const Ref = kernels.Ref;

pub const TreeConfig = struct {
    max_nodes: u32 = 7, // draft nodes M (total verify rows = M + 1 = 8)
    beam: u32 = 3, // max children explored per expanded node
    max_depth: u32 = 4, // max speculative depth levels (0..max_depth-1)
    stop_thresh: f32 = 0.16, // cumulative path probability pruning threshold
};

pub const TreePlan = struct {
    len: u32 = 0, // number of draft nodes M (0..15)
    tokens: [16]u32 = @splat(0), // draft tokens[0..len]
    parents: [16]i32 = @splat(-1), // draft-indexed parents: -1 = pending row 0, 0..i-1 = draft parent
    probs: [16]f32 = @splat(0), // cumulative path probabilities for each draft node
    levels_run: u32 = 0,
};

const NodeMeta = struct {
    token: u32,
    draft_idx: i32, // -1 for root, 0..M-1 for draft nodes
    prob: f32,
    h_slot: u32, // index into sc.mtp_h_pool (0..15)
    anc_mask: u32, // ancestor bitmask inside [mtp_base .. mtp_base + 15]
};

const Cand = struct {
    parent_draft: i32,
    parent_h_slot: u32,
    parent_anc: u32,
    token: u32,
    prob: f32,
};

// Absorb prefix target rows into MTP KV and grow a probability-pruned Beam-3 speculative tree from the last row.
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
) !TreePlan {
    var plan = TreePlan{};
    const sync_rows: u32 = @intCast(sync_ids.len);
    const max_nodes: u32 = @min(cfg.max_nodes, 15);
    if (sync_rows == 0 or max_nodes == 0 or m.mtp == null or m.head.draft_lm_head == null) return plan;
    if (mtp_start + sync_rows + max_nodes + 1 > st.limits.max_ctx) return plan;

    const H: usize = m.c.hidden;
    const h_bytes: usize = H * 2;
    const d = sc.d;

    // Step 0: Absorb committed prefix rows [0 .. sync_rows - 2] into permanent MTP DSA KV cache.
    if (sync_rows > 1) {
        const pre = sync_rows - 1;
        const mr = sc.h_mtp_mrows.slice(kernels.DsaRow)[0..pre];
        for (0..pre) |i| mr[i] = .{ .slot = slot, .pos = mtp_start + @as(u32, @intCast(i)) };
        try sc.uploadMtpMeta(sync_ids[0..pre], mr, s);
        try forward.encodeMtpEx(
            m,
            k,
            st,
            sc,
            s,
            sc.ref("mtp_sync_ids"),
            sc.ref("h_final"),
            sc.ref("mtp_mrows"),
            sc.ref("mtp_h_out"),
            null,
            pre,
            mtp_start + pre - 1,
        );
    }

    // Level 0 (root): run CUDA-graphed MTP top-4 softmax on (pending_tok, h_root) at mtp_root.
    const mtp_root: u32 = mtp_start + sync_rows - 1;
    const mtp_base: u32 = mtp_root + 1;
    const h_root_src = sc.h_final.ptr + @as(usize, sync_rows - 1) * h_bytes;
    try d.check(d.api.cuMemcpyDtoDAsync_v2(sc.mtp_h_in.ptr, h_root_src, h_bytes, s.handle), "cuMemcpyDtoDAsync");

    const id0 = [_]u32{sync_ids[sync_rows - 1]};
    const mr0 = [_]kernels.DsaRow{.{ .slot = slot, .pos = mtp_root }};
    try sc.uploadMtpMeta(&id0, &mr0, s);
    try graphs.runMtpTop4(m, k, st, sc, s, 1, mtp_root);
    try d.check(d.api.cuMemcpyDtoDAsync_v2(sc.mtp_h_pool.ptr, sc.mtp_h_out.ptr, h_bytes, s.handle), "cuMemcpyDtoDAsync");

    const h_top = sc.h_draft_top4.slice(kernels.DraftTop4Out);
    try d.check(d.api.cuMemcpyDtoHAsync_v2(h_top.ptr, sc.draft_top4.ptr, @sizeOf(kernels.DraftTop4Out), s.handle), "cuMemcpyDtoHAsync");
    try s.synchronize();
    plan.levels_run = 1;

    var frontier: [16]NodeMeta = undefined;
    var f_len: u32 = 0;
    const b0: u32 = @min(@min(cfg.beam, 4), max_nodes);
    for (0..b0) |j| {
        const tok = h_top[0].ids[j];
        const prob = h_top[0].probs[j];
        if (tok >= m.c.vocab) continue;
        if (j > 0 and prob < cfg.stop_thresh) break;
        const idx = plan.len;
        plan.tokens[idx] = tok;
        plan.parents[idx] = -1;
        plan.probs[idx] = prob;
        plan.len += 1;
        frontier[f_len] = .{ .token = tok, .draft_idx = @intCast(idx), .prob = prob, .h_slot = 0, .anc_mask = 0 };
        f_len += 1;
    }

    var next_kv_slot: u32 = 0;
    var next_h_slot: u32 = 1;
    var depth: u32 = 1;

    while (depth < cfg.max_depth and plan.len < max_nodes and f_len > 0) : (depth += 1) {
        // Expand up to 4 highest-probability frontier nodes in ONE CUDA-graphed batched MTP pass.
        const expand_n: u32 = @min(f_len, @min(@as(u32, 4), 15 - next_kv_slot));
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
        try graphs.runMtpTop4(m, k, st, sc, s, expand_n, mtp_base + next_kv_slot - 1);
        for (0..expand_n) |i| {
            if (exp_h_out[i] < 16) {
                try d.check(d.api.cuMemcpyDtoDAsync_v2(
                    sc.mtp_h_pool.ptr + @as(usize, exp_h_out[i]) * h_bytes,
                    sc.mtp_h_out.ptr + i * h_bytes,
                    h_bytes,
                    s.handle,
                ), "cuMemcpyDtoDAsync");
            }
        }
        try d.check(d.api.cuMemcpyDtoHAsync_v2(h_top.ptr, sc.draft_top4.ptr, expand_n * @sizeOf(kernels.DraftTop4Out), s.handle), "cuMemcpyDtoHAsync");
        try s.synchronize();
        plan.levels_run += 1;

        var cands: [16]Cand = undefined;
        var n_cands: usize = 0;
        const per_node: u32 = @min(cfg.beam, 4);
        for (0..expand_n) |i| {
            const par = frontier[i];
            for (0..per_node) |j| {
                const tok = h_top[i].ids[j];
                const cp = par.prob * h_top[i].probs[j];
                if (tok >= m.c.vocab or cp < cfg.stop_thresh) continue;
                if (n_cands < cands.len) {
                    cands[n_cands] = .{
                        .parent_draft = par.draft_idx,
                        .parent_h_slot = exp_h_out[i],
                        .parent_anc = exp_anc[i],
                        .token = tok,
                        .prob = cp,
                    };
                    n_cands += 1;
                }
            }
        }
        if (n_cands == 0) break;

        // Sort candidates by descending cumulative probability.
        for (0..n_cands) |a| {
            var best = a;
            for (a + 1..n_cands) |b| if (cands[b].prob > cands[best].prob) {
                best = b;
            };
            if (best != a) {
                const tmp = cands[a];
                cands[a] = cands[best];
                cands[best] = tmp;
            }
        }

        f_len = 0;
        const room = max_nodes - plan.len;
        const take = @min(@as(u32, @intCast(n_cands)), room);
        for (0..take) |ci| {
            const c = cands[ci];
            const idx = plan.len;
            plan.tokens[idx] = c.token;
            plan.parents[idx] = c.parent_draft;
            plan.probs[idx] = c.prob;
            plan.len += 1;
            if (f_len < 4 and c.parent_h_slot < 16) {
                frontier[f_len] = .{
                    .token = c.token,
                    .draft_idx = @intCast(idx),
                    .prob = c.prob,
                    .h_slot = c.parent_h_slot,
                    .anc_mask = c.parent_anc,
                };
                f_len += 1;
            }
        }
    }

    return plan;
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

// Run either GPU Beam-3 speculative tree drafting (lone stream, depth >= 2) or linear CUDA-graphed draft chain.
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
            .beam = 3,
            .max_depth = 4,
            .stop_thresh = 0.16,
        }, graphs);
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
    try graphs.runDraftChain(m, k, st, sc, s, sync_rows, depth, mtp_start);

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
