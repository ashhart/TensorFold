//! Per-token confidence-pruned Dynamic Speculative Tree-MTP (`Dyn16_adp`), tree verify, and O(0) commit.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;
const forward = @import("forward.zig");
const layer = @import("layer.zig");
const prefill_mod = @import("backend_prefill.zig");
const Metal = @import("backend.zig").Metal;
const window = @import("backend.zig").window;

pub const TreeCfg = struct {
    max_nodes: u32 = 15,
    max_depth: u8 = 8,
    beam_w0: u32 = 6,
    beam_w: u32 = 4,
    stop_thresh: f32 = 0.08,
    node_prune: f32 = 0.015,
    deep_vocab: u32 = 32768,
};

pub const PendingCommit = struct { slot: u32, prefix_len: u32, accepted_node: i32, n_accept: u32 };

pub const TreeOut = struct {
    count: u32 = 0,
    levels: u32 = 0,
    tokens: [16]u32 = @splat(0),
    parents: [16]i32 = @splat(-1),
};

fn runCb(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.NemochonkGpuFailed;
}

const lbf = @import("kernels_lbf11.zig");

fn encodeLevel(
    model: *const weights.Model,
    k: *const kernels.Kernels,
    state: *const State,
    sc: *const Scratch,
    enc: mtl.ComputeEncoder,
    lut_ref: kernels.Ref,
    slot: u32,
    prefix_after_sync: u32,
    q_off: u32,
    bn: u32,
    v_deep: u32,
    ba: lbf.TreeBeamArgs,
) void {
    const H: u32 = model.c.hidden;
    k.gatherBf16Rows(enc, sc.ref("mtp_tree_h"), sc.ref("mtp_tree_h_idx"), sc.ref("mtp_tree_h_in"), bn, H);
    layer.sync(enc);
    const out_h_ref = sc.ref("mtp_tree_h").at(@as(usize, 1 + q_off) * H * 2);
    forward.encodeMtpTreeLevel(
        model,
        k,
        state,
        sc,
        enc,
        sc.ref("mtp_draft_ids"),
        sc.ref("mtp_tree_h_in"),
        sc.ref("mtp_tree_qkv"),
        q_off,
        sc.ref("mtp_tree_anc"),
        sc.ref("tree_ix_mrows"),
        out_h_ref,
        bn,
        slot,
        prefix_after_sync,
    );
    layer.sync(enc);
    k.shortlistTop6(enc, out_h_ref, model.head.draft_head, sc.ref("short_vals"), sc.ref("short_ids"), sc.ref("short_lse"), sc.ref("short_out_ids"), sc.ref("short_out_probs"), bn, H, v_deep);
    layer.sync(enc);
    k.lbf11.treeBeamStep(enc, sc.ref("short_out_ids"), sc.ref("short_out_probs"), lut_ref, sc.ref("mtp_tree_state"), sc.ref("mtp_draft_ids"), sc.ref("mtp_tree_h_idx"), sc.ref("mtp_tree_anc"), ba);
}

/// Fused 2-stage zero-sync GPU dynamic tree drafter (CB1: commit+d0+d1+d2; CB2: d3+d4+d5 if confident!).
pub fn growDynamicTree(
    model: *const weights.Model,
    k: *const kernels.Kernels,
    state: *const State,
    sc: *Scratch,
    queue: mtl.Queue,
    slot: u32,
    sync_rows: u32,
    mtp_start: u32,
    cfg: TreeCfg,
    pending_commit: ?PendingCommit,
) !TreeOut {
    const c = &model.c;
    const H: usize = c.hidden;
    const head = &model.head;
    const v_short = head.draft_head.N;
    const v_deep: u32 = @min(cfg.deep_vocab, v_short);
    const max_nodes: u32 = @min(cfg.max_nodes, 15);
    const bw: u32 = @min(cfg.beam_w, 4);
    const stride_k: u32 = if (head.draft_head.lbf11 != null) 6 else 4;
    const has_lut: u32 = @intFromBool(head.short_to_vocab != null);
    const lut_ref: kernels.Ref = if (head.short_to_vocab) |b| .{ .buf = b } else sc.ref("mtp_draft_ids");

    const mr = sc.mtp_mrows.slice(kernels.DsaRow, sync_rows);
    for (0..sync_rows) |j| mr[j] = .{ .slot = slot, .pos = mtp_start + @as(u32, @intCast(j)) };
    const h_idx = sc.mtp_tree_h_idx.slice(u32, 64);
    h_idx[63] = sync_rows - 1;
    const prefix_after_sync: u32 = mtp_start + sync_rows;
    const pref_last: u32 = if (prefix_after_sync > 0) prefix_after_sync - 1 else 0;
    const ix_mr = sc.tree_ix_mrows.slice(kernels.DsaRow, 4);
    for (0..4) |j| ix_mr[j] = .{ .slot = slot, .pos = pref_last };

    const is_large = (c.hidden >= 4096);
    const base_ba = lbf.TreeBeamArgs{
        .d = 0,
        .bn_prev = bw,
        .next_bn = bw,
        .beam_w = bw,
        .beam_w0 = @min(cfg.beam_w0, 6),
        .stride_k = stride_k,
        .v_short = v_short,
        .max_nodes = max_nodes,
        .has_lut = has_lut,
        .node_prune = cfg.node_prune,
        .stop_thresh = cfg.stop_thresh,
        .verify_base_ms = if (is_large) 33.5 else 0.0,
        .verify_slope_ms = if (is_large) 2.25 else 0.0,
    };

    // CB 1: commit + d0..cb1_levels (4 levels on Nano; 2 levels on Flash-422B for zero-waste early exit!).
    const cb1_cap: u32 = if (is_large) 2 else 4;
    const cb1_levels: u32 = if (max_nodes == 0) 0 else @min(@as(u32, cfg.max_depth), cb1_cap);
    const cb1_bns = if (is_large) [_]u32{ 1, @min(bw, 2), @min(bw, 2), 1 } else [_]u32{ 1, @min(bw, 3), @min(bw, 2), @min(bw, 2) };
    var q_off: u32 = 0;
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        if (pending_commit) |pc| {
            forward.encodeTreeCommit(model, k, state, sc, enc, pc.slot, pc.prefix_len, pc.accepted_node, pc.n_accept);
        }
        forward.encodeMtpEx(model, k, state, sc, enc, sc.ref("mtp_sync_ids"), sc.ref("h_final"), sc.ref("mtp_mrows"), sc.ref("mtp_h_out"), null, sync_rows, mtp_start + sync_rows - 1);
        if (cb1_levels > 0) {
            layer.sync(enc);
            const root_h = sc.ref("mtp_h_out").at(@as(usize, sync_rows - 1) * H * 2);
            k.gatherBf16Rows(enc, sc.ref("mtp_h_out"), sc.ref("mtp_tree_h_idx").at(63 * 4), sc.ref("mtp_tree_h"), 1, @intCast(H));
            k.shortlistTop6(enc, root_h, head.draft_head, sc.ref("short_vals"), sc.ref("short_ids"), sc.ref("short_lse"), sc.ref("short_out_ids"), sc.ref("short_out_probs"), 1, @intCast(H), v_short);
            layer.sync(enc);
            var ba0 = base_ba;
            ba0.beam_w = cb1_bns[1];
            ba0.next_bn = cb1_bns[1];
            k.lbf11.treeBeamInit(enc, sc.ref("short_out_ids"), sc.ref("short_out_probs"), lut_ref, sc.ref("mtp_tree_state"), sc.ref("mtp_draft_ids"), sc.ref("mtp_tree_h_idx"), sc.ref("mtp_tree_anc"), ba0);
            for (1..cb1_levels) |di| {
                layer.sync(enc);
                const cur_bn = cb1_bns[di];
                const nxt_bn: u32 = if (di + 1 < cb1_levels) cb1_bns[di + 1] else @min(bw, 2);
                var ba = base_ba;
                ba.d = @intCast(di);
                ba.bn_prev = cur_bn;
                ba.beam_w = nxt_bn;
                ba.next_bn = nxt_bn;
                ba.v_short = v_deep;
                encodeLevel(model, k, state, sc, enc, lut_ref, slot, prefix_after_sync, q_off, cur_bn, v_deep, ba);
                q_off += cur_bn;
            }
            layer.sync(enc);
            k.lbf11.treeFinalize(enc, sc.ref("mtp_tree_state"), base_ba);
        }
        enc.end();
        try runCb(cb);
    }
    if (cb1_levels == 0) return .{};

    const st_hdr = &sc.mtp_tree_state.slice(lbf.TreeStateHdr, 1)[0];

    // Adaptive continuation bursts: only launch deeper MTP levels while frontier stays confident!
    var next_d: u32 = cb1_levels;
    const Burst = struct { span: u32, min_fp: f32, max_bn: u32 };
    const bursts = if (is_large)
        [_]Burst{
            .{ .span = 2, .min_fp = @max(cfg.stop_thresh, 0.18), .max_bn = 2 },
            .{ .span = 3, .min_fp = @max(cfg.stop_thresh, 0.30), .max_bn = 1 },
            .{ .span = 0, .min_fp = 2.0, .max_bn = 1 },
        }
    else
        [_]Burst{
            .{ .span = 3, .min_fp = @max(cfg.stop_thresh, 0.16), .max_bn = 2 },
            .{ .span = 0, .min_fp = 2.0, .max_bn = 1 },
            .{ .span = 0, .min_fp = 2.0, .max_bn = 1 },
        };
    for (bursts) |br| {
        if (br.span == 0 or next_d >= cfg.max_depth or st_hdr.flen == 0 or st_hdr.best_fp < br.min_fp) break;
        const end_d: u32 = @min(@as(u32, cfg.max_depth), next_d + br.span);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        var first_step = true;
        while (next_d < end_d and q_off + 2 <= 47) : (next_d += 1) {
            const cur_bn: u32 = if (first_step) @min(bw, @min(br.max_bn, st_hdr.flen)) else 1;
            const nxt_bn: u32 = 1;
            first_step = false;
            var ba = base_ba;
            ba.d = next_d;
            ba.bn_prev = cur_bn;
            ba.beam_w = nxt_bn;
            ba.next_bn = nxt_bn;
            ba.v_short = v_deep;
            encodeLevel(model, k, state, sc, enc, lut_ref, slot, prefix_after_sync, q_off, cur_bn, v_deep, ba);
            q_off += cur_bn;
            layer.sync(enc);
        }
        k.lbf11.treeFinalize(enc, sc.ref("mtp_tree_state"), base_ba);
        enc.end();
        try runCb(cb);
    }

    var res = TreeOut{ .count = @min(st_hdr.out_count, 15), .levels = st_hdr.levels_used };
    for (0..res.count) |i| {
        res.tokens[i] = st_hdr.out_tokens[i];
        res.parents[i] = st_hdr.out_parents[i];
    }
    return res;
}

pub fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
    const m = Metal.fromPtr(ptr);
    if (!m.use_mtp) {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NemochonkNoDraftHead;
        return;
    }
    try m.finishPendingDraft();
    const H: usize = m.graph.c.hidden;

    for (requests) |r| {
        const slot = try m.find(r.stream);
        const rec = &m.slots[slot];
        var sync_rows: u32 = 0;
        var mtp_start: u32 = rec.mtp_pos;
        if (r.rows == null) {
            const tok0: u32 = if (r.first) |f| switch (f) {
                .value => |v| v,
                .handle => |h| try m.readHandle(h),
            } else if (r.follow.len > 0) r.follow[0] else return error.NemochonkDraftArgs;
            m.scratch.mtp_sync_ids.slice(u32, 1)[0] = tok0;
            @memcpy(m.scratch.h_final.slice(u8, H * 2), m.hLastBytes(slot));
            sync_rows = 1;
            mtp_start = if (r.start > 0) @as(u32, @intCast(r.start)) - 1 else 0;
        } else {
            const rows = r.rows.?;
            if (rows.len == 0 or rows.len != r.follow.len or rows.len > window) return error.NemochonkDraftArgs;
            sync_rows = @intCast(rows.len);
            @memcpy(m.scratch.mtp_sync_ids.slice(u32, sync_rows), r.follow);
            const src_all = m.slot_verify_h.slice(u8, m.slots.len * window * H * 2)[@as(usize, slot) * window * H * 2 ..][0 .. window * H * 2];
            const dst_all = m.scratch.h_final.slice(u8, sync_rows * H * 2);
            for (rows, 0..) |row_idx, j| {
                if (row_idx >= window) return error.NemochonkDraftArgs;
                @memcpy(dst_all[j * H * 2 ..][0 .. H * 2], src_all[@as(usize, row_idx) * H * 2 ..][0 .. H * 2]);
            }
            mtp_start = @intCast(r.start);
        }

        const room: u32 = if (mtp_start + sync_rows < m.state.limits.max_ctx)
            m.state.limits.max_ctx - (mtp_start + sync_rows)
        else
            0;
        const want_nodes: u32 = if (r.depth == 0 or room == 0) 0 else if (requests.len > 1) @min(r.depth, 4) else @min(@as(u32, 15), room);
        const is_large = (m.graph.c.hidden >= 4096);
        const cfg: TreeCfg = if (requests.len > 1)
            .{ .max_nodes = want_nodes, .max_depth = @intCast(@min(want_nodes, 4)), .beam_w = 1, .stop_thresh = 0.0, .node_prune = 0.0 }
        else if (is_large)
            .{ .max_nodes = @min(want_nodes, 15), .max_depth = @intCast(@min(@as(u32, 7), @max(room, 1))), .beam_w0 = 6, .beam_w = 4, .stop_thresh = 0.08, .node_prune = 0.015, .deep_vocab = 65536 }
        else
            .{ .max_nodes = @min(want_nodes, 15), .max_depth = @intCast(@min(@as(u32, 7), @max(room, 1))), .beam_w0 = 6, .beam_w = 4, .stop_thresh = 0.08, .node_prune = 0.015, .deep_vocab = 32768 };

        const pc: ?PendingCommit = if (m.pending_commit) |c0| blk: {
            if (c0.slot == slot) {
                m.pending_commit = null;
                break :blk c0;
            }
            try m.flushPendingCommit();
            break :blk null;
        } else null;
        const out = try growDynamicTree(&m.graph.model, m.k, &m.state, &m.scratch, m.queue, slot, sync_rows, mtp_start, cfg, pc);
        rec.mtp_pos = mtp_start + sync_rows;
        rec.held_count = out.count;
        @memcpy(rec.held[0..out.count], out.tokens[0..out.count]);
        @memcpy(rec.held_parents[0..out.count], out.parents[0..out.count]);
    }
}

pub fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) !?lanes.stream.Held {
    const m = Metal.fromPtr(ptr);
    try m.finishPendingDraft();
    const slot = try m.find(s);
    const rec = &m.slots[slot];
    if (rec.held_count == 0) return null;
    const n: usize = rec.held_count;
    const toks = try gpa.dupe(u32, rec.held[0..n]);
    errdefer gpa.free(toks);
    const pars = try gpa.dupe(i32, rec.held_parents[0..n]);
    return .{ .count = rec.held_count, .tokens = toks, .parents = pars };
}

/// 100% bit-exact Speculative Tree (or Chain) Verify (rows <= 16, arbitrary topological parent[i] < i).
pub fn verifyTree(m: *Metal, w: be.Window, o: be.Verified) !void {
    try m.finishPendingDraft();
    try m.flushPendingCommit();
    const slot = try m.find(w.stream);
    const rec = &m.slots[slot];
    const rows = w.rows();
    var chain_parents: [window]i32 = undefined;
    const parents: []const i32 = if (w.parents) |p| p else blk: {
        for (0..rows) |r| chain_parents[r] = @as(i32, @intCast(r)) - 1;
        break :blk chain_parents[0..rows];
    };
    if (rows == 0 or rows > window or parents.len != rows) return error.NemochonkWindow;
    if (o.sampled.len != rows or o.drafts.len != rows - 1 or w.positions.len != rows) return error.NemochonkWindow;
    if (w.held > rec.held_count) return error.TooFewDrafts;

    var toks: [window]u32 = undefined;
    toks[0] = w.pending;
    if (w.held > 0) @memcpy(toks[1 .. 1 + w.held], rec.held[0..w.held]);
    if (w.tokens.len > 0) @memcpy(toks[1 + w.held .. rows], w.tokens);
    for (toks[0..rows]) |id| if (id >= m.graph.c.vocab) return error.NemochonkTokenOutOfRange;

    try m.scratch.loadTree(&m.state, slot, toks[0..rows], parents);
    const is_greedy = (w.stream.sampling == null or w.stream.sampling.?.temperature <= 0);
    const gpu_gumbel = !is_greedy and w.masks.len == 0 and o.rows.len == 0 and m.graph.model.head.lm_head.lbf11 != null and blk_g: {
        const sp = w.stream.sampling.?;
        break :blk_g (sp.top_p >= 1.0 and sp.top_k == 0 and sp.min_p <= 0.0);
    };
    const argmax_only = (is_greedy or gpu_gumbel) and w.masks.len == 0 and o.rows.len == 0;
    var sa = kernels.Lbf11SampleArgs{};
    if (gpu_gumbel) {
        const sp = w.stream.sampling.?;
        sa.inv_t = @floatCast(1.0 / @max(sp.temperature, 1e-6));
        for (0..rows) |r| sa.key_base[r] = lanes.sampling.keyBase(sp.seed, w.positions[r]);
    }
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        forward.encodeTarget(&m.graph.model, m.k, &m.state, &m.scratch, enc, .{
            .logits_rows = @intCast(rows),
            .logits_only_argmax = argmax_only,
            .sample_args = sa,
        });
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.NemochonkGpuFailed;
        }
    }

    const H: usize = m.graph.c.hidden;
    const vocab: usize = m.graph.c.vocab;
    const all_toks = m.scratch.tokens.slice(u32, rows);
    const all_hf = m.scratch.h_final.slice(u8, rows * H * 2);
    if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
    if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
    if (argmax_only) {
        @memcpy(o.sampled, all_toks);
    } else {
        const all_logits = m.scratch.logits.slice(f32, rows * vocab);
        const words = (vocab + 31) / 32;
        for (o.sampled, 0..) |*sampled, r| {
            const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
            sampled.* = try prefill_mod.draw(m, w.stream, all_logits[r * vocab ..][0..vocab], all_toks[r], w.positions[r], mask);
        }
    }
    if (m.use_mtp) {
        const dst_base = @as(usize, slot) * window * H * 2;
        const dst = m.slot_verify_h.slice(u8, m.slots.len * window * H * 2)[dst_base .. dst_base + rows * H * 2];
        @memcpy(dst, all_hf);
    }
    rec.first = 0;

    rec.verified = rows;
    rec.start = m.state.streams[slot].pos;
    rec.tree_verified = true;
}

/// O(0) Speculative Tree Commit: copies winning GDP leaf state + winning DSA path KV/ix!
pub fn keepTree(m: *Metal, slot: u32, path: []const u32) !void {
    const rec = &m.slots[slot];
    if (path.len == 0 or path.len > rec.verified) return error.NemochonkWindow;
    try m.flushPendingCommit();
    const n_accept: u32 = @intCast(path.len);
    const accepted_node: i32 = @intCast(path[path.len - 1]);
    @memcpy(m.scratch.tree_accept_ids.slice(u32, n_accept), path);
    m.pending_commit = .{ .slot = slot, .prefix_len = rec.start, .accepted_node = accepted_node, .n_accept = n_accept };
    m.state.streams[slot].pos = rec.start + n_accept;
    m.state.streams[slot].kept = 0;
    rec.verified = 0;
    rec.tree_verified = false;
}
