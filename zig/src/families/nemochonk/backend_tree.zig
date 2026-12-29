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
const draw32 = @import("draw32.zig");
const Metal = @import("backend.zig").Metal;
const window = @import("backend.zig").window;
const costs = @import("backend_costs.zig");

pub const TreeCfg = struct {
    max_nodes: u32 = 15,
    max_depth: u8 = 7,
    beam_w0: u32 = 6,
    beam_w: u32 = 4,
    stop_thresh: f32 = 0.08,
    node_prune: f32 = 0.015,
    d0_vocab: u32 = 49152,
    deep_vocab: u32 = 24576,
    cb1_levels: u32 = 2,
    cb2_thresh: f32 = 0.18,
    cb3_thresh: f32 = 0.14,
    cal: f32 = 1.15,
    d1_bn: u32 = 2,
    use_cost_prune: bool = true,
    chain_only: bool = false,
};

pub const PendingCommit = struct { slot: u32, prefix_len: u32, accepted_node: i32, n_accept: u32 };

pub const TreeOut = struct {
    count: u32 = 0,
    levels: u32 = 0,
    tokens: [16]u32 = @splat(0),
    parents: [16]i32 = @splat(-1),
};

const TreeCand = extern struct {
    token: u32,
    parent: i32,
    depth: u32,
    cum_p: f32,
    h_slot: u32,
    _pad: u32,
    anc: u64,
};

const lbf = @import("kernels_lbf11.zig");

const TreeStateFull = extern struct {
    hdr: lbf.TreeStateHdr,
    cands: [160]TreeCand,
};

comptime {
    if (@sizeOf(lbf.TreeStateHdr) != 168 or @sizeOf(TreeCand) != 32 or @offsetOf(TreeStateFull, "cands") != 168)
        @compileError("TreeStateFull ABI mismatch with wide_res.metal TreeState");
}

/// Shared verification accepts linear draft paths. Follow the best child at each depth.
fn selectChain(candidates: []const TreeCand, limit: u32) TreeOut {
    var result = TreeOut{};
    var parent: i32 = -1;
    while (result.count < @min(limit, 15)) {
        var best: ?usize = null;
        for (candidates, 0..) |candidate, i| {
            if (candidate.parent != parent) continue;
            if (best == null or candidate.cum_p > candidates[best.?].cum_p) best = i;
        }
        const i = best orelse break;
        result.tokens[result.count] = candidates[i].token;
        result.parents[result.count] = @as(i32, @intCast(result.count)) - 1;
        result.count += 1;
        parent = @intCast(i);
    }
    result.levels = result.count;
    return result;
}

test "shared MTP selects a continuous chain from competing siblings" {
    const candidates = [_]TreeCand{
        .{ .token = 11, .parent = -1, .depth = 0, .cum_p = 0.8, .h_slot = 0, ._pad = 0, .anc = 0 },
        .{ .token = 99, .parent = -1, .depth = 0, .cum_p = 0.7, .h_slot = 0, ._pad = 0, .anc = 0 },
        .{ .token = 12, .parent = 0, .depth = 1, .cum_p = 0.6, .h_slot = 0, ._pad = 0, .anc = 0 },
        .{ .token = 98, .parent = 0, .depth = 1, .cum_p = 0.5, .h_slot = 0, ._pad = 0, .anc = 0 },
        .{ .token = 13, .parent = 2, .depth = 2, .cum_p = 0.4, .h_slot = 0, ._pad = 0, .anc = 0 },
    };
    const result = selectChain(&candidates, 4);
    try std.testing.expectEqualSlices(u32, &.{ 11, 12, 13 }, result.tokens[0..result.count]);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1 }, result.parents[0..result.count]);
    try std.testing.expectEqual(@as(u32, 1), selectChain(&candidates, 1).count);
    try std.testing.expectEqual(@as(u32, 0), selectChain(&candidates, 0).count);
}

fn runCb(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.NemochonkGpuFailed;
}

/// Throughput-optimal CPU tree selection (<2us); any prefix of (cum_p desc, depth asc) is parent-closed.
fn selectOptimalTree(st: *const TreeStateFull, max_nodes: u32, cal: f32, t_draft_ms: f32, is_flash: bool, has_exl3: bool) TreeOut {
    const vms: []const f32 = if (is_flash and has_exl3) &costs.flash_exl3_verify_ms_table else &costs.verify_ms_table;
    const nc: usize = @min(st.hdr.ncands, 160);
    if (nc == 0 or max_nodes == 0) return .{ .levels = st.hdr.levels_used };
    const max_m: usize = @min(@min(max_nodes, 15), nc);

    var ord: [160]u32 = undefined;
    for (0..nc) |i| ord[i] = @intCast(i);
    for (0..max_m) |i| {
        var best = i;
        for (i + 1..nc) |j| {
            const ca = st.cands[ord[j]];
            const cb = st.cands[ord[best]];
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
        ev += cal * st.cands[ord[i]].cum_p;
        const m = i + 1;
        const tps = (1.0 + ev) / (t_draft_ms + vms[m + 1]);
        if (tps > best_tps) {
            best_tps = tps;
            best_m = m;
        }
    }
    var ch: [16]u32 = undefined;
    for (0..best_m) |i| ch[i] = ord[i];
    // Topological sort: depth asc, then cum_p desc.
    for (1..best_m) |i| {
        const key = ch[i];
        const ck = st.cands[key];
        var j: usize = i;
        while (j > 0) : (j -= 1) {
            const cj = st.cands[ch[j - 1]];
            if (cj.depth > ck.depth or (cj.depth == ck.depth and cj.cum_p < ck.cum_p)) {
                ch[j] = ch[j - 1];
            } else break;
        }
        ch[j] = key;
    }

    var res = TreeOut{ .count = @intCast(best_m), .levels = st.hdr.levels_used };
    for (0..best_m) |i| {
        const ci = st.cands[ch[i]];
        res.tokens[i] = ci.token;
        var np: i32 = -1;
        if (ci.parent >= 0) {
            const up: u32 = @intCast(ci.parent);
            for (0..i) |k_idx| {
                if (ch[k_idx] == up) {
                    np = @intCast(k_idx);
                    break;
                }
            }
        }
        res.parents[i] = np;
    }
    return res;
}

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

/// Adaptive multi-stage zero-sync GPU dynamic tree drafter + exact cost-model pruning.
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
    const v_full = head.draft_head.N;
    const v_d0: u32 = @min(cfg.d0_vocab, v_full);
    const v_deep: u32 = @min(cfg.deep_vocab, v_full);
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
        .v_short = v_d0,
        .max_nodes = max_nodes,
        .has_lut = has_lut,
        .node_prune = cfg.node_prune,
        .stop_thresh = cfg.stop_thresh,
        .verify_base_ms = if (is_large and model.has_exl3) 20.5 else if (is_large) 33.5 else 0.0,
        .verify_slope_ms = if (is_large and model.has_exl3) 0.96 else if (is_large) 2.25 else 0.0,
    };

    const cb1_levels: u32 = if (max_nodes == 0) 0 else @min(@as(u32, cfg.max_depth), @max(@min(cfg.cb1_levels, 4), 1));
    const cb1_bns = [_]u32{ 1, @min(bw, cfg.d1_bn), @min(bw, 2), @min(bw, 2) };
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
            k.shortlistTop6(enc, root_h, head.draft_head, sc.ref("short_vals"), sc.ref("short_ids"), sc.ref("short_lse"), sc.ref("short_out_ids"), sc.ref("short_out_probs"), 1, @intCast(H), v_d0);
            layer.sync(enc);
            var ba0 = base_ba;
            ba0.beam_w = cb1_bns[1];
            ba0.next_bn = cb1_bns[1];
            k.lbf11.treeBeamInit(enc, sc.ref("short_out_ids"), sc.ref("short_out_probs"), lut_ref, sc.ref("mtp_tree_state"), sc.ref("mtp_draft_ids"), sc.ref("mtp_tree_h_idx"), sc.ref("mtp_tree_anc"), ba0);
            var q_off: u32 = 0;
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
            if (!cfg.use_cost_prune) {
                layer.sync(enc);
                k.lbf11.treeFinalize(enc, sc.ref("mtp_tree_state"), base_ba);
            }
        }
        enc.end();
        try runCb(cb);
    }
    if (cb1_levels == 0) return .{};

    const st_full = &sc.mtp_tree_state.slice(TreeStateFull, 1)[0];
    const st_hdr = &st_full.hdr;
    var cur_d: u32 = cb1_levels;
    var draft_ms: f32 = 0.8 + 0.65 * @as(f32, @floatFromInt(cb1_levels - 1));

    // CB 2 (mid levels, e.g. d=2..3 when cb1_levels==2): ONLY if frontier survives above cb2_thresh!
    if (cur_d < 4 and cur_d < cfg.max_depth and st_hdr.flen > 0 and st_hdr.best_fp >= cfg.cb2_thresh) {
        const end_d: u32 = @min(@as(u32, cfg.max_depth), 4);
        var q_off: u32 = st_hdr.qkv_cursor;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        var d: u32 = cur_d;
        while (d < end_d and q_off + 2 <= 47) : (d += 1) {
            const cur_bn: u32 = if (d == cur_d) @min(@min(bw, 2), st_hdr.flen) else if (is_large and model.has_exl3) 1 else @min(bw, 2);
            const nxt_bn: u32 = if (is_large and model.has_exl3) 1 else @min(bw, 2);
            var ba = base_ba;
            ba.d = d;
            ba.bn_prev = cur_bn;
            ba.beam_w = nxt_bn;
            ba.next_bn = nxt_bn;
            ba.v_short = v_deep;
            encodeLevel(model, k, state, sc, enc, lut_ref, slot, prefix_after_sync, q_off, cur_bn, v_deep, ba);
            q_off += cur_bn;
            layer.sync(enc);
            draft_ms += 0.60;
        }
        if (!cfg.use_cost_prune) k.lbf11.treeFinalize(enc, sc.ref("mtp_tree_state"), base_ba);
        enc.end();
        try runCb(cb);
        cur_d = end_d;
    }

    // CB 3 (deep confident burst d=4..6): ONLY if frontier is still confident above cb3_thresh!
    if (cur_d >= 4 and cur_d < cfg.max_depth and st_hdr.flen > 0 and st_hdr.best_fp >= cfg.cb3_thresh) {
        const end_d: u32 = @min(@as(u32, cfg.max_depth), cur_d + 3);
        var q_off: u32 = st_hdr.qkv_cursor;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        var d: u32 = cur_d;
        while (d < end_d and q_off + 2 <= 47) : (d += 1) {
            const cur_bn: u32 = if (d == cur_d) @min(@min(bw, 2), st_hdr.flen) else 1;
            const nxt_bn: u32 = 1;
            var ba = base_ba;
            ba.d = d;
            ba.bn_prev = cur_bn;
            ba.beam_w = nxt_bn;
            ba.next_bn = nxt_bn;
            ba.v_short = v_deep;
            encodeLevel(model, k, state, sc, enc, lut_ref, slot, prefix_after_sync, q_off, cur_bn, v_deep, ba);
            q_off += cur_bn;
            layer.sync(enc);
            draft_ms += 0.55;
        }
        if (!cfg.use_cost_prune) k.lbf11.treeFinalize(enc, sc.ref("mtp_tree_state"), base_ba);
        enc.end();
        try runCb(cb);
    }

    if (cfg.chain_only) {
        return selectChain(st_full.cands[0..@min(st_hdr.ncands, 160)], cfg.max_depth);
    }
    if (cfg.use_cost_prune) {
        return selectOptimalTree(st_full, max_nodes, cfg.cal, draft_ms, model.c.hidden >= 4096, model.has_exl3);
    }
    var res = TreeOut{ .count = @min(st_hdr.out_count, 15), .levels = st_hdr.levels_used };
    for (0..res.count) |i| {
        res.tokens[i] = st_hdr.out_tokens[i];
        res.parents[i] = st_hdr.out_parents[i];
    }
    return res;
}

/// Select dynamic tree settings for lone rounds or linear chain settings for shared rounds.
pub fn draftPlan(depth: u32, room: u32, multi_stream: bool) TreeCfg {
    if (multi_stream) {
        const want: u32 = if (depth == 0 or room == 0) 0 else @min(@min(depth, 4), room);
        return .{ .max_nodes = if (want == 0) 0 else 15, .max_depth = @intCast(@min(want, 4)), .beam_w0 = 1, .beam_w = 1, .stop_thresh = 0.0, .node_prune = 0.0, .cb1_levels = 4, .use_cost_prune = false, .chain_only = true };
    }
    const want: u32 = if (depth == 0 or room == 0) 0 else @min(@as(u32, 15), room);
    return .{ .max_nodes = @min(want, 15), .max_depth = @intCast(@min(@as(u32, 7), @max(room, 1))) };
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
        // Full 15-node Tree-MTP for lone rounds; cap at <=1 held tree across slots for exact shared transitions.
        var other_tree = false;
        for (m.slots, 0..) |sl, si| if (si != slot and sl.stream != null and sl.held_is_tree) {
            other_tree = true;
            break;
        };
        const shared = (requests.len > 1) or other_tree;
        const is_large = (m.graph.c.hidden >= 4096);
        var cfg = draftPlan(r.depth, room, shared);
        if (!shared and is_large) {
            cfg.cb1_levels = 2;
            cfg.d1_bn = 2;
            cfg.cb2_thresh = 0.18;
            cfg.cb3_thresh = 0.30;
            if (m.graph.model.has_exl3) cfg.d0_vocab = 65536;
            cfg.deep_vocab = if (m.graph.model.has_exl3) 32768 else 65536;
        }

        const pc: ?PendingCommit = if (m.pending_commit) |c0| blk: {
            if (c0.slot == slot) {
                m.pending_commit = null;
                break :blk c0;
            }
            try m.flushPendingCommit();
            break :blk null;
        } else null;
        rec.high = @max(rec.high, @min(m.state.limits.max_ctx, mtp_start + sync_rows + window));
        const out = try growDynamicTree(&m.graph.model, m.k, &m.state, &m.scratch, m.queue, slot, sync_rows, mtp_start, cfg, pc);
        rec.mtp_pos = mtp_start + sync_rows;
        rec.held_count = out.count;
        rec.held_is_tree = !shared and prefill_mod.isTreeParents(out.parents[0..out.count]);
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
    const slot = try m.find(w.stream);
    const pc: ?PendingCommit = if (m.pending_commit) |c0| blk: {
        if (c0.slot == slot) {
            m.pending_commit = null;
            break :blk c0;
        }
        try m.flushPendingCommit();
        break :blk null;
    } else null;
    try prefill_mod.flushKept(m, slot);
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
    rec.high = @max(rec.high, m.state.streams[slot].pos + @as(u32, @intCast(rows)));

    var toks: [window]u32 = undefined;
    toks[0] = w.pending;
    if (w.held > 0) @memcpy(toks[1 .. 1 + w.held], rec.held[0..w.held]);
    if (w.tokens.len > 0) @memcpy(toks[1 + w.held .. rows], w.tokens);
    for (toks[0..rows]) |id| if (id >= m.graph.c.vocab) return error.NemochonkTokenOutOfRange;

    try m.scratch.loadTree(&m.state, slot, toks[0..rows], parents);
    const vocab: u32 = m.graph.c.vocab;
    const is_greedy = draw32.isGreedy(w.stream.sampling);
    const gpu_gumbel = !is_greedy and w.masks.len == 0 and o.rows.len == 0 and m.graph.model.head.lm_head.lbf11 != null and draw32.canFusedGumbel(w.stream.sampling.?);
    const argmax_only = (is_greedy or gpu_gumbel) and w.masks.len == 0 and o.rows.len == 0;
    const sa = if (gpu_gumbel) draw32.fusedGumbelArgs(w.stream.sampling.?, w.positions[0..rows]) else kernels.Lbf11SampleArgs{};
    const gpu_draw = !argmax_only and draw32.canGpuDrawWindows(&.{w}, &.{o});
    const plan: ?draw32.Plan = if (gpu_draw)
        draw32.Plan.initWindows(&.{w}, vocab, m.scratch.grammar_bits.slice(u32, rows * draw32.maskWords(vocab)))
    else
        null;
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        if (pc) |c0| {
            forward.encodeTreeCommit(&m.graph.model, m.k, &m.state, &m.scratch, enc, c0.slot, c0.prefix_len, c0.accepted_node, c0.n_accept);
            layer.sync(enc);
        }
        forward.encodeTarget(&m.graph.model, m.k, &m.state, &m.scratch, enc, .{
            .logits_rows = @intCast(rows),
            .logits_only_argmax = argmax_only,
            .sample_args = sa,
            .skip_argmax = gpu_draw,
            .taps = m.tapCtx(),
        });
        if (plan) |*p| {
            draw32.encodeMaskAndDraw(
                m.k,
                enc,
                m.scratch.ref("logits"),
                m.scratch.ref("grammar_bits"),
                m.scratch.ref("argmax_part"),
                m.scratch.ref("tokens"),
                p,
                vocab,
            );
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.NemochonkGpuFailed;
        }
    }
    if (m.taps) |*ts| ts.recordVerify(slot, 0, m.state.streams[slot].pos, @intCast(rows));

    const H: usize = m.graph.c.hidden;
    const all_toks = m.scratch.tokens.slice(u32, rows);
    const all_hf = m.scratch.h_final.slice(u8, rows * H * 2);
    if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
    if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
    if (argmax_only or gpu_draw) {
        @memcpy(o.sampled, all_toks);
    } else {
        const all_logits = m.scratch.logits.slice(f32, rows * vocab);
        const words = draw32.maskWords(vocab);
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
    rec.held_is_tree = false;
    rec.tree_verified = true;
}
