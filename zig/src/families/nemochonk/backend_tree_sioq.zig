//! SiOQ v0.9.8 linear MTP-3 fallback helper for NemoChonk Metal backend_tree.
const mtl = @import("metal");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;
const forward = @import("forward.zig");
const layer = @import("layer.zig");
const sioq_k = @import("sioq.zig");

pub const sioq_max_drafts: u32 = 3;

pub fn encodeShortlistTop6(
    k: *const kernels.Kernels,
    sc: *const Scratch,
    enc: mtl.ComputeEncoder,
    h_ref: kernels.Ref,
    draft_head: kernels.DenseWeight,
    bn: u32,
    H: u32,
    v_short: u32,
) void {
    if (draft_head.sioq) |mat| {
        const sq_sc = &(sc.sioq_sc orelse @panic("nemochonk: SIOQ scratch not initialized"));
        sioq_k.encodeShortlistTop6(&k.sioq, sq_sc, k.lbf11.shortlist_top6_reduce, enc, h_ref, mat, sc.ref("logits"), sc.ref("short_vals"), sc.ref("short_ids"), sc.ref("short_lse"), sc.ref("short_out_ids"), sc.ref("short_out_probs"), bn, H, v_short);
    } else {
        k.shortlistTop6(enc, h_ref, draft_head, sc.ref("short_vals"), sc.ref("short_ids"), sc.ref("short_lse"), sc.ref("short_out_ids"), sc.ref("short_out_probs"), bn, H, v_short);
    }
}

pub fn applyDraftPlanOverrides(cfg: anytype, shared: bool, is_large: bool, is_sioq_head: bool) void {
    if (!shared and is_large) {
        cfg.cb1_levels = 2;
        cfg.d1_bn = 2;
        cfg.cb2_thresh = 0.18;
        cfg.cb3_thresh = 0.30;
        cfg.deep_vocab = 65536;
    } else if (!shared and is_sioq_head) {
        cfg.cb1_levels = 2;
        cfg.d1_bn = 2;
        cfg.cb2_thresh = 0.35;
        cfg.cb3_thresh = 0.40;
        cfg.d0_vocab = 32768;
        cfg.deep_vocab = 16384;
        cfg.cal = 1.00;
    }
}

/// Throughput-optimal CPU tree selection; any prefix of (cum_p desc, depth asc) is parent-closed.
pub fn selectOptimalTree(comptime TreeOut: type, st: anytype, max_nodes: u32, cal: f32, t_draft_ms: f32, v_table: *const [17]f32) TreeOut {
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
        const tps = (1.0 + ev) / (t_draft_ms + v_table[m + 1]);
        if (tps > best_tps) {
            best_tps = tps;
            best_m = m;
        }
    }
    var ch: [16]u32 = undefined;
    for (0..best_m) |i| ch[i] = ord[i];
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

pub fn usesLinearMtp(is_sioq: bool, sioq_tree_mtp: bool) bool {
    return is_sioq and !sioq_tree_mtp;
}

pub fn sioqDraftDepth(req_depth: u32, room: u32) u32 {
    return @min(@min(req_depth, room), sioq_max_drafts);
}

fn runCb(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.NemochonkGpuFailed;
}

pub fn growSioqLinearChain(
    comptime TreeOut: type,
    comptime PendingCommit: type,
    model: *const weights.Model,
    k: *const kernels.Kernels,
    state: *const State,
    sc: *Scratch,
    queue: mtl.Queue,
    slot: u32,
    sync_rows: u32,
    mtp_start: u32,
    n_draft: u32,
    pending_commit: ?PendingCommit,
) !TreeOut {
    const H: usize = model.c.hidden;
    const row_sz = @sizeOf(kernels.DsaRow);
    const extra_steps: u32 = if (n_draft > 1) n_draft - 1 else 0;
    if (sync_rows == 0 or sync_rows + extra_steps > sc.rows_max + 8) return error.NemochonkDraftArgs;

    const mr = sc.mtp_mrows.slice(kernels.DsaRow, sync_rows + extra_steps);
    for (0..sync_rows) |j| mr[j] = .{ .slot = slot, .pos = mtp_start + @as(u32, @intCast(j)) };
    for (0..extra_steps) |j| mr[sync_rows + j] = .{ .slot = slot, .pos = mtp_start + sync_rows + @as(u32, @intCast(j)) };

    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        if (pending_commit) |pc| {
            forward.encodeTreeCommit(model, k, state, sc, enc, pc.slot, pc.prefix_len, pc.accepted_node, pc.n_accept);
            layer.sync(enc);
        }
        const tok0_dst: ?kernels.Ref = if (n_draft > 0) sc.ref("mtp_draft_ids") else null;
        forward.encodeMtpEx(model, k, state, sc, enc, sc.ref("mtp_sync_ids"), sc.ref("h_final"), sc.ref("mtp_mrows"), sc.ref("mtp_h_out"), tok0_dst, sync_rows, mtp_start + sync_rows - 1);
        var step: u32 = 1;
        while (step < n_draft) : (step += 1) {
            layer.sync(enc);
            const h_in = if (step == 1)
                sc.ref("mtp_h_out").at(@as(usize, sync_rows - 1) * H * 2)
            else if ((step & 1) == 0)
                sc.ref("mtp_h_b")
            else
                sc.ref("mtp_h_out");
            const h_out = if ((step & 1) == 1) sc.ref("mtp_h_b") else sc.ref("mtp_h_out");
            const pos_step = mtp_start + sync_rows + (step - 1);
            forward.encodeMtpEx(model, k, state, sc, enc, sc.ref("mtp_draft_ids").at(@as(usize, step - 1) * 4), h_in, sc.ref("mtp_mrows").at(@as(usize, sync_rows + step - 1) * row_sz), h_out, sc.ref("mtp_draft_ids").at(@as(usize, step) * 4), 1, pos_step);
        }
        enc.end();
        try runCb(cb);
    }

    var res = TreeOut{ .count = n_draft, .levels = n_draft };
    if (n_draft > 0) {
        const toks = sc.mtp_draft_ids.slice(u32, n_draft);
        for (0..n_draft) |i| {
            res.tokens[i] = toks[i];
            res.parents[i] = @as(i32, @intCast(i)) - 1;
        }
    }
    return res;
}
