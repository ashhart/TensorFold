// Full target forward pass, exact BF16 MTP forward pass, fused MTP+verify, and CUDA Graph replay cache.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const dense_ops = @import("kernels_dense.zig").Ops;
const tp_k = @import("kernels_tp.zig");
const tp_mod = @import("tp.zig");
const layer = @import("layer.zig");
const taps_mod = @import("taps.zig");
const vis_k = @import("vision_kernels.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;

const Stream = cuda.Stream;
const Ref = kernels.Ref;

pub const ForwardOpts = struct {
    logits_rows: u32 = 1,
    stop_after_block: ?u32 = null,
    argmax_only: bool = false,
    taps: ?taps_mod.TapCtx = null,
    adaptive_topk: bool = false,
    tp: tp_mod.TpGroup = .{},
    vis: vis_k.ScatterOpts = .{},
};

pub fn encodeTarget(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    opts: ForwardOpts,
) !void {
    const c = &m.c;
    const H = c.hidden;
    const rows = sc.rows;
    const tp = opts.tp;
    const x = layer.Ctx{ .c = c, .m = m, .k = k, .st = st, .sc = sc, .tp = tp, .adaptive_topk = opts.adaptive_topk };
    const wide_args = kernels.WideArgs{ .D = H, .rows = rows, .eps = c.norm_eps, .max_forget = c.max_forget };
    const zero3 = [3]f32{ 0, 0, 0 };

    if (m.head.emb_sharded and tp.active()) {
        const v_lo: u32 = if (tp.rank == 0) 0 else m.head.vocab_half;
        const v_hi: u32 = if (tp.rank == 0) m.head.vocab_half else c.vocab;
        const tbl = if (tp.rank == 0) m.head.tok_emb_lo else m.head.tok_emb_hi;
        try tp_k.Ops.embedShard(&k.tp, s, sc.ref("ids"), tbl, sc.ref("x_mixer"), rows, H, v_lo, v_hi);
        try tp.allReduceBf16(k, s, sc.ref("x_mixer"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
        try tp_k.Ops.replicateWide(&k.tp, s, sc.ref("x_mixer"), sc.ref("streams"), rows, H);
    } else {
        try k.embedWide(s, sc.ref("ids"), m.head.tok_emb_lo, m.head.tok_emb_hi, sc.ref("streams"), rows, H, m.head.vocab_half);
    }
    if (opts.vis.emb) |vemb| {
        _ = try k.vis.scatterSpans(s, vemb, sc.ref("streams"), opts.vis.spans, opts.vis.chunk_start, rows, H);
    }

    const b0 = &m.blocks[0];
    const b0_has_sc = (b0.ffn == .moe);
    const b0_snw: ?Ref = if (b0_has_sc) b0.ffn.moe.shortcut_norm else null;
    try k.wideReadNormFast(s, sc.ref("streams"), b0.attn_norm, sc.ref("x_mixer"), b0_snw, if (b0_has_sc) sc.ref("x_shortcut") else null, .{
        .D = H,
        .rows = rows,
        .eps = c.norm_eps,
        .flags = if (b0_has_sc) 2 else 0,
        .f1 = b0.attn_conn.rd,
        .f2 = if (b0_has_sc) b0.ffn.moe.shortcut_rd else zero3,
    });

    const last_block: u32 = opts.stop_after_block orelse (c.num_blocks - 1);

    for (0..last_block + 1) |bi_usize| {
        const bi: u32 = @intCast(bi_usize);
        const blk = &m.blocks[bi];

        // Prefill overlap: launch compute-bound Mixer on `s` first, then DRAM-bound routed MoE on `s_moe`.
        const overlap_moe = sc.concurrent_moe and (rows >= 17) and (blk.ffn == .moe);
        if (overlap_moe) {
            try sc.ev_fork.record(s);
            try sc.s_moe.wait(sc.ev_fork);
        }

        switch (blk.mixer) {
            .gdp => |*g| try layer.runGdp(x, s, blk.spec.gdp_idx, g),
            .dsa => |*d| {
                const arena = st.dsa[blk.spec.dsa_idx];
                try layer.runDsa(x, s, d, arena.kv, arena.ix, sc.ref("mrows"), rows, sc.max_pos, blk.spec.use_sparse);
            },
        }

        if (overlap_moe) {
            try layer.runMoeRouted(x, sc.s_moe, &blk.ffn.moe, rows, bi);
        }

        var last_conn = blk.attn_conn;
        var last_upd = sc.ref("m_out");
        var last_extra: ?Ref = null;

        if (blk.ffn != .none) {
            const fc = blk.ffn_conn.?;
            const fn_w = blk.ffn_norm.?;
            try k.wideWriteReadFast(s, sc.ref("streams"), sc.ref("m_out"), null, fn_w, sc.ref("x_ffn"), null, null, .{
                .D = H,
                .rows = rows,
                .eps = c.norm_eps,
                .flags = 0,
                .ww = blk.attn_conn.ww,
                .rt = blk.attn_conn.rt,
                .f1 = fc.rd,
            });
            switch (blk.ffn) {
                .dense => |*df| {
                    try layer.runDenseFfn(x, s, df, rows);
                    last_upd = sc.ref("f_out");
                    last_extra = null;
                },
                .moe => |*moe| {
                    if (overlap_moe) {
                        try layer.runMoeShared(x, s, moe, rows);
                        try sc.ev_join.record(sc.s_moe);
                        try s.wait(sc.ev_join);
                    } else {
                        try layer.runMoe(x, s, moe, rows, bi);
                    }
                    last_upd = sc.ref("f_out");
                    last_extra = sc.ref("s_out");
                },
                .none => unreachable,
            }
            last_conn = fc;
        }

        const extra_flag: u32 = if (last_extra != null) 1 else 0;
        if (bi < last_block) {
            const nxt = &m.blocks[bi + 1];
            const nxt_has_sc = (nxt.ffn == .moe);
            const nxt_snw: ?Ref = if (nxt_has_sc) nxt.ffn.moe.shortcut_norm else null;
            try k.wideWriteReadFast(s, sc.ref("streams"), last_upd, last_extra, nxt.attn_norm, sc.ref("x_mixer"), nxt_snw, if (nxt_has_sc) sc.ref("x_shortcut") else null, .{
                .D = H,
                .rows = rows,
                .eps = c.norm_eps,
                .flags = extra_flag | (if (nxt_has_sc) @as(u32, 2) else 0),
                .ww = last_conn.ww,
                .rt = last_conn.rt,
                .f1 = nxt.attn_conn.rd,
                .f2 = if (nxt_has_sc) nxt.ffn.moe.shortcut_rd else zero3,
            });
            if (opts.taps) |tc| if (tc.plan.slotOf(bi)) |slot_at| {
                try taps_mod.encodeTap(tc, s, sc.ref("x_mixer"), rows, H, slot_at);
            };
        } else if (opts.stop_after_block != null) {
            try k.wideWrite(s, sc.ref("streams"), last_upd, last_extra, last_conn.write_logit, last_conn.ret_logit, wide_args);
            return;
        } else {
            try k.wideWriteReadFast(s, sc.ref("streams"), last_upd, last_extra, m.head.norm, sc.ref("h_final"), null, null, .{
                .D = H,
                .rows = rows,
                .eps = c.norm_eps,
                .flags = extra_flag,
                .ww = last_conn.ww,
                .rt = last_conn.rt,
                .f1 = m.head.read_sc,
            });
            if (opts.taps) |tc| if (tc.plan.slotOf(bi)) |slot_at| {
                try taps_mod.encodeTap(tc, s, sc.ref("h_final"), rows, H, slot_at);
            };
        }
    }

    const lr = @min(opts.logits_rows, @min(rows, sc.logits_rows_max));
    if (lr > 0) {
        const row0 = rows - lr;
        const h_ref = sc.ref("h_final").at(@as(usize, row0) * H * 2);
        if (m.head.lm_head_sharded and tp.active()) {
            const w_loc = if (tp.rank == 0) m.head.lm_head_lo else m.head.lm_head_hi;
            const v_loc = m.head.vocab_local;
            if (v_loc == 0 or @as(u64, v_loc) * tp.world != c.vocab) return error.UnsupportedTpGeometry;
            const da_loc = kernels.DenseArgs{ .K = H, .N = v_loc, .rows = lr, .x_stride = H, .y_stride = v_loc };
            const fused_done = if (opts.argmax_only)
                try dense_ops.lmheadArgmaxLocalPairs(k, s, h_ref, w_loc, m.head.vocab_off, sc.ref("argmax_part"), sc.ref("lmh_local_pairs"), da_loc)
            else
                false;
            if (fused_done) {
                try tp.allGatherArgmaxPairs(k, s, sc.ref("lmh_local_pairs"), sc.ref("tp_recv"), sc.ref("tokens"), lr);
            } else {
                const local_out = if (lr == 1) sc.ref("tp_recv") else sc.ref("logits");
                try k.dense(s, h_ref, w_loc, local_out, true, da_loc);
                try tp.allGatherLogits(k, s, local_out, sc.ref("tp_recv"), sc.ref("logits"), lr, v_loc, c.vocab);
                try k.argmaxF32(s, sc.ref("logits"), sc.ref("argmax_part"), sc.ref("tokens"), lr, c.vocab);
            }
        } else {
            const da = kernels.DenseArgs{ .K = H, .N = c.vocab, .rows = lr, .x_stride = H, .y_stride = c.vocab };
            const fused_done = if (opts.argmax_only) blk: {
                if (lr == 1) break :blk try k.lmheadArgmaxR1(s, h_ref, m.head.lm_head_lo, m.head.lm_head_hi, null, sc.ref("argmax_part"), sc.ref("tokens"), da);
                if (lr <= 16) break :blk try k.lmheadArgmaxMr(s, h_ref, m.head.lm_head_lo, m.head.lm_head_hi, null, sc.ref("argmax_part"), sc.ref("tokens"), da);
                break :blk false;
            } else false;
            if (!fused_done) {
                const da_lo = kernels.DenseArgs{ .K = H, .N = m.head.lm_head_lo.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
                const da_hi = kernels.DenseArgs{ .K = H, .N = m.head.lm_head_hi.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
                try k.dense(s, h_ref, m.head.lm_head_lo, sc.ref("logits"), true, da_lo);
                if (m.head.lm_head_hi.rows() > 0) {
                    try k.dense(s, h_ref, m.head.lm_head_hi, sc.ref("logits").at(@as(usize, m.head.lm_head_lo.rows()) * 4), true, da_hi);
                }
                try k.argmaxF32(s, sc.ref("logits"), sc.ref("argmax_part"), sc.ref("tokens"), lr, c.vocab);
            }
        }
    }
}

pub fn encodeMtpEx(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    ids_ref: Ref,
    h_in_ref: Ref,
    mrows_ref: Ref,
    out_h_ref: Ref,
    out_tok_ref: ?Ref,
    rows: u32,
    max_pos: u32,
    tp: tp_mod.TpGroup,
) !void {
    const c = &m.c;
    const H = c.hidden;
    const mtp = &m.mtp.?;
    const x = layer.Ctx{ .c = c, .m = m, .k = k, .st = st, .sc = sc, .tp = tp };
    const norm_args = kernels.NormArgs{ .D = H, .x_stride = H, .y_stride = H, .eps = c.norm_eps };
    const wide_args = kernels.WideArgs{ .D = H, .rows = rows, .eps = c.norm_eps, .max_forget = 0.0 };

    if (m.head.emb_sharded and tp.active()) {
        const v_lo: u32 = if (tp.rank == 0) 0 else m.head.vocab_half;
        const v_hi: u32 = if (tp.rank == 0) m.head.vocab_half else c.vocab;
        const tbl = if (tp.rank == 0) m.head.tok_emb_lo else m.head.tok_emb_hi;
        try tp_k.Ops.embedShard(&k.tp, s, ids_ref, tbl, sc.ref("x_mixer"), rows, H, v_lo, v_hi);
        try tp.allReduceBf16(k, s, sc.ref("x_mixer"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
        try tp_k.Ops.mtpPrepEmb(&k.tp, s, sc.ref("x_mixer"), h_in_ref, mtp.norm_e, mtp.norm_h, sc.ref("mtp_cat"), rows, norm_args);
    } else {
        try k.mtpPrep(s, ids_ref, m.head.tok_emb_lo, m.head.tok_emb_hi, h_in_ref, mtp.norm_e, mtp.norm_h, sc.ref("mtp_cat"), rows, norm_args, m.head.vocab_half);
    }
    try k.denseMat(s, sc.ref("mtp_cat"), mtp.linear, sc.ref("mtp_res"), sc.ref("lbf11_tmp_a"), false, .{
        .K = 2 * H,
        .N = H,
        .rows = rows,
        .x_stride = 2 * H,
        .y_stride = H,
    });

    try k.dualRmsNorm(s, sc.ref("mtp_res"), mtp.attn_norm, sc.ref("x_mixer"), mtp.moe.shortcut_norm, sc.ref("x_shortcut"), rows, norm_args);

    const arena = st.mtp_dsa.?;
    if (sc.concurrent_moe and rows >= 17) {
        try sc.ev_fork.record(s);
        try sc.s_moe.wait(sc.ev_fork);
        try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
        try layer.runMoeRouted(x, sc.s_moe, &mtp.moe, rows, null);
        try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
        try layer.runMoeShared(x, s, &mtp.moe, rows);
        try sc.ev_join.record(sc.s_moe);
        try s.wait(sc.ev_join);
    } else {
        try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
        try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
        try layer.runMoe(x, s, &mtp.moe, rows, null);
    }
    try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("f_out"), sc.ref("s_out"), mtp.final_norm, out_h_ref, wide_args);

    if (out_tok_ref) |tok_dst| {
        const last_h = out_h_ref.at(@as(usize, rows - 1) * H * 2);
        // Prefer exact LBF11 UTF-8 shortlist head (100% bit-exact target verify).
        if (sc.draft_vocab > 0 and m.head.draft_lm_head != null and m.head.draft_lut != null and sc.draft_vocab <= m.head.draft_lm_head.?.rows()) {
            const dh = m.head.draft_lm_head.?.sliceRows(0, sc.draft_vocab);
            const da = kernels.DenseArgs{ .K = H, .N = dh.rows(), .rows = 1, .x_stride = H, .y_stride = dh.rows() };
            _ = try k.lmheadArgmaxR1(s, last_h, dh, null, m.head.draft_lut, sc.ref("argmax_part"), tok_dst, da);
        } else {
            const lo_n = m.head.lm_head_lo.rows();
            const draft_n: u32 = if (sc.draft_vocab > 0 and sc.draft_vocab <= lo_n) sc.draft_vocab else c.vocab;
            const da = kernels.DenseArgs{ .K = H, .N = draft_n, .rows = 1, .x_stride = H, .y_stride = draft_n };
            const w_hi: ?kernels.DenseWeight = if (draft_n <= lo_n) null else m.head.lm_head_hi;
            if (!try k.lmheadArgmaxR1(s, last_h, m.head.lm_head_lo, w_hi, null, sc.ref("argmax_part"), tok_dst, da)) {
                if (w_hi) |wh| {
                    try k.dense(s, last_h, m.head.lm_head_lo, sc.ref("logits"), true, .{ .K = H, .N = lo_n, .rows = 1, .x_stride = H, .y_stride = draft_n });
                    try k.dense(s, last_h, wh, sc.ref("logits").at(@as(usize, lo_n) * 4), true, .{ .K = H, .N = wh.rows(), .rows = 1, .x_stride = H, .y_stride = draft_n });
                } else {
                    try k.dense(s, last_h, m.head.lm_head_lo, sc.ref("logits"), true, da);
                }
                try k.argmaxF32(s, sc.ref("logits"), sc.ref("argmax_part"), tok_dst, 1, draft_n);
            }
        }
    }
}

pub fn encodeFusedMtpVerifyEx(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    sync_rows: u32,
    draft_depth: u32,
    mtp_pos: u32,
    tp: tp_mod.TpGroup,
) !void {
    const H: usize = m.c.hidden;
    const row_sz = @sizeOf(kernels.DsaRow);
    var cur_h = sc.ref("mtp_h_out");
    var mrow_idx: usize = 0;

    if (sync_rows > 0) {
        try encodeMtpEx(
            m,
            k,
            st,
            sc,
            s,
            sc.ref("mtp_sync_ids"),
            sc.ref("h_final"),
            sc.ref("mtp_mrows"),
            sc.ref("mtp_h_out"),
            sc.ref("ids").at(4),
            sync_rows,
            mtp_pos + sync_rows - 1,
            tp,
        );
        cur_h = sc.ref("mtp_h_out").at(@as(usize, sync_rows - 1) * H * 2);
        mrow_idx = sync_rows;
    }

    var ping: bool = true;
    var step_i: u32 = 1;
    while (step_i < draft_depth) : (step_i += 1) {
        const out_h = if (ping) sc.ref("mtp_h_b") else sc.ref("mtp_h_out");
        ping = !ping;
        const d_pos = mtp_pos + sync_rows + (step_i - 1);
        try encodeMtpEx(
            m,
            k,
            st,
            sc,
            s,
            sc.ref("ids").at(@as(usize, step_i) * 4),
            cur_h,
            sc.ref("mtp_mrows").at(mrow_idx * row_sz),
            out_h,
            sc.ref("ids").at(@as(usize, step_i + 1) * 4),
            1,
            d_pos,
            tp,
        );
        cur_h = out_h;
        mrow_idx += 1;
    }

    try encodeTarget(m, k, st, sc, s, .{ .logits_rows = draft_depth + 1, .argmax_only = true, .tp = tp });
}

pub fn encodeMtpTop4(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    rows: u32,
    max_pos: u32,
    absorb_h_final: bool,
    tp: tp_mod.TpGroup,
) !void {
    const H: usize = m.c.hidden;
    const h_in = if (absorb_h_final) sc.ref("h_final") else sc.ref("mtp_h_in");
    try encodeMtpEx(
        m,
        k,
        st,
        sc,
        s,
        sc.ref("mtp_sync_ids"),
        h_in,
        sc.ref("mtp_mrows"),
        sc.ref("mtp_h_out"),
        null,
        rows,
        max_pos,
        tp,
    );
    const dh_full = m.head.draft_lm_head.?;
    const dv: u32 = if (sc.draft_vocab > 0 and sc.draft_vocab <= dh_full.rows()) sc.draft_vocab else dh_full.rows();
    const dh = dh_full.sliceRows(0, dv);
    const score_rows: u32 = if (absorb_h_final) 1 else rows;
    const score_h = if (absorb_h_final) sc.ref("mtp_h_out").at(@as(usize, rows - 1) * H * 2) else sc.ref("mtp_h_out");
    try k.dense(s, score_h, dh, sc.ref("logits"), true, .{
        .K = @intCast(H),
        .N = dv,
        .rows = score_rows,
        .x_stride = @intCast(H),
        .y_stride = dv,
    });
    try k.draftTop4Softmax(s, sc.ref("logits"), m.head.draft_lut, sc.ref("draft_top4"), score_rows, dv, dv);
}

// CUDA Graph replay cache for zero-overhead decode, verify, draft, tree top-4, and fused MTP+verify.
const forward_graphs = @import("forward_graphs.zig");
pub const GraphKey = forward_graphs.GraphKey;
pub const GraphCache = forward_graphs.GraphCache;
