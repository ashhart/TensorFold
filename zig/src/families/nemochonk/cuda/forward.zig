// The target pass's options, exact BF16 MTP forward pass, fused MTP+verify, and CUDA Graph replay cache.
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
    sample_screen: bool = false,
    taps: ?taps_mod.TapCtx = null,
    adaptive_topk: bool = false,
    tp: tp_mod.TpGroup = .{},
    vis: vis_k.ScatterOpts = .{},
};

pub const encodeTarget = @import("target_round.zig").encodeTarget;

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
    if (sc.concurrent_moe and rows >= 1 and (rows > 16 or tp.allowsGraphMoeOverlap())) {
        try sc.ev_fork.record(s);
        try sc.s_moe.wait(sc.ev_fork);
        try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
        if (mtp.moe.exl3_moe != null and tp.active()) {
            try layer.runMoeRoutedExl3Local(x, sc.s_moe, &mtp.moe, rows, null);
            try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
            try layer.runMoeSharedLocal(x, s, &mtp.moe, rows);
            try sc.ev_join.record(sc.s_moe);
            try s.wait(sc.ev_join);
            try tp.allReducePairedBf16F32(
                k,
                s,
                sc.ref("s_out"),
                rows * H,
                sc.ref("lat_sum"),
                rows * c.latent,
                sc.ref("tp_send"),
                sc.tp_send_bytes,
                sc.ref("tp_recv"),
                sc.tp_recv_bytes,
            );
            try layer.runMoeRoutedExl3Finish(x, s, &mtp.moe, rows);
        } else {
            try layer.runMoeRouted(x, sc.s_moe, &mtp.moe, rows, null);
            try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
            try layer.runMoeShared(x, s, &mtp.moe, rows);
            try sc.ev_join.record(sc.s_moe);
            try s.wait(sc.ev_join);
        }
    } else {
        try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
        try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
        try layer.runMoe(x, s, &mtp.moe, rows, null);
    }
    try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("f_out"), sc.ref("s_out"), mtp.final_norm, out_h_ref, wide_args);

    if (out_tok_ref) |tok_dst| {
        const last_h = out_h_ref.at(@as(usize, rows - 1) * H * 2);
        // Prefer exact LBF11 UTF-8 shortlist head; vocab-shard across TP ranks (bit-exact, 2x less DRAM).
        if (sc.draft_vocab > 0 and m.head.draft_lm_head != null and m.head.draft_lut != null and sc.draft_vocab <= m.head.draft_lm_head.?.rows()) {
            const dv = sc.draft_vocab;
            var done = false;
            if (tp.active() and (dv % tp.world) == 0) {
                const dv_loc = dv / tp.world;
                const row0 = tp.rank * dv_loc;
                const dh_loc = m.head.draft_lm_head.?.sliceRows(row0, dv_loc);
                const lut_loc = m.head.draft_lut.?.at(@as(usize, row0) * 4);
                const da_loc = kernels.DenseArgs{ .K = H, .N = dv_loc, .rows = 1, .x_stride = H, .y_stride = dv_loc };
                if (try dense_ops.lmheadArgmaxLocalPairs(k, s, last_h, dh_loc, 0, lut_loc, sc.ref("argmax_part"), sc.ref("lmh_local_pairs"), da_loc)) {
                    try tp.allGatherArgmaxPairs(k, s, sc.ref("lmh_local_pairs"), sc.ref("tp_recv"), tok_dst, 1);
                    done = true;
                }
            }
            if (!done) {
                const dh = m.head.draft_lm_head.?.sliceRows(0, dv);
                const da = kernels.DenseArgs{ .K = H, .N = dh.rows(), .rows = 1, .x_stride = H, .y_stride = dh.rows() };
                _ = try k.lmheadArgmaxR1(s, last_h, dh, null, m.head.draft_lut, sc.ref("argmax_part"), tok_dst, da);
            }
        } else if (m.head.lm_head_sharded and tp.active()) {
            const v_loc = m.head.vocab_local;
            if (v_loc == 0 or @as(u64, v_loc) * tp.world != c.vocab) return error.UnsupportedTpGeometry;
            const w_loc = if (tp.rank == 0) m.head.lm_head_lo else m.head.lm_head_hi;
            const da_loc = kernels.DenseArgs{ .K = H, .N = v_loc, .rows = 1, .x_stride = H, .y_stride = v_loc };
            if (try dense_ops.lmheadArgmaxLocalPairs(k, s, last_h, w_loc, m.head.vocab_off, null, sc.ref("argmax_part"), sc.ref("lmh_local_pairs"), da_loc)) {
                try tp.allGatherArgmaxPairs(k, s, sc.ref("lmh_local_pairs"), sc.ref("tp_recv"), tok_dst, 1);
            } else {
                try k.dense(s, last_h, w_loc, sc.ref("tp_recv"), true, da_loc);
                try tp.allGatherLogits(k, s, sc.ref("tp_recv"), sc.ref("tp_recv"), sc.ref("logits"), 1, v_loc, c.vocab);
                try k.argmaxF32(s, sc.ref("logits"), sc.ref("argmax_part"), tok_dst, 1, c.vocab);
            }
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
