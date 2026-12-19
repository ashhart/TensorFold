//! Full target model forward pass, MTP 1-layer forward pass, and fused single-CB MTP+verify for NemoChonk.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const layer = @import("layer.zig");
const layer_tree = @import("layer_tree.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;
const vision = @import("vision.zig");

const Ref = kernels.Ref;
const sync = layer.sync;

pub const draft_vocab: u32 = 32768;

pub const ForwardOpts = struct {
    logits_only_argmax: bool = false,
    sample_args: kernels.Lbf11SampleArgs = .{},
    /// Compute FP32 logits for the last `logits_rows` rows (0 = skip lm_head, e.g. intermediate prefill chunk).
    logits_rows: u32 = 1,
    /// Optional early stop after block index (inclusive) for layer-by-layer parity verification.
    stop_after_block: ?u32 = null,
    /// Optional Pixtral vision embeddings and spans for prefill token scattering.
    vis_emb: ?mtl.Buffer = null,
    vis_spans: []const vision.VisSpan = &.{},
    chunk_start: u32 = 0,
};

fn argmaxF32Sync(
    k: *const kernels.Kernels,
    e: mtl.ComputeEncoder,
    logits: Ref,
    parts: Ref,
    out: Ref,
    rows: u32,
    V: u32,
) void {
    e.setPipeline(k.argmax_f32_part);
    e.setBuffer(logits.buf, logits.off, 0);
    e.setBuffer(parts.buf, parts.off, 1);
    e.setValue(V, 2);
    e.dispatchGroups(mtl.Size.of(128, rows, 1), mtl.Size.of(256, 1, 1));
    sync(e);

    e.setPipeline(k.argmax_f32_join);
    e.setBuffer(parts.buf, parts.off, 0);
    e.setBuffer(out.buf, out.off, 1);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
}

/// Encode the entire 40-block target forward pass (with fused cross-block wide residual write+read AND concurrent
pub fn encodeTarget(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    opts: ForwardOpts,
) void {
    const c = &m.c;
    const H = c.hidden;
    const rows = sc.rows;
    const x = layer.Ctx{ .c = c, .k = k, .st = st, .sc = sc };
    const wide_args = kernels.WideArgs{ .D = H, .rows = rows, .eps = c.norm_eps, .max_forget = c.max_forget };
    const is_concurrent = (e.dispatchType() == .concurrent);

    // 1. Token embeddings -> 3 wide residual streams (+ optional Pixtral vision scatter).
    k.embedWide(e, sc.ref("ids"), m.head.tok_emb, sc.ref("streams"), rows, H);
    sync(e);
    if (opts.vis_emb) |vemb| if (opts.vis_spans.len > 0) {
        if (vision.scatterSpans(k, e, vemb, sc.ref("streams"), opts.vis_spans, opts.chunk_start, rows, H)) sync(e);
    };

    // 2. Initial wide read for block 0 (mixer + optional shortcut).
    const b0 = &m.blocks[0];
    const b0_srl: ?Ref = if (b0.ffn == .moe) b0.ffn.moe.shortcut_read_logit else null;
    const b0_snw: ?Ref = if (b0.ffn == .moe) b0.ffn.moe.shortcut_norm else null;
    k.wideReadNorm(e, sc.ref("streams"), b0.attn_conn.read_logit, b0.attn_norm, sc.ref("x_mixer"), b0_srl, b0_snw, if (b0_srl != null) sc.ref("x_shortcut") else null, wide_args);
    sync(e);

    const last_block: u32 = opts.stop_after_block orelse (c.num_blocks - 1);

    for (0..last_block + 1) |bi_usize| {
        const bi: u32 = @intCast(bi_usize);
        const blk = &m.blocks[bi];

        var last_conn = blk.attn_conn;
        var last_upd = sc.ref("m_out");
        var last_extra: ?Ref = null;

        // Fast concurrent Mixer || Routed Latent Shortcut MoE path for decode & MTP verify (rows <= 15)!
        if (is_concurrent and blk.ffn == .moe) {
            const fc = blk.ffn_conn.?;
            const fn_w = blk.ffn_norm.?;
            const moe = &blk.ffn.moe;
            switch (blk.mixer) {
                .gdp => |*g| layer.runGdpMoeConcurrent(x, e, blk.spec.gdp_idx, g, blk.attn_conn, fc, fn_w, moe, wide_args),
                .dsa => |*d| {
                    const arena = st.dsa[blk.spec.dsa_idx];
                    if (sc.is_tree) {
                        layer_tree.runDsaMoeTreeConcurrent(
                            x,
                            e,
                            d,
                            arena.kv,
                            arena.ix,
                            .{ .buf = arena.qkv_tree },
                            0,
                            sc.ref("tree_anc_mask"),
                            sc.ref("tree_ix_mrows"),
                            sc.tree_slot,
                            sc.tree_prefix_len,
                            rows,
                            blk.spec.use_sparse,
                            .{ .wide = .{ .attn_conn = blk.attn_conn, .ffn_conn = fc, .ffn_norm = fn_w } },
                            moe,
                            wide_args,
                        );
                    } else {
                        layer.runDsaMoeConcurrent(
                            x,
                            e,
                            d,
                            arena.kv,
                            arena.ix,
                            sc.ref("mrows"),
                            rows,
                            sc.max_pos,
                            blk.spec.use_sparse,
                            .{ .wide = .{ .attn_conn = blk.attn_conn, .ffn_conn = fc, .ffn_norm = fn_w } },
                            moe,
                            wide_args,
                        );
                    }
                },
            }
            last_conn = fc;
            last_upd = sc.ref("f_out");
            last_extra = sc.ref("s_out");
            sync(e);
        } else {
            // Mixer (GDP or DSA)
            switch (blk.mixer) {
                .gdp => |*g| layer.runGdp(x, e, blk.spec.gdp_idx, g),
                .dsa => |*d| {
                    const arena = st.dsa[blk.spec.dsa_idx];
                    layer.runDsa(x, e, d, arena.kv, arena.ix, sc.ref("mrows"), rows, sc.max_pos, blk.spec.use_sparse);
                },
            }
            sync(e);

            if (blk.ffn != .none) {
                const fc = blk.ffn_conn.?;
                const fn_w = blk.ffn_norm.?;
                // Fused attention write + FFN read!
                k.wideWriteRead(e, sc.ref("streams"), sc.ref("m_out"), null, blk.attn_conn.write_logit, blk.attn_conn.ret_logit, fc.read_logit, fn_w, sc.ref("x_ffn"), null, null, null, wide_args);
                sync(e);
                switch (blk.ffn) {
                    .dense => |*df| {
                        layer.runDenseFfn(x, e, df, rows);
                        last_upd = sc.ref("f_out");
                        last_extra = null;
                    },
                    .moe => |*moe| {
                        layer.runMoe(x, e, moe, rows);
                        last_upd = sc.ref("f_out");
                        last_extra = sc.ref("s_out");
                    },
                    .none => unreachable,
                }
                last_conn = fc;
                sync(e);
            }
        }

        // Fused write + next block's dual read (or final readout on last block)!
        if (bi < last_block) {
            const nxt = &m.blocks[bi + 1];
            const nxt_srl: ?Ref = if (nxt.ffn == .moe) nxt.ffn.moe.shortcut_read_logit else null;
            const nxt_snw: ?Ref = if (nxt.ffn == .moe) nxt.ffn.moe.shortcut_norm else null;
            k.wideWriteRead(e, sc.ref("streams"), last_upd, last_extra, last_conn.write_logit, last_conn.ret_logit, nxt.attn_conn.read_logit, nxt.attn_norm, sc.ref("x_mixer"), nxt_srl, nxt_snw, if (nxt_srl != null) sc.ref("x_shortcut") else null, wide_args);
            sync(e);
        } else if (opts.stop_after_block != null) {
            k.wideWrite(e, sc.ref("streams"), last_upd, last_extra, last_conn.write_logit, last_conn.ret_logit, wide_args);
            return;
        } else {
            k.wideWriteRead(e, sc.ref("streams"), last_upd, last_extra, last_conn.write_logit, last_conn.ret_logit, m.head.read_logit, m.head.norm, sc.ref("h_final"), null, null, null, wide_args);
            sync(e);
        }
    }

    // 3. LM head in FP32 for the last `logits_rows` rows + greedy argmax!
    const lr = @min(opts.logits_rows, @min(rows, sc.logits_rows_max));
    if (lr > 0) {
        const row0 = rows - lr;
        const h_ref = sc.ref("h_final").at(@as(usize, row0) * H * 2);
        if (opts.logits_only_argmax and lr <= 16) {
            k.lmheadSampleWv(e, h_ref, m.head.lm_head, sc.ref("argmax_part"), sc.ref("tokens"), lr, H, c.vocab, sc.ref("lbf11_xp"), opts.sample_args);
        } else {
            k.denseWv(e, h_ref, m.head.lm_head, sc.ref("logits"), true, .{
                .K = H,
                .N = c.vocab,
                .rows = lr,
                .x_stride = H,
                .y_stride = c.vocab,
            }, sc.ref("lbf11_xp"));
            sync(e);
            argmaxF32Sync(k, e, sc.ref("logits"), sc.ref("argmax_part"), sc.ref("tokens"), lr, c.vocab);
        }
    }
}

/// Encode 1-layer MTP forward pass with explicit logits row destination (for multi-step probability capture in a
pub fn encodeMtpExLogits(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    ids_ref: Ref,
    h_in_ref: Ref,
    mrows_ref: Ref,
    out_h_ref: Ref,
    out_tok_ref: ?Ref,
    logits_row: u32,
    rows: u32,
    max_pos: u32,
) void {
    const c = &m.c;
    const H = c.hidden;
    const mtp = &m.mtp.?;
    const x = layer.Ctx{ .c = c, .k = k, .st = st, .sc = sc };
    const norm_args = kernels.NormArgs{ .D = H, .x_stride = H, .y_stride = H, .eps = c.norm_eps };
    const wide_args = kernels.WideArgs{ .D = H, .rows = rows, .eps = c.norm_eps, .max_forget = 0.0 };

    // 1. Fused embed + norm_e + norm_h + concat -> mtp_linear -> mtp_res
    k.mtpPrep(e, ids_ref, m.head.tok_emb, h_in_ref, mtp.norm_e, mtp.norm_h, sc.ref("mtp_cat"), rows, norm_args);
    sync(e);
    k.dense(e, sc.ref("mtp_cat"), mtp.linear, sc.ref("mtp_res"), false, .{
        .K = 2 * H,
        .N = H,
        .rows = rows,
        .x_stride = 2 * H,
        .y_stride = H,
    });
    sync(e);

    // 2-5. MTP DSA attention + residual add/ffn_norm + MoE (shortcut concurrent or sequential).
    const arena = st.mtp_dsa.?;
    if (mtp.moe.shortcut_norm) |sn| {
        k.dualRmsNorm(e, sc.ref("mtp_res"), mtp.attn_norm, sc.ref("x_mixer"), sn, sc.ref("x_shortcut"), rows, norm_args);
        sync(e);
        if (e.dispatchType() == .concurrent) {
            layer.runDsaMoeConcurrent(
                x,
                e,
                &mtp.dsa,
                arena.kv,
                arena.ix,
                mrows_ref,
                rows,
                max_pos,
                true,
                .{ .mtp = .{ .ffn_norm = mtp.ffn_norm } },
                &mtp.moe,
                wide_args,
            );
            sync(e);
        } else {
            layer.runDsa(x, e, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
            sync(e);
            k.addRmsNorm(e, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
            sync(e);
            layer.runMoe(x, e, &mtp.moe, rows);
            sync(e);
        }
    } else {
        k.rmsNorm(e, sc.ref("mtp_res"), mtp.attn_norm, sc.ref("x_mixer"), rows, norm_args);
        sync(e);
        layer.runDsa(x, e, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
        sync(e);
        k.addRmsNorm(e, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
        sync(e);
        layer.runMoeFrom(x, e, &mtp.moe, sc.ref("x_ffn"), rows);
        sync(e);
    }

    // 6. Residual add (f_out + s_out) + mtp_norm -> out_h_ref
    k.addRmsNorm(e, sc.ref("mtp_res"), sc.ref("f_out"), sc.ref("s_out"), mtp.final_norm, out_h_ref, wide_args);
    sync(e);

    // 7. Optional last-row draft LM head -> fused lmhead+argmax (ZERO 1 MiB logits traffic!) or full logits if
    if (out_tok_ref) |tok_dst| {
        const last_h = out_h_ref.at(@as(usize, rows - 1) * H * 2);
        const head_w = m.head.lm_head;
        if (logits_row == 0xFFFFFFFF) {
            k.lmheadArgmaxR1(e, last_h, head_w, sc.ref("argmax_part"), tok_dst, H, @min(draft_vocab, c.vocab));
        } else {
            const lrow: usize = @min(logits_row, sc.logits_rows_max - 1);
            const logits_dst = sc.ref("logits").at(lrow * c.vocab * 4);
            const part_dst = sc.ref("argmax_part").at(lrow * 128 * 8);
            k.dense(e, last_h, head_w, logits_dst, true, .{
                .K = H,
                .N = c.vocab,
                .rows = 1,
                .x_stride = H,
                .y_stride = c.vocab,
            });
            sync(e);
            argmaxF32Sync(k, e, logits_dst, part_dst, tok_dst, 1, c.vocab);
        }
    }
}

/// Encode 1-layer MTP forward pass with fused lmhead+argmax (ZERO 1 MiB FP32 logits write/read!).
pub fn encodeMtpEx(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    ids_ref: Ref,
    h_in_ref: Ref,
    mrows_ref: Ref,
    out_h_ref: Ref,
    out_tok_ref: ?Ref,
    rows: u32,
    max_pos: u32,
) void {
    encodeMtpExLogits(m, k, st, sc, e, ids_ref, h_in_ref, mrows_ref, out_h_ref, out_tok_ref, 0xFFFFFFFF, rows, max_pos);
}

/// Convenience wrapper for standalone MTP execution (writes `sc.mtp_h_out` and optionally `sc.tokens[0]`).
pub fn encodeMtp(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    ids_ref: Ref,
    h_in_ref: Ref,
    rows: u32,
    max_pos: u32,
    compute_last_logits: bool,
) void {
    encodeMtpExLogits(
        m,
        k,
        st,
        sc,
        e,
        ids_ref,
        h_in_ref,
        sc.ref("mtp_mrows"),
        sc.ref("mtp_h_out"),
        if (compute_last_logits) sc.ref("tokens") else null,
        0,
        rows,
        max_pos,
    );
}

/// Fused single-command-buffer 3-token MTP speculative decode + Target 4-token verification!
pub fn encodeFusedMtpVerify(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    sync_rows: u32,
    mtp_pos: u32,
) void {
    const H: usize = m.c.hidden;
    const row_sz = @sizeOf(kernels.DsaRow);
    var h1_ref = sc.ref("mtp_h_out");
    var d2_mrows_idx: usize = 0;

    // Step 1 (rounds >= 2): sync MTP on previous round's `sync_rows` verified (tok, h_final) -> produces d1 in
    if (sync_rows > 0) {
        encodeMtpEx(
            m,
            k,
            st,
            sc,
            e,
            sc.ref("mtp_sync_ids"),
            sc.ref("h_final"),
            sc.ref("mtp_mrows"),
            sc.ref("mtp_h_out"),
            sc.ref("ids").at(4), // writes d1 directly into sc.ids[1]!
            sync_rows,
            mtp_pos + sync_rows - 1,
        );
        sync(e);
        h1_ref = sc.ref("mtp_h_out").at(@as(usize, sync_rows - 1) * H * 2);
        d2_mrows_idx = sync_rows;
    }

    const d2_pos = mtp_pos + sync_rows;
    // Step 2: draft d2 from (sc.ids[1], h1_ref) -> writes sc.mtp_h_b and sc.ids[2]!
    encodeMtpEx(
        m,
        k,
        st,
        sc,
        e,
        sc.ref("ids").at(4),
        h1_ref,
        sc.ref("mtp_mrows").at(d2_mrows_idx * row_sz),
        sc.ref("mtp_h_b"),
        sc.ref("ids").at(8), // writes d2 directly into sc.ids[2]!
        1,
        d2_pos,
    );
    sync(e);

    // Step 3: draft d3 from (sc.ids[2], sc.mtp_h_b) -> writes sc.ids[3]!
    encodeMtpEx(
        m,
        k,
        st,
        sc,
        e,
        sc.ref("ids").at(8),
        sc.ref("mtp_h_b"),
        sc.ref("mtp_mrows").at((d2_mrows_idx + 1) * row_sz),
        sc.ref("mtp_h_out"),
        sc.ref("ids").at(12), // writes d3 directly into sc.ids[3]!
        1,
        d2_pos + 1,
    );
    sync(e);

    // Step 4: Target 4-token verify on sc.ids[0..4] = [t0, d1, d2, d3] -> writes sc.h_final[0..4] and
    encodeTarget(m, k, st, sc, e, .{ .logits_rows = 4, .logits_only_argmax = true });
}

/// O(0) Speculative Tree Commit: copies winning GDP leaf state + winning DSA path KV/indexer in 1 concurrent pass!
pub fn encodeTreeCommit(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    slot: u32,
    prefix_len: u32,
    accepted_node: i32,
    n_accept: u32,
) void {
    const c = &m.c;
    const ga = kernels.TreeGdpArgs{
        .rows = sc.rows,
        .slot = slot,
        .eps = c.norm_eps,
        .save_snap = 0,
        .accepted_node = accepted_node,
        .h_num = c.gdp_heads,
        .decay_lower_bound = c.gdp_decay_lower_bound,
    };
    for (0..c.num_gdp) |gi| {
        const g_arena = st.gdp[gi];
        k.gdpTreeCommit(e, .{ .buf = g_arena.S_tree }, .{ .buf = g_arena.conv_tree }, st.gdpState(@intCast(gi)), ga);
    }
    for (m.blocks) |*blk| {
        if (blk.mixer == .dsa) {
            const d = &blk.mixer.dsa;
            const d_arena = st.dsa[blk.spec.dsa_idx];
            const has_ix = (d.indexer != null);
            const stride = if (has_ix) c.dsaQkvIxDim() else c.dsaQkvDim();
            const ln_w = if (d.indexer) |*ix| ix.k_norm_w else sc.ref("dsa_qkv");
            const ln_b = if (d.indexer) |*ix| ix.k_norm_b else sc.ref("dsa_qkv");
            k.dsaTreeCommitKv(e, .{ .buf = d_arena.qkv_tree }, sc.ref("tree_accept_ids"), .{ .buf = d_arena.kv }, ln_w, ln_b, .{ .buf = d_arena.ix }, .{
                .rows = sc.rows,
                .slot = slot,
                .slot_keys = st.limits.max_ctx,
                .prefix_len = prefix_len,
                .topk = c.dsa_topk,
                .use_sparse = 0,
                .splits = 1,
                .qkv_stride = stride,
                .has_ix = @intFromBool(has_ix),
                .n_accept = n_accept,
                .n_heads = c.attn_heads,
            });
        }
    }
}

/// Batched MTP tree drafting level (1..4 parents in 1 pass, ZERO mutation to committed MTP KV cache!).
pub fn encodeMtpTreeLevel(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    ids_ref: Ref,
    h_in_ref: Ref,
    qkv_all_ref: Ref,
    q_off: u32,
    anc_ref: Ref,
    ix_mrows_ref: Ref,
    out_h_ref: Ref,
    rows: u32,
    slot: u32,
    prefix_len: u32,
) void {
    const c = &m.c;
    const H = c.hidden;
    const mtp = &m.mtp.?;
    const x = layer.Ctx{ .c = c, .k = k, .st = st, .sc = sc };
    const norm_args = kernels.NormArgs{ .D = H, .x_stride = H, .y_stride = H, .eps = c.norm_eps };
    const wide_args = kernels.WideArgs{ .D = H, .rows = rows, .eps = c.norm_eps, .max_forget = 0.0 };

    k.mtpPrep(e, ids_ref, m.head.tok_emb, h_in_ref, mtp.norm_e, mtp.norm_h, sc.ref("mtp_cat"), rows, norm_args);
    sync(e);
    k.dense(e, sc.ref("mtp_cat"), mtp.linear, sc.ref("mtp_res"), false, .{
        .K = 2 * H,
        .N = H,
        .rows = rows,
        .x_stride = 2 * H,
        .y_stride = H,
    });
    sync(e);
    const arena = st.mtp_dsa.?;
    if (mtp.moe.shortcut_norm) |sn| {
        k.dualRmsNorm(e, sc.ref("mtp_res"), mtp.attn_norm, sc.ref("x_mixer"), sn, sc.ref("x_shortcut"), rows, norm_args);
        sync(e);
        layer_tree.runDsaMoeTreeConcurrent(
            x,
            e,
            &mtp.dsa,
            arena.kv,
            arena.ix,
            qkv_all_ref,
            q_off,
            anc_ref,
            ix_mrows_ref,
            slot,
            prefix_len,
            rows,
            true,
            .{ .mtp = .{ .ffn_norm = mtp.ffn_norm } },
            &mtp.moe,
            wide_args,
        );
    } else {
        k.rmsNorm(e, sc.ref("mtp_res"), mtp.attn_norm, sc.ref("x_mixer"), rows, norm_args);
        sync(e);
        layer_tree.runDsaTree(x, e, &mtp.dsa, arena.kv, arena.ix, qkv_all_ref, q_off, anc_ref, ix_mrows_ref, slot, prefix_len, rows, true);
        sync(e);
        k.addRmsNorm(e, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
        sync(e);
        layer.runMoeFrom(x, e, &mtp.moe, sc.ref("x_ffn"), rows);
    }
    sync(e);
    k.addRmsNorm(e, sc.ref("mtp_res"), sc.ref("f_out"), sc.ref("s_out"), mtp.final_norm, out_h_ref, wide_args);
}
