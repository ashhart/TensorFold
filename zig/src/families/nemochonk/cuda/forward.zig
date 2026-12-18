// Full target forward pass, exact BF16 MTP forward pass, fused MTP+verify, and CUDA Graph replay cache.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const layer = @import("layer.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;

const Stream = cuda.Stream;
const Ref = kernels.Ref;

pub const ForwardOpts = struct {
    logits_rows: u32 = 1,
    stop_after_block: ?u32 = null,
    argmax_only: bool = false,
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
    const x = layer.Ctx{ .c = c, .k = k, .st = st, .sc = sc };
    const wide_args = kernels.WideArgs{ .D = H, .rows = rows, .eps = c.norm_eps, .max_forget = c.max_forget };

    try k.embedWide(s, sc.ref("ids"), m.head.tok_emb_lo, m.head.tok_emb_hi, sc.ref("streams"), rows, H, m.head.vocab_half);

    const b0 = &m.blocks[0];
    const b0_srl: ?Ref = if (b0.ffn == .moe) b0.ffn.moe.shortcut_read_logit else null;
    const b0_snw: ?Ref = if (b0.ffn == .moe) b0.ffn.moe.shortcut_norm else null;
    try k.wideReadNorm(s, sc.ref("streams"), b0.attn_conn.read_logit, b0.attn_norm, sc.ref("x_mixer"), b0_srl, b0_snw, if (b0_srl != null) sc.ref("x_shortcut") else null, wide_args);

    const last_block: u32 = opts.stop_after_block orelse (c.num_blocks - 1);

    for (0..last_block + 1) |bi_usize| {
        const bi: u32 = @intCast(bi_usize);
        const blk = &m.blocks[bi];

        // Prefill overlap: launch compute-bound Mixer on `s` first, then DRAM-bound routed MoE on `s_moe`.
        const overlap_moe = sc.concurrent_moe and (rows >= 16) and (blk.ffn == .moe);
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
            try layer.runMoeRouted(x, sc.s_moe, &blk.ffn.moe, rows);
        }

        var last_conn = blk.attn_conn;
        var last_upd = sc.ref("m_out");
        var last_extra: ?Ref = null;

        if (blk.ffn != .none) {
            const fc = blk.ffn_conn.?;
            const fn_w = blk.ffn_norm.?;
            try k.wideWriteRead(s, sc.ref("streams"), sc.ref("m_out"), null, blk.attn_conn.write_logit, blk.attn_conn.ret_logit, fc.read_logit, fn_w, sc.ref("x_ffn"), null, null, null, wide_args);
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
                        try layer.runMoe(x, s, moe, rows);
                    }
                    last_upd = sc.ref("f_out");
                    last_extra = sc.ref("s_out");
                },
                .none => unreachable,
            }
            last_conn = fc;
        }

        if (bi < last_block) {
            const nxt = &m.blocks[bi + 1];
            const nxt_srl: ?Ref = if (nxt.ffn == .moe) nxt.ffn.moe.shortcut_read_logit else null;
            const nxt_snw: ?Ref = if (nxt.ffn == .moe) nxt.ffn.moe.shortcut_norm else null;
            try k.wideWriteRead(s, sc.ref("streams"), last_upd, last_extra, last_conn.write_logit, last_conn.ret_logit, nxt.attn_conn.read_logit, nxt.attn_norm, sc.ref("x_mixer"), nxt_srl, nxt_snw, if (nxt_srl != null) sc.ref("x_shortcut") else null, wide_args);
        } else if (opts.stop_after_block != null) {
            try k.wideWrite(s, sc.ref("streams"), last_upd, last_extra, last_conn.write_logit, last_conn.ret_logit, wide_args);
            return;
        } else {
            try k.wideWriteRead(s, sc.ref("streams"), last_upd, last_extra, last_conn.write_logit, last_conn.ret_logit, m.head.read_logit, m.head.norm, sc.ref("h_final"), null, null, null, wide_args);
        }
    }

    const lr = @min(opts.logits_rows, @min(rows, sc.logits_rows_max));
    if (lr > 0) {
        const row0 = rows - lr;
        const h_ref = sc.ref("h_final").at(@as(usize, row0) * H * 2);
        const da = kernels.DenseArgs{ .K = H, .N = c.vocab, .rows = lr, .x_stride = H, .y_stride = c.vocab };
        const fused_done = if (opts.argmax_only and lr == 1)
            try k.lmheadArgmaxR1(s, h_ref, m.head.lm_head_lo, m.head.lm_head_hi, null, sc.ref("argmax_part"), sc.ref("tokens"), da)
        else
            false;
        if (!fused_done) {
            const da_lo = kernels.DenseArgs{ .K = H, .N = m.head.lm_head_lo.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
            const da_hi = kernels.DenseArgs{ .K = H, .N = m.head.lm_head_hi.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
            try k.dense(s, h_ref, m.head.lm_head_lo, sc.ref("logits"), true, da_lo);
            try k.dense(s, h_ref, m.head.lm_head_hi, sc.ref("logits").at(@as(usize, m.head.lm_head_lo.rows()) * 4), true, da_hi);
            try k.argmaxF32(s, sc.ref("logits"), sc.ref("argmax_part"), sc.ref("tokens"), lr, c.vocab);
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
) !void {
    const c = &m.c;
    const H = c.hidden;
    const mtp = &m.mtp.?;
    const x = layer.Ctx{ .c = c, .k = k, .st = st, .sc = sc };
    const norm_args = kernels.NormArgs{ .D = H, .x_stride = H, .y_stride = H, .eps = c.norm_eps };
    const wide_args = kernels.WideArgs{ .D = H, .rows = rows, .eps = c.norm_eps, .max_forget = 0.0 };

    try k.mtpPrep(s, ids_ref, m.head.tok_emb_lo, m.head.tok_emb_hi, h_in_ref, mtp.norm_e, mtp.norm_h, sc.ref("mtp_cat"), rows, norm_args, m.head.vocab_half);
    try k.denseMat(s, sc.ref("mtp_cat"), mtp.linear, sc.ref("mtp_res"), sc.ref("lbf11_tmp_a"), false, .{
        .K = 2 * H,
        .N = H,
        .rows = rows,
        .x_stride = 2 * H,
        .y_stride = H,
    });

    try k.dualRmsNorm(s, sc.ref("mtp_res"), mtp.attn_norm, sc.ref("x_mixer"), mtp.moe.shortcut_norm, sc.ref("x_shortcut"), rows, norm_args);

    const arena = st.mtp_dsa.?;
    if (sc.concurrent_moe and rows >= 16) {
        try sc.ev_fork.record(s);
        try sc.s_moe.wait(sc.ev_fork);
        try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
        try layer.runMoeRouted(x, sc.s_moe, &mtp.moe, rows);
        try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
        try layer.runMoeShared(x, s, &mtp.moe, rows);
        try sc.ev_join.record(sc.s_moe);
        try s.wait(sc.ev_join);
    } else {
        try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
        try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
        try layer.runMoe(x, s, &mtp.moe, rows);
    }
    try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("f_out"), sc.ref("s_out"), mtp.final_norm, out_h_ref, wide_args);

    if (out_tok_ref) |tok_dst| {
        const last_h = out_h_ref.at(@as(usize, rows - 1) * H * 2);
        // Prefer exact LBF11 ASCII_32K shortlist head (0.48 ms, 88-93% coverage, 100% bit-exact target verify!).
        if (sc.draft_vocab == 32768 and m.head.draft_lm_head != null and m.head.draft_lut != null) {
            const dh = m.head.draft_lm_head.?;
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
        );
        cur_h = out_h;
        mrow_idx += 1;
    }

    try encodeTarget(m, k, st, sc, s, .{ .logits_rows = draft_depth + 1 });
}

pub fn encodeMtpTop4(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    rows: u32,
    max_pos: u32,
) !void {
    const H = m.c.hidden;
    try encodeMtpEx(
        m,
        k,
        st,
        sc,
        s,
        sc.ref("mtp_sync_ids"),
        sc.ref("mtp_h_in"),
        sc.ref("mtp_mrows"),
        sc.ref("mtp_h_out"),
        null,
        rows,
        max_pos,
    );
    const dh = m.head.draft_lm_head.?;
    const dv = dh.rows();
    try k.dense(s, sc.ref("mtp_h_out"), dh, sc.ref("logits"), true, .{
        .K = H,
        .N = dv,
        .rows = rows,
        .x_stride = H,
        .y_stride = dv,
    });
    try k.draftTop4Softmax(s, sc.ref("logits"), m.head.draft_lut, sc.ref("draft_top4"), rows, dv, dv);
}

// CUDA Graph replay cache for zero-overhead decode, verify, draft, tree top-4, and fused MTP+verify.
pub const GraphKey = struct {
    kind: enum(u8) { decode_r1, verify_single, draft_chain, fused_mtp, mtp_top4 },
    p1: u8 = 0,
    p2: u8 = 0,
    long_ctx: bool = false,
};

pub const GraphCache = struct {
    const max_entries = 64;
    enabled: bool = true,
    keys: [max_entries]GraphKey = undefined,
    execs: [max_entries]cuda.graph.Exec = undefined,
    len: usize = 0,

    pub fn deinit(gc: *GraphCache) void {
        for (gc.execs[0..gc.len]) |*e| e.deinit();
        gc.len = 0;
    }

    pub fn find(gc: *const GraphCache, key: GraphKey) ?cuda.graph.Exec {
        for (gc.keys[0..gc.len], gc.execs[0..gc.len]) |k, e| {
            if (std.meta.eql(k, key)) return e;
        }
        return null;
    }

    pub fn insert(gc: *GraphCache, key: GraphKey, exec: cuda.graph.Exec) void {
        if (gc.len < max_entries) {
            gc.keys[gc.len] = key;
            gc.execs[gc.len] = exec;
            gc.len += 1;
        } else {
            var tmp = exec;
            tmp.deinit();
        }
    }

    fn finishCapture(gc: *GraphCache, s: Stream, key: GraphKey) !bool {
        var g = try cuda.graph.endCapture(s);
        defer g.deinit();
        var exec = g.instantiate() catch |err| switch (err) {
            error.GraphNotPermitted => {
                gc.enabled = false;
                return false;
            },
            else => return err,
        };
        try exec.upload(s);
        try exec.launchOn(s);
        gc.insert(key, exec);
        return true;
    }

    pub fn runTargetDecode1(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        argmax_only: bool,
    ) !void {
        const long_ctx = (sc.max_pos + 1 > m.c.dsa_topk);
        if (!gc.enabled or long_ctx or sc.nseg != 1 or sc.rows != 1 or !sc.gdp_commit_nokept) {
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = 1, .argmax_only = argmax_only });
            return;
        }
        const key = GraphKey{ .kind = .decode_r1, .p1 = 1, .p2 = @intFromBool(argmax_only), .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeTarget(m, k, st, sc, s, .{ .logits_rows = 1, .argmax_only = argmax_only }) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = 1, .argmax_only = argmax_only });
        }
    }

    pub fn runVerifySingle(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        logits_rows: u32,
    ) !void {
        const long_ctx = (sc.max_pos + 1 > m.c.dsa_topk);
        if (!gc.enabled or long_ctx or sc.nseg != 1 or sc.rows > 12 or sc.gdp_commit_nokept) {
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = logits_rows });
            return;
        }
        const key = GraphKey{ .kind = .verify_single, .p1 = @intCast(sc.rows), .p2 = @intCast(logits_rows), .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeTarget(m, k, st, sc, s, .{ .logits_rows = logits_rows }) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = logits_rows });
        }
    }

    pub fn runFusedMtpVerifyEx(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        sync_rows: u32,
        draft_depth: u32,
        mtp_pos: u32,
    ) !void {
        const long_ctx = (sc.max_pos + 1 > m.c.dsa_topk) or (mtp_pos + sync_rows + draft_depth > m.c.dsa_topk);
        if (!gc.enabled or long_ctx or sync_rows > 6 or draft_depth > 6) {
            try encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos);
            return;
        }
        const key = GraphKey{ .kind = .fused_mtp, .p1 = @intCast(sync_rows), .p2 = @intCast(draft_depth), .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos);
        }
    }

    pub fn runDraftChain(gc: *GraphCache, m: *const weights.Model, k: *const kernels.Kernels, st: *const State, sc: *Scratch, s: Stream, sync_rows: u32, depth: u32, mtp_start: u32) !void {
        const row_sz = @sizeOf(kernels.DsaRow);
        const encodeBody = struct {
            fn go(mm: *const weights.Model, kk: *const kernels.Kernels, stt: *const State, scc: *const Scratch, ss: Stream, sr: u32, dep: u32, ms: u32) !void {
                try encodeMtpEx(mm, kk, stt, scc, ss, scc.ref("mtp_sync_ids"), scc.ref("h_final"), scc.ref("mtp_mrows"), scc.ref("mtp_h_out"), if (dep >= 1) scc.ref("ids").at(4) else null, sr, ms + sr - 1);
                if (dep > 1) {
                    const hh: usize = mm.c.hidden;
                    var cur_h = scc.ref("mtp_h_out").at(@as(usize, sr - 1) * hh * 2);
                    var ping: bool = true;
                    for (1..dep) |step_i| {
                        const out_h = if (ping) scc.ref("mtp_h_b") else scc.ref("mtp_h_out");
                        ping = !ping;
                        const d_pos = ms + sr + @as(u32, @intCast(step_i - 1));
                        try encodeMtpEx(mm, kk, stt, scc, ss, scc.ref("ids").at(step_i * 4), cur_h, scc.ref("mtp_mrows").at((sr + step_i - 1) * row_sz), out_h, scc.ref("ids").at((step_i + 1) * 4), 1, d_pos);
                        cur_h = out_h;
                    }
                }
            }
        }.go;

        const long_ctx = (mtp_start + sync_rows + depth > m.c.dsa_topk);
        if (!gc.enabled or long_ctx or sync_rows == 0 or sync_rows > 8 or depth > 8) {
            try encodeBody(m, k, st, sc, s, sync_rows, depth, mtp_start);
            return;
        }
        const key = GraphKey{ .kind = .draft_chain, .p1 = @intCast(sync_rows), .p2 = @intCast(depth), .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeBody(m, k, st, sc, s, sync_rows, depth, mtp_start) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeBody(m, k, st, sc, s, sync_rows, depth, mtp_start);
        }
    }

    pub fn runMtpTop4(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        rows: u32,
        max_pos: u32,
    ) !void {
        const long_ctx = (max_pos + 1 > m.c.dsa_topk);
        if (!gc.enabled or long_ctx or rows == 0 or rows > 4 or m.head.draft_lm_head == null) {
            try encodeMtpTop4(m, k, st, sc, s, rows, max_pos);
            return;
        }
        const key = GraphKey{ .kind = .mtp_top4, .p1 = @intCast(rows), .p2 = 0, .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeMtpTop4(m, k, st, sc, s, rows, max_pos) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeMtpTop4(m, k, st, sc, s, rows, max_pos);
        }
    }
};
