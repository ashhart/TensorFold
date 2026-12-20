//! Mistral 5 HIP TP2 batched MTP draft & verify graphable layer bodies (B=2..16, B*M <= 64).
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w19 = @import("hip_ops_w19.zig");
const ops_w20 = @import("hip_ops_w20.zig");
const ops_w35 = @import("hip_ops_w35.zig");
const ops_w41 = @import("hip_ops_w41.zig");
const hip_prefill = @import("hip_prefill.zig");
const hip_dag = @import("hip_dag.zig");
const comm = @import("hip_comm.zig");
const sampling = @import("hip_sampling.zig");

pub fn runMtpDraftBatchStep(eng: anytype, B: usize, rows: i32, dim: i32, latent: i32, any_stoch: bool, use_ranked: bool) !void {
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_h: i32 = @intCast(eng.cfg.dsa.n_heads);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const has_sc = eng.ranks[0].mtp.moe.shortcut_pre_norm != 0;
    const pscale_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));
    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        if (!try ops_w35.tryLaunchMtpEmbedNormConcatQuantW35(eng, rk, rk.norm_buf, rows, dim, false)) {
            var pqw = rk.tok_embed_i8w32; var psc = rk.tok_embed_i8w32_scales; var ptids = rk.prefill_token_ids;
            var po = rk.ffn_in; var pr = rows; var pd = dim;
            var eargs = [_]?*anyopaque{ &pqw, &psc, &ptids, &po, &pr, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.w9_embed_lookup_i8w32_rows, .{ @intCast(rows), (eng.cfg.dim + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, &eargs);
            if (rk.mtp.norm_e != 0 and rk.mtp.norm_h != 0) {
                try hip_ops.rmsNormRows(eng, rk, rk.ffn_in, rk.mtp.norm_e, rk.ffn_in, rows, dim);
                try hip_ops.rmsNormRows(eng, rk, rk.norm_buf, rk.mtp.norm_h, rk.norm_buf, rows, dim);
            }
            var pa = rk.ffn_in; var pb = rk.norm_buf; var pcat = rk.mtp_concat_buf;
            var cargs = [_]?*anyopaque{ &pa, &pb, &pcat, &pr, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.concat2_bf16, .{ @intCast((@as(usize, @intCast(rows)) * eng.cfg.dim + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &cargs);
        }
        try hip_ops.gemvLinearRows(eng, rk, rk.mtp.linear, rk.mtp_concat_buf, rk.mtp_hidden_buf, rows, dim, dim * 2, false);
        const sc_w: u64 = if (has_sc) rk.mtp.moe.shortcut_pre_norm else 0;
        const sc_o: u64 = if (has_sc) rk.shortcut_buf else 0;
        if (!try ops_w19.launchDualRmsNormQuantW29(eng, rk, rk.mtp_hidden_buf, sc_w, sc_o, rk.mtp.attn_norm, rk.norm_buf, rk.mtp.mqa.wq, true, rows, dim)) {
            if (has_sc) try hip_ops.rmsNormRows(eng, rk, rk.mtp_hidden_buf, rk.mtp.moe.shortcut_pre_norm, rk.shortcut_buf, rows, dim);
            try ops_w15.rmsNormForLinear(eng, rk, rk.mtp_hidden_buf, rk.mtp.attn_norm, rk.norm_buf, rk.mtp.mqa.wq, true, rows, dim);
        }
        if (has_sc) {
            const Ctx = struct { eng: @TypeOf(eng), rk: @TypeOf(rk), rows: i32, dim: i32, hd: i32, idx_h: i32, idx_d: i32, pscale: f32 };
            const fns = struct {
                fn mixer(c: Ctx) !void { try runMqaBatchWithBase(c.eng, c.rk, &c.rk.mtp.mqa, c.rk.batch_ptrs, c.rows, true, true, c.dim, c.hd, c.idx_h, c.idx_d, c.pscale); }
                fn moe(c: Ctx) !void { try hip_prefill.runMoePrefillRoutedRank(c.eng, c.rk, &c.rk.mtp.moe, c.rk.shortcut_buf, c.rows, c.dim); }
            };
            try hip_dag.runCoalMoeDag(eng, rk, &rk.mtp.moe, rows, false, !eng.capture_skip_dsa_indexer, Ctx{ .eng = eng, .rk = rk, .rows = rows, .dim = dim, .hd = hd, .idx_h = idx_h, .idx_d = idx_d, .pscale = pscale_val }, fns.mixer, fns.moe);
        } else {
            try runMqaBatchWithBase(eng, rk, &rk.mtp.mqa, rk.batch_ptrs, rows, true, true, dim, hd, idx_h, idx_d, pscale_val);
        }
    }
    var post_norm_fused = false;
    if (has_sc) {
        const pre_fused = try ops_w41.tryLaunchP2pArAddRmsNormQuantW41(eng, rows, true, false, false, eng.ranks[0].mtp.moe.shared_w1);
        if (!pre_fused and eng.world > 1) try eng.allReduceBf16Pair(rows * dim, .mixer_out, rows * latent, .latent_out);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            if (!pre_fused and !try ops_w35.tryLaunchAddRmsNormQuantRowsW35(eng, rk, rk.mtp_hidden_buf, rk.mixer_out, rk.mtp.ffn_norm, rk.ffn_in, rk.mtp.moe.shared_w1, false, rows, dim)) {
                try addBf16Inplace(eng, rk, rk.mtp_hidden_buf, rk.mixer_out, @as(i64, rows) * dim);
                try ops_w15.rmsNormForLinear(eng, rk, rk.mtp_hidden_buf, rk.mtp.ffn_norm, rk.ffn_in, rk.mtp.moe.shared_w1, false, rows, dim);
            }
            try hip_prefill.runMoePrefillSharedAndCombine(eng, rk, &rk.mtp.moe, rk.ffn_in, rows, dim);
        }
        const head0 = if (use_ranked) eng.ranks[0].draft_lm_head else eng.ranks[0].lm_head;
        post_norm_fused = try ops_w41.tryLaunchP2pArAddRmsNormQuantW41(eng, rows, false, true, true, head0);
        if (!post_norm_fused and eng.world > 1) try eng.allReduceBf16(rows * dim, .ffn_out);
    }
    _ = B;
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const head = if (use_ranked) rk.draft_lm_head else rk.lm_head;
        if (!post_norm_fused and !try ops_w35.tryLaunchAddRmsNormQuantRowsW35(eng, rk, rk.mtp_hidden_buf, rk.ffn_out, rk.mtp.norm, rk.norm_buf, head, true, rows, dim)) {
            try addBf16Inplace(eng, rk, rk.mtp_hidden_buf, rk.ffn_out, @as(i64, rows) * dim);
            try ops_w15.rmsNormForLinear(eng, rk, rk.mtp_hidden_buf, rk.mtp.norm, rk.norm_buf, head, true, rows, dim);
        }
        const v_sh: i32 = @intCast(if (use_ranked) rk.host_draft_lut.len else rk.dims.vocab_shard);
        const v_off: i32 = if (use_ranked) 0 else @intCast(rk.dims.vocab_start);
        try hip_ops.gemvLinearRows(eng, rk, head, rk.norm_buf, rk.logits_f32_buf, rows, v_sh, dim, true);
        if (any_stoch) try hip_ops.launchTopkFast(eng, rk, rows, v_sh, v_off, @intCast(sampling.gpu_topk_k)) else try hip_ops.launchArgmaxFast(eng, rk, rows, v_sh, v_off);
    }
}

pub fn runBatchVerifyBody(eng: anytype, B: usize, M: usize, rows: i32, dim: i32, latent: i32, nres: i32, any_stoch: bool) !void {
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_h: i32 = @intCast(eng.cfg.dsa.n_heads);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const pscale_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));
    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        var pqw = rk.tok_embed_i8w32; var psc = rk.tok_embed_i8w32_scales; var ptids = rk.prefill_token_ids;
        var pvemb: u64 = 0; var pvmap: u64 = 0; var pst = rk.streams; var pr = rows; var pnres = nres; var pd = dim;
        var args = [_]?*anyopaque{ &pqw, &psc, &ptids, &pvemb, &pvmap, &pst, &pr, &pnres, &pd };
        try eng.hip.launchOn(rk.stream, rk.k.embed_init_i8w32_rows, .{ @intCast(rows), (eng.cfg.dim + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    const fused = comm.canFuseArWres(eng, rows);
    var prefetched_first = false;
    var prefetched_attn = false;
    var prefetched_readout = false;
    for (0..eng.cfg.layers.len) |li| {
        const spec = eng.cfg.layers[li];
        const is_last = (li + 1 == eng.cfg.layers.len);
        const next_read: enum { none, attn, ffn, shortcut } = if (is_last) .none else if (eng.cfg.layers[li + 1].ffn == .moe) .shortcut else if (eng.cfg.layers[li + 1].mixer != null) .attn else if (eng.cfg.layers[li + 1].ffn != null) .ffn else .none;
        const coal_moe = (spec.ffn == .moe and spec.mixer != null);
        if (spec.ffn == .moe and !prefetched_first) {
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                try hip_ops.wideReadNormRows(eng, rk, rk.streams, l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, rk.shortcut_buf, rows);
            }
        }
        var ffn_prefetched = false;
        if (spec.mixer) |mixer| {
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                if (!prefetched_attn and (spec.ffn == .moe or !prefetched_first)) {
                    const next_m = if (mixer == .gdp) l.gdp.wq else l.mqa.wq;
                    try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, l.attn_conn.read_logit, l.attn_norm, rk.norm_buf, next_m, true, rows);
                }
                if (coal_moe) {
                    const Ctx = struct { eng: @TypeOf(eng), rk: @TypeOf(rk), l: *const types.LayerWeights, mixer: @TypeOf(mixer), B: usize, M: usize, rows: i32, dim: i32, has_idx: bool, use_sp: bool, hd: i32, idx_h: i32, idx_d: i32, pscale: f32 };
                    const fns = struct {
                        fn runMix(c: Ctx) !void {
                            switch (c.mixer) {
                                .gdp => try runGdpVerifyBatchRank(c.eng, c.rk, c.l, c.B, c.M, c.rows, c.dim),
                                .sparse_mqa => try runMqaBatchWithBase(c.eng, c.rk, &c.l.mqa, c.rk.batch_mqa_ptrs + c.l.mqa_state_idx * 6 * (c.B * c.M) * 8, c.rows, c.has_idx, c.use_sp, c.dim, c.hd, c.idx_h, c.idx_d, c.pscale),
                                else => {},
                            }
                        }
                        fn runMoe(c: Ctx) !void { try hip_prefill.runMoePrefillRoutedRank(c.eng, c.rk, &c.l.moe, c.rk.shortcut_buf, c.rows, c.dim); }
                    };
                    const is_gdp = (mixer == .gdp);
                    try hip_dag.runCoalMoeDag(eng, rk, &l.moe, rows, is_gdp, !is_gdp and !eng.capture_skip_dsa_indexer, Ctx{ .eng = eng, .rk = rk, .l = l, .mixer = mixer, .B = B, .M = M, .rows = rows, .dim = dim, .has_idx = spec.has_indexer, .use_sp = spec.use_sparse, .hd = hd, .idx_h = idx_h, .idx_d = idx_d, .pscale = pscale_val }, fns.runMix, fns.runMoe);
                } else {
                    switch (mixer) {
                        .gdp => try runGdpVerifyBatchRank(eng, rk, l, B, M, rows, dim),
                        .sparse_mqa => try runMqaBatchWithBase(eng, rk, &l.mqa, rk.batch_mqa_ptrs + l.mqa_state_idx * 6 * (B * M) * 8, rows, spec.has_indexer, spec.use_sparse, dim, hd, idx_h, idx_d, pscale_val),
                        else => {},
                    }
                }
            }
            prefetched_first = false;
            prefetched_attn = false;
            if (coal_moe and fused) {
                try comm.launchFusedArPairWres(eng, rows, li, rows * latent);
                ffn_prefetched = true;
            } else if (fused and spec.ffn != null) {
                try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, li, .ffn);
                ffn_prefetched = true;
            } else if (fused) {
                const rli: ?usize = if (is_last) null else li + 1;
                switch (next_read) {
                    .none => if (is_last and try ops_w35.tryLaunchReadoutSnapsP2pArWresW35(eng, rows, .mixer_out, li, false)) { prefetched_readout = true; } else try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, null, .none),
                    .attn => { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, rli, .attn); prefetched_first = true; },
                    .ffn => { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, rli, .ffn); prefetched_first = true; },
                    .shortcut => {
                        if (try ops_w35.tryLaunchDualReadP2pArWresW35(eng, rows, .mixer_out, li, false, rli.?)) {
                            prefetched_first = true; prefetched_attn = true;
                        } else { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, rli, .shortcut); prefetched_first = true; }
                    },
                }
            } else {
                if (coal_moe) { if (eng.world > 1) try eng.allReduceBf16Pair(rows * dim, .mixer_out, rows * latent, .latent_out); } else if (eng.world > 1) try eng.allReduceBf16(rows * dim, .mixer_out);
                for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try hip_ops.wideWriteRows(eng, rk, rk.mixer_out, rk.layers[li].attn_conn, rows); }
            }
        } else { ffn_prefetched = prefetched_first and spec.ffn != .moe; prefetched_first = false; prefetched_attn = false; }
        if (spec.ffn) |ffn| {
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                if (!ffn_prefetched) {
                    const next_f = if (ffn == .dense_ffn) l.dense_ffn.w1 else l.moe.shared_w1;
                    try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, l.ffn_conn.read_logit, l.ffn_norm, rk.ffn_in, next_f, false, rows);
                }
                switch (ffn) {
                    .dense_ffn => {
                        const inter: i32 = @intCast(rk.dims.dense_hidden);
                        if (!try ops_w20.runFfnW1Relu2W2W26(eng, rk, l.dense_ffn.w1, l.dense_ffn.w2, rk.ffn_in, rk.ffn_out, rows, inter, dim)) {
                            try hip_ops.gemvLinearRows(eng, rk, l.dense_ffn.w1, rk.ffn_in, rk.dense_inter, rows, inter, dim, false);
                            try ops_w15.clampedRelu2ForLinear(eng, rk, l.dense_ffn.w2, rk.dense_inter, rows, inter);
                            try hip_ops.gemvLinearRows(eng, rk, l.dense_ffn.w2, rk.dense_inter, rk.ffn_out, rows, dim, inter, false);
                        }
                    },
                    .moe => if (coal_moe) try hip_prefill.runMoePrefillSharedAndCombine(eng, rk, &l.moe, rk.ffn_in, rows, dim) else try hip_prefill.runMoePrefillRoutedRank(eng, rk, &l.moe, rk.shortcut_buf, rows, dim),
                    else => {},
                }
            }
            if (ffn == .moe and !coal_moe) {
                if (eng.world > 1) try eng.allReduceBf16(rows * latent, .latent_out);
                for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try hip_prefill.runMoePrefillSharedAndCombine(eng, rk, &rk.layers[li].moe, rk.ffn_in, rows, dim); }
            }
            if (fused) {
                const rli: ?usize = if (is_last) null else li + 1;
                switch (next_read) {
                    .none => if (is_last and try ops_w35.tryLaunchReadoutSnapsP2pArWresW35(eng, rows, .ffn_out, li, true)) { prefetched_readout = true; } else try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, null, .none),
                    .attn => { try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, rli, .attn); prefetched_first = true; },
                    .ffn => { try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, rli, .ffn); prefetched_first = true; },
                    .shortcut => {
                        if (try ops_w35.tryLaunchDualReadP2pArWresW35(eng, rows, .ffn_out, li, true, rli.?)) {
                            prefetched_first = true; prefetched_attn = true;
                        } else { try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, rli, .shortcut); prefetched_first = true; }
                    },
                }
            } else {
                if (eng.world > 1) try eng.allReduceBf16(rows * dim, .ffn_out);
                for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try hip_ops.wideWriteRows(eng, rk, rk.ffn_out, rk.layers[li].ffn_conn, rows); }
            }
        }
    }
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        if (!prefetched_readout) try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, rk.readout_logit, rk.final_norm, rk.mtp_norm_snaps, rk.lm_head, true, rows);
        const v_sh: i32 = @intCast(rk.dims.vocab_shard);
        try hip_ops.gemvLinearRows(eng, rk, rk.lm_head, rk.mtp_norm_snaps, rk.logits_f32_buf, rows, v_sh, dim, true);
        if (any_stoch) try hip_ops.launchTopkFast(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start), @intCast(sampling.gpu_topk_k)) else try hip_ops.launchArgmaxFast(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start));
    }
}

fn runGdpVerifyBatchRank(eng: anytype, rk: anytype, l: *const types.LayerWeights, B: usize, M: usize, rows: i32, dim: i32) !void {
    const g = &l.gdp;
    const nh: i32 = @intCast(rk.dims.gdp_heads);
    const q_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.qk_head_dim));
    const k_dim: i32 = q_dim * @as(i32, @intCast(eng.cfg.gdp.num_householder));
    const v_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder));
    const o_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim));
    const nb: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.num_householder));
    try hip_ops.gemvLinearMulti(eng, rk, &.{ g.wq, g.wk, g.wv, g.wo_gate }, rk.norm_buf, &.{ rk.gdp_q, rk.gdp_k, rk.gdp_v, rk.gdp_gate }, &.{ q_dim, k_dim, v_dim, o_dim }, rows, dim);
    if (!try ops_w19.runGdpBatchFusedW19(eng, rk, l, B, M, rows, dim, true)) {
        if (rows <= 16) {
            var pwd = g.w_decay; var pwb = g.w_beta; var px = rk.norm_buf; var pa = g.a_log; var pb = g.dt_bias;
            var pg = rk.gdp_g; var pbo = rk.gdp_beta_logit; var pr = rows; var pnh = nh; var pnb = nb; var pd = dim;
            var lb: f32 = eng.cfg.gdp.effectiveLowerBound();
            var args = [_]?*anyopaque{ &pwd, &pwb, &px, &pa, &pb, &pg, &pbo, &pr, &pnh, &pnb, &pd, &lb };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_decay_beta_fused, .{ @intCast(nh + nb), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        } else {
            try hip_ops.gemvBf16Rows(eng, rk, g.w_decay, rk.norm_buf, rk.gdp_decay_logit, rows, nh, dim, false);
            try hip_ops.gemvBf16Rows(eng, rk, g.w_beta, rk.norm_buf, rk.gdp_beta_logit, rows, nb, dim, false);
            var pd = rk.gdp_decay_logit; var pa = g.a_log; var pb = g.dt_bias; var pg = rk.gdp_g;
            var pr = rows; var pnh = nh; var lb: f32 = eng.cfg.gdp.effectiveLowerBound();
            var args = [_]?*anyopaque{ &pd, &pa, &pb, &pg, &pr, &pnh, &lb };
            const tot: u32 = @intCast(rows * nh);
            try eng.hip.launchOn(rk.stream, rk.k.gdp_log_decay, .{ (tot + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        }
        const gbase = rk.batch_gdp_ptrs + l.gdp_state_idx * 8 * B * 8;
        var pB: i32 = @intCast(B); var pM: i32 = @intCast(M);
        {
            var pq = rk.gdp_q; var pst = gbase; var psn = gbase + 4 * B * 8; var pw = g.q_conv1d; var po = rk.gdp_q_c; var pc = q_dim;
            var a1 = [_]?*anyopaque{ &pq, &pst, &psn, &pw, &po, &pB, &pM, &pc };
            try eng.hip.launchOn(rk.stream, rk.k.w10_gdp_conv1d_batch_snap, .{ @intCast(@divTrunc(q_dim + 255, 256)), @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &a1);
            var pk = rk.gdp_k; var pstk = gbase + B * 8; var psnk = gbase + 5 * B * 8; var pwk = g.k_conv1d; var pok = rk.gdp_k_c; var pck = k_dim;
            var a2 = [_]?*anyopaque{ &pk, &pstk, &psnk, &pwk, &pok, &pB, &pM, &pck };
            try eng.hip.launchOn(rk.stream, rk.k.w10_gdp_conv1d_batch_snap, .{ @intCast(@divTrunc(k_dim + 255, 256)), @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &a2);
            var pv = rk.gdp_v; var pstv = gbase + 2 * B * 8; var psnv = gbase + 6 * B * 8; var pwv = g.v_conv1d; var pov = rk.gdp_v_c; var pcv = v_dim;
            var a3 = [_]?*anyopaque{ &pv, &pstv, &psnv, &pwv, &pov, &pB, &pM, &pcv };
            try eng.hip.launchOn(rk.stream, rk.k.w10_gdp_conv1d_batch_snap, .{ @intCast(@divTrunc(v_dim + 255, 256)), @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &a3);
        }
        {
            var psp = gbase + 3 * B * 8; var psnp = gbase + 7 * B * 8;
            var pq = rk.gdp_q_c; var pk = rk.gdp_k_c; var pv = rk.gdp_v_c; var pg = rk.gdp_g; var pbl = rk.gdp_beta_logit; var po = rk.gdp_out; var pnh = nh;
            var args = [_]?*anyopaque{ &psp, &psnp, &pq, &pk, &pv, &pg, &pbl, &po, &pB, &pM, &pnh };
            try eng.hip.launchOn(rk.stream, rk.k.w10_gdp_prefill_batch_snap_w32, .{ @intCast(nh), 16, @intCast(B) }, .{ 32, 1, 1 }, 0, &args);
        }
        try ops_w15.gdpGatedRmsNormForWo(eng, rk, g, rows, nh, o_dim, false);
    }
    try hip_ops.gemvLinearRows(eng, rk, g.wo, rk.gdp_norm_out, rk.mixer_out, rows, dim, o_dim, false);
}

fn runMqaBatchWithBase(eng: anytype, rk: anytype, m: *const types.SparseMqaWeights, mbase: u64, rows: i32, has_idx: bool, use_sp: bool, dim: i32, hd: i32, idx_h: i32, idx_d: i32, pscale_val: f32) !void {
    _ = .{ hd, idx_h, idx_d, pscale_val };
    try ops_w19.runMqaBatchFusedW19(eng, rk, m, mbase, rows, has_idx, use_sp, dim);
}

fn addBf16Inplace(eng: anytype, rk: anytype, dst: u64, src: u64, n: i64) !void {
    var pa = dst; var pb = src; var po = dst; var pn = n;
    var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
    try eng.hip.launchOn(rk.stream, rk.k.add_bf16, .{ @intCast(@divTrunc(n + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}
