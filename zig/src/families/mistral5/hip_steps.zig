//! Mistral 5 HIP TP1/TP2 + EP2 forward steps: GDP-3, 500K Sparse MQA + NVMe KV, and EXL3/MXFP4 MoE.
const std = @import("std");
const kv_nvme = @import("kv_nvme.zig");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w16 = @import("hip_ops_w16.zig");
const ops_w17 = @import("hip_ops_w17.zig");
const ops_w19 = @import("hip_ops_w19.zig");
const ops_w20 = @import("hip_ops_w20.zig");
const ops_w41 = @import("hip_ops_w41.zig");
const comm = @import("hip_comm.zig");
const hip_dag = @import("hip_dag.zig");
const kv_tiered = @import("hip_kv_tiered.zig");
const sampling = @import("hip_sampling.zig");

/// Runs one full token step across all TP ranks (supports both kv=device and 500K kv=nvme tiered attention).
pub fn runStep(eng: anytype, slot: usize, pos: u32, compute_logits: bool, need_topk: bool) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    const nres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);

    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        if (rk.tok_embed_i8w32 != 0 and rk.tok_embed_i8w32_scales != 0) {
            var pqw = rk.tok_embed_i8w32;
            var psc = rk.tok_embed_i8w32_scales;
            var pvis = rk.vision_override;
            var pst = rk.streams;
            var pmeta = rk.d_step_meta;
            var pnres = nres;
            var pd = dim;
            var args = [_]?*anyopaque{ &pqw, &psc, &pvis, &pst, &pmeta, &pnres, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.embed_init_i8w32_indirect, .{ (eng.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        } else if (rk.tok_embed_qweight != 0 and rk.tok_embed_scale != 0) {
            var pqw = rk.tok_embed_qweight;
            var psc = rk.tok_embed_scale;
            var pvis = rk.vision_override;
            var pst = rk.streams;
            var pmeta = rk.d_step_meta;
            var pnres = nres;
            var pd = dim;
            var args = [_]?*anyopaque{ &pqw, &psc, &pvis, &pst, &pmeta, &pnres, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.embed_init_q8_indirect, .{ (eng.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        } else {
            var pemb = rk.tok_embeddings;
            var pvis = rk.vision_override;
            var pst = rk.streams;
            var pmeta = rk.d_step_meta;
            var pnres = nres;
            var pd = dim;
            var args = [_]?*anyopaque{ &pemb, &pvis, &pst, &pmeta, &pnres, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.embed_init_indirect, .{ (eng.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    }

    const fused = comm.canFuseArWres(eng, 1);
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    var prefetched_first = false;

    for (0..eng.cfg.layers.len) |li| {
        const spec = eng.cfg.layers[li];
        const is_last = (li + 1 == eng.cfg.layers.len);
        const next_read: enum { none, attn, ffn, shortcut, final_readout } = if (is_last)
            (if (compute_logits) .final_readout else .none)
        else if (eng.cfg.layers[li + 1].ffn == .moe)
            .shortcut
        else if (eng.cfg.layers[li + 1].mixer != null)
            .attn
        else if (eng.cfg.layers[li + 1].ffn != null)
            .ffn
        else
            .none;
        const coal_moe = (spec.ffn == .moe and spec.mixer != null);

        if (spec.ffn == .moe and !prefetched_first) {
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                try hip_ops.wideReadNorm(eng, rk, l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, rk.shortcut_buf);
            }
        }
        var ffn_prefetched = false;
        const consumed_pf = (spec.ffn == .moe or spec.mixer != null);
        if (spec.mixer) |mixer| {
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                if (spec.ffn == .moe or !prefetched_first) {
                    try hip_ops.wideReadNorm(eng, rk, l.attn_conn.read_logit, l.attn_norm, rk.norm_buf);
                }
                if (coal_moe) {
                    const Ctx = struct { eng: @TypeOf(eng), rk: @TypeOf(rk), l: *const types.LayerWeights, mixer: @TypeOf(mixer), slot: usize, pos: u32, dim: i32, has_idx: bool, use_sp: bool };
                    const fns = struct {
                        fn runMix(c: Ctx) !void {
                            switch (c.mixer) {
                                .gdp => try runGdpRank(c.eng, c.rk, c.l, &c.rk.slots[c.slot], c.dim),
                                .sparse_mqa => try runSparseMqaRank(c.eng, c.rk, &c.l.mqa, &c.rk.slots[c.slot].mqa_caches[c.l.mqa_state_idx], c.slot, c.l.mqa_state_idx, c.pos, c.has_idx, c.use_sp, c.dim),
                                else => {},
                            }
                        }
                        fn runMoe(c: Ctx) !void { try runMoeRoutedRank(c.eng, c.rk, &c.l.moe, c.rk.shortcut_buf, c.dim); }
                    };
                    const is_gdp = (mixer == .gdp);
                    try hip_dag.runCoalMoeDag(eng, rk, &l.moe, 1, is_gdp, !is_gdp and !eng.capture_skip_dsa_indexer, Ctx{ .eng = eng, .rk = rk, .l = l, .mixer = mixer, .slot = slot, .pos = pos, .dim = dim, .has_idx = spec.has_indexer, .use_sp = spec.use_sparse }, fns.runMix, fns.runMoe);
                } else {
                    switch (mixer) {
                        .gdp => try runGdpRank(eng, rk, l, &rk.slots[slot], dim),
                        .sparse_mqa => try runSparseMqaRank(eng, rk, &l.mqa, &rk.slots[slot].mqa_caches[l.mqa_state_idx], slot, l.mqa_state_idx, pos, spec.has_indexer, spec.use_sparse, dim),
                        else => {},
                    }
                }
            }
            if (consumed_pf) prefetched_first = false;
            if (coal_moe and fused) {
                try comm.launchFusedArPairWres(eng, 1, li, latent);
                ffn_prefetched = true;
            } else if (coal_moe) {
                if (eng.world > 1) try eng.allReduceBf16Pair(dim, .mixer_out, latent, .latent_out);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    try hip_ops.wideWrite(eng, rk, rk.mixer_out, rk.layers[li].attn_conn);
                }
            } else if (fused and spec.ffn != null) {
                try comm.launchFusedArWres(eng, 1, .mixer_out, li, false, li, .ffn);
                ffn_prefetched = true;
            } else if (fused) {
                const rli: ?usize = if (is_last) null else li + 1;
                switch (next_read) {
                    .none => try comm.launchFusedArWres(eng, 1, .mixer_out, li, false, null, .none),
                    .attn => { try comm.launchFusedArWres(eng, 1, .mixer_out, li, false, rli, .attn); prefetched_first = true; },
                    .ffn => { try comm.launchFusedArWres(eng, 1, .mixer_out, li, false, rli, .ffn); prefetched_first = true; },
                    .shortcut => { try comm.launchFusedArWres(eng, 1, .mixer_out, li, false, rli, .shortcut); prefetched_first = true; },
                    .final_readout => { try comm.launchFusedArWres(eng, 1, .mixer_out, li, false, null, .final_readout); prefetched_first = true; },
                }
            } else {
                if (eng.world > 1) try eng.allReduceBf16(dim, .mixer_out);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    try hip_ops.wideWrite(eng, rk, rk.mixer_out, rk.layers[li].attn_conn);
                }
            }
        } else {
            ffn_prefetched = prefetched_first and spec.ffn != .moe;
            if (consumed_pf or ffn_prefetched) prefetched_first = false;
        }
        if (spec.ffn) |ffn| {
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                if (!ffn_prefetched) try hip_ops.wideReadNorm(eng, rk, l.ffn_conn.read_logit, l.ffn_norm, rk.ffn_in);
                switch (ffn) {
                    .dense_ffn => {
                        const inter: i32 = @intCast(rk.dims.dense_hidden);
                        try hip_ops.gemvLinear(eng, rk, l.dense_ffn.w1, rk.ffn_in, rk.dense_inter, inter, dim, false);
                        try hip_ops.clampedRelu2(eng, rk, rk.dense_inter, rk.dense_inter, inter);
                        try hip_ops.gemvLinear(eng, rk, l.dense_ffn.w2, rk.dense_inter, rk.ffn_out, dim, inter, false);
                    },
                    .moe => {
                        if (coal_moe) {
                            try runMoeSharedAndCombineRank(eng, rk, &l.moe, rk.ffn_in, dim);
                        } else {
                            try runMoeRankPhase1(eng, rk, &l.moe, rk.shortcut_buf, rk.ffn_in, dim);
                        }
                    },
                    else => {},
                }
            }
            if (ffn == .moe and !coal_moe) {
                if (eng.world > 1) try eng.allReduceBf16(latent, .latent_out);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    try combineMoeLatentRank(eng, rk, &rk.layers[li].moe, dim);
                }
            }
            if (fused) {
                const rli: ?usize = if (is_last) null else li + 1;
                switch (next_read) {
                    .none => try comm.launchFusedArWres(eng, 1, .ffn_out, li, true, null, .none),
                    .attn => {
                        try comm.launchFusedArWres(eng, 1, .ffn_out, li, true, rli, .attn);
                        prefetched_first = true;
                    },
                    .ffn => {
                        try comm.launchFusedArWres(eng, 1, .ffn_out, li, true, rli, .ffn);
                        prefetched_first = true;
                    },
                    .shortcut => {
                        try comm.launchFusedArWres(eng, 1, .ffn_out, li, true, rli, .shortcut);
                        prefetched_first = true;
                    },
                    .final_readout => {
                        try comm.launchFusedArWres(eng, 1, .ffn_out, li, true, null, .final_readout);
                        prefetched_first = true;
                    },
                }
            } else {
                if (eng.world > 1) try eng.allReduceBf16(dim, .ffn_out);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    try hip_ops.wideWrite(eng, rk, rk.ffn_out, rk.layers[li].ffn_conn);
                }
            }
        }
    }

    if (!compute_logits) return;
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        if (!prefetched_first) try hip_ops.wideReadNorm(eng, rk, rk.readout_logit, rk.final_norm, rk.norm_buf);
        const v_sh: i32 = @intCast(rk.dims.vocab_shard);
        try hip_ops.gemvLinear(eng, rk, rk.lm_head, rk.norm_buf, rk.logits_f32_buf, v_sh, dim, true);
        if (need_topk) {
            try hip_ops.launchTopkFast(eng, rk, 1, v_sh, @intCast(rk.dims.vocab_start), @intCast(sampling.gpu_topk_k));
        } else {
            try hip_ops.launchArgmaxFast(eng, rk, 1, v_sh, @intCast(rk.dims.vocab_start));
        }
    }
}

fn runGdpRank(eng: anytype, rk: anytype, l: *const types.LayerWeights, sl: *const types.RankSlot, dim: i32) !void {
    const g = &l.gdp;
    const st = &sl.gdp_states[l.gdp_state_idx];
    const nh: i32 = @intCast(rk.dims.gdp_heads);
    const q_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.qk_head_dim));
    const k_dim: i32 = q_dim * @as(i32, @intCast(eng.cfg.gdp.num_householder));
    const v_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder));
    const o_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim));
    const nb: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.num_householder));

    try hip_ops.gemvLinearMulti(eng, rk, &.{ g.wq, g.wk, g.wv, g.wo_gate }, rk.norm_buf, &.{ rk.gdp_q, rk.gdp_k, rk.gdp_v, rk.gdp_gate }, &.{ q_dim, k_dim, v_dim, o_dim }, 1, dim);
    if (!try ops_w17.runGdpNonGemmFusedW17(eng, rk, l, sl, 1, dim, false)) {
        {
            var pwd = g.w_decay; var pwb = g.w_beta; var px = rk.norm_buf; var pa = g.a_log; var pb = g.dt_bias;
            var pg = rk.gdp_g; var pbo = rk.gdp_beta_logit; var pr: i32 = 1; var pnh = nh; var pnb = nb; var pd = dim;
            var lb: f32 = eng.cfg.gdp.effectiveLowerBound();
            var args = [_]?*anyopaque{ &pwd, &pwb, &px, &pa, &pb, &pg, &pbo, &pr, &pnh, &pnb, &pd, &lb };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_decay_beta_fused, .{ @intCast(nh + nb), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        }
        {
            var qi = rk.gdp_q; var qs = st.q_conv; var qsn: u64 = 0; var qw = g.q_conv1d; var qo = rk.gdp_q_c; var qd = q_dim;
            var ki = rk.gdp_k; var ks = st.k_conv; var ksn: u64 = 0; var kw = g.k_conv1d; var ko = rk.gdp_k_c; var kd = k_dim;
            var vi = rk.gdp_v; var vs = st.v_conv; var vsn: u64 = 0; var vw = g.v_conv1d; var vo = rk.gdp_v_c; var vd = v_dim;
            var pr: i32 = 1;
            var args = [_]?*anyopaque{ &qi, &qs, &qsn, &qw, &qo, &qd, &ki, &ks, &ksn, &kw, &ko, &kd, &vi, &vs, &vsn, &vw, &vo, &vd, &pr };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_conv1d_silu_rows_snap_qkv, .{ @intCast(@divTrunc(q_dim + k_dim + v_dim + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        {
            var ps = st.s_mat; var pq = rk.gdp_q_c; var pk = rk.gdp_k_c; var pv = rk.gdp_v_c;
            var pg = rk.gdp_g; var pbl = rk.gdp_beta_logit; var po = rk.gdp_out;
            var pnh = nh; var pqk: i32 = @intCast(eng.cfg.gdp.qk_head_dim);
            var pvd: i32 = @intCast(eng.cfg.gdp.v_head_dim); var phh: i32 = @intCast(eng.cfg.gdp.num_householder);
            var args = [_]?*anyopaque{ &ps, &pq, &pk, &pv, &pg, &pbl, &po, &pnh, &pqk, &pvd, &phh };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_decode_vsplit, .{ @intCast(nh), 4, 1 }, .{ 64, 1, 1 }, 0, &args);
        }
        {
            var px = rk.gdp_out; var pgate = rk.gdp_gate; var pw = g.o_norm; var po = rk.gdp_norm_out;
            var rows: i32 = 1; var png = nh; var pgs: i32 = @intCast(eng.cfg.gdp.v_head_dim); var peps: f32 = eng.cfg.norm_eps;
            var args = [_]?*anyopaque{ &px, &pgate, &pw, &po, &rows, &png, &pgs, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_gated_rms_norm, .{ @intCast(nh), 1, 1 }, .{ eng.cfg.gdp.v_head_dim, 1, 1 }, 0, &args);
        }
    }
    try hip_ops.gemvLinear(eng, rk, g.wo, rk.gdp_norm_out, rk.mixer_out, dim, o_dim, false);
}

pub fn runSparseMqaRank(
    eng: anytype,
    rk: anytype,
    m: *const types.SparseMqaWeights,
    mc: *const types.MqaCache,
    slot: usize,
    mqa_layer_idx: usize,
    pos: u32,
    has_indexer: bool,
    use_sparse: bool,
    dim: i32,
) !void {
    const q_total: i32 = @intCast(rk.dims.mqa_heads * eng.cfg.head_dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_h: i32 = @intCast(eng.cfg.dsa.n_heads);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const is_tiered = (eng.policy.kv_mode != .device);
    const use_hot_vram = !is_tiered or (pos < rk.slots[slot].slot_hot_tokens);

    const skip_dsa = eng.capture_skip_dsa_indexer or (!eng.policy.graphs and @as(usize, pos) + 1 <= eng.cfg.dsa.topk);
    const need_idx_q = has_indexer and use_sparse and !skip_dsa and (use_hot_vram or rk.dims.rank == 0);
    if (use_hot_vram and ops_w41.canFuseMqaKvProjLnWrite(eng, rk, m, 1, has_indexer, need_idx_q, dim)) {
        try hip_ops.gemvLinear(eng, rk, m.wq, rk.norm_buf, rk.mqa_q, q_total, dim, false);
        _ = try ops_w41.tryRunMqaKvProjLnWriteW41(eng, rk, m, mc, 0, 0, 1, has_indexer, need_idx_q, dim, true);
        if (need_idx_q) try hip_ops.gemvLinear(eng, rk, m.idx_wq_b, rk.idx_q_norm, rk.idx_q, idx_h * idx_d, dim, false);
    } else {
        const fused_bf16 = try ops_w20.tryMqaBf16MultiW20(eng, rk, m, 1, hd, idx_d, idx_h, dim, has_indexer, need_idx_q);
        if (fused_bf16 == .fused_kv_and_idx) {
            try hip_ops.gemvLinear(eng, rk, m.wq, rk.norm_buf, rk.mqa_q, q_total, dim, false);
        } else {
            try hip_ops.gemvLinearMulti(eng, rk, &.{ m.wq, m.wk, m.wv }, rk.norm_buf, &.{ rk.mqa_q, rk.mqa_k, rk.mqa_v }, &.{ q_total, hd, hd }, 1, dim);
        }
        if (use_hot_vram) {
            if (has_indexer and fused_bf16 == .none) try hip_ops.gemvBf16(eng, rk, m.idx_wk, rk.norm_buf, rk.idx_k_raw, idx_d, dim, false);
            try ops_w17.launchMqaLnKvWriteFusedW17(eng, rk, m, mc, 0, 1, has_indexer, need_idx_q, dim, true);
            if (need_idx_q) {
                try hip_ops.gemvLinear(eng, rk, m.idx_wq_b, rk.idx_q_norm, rk.idx_q, idx_h * idx_d, dim, false);
                if (fused_bf16 == .none) {
                    if (!try ops_w17.launchBf16GemvSmallNExactW17(eng, rk, m.idx_weights_proj, rk.norm_buf, rk.idx_weights, 1, idx_h, dim)) {
                        try hip_ops.gemvBf16(eng, rk, m.idx_weights_proj, rk.norm_buf, rk.idx_weights, idx_h, dim, true);
                    }
                }
            }
        } else {
            if (has_indexer) {
                if (fused_bf16 == .none) try hip_ops.gemvBf16(eng, rk, m.idx_wk, rk.norm_buf, rk.idx_k_raw, idx_d, dim, false);
                try hip_ops.layerNorm(eng, rk, rk.idx_k_raw, m.idx_k_norm_w, m.idx_k_norm_b, rk.idx_k, idx_d, eng.cfg.dsa.norm_eps);
                if (need_idx_q) {
                    try hip_ops.layerNorm(eng, rk, rk.norm_buf, m.idx_q_norm_w, m.idx_q_norm_b, rk.idx_q_norm, dim, eng.cfg.dsa.norm_eps);
                    try hip_ops.gemvLinear(eng, rk, m.idx_wq_b, rk.idx_q_norm, rk.idx_q, idx_h * idx_d, dim, false);
                    if (fused_bf16 == .none) try hip_ops.gemvBf16(eng, rk, m.idx_weights_proj, rk.norm_buf, rk.idx_weights, idx_h, dim, true);
                }
            }
            try kv_tiered.writeTieredDecodeKv(eng, rk, slot, mqa_layer_idx, mc, pos, has_indexer);
        }
    }

    if (need_idx_q and (use_hot_vram or rk.dims.rank == 0)) {
        const idx_p = if (!use_hot_vram)
            try kv_tiered.ensureIdxCacheOnGpu(eng, rk, slot, mqa_layer_idx, mc, @as(usize, pos) + 1)
        else
            kv_tiered.IdxPtrs{ .k_idx = mc.k_idx_cache, .k_idx_scale = mc.k_idx_scale };
        try ops_w17.launchDsaIndexerTopkExactW17(eng, rk, rk.idx_q, rk.idx_weights, idx_p.k_idx, idx_p.k_idx_scale, rk.idx_scores, rk.topk_indices_buf, 0, 1, @intCast(eng.max_seq), true);
    }

    if (!use_hot_vram) {
        const n_act = try kv_tiered.gatherTieredDecodeCompact(eng, rk, slot, mqa_layer_idx, mc, pos, has_indexer, use_sparse);
        if (hd == 256 and n_act > 0) {
            const compact_mc: types.MqaCache = .{
                .k_cache = mc.compact_k, .k_scale = mc.compact_ks,
                .v_cache = mc.compact_v, .v_scale = mc.compact_vs,
            };
            try ops_w17.launchSparseMqaExactW17(eng, rk, &compact_mc, 0, @intCast(n_act - 1), 1, false, m.wo);
        } else {
            var pq = rk.mqa_q; var pkc = mc.compact_k; var pks = mc.compact_ks;
            var pvc = mc.compact_v; var pvs = mc.compact_vs; var po = rk.mqa_out;
            var pnact: i32 = @intCast(n_act); var pnh: i32 = @intCast(rk.dims.mqa_heads);
            var phd = hd; var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));
            var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &po, &pnact, &pnh, &phd, &pscale };
            try eng.hip.launchOn(rk.stream, rk.k.sparse_mqa_decode_compact_fp8, .{ rk.dims.mqa_heads, 1, 1 }, .{ eng.cfg.head_dim, 1, 1 }, eng.cfg.head_dim * 4, &args);
            if (rk.dense_q_src == rk.mqa_out) rk.clearDenseQuant();
        }
    } else if (hd == 256) {
        const topk_ptr: u64 = if (use_sparse and !skip_dsa) rk.topk_indices_buf else 0;
        try ops_w17.launchSparseMqaExactW17(eng, rk, mc, topk_ptr, 0, 1, true, m.wo);
    } else {
        var pq = rk.mqa_q; var pkc = mc.k_cache; var pks = mc.k_scale; var pvc = mc.v_cache; var pvs = mc.v_scale;
        var ptopk: u64 = if (use_sparse and !skip_dsa) rk.topk_indices_buf else 0; var po = rk.mqa_out; var pmeta = rk.d_step_meta;
        var pnh: i32 = @intCast(rk.dims.mqa_heads); var phd = hd; var ptk: i32 = @intCast(eng.cfg.dsa.topk);
        var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));
        var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &pmeta, &pnh, &phd, &ptk, &pscale };
        try eng.hip.launchOn(rk.stream, rk.k.sparse_mqa_decode_fp8_indirect, .{ rk.dims.mqa_heads, 1, 1 }, .{ eng.cfg.head_dim, 1, 1 }, eng.cfg.head_dim * 4, &args);
    }
    try hip_ops.gemvLinear(eng, rk, m.wo, rk.mqa_out, rk.mixer_out, dim, q_total, false);
}

pub fn runMoeRoutedRank(eng: anytype, rk: anytype, m: *const types.MoeWeights, route_in: u64, dim: i32) !void {
    const E: i32 = @intCast(eng.cfg.moe.num_experts);
    const topk: i32 = @intCast(eng.cfg.moe.num_experts_per_tok);
    const hidden_e: i32 = @intCast(eng.cfg.moe.expert_hidden_dim);
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    const r_out = try ops_w20.runRouterGemvTopkW20(eng, rk, m, route_in, 1, E, dim, topk, latent);
    if (r_out == .none) {
        try hip_ops.gemvBf16(eng, rk, m.gate, route_in, rk.router_logits, E, dim, true);
        var pl = rk.router_logits;
        var pb = m.router_biases;
        var pids = rk.top_ids;
        var pwts = rk.top_weights;
        var rows: i32 = 1;
        var pe = E;
        var pk = topk;
        var psc: f32 = eng.cfg.moe.routed_scale;
        var bol: i32 = if (eng.cfg.moe.router_bias_space == .logit) 1 else 0;
        var args = [_]?*anyopaque{ &pl, &pb, &pids, &pwts, &rows, &pe, &pk, &psc, &bol };
        const fn_rtk = if (E <= 512 and rk.k.w17.w31_router_topk_fast != null) rk.k.w17.w31_router_topk_fast else rk.k.router_topk_fast;
        try eng.hip.launchOn(rk.stream, fn_rtk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    if (r_out != .router_and_down) try hip_ops.gemvLinear(eng, rk, m.down_proj, route_in, rk.latent_in, latent, dim, false);
    if (m.q2_enabled) {
        try ops_w16.runQ2G32MoeW16(eng, rk, m, 1, topk, hidden_e, latent, E);
        return;
    }
    if (eng.expert_format == .exl3_tiered) {
        try runExl3Experts(eng, rk, m, topk, hidden_e, latent);
    } else {
        try runMxfp4Experts(eng, rk, m, topk, hidden_e, latent);
    }
}

pub fn runMoeSharedAndCombineRank(eng: anytype, rk: anytype, m: *const types.MoeWeights, shared_in: u64, dim: i32) !void {
    if (try ops_w41.tryRunMoeSharedUpFusedW41(eng, rk, m, shared_in, 1, dim)) return;
    const shared_h: i32 = @intCast(rk.dims.shared_hidden);
    if (!try ops_w20.runFfnW1Relu2W2W26(eng, rk, m.shared_w1, m.shared_w2, shared_in, rk.ffn_out, 1, shared_h, dim)) {
        try hip_ops.gemvLinear(eng, rk, m.shared_w1, shared_in, rk.dense_inter, shared_h, dim, false);
        try hip_ops.clampedRelu2(eng, rk, rk.dense_inter, rk.dense_inter, shared_h);
        try hip_ops.gemvLinear(eng, rk, m.shared_w2, rk.dense_inter, rk.ffn_out, dim, shared_h, false);
    }
    try combineMoeLatentRank(eng, rk, m, dim);
}

fn combineMoeLatentRank(eng: anytype, rk: anytype, m: *const types.MoeWeights, dim: i32) !void {
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    if (try ops_w20.runMoeUpProjAddW26(eng, rk, m, 1, dim, latent)) return;
    if (try ops_w19.runMoeBf16UpAddW29(eng, rk, m, 1, dim, latent)) return;
    const dim_sh: i32 = @divExact(dim, @as(i32, @intCast(rk.dims.world)));
    const col_off: u64 = @as(u64, rk.dims.rank) * @as(u64, @intCast(dim_sh)) * 2;
    try hip_ops.rmsNorm(eng, rk, rk.latent_out, m.expert_norm, rk.latent_norm, latent);
    try hip_ops.gemvLinear(eng, rk, m.up_proj, rk.latent_norm, rk.routed_out, dim_sh, latent, false);
    var pa = rk.ffn_out + col_off;
    var pb = rk.routed_out;
    var po = rk.ffn_out + col_off;
    var pn: i64 = dim_sh;
    var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
    try eng.hip.launchOn(rk.stream, rk.k.add_bf16, .{ @intCast(@divTrunc(dim_sh + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn runMoeRankPhase1(eng: anytype, rk: anytype, m: *const types.MoeWeights, route_in: u64, shared_in: u64, dim: i32) !void {
    const shared_h: i32 = @intCast(rk.dims.shared_hidden);
    if (!try ops_w20.runFfnW1Relu2W2W26(eng, rk, m.shared_w1, m.shared_w2, shared_in, rk.ffn_out, 1, shared_h, dim)) {
        try hip_ops.gemvLinear(eng, rk, m.shared_w1, shared_in, rk.dense_inter, shared_h, dim, false);
        try hip_ops.clampedRelu2(eng, rk, rk.dense_inter, rk.dense_inter, shared_h);
        try hip_ops.gemvLinear(eng, rk, m.shared_w2, rk.dense_inter, rk.ffn_out, dim, shared_h, false);
    }
    try runMoeRoutedRank(eng, rk, m, route_in, dim);
}

pub fn finishMoeAllRanks(eng: anytype, li: usize, is_mtp: bool, dim: i32) !void {
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    if (eng.world > 1) try eng.allReduceBf16(latent, .latent_out);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const m = if (is_mtp) &rk.mtp.moe else &rk.layers[li].moe;
        try combineMoeLatentRank(eng, rk, m, dim);
    }
    if (eng.world > 1) try eng.allReduceBf16(dim, .ffn_out);
}

fn runMxfp4Experts(eng: anytype, rk: anytype, m: *const types.MoeWeights, topk: i32, hidden_e: i32, latent: i32) !void {
    const E: i32 = @intCast(eng.cfg.moe.num_experts);
    if (try ops_w15.runMxfp4MoeW15(eng, rk, m, 1, topk, hidden_e, latent, E)) return;
    var rows: i32 = 1;
    var ptk = topk;
    {
        var px = rk.latent_in;
        var pc = m.w1_codes;
        var ps = m.w1_scales;
        var pids = rk.top_ids;
        var pmap = m.local_expert_map;
        var po = rk.moe_inter;
        var pn = hidden_e;
        var pk = latent;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale;
        var pinv: f32 = 1.0 / psc;
        var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pmap, &po, &rows, &ptk, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.mxfp4_moe_w1_relu2, .{ @intCast(@divTrunc(hidden_e + 3, 4)), @intCast(topk), 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    {
        var px = rk.moe_inter;
        var pc = m.w2_codes;
        var ps = m.w2_scales;
        var pids = rk.top_ids;
        var pmap = m.local_expert_map;
        var pwts = rk.top_weights;
        var po = rk.latent_out;
        var pn = latent;
        var pk = hidden_e;
        var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pmap, &pwts, &po, &rows, &ptk, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.mxfp4_moe_w2_accum, .{ @intCast(@divTrunc(latent + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }
}

fn runExl3Experts(eng: anytype, rk: anytype, m: *const types.MoeWeights, topk: i32, hidden_e: i32, latent: i32) !void {
    const t = &m.exl3;
    var rows: i32 = 1;
    var ptk = topk;
    {
        var px = rk.latent_in;
        var pids = rk.top_ids;
        var psuh = t.w1_suh;
        var prot = rk.exl3_rot_in;
        var pk = latent;
        var args = [_]?*anyopaque{ &px, &pids, &psuh, &prot, &rows, &ptk, &pk };
        const n_rot: i32 = topk * @divTrunc(latent, 128);
        try eng.hip.launchOn(rk.stream, rk.k.exl3_moe_rot_in, .{ @intCast(@divTrunc(n_rot + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    if (t.w1_mul24 and t.w2_mul24 and t.w1_uniform_k2 == 6 and t.w2_uniform_k2 == 7) {
        var px = rk.exl3_rot_in; var pptrs = t.w1_trellis_ptrs; var psvh = t.w1_svh; var psuh2 = t.w2_suh;
        var pids = rk.top_ids; var po = rk.exl3_inter_rot; var pn = hidden_e; var pk = latent;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
        const n_w1: i32 = @divTrunc(hidden_e + 127, 128) * topk;
        var a1 = [_]?*anyopaque{ &px, &pptrs, &psvh, &psuh2, &pids, &po, &rows, &ptk, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w9_moe_w1_rot_k6_nt, .{ @intCast(@divTrunc(n_w1 * 2 + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &a1);
        var ppart = rk.split_partial_f32; var pptrs2 = t.w2_trellis_ptrs; var psvh2 = t.w2_svh; var pwts = rk.top_weights;
        var psk: i32 = 8; var pn2 = latent; var pk2 = hidden_e;
        const tot2: i32 = topk * @divTrunc(latent, 128) * psk;
        var a2 = [_]?*anyopaque{ &po, &ppart, &pptrs2, &psvh2, &pids, &pwts, &rows, &ptk, &pn2, &pk2, &psk };
        try eng.hip.launchOn(rk.stream, rk.k.w9_moe_w2_fast_k7_nt, .{ @intCast(@divTrunc(tot2 + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &a2);
        try hip_ops.reduceF32ToBf16(eng, rk, rk.split_partial_f32, rk.latent_out, 1, topk * psk, latent);
        return;
    }
    try hip_ops.runExl3MoeW1(eng, rk, t, 1, topk, hidden_e, latent);
    try hip_ops.runExl3MoeW2Split(eng, rk, t, 1, topk, latent, hidden_e, 8);
}
