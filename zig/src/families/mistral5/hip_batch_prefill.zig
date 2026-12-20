//! Mistral 5 HIP TP2 coalesced multi-prompt batched prefill (K=2..8 prompts in ONE 40-layer weight pass).
const std = @import("std");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w20 = @import("hip_ops_w20.zig");
const ops_w35 = @import("hip_ops_w35.zig");
const hip_prefill = @import("hip_prefill.zig");
const comm = @import("hip_comm.zig");
const sampling = @import("hip_sampling.zig");
const pinned = @import("hip_pinned.zig");

pub const max_prefill_batch: usize = 8;

pub const PrefillJob = struct {
    slot: usize,
    token_ids: []const u32,
    prefill_mtp: bool,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    rng: *std.Random.DefaultPrng,
    out_tok: u32 = 0,
    err: ?anyerror = null,
    done: bool = false,
};

pub const BatchPrefillPlan = struct {
    count: usize = 0,
    total_rows: usize = 0,
    row_off: [max_prefill_batch]usize = @splat(0),
    row_len: [max_prefill_batch]usize = @splat(0),
};

/// Packs up to `max_prefill_batch` queued hot prompts into one contiguous `[R, dim]` batch (`R <= max_rows`).
pub fn buildBatchPlan(lens: []const usize, max_rows: usize, max_single_len: usize) BatchPrefillPlan {
    var plan: BatchPrefillPlan = .{};
    for (lens) |l| {
        if (plan.count >= max_prefill_batch) break;
        if (l < 2 or l > max_single_len) break;
        if (plan.count > 0 and plan.total_rows + l > max_rows) break;
        if (plan.count == 0 and l > max_rows) break;
        plan.row_off[plan.count] = plan.total_rows;
        plan.row_len[plan.count] = l;
        plan.total_rows += l;
        plan.count += 1;
    }
    return plan;
}

pub fn canUseBatchPrefill(eng: anytype, jobs: []const *PrefillJob, total_rows: usize) bool {
    if (jobs.len < 2 or jobs.len > max_prefill_batch) return false;
    if (total_rows < 4 or total_rows > eng.prefill_chunk_cap or total_rows > 8192) return false;
    if (eng.cfg.gdp.qk_head_dim != 128 or eng.cfg.gdp.v_head_dim != 64 or eng.cfg.gdp.num_householder != 3) return false;
    if (eng.ranks[0].tok_embed_i8w32 == 0 or eng.ranks[0].tok_embed_i8w32_scales == 0) return false;
    const is_tiered = (eng.policy.kv_mode != .device);
    for (jobs) |j| {
        if (j.token_ids.len < 2 or j.token_ids.len > eng.cfg.dsa.topk) return false;
        if (is_tiered and j.token_ids.len > eng.ranks[0].slots[j.slot].slot_hot_tokens) return false;
    }
    return true;
}

/// Runs K=2..8 independent fresh prompts through all 40 layers, lm_head, and MTP history in ONE weight pass.
pub fn forwardBatchPrefill(eng: anytype, jobs: []*PrefillJob) !void {
    const K = jobs.len;
    var plan: BatchPrefillPlan = .{};
    for (jobs, 0..) |j, b| {
        plan.row_off[b] = plan.total_rows;
        plan.row_len[b] = j.token_ids.len;
        plan.total_rows += j.token_ids.len;
    }
    plan.count = K;
    const rows: i32 = @intCast(plan.total_rows);
    const dim: i32 = @intCast(eng.cfg.dim);
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    const nres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);

    for (jobs) |j| try eng.resetSlot(j.slot);

    var ids_i32: [8192]i32 = undefined;
    for (jobs, 0..) |j, b| {
        const off = plan.row_off[b];
        for (j.token_ids, 0..) |t, i| ids_i32[off + i] = @intCast(t);
    }

    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        try eng.hip.htodAsync(rk.prefill_token_ids, std.mem.sliceAsBytes(ids_i32[0..plan.total_rows]), rk.stream);
        var ptids = rk.prefill_token_ids; var pvemb: u64 = 0; var pvmap: u64 = 0; var pst = rk.streams;
        var pr = rows; var pnres = nres; var pd = dim;
        const grid = .{ @as(u32, @intCast(rows)), (eng.cfg.dim + 255) / 256, 1 };
        if (rk.tok_embed_i8w32 != 0 and rk.tok_embed_i8w32_scales != 0) {
            var pqw = rk.tok_embed_i8w32; var psc = rk.tok_embed_i8w32_scales;
            var args = [_]?*anyopaque{ &pqw, &psc, &ptids, &pvemb, &pvmap, &pst, &pr, &pnres, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.embed_init_i8w32_rows, grid, .{ 256, 1, 1 }, 0, &args);
        } else if (rk.tok_embed_qweight != 0 and rk.tok_embed_scale != 0) {
            var pqw = rk.tok_embed_qweight; var psc = rk.tok_embed_scale;
            var args = [_]?*anyopaque{ &pqw, &psc, &ptids, &pvemb, &pvmap, &pst, &pr, &pnres, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.embed_init_q8_rows, grid, .{ 256, 1, 1 }, 0, &args);
        } else {
            var pemb = rk.tok_embeddings;
            var args = [_]?*anyopaque{ &pemb, &ptids, &pvemb, &pvmap, &pst, &pr, &pnres, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.embed_init_rows, grid, .{ 256, 1, 1 }, 0, &args);
        }
    }

    const fused = comm.canFuseArWres(eng, rows);
    var prefetched_first = false;
    var prefetched_attn = false;
    for (0..eng.cfg.layers.len) |li| {
        const spec = eng.cfg.layers[li];
        const is_last = (li + 1 == eng.cfg.layers.len);
        const next_read: enum { none, attn, shortcut } = if (is_last) .none else if (eng.cfg.layers[li + 1].ffn == .moe) .shortcut else if (eng.cfg.layers[li + 1].mixer != null) .attn else .none;
        const coal_moe = (spec.ffn == .moe and spec.mixer != null);
        if (spec.ffn == .moe and !prefetched_first) {
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, rk.shortcut_buf, .{}, true, rows);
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
                switch (mixer) {
                    .gdp => try runGdpBatchPrefillRank(eng, rk, l, jobs, &plan, rows, dim),
                    .sparse_mqa => try runMqaBatchPrefillRank(eng, rk, l, jobs, &plan, rows, spec.has_indexer, dim),
                    else => {},
                }
                if (coal_moe) try hip_prefill.runMoePrefillRoutedRank(eng, rk, &l.moe, rk.shortcut_buf, rows, dim);
            }
            prefetched_first = false;
            prefetched_attn = false;
            if (coal_moe and fused) {
                try comm.launchFusedArPairWres(eng, rows, li, rows * latent);
                ffn_prefetched = true;
            } else if (coal_moe) {
                ffn_prefetched = try comm.allReduceBf16PairWideWrite(eng, rows, li, latent);
            } else if (fused and spec.ffn != null) {
                try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, li, .ffn);
                ffn_prefetched = true;
            } else if (fused) {
                const rli: ?usize = if (is_last) null else li + 1;
                switch (next_read) {
                    .none => try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, null, .none),
                    .attn => { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, rli, .attn); prefetched_first = true; },
                    .shortcut => {
                        if (try ops_w35.tryLaunchDualReadP2pArWresW35(eng, rows, .mixer_out, li, false, rli.?)) {
                            prefetched_first = true; prefetched_attn = true;
                        } else { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, rli, .shortcut); prefetched_first = true; }
                    },
                }
            } else if (spec.ffn != null) {
                ffn_prefetched = try comm.allReduceBf16WideWriteNext(eng, rows, .mixer_out, li, false, li, 2);
            } else {
                const rli: ?usize = if (is_last) null else li + 1;
                const rk_code: u8 = switch (next_read) { .none => 0, .attn => 1, .shortcut => 3 };
                prefetched_first = try comm.allReduceBf16WideWriteNext(eng, rows, .mixer_out, li, false, rli, rk_code);
            }
        } else { prefetched_first = false; prefetched_attn = false; }
        if (spec.ffn) |ffn| {
            const inter_d: i32 = @intCast(eng.ranks[0].dims.dense_hidden);
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                if (!ffn_prefetched) {
                    const next_f = if (ffn == .dense_ffn) l.dense_ffn.w1 else l.moe.shared_w1;
                    try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, l.ffn_conn.read_logit, l.ffn_norm, rk.ffn_in, next_f, false, rows);
                }
                switch (ffn) {
                    .dense_ffn => {
                        if (!try ops_w20.runFfnW1Relu2W2W26(eng, rk, l.dense_ffn.w1, l.dense_ffn.w2, rk.ffn_in, rk.ffn_out, rows, inter_d, dim)) {
                            try hip_ops.gemvLinearRows(eng, rk, l.dense_ffn.w1, rk.ffn_in, rk.dense_inter, rows, inter_d, dim, false);
                            try ops_w15.clampedRelu2ForLinear(eng, rk, l.dense_ffn.w2, rk.dense_inter, rows, inter_d);
                            try hip_ops.gemvLinearRows(eng, rk, l.dense_ffn.w2, rk.dense_inter, rk.ffn_out, rows, dim, inter_d, false);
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
                    .none => try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, null, .none),
                    .attn => { try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, rli, .attn); prefetched_first = true; },
                    .shortcut => {
                        if (try ops_w35.tryLaunchDualReadP2pArWresW35(eng, rows, .ffn_out, li, true, rli.?)) {
                            prefetched_first = true; prefetched_attn = true;
                        } else { try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, rli, .shortcut); prefetched_first = true; }
                    },
                }
            } else {
                const rli: ?usize = if (is_last) null else li + 1;
                const rk_code: u8 = switch (next_read) { .none => 0, .attn => 1, .shortcut => 3 };
                prefetched_first = try comm.allReduceBf16WideWriteNext(eng, rows, .ffn_out, li, true, rli, rk_code);
            }
        }
    }

    // Gather last token hidden state for all K prompts, run ONE K-row lm_head GEMM, and sample all K token #0s.
    var any_stoch = false;
    for (jobs) |j| if (j.temperature > 0.0) { any_stoch = true; };
    const k_rows: i32 = @intCast(K);
    const row_stream_b: u64 = @as(u64, eng.cfg.wide_residual.num_residuals) * @as(u64, eng.cfg.dim) * 4;
    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        for (jobs, 0..) |j, b| {
            const last_off = @as(u64, plan.row_off[b] + plan.row_len[b] - 1) * row_stream_b;
            const snap_dst = rk.mtp_norm_snaps + b * eng.cfg.dim * 2;
            try hip_ops.wideReadNormRows(eng, rk, rk.streams + last_off, rk.readout_logit, rk.final_norm, snap_dst, 1);
            if (rk.slots[j.slot].mtp_last_norm != 0) {
                try eng.hip.dtodAsync(rk.slots[j.slot].mtp_last_norm, snap_dst, eng.cfg.dim * 2, rk.stream);
            }
        }
        const v_sh: i32 = @intCast(rk.dims.vocab_shard);
        try hip_ops.gemvLinearRows(eng, rk, rk.lm_head, rk.mtp_norm_snaps, rk.logits_f32_buf, k_rows, v_sh, dim, true);
        if (any_stoch) {
            try hip_ops.launchTopkFast(eng, rk, k_rows, v_sh, @intCast(rk.dims.vocab_start), @intCast(sampling.gpu_topk_k));
        } else {
            try hip_ops.launchArgmaxFast(eng, rk, k_rows, v_sh, @intCast(rk.dims.vocab_start));
        }
    }
    if (any_stoch) {
        const k: usize = sampling.gpu_topk_k;
        var all_vals: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]f32 = undefined;
        var all_ids: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]i32 = undefined;
        try pinned.readTopkRows(eng, 0, K, false, &all_vals, &all_ids);
        var row_vals: [sampling.max_merged_cands]f32 = undefined;
        var row_ids: [sampling.max_merged_cands]i32 = undefined;
        for (jobs, 0..) |j, b| {
            var cnt: usize = 0;
            for (0..eng.ranks.len) |ri| {
                @memcpy(row_vals[cnt .. cnt + k], all_vals[ri][b * k .. (b + 1) * k]);
                @memcpy(row_ids[cnt .. cnt + k], all_ids[ri][b * k .. (b + 1) * k]);
                cnt += k;
            }
            const dist = sampling.buildTopKDist(row_vals[0..cnt], row_ids[0..cnt], j.temperature, j.top_k, j.top_p, j.min_p);
            j.out_tok = if (j.temperature > 0.0) dist.sample(j.rng) else dist.ids[0];
        }
    } else {
        var out_ids: [max_prefill_batch]u32 = @splat(0);
        try pinned.readArgmaxRows(eng, K, false, out_ids[0..K]);
        for (jobs, 0..) |j, b| j.out_tok = out_ids[b];
    }

    // Batched MTP prefill history across all K prompts in ONE mtp.linear + wk/wv/idx_wk weight pass!
    if (eng.mtp_enabled) try runBatchMtpPrefillHistory(eng, jobs, &plan);
}

fn runGdpBatchPrefillRank(eng: anytype, rk: anytype, l: *const types.LayerWeights, jobs: []*PrefillJob, plan: *const BatchPrefillPlan, rows: i32, dim: i32) !void {
    const g = &l.gdp;
    const nh: i32 = @intCast(rk.dims.gdp_heads);
    const q_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.qk_head_dim));
    const k_dim: i32 = q_dim * @as(i32, @intCast(eng.cfg.gdp.num_householder));
    const v_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder));
    const o_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim));
    const nb: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.num_householder));

    try hip_ops.gemvLinearMulti(eng, rk, &.{ g.wq, g.wk, g.wv, g.wo_gate }, rk.norm_buf, &.{ rk.gdp_q, rk.gdp_k, rk.gdp_v, rk.gdp_gate }, &.{ q_dim, k_dim, v_dim, o_dim }, rows, dim);
    if (rows <= 16) {
        var pwd = g.w_decay; var pwb = g.w_beta; var px = rk.norm_buf; var pa = g.a_log; var pb = g.dt_bias;
        var pg = rk.gdp_g; var pbo = rk.gdp_beta_logit; var pr = rows; var pnh = nh; var pnb = nb; var pd = dim;
        var lb: f32 = eng.cfg.gdp.effectiveLowerBound();
        var args = [_]?*anyopaque{ &pwd, &pwb, &px, &pa, &pb, &pg, &pbo, &pr, &pnh, &pnb, &pd, &lb };
        try eng.hip.launchOn(rk.stream, rk.k.gdp_decay_beta_fused, .{ @intCast(nh + nb), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    } else if (rk.k.w17.w31_gdp_ab_prefill_wmma != null and (dim & 7) == 0) {
        var pwd = g.w_decay; var pwb = g.w_beta; var px = rk.norm_buf; var pa = g.a_log; var pb = g.dt_bias;
        var pg = rk.gdp_g; var pbo = rk.gdp_beta_logit; var pr = rows; var pnh = nh; var pnb = nb; var pd = dim;
        var lb: f32 = eng.cfg.gdp.effectiveLowerBound();
        var args = [_]?*anyopaque{ &pwd, &pwb, &px, &pa, &pb, &pg, &pbo, &pr, &pnh, &pnb, &pd, &lb };
        try eng.hip.launchOn(rk.stream, rk.k.w17.w31_gdp_ab_prefill_wmma, .{ @intCast(@divTrunc(nh + nb + 63, 64)), @intCast(@divTrunc(rows + 63, 64)), 1 }, .{ 256, 1, 1 }, 0, &args);
    } else {
        try hip_ops.gemvBf16Rows(eng, rk, g.w_decay, rk.norm_buf, rk.gdp_decay_logit, rows, nh, dim, false);
        try hip_ops.gemvBf16Rows(eng, rk, g.w_beta, rk.norm_buf, rk.gdp_beta_logit, rows, nb, dim, false);
        var pd = rk.gdp_decay_logit; var pa = g.a_log; var pb = g.dt_bias; var pg = rk.gdp_g;
        var pr = rows; var pnh = nh; var lb: f32 = eng.cfg.gdp.effectiveLowerBound();
        var args = [_]?*anyopaque{ &pd, &pa, &pb, &pg, &pr, &pnh, &lb };
        try eng.hip.launchOn(rk.stream, rk.k.gdp_log_decay, .{ @intCast(@divTrunc(rows * nh + 127, 128)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }

    for (jobs, 0..) |j, b| {
        const off = plan.row_off[b];
        const len: i32 = @intCast(plan.row_len[b]);
        const st = &rk.slots[j.slot].gdp_states[l.gdp_state_idx];
        var qi = rk.gdp_q + off * @as(usize, @intCast(q_dim)) * 2;
        var ki = rk.gdp_k + off * @as(usize, @intCast(k_dim)) * 2;
        var vi = rk.gdp_v + off * @as(usize, @intCast(v_dim)) * 2;
        var qo = rk.gdp_q_c + off * @as(usize, @intCast(q_dim)) * 2;
        var ko = rk.gdp_k_c + off * @as(usize, @intCast(k_dim)) * 2;
        var vo = rk.gdp_v_c + off * @as(usize, @intCast(v_dim)) * 2;
        var qs = st.q_conv; var ks = st.k_conv; var vs = st.v_conv;
        var qw = g.q_conv1d; var kw = g.k_conv1d; var vw = g.v_conv1d;
        var qd = q_dim; var kd = k_dim; var vd = v_dim; var pr = len;
        if (len >= 32 and (q_dim & 7) == 0 and (k_dim & 7) == 0 and (v_dim & 7) == 0 and rk.k.w17.w22_gdp_conv1d_silu_qkv_prefill != null) {
            var cargs = [_]?*anyopaque{ &qi, &qs, &qw, &qo, &qd, &ki, &ks, &kw, &ko, &kd, &vi, &vs, &vw, &vo, &vd, &pr };
            const gx: u32 = (@as(u32, @intCast(@divExact(q_dim + k_dim + v_dim, 8))) + 31) / 32;
            try eng.hip.launchOn(rk.stream, rk.k.w17.w22_gdp_conv1d_silu_qkv_prefill, .{ gx, @intCast(@divTrunc(len + 63, 64)), 1 }, .{ 32, 1, 1 }, 0, &cargs);
        } else {
            var z0: u64 = 0; var z1: u64 = 0; var z2: u64 = 0;
            var cargs = [_]?*anyopaque{ &qi, &qs, &z0, &qw, &qo, &qd, &ki, &ks, &z1, &kw, &ko, &kd, &vi, &vs, &z2, &vw, &vo, &vd, &pr };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_conv1d_silu_rows_snap_qkv, .{ @intCast(@divTrunc(q_dim + k_dim + v_dim + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &cargs);
        }
        const s_b: u64 = @as(u64, rk.dims.gdp_heads) * @as(u64, eng.cfg.gdp.qk_head_dim) * @as(u64, eng.cfg.gdp.v_head_dim) * 4;
        var ps = st.s_mat + @as(u64, rk.slots[j.slot].gdp_cur_slot) * s_b; var psnap: u64 = 0;
        var pg = rk.gdp_g + off * @as(usize, @intCast(nh)) * 4;
        var pbl = rk.gdp_beta_logit + off * @as(usize, @intCast(nb)) * 2;
        var po = rk.gdp_out + off * @as(usize, @intCast(o_dim)) * 2;
        var pnh = nh; var pqk: i32 = 128; var pvd: i32 = 64; var phh: i32 = 3;
        if (len >= 32 and rk.wy_scratch != 0) {
            const nc: usize = @intCast(@divTrunc(len + 15, 16)); const nh_u: usize = @intCast(nh);
            var wy_q = rk.wy_scratch; var wy_k = std.mem.alignForward(u64, wy_q + nc * nh_u * 16 * 128 * 2, 256);
            var wy_w = std.mem.alignForward(u64, wy_k + nc * nh_u * 48 * 128 * 2, 256); var wy_u = std.mem.alignForward(u64, wy_w + nc * nh_u * 48 * 128 * 2, 256);
            var wy_oi = std.mem.alignForward(u64, wy_u + nc * nh_u * 48 * 64 * 2, 256); var wy_v = std.mem.alignForward(u64, wy_oi + nc * nh_u * 16 * 64 * 4, 256);
            var wy_ke = std.mem.alignForward(u64, wy_v + nc * nh_u * 48 * 64 * 2, 256); var wy_g = std.mem.alignForward(u64, wy_ke + nc * nh_u * 128 * 48 * 2, 256);
            var ap = [_]?*anyopaque{ &qo, &ko, &vo, &pg, &pbl, &wy_q, &wy_k, &wy_w, &wy_u, &wy_ke, &wy_g, &pr, &pnh, &pqk, &pvd, &phh };
            var as = [_]?*anyopaque{ &ps, &wy_q, &wy_ke, &wy_w, &wy_u, &wy_g, &wy_oi, &wy_v, &pr, &pnh };
            if (rk.k.w17.w33_gdp_wy_prep != null) {
                try eng.hip.launchOn(rk.stream, rk.k.w17.w33_gdp_wy_prep, .{ @intCast(nh), @intCast(nc), 1 }, .{ 128, 1, 1 }, 0, &ap);
                try eng.hip.launchOn(rk.stream, rk.k.w17.w33_gdp_wy_scan, .{ @intCast(nh), 4, 1 }, .{ 128, 1, 1 }, 0, &as);
                var ao = [_]?*anyopaque{ &wy_k, &wy_oi, &wy_v, &wy_g, &po, &pr, &pnh };
                try eng.hip.launchOn(rk.stream, rk.k.w17.w33_gdp_wy_out, .{ @intCast(nh), @intCast(nc), 1 }, .{ 128, 1, 1 }, 0, &ao);
            } else {
                try eng.hip.launchOn(rk.stream, rk.k.w17.w22_gdp_wy_prep, .{ @intCast(nh), @intCast(nc), 1 }, .{ 128, 1, 1 }, 0, &ap);
                try eng.hip.launchOn(rk.stream, rk.k.w17.w22_gdp_wy_scan, .{ @intCast(nh), 4, 1 }, .{ 128, 1, 1 }, 0, &as);
                var ao = [_]?*anyopaque{ &wy_q, &wy_k, &wy_oi, &wy_v, &wy_g, &po, &pr, &pnh };
                try eng.hip.launchOn(rk.stream, rk.k.w17.w22_gdp_wy_out, .{ @intCast(nh), @intCast(nc), 1 }, .{ 128, 1, 1 }, 0, &ao);
            }
        } else {
            var wargs = [_]?*anyopaque{ &ps, &psnap, &qo, &ko, &vo, &pg, &pbl, &po, &pr, &pnh };
            try eng.hip.launchOn(rk.stream, rk.k.w9_gdp_prefill_wave32, .{ @intCast(nh), 16, 1 }, .{ 32, 1, 1 }, 0, &wargs);
        }
    }
    try ops_w15.gdpGatedRmsNormForWo(eng, rk, g, rows, nh, o_dim, false);
    try hip_ops.gemvLinearRows(eng, rk, g.wo, rk.gdp_norm_out, rk.mixer_out, rows, dim, o_dim, false);
}

fn launchMqaKvWriteSlice(eng: anytype, rk: anytype, m: *const types.SparseMqaWeights, mc: *const types.MqaCache, row_off: usize, len: i32, has_idx: bool, dim: i32) !void {
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    var pk = rk.mqa_k + row_off * @as(usize, @intCast(hd)) * 2;
    var pv = rk.mqa_v + row_off * @as(usize, @intCast(hd)) * 2;
    var pikr: u64 = if (has_idx) rk.idx_k_raw + row_off * @as(usize, @intCast(idx_d)) * 2 else 0;
    var pikw: u64 = if (has_idx) m.idx_k_norm_w else 0;
    var pikb: u64 = if (has_idx) m.idx_k_norm_b else 0;
    var z0: u64 = 0; var z1: u64 = 0; var z2: u64 = 0; var z3: u64 = 0; var z4: u64 = 0; var z5: u64 = 0;
    var pkc = mc.k_cache; var pks = mc.k_scale; var pvc = mc.v_cache; var pvs = mc.v_scale;
    var pkic: u64 = if (has_idx) mc.k_idx_cache else 0;
    var pkis: u64 = if (has_idx) mc.k_idx_scale else 0;
    var pmeta = rk.d_step_meta; var pact: u64 = 0; var pskip: u64 = 0;
    var spos: i32 = 0; var pr = len; var phd = hd; var pid = idx_d; var pd = dim;
    var peps: f32 = eng.cfg.dsa.norm_eps; var pind: i32 = 0;
    var args = [_]?*anyopaque{
        &pk, &pv, &pikr, &pikw, &pikb, &z0, &z1, &z2, &z3, &z4, &z5, &pkc, &pks, &pvc, &pvs,
        &pkic, &pkis, &pmeta, &pact, &pskip, &spos, &pr, &phd, &pid, &pd, &peps, &pind,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w17.mqa_ln_kv_write_fused, .{ @intCast(len), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

fn runMqaBatchPrefillRank(eng: anytype, rk: anytype, l: *const types.LayerWeights, jobs: []*PrefillJob, plan: *const BatchPrefillPlan, rows: i32, has_idx: bool, dim: i32) !void {
    const m = &l.mqa;
    const q_total: i32 = @intCast(rk.dims.mqa_heads * eng.cfg.head_dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_h: i32 = @intCast(eng.cfg.dsa.n_heads);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const pscale_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));

    const fbf = try ops_w20.tryMqaBf16MultiW20(eng, rk, m, rows, hd, idx_d, idx_h, dim, has_idx, false);
    if (fbf == .fused_kv_and_idx) {
        try hip_ops.gemvLinearRows(eng, rk, m.wq, rk.norm_buf, rk.mqa_q, rows, q_total, dim, false);
    } else {
        try hip_ops.gemvLinearMulti(eng, rk, &.{ m.wq, m.wk, m.wv }, rk.norm_buf, &.{ rk.mqa_q, rk.mqa_k, rk.mqa_v }, &.{ q_total, hd, hd }, rows, dim);
        if (has_idx and fbf == .none) try hip_ops.gemvBf16Rows(eng, rk, m.idx_wk, rk.norm_buf, rk.idx_k_raw, rows, idx_d, dim, false);
    }
    const h_blks: u32 = @intCast((rk.dims.mqa_heads + 7) / 8);
    const h_blks_16: u32 = @intCast((rk.dims.mqa_heads + 15) / 16);
    for (jobs, 0..) |j, b| {
        const off = plan.row_off[b];
        const len: i32 = @intCast(plan.row_len[b]);
        const mc = &rk.slots[j.slot].mqa_caches[l.mqa_state_idx];
        try launchMqaKvWriteSlice(eng, rk, m, mc, off, len, has_idx, dim);
        var pq = rk.mqa_q + off * @as(usize, @intCast(q_total)) * 2;
        var pkc = mc.k_cache; var pks = mc.k_scale; var pvc = mc.v_cache; var pvs = mc.v_scale;
        var ptopk: u64 = 0; var po = rk.mqa_out + off * @as(usize, @intCast(q_total)) * 2;
        var spos: i32 = 0; var pr = len; var pnh: i32 = @intCast(rk.dims.mqa_heads);
        var phd = hd; var ptk: i32 = @intCast(eng.cfg.dsa.topk); var pscale = pscale_val;
        if (eng.policy.w15_mqa and hd == 256 and len >= 16) {
            var a = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &spos, &pr, &pnh, &phd, &ptk, &pscale };
            try eng.hip.launchOn(rk.stream, rk.k.w15.sparse_mqa_prefill_fp8_wmma, .{ @intCast(len), h_blks_16, 1 }, .{ 256, 1, 1 }, 0, &a);
        } else if (hd == 256) {
            var pmeta = rk.d_step_meta; var pact: u64 = 0; var pskip: u64 = 0; var pind: i32 = 0;
            var a = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &pmeta, &pact, &pskip, &spos, &pr, &pnh, &phd, &ptk, &pscale, &pind };
            try eng.hip.launchOn(rk.stream, rk.k.w17.sparse_mqa_exact, .{ @intCast(len), h_blks, 1 }, .{ 256, 1, 1 }, 0, &a);
        } else {
            var a = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &spos, &pr, &pnh, &phd, &ptk, &pscale };
            try eng.hip.launchOn(rk.stream, rk.k.sparse_mqa_prefill_fp8_fast, .{ @intCast(len), h_blks, 1 }, .{ 256, 1, 1 }, 0, &a);
        }
    }
    if (rk.dense_q_src == rk.mqa_out) rk.clearDenseQuant();
    try hip_ops.gemvLinearRows(eng, rk, m.wo, rk.mqa_out, rk.mixer_out, rows, dim, q_total, false);
}

fn runBatchMtpPrefillHistory(eng: anytype, jobs: []*PrefillJob, plan: *const BatchPrefillPlan) !void {
    var m_off: [max_prefill_batch]usize = @splat(0);
    var m_len: [max_prefill_batch]usize = @splat(0);
    var tot: usize = 0;
    var ids_i32: [8192]i32 = undefined;
    for (jobs, 0..) |j, b| {
        if (!j.prefill_mtp or j.token_ids.len <= 1) continue;
        const n = j.token_ids.len - 1;
        m_off[b] = tot;
        m_len[b] = n;
        for (j.token_ids[1..], 0..) |tid, i| ids_i32[tot + i] = @intCast(tid);
        tot += n;
    }
    if (tot == 0) return;
    const rows: i32 = @intCast(tot);
    const dim: i32 = @intCast(eng.cfg.dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const row_stream_b: u64 = @as(u64, eng.cfg.wide_residual.num_residuals) * @as(u64, eng.cfg.dim) * 4;
    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        for (jobs, 0..) |_, b| {
            if (m_len[b] == 0) continue;
            const s_ptr = rk.streams + @as(u64, plan.row_off[b]) * row_stream_b;
            const d_ptr = rk.norm_buf + m_off[b] * eng.cfg.dim * 2;
            try hip_ops.wideReadNormRows(eng, rk, s_ptr, rk.readout_logit, rk.final_norm, d_ptr, @intCast(m_len[b]));
        }
        try eng.hip.htodAsync(rk.prefill_token_ids, std.mem.sliceAsBytes(ids_i32[0..tot]), rk.stream);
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
            try eng.hip.launchOn(rk.stream, rk.k.concat2_bf16, .{ @intCast((tot * eng.cfg.dim + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &cargs);
        }
        try hip_ops.gemvLinearRows(eng, rk, rk.mtp.linear, rk.mtp_concat_buf, rk.ffn_out, rows, dim, dim * 2, false);
        try hip_ops.rmsNormRows(eng, rk, rk.ffn_out, rk.mtp.attn_norm, rk.norm_buf, rows, dim);
        const m = &rk.mtp.mqa;
        if (try ops_w20.tryMqaBf16MultiW20(eng, rk, m, rows, hd, idx_d, 0, dim, true, false) != .fused_kv_and_idx) {
            try hip_ops.gemvLinearRows(eng, rk, m.wk, rk.norm_buf, rk.mqa_k, rows, hd, dim, false);
            try hip_ops.gemvLinearRows(eng, rk, m.wv, rk.norm_buf, rk.mqa_v, rows, hd, dim, false);
            try hip_ops.gemvBf16Rows(eng, rk, m.idx_wk, rk.norm_buf, rk.idx_k_raw, rows, idx_d, dim, false);
        }
        for (jobs, 0..) |j, b| {
            if (m_len[b] == 0) continue;
            try launchMqaKvWriteSlice(eng, rk, m, &rk.slots[j.slot].mtp_mqa_cache, m_off[b], @intCast(m_len[b]), true, dim);
        }
    }
}

test "hip_batch_prefill: Wave 38C packing coalesces K=8 prompts cleanly within chunk cap and 2048 topk limit" {
    // 8 simultaneous x8 prompts (e.g. 128..384 tokens) pack into ONE single 40-layer pass (8x weight-read cut!).
    const x8_lens = [_]usize{ 128, 256, 192, 320, 160, 224, 288, 144 };
    const p8 = buildBatchPlan(&x8_lens, 4096, 2048);
    try std.testing.expectEqual(@as(usize, 8), p8.count);
    try std.testing.expectEqual(@as(usize, 1712), p8.total_rows);
    try std.testing.expectEqual(@as(usize, 0), p8.row_off[0]);
    try std.testing.expectEqual(@as(usize, 128), p8.row_off[1]);
    try std.testing.expectEqual(@as(usize, 1568), p8.row_off[7]);

    // Respects active-decode chunk cap (2048): packs first 3 prompts (1800 <= 2048), defers 4th (700) cleanly.
    const mid_lens = [_]usize{ 600, 600, 600, 700 };
    const pm = buildBatchPlan(&mid_lens, 2048, 2048);
    try std.testing.expectEqual(@as(usize, 3), pm.count);
    try std.testing.expectEqual(@as(usize, 1800), pm.total_rows);

    // Rejects len < 2 or len > topk (2048) cleanly so single-token / long-context stay on chunked path.
    const long_lens = [_]usize{ 3000, 100 };
    try std.testing.expectEqual(@as(usize, 0), buildBatchPlan(&long_lens, 4096, 2048).count);
}
