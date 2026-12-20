//! Mistral 5 HIP batched multi-slot decode (B = 2..16): shares dense, MoE, and lm_head weight reads.
const std = @import("std");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w19 = @import("hip_ops_w19.zig");
const ops_w20 = @import("hip_ops_w20.zig");
const hip_prefill = @import("hip_prefill.zig");
const comm = @import("hip_comm.zig");
const hip_graph = @import("hip_graph.zig");
const hip_dag = @import("hip_dag.zig");
const sampling = @import("hip_sampling.zig");
const pinned = @import("hip_pinned.zig");

pub const BatchItem = struct {
    slot: usize,
    token_id: u32,
    pos: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    rng: *std.Random.DefaultPrng,
};

/// Decodes `items.len` (`1..16`) slots in one batched pass (falls back per-slot if any exceeds hot VRAM).
pub fn forwardBatchDecode(eng: anytype, items: []const BatchItem, out_tokens: []u32) !void {
    if (items.len == 0) return;
    if (items.len == 1) {
        const it = items[0];
        out_tokens[0] = try eng.forwardTokenSlot(it.slot, it.token_id, it.pos, null, true, it.temperature, it.top_k, it.top_p, it.min_p, it.rng);
        return;
    }
    if (eng.cfg.head_dim != 256) {
        for (items, 0..) |x, i| {
            out_tokens[i] = try eng.forwardTokenSlot(x.slot, x.token_id, x.pos, null, true, x.temperature, x.top_k, x.top_p, x.min_p, x.rng);
        }
        return;
    }
    const is_tiered = (eng.policy.kv_mode != .device);
    if (is_tiered) {
        var any_cold = false;
        for (items) |it| {
            if (it.pos >= eng.ranks[0].slots[it.slot].slot_hot_tokens) { any_cold = true; break; }
        }
        if (any_cold) {
            var hot_items: [16]BatchItem = undefined;
            var hot_map: [16]usize = undefined;
            var n_hot: usize = 0;
            for (items, 0..) |x, i| {
                if (x.pos >= eng.ranks[0].slots[x.slot].slot_hot_tokens) {
                    out_tokens[i] = try eng.forwardTokenSlot(x.slot, x.token_id, x.pos, null, true, x.temperature, x.top_k, x.top_p, x.min_p, x.rng);
                } else {
                    hot_items[n_hot] = x;
                    hot_map[n_hot] = i;
                    n_hot += 1;
                }
            }
            if (n_hot > 0) {
                var hot_out: [16]u32 = undefined;
                try forwardBatchDecode(eng, hot_items[0..n_hot], hot_out[0..n_hot]);
                for (0..n_hot) |hi| out_tokens[hot_map[hi]] = hot_out[hi];
            }
            return;
        }
    }

    const B = items.len;
    var ids_i32: [16]i32 = undefined;
    var pos_arr: [16]i32 = undefined;
    var slot_arr: [16]usize = undefined;
    var any_stoch = false;
    for (items, 0..) |it, i| {
        try eng.normalizeGdpSlotToZero(it.slot);
        ids_i32[i] = @intCast(it.token_id);
        pos_arr[i] = @intCast(it.pos);
        slot_arr[i] = it.slot;
        if (it.temperature > 0.0) any_stoch = true;
    }

    const n_gdp = eng.cfg.countKind(.gdp);
    const n_mqa = eng.cfg.countKind(.sparse_mqa);
    if (n_gdp > 64 or n_mqa > 32) return error.TooManyLayers;
    const sig = pinned.slotListSig(slot_arr[0..B], 1);
    const need_ptrs = (eng.last_batch_sig != sig);
    const bank: usize = @intCast(eng.batch_ping & 1);
    eng.batch_ping +%= 1;
    const bank_off: usize = bank * pinned.batch_bank_stride;
    var gdp_ptrs: [2][64 * 4 * 16]u64 = undefined;
    var mqa_ptrs: [2][32 * 6 * 16]u64 = undefined;
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        const hb = rk.batch_meta_host.host[bank_off .. bank_off + pinned.batch_bank_stride];
        const b_ids = std.mem.sliceAsBytes(ids_i32[0..B]);
        const b_pos = std.mem.sliceAsBytes(pos_arr[0..B]);
        @memcpy(hb[0..b_ids.len], b_ids);
        @memcpy(hb[128 .. 128 + b_pos.len], b_pos);
        try eng.hip.htodAsync(rk.prefill_token_ids, hb[0..b_ids.len], rk.stream);
        try eng.hip.htodAsync(rk.batch_pos, hb[128 .. 128 + b_pos.len], rk.stream);
        if (need_ptrs) {
            for (0..n_gdp) |gi| {
                const base = gi * 4 * B;
                for (items, 0..) |it, b| {
                    const st = &rk.slots[it.slot].gdp_states[gi];
                    gdp_ptrs[ri][base + b] = st.q_conv;
                    gdp_ptrs[ri][base + B + b] = st.k_conv;
                    gdp_ptrs[ri][base + 2 * B + b] = st.v_conv;
                    gdp_ptrs[ri][base + 3 * B + b] = st.s_mat;
                }
            }
            for (0..n_mqa) |mi| {
                const base = mi * 6 * B;
                for (items, 0..) |it, b| {
                    const mc = &rk.slots[it.slot].mqa_caches[mi];
                    mqa_ptrs[ri][base + b * 6 + 0] = mc.k_cache;
                    mqa_ptrs[ri][base + b * 6 + 1] = mc.k_scale;
                    mqa_ptrs[ri][base + b * 6 + 2] = mc.v_cache;
                    mqa_ptrs[ri][base + b * 6 + 3] = mc.v_scale;
                    mqa_ptrs[ri][base + b * 6 + 4] = mc.k_idx_cache;
                    mqa_ptrs[ri][base + b * 6 + 5] = mc.k_idx_scale;
                }
            }
            if (n_gdp > 0) {
                const bg = std.mem.sliceAsBytes(gdp_ptrs[ri][0 .. n_gdp * 4 * B]);
                @memcpy(hb[1024 .. 1024 + bg.len], bg);
                try eng.hip.htodAsync(rk.batch_gdp_ptrs, hb[1024 .. 1024 + bg.len], rk.stream);
            }
            if (n_mqa > 0) {
                const bm = std.mem.sliceAsBytes(mqa_ptrs[ri][0 .. n_mqa * 6 * B]);
                @memcpy(hb[33792 .. 33792 + bm.len], bm);
                try eng.hip.htodAsync(rk.batch_mqa_ptrs, hb[33792 .. 33792 + bm.len], rk.stream);
            }
        }
    }
    eng.last_batch_sig = sig;
    eng.last_batch_mtp_sig = 0;

    var max_seq_len: usize = 0;
    for (items[0..B]) |it| max_seq_len = @max(max_seq_len, @as(usize, it.pos) + 1);
    const all_short = max_seq_len <= eng.cfg.dsa.topk;
    const use_graph = eng.policy.graphs and eng.policy.shm_ar and B >= 2 and B <= 16;
    if (use_graph) {
        try hip_graph.runBatchDecodeGraph(eng, B, any_stoch, all_short, runBatchBodyGraphable);
    } else {
        const prev_skip = eng.capture_skip_dsa_indexer;
        eng.capture_skip_dsa_indexer = all_short;
        defer eng.capture_skip_dsa_indexer = prev_skip;
        try runBatchBody(eng, B, any_stoch);
    }

    if (any_stoch) {
        const k: usize = sampling.gpu_topk_k;
        var all_vals: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]f32 = undefined;
        var all_ids: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]i32 = undefined;
        try pinned.readTopkRows(eng, 0, B, false, &all_vals, &all_ids);
        var row_vals: [sampling.max_merged_cands]f32 = undefined;
        var row_ids: [sampling.max_merged_cands]i32 = undefined;
        for (items, 0..) |it, r| {
            var count: usize = 0;
            for (0..eng.ranks.len) |ri| {
                @memcpy(row_vals[count .. count + k], all_vals[ri][r * k .. (r + 1) * k]);
                @memcpy(row_ids[count .. count + k], all_ids[ri][r * k .. (r + 1) * k]);
                count += k;
            }
            const dist = sampling.buildTopKDist(row_vals[0..count], row_ids[0..count], it.temperature, it.top_k, it.top_p, it.min_p);
            out_tokens[r] = dist.sample(it.rng);
        }
    } else {
        try pinned.readArgmaxRows(eng, B, false, out_tokens[0..B]);
    }
}

/// Capturable body for TP2 B=2..16 batched decode (reads pre-uploaded GPU meta/ptr buffers).
pub fn runBatchBodyGraphable(eng: anytype, B: usize, any_stoch: bool) !void {
    return runBatchBody(eng, B, any_stoch);
}

fn runBatchBody(eng: anytype, B: usize, any_stoch: bool) !void {
    const rows: i32 = @intCast(B);
    const dim: i32 = @intCast(eng.cfg.dim);
    const nres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);

    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        var ptids = rk.prefill_token_ids;
        var pvemb: u64 = 0;
        var pvmap: u64 = 0;
        var pst = rk.streams;
        var pr = rows;
        var pnres = nres;
        var pd = dim;
        const grid = .{ @as(u32, @intCast(rows)), (eng.cfg.dim + 255) / 256, 1 };
        if (rk.tok_embed_i8w32 != 0 and rk.tok_embed_i8w32_scales != 0) {
            var pqw = rk.tok_embed_i8w32;
            var psc = rk.tok_embed_i8w32_scales;
            var args = [_]?*anyopaque{ &pqw, &psc, &ptids, &pvemb, &pvmap, &pst, &pr, &pnres, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.embed_init_i8w32_rows, grid, .{ 256, 1, 1 }, 0, &args);
        } else if (rk.tok_embed_qweight != 0 and rk.tok_embed_scale != 0) {
            var pqw = rk.tok_embed_qweight;
            var psc = rk.tok_embed_scale;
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
    for (0..eng.cfg.layers.len) |li| {
        const spec = eng.cfg.layers[li];
        const is_last = (li + 1 == eng.cfg.layers.len);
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
                if (spec.ffn == .moe or !prefetched_first) {
                    const next_m = if (mixer == .gdp) l.gdp.wq else l.mqa.wq;
                    try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, l.attn_conn.read_logit, l.attn_norm, rk.norm_buf, next_m, true, rows);
                }
                if (coal_moe) {
                    const Ctx = struct { eng: @TypeOf(eng), rk: @TypeOf(rk), l: *const types.LayerWeights, mixer: @TypeOf(mixer), B: usize, rows: i32, dim: i32, has_idx: bool, use_sp: bool };
                    const fns = struct {
                        fn runMix(c: Ctx) !void {
                            switch (c.mixer) {
                                .gdp => try runGdpBatchRank(c.eng, c.rk, c.l, c.B, c.rows, c.dim),
                                .sparse_mqa => try runMqaBatchRank(c.eng, c.rk, &c.l.mqa, c.l.mqa_state_idx, c.B, c.rows, c.has_idx, c.use_sp, c.dim),
                                else => {},
                            }
                        }
                        fn runMoe(c: Ctx) !void { try hip_prefill.runMoePrefillRoutedRank(c.eng, c.rk, &c.l.moe, c.rk.shortcut_buf, c.rows, c.dim); }
                    };
                    const is_gdp = (mixer == .gdp);
                    try hip_dag.runCoalMoeDag(eng, rk, &l.moe, rows, is_gdp, !is_gdp and !eng.capture_skip_dsa_indexer, Ctx{ .eng = eng, .rk = rk, .l = l, .mixer = mixer, .B = B, .rows = rows, .dim = dim, .has_idx = spec.has_indexer, .use_sp = spec.use_sparse }, fns.runMix, fns.runMoe);
                } else {
                    switch (mixer) {
                        .gdp => try runGdpBatchRank(eng, rk, l, B, rows, dim),
                        .sparse_mqa => try runMqaBatchRank(eng, rk, &l.mqa, l.mqa_state_idx, B, rows, spec.has_indexer, spec.use_sparse, dim),
                        else => {},
                    }
                }
            }
            prefetched_first = false;
            if (coal_moe and fused) {
                try comm.launchFusedArPairWres(eng, rows, li, rows * latent);
                ffn_prefetched = true;
            } else if (coal_moe) {
                if (eng.world > 1) try eng.allReduceBf16Pair(rows * dim, .mixer_out, rows * latent, .latent_out);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    try hip_ops.wideWriteRows(eng, rk, rk.mixer_out, rk.layers[li].attn_conn, rows);
                }
            } else if (fused and spec.ffn != null) {
                try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, li, .ffn);
                ffn_prefetched = true;
            } else if (fused and !is_last) {
                const nxt = eng.cfg.layers[li + 1];
                if (nxt.ffn == .moe) { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, li + 1, .shortcut); prefetched_first = true; }
                else if (nxt.mixer != null) { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, li + 1, .attn); prefetched_first = true; }
                else if (nxt.ffn != null) { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, li + 1, .ffn); prefetched_first = true; }
                else try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, null, .none);
            } else if (fused and is_last) {
                try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, null, .final_readout);
                prefetched_first = true;
            } else {
                if (eng.world > 1) try eng.allReduceBf16(rows * dim, .mixer_out);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    try hip_ops.wideWriteRows(eng, rk, rk.mixer_out, rk.layers[li].attn_conn, rows);
                }
            }
        } else {
            ffn_prefetched = prefetched_first and spec.ffn != .moe;
            prefetched_first = false;
        }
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
                    .moe => {
                        if (coal_moe) {
                            try hip_prefill.runMoePrefillSharedAndCombine(eng, rk, &l.moe, rk.ffn_in, rows, dim);
                        } else {
                            try hip_prefill.runMoePrefillRoutedRank(eng, rk, &l.moe, rk.shortcut_buf, rows, dim);
                        }
                    },
                    else => {},
                }
            }
            if (ffn == .moe and !coal_moe) {
                if (eng.world > 1) try eng.allReduceBf16(rows * latent, .latent_out);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    try hip_prefill.runMoePrefillSharedAndCombine(eng, rk, &rk.layers[li].moe, rk.ffn_in, rows, dim);
                }
            }
            if (fused and !is_last) {
                const nxt = eng.cfg.layers[li + 1];
                if (nxt.ffn == .moe) {
                    try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, li + 1, .shortcut);
                    prefetched_first = true;
                } else if (nxt.mixer != null) {
                    try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, li + 1, .attn);
                    prefetched_first = true;
                } else if (nxt.ffn != null) {
                    try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, li + 1, .ffn);
                    prefetched_first = true;
                } else {
                    try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, null, .none);
                }
            } else if (fused and is_last) {
                try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, null, .final_readout);
                prefetched_first = true;
            } else {
                if (eng.world > 1) try eng.allReduceBf16(rows * dim, .ffn_out);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    try hip_ops.wideWriteRows(eng, rk, rk.ffn_out, rk.layers[li].ffn_conn, rows);
                }
            }
        }
    }

    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        if (!prefetched_first) try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, rk.readout_logit, rk.final_norm, rk.norm_buf, rk.lm_head, false, rows);
        const v_sh: i32 = @intCast(rk.dims.vocab_shard);
        try hip_ops.gemvLinearRows(eng, rk, rk.lm_head, rk.norm_buf, rk.logits_f32_buf, rows, v_sh, dim, true);
        if (any_stoch) {
            try hip_ops.launchTopkFast(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start), @intCast(sampling.gpu_topk_k));
        } else {
            try hip_ops.launchArgmaxFast(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start));
        }
    }
}

fn runGdpBatchRank(eng: anytype, rk: anytype, l: *const types.LayerWeights, B: usize, rows: i32, dim: i32) !void {
    const g = &l.gdp;
    const nh: i32 = @intCast(rk.dims.gdp_heads);
    const q_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.qk_head_dim));
    const k_dim: i32 = q_dim * @as(i32, @intCast(eng.cfg.gdp.num_householder));
    const v_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder));
    const o_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim));
    const nb: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.num_householder));

    try hip_ops.gemvLinearMulti(eng, rk, &.{ g.wq, g.wk, g.wv, g.wo_gate }, rk.norm_buf, &.{ rk.gdp_q, rk.gdp_k, rk.gdp_v, rk.gdp_gate }, &.{ q_dim, k_dim, v_dim, o_dim }, rows, dim);
    if (!try ops_w19.runGdpBatchFusedW19(eng, rk, l, B, 1, rows, dim, false)) {
        {
            var pwd = g.w_decay; var pwb = g.w_beta; var px = rk.norm_buf; var pa = g.a_log; var pb = g.dt_bias;
            var pg = rk.gdp_g; var pbo = rk.gdp_beta_logit; var pr = rows; var pnh = nh; var pnb = nb; var pd = dim;
            var lb: f32 = eng.cfg.gdp.effectiveLowerBound();
            var args = [_]?*anyopaque{ &pwd, &pwb, &px, &pa, &pb, &pg, &pbo, &pr, &pnh, &pnb, &pd, &lb };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_decay_beta_fused, .{ @intCast(nh + nb), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        }
        const gbase = rk.batch_gdp_ptrs + l.gdp_state_idx * 4 * B * 8;
        {
            var pq = rk.gdp_q; var pp = gbase; var pw = g.q_conv1d; var po = rk.gdp_q_c; var pb = rows; var pc = q_dim;
            var a1 = [_]?*anyopaque{ &pq, &pp, &pw, &po, &pb, &pc };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_conv1d_silu_batch, .{ @intCast(@divTrunc(q_dim + 255, 256)), @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &a1);
            var pk = rk.gdp_k; var ppk = gbase + B * 8; var pwk = g.k_conv1d; var pok = rk.gdp_k_c; var pck = k_dim;
            var a2 = [_]?*anyopaque{ &pk, &ppk, &pwk, &pok, &pb, &pck };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_conv1d_silu_batch, .{ @intCast(@divTrunc(k_dim + 255, 256)), @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &a2);
            var pv = rk.gdp_v; var ppv = gbase + 2 * B * 8; var pwv = g.v_conv1d; var pov = rk.gdp_v_c; var pcv = v_dim;
            var a3 = [_]?*anyopaque{ &pv, &ppv, &pwv, &pov, &pb, &pcv };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_conv1d_silu_batch, .{ @intCast(@divTrunc(v_dim + 255, 256)), @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &a3);
        }
        {
            var psp = gbase + 3 * B * 8; var pq = rk.gdp_q_c; var pk = rk.gdp_k_c; var pv = rk.gdp_v_c;
            var pg = rk.gdp_g; var pbl = rk.gdp_beta_logit; var po = rk.gdp_out; var pb = rows; var pnh = nh;
            var pqk: i32 = @intCast(eng.cfg.gdp.qk_head_dim); var pvd: i32 = @intCast(eng.cfg.gdp.v_head_dim); var phh: i32 = @intCast(eng.cfg.gdp.num_householder);
            var args = [_]?*anyopaque{ &psp, &pq, &pk, &pv, &pg, &pbl, &po, &pb, &pnh, &pqk, &pvd, &phh };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_decode_vsplit_batch, .{ @intCast(nh), 4, @intCast(rows) }, .{ 64, 1, 1 }, 0, &args);
        }
        try ops_w15.gdpGatedRmsNormForWo(eng, rk, g, rows, nh, o_dim, false);
    }
    try hip_ops.gemvLinearRows(eng, rk, g.wo, rk.gdp_norm_out, rk.mixer_out, rows, dim, o_dim, false);
}

fn runMqaBatchRank(eng: anytype, rk: anytype, m: *const types.SparseMqaWeights, mqa_idx: usize, B: usize, rows: i32, has_indexer: bool, use_sparse: bool, dim: i32) !void {
    const mbase = rk.batch_mqa_ptrs + mqa_idx * 6 * B * 8;
    try ops_w19.runMqaBatchFusedW19(eng, rk, m, mbase, rows, has_indexer, use_sparse, dim);
}
