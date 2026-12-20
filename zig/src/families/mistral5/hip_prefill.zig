//! Mistral 5 HIP batched prompt prefill (M <= 32): activates gfx1201 exl3_int8 WMMA + 32x fewer TP2 AllReduces.
const std = @import("std");
const kv_nvme = @import("kv_nvme.zig");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w16 = @import("hip_ops_w16.zig");
const ops_w17 = @import("hip_ops_w17.zig");
const ops_w18 = @import("hip_ops_w18.zig");
const ops_w19 = @import("hip_ops_w19.zig");
const ops_w20 = @import("hip_ops_w20.zig");
const ops_w35 = @import("hip_ops_w35.zig");
const ops_w41 = @import("hip_ops_w41.zig");
const hip_graph = @import("hip_graph.zig");
const hip_dag = @import("hip_dag.zig");
const comm = @import("hip_comm.zig");
const comm_p2p = @import("hip_comm_p2p.zig");
const kv_tiered = @import("hip_kv_tiered.zig");
const hip_mtp = @import("hip_mtp.zig");
const sampling = @import("hip_sampling.zig");

/// Runs one chunk of tokens through all transformer layers (prompt prefill and batched MTP verify).
pub fn runChunkLayers(eng: anytype, slot: usize, token_ids: []const u32, start_pos: u32, vision_bf16_rows: ?[]const u8, vision_row_map: ?[]const i32, snap_gdp: bool, indirect_meta: bool) !void {
    if (token_ids.len == 0) return error.EmptyPrefillChunk;
    const rows: i32 = @intCast(token_ids.len);
    const dim: i32 = @intCast(eng.cfg.dim);
    const nres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    const has_vis = (vision_bf16_rows != null and vision_row_map != null and vision_bf16_rows.?.len > 0);
    const is_tiered = (eng.policy.kv_mode != .device);
    const slot_hot = eng.ranks[0].slots[slot].slot_hot_tokens;
    const use_hot_vram = indirect_meta or !is_tiered or (start_pos + @as(u32, @intCast(rows)) <= slot_hot);

    var ids_i32: [8192]i32 = undefined;
    if (!indirect_meta) for (token_ids, 0..) |t, i| { ids_i32[i] = @intCast(t); };

    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        if (!indirect_meta) {
            try eng.hip.htodAsync(rk.prefill_token_ids, std.mem.sliceAsBytes(ids_i32[0..token_ids.len]), rk.stream);
            if (has_vis) { try eng.hip.htodAsync(rk.prefill_vis_map, std.mem.sliceAsBytes(vision_row_map.?[0..token_ids.len]), rk.stream); try eng.hip.htodAsync(rk.prefill_vis_embeds, vision_bf16_rows.?, rk.stream); }
        }
        var ptids = rk.prefill_token_ids; var pvemb: u64 = if (has_vis) rk.prefill_vis_embeds else 0;
        var pvmap: u64 = if (has_vis) rk.prefill_vis_map else 0; var pst = rk.streams;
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

    const exact_ind = indirect_meta and !snap_gdp;
    const fused = comm.canFuseArWres(eng, rows); const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    var prefetched_first = false; var prefetched_attn = false;
    for (0..eng.cfg.layers.len) |li| {
        const spec = eng.cfg.layers[li]; const is_last = (li + 1 == eng.cfg.layers.len);
        const next_read: enum { none, attn, ffn, shortcut } = if (is_last) .none else if (eng.cfg.layers[li + 1].ffn == .moe) .shortcut else if (eng.cfg.layers[li + 1].mixer != null) .attn else if (eng.cfg.layers[li + 1].ffn != null) .ffn else .none;
        const coal_moe = (spec.ffn == .moe and spec.mixer != null);

        if (spec.ffn == .moe and !prefetched_first) {
            for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); const l = &rk.layers[li]; try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, rk.shortcut_buf, .{}, true, rows); }
        }
        var ffn_prefetched = false;
        if (spec.mixer) |mixer| {
            const rows_u: usize = @intCast(rows);
            const shard_idx = (mixer == .sparse_mqa and spec.has_indexer and spec.use_sparse and !indirect_meta and eng.world == 2 and eng.p2p_enabled and rows >= 64 and eng.cfg.dsa.head_dim == 128 and @as(usize, start_pos) + rows_u > eng.cfg.dsa.topk);
            if (coal_moe and (mixer != .sparse_mqa or use_hot_vram) and comm_p2p.canOverlapPrefillP2p(eng, rows, latent)) {
                const off_b = std.mem.alignForward(usize, std.mem.alignForward(usize, rows_u * eng.cfg.dim, 16) + rows_u * 4, 16);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    const l = &rk.layers[li];
                    const next_m = if (mixer == .gdp) l.gdp.wq else l.mqa.wq;
                    try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, l.attn_conn.read_logit, l.attn_norm, rk.norm_buf, next_m, true, rows);
                    if (mixer == .gdp) try runGdpPrefillRank(eng, rk, l, &rk.slots[slot], rows, dim, snap_gdp, false, exact_ind) else try runMqaPrefillPrepRank(eng, rk, &l.mqa, &rk.slots[slot].mqa_caches[l.mqa_state_idx], slot, l.mqa_state_idx, start_pos, rows, spec.has_indexer, spec.use_sparse, true, indirect_meta, exact_ind, shard_idx, dim, false);
                }
                const rli: ?usize = if (is_last) null else li + 1;
                const rk_code: u8 = switch (next_read) { .none => 0, .attn => 1, .ffn => 2, .shortcut => 3 };
                const did_pipe = if (shard_idx) blk: {
                    const half = shardIdxSplit(start_pos, rows_u);
                    try comm_p2p.startTopkHalfP2p(eng, half, rows_u - half, eng.cfg.dsa.topk);
                    for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try runMoePrefillRoutedRank(eng, rk, &rk.layers[li].moe, rk.shortcut_buf, rows, dim); }
                    try comm_p2p.startFp8P2pChannel(eng, 1, rows, latent, off_b);
                    try comm_p2p.waitTopkHalfP2p(eng);
                    for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); const l = &rk.layers[li]; try runMqaHotAttnRank(eng, rk, &l.mqa, &rk.slots[slot].mqa_caches[l.mqa_state_idx], start_pos, rows, spec.use_sparse, indirect_meta, dim, false); }
                    try comm_p2p.startFp8P2pChannel(eng, 0, rows, dim, 0);
                    break :blk try comm_p2p.finishCoalMoeOverlapped(eng, li, rows, dim, latent, off_b, true, rli, rk_code);
                } else blk: {
                    try comm_p2p.startFp8P2pChannel(eng, 0, rows, dim, 0);
                    for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try runMoePrefillRoutedRank(eng, rk, &rk.layers[li].moe, rk.shortcut_buf, rows, dim); }
                    try comm_p2p.startFp8P2pChannel(eng, 1, rows, latent, off_b);
                    break :blk try comm_p2p.finishCoalMoeOverlapped(eng, li, rows, dim, latent, off_b, false, rli, rk_code);
                };
                prefetched_first = if (did_pipe) (rk_code != 0) else try comm.allReduceBf16WideWriteNext(eng, rows, .ffn_out, li, true, rli, rk_code);
                continue;
            }
            const gdp_o_d: i32 = @intCast(eng.ranks[0].dims.gdp_heads * eng.cfg.gdp.v_head_dim);
            const mqa_o_d: i32 = @intCast(eng.ranks[0].dims.mqa_heads * eng.cfg.head_dim);
            const pipe_gdp = (!coal_moe and !fused and mixer == .gdp and comm_p2p.canOverlapOutAr(eng, eng.ranks[0].layers[li].gdp.wo, rows, gdp_o_d));
            const pipe_mqa = (!coal_moe and !fused and mixer == .sparse_mqa and use_hot_vram and comm_p2p.canOverlapOutAr(eng, eng.ranks[0].layers[li].mqa.wo, rows, mqa_o_d));
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                if (!prefetched_attn and (spec.ffn == .moe or !prefetched_first)) {
                    const next_m = if (mixer == .gdp) l.gdp.wq else l.mqa.wq;
                    try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, l.attn_conn.read_logit, l.attn_norm, rk.norm_buf, next_m, true, rows);
                }
                const inline_moe = coal_moe and (mixer != .sparse_mqa or (use_hot_vram and !shard_idx));
                if (inline_moe) {
                    const Ctx = struct { eng: @TypeOf(eng), rk: @TypeOf(rk), l: *const types.LayerWeights, mixer: @TypeOf(mixer), slot: usize, start_pos: u32, rows: i32, dim: i32, snap_gdp: bool, pipe_gdp: bool, pipe_mqa: bool, exact_ind: bool, has_idx: bool, use_sp: bool, use_hot: bool, ind_meta: bool, shard_idx: bool };
                    const fns = struct {
                        fn runMix(c: Ctx) !void {
                            switch (c.mixer) {
                                .gdp => try runGdpPrefillRank(c.eng, c.rk, c.l, &c.rk.slots[c.slot], c.rows, c.dim, c.snap_gdp, c.pipe_gdp, c.exact_ind),
                                .sparse_mqa => try runMqaPrefillPrepRank(c.eng, c.rk, &c.l.mqa, &c.rk.slots[c.slot].mqa_caches[c.l.mqa_state_idx], c.slot, c.l.mqa_state_idx, c.start_pos, c.rows, c.has_idx, c.use_sp, c.use_hot, c.ind_meta, c.exact_ind, c.shard_idx, c.dim, c.pipe_mqa),
                                else => {},
                            }
                        }
                        fn runMoe(c: Ctx) !void { try runMoePrefillRoutedRank(c.eng, c.rk, &c.l.moe, c.rk.shortcut_buf, c.rows, c.dim); }
                    };
                    const is_gdp = (mixer == .gdp);
                    const uses_mi = if (is_gdp) (!snap_gdp and !exact_ind and rows >= 32 and rk.wy_scratch != 0) else !eng.capture_skip_dsa_indexer;
                    try hip_dag.runCoalMoeDag(eng, rk, &l.moe, rows, is_gdp, uses_mi, Ctx{ .eng = eng, .rk = rk, .l = l, .mixer = mixer, .slot = slot, .start_pos = start_pos, .rows = rows, .dim = dim, .snap_gdp = snap_gdp, .pipe_gdp = pipe_gdp, .pipe_mqa = pipe_mqa, .exact_ind = exact_ind, .has_idx = spec.has_indexer, .use_sp = spec.use_sparse, .use_hot = use_hot_vram, .ind_meta = indirect_meta, .shard_idx = shard_idx }, fns.runMix, fns.runMoe);
                } else {
                    switch (mixer) {
                        .gdp => try runGdpPrefillRank(eng, rk, l, &rk.slots[slot], rows, dim, snap_gdp, pipe_gdp, exact_ind),
                        .sparse_mqa => try runMqaPrefillPrepRank(eng, rk, &l.mqa, &rk.slots[slot].mqa_caches[l.mqa_state_idx], slot, l.mqa_state_idx, start_pos, rows, spec.has_indexer, spec.use_sparse, use_hot_vram, indirect_meta, exact_ind, shard_idx, dim, pipe_mqa),
                        else => {},
                    }
                }
            }
            const shard_half: usize = if (shard_idx) shardIdxSplit(start_pos, rows_u) else 0;
            if (shard_idx and use_hot_vram) {
                try comm.exchangeTopkHalfPeers(eng, shard_half, rows_u - shard_half, eng.cfg.dsa.topk);
                for (eng.ranks) |*rk| {
                    try eng.hip.setDevice(rk.device_id);
                    const l = &rk.layers[li];
                    try runMqaHotAttnRank(eng, rk, &l.mqa, &rk.slots[slot].mqa_caches[l.mqa_state_idx], start_pos, rows, spec.use_sparse, indirect_meta, dim, pipe_mqa);
                    if (coal_moe) try runMoePrefillRoutedRank(eng, rk, &l.moe, rk.shortcut_buf, rows, dim);
                }
            }
            if (mixer == .sparse_mqa and !use_hot_vram) {
                try comm.finishMqaTieredPrefillAllRanks(eng, li, slot, start_pos, rows, spec.has_indexer, spec.use_sparse, shard_idx, shard_half, dim);
                if (coal_moe) for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try runMoePrefillRoutedRank(eng, rk, &rk.layers[li].moe, rk.shortcut_buf, rows, dim); };
            }
            prefetched_first = false;
            prefetched_attn = false;
            if (pipe_gdp or pipe_mqa) {
                const okind: comm_p2p.Exl3OutKind = if (pipe_gdp) .gdp_wo else .mqa_wo;
                const ok_dim = if (pipe_gdp) gdp_o_d else mqa_o_d;
                if (spec.ffn != null) {
                    ffn_prefetched = try comm_p2p.runOutAndArWideWriteOverlapped(eng, li, okind, rows, ok_dim, li, 2);
                } else {
                    const rli: ?usize = if (is_last) null else li + 1;
                    const rk_code: u8 = switch (next_read) { .none => 0, .attn => 1, .ffn => 2, .shortcut => 3 };
                    prefetched_first = try comm_p2p.runOutAndArWideWriteOverlapped(eng, li, okind, rows, ok_dim, rli, rk_code);
                }
            } else if (coal_moe and fused) {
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
                    .none => if (!(is_last and snap_gdp and try ops_w35.tryLaunchReadoutSnapsP2pArWresW35(eng, rows, .mixer_out, li, false))) try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, null, .none),
                    .attn => { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, rli, .attn); prefetched_first = true; },
                    .ffn => { try comm.launchFusedArWres(eng, rows, .mixer_out, li, false, rli, .ffn); prefetched_first = true; },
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
                const rk_code: u8 = switch (next_read) { .none => 0, .attn => 1, .ffn => 2, .shortcut => 3 };
                prefetched_first = try comm.allReduceBf16WideWriteNext(eng, rows, .mixer_out, li, false, rli, rk_code);
            }
        } else { ffn_prefetched = prefetched_first and spec.ffn != .moe; prefetched_first = false; prefetched_attn = false; }
        if (spec.ffn) |ffn| {
            const inter_d: i32 = @intCast(eng.ranks[0].dims.dense_hidden);
            const pipe_dense = (ffn == .dense_ffn and !fused and comm_p2p.canOverlapOutAr(eng, eng.ranks[0].layers[li].dense_ffn.w2, rows, inter_d));
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const l = &rk.layers[li];
                if (!ffn_prefetched) {
                    const next_f = if (ffn == .dense_ffn) l.dense_ffn.w1 else l.moe.shared_w1;
                    try ops_w15.wideReadNormForLinear(eng, rk, rk.streams, l.ffn_conn.read_logit, l.ffn_norm, rk.ffn_in, next_f, false, rows);
                }
                switch (ffn) {
                    .dense_ffn => {
                        if (pipe_dense or !try ops_w20.runFfnW1Relu2W2W26(eng, rk, l.dense_ffn.w1, l.dense_ffn.w2, rk.ffn_in, rk.ffn_out, rows, inter_d, dim)) {
                            try hip_ops.gemvLinearRows(eng, rk, l.dense_ffn.w1, rk.ffn_in, rk.dense_inter, rows, inter_d, dim, false);
                            try ops_w15.clampedRelu2ForLinear(eng, rk, l.dense_ffn.w2, rk.dense_inter, rows, inter_d);
                            if (!pipe_dense) try hip_ops.gemvLinearRows(eng, rk, l.dense_ffn.w2, rk.dense_inter, rk.ffn_out, rows, dim, inter_d, false);
                        }
                    },
                    .moe => if (coal_moe) try runMoePrefillSharedAndCombine(eng, rk, &l.moe, rk.ffn_in, rows, dim) else try runMoePrefillRoutedRank(eng, rk, &l.moe, rk.shortcut_buf, rows, dim),
                    else => {},
                }
            }
            if (pipe_dense) {
                const rli: ?usize = if (is_last) null else li + 1;
                const rk_code: u8 = switch (next_read) { .none => 0, .attn => 1, .ffn => 2, .shortcut => 3 };
                prefetched_first = try comm_p2p.runOutAndArWideWriteOverlapped(eng, li, .dense_w2, rows, inter_d, rli, rk_code);
                continue;
            }
            if (ffn == .moe and !coal_moe) {
                if (eng.world > 1) try eng.allReduceBf16(rows * latent, .latent_out);
                for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try runMoePrefillSharedAndCombine(eng, rk, &rk.layers[li].moe, rk.ffn_in, rows, dim); }
            }
            if (fused) {
                const rli: ?usize = if (is_last) null else li + 1;
                switch (next_read) {
                    .none => if (!(is_last and snap_gdp and try ops_w35.tryLaunchReadoutSnapsP2pArWresW35(eng, rows, .ffn_out, li, true))) try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, null, .none),
                    .attn => { try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, rli, .attn); prefetched_first = true; },
                    .ffn => { try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, rli, .ffn); prefetched_first = true; },
                    .shortcut => {
                        if (try ops_w35.tryLaunchDualReadP2pArWresW35(eng, rows, .ffn_out, li, true, rli.?)) {
                            prefetched_first = true; prefetched_attn = true;
                        } else { try comm.launchFusedArWres(eng, rows, .ffn_out, li, true, rli, .shortcut); prefetched_first = true; }
                    },
                }
            } else {
                const rli: ?usize = if (is_last) null else li + 1;
                const rk_code: u8 = switch (next_read) { .none => 0, .attn => 1, .ffn => 2, .shortcut => 3 };
                prefetched_first = try comm.allReduceBf16WideWriteNext(eng, rows, .ffn_out, li, true, rli, rk_code);
            }
        }
    }
}

/// Runs one chunk of prompt tokens across TP ranks using batched EXL3/MXFP4 WMMA and GDP-3 chunking.
pub fn forwardPrefillChunk(eng: anytype, slot: usize, token_ids: []const u32, start_pos: u32, vision_bf16_rows: ?[]const u8, vision_row_map: ?[]const i32, mtp_next_ids: ?[]const u32, compute_logits: bool, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng) !u32 {
    const use_graph = compute_logits and vision_bf16_rows == null and hip_graph.canUseSmallPrefillGraph(eng, slot, start_pos, token_ids.len);
    const tok = if (use_graph)
        try hip_graph.runSmallPrefillGraph(eng, slot, token_ids, start_pos, temperature, top_k, top_p, min_p, rng)
    else blk: {
        try runChunkLayers(eng, slot, token_ids, start_pos, vision_bf16_rows, vision_row_map, false, false);
        break :blk if (compute_logits) try sampleLastPrefillRow(eng, slot, @intCast(token_ids.len), temperature, top_k, top_p, min_p, rng) else 0;
    };
    if (eng.mtp_enabled) { if (mtp_next_ids) |nids| if (nids.len > 0) try hip_mtp.runMtpPrefillHistory(eng, slot, start_pos, nids); }
    return tok;
}

/// Computes logits and samples token #0 from the last row of `rk.streams` immediately after `runChunkLayers`.
pub fn sampleLastPrefillRow(eng: anytype, slot: usize, rows: i32, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng) !u32 {
    const dim: i32 = @intCast(eng.cfg.dim); const need_topk = temperature > 0.0 and rng != null;
    const last_stream_off: u64 = @as(u64, @intCast(rows - 1)) * @as(u64, eng.cfg.wide_residual.num_residuals) * @as(u64, eng.cfg.dim) * 4;
    for (eng.ranks) |*rk| {
        rk.clearDenseQuant(); try eng.hip.setDevice(rk.device_id);
        try ops_w15.wideReadNormForLinear(eng, rk, rk.streams + last_stream_off, rk.readout_logit, rk.final_norm, rk.norm_buf, rk.lm_head, true, 1);
        if (rk.slots[slot].mtp_last_norm != 0) try eng.hip.dtodAsync(rk.slots[slot].mtp_last_norm, rk.norm_buf, eng.cfg.dim * 2, rk.stream);
        const v_sh: i32 = @intCast(rk.dims.vocab_shard);
        try hip_ops.gemvLinear(eng, rk, rk.lm_head, rk.norm_buf, rk.logits_f32_buf, v_sh, dim, true);
        if (need_topk) try hip_ops.launchTopkFast(eng, rk, 1, v_sh, @intCast(rk.dims.vocab_start), @intCast(sampling.gpu_topk_k)) else try hip_ops.launchArgmaxFast(eng, rk, 1, v_sh, @intCast(rk.dims.vocab_start));
    }
    if (!need_topk) return eng.readDistributedArgmax();
    const dist = try eng.readDistributedTopKDist(0, temperature, top_k, top_p, min_p);
    return dist.sample(rng.?);
}

fn shardIdxSplit(start_pos: u32, rows: usize) usize {
    if (rows <= 128) return rows / 2;
    const s: f64 = @floatFromInt(start_pos); const r: f64 = @floatFromInt(rows);
    const h: usize = @intFromFloat(@max(64.0, @sqrt(s * s + s * r + 0.5 * r * r) - s));
    return std.math.clamp((h + 32) & ~@as(usize, 63), 64, rows - 64);
}

fn runGdpPrefillRank(eng: anytype, rk: anytype, l: *const types.LayerWeights, sl: *const types.RankSlot, rows: i32, dim: i32, snap_gdp: bool, skip_wo: bool, exact_ind: bool) !void {
    const g = &l.gdp;
    const st = &sl.gdp_states[l.gdp_state_idx];
    const nh: i32 = @intCast(rk.dims.gdp_heads); const q_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.qk_head_dim));
    const k_dim: i32 = q_dim * @as(i32, @intCast(eng.cfg.gdp.num_householder));
    const v_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder));
    const o_dim: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.v_head_dim)); const nb: i32 = nh * @as(i32, @intCast(eng.cfg.gdp.num_householder));

    try hip_ops.gemvLinearMulti(eng, rk, &.{ g.wq, g.wk, g.wv, g.wo_gate }, rk.norm_buf, &.{ rk.gdp_q, rk.gdp_k, rk.gdp_v, rk.gdp_gate }, &.{ q_dim, k_dim, v_dim, o_dim }, rows, dim);
    if (try ops_w17.runGdpNonGemmFusedW17(eng, rk, l, sl, rows, dim, snap_gdp)) {
        if (!skip_wo) try hip_ops.gemvLinearRows(eng, rk, g.wo, rk.gdp_norm_out, rk.mixer_out, rows, dim, o_dim, false);
        return;
    }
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
        const tot: u32 = @intCast(rows * nh);
        try eng.hip.launchOn(rk.stream, rk.k.gdp_log_decay, .{ (tot + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    if (exact_ind) {
        var qi = rk.gdp_q; var qs = st.q_conv; var qw = g.q_conv1d; var qo = rk.gdp_q_c; var qd = q_dim;
        var ki = rk.gdp_k; var ks = st.k_conv; var kw = g.k_conv1d; var ko = rk.gdp_k_c; var kd = k_dim;
        var vi = rk.gdp_v; var vs = st.v_conv; var vw = g.v_conv1d; var vo = rk.gdp_v_c; var vd = v_dim;
        var pmeta = rk.d_step_meta; var pr = rows;
        var args = [_]?*anyopaque{ &qi, &qs, &qw, &qo, &qd, &ki, &ks, &kw, &ko, &kd, &vi, &vs, &vw, &vo, &vd, &pmeta, &pr };
        try eng.hip.launchOn(rk.stream, rk.k.w15.w18_gdp_conv1d_silu_ind_qkv, .{ @intCast(@divTrunc(q_dim + k_dim + v_dim + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    } else if (snap_gdp or rows < 32) {
        var qi = rk.gdp_q; var qs = st.q_conv; var qsn: u64 = if (snap_gdp) st.q_conv_snaps else 0; var qw = g.q_conv1d; var qo = rk.gdp_q_c; var qd = q_dim;
        var ki = rk.gdp_k; var ks = st.k_conv; var ksn: u64 = if (snap_gdp) st.k_conv_snaps else 0; var kw = g.k_conv1d; var ko = rk.gdp_k_c; var kd = k_dim;
        var vi = rk.gdp_v; var vs = st.v_conv; var vsn: u64 = if (snap_gdp) st.v_conv_snaps else 0; var vw = g.v_conv1d; var vo = rk.gdp_v_c; var vd = v_dim;
        var pr = rows;
        var args = [_]?*anyopaque{ &qi, &qs, &qsn, &qw, &qo, &qd, &ki, &ks, &ksn, &kw, &ko, &kd, &vi, &vs, &vsn, &vw, &vo, &vd, &pr };
        try eng.hip.launchOn(rk.stream, rk.k.gdp_conv1d_silu_rows_snap_qkv, .{ @intCast(@divTrunc(q_dim + k_dim + v_dim + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    } else if ((q_dim & 7) == 0 and (k_dim & 7) == 0 and (v_dim & 7) == 0 and rk.k.w17.w22_gdp_conv1d_silu_qkv_prefill != null) {
        var qi = rk.gdp_q; var qs = st.q_conv; var qw = g.q_conv1d; var qo = rk.gdp_q_c; var qd = q_dim;
        var ki = rk.gdp_k; var ks = st.k_conv; var kw = g.k_conv1d; var ko = rk.gdp_k_c; var kd = k_dim;
        var vi = rk.gdp_v; var vs = st.v_conv; var vw = g.v_conv1d; var vo = rk.gdp_v_c; var vd = v_dim; var pr = rows;
        var args = [_]?*anyopaque{ &qi, &qs, &qw, &qo, &qd, &ki, &ks, &kw, &ko, &kd, &vi, &vs, &vw, &vo, &vd, &pr };
        const gx: u32 = (@as(u32, @intCast(@divExact(q_dim + k_dim + v_dim, 8))) + 31) / 32;
        const gy: u32 = @intCast(@divTrunc(rows + 63, 64));
        try eng.hip.launchOn(rk.stream, rk.k.w17.w22_gdp_conv1d_silu_qkv_prefill, .{ gx, gy, 1 }, .{ 32, 1, 1 }, 0, &args);
    } else {
        try hip_ops.conv1dSiluRows(eng, rk, rk.gdp_q, st.q_conv, g.q_conv1d, rk.gdp_q_c, rows, q_dim);
        try hip_ops.conv1dSiluRows(eng, rk, rk.gdp_k, st.k_conv, g.k_conv1d, rk.gdp_k_c, rows, k_dim);
        try hip_ops.conv1dSiluRows(eng, rk, rk.gdp_v, st.v_conv, g.v_conv1d, rk.gdp_v_c, rows, v_dim);
    }
    {
        var ps = st.s_mat + @as(u64, sl.gdp_cur_slot) * @as(u64, rk.dims.gdp_heads) * @as(u64, eng.cfg.gdp.qk_head_dim) * @as(u64, eng.cfg.gdp.v_head_dim) * 4; var psnap: u64 = if (snap_gdp) st.s_mat_snaps else 0;
        var pq = rk.gdp_q_c; var pk = rk.gdp_k_c; var pv = rk.gdp_v_c;
        var pg = rk.gdp_g; var pbl = rk.gdp_beta_logit; var po = rk.gdp_out;
        var pr = rows; var pnh = nh;
        var pqk: i32 = @intCast(eng.cfg.gdp.qk_head_dim); var pvd: i32 = @intCast(eng.cfg.gdp.v_head_dim); var phh: i32 = @intCast(eng.cfg.gdp.num_householder);
        if (exact_ind and pqk == 128 and pvd == 64 and phh == 3) {
            var pmeta = rk.d_step_meta;
            var args = [_]?*anyopaque{ &ps, &pq, &pk, &pv, &pg, &pbl, &po, &pmeta, &pr, &pnh };
            try eng.hip.launchOn(rk.stream, rk.k.w15.w18_gdp_prefill_wave32_ind, .{ @intCast(nh), 16, 1 }, .{ 32, 1, 1 }, 0, &args);
        } else if (!snap_gdp and rows >= 32 and pqk == 128 and pvd == 64 and phh == 3 and rk.wy_scratch != 0) {
            const nc: usize = @intCast(@divTrunc(rows + 15, 16)); const nh_u: usize = @intCast(nh);
            var wy_q = rk.wy_scratch; var wy_k = std.mem.alignForward(u64, wy_q + nc * nh_u * 16 * 128 * 2, 256);
            var wy_w = std.mem.alignForward(u64, wy_k + nc * nh_u * 48 * 128 * 2, 256); var wy_u = std.mem.alignForward(u64, wy_w + nc * nh_u * 48 * 128 * 2, 256);
            var wy_oi = std.mem.alignForward(u64, wy_u + nc * nh_u * 48 * 64 * 2, 256); var wy_v = std.mem.alignForward(u64, wy_oi + nc * nh_u * 16 * 64 * 4, 256);
            var wy_ke = std.mem.alignForward(u64, wy_v + nc * nh_u * 48 * 64 * 2, 256); var wy_g = std.mem.alignForward(u64, wy_ke + nc * nh_u * 128 * 48 * 2, 256);
            var ap = [_]?*anyopaque{ &pq, &pk, &pv, &pg, &pbl, &wy_q, &wy_k, &wy_w, &wy_u, &wy_ke, &wy_g, &pr, &pnh, &pqk, &pvd, &phh };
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
        } else if (pqk == 128 and pvd == 64 and phh == 3) {
            var args = [_]?*anyopaque{ &ps, &psnap, &pq, &pk, &pv, &pg, &pbl, &po, &pr, &pnh };
            try eng.hip.launchOn(rk.stream, rk.k.w9_gdp_prefill_wave32, .{ @intCast(nh), 16, 1 }, .{ 32, 1, 1 }, 0, &args);
        } else {
            var args = [_]?*anyopaque{ &ps, &psnap, &pq, &pk, &pv, &pg, &pbl, &po, &pr, &pnh, &pqk, &pvd, &phh };
            try eng.hip.launchOn(rk.stream, rk.k.gdp_prefill_vsplit8, .{ @intCast(nh), 8, 1 }, .{ 64, 1, 1 }, 0, &args);
        }
    }
    try ops_w15.gdpGatedRmsNormForWo(eng, rk, g, rows, nh, o_dim, skip_wo);
    if (!skip_wo) try hip_ops.gemvLinearRows(eng, rk, g.wo, rk.gdp_norm_out, rk.mixer_out, rows, dim, o_dim, false);
}

fn runMqaPrefillPrepRank(eng: anytype, rk: anytype, m: *const types.SparseMqaWeights, mc: *const types.MqaCache, slot: usize, mqa_layer_idx: usize, start_pos: u32, rows: i32, has_indexer: bool, use_sparse: bool, use_hot_vram: bool, indirect_meta: bool, exact_ind: bool, shard_idx: bool, dim: i32, skip_wo: bool) !void {
    _ = exact_ind;
    const q_total: i32 = @intCast(rk.dims.mqa_heads * eng.cfg.head_dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_h: i32 = @intCast(eng.cfg.dsa.n_heads);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);

    const need_idx_q = has_indexer and use_sparse and !eng.capture_skip_dsa_indexer and (indirect_meta or @as(usize, start_pos) + @as(usize, @intCast(rows)) > eng.cfg.dsa.topk) and (use_hot_vram or shard_idx or rk.dims.rank == 0);
    if (use_hot_vram and ops_w41.canFuseMqaKvProjLnWrite(eng, rk, m, rows, has_indexer, need_idx_q, dim)) {
        try hip_ops.gemvLinearRows(eng, rk, m.wq, rk.norm_buf, rk.mqa_q, rows, q_total, dim, false);
        _ = try ops_w41.tryRunMqaKvProjLnWriteW41(eng, rk, m, mc, 0, start_pos, rows, has_indexer, need_idx_q, dim, indirect_meta);
        if (need_idx_q) try hip_ops.gemvLinearRows(eng, rk, m.idx_wq_b, rk.idx_q_norm, rk.idx_q, rows, idx_h * idx_d, dim, false);
    } else {
        const fbf = try ops_w20.tryMqaBf16MultiW20(eng, rk, m, rows, hd, idx_d, idx_h, dim, has_indexer, need_idx_q);
        if (fbf == .fused_kv_and_idx) {
            try hip_ops.gemvLinearRows(eng, rk, m.wq, rk.norm_buf, rk.mqa_q, rows, q_total, dim, false);
        } else try hip_ops.gemvLinearMulti(eng, rk, &.{ m.wq, m.wk, m.wv }, rk.norm_buf, &.{ rk.mqa_q, rk.mqa_k, rk.mqa_v }, &.{ q_total, hd, hd }, rows, dim);
        if (use_hot_vram) {
            if (has_indexer and fbf == .none) try hip_ops.gemvBf16Rows(eng, rk, m.idx_wk, rk.norm_buf, rk.idx_k_raw, rows, idx_d, dim, false);
            try ops_w17.launchMqaLnKvWriteFusedW17(eng, rk, m, mc, start_pos, rows, has_indexer, need_idx_q, dim, indirect_meta);
            if (need_idx_q) {
                try hip_ops.gemvLinearRows(eng, rk, m.idx_wq_b, rk.idx_q_norm, rk.idx_q, rows, idx_h * idx_d, dim, false);
                if (fbf == .none and !try ops_w17.launchBf16GemvSmallNExactW17(eng, rk, m.idx_weights_proj, rk.norm_buf, rk.idx_weights, rows, idx_h, dim)) {
                    try hip_ops.gemvBf16Rows(eng, rk, m.idx_weights_proj, rk.norm_buf, rk.idx_weights, rows, idx_h, dim, true);
                }
            }
        } else {
            if (has_indexer) {
                if (fbf == .none) try hip_ops.gemvBf16Rows(eng, rk, m.idx_wk, rk.norm_buf, rk.idx_k_raw, rows, idx_d, dim, false);
                try hip_ops.layerNormRows(eng, rk, rk.idx_k_raw, m.idx_k_norm_w, m.idx_k_norm_b, rk.idx_k, rows, idx_d, eng.cfg.dsa.norm_eps);
                if (need_idx_q) {
                    try hip_ops.layerNormRows(eng, rk, rk.norm_buf, m.idx_q_norm_w, m.idx_q_norm_b, rk.idx_q_norm, rows, dim, eng.cfg.dsa.norm_eps);
                    try hip_ops.gemvLinearRows(eng, rk, m.idx_wq_b, rk.idx_q_norm, rk.idx_q, rows, idx_h * idx_d, dim, false);
                    if (fbf == .none) try hip_ops.gemvBf16Rows(eng, rk, m.idx_weights_proj, rk.norm_buf, rk.idx_weights, rows, idx_h, dim, true);
                }
            }
            try kv_tiered.writeTieredPrefillKv(eng, rk, slot, mqa_layer_idx, mc, start_pos, rows, has_indexer);
        }
    }

    if (need_idx_q and (use_hot_vram or shard_idx or rk.dims.rank == 0)) {
        const rows_u: usize = @intCast(rows);
        const idx_p = if (!indirect_meta)
            try kv_tiered.ensureIdxCacheOnGpu(eng, rk, slot, mqa_layer_idx, mc, @as(usize, start_pos) + rows_u)
        else
            kv_tiered.IdxPtrs{ .k_idx = mc.k_idx_cache, .k_idx_scale = mc.k_idx_scale };
        const half = shardIdxSplit(start_pos, rows_u);
        const r_beg: usize = if (shard_idx and rk.dims.rank == 1) half else 0;
        const r_end: usize = if (shard_idx and rk.dims.rank == 0) half else rows_u;
        const scr_bytes: usize = @import("hip_engine.zig").idx_score_tile_rows * @as(usize, eng.max_seq) * 4;
        const max_k_all: usize = @as(usize, start_pos) + rows_u;
        const bf16_stride: usize = std.mem.alignForward(usize, @max(max_k_all, 8), 8);
        const tile_bf16: usize = @max(@as(usize, 1), scr_bytes / (bf16_stride * 2));
        const tile_max: usize = if (!indirect_meta and idx_d == 128 and rows > 16 and max_k_all > eng.cfg.dsa.topk) tile_bf16 else @import("hip_engine.zig").idx_score_tile_rows;
        var r0: usize = r_beg;
        while (r0 < r_end) {
            const rem_r = r_end - r0;
            const can_wmma = !indirect_meta and idx_d == 128 and rows > 16 and @as(usize, start_pos) + r0 + @min(tile_max, rem_r) > eng.cfg.dsa.topk;
            const sub: i32 = @intCast(@min(if (can_wmma) tile_max else @import("hip_engine.zig").idx_score_tile_rows, rem_r));
            var pqi = rk.idx_q + r0 * @as(usize, eng.cfg.dsa.n_heads) * eng.cfg.dsa.head_dim * 2;
            var pw = rk.idx_weights + r0 * @as(usize, eng.cfg.dsa.n_heads) * 4;
            var pkic = idx_p.k_idx; var pkis = idx_p.k_idx_scale;
            var pscr = rk.idx_scores;
            var ptopk = rk.topk_indices_buf + r0 * @as(usize, eng.cfg.dsa.topk) * 4;
            var pr = sub;
            var pih = idx_h; var pid = idx_d; var ptk: i32 = @intCast(eng.cfg.dsa.topk);
            if (indirect_meta) {
                try ops_w17.launchDsaIndexerTopkExactW17(eng, rk, pqi, pw, pkic, pkis, pscr, ptopk, @intCast(r0), sub, @intCast(eng.max_seq), true);
            } else if (can_wmma) {
                var spos: i32 = @intCast(start_pos + @as(u32, @intCast(r0)));
                const max_k: usize = @as(usize, @intCast(spos)) + @as(usize, @intCast(sub));
                var sstride: i32 = @intCast(bf16_stride);
                var s_args = [_]?*anyopaque{ &pqi, &pw, &pkic, &pkis, &pscr, &spos, &pr, &sstride, &pih, &pid };
                const fn_idx = if (eng.policy.w15_mqa) rk.k.w15.dsa_indexer_scores_fp8_wmma else rk.k.w10_dsa_indexer_scores_wmma_bf16out;
                try eng.hip.launchOn(rk.stream, fn_idx, .{ @intCast((max_k + 63) / 64), @intCast((@as(usize, @intCast(sub)) + 63) / 64), 1 }, .{ 256, 1, 1 }, 0, &s_args);
                var t_args = [_]?*anyopaque{ &pscr, &ptopk, &spos, &pr, &sstride, &ptk };
                const fn_tk = rk.k.w17.w31_dsa_indexer_topk_bf16 orelse rk.k.w9_dsa_indexer_topk_bf16;
                try eng.hip.launchOn(rk.stream, fn_tk, .{ @intCast(sub), 1, 1 }, .{ 256, 1, 1 }, 0, &t_args);
            } else {
                try ops_w17.launchDsaIndexerTopkExactW17(eng, rk, pqi, pw, pkic, pkis, pscr, ptopk, @intCast(start_pos + @as(u32, @intCast(r0))), sub, @intCast(eng.max_seq), false);
            }
            r0 += @intCast(sub);
        }
    }
    if (!use_hot_vram or shard_idx) return;
    try runMqaHotAttnRank(eng, rk, m, mc, start_pos, rows, use_sparse, indirect_meta, dim, skip_wo);
}

fn runMqaHotAttnRank(eng: anytype, rk: anytype, m: *const types.SparseMqaWeights, mc: *const types.MqaCache, start_pos: u32, rows: i32, use_sparse: bool, indirect_meta: bool, dim: i32, skip_wo: bool) !void {
    const q_total: i32 = @intCast(rk.dims.mqa_heads * eng.cfg.head_dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const pscale_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));
    var pq = rk.mqa_q; var pkc = mc.k_cache; var pks = mc.k_scale; var pvc = mc.v_cache; var pvs = mc.v_scale;
    var ptopk: u64 = if (use_sparse and !eng.capture_skip_dsa_indexer) rk.topk_indices_buf else 0; var po = rk.mqa_out;
    var pr = rows; var pnh: i32 = @intCast(rk.dims.mqa_heads); var phd = hd;
    var ptk: i32 = @intCast(eng.cfg.dsa.topk); var pscale = pscale_val;
    const h_blks: u32 = @intCast((rk.dims.mqa_heads + 7) / 8);
    const wo_opt: ?types.LinearWeight = if (!skip_wo) m.wo else null;
    if (indirect_meta and hd == 256) {
        try ops_w17.launchSparseMqaExactW17(eng, rk, mc, ptopk, 0, rows, true, wo_opt);
    } else if (indirect_meta) {
        var pmeta = rk.d_step_meta;
        var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &pmeta, &pr, &pnh, &phd, &ptk, &pscale };
        try eng.hip.launchOn(rk.stream, rk.k.sparse_mqa_prefill_fp8_fast_ind, .{ @intCast(rows), h_blks, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (rk.dense_q_src == rk.mqa_out) rk.clearDenseQuant();
    } else if (eng.policy.w15_mqa and hd == 256 and rows >= 16) {
        var spos: i32 = @intCast(start_pos);
        const h_blks_16: u32 = @intCast((rk.dims.mqa_heads + 15) / 16);
        var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &spos, &pr, &pnh, &phd, &ptk, &pscale };
        try eng.hip.launchOn(rk.stream, rk.k.w15.sparse_mqa_prefill_fp8_wmma, .{ @intCast(rows), h_blks_16, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (rk.dense_q_src == rk.mqa_out) rk.clearDenseQuant();
    } else if (hd == 256) {
        try ops_w17.launchSparseMqaExactW17(eng, rk, mc, ptopk, @intCast(start_pos), rows, false, wo_opt);
    } else {
        var spos: i32 = @intCast(start_pos);
        var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &spos, &pr, &pnh, &phd, &ptk, &pscale };
        try eng.hip.launchOn(rk.stream, rk.k.sparse_mqa_prefill_fp8_fast, .{ @intCast(rows), h_blks, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (rk.dense_q_src == rk.mqa_out) rk.clearDenseQuant();
    }
    if (!skip_wo) try hip_ops.gemvLinearRows(eng, rk, m.wo, rk.mqa_out, rk.mixer_out, rows, dim, q_total, false);
}

pub fn runMoePrefillRoutedRank(eng: anytype, rk: anytype, m: *const types.MoeWeights, route_in: u64, rows: i32, dim: i32) !void {
    const E: i32 = @intCast(eng.cfg.moe.num_experts);
    const topk: i32 = @intCast(eng.cfg.moe.num_experts_per_tok);
    const hidden_e: i32 = @intCast(eng.cfg.moe.expert_hidden_dim);
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);

    const want_bkt = (!m.q2_enabled and eng.expert_format == .mxfp4 and eng.policy.w15_mxfp4 and rows >= 2 and rows <= 32 and (hidden_e & 127) == 0 and (latent & 127) == 0);
    const r35 = try ops_w35.runRouterDownTopkBucketW35(eng, rk, m, route_in, rows, E, dim, topk, latent, want_bkt);
    const bucket_ready = (r35 == .router_and_bucket or r35 == .router_down_and_bucket);
    const r_out: ops_w20.RouterOutcome = switch (r35) {
        .none => try ops_w20.runRouterGemvTopkW20(eng, rk, m, route_in, rows, E, dim, topk, latent),
        .router_only, .router_and_bucket => .router_only,
        .router_and_down, .router_down_and_bucket => .router_and_down,
    };
    if (r_out == .none) {
        try hip_ops.gemvBf16Rows(eng, rk, m.gate, route_in, rk.router_logits, rows, E, dim, true);
        var pl = rk.router_logits; var pb = m.router_biases; var pids = rk.top_ids; var pwts = rk.top_weights;
        var pr = rows; var pe = E; var pk = topk; var psc: f32 = eng.cfg.moe.routed_scale;
        var bol: i32 = if (eng.cfg.moe.router_bias_space == .logit) 1 else 0;
        var args = [_]?*anyopaque{ &pl, &pb, &pids, &pwts, &pr, &pe, &pk, &psc, &bol };
        if (rk.k.w17.w31_router_topk_fast != null and E <= 512) {
            try eng.hip.launchOn(rk.stream, rk.k.w17.w31_router_topk_fast, .{ @intCast(@divTrunc(rows + 7, 8)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        } else try eng.hip.launchOn(rk.stream, rk.k.router_topk_fast, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    if (r_out != .router_and_down) try hip_ops.gemvLinearRows(eng, rk, m.down_proj, route_in, rk.latent_in, rows, latent, dim, false);

    if (m.q2_enabled) {
        try ops_w16.runQ2G32MoeW16(eng, rk, m, rows, topk, hidden_e, latent, E);
        return;
    }
    if (eng.expert_format == .exl3_tiered) {
        const t = &m.exl3;
        if (try ops_w18.runExl3MoePrefillFp8W18(eng, rk, t, rows, topk, hidden_e, latent, E)) return;
        if (try ops_w18.runExl3MoeSmallFp8W18(eng, rk, t, rows, topk, hidden_e, latent, E)) return;
        if (eng.policy.w15_exl3 and rows >= 33 and eng.policy.exl3_int8 and t.w1_mul24 and t.w2_mul24 and t.w1_uniform_k2 == 6 and t.w2_uniform_k2 == 7) {
            try ops_w15.runExl3MoePrefillFusedW15(eng, rk, t, rows, topk, hidden_e, latent, E);
            return;
        }
        if (rows >= 33 and eng.policy.exl3_int8 and t.w1_mul24 and t.w2_mul24 and t.w1_uniform_k2 == 6 and t.w2_uniform_k2 == 7) {
            try hip_ops.runExl3MoePrefillWmma(eng, rk, t, rows, topk, hidden_e, latent, E);
            return;
        }
        var pr = rows; var ptk = topk;
        {
            var px = rk.latent_in; var pids = rk.top_ids; var psuh = t.w1_suh; var prot = rk.exl3_rot_in; var pk = latent;
            var args = [_]?*anyopaque{ &px, &pids, &psuh, &prot, &pr, &ptk, &pk };
            const n_rot: i32 = rows * topk * @divTrunc(latent, 128);
            try eng.hip.launchOn(rk.stream, rk.k.exl3_moe_rot_in, .{ @intCast(@divTrunc(n_rot + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        }
        try hip_ops.runExl3MoeW1(eng, rk, t, rows, topk, hidden_e, latent);
        try hip_ops.runExl3MoeW2Split(eng, rk, t, rows, topk, latent, hidden_e, if (rows <= 4) 4 else if (rows <= 8) 2 else 1);
    } else {
        if (bucket_ready and try ops_w35.runMxfp4MoePrebucketedW35(eng, rk, m, rows, topk, hidden_e, latent, E)) return;
        if (try ops_w15.runMxfp4MoeW15(eng, rk, m, rows, topk, hidden_e, latent, E)) return;
        var pr = rows; var ptk = topk;
        {
            var px = rk.latent_in; var pc = m.w1_codes; var ps = m.w1_scales; var pids = rk.top_ids; var pmap = m.local_expert_map;
            var po = rk.moe_inter; var pn = hidden_e; var pk = latent; var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pmap, &po, &pr, &ptk, &pn, &pk, &psc, &pinv };
            try eng.hip.launchOn(rk.stream, rk.k.mxfp4_moe_w1_relu2, .{ @intCast(@divTrunc(hidden_e + 3, 4)), @intCast(rows * topk), 1 }, .{ 128, 1, 1 }, 0, &args);
        }
        {
            var px = rk.moe_inter; var pc = m.w2_codes; var ps = m.w2_scales; var pids = rk.top_ids; var pmap = m.local_expert_map;
            var pwts = rk.top_weights; var po = rk.latent_out; var pn = latent; var pk = hidden_e;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pmap, &pwts, &po, &pr, &ptk, &pn, &pk };
            try eng.hip.launchOn(rk.stream, rk.k.mxfp4_moe_w2_accum, .{ @intCast(@divTrunc(latent + 3, 4)), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &args);
        }
    }
}

pub fn runMoePrefillSharedAndCombine(eng: anytype, rk: anytype, m: *const types.MoeWeights, shared_in: u64, rows: i32, dim: i32) !void {
    if (try ops_w41.tryRunMoeSharedUpFusedW41(eng, rk, m, shared_in, rows, dim)) return;
    const shared_h: i32 = @intCast(rk.dims.shared_hidden); const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    if (!try ops_w20.runFfnW1Relu2W2W26(eng, rk, m.shared_w1, m.shared_w2, shared_in, rk.ffn_out, rows, shared_h, dim)) {
        try hip_ops.gemvLinearRows(eng, rk, m.shared_w1, shared_in, rk.dense_inter, rows, shared_h, dim, false);
        try ops_w15.clampedRelu2ForLinear(eng, rk, m.shared_w2, rk.dense_inter, rows, shared_h);
        try hip_ops.gemvLinearRows(eng, rk, m.shared_w2, rk.dense_inter, rk.ffn_out, rows, dim, shared_h, false);
    }
    if (try ops_w20.runMoeUpProjAddW26(eng, rk, m, rows, dim, latent) or try ops_w19.runMoeBf16UpAddW29(eng, rk, m, rows, dim, latent)) return;
    const dim_sh: i32 = @divExact(dim, @as(i32, @intCast(rk.dims.world))); const col_off: i32 = @as(i32, @intCast(rk.dims.rank)) * dim_sh;
    try ops_w15.rmsNormForLinear(eng, rk, rk.latent_out, m.expert_norm, rk.latent_norm, m.up_proj, false, rows, latent);
    try hip_ops.gemvLinearRows(eng, rk, m.up_proj, rk.latent_norm, rk.routed_out, rows, dim_sh, latent, false);
    var pdst = rk.ffn_out; var psrc = rk.routed_out; var pr = rows; var pfc = dim; var pco = col_off; var psc = dim_sh;
    var args = [_]?*anyopaque{ &pdst, &psrc, &pr, &pfc, &pco, &psc };
    try eng.hip.launchOn(rk.stream, rk.k.add_bf16_col_slice, .{ @intCast(@divTrunc(@as(i64, rows) * dim_sh + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}
