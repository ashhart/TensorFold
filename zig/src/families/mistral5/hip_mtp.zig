//! Mistral 5 HIP MTP3 draft (shortlist + top-k) and batched M=depth+1 verification with atomic GDP rollback.
const std = @import("std");
const mtp_mod = @import("mtp.zig");
const hip_steps = @import("hip_steps.zig");
const hip_prefill = @import("hip_prefill.zig");
const hip_graph = @import("hip_graph.zig");
const hip_dag = @import("hip_dag.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w16 = @import("hip_ops_w16.zig");
const ops_w17 = @import("hip_ops_w17.zig");
const ops_w19 = @import("hip_ops_w19.zig");
const ops_w20 = @import("hip_ops_w20.zig");
const ops_w35 = @import("hip_ops_w35.zig");
const ops_w41 = @import("hip_ops_w41.zig");
const sampling = @import("hip_sampling.zig");
const pinned = @import("hip_pinned.zig");
const mtp_chain = @import("hip_mtp_chain.zig");
const mtp_adapt = @import("hip_mtp_adapt.zig");
const kv_tiered = @import("hip_kv_tiered.zig");
const post_mod = @import("hip_batch_mtp_post.zig");

pub const MtpVerifyResult = mtp_mod.VerifyResult;

pub const DraftSample = struct {
    token_id: u32,
    dist: sampling.TopKDist = .{},
};

/// Gathers frequency-ranked `draft_vocab_ids` rows into TP-sharded `rk.draft_lm_head` (Q2/Q4/I8).
pub fn uploadDraftLmHead(eng: anytype, rk: anytype, raw: []const u8, cols: usize, is_scale: bool) !void {
    const ids = eng.draft_vocab_ids;
    if (!eng.mtp_enabled or ids.len == 0 or (ids.len % rk.dims.world) != 0) return;
    const per_rank = ids.len / rk.dims.world;
    const rank = rk.dims.rank;
    const my_ids = ids[rank * per_rank .. (rank + 1) * per_rank];
    const row_bytes = cols * (if (is_scale) @as(usize, 2) else 1);
    const out = try eng.a.alloc(u8, per_rank * row_bytes);
    var out_owned = true;
    errdefer if (out_owned) eng.a.free(out);
    for (my_ids, 0..) |tid, i| {
        const src_off = @as(usize, tid) * row_bytes;
        if (src_off + row_bytes > raw.len) return error.BadSafetensors;
        @memcpy(out[i * row_bytes .. (i + 1) * row_bytes], raw[src_off .. src_off + row_bytes]);
    }
    rk.host_draft_lut = my_ids;
    if (rk.d_draft_lut == 0 and my_ids.len > 0) {
        const lut_gpu = try rk.trackAlloc(&eng.hip, my_ids.len * @sizeOf(u32));
        try eng.hip.htod(lut_gpu, std.mem.sliceAsBytes(my_ids));
        rk.d_draft_lut = lut_gpu;
    }
    const bits = eng.policy.mtp_head_bits;
    if (bits == 2 or bits == 4) {
        if (is_scale) {
            if (rk.draft_stage_sc.len > 0) eng.a.free(rk.draft_stage_sc);
            rk.draft_stage_sc = out;
        } else {
            if (rk.draft_stage_w.len > 0) eng.a.free(rk.draft_stage_w);
            rk.draft_stage_w = out;
            rk.draft_stage_cols = cols;
        }
        out_owned = false;
        if (rk.draft_stage_w.len > 0 and rk.draft_stage_sc.len > 0) {
            const k_cols = rk.draft_stage_cols;
            if (bits == 2) {
                var q2 = try mtp_adapt.quantizeI8W32ToQ2G32(eng.a, rk.draft_stage_w, rk.draft_stage_sc, per_rank, k_cols);
                defer q2.deinit(eng.a);
                rk.draft_lm_head.q_codes = try rk.trackAlloc(&eng.hip, q2.codes.len);
                rk.draft_lm_head.q_scales = try rk.trackAlloc(&eng.hip, q2.sz_h2.len * 4);
                try eng.hip.htod(rk.draft_lm_head.q_codes, q2.codes);
                try eng.hip.htod(rk.draft_lm_head.q_scales, std.mem.sliceAsBytes(q2.sz_h2));
                rk.draft_lm_head.q_bits = 2;
            } else {
                var q4 = try mtp_adapt.quantizeI8W32ToQ4G32(eng.a, rk.draft_stage_w, rk.draft_stage_sc, per_rank, k_cols);
                defer q4.deinit(eng.a);
                rk.draft_lm_head.q_codes = try rk.trackAlloc(&eng.hip, q4.codes.len);
                rk.draft_lm_head.q_scales = try rk.trackAlloc(&eng.hip, q4.scales_f16.len * 2);
                try eng.hip.htod(rk.draft_lm_head.q_codes, q4.codes);
                try eng.hip.htod(rk.draft_lm_head.q_scales, std.mem.sliceAsBytes(q4.scales_f16));
                rk.draft_lm_head.q_bits = 4;
            }
            eng.a.free(rk.draft_stage_w); eng.a.free(rk.draft_stage_sc);
            rk.draft_stage_w = &.{}; rk.draft_stage_sc = &.{};
        }
        return;
    }
    defer eng.a.free(out);
    const gpu = try rk.trackAlloc(&eng.hip, out.len);
    try eng.hip.htod(gpu, out);
    if (is_scale) rk.draft_lm_head.i8w32_scales = gpu else rk.draft_lm_head.i8w32_w = gpu;
}

/// Pre-captures single-slot MTP draft + verify + Step-3 post (+ Post+Draft+Verify) graphs for zero-stall B=1.
pub fn warmupSingleMtpGraphs(eng: anytype) void {
    warmupSinglePostGraphs(eng);
    mtp_chain.warmupSingleMtpGraphs(eng, runSinglePostGraphBody, runMtpDraftBody);
}

fn warmupSinglePostGraphs(eng: anytype) void {
    if (!eng.mtp_enabled or !eng.policy.graphs or !eng.policy.shm_ar or eng.num_slots == 0) return;
    const n_slots = @min(hip_graph.warmupSlotCount(eng.num_slots), hip_graph.max_single_graph_slots);
    for (0..n_slots) |slot| {
        const sl = &eng.ranks[0].slots[slot];
        if (sl.mtp_last_norm == 0 or sl.mtp_max_depth == 0) continue;
        const req_d: usize = @min(@max(@as(usize, eng.policy.mtp_depth), 1), @as(usize, sl.mtp_max_depth));
        if (!canUseSinglePostGraph(eng, slot, 0, req_d)) continue;
        for (eng.ranks) |*rk| { eng.hip.setDevice(rk.device_id) catch return; ensureGdpRbPtrs(eng, rk, slot) catch return; }
        for (0..req_d + 1) |a| hip_graph.captureSinglePostGraph(eng, slot, a, a < req_d, runSinglePostGraphBody) catch return;
    }
}

/// Populates `sl.mtp_mqa_cache` K/V + Indexer K over `next_ids` (from `streams` or `mtp_norm_snaps`).
pub fn runMtpPrefillHistory(eng: anytype, slot: usize, start_pos: u32, next_ids: []const u32) !void {
    return fillMtpCache(eng, slot, start_pos, next_ids, false);
}

pub fn refreshMtpCacheFromSnaps(eng: anytype, slot: usize, start_pos: u32, accepted_ids: []const u32) !void {
    return fillMtpCache(eng, slot, start_pos, accepted_ids, true);
}

/// Bridges a prefix-cached slot's saved `mtp_last_norm` with the first delta token at `mtp_pos`.
pub fn fillMtpBridgeToken(eng: anytype, slot: usize, mtp_pos: u32, next_tok: u32) !void {
    if (!eng.mtp_enabled) return;
    for (eng.ranks) |*rk| {
        if (rk.slots[slot].mtp_last_norm == 0) return;
        try eng.hip.setDevice(rk.device_id);
        try eng.hip.dtodAsync(rk.mtp_norm_snaps, rk.slots[slot].mtp_last_norm, eng.cfg.dim * 2, rk.stream);
    }
    const one = [_]u32{next_tok};
    try fillMtpCache(eng, slot, mtp_pos, &one, true);
}

pub const SingleMtpPostState = struct {
    slot: usize,
    start_pos: u32,
    drafts: [mtp_mod.max_mtp_depth]u32 = @splat(0),
    actual_draft_len: usize = 0,
    max_graph_drafts: usize = 0,
    from_chained: bool = false,
    outcome: MtpVerifyResult,
};

fn fillMtpCache(eng: anytype, slot: usize, start_pos: u32, next_ids: []const u32, from_snaps: bool) !void {
    if (!eng.mtp_enabled or next_ids.len == 0) return;
    const rows: i32 = @intCast(next_ids.len);
    const dim: i32 = @intCast(eng.cfg.dim);
    const is_tiered = (eng.policy.kv_mode != .device);
    const slot_hot = eng.ranks[0].slots[slot].slot_hot_tokens;
    const use_hot_vram = !is_tiered or (start_pos + @as(u32, @intCast(rows)) <= slot_hot);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const h_src: u64 = if (from_snaps) rk.mtp_norm_snaps else rk.norm_buf;
        if (!from_snaps) try hip_ops.wideReadNormRows(eng, rk, rk.streams, rk.readout_logit, rk.final_norm, rk.norm_buf, rows);
        if (rk.tok_embed_i8w32 != 0 and rk.tok_embed_i8w32_scales != 0 and next_ids.len <= 8192) {
            var ids_i32: [8192]i32 = undefined;
            for (next_ids, 0..) |tid, r| ids_i32[r] = @intCast(tid);
            if (next_ids.len <= 256) {
                try pinned.stageSysToVram1(eng, rk, rk.prefill_token_ids, pinned.off_prefill_ids_256, std.mem.sliceAsBytes(ids_i32[0..next_ids.len]));
            } else {
                try eng.hip.htodAsync(rk.prefill_token_ids, std.mem.sliceAsBytes(ids_i32[0..next_ids.len]), rk.stream);
            }
            try launchMtpEmbedNormConcatRowsRank(eng, rk, h_src, rows, dim);
        } else {
            for (next_ids, 0..) |tid, r| {
                const dst = rk.ffn_in + r * @as(usize, eng.cfg.dim) * 2;
                if (rk.tok_embed_i8w32 != 0 and rk.tok_embed_i8w32_scales != 0) {
                    var pqw = rk.tok_embed_i8w32; var psc = rk.tok_embed_i8w32_scales; var po = dst; var ptid: i32 = @intCast(tid); var pd = dim;
                    var args = [_]?*anyopaque{ &pqw, &psc, &po, &ptid, &pd };
                    try eng.hip.launchOn(rk.stream, rk.k.embed_lookup_i8w32, .{ (eng.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                } else if (rk.tok_embed_qweight != 0 and rk.tok_embed_scale != 0) {
                    var pqw = rk.tok_embed_qweight; var psc = rk.tok_embed_scale; var po = dst; var ptid: i32 = @intCast(tid); var pd = dim;
                    var args = [_]?*anyopaque{ &pqw, &psc, &po, &ptid, &pd };
                    try eng.hip.launchOn(rk.stream, rk.k.embed_lookup_q8, .{ (eng.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                } else {
                    const tok_off = @as(u64, tid) * @as(u64, eng.cfg.dim) * 2;
                    try eng.hip.dtodAsync(dst, rk.tok_embeddings + tok_off, eng.cfg.dim * 2, rk.stream);
                }
            }
            try launchMtpNormConcatRowsRank(eng, rk, h_src, rows, dim);
        }
        try launchMtpKvProjectAndWriteRank(eng, rk, slot, start_pos, rows, use_hot_vram, false);
    }
}

fn launchMtpNormConcatRowsRank(eng: anytype, rk: anytype, h_src: u64, rows: i32, dim: i32) !void {
    const has_norms = (rk.mtp.norm_e != 0 and rk.mtp.norm_h != 0);
    if (has_norms) {
        try hip_ops.rmsNormRows(eng, rk, rk.ffn_in, rk.mtp.norm_e, rk.ffn_in, rows, dim);
        try hip_ops.rmsNormRows(eng, rk, h_src, rk.mtp.norm_h, rk.norm_buf, rows, dim);
    }
    var pa = rk.ffn_in; var pb = if (has_norms) rk.norm_buf else h_src; var po = rk.mtp_concat_buf;
    var pr = rows; var pd = dim;
    var args = [_]?*anyopaque{ &pa, &pb, &po, &pr, &pd };
    try eng.hip.launchOn(rk.stream, rk.k.concat2_bf16, .{ @intCast((@as(usize, @intCast(rows)) * eng.cfg.dim + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

fn launchMtpEmbedNormConcatRowsRank(eng: anytype, rk: anytype, h_src: u64, rows: i32, dim: i32) !void {
    if (try ops_w35.tryLaunchMtpEmbedNormConcatQuantW35(eng, rk, h_src, rows, dim, false)) return;
    var pqw = rk.tok_embed_i8w32; var psc = rk.tok_embed_i8w32_scales; var ptids = rk.prefill_token_ids;
    var po = rk.ffn_in; var pr = rows; var pd = dim;
    var args = [_]?*anyopaque{ &pqw, &psc, &ptids, &po, &pr, &pd };
    try eng.hip.launchOn(rk.stream, rk.k.w9_embed_lookup_i8w32_rows, .{ @intCast(rows), (eng.cfg.dim + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, &args);
    try launchMtpNormConcatRowsRank(eng, rk, h_src, rows, dim);
}

fn launchMtpKvProjectAndWriteRank(eng: anytype, rk: anytype, slot: usize, start_pos: u32, rows: i32, use_hot_vram: bool, indirect: bool) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const mqa_mtp_idx = eng.cfg.countKind(.sparse_mqa);
    try hip_ops.gemvLinearRows(eng, rk, rk.mtp.linear, rk.mtp_concat_buf, rk.ffn_out, rows, dim, dim * 2, false);
    const m = &rk.mtp.mqa;
    const mc = &rk.slots[slot].mtp_mqa_cache;
    try ops_w15.rmsNormForLinear(eng, rk, rk.ffn_out, rk.mtp.attn_norm, rk.norm_buf, m.wk, true, rows, dim);
    if (use_hot_vram and try ops_w41.tryRunMqaKvProjLnWriteW41(eng, rk, m, mc, 0, start_pos, rows, true, false, dim, indirect)) return;
    if (try ops_w20.tryMqaBf16MultiW20(eng, rk, m, rows, hd, idx_d, 0, dim, true, false) != .fused_kv_and_idx) {
        try hip_ops.gemvLinearRows(eng, rk, m.wk, rk.norm_buf, rk.mqa_k, rows, hd, dim, false);
        try hip_ops.gemvLinearRows(eng, rk, m.wv, rk.norm_buf, rk.mqa_v, rows, hd, dim, false);
        try hip_ops.gemvBf16Rows(eng, rk, m.idx_wk, rk.norm_buf, rk.idx_k_raw, rows, idx_d, dim, false);
    }
    if (use_hot_vram) {
        try ops_w17.launchMqaLnKvWriteFusedW17(eng, rk, m, mc, start_pos, rows, true, false, dim, indirect);
    } else {
        try hip_ops.layerNormRows(eng, rk, rk.idx_k_raw, m.idx_k_norm_w, m.idx_k_norm_b, rk.idx_k, rows, idx_d, eng.cfg.dsa.norm_eps);
        try kv_tiered.writeTieredPrefillKv(eng, rk, slot, mqa_mtp_idx, mc, start_pos, rows, true);
    }
}

/// Capturable body of one MTP draft step (assumes `d_step_meta` and `mtp_embed_buf` are already populated).
pub fn runMtpDraftBody(eng: anytype, slot: usize, pos: u32, need_topk: bool) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    const mqa_mtp_idx = eng.cfg.countKind(.sparse_mqa);
    const has_sc = eng.ranks[0].mtp.moe.shortcut_pre_norm != 0;

    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        if (try ops_w35.tryLaunchMtpEmbedNormConcatQuantW35(eng, rk, rk.norm_buf, 1, dim, true)) {
            // Fused i8w32 embed + norm_e + norm_h + concat + i8_g32 quant directly for rk.mtp.linear.
        } else if (rk.tok_embed_i8w32 != 0 and rk.tok_embed_i8w32_scales != 0) {
            var pqw = rk.tok_embed_i8w32; var psc = rk.tok_embed_i8w32_scales; var ph = rk.norm_buf;
            var pne = rk.mtp.norm_e; var pnh = rk.mtp.norm_h; var po = rk.mtp_concat_buf;
            var pmeta = rk.d_step_meta; var pd = dim; var peps: f32 = eng.cfg.norm_eps;
            var args = [_]?*anyopaque{ &pqw, &psc, &ph, &pne, &pnh, &po, &pmeta, &pd, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.mtp_embed_norm_concat, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        } else {
            if (rk.mtp.norm_e != 0 and rk.mtp.norm_h != 0) {
                try hip_ops.rmsNorm(eng, rk, rk.mtp_embed_buf, rk.mtp.norm_e, rk.mtp_embed_buf, dim);
                try hip_ops.rmsNorm(eng, rk, rk.norm_buf, rk.mtp.norm_h, rk.mtp_hidden_buf, dim);
            } else {
                try eng.hip.dtodAsync(rk.mtp_hidden_buf, rk.norm_buf, eng.cfg.dim * 2, rk.stream);
            }
            var pa = rk.mtp_embed_buf; var pb = rk.mtp_hidden_buf; var po = rk.mtp_concat_buf;
            var rows: i32 = 1; var pd = dim;
            var args = [_]?*anyopaque{ &pa, &pb, &po, &rows, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.concat2_bf16, .{ (eng.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        try hip_ops.gemvLinear(eng, rk, rk.mtp.linear, rk.mtp_concat_buf, rk.mtp_hidden_buf, dim, dim * 2, false);
        const sc_w: u64 = if (has_sc) rk.mtp.moe.shortcut_pre_norm else 0;
        const sc_o: u64 = if (has_sc) rk.shortcut_buf else 0;
        const used_dual = !eng.capture_skip_flag and try ops_w19.launchDualRmsNormQuantW29(eng, rk, rk.mtp_hidden_buf, sc_w, sc_o, rk.mtp.attn_norm, rk.norm_buf, rk.mtp.mqa.wq, true, 1, dim);
        if (!used_dual) {
            if (has_sc) try ops_w15.rmsNormForLinear(eng, rk, rk.mtp_hidden_buf, rk.mtp.moe.shortcut_pre_norm, rk.shortcut_buf, .{}, true, 1, dim);
            try ops_w15.rmsNormForLinear(eng, rk, rk.mtp_hidden_buf, rk.mtp.attn_norm, rk.norm_buf, rk.mtp.mqa.wq, true, 1, dim);
        }
        if (has_sc) {
            const Ctx = struct { eng: @TypeOf(eng), rk: @TypeOf(rk), slot: usize, mqa_mtp_idx: usize, pos: u32, dim: i32 };
            const fns = struct {
                fn mix(c: Ctx) !void { try hip_steps.runSparseMqaRank(c.eng, c.rk, &c.rk.mtp.mqa, &c.rk.slots[c.slot].mtp_mqa_cache, c.slot, c.mqa_mtp_idx, c.pos, true, true, c.dim); }
                fn moe(c: Ctx) !void { try hip_steps.runMoeRoutedRank(c.eng, c.rk, &c.rk.mtp.moe, c.rk.shortcut_buf, c.dim); }
            };
            try hip_dag.runCoalMoeDag(eng, rk, &rk.mtp.moe, 1, false, !eng.capture_skip_dsa_indexer, Ctx{ .eng = eng, .rk = rk, .slot = slot, .mqa_mtp_idx = mqa_mtp_idx, .pos = pos, .dim = dim }, fns.mix, fns.moe);
        } else {
            try hip_steps.runSparseMqaRank(eng, rk, &rk.mtp.mqa, &rk.slots[slot].mtp_mqa_cache, slot, mqa_mtp_idx, pos, true, true, dim);
        }
    }
    const dh0 = eng.ranks[0].draft_lm_head;
    const use_ranked_draft = ((dh0.i8w32_w != 0 or dh0.q_codes != 0) and eng.ranks[0].host_draft_lut.len > 0);
    const shortlist = eng.policy.mtp_shortlist;
    const use_raw_shortlist = !use_ranked_draft and shortlist > 0 and shortlist < eng.ranks[0].dims.vocab_shard and (shortlist % 128) == 0;
    var post_norm_fused = false;
    if (has_sc) {
        const pre_fused = try ops_w41.tryLaunchP2pArAddRmsNormQuantW41(eng, 1, true, false, false, eng.ranks[0].mtp.moe.shared_w1);
        if (!pre_fused and eng.world > 1) try eng.allReduceBf16Pair(dim, .mixer_out, latent, .latent_out);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            if (!pre_fused) try ops_w17.launchAddRmsNormBf16W17(eng, rk, rk.mtp_hidden_buf, rk.mixer_out, rk.mtp.ffn_norm, rk.ffn_in, dim, rk.mtp.moe.shared_w1);
            try hip_steps.runMoeSharedAndCombineRank(eng, rk, &rk.mtp.moe, rk.ffn_in, dim);
        }
        const head0 = if (use_ranked_draft) eng.ranks[0].draft_lm_head else eng.ranks[0].lm_head;
        post_norm_fused = try ops_w41.tryLaunchP2pArAddRmsNormQuantW41(eng, 1, false, true, true, head0);
        if (!post_norm_fused and eng.world > 1) try eng.allReduceBf16(dim, .ffn_out);
    } else {
        if (eng.world > 1) try eng.allReduceBf16(dim, .mixer_out);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try ops_w17.launchAddRmsNormBf16W17(eng, rk, rk.mtp_hidden_buf, rk.mixer_out, rk.mtp.ffn_norm, rk.ffn_in, dim, rk.mtp.moe.shared_w1);
            try hip_steps.runMoeRankPhase1(eng, rk, &rk.mtp.moe, rk.ffn_in, rk.ffn_in, dim);
        }
        try hip_steps.finishMoeAllRanks(eng, 0, true, dim);
    }
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const head = if (use_ranked_draft) rk.draft_lm_head else rk.lm_head;
        if (!post_norm_fused) try ops_w17.launchAddRmsNormBf16W17(eng, rk, rk.mtp_hidden_buf, rk.ffn_out, rk.mtp.norm, rk.norm_buf, dim, head);
        if (use_raw_shortlist and rk.dims.rank > 0) continue;
        const v_sh: i32 = @intCast(if (use_ranked_draft) rk.host_draft_lut.len else if (use_raw_shortlist) shortlist else rk.dims.vocab_shard);
        const v_off: i32 = if (use_ranked_draft) 0 else @intCast(rk.dims.vocab_start);
        try hip_ops.gemvLinear(eng, rk, head, rk.norm_buf, rk.logits_f32_buf, v_sh, dim, true);
        if (need_topk) {
            if (eng.capture_skip_flag and rk.d_actual_rows != 0) try ops_w16.launchTopkDraftSkipW16(eng, rk, v_sh, v_off, @intCast(sampling.gpu_topk_k)) else try hip_ops.launchTopkFast(eng, rk, 1, v_sh, v_off, @intCast(sampling.gpu_topk_k));
        } else try ops_w16.launchTop2DraftW16(eng, rk, v_sh, v_off);
    }
}

/// Runs one native MTP3 draft step across TP ranks (uses static HIP Graph when in hot VRAM).
pub fn forwardMtpDraft(
    eng: anytype, slot: usize, next_token_id: u32, pos: u32,
    temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng,
) !DraftSample {
    if (!eng.mtp_enabled) return error.MtpNotEnabled;
    const dim: i32 = @intCast(eng.cfg.dim);
    const meta = [4]i32{ @intCast(next_token_id), @intCast(pos), @intCast(pos + 1), 0 };
    const need_topk = temperature > 0.0 and rng != null;
    const dh0 = eng.ranks[0].draft_lm_head;
    const use_ranked_draft = ((dh0.i8w32_w != 0 or dh0.q_codes != 0) and eng.ranks[0].host_draft_lut.len > 0);
    const shortlist = eng.policy.mtp_shortlist;
    const use_raw_shortlist = !use_ranked_draft and shortlist > 0 and shortlist < eng.ranks[0].dims.vocab_shard and (shortlist % 128) == 0;
    const is_tiered = (eng.policy.kv_mode != .device);
    const use_graph = eng.policy.graphs and eng.policy.shm_ar and (!is_tiered or pos < eng.ranks[0].slots[slot].slot_hot_tokens);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try pinned.stageStepMeta(eng, rk, &meta);
        if (rk.tok_embed_i8w32 != 0 and rk.tok_embed_i8w32_scales != 0) {
        } else if (rk.tok_embed_qweight != 0 and rk.tok_embed_scale != 0) {
            var pqw = rk.tok_embed_qweight; var psc = rk.tok_embed_scale; var po = rk.mtp_embed_buf; var ptid: i32 = @intCast(next_token_id); var pd = dim;
            var args = [_]?*anyopaque{ &pqw, &psc, &po, &ptid, &pd };
            try eng.hip.launchOn(rk.stream, rk.k.embed_lookup_q8, .{ (eng.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        } else try eng.hip.dtodAsync(rk.mtp_embed_buf, rk.tok_embeddings + @as(u64, next_token_id) * @as(u64, eng.cfg.dim) * 2, eng.cfg.dim * 2, rk.stream);
    }
    if (use_graph) try hip_graph.runMtpDraftGraph(eng, slot, need_topk) else try runMtpDraftBody(eng, slot, pos, need_topk);
    if (!need_topk) {
        if (use_ranked_draft) { var out: [1]u32 = .{0}; try pinned.readArgmaxRows(eng, 1, true, &out); return .{ .token_id = out[0] }; }
        if (use_raw_shortlist) {
            const rk0 = &eng.ranks[0]; try eng.hip.setDevice(rk0.device_id);
            const hid = rk0.batch_meta_host.host[pinned.off_argmax_id .. pinned.off_argmax_id + 4];
            try eng.hip.dtohAsync(hid, rk0.argmax_buf, rk0.stream); try eng.hip.syncStream(rk0.stream);
            return .{ .token_id = @intCast(@max(std.mem.bytesToValue(i32, hid[0..4]), 0)) };
        }
        return .{ .token_id = try eng.readDistributedArgmax() };
    }
    if (use_ranked_draft) {
        const dist = try pinned.readSingleTopKDist(eng, 0, true, temperature, top_k, top_p, min_p);
        return .{ .token_id = dist.sample(rng.?), .dist = dist };
    }
    if (use_raw_shortlist) {
        const rk0 = &eng.ranks[0];
        try eng.hip.setDevice(rk0.device_id);
        const k: usize = sampling.gpu_topk_k;
        const hval = rk0.batch_meta_host.host[pinned.off_topk_vals .. pinned.off_topk_vals + k * 4];
        const hid = rk0.batch_meta_host.host[pinned.off_topk_ids .. pinned.off_topk_ids + k * 4];
        try eng.hip.dtohAsync(hval, rk0.topk_vals_buf, rk0.stream);
        try eng.hip.dtohAsync(hid, rk0.topk_ids_buf, rk0.stream);
        try eng.hip.syncStream(rk0.stream);
        const vals: [*]const f32 = @ptrCast(@alignCast(hval.ptr));
        const ids: [*]const i32 = @ptrCast(@alignCast(hid.ptr));
        const dist = sampling.buildTopKDist(vals[0..k], ids[0..k], temperature, top_k, top_p, min_p);
        return .{ .token_id = dist.sample(rng.?), .dist = dist };
    }
    const dist = try eng.readDistributedTopKDist(0, temperature, top_k, top_p, min_p);
    return .{ .token_id = dist.sample(rng.?), .dist = dist };
}

/// True iff `prev` Step-3 post can fold directly into the next B=1 fixed-depth Draft+Verify graph (`1 launch/rd`).
pub fn canUseSinglePostFusedVerify(eng: anytype, prev: *const SingleMtpPostState, pos: u32, mtp_pos: u32, depth: usize, stochastic: bool) bool {
    if (!prev.from_chained or prev.outcome.rollback_index != prev.outcome.accepted_drafts) return false;
    if (!canUseSinglePostGraph(eng, prev.slot, prev.start_pos, prev.outcome.accepted_drafts)) return false;
    return mtp_chain.canUseSinglePostFusedGraph(eng, prev.slot, prev.outcome.accepted_drafts, prev.max_graph_drafts, pos, mtp_pos, depth, stochastic);
}

/// Runs 1-graph fused `Post(prev) + Draft + Verify` for steady-state B=1 auto-continue.
pub fn runSingleMtpPostFusedVerify(
    eng: anytype, prev: *const SingleMtpPostState, committed_token: u32, pos: u32, mtp_pos: u32, depth: usize,
    temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng,
) !SingleMtpPostState {
    const slot = prev.slot;
    const prev_acc = prev.outcome.accepted_drafts;
    if (prev_acc < prev.max_graph_drafts) for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try ensureGdpRbPtrs(eng, rk, slot); };
    const res = try mtp_chain.runChainedMtpPostFusedRound(
        eng, slot, prev_acc, committed_token, pos, mtp_pos, depth, temperature, top_k, top_p, min_p, rng, runSinglePostGraphBody, runMtpDraftBody,
    );
    if (canUseSingleGdpRing(eng, &eng.ranks[0], slot)) for (eng.ranks) |*rk| {
        rk.slots[slot].gdp_cur_slot = post_mod.advanceRingSlot(rk.slots[slot].gdp_cur_slot, prev_acc, rk.slots[slot].gdp_ring_stride);
    };
    return .{
        .slot = slot, .start_pos = pos, .drafts = res.drafts, .from_chained = true,
        .actual_draft_len = res.actual_draft_len, .max_graph_drafts = res.actual_draft_len, .outcome = res.outcome,
    };
}

/// Runs verify phase of one single-stream MTP round and returns post-verify state (allows early worker wakeup!).
pub fn runSingleMtpVerify(
    eng: anytype, slot: usize, committed_token: u32, pos: u32, mtp_pos: u32, depth: usize,
    temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng,
) !SingleMtpPostState {
    if (mtp_chain.canRunChainedMtp(eng, slot, pos, mtp_pos, depth)) {
        const res = try mtp_chain.runChainedMtpRound(eng, slot, committed_token, pos, mtp_pos, depth, temperature, top_k, top_p, min_p, rng, runMtpDraftBody);
        const ran_drafts = if (ops_w17.usesExactRowGdpW17(eng)) res.actual_draft_len else depth;
        return .{ .slot = slot, .start_pos = pos, .drafts = res.drafts, .from_chained = true, .actual_draft_len = res.actual_draft_len, .max_graph_drafts = ran_drafts, .outcome = res.outcome };
    }
    var drafts: [mtp_mod.max_mtp_depth]u32 = @splat(0);
    var draft_dists: [mtp_mod.max_mtp_depth]sampling.TopKDist = undefined;
    var d_tok = committed_token;
    for (0..depth) |di| {
        const ds = try forwardMtpDraft(eng, slot, d_tok, mtp_pos + @as(u32, @intCast(di)), temperature, top_k, top_p, min_p, rng);
        d_tok = ds.token_id; drafts[di] = d_tok; draft_dists[di] = ds.dist;
    }
    const d_opt: ?[]const sampling.TopKDist = if (temperature > 0.0 and rng != null) draft_dists[0..depth] else null;
    const outcome = try verifyMtpDraftsOnly(eng, slot, committed_token, drafts[0..depth], d_opt, pos, temperature, top_k, top_p, min_p, rng);
    return .{ .slot = slot, .start_pos = pos, .drafts = drafts, .actual_draft_len = depth, .max_graph_drafts = depth, .outcome = outcome };
}

/// Submits async post-verify MTP cache refresh + GDP rollback (graphed when eligible; overlaps worker wakeup!).
pub fn finishSingleMtpPost(eng: anytype, st: *const SingleMtpPostState) !void {
    return finishVerifyPost(eng, st.slot, st.start_pos, st.drafts[0..st.actual_draft_len], st.max_graph_drafts, st.outcome, st.from_chained);
}

/// Runs one full single-stream MTP speculative round (GPU-chained 1-sync path when eligible, else legacy).
pub fn runSingleMtpRound(
    eng: anytype, slot: usize, committed_token: u32, pos: u32, mtp_pos: u32, depth: usize,
    temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng,
) !MtpVerifyResult {
    const st = try runSingleMtpVerify(eng, slot, committed_token, pos, mtp_pos, depth, temperature, top_k, top_p, min_p, rng);
    try finishSingleMtpPost(eng, &st);
    return st.outcome;
}

/// Batched M=drafts.len+1 verification in ONE forward pass with exact greedy or stochastic rejection sampling.
pub fn verifyMtpDrafts(
    eng: anytype, slot: usize, committed_token: u32, drafts: []const u32, draft_dists: ?[]const sampling.TopKDist,
    start_pos: u32, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng,
) !MtpVerifyResult {
    const outcome = try verifyMtpDraftsOnly(eng, slot, committed_token, drafts, draft_dists, start_pos, temperature, top_k, top_p, min_p, rng);
    try finishVerifyPost(eng, slot, start_pos, drafts, drafts.len, outcome, false);
    return outcome;
}

fn verifyMtpDraftsOnly(
    eng: anytype, slot: usize, committed_token: u32, drafts: []const u32, draft_dists: ?[]const sampling.TopKDist,
    start_pos: u32, temperature: f32, top_k: u32, top_p: f32, min_p: f32, rng: ?*std.Random.DefaultPrng,
) !MtpVerifyResult {
    if (!eng.mtp_enabled) return error.MtpNotEnabled;
    if (drafts.len == 0 or drafts.len > mtp_mod.max_mtp_depth) return error.InvalidMtpDepth;

    const m: usize = drafts.len + 1;
    const rows: i32 = @intCast(m);
    const dim: i32 = @intCast(eng.cfg.dim);
    var tok_seq: [mtp_mod.max_mtp_depth + 1]u32 = undefined;
    tok_seq[0] = committed_token;
    @memcpy(tok_seq[1..m], drafts);

    const stochastic = temperature > 0.0 and rng != null and draft_dists != null;
    const is_tiered = (eng.policy.kv_mode != .device);
    const slot_hot = eng.ranks[0].slots[slot].slot_hot_tokens;
    const use_graph = eng.policy.graphs and eng.policy.shm_ar and m >= 2 and m <= mtp_mod.max_mtp_depth + 1 and (!is_tiered or start_pos + @as(u32, @intCast(m)) <= slot_hot);

    if (use_graph) {
        var ids_i32: [mtp_mod.max_mtp_depth + 1]i32 = undefined;
        for (0..m) |i| ids_i32[i] = @intCast(tok_seq[i]);
        const meta = [4]i32{ 0, @intCast(start_pos), @intCast(start_pos + @as(u32, @intCast(m))), 0 };
        const act = [1]i32{@intCast(m)};
        const embed_vm = hip_graph.canEmbedVerifyMeta(eng);
        if (embed_vm) hip_graph.writeVerifyMeta(eng, &meta);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            if (!embed_vm) try pinned.stageStepMeta(eng, rk, &meta);
            try pinned.stagePrefillIds(eng, rk, ids_i32[0..m]);
            if (rk.d_actual_rows != 0) try pinned.stageHtod(eng, rk, rk.d_actual_rows, pinned.off_actual_rows_in, std.mem.sliceAsBytes(&act));
        }
        try hip_graph.runVerifyGraph(eng, slot, m, stochastic, @as(usize, start_pos) + m <= eng.cfg.dsa.topk);
    } else {
        try hip_prefill.runChunkLayers(eng, slot, tok_seq[0..m], start_pos, null, null, true, false);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            const qm = if (eng.policy.w15_i8) ops_w15.linearQuantMode(rk.lm_head, rows, dim) else 0;
            if (qm == 0 or !rk.hasDenseQuant(rk.mtp_norm_snaps, qm, rows, dim)) try hip_ops.wideReadNormRows(eng, rk, rk.streams, rk.readout_logit, rk.final_norm, rk.mtp_norm_snaps, rows);
            const v_sh: i32 = @intCast(rk.dims.vocab_shard);
            try hip_ops.gemvLinearRows(eng, rk, rk.lm_head, rk.mtp_norm_snaps, rk.logits_f32_buf, rows, v_sh, dim, true);
            if (stochastic) try hip_ops.launchTopkFast(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start), @intCast(sampling.gpu_topk_k)) else try hip_ops.launchArgmaxFast(eng, rk, rows, v_sh, @intCast(rk.dims.vocab_start));
        }
    }

    const outcome = if (stochastic) blk: {
        const k: usize = sampling.gpu_topk_k;
        var all_vals: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]f32 = undefined;
        var all_ids: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]i32 = undefined;
        try pinned.readTopkRows(eng, 0, m, false, &all_vals, &all_ids);
        var target_dists: [mtp_mod.max_mtp_depth + 1]sampling.TopKDist = undefined;
        var row_vals: [sampling.max_merged_cands]f32 = undefined;
        var row_ids: [sampling.max_merged_cands]i32 = undefined;
        for (0..m) |r| {
            var count: usize = 0;
            for (0..eng.ranks.len) |ri| {
                @memcpy(row_vals[count .. count + k], all_vals[ri][r * k .. (r + 1) * k]);
                @memcpy(row_ids[count .. count + k], all_ids[ri][r * k .. (r + 1) * k]);
                count += k;
            }
            target_dists[r] = sampling.buildTopKDist(row_vals[0..count], row_ids[0..count], temperature, top_k, top_p, min_p);
        }
        break :blk try sampling.verifyStochasticDrafts(drafts, draft_dists.?, target_dists[0..m], rng.?);
    } else blk: {
        var verified: [mtp_mod.max_mtp_depth + 1]u32 = @splat(0);
        try pinned.readArgmaxRows(eng, m, false, verified[0..m]);
        break :blk try mtp_mod.verifyGreedyDrafts(drafts, verified[0..m]);
    };

    return outcome;
}

pub fn canUseSinglePostGraph(eng: anytype, slot: usize, start_pos: u32, accepted: usize) bool {
    if (!eng.policy.graphs or !eng.policy.shm_ar) return false;
    if (slot >= hip_graph.max_single_graph_slots or accepted > mtp_mod.max_mtp_depth) return false;
    const is_tiered = (eng.policy.kv_mode != .device);
    if (is_tiered and start_pos + @as(u32, @intCast(accepted)) > eng.ranks[0].slots[slot].slot_hot_tokens) return false;
    for (eng.ranks) |*rk| {
        if (rk.tok_embed_i8w32 == 0 or rk.tok_embed_i8w32_scales == 0 or rk.d_draft_ids == 0) return false;
        if (rk.k.w17.w32_copy_sys_to_vram == null) return false;
    }
    return true;
}

fn ensureGdpRbPtrs(eng: anytype, rk: anytype, slot: usize) !void {
    const sl = &rk.slots[slot]; const nl = sl.gdp_states.len;
    if (sl.gdp_rb_ptrs != 0 or nl == 0) return;
    sl.gdp_rb_ptrs = try rk.trackAlloc(&eng.hip, nl * 8 * 8);
    var tbl = try eng.a.alloc(u64, nl * 8); defer eng.a.free(tbl);
    for (sl.gdp_states, 0..) |st, li| {
        tbl[li * 8 + 0] = st.s_mat; tbl[li * 8 + 1] = st.s_mat_snaps;
        tbl[li * 8 + 2] = st.q_conv; tbl[li * 8 + 3] = st.q_conv_snaps;
        tbl[li * 8 + 4] = st.k_conv; tbl[li * 8 + 5] = st.k_conv_snaps;
        tbl[li * 8 + 6] = st.v_conv; tbl[li * 8 + 7] = st.v_conv_snaps;
    }
    try eng.hip.htod(sl.gdp_rb_ptrs, std.mem.sliceAsBytes(tbl));
}

fn canUseSingleGdpRing(eng: anytype, rk: anytype, slot: usize) bool { return rk.k.w10_gdp_rollback_single_ring != null and post_mod.canUseGdpRingBatch(eng) and rk.slots[slot].gdp_ring_stride > 0; }

fn launchGdpRollbackRank(eng: anytype, rk: anytype, slot: usize, keep_u: usize, do_gdp_rb: bool) !void {
    const sl = &rk.slots[slot]; const nl = sl.gdp_states.len; const gdp_h: usize = rk.dims.gdp_heads;
    var qe: i32 = @intCast(gdp_h * eng.cfg.gdp.qk_head_dim * 3);
    var ke: i32 = @intCast(@as(usize, @intCast(qe)) * eng.cfg.gdp.num_householder);
    var ve: i32 = @intCast(gdp_h * eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder * 3);
    var se: i32 = @intCast(gdp_h * eng.cfg.gdp.qk_head_dim * eng.cfg.gdp.v_head_dim);
    const run_nl: i32 = if (do_gdp_rb) @intCast(nl) else 0; const grid_y: u32 = if (run_nl > 0) @intCast(nl) else 1;
    var ptbl: u64 = if (run_nl > 0) sl.gdp_rb_ptrs else 0; var pnl = run_nl; var acc_i: i32 = @intCast(keep_u);
    var pns = rk.mtp_norm_snaps + keep_u * eng.cfg.dim * 2; var pnd0 = rk.norm_buf; var pnd1 = sl.mtp_last_norm; var pndim: i32 = @intCast(eng.cfg.dim);
    if (canUseSingleGdpRing(eng, rk, slot)) {
        const gx: u32 = if (run_nl > 0) post_mod.qkvRollbackGridX(qe, ke, ve, 8) else 1;
        var pdcur = rk.d_gdp_cur_slot + slot * 4; var prstr: i32 = @intCast(sl.gdp_ring_stride);
        var rargs = [_]?*anyopaque{ &ptbl, &pnl, &acc_i, &qe, &ke, &ve, &pns, &pnd0, &pnd1, &pndim, &pdcur, &prstr };
        return eng.hip.launchOn(rk.stream, rk.k.w10_gdp_rollback_single_ring, .{ gx, grid_y, 1 }, .{ 256, 1, 1 }, 0, &rargs);
    }
    const grid_x: u32 = if (run_nl > 0) post_mod.gdpRollbackGridX(se, qe, ke, ve) else 1;
    var args = [_]?*anyopaque{ &ptbl, &pnl, &acc_i, &se, &qe, &ke, &ve, &pns, &pnd0, &pnd1, &pndim };
    try eng.hip.launchOn(rk.stream, rk.k.gdp_rollback_all, .{ grid_x, grid_y, 1 }, .{ 256, 1, 1 }, 0, &args);
}

fn runSinglePostGraphBody(eng: anytype, slot: usize, accepted: usize, do_gdp_rb: bool) !void {
    const dim: i32 = @intCast(eng.cfg.dim); const rows: i32 = @intCast(accepted);
    for (eng.ranks) |*rk| {
        rk.clearDenseQuant(); try eng.hip.setDevice(rk.device_id);
        if (accepted > 0) {
            try hip_graph.launchCopySysToVram(eng, rk, rk.prefill_token_ids, rk.d_draft_ids, @intCast(accepted * @sizeOf(i32)), 0, 0, 0, 0, 0, 0, 0, 0, 0);
            try launchMtpEmbedNormConcatRowsRank(eng, rk, rk.mtp_norm_snaps, rows, dim);
            try launchMtpKvProjectAndWriteRank(eng, rk, slot, 0, rows, true, true);
        }
        try launchGdpRollbackRank(eng, rk, slot, accepted, do_gdp_rb);
    }
}

fn finishVerifyPost(eng: anytype, slot: usize, start_pos: u32, drafts: []const u32, max_graph_drafts: usize, outcome: MtpVerifyResult, from_chained: bool) !void {
    const do_gdp_rb = (outcome.accepted_drafts < max_graph_drafts);
    const ring_on = canUseSingleGdpRing(eng, &eng.ranks[0], slot);
    if (from_chained and outcome.rollback_index == outcome.accepted_drafts and canUseSinglePostGraph(eng, slot, start_pos, outcome.accepted_drafts)) {
        if (do_gdp_rb) for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try ensureGdpRbPtrs(eng, rk, slot); };
        try hip_graph.runSinglePostGraph(eng, slot, outcome.accepted_drafts, do_gdp_rb, runSinglePostGraphBody);
    } else {
        if (outcome.accepted_drafts > 0) try refreshMtpCacheFromSnaps(eng, slot, start_pos, drafts[0..outcome.accepted_drafts]);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            if (do_gdp_rb) try ensureGdpRbPtrs(eng, rk, slot);
            try launchGdpRollbackRank(eng, rk, slot, outcome.rollback_index, do_gdp_rb);
        }
    }
    if (ring_on) for (eng.ranks) |*rk| { rk.slots[slot].gdp_cur_slot = post_mod.advanceRingSlot(rk.slots[slot].gdp_cur_slot, outcome.rollback_index, rk.slots[slot].gdp_ring_stride); };
}
