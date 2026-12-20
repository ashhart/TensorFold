//! Mistral 5 HIP TP2 batched multi-slot MTP3..7 speculative decode (B=2..16, B*M <= 64, 1-sync P2P chain).
const std = @import("std");
const mtp_mod = @import("mtp.zig");
const hip_ops = @import("hip_ops.zig");
const body = @import("hip_batch_mtp_body.zig");
const post_mod = @import("hip_batch_mtp_post.zig");
const hip_graph = @import("hip_graph.zig");
const sampling = @import("hip_sampling.zig");
const pinned = @import("hip_pinned.zig");

pub const max_mtp_batch: usize = post_mod.max_mtp_batch;
pub const max_batch_depth: usize = post_mod.max_batch_depth;
pub const max_batch_rows: usize = post_mod.max_batch_rows;
pub const BatchMtpPostState = post_mod.BatchMtpPostState;
pub const finishBatchMtp3Post = post_mod.finishBatchMtp3Post;
pub const packRollbackSlot = post_mod.packRollbackSlot;
pub const gdpRollbackGridX = post_mod.gdpRollbackGridX;
pub const bf16RowsGridX = post_mod.bf16RowsGridX;

// Disjoint per-bank offsets inside each 256 KiB ping-pong staging bank of rk.batch_meta_host.
pub const boff_norm_ptrs: usize = 0; // 128 B
pub const boff_mtp_mqa: usize = 128; // 768 B
pub const boff_gdp_slot_meta: usize = 896; // 64 B (slot_id | ring_stride<<8 per batch slot, ends at 960 <= 1024)
pub const boff_draft_ids: usize = 1024; // 64 B
pub const boff_draft_pos: usize = 1152; // 64 B
pub const boff_v_ids: usize = 1280; // 256 B
pub const boff_v_pos: usize = 1536; // 256 B
pub const boff_slot_meta: usize = 1792; // 512 B
pub const boff_rb_ids: usize = post_mod.boff_rb_ids;
pub const boff_keep_ids: usize = post_mod.boff_keep_ids;
pub const boff_ref_snaps: usize = post_mod.boff_ref_snaps;
pub const boff_ref_ids: usize = post_mod.boff_ref_ids;
pub const boff_ref_pos: usize = post_mod.boff_ref_pos;
pub const boff_ref_mqa: usize = post_mod.boff_ref_mqa;
pub const boff_gdp_ptrs: usize = 8192; // 65536 B (64 * 8 * 16 * 8)
pub const boff_rb_ptrs: usize = 73728; // 65536 B (16 * 64 * 8 * 8)
pub const boff_mqa_ptrs: usize = 139264; // 98304 B (32 * 6 * 64 * 8) -> ends at 237568 <= 262144

// Disjoint device offsets inside rk.batch_mtp_aux (128 KiB).
const aux_rb_ids: u64 = post_mod.aux_rb_ids;
pub const aux_v_pos: u64 = 768; // 256 B [768..1024), up to 64 x i32 verify positions
const aux_rb_ptrs: u64 = post_mod.aux_rb_ptrs;

pub const BatchMtpItem = struct {
    slot: usize,
    tok: u32,
    pos: u32,
    mtp_pos: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    rng: *std.Random.DefaultPrng,
};

pub fn policyBatchDepth(pol: anytype) u32 {
    if (@hasField(@TypeOf(pol), "mtp_batch_depth") and pol.mtp_batch_depth > 0) return pol.mtp_batch_depth;
    return pol.mtp_depth;
}

pub fn batchMtpDepthClamped(policy_depth: u32, batch_size: usize, min_slot_depth: usize) usize {
    if (policy_depth == 0 or batch_size == 0 or min_slot_depth == 0) return 0;
    if (batch_size == 1) return @min(@min(@as(usize, policy_depth), mtp_mod.max_mtp_depth), min_slot_depth);
    const want: usize = @min(@as(usize, policy_depth), max_batch_depth);
    const row_cap: usize = @max(@as(usize, 1), (max_batch_rows / batch_size) -| 1);
    return @min(@min(want, row_cap), min_slot_depth);
}

pub fn batchMtpDepth(eng: anytype, batch_size: usize) usize {
    return batchMtpDepthClamped(@max(policyBatchDepth(eng.policy), 1), batch_size, max_batch_depth);
}

pub fn batchMtpDepthForItems(eng: anytype, items: []const BatchMtpItem) usize {
    if (items.len < 2 or items.len > max_mtp_batch) return 0;
    var min_sd: usize = mtp_mod.max_mtp_depth;
    for (items) |it| {
        if (it.slot >= max_mtp_batch) return 0;
        const sl = &eng.ranks[0].slots[it.slot];
        if (sl.mtp_last_norm == 0 or sl.mtp_max_depth == 0) return 0;
        min_sd = @min(min_sd, @as(usize, sl.mtp_max_depth));
    }
    return batchMtpDepthClamped(policyBatchDepth(eng.policy), items.len, min_sd);
}

pub fn canRunBatchMtp(eng: anytype, items: []const BatchMtpItem) bool {
    if (!eng.mtp_enabled or items.len < 2 or items.len > max_mtp_batch or eng.ranks[0].mtp.moe.shortcut_pre_norm == 0) return false;
    if (eng.cfg.head_dim != 256 or eng.cfg.gdp.qk_head_dim != 128 or eng.cfg.gdp.v_head_dim != 64 or eng.cfg.gdp.num_householder != 3) return false;
    const is_tiered = (eng.policy.kv_mode != .device);
    const d_cap = batchMtpDepthForItems(eng, items);
    if (d_cap == 0) return false;
    const need_hot: u32 = @intCast(d_cap + 1);
    for (items) |it| {
        const sl = &eng.ranks[0].slots[it.slot];
        if (is_tiered and it.pos + need_hot >= sl.slot_hot_tokens) return false;
    }
    return true;
}

/// Pre-captures slot-independent BatchGraphCache (B=2..8, greedy & stochastic, short_seq) once at startup.
pub fn warmupBatchMtpGraphs(eng: anytype) void {
    if (!eng.mtp_enabled or !eng.policy.graphs or !eng.policy.shm_ar) return;
    if (eng.num_slots < 2 or eng.ranks[0].mtp.moe.shortcut_pre_norm == 0) return;
    if (eng.cfg.head_dim != 256 or eng.cfg.gdp.qk_head_dim != 128 or eng.cfg.gdp.v_head_dim != 64 or eng.cfg.gdp.num_householder != 3) return;
    const max_b = hip_graph.warmupSlotCount(eng.num_slots);
    if (max_b < 2) return;
    var min_sd: usize = mtp_mod.max_mtp_depth;
    for (0..max_b) |s| {
        const sl = &eng.ranks[0].slots[s];
        if (sl.mtp_last_norm == 0 or sl.mtp_max_depth == 0) return;
        min_sd = @min(min_sd, @as(usize, sl.mtp_max_depth));
    }
    const deep_sd: usize = @min(@as(usize, eng.ranks[0].slots[0].mtp_max_depth), @as(usize, eng.ranks[0].slots[1].mtp_max_depth));
    const chained = canChainBatchMtp(eng);
    const fused = chained and post_mod.canUseZeroSdmaBatchGraphs(eng);
    const b_pol_d = policyBatchDepth(eng.policy);
    for (2..max_b + 1) |B| {
        const d_base = batchMtpDepthClamped(b_pol_d, B, min_sd);
        const d_deep = if (B == 2) batchMtpDepthClamped(b_pol_d, B, deep_sd) else d_base;
        const depths = [_]usize{ d_base, if (d_deep != d_base) d_deep else 0 };
        for (depths) |depth| {
            if (depth == 0) continue;
            for ([_]bool{ false, true }) |any_stoch| {
                if (fused) {
                    hip_graph.captureBatchFusedGraph(eng, B, depth, any_stoch, true, runBatchFusedGraphable) catch return;
                } else {
                    if (chained) hip_graph.captureBatchMtpDepthGraph(eng, B, depth, any_stoch, false, true, runBatchMtpChainGraphable) catch return;
                    for ([_]bool{ true, false }) |short_seq| {
                        hip_graph.captureBatchMtpDepthGraph(eng, B, depth, any_stoch, true, short_seq, runBatchVerifyGraphable) catch return;
                    }
                }
            }
        }
        if (fused and d_base > 0) {
            const max_tot = @min(B * d_base, 24);
            for (0..max_tot + 1) |tot| {
                hip_graph.captureBatchPostGraph(eng, B, tot, post_mod.runBatchPostGraphBody) catch return;
            }
        }
    }
}

fn canChainBatchMtp(eng: anytype) bool {
    return eng.world == 2 and eng.p2p_enabled and eng.policy.graphs and eng.policy.shm_ar and eng.ranks[0].batch_draft.p2p_vals != 0;
}

fn useFastBatchStage(eng: anytype) bool {
    const rk0 = &eng.ranks[0];
    return rk0.k.w38_batch_stage_pre != null and rk0.k.w38_batch_chain_to_verify != null and rk0.batch_meta_host.dev != 0;
}

fn copyToBank(rk: anytype, bank_off: usize, rel_off: usize, src: []const u8) void {
    const off = bank_off + rel_off;
    @memcpy(rk.batch_meta_host.host[off .. off + src.len], src);
}

fn stageHtodBank(eng: anytype, rk: anytype, dst_dev: u64, bank_off: usize, rel_off: usize, src: []const u8) !void {
    const off = bank_off + rel_off;
    const dst = rk.batch_meta_host.host[off .. off + src.len];
    @memcpy(dst, src);
    try eng.hip.htodAsync(dst_dev, dst, rk.stream);
}

fn uploadBatchPointerTables(eng: anytype, items: []const BatchMtpItem, M: usize, n_gdp: usize, n_mqa: usize, bank_off: usize) !void {
    const B = items.len;
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        var ptrs: [max_mtp_batch]u64 = undefined;
        var mp_mtp: [max_mtp_batch * 6]u64 = undefined;
        for (items, 0..) |it, b| {
            ptrs[b] = rk.slots[it.slot].mtp_last_norm;
            const mc = &rk.slots[it.slot].mtp_mqa_cache;
            mp_mtp[b * 6 + 0] = mc.k_cache; mp_mtp[b * 6 + 1] = mc.k_scale;
            mp_mtp[b * 6 + 2] = mc.v_cache; mp_mtp[b * 6 + 3] = mc.v_scale;
            mp_mtp[b * 6 + 4] = mc.k_idx_cache; mp_mtp[b * 6 + 5] = mc.k_idx_scale;
        }
        const b0 = B * 8;
        const b1 = B * 6 * 8;
        copyToBank(rk, bank_off, boff_norm_ptrs, std.mem.sliceAsBytes(ptrs[0..B]));
        copyToBank(rk, bank_off, boff_mtp_mqa, std.mem.sliceAsBytes(mp_mtp[0 .. B * 6]));
        var b2: usize = 0;
        var b3: usize = 0;
        if (n_gdp > 0) {
            var gdp_ptrs: [64 * 8 * max_mtp_batch]u64 = undefined;
            var rb_ptrs: [max_mtp_batch * 64 * 8]u64 = undefined;
            for (0..n_gdp) |gi| {
                const base = gi * 8 * B;
                for (items, 0..) |it, b| {
                    const st = &rk.slots[it.slot].gdp_states[gi];
                    gdp_ptrs[base + 0 * B + b] = st.q_conv; gdp_ptrs[base + 1 * B + b] = st.k_conv;
                    gdp_ptrs[base + 2 * B + b] = st.v_conv; gdp_ptrs[base + 3 * B + b] = st.s_mat;
                    gdp_ptrs[base + 4 * B + b] = st.q_conv_snaps; gdp_ptrs[base + 5 * B + b] = st.k_conv_snaps;
                    gdp_ptrs[base + 6 * B + b] = st.v_conv_snaps; gdp_ptrs[base + 7 * B + b] = st.s_mat_snaps;
                    const rb = (b * n_gdp + gi) * 8;
                    rb_ptrs[rb + 0] = st.s_mat; rb_ptrs[rb + 1] = st.s_mat_snaps;
                    rb_ptrs[rb + 2] = st.q_conv; rb_ptrs[rb + 3] = st.q_conv_snaps;
                    rb_ptrs[rb + 4] = st.k_conv; rb_ptrs[rb + 5] = st.k_conv_snaps;
                    rb_ptrs[rb + 6] = st.v_conv; rb_ptrs[rb + 7] = st.v_conv_snaps;
                }
            }
            b2 = n_gdp * 8 * B * 8;
            b3 = B * n_gdp * 8 * 8;
            copyToBank(rk, bank_off, boff_gdp_ptrs, std.mem.sliceAsBytes(gdp_ptrs[0 .. n_gdp * 8 * B]));
            copyToBank(rk, bank_off, boff_rb_ptrs, std.mem.sliceAsBytes(rb_ptrs[0 .. B * n_gdp * 8]));
        }
        try pinned.copySysToVram4(
            eng, rk,
            .{ rk.batch_mtp_aux, rk.batch_ptrs, rk.batch_gdp_ptrs, rk.batch_mtp_aux + aux_rb_ptrs },
            .{ bank_off + boff_norm_ptrs, bank_off + boff_mtp_mqa, bank_off + boff_gdp_ptrs, bank_off + boff_rb_ptrs },
            .{ b0, b1, b2, b3 },
        );
        var b_sm: usize = 0;
        if (n_gdp > 0) {
            var smeta: [max_mtp_batch]i32 = @splat(0);
            for (items, 0..) |it, b| {
                smeta[b] = @as(i32, @intCast(it.slot)) | (@as(i32, @intCast(rk.slots[it.slot].gdp_ring_stride)) << 8);
            }
            b_sm = B * 4;
            copyToBank(rk, bank_off, boff_gdp_slot_meta, std.mem.sliceAsBytes(smeta[0..B]));
        }
        if (n_mqa > 0 or b_sm > 0) {
            var mb: usize = 0;
            if (n_mqa > 0) {
                var mqa_ptrs: [32 * 6 * max_batch_rows]u64 = undefined;
                for (0..n_mqa) |mi| {
                    const base = mi * 6 * (B * M);
                    for (items, 0..) |it, b| {
                        const mc = &rk.slots[it.slot].mqa_caches[mi];
                        for (0..M) |r| {
                            const row = b * M + r;
                            mqa_ptrs[base + row * 6 + 0] = mc.k_cache; mqa_ptrs[base + row * 6 + 1] = mc.k_scale;
                            mqa_ptrs[base + row * 6 + 2] = mc.v_cache; mqa_ptrs[base + row * 6 + 3] = mc.v_scale;
                            mqa_ptrs[base + row * 6 + 4] = mc.k_idx_cache; mqa_ptrs[base + row * 6 + 5] = mc.k_idx_scale;
                        }
                    }
                }
                mb = n_mqa * 6 * B * M * 8;
                copyToBank(rk, bank_off, boff_mqa_ptrs, std.mem.sliceAsBytes(mqa_ptrs[0 .. n_mqa * 6 * B * M]));
            }
            const d_sm: u64 = if (b_sm > 0) rk.batch_mtp_aux + post_mod.aux_gdp_slot_meta else 0;
            try pinned.copySysToVram4(eng, rk, .{ if (mb > 0) rk.batch_mqa_ptrs else 0, d_sm, 0, 0 }, .{ bank_off + boff_mqa_ptrs, bank_off + boff_gdp_slot_meta, 0, 0 }, .{ mb, b_sm, 0, 0 });
        }
    }
}

pub fn forwardBatchMtp3(eng: anytype, items: []const BatchMtpItem, out_res: []mtp_mod.VerifyResult) !void {
    const post = try forwardBatchMtp3Verify(eng, items, out_res);
    try finishBatchMtp3Post(eng, &post);
}

/// Runs batched MTP draft + verify + sync + lazy CPU rejection sampling; returns post-verify state for early wakeup.
pub fn forwardBatchMtp3Verify(eng: anytype, items: []const BatchMtpItem, out_res: []mtp_mod.VerifyResult) !BatchMtpPostState {
    const B: usize = items.len; const depth: usize = batchMtpDepthForItems(eng, items); const M: usize = depth + 1;
    const rows_b: i32 = @intCast(B); const rows_bm: i32 = @intCast(B * M);
    const dim: i32 = @intCast(eng.cfg.dim); const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    const nres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    const n_gdp = eng.cfg.countKind(.gdp); const n_mqa = eng.cfg.countKind(.sparse_mqa);
    var slot_arr: [max_mtp_batch]usize = undefined;
    var any_stoch = false;
    for (items, 0..) |it, b| {
        slot_arr[b] = it.slot;
        if (it.temperature > 0.0) any_stoch = true;
    }
    const sig = pinned.slotListSig(slot_arr[0..B], 2 + @as(u64, depth) * 16);
    const need_ptrs = (eng.last_batch_mtp_sig != sig);
    const bank: usize = @intCast(eng.batch_ping & 1);
    eng.batch_ping +%= 1;
    const bank_off: usize = bank * pinned.batch_bank_stride;
    if (need_ptrs) try uploadBatchPointerTables(eng, items, M, n_gdp, n_mqa, bank_off);
    eng.last_batch_mtp_sig = sig;
    eng.last_batch_sig = 0;

    var post: BatchMtpPostState = .{ .B = B, .depth = depth, .M = M, .bank_off = bank_off };
    for (items, 0..) |it, b| { post.slots[b] = it.slot; post.pos[b] = it.pos; }
    var draft_dists: [max_mtp_batch][max_batch_depth]sampling.TopKDist = undefined;

    var max_seq_len: usize = 0;
    for (items[0..B]) |it| max_seq_len = @max(max_seq_len, @as(usize, it.pos) + M);
    const all_short = max_seq_len <= eng.cfg.dsa.topk;
    if (canChainBatchMtp(eng)) {
        var ids_i32: [max_mtp_batch]i32 = undefined;
        var pos_i32: [max_mtp_batch]i32 = undefined;
        var v_base_pos: [max_mtp_batch]i32 = undefined;
        var smeta: [max_mtp_batch * 8]i32 = @splat(0);
        for (items, 0..) |it, b| {
            ids_i32[b] = @intCast(it.tok);
            pos_i32[b] = @intCast(it.mtp_pos);
            v_base_pos[b] = @intCast(it.pos);
            if (any_stoch) {
                const seed: u64 = if (it.temperature > 0.0) it.rng.random().int(u64) else 0;
                smeta[b * 8 + 0] = @bitCast(@as(u32, @truncate(seed)));
                smeta[b * 8 + 1] = @bitCast(@as(u32, @truncate(seed >> 32)));
                smeta[b * 8 + 2] = @bitCast(it.temperature);
                smeta[b * 8 + 3] = @intCast(it.top_k);
                smeta[b * 8 + 4] = @bitCast(it.top_p);
                smeta[b * 8 + 5] = @bitCast(it.min_p);
            }
        }
        const d_bytes = B * depth * @sizeOf(i32);
        const m_bytes = B * depth * 128 * @sizeOf(f32);
        const m_stride = max_batch_rows * 128 * @sizeOf(f32);
        if (post_mod.canUseZeroSdmaBatchGraphs(eng)) {
            // Wave 39C + 38B: 1 back-to-back fused Draft+Verify graph/rank, 0 htodAsync, coalesced D2H + lazy verify!
            var v_ids: [max_batch_rows]i32 = @splat(0);
            var v_pos: [max_batch_rows]i32 = undefined;
            for (items, 0..) |it, b| {
                v_ids[b * M] = @intCast(it.tok);
                for (0..M) |r| v_pos[b * M + r] = @intCast(it.pos + @as(u32, @intCast(r)));
            }
            post_mod.writeBatchFusedPre(eng, ids_i32[0..B], pos_i32[0..B], v_ids[0 .. B * M], v_pos[0 .. B * M], smeta[0 .. B * 8], any_stoch);
            try hip_graph.runBatchFusedGraph(eng, B, depth, any_stoch, all_short, runBatchFusedGraphable);
            for (eng.ranks, 0..) |*rk, ri| {
                try eng.hip.setDevice(rk.device_id);
                if (ri == 0) {
                    try eng.hip.dtohAsync(rk.batch_meta_host.host[pinned.off_draft_ids .. pinned.off_draft_ids + d_bytes], rk.batch_draft.d_draft_ids, rk.stream);
                    if (any_stoch) {
                        if (rk.batch_draft.d_mids == rk.batch_draft.d_mvals + m_stride) {
                            try eng.hip.dtohAsync(rk.batch_meta_host.host[pinned.off_draft_mvals .. pinned.off_draft_mvals + m_stride + m_bytes], rk.batch_draft.d_mvals, rk.stream);
                        } else {
                            try eng.hip.dtohAsync(rk.batch_meta_host.host[pinned.off_draft_mvals .. pinned.off_draft_mvals + m_bytes], rk.batch_draft.d_mvals, rk.stream);
                            try eng.hip.dtohAsync(rk.batch_meta_host.host[pinned.off_draft_mids .. pinned.off_draft_mids + m_bytes], rk.batch_draft.d_mids, rk.stream);
                        }
                    }
                }
                if (any_stoch) try pinned.queueTopkDtohRank(eng, rk, 0, B * M) else try pinned.queueArgmaxDtohRank(eng, rk, B * M);
            }
            for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try eng.hip.syncStream(rk.stream); }
            try post_mod.readAndVerifyBatch(eng, items, B, depth, M, any_stoch, true, true, &post.drafts, &draft_dists, out_res);
        } else if (useFastBatchStage(eng)) {
            // Wave 38B: 0 H2D/D2D copyBuffers, 2 setDevices total, coalesced D2H queued immediately behind verify!
            try hip_graph.captureBatchMtpDepthGraph(eng, B, depth, any_stoch, false, all_short, runBatchMtpChainGraphable);
            try hip_graph.captureBatchMtpDepthGraph(eng, B, depth, any_stoch, true, all_short, runBatchVerifyGraphable);
            try hip_graph.flushShmSeqIfNeeded(eng);
            for (eng.ranks, 0..) |*rk, ri| {
                copyToBank(rk, bank_off, boff_draft_ids, std.mem.sliceAsBytes(ids_i32[0..B]));
                copyToBank(rk, bank_off, boff_draft_pos, std.mem.sliceAsBytes(pos_i32[0..B]));
                copyToBank(rk, bank_off, boff_v_pos, std.mem.sliceAsBytes(v_base_pos[0..B]));
                if (any_stoch) copyToBank(rk, bank_off, boff_slot_meta, std.mem.sliceAsBytes(smeta[0 .. B * 8]));
                try eng.hip.setDevice(rk.device_id);
                asm volatile ("" ::: .{ .memory = true });
                const bdev = rk.batch_meta_host.dev + bank_off;
                var ph_ids = bdev + boff_draft_ids; var ph_pos = bdev + boff_draft_pos;
                var ph_vp = bdev + boff_v_pos; var ph_sm: u64 = if (any_stoch) bdev + boff_slot_meta else 0;
                var pd_tok = rk.prefill_token_ids; var pd_pos = rk.batch_pos;
                var pd_vid = rk.batch_draft.d_verify_ids; var pd_avp = rk.batch_mtp_aux + aux_v_pos;
                var pd_sm: u64 = if (any_stoch) rk.batch_draft.d_slot_meta else 0;
                var pB: i32 = @intCast(B); var pM: i32 = @intCast(M);
                var sargs = [_]?*anyopaque{ &ph_ids, &ph_pos, &ph_vp, &ph_sm, &pd_tok, &pd_pos, &pd_vid, &pd_avp, &pd_sm, &pB, &pM };
                try eng.hip.launchOn(rk.stream, rk.k.w38_batch_stage_pre, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &sargs);
                try hip_graph.launchBatchMtpDepthGraphRank(eng, ri, B, depth, any_stoch, false, all_short);
                try hip_graph.launchBatchMtpDepthGraphRank(eng, ri, B, depth, any_stoch, true, all_short);
                if (ri == 0) {
                    try eng.hip.dtohAsync(rk.batch_meta_host.host[pinned.off_draft_ids .. pinned.off_draft_ids + d_bytes], rk.batch_draft.d_draft_ids, rk.stream);
                    if (any_stoch) {
                        if (rk.batch_draft.d_mids == rk.batch_draft.d_mvals + m_stride) {
                            try eng.hip.dtohAsync(rk.batch_meta_host.host[pinned.off_draft_mvals .. pinned.off_draft_mvals + m_stride + m_bytes], rk.batch_draft.d_mvals, rk.stream);
                        } else {
                            try eng.hip.dtohAsync(rk.batch_meta_host.host[pinned.off_draft_mvals .. pinned.off_draft_mvals + m_bytes], rk.batch_draft.d_mvals, rk.stream);
                            try eng.hip.dtohAsync(rk.batch_meta_host.host[pinned.off_draft_mids .. pinned.off_draft_mids + m_bytes], rk.batch_draft.d_mids, rk.stream);
                        }
                    }
                }
                if (any_stoch) try pinned.queueTopkDtohRank(eng, rk, 0, B * M) else try pinned.queueArgmaxDtohRank(eng, rk, B * M);
            }
            for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try eng.hip.syncStream(rk.stream); }
            try post_mod.readAndVerifyBatch(eng, items, B, depth, M, any_stoch, true, true, &post.drafts, &draft_dists, out_res);
        } else {
            var v_ids: [max_batch_rows]i32 = @splat(0);
            var v_pos: [max_batch_rows]i32 = undefined;
            for (items, 0..) |it, b| {
                v_ids[b * M] = @intCast(it.tok);
                for (0..M) |r| v_pos[b * M + r] = @intCast(it.pos + @as(u32, @intCast(r)));
            }
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                try stageHtodBank(eng, rk, rk.prefill_token_ids, bank_off, boff_draft_ids, std.mem.sliceAsBytes(ids_i32[0..B]));
                try stageHtodBank(eng, rk, rk.batch_pos, bank_off, boff_draft_pos, std.mem.sliceAsBytes(pos_i32[0..B]));
                try stageHtodBank(eng, rk, rk.batch_draft.d_verify_ids, bank_off, boff_v_ids, std.mem.sliceAsBytes(v_ids[0 .. B * M]));
                if (any_stoch) try stageHtodBank(eng, rk, rk.batch_draft.d_slot_meta, bank_off, boff_slot_meta, std.mem.sliceAsBytes(smeta[0 .. B * 8]));
            }
            try hip_graph.runBatchMtpDepthGraph(eng, B, depth, any_stoch, false, all_short, runBatchMtpChainGraphable);
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                try stageHtodBank(eng, rk, rk.batch_pos, bank_off, boff_v_pos, std.mem.sliceAsBytes(v_pos[0 .. B * M]));
            }
            try hip_graph.runBatchMtpDepthGraph(eng, B, depth, any_stoch, true, all_short, runBatchVerifyGraphable);
            const rk0 = &eng.ranks[0];
            try eng.hip.setDevice(rk0.device_id);
            try eng.hip.dtohAsync(rk0.batch_meta_host.host[pinned.off_draft_ids .. pinned.off_draft_ids + d_bytes], rk0.batch_draft.d_draft_ids, rk0.stream);
            if (any_stoch) {
                try eng.hip.dtohAsync(rk0.batch_meta_host.host[pinned.off_draft_mvals .. pinned.off_draft_mvals + m_bytes], rk0.batch_draft.d_mvals, rk0.stream);
                try eng.hip.dtohAsync(rk0.batch_meta_host.host[pinned.off_draft_mids .. pinned.off_draft_mids + m_bytes], rk0.batch_draft.d_mids, rk0.stream);
            }
            try post_mod.readAndVerifyBatch(eng, items, B, depth, M, any_stoch, true, false, &post.drafts, &draft_dists, out_res);
        }
    } else {
        try launchGatherMtpLastNorm(eng, rows_b, dim);
        var cur_toks: [max_mtp_batch]u32 = undefined;
        for (items, 0..) |it, b| cur_toks[b] = it.tok;
        const dh0 = eng.ranks[0].draft_lm_head;
        const use_ranked = ((dh0.i8w32_w != 0 or dh0.q_codes != 0) and eng.ranks[0].host_draft_lut.len > 0);
        for (0..depth) |di| {
            var ids_i32: [max_mtp_batch]i32 = undefined;
            var pos_i32: [max_mtp_batch]i32 = undefined;
            for (items, 0..) |it, b| {
                ids_i32[b] = @intCast(cur_toks[b]);
                pos_i32[b] = @intCast(it.mtp_pos + @as(u32, @intCast(di)));
            }
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                try stageHtodBank(eng, rk, rk.prefill_token_ids, bank_off, boff_draft_ids, std.mem.sliceAsBytes(ids_i32[0..B]));
                try stageHtodBank(eng, rk, rk.batch_pos, bank_off, boff_draft_pos, std.mem.sliceAsBytes(pos_i32[0..B]));
            }
            if (eng.policy.graphs and eng.policy.shm_ar) try hip_graph.runBatchMtpDraftGraph(eng, B, any_stoch, runMtpDraftBatchGraphable) else try body.runMtpDraftBatchStep(eng, B, rows_b, dim, latent, any_stoch, use_ranked);
            if (any_stoch) try readBatchSamples(eng, items, B, use_ranked, &cur_toks, &draft_dists, di) else try pinned.readArgmaxRows(eng, B, use_ranked, cur_toks[0..B]);
            for (0..B) |b| post.drafts[b][di] = cur_toks[b];
        }
        var v_ids: [max_batch_rows]i32 = undefined;
        var v_pos: [max_batch_rows]i32 = undefined;
        for (items, 0..) |it, b| {
            v_ids[b * M + 0] = @intCast(it.tok);
            v_pos[b * M + 0] = @intCast(it.pos);
            for (0..depth) |di| {
                v_ids[b * M + 1 + di] = @intCast(post.drafts[b][di]);
                v_pos[b * M + 1 + di] = @intCast(it.pos + 1 + @as(u32, @intCast(di)));
            }
        }
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try stageHtodBank(eng, rk, rk.prefill_token_ids, bank_off, boff_v_ids, std.mem.sliceAsBytes(v_ids[0 .. B * M]));
            try stageHtodBank(eng, rk, rk.batch_pos, bank_off, boff_v_pos, std.mem.sliceAsBytes(v_pos[0 .. B * M]));
        }
        if (eng.policy.graphs and eng.policy.shm_ar) {
            try hip_graph.runBatchMtpDepthGraph(eng, B, depth, any_stoch, true, all_short, runBatchVerifyGraphable);
        } else {
            const prev_skip = eng.capture_skip_dsa_indexer;
            eng.capture_skip_dsa_indexer = all_short;
            defer eng.capture_skip_dsa_indexer = prev_skip;
            try body.runBatchVerifyBody(eng, B, M, rows_bm, dim, latent, nres, any_stoch);
        }
        try post_mod.readAndVerifyBatch(eng, items, B, depth, M, any_stoch, false, false, &post.drafts, &draft_dists, out_res);
    }
    for (0..B) |b| post.res[b] = out_res[b];
    return post;
}

fn launchGatherMtpLastNorm(eng: anytype, rows_b: i32, dim: i32) !void {
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        var pd = rk.norm_buf; var pp = rk.batch_mtp_aux; var pi = rk.batch_mtp_aux + aux_rb_ids;
        var pb = rows_b; var pm: i32 = 1; var pdim = dim; var pmode: i32 = 0;
        var args = [_]?*anyopaque{ &pd, &pp, &pi, &pb, &pm, &pdim, &pmode };
        try eng.hip.launchOn(rk.stream, rk.k.w10_bf16_rows_ptrs, .{ bf16RowsGridX(eng.cfg.dim), @intCast(rows_b), 1 }, .{ 256, 1, 1 }, 0, &args);
    }
}

fn runBatchMtpChainBody(eng: anytype, B: usize, depth: usize, any_stoch: bool) !void {
    const rows_b: i32 = @intCast(B);
    const dim: i32 = @intCast(eng.cfg.dim);
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    const dh0 = eng.ranks[0].draft_lm_head;
    const use_ranked = ((dh0.i8w32_w != 0 or dh0.q_codes != 0) and eng.ranks[0].d_draft_lut != 0 and eng.ranks[0].host_draft_lut.len > 0);
    try launchGatherMtpLastNorm(eng, rows_b, dim);
    var pb: i32 = @intCast(B);
    var pdepth: i32 = @intCast(depth);
    var pk: i32 = if (any_stoch) @intCast(sampling.gpu_topk_k) else 1;
    var pstoch: i32 = if (any_stoch) 1 else 0;
    for (0..depth) |di| {
        try body.runMtpDraftBatchStep(eng, B, rows_b, dim, latent, any_stoch, use_ranked);
        const si: usize = di & 7;
        var pstep: i32 = @intCast(di);
        for (eng.ranks, 0..) |*rk, ri| {
            const peer = &eng.ranks[1 - ri];
            try eng.hip.setDevice(rk.device_id);
            var plv = if (any_stoch) rk.topk_vals_buf else rk.argmax_val_buf;
            var pli = if (any_stoch) rk.topk_ids_buf else rk.argmax_buf;
            var plut: u64 = if (use_ranked) rk.d_draft_lut else 0;
            var plut_len: i32 = if (use_ranked) @intCast(rk.host_draft_lut.len) else 0;
            var ppv = peer.batch_draft.p2p_vals + si * 16 * 64 * 4;
            var ppi = peer.batch_draft.p2p_ids + si * 16 * 64 * 4;
            var pliv = rk.batch_draft.p2p_vals + si * 16 * 64 * 4;
            var plii = rk.batch_draft.p2p_ids + si * 16 * 64 * 4;
            var prflg = peer.batch_draft.p2p_flag + si * 16 * 4;
            var plflg = rk.batch_draft.p2p_flag + si * 16 * 4;
            var plseq = rk.batch_draft.p2p_seq + si * 16 * 4;
            var ptids = rk.prefill_token_ids;
            var ppos = rk.batch_pos;
            var psmeta = rk.batch_draft.d_slot_meta;
            var pdids = rk.batch_draft.d_draft_ids;
            var pvids = rk.batch_draft.d_verify_ids;
            var pmv: u64 = if (any_stoch) rk.batch_draft.d_mvals else 0;
            var pmi: u64 = if (any_stoch) rk.batch_draft.d_mids else 0;
            var args = [_]?*anyopaque{ &plv, &pli, &plut, &ppv, &ppi, &pliv, &plii, &prflg, &plflg, &plseq, &ptids, &ppos, &psmeta, &pdids, &pvids, &pmv, &pmi, &pb, &pdepth, &pstep, &pk, &plut_len, &pstoch };
            try eng.hip.launchOn(rk.stream, rk.k.w15.w17_p2p_batch_draft_merge, .{ @intCast(B), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        }
    }
}

fn runBatchMtpChainGraphable(eng: anytype, B: usize, depth: usize, any_stoch: bool) !void {
    try runBatchMtpChainBody(eng, B, depth, any_stoch);
    const n_rows: i32 = @intCast(B * (depth + 1));
    const v_bytes = B * (depth + 1) * @sizeOf(i32);
    const fast = useFastBatchStage(eng);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        if (fast) {
            var pd_tok = rk.prefill_token_ids; var pd_vid = rk.batch_draft.d_verify_ids;
            var pd_pos = rk.batch_pos; var pd_avp = rk.batch_mtp_aux + aux_v_pos; var pn = n_rows;
            var hargs = [_]?*anyopaque{ &pd_tok, &pd_vid, &pd_pos, &pd_avp, &pn };
            try eng.hip.launchOn(rk.stream, rk.k.w38_batch_chain_to_verify, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, &hargs);
        } else {
            try eng.hip.dtodAsync(rk.prefill_token_ids, rk.batch_draft.d_verify_ids, v_bytes, rk.stream);
        }
    }
}

fn runBatchFusedGraphable(eng: anytype, B: usize, depth: usize, any_stoch: bool) !void {
    const M: usize = depth + 1;
    try post_mod.launchBatchFusedPreCopy(eng, B, M, any_stoch);
    try runBatchMtpChainBody(eng, B, depth, any_stoch);
    try post_mod.launchBatchChainToVerifyBridge(eng, B, M);
    try runBatchVerifyGraphable(eng, B, depth, any_stoch);
}

fn runMtpDraftBatchGraphable(eng: anytype, B: usize, any_stoch: bool) !void {
    const dh0 = eng.ranks[0].draft_lm_head;
    const use_ranked = ((dh0.i8w32_w != 0 or dh0.q_codes != 0) and eng.ranks[0].host_draft_lut.len > 0);
    return body.runMtpDraftBatchStep(eng, B, @intCast(B), @intCast(eng.cfg.dim), @intCast(eng.cfg.moe.expert_latent_dim), any_stoch, use_ranked);
}

fn runBatchVerifyGraphable(eng: anytype, B: usize, depth: usize, any_stoch: bool) !void {
    const M: usize = depth + 1;
    return body.runBatchVerifyBody(eng, B, M, @intCast(B * M), @intCast(eng.cfg.dim), @intCast(eng.cfg.moe.expert_latent_dim), @intCast(eng.cfg.wide_residual.num_residuals), any_stoch);
}

fn readBatchSamples(eng: anytype, items: []const BatchMtpItem, B: usize, use_ranked: bool, out_toks: []u32, out_dists: *[max_mtp_batch][max_batch_depth]sampling.TopKDist, di: usize) !void {
    const k: usize = sampling.gpu_topk_k;
    var all_vals: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]f32 = undefined;
    var all_ids: [2][pinned.max_pinned_rows * sampling.gpu_topk_k]i32 = undefined;
    try pinned.readTopkRows(eng, 0, B, use_ranked, &all_vals, &all_ids);
    for (items, 0..) |it, b| {
        const dist = if (eng.ranks.len > 1)
            sampling.buildTopKDistMerged2(all_vals[0][b * k .. (b + 1) * k], all_ids[0][b * k .. (b + 1) * k], all_vals[1][b * k .. (b + 1) * k], all_ids[1][b * k .. (b + 1) * k], it.temperature, it.top_k, it.top_p, it.min_p)
        else
            sampling.buildTopKDist(all_vals[0][b * k .. (b + 1) * k], all_ids[0][b * k .. (b + 1) * k], it.temperature, it.top_k, it.top_p, it.min_p);
        out_dists[b][di] = dist;
        out_toks[b] = if (it.temperature > 0.0) dist.sample(it.rng) else dist.ids[0];
    }
}

test "w30b rollback packing, grid sizing, argmax blocks, and coalesced pinned layout" {
    _ = post_mod;
    try std.testing.expectEqual(@as(i32, 0x10502), packRollbackSlot(5, 2));
    try std.testing.expectEqual(@as(i32, 0x10000), packRollbackSlot(0, 0));
    try std.testing.expectEqual(@as(u32, 32), gdpRollbackGridX(16 * 128 * 64, 16 * 128 * 3, 16 * 128 * 9, 16 * 64 * 9));
    try std.testing.expectEqual(@as(u32, 2), bf16RowsGridX(3072));
    try std.testing.expectEqual(@as(u32, 1), bf16RowsGridX(2048));
    try std.testing.expectEqual(@as(i32, 64), hip_ops.argmaxBlocksForRows(1));
    try std.testing.expectEqual(@as(i32, 16), hip_ops.argmaxBlocksForRows(4));
    try std.testing.expectEqual(@as(i32, 8), hip_ops.argmaxBlocksForRows(8));
    try std.testing.expectEqual(@as(i32, 4), hip_ops.argmaxBlocksForRows(16));
    try std.testing.expectEqual(@as(i32, 2), hip_ops.argmaxBlocksForRows(32));
    try std.testing.expectEqual(@as(i32, 1), hip_ops.argmaxBlocksForRows(64));
    try std.testing.expect(pinned.off_chain_out_192 + 192 <= pinned.off_prefill_ids_256);
    try std.testing.expectEqual(pinned.off_argmax_id, pinned.off_argmax_val + pinned.max_pinned_rows * @sizeOf(f32));
}
