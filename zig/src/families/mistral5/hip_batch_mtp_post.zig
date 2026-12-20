//! Mistral 5 HIP TP2 batched MTP Step-3 post-verify graph (W39C), zero-SDMA staging, and lazy verification (W38B).
const std = @import("std");
const mtp_mod = @import("mtp.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w19 = @import("hip_ops_w19.zig");
const ops_w20 = @import("hip_ops_w20.zig");
const ops_w35 = @import("hip_ops_w35.zig");
const ops_w41 = @import("hip_ops_w41.zig");
const hip_graph = @import("hip_graph.zig");
const sampling = @import("hip_sampling.zig");
const pinned = @import("hip_pinned.zig");

pub const max_mtp_batch: usize = 16;
pub const max_batch_depth: usize = mtp_mod.max_mtp_depth;
pub const max_batch_rows: usize = 64;

// Disjoint per-bank offsets inside each 256 KiB ping-pong staging bank of rk.batch_meta_host (eager fallback).
pub const boff_rb_ids: usize = 2304; // 64 B (contiguous with keep_ids & ref_snaps!)
pub const boff_keep_ids: usize = 2368; // 64 B
pub const boff_ref_snaps: usize = 2432; // 512 B (ends at 2944 <= boff_ref_ids)
pub const boff_ref_ids: usize = 3072; // 256 B
pub const boff_ref_pos: usize = 3328; // 256 B
pub const boff_ref_mqa: usize = 3584; // 3072 B

// Disjoint device offsets inside rk.batch_mtp_aux (128 KiB).
pub const aux_rb_ids: u64 = 128;
pub const aux_keep_ids: u64 = 192;
pub const aux_ref_snaps: u64 = 256;
pub const aux_rb_ptrs: u64 = 1024;
pub const aux_ref_mqa: u64 = 66560;

// Contiguous VRAM working block inside rk.batch_mtp_aux [66560..70272) for graphed Step-3 SCOPE_SYS copies.
pub const aux_work_base: u64 = 66560;
pub const aux_work_rb_ids: u64 = aux_work_base + 0;
pub const aux_work_keep_ids: u64 = aux_work_base + 64;
pub const aux_work_ref_snaps: u64 = aux_work_base + 128;
pub const aux_work_ref_mqa: u64 = aux_work_base + 640;
pub const aux_gdp_slot_meta: u64 = 73728; // 64 B [73728..73792), disjoint from aux_work [66560..70272)

// Relative offsets inside hip_graph.off_batch_fused_pre (1152 B).
pub const pre_off_draft_ids: usize = 0;
pub const pre_off_draft_pos: usize = 64;
pub const pre_off_v_ids: usize = 128;
pub const pre_off_v_pos: usize = 384;
pub const pre_off_slot_meta: usize = 640;

// Relative offsets inside hip_graph.off_batch_s3_pack (4224 B).
pub const s3_off_rb_ids: usize = 0;
pub const s3_off_keep_ids: usize = 64;
pub const s3_off_ref_snaps: usize = 128;
pub const s3_off_ref_mqa: usize = 640;
pub const s3_off_ref_ids: usize = 3712;
pub const s3_off_ref_pos: usize = 3968;

pub const BatchMtpPostState = struct {
    B: usize,
    depth: usize,
    M: usize,
    bank_off: usize,
    slots: [max_mtp_batch]usize = @splat(0),
    pos: [max_mtp_batch]u32 = @splat(0),
    drafts: [max_mtp_batch][max_batch_depth]u32 = @splat(@splat(0)),
    res: [max_mtp_batch]mtp_mod.VerifyResult = undefined,
};

pub fn canUseZeroSdmaBatchGraphs(eng: anytype) bool {
    if (!eng.policy.graphs or !eng.policy.shm_ar) return false;
    for (eng.ranks) |*rk| {
        if (rk.k.w17.w32_copy_sys_to_vram == null) return false;
        if (rk.batch_meta_host.dev == 0 or rk.batch_meta_host.host.len < hip_graph.off_batch_s3_pack + 4224) return false;
    }
    return true;
}

/// Stages all per-round batched Draft+Verify inputs into coherent host memory with zero `htodAsync` calls.
pub fn writeBatchFusedPre(
    eng: anytype, ids_i32: []const i32, pos_i32: []const i32, v_ids: []const i32,
    v_pos: []const i32, smeta: []const i32, any_stoch: bool,
) void {
    const b_ids = std.mem.sliceAsBytes(ids_i32);
    const b_pos = std.mem.sliceAsBytes(pos_i32);
    const b_vids = std.mem.sliceAsBytes(v_ids);
    const b_vpos = std.mem.sliceAsBytes(v_pos);
    const b_sm = std.mem.sliceAsBytes(smeta);
    for (eng.ranks) |*rk| {
        const base = rk.batch_meta_host.host[hip_graph.off_batch_fused_pre..];
        @memcpy(base[pre_off_draft_ids .. pre_off_draft_ids + b_ids.len], b_ids);
        @memcpy(base[pre_off_draft_pos .. pre_off_draft_pos + b_pos.len], b_pos);
        @memcpy(base[pre_off_v_ids .. pre_off_v_ids + b_vids.len], b_vids);
        @memcpy(base[pre_off_v_pos .. pre_off_v_pos + b_vpos.len], b_vpos);
        if (any_stoch) @memcpy(base[pre_off_slot_meta .. pre_off_slot_meta + b_sm.len], b_sm);
    }
    hip_graph.hostWriteFence();
}

/// In-graph Node 0 for fused batched Draft+Verify: copies coherent host inputs to VRAM via SCOPE_SYS loads.
pub fn launchBatchFusedPreCopy(eng: anytype, B: usize, M: usize, any_stoch: bool) !void {
    const b_b: i64 = @intCast(B * @sizeOf(i32));
    const b_bm: i64 = @intCast(B * M * @sizeOf(i32));
    const b_sm: i64 = if (any_stoch) @intCast(B * 8 * @sizeOf(i32)) else 0;
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const src = rk.batch_meta_host.dev + hip_graph.off_batch_fused_pre;
        const d3: u64 = if (any_stoch) rk.batch_draft.d_slot_meta else 0;
        const s3: u64 = if (any_stoch) src + pre_off_slot_meta else 0;
        try hip_graph.launchCopySysToVram(
            eng, rk,
            rk.prefill_token_ids, src + pre_off_draft_ids, b_b,
            rk.batch_pos, src + pre_off_draft_pos, b_b,
            rk.batch_draft.d_verify_ids, src + pre_off_v_ids, b_bm,
            d3, s3, b_sm,
        );
    }
}

/// In-graph zero-SDMA bridge between batched draft chain and verify: loads `v_pos` and copies `d_verify_ids`.
pub fn launchBatchChainToVerifyBridge(eng: anytype, B: usize, M: usize) !void {
    const b_bm: i64 = @intCast(B * M * @sizeOf(i32));
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const src = rk.batch_meta_host.dev + hip_graph.off_batch_fused_pre + pre_off_v_pos;
        try hip_graph.launchCopySysToVram(
            eng, rk,
            rk.batch_pos, src, b_bm,
            rk.prefill_token_ids, rk.batch_draft.d_verify_ids, b_bm,
            0, 0, 0, 0, 0, 0,
        );
    }
}

/// Capturable fixed-topology Step-3 body for `(B, tot)` — zero host branching, 100% L2-coherent SCOPE_SYS staging.
pub fn runBatchPostGraphBody(eng: anytype, B: usize, tot: usize) !void {
    const n_gdp = eng.cfg.countKind(.gdp);
    const dim: i32 = @intCast(eng.cfg.dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const rows_b: i32 = @intCast(B);
    const row_gx: u32 = bf16RowsGridX(eng.cfg.dim);
    const work_bytes: i64 = if (tot == 0) 128 else @intCast(640 + tot * 6 * @sizeOf(u64));
    const r_bytes: i64 = @intCast(tot * @sizeOf(i32));

    for (eng.ranks) |*rk| {
        rk.clearDenseQuant();
        try eng.hip.setDevice(rk.device_id);
        const src = rk.batch_meta_host.dev + hip_graph.off_batch_s3_pack;
        const d1: u64 = if (tot > 0) rk.prefill_token_ids else 0;
        const s1: u64 = if (tot > 0) src + s3_off_ref_ids else 0;
        const d2: u64 = if (tot > 0) rk.batch_pos else 0;
        const s2: u64 = if (tot > 0) src + s3_off_ref_pos else 0;
        try hip_graph.launchCopySysToVram(eng, rk, rk.batch_mtp_aux + aux_work_base, src, work_bytes, d1, s1, r_bytes, d2, s2, r_bytes, 0, 0, 0);

        if (n_gdp > 0) {
            const gdp_h: usize = rk.dims.gdp_heads;
            var se: i32 = @intCast(gdp_h * eng.cfg.gdp.qk_head_dim * eng.cfg.gdp.v_head_dim);
            var qe: i32 = @intCast(gdp_h * eng.cfg.gdp.qk_head_dim * 3);
            var ke: i32 = @intCast(@as(usize, @intCast(qe)) * eng.cfg.gdp.num_householder);
            var ve: i32 = @intCast(gdp_h * eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder * 3);
            const use_ring = canUseGdpRingBatch(eng);
            const gx = if (use_ring) qkvRollbackGridX(qe, ke, ve, 4) else gdpRollbackGridX(se, qe, ke, ve);
            var ptbl = rk.batch_mtp_aux + aux_rb_ptrs; var pacc = rk.batch_mtp_aux + aux_work_rb_ids;
            var pb = rows_b; var pnl: i32 = @intCast(n_gdp);
            var pdcur: u64 = if (use_ring) rk.d_gdp_cur_slot else 0;
            var args = [_]?*anyopaque{ &ptbl, &pacc, &pb, &pnl, &se, &qe, &ke, &ve, &pdcur };
            try eng.hip.launchOn(rk.stream, rk.k.w10_gdp_rollback_batch, .{ gx, @intCast(n_gdp), @intCast(B) }, .{ 256, 1, 1 }, 0, &args);
        }
        {
            var pd = rk.mtp_norm_snaps; var pp = rk.batch_mtp_aux; var pi = rk.batch_mtp_aux + aux_work_keep_ids;
            var pb = rows_b; var pm: i32 = 0; var pdim = dim; var pmode: i32 = 1;
            var sargs = [_]?*anyopaque{ &pd, &pp, &pi, &pb, &pm, &pdim, &pmode };
            try eng.hip.launchOn(rk.stream, rk.k.w10_bf16_rows_ptrs, .{ row_gx, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &sargs);
        }
        if (tot > 0) {
            try launchRefreshMtpRowsRank(eng, rk, @intCast(tot), dim, hd, idx_d, rk.batch_mtp_aux + aux_work_ref_snaps, rk.batch_mtp_aux + aux_work_ref_mqa);
        }
    }
}

fn launchRefreshMtpRowsRank(eng: anytype, rk: anytype, rows: i32, dim: i32, hd: i32, idx_d: i32, snaps_dev: u64, mqa_dev: u64) !void {
    const tot: usize = @intCast(rows);
    {
        var pd = rk.norm_buf; var pp = snaps_dev; var pi = rk.batch_mtp_aux + aux_work_rb_ids;
        var pb = rows; var pm: i32 = 1; var pdim = dim; var pmode: i32 = 0;
        var gargs = [_]?*anyopaque{ &pd, &pp, &pi, &pb, &pm, &pdim, &pmode };
        try eng.hip.launchOn(rk.stream, rk.k.w10_bf16_rows_ptrs, .{ bf16RowsGridX(eng.cfg.dim), @intCast(tot), 1 }, .{ 256, 1, 1 }, 0, &gargs);
    }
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
    const m = &rk.mtp.mqa;
    try ops_w15.rmsNormForLinear(eng, rk, rk.ffn_out, rk.mtp.attn_norm, rk.norm_buf, m.wk, true, rows, dim);
    if (try ops_w41.tryRunMqaKvProjLnWriteW41(eng, rk, m, null, mqa_dev, 0, rows, true, false, dim, false)) return;
    if (try ops_w20.tryMqaBf16MultiW20(eng, rk, m, rows, hd, idx_d, 0, dim, true, false) != .fused_kv_and_idx) {
        try hip_ops.gemvLinearRows(eng, rk, m.wk, rk.norm_buf, rk.mqa_k, rows, hd, dim, false);
        try hip_ops.gemvLinearRows(eng, rk, m.wv, rk.norm_buf, rk.mqa_v, rows, hd, dim, false);
        try hip_ops.gemvBf16Rows(eng, rk, m.idx_wk, rk.norm_buf, rk.idx_k_raw, rows, idx_d, dim, false);
    }
    try ops_w19.launchMqaLnKvWriteBatchW19(eng, rk, m, mqa_dev, rows, true, false, dim);
}

pub fn encodeKeepRow(slot_b: usize, M: usize, rollback_idx: usize) i32 { return @intCast(slot_b * M + rollback_idx); }
pub fn packRollbackSlot(slot_b: usize, acc_idx: usize) i32 { return @intCast(@as(u32, 0x10000) | ((@as(u32, @intCast(slot_b)) & 0xff) << 8) | (@as(u32, @intCast(acc_idx)) & 0xff)); }
pub fn canUseGdpRingBatch(eng: anytype) bool { return eng.ranks[0].d_gdp_cur_slot != 0 and eng.cfg.gdp.qk_head_dim == 128 and eng.cfg.gdp.v_head_dim == 64 and eng.cfg.gdp.num_householder == 3 and (eng.cfg.dim & 7) == 0; }
pub fn advanceRingSlot(cur: u32, acc_idx: usize, ring_stride: u32) u32 { return if (ring_stride == 0) 0 else @intCast((@as(usize, cur) + 1 + acc_idx) % @as(usize, ring_stride)); }
pub fn packRollbackRingSlot(slot_b: usize, acc_idx: usize, phys_slot: usize, new_slot: usize, slot_only: bool) i32 {
    const f: u32 = 0x30000 | (if (slot_only) @as(u32, 0x40000) else 0);
    return @intCast(f | ((@as(u32, @intCast(slot_b)) & 0xff) << 8) | (@as(u32, @intCast(acc_idx)) & 0xff) | ((@as(u32, @intCast(phys_slot)) & 0xf) << 19) | ((@as(u32, @intCast(new_slot)) & 0xf) << 23));
}
pub fn qkvRollbackGridX(qe: i32, ke: i32, ve: i32, cap: usize) u32 {
    const nq: usize = (@as(usize, @intCast(qe)) * 2 + 4095) >> 12;
    const nk: usize = (@as(usize, @intCast(ke)) * 2 + 4095) >> 12;
    const nv: usize = (@as(usize, @intCast(ve)) * 2 + 4095) >> 12;
    return @intCast(@max(@as(usize, 1), @min(nq + nk + nv, cap)));
}
pub fn gdpRollbackGridX(se: i32, qe: i32, ke: i32, ve: i32) u32 {
    const max_bytes: usize = @intCast(@max(@max(@as(i64, se) * 4, @as(i64, ke) * 2), @max(@as(i64, qe) * 2, @as(i64, ve) * 2)));
    return @intCast(@max(@as(usize, 1), ((max_bytes + 15) / 16 + 1023) / 1024));
}
pub fn bf16RowsGridX(dim: usize) u32 { return @intCast(@max(@as(usize, 1), ((if ((dim & 7) == 0) dim >> 3 else dim) + 255) / 256)); }

fn copyToBank(rk: anytype, bank_off: usize, rel_off: usize, src: []const u8) void {
    const off = bank_off + rel_off;
    @memcpy(rk.batch_meta_host.host[off .. off + src.len], src);
}

/// Async Step 3 post-verify (W39C single-graph when eligible, else W38B 0-copyBuffer eager; overlaps worker wakeup!).
pub fn finishBatchMtp3Post(eng: anytype, st: *const BatchMtpPostState) !void {
    const B = st.B; const depth = st.depth; const M = st.M; const bank_off = st.bank_off;
    const rows_b: i32 = @intCast(B);
    const dim: i32 = @intCast(eng.cfg.dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const n_gdp = eng.cfg.countKind(.gdp);
    var rb_ids: [max_mtp_batch]i32 = @splat(-1);
    var keep_ids: [max_mtp_batch]i32 = @splat(0);
    var n_rb: usize = 0;
    var tot: usize = 0;
    var ids_i32: [max_batch_rows]i32 = undefined;
    var pos_i32: [max_batch_rows]i32 = undefined;
    var slot_for_row: [max_batch_rows]usize = undefined;
    var snap_for_row: [max_batch_rows]usize = undefined;
    for (0..B) |b| {
        for (0..st.res[b].accepted_drafts) |j| {
            ids_i32[tot] = @intCast(st.drafts[b][j]);
            pos_i32[tot] = @intCast(st.pos[b] + @as(u32, @intCast(j)));
            slot_for_row[tot] = st.slots[b];
            snap_for_row[tot] = b * M + j;
            tot += 1;
        }
    }
    var mp: [max_batch_rows * 6]u64 = undefined;
    var snap_ptrs: [max_batch_rows]u64 = undefined;
    const use_ring = canUseGdpRingBatch(eng);
    if (canUseZeroSdmaBatchGraphs(eng) and tot <= max_batch_rows) {
        for (0..B) |b| {
            keep_ids[b] = encodeKeepRow(b, M, st.res[b].rollback_index);
            const sl0 = &eng.ranks[0].slots[st.slots[b]];
            if (use_ring and sl0.gdp_ring_stride > M) {
                const ns = advanceRingSlot(sl0.gdp_cur_slot, st.res[b].rollback_index, sl0.gdp_ring_stride);
                for (eng.ranks) |*rk| rk.slots[st.slots[b]].gdp_cur_slot = ns;
                rb_ids[b] = packRollbackRingSlot(b, st.res[b].rollback_index, st.slots[b], ns, st.res[b].accepted_drafts >= depth);
            } else {
                rb_ids[b] = if (st.res[b].accepted_drafts < depth) packRollbackSlot(b, st.res[b].rollback_index) else -1;
            }
        }
        const b_rb = std.mem.sliceAsBytes(rb_ids[0..B]);
        const b_kp = std.mem.sliceAsBytes(keep_ids[0..B]);
        const b_rids = std.mem.sliceAsBytes(ids_i32[0..tot]);
        const b_rpos = std.mem.sliceAsBytes(pos_i32[0..tot]);
        for (eng.ranks) |*rk| {
            const base = rk.batch_meta_host.host[hip_graph.off_batch_s3_pack..];
            @memcpy(base[s3_off_rb_ids .. s3_off_rb_ids + b_rb.len], b_rb);
            @memcpy(base[s3_off_keep_ids .. s3_off_keep_ids + b_kp.len], b_kp);
            if (tot > 0) {
                for (0..tot) |r| {
                    snap_ptrs[r] = rk.mtp_norm_snaps + snap_for_row[r] * eng.cfg.dim * 2;
                    const mc = &rk.slots[slot_for_row[r]].mtp_mqa_cache;
                    mp[r * 6 + 0] = mc.k_cache; mp[r * 6 + 1] = mc.k_scale;
                    mp[r * 6 + 2] = mc.v_cache; mp[r * 6 + 3] = mc.v_scale;
                    mp[r * 6 + 4] = mc.k_idx_cache; mp[r * 6 + 5] = mc.k_idx_scale;
                }
                const b_sn = std.mem.sliceAsBytes(snap_ptrs[0..tot]);
                const b_mp = std.mem.sliceAsBytes(mp[0 .. tot * 6]);
                @memcpy(base[s3_off_ref_snaps .. s3_off_ref_snaps + b_sn.len], b_sn);
                @memcpy(base[s3_off_ref_mqa .. s3_off_ref_mqa + b_mp.len], b_mp);
                @memcpy(base[s3_off_ref_ids .. s3_off_ref_ids + b_rids.len], b_rids);
                @memcpy(base[s3_off_ref_pos .. s3_off_ref_pos + b_rpos.len], b_rpos);
            }
        }
        hip_graph.hostWriteFence();
        try hip_graph.runBatchPostGraph(eng, B, tot, runBatchPostGraphBody);
        return;
    }
    var all_ring = use_ring;
    for (0..B) |b| {
        keep_ids[b] = @intCast(st.res[b].rollback_index);
        const sl0 = &eng.ranks[0].slots[st.slots[b]];
        if (use_ring and sl0.gdp_ring_stride > M) {
            const ns = advanceRingSlot(sl0.gdp_cur_slot, st.res[b].rollback_index, sl0.gdp_ring_stride);
            for (eng.ranks) |*rk| rk.slots[st.slots[b]].gdp_cur_slot = ns;
            rb_ids[n_rb] = packRollbackRingSlot(b, st.res[b].rollback_index, st.slots[b], ns, st.res[b].accepted_drafts >= depth);
            n_rb += 1;
        } else {
            all_ring = false;
            if (st.res[b].accepted_drafts < depth) { rb_ids[n_rb] = packRollbackSlot(b, st.res[b].rollback_index); n_rb += 1; }
        }
    }
    const row_gx: u32 = bf16RowsGridX(eng.cfg.dim);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        copyToBank(rk, bank_off, boff_rb_ids, std.mem.sliceAsBytes(rb_ids[0..max_mtp_batch]));
        copyToBank(rk, bank_off, boff_keep_ids, std.mem.sliceAsBytes(keep_ids[0..max_mtp_batch]));
        if (tot > 0) {
            for (0..tot) |r| {
                snap_ptrs[r] = rk.mtp_norm_snaps + snap_for_row[r] * eng.cfg.dim * 2;
                const mc = &rk.slots[slot_for_row[r]].mtp_mqa_cache;
                mp[r * 6 + 0] = mc.k_cache; mp[r * 6 + 1] = mc.k_scale;
                mp[r * 6 + 2] = mc.v_cache; mp[r * 6 + 3] = mc.v_scale;
                mp[r * 6 + 4] = mc.k_idx_cache; mp[r * 6 + 5] = mc.k_idx_scale;
            }
            copyToBank(rk, bank_off, boff_ref_snaps, std.mem.sliceAsBytes(snap_ptrs[0..tot]));
            copyToBank(rk, bank_off, boff_ref_ids, std.mem.sliceAsBytes(ids_i32[0..tot]));
            copyToBank(rk, bank_off, boff_ref_pos, std.mem.sliceAsBytes(pos_i32[0..tot]));
            copyToBank(rk, bank_off, boff_ref_mqa, std.mem.sliceAsBytes(mp[0 .. tot * 6]));
        }
        const ctrl_bytes: usize = if (tot > 0) 128 + tot * 8 else 64 + B * 4;
        try pinned.copySysToVram4(
            eng, rk,
            .{ rk.batch_mtp_aux + aux_rb_ids, rk.prefill_token_ids, rk.batch_pos, rk.batch_mtp_aux + aux_ref_mqa },
            .{ bank_off + boff_rb_ids, bank_off + boff_ref_ids, bank_off + boff_ref_pos, bank_off + boff_ref_mqa },
            .{ ctrl_bytes, tot * 4, tot * 4, tot * 6 * 8 },
        );
        if (n_rb > 0 and n_gdp > 0) {
            const gdp_h: usize = rk.dims.gdp_heads;
            var se: i32 = @intCast(gdp_h * eng.cfg.gdp.qk_head_dim * eng.cfg.gdp.v_head_dim);
            var qe: i32 = @intCast(gdp_h * eng.cfg.gdp.qk_head_dim * 3);
            var ke: i32 = @intCast(@as(usize, @intCast(qe)) * eng.cfg.gdp.num_householder);
            var ve: i32 = @intCast(gdp_h * eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder * 3);
            const gx = if (all_ring) qkvRollbackGridX(qe, ke, ve, 4) else gdpRollbackGridX(se, qe, ke, ve);
            var ptbl = rk.batch_mtp_aux + aux_rb_ptrs; var pacc = rk.batch_mtp_aux + aux_rb_ids;
            var pb: i32 = @intCast(n_rb); var pnl: i32 = @intCast(n_gdp);
            var pdcur: u64 = if (use_ring) rk.d_gdp_cur_slot else 0;
            var args = [_]?*anyopaque{ &ptbl, &pacc, &pb, &pnl, &se, &qe, &ke, &ve, &pdcur };
            try eng.hip.launchOn(rk.stream, rk.k.w10_gdp_rollback_batch, .{ gx, @intCast(n_gdp), @intCast(n_rb) }, .{ 256, 1, 1 }, 0, &args);
        }
        {
            var pd = rk.mtp_norm_snaps; var pp = rk.batch_mtp_aux; var pi = rk.batch_mtp_aux + aux_keep_ids;
            var pb = rows_b; var pm: i32 = @intCast(M); var pdim = dim; var pmode: i32 = 1;
            var sargs = [_]?*anyopaque{ &pd, &pp, &pi, &pb, &pm, &pdim, &pmode };
            try eng.hip.launchOn(rk.stream, rk.k.w10_bf16_rows_ptrs, .{ row_gx, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &sargs);
        }
        if (tot > 0) {
            rk.clearDenseQuant();
            try launchRefreshMtpRowsRank(eng, rk, @intCast(tot), dim, hd, idx_d, rk.batch_mtp_aux + aux_ref_snaps, rk.batch_mtp_aux + aux_ref_mqa);
        }
    }
}

/// Zero-copy lazy verification directly from synced pinned host buffers (stops on first rejected draft per slot).
pub fn readAndVerifyBatch(
    eng: anytype, items: anytype, B: usize, depth: usize, M: usize,
    any_stoch: bool, from_chain: bool, already_synced: bool,
    drafts: *[max_mtp_batch][max_batch_depth]u32, draft_dists: *[max_mtp_batch][max_batch_depth]sampling.TopKDist,
    out_res: []mtp_mod.VerifyResult,
) !void {
    const rk0 = &eng.ranks[0];
    if (any_stoch) {
        const k: usize = sampling.gpu_topk_k;
        if (!already_synced) {
            for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try pinned.queueTopkDtohRank(eng, rk, 0, B * M); }
            for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try eng.hip.syncStream(rk.stream); }
        }
        const h_dids: [*]const i32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + pinned.off_draft_ids));
        const h_mvals: [*]const f32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + pinned.off_draft_mvals));
        const h_mids: [*]const i32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + pinned.off_draft_mids));
        const v0: [*]const f32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + pinned.off_topk_vals));
        const id0: [*]const i32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + pinned.off_topk_ids));
        const has_r1 = eng.ranks.len > 1;
        const v1: [*]const f32 = if (has_r1) @ptrCast(@alignCast(eng.ranks[1].batch_meta_host.host.ptr + pinned.off_topk_vals)) else v0;
        const id1: [*]const i32 = if (has_r1) @ptrCast(@alignCast(eng.ranks[1].batch_meta_host.host.ptr + pinned.off_topk_ids)) else id0;
        for (items, 0..) |it, b| {
            if (from_chain) {
                for (0..depth) |di| drafts[b][di] = @intCast(@max(h_dids[b * depth + di], 0));
            }
            if (it.temperature <= 0.0) {
                var vt: [max_batch_depth + 1]u32 = undefined;
                for (0..M) |r| {
                    const gr = b * M + r;
                    const d = if (has_r1)
                        sampling.buildTopKDistMerged2(v0[gr * k .. (gr + 1) * k], id0[gr * k .. (gr + 1) * k], v1[gr * k .. (gr + 1) * k], id1[gr * k .. (gr + 1) * k], 0.0, 0, 1.0, 0.0)
                    else
                        sampling.buildTopKDist(v0[gr * k .. (gr + 1) * k], id0[gr * k .. (gr + 1) * k], 0.0, 0, 1.0, 0.0);
                    vt[r] = d.ids[0];
                }
                out_res[b] = try mtp_mod.verifyGreedyDrafts(drafts[b][0..depth], vt[0..M]);
                continue;
            }
            var vr = mtp_mod.VerifyResult{ .accepted_drafts = 0, .rollback_index = depth, .proposed_drafts = depth, .emitted_count = 0, .emitted = @splat(0) };
            var rejected = false;
            for (0..depth) |di| {
                const gr = b * M + di;
                const td = if (has_r1)
                    sampling.buildTopKDistMerged2(v0[gr * k .. (gr + 1) * k], id0[gr * k .. (gr + 1) * k], v1[gr * k .. (gr + 1) * k], id1[gr * k .. (gr + 1) * k], it.temperature, it.top_k, it.top_p, it.min_p)
                else
                    sampling.buildTopKDist(v0[gr * k .. (gr + 1) * k], id0[gr * k .. (gr + 1) * k], it.temperature, it.top_k, it.top_p, it.min_p);
                const idx = b * depth + di;
                const dd = if (from_chain)
                    sampling.buildTopKDist(h_mvals[idx * 128 .. (idx + 1) * 128], h_mids[idx * 128 .. (idx + 1) * 128], it.temperature, it.top_k, it.top_p, it.min_p)
                else
                    draft_dists[b][di];
                if (sampling.checkStochasticDraftStep(drafts[b][di], &dd, &td, it.rng)) |res_tok| {
                    vr.emitted[vr.emitted_count] = res_tok;
                    vr.emitted_count += 1;
                    vr.rollback_index = di;
                    rejected = true;
                    break;
                }
                vr.emitted[vr.emitted_count] = drafts[b][di];
                vr.emitted_count += 1;
                vr.accepted_drafts += 1;
            }
            if (!rejected) {
                const gr = b * M + depth;
                const td = if (has_r1)
                    sampling.buildTopKDistMerged2(v0[gr * k .. (gr + 1) * k], id0[gr * k .. (gr + 1) * k], v1[gr * k .. (gr + 1) * k], id1[gr * k .. (gr + 1) * k], it.temperature, it.top_k, it.top_p, it.min_p)
                else
                    sampling.buildTopKDist(v0[gr * k .. (gr + 1) * k], id0[gr * k .. (gr + 1) * k], it.temperature, it.top_k, it.top_p, it.min_p);
                vr.emitted[vr.emitted_count] = td.sample(it.rng);
                vr.emitted_count += 1;
            }
            out_res[b] = vr;
        }
        return;
    }
    var best_ids: [max_batch_rows]u32 = @splat(0);
    if (already_synced) pinned.reduceSyncedArgmaxRows(eng, B * M, false, best_ids[0 .. B * M]) else try pinned.readArgmaxRows(eng, B * M, false, best_ids[0 .. B * M]);
    if (from_chain) {
        const h_dids: [*]const i32 = @ptrCast(@alignCast(rk0.batch_meta_host.host.ptr + pinned.off_draft_ids));
        for (0..B) |b| for (0..depth) |di| { drafts[b][di] = @intCast(@max(h_dids[b * depth + di], 0)); };
    }
    for (0..B) |b| out_res[b] = try mtp_mod.verifyGreedyDrafts(drafts[b][0..depth], best_ids[b * M .. (b + 1) * M]);
}

test "w38b: contiguous Step 3 control offsets & lazy stochastic rejection matches eager bit-for-bit" {
    try std.testing.expectEqual(boff_rb_ids + 64, boff_keep_ids);
    try std.testing.expectEqual(boff_keep_ids + 64, boff_ref_snaps);
    try std.testing.expect(boff_ref_snaps + max_batch_rows * 8 <= boff_ref_ids);
    try std.testing.expectEqual(aux_rb_ids + 64, aux_keep_ids);
    try std.testing.expectEqual(aux_keep_ids + 64, aux_ref_snaps);
    try std.testing.expect(aux_ref_snaps + max_batch_rows * 8 <= 768);
    try std.testing.expectEqual(pinned.off_topk_ids, pinned.off_topk_vals + pinned.max_pinned_rows * sampling.gpu_topk_k * 4);
    try std.testing.expectEqual(pinned.off_draft_mids, pinned.off_draft_mvals + pinned.max_pinned_rows * 128 * 4);

    // Prove O(N) 2-way merged TopKDist and lazy checkStochasticDraftStep match eager verification.
    var v0: [64]f32 = undefined;
    var id0: [64]i32 = undefined;
    var v1: [64]f32 = undefined;
    var id1: [64]i32 = undefined;
    var combined_v: [128]f32 = undefined;
    var combined_i: [128]i32 = undefined;
    for (0..64) |idx| {
        v0[idx] = 12.0 - @as(f32, @floatFromInt(idx)) * 0.35;
        id0[idx] = @intCast(idx * 2);
        v1[idx] = 11.8 - @as(f32, @floatFromInt(idx)) * 0.40;
        id1[idx] = @intCast(idx * 2 + 1);
        combined_v[idx] = v0[idx];
        combined_i[idx] = id0[idx];
        combined_v[64 + idx] = v1[idx];
        combined_i[64 + idx] = id1[idx];
    }
    const d_eager = sampling.buildTopKDist(&combined_v, &combined_i, 0.7, 0, 0.95, 0.005);
    const d_merged = sampling.buildTopKDistMerged2(&v0, &id0, &v1, &id1, 0.7, 0, 0.95, 0.005);
    try std.testing.expectEqual(d_eager.len, d_merged.len);
    for (0..d_eager.len) |j| {
        try std.testing.expectEqual(d_eager.ids[j], d_merged.ids[j]);
        try std.testing.expectApproxEqAbs(d_eager.probs[j], d_merged.probs[j], 1e-6);
    }
    // Verify lazy step-by-step stochastic verification matches eager verifyStochasticDrafts identically.
    const d_alt = sampling.buildTopKDistMerged2(&v1, &id1, &v0, &id0, 0.9, 0, 0.95, 0.005);
    const drafts = [_]u32{ d_merged.ids[0], d_merged.ids[3], d_merged.ids[1] };
    const ddists = [_]sampling.TopKDist{ d_alt, d_alt, d_alt };
    const tdists = [_]sampling.TopKDist{ d_merged, d_merged, d_merged, d_merged };
    var rng_a = std.Random.DefaultPrng.init(12345);
    var rng_b = std.Random.DefaultPrng.init(12345);
    const eager_res = try sampling.verifyStochasticDrafts(&drafts, &ddists, &tdists, &rng_a);
    var lazy_res = mtp_mod.VerifyResult{ .accepted_drafts = 0, .rollback_index = 3, .proposed_drafts = 3, .emitted_count = 0, .emitted = @splat(0) };
    var rej = false;
    for (0..3) |di| {
        if (sampling.checkStochasticDraftStep(drafts[di], &ddists[di], &tdists[di], &rng_b)) |tok| {
            lazy_res.emitted[lazy_res.emitted_count] = tok;
            lazy_res.emitted_count += 1;
            lazy_res.rollback_index = di;
            rej = true;
            break;
        }
        lazy_res.emitted[lazy_res.emitted_count] = drafts[di];
        lazy_res.emitted_count += 1;
        lazy_res.accepted_drafts += 1;
    }
    if (!rej) {
        lazy_res.emitted[lazy_res.emitted_count] = tdists[3].sample(&rng_b);
        lazy_res.emitted_count += 1;
    }
    try std.testing.expectEqual(eager_res.accepted_drafts, lazy_res.accepted_drafts);
    try std.testing.expectEqual(eager_res.rollback_index, lazy_res.rollback_index);
    try std.testing.expectEqual(eager_res.emitted_count, lazy_res.emitted_count);
    try std.testing.expectEqualSlices(u32, eager_res.emitted[0..eager_res.emitted_count], lazy_res.emitted[0..lazy_res.emitted_count]);

    // Verify unsorted per-rank input fallback & greedy temperature==0.0 fast-path match reference identically.
    const uv0 = [_]f32{ 1.0, 5.0, 3.0, 2.0 };
    const ui0 = [_]i32{ 10, 20, 30, 40 };
    const uv1 = [_]f32{ 4.5, 6.0, 0.5, 2.5 };
    const ui1 = [_]i32{ 50, 60, 70, 80 };
    const uv_all = uv0 ++ uv1;
    const ui_all = ui0 ++ ui1;
    const d_u_ref = sampling.buildTopKDist(&uv_all, &ui_all, 0.8, 4, 0.95, 0.0);
    const d_u_m2 = sampling.buildTopKDistMerged2(&uv0, &ui0, &uv1, &ui1, 0.8, 4, 0.95, 0.0);
    try std.testing.expectEqual(d_u_ref.len, d_u_m2.len);
    for (0..d_u_ref.len) |j| {
        try std.testing.expectEqual(d_u_ref.ids[j], d_u_m2.ids[j]);
        try std.testing.expectApproxEqAbs(d_u_ref.probs[j], d_u_m2.probs[j], 1e-6);
    }
    const d_greedy = sampling.buildTopKDistMerged2(&uv0, &ui0, &uv1, &ui1, 0.0, 0, 1.0, 0.0);
    try std.testing.expectEqual(@as(usize, 1), d_greedy.len);
    try std.testing.expectEqual(@as(u32, 60), d_greedy.ids[0]);
}

test "hip_batch_mtp_post: Wave 39C zero-SDMA staging offsets, M-independent scatter, and rollback mask" {
    try std.testing.expectEqual(@as(usize, 1152), pre_off_slot_meta + max_mtp_batch * 8 * @sizeOf(i32));
    try std.testing.expectEqual(@as(usize, 4224), s3_off_ref_pos + max_batch_rows * @sizeOf(i32));
    try std.testing.expect(aux_rb_ptrs + max_mtp_batch * 64 * 8 * @sizeOf(u64) <= aux_work_base);
    try std.testing.expect(aux_work_ref_mqa + max_batch_rows * 6 * @sizeOf(u64) <= 128 * 1024);
    for ([_]usize{ 2, 3, 4, 8 }) |M| {
        for (0..8) |b| for (0..M) |r| {
            try std.testing.expectEqual(@as(usize, b * M + r), @as(usize, @intCast(encodeKeepRow(b, M, r))));
        };
    }
    const packed_rb = packRollbackSlot(7, 2);
    try std.testing.expect(packed_rb >= 0 and ((packed_rb >> 8) & 0xff) == 7 and (packed_rb & 0xff) == 2);
}

test "hip_batch_mtp_post: Wave 46C zero-copy O(1) GDP ring-slot bijection, bit layout & qkv grid" {
    try std.testing.expect(aux_work_ref_mqa + max_batch_rows * 6 * @sizeOf(u64) <= aux_gdp_slot_meta);
    try std.testing.expect(aux_gdp_slot_meta + max_mtp_batch * @sizeOf(i32) <= 128 * 1024);
    try std.testing.expectEqual(@as(u32, 4), qkvRollbackGridX(7680, 23040, 11520, 4));
    try std.testing.expectEqual(@as(u32, 8), qkvRollbackGridX(7680, 23040, 11520, 8));
    // Verify packed ring rollback word round-trips all fields for slots 0..15, acc 0..7, new_slot 0..8.
    for (0..16) |ps| for (0..8) |acc| for (0..9) |ns| for ([_]bool{ false, true }) |so| {
        const w = packRollbackRingSlot(ps & 7, acc, ps, ns, so);
        try std.testing.expect(w > 0 and (w & 0x30000) == 0x30000);
        try std.testing.expectEqual(so, (w & 0x40000) != 0);
        try std.testing.expectEqual(@as(i32, @intCast(ps & 7)), (w >> 8) & 0xff);
        try std.testing.expectEqual(@as(i32, @intCast(acc)), w & 0xff);
        try std.testing.expectEqual(@as(i32, @intCast(ps)), (w >> 19) & 0xf);
        try std.testing.expectEqual(@as(i32, @intCast(ns)), (w >> 23) & 0xf);
    };
    // Simulate 128 mixed d=2,3,5,7 rounds over R=5,9: active S never aliases written snaps and matches truth.
    for ([_]struct { d: usize, r: u32 }{ .{ .d = 2, .r = 5 }, .{ .d = 3, .r = 5 }, .{ .d = 5, .r = 9 }, .{ .d = 7, .r = 9 } }) |c| {
        var cur: u32 = 0;
        var ring: [16]u64 = @splat(0);
        var truth: u64 = 100;
        ring[0] = truth;
        for (0..128) |step| {
            const m = c.d + 1;
            const s0 = ring[cur];
            try std.testing.expectEqual(truth, s0);
            for (0..m) |t| {
                const dst = (@as(usize, cur) + 1 + t) % c.r;
                try std.testing.expect(dst != cur); // S_before never overwritten during verify!
                ring[dst] = s0 + @as(u64, t) + 1;
            }
            const acc = (step * 5 + 1) % m; // tests both rejection (acc < d) and full accept (acc == d)
            cur = advanceRingSlot(cur, acc, c.r);
            truth += @as(u64, acc) + 1;
            try std.testing.expectEqual(truth, ring[cur]);
        }
    }
}
