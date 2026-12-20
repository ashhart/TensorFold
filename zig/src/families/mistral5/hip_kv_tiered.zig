//! Fast 3-tier NVMe KV & Indexer staging for Mistral 5 HIP: pinned DMA, 32-row dedup WMMA prefill, uniform 512K slots.
const std = @import("std");
const kv_nvme = @import("kv_nvme.zig");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w17 = @import("hip_ops_w17.zig");

pub const tile_rows_max: usize = 32;
pub const max_bank_toks: usize = 65_536;
pub const bank_stride_bytes: usize = 36 * 1024 * 1024;

pub const IdxPtrs = struct { k_idx: u64, k_idx_scale: u64 };

pub const BankLayout = struct {
    remap_off: usize,
    k_off: usize,
    ks_off: usize,
    v_off: usize,
    vs_off: usize,
    total_bytes: usize,
};

/// Shared 256B-aligned relative layout for host & device tiered-KV banks so 1 contiguous copy transfers all 5 regions.
pub fn computeBankLayout(total_idx: usize, n_uniq: usize, head_dim: usize) BankLayout {
    const k_off = std.mem.alignForward(usize, total_idx * 4, 256);
    const ks_off = std.mem.alignForward(usize, k_off + n_uniq * head_dim, 256);
    const v_off = std.mem.alignForward(usize, ks_off + n_uniq * 4, 256);
    const vs_off = std.mem.alignForward(usize, v_off + n_uniq * head_dim, 256);
    const total_bytes = std.mem.alignForward(usize, vs_off + n_uniq * 4, 16);
    return .{ .remap_off = 0, .k_off = k_off, .ks_off = ks_off, .v_off = v_off, .vs_off = vs_off, .total_bytes = total_bytes };
}

pub const StageLayout = struct {
    k_off: usize,
    ks_off: usize,
    v_off: usize,
    vs_off: usize,
    ki_off: usize,
    kis_off: usize,
};

/// 256B-aligned host staging offsets for flush/writeTieredPrefillKv so `w32_copy_vram_to_sys` hits 16B vectorized path.
pub fn computeStageLayout(rows: usize, head_dim: usize, idx_dim: usize) StageLayout {
    const ks_off = std.mem.alignForward(usize, rows * head_dim, 256);
    const v_off = std.mem.alignForward(usize, ks_off + rows * 4, 256);
    const vs_off = std.mem.alignForward(usize, v_off + rows * head_dim, 256);
    const ki_off = std.mem.alignForward(usize, vs_off + rows * 4, 256);
    const kis_off = std.mem.alignForward(usize, ki_off + rows * idx_dim, 256);
    return .{ .k_off = 0, .ks_off = ks_off, .v_off = v_off, .vs_off = vs_off, .ki_off = ki_off, .kis_off = kis_off };
}

pub const TileOwnerSlice = struct { sub: usize, owner_rank: usize };

/// Clamps each tiered tile to a single top-k owner rank so sharded prefill reads directly without P2P top-k swap.
pub fn nextTileOwnerSlice(r0: usize, rows: usize, shard_idx: bool, shard_half: usize) TileOwnerSlice {
    if (shard_idx and r0 < shard_half) {
        return .{ .sub = @min(tile_rows_max, shard_half - r0), .owner_rank = 0 };
    }
    return .{ .sub = @min(tile_rows_max, rows - r0), .owner_rank = if (shard_idx) 1 else 0 };
}

fn copyGridX(max_bytes: usize) u32 {
    return @intCast(@min(@as(usize, 64), @max(@as(usize, 1), (max_bytes + 16383) / 16384)));
}

fn copySysToVram4(eng: anytype, rk: anytype, dsts: [4]u64, srcs: [4]u64, bytes: [4]usize) !void {
    var max_b: usize = 0;
    for (bytes) |b| max_b = @max(max_b, b);
    if (max_b == 0) return;
    asm volatile ("" ::: .{ .memory = true });
    var d0 = dsts[0]; var s0 = srcs[0]; var b0: i64 = @intCast(bytes[0]);
    var d1 = dsts[1]; var s1 = srcs[1]; var b1: i64 = @intCast(bytes[1]);
    var d2 = dsts[2]; var s2 = srcs[2]; var b2: i64 = @intCast(bytes[2]);
    var d3 = dsts[3]; var s3 = srcs[3]; var b3: i64 = @intCast(bytes[3]);
    var args = [_]?*anyopaque{ &d0, &s0, &b0, &d1, &s1, &b1, &d2, &s2, &b2, &d3, &s3, &b3 };
    try eng.hip.launchOn(rk.stream, rk.k.w17.w32_copy_sys_to_vram, .{ copyGridX(max_b), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

fn dtohStage6(eng: anytype, h: []u8, st: StageLayout, srcs: [6]u64, bytes: [6]usize) !void {
    const offs = [6]usize{ st.k_off, st.ks_off, st.v_off, st.vs_off, st.ki_off, st.kis_off };
    for (0..6) |i| {
        if (srcs[i] != 0 and bytes[i] > 0) try eng.hip.dtoh(h[offs[i] .. offs[i] + bytes[i]], srcs[i]);
    }
}

pub const TieredIdxWritePlan = struct {
    k_idx_dst: u64,
    k_idx_scale_dst: u64,
    direct_vram: bool,
};

/// Routes tiered indexer writes directly to VRAM when `end <= s_idx`, avoiding gfx1201 SDMA `dtodAsync` hazards.
pub fn planTieredIdxWrite(mc_k_idx: u64, mc_k_idx_scale: u64, stage_ki: u64, stage_kis: u64, start_pos: u32, rows: u32, idx_dim: usize, slot_idx_vram_tokens: u32, has_indexer: bool) TieredIdxWritePlan {
    if (!has_indexer) return .{ .k_idx_dst = 0, .k_idx_scale_dst = 0, .direct_vram = false };
    const end_pos: u64 = @as(u64, start_pos) + @as(u64, rows);
    if (end_pos <= slot_idx_vram_tokens and mc_k_idx != 0 and mc_k_idx_scale != 0) {
        return .{ .k_idx_dst = mc_k_idx + @as(u64, start_pos) * idx_dim, .k_idx_scale_dst = mc_k_idx_scale + @as(u64, start_pos) * 4, .direct_vram = true };
    }
    return .{ .k_idx_dst = stage_ki, .k_idx_scale_dst = stage_kis, .direct_vram = false };
}

pub fn arenaIdxScratchOff(eng: anytype) usize {
    const idx_scr: usize = @import("hip_engine.zig").idx_score_tile_rows * @as(usize, eng.max_seq) * 4;
    return std.mem.alignForward(usize, idx_scr, 4096);
}

pub fn arenaKvStageOff(eng: anytype) usize {
    const idx_bytes: usize = @as(usize, eng.max_seq) * (@as(usize, eng.cfg.dsa.head_dim) + 4);
    return std.mem.alignForward(usize, arenaIdxScratchOff(eng) + idx_bytes + 4096, 4096);
}

pub fn arenaBankOff(eng: anytype, bank: usize) usize {
    const stage_bytes: usize = eng.prefill_chunk_cap * (2 * eng.cfg.head_dim + 8 + eng.cfg.dsa.head_dim + 4) + 4096;
    const base = std.mem.alignForward(usize, arenaKvStageOff(eng) + stage_bytes, 4096);
    return base + bank * bank_stride_bytes;
}

pub fn minPhaseArenaBytes(eng: anytype) usize {
    return arenaBankOff(eng, 2);
}

pub fn initTieredRuntime(eng: anytype) !void {
    const cfg = &eng.cfg;
    const n_mqa_all = cfg.countKind(.sparse_mqa) + (if (eng.mtp_enabled) @as(usize, 1) else 0);
    eng.kv_n_mqa_all = n_mqa_all;
    eng.kv_flushed_tokens = try eng.a.alloc(u32, eng.num_slots * n_mqa_all);
    @memset(eng.kv_flushed_tokens, 0);
    const topk: usize = cfg.dsa.topk;
    const hd: usize = cfg.head_dim;
    eng.kv_stores = try eng.a.alloc(kv_nvme.TieredKvStore, eng.num_slots);
    for (eng.kv_stores, 0..) |*st, si| {
        errdefer for (0..si) |j| eng.kv_stores[j].deinit();
        const sl_mib: usize = if (si < 4) @min(eng.policy.kv_host_mib, 1024) else @min(eng.policy.kv_host_mib, 256);
        st.* = try kv_nvme.TieredKvStore.init(eng.a, .{
            .mode = eng.policy.kv_mode, .num_layers = n_mqa_all, .max_seq = eng.max_seq,
            .head_dim = hd, .idx_dim = cfg.dsa.head_dim, .hot_blocks_per_layer = eng.policy.kv_hot_blocks,
            .host_mib = sl_mib, .nvme_dir = eng.policy.kv_dir,
        });
    }
    eng.host_topk_buf = try eng.a.alloc(i32, topk);
    eng.host_gather_k = try eng.a.alloc(u8, topk * hd);
    eng.host_gather_ks = try eng.a.alloc(f32, topk);
    eng.host_gather_v = try eng.a.alloc(u8, topk * hd);
    eng.host_gather_vs = try eng.a.alloc(f32, topk);
    try eng.hip.setDevice(eng.ranks[0].device_id);
    eng.tiered_pinned = try eng.hip.hostAllocCoherent(2 * bank_stride_bytes + 8 * 1024 * 1024);
    eng.tiered_idx_pinned = try eng.hip.hostAllocCoherent(@as(usize, eng.max_seq) * (cfg.dsa.head_dim + 4) + 4096);
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        eng.tiered_pinned_dev[ri] = try eng.hip.hostDevicePtr(eng.tiered_pinned.host);
        eng.tiered_idx_pinned_dev[ri] = try eng.hip.hostDevicePtr(eng.tiered_idx_pinned.host);
    }
    eng.dedup_map = try eng.a.alloc(i32, eng.max_seq);
    eng.dedup_uniq_buf = try eng.a.alloc(i32, max_bank_toks);
    eng.dedup_epoch = try eng.a.alloc(u32, eng.max_seq);
    @memset(eng.dedup_epoch, 0);
}

pub fn deinitTieredRuntime(eng: anytype) void {
    if (eng.kv_flushed_tokens.len > 0) eng.a.free(eng.kv_flushed_tokens);
    for (eng.kv_stores) |*st| st.deinit();
    if (eng.kv_stores.len > 0) eng.a.free(eng.kv_stores);
    if (eng.host_topk_buf.len > 0) eng.a.free(eng.host_topk_buf);
    if (eng.host_gather_k.len > 0) eng.a.free(eng.host_gather_k);
    if (eng.host_gather_ks.len > 0) eng.a.free(eng.host_gather_ks);
    if (eng.host_gather_v.len > 0) eng.a.free(eng.host_gather_v);
    if (eng.host_gather_vs.len > 0) eng.a.free(eng.host_gather_vs);
    if (eng.tiered_pinned.host.len > 0) eng.hip.hostFree(eng.tiered_pinned.host);
    if (eng.tiered_idx_pinned.host.len > 0) eng.hip.hostFree(eng.tiered_idx_pinned.host);
    if (eng.dedup_map.len > 0) eng.a.free(eng.dedup_map);
    if (eng.dedup_uniq_buf.len > 0) eng.a.free(eng.dedup_uniq_buf);
    if (eng.dedup_epoch.len > 0) eng.a.free(eng.dedup_epoch);
}

pub fn resetSlotTieredStore(eng: anytype, slot: usize) void {
    if (slot < eng.kv_stores.len) eng.kv_stores[slot].reset();
    if (eng.kv_flushed_tokens.len > 0 and eng.kv_n_mqa_all > 0) {
        const base = slot * eng.kv_n_mqa_all;
        @memset(eng.kv_flushed_tokens[base .. base + eng.kv_n_mqa_all], 0);
    }
}

/// Advances `kv_flushed_tokens` across straddling writes so later hot flushes never overwrite tiered tokens.
pub fn advanceFlushedAfterTieredWrite(already_flushed: u32, start_pos: u32, rows: u32, slot_hot: u32) u32 {
    const end_pos: u32 = start_pos +| rows;
    return @max(already_flushed, @min(end_pos, slot_hot));
}

/// Flushes unflushed VRAM hot-window K/V + indexer K `[already..min(token_count, slot_hot))` into `kv_stores[slot]`.
pub fn flushHotKvToStore(eng: anytype, slot: usize, mqa_layer_idx: usize, mc: *const types.MqaCache, token_count: u32) !void {
    if (eng.kv_stores.len == 0 or eng.kv_flushed_tokens.len == 0) return;
    const fidx = slot * eng.kv_n_mqa_all + mqa_layer_idx;
    const target_toks: u32 = @min(token_count, eng.ranks[0].slots[slot].slot_hot_tokens);
    const already = eng.kv_flushed_tokens[fidx];
    if (already >= target_toks) return;

    const rk0 = &eng.ranks[0];
    const hd: usize = eng.cfg.head_dim;
    const id: usize = eng.cfg.dsa.head_dim;
    const chunk: usize = 4096;
    const h = eng.tiered_pinned.host;
    const st = computeStageLayout(chunk, hd, id);
    try eng.hip.setDevice(rk0.device_id);
    try eng.hip.syncStream(rk0.stream);

    var cur: usize = already;
    const end: usize = target_toks;
    while (cur < end) {
        const n: usize = @min(chunk, end - cur);
        const has_ki = (mc.k_idx_cache != 0 and id > 0);
        try dtohStage6(
            eng, h, st,
            .{ mc.k_cache + cur * hd, mc.k_scale + cur * 4, mc.v_cache + cur * hd, mc.v_scale + cur * 4, if (has_ki) mc.k_idx_cache + cur * id else 0, if (has_ki) mc.k_idx_scale + cur * 4 else 0 },
            .{ n * hd, n * 4, n * hd, n * 4, if (has_ki) n * id else 0, if (has_ki) n * 4 else 0 },
        );
        const ks_s: []const f32 = @as([*]const f32, @ptrCast(@alignCast(h.ptr + st.ks_off)))[0..n];
        const vs_s: []const f32 = @as([*]const f32, @ptrCast(@alignCast(h.ptr + st.vs_off)))[0..n];
        const kis_s: ?[]const f32 = if (has_ki) @as([*]const f32, @ptrCast(@alignCast(h.ptr + st.kis_off)))[0..n] else null;
        const ki_sl: ?[]const u8 = if (has_ki) h[st.ki_off .. st.ki_off + n * id] else null;
        try eng.kv_stores[slot].putTokensRange(mqa_layer_idx, cur, n, h[st.k_off .. st.k_off + n * hd], ks_s, h[st.v_off .. st.v_off + n * hd], vs_s, ki_sl, kis_s);
        cur += n;
    }
    eng.kv_flushed_tokens[fidx] = target_toks;
}

/// Bulk-quantizes `rows` tokens into `phase_arena` in ONE launch + ONE pinned D2H into `kv_stores[slot]`.
pub fn writeTieredPrefillKv(
    eng: anytype,
    rk: anytype,
    slot: usize,
    mqa_layer_idx: usize,
    mc: *const types.MqaCache,
    start_pos: u32,
    rows: i32,
    has_indexer: bool,
) !void {
    const rows_u: usize = @intCast(rows);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const hd_u: usize = eng.cfg.head_dim;
    const id: i32 = @intCast(eng.cfg.dsa.head_dim);
    const id_u: usize = eng.cfg.dsa.head_dim;

    if (rk.dims.rank == 0) try flushHotKvToStore(eng, slot, mqa_layer_idx, mc, start_pos);

    const base = rk.moe_inter + arenaKvStageOff(eng);
    const sk = base;
    const sks = std.mem.alignForward(u64, sk + rows_u * hd_u, 256);
    const sv = std.mem.alignForward(u64, sks + rows_u * 4, 256);
    const svs = std.mem.alignForward(u64, sv + rows_u * hd_u, 256);
    const ski = std.mem.alignForward(u64, svs + rows_u * 4, 256);
    const skis = std.mem.alignForward(u64, ski + rows_u * id_u, 256);
    const idx_plan = planTieredIdxWrite(mc.k_idx_cache, mc.k_idx_scale, ski, skis, start_pos, @intCast(rows_u), id_u, rk.slots[slot].slot_idx_vram_tokens, has_indexer);

    var pk = rk.mqa_k; var pv = rk.mqa_v; var pki: u64 = if (has_indexer) rk.idx_k else 0;
    var pkc = sk; var pks = sks; var pvc = sv; var pvs = svs;
    var pkic = idx_plan.k_idx_dst; var pkis = idx_plan.k_idx_scale_dst;
    var spos: i32 = 0; var pr = rows; var phd = hd; var pid = id;
    var args = [_]?*anyopaque{ &pk, &pv, &pki, &pkc, &pks, &pvc, &pvs, &pkic, &pkis, &spos, &pr, &phd, &pid };
    try eng.hip.launchOn(rk.stream, rk.k.kv_write_fp8_rows, .{ @intCast(rows_u), 1, 1 }, .{ 256, 1, 1 }, 0, &args);

    if (rk.dims.rank == 0) {
        const h = eng.tiered_pinned.host;
        const st = computeStageLayout(rows_u, hd_u, id_u);
        const has_ki = (has_indexer and id_u > 0);
        try eng.hip.syncStream(rk.stream);
        try dtohStage6(
            eng, h, st,
            .{ sk, sks, sv, svs, if (has_ki) idx_plan.k_idx_dst else 0, if (has_ki) idx_plan.k_idx_scale_dst else 0 },
            .{ rows_u * hd_u, rows_u * 4, rows_u * hd_u, rows_u * 4, if (has_ki) rows_u * id_u else 0, if (has_ki) rows_u * 4 else 0 },
        );
        const ks_s: []const f32 = @as([*]const f32, @ptrCast(@alignCast(h.ptr + st.ks_off)))[0..rows_u];
        const vs_s: []const f32 = @as([*]const f32, @ptrCast(@alignCast(h.ptr + st.vs_off)))[0..rows_u];
        const kis_s: ?[]const f32 = if (has_ki) @as([*]const f32, @ptrCast(@alignCast(h.ptr + st.kis_off)))[0..rows_u] else null;
        const ki_sl: ?[]const u8 = if (has_ki) h[st.ki_off .. st.ki_off + rows_u * id_u] else null;
        try eng.kv_stores[slot].putTokensRange(mqa_layer_idx, start_pos, rows_u, h[st.k_off .. st.k_off + rows_u * hd_u], ks_s, h[st.v_off .. st.v_off + rows_u * hd_u], vs_s, ki_sl, kis_s);
        if (eng.kv_flushed_tokens.len > 0 and eng.kv_n_mqa_all > 0) {
            const fidx = slot * eng.kv_n_mqa_all + mqa_layer_idx;
            eng.kv_flushed_tokens[fidx] = advanceFlushedAfterTieredWrite(
                eng.kv_flushed_tokens[fidx],
                start_pos,
                @intCast(rows_u),
                rk.slots[slot].slot_hot_tokens,
            );
        }
    }
}

/// Returns GPU pointers to `[0..seq_len)` indexer K/scales; streams from TieredKvStore into `phase_arena` if needed.
pub fn ensureIdxCacheOnGpu(eng: anytype, rk: anytype, slot: usize, mqa_layer_idx: usize, mc: *const types.MqaCache, seq_len: usize) !IdxPtrs {
    if (seq_len <= rk.slots[slot].slot_idx_vram_tokens) {
        return .{ .k_idx = mc.k_idx_cache, .k_idx_scale = mc.k_idx_scale };
    }
    const id_u: usize = eng.cfg.dsa.head_dim;
    const ki_bytes = seq_len * id_u;
    const kis_bytes = seq_len * 4;
    const h = eng.tiered_idx_pinned.host;
    const h_kis_off = std.mem.alignForward(usize, ki_bytes, 256);
    if (rk.dims.rank == 0) {
        // Ensure prior MQA layer's async H2D from `tiered_idx_pinned` finished on every rank.
        for (eng.ranks) |*r| {
            try eng.hip.setDevice(r.device_id);
            try eng.hip.syncStream(r.stream);
        }
        try eng.hip.setDevice(rk.device_id);
        const kis_slice: []f32 = @as([*]f32, @ptrCast(@alignCast(h.ptr + h_kis_off)))[0..seq_len];
        try eng.kv_stores[slot].readIdxRange(mqa_layer_idx, seq_len, h[0..ki_bytes], kis_slice);
    }
    const d_ki = rk.moe_inter + arenaIdxScratchOff(eng);
    const d_kis = std.mem.alignForward(u64, d_ki + @as(u64, eng.max_seq) * id_u, 256);
    const h_idx_dev = eng.tiered_idx_pinned_dev[rk.dims.rank];
    try copySysToVram4(eng, rk, .{ d_ki, d_kis, 0, 0 }, .{ h_idx_dev, h_idx_dev + h_kis_off, 0, 0 }, .{ ki_bytes, kis_bytes, 0, 0 });
    return .{ .k_idx = d_ki, .k_idx_scale = d_kis };
}

/// Deduplicates a tile of `[sub x topk]` global token indices into `uniq_out[0..n_uniq)` and remaps to `remap_out`.
pub fn dedupTileTopk(
    src_topk: []const i32,
    remap_out: []i32,
    uniq_out: []i32,
    map: []i32,
    epoch_arr: []u32,
    epoch_ptr: *u32,
    max_seq: usize,
) usize {
    epoch_ptr.* +%= 1;
    if (epoch_ptr.* == 0) {
        @memset(epoch_arr, 0);
        epoch_ptr.* = 1;
    }
    const ep = epoch_ptr.*;
    var n_uniq: usize = 0;
    for (src_topk, 0..) |raw_p, i| {
        if (raw_p < 0) {
            remap_out[i] = -1;
            continue;
        }
        const p: usize = @intCast(raw_p);
        if (p >= max_seq) {
            remap_out[i] = -1;
            continue;
        }
        if (epoch_arr[p] != ep) {
            epoch_arr[p] = ep;
            const cid: i32 = @intCast(n_uniq);
            map[p] = cid;
            uniq_out[n_uniq] = raw_p;
            remap_out[i] = cid;
            n_uniq += 1;
        } else {
            remap_out[i] = map[p];
        }
    }
    return n_uniq;
}

/// Fast 32-row tiled, deduplicated, double-buffered L2-coherent copy + WMMA/SplitKV tiered prefill attention.
pub fn finishMqaTieredPrefillAllRanks(
    eng: anytype,
    li: usize,
    slot: usize,
    start_pos: u32,
    rows: i32,
    has_indexer: bool,
    use_sparse: bool,
    shard_idx: bool,
    shard_half: usize,
    dim: i32,
) !void {
    const rows_u: usize = @intCast(rows);
    const topk_u: usize = eng.cfg.dsa.topk;
    const hd_u: usize = eng.cfg.head_dim;
    const hd: i32 = @intCast(hd_u);
    const mqa_layer_idx = eng.ranks[0].layers[li].mqa_state_idx;
    const pscale_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd_u)));

    const h = eng.tiered_pinned.host;
    const topk_stage_off: usize = 2 * bank_stride_bytes;
    const uniq_buf = eng.dedup_uniq_buf;

    var r0: usize = 0;
    var tile_idx: usize = 0;
    while (r0 < rows_u) {
        const slc = nextTileOwnerSlice(r0, rows_u, shard_idx, shard_half);
        const sub = slc.sub;
        const bank = tile_idx & 1;
        // Wait for prior use of this ping-pong bank before overwriting coherent/GPU buffers.
        if (tile_idx >= 2) {
            for (eng.ranks) |*rk| { try eng.hip.setDevice(rk.device_id); try eng.hip.syncStream(rk.stream); }
        }
        const total_idx = sub * topk_u;
        const h_tk_bytes = h[topk_stage_off .. topk_stage_off + total_idx * 4];
        const h_tk: []i32 = @as([*]i32, @ptrCast(@alignCast(h_tk_bytes.ptr)))[0..total_idx];
        if (has_indexer and use_sparse and @as(usize, start_pos) + r0 + sub > topk_u) {
            const owner = &eng.ranks[slc.owner_rank];
            try eng.hip.setDevice(owner.device_id);
            if (tile_idx < 2) try eng.hip.syncStream(owner.stream);
            try eng.hip.dtoh(h_tk_bytes, owner.topk_indices_buf + r0 * topk_u * 4);
            for (0..sub) |bi| {
                const seq_len = @as(usize, start_pos) + r0 + bi + 1;
                if (seq_len <= topk_u) {
                    const row_s = h_tk[bi * topk_u .. (bi + 1) * topk_u];
                    for (0..topk_u) |i| row_s[i] = if (i < seq_len) @intCast(i) else -1;
                }
            }
        } else {
            for (0..sub) |bi| {
                const seq_len = @as(usize, start_pos) + r0 + bi + 1;
                const n_act = @min(seq_len, topk_u);
                const s0 = seq_len - n_act;
                const row_s = h_tk[bi * topk_u .. (bi + 1) * topk_u];
                for (0..topk_u) |i| row_s[i] = if (i < n_act) @intCast(s0 + i) else -1;
            }
        }

        const hb_base = bank * bank_stride_bytes;
        const h_remap: []i32 = @as([*]i32, @ptrCast(@alignCast(h.ptr + hb_base)))[0..total_idx];
        const n_uniq = dedupTileTopk(h_tk, h_remap, uniq_buf, eng.dedup_map, eng.dedup_epoch, &eng.dedup_cur_epoch, eng.max_seq);

        if (n_uniq > 0) {
            const lay = computeBankLayout(total_idx, n_uniq, hd_u);
            const ks_out: []f32 = @as([*]f32, @ptrCast(@alignCast(h.ptr + hb_base + lay.ks_off)))[0..n_uniq];
            const vs_out: []f32 = @as([*]f32, @ptrCast(@alignCast(h.ptr + hb_base + lay.vs_off)))[0..n_uniq];
            _ = try eng.kv_stores[slot].gatherPositions(
                mqa_layer_idx, uniq_buf[0..n_uniq],
                h[hb_base + lay.k_off .. hb_base + lay.k_off + n_uniq * hd_u], ks_out,
                h[hb_base + lay.v_off .. hb_base + lay.v_off + n_uniq * hd_u], vs_out,
            );
            const d_bank_off = arenaBankOff(eng, bank);
            for (eng.ranks, 0..) |*rk, ri| {
                try eng.hip.setDevice(rk.device_id);
                const base = rk.moe_inter + d_bank_off;
                try copySysToVram4(eng, rk, .{ base, 0, 0, 0 }, .{ eng.tiered_pinned_dev[ri] + hb_base, 0, 0, 0 }, .{ lay.total_bytes, 0, 0, 0 });

                const q_total: usize = rk.dims.mqa_heads * hd_u;
                var pq = rk.mqa_q + r0 * q_total * 2;
                var pkc = base + lay.k_off; var pks = base + lay.ks_off;
                var pvc = base + lay.v_off; var pvs = base + lay.vs_off;
                var ptk_ptr = base + lay.remap_off;
                var po = rk.mqa_out + r0 * q_total * 2;
                var spos: i32 = @intCast(@max(n_uniq, topk_u));
                var pr: i32 = @intCast(sub); var pnh: i32 = @intCast(rk.dims.mqa_heads);
                var phd = hd; var ptk: i32 = @intCast(topk_u); var psc = pscale_val;
                const use_w15_mqa = eng.policy.w15_mqa and hd_u == 256 and sub >= 16;
                const use_splitkv = !use_w15_mqa and hd_u == 256 and sub < 16 and rk.split_partial_f32 != 0 and rk.dims.mqa_heads <= 32;
                if (use_splitkv) {
                    var nsp = ops_w17.mqaSplitKvCount(pr);
                    var part_o = rk.split_partial_f32;
                    const po_bytes: usize = sub * rk.dims.mqa_heads * @as(usize, @intCast(nsp)) * 256 * 4;
                    var part_ml = std.mem.alignForward(u64, part_o + po_bytes, 256);
                    var pmeta = rk.d_step_meta; var pzero: u64 = 0; var pind: i32 = 0;
                    const h_blks_8: u32 = @intCast((rk.dims.mqa_heads + 7) / 8);
                    var a1 = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptk_ptr, &part_o, &part_ml, &pmeta, &pzero, &pzero, &spos, &pr, &pnh, &phd, &ptk, &nsp, &psc, &pind };
                    try eng.hip.launchOn(rk.stream, rk.k.w17.w19_sparse_mqa_splitkv, .{ @intCast(sub), h_blks_8, @intCast(nsp) }, .{ 256, 1, 1 }, 0, &a1);
                    var a2 = [_]?*anyopaque{ &part_o, &part_ml, &po, &pzero, &pzero, &pmeta, &pzero, &pzero, &pr, &pnh, &nsp, &pind };
                    try eng.hip.launchOn(rk.stream, rk.k.w17.w19_sparse_mqa_reduce, .{ @intCast(sub), @intCast(rk.dims.mqa_heads), 1 }, .{ 256, 1, 1 }, 0, &a2);
                } else {
                    const h_blks: u32 = @intCast(if (use_w15_mqa) (rk.dims.mqa_heads + 15) / 16 else (rk.dims.mqa_heads + 7) / 8);
                    var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptk_ptr, &po, &spos, &pr, &pnh, &phd, &ptk, &psc };
                    const fn_k = if (use_w15_mqa) rk.k.w15.sparse_mqa_prefill_fp8_wmma else if (hd_u == 256 and sub >= 16) rk.k.w14.sparse_mqa_prefill_fp8_wmma else if (hd_u == 256) rk.k.sparse_mqa_prefill_fp8_v3 else rk.k.sparse_mqa_prefill_fp8_fast;
                    try eng.hip.launchOn(rk.stream, fn_k, .{ @intCast(sub), h_blks, 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            }
        } else {
            for (eng.ranks) |*rk| {
                try eng.hip.setDevice(rk.device_id);
                const q_total: usize = rk.dims.mqa_heads * hd_u;
                try eng.hip.zeroAsync(rk.mqa_out + r0 * q_total * 2, sub * q_total * 2, rk.stream);
            }
        }
        r0 += sub;
        tile_idx += 1;
    }
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        try eng.hip.syncStream(rk.stream);
        if (rk.dense_q_src == rk.mqa_out) rk.clearDenseQuant();
        const q_total: i32 = @intCast(rk.dims.mqa_heads * hd_u);
        try hip_ops.gemvLinearRows(eng, rk, rk.layers[li].mqa.wo, rk.mqa_out, rk.mixer_out, rows, dim, q_total, false);
    }
}

/// L2-coherent single-token tiered KV write + compact top-k gather for `runSparseMqaRank` (`!use_hot_vram`).
pub fn writeTieredDecodeKv(eng: anytype, rk: anytype, slot: usize, mqa_layer_idx: usize, mc: *const types.MqaCache, pos: u32, has_indexer: bool) !void {
    try writeTieredPrefillKv(eng, rk, slot, mqa_layer_idx, mc, pos, 1, has_indexer);
}

pub fn gatherTieredDecodeCompact(eng: anytype, rk: anytype, slot: usize, mqa_layer_idx: usize, mc: *const types.MqaCache, pos: u32, has_indexer: bool, use_sparse: bool) !usize {
    const topk_u: usize = eng.cfg.dsa.topk;
    const hd_u: usize = eng.cfg.head_dim;
    const seq_len: usize = @as(usize, pos) + 1;
    const h = eng.tiered_pinned.host;
    const hk: usize = bank_stride_bytes;
    const hks: usize = std.mem.alignForward(usize, hk + topk_u * hd_u, 256);
    const hv: usize = std.mem.alignForward(usize, hks + topk_u * 4, 256);
    const hvs: usize = std.mem.alignForward(usize, hv + topk_u * hd_u, 256);
    const htk: usize = std.mem.alignForward(usize, hvs + topk_u * 4, 256);
    const tk_s: []i32 = @as([*]i32, @ptrCast(@alignCast(h.ptr + htk)))[0..topk_u];
    const ks_s: []f32 = @as([*]f32, @ptrCast(@alignCast(h.ptr + hks)))[0..topk_u];
    const vs_s: []f32 = @as([*]f32, @ptrCast(@alignCast(h.ptr + hvs)))[0..topk_u];
    if (rk.dims.rank == 0) {
        if (has_indexer and use_sparse and seq_len > topk_u) {
            try eng.hip.syncStream(rk.stream);
            try eng.hip.dtoh(h[htk .. htk + topk_u * 4], rk.topk_indices_buf);
        } else {
            const n_act = @min(seq_len, topk_u);
            const s0 = seq_len - n_act;
            for (0..topk_u) |i| tk_s[i] = if (i < n_act) @intCast(s0 + i) else -1;
        }
        eng.last_gathered_count = try eng.kv_stores[slot].gatherPositions(mqa_layer_idx, tk_s, h[hk .. hk + topk_u * hd_u], ks_s, h[hv .. hv + topk_u * hd_u], vs_s);
    }
    const n_act = eng.last_gathered_count;
    const h_dev = eng.tiered_pinned_dev[rk.dims.rank];
    try copySysToVram4(
        eng, rk,
        .{ mc.compact_k, mc.compact_ks, mc.compact_v, mc.compact_vs },
        .{ h_dev + hk, h_dev + hks, h_dev + hv, h_dev + hvs },
        .{ n_act * hd_u, n_act * 4, n_act * hd_u, n_act * 4 },
    );
    try eng.hip.syncStream(rk.stream);
    return n_act;
}
