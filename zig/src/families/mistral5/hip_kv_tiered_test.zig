//! Deterministic host tests for Wave 32A >65,536 tiered-KV slot mapping, eviction, u32 indexing, and gather layout.
const std = @import("std");
const kv_nvme = @import("kv_nvme.zig");
const kv_tiered = @import("hip_kv_tiered.zig");

test "hip_kv_tiered: dedupTileTopk deduplicates overlapping positions and remaps indices" {
    const src = [_]i32{ 10, 20, -1, 10, 30, 20, 40, -1 };
    var remap: [8]i32 = undefined;
    var uniq: [8]i32 = undefined;
    var map: [64]i32 = undefined;
    var ep_arr: [64]u32 = @splat(0);
    var ep: u32 = 0;
    const n = kv_tiered.dedupTileTopk(&src, &remap, &uniq, &map, &ep_arr, &ep, 64);
    try std.testing.expectEqual(@as(usize, 4), n);
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40 }, uniq[0..n]);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, -1, 0, 2, 1, 3, -1 }, &remap);
}

test "hip_kv_tiered: crossing 65535 -> 65536 -> 73728 -> 131072 -> 135168 preserves u32 indices and NVMe gather" {
    const s_hot: u32 = 65_536;
    const s_idx: u32 = 131_072;
    const max_seq: usize = 512_000;
    const hd: usize = 256;
    const id: usize = 128;

    // Direct VRAM idx writes up to s_idx=131,072, clean staging spill past 131,072.
    const p_65535 = kv_tiered.planTieredIdxWrite(0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0000, 65_535, 1, id, s_idx, true);
    try std.testing.expect(p_65535.direct_vram);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + @as(u64, 65_535) * id), p_65535.k_idx_dst);

    const p_chunk16 = kv_tiered.planTieredIdxWrite(0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0000, 65_536, 4_096, id, s_idx, true);
    try std.testing.expect(p_chunk16.direct_vram);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + @as(u64, 65_536) * id), p_chunk16.k_idx_dst);
    try std.testing.expectEqual(@as(u64, 0x2000_0000 + @as(u64, 65_536) * 4), p_chunk16.k_idx_scale_dst);

    const p_73728 = kv_tiered.planTieredIdxWrite(0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0000, 69_632, 4_096, id, s_idx, true);
    try std.testing.expect(p_73728.direct_vram);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + @as(u64, 69_632) * id), p_73728.k_idx_dst);

    const p_spill = kv_tiered.planTieredIdxWrite(0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0000, 131_072, 4_096, id, s_idx, true);
    try std.testing.expect(!p_spill.direct_vram);
    try std.testing.expectEqual(@as(u64, 0x3000_0000), p_spill.k_idx_dst);
    try std.testing.expectEqual(@as(u64, 0x4000_0000), p_spill.k_idx_scale_dst);

    // Flush watermark advances monotonically across straddling & aligned 65,536 crossings without regressing.
    try std.testing.expectEqual(@as(u32, 65_535), kv_tiered.advanceFlushedAfterTieredWrite(0, 0, 65_535, s_hot));
    try std.testing.expectEqual(s_hot, kv_tiered.advanceFlushedAfterTieredWrite(61_940, 61_940, 4_096, s_hot));
    try std.testing.expectEqual(s_hot, kv_tiered.advanceFlushedAfterTieredWrite(s_hot, 65_536, 4_096, s_hot));
    try std.testing.expectEqual(s_hot, kv_tiered.advanceFlushedAfterTieredWrite(s_hot, 73_728, 1, s_hot));

    // Tiny host pool forces NVMe eviction + reload across u16 boundary (65535/65536/65537) up to 511,999.
    const a = std.testing.allocator;
    var store = try kv_nvme.TieredKvStore.init(a, .{ .mode = .nvme, .num_layers = 2, .max_seq = max_seq, .head_dim = hd, .idx_dim = id, .host_mib = 1 });
    defer store.deinit();

    const probes = [_]usize{ 0, 1, 1023, 61_940, 65_535, 65_536, 65_537, 69_632, 72_000, 73_727, 131_072, 135_167, 511_999 };
    var k_in: [hd]u8 = undefined;
    var v_in: [hd]u8 = undefined;
    var ki_in: [id]u8 = undefined;
    for (probes) |p| {
        const tag: u8 = @truncate(((p * 17) ^ (p >> 8) ^ (p >> 16)) + 3);
        for (0..hd) |j| {
            k_in[j] = tag ^ @as(u8, @truncate(j));
            v_in[j] = (tag +% 73) ^ @as(u8, @truncate(j));
        }
        for (0..id) |j| ki_in[j] = (tag +% 19) ^ @as(u8, @truncate(j));
        try store.putTokenFull(
            1, p, &k_in, @as(f32, @floatFromInt(p % 997 + 1)) * 0.001,
            &v_in, @as(f32, @floatFromInt(p % 571 + 1)) * 0.002,
            &ki_in, @as(f32, @floatFromInt(p % 313 + 1)) * 0.003,
        );
    }

    // Verify u32 dedup distinguishes 0 vs 65536 and 1 vs 65537 while deduplicating identical u32 positions.
    var src_tk: [probes.len + 2]i32 = undefined;
    for (probes, 0..) |p, i| src_tk[i] = @intCast(p);
    src_tk[probes.len] = 65_536;
    src_tk[probes.len + 1] = 73_727;
    var remap: [probes.len + 2]i32 = undefined;
    var uniq: [probes.len + 2]i32 = undefined;
    const map = try a.alloc(i32, max_seq);
    defer a.free(map);
    const ep_arr = try a.alloc(u32, max_seq);
    defer a.free(ep_arr);
    @memset(ep_arr, 0);
    var ep: u32 = 0;
    const n_u = kv_tiered.dedupTileTopk(&src_tk, &remap, &uniq, map, ep_arr, &ep, max_seq);
    try std.testing.expectEqual(@as(usize, probes.len), n_u);
    try std.testing.expect(remap[0] != remap[5]); // 0 != 65536 (no u16 truncation!)
    try std.testing.expect(remap[1] != remap[6]); // 1 != 65537 (no u16 truncation!)
    try std.testing.expectEqual(remap[5], remap[probes.len]);
    try std.testing.expectEqual(remap[9], remap[probes.len + 1]);

    const gk = try a.alloc(u8, n_u * hd);
    defer a.free(gk);
    const gv = try a.alloc(u8, n_u * hd);
    defer a.free(gv);
    const gks = try a.alloc(f32, n_u);
    defer a.free(gks);
    const gvs = try a.alloc(f32, n_u);
    defer a.free(gvs);
    try std.testing.expectEqual(n_u, try store.gatherPositions(1, uniq[0..n_u], gk, gks, gv, gvs));
    for (probes, 0..) |p, idx| {
        const tag: u8 = @truncate(((p * 17) ^ (p >> 8) ^ (p >> 16)) + 3);
        try std.testing.expectEqual(tag ^ 5, gk[idx * hd + 5]);
        try std.testing.expectEqual((tag +% 73) ^ 11, gv[idx * hd + 11]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(p % 997 + 1)) * 0.001, gks[idx], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(p % 571 + 1)) * 0.002, gvs[idx], 1e-6);
    }
}

test "hip_kv_tiered: putTokensRange block-bulk write matches putTokenFull across 65536 boundary and NVMe eviction" {
    const a = std.testing.allocator;
    const hd: usize = 256;
    const id: usize = 128;
    const start_pos: usize = 65_500; // Misaligned across 64-token blocks AND straddles 65,536!
    const count: usize = 200; // Covers 65,500 .. 65,699 (4 blocks)

    var store_bulk = try kv_nvme.TieredKvStore.init(a, .{ .mode = .nvme, .num_layers = 2, .max_seq = 131_072, .head_dim = hd, .idx_dim = id, .host_mib = 0 });
    defer store_bulk.deinit();
    var store_ref = try kv_nvme.TieredKvStore.init(a, .{ .mode = .nvme, .num_layers = 2, .max_seq = 131_072, .head_dim = hd, .idx_dim = id, .host_mib = 0 });
    defer store_ref.deinit();

    const k_buf = try a.alloc(u8, count * hd);
    defer a.free(k_buf);
    const v_buf = try a.alloc(u8, count * hd);
    defer a.free(v_buf);
    const ki_buf = try a.alloc(u8, count * id);
    defer a.free(ki_buf);
    const ks_buf = try a.alloc(f32, count);
    defer a.free(ks_buf);
    const vs_buf = try a.alloc(f32, count);
    defer a.free(vs_buf);
    const kis_buf = try a.alloc(f32, count);
    defer a.free(kis_buf);

    for (0..count) |i| {
        const p = start_pos + i;
        const tag: u8 = @truncate((p * 31 + 7) & 0xff);
        for (0..hd) |j| {
            k_buf[i * hd + j] = tag ^ @as(u8, @truncate(j));
            v_buf[i * hd + j] = (tag +% 41) ^ @as(u8, @truncate(j));
        }
        for (0..id) |j| ki_buf[i * id + j] = (tag +% 97) ^ @as(u8, @truncate(j));
        ks_buf[i] = @as(f32, @floatFromInt(i + 1)) * 0.0125;
        vs_buf[i] = @as(f32, @floatFromInt(i + 1)) * 0.025;
        kis_buf[i] = @as(f32, @floatFromInt(i + 1)) * 0.005;
        try store_ref.putTokenFull(0, p, k_buf[i * hd ..][0..hd], ks_buf[i], v_buf[i * hd ..][0..hd], vs_buf[i], ki_buf[i * id ..][0..id], kis_buf[i]);
    }
    try store_bulk.putTokensRange(0, start_pos, count, k_buf, ks_buf, v_buf, vs_buf, ki_buf, kis_buf);

    // Force NVMe eviction by writing 16 cold blocks on layer 1 to both stores.
    for (0..16) |b| {
        try store_bulk.putToken(1, b * kv_nvme.block_tokens, k_buf[0..hd], 1.0, v_buf[0..hd], 1.0);
        try store_ref.putToken(1, b * kv_nvme.block_tokens, k_buf[0..hd], 1.0, v_buf[0..hd], 1.0);
    }
    try std.testing.expect(store_bulk.stats.nvme_writes > 0);

    var q_pos: [count]i32 = undefined;
    for (0..count) |i| q_pos[i] = @intCast(start_pos + i);
    const gk_b = try a.alloc(u8, count * hd); defer a.free(gk_b);
    const gv_b = try a.alloc(u8, count * hd); defer a.free(gv_b);
    const gks_b = try a.alloc(f32, count); defer a.free(gks_b);
    const gvs_b = try a.alloc(f32, count); defer a.free(gvs_b);
    const gk_r = try a.alloc(u8, count * hd); defer a.free(gk_r);
    const gv_r = try a.alloc(u8, count * hd); defer a.free(gv_r);
    const gks_r = try a.alloc(f32, count); defer a.free(gks_r);
    const gvs_r = try a.alloc(f32, count); defer a.free(gvs_r);

    try std.testing.expectEqual(count, try store_bulk.gatherPositions(0, &q_pos, gk_b, gks_b, gv_b, gvs_b));
    try std.testing.expectEqual(count, try store_ref.gatherPositions(0, &q_pos, gk_r, gks_r, gv_r, gvs_r));
    try std.testing.expectEqualSlices(u8, gk_r, gk_b);
    try std.testing.expectEqualSlices(u8, gv_r, gv_b);
    try std.testing.expectEqualSlices(f32, gks_r, gks_b);
    try std.testing.expectEqualSlices(f32, gvs_r, gvs_b);
}

test "hip_kv_tiered: bank & stage layouts stay 256B-aligned, disjoint, and fit inside 36 MiB bank" {
    // Worst-case 32-row tile with 65,536 unique tokens.
    const lay_max = kv_tiered.computeBankLayout(32 * 2048, 65_536, 256);
    try std.testing.expectEqual(@as(usize, 0), lay_max.remap_off);
    try std.testing.expectEqual(@as(usize, 0), lay_max.k_off % 256);
    try std.testing.expectEqual(@as(usize, 0), lay_max.ks_off % 256);
    try std.testing.expectEqual(@as(usize, 0), lay_max.v_off % 256);
    try std.testing.expectEqual(@as(usize, 0), lay_max.vs_off % 256);
    try std.testing.expectEqual(@as(usize, 0), lay_max.total_bytes % 16);
    try std.testing.expect(lay_max.total_bytes <= kv_tiered.bank_stride_bytes);
    try std.testing.expect(lay_max.k_off >= 32 * 2048 * 4);
    try std.testing.expect(lay_max.ks_off >= lay_max.k_off + 65_536 * 256);
    try std.testing.expect(lay_max.v_off >= lay_max.ks_off + 65_536 * 4);
    try std.testing.expect(lay_max.vs_off >= lay_max.v_off + 65_536 * 256);

    // Odd-row decode/verify stage layout stays 256B-aligned for vectorized 16B SCOPE_SYS copy.
    for ([_]usize{ 1, 3, 4, 7, 4096 }) |r| {
        const st = kv_tiered.computeStageLayout(r, 256, 128);
        try std.testing.expectEqual(@as(usize, 0), st.ks_off % 256);
        try std.testing.expectEqual(@as(usize, 0), st.v_off % 256);
        try std.testing.expectEqual(@as(usize, 0), st.vs_off % 256);
        try std.testing.expectEqual(@as(usize, 0), st.ki_off % 256);
        try std.testing.expectEqual(@as(usize, 0), st.kis_off % 256);
    }
}

test "hip_kv_tiered: nextTileOwnerSlice partitions every row to a single rank without cross-rank straddling" {
    const cases = [_]struct { rows: usize, shard: bool, half: usize }{
        .{ .rows = 4096, .shard = true, .half = 2048 },
        .{ .rows = 100, .shard = true, .half = 50 }, // non-32-multiple half!
        .{ .rows = 4, .shard = false, .half = 0 },
        .{ .rows = 37, .shard = false, .half = 0 },
    };
    for (cases) |c| {
        var r0: usize = 0;
        var seen: usize = 0;
        while (r0 < c.rows) {
            const slc = kv_tiered.nextTileOwnerSlice(r0, c.rows, c.shard, c.half);
            try std.testing.expect(slc.sub > 0 and slc.sub <= kv_tiered.tile_rows_max);
            try std.testing.expect(r0 + slc.sub <= c.rows);
            if (c.shard) {
                if (r0 < c.half) {
                    try std.testing.expectEqual(@as(usize, 0), slc.owner_rank);
                    try std.testing.expect(r0 + slc.sub <= c.half);
                } else {
                    try std.testing.expectEqual(@as(usize, 1), slc.owner_rank);
                }
            } else {
                try std.testing.expectEqual(@as(usize, 0), slc.owner_rank);
            }
            r0 += slc.sub;
            seen += slc.sub;
        }
        try std.testing.expectEqual(c.rows, seen);
    }
}

fn synthKvByte(layer: usize, pos: usize, dim_i: usize, salt: u8) u8 {
    return @truncate(((layer * 53) ^ (pos * 17) ^ (pos >> 8) ^ (pos >> 16) ^ dim_i) +% salt);
}

fn synthKvScale(layer: usize, pos: usize, salt: u32) f32 {
    const bucket: u32 = @intCast(((layer * 131 + pos * 7 + salt) % 2003) + 1);
    return @as(f32, @floatFromInt(bucket)) * 0.0005;
}

test "hip_kv_tiered: bit-exact 76,568-token prefill + decode roundtrip across hot flush, sharded tiles, and bank layout" {
    const a = std.testing.allocator;
    const s_hot: u32 = 65_536;
    const s_idx: u32 = 131_072;
    const pt: usize = 76_568;
    const max_seq: usize = 512_000;
    const hd: usize = 256;
    const id: usize = 128;
    const topk: usize = 2048;
    const layer: usize = 3;

    var store = try kv_nvme.TieredKvStore.init(a, .{
        .mode = .nvme, .num_layers = 9, .max_seq = max_seq, .head_dim = hd, .idx_dim = id, .host_mib = 64,
    });
    defer store.deinit();

    // 1. Simulate hot VRAM [0..65,536) flushed in 4096-token stages via computeStageLayout.
    const stage_buf = try a.alignedAlloc(u8, .fromByteUnits(256), 4 * 1024 * 1024);
    defer a.free(stage_buf);
    const st_flush = kv_tiered.computeStageLayout(4096, hd, id);
    var flushed: u32 = 0;
    var cur: usize = 0;
    while (cur < s_hot) : (cur += 4096) {
        const n: usize = 4096;
        const ks_s: []f32 = @as([*]f32, @ptrCast(@alignCast(stage_buf.ptr + st_flush.ks_off)))[0..n];
        const vs_s: []f32 = @as([*]f32, @ptrCast(@alignCast(stage_buf.ptr + st_flush.vs_off)))[0..n];
        const kis_s: []f32 = @as([*]f32, @ptrCast(@alignCast(stage_buf.ptr + st_flush.kis_off)))[0..n];
        for (0..n) |i| {
            const p = cur + i;
            stage_buf[st_flush.k_off + i * hd + 0] = synthKvByte(layer, p, 0, 11);
            stage_buf[st_flush.k_off + i * hd + 127] = synthKvByte(layer, p, 127, 11);
            stage_buf[st_flush.k_off + i * hd + 255] = synthKvByte(layer, p, 255, 11);
            stage_buf[st_flush.v_off + i * hd + 0] = synthKvByte(layer, p, 0, 73);
            stage_buf[st_flush.v_off + i * hd + 255] = synthKvByte(layer, p, 255, 73);
            stage_buf[st_flush.ki_off + i * id + 0] = synthKvByte(layer, p, 0, 29);
            ks_s[i] = synthKvScale(layer, p, 1);
            vs_s[i] = synthKvScale(layer, p, 2);
            kis_s[i] = synthKvScale(layer, p, 3);
        }
        try store.putTokensRange(
            layer, cur, n,
            stage_buf[st_flush.k_off .. st_flush.k_off + n * hd], ks_s,
            stage_buf[st_flush.v_off .. st_flush.v_off + n * hd], vs_s,
            stage_buf[st_flush.ki_off .. st_flush.ki_off + n * id], kis_s,
        );
    }
    flushed = s_hot;

    // 2. Simulate tiered prefill Chunks 16 (65536..69631), 17 (69632..73727), 18 (73728..76567).
    const chunks = [_]struct { start: u32, rows: u32 }{
        .{ .start = 65_536, .rows = 4096 },
        .{ .start = 69_632, .rows = 4096 },
        .{ .start = 73_728, .rows = 2840 },
    };
    for (chunks) |ch| {
        const plan = kv_tiered.planTieredIdxWrite(0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0000, ch.start, ch.rows, id, s_idx, true);
        try std.testing.expect(plan.direct_vram);
        const st_ch = kv_tiered.computeStageLayout(ch.rows, hd, id);
        const ks_s: []f32 = @as([*]f32, @ptrCast(@alignCast(stage_buf.ptr + st_ch.ks_off)))[0..ch.rows];
        const vs_s: []f32 = @as([*]f32, @ptrCast(@alignCast(stage_buf.ptr + st_ch.vs_off)))[0..ch.rows];
        const kis_s: []f32 = @as([*]f32, @ptrCast(@alignCast(stage_buf.ptr + st_ch.kis_off)))[0..ch.rows];
        for (0..ch.rows) |i| {
            const p = @as(usize, ch.start) + i;
            stage_buf[st_ch.k_off + i * hd + 0] = synthKvByte(layer, p, 0, 11);
            stage_buf[st_ch.k_off + i * hd + 127] = synthKvByte(layer, p, 127, 11);
            stage_buf[st_ch.k_off + i * hd + 255] = synthKvByte(layer, p, 255, 11);
            stage_buf[st_ch.v_off + i * hd + 0] = synthKvByte(layer, p, 0, 73);
            stage_buf[st_ch.v_off + i * hd + 255] = synthKvByte(layer, p, 255, 73);
            stage_buf[st_ch.ki_off + i * id + 0] = synthKvByte(layer, p, 0, 29);
            ks_s[i] = synthKvScale(layer, p, 1);
            vs_s[i] = synthKvScale(layer, p, 2);
            kis_s[i] = synthKvScale(layer, p, 3);
        }
        try store.putTokensRange(
            layer, ch.start, ch.rows,
            stage_buf[st_ch.k_off .. st_ch.k_off + @as(usize, ch.rows) * hd], ks_s,
            stage_buf[st_ch.v_off .. st_ch.v_off + @as(usize, ch.rows) * hd], vs_s,
            stage_buf[st_ch.ki_off .. st_ch.ki_off + @as(usize, ch.rows) * id], kis_s,
        );
        flushed = kv_tiered.advanceFlushedAfterTieredWrite(flushed, ch.start, ch.rows, s_hot);
        try std.testing.expectEqual(s_hot, flushed);
    }

    // 3. Simulate finishMqaTieredPrefillAllRanks on Chunk 18 (rows=2840, shard_half=1430) across rank-0 & rank-1 tiles.
    const bank_buf = try a.alignedAlloc(u8, .fromByteUnits(256), kv_tiered.bank_stride_bytes);
    defer a.free(bank_buf);
    const dedup_map = try a.alloc(i32, max_seq);
    defer a.free(dedup_map);
    const dedup_ep = try a.alloc(u32, max_seq);
    defer a.free(dedup_ep);
    @memset(dedup_ep, 0);
    const uniq_buf = try a.alloc(i32, kv_tiered.max_bank_toks);
    defer a.free(uniq_buf);
    const tk_tile = try a.alloc(i32, kv_tiered.tile_rows_max * topk);
    defer a.free(tk_tile);

    var ep: u32 = 0;
    const shard_half: usize = 1430;
    const check_tiles = [_]usize{ 0, 1408, shard_half, 2816 };
    for (check_tiles) |r0| {
        const slc = kv_tiered.nextTileOwnerSlice(r0, 2840, true, shard_half);
        const total_idx = slc.sub * topk;
        for (0..slc.sub) |bi| {
            const row_pos: usize = 73_728 + r0 + bi;
            for (0..topk) |ki| {
                // Mix hot (<65536), straddling (65535/65536), and cold (>73728) global u32 positions.
                const gpos: usize = if (ki == 0) 0 else if (ki == 1) 65_535 else if (ki == 2) 65_536 else if (ki == 3) row_pos else (ki * 37 + bi * 13) % (row_pos + 1);
                tk_tile[bi * topk + ki] = @intCast(gpos);
            }
        }
        const h_remap: []i32 = @as([*]i32, @ptrCast(@alignCast(bank_buf.ptr)))[0..total_idx];
        const n_uniq = kv_tiered.dedupTileTopk(tk_tile[0..total_idx], h_remap, uniq_buf, dedup_map, dedup_ep, &ep, max_seq);
        try std.testing.expect(n_uniq >= topk and n_uniq <= kv_tiered.max_bank_toks);
        const lay = kv_tiered.computeBankLayout(total_idx, n_uniq, hd);
        try std.testing.expect(lay.total_bytes <= kv_tiered.bank_stride_bytes);
        const ks_out: []f32 = @as([*]f32, @ptrCast(@alignCast(bank_buf.ptr + lay.ks_off)))[0..n_uniq];
        const vs_out: []f32 = @as([*]f32, @ptrCast(@alignCast(bank_buf.ptr + lay.vs_off)))[0..n_uniq];
        const gathered = try store.gatherPositions(
            layer, uniq_buf[0..n_uniq],
            bank_buf[lay.k_off .. lay.k_off + n_uniq * hd], ks_out,
            bank_buf[lay.v_off .. lay.v_off + n_uniq * hd], vs_out,
        );
        try std.testing.expectEqual(n_uniq, gathered);
        const spos: usize = @max(n_uniq, topk);
        // Verify every remapped index resolves to exact ground-truth FP8 K/V + non-zero F32 scales.
        for (0..slc.sub) |bi| {
            const seq_len_eff = spos + bi + 1;
            try std.testing.expect(seq_len_eff > topk);
            for ([_]usize{ 0, 1, 2, 3, 17, 1024, topk - 1 }) |ki| {
                const orig_p: usize = @intCast(tk_tile[bi * topk + ki]);
                const cid: usize = @intCast(h_remap[bi * topk + ki]);
                try std.testing.expect(cid < n_uniq and cid < seq_len_eff);
                try std.testing.expectEqual(synthKvByte(layer, orig_p, 0, 11), bank_buf[lay.k_off + cid * hd + 0]);
                try std.testing.expectEqual(synthKvByte(layer, orig_p, 255, 11), bank_buf[lay.k_off + cid * hd + 255]);
                try std.testing.expectEqual(synthKvByte(layer, orig_p, 255, 73), bank_buf[lay.v_off + cid * hd + 255]);
                try std.testing.expect(ks_out[cid] > 0.0 and vs_out[cid] > 0.0);
                try std.testing.expectEqual(synthKvScale(layer, orig_p, 1), ks_out[cid]);
                try std.testing.expectEqual(synthKvScale(layer, orig_p, 2), vs_out[cid]);
            }
        }
    }

    // 4. Simulate decode step pos=76,568 write + gatherTieredDecodeCompact across hot & cold positions.
    var k1: [hd]u8 = @splat(0);
    var v1: [hd]u8 = @splat(0);
    k1[0] = synthKvByte(layer, pt, 0, 11);
    k1[255] = synthKvByte(layer, pt, 255, 11);
    v1[255] = synthKvByte(layer, pt, 255, 73);
    try store.putToken(layer, pt, &k1, synthKvScale(layer, pt, 1), &v1, synthKvScale(layer, pt, 2));
    var dec_tk: [topk]i32 = undefined;
    for (0..topk) |i| dec_tk[i] = @intCast(if (i == 0) pt else if (i == 1) 65_536 else if (i == 2) 65_535 else (i * 37) % pt);
    const dk = try a.alloc(u8, topk * hd);
    defer a.free(dk);
    const dv = try a.alloc(u8, topk * hd);
    defer a.free(dv);
    const dks = try a.alloc(f32, topk);
    defer a.free(dks);
    const dvs = try a.alloc(f32, topk);
    defer a.free(dvs);
    try std.testing.expectEqual(topk, try store.gatherPositions(layer, &dec_tk, dk, dks, dv, dvs));
    for ([_]usize{ 0, 1, 2, 511, topk - 1 }) |i| {
        const p: usize = @intCast(dec_tk[i]);
        try std.testing.expectEqual(synthKvByte(layer, p, 0, 11), dk[i * hd + 0]);
        try std.testing.expectEqual(synthKvByte(layer, p, 255, 73), dv[i * hd + 255]);
        try std.testing.expectEqual(synthKvScale(layer, p, 1), dks[i]);
        try std.testing.expectEqual(synthKvScale(layer, p, 2), dvs[i]);
    }
}

test "hip_kv_tiered: s_hot=4096 pt=4097..4128 host vs nvme roundtrip is deterministic and bit-exact across 8 layers" {
    const a = std.testing.allocator;
    const s_hot: usize = 4096;
    const pt: usize = 4128;
    const hd: usize = 256;
    const id: usize = 128;
    const topk: usize = 2048;

    var st_host = try kv_nvme.TieredKvStore.init(a, .{ .mode = .host, .num_layers = 8, .max_seq = 8192, .head_dim = hd, .idx_dim = id, .host_mib = 64 });
    defer st_host.deinit();
    var st_nvme = try kv_nvme.TieredKvStore.init(a, .{ .mode = .nvme, .num_layers = 8, .max_seq = 8192, .head_dim = hd, .idx_dim = id, .host_mib = 1 });
    defer st_nvme.deinit();

    const k_b = try a.alloc(u8, pt * hd); defer a.free(k_b);
    const v_b = try a.alloc(u8, pt * hd); defer a.free(v_b);
    const ki_b = try a.alloc(u8, pt * id); defer a.free(ki_b);
    const ks_b = try a.alloc(f32, pt); defer a.free(ks_b);
    const vs_b = try a.alloc(f32, pt); defer a.free(vs_b);
    const kis_b = try a.alloc(f32, pt); defer a.free(kis_b);

    for (0..8) |li| {
        for (0..pt) |p| {
            k_b[p * hd + 0] = synthKvByte(li, p, 0, 5);
            v_b[p * hd + 0] = synthKvByte(li, p, 0, 91);
            ki_b[p * id + 0] = synthKvByte(li, p, 0, 33);
            ks_b[p] = synthKvScale(li, p, 7);
            vs_b[p] = synthKvScale(li, p, 13);
            kis_b[p] = synthKvScale(li, p, 19);
        }
        // Flush [0..4096) + tiered write [4096..4128) identically into both host and nvme stores.
        try st_host.putTokensRange(li, 0, s_hot, k_b[0 .. s_hot * hd], ks_b[0..s_hot], v_b[0 .. s_hot * hd], vs_b[0..s_hot], ki_b[0 .. s_hot * id], kis_b[0..s_hot]);
        try st_host.putTokensRange(li, s_hot, pt - s_hot, k_b[s_hot * hd ..], ks_b[s_hot..], v_b[s_hot * hd ..], vs_b[s_hot..], ki_b[s_hot * id ..], kis_b[s_hot..]);
        try st_nvme.putTokensRange(li, 0, s_hot, k_b[0 .. s_hot * hd], ks_b[0..s_hot], v_b[0 .. s_hot * hd], vs_b[0..s_hot], ki_b[0 .. s_hot * id], kis_b[0..s_hot]);
        try st_nvme.putTokensRange(li, s_hot, pt - s_hot, k_b[s_hot * hd ..], ks_b[s_hot..], v_b[s_hot * hd ..], vs_b[s_hot..], ki_b[s_hot * id ..], kis_b[s_hot..]);
    }
    try std.testing.expect(st_nvme.stats.nvme_writes > 0);

    var tk: [topk]i32 = undefined;
    for (0..topk) |i| tk[i] = @intCast(if (i < 32) s_hot + i else (i * 2) % s_hot);
    const kh = try a.alloc(u8, topk * hd); defer a.free(kh);
    const vh = try a.alloc(u8, topk * hd); defer a.free(vh);
    const ksh = try a.alloc(f32, topk); defer a.free(ksh);
    const vsh = try a.alloc(f32, topk); defer a.free(vsh);
    const kn = try a.alloc(u8, topk * hd); defer a.free(kn);
    const vn = try a.alloc(u8, topk * hd); defer a.free(vn);
    const ksn = try a.alloc(f32, topk); defer a.free(ksn);
    const vsn = try a.alloc(f32, topk); defer a.free(vsn);
    for (0..8) |li| {
        try std.testing.expectEqual(topk, try st_host.gatherPositions(li, &tk, kh, ksh, vh, vsh));
        try std.testing.expectEqual(topk, try st_nvme.gatherPositions(li, &tk, kn, ksn, vn, vsn));
        try std.testing.expectEqualSlices(u8, kh, kn);
        try std.testing.expectEqualSlices(u8, vh, vn);
        try std.testing.expectEqualSlices(f32, ksh, ksn);
        try std.testing.expectEqualSlices(f32, vsh, vsn);
    }
}
