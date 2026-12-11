//! Part 22 of 34 of kernels_inkling2_prefill.zig: simulateMoe64x64GuSituF16K64Tile.
const LDS_STRIDE_K64 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64;
const MOE_BUCKET_PAR_CHUNKS = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_PAR_CHUNKS;
const NUM_EXPERTS = @import("kernels_inkling2_prefill_01.zig").NUM_EXPERTS;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const maxBucketTilesTiled = @import("kernels_inkling2_prefill_01.zig").maxBucketTilesTiled;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const refSituF32 = @import("kernels_inkling2_prefill_17.zig").refSituF32;
const simulateMoe64x128DownTile = @import("kernels_inkling2_prefill_19.zig").simulateMoe64x128DownTile;
const simulateMoeBucketBuildTiled = @import("kernels_inkling2_prefill_19.zig").simulateMoeBucketBuildTiled;
const std = @import("kernels_inkling2_prefill_01.zig").std;

test "wave 15b 3-pass parallel bucket builder bit-identical to single-WG bucket_build_tiled" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 32), MOE_BUCKET_PAR_CHUNKS);

    const Case = struct { rows: u32, topk: u32, tile_m: u32, n_chunks: u32 };
    const cases = [_]Case{
        .{ .rows = 1, .topk = 8, .tile_m = 64, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
        .{ .rows = 17, .topk = 8, .tile_m = 64, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
        .{ .rows = 17, .topk = 3, .tile_m = 8, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
        .{ .rows = 256, .topk = 8, .tile_m = 64, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
        .{ .rows = 2048, .topk = 8, .tile_m = 64, .n_chunks = MOE_BUCKET_PAR_CHUNKS },
    };

    for (cases) |c| {
        const pairs: usize = @as(usize, c.rows) * @as(usize, c.topk);
        const max_tiles = maxBucketTilesTiled(c.rows, c.topk, c.tile_m);
        const route_ids = try a.alloc(u32, pairs);
        defer a.free(route_ids);
        for (0..c.rows) |r| {
            for (0..c.topk) |k| {
                route_ids[r * c.topk + k] = @intCast((r * 17 + k * 13 + (r >> 3) * 5 + 3) % NUM_EXPERTS);
            }
        }

        const sentinel: u32 = 0xCAFE_BABE;
        const ref_tok = try a.alloc(u32, pairs + 8);
        defer a.free(ref_tok);
        const ref_inv = try a.alloc(u32, pairs + 8);
        defer a.free(ref_inv);
        const ref_meta = try a.alloc(u32, @as(usize, max_tiles) * 3 + 6);
        defer a.free(ref_meta);
        @memset(ref_tok, sentinel);
        @memset(ref_inv, sentinel);
        @memset(ref_meta, sentinel);
        const ref_tiles = simulateMoeBucketBuildTiled(route_ids, null, ref_tok, ref_inv, null, ref_meta, c.rows, c.topk, c.tile_m);

        const par_tok = try a.alloc(u32, pairs + 8);
        defer a.free(par_tok);
        const par_inv = try a.alloc(u32, pairs + 8);
        defer a.free(par_inv);
        const par_meta = try a.alloc(u32, @as(usize, max_tiles) * 3 + 6);
        defer a.free(par_meta);
        const chunk_cnt = try a.alloc(u32, @as(usize, c.n_chunks) * NUM_EXPERTS);
        defer a.free(chunk_cnt);
        const chunk_off = try a.alloc(u32, @as(usize, c.n_chunks) * NUM_EXPERTS);
        defer a.free(chunk_off);
        @memset(par_tok, sentinel);
        @memset(par_inv, sentinel);
        @memset(par_meta, sentinel);
        @memset(chunk_cnt, sentinel);
        @memset(chunk_off, sentinel);

        const raw_chunk = ceilDiv(@intCast(pairs), c.n_chunks);
        const chunk_pairs = (raw_chunk + 3) & ~@as(u32, 3);

        // Pass 1: ParHist across n_chunks WGs.
        for (0..c.n_chunks) |cid| {
            const p_start: usize = @min(cid * chunk_pairs, pairs);
            const p_end: usize = @min(p_start + chunk_pairs, pairs);
            const vec4_end: usize = p_end & ~@as(usize, 3);
            for (0..NUM_EXPERTS) |e| {
                var cnt: u32 = 0;
                var i = p_start;
                while (i < vec4_end) : (i += 4) {
                    try std.testing.expectEqual(@as(usize, 0), (i * 4) % 16);
                    for (0..4) |ci| {
                        if (route_ids[i + ci] == e) cnt += 1;
                    }
                }
                while (i < p_end) : (i += 1) {
                    if (route_ids[i] == e) cnt += 1;
                }
                chunk_cnt[cid * NUM_EXPERTS + e] = cnt;
            }
        }

        // Pass 2: ParPrefix across 128 threads + tile_meta emission.
        var shared_cnt = std.mem.zeroes([NUM_EXPERTS]u32);
        var shared_off = std.mem.zeroes([NUM_EXPERTS]u32);
        var shared_tile_off = std.mem.zeroes([NUM_EXPERTS]u32);
        for (0..NUM_EXPERTS) |e| {
            var s: u32 = 0;
            for (0..c.n_chunks) |cid| s += chunk_cnt[cid * NUM_EXPERTS + e];
            shared_cnt[e] = s;
        }
        var pos_acc: u32 = 0;
        var tile_acc: u32 = 0;
        const tile_m: u32 = if (c.tile_m == 0) 16 else c.tile_m;
        for (0..NUM_EXPERTS) |e| {
            shared_off[e] = pos_acc;
            shared_tile_off[e] = tile_acc;
            pos_acc += shared_cnt[e];
            tile_acc += (shared_cnt[e] + tile_m - 1) / tile_m;
        }
        for (0..NUM_EXPERTS) |e| {
            const base_pos = shared_off[e];
            var run = base_pos;
            for (0..c.n_chunks) |cid| {
                const idx = cid * NUM_EXPERTS + e;
                chunk_off[idx] = run;
                run += chunk_cnt[idx];
            }
            const my_cnt = shared_cnt[e];
            if (my_cnt > 0) {
                const n_tiles_e = (my_cnt + tile_m - 1) / tile_m;
                const t0 = shared_tile_off[e];
                for (0..n_tiles_e) |t| {
                    const t_off: u32 = @intCast(t * tile_m);
                    const t_start = base_pos + t_off;
                    const t_cnt = @min(my_cnt - t_off, tile_m);
                    const meta_idx: usize = @as(usize, t0 + @as(u32, @intCast(t))) * 3;
                    par_meta[meta_idx] = @intCast(e);
                    par_meta[meta_idx + 1] = t_start;
                    par_meta[meta_idx + 2] = t_cnt;
                }
            }
        }

        // Pass 3: ParScatter across n_chunks WGs with topk==8 shift fast-path.
        for (0..c.n_chunks) |cid| {
            const p_start: usize = @min(cid * chunk_pairs, pairs);
            const p_end: usize = @min(p_start + chunk_pairs, pairs);
            const vec4_end: usize = p_end & ~@as(usize, 3);
            for (0..NUM_EXPERTS) |e| {
                var cp = chunk_off[cid * NUM_EXPERTS + e];
                var i = p_start;
                while (i < vec4_end) : (i += 4) {
                    try std.testing.expectEqual(@as(usize, 0), (i * 4) % 16);
                    for (0..4) |ci| {
                        const cur_idx = i + ci;
                        if (route_ids[cur_idx] == e) {
                            const tok: u32 = if (c.topk == 8) @intCast(cur_idx >> 3) else @intCast(cur_idx / c.topk);
                            par_tok[cp] = tok;
                            par_inv[cur_idx] = cp;
                            cp += 1;
                        }
                    }
                }
                while (i < p_end) : (i += 1) {
                    if (route_ids[i] == e) {
                        const tok: u32 = if (c.topk == 8) @intCast(i >> 3) else @intCast(i / c.topk);
                        par_tok[cp] = tok;
                        par_inv[i] = cp;
                        cp += 1;
                    }
                }
            }
        }

        try std.testing.expectEqual(ref_tiles, tile_acc);
        try std.testing.expectEqualSlices(u32, ref_tok[0..pairs], par_tok[0..pairs]);
        try std.testing.expectEqualSlices(u32, ref_inv[0..pairs], par_inv[0..pairs]);
        try std.testing.expectEqualSlices(u32, ref_meta[0 .. @as(usize, ref_tiles) * 3], par_meta[0 .. @as(usize, tile_acc) * 3]);
        for (pairs..par_tok.len) |idx| {
            try std.testing.expectEqual(sentinel, par_tok[idx]);
            try std.testing.expectEqual(sentinel, par_inv[idx]);
        }
        for (@as(usize, tile_acc) * 3..par_meta.len) |idx| {
            try std.testing.expectEqual(sentinel, par_meta[idx]);
        }

        // Fused 2-pass ParScatterMeta: each WG re-derives base_pos from chunk_cnt, WG0 emits meta.
        const fus_tok = try a.alloc(u32, pairs + 8);
        defer a.free(fus_tok);
        const fus_inv = try a.alloc(u32, pairs + 8);
        defer a.free(fus_inv);
        const fus_meta = try a.alloc(u32, @as(usize, max_tiles) * 3 + 6);
        defer a.free(fus_meta);
        @memset(fus_tok, sentinel);
        @memset(fus_inv, sentinel);
        @memset(fus_meta, sentinel);
        var fus_tiles: u32 = 0;

        for (0..c.n_chunks) |cid| {
            const p_start: usize = @min(cid * chunk_pairs, pairs);
            const p_end: usize = @min(p_start + chunk_pairs, pairs);
            const vec4_end: usize = p_end & ~@as(usize, 3);
            // Every WG redundantly recomputes per-expert totals and the expert prefix.
            var wg_cnt = std.mem.zeroes([NUM_EXPERTS]u32);
            var wg_off = std.mem.zeroes([NUM_EXPERTS]u32);
            var wg_tile_off = std.mem.zeroes([NUM_EXPERTS]u32);
            for (0..NUM_EXPERTS) |e| {
                for (0..c.n_chunks) |cc| wg_cnt[e] += chunk_cnt[cc * NUM_EXPERTS + e];
            }
            var wg_pos: u32 = 0;
            var wg_tiles: u32 = 0;
            for (0..NUM_EXPERTS) |e| {
                wg_off[e] = wg_pos;
                wg_tile_off[e] = wg_tiles;
                wg_pos += wg_cnt[e];
                wg_tiles += (wg_cnt[e] + tile_m - 1) / tile_m;
            }
            if (cid == 0) {
                fus_tiles = wg_tiles;
                for (0..NUM_EXPERTS) |e| {
                    if (wg_cnt[e] > 0) {
                        const n_tiles_e = (wg_cnt[e] + tile_m - 1) / tile_m;
                        for (0..n_tiles_e) |t| {
                            const t_off: u32 = @intCast(t * tile_m);
                            const meta_idx: usize = @as(usize, wg_tile_off[e] + @as(u32, @intCast(t))) * 3;
                            fus_meta[meta_idx] = @intCast(e);
                            fus_meta[meta_idx + 1] = wg_off[e] + t_off;
                            fus_meta[meta_idx + 2] = @min(wg_cnt[e] - t_off, tile_m);
                        }
                    }
                }
            }
            for (0..NUM_EXPERTS) |e| {
                var cp = wg_off[e];
                for (0..cid) |cc| cp += chunk_cnt[cc * NUM_EXPERTS + e];
                var i = p_start;
                while (i < vec4_end) : (i += 4) {
                    for (0..4) |ci| {
                        const cur_idx = i + ci;
                        if (route_ids[cur_idx] == e) {
                            const tok: u32 = if (c.topk == 8) @intCast(cur_idx >> 3) else @intCast(cur_idx / c.topk);
                            fus_tok[cp] = tok;
                            fus_inv[cur_idx] = cp;
                            cp += 1;
                        }
                    }
                }
                while (i < p_end) : (i += 1) {
                    if (route_ids[i] == e) {
                        const tok: u32 = if (c.topk == 8) @intCast(i >> 3) else @intCast(i / c.topk);
                        fus_tok[cp] = tok;
                        fus_inv[i] = cp;
                        cp += 1;
                    }
                }
            }
        }

        try std.testing.expectEqual(ref_tiles, fus_tiles);
        try std.testing.expectEqualSlices(u32, ref_tok[0..pairs], fus_tok[0..pairs]);
        try std.testing.expectEqualSlices(u32, ref_inv[0..pairs], fus_inv[0..pairs]);
        try std.testing.expectEqualSlices(u32, ref_meta[0 .. @as(usize, ref_tiles) * 3], fus_meta[0 .. @as(usize, fus_tiles) * 3]);
        for (pairs..fus_tok.len) |idx| {
            try std.testing.expectEqual(sentinel, fus_tok[idx]);
            try std.testing.expectEqual(sentinel, fus_inv[idx]);
        }
        for (@as(usize, fus_tiles) * 3..fus_meta.len) |idx| {
            try std.testing.expectEqual(sentinel, fus_meta[idx]);
        }
    }
}

test "wave 15b 64x128 WMMA MoE down FP16 bucket and unbucket_combine_f16 numeric exactness" {
    const a = std.testing.allocator;

    inline for (.{ 135, 256 }) |n_dim| {
        const rows: u32 = 12;
        const topk: u32 = 8;
        const k_dim: usize = 1152;
        const n_tiles_k = k_dim >> 7;
        const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
        const active_experts: usize = 16;
        const exp_stride = n_dim * row_stride;
        const pairs: usize = rows * topk;
        const max_tiles = maxBucketTilesTiled(rows, topk, WMMA_TILE_M64);

        const route_ids = try a.alloc(u32, pairs);
        defer a.free(route_ids);
        const route_wts = try a.alloc(f32, pairs);
        defer a.free(route_wts);
        for (0..rows) |r| {
            var wsum: f32 = 0.0;
            for (0..topk) |k| {
                const pi = r * topk + k;
                route_ids[pi] = @intCast((r * 3 + k) % active_experts);
                const w: f32 = 0.1 + @as(f32, @floatFromInt((pi * 5 + 3) % 13)) * 0.03;
                route_wts[pi] = w;
                wsum += w;
            }
            for (0..topk) |k| route_wts[r * topk + k] /= wsum;
        }

        const bucket_tok = try a.alloc(u32, pairs);
        defer a.free(bucket_tok);
        const inv_pos = try a.alloc(u32, pairs);
        defer a.free(inv_pos);
        const tile_meta = try a.alloc(u32, @as(usize, max_tiles) * 3);
        defer a.free(tile_meta);
        const total_tiles = simulateMoeBucketBuildTiled(route_ids, null, bucket_tok, inv_pos, null, tile_meta, rows, topk, WMMA_TILE_M64);

        const w_bytes = try a.alloc(u8, active_experts * exp_stride);
        defer a.free(w_bytes);
        for (0..active_experts) |e| {
            for (0..n_dim) |n| {
                for (0..n_tiles_k) |ti| {
                    const base = e * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed = (e * 13 + n * 7 + ti * 5 + sub * 3) % 16;
                        const sc_h: f16 = @floatCast(@as(f32, @floatFromInt((seed % 7) + 1)) * 0.0078125);
                        const bi_h: f16 = @floatCast(-0.25 + @as(f32, @floatFromInt(seed % 15)) * 0.03125);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..64) |bi| {
                        const lo: u8 = @intCast((e * 3 + n * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + n * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const act_f16 = try a.alloc(f16, pairs * k_dim);
        defer a.free(act_f16);
        for (0..pairs) |p| {
            for (0..k_dim) |k| {
                act_f16[p * k_dim + k] = @floatCast(@sin(@as(f32, @floatFromInt(p)) * 0.29 + @as(f32, @floatFromInt(k)) * 0.031) * 0.45);
            }
        }

        const down_f32 = try a.alloc(f32, pairs * n_dim);
        defer a.free(down_f32);
        const down_cov = try a.alloc(u8, pairs * n_dim);
        defer a.free(down_cov);
        @memset(down_f32, 0.0);
        @memset(down_cov, 0);

        const f16_sentinel: f16 = @floatCast(-333.5);
        const down_f16 = try a.alloc(f16, pairs * n_dim + 16);
        defer a.free(down_f16);
        const f16_cov = try a.alloc(u8, pairs * n_dim);
        defer a.free(f16_cov);
        @memset(down_f16, f16_sentinel);
        @memset(f16_cov, 0);

        const tile_dm = [4]usize{ 0, 0, 16, 16 };
        const tile_dn = [4]usize{ 0, 16, 0, 16 };
        const n_wg_x = ceilDiv(n_dim, WMMA_TILE_N128);
        for (0..total_tiles) |tid_tile| {
            const expert_id = tile_meta[tid_tile * 3];
            const m_start = tile_meta[tid_tile * 3 + 1];
            const m_count = tile_meta[tid_tile * 3 + 2];
            try simulateMoe64x128DownTile(act_f16, w_bytes, down_f32, down_cov, expert_id, m_start, m_count, k_dim, n_dim, true);

            // Simulate .f16_bucket 2-half epilogue storing fConvert(f16, val) to down_bucket_f16.
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * WMMA_TILE_N128;
                for (0..4) |ti| {
                    for (0..8) |ly| {
                        const wm_off = (ly >> 2) << 5;
                        const wn_off = (ly & 3) << 5;
                        const base_lm = wm_off + tile_dm[ti];
                        const base_n = wg_n0 + wn_off + tile_dn[ti];
                        for (0..32) |lx| {
                            for (0..8) |s| {
                                const elem = s * 32 + lx;
                                const lm = base_lm + (elem >> 4);
                                const gn = base_n + (elem & 15);
                                if (lm < m_count and gn < n_dim) {
                                    const gm = m_start + lm;
                                    down_f16[gm * n_dim + gn] = @floatCast(down_f32[gm * n_dim + gn]);
                                    f16_cov[gm * n_dim + gn] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        for (0..pairs * n_dim) |idx| {
            try std.testing.expectEqual(@as(u8, 1), f16_cov[idx]);
        }
        for (pairs * n_dim..down_f16.len) |idx| {
            try std.testing.expectEqual(f16_sentinel, down_f16[idx]);
        }

        // Verify unbucket_combine_f16 weighted sum matches FP32 unbucket combine within exact FP16 quantization bound.
        for (0..rows) |r| {
            for (0..n_dim) |n| {
                var sum_f32: f32 = 0.0;
                var sum_f16: f32 = 0.0;
                var q_bound: f32 = 1e-5;
                for (0..topk) |k| {
                    const pi = r * topk + k;
                    const dst = inv_pos[pi];
                    const wt = route_wts[pi];
                    const v32 = down_f32[dst * n_dim + n];
                    const v16_as_f32: f32 = @floatCast(down_f16[dst * n_dim + n]);
                    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(v32)))), @as(u16, @bitCast(down_f16[dst * n_dim + n])));
                    sum_f32 += v32 * wt;
                    sum_f16 += v16_as_f32 * wt;
                    q_bound += wt * (1e-3 * @abs(v32) + 1e-4);
                }
                try std.testing.expectApproxEqAbs(sum_f32, sum_f16, q_bound);
            }
        }
    }
}

pub fn simulateMoe64x64GuSituF16K64Tile(
    x_buf: []const f16,
    w_bytes: []const u8,
    bucket_tok: []const u32,
    out_f16: []f16,
    out_f32: []f32,
    out_cov: []u8,
    expert_id: usize,
    m_start: usize,
    m_count: usize,
    k_dim: usize,
    i_dim: usize,
    check_alignment: bool,
) !void {
    if (k_dim == 0) return;
    const n_tiles_k = (k_dim + QK4_256_TILE_ELEMS - 1) >> 8;
    const row_stride = n_tiles_k * QK4_256_TILE_BYTES;
    const i_stride = i_dim * row_stride;
    const exp_stride = 2 * i_stride;
    const exp_base = expert_id * exp_stride;
    const k_aligned8 = (k_dim & 7) == 0;
    const b_up_elems: usize = WMMA_TILE_N * LDS_STRIDE_K64;
    const n_wg_x = ceilDiv(@intCast(i_dim), WMMA_TILE_N);
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (0..n_wg_x) |wg_x| {
        const wg_n0 = wg_x * WMMA_TILE_N;
        if (wg_n0 >= i_dim) continue;

        var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64]f16);
        var shared_b = std.mem.zeroes([2 * b_up_elems]f16);
        var shared_c = std.mem.zeroes([4 * 256]f32);
        var acc = std.mem.zeroes([8][4][16][16]f32);

        var kt: usize = 0;
        while (kt < k_dim) : (kt += WMMA_K_TILE64) {
            const full_k = k_aligned8 and (kt + WMMA_K_TILE64 <= k_dim);
            const t_col = kt >> 8;
            const sub_in_tile = (kt >> 6) & 3;
            const hdr_off = sub_in_tile << 2;

            for (0..256) |tid| {
                const r_idx = tid >> 2;
                const q_idx = tid & 3;
                const col_off = q_idx << 4;
                const lds_base = r_idx * LDS_STRIDE_K64 + col_off;
                const a_m_ok = r_idx < m_count;
                const tok: usize = if (a_m_ok) bucket_tok[m_start + r_idx] else 0;
                if (check_alignment and full_k and a_m_ok) {
                    const addr0 = (tok * k_dim + kt + col_off) * 2;
                    try std.testing.expectEqual(@as(usize, 0), addr0 % 16);
                    try std.testing.expectEqual(@as(usize, 0), (addr0 + 16) % 16);
                }
                for (0..16) |j| {
                    const gk = kt + col_off + j;
                    shared_a[lds_base + j] = if (a_m_ok and gk < k_dim) x_buf[tok * k_dim + gk] else 0.0;
                }

                const b_gn = wg_n0 + r_idx;
                const b_ok = (b_gn < i_dim) and (kt + col_off < k_dim);
                if (b_ok) {
                    const g_tile = exp_base + b_gn * row_stride + t_col * QK4_256_TILE_BYTES;
                    const u_tile = g_tile + i_stride;
                    const pay_off = QK4_256_HEADER_BYTES + (sub_in_tile << 5) + (q_idx << 3);
                    if (check_alignment) {
                        try std.testing.expectEqual(@as(usize, 0), (g_tile + hdr_off) % 4);
                        try std.testing.expectEqual(@as(usize, 0), (g_tile + pay_off) % 8);
                        try std.testing.expectEqual(@as(usize, 0), (u_tile + pay_off) % 8);
                        try std.testing.expect(u_tile + pay_off + 8 <= w_bytes.len);
                    }
                    const g_hdr = readU32Le(w_bytes, g_tile + hdr_off);
                    const g_sc: f16 = @bitCast(@as(u16, @truncate(g_hdr)));
                    const g_bi: f16 = @bitCast(@as(u16, @truncate(g_hdr >> 16)));
                    const u_hdr = readU32Le(w_bytes, u_tile + hdr_off);
                    const u_sc: f16 = @bitCast(@as(u16, @truncate(u_hdr)));
                    const u_bi: f16 = @bitCast(@as(u16, @truncate(u_hdr >> 16)));
                    for (0..2) |wi| {
                        const gw = readU32Le(w_bytes, g_tile + pay_off + wi * 4);
                        const uw = readU32Le(w_bytes, u_tile + pay_off + wi * 4);
                        for (0..8) |ni| {
                            const qg: f16 = @floatFromInt((gw >> @intCast(ni * 4)) & 0xF);
                            const qu: f16 = @floatFromInt((uw >> @intCast(ni * 4)) & 0xF);
                            shared_b[lds_base + wi * 8 + ni] = @mulAdd(f16, qg, g_sc, g_bi);
                            shared_b[b_up_elems + lds_base + wi * 8 + ni] = @mulAdd(f16, qu, u_sc, u_bi);
                        }
                    }
                } else {
                    for (0..16) |ni| {
                        shared_b[lds_base + ni] = 0.0;
                        shared_b[b_up_elems + lds_base + ni] = 0.0;
                    }
                }
            }

            // 8-wave WMMA K_TILE=64 quad loop (16 back-to-back WMMAs: 4 k-steps x 4 accs).
            for (0..8) |ly| {
                const half = ly >> 2;
                const w = ly & 3;
                const wm_off = (w >> 1) << 5;
                if (wm_off >= m_count) continue;
                const wn_off = (w & 1) << 5;
                if (wg_n0 + wn_off >= i_dim) continue;
                const b_half_off = half * b_up_elems;
                var ks: usize = 0;
                while (ks < WMMA_K_TILE64) : (ks += 16) {
                    for (0..4) |ti| {
                        const m_lim = @min(16, m_count -| (wm_off + tile_dm[ti]));
                        const n_lim = @min(16, i_dim -| (wg_n0 + wn_off + tile_dn[ti]));
                        for (0..m_lim) |mi| {
                            const a_off = (wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K64 + ks;
                            for (0..n_lim) |ni| {
                                const b_off = b_half_off + (wn_off + tile_dn[ti] + ni) * LDS_STRIDE_K64 + ks;
                                var s = acc[ly][ti][mi][ni];
                                for (0..16) |ki| {
                                    const av: f32 = @floatCast(shared_a[a_off + ki]);
                                    const bv: f32 = @floatCast(shared_b[b_off + ki]);
                                    s = @mulAdd(f32, av, bv, s);
                                }
                                acc[ly][ti][mi][ni] = s;
                            }
                        }
                    }
                }
            }
        }

        // Exact 2-pass 4 KiB shared_c fused SiTU -> FP16 epilogue across 4 acc tiles.
        for (0..4) |ri| {
            var lane_g = std.mem.zeroes([8][32][4]f32);
            for (0..4) |w| {
                for (0..16) |mi| {
                    for (0..16) |ni| {
                        shared_c[w * 256 + mi * 16 + ni] = acc[w][ri][mi][ni];
                    }
                }
            }
            for (0..8) |ly| {
                const half = ly >> 2;
                const w = ly & 3;
                for (0..32) |lx| {
                    const ep_elem0 = (half << 7) + lx;
                    for (0..4) |s| {
                        lane_g[ly][lx][s] = shared_c[w * 256 + ep_elem0 + s * 32];
                    }
                }
            }
            for (0..4) |w| {
                for (0..16) |mi| {
                    for (0..16) |ni| {
                        shared_c[w * 256 + mi * 16 + ni] = acc[w + 4][ri][mi][ni];
                    }
                }
            }
            for (0..8) |ly| {
                const half = ly >> 2;
                const w = ly & 3;
                const wm_off = (w >> 1) << 5;
                const wn_off = (w & 1) << 5;
                const base_lm = wm_off + tile_dm[ri];
                const base_n = wg_n0 + wn_off + tile_dn[ri];
                for (0..32) |lx| {
                    const ep_elem0 = (half << 7) + lx;
                    for (0..4) |s| {
                        const elem = ep_elem0 + s * 32;
                        const lm = base_lm + (elem >> 4);
                        const gn = base_n + (elem & 15);
                        if (lm < m_count and gn < i_dim) {
                            const gm = m_start + lm;
                            const u_val = shared_c[w * 256 + elem];
                            const situ = refSituF32(lane_g[ly][lx][s], u_val);
                            out_f32[gm * i_dim + gn] = situ;
                            out_f16[gm * i_dim + gn] = @floatCast(situ);
                            out_cov[gm * i_dim + gn] += 1;
                        }
                    }
                }
            }
        }
    }
}
