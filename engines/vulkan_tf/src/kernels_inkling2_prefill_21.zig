//! Part 21 of 34 of kernels_inkling2_prefill.zig: tests.
const MOE_BUCKET_GEMV_TILE_M = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M;
const MOE_DOWN_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_DOWN_GEMV_ROWS_PER_WG;
const MOE_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_GEMV_ROWS_PER_WG;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const maxBucketTilesTiled = @import("kernels_inkling2_prefill_01.zig").maxBucketTilesTiled;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const simulateMoe64x128DownTile = @import("kernels_inkling2_prefill_19.zig").simulateMoe64x128DownTile;
const simulateMoeBucketBuildTiled = @import("kernels_inkling2_prefill_19.zig").simulateMoeBucketBuildTiled;
const std = @import("kernels_inkling2_prefill_01.zig").std;
const unpackF16PairRef = @import("kernels_inkling2_prefill_17.zig").unpackF16PairRef;

test "wave 15 atomic 64x128 WMMA down and 2-row bucketed GEMV down scatter exactness" {
    const a = std.testing.allocator;

    // 1. End-to-end bucket_build_tiled (bucket_wt) -> 8-wave 64x128 WMMA atomic scatter vs non-atomic + f64 reference.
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
        const bucket_wt = try a.alloc(f32, pairs);
        defer a.free(bucket_wt);
        const tile_meta = try a.alloc(u32, @as(usize, max_tiles) * 3);
        defer a.free(tile_meta);
        const total_tiles = simulateMoeBucketBuildTiled(route_ids, route_wts, bucket_tok, inv_pos, bucket_wt, tile_meta, rows, topk, WMMA_TILE_M64);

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

        const down_bucket = try a.alloc(f32, pairs * n_dim);
        defer a.free(down_bucket);
        const down_cov = try a.alloc(u8, pairs * n_dim);
        defer a.free(down_cov);
        @memset(down_bucket, 0.0);
        @memset(down_cov, 0);

        const sentinel: f32 = -616.5;
        const out_atomic = try a.alloc(f32, rows * n_dim + 16);
        defer a.free(out_atomic);
        const atomic_cov = try a.alloc(u8, rows * n_dim);
        defer a.free(atomic_cov);
        @memset(out_atomic[0 .. rows * n_dim], 0.0);
        @memset(out_atomic[rows * n_dim ..], sentinel);
        @memset(atomic_cov, 0);

        const tile_dm = [4]usize{ 0, 0, 16, 16 };
        const tile_dn = [4]usize{ 0, 16, 0, 16 };
        const n_wg_x = ceilDiv(n_dim, WMMA_TILE_N128);
        for (0..total_tiles) |tid_tile| {
            const expert_id = tile_meta[tid_tile * 3];
            const m_start = tile_meta[tid_tile * 3 + 1];
            const m_count = tile_meta[tid_tile * 3 + 2];
            try simulateMoe64x128DownTile(act_f16, w_bytes, down_bucket, down_cov, expert_id, m_start, m_count, k_dim, n_dim, true);

            // Simulate atomic epilogue: cooperative shared_tok[64]/shared_wt[64] load + 2-half shared_c weighted atomicFAddF32.
            var shared_tok = std.mem.zeroes([WMMA_TILE_M64]u32);
            var shared_wt = std.mem.zeroes([WMMA_TILE_M64]f32);
            for (0..WMMA_TILE_M64) |t_i| {
                if (t_i < m_count) {
                    shared_tok[t_i] = bucket_tok[m_start + t_i];
                    shared_wt[t_i] = bucket_wt[m_start + t_i];
                }
            }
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
                                    const val = down_bucket[(m_start + lm) * n_dim + gn];
                                    const tok = shared_tok[lm];
                                    const wt = shared_wt[lm];
                                    out_atomic[tok * n_dim + gn] += val * wt;
                                    atomic_cov[tok * n_dim + gn] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Compare atomic output against non-atomic unbucket combine and exact f64 reference.
        for (0..rows) |r| {
            for (0..n_dim) |n| {
                try std.testing.expectEqual(@as(u8, topk), atomic_cov[r * n_dim + n]);
                var unbucket_sum: f32 = 0.0;
                var ref_f64: f64 = 0.0;
                for (0..topk) |k| {
                    const pi = r * topk + k;
                    const dst = inv_pos[pi];
                    const exp_id = route_ids[pi];
                    const wt = route_wts[pi];
                    unbucket_sum += down_bucket[dst * n_dim + n] * wt;

                    var dot_f64: f64 = 0.0;
                    for (0..n_tiles_k) |ti| {
                        const base = exp_id * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb_lo = unpackF16PairRef(readU32Le(w_bytes, base));
                        const sb_hi = unpackF16PairRef(readU32Le(w_bytes, base + 4));
                        for (0..16) |wi| {
                            const sb = if (wi < 8) sb_lo else sb_hi;
                            const word = readU32Le(w_bytes, base + QK4_128_HEADER_BYTES + wi * 4);
                            for (0..8) |ni| {
                                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                const av: f64 = @floatCast(act_f16[dst * k_dim + ti * 128 + wi * 8 + ni]);
                                dot_f64 += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                            }
                        }
                    }
                    ref_f64 += dot_f64 * @as(f64, wt);
                }
                const got = out_atomic[r * n_dim + n];
                try std.testing.expectApproxEqAbs(unbucket_sum, got, 1e-5);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_f64)), got, 1e-3);
            }
        }
        for (rows * n_dim..out_atomic.len) |idx| {
            try std.testing.expectEqual(sentinel, out_atomic[idx]);
        }
    }

    // 2. End-to-end bucket_build_tiled (bucket_wt) -> 2-row bucketed MoE down GEMV atomic scatter (odd/even h_dim, 9-tile 1152 and 3-tile 384).
    const GemvCase = struct { rows: u32, i_dim: usize, h_dim: usize };
    const gemv_cases = [_]GemvCase{
        .{ .rows = 6, .i_dim = 1152, .h_dim = 23 },
        .{ .rows = 4, .i_dim = 384, .h_dim = 32 },
        .{ .rows = 2, .i_dim = 1152, .h_dim = 1 },
    };

    for (gemv_cases) |gc| {
        const topk: u32 = 8;
        const active_experts: usize = 10;
        const n_tiles = gc.i_dim >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const exp_stride = gc.h_dim * row_stride;
        const pairs: usize = gc.rows * topk;
        const max_tiles = maxBucketTilesTiled(gc.rows, topk, MOE_BUCKET_GEMV_TILE_M);

        const route_ids = try a.alloc(u32, pairs);
        defer a.free(route_ids);
        const route_wts = try a.alloc(f32, pairs);
        defer a.free(route_wts);
        for (0..gc.rows) |r| {
            var wsum: f32 = 0.0;
            for (0..topk) |k| {
                const pi = r * topk + k;
                route_ids[pi] = @intCast((r * 2 + k) % active_experts);
                const w: f32 = 0.08 + @as(f32, @floatFromInt((pi * 7 + 1) % 19)) * 0.02;
                route_wts[pi] = w;
                wsum += w;
            }
            for (0..topk) |k| route_wts[r * topk + k] /= wsum;
        }

        const bucket_tok = try a.alloc(u32, pairs);
        defer a.free(bucket_tok);
        const inv_pos = try a.alloc(u32, pairs);
        defer a.free(inv_pos);
        const bucket_wt = try a.alloc(f32, pairs);
        defer a.free(bucket_wt);
        const tile_meta = try a.alloc(u32, @as(usize, max_tiles) * 3);
        defer a.free(tile_meta);
        const total_tiles = simulateMoeBucketBuildTiled(route_ids, route_wts, bucket_tok, inv_pos, bucket_wt, tile_meta, gc.rows, topk, MOE_BUCKET_GEMV_TILE_M);

        const w_bytes = try a.alloc(u8, active_experts * exp_stride);
        defer a.free(w_bytes);
        for (0..active_experts) |e| {
            for (0..gc.h_dim) |r| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + r * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed: f32 = @floatFromInt((e * 11 + r * 5 + ti * 7 + sub * 3) % 23);
                        const sc_h: f16 = @floatCast(0.02 + seed * 0.003);
                        const bi_h: f16 = @floatCast(-0.16 + seed * 0.01);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..64) |bi| {
                        const lo: u8 = @intCast((e * 5 + r * 3 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + r * 5 + ti * 13 + bi * 3 + 1) & 15);
                        w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const act = try a.alloc(f32, pairs * gc.i_dim);
        defer a.free(act);
        for (0..pairs) |p| {
            for (0..gc.i_dim) |k| {
                act[p * gc.i_dim + k] = @cos(@as(f32, @floatFromInt(p)) * 0.31 + @as(f32, @floatFromInt(k)) * 0.023) * 0.7;
            }
        }

        const sentinel: f32 = -404.25;
        const out_atomic = try a.alloc(f32, gc.rows * gc.h_dim + 16);
        defer a.free(out_atomic);
        const atomic_cov = try a.alloc(u8, gc.rows * gc.h_dim);
        defer a.free(atomic_cov);
        @memset(out_atomic[0 .. gc.rows * gc.h_dim], 0.0);
        @memset(out_atomic[gc.rows * gc.h_dim ..], sentinel);
        @memset(atomic_cov, 0);

        const n_wg_x = ceilDiv(@intCast(gc.h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
        const n_tiles_8 = n_tiles & ~@as(usize, 7);
        const n_tiles_2 = n_tiles & ~@as(usize, 1);

        for (0..total_tiles) |tid_tile| {
            const expert_id = tile_meta[tid_tile * 3];
            const m_start = tile_meta[tid_tile * 3 + 1];
            const m_count = tile_meta[tid_tile * 3 + 2];

            for (0..n_wg_x) |wg_x| {
                for (0..MOE_GEMV_ROWS_PER_WG) |ly| {
                    const r0 = (wg_x * 4 + ly) * 2;
                    const r1 = r0 + 1;
                    if (r0 >= gc.h_dim) continue;
                    const has_r1 = r1 < gc.h_dim;

                    const w_row0 = expert_id * exp_stride + r0 * row_stride;
                    const w_row1 = w_row0 + row_stride;
                    var acc0 = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);
                    var acc1 = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);

                    var t: usize = 0;
                    while (t < n_tiles_8) : (t += 8) {
                        for (0..32) |lane| {
                            const tile8_in = lane >> 2;
                            const v4_in = lane & 3;
                            const hdr8_off = (v4_in >> 1) * 4;
                            const pay8_off = QK4_128_HEADER_BYTES + v4_in * 16;
                            const tile8_off = (t + tile8_in) * QK4_128_TILE_BYTES;
                            const sb0 = unpackF16PairRef(readU32Le(w_bytes, w_row0 + tile8_off + hdr8_off));
                            const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, w_row1 + tile8_off + hdr8_off)) else [2]f32{ 0.0, 0.0 };
                            const k0_8 = t * 128 + lane * 32;
                            for (0..4) |wi| {
                                const w0w = readU32Le(w_bytes, w_row0 + tile8_off + pay8_off + wi * 4);
                                const w1w = if (has_r1) readU32Le(w_bytes, w_row1 + tile8_off + pay8_off + wi * 4) else 0;
                                for (0..m_count) |lm| {
                                    for (0..8) |ni| {
                                        const xv = act[(m_start + lm) * gc.i_dim + k0_8 + wi * 8 + ni];
                                        const q0: f32 = @floatFromInt((w0w >> @intCast(ni * 4)) & 0xF);
                                        const q1: f32 = @floatFromInt((w1w >> @intCast(ni * 4)) & 0xF);
                                        acc0[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), acc0[lane][lm]);
                                        acc1[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), acc1[lane][lm]);
                                    }
                                }
                            }
                        }
                    }
                    while (t < n_tiles_2) : (t += 2) {
                        for (0..32) |lane| {
                            const tile2_in = lane >> 4;
                            const w2_in = lane & 15;
                            const hdr2_off = (w2_in >> 3) * 4;
                            const pay2_off = QK4_128_HEADER_BYTES + w2_in * 4;
                            const tile2_off = (t + tile2_in) * QK4_128_TILE_BYTES;
                            const sb0 = unpackF16PairRef(readU32Le(w_bytes, w_row0 + tile2_off + hdr2_off));
                            const w0w = readU32Le(w_bytes, w_row0 + tile2_off + pay2_off);
                            const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, w_row1 + tile2_off + hdr2_off)) else [2]f32{ 0.0, 0.0 };
                            const w1w = if (has_r1) readU32Le(w_bytes, w_row1 + tile2_off + pay2_off) else 0;
                            const k0_2 = t * 128 + lane * 8;
                            for (0..m_count) |lm| {
                                for (0..8) |ni| {
                                    const xv = act[(m_start + lm) * gc.i_dim + k0_2 + ni];
                                    const q0: f32 = @floatFromInt((w0w >> @intCast(ni * 4)) & 0xF);
                                    const q1: f32 = @floatFromInt((w1w >> @intCast(ni * 4)) & 0xF);
                                    acc0[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), acc0[lane][lm]);
                                    acc1[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), acc1[lane][lm]);
                                }
                            }
                        }
                    }
                    if (t < n_tiles) {
                        for (0..32) |lane| {
                            const is_hi = lane >= 16;
                            if (is_hi and !has_r1) continue;
                            const l16 = lane & 15;
                            const addr = (if (is_hi) w_row1 else w_row0) + t * QK4_128_TILE_BYTES;
                            const sb = unpackF16PairRef(readU32Le(w_bytes, addr + (l16 >> 3) * 4));
                            const ww = readU32Le(w_bytes, addr + QK4_128_HEADER_BYTES + l16 * 4);
                            const k0_1 = t * 128 + l16 * 8;
                            for (0..m_count) |lm| {
                                var cur = if (is_hi) acc1[lane][lm] else acc0[lane][lm];
                                for (0..8) |ni| {
                                    const xv = act[(m_start + lm) * gc.i_dim + k0_1 + ni];
                                    const q: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                    cur = @mulAdd(f32, xv, @mulAdd(f32, q, sb[0], sb[1]), cur);
                                }
                                if (is_hi) acc1[lane][lm] = cur else acc0[lane][lm] = cur;
                            }
                        }
                    }

                    for (0..m_count) |lm| {
                        var sum0: f32 = 0.0;
                        var sum1: f32 = 0.0;
                        for (0..32) |lane| {
                            sum0 += acc0[lane][lm];
                            sum1 += acc1[lane][lm];
                        }
                        const pair_idx = m_start + lm;
                        const tok = bucket_tok[pair_idx];
                        const wt = bucket_wt[pair_idx];
                        out_atomic[tok * gc.h_dim + r0] += sum0 * wt;
                        atomic_cov[tok * gc.h_dim + r0] += 1;
                        if (has_r1) {
                            out_atomic[tok * gc.h_dim + r1] += sum1 * wt;
                            atomic_cov[tok * gc.h_dim + r1] += 1;
                        }
                    }
                }
            }
        }

        for (0..gc.rows) |r| {
            for (0..gc.h_dim) |h| {
                try std.testing.expectEqual(@as(u8, topk), atomic_cov[r * gc.h_dim + h]);
                var ref_f64: f64 = 0.0;
                for (0..topk) |k| {
                    const pi = r * topk + k;
                    const dst = inv_pos[pi];
                    const exp_id = route_ids[pi];
                    const wt = route_wts[pi];
                    var dot_f64: f64 = 0.0;
                    for (0..n_tiles) |ti| {
                        const base = exp_id * exp_stride + h * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb_lo = unpackF16PairRef(readU32Le(w_bytes, base));
                        const sb_hi = unpackF16PairRef(readU32Le(w_bytes, base + 4));
                        for (0..16) |wi| {
                            const sb = if (wi < 8) sb_lo else sb_hi;
                            const word = readU32Le(w_bytes, base + QK4_128_HEADER_BYTES + wi * 4);
                            for (0..8) |ni| {
                                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                dot_f64 += @as(f64, act[dst * gc.i_dim + ti * 128 + wi * 8 + ni]) * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                            }
                        }
                    }
                    ref_f64 += dot_f64 * @as(f64, wt);
                }
                const err = @abs(out_atomic[r * gc.h_dim + h] - @as(f32, @floatCast(ref_f64)));
                try std.testing.expect(err < 1e-4);
            }
        }
        for (gc.rows * gc.h_dim..out_atomic.len) |idx| {
            try std.testing.expectEqual(sentinel, out_atomic[idx]);
        }
    }
}
