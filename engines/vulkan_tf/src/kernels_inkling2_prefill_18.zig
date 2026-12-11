//! Part 18 of 34 of kernels_inkling2_prefill.zig: tests.
const MOE_BUCKET_GEMV_TILE_M = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M;
const MOE_DOWN_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_DOWN_GEMV_ROWS_PER_WG;
const MOE_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_GEMV_ROWS_PER_WG;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const std = @import("kernels_inkling2_prefill_01.zig").std;
const unpackF16PairRef = @import("kernels_inkling2_prefill_17.zig").unpackF16PairRef;

test "wave 12 2-row MoeBucketGemvDown 9-tile 1152 and odd h_dim numeric exactness" {
    const a = std.testing.allocator;
    const Case = struct {
        i_dim: usize,
        h_dim: usize,
        m_counts: []const usize,
    };
    const cases = [_]Case{
        .{ .i_dim = 1152, .h_dim = 21, .m_counts = &.{ 5, 8, 1, 0 } },
        .{ .i_dim = 384, .h_dim = 17, .m_counts = &.{3} },
        .{ .i_dim = 128, .h_dim = 9, .m_counts = &.{2} },
        .{ .i_dim = 1408, .h_dim = 16, .m_counts = &.{6} },
    };

    for (cases) |c| {
        const n_tiles = c.i_dim >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const num_experts: usize = c.m_counts.len;
        const exp_stride = c.h_dim * row_stride;
        const w_bytes = try a.alloc(u8, num_experts * exp_stride);
        defer a.free(w_bytes);

        // Deterministically populate valid QK4_128 tiles (2 FP16 scale/bias headers + 64B nibbles).
        for (0..num_experts) |e| {
            for (0..c.h_dim) |r| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + r * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed: f32 = @floatFromInt((e * 13 + r * 7 + ti * 5 + sub * 3) % 29);
                        const sc_h: f16 = @floatCast(0.02 + seed * 0.004);
                        const bi_h: f16 = @floatCast(-0.18 + seed * 0.011);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..64) |bi| {
                        const lo: u8 = @intCast((e * 3 + r * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + r * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        var total_rows: usize = 0;
        for (c.m_counts) |mc| total_rows += mc;
        const act = try a.alloc(f32, @max(total_rows, 1) * c.i_dim);
        defer a.free(act);
        for (0..total_rows) |m| {
            for (0..c.i_dim) |k| {
                const mf: f32 = @floatFromInt(m);
                const kf: f32 = @floatFromInt(k);
                act[m * c.i_dim + k] = @sin(mf * 0.41 + kf * 0.031) * 0.8;
            }
        }

        const sentinel: f32 = -777.25;
        const out_gpu = try a.alloc(f32, @max(total_rows, 1) * c.h_dim + 16);
        defer a.free(out_gpu);
        @memset(out_gpu, sentinel);

        const n_wg_x = ceilDiv(@intCast(c.h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
        var m_cursor: usize = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const expert_id = tile_id;
            const m_start = m_cursor;
            m_cursor += m_count;

            for (0..n_wg_x) |wg_x| {
                for (0..MOE_GEMV_ROWS_PER_WG) |ly| {
                    const r0 = (wg_x * 4 + ly) * 2;
                    const r1 = r0 + 1;
                    if (r0 >= c.h_dim) continue;
                    const has_r1 = r1 < c.h_dim;

                    const w_row0_base = expert_id * exp_stride + r0 * row_stride;
                    const w_row1_base = w_row0_base + row_stride;

                    var acc0 = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);
                    var acc1 = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);

                    const n_tiles_8 = n_tiles & ~@as(usize, 7);
                    const n_tiles_2 = n_tiles & ~@as(usize, 1);

                    // Simulate lp_t8 (8-tile burst with 8-byte aligned loadV4U32A).
                    var t: usize = 0;
                    while (t < n_tiles_8) : (t += 8) {
                        for (0..32) |lane| {
                            const tile8_in = lane >> 2;
                            const v4_in = lane & 3;
                            const hdr8_off = (v4_in >> 1) * 4;
                            const pay8_off = QK4_128_HEADER_BYTES + v4_in * 16;
                            const tile8_off = (t + tile8_in) * QK4_128_TILE_BYTES;
                            const addr0 = w_row0_base + tile8_off;
                            try std.testing.expectEqual(@as(usize, 0), (addr0 + pay8_off) % 8);
                            try std.testing.expect(addr0 + pay8_off + 16 <= w_bytes.len);
                            const sb0 = unpackF16PairRef(readU32Le(w_bytes, addr0 + hdr8_off));

                            var sb1 = [2]f32{ 0.0, 0.0 };
                            var w1_words = [4]u32{ 0, 0, 0, 0 };
                            if (has_r1) {
                                const addr1 = w_row1_base + tile8_off;
                                try std.testing.expectEqual(@as(usize, 0), (addr1 + pay8_off) % 8);
                                try std.testing.expect(addr1 + pay8_off + 16 <= w_bytes.len);
                                sb1 = unpackF16PairRef(readU32Le(w_bytes, addr1 + hdr8_off));
                                for (0..4) |wi| w1_words[wi] = readU32Le(w_bytes, addr1 + pay8_off + wi * 4);
                            }

                            const k0_8 = t * 128 + lane * 32;
                            for (0..4) |wi| {
                                const w0_word = readU32Le(w_bytes, addr0 + pay8_off + wi * 4);
                                const w1_word = w1_words[wi];
                                const kw0 = k0_8 + wi * 8;
                                for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
                                    if (lm < m_count) {
                                        for (0..8) |ni| {
                                            const xv = act[(m_start + lm) * c.i_dim + kw0 + ni];
                                            const q0: f32 = @floatFromInt((w0_word >> @intCast(ni * 4)) & 0xF);
                                            const q1: f32 = @floatFromInt((w1_word >> @intCast(ni * 4)) & 0xF);
                                            acc0[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), acc0[lane][lm]);
                                            acc1[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), acc1[lane][lm]);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Simulate lp_t2 (2-tile burst).
                    while (t < n_tiles_2) : (t += 2) {
                        for (0..32) |lane| {
                            const tile2_in = lane >> 4;
                            const w2_in = lane & 15;
                            const hdr2_off = (w2_in >> 3) * 4;
                            const pay2_off = QK4_128_HEADER_BYTES + w2_in * 4;
                            const tile2_off = (t + tile2_in) * QK4_128_TILE_BYTES;
                            const addr0 = w_row0_base + tile2_off;
                            try std.testing.expect(addr0 + pay2_off + 4 <= w_bytes.len);
                            const sb0 = unpackF16PairRef(readU32Le(w_bytes, addr0 + hdr2_off));
                            const w0_word = readU32Le(w_bytes, addr0 + pay2_off);

                            var sb1 = [2]f32{ 0.0, 0.0 };
                            var w1_word: u32 = 0;
                            if (has_r1) {
                                const addr1 = w_row1_base + tile2_off;
                                try std.testing.expect(addr1 + pay2_off + 4 <= w_bytes.len);
                                sb1 = unpackF16PairRef(readU32Le(w_bytes, addr1 + hdr2_off));
                                w1_word = readU32Le(w_bytes, addr1 + pay2_off);
                            }

                            const k0_2 = t * 128 + lane * 8;
                            for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
                                if (lm < m_count) {
                                    for (0..8) |ni| {
                                        const xv = act[(m_start + lm) * c.i_dim + k0_2 + ni];
                                        const q0: f32 = @floatFromInt((w0_word >> @intCast(ni * 4)) & 0xF);
                                        const q1: f32 = @floatFromInt((w1_word >> @intCast(ni * 4)) & 0xF);
                                        acc0[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), acc0[lane][lm]);
                                        acc1[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), acc1[lane][lm]);
                                    }
                                }
                            }
                        }
                    }

                    // Simulate full-wave 32-lane 9th-tile tail (lanes 0..15 => r0, lanes 16..31 => r1).
                    if (t < n_tiles) {
                        var tail_cov_r0 = std.mem.zeroes([128]u8);
                        var tail_cov_r1 = std.mem.zeroes([128]u8);
                        for (0..32) |lane| {
                            const is_hi = lane >= 16;
                            if (is_hi and !has_r1) continue;
                            const lane_in16 = lane & 15;
                            const hdr1_off = (lane_in16 >> 3) * 4;
                            const pay1_off = QK4_128_HEADER_BYTES + lane_in16 * 4;
                            const row_base = if (is_hi) w_row1_base else w_row0_base;
                            const addr = row_base + t * QK4_128_TILE_BYTES;
                            try std.testing.expect(addr + pay1_off + 4 <= w_bytes.len);
                            const sb = unpackF16PairRef(readU32Le(w_bytes, addr + hdr1_off));
                            const w_word = readU32Le(w_bytes, addr + pay1_off);
                            const k0_1 = t * 128 + lane_in16 * 8;
                            for (0..8) |ni| {
                                if (is_hi) tail_cov_r1[lane_in16 * 8 + ni] += 1 else tail_cov_r0[lane_in16 * 8 + ni] += 1;
                            }
                            for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
                                if (lm < m_count) {
                                    var cur = if (is_hi) acc1[lane][lm] else acc0[lane][lm];
                                    for (0..8) |ni| {
                                        const xv = act[(m_start + lm) * c.i_dim + k0_1 + ni];
                                        const q: f32 = @floatFromInt((w_word >> @intCast(ni * 4)) & 0xF);
                                        cur = @mulAdd(f32, xv, @mulAdd(f32, q, sb[0], sb[1]), cur);
                                    }
                                    if (is_hi) acc1[lane][lm] = cur else acc0[lane][lm] = cur;
                                }
                            }
                        }
                        for (0..128) |ki| {
                            try std.testing.expectEqual(@as(u8, 1), tail_cov_r0[ki]);
                            try std.testing.expectEqual(@as(u8, if (has_r1) 1 else 0), tail_cov_r1[ki]);
                        }
                    }

                    // Reduce across all 32 lanes and store r0 and (when has_r1) r1.
                    for (0..MOE_BUCKET_GEMV_TILE_M) |lm| {
                        if (lm < m_count) {
                            var s0: f32 = 0.0;
                            var s1: f32 = 0.0;
                            for (0..32) |lane| {
                                s0 += acc0[lane][lm];
                                s1 += acc1[lane][lm];
                            }
                            const dst_row = m_start + lm;
                            out_gpu[dst_row * c.h_dim + r0] = s0;
                            if (has_r1) out_gpu[dst_row * c.h_dim + r1] = s1;
                        }
                    }
                }
            }

            // Compare against scalar f64 QK4_128 reference for this bucket tile.
            for (0..m_count) |lm| {
                const dst_row = m_start + lm;
                for (0..c.h_dim) |r| {
                    var ref: f64 = 0.0;
                    for (0..n_tiles) |ti| {
                        const base = expert_id * exp_stride + r * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb_lo = unpackF16PairRef(readU32Le(w_bytes, base));
                        const sb_hi = unpackF16PairRef(readU32Le(w_bytes, base + 4));
                        for (0..16) |wi| {
                            const sb = if (wi < 8) sb_lo else sb_hi;
                            const word = readU32Le(w_bytes, base + QK4_128_HEADER_BYTES + wi * 4);
                            for (0..8) |ni| {
                                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                const wv = q * @as(f64, sb[0]) + @as(f64, sb[1]);
                                ref += @as(f64, act[dst_row * c.i_dim + ti * 128 + wi * 8 + ni]) * wv;
                            }
                        }
                    }
                    const got = out_gpu[dst_row * c.h_dim + r];
                    const err = @abs(got - @as(f32, @floatCast(ref)));
                    try std.testing.expect(err < 1e-4);
                }
            }
        }

        // Verify sentinel guard tail was never overwritten (zero OOB writes).
        for (total_rows * c.h_dim..out_gpu.len) |idx| {
            try std.testing.expectEqual(sentinel, out_gpu[idx]);
        }
    }
}

test "wave 13 Split-K 64x64 F16 NT WMMA slice partitioning and numeric exactness" {
    const a = std.testing.allocator;

    // 1. Verify exact 1x disjoint K coverage and empty-slice handling across split_k = 0, 1, 4, 8.
    const part_cases = [_][2]u32{
        .{ 64, 0 },
        .{ 64, 1 },
        .{ 64, 4 },
        .{ 64, 8 },
        .{ 2304, 4 },
        .{ 2304, 8 },
        .{ 4608, 4 },
        .{ 4608, 8 },
        .{ 100, 4 },
        .{ 40, 2 },
        .{ 33, 4 },
        .{ 1, 4 },
        .{ 0, 4 },
    };
    for (part_cases) |pc| {
        const k_dim = pc[0];
        const raw_sk = pc[1];
        const split_k: u32 = if (raw_sk > 1) raw_sk else 1;
        const total_kt = (k_dim + (WMMA_K_TILE - 1)) >> 5;
        const kt_per = (total_kt + (split_k - 1)) / split_k;
        const k_chunk = kt_per << 5;
        const cov = try a.alloc(u8, k_dim);
        defer a.free(cov);
        @memset(cov, 0);

        var empty_slices: u32 = 0;
        for (0..split_k) |ks_u| {
            const ks_id: u32 = @intCast(ks_u);
            const k_start = @min(ks_id * k_chunk, k_dim);
            const k_end = @min(k_start + k_chunk, k_dim);
            try std.testing.expect(k_start <= k_end);
            try std.testing.expect(k_end <= k_dim);
            if (k_start == k_end) {
                empty_slices += 1;
            } else {
                try std.testing.expectEqual(@as(u32, 0), k_start % WMMA_K_TILE);
                for (k_start..k_end) |k| cov[k] += 1;
            }
        }
        for (cov) |v| try std.testing.expectEqual(@as(u8, 1), v);
        if (k_dim == 64 and split_k == 4) try std.testing.expectEqual(@as(u32, 2), empty_slices);
        if (k_dim == 64 and split_k == 8) try std.testing.expectEqual(@as(u32, 6), empty_slices);
        if (k_dim == 0 and split_k == 4) try std.testing.expectEqual(@as(u32, 4), empty_slices);
    }

    // 2. End-to-end Split-K GEMM + splitk_reduce numeric exactness including empty slices and non-multiple K.
    const NumCase = struct {
        m: usize,
        n: usize,
        k: usize,
        raw_sk: u32,
    };
    const num_cases = [_]NumCase{
        .{ .m = 77, .n = 70, .k = 64, .raw_sk = 4 },
        .{ .m = 19, .n = 64, .k = 100, .raw_sk = 4 },
        .{ .m = 16, .n = 64, .k = 40, .raw_sk = 2 },
        .{ .m = 16, .n = 64, .k = 64, .raw_sk = 8 },
        .{ .m = 16, .n = 64, .k = 256, .raw_sk = 0 },
        .{ .m = 16, .n = 64, .k = 0, .raw_sk = 4 },
    };

    for (num_cases) |nc| {
        const split_k: usize = if (nc.raw_sk > 1) nc.raw_sk else 1;
        const a_buf = try a.alloc(f16, @max(nc.m * nc.k, 1));
        defer a.free(a_buf);
        const b_buf = try a.alloc(f16, @max(nc.n * nc.k, 1));
        defer a.free(b_buf);
        const slice_elems = nc.m * nc.n;
        const sentinel: f32 = -888.5;
        const partials = try a.alloc(f32, split_k * slice_elems + 16);
        defer a.free(partials);
        @memset(partials, sentinel);

        for (0..nc.m) |mi| {
            for (0..nc.k) |ki| {
                const mf: f32 = @floatFromInt(mi);
                const kf: f32 = @floatFromInt(ki);
                a_buf[mi * nc.k + ki] = @floatCast(@sin(mf * 0.27 + kf * 0.13) * 0.75);
            }
        }
        for (0..nc.n) |ni| {
            for (0..nc.k) |ki| {
                const nf: f32 = @floatFromInt(ni);
                const kf: f32 = @floatFromInt(ki);
                b_buf[ni * nc.k + ki] = @floatCast(@cos(nf * 0.19 - kf * 0.11) * 0.65);
            }
        }

        const total_kt: usize = (nc.k + (WMMA_K_TILE - 1)) >> 5;
        const kt_per: usize = (total_kt + (split_k - 1)) / split_k;
        const k_chunk: usize = kt_per << 5;
        const k_aligned8 = (nc.k & 7) == 0;
        const n_wg_x = ceilDiv(@intCast(nc.n), WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(nc.m), WMMA_TILE_M64);

        for (0..split_k) |ks_id| {
            const k_start = @min(ks_id * k_chunk, nc.k);
            const k_end = @min(k_start + k_chunk, nc.k);
            const c_slice_off = ks_id * slice_elems;

            for (0..n_wg_y) |wg_y| {
                const wg_m0 = wg_y * WMMA_TILE_M64;
                for (0..n_wg_x) |wg_x| {
                    const wg_n0 = wg_x * WMMA_TILE_N;
                    var acc = std.mem.zeroes([WMMA_TILE_M64][WMMA_TILE_N]f32);

                    if (k_start < k_end) {
                        var kt = k_start;
                        while (kt < k_end) : (kt += WMMA_K_TILE) {
                            const full_k = k_aligned8 and (kt + WMMA_K_TILE <= k_end);
                            var shared_a = std.mem.zeroes([WMMA_TILE_M64][WMMA_K_TILE]f16);
                            var shared_b = std.mem.zeroes([WMMA_TILE_N][WMMA_K_TILE]f16);
                            for (0..128) |tid| {
                                const r0 = tid >> 2;
                                const col = (tid & 3) << 3;
                                for (0..2) |rs| {
                                    const lr = r0 + rs * 32;
                                    const gm = wg_m0 + lr;
                                    const gn = wg_n0 + lr;
                                    if (full_k) {
                                        try std.testing.expectEqual(@as(usize, 0), ((gm * nc.k + kt + col) * 2) % 16);
                                        try std.testing.expectEqual(@as(usize, 0), ((gn * nc.k + kt + col) * 2) % 16);
                                    }
                                    for (0..8) |j| {
                                        const gk = kt + col + j;
                                        shared_a[lr][col + j] = if (gm < nc.m and gk < k_end) a_buf[gm * nc.k + gk] else 0.0;
                                        shared_b[lr][col + j] = if (gn < nc.n and gk < k_end) b_buf[gn * nc.k + gk] else 0.0;
                                    }
                                }
                            }
                            for (0..WMMA_TILE_M64) |lm| {
                                for (0..WMMA_TILE_N) |ln| {
                                    var s = acc[lm][ln];
                                    for (0..WMMA_K_TILE) |kk| {
                                        const av: f32 = @floatCast(shared_a[lm][kk]);
                                        const bv: f32 = @floatCast(shared_b[ln][kk]);
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[lm][ln] = s;
                                }
                            }
                        }
                    }

                    // Epilogue ALWAYS stores acc (0.0 on empty slices) to c_slice_off.
                    for (0..WMMA_TILE_M64) |lm| {
                        const gm = wg_m0 + lm;
                        if (gm >= nc.m) continue;
                        for (0..WMMA_TILE_N) |ln| {
                            const gn = wg_n0 + ln;
                            if (gn >= nc.n) continue;
                            partials[c_slice_off + gm * nc.n + gn] = acc[lm][ln];
                        }
                    }
                }
            }

            // Empty slices must be identically 0.0 everywhere so splitk_reduce reads zero garbage.
            if (k_start >= k_end) {
                for (0..slice_elems) |ei| {
                    try std.testing.expectEqual(@as(f32, 0.0), partials[c_slice_off + ei]);
                }
            }
        }

        // Reduce across split_k slices and verify against scalar f64 reference.
        var max_err: f32 = 0.0;
        for (0..nc.m) |mi| {
            for (0..nc.n) |ni| {
                var got: f32 = 0.0;
                for (0..split_k) |ks_id| {
                    got += partials[ks_id * slice_elems + mi * nc.n + ni];
                }
                var ref: f64 = 0.0;
                for (0..nc.k) |ki| {
                    const av: f64 = @floatCast(a_buf[mi * nc.k + ki]);
                    const bv: f64 = @floatCast(b_buf[ni * nc.k + ki]);
                    ref += av * bv;
                }
                const err = @abs(got - @as(f32, @floatCast(ref)));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
        for (split_k * slice_elems..partials.len) |idx| {
            try std.testing.expectEqual(sentinel, partials[idx]);
        }
    }
}
