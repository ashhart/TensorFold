//! Part 25 of 34 of kernels_inkling2_prefill.zig: packF16PairBitsRef to readLdsV4F16Ref.
const LDS_STRIDE_K64 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const std = @import("kernels_inkling2_prefill_01.zig").std;

test "wave 17 K_TILE=64 Split-K 64x64 F16 NT WMMA partitioning coverage and numeric exactness" {
    const a = std.testing.allocator;

    // 1. Verify exact 1x 128-thread cooperative load coverage of A (64x64) and B (64x64).
    var seen_ab = std.mem.zeroes([WMMA_TILE_M64][WMMA_K_TILE64]u8);
    for (0..128) |tid| {
        const r0 = tid >> 2;
        const col0 = (tid & 3) << 4;
        for (0..16) |j| {
            seen_ab[r0][col0 + j] += 1;
            seen_ab[r0 + 32][col0 + j] += 1;
        }
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_ab[r][c]);
    }

    // 2. Verify exact 1x disjoint K64 Split-K slice partitioning and empty-slice handling across split_k = 0, 1, 4, 8.
    const part_cases = [_][2]u32{
        .{ 64, 0 },
        .{ 64, 1 },
        .{ 64, 4 },
        .{ 64, 8 },
        .{ 70, 1 },
        .{ 70, 4 },
        .{ 70, 8 },
        .{ 128, 1 },
        .{ 128, 4 },
        .{ 128, 8 },
        .{ 200, 4 },
        .{ 2304, 1 },
        .{ 2304, 4 },
        .{ 2304, 8 },
        .{ 4608, 1 },
        .{ 4608, 4 },
        .{ 4608, 8 },
        .{ 1, 4 },
        .{ 0, 4 },
    };
    for (part_cases) |pc| {
        const k_dim = pc[0];
        const raw_sk = pc[1];
        const split_k: u32 = if (raw_sk > 1) raw_sk else 1;
        const total_kt = (k_dim + (WMMA_K_TILE64 - 1)) >> 6;
        const kt_per = (total_kt + (split_k - 1)) / split_k;
        const k_chunk = kt_per << 6;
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
                try std.testing.expectEqual(@as(u32, 0), k_start % WMMA_K_TILE64);
                for (k_start..k_end) |k| cov[k] += 1;
            }
        }
        for (cov) |v| try std.testing.expectEqual(@as(u8, 1), v);
        if (k_dim == 64 and split_k == 4) try std.testing.expectEqual(@as(u32, 3), empty_slices);
        if (k_dim == 64 and split_k == 8) try std.testing.expectEqual(@as(u32, 7), empty_slices);
        if (k_dim == 70 and split_k == 4) try std.testing.expectEqual(@as(u32, 2), empty_slices);
        if (k_dim == 0 and split_k == 4) try std.testing.expectEqual(@as(u32, 4), empty_slices);
    }

    // 3. End-to-end Split-K K64 GEMM + 4-wave shared_c epilogue + reduction numeric exactness (< 5e-4).
    const NumCase = struct {
        m: usize,
        n: usize,
        k: usize,
        raw_sk: u32,
    };
    const num_cases = [_]NumCase{
        .{ .m = 77, .n = 70, .k = 64, .raw_sk = 1 },
        .{ .m = 77, .n = 70, .k = 64, .raw_sk = 4 },
        .{ .m = 19, .n = 33, .k = 64, .raw_sk = 8 },
        .{ .m = 77, .n = 70, .k = 70, .raw_sk = 1 },
        .{ .m = 77, .n = 70, .k = 70, .raw_sk = 4 },
        .{ .m = 65, .n = 65, .k = 80, .raw_sk = 4 },
        .{ .m = 77, .n = 70, .k = 128, .raw_sk = 4 },
        .{ .m = 77, .n = 70, .k = 128, .raw_sk = 8 },
        .{ .m = 48, .n = 70, .k = 200, .raw_sk = 4 },
        .{ .m = 71, .n = 67, .k = 2304, .raw_sk = 1 },
        .{ .m = 71, .n = 67, .k = 2304, .raw_sk = 4 },
        .{ .m = 71, .n = 67, .k = 2304, .raw_sk = 8 },
        .{ .m = 71, .n = 67, .k = 4608, .raw_sk = 1 },
        .{ .m = 71, .n = 67, .k = 4608, .raw_sk = 4 },
        .{ .m = 71, .n = 67, .k = 4608, .raw_sk = 8 },
        .{ .m = 16, .n = 64, .k = 0, .raw_sk = 4 },
    };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (num_cases) |nc| {
        const split_k: usize = if (nc.raw_sk > 1) nc.raw_sk else 1;
        const a_buf = try a.alloc(f16, @max(nc.m * nc.k, 1));
        defer a.free(a_buf);
        const b_buf = try a.alloc(f16, @max(nc.n * nc.k, 1));
        defer a.free(b_buf);
        const slice_elems = nc.m * nc.n;
        const sentinel: f32 = -999.5;
        const partials = try a.alloc(f32, split_k * slice_elems + 16);
        defer a.free(partials);
        const cov = try a.alloc(u8, split_k * slice_elems);
        defer a.free(cov);
        @memset(partials, sentinel);
        @memset(cov, 0);

        for (0..nc.m) |mi| {
            for (0..nc.k) |ki| {
                const mf: f32 = @floatFromInt(mi);
                const kf: f32 = @floatFromInt(ki);
                a_buf[mi * nc.k + ki] = @floatCast(@sin(mf * 0.27 + kf * 0.13) * 0.25);
            }
        }
        for (0..nc.n) |ni| {
            for (0..nc.k) |ki| {
                const nf: f32 = @floatFromInt(ni);
                const kf: f32 = @floatFromInt(ki);
                b_buf[ni * nc.k + ki] = @floatCast(@cos(nf * 0.19 - kf * 0.11) * 0.25);
            }
        }

        const total_kt: usize = (nc.k + (WMMA_K_TILE64 - 1)) >> 6;
        const kt_per: usize = (total_kt + (split_k - 1)) / split_k;
        const k_chunk: usize = kt_per << 6;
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
                    var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64]f16);
                    var shared_b = std.mem.zeroes([WMMA_TILE_N * LDS_STRIDE_K64]f16);
                    var shared_c = std.mem.zeroes([4 * 256]f32);
                    var acc = std.mem.zeroes([4][4][16][16]f32);

                    if (k_start < k_end) {
                        var kt = k_start;
                        while (kt < k_end) : (kt += WMMA_K_TILE64) {
                            const full_k = k_aligned8 and (kt + WMMA_K_TILE64 <= k_end);
                            for (0..128) |tid| {
                                const r0 = tid >> 2;
                                const col0 = (tid & 3) << 4;
                                const lds_base0 = r0 * LDS_STRIDE_K64 + col0;
                                for (0..2) |rs| {
                                    const lr = r0 + rs * 32;
                                    const gm = wg_m0 + lr;
                                    const gn = wg_n0 + lr;
                                    const lds_base = lds_base0 + rs * 32 * LDS_STRIDE_K64;
                                    if (full_k) {
                                        if (gm < nc.m) {
                                            const addr_a = (gm * nc.k + kt + col0) * 2;
                                            try std.testing.expectEqual(@as(usize, 0), addr_a % 16);
                                            try std.testing.expectEqual(@as(usize, 0), (addr_a + 16) % 16);
                                        }
                                        if (gn < nc.n) {
                                            const addr_b = (gn * nc.k + kt + col0) * 2;
                                            try std.testing.expectEqual(@as(usize, 0), addr_b % 16);
                                            try std.testing.expectEqual(@as(usize, 0), (addr_b + 16) % 16);
                                        }
                                    }
                                    for (0..16) |j| {
                                        const gk = kt + col0 + j;
                                        shared_a[lds_base + j] = if (gm < nc.m and gk < k_end) a_buf[gm * nc.k + gk] else 0.0;
                                        shared_b[lds_base + j] = if (gn < nc.n and gk < k_end) b_buf[gn * nc.k + gk] else 0.0;
                                    }
                                }
                            }
                            for (0..4) |ly| {
                                const wm_off = (ly >> 1) << 5;
                                if (wg_m0 + wm_off >= nc.m) continue;
                                const wn_off = (ly & 1) << 5;
                                if (wg_n0 + wn_off >= nc.n) continue;
                                var ks: usize = 0;
                                while (ks < WMMA_K_TILE64) : (ks += 16) {
                                    for (0..4) |ti| {
                                        const m_lim = @min(16, nc.m -| (wg_m0 + wm_off + tile_dm[ti]));
                                        const n_lim = @min(16, nc.n -| (wg_n0 + wn_off + tile_dn[ti]));
                                        for (0..m_lim) |mi| {
                                            const a_off = (wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K64 + ks;
                                            for (0..n_lim) |ni| {
                                                const b_off = (wn_off + tile_dn[ti] + ni) * LDS_STRIDE_K64 + ks;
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
                    }

                    // 4-wave shared_c FP32 epilogue ALWAYS stores acc (0.0 on empty slices) to c_slice_off.
                    for (0..4) |ti| {
                        for (0..4) |ly| {
                            for (0..16) |mi| {
                                for (0..16) |ni| {
                                    shared_c[ly * 256 + mi * 16 + ni] = acc[ly][ti][mi][ni];
                                }
                            }
                            const wm_off = (ly >> 1) << 5;
                            const wn_off = (ly & 1) << 5;
                            const base_gm = wg_m0 + wm_off + tile_dm[ti];
                            const base_n = wg_n0 + wn_off + tile_dn[ti];
                            for (0..32) |lx| {
                                for (0..8) |s| {
                                    const elem = s * 32 + lx;
                                    const gm = base_gm + (elem >> 4);
                                    const gn = base_n + (elem & 15);
                                    if (gm < nc.m and gn < nc.n) {
                                        partials[c_slice_off + gm * nc.n + gn] = shared_c[ly * 256 + elem];
                                        cov[c_slice_off + gm * nc.n + gn] += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (k_start >= k_end) {
                for (0..slice_elems) |ei| {
                    try std.testing.expectEqual(@as(f32, 0.0), partials[c_slice_off + ei]);
                }
            }
        }

        for (cov) |v| try std.testing.expectEqual(@as(u8, 1), v);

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

pub fn packF16PairBitsRef(a_h: f16, b_h: f16) u32 {
    const lo: u32 = @as(u16, @bitCast(a_h));
    const hi: u32 = @as(u16, @bitCast(b_h));
    return lo | (hi << 16);
}

pub fn dequantQk4WordToV4Ref(word: u32, hdr: u32) [4]u32 {
    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
    var out: [4]u32 = undefined;
    for (0..4) |pi| {
        const q0: f16 = @floatFromInt((word >> @intCast(pi * 8)) & 0xF);
        const q1: f16 = @floatFromInt((word >> @intCast(pi * 8 + 4)) & 0xF);
        const r0: f16 = @mulAdd(f16, q0, sc_h, bi_h);
        const r1: f16 = @mulAdd(f16, q1, sc_h, bi_h);
        out[pi] = packF16PairBitsRef(r0, r1);
    }
    return out;
}

pub fn readLdsV4F16Ref(lds: []const [4]u32, stride_v4: usize, row: usize, ks_v4: usize, local_k: usize) f16 {
    const v4 = lds[row * stride_v4 + ks_v4 + (local_k >> 3)];
    const u = v4[(local_k >> 1) & 3];
    const bits: u16 = if ((local_k & 1) == 0) @truncate(u) else @truncate(u >> 16);
    return @bitCast(bits);
}
