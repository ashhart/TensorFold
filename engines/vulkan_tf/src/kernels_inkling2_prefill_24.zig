//! Part 24 of 34 of kernels_inkling2_prefill.zig: simulateDense128x64Qk4_256K64.
const LDS_STRIDE_K64 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const WMMA_TILE_M128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M128;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const simulateMoe64x128DownQk4F16K64Tile = @import("kernels_inkling2_prefill_23.zig").simulateMoe64x128DownQk4F16K64Tile;
const std = @import("kernels_inkling2_prefill_01.zig").std;
const unpackF16PairRef = @import("kernels_inkling2_prefill_17.zig").unpackF16PairRef;

test "wave 16 K_TILE=64 64x128 MoE down QK4_128 F16 coverage epilogue and numeric exactness" {
    const a = std.testing.allocator;

    // 1. Verify exact 1x 256-thread cooperative load coverage of A (64x64) and B (128x64) plus align-8 QK4_128 offsets.
    var seen_a = std.mem.zeroes([WMMA_TILE_M64][WMMA_K_TILE64]u8);
    var seen_b = std.mem.zeroes([WMMA_TILE_N128][WMMA_K_TILE64]u8);
    for (0..256) |tid| {
        const a_r0 = tid >> 2;
        const a_col = (tid & 3) << 4;
        for (0..16) |j| seen_a[a_r0][a_col + j] += 1;

        const b_ln = tid >> 1;
        const b_col = (tid & 1) << 5;
        for (0..32) |j| seen_b[b_ln][b_col + j] += 1;
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
    }
    for (0..WMMA_TILE_N128) |n| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_b[n][c]);
    }
    var kt_chk: u32 = 0;
    while (kt_chk < 2304) : (kt_chk += WMMA_K_TILE64) {
        const t_col = kt_chk >> 7;
        const sub = (kt_chk >> 6) & 1;
        const hdr_abs = t_col * QK4_128_TILE_BYTES + (sub << 2);
        try std.testing.expectEqual(@as(u32, 0), hdr_abs % 4);
        for (0..2) |bp_u| {
            const bp: u32 = @intCast(bp_u);
            const pay_abs0 = t_col * QK4_128_TILE_BYTES + QK4_128_HEADER_BYTES + (sub << 5) + (bp << 4);
            try std.testing.expectEqual(@as(u32, 0), pay_abs0 % 8);
            try std.testing.expectEqual(@as(u32, 0), (pay_abs0 + 8) % 8);
        }
    }

    // 2. End-to-end numeric parity across K = 64, 128, 192, 1152, 2304, tail K = 70, 80, K = 0 guard, and N = 135, 1152, 2304.
    const NumCase = struct {
        k_dim: usize,
        n_dim: usize,
        m_counts: []const usize,
    };
    const cases = [_]NumCase{
        .{ .k_dim = 64, .n_dim = 135, .m_counts = &.{ 1, 17, 32, 33, 64 } },
        .{ .k_dim = 128, .n_dim = 135, .m_counts = &.{ 1, 32, 64 } },
        .{ .k_dim = 192, .n_dim = 135, .m_counts = &.{ 1, 31, 64 } },
        .{ .k_dim = 1152, .n_dim = 1152, .m_counts = &.{ 1, 32, 64 } },
        .{ .k_dim = 1152, .n_dim = 2304, .m_counts = &.{ 1, 32, 33, 64 } },
        .{ .k_dim = 2304, .n_dim = 2304, .m_counts = &.{ 1, 17 } },
        .{ .k_dim = 70, .n_dim = 135, .m_counts = &.{ 1, 33, 64 } },
        .{ .k_dim = 80, .n_dim = 135, .m_counts = &.{ 1, 33, 64 } },
        .{ .k_dim = 0, .n_dim = 135, .m_counts = &.{16} },
    };

    for (cases) |c| {
        const n_tiles = if (c.k_dim == 0) 0 else (c.k_dim + QK4_128_TILE_ELEMS - 1) >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const exp_stride = c.n_dim * row_stride;
        const num_experts = c.m_counts.len;

        const w_bytes = try a.alloc(u8, @max(num_experts * exp_stride, 1));
        defer a.free(w_bytes);
        @memset(w_bytes, 0);

        for (0..num_experts) |e| {
            for (0..c.n_dim) |n| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed = (e * 13 + n * 7 + ti * 5 + sub * 3) % 16;
                        const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.001953125;
                        const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.0009765625;
                        const sc_h: f16 = @floatCast(sc_f);
                        const bi_h: f16 = @floatCast(bi_f);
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

        var total_rows: usize = 0;
        for (c.m_counts) |mc| total_rows += mc;
        const a_buf = try a.alloc(f16, @max(total_rows * c.k_dim, 1));
        defer a.free(a_buf);
        for (0..total_rows) |m| {
            for (0..c.k_dim) |k| {
                const mf: f32 = @floatFromInt(m);
                const kf: f32 = @floatFromInt(k);
                a_buf[m * c.k_dim + k] = @floatCast(@sin(mf * 0.37 + kf * 0.029) * 0.25);
            }
        }

        const sentinel_f16: f16 = @floatCast(-444.5);
        const sentinel_f32: f32 = -444.5;
        const out_f16 = try a.alloc(f16, total_rows * c.n_dim + 16);
        defer a.free(out_f16);
        const out_f32 = try a.alloc(f32, total_rows * c.n_dim + 16);
        defer a.free(out_f32);
        const out_cov = try a.alloc(u8, total_rows * c.n_dim);
        defer a.free(out_cov);
        @memset(out_f16, sentinel_f16);
        @memset(out_f32, sentinel_f32);
        @memset(out_cov, 0);

        var m_cursor: usize = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            try simulateMoe64x128DownQk4F16K64Tile(a_buf, w_bytes, out_f16, out_f32, out_cov, tile_id, m_start, m_count, c.k_dim, c.n_dim, true);
        }

        if (c.k_dim == 0) {
            for (out_f16) |v| try std.testing.expectEqual(sentinel_f16, v);
            for (out_cov) |v| try std.testing.expectEqual(@as(u8, 0), v);
            continue;
        }

        var max_f32_err: f32 = 0.0;
        var max_f16_err: f32 = 0.0;
        m_cursor = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            for (0..m_count) |lm| {
                const gm = m_start + lm;
                for (0..c.n_dim) |n| {
                    try std.testing.expectEqual(@as(u8, 1), out_cov[gm * c.n_dim + n]);
                    var ref: f64 = 0.0;
                    for (0..c.k_dim) |k| {
                        const ti = k >> 7;
                        const sub = (k >> 6) & 1;
                        const byte_idx = (k & 127) >> 1;
                        const nib_shift: u3 = @intCast((k & 1) * 4);
                        const base = tile_id * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                        const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                        const av: f64 = @floatCast(a_buf[gm * c.k_dim + k]);
                        ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                    }
                    const ref_f32: f32 = @floatCast(ref);
                    const got_f32 = out_f32[gm * c.n_dim + n];
                    const got_f16 = out_f16[gm * c.n_dim + n];
                    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(got_f32)))), @as(u16, @bitCast(got_f16)));
                    const err32 = @abs(got_f32 - ref_f32);
                    const err16 = @abs(@as(f32, @floatCast(got_f16)) - ref_f32);
                    if (err32 > max_f32_err) max_f32_err = err32;
                    if (err16 > max_f16_err) max_f16_err = err16;
                }
            }
        }
        try std.testing.expect(max_f32_err < 5e-4);
        try std.testing.expect(max_f16_err < 5e-4);
        for (total_rows * c.n_dim..out_f16.len) |idx| {
            try std.testing.expectEqual(sentinel_f16, out_f16[idx]);
        }
    }

    // 3. Exhaustive sweep across every m_count = 1..64 on non-aligned N=135, K=192 verifying 1x coverage, < 5e-4 error, and zero OOB writes.
    const sweep_n: usize = 135;
    const sweep_k: usize = 192;
    const sweep_tiles = (sweep_k + QK4_128_TILE_ELEMS - 1) >> 7;
    const sweep_row_stride = sweep_tiles * QK4_128_TILE_BYTES;
    const sweep_w = try a.alloc(u8, sweep_n * sweep_row_stride);
    defer a.free(sweep_w);
    for (0..sweep_n) |n| {
        for (0..sweep_tiles) |ti| {
            const base = n * sweep_row_stride + ti * QK4_128_TILE_BYTES;
            for (0..2) |sub| {
                const seed = (n * 11 + ti * 7 + sub * 5) % 16;
                const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.001953125;
                const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.0009765625;
                const sc_h: f16 = @floatCast(sc_f);
                const bi_h: f16 = @floatCast(bi_f);
                const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                std.mem.writeInt(u32, sweep_w[base + sub * 4 ..][0..4], hdr, .little);
            }
            for (0..64) |bi| {
                const lo: u8 = @intCast((n * 5 + ti * 3 + bi * 7) & 15);
                const hi: u8 = @intCast((n * 3 + ti * 5 + bi * 11 + 1) & 15);
                sweep_w[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
            }
        }
    }
    const sweep_a = try a.alloc(f16, WMMA_TILE_M64 * sweep_k);
    defer a.free(sweep_a);
    for (0..WMMA_TILE_M64) |m| {
        for (0..sweep_k) |k| {
            sweep_a[m * sweep_k + k] = @floatCast(@cos(@as(f32, @floatFromInt(m)) * 0.21 + @as(f32, @floatFromInt(k)) * 0.07) * 0.3);
        }
    }
    const sweep_ref = try a.alloc(f32, WMMA_TILE_M64 * sweep_n);
    defer a.free(sweep_ref);
    for (0..WMMA_TILE_M64) |m| {
        for (0..sweep_n) |n| {
            var ref: f64 = 0.0;
            for (0..sweep_k) |k| {
                const ti = k >> 7;
                const sub = (k >> 6) & 1;
                const byte_idx = (k & 127) >> 1;
                const nib_shift: u3 = @intCast((k & 1) * 4);
                const base = n * sweep_row_stride + ti * QK4_128_TILE_BYTES;
                const sb = unpackF16PairRef(readU32Le(sweep_w, base + sub * 4));
                const q: f64 = @floatFromInt((sweep_w[base + QK4_128_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                const av: f64 = @floatCast(sweep_a[m * sweep_k + k]);
                ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
            }
            sweep_ref[m * sweep_n + n] = @floatCast(ref);
        }
    }

    const sweep_sent_f16: f16 = @floatCast(-555.5);
    const sweep_out_f16 = try a.alloc(f16, WMMA_TILE_M64 * sweep_n + 16);
    defer a.free(sweep_out_f16);
    const sweep_out_f32 = try a.alloc(f32, WMMA_TILE_M64 * sweep_n + 16);
    defer a.free(sweep_out_f32);
    const sweep_cov = try a.alloc(u8, WMMA_TILE_M64 * sweep_n);
    defer a.free(sweep_cov);
    for (1..WMMA_TILE_M64 + 1) |mc| {
        @memset(sweep_out_f16, sweep_sent_f16);
        @memset(sweep_out_f32, -555.5);
        @memset(sweep_cov, 0);
        try simulateMoe64x128DownQk4F16K64Tile(sweep_a, sweep_w, sweep_out_f16, sweep_out_f32, sweep_cov, 0, 0, mc, sweep_k, sweep_n, false);
        for (0..mc) |m| {
            for (0..sweep_n) |n| {
                try std.testing.expectEqual(@as(u8, 1), sweep_cov[m * sweep_n + n]);
                try std.testing.expect(@abs(sweep_out_f32[m * sweep_n + n] - sweep_ref[m * sweep_n + n]) < 5e-4);
                try std.testing.expect(@abs(@as(f32, @floatCast(sweep_out_f16[m * sweep_n + n])) - sweep_ref[m * sweep_n + n]) < 5e-4);
            }
        }
        for (mc * sweep_n..sweep_out_f16.len) |idx| {
            try std.testing.expectEqual(sweep_sent_f16, sweep_out_f16[idx]);
        }
    }
}

pub fn simulateDense128x64Qk4_256K64(
    a_buf: []const f16,
    w_bytes: []const u8,
    out_f32: []f32,
    out_cov: []u8,
    m_dim: usize,
    n_dim: usize,
    k_dim: usize,
) !void {
    if (m_dim == 0 or n_dim == 0 or k_dim == 0) return;
    const n_tiles_k = (k_dim + QK4_256_TILE_ELEMS - 1) >> 8;
    const row_stride = n_tiles_k * QK4_256_TILE_BYTES;
    const k_aligned8 = (k_dim & 7) == 0;
    const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N);
    const n_wg_y = ceilDiv(@intCast(m_dim), WMMA_TILE_M128);
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (0..n_wg_y) |wg_y| {
        const wg_m0 = wg_y * WMMA_TILE_M128;
        if (wg_m0 >= m_dim) continue;
        for (0..n_wg_x) |wg_x| {
            const wg_n0 = wg_x * WMMA_TILE_N;
            if (wg_n0 >= n_dim) continue;

            var shared_a = std.mem.zeroes([WMMA_TILE_M128 * LDS_STRIDE_K64]f16);
            var shared_b = std.mem.zeroes([WMMA_TILE_N * LDS_STRIDE_K64]f16);
            var shared_c = std.mem.zeroes([4 * 256]f32);
            var acc = std.mem.zeroes([8][4][16][16]f32);

            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                const full_k = k_aligned8 and (kt + WMMA_K_TILE64 <= k_dim);
                const t_col = kt >> 8;
                const sub_in_tile = (kt >> 6) & 3;
                const hdr_off = sub_in_tile << 2;

                for (0..256) |tid| {
                    const r0 = tid >> 2;
                    const q = tid & 3;
                    const col0 = q << 4;
                    const lds_base0 = r0 * LDS_STRIDE_K64 + col0;

                    for (0..2) |rs| {
                        const lr = r0 + rs * 64;
                        const gm = wg_m0 + lr;
                        const a_ok = gm < m_dim;
                        const a_lds_base = lds_base0 + rs * 64 * LDS_STRIDE_K64;
                        if (full_k and a_ok) {
                            const addr0 = (gm * k_dim + kt + col0) * 2;
                            try std.testing.expectEqual(@as(usize, 0), addr0 % 16);
                            try std.testing.expectEqual(@as(usize, 0), (addr0 + 16) % 16);
                        }
                        for (0..16) |j| {
                            const gk = kt + col0 + j;
                            shared_a[a_lds_base + j] = if (a_ok and gk < k_dim) a_buf[gm * k_dim + gk] else 0.0;
                        }
                    }

                    const b_gn = wg_n0 + r0;
                    const b_ok = (b_gn < n_dim) and (kt + col0 < k_dim);
                    if (b_ok) {
                        const tile_addr = b_gn * row_stride + t_col * QK4_256_TILE_BYTES;
                        const pay_off = QK4_256_HEADER_BYTES + (sub_in_tile << 5) + (q << 3);
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + hdr_off) % 4);
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + pay_off) % 8);
                        try std.testing.expect(tile_addr + pay_off + 8 <= w_bytes.len);
                        const hdr_u32 = readU32Le(w_bytes, tile_addr + hdr_off);
                        const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32)));
                        const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32 >> 16)));
                        for (0..2) |wi| {
                            const word = readU32Le(w_bytes, tile_addr + pay_off + wi * 4);
                            for (0..8) |ni| {
                                const q_h: f16 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                shared_b[lds_base0 + wi * 8 + ni] = @mulAdd(f16, q_h, sc_h, bi_h);
                            }
                        }
                    } else {
                        for (0..16) |ni| shared_b[lds_base0 + ni] = 0.0;
                    }
                }

                // 8-wave 4x2 WMMA K_TILE=64 quad loop (16 back-to-back WMMAs per K-tile).
                for (0..8) |ly| {
                    const wm_off = (ly >> 1) << 5;
                    if (wg_m0 + wm_off >= m_dim) continue;
                    const wn_off = (ly & 1) << 5;
                    if (wg_n0 + wn_off >= n_dim) continue;
                    var ks: usize = 0;
                    while (ks < WMMA_K_TILE64) : (ks += 16) {
                        for (0..4) |ti| {
                            const m_lim = @min(16, m_dim -| (wg_m0 + wm_off + tile_dm[ti]));
                            const n_lim = @min(16, n_dim -| (wg_n0 + wn_off + tile_dn[ti]));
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

            // Exact 2-half 4 KiB shared_c FP32 epilogue (waves 0..3 then waves 4..7).
            for (0..4) |ti| {
                for (0..2) |half| {
                    const ly_base = half * 4;
                    for (0..4) |c_wave| {
                        const ly = ly_base + c_wave;
                        for (0..16) |mi| {
                            for (0..16) |ni| {
                                shared_c[c_wave * 256 + mi * 16 + ni] = acc[ly][ti][mi][ni];
                            }
                        }
                    }
                    for (0..4) |c_wave| {
                        const ly = ly_base + c_wave;
                        const wm_off = (ly >> 1) << 5;
                        const wn_off = (ly & 1) << 5;
                        const base_gm = wg_m0 + wm_off + tile_dm[ti];
                        const base_n = wg_n0 + wn_off + tile_dn[ti];
                        for (0..32) |lx| {
                            for (0..8) |s| {
                                const elem = s * 32 + lx;
                                const gm = base_gm + (elem >> 4);
                                const gn = base_n + (elem & 15);
                                if (gm < m_dim and gn < n_dim) {
                                    out_f32[gm * n_dim + gn] = shared_c[c_wave * 256 + elem];
                                    out_cov[gm * n_dim + gn] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

test "wave 17 K_TILE=64 dense 128x64 QK4_256 WMMA coverage epilogue and numeric exactness" {
    const a = std.testing.allocator;

    // 1. Verify exact 1x 256-thread cooperative load coverage of A (128x64) and B (64x64) plus QK4_256 align-4/align-8 offsets.
    var seen_a = std.mem.zeroes([WMMA_TILE_M128][WMMA_K_TILE64]u8);
    var seen_b = std.mem.zeroes([WMMA_TILE_N][WMMA_K_TILE64]u8);
    for (0..256) |tid| {
        const r0 = tid >> 2;
        const q = tid & 3;
        const col0 = q << 4;
        for (0..16) |j| {
            seen_a[r0][col0 + j] += 1;
            seen_a[r0 + 64][col0 + j] += 1;
            seen_b[r0][col0 + j] += 1;
        }
    }
    for (0..WMMA_TILE_M128) |r| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
    }
    for (0..WMMA_TILE_N) |n| {
        for (0..WMMA_K_TILE64) |c| try std.testing.expectEqual(@as(u8, 1), seen_b[n][c]);
    }
    var kt_chk: u32 = 0;
    while (kt_chk < 4608) : (kt_chk += WMMA_K_TILE64) {
        const t_col = kt_chk >> 8;
        const sub = (kt_chk >> 6) & 3;
        const hdr_abs = t_col * QK4_256_TILE_BYTES + (sub << 2);
        try std.testing.expectEqual(@as(u32, 0), hdr_abs % 4);
        for (0..4) |q_u| {
            const q: u32 = @intCast(q_u);
            const pay_abs = t_col * QK4_256_TILE_BYTES + QK4_256_HEADER_BYTES + (sub << 5) + (q << 3);
            try std.testing.expectEqual(@as(u32, 0), pay_abs % 8);
        }
    }

    // 2. End-to-end CPU FP32 reference parity (< 5e-4) across K = 64, 70, 80, 128, 2304, 4608, 0 and non-aligned M, N.
    const NumCase = struct {
        m: usize,
        n: usize,
        k: usize,
    };
    const cases = [_]NumCase{
        .{ .m = 135, .n = 70, .k = 64 },
        .{ .m = 1, .n = 1, .k = 64 },
        .{ .m = 135, .n = 70, .k = 70 },
        .{ .m = 129, .n = 65, .k = 80 },
        .{ .m = 135, .n = 135, .k = 128 },
        .{ .m = 131, .n = 67, .k = 2304 },
        .{ .m = 131, .n = 67, .k = 4608 },
        .{ .m = 16, .n = 16, .k = 0 },
    };

    for (cases) |c| {
        const n_tiles = if (c.k == 0) 0 else (c.k + QK4_256_TILE_ELEMS - 1) >> 8;
        const row_stride = n_tiles * QK4_256_TILE_BYTES;
        const w_bytes = try a.alloc(u8, @max(c.n * row_stride, 1));
        defer a.free(w_bytes);
        @memset(w_bytes, 0);

        for (0..c.n) |n| {
            for (0..n_tiles) |ti| {
                const base = n * row_stride + ti * QK4_256_TILE_BYTES;
                for (0..4) |sub| {
                    const seed = (n * 7 + ti * 5 + sub * 3) % 16;
                    const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.0009765625;
                    const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.00048828125;
                    const sc_h: f16 = @floatCast(sc_f);
                    const bi_h: f16 = @floatCast(bi_f);
                    const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                }
                for (0..128) |bi| {
                    const lo: u8 = @intCast((n * 5 + ti * 7 + bi * 11) & 15);
                    const hi: u8 = @intCast((n * 3 + ti * 13 + bi * 5 + 1) & 15);
                    w_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const a_buf = try a.alloc(f16, @max(c.m * c.k, 1));
        defer a.free(a_buf);
        for (0..c.m) |m| {
            for (0..c.k) |k| {
                const mf: f32 = @floatFromInt(m);
                const kf: f32 = @floatFromInt(k);
                a_buf[m * c.k + k] = @floatCast(@sin(mf * 0.31 + kf * 0.027) * 0.25);
            }
        }

        const sentinel: f32 = -777.5;
        const out_f32 = try a.alloc(f32, c.m * c.n + 16);
        defer a.free(out_f32);
        const out_cov = try a.alloc(u8, c.m * c.n);
        defer a.free(out_cov);
        @memset(out_f32, sentinel);
        @memset(out_cov, 0);

        try simulateDense128x64Qk4_256K64(a_buf, w_bytes, out_f32, out_cov, c.m, c.n, c.k);

        if (c.k == 0) {
            for (out_f32) |v| try std.testing.expectEqual(sentinel, v);
            for (out_cov) |v| try std.testing.expectEqual(@as(u8, 0), v);
            continue;
        }

        var max_err: f32 = 0.0;
        for (0..c.m) |m| {
            for (0..c.n) |n| {
                try std.testing.expectEqual(@as(u8, 1), out_cov[m * c.n + n]);
                var ref: f64 = 0.0;
                for (0..c.k) |k| {
                    const ti = k >> 8;
                    const sub = (k >> 6) & 3;
                    const byte_idx = (k & 255) >> 1;
                    const nib_shift: u3 = @intCast((k & 1) * 4);
                    const base = n * row_stride + ti * QK4_256_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_256_HEADER_BYTES + byte_idx] >> nib_shift) & 0xF);
                    const av: f64 = @floatCast(a_buf[m * c.k + k]);
                    ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const err = @abs(out_f32[m * c.n + n] - @as(f32, @floatCast(ref)));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
        for (c.m * c.n..out_f32.len) |idx| {
            try std.testing.expectEqual(sentinel, out_f32[idx]);
        }
    }
}
