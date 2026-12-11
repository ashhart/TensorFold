//! Part 19 of 34 of kernels_inkling2_prefill.zig: simulateMoe64x128DownTile to simulateMoeBucketBuildTiled.
const LDS_STRIDE_K32 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32;
const NUM_EXPERTS = @import("kernels_inkling2_prefill_01.zig").NUM_EXPERTS;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const maxBucketTilesTiled = @import("kernels_inkling2_prefill_01.zig").maxBucketTilesTiled;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const std = @import("kernels_inkling2_prefill_01.zig").std;
const unpackF16PairRef = @import("kernels_inkling2_prefill_17.zig").unpackF16PairRef;

pub fn simulateMoe64x128DownTile(
    a_buf: []const f16,
    w_bytes: []const u8,
    out_gpu: []f32,
    out_cov: []u8,
    expert_id: usize,
    m_start: usize,
    m_count: usize,
    k_dim: usize,
    n_dim: usize,
    check_alignment: bool,
) !void {
    if (k_dim == 0) return;
    const n_tiles_k = k_dim >> 7;
    const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
    const exp_stride = n_dim * row_stride;
    const exp_base = expert_id * exp_stride;
    const k_aligned8 = (k_dim & 7) == 0;
    const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N128);
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (0..n_wg_x) |wg_x| {
        const wg_n0 = wg_x * WMMA_TILE_N128;
        if (wg_n0 >= n_dim) continue;

        var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K32]f16);
        var shared_b = std.mem.zeroes([WMMA_TILE_N128 * LDS_STRIDE_K32]f16);
        var shared_c = std.mem.zeroes([4 * 256]f32);
        var acc = std.mem.zeroes([8][4][16][16]f32);

        var kt: usize = 0;
        while (kt < k_dim) : (kt += WMMA_K_TILE) {
            const full_k = k_aligned8 and (kt + WMMA_K_TILE <= k_dim);
            const t_col = kt >> 7;
            const sub_in_tile = (kt >> 6) & 1;
            const in_tile_pay = (kt & (QK4_128_TILE_ELEMS - 1)) >> 1;
            const hdr_off = sub_in_tile << 2;

            for (0..256) |tid| {
                const a_r0 = tid >> 2;
                const a_col = (tid & 3) << 3;
                const a_m_ok = a_r0 < m_count;
                const a_lds_base = a_r0 * LDS_STRIDE_K32 + a_col;
                if (check_alignment and full_k and a_m_ok) {
                    try std.testing.expectEqual(@as(usize, 0), (((m_start + a_r0) * k_dim + kt + a_col) * 2) % 16);
                }
                for (0..8) |j| {
                    const gk = kt + a_col + j;
                    shared_a[a_lds_base + j] = if (a_m_ok and gk < k_dim) a_buf[(m_start + a_r0) * k_dim + gk] else 0.0;
                }

                const b_ln = tid >> 1;
                const b_part = tid & 1;
                const b_col = b_part << 4;
                const b_gn = wg_n0 + b_ln;
                const b_ok = (b_gn < n_dim) and (kt + b_col < k_dim);
                const b_lds_base = b_ln * LDS_STRIDE_K32 + b_col;
                if (b_ok) {
                    const tile_addr = exp_base + b_gn * row_stride + t_col * QK4_128_TILE_BYTES;
                    const pay_off = QK4_128_HEADER_BYTES + (b_part << 3) + in_tile_pay;
                    if (check_alignment) {
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + hdr_off) % 4);
                        try std.testing.expectEqual(@as(usize, 0), (tile_addr + pay_off) % 8);
                        try std.testing.expect(tile_addr + pay_off + 8 <= w_bytes.len);
                    }
                    const hdr_u32 = readU32Le(w_bytes, tile_addr + hdr_off);
                    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32)));
                    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr_u32 >> 16)));
                    for (0..2) |wi| {
                        const word = readU32Le(w_bytes, tile_addr + pay_off + wi * 4);
                        for (0..8) |ni| {
                            const q_h: f16 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                            shared_b[b_lds_base + wi * 8 + ni] = @mulAdd(f16, q_h, sc_h, bi_h);
                        }
                    }
                } else {
                    for (0..16) |ni| shared_b[b_lds_base + ni] = 0.0;
                }
            }

            // 8-wave 2x4 WMMA K_TILE=32 quad loop (waves 0..3 own M=0..31, waves 4..7 own M=32..63).
            for (0..8) |ly| {
                const wm_off = (ly >> 2) << 5;
                if (wm_off >= m_count) continue;
                const wn_off = (ly & 3) << 5;
                if (wg_n0 + wn_off >= n_dim) continue;
                var ks: usize = 0;
                while (ks < WMMA_K_TILE) : (ks += 16) {
                    for (0..4) |ti| {
                        const m_lim = @min(16, m_count -| (wm_off + tile_dm[ti]));
                        const n_lim = @min(16, n_dim -| (wg_n0 + wn_off + tile_dn[ti]));
                        for (0..m_lim) |mi| {
                            const a_off = (wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K32 + ks;
                            for (0..n_lim) |ni| {
                                const b_off = (wn_off + tile_dn[ti] + ni) * LDS_STRIDE_K32 + ks;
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

        // Exact 2-half-pass emitEpilogueTiled sharing shared_c[4 * 256] (waves 0..3 then waves 4..7).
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
                                out_gpu[gm * n_dim + gn] = shared_c[c_wave * 256 + elem];
                                out_cov[gm * n_dim + gn] += 1;
                            }
                        }
                    }
                }
            }
        }
    }
}

test "wave 14 8-wave 64x128 MoE down QK4_128 coverage epilogue and numeric exactness" {
    const a = std.testing.allocator;

    try std.testing.expectEqual(@as(u32, 128), WMMA_TILE_N128);
    try std.testing.expectEqual(@as(u32, 18), ceilDiv(2304, WMMA_TILE_N128));
    try std.testing.expectEqual(@as(u32, 2), ceilDiv(135, WMMA_TILE_N128));

    // 1. Verify exact 1x cooperative 256-thread coverage of A (64x32) and B (128x32) plus 2x4 wave spatial coverage.
    var seen_a = std.mem.zeroes([WMMA_TILE_M64][WMMA_K_TILE]u8);
    var seen_b = std.mem.zeroes([WMMA_TILE_N128][WMMA_K_TILE]u8);
    for (0..256) |tid| {
        const a_r0 = tid >> 2;
        const a_col = (tid & 3) << 3;
        for (0..8) |j| seen_a[a_r0][a_col + j] += 1;

        const b_ln = tid >> 1;
        const b_col = (tid & 1) << 4;
        for (0..16) |j| seen_b[b_ln][b_col + j] += 1;
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..WMMA_K_TILE) |c| try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
    }
    for (0..WMMA_TILE_N128) |n| {
        for (0..WMMA_K_TILE) |c| try std.testing.expectEqual(@as(u8, 1), seen_b[n][c]);
    }

    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    var wave_cov = std.mem.zeroes([WMMA_TILE_M64][WMMA_TILE_N128]u8);
    for (0..8) |ly| {
        const wm_off = (ly >> 2) << 5;
        const wn_off = (ly & 3) << 5;
        for (0..4) |ti| {
            for (0..16) |r| {
                for (0..16) |c| wave_cov[wm_off + tile_dm[ti] + r][wn_off + tile_dn[ti] + c] += 1;
            }
        }
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..WMMA_TILE_N128) |c| try std.testing.expectEqual(@as(u8, 1), wave_cov[r][c]);
    }

    // 2. End-to-end numeric exactness across N=2304 (18 WGs), non-aligned N=135, K=1152 (9 QK4_128 tiles), and k_dim=0 guard.
    const NumCase = struct {
        n_dim: usize,
        k_dim: usize,
        m_counts: []const usize,
    };
    const cases = [_]NumCase{
        .{ .n_dim = 2304, .k_dim = 1152, .m_counts = &.{ 1, 32, 33, 64 } },
        .{ .n_dim = 135, .k_dim = 1152, .m_counts = &.{ 1, 17, 31, 32, 33, 47, 63, 64 } },
        .{ .n_dim = 135, .k_dim = 0, .m_counts = &.{16} },
    };

    for (cases) |c| {
        const n_tiles = c.k_dim >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const num_experts = c.m_counts.len;
        const exp_stride = c.n_dim * row_stride;
        const w_bytes = try a.alloc(u8, @max(num_experts * exp_stride, 1));
        defer a.free(w_bytes);
        @memset(w_bytes, 0);

        for (0..num_experts) |e| {
            for (0..c.n_dim) |n| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                    for (0..2) |sub| {
                        const seed = (e * 13 + n * 7 + ti * 5 + sub * 3) % 16;
                        const sc_f: f32 = @as(f32, @floatFromInt((seed % 7) + 1)) * 0.0078125;
                        const bi_f: f32 = -0.25 + @as(f32, @floatFromInt(seed % 15)) * 0.03125;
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
                a_buf[m * c.k_dim + k] = @floatCast(@sin(mf * 0.37 + kf * 0.029) * 0.5);
            }
        }

        const sentinel: f32 = -919.25;
        const out_gpu = try a.alloc(f32, total_rows * c.n_dim + 16);
        defer a.free(out_gpu);
        const out_cov = try a.alloc(u8, total_rows * c.n_dim);
        defer a.free(out_cov);
        @memset(out_gpu, sentinel);
        @memset(out_cov, 0);

        var m_cursor: usize = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            try simulateMoe64x128DownTile(a_buf, w_bytes, out_gpu, out_cov, tile_id, m_start, m_count, c.k_dim, c.n_dim, true);
        }

        if (c.k_dim == 0) {
            for (out_gpu) |v| try std.testing.expectEqual(sentinel, v);
            for (out_cov) |v| try std.testing.expectEqual(@as(u8, 0), v);
            continue;
        }

        var max_err: f32 = 0.0;
        m_cursor = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const m_start = m_cursor;
            m_cursor += m_count;
            for (0..m_count) |lm| {
                const gm = m_start + lm;
                for (0..c.n_dim) |n| {
                    try std.testing.expectEqual(@as(u8, 1), out_cov[gm * c.n_dim + n]);
                    var ref: f64 = 0.0;
                    for (0..n_tiles) |ti| {
                        const base = tile_id * exp_stride + n * row_stride + ti * QK4_128_TILE_BYTES;
                        const sb_lo = unpackF16PairRef(readU32Le(w_bytes, base));
                        const sb_hi = unpackF16PairRef(readU32Le(w_bytes, base + 4));
                        for (0..16) |wi| {
                            const sb = if (wi < 8) sb_lo else sb_hi;
                            const word = readU32Le(w_bytes, base + QK4_128_HEADER_BYTES + wi * 4);
                            for (0..8) |ni| {
                                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                                const wv = q * @as(f64, sb[0]) + @as(f64, sb[1]);
                                const av: f64 = @floatCast(a_buf[gm * c.k_dim + ti * 128 + wi * 8 + ni]);
                                ref += av * wv;
                            }
                        }
                    }
                    const err = @abs(out_gpu[gm * c.n_dim + n] - @as(f32, @floatCast(ref)));
                    if (err > max_err) max_err = err;
                }
            }
        }
        try std.testing.expect(max_err < 5e-4);
        for (total_rows * c.n_dim..out_gpu.len) |idx| {
            try std.testing.expectEqual(sentinel, out_gpu[idx]);
        }
    }

    // 3. Exhaustive sweep across every m_count = 1..64 on non-aligned N=135, K=128 verifying 1x coverage, < 5e-4 error, and zero OOB writes.
    const sweep_n: usize = 135;
    const sweep_k: usize = 128;
    const sweep_w = try a.alloc(u8, sweep_n * QK4_128_TILE_BYTES);
    defer a.free(sweep_w);
    for (0..sweep_n) |n| {
        const base = n * QK4_128_TILE_BYTES;
        for (0..2) |sub| {
            const seed = (n * 11 + sub * 5) % 16;
            const sc_h: f16 = @floatCast(@as(f32, @floatFromInt((seed % 7) + 1)) * 0.0078125);
            const bi_h: f16 = @floatCast(-0.25 + @as(f32, @floatFromInt(seed % 15)) * 0.03125);
            const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
            std.mem.writeInt(u32, sweep_w[base + sub * 4 ..][0..4], hdr, .little);
        }
        for (0..64) |bi| {
            const lo: u8 = @intCast((n * 5 + bi * 7) & 15);
            const hi: u8 = @intCast((n * 3 + bi * 11 + 1) & 15);
            sweep_w[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
        }
    }
    const sweep_a = try a.alloc(f16, WMMA_TILE_M64 * sweep_k);
    defer a.free(sweep_a);
    for (0..WMMA_TILE_M64) |m| {
        for (0..sweep_k) |k| {
            sweep_a[m * sweep_k + k] = @floatCast(@cos(@as(f32, @floatFromInt(m)) * 0.21 + @as(f32, @floatFromInt(k)) * 0.07) * 0.6);
        }
    }
    const sweep_ref = try a.alloc(f32, WMMA_TILE_M64 * sweep_n);
    defer a.free(sweep_ref);
    for (0..WMMA_TILE_M64) |m| {
        for (0..sweep_n) |n| {
            const base = n * QK4_128_TILE_BYTES;
            const sb_lo = unpackF16PairRef(readU32Le(sweep_w, base));
            const sb_hi = unpackF16PairRef(readU32Le(sweep_w, base + 4));
            var ref: f64 = 0.0;
            for (0..16) |wi| {
                const sb = if (wi < 8) sb_lo else sb_hi;
                const word = readU32Le(sweep_w, base + QK4_128_HEADER_BYTES + wi * 4);
                for (0..8) |ni| {
                    const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                    const av: f64 = @floatCast(sweep_a[m * sweep_k + wi * 8 + ni]);
                    ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
            }
            sweep_ref[m * sweep_n + n] = @floatCast(ref);
        }
    }

    const sweep_sentinel: f32 = -555.5;
    const sweep_out = try a.alloc(f32, WMMA_TILE_M64 * sweep_n + 16);
    defer a.free(sweep_out);
    const sweep_cov = try a.alloc(u8, WMMA_TILE_M64 * sweep_n);
    defer a.free(sweep_cov);
    for (1..WMMA_TILE_M64 + 1) |mc| {
        @memset(sweep_out, sweep_sentinel);
        @memset(sweep_cov, 0);
        try simulateMoe64x128DownTile(sweep_a, sweep_w, sweep_out, sweep_cov, 0, 0, mc, sweep_k, sweep_n, false);
        for (0..mc) |m| {
            for (0..sweep_n) |n| {
                try std.testing.expectEqual(@as(u8, 1), sweep_cov[m * sweep_n + n]);
                const err = @abs(sweep_out[m * sweep_n + n] - sweep_ref[m * sweep_n + n]);
                try std.testing.expect(err < 5e-4);
            }
        }
        for (mc * sweep_n..sweep_out.len) |idx| {
            try std.testing.expectEqual(sweep_sentinel, sweep_out[idx]);
        }
    }
}

pub fn simulateMoeBucketBuildTiled(
    route_ids: []const u32,
    route_weights: ?[]const f32,
    bucket_tok: []u32,
    inv_pos: []u32,
    bucket_wt: ?[]f32,
    tile_meta: []u32,
    rows: u32,
    topk: u32,
    tile_m_raw: u32,
) u32 {
    const tile_m: u32 = if (tile_m_raw == 0) 16 else tile_m_raw;
    const total_pairs: usize = @as(usize, rows) * @as(usize, topk);
    const pairs_vec4: usize = total_pairs & ~@as(usize, 3);
    const has_wt = (route_weights != null) and (bucket_wt != null);

    var shared_cnt = std.mem.zeroes([NUM_EXPERTS]u32);
    var shared_off = std.mem.zeroes([NUM_EXPERTS]u32);
    var shared_tile_off = std.mem.zeroes([NUM_EXPERTS]u32);

    for (0..NUM_EXPERTS) |e| {
        var cnt: u32 = 0;
        var i: usize = 0;
        while (i < pairs_vec4) : (i += 4) {
            for (0..4) |ci| {
                if (route_ids[i + ci] == e) cnt += 1;
            }
        }
        while (i < total_pairs) : (i += 1) {
            if (route_ids[i] == e) cnt += 1;
        }
        shared_cnt[e] = cnt;
    }

    var pos_acc: u32 = 0;
    var tile_acc: u32 = 0;
    for (0..NUM_EXPERTS) |e| {
        shared_off[e] = pos_acc;
        shared_tile_off[e] = tile_acc;
        pos_acc += shared_cnt[e];
        tile_acc += (shared_cnt[e] + tile_m - 1) / tile_m;
    }

    for (0..NUM_EXPERTS) |e| {
        const my_cnt = shared_cnt[e];
        if (my_cnt == 0) continue;
        const base_pos = shared_off[e];
        var cp = base_pos;

        var i: usize = 0;
        while (i < pairs_vec4) : (i += 4) {
            for (0..4) |ci| {
                const cur_idx = i + ci;
                if (route_ids[cur_idx] == e) {
                    bucket_tok[cp] = @intCast(cur_idx / topk);
                    inv_pos[cur_idx] = cp;
                    if (has_wt) bucket_wt.?[cp] = route_weights.?[cur_idx];
                    cp += 1;
                }
            }
        }
        while (i < total_pairs) : (i += 1) {
            if (route_ids[i] == e) {
                bucket_tok[cp] = @intCast(i / topk);
                inv_pos[i] = cp;
                if (has_wt) bucket_wt.?[cp] = route_weights.?[i];
                cp += 1;
            }
        }

        const n_tiles_e = (my_cnt + tile_m - 1) / tile_m;
        const t0 = shared_tile_off[e];
        for (0..n_tiles_e) |t| {
            const t_off: u32 = @intCast(t * tile_m);
            const t_start = base_pos + t_off;
            const t_cnt = @min(my_cnt - t_off, tile_m);
            const meta_idx: usize = @as(usize, t0 + @as(u32, @intCast(t))) * 3;
            tile_meta[meta_idx] = @intCast(e);
            tile_meta[meta_idx + 1] = t_start;
            tile_meta[meta_idx + 2] = t_cnt;
        }
    }
    return tile_acc;
}

test "wave 15 bucket_build_tiled optional bucket_wt_f32 scatter" {
    const a = std.testing.allocator;
    const Case = struct { rows: u32, topk: u32, tile_m: u32 };
    const cases = [_]Case{
        .{ .rows = 1, .topk = 8, .tile_m = 8 },
        .{ .rows = 3, .topk = 3, .tile_m = 8 },
        .{ .rows = 7, .topk = 5, .tile_m = 8 },
        .{ .rows = 19, .topk = 8, .tile_m = 64 },
    };

    for (cases) |c| {
        const pairs: usize = @as(usize, c.rows) * @as(usize, c.topk);
        const max_tiles = maxBucketTilesTiled(c.rows, c.topk, c.tile_m);
        const route_ids = try a.alloc(u32, pairs);
        defer a.free(route_ids);
        const route_wts = try a.alloc(f32, pairs);
        defer a.free(route_wts);

        for (0..c.rows) |r| {
            var wt_sum: f32 = 0.0;
            for (0..c.topk) |k| {
                const idx = r * c.topk + k;
                route_ids[idx] = @intCast((r * 7 + k * 13 + 3) % NUM_EXPERTS);
                const w: f32 = 0.05 + @as(f32, @floatFromInt((idx * 17 + 5) % 31)) * 0.01;
                route_wts[idx] = w;
                wt_sum += w;
            }
            for (0..c.topk) |k| route_wts[r * c.topk + k] /= wt_sum;
        }

        const tok_sentinel: u32 = 0xDEAD_BEEF;
        const wt_sentinel: f32 = -42.5;
        const bucket_tok = try a.alloc(u32, pairs + 8);
        defer a.free(bucket_tok);
        const inv_pos = try a.alloc(u32, pairs + 8);
        defer a.free(inv_pos);
        const bucket_wt = try a.alloc(f32, pairs + 8);
        defer a.free(bucket_wt);
        const tile_meta = try a.alloc(u32, @as(usize, max_tiles) * 3 + 6);
        defer a.free(tile_meta);

        // Disabled mode (slots 7, 8 = 0, 0): bucket_wt must remain completely untouched.
        @memset(bucket_tok, tok_sentinel);
        @memset(inv_pos, tok_sentinel);
        @memset(bucket_wt, wt_sentinel);
        @memset(tile_meta, tok_sentinel);
        const tt_disabled = simulateMoeBucketBuildTiled(route_ids, null, bucket_tok, inv_pos, null, tile_meta, c.rows, c.topk, c.tile_m);
        try std.testing.expect(tt_disabled <= max_tiles);
        for (bucket_wt) |v| try std.testing.expectEqual(wt_sentinel, v);

        // Enabled mode: bucket_wt[dst_pos] must match route_weights[pair_idx] bit-for-bit.
        @memset(bucket_tok, tok_sentinel);
        @memset(inv_pos, tok_sentinel);
        @memset(bucket_wt, wt_sentinel);
        @memset(tile_meta, tok_sentinel);
        const tt_enabled = simulateMoeBucketBuildTiled(route_ids, route_wts, bucket_tok, inv_pos, bucket_wt, tile_meta, c.rows, c.topk, c.tile_m);
        try std.testing.expectEqual(tt_disabled, tt_enabled);

        var seen_dst = try a.alloc(u8, pairs);
        defer a.free(seen_dst);
        @memset(seen_dst, 0);
        for (0..pairs) |pi| {
            const dst = inv_pos[pi];
            try std.testing.expect(dst < pairs);
            seen_dst[dst] += 1;
            try std.testing.expectEqual(@as(u32, @intCast(pi / c.topk)), bucket_tok[dst]);
            try std.testing.expectEqual(@as(u32, @bitCast(route_wts[pi])), @as(u32, @bitCast(bucket_wt[dst])));
        }
        for (seen_dst) |s| try std.testing.expectEqual(@as(u8, 1), s);

        var covered_pairs: u32 = 0;
        for (0..tt_enabled) |t| {
            const exp_id = tile_meta[t * 3];
            const m_start = tile_meta[t * 3 + 1];
            const m_count = tile_meta[t * 3 + 2];
            try std.testing.expect(exp_id < NUM_EXPERTS);
            try std.testing.expect(m_count > 0 and m_count <= c.tile_m);
            try std.testing.expectEqual(covered_pairs, m_start);
            covered_pairs += m_count;
        }
        try std.testing.expectEqual(@as(u32, @intCast(pairs)), covered_pairs);

        for (pairs..bucket_tok.len) |idx| {
            try std.testing.expectEqual(tok_sentinel, bucket_tok[idx]);
            try std.testing.expectEqual(tok_sentinel, inv_pos[idx]);
            try std.testing.expectEqual(wt_sentinel, bucket_wt[idx]);
        }
    }
}
