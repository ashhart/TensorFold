//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const CONV_DYN_DIV_F32 = module_owner.CONV_DYN_DIV_F32;
const CONV_STATIC_DIV_F32 = module_owner.CONV_STATIC_DIV_F32;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const SHORT_CONV_PREFILL_TILE_C = module_owner.SHORT_CONV_PREFILL_TILE_C;
const SHORT_CONV_PREFILL_TILE_R = module_owner.SHORT_CONV_PREFILL_TILE_R;
const SWA_WINDOW = module_owner.SWA_WINDOW;
const ceilDiv = module_owner.ceilDiv;
test "wave32 fwht128 butterfly matches sylvester hadamard H128 bit-for-bit" {
    var src: [128]f32 = undefined;
    var ref: [128]f32 = undefined;
    var s: u32 = 0x12345678;
    for (0..128) |i| {
        s = s *% 1664525 +% 1013904223;
        const val = (@as(f32, @floatFromInt(s >> 8)) / 16777216.0) * 2.0 - 1.0;
        src[i] = val;
        ref[i] = val;
    }
    // Reference 7-stage Sylvester FWHT-128.
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += stride * 2) {
            for (0..stride) |j| {
                const u = ref[base + j];
                const v = ref[base + j + stride];
                ref[base + j] = u + v;
                ref[base + j + stride] = u - v;
            }
        }
    }
    for (0..128) |i| ref[i] *= INV_SQRT_HEAD_DIM_F32;
    // Exact simulation of buildInk2Fwht128 wave32 in-lane + shuffleXor schedule.
    var lanes: [32][4]f32 = undefined;
    for (0..32) |l| {
        const x0 = src[l * 4 + 0];
        const x1 = src[l * 4 + 1];
        const x2 = src[l * 4 + 2];
        const x3 = src[l * 4 + 3];
        const a0 = x0 + x1;
        const a1 = x0 - x1;
        const a2 = x2 + x3;
        const a3 = x2 - x3;
        lanes[l] = .{ a0 + a2, a1 + a3, a0 - a2, a1 - a3 };
    }
    inline for (.{ 1, 2, 4, 8, 16 }) |mask| {
        var next_lanes: [32][4]f32 = undefined;
        for (0..32) |l| {
            const partner = lanes[l ^ mask];
            const is_hi = (l & mask) != 0;
            for (0..4) |ci| {
                next_lanes[l][ci] = if (is_hi) (partner[ci] - lanes[l][ci]) else (lanes[l][ci] + partner[ci]);
            }
        }
        lanes = next_lanes;
    }
    var got: [128]f32 = undefined;
    for (0..32) |l| {
        for (0..4) |ci| {
            got[l * 4 + ci] = lanes[l][ci] * INV_SQRT_HEAD_DIM_F32;
        }
    }
    for (0..128) |i| {
        try std.testing.expectEqual(ref[i], got[i]);
    }
    // Verify involution: FWHT-128(FWHT-128(x)) == x.
    var inv = got;
    stride = 1;
    while (stride < 128) : (stride <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += stride * 2) {
            for (0..stride) |j| {
                const u = inv[base + j];
                const v = inv[base + j + stride];
                inv[base + j] = u + v;
                inv[base + j + stride] = u - v;
            }
        }
    }
    for (0..128) |i| {
        const diff = @abs(inv[i] * INV_SQRT_HEAD_DIM_F32 - src[i]);
        try std.testing.expect(diff < 1e-6);
    }
}

test "multi-row split-kv attn decode partition and empty-split sentinel coverage" {
    const pos0_cases = [_]u32{ 0, 1, 60, 1020, 2048 };
    const swa_cases = [_]u32{ 0, SWA_WINDOW };
    const split_cases = [_]u32{ 1, 2, 4, 16 };
    for (pos0_cases) |pos0| {
        for (swa_cases) |swa| {
            for (split_cases) |num_splits| {
                for (0..8) |r_idx| {
                    const row: u32 = @intCast(r_idx);
                    const pos = pos0 + row;
                    const kv_hi = pos + 1;
                    const kv_lo: u32 = if (swa > 0 and kv_hi > swa) kv_hi - swa else 0;
                    const total_kv = kv_hi - kv_lo;
                    const chunk = (total_kv + num_splits - 1) / num_splits;
                    var covered: u32 = 0;
                    var prev_end: u32 = kv_lo;
                    var saw_empty = false;
                    for (0..num_splits) |sp_idx| {
                        const sp: u32 = @intCast(sp_idx);
                        const sp_off = sp * chunk;
                        const sp_lo = kv_lo + @min(sp_off, total_kv);
                        const sp_hi = kv_lo + @min(sp_off + chunk, total_kv);
                        try std.testing.expectEqual(prev_end, sp_lo);
                        if (sp_lo >= sp_hi) {
                            saw_empty = true;
                        } else {
                            try std.testing.expect(!saw_empty);
                            covered += sp_hi - sp_lo;
                        }
                        prev_end = sp_hi;
                    }
                    try std.testing.expectEqual(total_kv, covered);
                    try std.testing.expectEqual(kv_hi, prev_end);
                }
            }
        }
    }
}

test "2d shortconv prefill and hist update match sequential shortconv bit-for-bit" {
    const a = std.testing.allocator;
    const c_dim: usize = 256;
    const row_cases = [_]usize{ 1, 2, 3, 4, 5, 15, 16, 17, 64, 65, 129 };
    var rng: u32 = 0x9E3779B9;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    var w: [c_dim * 4]f32 = undefined;
    for (0..w.len) |i| w[i] = nextF32(&rng);
    for (row_cases) |rows| {
        const x = try a.alloc(f32, rows * c_dim);
        defer a.free(x);
        const dyn = try a.alloc(f32, rows * 32);
        defer a.free(dyn);
        const p_in = try a.alloc(f32, rows * c_dim);
        defer a.free(p_in);
        const out_seq = try a.alloc(f32, rows * c_dim);
        defer a.free(out_seq);
        const out_par = try a.alloc(f32, rows * c_dim);
        defer a.free(out_par);
        const blk_seq = try a.alloc(f32, rows * 4 * c_dim);
        defer a.free(blk_seq);
        const blk_par = try a.alloc(f32, rows * 4 * c_dim);
        defer a.free(blk_par);
        for (0..x.len) |i| x[i] = nextF32(&rng);
        for (0..dyn.len) |i| dyn[i] = nextF32(&rng);
        for (0..p_in.len) |i| p_in[i] = nextF32(&rng);
        var init_hist: [3 * c_dim]f32 = undefined;
        for (0..init_hist.len) |i| init_hist[i] = nextF32(&rng);
        // Verify both static and dynamic ShortConv + hist update bit-for-bit.
        inline for (.{ false, true }) |is_dyn| {
            var hist_seq = init_hist;
            var hist_par = init_hist;
            const div_c: f32 = if (is_dyn) CONV_DYN_DIV_F32 else CONV_STATIC_DIV_F32;
            for (0..c_dim) |c| {
                const w0 = w[c * 4 + 0];
                const w1 = w[c * 4 + 1];
                const w2 = w[c * 4 + 2];
                const w3 = w[c * 4 + 3];
                var h0 = hist_seq[c];
                var h1 = hist_seq[c_dim + c];
                var h2 = hist_seq[2 * c_dim + c];
                const head_off = (c >> 7) << 2;
                for (0..rows) |r| {
                    const cur = x[r * c_dim + c];
                    var acc = @mulAdd(f32, w3, cur, cur);
                    acc = @mulAdd(f32, w2, h2, acc);
                    acc = @mulAdd(f32, w1, h1, acc);
                    acc = @mulAdd(f32, w0, h0, acc);
                    if (is_dyn) {
                        const dbase = r * 32 + head_off;
                        acc = @mulAdd(f32, dyn[dbase + 0], cur, acc);
                        acc = @mulAdd(f32, dyn[dbase + 1], h2, acc);
                        acc = @mulAdd(f32, dyn[dbase + 2], h1, acc);
                        acc = @mulAdd(f32, dyn[dbase + 3], h0, acc);
                    }
                    out_seq[r * c_dim + c] = acc * div_c;
                    h0 = h1;
                    h1 = h2;
                    h2 = cur;
                }
                hist_seq[c] = h0;
                hist_seq[c_dim + c] = h1;
                hist_seq[2 * c_dim + c] = h2;
            }
            // Simulate 2D grid=(ceilDiv(C, 128), ceilDiv(rows, 32), 1), local=(32, 4, 1) reading hist_par read-only.
            const gx = ceilDiv(@intCast(c_dim), SHORT_CONV_PREFILL_TILE_C);
            const gy = ceilDiv(@intCast(rows), SHORT_CONV_PREFILL_TILE_R);
            for (0..gy) |wg_y| {
                for (0..gx) |wg_x| {
                    for (0..4) |ly| {
                        for (0..SHORT_CONV_PREFILL_TILE_C / 4) |lx| {
                            const c0 = wg_x * SHORT_CONV_PREFILL_TILE_C + lx * 4;
                            const r_base = wg_y * SHORT_CONV_PREFILL_TILE_R + ly * 8;
                            if (c0 >= c_dim or r_base >= rows) continue;
                            const r_end = @min(r_base + 8, rows);
                            const rem = @min(@as(usize, 4), c_dim - c0);
                            const head_off = (c0 >> 7) << 2;
                            for (0..rem) |j| {
                                const c = c0 + j;
                                const w0 = w[c * 4 + 0];
                                const w1 = w[c * 4 + 1];
                                const w2 = w[c * 4 + 2];
                                const w3 = w[c * 4 + 3];
                                var h0 = if (r_base == 0) hist_par[c] else x[(r_base - 3) * c_dim + c];
                                var h1 = if (r_base == 0) hist_par[c_dim + c] else x[(r_base - 2) * c_dim + c];
                                var h2 = if (r_base == 0) hist_par[2 * c_dim + c] else x[(r_base - 1) * c_dim + c];
                                for (r_base..r_end) |r| {
                                    const cur = x[r * c_dim + c];
                                    var acc = @mulAdd(f32, w3, cur, cur);
                                    acc = @mulAdd(f32, w2, h2, acc);
                                    acc = @mulAdd(f32, w1, h1, acc);
                                    acc = @mulAdd(f32, w0, h0, acc);
                                    if (is_dyn) {
                                        const dbase = r * 32 + head_off;
                                        acc = @mulAdd(f32, dyn[dbase + 0], cur, acc);
                                        acc = @mulAdd(f32, dyn[dbase + 1], h2, acc);
                                        acc = @mulAdd(f32, dyn[dbase + 2], h1, acc);
                                        acc = @mulAdd(f32, dyn[dbase + 3], h0, acc);
                                    }
                                    out_par[r * c_dim + c] = acc * div_c;
                                    h0 = h1;
                                    h1 = h2;
                                    h2 = cur;
                                }
                            }
                        }
                    }
                }
            }
            // Simulate buildInk2ShortConvHistUpdate after barrier.
            for (0..c_dim) |c| {
                const nh0 = if (rows >= 3) x[(rows - 3) * c_dim + c] else if (rows == 2) hist_par[2 * c_dim + c] else hist_par[c_dim + c];
                const nh1 = if (rows >= 3) x[(rows - 2) * c_dim + c] else if (rows == 2) x[c] else hist_par[2 * c_dim + c];
                const nh2 = if (rows >= 3) x[(rows - 1) * c_dim + c] else if (rows == 2) x[c_dim + c] else x[c];
                hist_par[c] = nh0;
                hist_par[c_dim + c] = nh1;
                hist_par[2 * c_dim + c] = nh2;
            }
            for (0..out_seq.len) |i| try std.testing.expectEqual(out_seq[i], out_par[i]);
            for (0..hist_seq.len) |i| try std.testing.expectEqual(hist_seq[i], hist_par[i]);
        }
        // Verify AttnPartialPrefill boundary commit mode bit-for-bit.
        @memset(blk_seq, 0.0);
        @memset(blk_par, 0.0);
        const boundary: usize = 2;
        for (0..c_dim) |c| {
            const w0 = w[c * 4 + 0];
            const w1 = w[c * 4 + 1];
            const w2 = w[c * 4 + 2];
            const w3 = w[c * 4 + 3];
            var h0 = init_hist[c];
            var h1 = init_hist[c_dim + c];
            var h2 = init_hist[2 * c_dim + c];
            for (0..rows) |r| {
                const cur = x[r * c_dim + c];
                var acc = @mulAdd(f32, w3, cur, cur);
                acc = @mulAdd(f32, w2, h2, acc);
                acc = @mulAdd(f32, w1, h1, acc);
                acc = @mulAdd(f32, w0, h0, acc);
                const conv_out = acc * CONV_STATIC_DIV_F32;
                out_seq[r * c_dim + c] = conv_out;
                blk_seq[(r * 4 + (boundary - 1)) * c_dim + c] = p_in[r * c_dim + c];
                h0 = h1;
                h1 = h2;
                h2 = cur;
            }
        }
        const gx = ceilDiv(@intCast(c_dim), SHORT_CONV_PREFILL_TILE_C);
        const gy = ceilDiv(@intCast(rows), SHORT_CONV_PREFILL_TILE_R);
        for (0..gy) |wg_y| {
            for (0..gx) |wg_x| {
                for (0..4) |ly| {
                    for (0..SHORT_CONV_PREFILL_TILE_C / 4) |lx| {
                        const c0 = wg_x * SHORT_CONV_PREFILL_TILE_C + lx * 4;
                        const r_base = wg_y * SHORT_CONV_PREFILL_TILE_R + ly * 8;
                        if (c0 >= c_dim or r_base >= rows) continue;
                        const r_end = @min(r_base + 8, rows);
                        const rem = @min(@as(usize, 4), c_dim - c0);
                        for (0..rem) |j| {
                            const c = c0 + j;
                            const w0 = w[c * 4 + 0];
                            const w1 = w[c * 4 + 1];
                            const w2 = w[c * 4 + 2];
                            const w3 = w[c * 4 + 3];
                            var h0 = if (r_base == 0) init_hist[c] else x[(r_base - 3) * c_dim + c];
                            var h1 = if (r_base == 0) init_hist[c_dim + c] else x[(r_base - 2) * c_dim + c];
                            var h2 = if (r_base == 0) init_hist[2 * c_dim + c] else x[(r_base - 1) * c_dim + c];
                            for (r_base..r_end) |r| {
                                const cur = x[r * c_dim + c];
                                var acc = @mulAdd(f32, w3, cur, cur);
                                acc = @mulAdd(f32, w2, h2, acc);
                                acc = @mulAdd(f32, w1, h1, acc);
                                acc = @mulAdd(f32, w0, h0, acc);
                                const conv_out = acc * CONV_STATIC_DIV_F32;
                                out_par[r * c_dim + c] = conv_out;
                                blk_par[(r * 4 + (boundary - 1)) * c_dim + c] = p_in[r * c_dim + c];
                                h0 = h1;
                                h1 = h2;
                                h2 = cur;
                            }
                        }
                    }
                }
            }
        }
        for (0..out_seq.len) |i| try std.testing.expectEqual(out_seq[i], out_par[i]);
        for (0..blk_seq.len) |i| try std.testing.expectEqual(blk_seq[i], blk_par[i]);
    }
}
