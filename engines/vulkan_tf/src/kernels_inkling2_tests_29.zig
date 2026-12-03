//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const CONV_DYN_DIV_F32 = module_owner.CONV_DYN_DIV_F32;
const CONV_STATIC_DIV_F32 = module_owner.CONV_STATIC_DIV_F32;
const EPS_F32 = module_owner.EPS_F32;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const SHORT_CONV_PREFILL_TILE_C = module_owner.SHORT_CONV_PREFILL_TILE_C;
const SHORT_CONV_PREFILL_TILE_R = module_owner.SHORT_CONV_PREFILL_TILE_R;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const ceilDiv = module_owner.ceilDiv;
test "wave22 128-bit 8-row shortconv prefill kernels 0-ulp parity" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5722_C0FF;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    try std.testing.expectEqual(@as(u32, 128), SHORT_CONV_PREFILL_TILE_C);
    try std.testing.expectEqual(@as(u32, 32), SHORT_CONV_PREFILL_TILE_R);
    const c_cases = [_]usize{ 13, 64, 1024, HIDDEN_SIZE };
    const row_cases = [_]usize{ 1, 2, 3, 7, 8, 9, 31, 32, 33, 64, 65 };
    var saw_v4 = false;
    var saw_scalar = false;
    for (c_cases) |c_dim| {
        const w = try a.alloc(f32, c_dim * 4);
        defer a.free(w);
        for (0..w.len) |i| w[i] = nextF32(&rng);
        const init_hist = try a.alloc(f32, 3 * c_dim);
        defer a.free(init_hist);
        for (0..init_hist.len) |i| init_hist[i] = nextF32(&rng);
        for (row_cases) |rows| {
            const x = try a.alloc(f32, rows * c_dim);
            defer a.free(x);
            const dyn = try a.alloc(f32, rows * 32);
            defer a.free(dyn);
            const p_in = try a.alloc(f32, rows * c_dim);
            defer a.free(p_in);
            const out_ref = try a.alloc(f32, rows * c_dim);
            defer a.free(out_ref);
            const out_par = try a.alloc(f32, rows * c_dim);
            defer a.free(out_par);
            const blk_ref = try a.alloc(f32, rows * 4 * c_dim);
            defer a.free(blk_ref);
            const blk_par = try a.alloc(f32, rows * 4 * c_dim);
            defer a.free(blk_par);
            for (0..x.len) |i| x[i] = nextF32(&rng);
            for (0..dyn.len) |i| dyn[i] = nextF32(&rng);
            for (0..p_in.len) |i| p_in[i] = nextF32(&rng);
            const gx = ceilDiv(@intCast(c_dim), SHORT_CONV_PREFILL_TILE_C);
            const gy = ceilDiv(@intCast(rows), SHORT_CONV_PREFILL_TILE_R);
            // 1. ShortConvPrefill: static (all c_dim) and dynamic (c_dim <= 1024 -> 8 heads x 128).
            const dyn_modes = if (c_dim <= 1024) [_]bool{ false, true } else [_]bool{ false, false };
            for (dyn_modes, 0..) |is_dyn, mi| {
                if (mi == 1 and !is_dyn) continue;
                const div_c: f32 = if (is_dyn) CONV_DYN_DIV_F32 else CONV_STATIC_DIV_F32;
                @memset(out_par, std.math.nan(f32));
                for (0..c_dim) |c| {
                    var h0 = init_hist[c];
                    var h1 = init_hist[c_dim + c];
                    var h2 = init_hist[2 * c_dim + c];
                    const head_off = (c >> 7) << 2;
                    for (0..rows) |r| {
                        const cur = x[r * c_dim + c];
                        var acc = @mulAdd(f32, w[c * 4 + 3], cur, cur);
                        acc = @mulAdd(f32, w[c * 4 + 2], h2, acc);
                        acc = @mulAdd(f32, w[c * 4 + 1], h1, acc);
                        acc = @mulAdd(f32, w[c * 4 + 0], h0, acc);
                        if (is_dyn) {
                            const db = r * 32 + head_off;
                            acc = @mulAdd(f32, dyn[db + 0], cur, acc);
                            acc = @mulAdd(f32, dyn[db + 1], h2, acc);
                            acc = @mulAdd(f32, dyn[db + 2], h1, acc);
                            acc = @mulAdd(f32, dyn[db + 3], h0, acc);
                        }
                        out_ref[r * c_dim + c] = acc * div_c;
                        h0 = h1;
                        h1 = h2;
                        h2 = cur;
                    }
                }
                for (0..gy) |wg_y| {
                    for (0..gx) |wg_x| {
                        for (0..4) |ly| {
                            for (0..SHORT_CONV_PREFILL_TILE_C / 4) |lx| {
                                const c0 = wg_x * SHORT_CONV_PREFILL_TILE_C + lx * 4;
                                const r_base = wg_y * SHORT_CONV_PREFILL_TILE_R + ly * 8;
                                if (c0 >= c_dim or r_base >= rows) continue;
                                const r_end = @min(r_base + 8, rows);
                                const head_off = (c0 >> 7) << 2;
                                const vec4_ok = ((c_dim & 3) == 0) and (c0 + 4 <= c_dim);
                                if (vec4_ok) {
                                    saw_v4 = true;
                                    try std.testing.expectEqual(@as(usize, 0), (c0 * 4) & 15);
                                    var wt0: [4]f32 = undefined;
                                    var wt1: [4]f32 = undefined;
                                    var wt2: [4]f32 = undefined;
                                    var wt3: [4]f32 = undefined;
                                    var h0: [4]f32 = undefined;
                                    var h1: [4]f32 = undefined;
                                    var h2: [4]f32 = undefined;
                                    for (0..4) |ci| {
                                        wt0[ci] = w[(c0 + ci) * 4 + 0];
                                        wt1[ci] = w[(c0 + ci) * 4 + 1];
                                        wt2[ci] = w[(c0 + ci) * 4 + 2];
                                        wt3[ci] = w[(c0 + ci) * 4 + 3];
                                        h0[ci] = if (r_base == 0) init_hist[c0 + ci] else x[(r_base - 3) * c_dim + c0 + ci];
                                        h1[ci] = if (r_base == 0) init_hist[c_dim + c0 + ci] else x[(r_base - 2) * c_dim + c0 + ci];
                                        h2[ci] = if (r_base == 0) init_hist[2 * c_dim + c0 + ci] else x[(r_base - 1) * c_dim + c0 + ci];
                                    }
                                    for (r_base..r_end) |r| {
                                        const row_off = r * c_dim + c0;
                                        try std.testing.expectEqual(@as(usize, 0), (row_off * 4) & 15);
                                        var cur: [4]f32 = undefined;
                                        var acc: [4]f32 = undefined;
                                        for (0..4) |ci| {
                                            cur[ci] = x[row_off + ci];
                                            var v = @mulAdd(f32, wt3[ci], cur[ci], cur[ci]);
                                            v = @mulAdd(f32, wt2[ci], h2[ci], v);
                                            v = @mulAdd(f32, wt1[ci], h1[ci], v);
                                            v = @mulAdd(f32, wt0[ci], h0[ci], v);
                                            if (is_dyn) {
                                                const db = r * 32 + head_off;
                                                v = @mulAdd(f32, dyn[db + 0], cur[ci], v);
                                                v = @mulAdd(f32, dyn[db + 1], h2[ci], v);
                                                v = @mulAdd(f32, dyn[db + 2], h1[ci], v);
                                                v = @mulAdd(f32, dyn[db + 3], h0[ci], v);
                                            }
                                            acc[ci] = v;
                                            out_par[row_off + ci] = acc[ci] * div_c;
                                        }
                                        h0 = h1;
                                        h1 = h2;
                                        h2 = cur;
                                    }
                                } else {
                                    saw_scalar = true;
                                    const rem = @min(@as(usize, 4), c_dim - c0);
                                    for (0..rem) |j| {
                                        const c = c0 + j;
                                        var h0 = if (r_base == 0) init_hist[c] else x[(r_base - 3) * c_dim + c];
                                        var h1 = if (r_base == 0) init_hist[c_dim + c] else x[(r_base - 2) * c_dim + c];
                                        var h2 = if (r_base == 0) init_hist[2 * c_dim + c] else x[(r_base - 1) * c_dim + c];
                                        for (r_base..r_end) |r| {
                                            const cur = x[r * c_dim + c];
                                            var acc = @mulAdd(f32, w[c * 4 + 3], cur, cur);
                                            acc = @mulAdd(f32, w[c * 4 + 2], h2, acc);
                                            acc = @mulAdd(f32, w[c * 4 + 1], h1, acc);
                                            acc = @mulAdd(f32, w[c * 4 + 0], h0, acc);
                                            if (is_dyn) {
                                                const db = r * 32 + head_off;
                                                acc = @mulAdd(f32, dyn[db + 0], cur, acc);
                                                acc = @mulAdd(f32, dyn[db + 1], h2, acc);
                                                acc = @mulAdd(f32, dyn[db + 2], h1, acc);
                                                acc = @mulAdd(f32, dyn[db + 3], h0, acc);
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
                }
                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(out_ref[i])), @as(u32, @bitCast(out_par[i])));
                }
            }
            // 2. ShortConvAttnPartialPrefill across boundary = 0..4 and ShortConvMlpPartialPrefill (boundary == 0 sum).
            const bnd_cases = if (c_dim <= 64 or rows == 65) [_]usize{ 0, 1, 2, 3, 4 } else [_]usize{ 0, 4, 0, 0, 0 };
            for (bnd_cases, 0..) |boundary, bi| {
                if (bi >= 2 and c_dim > 64 and rows != 65) continue;
                @memset(out_par, std.math.nan(f32));
                @memset(blk_ref, 0.0);
                @memset(blk_par, 0.0);
                for (0..c_dim) |c| {
                    var h0 = init_hist[c];
                    var h1 = init_hist[c_dim + c];
                    var h2 = init_hist[2 * c_dim + c];
                    for (0..rows) |r| {
                        const cur = x[r * c_dim + c];
                        var acc = @mulAdd(f32, w[c * 4 + 3], cur, cur);
                        acc = @mulAdd(f32, w[c * 4 + 2], h2, acc);
                        acc = @mulAdd(f32, w[c * 4 + 1], h1, acc);
                        acc = @mulAdd(f32, w[c * 4 + 0], h0, acc);
                        const conv_out = acc * CONV_STATIC_DIV_F32;
                        const pv = p_in[r * c_dim + c];
                        if (boundary != 0) {
                            out_ref[r * c_dim + c] = conv_out;
                            blk_ref[(r * 4 + (boundary - 1)) * c_dim + c] = pv;
                        } else {
                            out_ref[r * c_dim + c] = pv + conv_out;
                        }
                        h0 = h1;
                        h1 = h2;
                        h2 = cur;
                    }
                }
                for (0..gy) |wg_y| {
                    for (0..gx) |wg_x| {
                        for (0..4) |ly| {
                            for (0..SHORT_CONV_PREFILL_TILE_C / 4) |lx| {
                                const c0 = wg_x * SHORT_CONV_PREFILL_TILE_C + lx * 4;
                                const r_base = wg_y * SHORT_CONV_PREFILL_TILE_R + ly * 8;
                                if (c0 >= c_dim or r_base >= rows) continue;
                                const r_end = @min(r_base + 8, rows);
                                const vec4_ok = ((c_dim & 3) == 0) and (c0 + 4 <= c_dim);
                                if (vec4_ok) {
                                    var wt0: [4]f32 = undefined;
                                    var wt1: [4]f32 = undefined;
                                    var wt2: [4]f32 = undefined;
                                    var wt3: [4]f32 = undefined;
                                    var h0: [4]f32 = undefined;
                                    var h1: [4]f32 = undefined;
                                    var h2: [4]f32 = undefined;
                                    for (0..4) |ci| {
                                        wt0[ci] = w[(c0 + ci) * 4 + 0];
                                        wt1[ci] = w[(c0 + ci) * 4 + 1];
                                        wt2[ci] = w[(c0 + ci) * 4 + 2];
                                        wt3[ci] = w[(c0 + ci) * 4 + 3];
                                        h0[ci] = if (r_base == 0) init_hist[c0 + ci] else x[(r_base - 3) * c_dim + c0 + ci];
                                        h1[ci] = if (r_base == 0) init_hist[c_dim + c0 + ci] else x[(r_base - 2) * c_dim + c0 + ci];
                                        h2[ci] = if (r_base == 0) init_hist[2 * c_dim + c0 + ci] else x[(r_base - 1) * c_dim + c0 + ci];
                                    }
                                    for (r_base..r_end) |r| {
                                        const row_off = r * c_dim + c0;
                                        var cur: [4]f32 = undefined;
                                        for (0..4) |ci| {
                                            cur[ci] = x[row_off + ci];
                                            var v = @mulAdd(f32, wt3[ci], cur[ci], cur[ci]);
                                            v = @mulAdd(f32, wt2[ci], h2[ci], v);
                                            v = @mulAdd(f32, wt1[ci], h1[ci], v);
                                            v = @mulAdd(f32, wt0[ci], h0[ci], v);
                                            const conv_out = v * CONV_STATIC_DIV_F32;
                                            const pv = p_in[row_off + ci];
                                            if (boundary != 0) {
                                                out_par[row_off + ci] = conv_out;
                                                const blk_off = (r * 4 + (boundary - 1)) * c_dim + c0;
                                                try std.testing.expectEqual(@as(usize, 0), (blk_off * 4) & 15);
                                                blk_par[blk_off + ci] = pv;
                                            } else {
                                                out_par[row_off + ci] = pv + conv_out;
                                            }
                                        }
                                        h0 = h1;
                                        h1 = h2;
                                        h2 = cur;
                                    }
                                } else {
                                    const rem = @min(@as(usize, 4), c_dim - c0);
                                    for (0..rem) |j| {
                                        const c = c0 + j;
                                        var h0 = if (r_base == 0) init_hist[c] else x[(r_base - 3) * c_dim + c];
                                        var h1 = if (r_base == 0) init_hist[c_dim + c] else x[(r_base - 2) * c_dim + c];
                                        var h2 = if (r_base == 0) init_hist[2 * c_dim + c] else x[(r_base - 1) * c_dim + c];
                                        for (r_base..r_end) |r| {
                                            const cur = x[r * c_dim + c];
                                            var acc = @mulAdd(f32, w[c * 4 + 3], cur, cur);
                                            acc = @mulAdd(f32, w[c * 4 + 2], h2, acc);
                                            acc = @mulAdd(f32, w[c * 4 + 1], h1, acc);
                                            acc = @mulAdd(f32, w[c * 4 + 0], h0, acc);
                                            const conv_out = acc * CONV_STATIC_DIV_F32;
                                            const pv = p_in[r * c_dim + c];
                                            if (boundary != 0) {
                                                out_par[r * c_dim + c] = conv_out;
                                                blk_par[(r * 4 + (boundary - 1)) * c_dim + c] = pv;
                                            } else {
                                                out_par[r * c_dim + c] = pv + conv_out;
                                            }
                                            h0 = h1;
                                            h1 = h2;
                                            h2 = cur;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(out_ref[i])), @as(u32, @bitCast(out_par[i])));
                }
                for (0..blk_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(blk_ref[i])), @as(u32, @bitCast(blk_par[i])));
                }
            }
        }
    }
    try std.testing.expect(saw_v4);
    try std.testing.expect(saw_scalar);
}

test "wave22 128-bit rms norm f16 in-out parity vs exact f32 reference" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5722_F160;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const h_cases = [_]usize{ 13, 256, HIDDEN_SIZE };
    const row_cases = [_]usize{ 1, 64 };
    const eps: f32 = EPS_F32;
    var saw_vec8 = false;
    var saw_scalar = false;
    for (h_cases) |h_dim| {
        const w = try a.alloc(f32, h_dim);
        defer a.free(w);
        for (0..h_dim) |i| w[i] = 0.5 + nextF32(&rng) * 1.5;
        for (row_cases) |rows| {
            const x_f16 = try a.alloc(f16, rows * h_dim);
            defer a.free(x_f16);
            const out_kern = try a.alloc(u16, rows * h_dim);
            defer a.free(out_kern);
            @memset(out_kern, 0xBEEF);
            for (0..rows) |r| {
                const amp: f32 = if ((r & 1) == 0) 3.0 else 0.15;
                for (0..h_dim) |d| {
                    x_f16[r * h_dim + d] = @floatCast(nextF32(&rng) * amp);
                }
            }
            const is_vec8 = (h_dim & 7) == 0;
            for (0..rows) |row| {
                var sq_lane: [VEC_WG_SIZE]f32 = @splat(0.0);
                if (is_vec8) {
                    saw_vec8 = true;
                    try std.testing.expectEqual(@as(usize, 0), (row * h_dim * 2) & 15);
                    for (0..VEC_WG_SIZE) |lid| {
                        var sq_v2 = [2]f32{ 0.0, 0.0 };
                        var d = lid * 8;
                        while (d < h_dim) : (d += VEC_WG_SIZE * 8) {
                            try std.testing.expectEqual(@as(usize, 0), ((row * h_dim + d) * 2) & 15);
                            for (0..4) |wi| {
                                const x0: f32 = @floatCast(x_f16[row * h_dim + d + wi * 2 + 0]);
                                const x1: f32 = @floatCast(x_f16[row * h_dim + d + wi * 2 + 1]);
                                sq_v2[0] = @mulAdd(f32, x0, x0, sq_v2[0]);
                                sq_v2[1] = @mulAdd(f32, x1, x1, sq_v2[1]);
                            }
                        }
                        sq_lane[lid] = sq_v2[0] + sq_v2[1];
                    }
                } else {
                    saw_scalar = true;
                    for (0..VEC_WG_SIZE) |lid| {
                        var sq: f32 = 0.0;
                        var d = lid;
                        while (d < h_dim) : (d += VEC_WG_SIZE) {
                            const xv: f32 = @floatCast(x_f16[row * h_dim + d]);
                            sq = @mulAdd(f32, xv, xv, sq);
                        }
                        sq_lane[lid] = sq;
                    }
                }
                // Exact 8-wave reduceWave32 butterfly + 8-element shared_sq summation.
                var shared_sq: [8]f32 = undefined;
                for (0..8) |wave| {
                    var wv: [32]f32 = undefined;
                    for (0..32) |l| wv[l] = sq_lane[wave * 32 + l];
                    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
                        var next: [32]f32 = undefined;
                        for (0..32) |l| next[l] = wv[l] + wv[l ^ mask];
                        wv = next;
                    }
                    shared_sq[wave] = wv[0];
                }
                var total_sq = shared_sq[0];
                for (1..8) |wi| total_sq += shared_sq[wi];
                const inv_rms: f32 = 1.0 / @sqrt(total_sq / @as(f32, @floatFromInt(h_dim)) + eps);
                if (is_vec8) {
                    for (0..VEC_WG_SIZE) |lid| {
                        var d = lid * 8;
                        while (d < h_dim) : (d += VEC_WG_SIZE * 8) {
                            try std.testing.expectEqual(@as(usize, 0), (d * 4) & 15);
                            for (0..8) |ci| {
                                const xv: f32 = @floatCast(x_f16[row * h_dim + d + ci]);
                                const yv: f16 = @floatCast((xv * inv_rms) * w[d + ci]);
                                out_kern[row * h_dim + d + ci] = @bitCast(yv);
                            }
                        }
                    }
                } else {
                    for (0..VEC_WG_SIZE) |lid| {
                        var d = lid;
                        while (d < h_dim) : (d += VEC_WG_SIZE) {
                            const xv: f32 = @floatCast(x_f16[row * h_dim + d]);
                            const yv: f16 = @floatCast((xv * inv_rms) * w[d]);
                            out_kern[row * h_dim + d] = @bitCast(yv);
                        }
                    }
                }
                // Compare against exact F64/F32 reference RMSNorm.
                var ref_sq_f64: f64 = 0.0;
                for (0..h_dim) |d| {
                    const xv: f64 = @floatCast(x_f16[row * h_dim + d]);
                    ref_sq_f64 += xv * xv;
                }
                const ref_inv: f64 = 1.0 / @sqrt(ref_sq_f64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, eps));
                for (0..h_dim) |d| {
                    const xv: f64 = @floatCast(x_f16[row * h_dim + d]);
                    const ref_f32: f32 = @floatCast((xv * ref_inv) * @as(f64, w[d]));
                    const ref_h: f16 = @floatCast(ref_f32);
                    const got_h: f16 = @bitCast(out_kern[row * h_dim + d]);
                    const got_f32: f32 = @floatCast(got_h);
                    const ref_hf32: f32 = @floatCast(ref_h);
                    try std.testing.expect(!std.math.isNan(got_f32));
                    const ulp_tol: f32 = @max(@abs(ref_hf32) * 2e-3, 1e-4);
                    try std.testing.expect(@abs(got_f32 - ref_hf32) <= ulp_tol);
                }
            }
        }
    }
    try std.testing.expect(saw_vec8);
    try std.testing.expect(saw_scalar);
}
