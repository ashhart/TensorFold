//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_RES_NORM_F16 = module_owner.ATTN_RES_NORM_F16;
const EPS_F32 = module_owner.EPS_F32;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
test "wave23 128-bit attn res fast path and scalar fallback parity" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5723_A77E;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const dot4 = struct {
        fn f(x: [4]f32, y: [4]f32) f32 {
            return (x[0] * y[0] + x[1] * y[1]) + (x[2] * y[2] + x[3] * y[3]);
        }
    }.f;
    const h_cases = [_]usize{ 13, 64, HIDDEN_SIZE, 4096 };
    const q_cases = [_]usize{ 1, 3 };
    const b_cases = [_]usize{ 1, 2, 3, 4 };
    const rows: usize = 3;
    var saw_fast = false;
    var saw_scalar = false;
    var saw_unaligned_nw = false;
    for (h_cases) |h_dim| {
        const blocks = try a.alloc(f32, rows * 4 * h_dim);
        defer a.free(blocks);
        const partial = try a.alloc(f32, rows * h_dim);
        defer a.free(partial);
        for (0..blocks.len) |i| blocks[i] = nextF32(&rng) * 1.5;
        for (0..partial.len) |i| partial[i] = nextF32(&rng) * 1.5;
        for (q_cases) |n_queries| {
            const queries = try a.alloc(f32, n_queries * h_dim);
            defer a.free(queries);
            const norm_w = try a.alloc(f32, n_queries * (h_dim + 1));
            defer a.free(norm_w);
            for (0..queries.len) |i| queries[i] = nextF32(&rng);
            for (0..norm_w.len) |i| norm_w[i] = 0.5 + nextF32(&rng) * 1.25;
            const out_raw = try a.alloc(f32, n_queries * rows * h_dim);
            defer a.free(out_raw);
            const out_norm_f32 = try a.alloc(f32, n_queries * rows * h_dim);
            defer a.free(out_norm_f32);
            const out_norm_f16 = try a.alloc(u16, n_queries * rows * h_dim);
            defer a.free(out_norm_f16);
            const ref_raw = try a.alloc(f64, n_queries * rows * h_dim);
            defer a.free(ref_raw);
            const ref_norm = try a.alloc(f64, n_queries * rows * h_dim);
            defer a.free(ref_norm);
            const nw_stride_cases = if (h_dim == 64 and n_queries == 3)
                [_]usize{ h_dim, h_dim + 1 }
            else
                [_]usize{ if (n_queries == 1) 0 else h_dim, 0 };
            for (nw_stride_cases, 0..) |norm_w_stride, nwi| {
                if (nwi == 1 and !(h_dim == 64 and n_queries == 3)) continue;
                if ((norm_w_stride & 3) != 0) saw_unaligned_nw = true;
                for (b_cases) |n_blocks| {
                    const n_sources = n_blocks + 1;
                    // Compute exact F64 reference for apply_norm = 0, 1, 2.
                    for (0..n_queries) |q_idx| {
                        for (0..rows) |row| {
                            var inv_ref: [8]f64 = undefined;
                            var logit_ref: [8]f64 = undefined;
                            const inv_sqrt_h64: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(h_dim)));
                            for (0..n_sources) |s| {
                                const src = if (s < n_blocks)
                                    blocks[(row * 4 + s) * h_dim .. (row * 4 + s + 1) * h_dim]
                                else
                                    partial[row * h_dim .. (row + 1) * h_dim];
                                var sq64: f64 = 0.0;
                                var dq64: f64 = 0.0;
                                for (0..h_dim) |d| {
                                    const xv: f64 = @floatCast(src[d]);
                                    const qv: f64 = @floatCast(queries[q_idx * h_dim + d]);
                                    sq64 += xv * xv;
                                    dq64 += qv * xv;
                                }
                                inv_ref[s] = 1.0 / @sqrt(sq64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, EPS_F32));
                                logit_ref[s] = (dq64 * inv_ref[s]) * inv_sqrt_h64;
                            }
                            var max_l = logit_ref[0];
                            for (1..n_sources) |s| max_l = @max(max_l, logit_ref[s]);
                            var coeff_ref: [8]f64 = undefined;
                            var sum_e: f64 = 0.0;
                            for (0..n_sources) |s| {
                                coeff_ref[s] = @exp(logit_ref[s] - max_l);
                                sum_e += coeff_ref[s];
                            }
                            for (0..n_sources) |s| coeff_ref[s] = (coeff_ref[s] / sum_e) * inv_ref[s];
                            const out_row_idx = q_idx * rows + row;
                            var sq_y64: f64 = 0.0;
                            for (0..h_dim) |d| {
                                var y64: f64 = 0.0;
                                for (0..n_sources) |sm| {
                                    const src = if (sm < n_blocks)
                                        blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim]
                                    else
                                        partial[row * h_dim .. (row + 1) * h_dim];
                                    y64 += coeff_ref[sm] * @as(f64, @floatCast(src[d]));
                                }
                                ref_raw[out_row_idx * h_dim + d] = y64;
                                sq_y64 += y64 * y64;
                            }
                            const inv_y64: f64 = 1.0 / @sqrt(sq_y64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, EPS_F32));
                            for (0..h_dim) |d| {
                                const nw: f64 = @floatCast(norm_w[q_idx * norm_w_stride + d]);
                                ref_norm[out_row_idx * h_dim + d] = (ref_raw[out_row_idx * h_dim + d] * inv_y64) * nw;
                            }
                        }
                    }
                    // Simulate buildInk2AttnRes across apply_norm = 0, 1, 2.
                    for ([_]u32{ 0, 1, ATTN_RES_NORM_F16 }) |apply_norm| {
                        const do_norm = apply_norm != 0;
                        const out_f16 = apply_norm == ATTN_RES_NORM_F16;
                        const fast_v4 = ((h_dim & 3) == 0) and (h_dim <= 3 * 4 * VEC_WG_SIZE) and ((apply_norm == 0) or ((norm_w_stride & 3) == 0));
                        if (fast_v4) saw_fast = true else saw_scalar = true;
                        if (apply_norm == 0) @memset(out_raw, std.math.nan(f32));
                        if (apply_norm == 1) @memset(out_norm_f32, std.math.nan(f32));
                        if (out_f16) @memset(out_norm_f16, 0xBEEF);
                        const h_f32: f32 = @floatFromInt(h_dim);
                        const inv_sqrt_h: f32 = 1.0 / @sqrt(h_f32);
                        for (0..n_queries) |q_idx| {
                            for (0..rows) |row| {
                                const out_row_idx = q_idx * rows + row;
                                var reg_v4: [VEC_WG_SIZE][3][4]f32 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                                var q_loads: usize = 0;
                                if (fast_v4) {
                                    try std.testing.expectEqual(@as(usize, 0), (q_idx * h_dim * 4) & 15);
                                    for (0..VEC_WG_SIZE) |lid| {
                                        for (0..3) |ki| {
                                            const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                            if (dk < h_dim) {
                                                try std.testing.expectEqual(@as(usize, 0), ((q_idx * h_dim + dk) * 4) & 15);
                                                for (0..4) |ci| reg_v4[lid][ki][ci] = queries[q_idx * h_dim + dk + ci];
                                                q_loads += 1;
                                            }
                                        }
                                    }
                                    try std.testing.expectEqual(h_dim / 4, q_loads);
                                }
                                var shared_inv: [8]f32 = undefined;
                                var shared_logit: [8]f32 = undefined;
                                for (0..n_sources) |s| {
                                    const src = if (s < n_blocks)
                                        blocks[(row * 4 + s) * h_dim .. (row * 4 + s + 1) * h_dim]
                                    else
                                        partial[row * h_dim .. (row + 1) * h_dim];
                                    var sq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                                    var dq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                                    if (fast_v4) {
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    try std.testing.expectEqual(@as(usize, 0), ((row * h_dim + dk) * 4) & 15);
                                                    const xv = [4]f32{ src[dk], src[dk + 1], src[dk + 2], src[dk + 3] };
                                                    sq_t[lid] += dot4(xv, xv);
                                                    dq_t[lid] += dot4(reg_v4[lid][ki], xv);
                                                }
                                            }
                                        }
                                    } else {
                                        for (0..VEC_WG_SIZE) |lid| {
                                            var d1 = lid;
                                            while (d1 < h_dim) : (d1 += VEC_WG_SIZE) {
                                                const xv = src[d1];
                                                const qv = queries[q_idx * h_dim + d1];
                                                sq_t[lid] = @mulAdd(f32, xv, xv, sq_t[lid]);
                                                dq_t[lid] = @mulAdd(f32, qv, xv, dq_t[lid]);
                                            }
                                        }
                                    }
                                    var tot_sq: f32 = 0.0;
                                    var tot_dq: f32 = 0.0;
                                    for (0..8) |wg| {
                                        var sg_sq: f32 = 0.0;
                                        var sg_dq: f32 = 0.0;
                                        for (0..32) |l| {
                                            sg_sq += sq_t[wg * 32 + l];
                                            sg_dq += dq_t[wg * 32 + l];
                                        }
                                        tot_sq += sg_sq;
                                        tot_dq += sg_dq;
                                    }
                                    const inv_rms: f32 = 1.0 / @sqrt(tot_sq / h_f32 + EPS_F32);
                                    shared_inv[s] = inv_rms;
                                    shared_logit[s] = (tot_dq * inv_rms) * inv_sqrt_h;
                                }
                                var max_l = shared_logit[0];
                                for (1..n_sources) |s| max_l = @max(max_l, shared_logit[s]);
                                var shared_coeff: [8]f32 = undefined;
                                var sum_e: f32 = 0.0;
                                for (0..n_sources) |s| {
                                    shared_coeff[s] = @exp(shared_logit[s] - max_l);
                                    sum_e += shared_coeff[s];
                                }
                                const inv_sum = 1.0 / sum_e;
                                for (0..n_sources) |s| shared_coeff[s] = (shared_coeff[s] * inv_sum) * shared_inv[s];
                                if (fast_v4) {
                                    reg_v4 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                                    for (0..n_sources) |sm| {
                                        const src = if (sm < n_blocks)
                                            blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim]
                                        else
                                            partial[row * h_dim .. (row + 1) * h_dim];
                                        const coeff = shared_coeff[sm];
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    for (0..4) |ci| {
                                                        reg_v4[lid][ki][ci] = @mulAdd(f32, coeff, src[dk + ci], reg_v4[lid][ki][ci]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (do_norm) {
                                        var sq_y_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    sq_y_t[lid] += dot4(reg_v4[lid][ki], reg_v4[lid][ki]);
                                                }
                                            }
                                        }
                                        var tot_sq_y: f32 = 0.0;
                                        for (0..8) |wg| {
                                            var sg_s: f32 = 0.0;
                                            for (0..32) |l| sg_s += sq_y_t[wg * 32 + l];
                                            tot_sq_y += sg_s;
                                        }
                                        const inv_y: f32 = 1.0 / @sqrt(tot_sq_y / h_f32 + EPS_F32);
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    try std.testing.expectEqual(@as(usize, 0), ((q_idx * norm_w_stride + dk) * 4) & 15);
                                                    for (0..4) |ci| {
                                                        const nw = norm_w[q_idx * norm_w_stride + dk + ci];
                                                        const normed = (reg_v4[lid][ki][ci] * inv_y) * nw;
                                                        if (out_f16) {
                                                            try std.testing.expectEqual(@as(usize, 0), ((out_row_idx * h_dim + dk) * 2) & 7);
                                                            out_norm_f16[out_row_idx * h_dim + dk + ci] = @bitCast(@as(f16, @floatCast(normed)));
                                                        } else {
                                                            try std.testing.expectEqual(@as(usize, 0), ((out_row_idx * h_dim + dk) * 4) & 15);
                                                            out_norm_f32[out_row_idx * h_dim + dk + ci] = normed;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    try std.testing.expectEqual(@as(usize, 0), ((out_row_idx * h_dim + dk) * 4) & 15);
                                                    for (0..4) |ci| out_raw[out_row_idx * h_dim + dk + ci] = reg_v4[lid][ki][ci];
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    var sq_y_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                                    for (0..VEC_WG_SIZE) |lid| {
                                        var d2 = lid;
                                        while (d2 < h_dim) : (d2 += VEC_WG_SIZE) {
                                            var y_val: f32 = 0.0;
                                            for (0..n_sources) |sm| {
                                                const src = if (sm < n_blocks)
                                                    blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim]
                                                else
                                                    partial[row * h_dim .. (row + 1) * h_dim];
                                                y_val = @mulAdd(f32, shared_coeff[sm], src[d2], y_val);
                                            }
                                            if (apply_norm == 0) {
                                                out_raw[out_row_idx * h_dim + d2] = y_val;
                                            } else if (apply_norm == 1) {
                                                out_norm_f32[out_row_idx * h_dim + d2] = y_val;
                                            }
                                            sq_y_t[lid] = @mulAdd(f32, y_val, y_val, sq_y_t[lid]);
                                        }
                                    }
                                    if (do_norm) {
                                        var tot_sq_y: f32 = 0.0;
                                        for (0..8) |wg| {
                                            var sg_s: f32 = 0.0;
                                            for (0..32) |l| sg_s += sq_y_t[wg * 32 + l];
                                            tot_sq_y += sg_s;
                                        }
                                        const inv_y: f32 = 1.0 / @sqrt(tot_sq_y / h_f32 + EPS_F32);
                                        for (0..VEC_WG_SIZE) |lid| {
                                            var dn = lid;
                                            while (dn < h_dim) : (dn += VEC_WG_SIZE) {
                                                const nw = norm_w[q_idx * norm_w_stride + dn];
                                                if (out_f16) {
                                                    var y_val: f32 = 0.0;
                                                    for (0..n_sources) |sm| {
                                                        const src = if (sm < n_blocks)
                                                            blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim]
                                                        else
                                                            partial[row * h_dim .. (row + 1) * h_dim];
                                                        y_val = @mulAdd(f32, shared_coeff[sm], src[dn], y_val);
                                                    }
                                                    out_norm_f16[out_row_idx * h_dim + dn] = @bitCast(@as(f16, @floatCast((y_val * inv_y) * nw)));
                                                } else {
                                                    const yv = out_norm_f32[out_row_idx * h_dim + dn];
                                                    out_norm_f32[out_row_idx * h_dim + dn] = (yv * inv_y) * nw;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Verify apply_norm = 0, 1 against F64 reference and apply_norm = 2 bit-for-bit against apply_norm = 1.
                    for (0..n_queries * rows * h_dim) |i| {
                        try std.testing.expect(!std.math.isNan(out_raw[i]));
                        try std.testing.expect(!std.math.isNan(out_norm_f32[i]));
                        const r0: f32 = @floatCast(ref_raw[i]);
                        const r1: f32 = @floatCast(ref_norm[i]);
                        try std.testing.expect(@abs(out_raw[i] - r0) <= @max(@abs(r0) * 1e-4, 2e-5));
                        try std.testing.expect(@abs(out_norm_f32[i] - r1) <= @max(@abs(r1) * 1e-4, 2e-5));
                        const expected_h: u16 = @bitCast(@as(f16, @floatCast(out_norm_f32[i])));
                        try std.testing.expectEqual(expected_h, out_norm_f16[i]);
                    }
                }
            }
        }
    }
    try std.testing.expect(saw_fast);
    try std.testing.expect(saw_scalar);
    try std.testing.expect(saw_unaligned_nw);
}
