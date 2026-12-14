//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_PREFILL_TILE_M = module_owner.ATTN_PREFILL_TILE_M;
const D_REL = module_owner.D_REL;
const EPS_F32 = module_owner.EPS_F32;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const LOOP_MSG_COUNT = module_owner.LOOP_MSG_COUNT;
const REL_EXTENT = module_owner.REL_EXTENT;
const SWA_WINDOW = module_owner.SWA_WINDOW;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
test "8-wave wmma rel_bias tile bounds zero-padding zero bank conflicts and f16 wmma accuracy" {
    const a = std.testing.allocator;
    var rng: u32 = 0x31415926;
    const nextF16 = struct {
        fn f(s: *u32) f16 {
            s.* = s.* *% 1664525 +% 1013904223;
            return @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.75);
        }
    }.f;
    const rel_bias_f16 = try a.alloc(f16, REL_EXTENT * D_REL);
    defer a.free(rel_bias_f16);
    for (0..rel_bias_f16.len) |i| rel_bias_f16[i] = nextF16(&rng);
    var r_tile_f16: [ATTN_PREFILL_TILE_M * D_REL]f16 = undefined;
    for (0..r_tile_f16.len) |i| r_tile_f16[i] = nextF16(&rng);
    const r_stride: usize = 24;
    const rb_kv_stride: usize = 24;
    const pos0_cases = [_]u32{ 0, 1, 15, 16, 31, 32, 992, 1007, 1008, 1020, 1023, 1024, 1025, 2048 };
    const row_cases = [_]u32{ 1, 7, 16, 17, 31, 32, 33, 48, 65 };
    const win_cases = [_]u32{ 0, 64, SWA_WINDOW };
    var max_err: f32 = 0.0;
    for (pos0_cases) |pos0| {
        for (row_cases) |rows| {
            for (win_cases) |window| {
                var q0: u32 = 0;
                while (q0 < rows) : (q0 += ATTN_PREFILL_TILE_M) {
                    const q_count = @min(ATTN_PREFILL_TILE_M, rows - q0);
                    const pos_first = pos0 + q0;
                    const kv_hi_first = pos_first + 1;
                    const kv_lo_min: u32 = if (window > 0 and kv_hi_first > window) kv_hi_first - window else 0;
                    const kv_hi_max = pos_first + q_count;
                    // Phase 1: load R[32, 16] FP16 into shared_r[32 * 24] in 2 iters with zero-padding for qr >= q_count.
                    var shared_r: [ATTN_PREFILL_TILE_M * r_stride]f16 = @splat(std.math.nan(f16));
                    for (0..256) |tid| {
                        const ld_row0 = tid >> 4;
                        const rc = tid & 15;
                        for (0..2) |rs| {
                            const qr = ld_row0 + (rs << 4);
                            shared_r[qr * r_stride + rc] = if (qr < q_count) r_tile_f16[qr * D_REL + rc] else 0.0;
                        }
                    }
                    var k0: u32 = kv_lo_min;
                    while (k0 < kv_hi_max) : (k0 += 32) {
                        const tile_end = @min(k0 + 32, kv_hi_max);
                        const tile_len = tile_end - k0;
                        const max_k_pos = tile_end - 1;
                        const d_lo: u32 = if (pos_first > max_k_pos) (pos_first - max_k_pos) else 0;
                        const d_hi: u32 = (kv_hi_max - 1) - k0;
                        const tile_has_rel = d_lo < REL_EXTENT;
                        // Poison shared_kv and shared_tmp with NaN to ensure rb_r_idx >= n_dist zero-padding is complete.
                        var shared_kv: [32 * 136]f16 = @splat(std.math.nan(f16));
                        var shared_tmp: [2048]f32 = @splat(std.math.nan(f32));
                        if (tile_has_rel) {
                            const d_end = @min(d_hi + 1, REL_EXTENT);
                            try std.testing.expect(d_end > d_lo);
                            const n_dist = d_end - d_lo;
                            try std.testing.expect(n_dist >= 1 and n_dist <= 63);
                            var cov: [64 * rb_kv_stride]u8 = @splat(0);
                            for (0..256) |tid_u| {
                                const tid: u32 = @intCast(tid_u);
                                if (tid < 128) {
                                    const r_idx = tid >> 1;
                                    const half = tid & 1;
                                    const rb_col = half << 3;
                                    const lds_off = r_idx * rb_kv_stride + rb_col;
                                    try std.testing.expect(lds_off + 7 < 64 * rb_kv_stride);
                                    for (0..8) |ci| {
                                        shared_kv[lds_off + ci] = if (r_idx < n_dist) rel_bias_f16[(d_lo + r_idx) * D_REL + rb_col + ci] else 0.0;
                                        cov[lds_off + ci] += 1;
                                    }
                                }
                            }
                            for (0..64) |ri| {
                                for (0..D_REL) |ci| try std.testing.expectEqual(@as(u8, 1), cov[ri * rb_kv_stride + ci]);
                            }
                            // 8 parallel 16x16x16 FP16->F32 WMMA ops (qm_rb = ly >> 2, bn_rb = ly & 3) writing M[32, 64] into shared_tmp.
                            for (0..8) |ly| {
                                const qm_rb = ly >> 2;
                                const bn_rb = ly & 3;
                                for (0..16) |lr| {
                                    for (0..16) |n| {
                                        var acc: f32 = 0.0;
                                        for (0..16) |k| {
                                            const a_v: f32 = @floatCast(shared_r[(qm_rb * 16 + lr) * r_stride + k]);
                                            const b_v: f32 = @floatCast(shared_kv[(bn_rb * 16 + n) * rb_kv_stride + k]);
                                            acc = @mulAdd(f32, a_v, b_v, acc);
                                        }
                                        shared_tmp[(qm_rb * 16 + lr) * 64 + bn_rb * 16 + n] = acc;
                                    }
                                }
                            }
                        }
                        // Verify Step 3 single LDS load matches exact scalar dot (< 5e-4) with zero bank conflicts.
                        for (0..ATTN_PREFILL_TILE_M) |qr_u| {
                            const qr: u32 = @intCast(qr_u);
                            const pos_q = pos_first + qr;
                            const kv_hi_q = pos_q + 1;
                            const kv_lo_q: u32 = if (window > 0 and kv_hi_q > window) kv_hi_q - window else 0;
                            var bank_mask: u32 = 0;
                            var active_rel_lanes: u32 = 0;
                            for (0..32) |lx_u| {
                                const lx: u32 = @intCast(lx_u);
                                const kp_c = k0 + lx;
                                const valid = (qr < q_count) and (lx < tile_len) and (kp_c <= pos_q) and (kp_c >= kv_lo_q);
                                var ref_dot: f32 = 0.0;
                                if (valid) {
                                    const dist = pos_q - kp_c;
                                    if (dist < REL_EXTENT) {
                                        for (0..D_REL) |c| {
                                            const rv: f32 = @floatCast(r_tile_f16[qr * D_REL + c]);
                                            const bv: f32 = @floatCast(rel_bias_f16[dist * D_REL + c]);
                                            ref_dot = @mulAdd(f32, rv, bv, ref_dot);
                                        }
                                    }
                                }
                                var wmma_dot: f32 = 0.0;
                                if (valid and tile_has_rel) {
                                    const dist = pos_q - kp_c;
                                    if (dist < REL_EXTENT) {
                                        try std.testing.expect(dist >= d_lo and dist <= d_hi);
                                        const lds_idx = qr * 64 + (dist - d_lo);
                                        try std.testing.expect(lds_idx < 2048);
                                        const bank: u5 = @intCast(lds_idx & 31);
                                        bank_mask |= (@as(u32, 1) << bank);
                                        active_rel_lanes += 1;
                                        wmma_dot = shared_tmp[lds_idx];
                                    }
                                }
                                try std.testing.expect(!std.math.isNan(wmma_dot));
                                const err = @abs(ref_dot - wmma_dot);
                                if (err > max_err) max_err = err;
                                try std.testing.expect(err < 5e-4);
                            }
                            if (active_rel_lanes > 0) {
                                try std.testing.expectEqual(active_rel_lanes, @popCount(bank_mask));
                            }
                        }
                    }
                }
            }
        }
    }
    try std.testing.expect(max_err < 5e-4);
}

test "fused 3-role loop norm pair qkv f16 matches 3 separate dispatches bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x9E3779B9;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const h_cases = [_]usize{ 256, HIDDEN_SIZE, 2600 };
    const row_cases = [_]usize{ 1, 3, 16 };
    const same_cases = [_]bool{ true, false };
    for (h_cases) |h_dim| {
        for (row_cases) |rows| {
            const h0 = try a.alloc(f32, rows * h_dim);
            defer a.free(h0);
            const h1 = try a.alloc(f32, rows * h_dim);
            defer a.free(h1);
            const h2 = try a.alloc(f32, rows * h_dim);
            defer a.free(h2);
            const bank0 = try a.alloc(f32, rows * h_dim);
            defer a.free(bank0);
            const bank1 = try a.alloc(f32, rows * h_dim);
            defer a.free(bank1);
            const msg_w = try a.alloc(f32, 3 * rows * 2);
            defer a.free(msg_w);
            for (0..h0.len) |i| h0[i] = nextF32(&rng);
            for (0..h1.len) |i| h1[i] = nextF32(&rng);
            for (0..h2.len) |i| h2[i] = nextF32(&rng);
            for (0..bank0.len) |i| bank0[i] = nextF32(&rng);
            for (0..bank1.len) |i| bank1[i] = nextF32(&rng);
            for (0..msg_w.len) |i| msg_w[i] = nextF32(&rng);
            const role_elems = rows * 2 * h_dim;
            const out_ref = try a.alloc(f16, 3 * role_elems);
            defer a.free(out_ref);
            const out_fused = try a.alloc(f16, 3 * role_elems);
            defer a.free(out_fused);
            for (same_cases) |same_h| {
                const h_ptrs = [3][]const f32{
                    h0,
                    if (same_h) h0 else h1,
                    if (same_h) h0 else h2,
                };
                @memset(out_ref, std.math.nan(f16));
                @memset(out_fused, std.math.nan(f16));
                // Reference: 3 separate buildInk2LoopNormPairF16 dispatches (exact thread-strided reduction order).
                for (0..3) |ri| {
                    for (0..rows) |row| {
                        var sq_h: [VEC_WG_SIZE]f32 = @splat(0.0);
                        var sq_m: [VEC_WG_SIZE]f32 = @splat(0.0);
                        const c0 = msg_w[(ri * rows + row) * 2 + 0];
                        const c1 = msg_w[(ri * rows + row) * 2 + 1];
                        for (0..VEC_WG_SIZE) |lid| {
                            var d = lid;
                            while (d < h_dim) : (d += VEC_WG_SIZE) {
                                const hv = h_ptrs[ri][row * h_dim + d];
                                sq_h[lid] = @mulAdd(f32, hv, hv, sq_h[lid]);
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                sq_m[lid] = @mulAdd(f32, mv, mv, sq_m[lid]);
                            }
                        }
                        var tot_h: f32 = 0.0;
                        var tot_m: f32 = 0.0;
                        for (0..VEC_WG_SIZE) |lid| {
                            tot_h += sq_h[lid];
                            tot_m += sq_m[lid];
                        }
                        const inv_h: f32 = 1.0 / @sqrt(tot_h / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        const inv_m: f32 = 1.0 / @sqrt(tot_m / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        const base = ri * role_elems + row * 2 * h_dim;
                        for (0..h_dim) |d| {
                            out_ref[base + d] = @floatCast(h_ptrs[ri][row * h_dim + d] * inv_h);
                            const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                            out_ref[base + h_dim + d] = @floatCast(mv * inv_m);
                        }
                    }
                }
                // Fused buildInk2LoopNormPairQkvF16 simulation (single bank0/bank1 load + same_h fast path).
                for (0..rows) |row| {
                    var reg_a: [VEC_WG_SIZE][9]f32 = std.mem.zeroes([VEC_WG_SIZE][9]f32);
                    var reg_b: [VEC_WG_SIZE][9]f32 = std.mem.zeroes([VEC_WG_SIZE][9]f32);
                    var sq_buf: [VEC_WG_SIZE]f32 = @splat(0.0);
                    for (0..VEC_WG_SIZE) |lid| {
                        for (0..9) |ni| {
                            const d = lid + ni * VEC_WG_SIZE;
                            if (d < h_dim) {
                                const xv = h_ptrs[0][row * h_dim + d];
                                reg_a[lid][ni] = xv;
                                sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                            }
                        }
                        var de = 9 * VEC_WG_SIZE + lid;
                        while (de < h_dim) : (de += VEC_WG_SIZE) {
                            const xv = h_ptrs[0][row * h_dim + de];
                            sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                        }
                    }
                    var tot0: f32 = 0.0;
                    for (0..VEC_WG_SIZE) |lid| tot0 += sq_buf[lid];
                    const inv0: f32 = 1.0 / @sqrt(tot0 / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                    if (same_h) {
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) {
                                    const h16: f16 = @floatCast(reg_a[lid][ni] * inv0);
                                    for (0..3) |ri| out_fused[ri * role_elems + row * 2 * h_dim + d] = h16;
                                }
                            }
                            var ds = 9 * VEC_WG_SIZE + lid;
                            while (ds < h_dim) : (ds += VEC_WG_SIZE) {
                                const h16: f16 = @floatCast(h_ptrs[0][row * h_dim + ds] * inv0);
                                for (0..3) |ri| out_fused[ri * role_elems + row * 2 * h_dim + ds] = h16;
                            }
                        }
                    } else {
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) out_fused[row * 2 * h_dim + d] = @floatCast(reg_a[lid][ni] * inv0);
                            }
                            var dd0 = 9 * VEC_WG_SIZE + lid;
                            while (dd0 < h_dim) : (dd0 += VEC_WG_SIZE) {
                                out_fused[row * 2 * h_dim + dd0] = @floatCast(h_ptrs[0][row * h_dim + dd0] * inv0);
                            }
                        }
                        for (1..3) |ri| {
                            @memset(&sq_buf, 0.0);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..9) |ni| {
                                    const d = lid + ni * VEC_WG_SIZE;
                                    if (d < h_dim) {
                                        const xv = h_ptrs[ri][row * h_dim + d];
                                        reg_a[lid][ni] = xv;
                                        sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                                    }
                                }
                                var do1 = 9 * VEC_WG_SIZE + lid;
                                while (do1 < h_dim) : (do1 += VEC_WG_SIZE) {
                                    const xv = h_ptrs[ri][row * h_dim + do1];
                                    sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                                }
                            }
                            var tot_r: f32 = 0.0;
                            for (0..VEC_WG_SIZE) |lid| tot_r += sq_buf[lid];
                            const inv_r: f32 = 1.0 / @sqrt(tot_r / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..9) |ni| {
                                    const d = lid + ni * VEC_WG_SIZE;
                                    if (d < h_dim) out_fused[ri * role_elems + row * 2 * h_dim + d] = @floatCast(reg_a[lid][ni] * inv_r);
                                }
                                var do2 = 9 * VEC_WG_SIZE + lid;
                                while (do2 < h_dim) : (do2 += VEC_WG_SIZE) {
                                    out_fused[ri * role_elems + row * 2 * h_dim + do2] = @floatCast(h_ptrs[ri][row * h_dim + do2] * inv_r);
                                }
                            }
                        }
                    }
                    // Step 2: Single DRAM load of bank0 and bank1 into VGPRs.
                    for (0..VEC_WG_SIZE) |lid| {
                        for (0..9) |ni| {
                            const d = lid + ni * VEC_WG_SIZE;
                            if (d < h_dim) {
                                reg_a[lid][ni] = bank0[row * h_dim + d];
                                reg_b[lid][ni] = bank1[row * h_dim + d];
                            }
                        }
                    }
                    // Step 3: Blend, norm, and store message halves for roles 0..2.
                    for (0..3) |ri| {
                        const c0 = msg_w[(ri * rows + row) * 2 + 0];
                        const c1 = msg_w[(ri * rows + row) * 2 + 1];
                        @memset(&sq_buf, 0.0);
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) {
                                    const mv = @mulAdd(f32, c0, reg_a[lid][ni], c1 * reg_b[lid][ni]);
                                    sq_buf[lid] = @mulAdd(f32, mv, mv, sq_buf[lid]);
                                }
                            }
                            var dm1 = 9 * VEC_WG_SIZE + lid;
                            while (dm1 < h_dim) : (dm1 += VEC_WG_SIZE) {
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + dm1], c1 * bank1[row * h_dim + dm1]);
                                sq_buf[lid] = @mulAdd(f32, mv, mv, sq_buf[lid]);
                            }
                        }
                        var tot_m: f32 = 0.0;
                        for (0..VEC_WG_SIZE) |lid| tot_m += sq_buf[lid];
                        const inv_m: f32 = 1.0 / @sqrt(tot_m / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) {
                                    const mv = @mulAdd(f32, c0, reg_a[lid][ni], c1 * reg_b[lid][ni]);
                                    out_fused[ri * role_elems + row * 2 * h_dim + h_dim + d] = @floatCast(mv * inv_m);
                                }
                            }
                            var dm2 = 9 * VEC_WG_SIZE + lid;
                            while (dm2 < h_dim) : (dm2 += VEC_WG_SIZE) {
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + dm2], c1 * bank1[row * h_dim + dm2]);
                                out_fused[ri * role_elems + row * 2 * h_dim + h_dim + dm2] = @floatCast(mv * inv_m);
                            }
                        }
                    }
                }
                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u16, @bitCast(out_ref[i])), @as(u16, @bitCast(out_fused[i])));
                }
            }
        }
    }
}

test "compact weight-only loop messages and bank-aware loop ctrl match dense bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x27182818;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const h_cases = [_]usize{ 256, HIDDEN_SIZE, 2600 };
    const rows: usize = 3;
    for (h_cases) |h_dim| {
        const blocks = try a.alloc(f32, rows * 4 * h_dim);
        defer a.free(blocks);
        const p_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(p_buf);
        const queries = try a.alloc(f32, LOOP_MSG_COUNT * h_dim);
        defer a.free(queries);
        const h_in = try a.alloc(f32, rows * h_dim);
        defer a.free(h_in);
        const f_raw = try a.alloc(f32, rows * h_dim);
        defer a.free(f_raw);
        const g_raw = try a.alloc(f32, rows * h_dim);
        defer a.free(g_raw);
        const norm_w = try a.alloc(f32, h_dim);
        defer a.free(norm_w);
        for (0..blocks.len) |i| blocks[i] = nextF32(&rng);
        for (0..p_buf.len) |i| p_buf[i] = nextF32(&rng);
        for (0..queries.len) |i| queries[i] = nextF32(&rng);
        for (0..h_in.len) |i| h_in[i] = nextF32(&rng);
        for (0..f_raw.len) |i| f_raw[i] = nextF32(&rng) * 3.0;
        for (0..g_raw.len) |i| g_raw[i] = nextF32(&rng) * 3.0;
        for (0..norm_w.len) |i| norm_w[i] = nextF32(&rng);
        // Simulate upgraded buildInk2LoopMessages producing bank0_norm, bank1_norm, and compact msg_weights[48, rows, 2].
        const bank0_norm = try a.alloc(f32, rows * h_dim);
        defer a.free(bank0_norm);
        const bank1_norm = try a.alloc(f32, rows * h_dim);
        defer a.free(bank1_norm);
        const msg_weights = try a.alloc(f32, LOOP_MSG_COUNT * rows * 2);
        defer a.free(msg_weights);
        const dense_msgs = try a.alloc(f32, LOOP_MSG_COUNT * rows * h_dim);
        defer a.free(dense_msgs);
        const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(h_dim)));
        for (0..rows) |row| {
            var sq0: f32 = 0.0;
            var sq1: f32 = 0.0;
            for (0..h_dim) |d| {
                const v0 = blocks[(row * 4 + 2) * h_dim + d];
                const v1 = p_buf[row * h_dim + d];
                sq0 = @mulAdd(f32, v0, v0, sq0);
                sq1 = @mulAdd(f32, v1, v1, sq1);
            }
            const inv0: f32 = 1.0 / @sqrt(sq0 / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
            const inv1: f32 = 1.0 / @sqrt(sq1 / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
            for (0..h_dim) |d| {
                bank0_norm[row * h_dim + d] = blocks[(row * 4 + 2) * h_dim + d] * inv0;
                bank1_norm[row * h_dim + d] = p_buf[row * h_dim + d] * inv1;
            }
            for (0..LOOP_MSG_COUNT) |entry| {
                var d0: f32 = 0.0;
                var d1: f32 = 0.0;
                for (0..h_dim) |d| {
                    const qv = queries[entry * h_dim + d];
                    d0 = @mulAdd(f32, qv, bank0_norm[row * h_dim + d], d0);
                    d1 = @mulAdd(f32, qv, bank1_norm[row * h_dim + d], d1);
                }
                const w0 = d0 * inv_sqrt_h;
                const w1 = d1 * inv_sqrt_h;
                const m_val = @max(w0, w1);
                const e0 = @exp(w0 - m_val);
                const e1 = @exp(w1 - m_val);
                const inv_s = 1.0 / (e0 + e1);
                const c0 = e0 * inv_s;
                const c1 = e1 * inv_s;
                msg_weights[(entry * rows + row) * 2 + 0] = c0;
                msg_weights[(entry * rows + row) * 2 + 1] = c1;
                for (0..h_dim) |d| {
                    dense_msgs[(entry * rows + row) * h_dim + d] = @mulAdd(f32, c0, bank0_norm[row * h_dim + d], c1 * bank1_norm[row * h_dim + d]);
                }
            }
        }
        // Verify loop_norm_pair (F32 & F16), loop_ctrl_apply, and loop_blend_rms_norm match dense bit-for-bit.
        const test_entries = [_]usize{ 0, 17, 47 };
        for (test_entries) |entry| {
            for (0..rows) |row| {
                const c0 = msg_weights[(entry * rows + row) * 2 + 0];
                const c1 = msg_weights[(entry * rows + row) * 2 + 1];
                var sq_dense: [VEC_WG_SIZE]f32 = @splat(0.0);
                var sq_bank: [VEC_WG_SIZE]f32 = @splat(0.0);
                var sq_y_dense: [VEC_WG_SIZE]f32 = @splat(0.0);
                var sq_y_bank: [VEC_WG_SIZE]f32 = @splat(0.0);
                for (0..VEC_WG_SIZE) |lid| {
                    var d = lid;
                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                        const md = dense_msgs[(entry * rows + row) * h_dim + d];
                        const mb = @mulAdd(f32, c0, bank0_norm[row * h_dim + d], c1 * bank1_norm[row * h_dim + d]);
                        try std.testing.expectEqual(@as(u32, @bitCast(md)), @as(u32, @bitCast(mb)));
                        sq_dense[lid] = @mulAdd(f32, md, md, sq_dense[lid]);
                        sq_bank[lid] = @mulAdd(f32, mb, mb, sq_bank[lid]);
                        const hv = h_in[row * h_dim + d];
                        const fv = std.math.tanh(std.math.clamp(f_raw[row * h_dim + d], -15.0, 15.0));
                        const gv = std.math.tanh(std.math.clamp(g_raw[row * h_dim + d], -15.0, 15.0));
                        const yd = @mulAdd(f32, 1.0 - fv, hv, gv * md);
                        const yb = @mulAdd(f32, 1.0 - fv, hv, gv * mb);
                        try std.testing.expectEqual(@as(u32, @bitCast(yd)), @as(u32, @bitCast(yb)));
                        sq_y_dense[lid] = @mulAdd(f32, yd, yd, sq_y_dense[lid]);
                        sq_y_bank[lid] = @mulAdd(f32, yb, yb, sq_y_bank[lid]);
                    }
                }
                var tot_d: f32 = 0.0;
                var tot_b: f32 = 0.0;
                var toty_d: f32 = 0.0;
                var toty_b: f32 = 0.0;
                for (0..VEC_WG_SIZE) |lid| {
                    tot_d += sq_dense[lid];
                    tot_b += sq_bank[lid];
                    toty_d += sq_y_dense[lid];
                    toty_b += sq_y_bank[lid];
                }
                const inv_md = 1.0 / @sqrt(tot_d / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                const inv_mb = 1.0 / @sqrt(tot_b / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                const inv_yd = 1.0 / @sqrt(toty_d / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                const inv_yb = 1.0 / @sqrt(toty_b / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                try std.testing.expectEqual(@as(u32, @bitCast(inv_md)), @as(u32, @bitCast(inv_mb)));
                try std.testing.expectEqual(@as(u32, @bitCast(inv_yd)), @as(u32, @bitCast(inv_yb)));
                for (0..h_dim) |d| {
                    const md = dense_msgs[(entry * rows + row) * h_dim + d];
                    const mb = @mulAdd(f32, c0, bank0_norm[row * h_dim + d], c1 * bank1_norm[row * h_dim + d]);
                    const f16_d: f16 = @floatCast(md * inv_md);
                    const f16_b: f16 = @floatCast(mb * inv_mb);
                    try std.testing.expectEqual(@as(u16, @bitCast(f16_d)), @as(u16, @bitCast(f16_b)));
                    const hv = h_in[row * h_dim + d];
                    const fv = std.math.tanh(std.math.clamp(f_raw[row * h_dim + d], -15.0, 15.0));
                    const gv = std.math.tanh(std.math.clamp(g_raw[row * h_dim + d], -15.0, 15.0));
                    const out_d = (@mulAdd(f32, 1.0 - fv, hv, gv * md) * inv_yd) * norm_w[d];
                    const out_b = (@mulAdd(f32, 1.0 - fv, hv, gv * mb) * inv_yb) * norm_w[d];
                    try std.testing.expectEqual(@as(u32, @bitCast(out_d)), @as(u32, @bitCast(out_b)));
                }
            }
        }
    }
}
