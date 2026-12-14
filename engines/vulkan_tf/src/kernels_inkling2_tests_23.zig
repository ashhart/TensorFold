//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_PREFILL_OUT_F16_BIT = module_owner.ATTN_PREFILL_OUT_F16_BIT;
const ATTN_PREFILL_TILE_M = module_owner.ATTN_PREFILL_TILE_M;
const D_REL = module_owner.D_REL;
const EPS_F32 = module_owner.EPS_F32;
const HEAD_DIM = module_owner.HEAD_DIM;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const LOG2E_F32 = module_owner.LOG2E_F32;
const MOE_GU_GEMV_ROWS_PER_WG = module_owner.MOE_GU_GEMV_ROWS_PER_WG;
const QK4_256_TILE_BYTES = module_owner.QK4_256_TILE_BYTES;
const REL_EXTENT = module_owner.REL_EXTENT;
const SITU_BETA_F32 = module_owner.SITU_BETA_F32;
const SITU_BETA_INV_F32 = module_owner.SITU_BETA_INV_F32;
const SITU_LIN_BETA_F32 = module_owner.SITU_LIN_BETA_F32;
const SITU_LIN_BETA_INV_F32 = module_owner.SITU_LIN_BETA_INV_F32;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const ceilDiv = module_owner.ceilDiv;
test "wave15 attn prefill wmma wave-local o rescale skip and fp16 output packing" {
    const a = std.testing.allocator;
    var rng: u32 = 0x13579BDF;
    const nextF16 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            const v: f16 = @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.5);
            return @floatCast(v);
        }
    }.f;
    const Case = struct {
        rows: usize,
        pos0: usize,
        ring: usize,
        window: u32,
        has_rel: bool,
    };
    const cases = [_]Case{
        .{ .rows = 16, .pos0 = 0, .ring = 128, .window = 0, .has_rel = true },
        .{ .rows = 48, .pos0 = 0, .ring = 128, .window = 0, .has_rel = true },
        .{ .rows = 67, .pos0 = 93, .ring = 128, .window = 64, .has_rel = true },
        .{ .rows = 96, .pos0 = 93, .ring = 128, .window = 64, .has_rel = true },
        .{ .rows = 96, .pos0 = 0, .ring = 128, .window = 0, .has_rel = false },
    };
    const rel_bias = try a.alloc(f32, REL_EXTENT * D_REL);
    defer a.free(rel_bias);
    for (0..rel_bias.len) |i| rel_bias[i] = nextF16(&rng);
    var total_wave_skips: usize = 0;
    var total_wave_rescales: usize = 0;
    for (cases) |tc| {
        const raw_win: u32 = tc.window | ATTN_PREFILL_OUT_F16_BIT;
        const unpacked_win: usize = raw_win & 0x7FFFFFFF;
        try std.testing.expectEqual(@as(usize, tc.window), unpacked_win);
        try std.testing.expect((raw_win & ATTN_PREFILL_OUT_F16_BIT) != 0);
        const total_kv = tc.pos0 + tc.rows;
        const q = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(q);
        const r_vec = try a.alloc(f32, tc.rows * D_REL);
        defer a.free(r_vec);
        const k_cache = try a.alloc(f32, tc.ring * HEAD_DIM);
        defer a.free(k_cache);
        const v_cache = try a.alloc(f32, tc.ring * HEAD_DIM);
        defer a.free(v_cache);
        const gate = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(gate);
        const sink = try a.alloc(f32, tc.rows);
        defer a.free(sink);
        const scores = try a.alloc(f32, total_kv);
        defer a.free(scores);
        for (0..q.len) |i| q[i] = nextF16(&rng);
        for (0..r_vec.len) |i| r_vec[i] = nextF16(&rng);
        for (0..total_kv) |kp| {
            const sl = kp % tc.ring;
            // Bias early K tiles slightly higher so some subsequent tiles legitimately skip wave-local O rescale.
            const boost: f32 = if (kp < 32) 2.5 else 1.0;
            for (0..HEAD_DIM) |d| {
                const kv: f16 = @floatCast(nextF16(&rng) * boost);
                k_cache[sl * HEAD_DIM + d] = @floatCast(kv);
                v_cache[sl * HEAD_DIM + d] = nextF16(&rng);
            }
        }
        for (0..gate.len) |i| gate[i] = nextF16(&rng);
        for (0..sink.len) |i| sink[i] = nextF16(&rng);
        const out_ref = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_ref);
        const out_f32_full = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_f32_full);
        const out_f32_skip = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_f32_skip);
        const out_f16_packed = try a.alloc(u32, (tc.rows * HEAD_DIM) / 2);
        defer a.free(out_f16_packed);
        for (0..tc.rows) |row| {
            const pos = tc.pos0 + row;
            const kv_hi = pos + 1;
            const kv_lo: usize = if (unpacked_win > 0 and kv_hi > unpacked_win) kv_hi - unpacked_win else 0;
            var max_s: f32 = sink[row] * LOG2E_F32;
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                var dot_qk: f32 = 0.0;
                for (0..HEAD_DIM) |d| dot_qk += q[row * HEAD_DIM + d] * k_cache[sl * HEAD_DIM + d];
                var rb: f32 = 0.0;
                const dist = pos - kp;
                if (tc.has_rel and dist < REL_EXTENT) {
                    for (0..D_REL) |ri| rb += r_vec[row * D_REL + ri] * rel_bias[dist * D_REL + ri];
                }
                const s2 = (dot_qk * INV_SQRT_HEAD_DIM_F32 + rb) * LOG2E_F32;
                scores[kp] = s2;
                if (s2 > max_s) max_s = s2;
            }
            var denom: f32 = @exp2(sink[row] * LOG2E_F32 - max_s);
            var acc: [HEAD_DIM]f32 = @splat(0.0);
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                const p_f32: f32 = @exp2(scores[kp] - max_s);
                denom += p_f32;
                for (0..HEAD_DIM) |d| acc[d] += p_f32 * v_cache[sl * HEAD_DIM + d];
            }
            for (0..HEAD_DIM) |d| {
                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                out_ref[row * HEAD_DIM + d] = (acc[d] / denom) * sig;
            }
        }
        var q0: usize = 0;
        while (q0 < tc.rows) : (q0 += ATTN_PREFILL_TILE_M) {
            const q_count = @min(@as(usize, ATTN_PREFILL_TILE_M), tc.rows - q0);
            const pos_first = tc.pos0 + q0;
            const kv_hi_first = pos_first + 1;
            const kv_lo_min: usize = if (unpacked_win > 0 and kv_hi_first > unpacked_win) kv_hi_first - unpacked_win else 0;
            const kv_hi_max = pos_first + q_count;
            var m_arr: [32]f32 = @splat(-1e30);
            var l_arr: [32]f32 = @splat(0.0);
            var o_full: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);
            var o_skip: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);
            var k0: usize = kv_lo_min;
            while (k0 < kv_hi_max) : (k0 += 32) {
                const tile_end = @min(k0 + 32, kv_hi_max);
                const tile_len = tile_end - k0;
                var p_arr = std.mem.zeroes([32][32]f16);
                var alpha_arr: [32]f32 = @splat(1.0);
                for (0..32) |qr| {
                    const pos_q = pos_first + qr;
                    const kv_hi_q = pos_q + 1;
                    const kv_lo_q: usize = if (unpacked_win > 0 and kv_hi_q > unpacked_win) kv_hi_q - unpacked_win else 0;
                    var row_m: f32 = -1e30;
                    var valid_sum: f32 = 0.0;
                    var s2_row: [32]f32 = @splat(-1e30);
                    var valid_row: [32]bool = @splat(false);
                    for (0..32) |lx| {
                        const kp = k0 + lx;
                        const valid = (qr < q_count) and (lx < tile_len) and (kp <= pos_q) and (kp >= kv_lo_q);
                        valid_row[lx] = valid;
                        var dot_qk: f32 = 0.0;
                        var rb: f32 = 0.0;
                        if (valid) {
                            const sl = kp % tc.ring;
                            for (0..HEAD_DIM) |d| dot_qk += q[(q0 + qr) * HEAD_DIM + d] * k_cache[sl * HEAD_DIM + d];
                            const dist = pos_q - kp;
                            if (tc.has_rel and dist < REL_EXTENT) {
                                for (0..D_REL) |ri| rb += r_vec[(q0 + qr) * D_REL + ri] * rel_bias[dist * D_REL + ri];
                            }
                        }
                        const s2 = (dot_qk * INV_SQRT_HEAD_DIM_F32 + rb) * LOG2E_F32;
                        s2_row[lx] = s2;
                        const sm = if (valid) s2 else -1e30;
                        if (sm > row_m) row_m = sm;
                        if (valid) valid_sum += 1.0;
                    }
                    const any_valid = valid_sum > 0.0;
                    const has_prev = l_arr[qr] > 0.0;
                    const cand_m = if (has_prev) @max(m_arr[qr], row_m) else row_m;
                    const new_m = if (any_valid) cand_m else m_arr[qr];
                    const alpha: f32 = if (any_valid) (if (has_prev) @exp2(m_arr[qr] - cand_m) else 0.0) else 1.0;
                    var row_p: f32 = 0.0;
                    for (0..32) |lx| {
                        const pv: f32 = if (valid_row[lx]) @exp2(s2_row[lx] - new_m) else 0.0;
                        row_p += pv;
                        p_arr[qr][lx] = @floatCast(pv);
                    }
                    m_arr[qr] = new_m;
                    if (any_valid) l_arr[qr] = l_arr[qr] * alpha + row_p;
                    alpha_arr[qr] = alpha;
                }
                // Exact wave-local rescale decision: sum(a_lane < 1.0 ? 1.0 : 0.0) across 32 lanes (in16 guard).
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qm_row0 = qm * 16;
                    var need_sum: f32 = 0.0;
                    for (0..32) |lx| {
                        const in16 = lx < 16;
                        const a_idx = if (in16) qm_row0 + lx else qm_row0;
                        const a_lane: f32 = if (in16) alpha_arr[a_idx] else 1.0;
                        if (a_lane < 1.0) need_sum += 1.0;
                    }
                    const wave_needs_rescale = (k0 > kv_lo_min) and (need_sum > 0.0);
                    if (k0 > kv_lo_min) {
                        if (wave_needs_rescale) {
                            total_wave_rescales += 1;
                            for (0..2) |ti| {
                                for (0..16) |lr| {
                                    const a_qr = alpha_arr[qm_row0 + lr];
                                    for (0..16) |lc| o_skip[ly][ti][lr][lc] *= a_qr;
                                }
                            }
                        } else {
                            total_wave_skips += 1;
                        }
                        for (0..2) |ti| {
                            for (0..16) |lr| {
                                const a_qr = alpha_arr[qm_row0 + lr];
                                for (0..16) |lc| o_full[ly][ti][lr][lc] *= a_qr;
                            }
                        }
                    }
                    const qn = ly & 3;
                    for (0..2) |ti| {
                        const col0 = qn * 32 + ti * 16;
                        for (0..16) |lr| {
                            for (0..16) |lc| {
                                var acc_f = o_full[ly][ti][lr][lc];
                                var acc_s = o_skip[ly][ti][lr][lc];
                                for (0..tile_len) |k| {
                                    const pf: f32 = @floatCast(p_arr[qm_row0 + lr][k]);
                                    const vv = v_cache[((k0 + k) % tc.ring) * HEAD_DIM + col0 + lc];
                                    acc_f += pf * vv;
                                    acc_s += pf * vv;
                                }
                                o_full[ly][ti][lr][lc] = acc_f;
                                o_skip[ly][ti][lr][lc] = acc_s;
                            }
                        }
                    }
                }
            }
            var sc_arr: [32]f32 = @splat(0.0);
            for (0..q_count) |qr| {
                const row = q0 + qr;
                const m_sink = sink[row] * LOG2E_F32;
                const has_ol = l_arr[qr] > 0.0;
                const gm = if (has_ol) @max(m_sink, m_arr[qr]) else m_sink;
                const w_o: f32 = if (has_ol) @exp2(m_arr[qr] - gm) else 0.0;
                const gl = l_arr[qr] * w_o + @exp2(m_sink - gm);
                sc_arr[qr] = if (gl > 0.0) (w_o / gl) else 0.0;
            }
            for (0..8) |ly| {
                const qm = ly >> 2;
                const qn = ly & 3;
                for (0..2) |ti| {
                    for (0..16) |lr| {
                        const qr = qm * 16 + lr;
                        if (qr >= q_count) continue;
                        const row = q0 + qr;
                        const col0 = qn * 32 + ti * 16;
                        var c4: usize = 0;
                        while (c4 < 16) : (c4 += 4) {
                            var out_s: [4]f32 = undefined;
                            for (0..4) |ci| {
                                const d = col0 + c4 + ci;
                                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                                out_f32_full[row * HEAD_DIM + d] = (o_full[ly][ti][lr][c4 + ci] * sc_arr[qr]) * sig;
                                out_s[ci] = (o_skip[ly][ti][lr][c4 + ci] * sc_arr[qr]) * sig;
                                out_f32_skip[row * HEAD_DIM + d] = out_s[ci];
                            }
                            const p01: u32 = @as(u32, @as(u16, @bitCast(@as(f16, @floatCast(out_s[0]))))) | (@as(u32, @as(u16, @bitCast(@as(f16, @floatCast(out_s[1]))))) << 16);
                            const p23: u32 = @as(u32, @as(u16, @bitCast(@as(f16, @floatCast(out_s[2]))))) | (@as(u32, @as(u16, @bitCast(@as(f16, @floatCast(out_s[3]))))) << 16);
                            const base_pair = (row * HEAD_DIM + col0 + c4) / 2;
                            out_f16_packed[base_pair + 0] = p01;
                            out_f16_packed[base_pair + 1] = p23;
                        }
                    }
                }
            }
        }
        var max_err_f32: f32 = 0.0;
        var max_err_f16: f32 = 0.0;
        for (0..out_ref.len) |i| {
            // Wave-local rescale skip must be bit-for-bit identical to unconditional rescale.
            try std.testing.expectEqual(@as(u32, @bitCast(out_f32_full[i])), @as(u32, @bitCast(out_f32_skip[i])));
            const diff32 = @abs(out_ref[i] - out_f32_skip[i]);
            if (diff32 > max_err_f32) max_err_f32 = diff32;
            const pair = out_f16_packed[i >> 1];
            const hbits: u16 = if ((i & 1) == 0) @truncate(pair) else @truncate(pair >> 16);
            const expected_hbits: u16 = @bitCast(@as(f16, @floatCast(out_f32_skip[i])));
            try std.testing.expectEqual(expected_hbits, hbits);
            const val_f16: f32 = @floatCast(@as(f16, @bitCast(hbits)));
            const diff16 = @abs(out_ref[i] - val_f16);
            if (diff16 > max_err_f16) max_err_f16 = diff16;
        }
        try std.testing.expect(max_err_f32 < 5e-4);
        try std.testing.expect(max_err_f16 < 5e-4);
    }
    try std.testing.expect(total_wave_skips > 0);
    try std.testing.expect(total_wave_rescales > 0);
}

test "wave15 attn res apply_norm 2 lds-cached fp16 matches fp32 norm bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x2468ACE1;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const h_cases = [_]usize{ 256, HIDDEN_SIZE };
    const q_cases = [_]usize{ 1, 3 };
    const b_cases = [_]usize{ 1, 4 };
    const rows: usize = 5;
    for (h_cases) |h_dim| {
        for (q_cases) |n_queries| {
            for (b_cases) |n_blocks| {
                const n_sources = n_blocks + 1;
                const blocks = try a.alloc(f32, rows * 4 * h_dim);
                defer a.free(blocks);
                const partial = try a.alloc(f32, rows * h_dim);
                defer a.free(partial);
                const queries = try a.alloc(f32, n_queries * h_dim);
                defer a.free(queries);
                const norm_w = try a.alloc(f32, n_queries * h_dim);
                defer a.free(norm_w);
                const out_f32 = try a.alloc(f32, n_queries * rows * h_dim);
                defer a.free(out_f32);
                const out_f16 = try a.alloc(f16, n_queries * rows * h_dim);
                defer a.free(out_f16);
                for (0..blocks.len) |i| blocks[i] = nextF32(&rng);
                for (0..partial.len) |i| partial[i] = nextF32(&rng);
                for (0..queries.len) |i| queries[i] = nextF32(&rng);
                for (0..norm_w.len) |i| norm_w[i] = nextF32(&rng);
                @memset(out_f32, std.math.nan(f32));
                @memset(out_f16, std.math.nan(f16));
                const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(h_dim)));
                const norm_w_stride: usize = if (n_queries == 1) 0 else h_dim;
                for (0..n_queries) |q_idx| {
                    for (0..rows) |row| {
                        var inv_arr: [8]f32 = undefined;
                        var logit_arr: [8]f32 = undefined;
                        for (0..n_sources) |s| {
                            const src = if (s < n_blocks) blocks[(row * 4 + s) * h_dim .. (row * 4 + s + 1) * h_dim] else partial[row * h_dim .. (row + 1) * h_dim];
                            var sq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                            var dq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const xv = src[d];
                                    const qv = queries[q_idx * h_dim + d];
                                    sq_t[lid] = @mulAdd(f32, xv, xv, sq_t[lid]);
                                    dq_t[lid] = @mulAdd(f32, qv, xv, dq_t[lid]);
                                }
                            }
                            var tot_sq: f32 = 0.0;
                            var tot_dq: f32 = 0.0;
                            for (0..VEC_WG_SIZE) |lid| {
                                tot_sq += sq_t[lid];
                                tot_dq += dq_t[lid];
                            }
                            const inv_rms: f32 = 1.0 / @sqrt(tot_sq / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                            inv_arr[s] = inv_rms;
                            logit_arr[s] = (tot_dq * inv_rms) * inv_sqrt_h;
                        }
                        var max_l = logit_arr[0];
                        for (1..n_sources) |s| max_l = @max(max_l, logit_arr[s]);
                        var coeff_arr: [8]f32 = undefined;
                        var sum_e: f32 = 0.0;
                        for (0..n_sources) |s| {
                            coeff_arr[s] = @exp(logit_arr[s] - max_l);
                            sum_e += coeff_arr[s];
                        }
                        const inv_sum = 1.0 / sum_e;
                        for (0..n_sources) |s| coeff_arr[s] = (coeff_arr[s] * inv_sum) * inv_arr[s];
                        // Simulate both apply_norm == 1 (DRAM out_row) and apply_norm == ATTN_RES_NORM_F16 (LDS shared_y -> FP16).
                        var shared_y: [HIDDEN_SIZE]f32 = undefined;
                        var sq_y_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                        const out_row_idx = q_idx * rows + row;
                        for (0..VEC_WG_SIZE) |lid| {
                            var d2 = lid;
                            while (d2 < h_dim) : (d2 += VEC_WG_SIZE) {
                                var y_val: f32 = 0.0;
                                for (0..n_sources) |sm| {
                                    const src = if (sm < n_blocks) blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim] else partial[row * h_dim .. (row + 1) * h_dim];
                                    y_val = @mulAdd(f32, coeff_arr[sm], src[d2], y_val);
                                }
                                out_f32[out_row_idx * h_dim + d2] = y_val;
                                shared_y[d2] = y_val;
                                sq_y_t[lid] = @mulAdd(f32, y_val, y_val, sq_y_t[lid]);
                            }
                        }
                        var tot_sq_y: f32 = 0.0;
                        for (0..VEC_WG_SIZE) |lid| tot_sq_y += sq_y_t[lid];
                        const inv_y: f32 = 1.0 / @sqrt(tot_sq_y / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        for (0..VEC_WG_SIZE) |lid| {
                            var dn = lid;
                            while (dn < h_dim) : (dn += VEC_WG_SIZE) {
                                const nw = norm_w[q_idx * norm_w_stride + dn];
                                const n32 = (out_f32[out_row_idx * h_dim + dn] * inv_y) * nw;
                                out_f32[out_row_idx * h_dim + dn] = n32;
                                const n16: f16 = @floatCast((shared_y[dn] * inv_y) * nw);
                                out_f16[out_row_idx * h_dim + dn] = n16;
                            }
                        }
                    }
                }
                for (0..out_f32.len) |i| {
                    const expected_h: f16 = @floatCast(out_f32[i]);
                    try std.testing.expectEqual(@as(u16, @bitCast(expected_h)), @as(u16, @bitCast(out_f16[i])));
                }
            }
        }
    }
}

test "wave15b 1-row-per-wave moe gu situ qk4 exactness across odd and even i_dim" {
    const a = std.testing.allocator;
    var rng: u32 = 0x31415926;
    const nextU32 = struct {
        fn f(s: *u32) u32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return s.*;
        }
    }.f;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const situF32 = struct {
        fn f(g: f32, u: f32) f32 {
            const g_cl = std.math.clamp(g * SITU_BETA_INV_F32, -15.0, 15.0);
            const g_term = (SITU_BETA_F32 * std.math.tanh(g_cl)) * (1.0 / (1.0 + @exp(-g)));
            const u_cl = std.math.clamp(u * SITU_LIN_BETA_INV_F32, -15.0, 15.0);
            const u_term = SITU_LIN_BETA_F32 * std.math.tanh(u_cl);
            return g_term * u_term;
        }
    }.f;
    const dotWord = struct {
        fn f(word: u32, xs: []const f32, dq_in: f32) f32 {
            var dq = dq_in;
            for (0..8) |ni| {
                const q: f32 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                dq = @mulAdd(f32, xs[ni], q, dq);
            }
            return dq;
        }
    }.f;
    const i_cases = [_]usize{ 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33 };
    const h_cases = [_]usize{ 256, 512, 1024, 1280, HIDDEN_SIZE };
    const num_exps: usize = 3;
    const topk: usize = 3;
    const rows: usize = 2;
    const tile_words = QK4_256_TILE_BYTES / 4;
    for (i_cases) |i_dim| {
        for (h_cases) |h_dim| {
            const n_tiles = h_dim >> 8;
            const w_words = try a.alloc(u32, num_exps * 2 * i_dim * n_tiles * tile_words);
            defer a.free(w_words);
            const x = try a.alloc(f32, rows * h_dim);
            defer a.free(x);
            const route_ids = try a.alloc(u32, rows * topk);
            defer a.free(route_ids);
            const out_ref = try a.alloc(f32, rows * topk * i_dim);
            defer a.free(out_ref);
            const out_1row = try a.alloc(f32, rows * topk * i_dim);
            defer a.free(out_1row);
            for (0..num_exps * 2 * i_dim * n_tiles) |ti| {
                const base = ti * tile_words;
                for (0..4) |hi| {
                    const sc: f16 = @floatCast(nextF32(&rng) * 0.25);
                    const bs: f16 = @floatCast(nextF32(&rng) * 0.25);
                    w_words[base + hi] = @as(u32, @as(u16, @bitCast(sc))) | (@as(u32, @as(u16, @bitCast(bs))) << 16);
                }
                for (4..tile_words) |wi| w_words[base + wi] = nextU32(&rng);
            }
            for (0..x.len) |i| x[i] = nextF32(&rng);
            for (0..rows * topk) |i| route_ids[i] = @intCast((i * 2 + 1) % num_exps);
            // Scalar FP64 QK4_256 reference for gate + up + SiTU.
            for (0..rows) |row| {
                for (0..topk) |ks| {
                    const slot = row * topk + ks;
                    const exp_id = route_ids[slot];
                    for (0..i_dim) |r| {
                        var acc_g: f64 = 0.0;
                        var acc_u: f64 = 0.0;
                        for (0..n_tiles) |t| {
                            const gb = ((exp_id * 2 * i_dim + r) * n_tiles + t) * tile_words;
                            const ub = ((exp_id * 2 * i_dim + i_dim + r) * n_tiles + t) * tile_words;
                            for (0..4) |sub| {
                                const gh = w_words[gb + sub];
                                const gsc: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh)))));
                                const gbs: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh >> 16)))));
                                const uh = w_words[ub + sub];
                                const usc: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh)))));
                                const ubs: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh >> 16)))));
                                for (0..8) |wj| {
                                    const gw = w_words[gb + 4 + sub * 8 + wj];
                                    const uw = w_words[ub + 4 + sub * 8 + wj];
                                    for (0..8) |nib| {
                                        const gq: f64 = @floatFromInt((gw >> @intCast(nib * 4)) & 0xF);
                                        const uq: f64 = @floatFromInt((uw >> @intCast(nib * 4)) & 0xF);
                                        const xv: f64 = x[row * h_dim + t * 256 + sub * 64 + wj * 8 + nib];
                                        acc_g += (gsc * gq + gbs) * xv;
                                        acc_u += (usc * uq + ubs) * xv;
                                    }
                                }
                            }
                        }
                        out_ref[slot * i_dim + r] = situF32(@floatCast(acc_g), @floatCast(acc_u));
                    }
                }
            }
            // Simulate exact 1-row-per-wave buildInk2MoeGuSituQk4 grid (4 rows/WG, 4 waves/WG).
            @memset(out_1row, -999.0);
            const gx = ceilDiv(@intCast(i_dim), MOE_GU_GEMV_ROWS_PER_WG);
            const n_tiles_4 = n_tiles & ~@as(usize, 3);
            for (0..rows) |row| {
                for (0..topk) |ks| {
                    const slot = row * topk + ks;
                    const exp_id = route_ids[slot];
                    for (0..gx) |wg_x| {
                        for (0..MOE_GU_GEMV_ROWS_PER_WG) |ly| {
                            const r = (wg_x << 2) + ly;
                            if (r >= i_dim) continue;
                            var acc_g: [32]f32 = @splat(0.0);
                            var acc_u: [32]f32 = @splat(0.0);
                            var t: usize = 0;
                            while (t < n_tiles_4) : (t += 4) {
                                for (0..32) |lane| {
                                    const tile_in_4 = lane >> 3;
                                    const v4_in = lane & 7;
                                    const hdr_w = v4_in >> 1;
                                    const pay_w = 4 + v4_in * 4;
                                    const gb = ((exp_id * 2 * i_dim + r) * n_tiles + (t + tile_in_4)) * tile_words;
                                    const ub = ((exp_id * 2 * i_dim + i_dim + r) * n_tiles + (t + tile_in_4)) * tile_words;
                                    const gh = w_words[gb + hdr_w];
                                    const g_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh)))));
                                    const g_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh >> 16)))));
                                    const uh = w_words[ub + hdr_w];
                                    const u_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh)))));
                                    const u_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh >> 16)))));
                                    var dq_g: f32 = 0.0;
                                    var dq_u: f32 = 0.0;
                                    var sx: f32 = 0.0;
                                    for (0..4) |wi| {
                                        const k0 = t * 256 + lane * 32 + wi * 8;
                                        const xs = x[row * h_dim + k0 .. row * h_dim + k0 + 8];
                                        sx += ((xs[0] + xs[1]) + (xs[2] + xs[3])) + ((xs[4] + xs[5]) + (xs[6] + xs[7]));
                                        dq_g = dotWord(w_words[gb + pay_w + wi], xs, dq_g);
                                        dq_u = dotWord(w_words[ub + pay_w + wi], xs, dq_u);
                                    }
                                    acc_g[lane] = @mulAdd(f32, g_sc, dq_g, @mulAdd(f32, g_bi, sx, acc_g[lane]));
                                    acc_u[lane] = @mulAdd(f32, u_sc, dq_u, @mulAdd(f32, u_bi, sx, acc_u[lane]));
                                }
                            }
                            while (t < n_tiles) : (t += 1) {
                                for (0..32) |lane| {
                                    const hdr_w = lane >> 3;
                                    const pay_w = 4 + lane;
                                    const gb = ((exp_id * 2 * i_dim + r) * n_tiles + t) * tile_words;
                                    const ub = ((exp_id * 2 * i_dim + i_dim + r) * n_tiles + t) * tile_words;
                                    const gh = w_words[gb + hdr_w];
                                    const g_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh)))));
                                    const g_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh >> 16)))));
                                    const uh = w_words[ub + hdr_w];
                                    const u_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh)))));
                                    const u_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh >> 16)))));
                                    const k0 = t * 256 + lane * 8;
                                    const xs = x[row * h_dim + k0 .. row * h_dim + k0 + 8];
                                    const sx = ((xs[0] + xs[1]) + (xs[2] + xs[3])) + ((xs[4] + xs[5]) + (xs[6] + xs[7]));
                                    acc_g[lane] = @mulAdd(f32, g_sc, dotWord(w_words[gb + pay_w], xs, 0.0), @mulAdd(f32, g_bi, sx, acc_g[lane]));
                                    acc_u[lane] = @mulAdd(f32, u_sc, dotWord(w_words[ub + pay_w], xs, 0.0), @mulAdd(f32, u_bi, sx, acc_u[lane]));
                                }
                            }
                            var g_sum: f32 = 0.0;
                            var u_sum: f32 = 0.0;
                            for (0..32) |lane| {
                                g_sum += acc_g[lane];
                                u_sum += acc_u[lane];
                            }
                            out_1row[slot * i_dim + r] = situF32(g_sum, u_sum);
                        }
                    }
                }
            }
            for (0..out_ref.len) |i| {
                const diff = @abs(out_ref[i] - out_1row[i]);
                try std.testing.expect(diff < 5e-4);
            }
        }
    }
}
