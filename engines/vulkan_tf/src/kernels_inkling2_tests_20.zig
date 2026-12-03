//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_PREFILL_TILE_M = module_owner.ATTN_PREFILL_TILE_M;
const D_REL = module_owner.D_REL;
const HEAD_DIM = module_owner.HEAD_DIM;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const LOG2E_F32 = module_owner.LOG2E_F32;
const REL_EXTENT = module_owner.REL_EXTENT;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const ceilDiv = module_owner.ceilDiv;
test "8-wave 32x32 attn prefill wmma coverage and exhaustive online softmax equivalence" {
    const a = std.testing.allocator;
    // 1. Verify 256-thread cooperative Q/K/V [32, 128], R [32, 16], Split-K=2 S [32, 32], and 2x4 O [32, 128] coverage.
    var cov_qkv = std.mem.zeroes([32][128]u8);
    var cov_r = std.mem.zeroes([32][16]u8);
    for (0..256) |tid| {
        const ld_row0 = tid >> 4;
        const ld_col = (tid & 15) << 3;
        const rc = tid & 15;
        for (0..2) |s| {
            const rr = ld_row0 + (s << 4);
            for (0..8) |ci| cov_qkv[rr][ld_col + ci] += 1;
            cov_r[rr][rc] += 1;
        }
    }
    for (0..32) |r| {
        for (0..128) |c| try std.testing.expectEqual(@as(u8, 1), cov_qkv[r][c]);
        for (0..16) |c| try std.testing.expectEqual(@as(u8, 1), cov_r[r][c]);
    }
    var cov_s0 = std.mem.zeroes([32][32]u8);
    var cov_s1 = std.mem.zeroes([32][32]u8);
    var cov_s_read = std.mem.zeroes([32][32]u8);
    var cov_o = std.mem.zeroes([32][128]u8);
    for (0..8) |ly| {
        const qm = ly >> 2;
        const kh_s = (ly >> 1) & 1;
        const ks_half = ly & 1;
        const qn = ly & 3;
        for (0..16) |r| {
            for (0..16) |c| {
                if (ks_half == 0) {
                    cov_s0[qm * 16 + r][kh_s * 16 + c] += 1;
                } else {
                    cov_s1[qm * 16 + r][kh_s * 16 + c] += 1;
                }
            }
        }
        for (0..4) |ri| {
            const qr = ly * 4 + ri;
            const qm_r = qr >> 4;
            const lr_r = qr & 15;
            try std.testing.expectEqual(qm, qm_r);
            for (0..32) |lx| {
                const kh = lx >> 4;
                const lc = lx & 15;
                const pair = qm_r * 2 + kh;
                const slot0 = (pair * 2) * 256 + lr_r * 16 + lc;
                const slot1 = slot0 + 256;
                try std.testing.expect(slot1 < 8 * 256);
                cov_s_read[qr][lx] += 1;
            }
        }
        for (0..2) |ti| {
            for (0..32) |lx| {
                const lr0 = lx >> 2;
                const c4 = (lx & 3) << 2;
                for (0..2) |es| {
                    const qr = qm * 16 + lr0 + (es << 3);
                    const col0 = qn * 32 + ti * 16 + c4;
                    for (0..4) |ci| cov_o[qr][col0 + ci] += 1;
                }
            }
        }
    }
    for (0..32) |r| {
        for (0..32) |c| {
            try std.testing.expectEqual(@as(u8, 1), cov_s0[r][c]);
            try std.testing.expectEqual(@as(u8, 1), cov_s1[r][c]);
            try std.testing.expectEqual(@as(u8, 1), cov_s_read[r][c]);
        }
        for (0..128) |c| try std.testing.expectEqual(@as(u8, 1), cov_o[r][c]);
    }
    // 2. Exhaustive end-to-end simulation of 8-wave BM=32 BN=32 FlashAttention-2 vs single-pass reference.
    var rng: u32 = 0x517CC1B7;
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
        window: usize,
        has_rel: bool,
    };
    const cases = [_]Case{
        .{ .rows = 16, .pos0 = 0, .ring = 64, .window = 0, .has_rel = true },
        .{ .rows = 16, .pos0 = 93, .ring = 96, .window = 64, .has_rel = true },
        .{ .rows = 48, .pos0 = 0, .ring = 64, .window = 0, .has_rel = true },
        .{ .rows = 96, .pos0 = 0, .ring = 96, .window = 64, .has_rel = true },
        .{ .rows = 67, .pos0 = 93, .ring = 96, .window = 64, .has_rel = true },
        .{ .rows = 48, .pos0 = 0, .ring = 64, .window = 0, .has_rel = false },
    };
    const rel_bias = try a.alloc(f32, REL_EXTENT * D_REL);
    defer a.free(rel_bias);
    for (0..rel_bias.len) |i| rel_bias[i] = nextF16(&rng);
    for (cases) |tc| {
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
            for (0..HEAD_DIM) |d| {
                k_cache[sl * HEAD_DIM + d] = nextF16(&rng);
                v_cache[sl * HEAD_DIM + d] = nextF16(&rng);
            }
        }
        for (0..gate.len) |i| gate[i] = nextF16(&rng);
        for (0..sink.len) |i| sink[i] = nextF16(&rng);
        const out_fa2 = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_fa2);
        const out_ref = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_ref);
        // Reference exact single-pass attention.
        for (0..tc.rows) |row| {
            const pos = tc.pos0 + row;
            const kv_hi = pos + 1;
            const kv_lo: usize = if (tc.window > 0 and kv_hi > tc.window) kv_hi - tc.window else 0;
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
        // Exact 8-wave BM=32 BN=32 FlashAttention-2 kernel simulation (with Split-K=2 shared_tmp, 8-wave rel_bias, uniform O rescale).
        var q0: usize = 0;
        while (q0 < tc.rows) : (q0 += ATTN_PREFILL_TILE_M) {
            const q_count = @min(@as(usize, ATTN_PREFILL_TILE_M), tc.rows - q0);
            const pos_first = tc.pos0 + q0;
            const kv_hi_first = pos_first + 1;
            const kv_lo_min: usize = if (tc.window > 0 and kv_hi_first > tc.window) kv_hi_first - tc.window else 0;
            const kv_hi_max = pos_first + q_count;
            var sq_lds = std.mem.zeroes([32][HEAD_DIM]f32);
            var sr_lds = std.mem.zeroes([32][D_REL]f32);
            for (0..q_count) |qr| {
                for (0..HEAD_DIM) |d| sq_lds[qr][d] = q[(q0 + qr) * HEAD_DIM + d];
                if (tc.has_rel) {
                    for (0..D_REL) |c| sr_lds[qr][c] = r_vec[(q0 + qr) * D_REL + c];
                }
            }
            var m_arr: [32]f32 = @splat(-1e30);
            var l_arr: [32]f32 = @splat(0.0);
            var o_acc: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);
            var k0: usize = kv_lo_min;
            while (k0 < kv_hi_max) : (k0 += 32) {
                const tile_end = @min(k0 + 32, kv_hi_max);
                const tile_len = tile_end - k0;
                // Step 1: Load K[32, 128] zero-padded past tile_len.
                var sk_lds = std.mem.zeroes([32][HEAD_DIM]f32);
                for (0..tile_len) |kr| {
                    const sl = (k0 + kr) % tc.ring;
                    for (0..HEAD_DIM) |d| sk_lds[kr][d] = k_cache[sl * HEAD_DIM + d];
                }
                // Step 2: 8-wave Split-K=2 Q @ K^T into shared_tmp[2048], then per-wave 4-row VGPR reduction.
                var shared_tmp: [2048]f32 = @splat(std.math.nan(f32));
                for (0..8) |ly| {
                    const qm_s = ly >> 2;
                    const kh_s = (ly >> 1) & 1;
                    const ks_half = ly & 1;
                    const d0 = ks_half * 64;
                    for (0..16) |lr| {
                        for (0..16) |lc| {
                            var acc: f32 = 0.0;
                            for (0..64) |dk| {
                                acc += sq_lds[qm_s * 16 + lr][d0 + dk] * sk_lds[kh_s * 16 + lc][d0 + dk];
                            }
                            shared_tmp[ly * 256 + lr * 16 + lc] = acc;
                        }
                    }
                }
                var s_vgpr: [8][4][32]f32 = undefined;
                for (0..8) |ly| {
                    const qm_w = ly >> 2;
                    const qn_w = ly & 3;
                    for (0..32) |lx| {
                        const kh = lx >> 4;
                        const lc = lx & 15;
                        const pair = qm_w * 2 + kh;
                        for (0..4) |ri| {
                            const lr_r = qn_w * 4 + ri;
                            const slot0 = (pair * 2) * 256 + lr_r * 16 + lc;
                            const slot1 = slot0 + 256;
                            s_vgpr[ly][ri][lx] = (shared_tmp[slot0] + shared_tmp[slot1]) * INV_SQRT_HEAD_DIM_F32;
                        }
                    }
                }
                // Step 2b: 8-wave parallel WMMA M[32, 64] = R @ B_rel^T into shared_tmp.
                const max_k_pos = tile_end - 1;
                const d_lo: usize = if (pos_first > max_k_pos) (pos_first - max_k_pos) else 0;
                const d_hi: usize = (kv_hi_max - 1) - k0;
                const tile_has_rel = tc.has_rel and (d_lo < REL_EXTENT);
                @memset(&shared_tmp, std.math.nan(f32));
                if (tile_has_rel) {
                    const d_end = @min(d_hi + 1, REL_EXTENT);
                    const n_dist = d_end - d_lo;
                    var b_rel = std.mem.zeroes([64][D_REL]f32);
                    for (0..n_dist) |ri| {
                        for (0..D_REL) |c| b_rel[ri][c] = rel_bias[(d_lo + ri) * D_REL + c];
                    }
                    for (0..8) |ly| {
                        const qm_rb = ly >> 2;
                        const bn_rb = ly & 3;
                        for (0..16) |lr| {
                            for (0..16) |n| {
                                var acc: f32 = 0.0;
                                for (0..D_REL) |k| acc += sr_lds[qm_rb * 16 + lr][k] * b_rel[bn_rb * 16 + n][k];
                                shared_tmp[(qm_rb * 16 + lr) * 64 + bn_rb * 16 + n] = acc;
                            }
                        }
                    }
                }
                // Step 3: Online softmax over 4 Q-rows/wave + V load.
                var p_arr = std.mem.zeroes([32][32]f16);
                var alpha_arr: [32]f32 = @splat(1.0);
                for (0..8) |ly| {
                    for (0..4) |ri| {
                        const qr = ly * 4 + ri;
                        const pos_q = pos_first + qr;
                        const kv_hi_q = pos_q + 1;
                        const kv_lo_q: usize = if (tc.window > 0 and kv_hi_q > tc.window) kv_hi_q - tc.window else 0;
                        var row_m: f32 = -1e30;
                        var valid_sum: f32 = 0.0;
                        var s2_row: [32]f32 = @splat(-1e30);
                        var valid_row: [32]bool = @splat(false);
                        for (0..32) |lx| {
                            const kp = k0 + lx;
                            const valid = (qr < q_count) and (lx < tile_len) and (kp <= pos_q) and (kp >= kv_lo_q);
                            valid_row[lx] = valid;
                            var rb: f32 = 0.0;
                            if (valid and tile_has_rel) {
                                const dist = pos_q - kp;
                                if (dist < REL_EXTENT) rb = shared_tmp[qr * 64 + (dist - d_lo)];
                            }
                            const s2 = (s_vgpr[ly][ri][lx] + rb) * LOG2E_F32;
                            const sm = if (valid) s2 else -1e30;
                            s2_row[lx] = s2;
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
                }
                var sv_lds = std.mem.zeroes([32][HEAD_DIM]f32);
                for (0..tile_len) |kr| {
                    const sl = (k0 + kr) % tc.ring;
                    for (0..HEAD_DIM) |d| sv_lds[kr][d] = v_cache[sl * HEAD_DIM + d];
                }
                // Step 4: Workgroup-uniform O rescale across all 8 waves + zero-reduction P @ V into o_acc[ly][0..1].
                if (k0 > kv_lo_min) {
                    for (0..2) |ti| {
                        for (0..8) |ly| {
                            const qm = ly >> 2;
                            for (0..16) |lr| {
                                const a_qr = alpha_arr[qm * 16 + lr];
                                for (0..16) |lc| o_acc[ly][ti][lr][lc] *= a_qr;
                            }
                        }
                    }
                }
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    for (0..2) |ti| {
                        const col0 = qn * 32 + ti * 16;
                        for (0..16) |lr| {
                            for (0..16) |lc| {
                                var acc = o_acc[ly][ti][lr][lc];
                                for (0..32) |k| {
                                    const pf: f32 = @floatCast(p_arr[qm * 16 + lr][k]);
                                    acc += pf * sv_lds[k][col0 + lc];
                                }
                                o_acc[ly][ti][lr][lc] = acc;
                            }
                        }
                    }
                }
            }
            // Epilogue: sink merge + gated output store across 8 waves.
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
                        for (0..16) |lc| {
                            const d = col0 + lc;
                            const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                            out_fa2[row * HEAD_DIM + d] = (o_acc[ly][ti][lr][lc] * sc_arr[qr]) * sig;
                        }
                    }
                }
            }
        }
        var max_err: f32 = 0.0;
        for (0..out_ref.len) |i| {
            try std.testing.expect(!std.math.isNan(out_fa2[i]));
            const diff = @abs(out_ref[i] - out_fa2[i]);
            if (diff > max_err) max_err = diff;
        }
        try std.testing.expect(max_err < 5e-4);
    }
}

test "vectorized moe unbucket combine v4f32 matches scalar bit-for-bit" {
    const a = std.testing.allocator;
    const rows: usize = 5;
    const topk: usize = 8;
    const h_cases = [_]usize{ 1, 3, 4, 255, 256, 257, 259, HIDDEN_SIZE };
    var rng: u32 = 0x243F6A88;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    var inv_pos: [rows * topk]usize = undefined;
    var r_w: [rows * topk]f32 = undefined;
    for (0..rows * topk) |i| {
        inv_pos[i] = (i * 13 + 7) % (rows * topk);
        r_w[i] = nextF32(&rng);
    }
    for (h_cases) |h_dim| {
        const down = try a.alloc(f32, rows * topk * h_dim);
        defer a.free(down);
        const out_sc = try a.alloc(f32, rows * h_dim);
        defer a.free(out_sc);
        const out_v4 = try a.alloc(f32, rows * h_dim);
        defer a.free(out_v4);
        for (0..down.len) |i| down[i] = nextF32(&rng);
        for (0..rows) |row| {
            for (0..h_dim) |d| {
                var acc: f32 = 0.0;
                for (0..topk) |k| {
                    const idx = row * topk + k;
                    acc = @mulAdd(f32, r_w[idx], down[inv_pos[idx] * h_dim + d], acc);
                }
                out_sc[row * h_dim + d] = acc;
            }
        }
        // Simulate Grid=(ceilDiv(H, 256), rows, 1), local=(64, 1, 1) with v4f32 fast path + scalar tail.
        const gx = ceilDiv(@intCast(h_dim), VEC_WG_SIZE);
        for (0..rows) |row| {
            for (0..gx) |wg_x| {
                for (0..VEC_WG_SIZE / 4) |lx| {
                    const d0 = (wg_x * (VEC_WG_SIZE / 4) + lx) * 4;
                    if (d0 >= h_dim) continue;
                    if (d0 + 4 <= h_dim) {
                        var acc4 = [4]f32{ 0, 0, 0, 0 };
                        for (0..topk) |k| {
                            const idx = row * topk + k;
                            const wt = r_w[idx];
                            const pos = inv_pos[idx];
                            for (0..4) |ci| {
                                acc4[ci] = @mulAdd(f32, wt, down[pos * h_dim + d0 + ci], acc4[ci]);
                            }
                        }
                        for (0..4) |ci| out_v4[row * h_dim + d0 + ci] = acc4[ci];
                    } else {
                        for (0..(h_dim - d0)) |j| {
                            var acc_s: f32 = 0.0;
                            for (0..topk) |k| {
                                const idx = row * topk + k;
                                acc_s = @mulAdd(f32, r_w[idx], down[inv_pos[idx] * h_dim + d0 + j], acc_s);
                            }
                            out_v4[row * h_dim + d0 + j] = acc_s;
                        }
                    }
                }
            }
        }
        for (0..out_sc.len) |i| try std.testing.expectEqual(out_sc[i], out_v4[i]);
    }
}
