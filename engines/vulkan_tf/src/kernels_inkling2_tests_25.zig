//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_PREFILL_TILE_M = module_owner.ATTN_PREFILL_TILE_M;
const D_REL = module_owner.D_REL;
const HEAD_DIM = module_owner.HEAD_DIM;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const LOG2E_F32 = module_owner.LOG2E_F32;
const REL_EXTENT = module_owner.REL_EXTENT;
test "wave18 attn prefill wmma v4 lds and hoisted ring modulo parity" {
    const a = std.testing.allocator;
    // Verify hoisted ring modulo matches (k0 + kr) % ring bit-for-bit across ring >= 32 (with wrap-around) and all ring < 32.
    const checkRingMod = struct {
        fn run(ring: u32, kv_lo_min: u32, num_tiles: u32) !void {
            const ring_ge32 = ring >= 32;
            var k0_mod: u32 = kv_lo_min % ring;
            const step32_mod: u32 = if (ring_ge32) 32 else (32 % ring);
            var k0: u32 = kv_lo_min;
            for (0..num_tiles) |_| {
                try std.testing.expectEqual(k0 % ring, k0_mod);
                for (0..16) |ld_row0_us| {
                    const ld_row0: u32 = @intCast(ld_row0_us);
                    const kr0_mod: u32 = if (ring_ge32) ld_row0 else (ld_row0 % ring);
                    const kr1_mod: u32 = if (ring_ge32) (ld_row0 + 16) else ((ld_row0 + 16) % ring);
                    for (0..2) |ks_us| {
                        const ks: u32 = @intCast(ks_us);
                        const kr: u32 = ld_row0 + (ks << 4);
                        const kr_mod: u32 = if (ks == 0) kr0_mod else kr1_mod;
                        const raw_slot: u32 = k0_mod + kr_mod;
                        const slot: u32 = if (raw_slot >= ring) raw_slot - ring else raw_slot;
                        try std.testing.expectEqual((k0 + kr) % ring, slot);
                    }
                }
                k0 += 32;
                const next_raw = k0_mod + step32_mod;
                k0_mod = if (next_raw >= ring) next_raw - ring else next_raw;
            }
        }
    }.run;
    const large_rings = [_]u32{ 32, 33, 48, 64, 96, 128, 512, 513, 4096 };
    const large_starts = [_]u32{ 0, 1, 15, 31, 32, 33, 47, 63, 95, 127, 499, 500, 511, 512, 1023, 4090, 9999 };
    for (large_rings) |ring| {
        for (large_starts) |start| {
            try checkRingMod(ring, start, 20);
        }
    }
    const small_starts = [_]u32{ 0, 1, 5, 13, 16, 17, 31, 32, 63, 100, 255 };
    for (1..32) |ring_us| {
        const ring: u32 = @intCast(ring_us);
        for (small_starts) |start| {
            try checkRingMod(ring, start, 10);
        }
    }
    // End-to-end simulation of V4 128-bit v4u32 LDS arrays (shared_q, shared_kv) and hoisted modulo vs scalar FP32 reference.
    var rng: u32 = 0x9E3779B9;
    const nextF16 = struct {
        fn f(s: *u32) f16 {
            s.* = s.* *% 1664525 +% 1013904223;
            return @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.5);
        }
    }.f;
    const pack8F16 = struct {
        fn f(src: []const f16) [4]u32 {
            var out: [4]u32 = undefined;
            for (0..4) |wi| {
                const lo: u32 = @as(u16, @bitCast(src[wi * 2]));
                const hi: u32 = @as(u16, @bitCast(src[wi * 2 + 1]));
                out[wi] = lo | (hi << 16);
            }
            return out;
        }
    }.f;
    const readLdsV4F16 = struct {
        fn f(lds: []const [4]u32, base_v4: usize, stride_v4: usize, row: usize, col: usize, comptime col_major: bool) f32 {
            const major = if (col_major) col else row;
            const minor = if (col_major) row else col;
            const v4_idx = base_v4 + major * stride_v4 + (minor >> 3);
            const lane_in_v4 = minor & 7;
            const word = lds[v4_idx][lane_in_v4 >> 1];
            const hbits: u16 = @truncate(if ((lane_in_v4 & 1) == 0) word else (word >> 16));
            return @floatCast(@as(f16, @bitCast(hbits)));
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
        .{ .rows = 35, .pos0 = 110, .ring = 128, .window = 64, .has_rel = true },
        .{ .rows = 48, .pos0 = 20, .ring = 32, .window = 32, .has_rel = true },
        .{ .rows = 40, .pos0 = 23, .ring = 17, .window = 16, .has_rel = true },
        .{ .rows = 25, .pos0 = 5, .ring = 29, .window = 24, .has_rel = false },
    };
    const rel_bias_h = try a.alloc(f16, REL_EXTENT * D_REL);
    defer a.free(rel_bias_h);
    for (0..rel_bias_h.len) |i| rel_bias_h[i] = nextF16(&rng);
    for (cases) |tc| {
        const total_kv = tc.pos0 + tc.rows;
        const q_h = try a.alloc(f16, tc.rows * HEAD_DIM);
        defer a.free(q_h);
        const r_h = try a.alloc(f16, tc.rows * D_REL);
        defer a.free(r_h);
        const k_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(k_cache_h);
        const v_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(v_cache_h);
        const gate = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(gate);
        const sink = try a.alloc(f32, tc.rows);
        defer a.free(sink);
        const scores = try a.alloc(f32, total_kv);
        defer a.free(scores);
        const out_ref = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_ref);
        const out_v4 = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_v4);
        for (0..q_h.len) |i| q_h[i] = nextF16(&rng);
        for (0..r_h.len) |i| r_h[i] = nextF16(&rng);
        for (0..k_cache_h.len) |i| k_cache_h[i] = nextF16(&rng);
        for (0..v_cache_h.len) |i| v_cache_h[i] = nextF16(&rng);
        for (0..gate.len) |i| gate[i] = @floatCast(nextF16(&rng));
        for (0..sink.len) |i| sink[i] = @floatCast(nextF16(&rng));
        for (0..tc.rows) |row| {
            const pos = tc.pos0 + row;
            const kv_hi = pos + 1;
            const kv_lo: usize = if (tc.window > 0 and kv_hi > tc.window) kv_hi - tc.window else 0;
            var max_s: f32 = sink[row] * LOG2E_F32;
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                var dot_qk: f32 = 0.0;
                for (0..HEAD_DIM) |d| dot_qk += @as(f32, @floatCast(q_h[row * HEAD_DIM + d])) * @as(f32, @floatCast(k_cache_h[sl * HEAD_DIM + d]));
                var rb: f32 = 0.0;
                const dist = pos - kp;
                if (tc.has_rel and dist < REL_EXTENT) {
                    for (0..D_REL) |ri| rb += @as(f32, @floatCast(r_h[row * D_REL + ri])) * @as(f32, @floatCast(rel_bias_h[dist * D_REL + ri]));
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
                for (0..HEAD_DIM) |d| acc[d] += p_f32 * @as(f32, @floatCast(v_cache_h[sl * HEAD_DIM + d]));
            }
            for (0..HEAD_DIM) |d| {
                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                out_ref[row * HEAD_DIM + d] = (acc[d] / denom) * sig;
            }
        }
        const q_stride_v4: usize = 17;
        const kv_stride_v4: usize = 17;
        const rb_kv_stride_v4: usize = 3;
        var q0: usize = 0;
        while (q0 < tc.rows) : (q0 += ATTN_PREFILL_TILE_M) {
            const q_count = @min(@as(usize, ATTN_PREFILL_TILE_M), tc.rows - q0);
            const pos_first = tc.pos0 + q0;
            const kv_hi_first = pos_first + 1;
            const kv_lo_min: usize = if (tc.window > 0 and kv_hi_first > tc.window) kv_hi_first - tc.window else 0;
            const kv_hi_max = pos_first + q_count;
            var shared_q_v4 = std.mem.zeroes([32 * q_stride_v4][4]u32);
            var shared_kv_v4 = std.mem.zeroes([32 * kv_stride_v4][4]u32);
            var shared_r = std.mem.zeroes([32][D_REL]f16);
            for (0..256) |tid| {
                const ld_row0 = tid >> 4;
                const ld_col_v4 = tid & 15;
                const ld_col = ld_col_v4 << 3;
                for (0..2) |qs| {
                    const qr = ld_row0 + (qs << 4);
                    if (qr < q_count) {
                        shared_q_v4[qr * q_stride_v4 + ld_col_v4] = pack8F16(q_h[(q0 + qr) * HEAD_DIM + ld_col ..][0..8]);
                        const rc = tid & 15;
                        shared_r[qr][rc] = if (tc.has_rel) r_h[(q0 + qr) * D_REL + rc] else 0;
                    } else {
                        shared_q_v4[qr * q_stride_v4 + ld_col_v4] = .{ 0, 0, 0, 0 };
                    }
                }
            }
            var m_arr: [32]f32 = @splat(-1e30);
            var l_arr: [32]f32 = @splat(0.0);
            var o_acc: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);
            const ring_ge32 = tc.ring >= 32;
            var k0_mod: usize = kv_lo_min % tc.ring;
            const step32_mod: usize = if (ring_ge32) 32 else (32 % tc.ring);
            var k0: usize = kv_lo_min;
            while (k0 < kv_hi_max) : (k0 += 32) {
                const tile_end = @min(k0 + 32, kv_hi_max);
                const tile_len = tile_end - k0;
                // Load K into shared_kv_v4 using exact hoisted ring modulo and single v4u32 stores.
                for (0..256) |tid| {
                    const ld_row0 = tid >> 4;
                    const ld_col_v4 = tid & 15;
                    const ld_col = ld_col_v4 << 3;
                    const kr0_mod = if (ring_ge32) ld_row0 else (ld_row0 % tc.ring);
                    const kr1_mod = if (ring_ge32) (ld_row0 + 16) else ((ld_row0 + 16) % tc.ring);
                    for (0..2) |ks| {
                        const kr = ld_row0 + (ks << 4);
                        if (kr < tile_len) {
                            const raw_slot = k0_mod + (if (ks == 0) kr0_mod else kr1_mod);
                            const slot_k = if (raw_slot >= tc.ring) raw_slot - tc.ring else raw_slot;
                            shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = pack8F16(k_cache_h[slot_k * HEAD_DIM + ld_col ..][0..8]);
                        } else {
                            shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = .{ 0, 0, 0, 0 };
                        }
                    }
                }
                // Step 2: Q @ K^T reading shared_q_v4 (row_major, stride 17) and shared_kv_v4 (col_major, stride 17).
                var s_tile = std.mem.zeroes([32][32]f32);
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const kh_s = (ly >> 1) & 1;
                    const ks_half = ly & 1;
                    const qk_q_row0 = (qm * 16) * q_stride_v4;
                    const qk_k_row0 = (kh_s * 16) * kv_stride_v4;
                    const qk_d_start = ks_half << 3;
                    for (0..4) |ks| {
                        const k_off_v4 = qk_d_start + (ks << 1);
                        for (0..16) |r| {
                            for (0..16) |c| {
                                var acc: f32 = 0.0;
                                for (0..16) |k| {
                                    const qv = readLdsV4F16(&shared_q_v4, qk_q_row0 + k_off_v4, q_stride_v4, r, k, false);
                                    const kv = readLdsV4F16(&shared_kv_v4, qk_k_row0 + k_off_v4, kv_stride_v4, k, c, true);
                                    acc += qv * kv;
                                }
                                s_tile[qm * 16 + r][kh_s * 16 + c] += acc;
                            }
                        }
                    }
                }
                for (0..32) |r| {
                    for (0..32) |c| s_tile[r][c] *= INV_SQRT_HEAD_DIM_F32;
                }
                // Step 2b: Load B_rel into shared_kv_v4 (stride 3 v4u32) and compute R @ B_rel^T.
                const max_k_pos = tile_end - 1;
                const d_lo: usize = if (pos_first > max_k_pos) pos_first - max_k_pos else 0;
                const d_hi: usize = (kv_hi_max - 1) - k0;
                const tile_has_rel = tc.has_rel and (d_lo < REL_EXTENT);
                var rb_mat = std.mem.zeroes([32][64]f32);
                if (tile_has_rel) {
                    const d_end = @min(d_hi + 1, @as(usize, REL_EXTENT));
                    const n_dist = d_end - d_lo;
                    for (0..128) |tid| {
                        const rb_r_idx = tid >> 1;
                        const rb_col_v4 = tid & 1;
                        const rb_col = rb_col_v4 << 3;
                        if (rb_r_idx < n_dist) {
                            shared_kv_v4[rb_r_idx * rb_kv_stride_v4 + rb_col_v4] = pack8F16(rel_bias_h[(d_lo + rb_r_idx) * D_REL + rb_col ..][0..8]);
                        } else {
                            shared_kv_v4[rb_r_idx * rb_kv_stride_v4 + rb_col_v4] = .{ 0, 0, 0, 0 };
                        }
                    }
                    for (0..8) |ly| {
                        const qm = ly >> 2;
                        const qn = ly & 3;
                        for (0..16) |r| {
                            for (0..16) |c| {
                                var acc: f32 = 0.0;
                                for (0..16) |k| {
                                    const rv: f32 = @floatCast(shared_r[qm * 16 + r][k]);
                                    const bv = readLdsV4F16(&shared_kv_v4, qn * (16 * rb_kv_stride_v4), rb_kv_stride_v4, k, c, true);
                                    acc += rv * bv;
                                }
                                rb_mat[qm * 16 + r][qn * 16 + c] = acc;
                            }
                        }
                    }
                }
                // Step 3: Online softmax + load V into shared_kv_v4 using hoisted ring modulo.
                var p_arr = std.mem.zeroes([32][32]f16);
                var alpha_arr: [32]f32 = @splat(1.0);
                for (0..32) |qr| {
                    const pos_q = pos_first + qr;
                    const kv_hi_q = pos_q + 1;
                    const kv_lo_q: usize = if (tc.window > 0 and kv_hi_q > tc.window) kv_hi_q - tc.window else 0;
                    var row_m: f32 = -1e30;
                    var any_valid = false;
                    var s2_row: [32]f32 = @splat(-1e30);
                    var valid_row: [32]bool = @splat(false);
                    for (0..32) |lx| {
                        const kp = k0 + lx;
                        const valid = (qr < q_count) and (lx < tile_len) and (kp <= pos_q) and (kp >= kv_lo_q);
                        valid_row[lx] = valid;
                        var rb_v: f32 = 0.0;
                        if (valid and tile_has_rel) {
                            const dist = pos_q - kp;
                            if (dist < REL_EXTENT) rb_v = rb_mat[qr][dist - d_lo];
                        }
                        const s2 = (s_tile[qr][lx] + rb_v) * LOG2E_F32;
                        s2_row[lx] = s2;
                        if (valid) {
                            any_valid = true;
                            if (s2 > row_m) row_m = s2;
                        }
                    }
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
                for (0..256) |tid| {
                    const ld_row0 = tid >> 4;
                    const ld_col_v4 = tid & 15;
                    const ld_col = ld_col_v4 << 3;
                    const kr0_mod = if (ring_ge32) ld_row0 else (ld_row0 % tc.ring);
                    const kr1_mod = if (ring_ge32) (ld_row0 + 16) else ((ld_row0 + 16) % tc.ring);
                    for (0..2) |vs| {
                        const kr = ld_row0 + (vs << 4);
                        if (kr < tile_len) {
                            const raw_slot = k0_mod + (if (vs == 0) kr0_mod else kr1_mod);
                            const slot_v = if (raw_slot >= tc.ring) raw_slot - tc.ring else raw_slot;
                            shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = pack8F16(v_cache_h[slot_v * HEAD_DIM + ld_col ..][0..8]);
                        } else {
                            shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = .{ 0, 0, 0, 0 };
                        }
                    }
                }
                // Step 4: Rescale O + P @ V reading shared_kv_v4 (row_major, stride 17, v_col0 = qn*4, v_col1 = qn*4 + 2).
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    const qm_row0 = qm * 16;
                    if (k0 > kv_lo_min) {
                        for (0..2) |ti| {
                            for (0..16) |lr| {
                                for (0..16) |lc| o_acc[ly][ti][lr][lc] *= alpha_arr[qm_row0 + lr];
                            }
                        }
                    }
                    const v_col0_v4 = qn << 2;
                    const v_col1_v4 = v_col0_v4 + 2;
                    for (0..2) |pks| {
                        const p_off = pks << 4;
                        const v_row_base = p_off * kv_stride_v4;
                        for (0..16) |lr| {
                            for (0..16) |lc| {
                                var a0 = o_acc[ly][0][lr][lc];
                                var a1 = o_acc[ly][1][lr][lc];
                                for (0..16) |k| {
                                    const pf: f32 = @floatCast(p_arr[qm_row0 + lr][p_off + k]);
                                    const vv0 = readLdsV4F16(&shared_kv_v4, v_row_base + v_col0_v4, kv_stride_v4, k, lc, false);
                                    const vv1 = readLdsV4F16(&shared_kv_v4, v_row_base + v_col1_v4, kv_stride_v4, k, lc, false);
                                    a0 += pf * vv0;
                                    a1 += pf * vv1;
                                }
                                o_acc[ly][0][lr][lc] = a0;
                                o_acc[ly][1][lr][lc] = a1;
                            }
                        }
                    }
                }
                const next_raw = k0_mod + step32_mod;
                k0_mod = if (next_raw >= tc.ring) next_raw - tc.ring else next_raw;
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
                        for (0..16) |lc| {
                            const d = col0 + lc;
                            const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                            out_v4[row * HEAD_DIM + d] = (o_acc[ly][ti][lr][lc] * sc_arr[qr]) * sig;
                        }
                    }
                }
            }
        }
        var max_err: f32 = 0.0;
        for (0..out_ref.len) |i| {
            const diff = @abs(out_ref[i] - out_v4[i]);
            if (diff > max_err) max_err = diff;
        }
        try std.testing.expect(max_err < 5e-4);
    }
}
