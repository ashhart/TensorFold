//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_PREFILL_TILE_M = module_owner.ATTN_PREFILL_TILE_M;
const D_REL = module_owner.D_REL;
const HEAD_DIM = module_owner.HEAD_DIM;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const LOG2E_F32 = module_owner.LOG2E_F32;
const REL_EXTENT = module_owner.REL_EXTENT;
const verifyBn64RangeChecks = module_owner.verifyBn64RangeChecks;
test "wave20 attn prefill wmma bn64 aliased v4u32 lds scalar any_valid and ring parity" {
    const a = std.testing.allocator;
    try verifyBn64RangeChecks();
    // End-to-end simulation of the exact single aliased shared_kv_v4[64 * 17] layout across all phases vs FP32 reference.
    var rng: u32 = 0x243F6A88;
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
            const lane = minor & 7;
            const word = lds[v4_idx][lane >> 1];
            const hbits: u16 = @truncate(if ((lane & 1) == 0) word else (word >> 16));
            return @floatCast(@as(f16, @bitCast(hbits)));
        }
    }.f;
    const extractLaneU32 = struct {
        fn f(vec: [4]u32, sub_idx: usize) u32 {
            const is_odd = (sub_idx & 1) != 0;
            const is_hi = sub_idx >= 2;
            const lo01 = if (is_odd) vec[1] else vec[0];
            const hi23 = if (is_odd) vec[3] else vec[2];
            return if (is_hi) hi23 else lo01;
        }
    }.f;
    const Case = struct {
        rows: usize,
        pos0: usize,
        ring: usize,
        window: usize,
        has_rel: bool,
        out_f16: bool,
    };
    const cases = [_]Case{
        .{ .rows = 16, .pos0 = 0, .ring = 512, .window = 0, .has_rel = true, .out_f16 = false },
        .{ .rows = 16, .pos0 = 505, .ring = 512, .window = 512, .has_rel = true, .out_f16 = true },
        .{ .rows = 32, .pos0 = 0, .ring = 64, .window = 0, .has_rel = true, .out_f16 = true },
        .{ .rows = 65, .pos0 = 120, .ring = 512, .window = 0, .has_rel = true, .out_f16 = false },
        .{ .rows = 65, .pos0 = 1050, .ring = 128, .window = 0, .has_rel = true, .out_f16 = false },
        .{ .rows = 130, .pos0 = 960, .ring = 512, .window = 512, .has_rel = true, .out_f16 = true },
        .{ .rows = 130, .pos0 = 960, .ring = 512, .window = 512, .has_rel = true, .out_f16 = false },
        .{ .rows = 65, .pos0 = 40, .ring = 17, .window = 0, .has_rel = false, .out_f16 = false },
        .{ .rows = 32, .pos0 = 20, .ring = 7, .window = 32, .has_rel = true, .out_f16 = true },
    };
    const rel_bias_h = try a.alloc(f16, REL_EXTENT * D_REL);
    defer a.free(rel_bias_h);
    for (0..rel_bias_h.len) |i| rel_bias_h[i] = nextF16(&rng);
    var saw_max_span_95 = false;
    var saw_rel_clip = false;
    var saw_rel_skip = false;
    var saw_rescale_skip = false;
    var saw_f16_out = false;
    var saw_f32_out = false;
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
        const out_bn64 = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_bn64);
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
        const p_stride: usize = 72;
        const rb_base_v4: usize = 768;
        const rb_stride_v4: usize = 3;
        const rb_mat_stride_v4: usize = 24;
        var q0: usize = 0;
        while (q0 < tc.rows) : (q0 += ATTN_PREFILL_TILE_M) {
            const q_count = @min(@as(usize, ATTN_PREFILL_TILE_M), tc.rows - q0);
            const pos_first = tc.pos0 + q0;
            const kv_hi_first = pos_first + 1;
            const kv_lo_min: usize = if (tc.window > 0 and kv_hi_first > tc.window) kv_hi_first - tc.window else 0;
            const kv_hi_max = pos_first + q_count;
            var shared_q = std.mem.zeroes([32 * q_stride_v4][4]u32);
            var shared_kv_v4 = std.mem.zeroes([64 * kv_stride_v4][4]u32);
            var shared_r = std.mem.zeroes([32][D_REL]f16);
            var shared_p = std.mem.zeroes([32 * p_stride]f16);
            var shared_m: [32]f32 = @splat(-1e30);
            var shared_l: [32]f32 = @splat(0.0);
            var shared_alpha: [32]f32 = @splat(1.0);
            var o_acc: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);
            for (0..256) |tid| {
                const ld_row0 = tid >> 4;
                const ld_col_v4 = tid & 15;
                const ld_col = ld_col_v4 << 3;
                const rc = tid & 15;
                for (0..2) |qs| {
                    const qr = ld_row0 + (qs << 4);
                    if (qr < q_count) {
                        shared_q[qr * q_stride_v4 + ld_col_v4] = pack8F16(q_h[(q0 + qr) * HEAD_DIM + ld_col ..][0..8]);
                        shared_r[qr][rc] = if (tc.has_rel) r_h[(q0 + qr) * D_REL + rc] else 0;
                    }
                }
            }
            var k0_mod: usize = kv_lo_min % tc.ring;
            const step64_mod: usize = if (tc.ring >= 64) 64 else (64 % tc.ring);
            const step16_mod: usize = if (tc.ring >= 16) 16 else (16 % tc.ring);
            var k0: usize = kv_lo_min;
            while (k0 < kv_hi_max) : (k0 += 64) {
                const tile_end = @min(k0 + 64, kv_hi_max);
                const tile_len = tile_end - k0;
                // Step 1: Cooperative load K[64, 128] into shared_kv_v4 (4x ds_store_b128, stride 17 v4u32).
                for (0..256) |tid| {
                    const ld_row0 = tid >> 4;
                    const ld_col_v4 = tid & 15;
                    const ld_col = ld_col_v4 << 3;
                    const kr0_mod = if (tc.ring >= 16) ld_row0 else (ld_row0 % tc.ring);
                    const raw0 = k0_mod + kr0_mod;
                    var slot = if (raw0 >= tc.ring) raw0 - tc.ring else raw0;
                    for (0..4) |ks| {
                        const kr = ld_row0 + (ks << 4);
                        shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = if (kr < tile_len) pack8F16(k_cache_h[slot * HEAD_DIM + ld_col ..][0..8]) else .{ 0, 0, 0, 0 };
                        const next_s = slot + step16_mod;
                        slot = if (next_s >= tc.ring) next_s - tc.ring else next_s;
                    }
                }
                // Step 2: 8-wave zero-Split-K WMMA S[32, 64] = Q @ K^T -> shared_kv_v4[0..511] (stride 4) -> VGPRs via extractLaneU32.
                var s_wave_acc = std.mem.zeroes([8][16][16]f32);
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    const q_row0 = (qm * 16) * q_stride_v4;
                    const k_row0 = (qn * 16) * kv_stride_v4;
                    for (0..8) |d_step| {
                        const d_off_v4 = d_step << 1;
                        for (0..16) |r| {
                            for (0..16) |c| {
                                var acc: f32 = 0.0;
                                for (0..16) |k| {
                                    const qv = readLdsV4F16(&shared_q, q_row0 + d_off_v4, q_stride_v4, r, k, false);
                                    const kv = readLdsV4F16(&shared_kv_v4, k_row0 + d_off_v4, kv_stride_v4, k, c, true);
                                    acc += qv * kv;
                                }
                                s_wave_acc[ly][r][c] += acc;
                            }
                        }
                    }
                }
                for (0..8) |ly| {
                    const base_v4 = ly << 6;
                    for (0..16) |r| {
                        for (0..4) |c4| {
                            for (0..4) |sub| shared_kv_v4[base_v4 + r * 4 + c4][sub] = @bitCast(s_wave_acc[ly][r][c4 * 4 + sub]);
                        }
                    }
                }
                var s_lo = std.mem.zeroes([8][32][4]f32);
                var s_hi = std.mem.zeroes([8][32][4]f32);
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    const lr_base = qn << 2;
                    for (0..32) |lx| {
                        const qn_lo = lx >> 4;
                        const lc_v4 = (lx >> 2) & 3;
                        const lc_sub = lx & 3;
                        const src_lo_base = (qm << 8) + (qn_lo << 6) + lc_v4;
                        const folded_base = (qm << 8) + (qn_lo << 6) + (qn << 4) + lc_v4;
                        for (0..4) |ri| {
                            const lr_r = lr_base + ri;
                            const slot_lo_v4 = src_lo_base + (lr_r << 2);
                            const slot_hi_v4 = slot_lo_v4 + 128;
                            try std.testing.expectEqual(slot_lo_v4, folded_base + ri * 4);
                            try std.testing.expectEqual(slot_hi_v4, folded_base + 128 + ri * 4);
                            try std.testing.expect(slot_hi_v4 < 512);
                            try std.testing.expectEqual(extractLaneU32(shared_kv_v4[slot_lo_v4], lc_sub), shared_kv_v4[slot_lo_v4][lc_sub]);
                            try std.testing.expectEqual(extractLaneU32(shared_kv_v4[slot_hi_v4], lc_sub), shared_kv_v4[slot_hi_v4][lc_sub]);
                            s_lo[ly][lx][ri] = @as(f32, @bitCast(shared_kv_v4[slot_lo_v4][lc_sub])) * INV_SQRT_HEAD_DIM_F32;
                            s_hi[ly][lx][ri] = @as(f32, @bitCast(shared_kv_v4[slot_hi_v4][lc_sub])) * INV_SQRT_HEAD_DIM_F32;
                        }
                    }
                }
                // Step 2b: Conditional B_rel[0..95, 16] into shared_kv_v4[768..1055] (stride 3) + 2-pass M[32, 96] into [0..767] (stride 24).
                const max_k_pos = tile_end - 1;
                const d_lo: usize = if (pos_first > max_k_pos) pos_first - max_k_pos else 0;
                const d_hi: usize = (kv_hi_max - 1) - k0;
                const tile_has_rel = tc.has_rel and (d_lo < REL_EXTENT);
                if (tc.has_rel and !tile_has_rel) saw_rel_skip = true;
                if (tile_has_rel) {
                    const d_end = @min(d_hi + 1, @as(usize, REL_EXTENT));
                    const n_dist = d_end - d_lo;
                    try std.testing.expect(n_dist >= 1 and n_dist <= 95);
                    if (n_dist == 95) saw_max_span_95 = true;
                    if (d_hi + 1 > REL_EXTENT) saw_rel_clip = true;
                    for (0..192) |tid| {
                        const rb_r = tid >> 1;
                        const rb_col_v4 = tid & 1;
                        const rb_col = rb_col_v4 << 3;
                        const dst_v4 = rb_base_v4 + rb_r * rb_stride_v4 + rb_col_v4;
                        try std.testing.expect(dst_v4 >= 768 and dst_v4 < 1056);
                        shared_kv_v4[dst_v4] = if (rb_r < n_dist) pack8F16(rel_bias_h[(d_lo + rb_r) * D_REL + rb_col ..][0..8]) else .{ 0, 0, 0, 0 };
                    }
                    for (0..8) |ly| {
                        const qm = ly >> 2;
                        const qn = ly & 3;
                        const qm_row0 = qm * 16;
                        const b1_base = rb_base_v4 + qn * (16 * rb_stride_v4);
                        for (0..16) |r| {
                            for (0..16) |c| {
                                var acc: f32 = 0.0;
                                for (0..16) |k| acc += @as(f32, @floatCast(shared_r[qm_row0 + r][k])) * readLdsV4F16(&shared_kv_v4, b1_base, rb_stride_v4, k, c, true);
                                const dst_v4 = (qm_row0 + r) * rb_mat_stride_v4 + (qn << 2) + (c >> 2);
                                try std.testing.expect(dst_v4 < 768);
                                shared_kv_v4[dst_v4][c & 3] = @bitCast(acc);
                            }
                        }
                        if (qn < 2) {
                            const nb2 = qn + 4;
                            const b2_base = rb_base_v4 + nb2 * (16 * rb_stride_v4);
                            for (0..16) |r| {
                                for (0..16) |c| {
                                    var acc: f32 = 0.0;
                                    for (0..16) |k| acc += @as(f32, @floatCast(shared_r[qm_row0 + r][k])) * readLdsV4F16(&shared_kv_v4, b2_base, rb_stride_v4, k, c, true);
                                    const dst_v4 = (qm_row0 + r) * rb_mat_stride_v4 + (nb2 << 2) + (c >> 2);
                                    try std.testing.expect(dst_v4 < 768);
                                    shared_kv_v4[dst_v4][c & 3] = @bitCast(acc);
                                }
                            }
                        }
                    }
                }
                // Step 3: Online softmax with scalar any_valid and extractLaneU32 relative bias reads.
                for (0..8) |ly| {
                    for (0..4) |ri| {
                        const qr = ly * 4 + ri;
                        const qr_ok = qr < q_count;
                        const pos_q = pos_first + qr;
                        const kv_hi_q = pos_q + 1;
                        const kv_lo_q: usize = if (tc.window > 0 and kv_hi_q > tc.window) kv_hi_q - tc.window else 0;
                        var row_m: f32 = -1e30;
                        var ref_any_valid = false;
                        var s2_0: [32]f32 = @splat(-1e30);
                        var s2_1: [32]f32 = @splat(-1e30);
                        var v0: [32]bool = @splat(false);
                        var v1: [32]bool = @splat(false);
                        for (0..32) |lx| {
                            const kp0 = k0 + lx;
                            const kp1 = k0 + lx + 32;
                            v0[lx] = qr_ok and (kp0 <= pos_q) and (kp0 >= kv_lo_q);
                            v1[lx] = qr_ok and (kp1 <= pos_q) and (kp1 >= kv_lo_q);
                            try std.testing.expectEqual(qr_ok and (lx < tile_len) and (kp0 <= pos_q) and (kp0 >= kv_lo_q), v0[lx]);
                            try std.testing.expectEqual(qr_ok and (lx + 32 < tile_len) and (kp1 <= pos_q) and (kp1 >= kv_lo_q), v1[lx]);
                            var rb0: f32 = 0.0;
                            if (v0[lx] and tile_has_rel) {
                                const dist0 = pos_q - kp0;
                                if (dist0 < REL_EXTENT) {
                                    const d_off0 = dist0 - d_lo;
                                    rb0 = @bitCast(shared_kv_v4[qr * rb_mat_stride_v4 + (d_off0 >> 2)][d_off0 & 3]);
                                }
                            }
                            var rb1: f32 = 0.0;
                            if (v1[lx] and tile_has_rel) {
                                const dist1 = pos_q - kp1;
                                if (dist1 < REL_EXTENT) {
                                    const d_off1 = dist1 - d_lo;
                                    rb1 = @bitCast(shared_kv_v4[qr * rb_mat_stride_v4 + (d_off1 >> 2)][d_off1 & 3]);
                                }
                            }
                            s2_0[lx] = (s_lo[ly][lx][ri] + rb0) * LOG2E_F32;
                            s2_1[lx] = (s_hi[ly][lx][ri] + rb1) * LOG2E_F32;
                            if (v0[lx]) {
                                ref_any_valid = true;
                                row_m = @max(row_m, s2_0[lx]);
                            }
                            if (v1[lx]) {
                                ref_any_valid = true;
                                row_m = @max(row_m, s2_1[lx]);
                            }
                        }
                        const any_valid = qr_ok and (k0 <= pos_q) and (tile_end > kv_lo_q);
                        try std.testing.expectEqual(ref_any_valid, any_valid);
                        const has_prev = shared_l[qr] > 0.0;
                        const cand_m = if (has_prev) @max(shared_m[qr], row_m) else row_m;
                        const new_m = if (any_valid) cand_m else shared_m[qr];
                        const alpha: f32 = if (any_valid) (if (has_prev) @exp2(shared_m[qr] - cand_m) else 0.0) else 1.0;
                        var row_p: f32 = 0.0;
                        for (0..32) |lx| {
                            const p0: f32 = if (v0[lx]) @exp2(s2_0[lx] - new_m) else 0.0;
                            const p1: f32 = if (v1[lx]) @exp2(s2_1[lx] - new_m) else 0.0;
                            row_p += p0 + p1;
                            shared_p[qr * p_stride + lx] = @floatCast(p0);
                            shared_p[qr * p_stride + lx + 32] = @floatCast(p1);
                        }
                        shared_m[qr] = new_m;
                        if (any_valid) shared_l[qr] = shared_l[qr] * alpha + row_p;
                        shared_alpha[qr] = alpha;
                    }
                }
                // Step 4a: Straight-line 4x vectorized v4f32 O rescale skip reusing shared_kv_v4[ly * 64 .. +64].
                if (k0 > kv_lo_min) {
                    for (0..8) |ly| {
                        const qm = ly >> 2;
                        const qm_row0 = qm * 16;
                        var need_rs = false;
                        for (0..16) |lr| {
                            if (shared_alpha[qm_row0 + lr] < 1.0) need_rs = true;
                        }
                        if (!need_rs) {
                            saw_rescale_skip = true;
                            continue;
                        }
                        const base_v4 = ly << 6;
                        for (0..2) |ti| {
                            for (0..16) |lr| {
                                for (0..4) |c4| {
                                    for (0..4) |sub| shared_kv_v4[base_v4 + lr * 4 + c4][sub] = @bitCast(o_acc[ly][ti][lr][c4 * 4 + sub]);
                                }
                            }
                            for (0..32) |lx| {
                                const rs_r0 = lx >> 2;
                                const a0 = shared_alpha[qm_row0 + rs_r0];
                                const a1 = shared_alpha[qm_row0 + rs_r0 + 8];
                                for (0..4) |sub| {
                                    const v0_f: f32 = @bitCast(shared_kv_v4[base_v4 + lx][sub]);
                                    const v1_f: f32 = @bitCast(shared_kv_v4[base_v4 + lx + 32][sub]);
                                    shared_kv_v4[base_v4 + lx][sub] = @bitCast(v0_f * a0);
                                    shared_kv_v4[base_v4 + lx + 32][sub] = @bitCast(v1_f * a1);
                                }
                            }
                            for (0..16) |lr| {
                                for (0..4) |c4| {
                                    for (0..4) |sub| o_acc[ly][ti][lr][c4 * 4 + sub] = @bitCast(shared_kv_v4[base_v4 + lr * 4 + c4][sub]);
                                }
                            }
                        }
                    }
                }
                // Step 4b: Cooperative load V[64, 128] into shared_kv_v4 (4x ds_store_b128) + 8-wave P[32, 64] @ V[64, 128].
                for (0..256) |tid| {
                    const ld_row0 = tid >> 4;
                    const ld_col_v4 = tid & 15;
                    const ld_col = ld_col_v4 << 3;
                    const kr0_mod = if (tc.ring >= 16) ld_row0 else (ld_row0 % tc.ring);
                    const raw0 = k0_mod + kr0_mod;
                    var slot = if (raw0 >= tc.ring) raw0 - tc.ring else raw0;
                    for (0..4) |vs| {
                        const kr = ld_row0 + (vs << 4);
                        shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = if (kr < tile_len) pack8F16(v_cache_h[slot * HEAD_DIM + ld_col ..][0..8]) else .{ 0, 0, 0, 0 };
                        const next_s = slot + step16_mod;
                        slot = if (next_s >= tc.ring) next_s - tc.ring else next_s;
                    }
                }
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    const qm_row0 = qm * 16;
                    const v_col0_v4 = qn << 2;
                    const v_col1_v4 = v_col0_v4 + 2;
                    for (0..4) |pks| {
                        const p_off = pks << 4;
                        const v_row_base_v4 = p_off * kv_stride_v4;
                        for (0..16) |lr| {
                            for (0..16) |lc| {
                                var a0 = o_acc[ly][0][lr][lc];
                                var a1 = o_acc[ly][1][lr][lc];
                                for (0..16) |k| {
                                    const pf: f32 = @floatCast(shared_p[(qm_row0 + lr) * p_stride + p_off + k]);
                                    const vv0 = readLdsV4F16(&shared_kv_v4, v_row_base_v4 + v_col0_v4, kv_stride_v4, k, lc, false);
                                    const vv1 = readLdsV4F16(&shared_kv_v4, v_row_base_v4 + v_col1_v4, kv_stride_v4, k, lc, false);
                                    a0 += pf * vv0;
                                    a1 += pf * vv1;
                                }
                                o_acc[ly][0][lr][lc] = a0;
                                o_acc[ly][1][lr][lc] = a1;
                            }
                        }
                    }
                }
                const next_k0 = k0_mod + step64_mod;
                k0_mod = if (next_k0 >= tc.ring) next_k0 - tc.ring else next_k0;
            }
            // Epilogue: sink merge + gate + 1x ds_load_b128 on wave-private shared_kv_v4[ly * 64 .. +64] + optional FP16 packing.
            for (0..q_count) |qr| {
                const row = q0 + qr;
                const m_sink = sink[row] * LOG2E_F32;
                const has_ol = shared_l[qr] > 0.0;
                const gm = if (has_ol) @max(m_sink, shared_m[qr]) else m_sink;
                const w_o: f32 = if (has_ol) @exp2(shared_m[qr] - gm) else 0.0;
                const gl = shared_l[qr] * w_o + @exp2(m_sink - gm);
                shared_alpha[qr] = if (gl > 0.0) (w_o / gl) else 0.0;
            }
            for (0..8) |ly| {
                const qm = ly >> 2;
                const qn = ly & 3;
                const base_v4 = ly << 6;
                for (0..2) |ti| {
                    for (0..16) |lr| {
                        for (0..4) |c4| {
                            for (0..4) |sub| shared_kv_v4[base_v4 + lr * 4 + c4][sub] = @bitCast(o_acc[ly][ti][lr][c4 * 4 + sub]);
                        }
                    }
                    for (0..32) |lx| {
                        const lr0 = lx >> 2;
                        const c4_v4 = lx & 3;
                        const c4 = c4_v4 << 2;
                        for (0..2) |es| {
                            const lr = lr0 + (es << 3);
                            const qr = qm * 16 + lr;
                            if (qr >= q_count) continue;
                            const row = q0 + qr;
                            const col0 = qn * 32 + ti * 16 + c4;
                            const o_v4 = shared_kv_v4[base_v4 + (lr << 2) + c4_v4];
                            for (0..4) |ci| {
                                const d = col0 + ci;
                                const o_val: f32 = @bitCast(o_v4[ci]);
                                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                                const val = (o_val * shared_alpha[qr]) * sig;
                                if (tc.out_f16) {
                                    const h_val: f16 = @floatCast(val);
                                    out_bn64[row * HEAD_DIM + d] = @floatCast(h_val);
                                } else {
                                    out_bn64[row * HEAD_DIM + d] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (tc.out_f16) {
            saw_f16_out = true;
        } else {
            saw_f32_out = true;
        }
        var max_err: f32 = 0.0;
        for (0..out_ref.len) |i| {
            const diff = @abs(out_ref[i] - out_bn64[i]);
            if (diff > max_err) max_err = diff;
        }
        try std.testing.expect(max_err < 1e-3);
    }
    try std.testing.expect(saw_max_span_95);
    try std.testing.expect(saw_rel_clip);
    try std.testing.expect(saw_rel_skip);
    try std.testing.expect(saw_rescale_skip);
    try std.testing.expect(saw_f16_out);
    try std.testing.expect(saw_f32_out);
    // Verify Wave 21 ly/lx thread decomposition and 128-bit KV byte-offset identities across all 256 threads.
    for (0..8) |ly| {
        for (0..32) |lx| {
            const tid = (ly << 5) + lx;
            try std.testing.expectEqual(tid >> 4, (ly << 1) + (lx >> 4));
            try std.testing.expectEqual(tid & 15, lx & 15);
            try std.testing.expectEqual(tid < 32, ly == 0);
            try std.testing.expectEqual(tid < 192, ly < 6);
            try std.testing.expectEqual(tid >> 1, (ly << 4) + (lx >> 1));
            try std.testing.expectEqual(tid & 1, lx & 1);
            for (0..33) |qc| {
                try std.testing.expectEqual(tid < qc, ly == 0 and lx < qc);
            }
            const col_v4 = lx & 15;
            for ([_]usize{ 0, 1, 17, 511, 2047 }) |sl| {
                try std.testing.expectEqual(((sl << 7) + (col_v4 << 3)) << 1, ((sl << 4) + col_v4) << 4);
            }
        }
    }
}
