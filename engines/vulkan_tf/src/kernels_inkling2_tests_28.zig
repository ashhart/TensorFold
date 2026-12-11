//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_PREP_PREFILL_UNITS_PER_WG = module_owner.ATTN_PREP_PREFILL_UNITS_PER_WG;
const D_REL = module_owner.D_REL;
const EPS_F32 = module_owner.EPS_F32;
const HEAD_DIM = module_owner.HEAD_DIM;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const LOG_ALPHA_F32 = module_owner.LOG_ALPHA_F32;
const LOG_FLOOR_INV_F32 = module_owner.LOG_FLOOR_INV_F32;
const NUM_HEADS = module_owner.NUM_HEADS;
const NUM_KV_HEADS = module_owner.NUM_KV_HEADS;
const QGRS_REL_OFF = module_owner.QGRS_REL_OFF;
const QGRS_STRIDE = module_owner.QGRS_STRIDE;
const QK_CLIP_F32 = module_owner.QK_CLIP_F32;
const REL_CLIP_F32 = module_owner.REL_CLIP_F32;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const buildInk2AttnPrep = module_owner.buildInk2AttnPrep;
const buildInk2AttnPrepPrefill = module_owner.buildInk2AttnPrepPrefill;
const ceilDiv = module_owner.ceilDiv;
const validateDeepModule = module_owner.validateDeepModule;
test "wave21 8-wave attn prep prefill grid coverage and 0-ulp parity" {
    const a = std.testing.allocator;
    const w1 = try buildInk2AttnPrep(a);
    defer a.free(w1);
    const st1 = try validateDeepModule(a, w1, false);
    try std.testing.expectEqual(@as(u32, 32), st1.local_x);
    try std.testing.expectEqual(@as(u32, 1), st1.local_y);
    try std.testing.expectEqual(@as(u32, 1), st1.local_z);
    try std.testing.expectEqual(@as(u64, 0), st1.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), st1.wg_barrier_count);
    try std.testing.expectEqual(@as(u32, 0), st1.sg_barrier_count);
    const w8 = try buildInk2AttnPrepPrefill(a);
    defer a.free(w8);
    const st8 = try validateDeepModule(a, w8, false);
    try std.testing.expectEqual(@as(u32, 32), st8.local_x);
    try std.testing.expectEqual(@as(u32, 8), st8.local_y);
    try std.testing.expectEqual(@as(u32, 1), st8.local_z);
    try std.testing.expectEqual(@as(u64, 0), st8.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), st8.wg_barrier_count);
    try std.testing.expectEqual(@as(u32, 0), st8.sg_barrier_count);
    const total_units: u32 = NUM_HEADS + 2 * NUM_KV_HEADS;
    try std.testing.expectEqual(@as(u32, 40), total_units);
    const grid_x = ceilDiv(total_units, ATTN_PREP_PREFILL_UNITS_PER_WG);
    try std.testing.expectEqual(@as(u32, 5), grid_x);
    try std.testing.expectEqual(total_units, grid_x * ATTN_PREP_PREFILL_UNITS_PER_WG);
    // Verify 1-to-1 unit mapping and WG-uniform branch selection across all 5 workgroups x 8 waves.
    var seen_units: [40]u32 = @splat(0);
    for (0..grid_x) |wg_x| {
        const expected_role: u8 = if (wg_x < 3) 0 else if (wg_x == 3) 1 else 2;
        for (0..ATTN_PREP_PREFILL_UNITS_PER_WG) |ly| {
            const unit = wg_x * ATTN_PREP_PREFILL_UNITS_PER_WG + ly;
            try std.testing.expect(unit < total_units);
            seen_units[unit] += 1;
            const role: u8 = if (unit < NUM_HEADS) 0 else if (unit < NUM_HEADS + NUM_KV_HEADS) 1 else 2;
            try std.testing.expectEqual(expected_role, role);
        }
    }
    for (seen_units) |cnt| try std.testing.expectEqual(@as(u32, 1), cnt);
    const Case = struct {
        rows: usize,
        pos0: usize,
        ring: usize,
        is_global: bool,
    };
    const cases = [_]Case{
        .{ .rows = 1, .pos0 = 0, .ring = 128, .is_global = false },
        .{ .rows = 1, .pos0 = 12000, .ring = 64, .is_global = true },
        .{ .rows = 32, .pos0 = 110, .ring = 128, .is_global = false },
        .{ .rows = 32, .pos0 = 8180, .ring = 64, .is_global = true },
        .{ .rows = 64, .pos0 = 100, .ring = 128, .is_global = false },
        .{ .rows = 64, .pos0 = 12000, .ring = 37, .is_global = true },
    };
    const runAttnPrep = struct {
        fn exec(
            comptime waves_per_wg: usize,
            rows: usize,
            pos0: usize,
            ring: usize,
            is_global: bool,
            qgrs: []const f32,
            k_in: []const f32,
            v_in: []const f32,
            q_clip: []const f32,
            r_clip: []const f32,
            q_out: []u16,
            r_out: []u16,
            k_cache: []u16,
            v_cache: []u16,
            saw_q_clip: *bool,
            saw_r_clip: *bool,
            saw_k_clip: *bool,
            saw_tau_gt1: *bool,
            saw_ring_wrap: *bool,
        ) void {
            const gx: usize = (40 + waves_per_wg - 1) / waves_per_wg;
            // Launch 1 extra OOB wg_x and 1 extra OOB row to verify bounds guards.
            for (0..rows + 1) |row| {
                for (0..gx + 1) |wg_x| {
                    for (0..waves_per_wg) |ly| {
                        const unit = if (waves_per_wg == 1) wg_x else (wg_x * waves_per_wg + ly);
                        if (unit >= 40 or row >= rows) continue;
                        const pos = pos0 + row;
                        if (unit < NUM_HEADS) {
                            const ratio = @max(@as(f32, 1.0), @as(f32, @floatFromInt(pos + 1)) * LOG_FLOOR_INV_F32);
                            const tau_global = @mulAdd(f32, LOG_ALPHA_F32, @log(ratio), 1.0);
                            const tau: f32 = if (is_global) tau_global else 1.0;
                            if (tau > 1.0) saw_tau_gt1.* = true;
                            const h = unit;
                            var q_lane_v: [32][4]f32 = undefined;
                            var q_sq: f32 = 0.0;
                            for (0..32) |lane| {
                                const dim0 = lane << 2;
                                const h_dim_off = (h << 7) + dim0;
                                var dot4: f32 = 0.0;
                                for (0..4) |ci| {
                                    const v = qgrs[row * QGRS_STRIDE + h_dim_off + ci] * q_clip[h_dim_off + ci];
                                    q_lane_v[lane][ci] = v;
                                    dot4 += v * v;
                                }
                                q_sq += dot4;
                            }
                            const q_f = @min(QK_CLIP_F32 / (@sqrt(q_sq) + EPS_F32), 1.0);
                            if (q_f < 1.0) saw_q_clip.* = true;
                            const q_scale = q_f * tau;
                            for (0..32) |lane| {
                                const dim0 = lane << 2;
                                const h_dim_off = (h << 7) + dim0;
                                for (0..4) |ci| {
                                    const hval: f16 = @floatCast(q_lane_v[lane][ci] * q_scale);
                                    q_out[row * (NUM_HEADS * HEAD_DIM) + h_dim_off + ci] = @bitCast(hval);
                                }
                            }
                            var r_vals: [32]f32 = @splat(0.0);
                            var r_sq: f32 = 0.0;
                            for (0..32) |lane| {
                                if (lane < D_REL) {
                                    const r_off = (h << 4) + lane;
                                    const rv = qgrs[row * QGRS_STRIDE + QGRS_REL_OFF + r_off] * r_clip[r_off];
                                    r_vals[lane] = rv;
                                }
                                r_sq += r_vals[lane] * r_vals[lane];
                            }
                            const r_f = @min(REL_CLIP_F32 / (@sqrt(r_sq) + EPS_F32), 1.0);
                            if (r_f < 1.0) saw_r_clip.* = true;
                            const r_scale = r_f * tau;
                            for (0..D_REL) |lane| {
                                const r_off = (h << 4) + lane;
                                const hval: f16 = @floatCast(r_vals[lane] * r_scale);
                                r_out[row * (NUM_HEADS * D_REL) + r_off] = @bitCast(hval);
                            }
                        } else {
                            const slot = pos % ring;
                            if (pos >= ring) saw_ring_wrap.* = true;
                            if (unit < NUM_HEADS + NUM_KV_HEADS) {
                                const kvh = unit - NUM_HEADS;
                                var k_lane_v: [32][4]f32 = undefined;
                                var k_sq: f32 = 0.0;
                                for (0..32) |lane| {
                                    const dim0 = lane << 2;
                                    const kv_off = (kvh << 7) + dim0;
                                    var dot4: f32 = 0.0;
                                    for (0..4) |ci| {
                                        const v = k_in[row * (NUM_KV_HEADS * HEAD_DIM) + kv_off + ci];
                                        k_lane_v[lane][ci] = v;
                                        dot4 += v * v;
                                    }
                                    k_sq += dot4;
                                }
                                const k_f = @min(QK_CLIP_F32 / (@sqrt(k_sq) + EPS_F32), 1.0);
                                if (k_f < 1.0) saw_k_clip.* = true;
                                const cache_row = kvh * ring + slot;
                                for (0..32) |lane| {
                                    const dim0 = lane << 2;
                                    for (0..4) |ci| {
                                        const hval: f16 = @floatCast(k_lane_v[lane][ci] * k_f);
                                        k_cache[(cache_row << 7) + dim0 + ci] = @bitCast(hval);
                                    }
                                }
                            } else {
                                const kvh = unit - (NUM_HEADS + NUM_KV_HEADS);
                                var v_lane_v: [32][4]f32 = undefined;
                                var v_sq: f32 = 0.0;
                                for (0..32) |lane| {
                                    const dim0 = lane << 2;
                                    const kv_off = (kvh << 7) + dim0;
                                    var dot4: f32 = 0.0;
                                    for (0..4) |ci| {
                                        const v = v_in[row * (NUM_KV_HEADS * HEAD_DIM) + kv_off + ci];
                                        v_lane_v[lane][ci] = v;
                                        dot4 += v * v;
                                    }
                                    v_sq += dot4;
                                }
                                const v_inv = 1.0 / @sqrt(v_sq * (1.0 / 128.0) + EPS_F32);
                                const cache_row = kvh * ring + slot;
                                for (0..32) |lane| {
                                    const dim0 = lane << 2;
                                    for (0..4) |ci| {
                                        const hval: f16 = @floatCast(v_lane_v[lane][ci] * v_inv);
                                        v_cache[(cache_row << 7) + dim0 + ci] = @bitCast(hval);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }.exec;
    var prng = std.Random.DefaultPrng.init(0x5721_A77E_99E9);
    const rng = prng.random();
    const q_clip = try a.alloc(f32, NUM_HEADS * HEAD_DIM);
    defer a.free(q_clip);
    const r_clip = try a.alloc(f32, NUM_HEADS * D_REL);
    defer a.free(r_clip);
    for (0..q_clip.len) |i| q_clip[i] = 0.5 + rng.float(f32) * 2.5;
    for (0..r_clip.len) |i| r_clip[i] = 0.5 + rng.float(f32) * 2.5;
    var saw_q_clip = false;
    var saw_r_clip = false;
    var saw_k_clip = false;
    var saw_tau_gt1 = false;
    var saw_ring_wrap = false;
    for (cases) |tc| {
        const qgrs = try a.alloc(f32, tc.rows * QGRS_STRIDE);
        defer a.free(qgrs);
        const k_in = try a.alloc(f32, tc.rows * NUM_KV_HEADS * HEAD_DIM);
        defer a.free(k_in);
        const v_in = try a.alloc(f32, tc.rows * NUM_KV_HEADS * HEAD_DIM);
        defer a.free(v_in);
        // Mix small unclipped rows and large clipped rows so both branches of fMin(..., 1.0) are covered.
        for (0..tc.rows) |r| {
            const amp: f32 = if ((r & 1) == 0) 3.5 else 0.25;
            const row_base = r * QGRS_STRIDE;
            for (0..NUM_HEADS * HEAD_DIM) |i| qgrs[row_base + i] = (rng.float(f32) * 2.0 - 1.0) * amp;
            for (0..NUM_HEADS * D_REL) |i| qgrs[row_base + QGRS_REL_OFF + i] = (rng.float(f32) * 2.0 - 1.0) * amp;
            const kv_base = r * NUM_KV_HEADS * HEAD_DIM;
            for (0..NUM_KV_HEADS * HEAD_DIM) |i| {
                k_in[kv_base + i] = (rng.float(f32) * 2.0 - 1.0) * amp;
                v_in[kv_base + i] = (rng.float(f32) * 2.0 - 1.0) * amp;
            }
        }
        const q_out1 = try a.alloc(u16, tc.rows * NUM_HEADS * HEAD_DIM);
        defer a.free(q_out1);
        const r_out1 = try a.alloc(u16, tc.rows * NUM_HEADS * D_REL);
        defer a.free(r_out1);
        const k_cache1 = try a.alloc(u16, NUM_KV_HEADS * tc.ring * HEAD_DIM);
        defer a.free(k_cache1);
        const v_cache1 = try a.alloc(u16, NUM_KV_HEADS * tc.ring * HEAD_DIM);
        defer a.free(v_cache1);
        const q_out8 = try a.alloc(u16, tc.rows * NUM_HEADS * HEAD_DIM);
        defer a.free(q_out8);
        const r_out8 = try a.alloc(u16, tc.rows * NUM_HEADS * D_REL);
        defer a.free(r_out8);
        const k_cache8 = try a.alloc(u16, NUM_KV_HEADS * tc.ring * HEAD_DIM);
        defer a.free(k_cache8);
        const v_cache8 = try a.alloc(u16, NUM_KV_HEADS * tc.ring * HEAD_DIM);
        defer a.free(v_cache8);
        @memset(q_out1, 0xBEEF);
        @memset(r_out1, 0xBEEF);
        @memset(k_cache1, 0xBEEF);
        @memset(v_cache1, 0xBEEF);
        @memset(q_out8, 0xBEEF);
        @memset(r_out8, 0xBEEF);
        @memset(k_cache8, 0xBEEF);
        @memset(v_cache8, 0xBEEF);
        var d1 = false;
        var d2 = false;
        var d3 = false;
        var d4 = false;
        var d5 = false;
        runAttnPrep(1, tc.rows, tc.pos0, tc.ring, tc.is_global, qgrs, k_in, v_in, q_clip, r_clip, q_out1, r_out1, k_cache1, v_cache1, &d1, &d2, &d3, &d4, &d5);
        runAttnPrep(ATTN_PREP_PREFILL_UNITS_PER_WG, tc.rows, tc.pos0, tc.ring, tc.is_global, qgrs, k_in, v_in, q_clip, r_clip, q_out8, r_out8, k_cache8, v_cache8, &saw_q_clip, &saw_r_clip, &saw_k_clip, &saw_tau_gt1, &saw_ring_wrap);
        try std.testing.expectEqualSlices(u16, q_out1, q_out8);
        try std.testing.expectEqualSlices(u16, r_out1, r_out8);
        try std.testing.expectEqualSlices(u16, k_cache1, k_cache8);
        try std.testing.expectEqualSlices(u16, v_cache1, v_cache8);
    }
    try std.testing.expect(saw_q_clip);
    try std.testing.expect(saw_r_clip);
    try std.testing.expect(saw_k_clip);
    try std.testing.expect(saw_tau_gt1);
    try std.testing.expect(saw_ring_wrap);
}

test "wave22 high-mlp 128-bit moe unbucket combine f16 0-ulp parity" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5722_11E2;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const topk_cases = [_]usize{ 4, 8 };
    const h_cases = [_]usize{ 13, 64, 255, 256, HIDDEN_SIZE };
    const rows_cases = [_]usize{ 1, 5 };
    var saw_fast8 = false;
    var saw_fallback = false;
    for (topk_cases) |topk| {
        for (rows_cases) |rows| {
            const pairs = rows * topk;
            const inv_pos = try a.alloc(u32, pairs);
            defer a.free(inv_pos);
            const route_w = try a.alloc(f32, pairs);
            defer a.free(route_w);
            for (0..pairs) |i| {
                inv_pos[i] = @intCast((i * 17 + 5) % pairs);
                route_w[i] = if (i == 0) 0.0 else nextF32(&rng) * 0.5;
            }
            for (h_cases) |h_dim| {
                const down_f16 = try a.alloc(f16, pairs * h_dim);
                defer a.free(down_f16);
                for (0..down_f16.len) |i| {
                    down_f16[i] = if (i == 0) @as(f16, -1.0) else @floatCast(nextF32(&rng) * 2.0);
                }
                const out_ref = try a.alloc(f32, rows * h_dim);
                defer a.free(out_ref);
                const out_kern = try a.alloc(f32, rows * h_dim);
                defer a.free(out_kern);
                @memset(out_kern, std.math.nan(f32));
                for (0..rows) |row| {
                    for (0..h_dim) |d| {
                        var acc: f32 = 0.0;
                        for (0..topk) |k| {
                            const pos = inv_pos[row * topk + k];
                            const wt = route_w[row * topk + k];
                            const val: f32 = @floatCast(down_f16[pos * h_dim + d]);
                            acc = @mulAdd(f32, wt, val, acc);
                        }
                        out_ref[row * h_dim + d] = acc;
                    }
                }
                // Simulate Wave 22 local=(32, 1, 1), 8 elems/thread, Grid=(ceil(H/256), rows, 1).
                const gx = ceilDiv(@intCast(h_dim), VEC_WG_SIZE);
                for (0..rows) |row| {
                    const base_k = row * topk;
                    for (0..gx) |wg_x| {
                        for (0..VEC_WG_SIZE / 8) |lx| {
                            const d0 = (wg_x * (VEC_WG_SIZE / 8) + lx) * 8;
                            if (d0 >= h_dim) continue;
                            const fast8_ok = (topk == 8) and ((h_dim & 7) == 0) and (d0 + 8 <= h_dim);
                            if (fast8_ok) {
                                saw_fast8 = true;
                                try std.testing.expectEqual(@as(usize, 0), (base_k * 4) & 15);
                                var pos_arr: [8]u32 = undefined;
                                var wt_arr: [8]f32 = undefined;
                                for (0..8) |k| {
                                    pos_arr[k] = inv_pos[base_k + k];
                                    wt_arr[k] = route_w[base_k + k];
                                }
                                var raw: [8][4]u32 = undefined;
                                for (0..8) |k| {
                                    const base_elem = pos_arr[k] * h_dim + d0;
                                    try std.testing.expectEqual(@as(usize, 0), (base_elem * 2) & 15);
                                    for (0..4) |wi| {
                                        const lo: u32 = @as(u16, @bitCast(down_f16[base_elem + wi * 2 + 0]));
                                        const hi: u32 = @as(u16, @bitCast(down_f16[base_elem + wi * 2 + 1]));
                                        raw[k][wi] = lo | (hi << 16);
                                    }
                                }
                                var acc_lo = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
                                var acc_hi = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
                                for (0..8) |k| {
                                    const wt = wt_arr[k];
                                    const v_lo = [4]f32{
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][0]))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][0] >> 16))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][1]))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][1] >> 16))))),
                                    };
                                    for (0..4) |ci| acc_lo[ci] = @mulAdd(f32, wt, v_lo[ci], acc_lo[ci]);
                                    const v_hi = [4]f32{
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][2]))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][2] >> 16))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][3]))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][3] >> 16))))),
                                    };
                                    for (0..4) |ci| acc_hi[ci] = @mulAdd(f32, wt, v_hi[ci], acc_hi[ci]);
                                }
                                const out_elem = row * h_dim + d0;
                                try std.testing.expectEqual(@as(usize, 0), (out_elem * 4) & 15);
                                for (0..4) |ci| out_kern[out_elem + ci] = acc_lo[ci];
                                for (0..4) |ci| out_kern[out_elem + 4 + ci] = acc_hi[ci];
                            } else {
                                saw_fallback = true;
                                const rem = @min(@as(usize, 8), h_dim - d0);
                                for (0..rem) |j| {
                                    const dj = d0 + j;
                                    var acc_s: f32 = 0.0;
                                    for (0..topk) |k| {
                                        const pos = inv_pos[base_k + k];
                                        const wt = route_w[base_k + k];
                                        const val_s: f32 = @floatCast(down_f16[pos * h_dim + dj]);
                                        acc_s = @mulAdd(f32, wt, val_s, acc_s);
                                    }
                                    out_kern[row * h_dim + dj] = acc_s;
                                }
                            }
                        }
                    }
                }
                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(out_ref[i])), @as(u32, @bitCast(out_kern[i])));
                }
            }
        }
    }
    try std.testing.expect(saw_fast8);
    try std.testing.expect(saw_fallback);
}
