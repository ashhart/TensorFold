//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_SPLIT_STRIDE = module_owner.ATTN_SPLIT_STRIDE;
const D_REL = module_owner.D_REL;
const HEAD_DIM = module_owner.HEAD_DIM;
const INV_SQRT_HEAD_DIM_F32 = module_owner.INV_SQRT_HEAD_DIM_F32;
const LOG2E_F32 = module_owner.LOG2E_F32;
const REL_EXTENT = module_owner.REL_EXTENT;
const SWA_WINDOW = module_owner.SWA_WINDOW;
const buildInk2AttnDecode = module_owner.buildInk2AttnDecode;
const findSpirvValPath = module_owner.findSpirvValPath;
const validateDeepModule = module_owner.validateDeepModule;
const validateWithKhronosSpirvVal = module_owner.validateWithKhronosSpirvVal;
test "wave19 attn decode balanced 4-wave sub_chunk and zero-div ring parity" {
    const a = std.testing.allocator;
    // Verify SPIR-V has zero OpUMod in loops and passes Khronos spirv-val across vulkan1.2 and vulkan1.3.
    {
        const words = try buildInk2AttnDecode(a);
        defer a.free(words);
        const st = try validateDeepModule(a, words, false);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 4), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u32, 0), st.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 2), st.total_loops);
        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "attn_decode_w19", words);
        }
    }
    // Verify bijective 4-wave coverage, load balance, and bit-exact incremental slot_v/k0_mod_v across all edge cases.
    const sp_len_cases = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 36, 63, 64, 65, 124, 125, 127, 128, 129, 255, 256, 257, 512 };
    const ring_cases = [_]u32{ 1, 3, 17, 32, 512, 2048 };
    const sp_lo_cases = [_]u32{ 0, 1, 15, 31, 500, 511, 512, 513, 550, 600, 1023, 1024 };
    try std.testing.expectEqual(@as(u32, 1), @min(@as(u32, 32), (@as(u32, 1) + 3) >> 2));
    try std.testing.expectEqual(@as(u32, 9), @min(@as(u32, 32), (@as(u32, 36) + 3) >> 2));
    try std.testing.expectEqual(@as(u32, 16), @min(@as(u32, 32), (@as(u32, 64) + 3) >> 2));
    try std.testing.expectEqual(@as(u32, 32), @min(@as(u32, 32), (@as(u32, 128) + 3) >> 2));
    try std.testing.expectEqual(@as(u32, 32), @min(@as(u32, 32), (@as(u32, 512) + 3) >> 2));
    var seen_buf: [512]u32 = undefined;
    for (sp_len_cases) |sp_len| {
        const sub_chunk: u32 = @min(@as(u32, 32), (sp_len + 3) >> 2);
        const wave_stride: u32 = sub_chunk << 2;
        try std.testing.expect(sub_chunk >= 1 and sub_chunk <= 32);
        try std.testing.expectEqual(sub_chunk * 4, wave_stride);
        for (ring_cases) |ring| {
            const stride_mod: u32 = if (wave_stride >= ring) (wave_stride % ring) else wave_stride;
            try std.testing.expectEqual(wave_stride % ring, stride_mod);
            for (sp_lo_cases) |sp_lo| {
                const sp_hi = sp_lo + sp_len;
                @memset(seen_buf[0..sp_len], 0);
                var max_wave_keys: u32 = 0;
                for (0..4) |wy_us| {
                    const wy: u32 = @intCast(wy_us);
                    const k0_init = sp_lo + wy * sub_chunk;
                    var k0 = k0_init;
                    var k0_mod: u32 = if (k0_init >= ring) (k0_init % ring) else k0_init;
                    var wave_keys: u32 = 0;
                    while (k0 < sp_hi) {
                        try std.testing.expectEqual(k0 % ring, k0_mod);
                        const tile_end = @min(k0 + sub_chunk, sp_hi);
                        const tile_len = tile_end - k0;
                        try std.testing.expect(tile_len >= 1 and tile_len <= 32);
                        var slot = k0_mod;
                        var step: u32 = 0;
                        while (step < tile_len) : (step += 1) {
                            const kp = k0 + step;
                            try std.testing.expectEqual(kp % ring, slot);
                            try std.testing.expect(kp >= sp_lo and kp < sp_hi);
                            seen_buf[kp - sp_lo] += 1;
                            wave_keys += 1;
                            const slot_next = slot + 1;
                            slot = if (slot_next >= ring) 0 else slot_next;
                        }
                        const k0_mod_next = k0_mod + stride_mod;
                        k0_mod = if (k0_mod_next >= ring) (k0_mod_next - ring) else k0_mod_next;
                        k0 += wave_stride;
                    }
                    if (wave_keys > max_wave_keys) max_wave_keys = wave_keys;
                }
                for (0..sp_len) |i| {
                    try std.testing.expectEqual(@as(u32, 1), seen_buf[i]);
                }
                if (sp_len <= 128) {
                    try std.testing.expectEqual((sp_len + 3) / 4, max_wave_keys);
                }
            }
        }
    }
    // Full 3-head GQA split-KV decode and reduce parity across sp_len, ring, wrap-around pos0=500..600, and empty waves.
    var rng: u32 = 0x517CC1B7;
    const nextF16 = struct {
        fn f(s: *u32) f16 {
            s.* = s.* *% 1664525 +% 1013904223;
            return @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.5);
        }
    }.f;
    const rel_bias_h = try a.alloc(f16, REL_EXTENT * D_REL);
    defer a.free(rel_bias_h);
    for (0..rel_bias_h.len) |i| rel_bias_h[i] = nextF16(&rng);
    const AttnCase = struct {
        pos0: u32,
        rows: u32,
        ring: u32,
        swa: u32,
        num_splits: u32,
        has_rel: bool,
    };
    const attn_cases = [_]AttnCase{
        .{ .pos0 = 0, .rows = 5, .ring = 32, .swa = 0, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 30, .rows = 8, .ring = 2048, .swa = SWA_WINDOW, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 63, .rows = 4, .ring = 512, .swa = 0, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 126, .rows = 4, .ring = 512, .swa = 0, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 500, .rows = 8, .ring = 512, .swa = 0, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 509, .rows = 8, .ring = 512, .swa = 0, .num_splits = 2, .has_rel = true },
        .{ .pos0 = 511, .rows = 4, .ring = 512, .swa = 512, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 535, .rows = 4, .ring = 17, .swa = 36, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 550, .rows = 4, .ring = 3, .swa = 65, .num_splits = 2, .has_rel = false },
        .{ .pos0 = 575, .rows = 4, .ring = 1, .swa = 31, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 595, .rows = 6, .ring = 32, .swa = 129, .num_splits = 4, .has_rel = true },
        .{ .pos0 = 600, .rows = 2, .ring = 512, .swa = 512, .num_splits = 4, .has_rel = true },
        .{ .pos0 = 2, .rows = 2, .ring = 3, .swa = 0, .num_splits = 4, .has_rel = true },
    };
    for (attn_cases) |tc| {
        const q_h = try a.alloc(f16, tc.rows * 3 * HEAD_DIM);
        defer a.free(q_h);
        const r_h = try a.alloc(f16, tc.rows * 3 * D_REL);
        defer a.free(r_h);
        const k_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(k_cache_h);
        const v_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(v_cache_h);
        const gate = try a.alloc(f32, tc.rows * 3 * HEAD_DIM);
        defer a.free(gate);
        const sink = try a.alloc(f32, tc.rows * 3);
        defer a.free(sink);
        for (0..q_h.len) |i| q_h[i] = nextF16(&rng);
        for (0..r_h.len) |i| r_h[i] = nextF16(&rng);
        for (0..k_cache_h.len) |i| k_cache_h[i] = nextF16(&rng);
        for (0..v_cache_h.len) |i| v_cache_h[i] = nextF16(&rng);
        for (0..gate.len) |i| gate[i] = @floatCast(nextF16(&rng));
        for (0..sink.len) |i| sink[i] = @floatCast(nextF16(&rng));
        const split_out = try a.alloc(f32, tc.rows * 3 * tc.num_splits * ATTN_SPLIT_STRIDE);
        defer a.free(split_out);
        for (0..tc.rows) |row_us| {
            const row: u32 = @intCast(row_us);
            const pos = tc.pos0 + row;
            const kv_hi = pos + 1;
            const kv_lo: u32 = if (tc.swa > 0 and kv_hi > tc.swa) kv_hi - tc.swa else 0;
            const total_kv = kv_hi - kv_lo;
            const chunk: u32 = if (tc.num_splits > 1) ((total_kv + tc.num_splits - 1) / tc.num_splits) else total_kv;
            // Simulate buildInk2AttnDecode across all splits for one KV head (3 Q heads).
            for (0..tc.num_splits) |sp_us| {
                const sp: u32 = @intCast(sp_us);
                const sp_off = sp * chunk;
                const sp_lo = kv_lo + @min(sp_off, total_kv);
                const sp_hi = kv_lo + @min(sp_off + chunk, total_kv);
                if (sp_lo >= sp_hi) {
                    for (0..3) |qi| {
                        const base = ((row_us * 3 + qi) * tc.num_splits + sp_us) * ATTN_SPLIT_STRIDE;
                        @memset(split_out[base .. base + HEAD_DIM], 0.0);
                        split_out[base + HEAD_DIM] = -1e30;
                        split_out[base + HEAD_DIM + 1] = 0.0;
                    }
                    continue;
                }
                const sp_len = sp_hi - sp_lo;
                const sub_chunk: u32 = @min(@as(u32, 32), (sp_len + 3) >> 2);
                const wave_stride: u32 = sub_chunk << 2;
                const stride_mod: u32 = if (wave_stride >= tc.ring) (wave_stride % tc.ring) else wave_stride;
                var shared_m: [3][4]f32 = @splat(@splat(-1e30));
                var shared_l: [3][4]f32 = @splat(@splat(0.0));
                var shared_acc: [3][4][HEAD_DIM]f32 = std.mem.zeroes([3][4][HEAD_DIM]f32);
                for (0..4) |wy_us| {
                    const wy: u32 = @intCast(wy_us);
                    const k0_init = sp_lo + wy * sub_chunk;
                    var k0 = k0_init;
                    var k0_mod: u32 = if (k0_init >= tc.ring) (k0_init % tc.ring) else k0_init;
                    var m_w: [3]f32 = @splat(-1e30);
                    var l_w: [3]f32 = @splat(0.0);
                    var acc_w: [3][HEAD_DIM]f32 = std.mem.zeroes([3][HEAD_DIM]f32);
                    while (k0 < sp_hi) {
                        const tile_end = @min(k0 + sub_chunk, sp_hi);
                        const tile_len = tile_end - k0;
                        const min_dist = pos - (tile_end - 1);
                        var bias_lane: [3][32]f32 = @splat(@splat(0.0));
                        if (tc.has_rel and min_dist < REL_EXTENT) {
                            for (0..32) |lane_us| {
                                const kp_l = k0 + @as(u32, @intCast(lane_us));
                                if (kp_l < tile_end) {
                                    const dist_l = pos - kp_l;
                                    if (dist_l < REL_EXTENT) {
                                        for (0..3) |qi| {
                                            var rb_dot: f32 = 0.0;
                                            for (0..D_REL) |ri| {
                                                const rv: f32 = @floatCast(r_h[(row_us * 3 + qi) * D_REL + ri]);
                                                const bv: f32 = @floatCast(rel_bias_h[dist_l * D_REL + ri]);
                                                rb_dot += rv * bv;
                                            }
                                            bias_lane[qi][lane_us] = rb_dot;
                                        }
                                    }
                                }
                            }
                        }
                        var slot = k0_mod;
                        var step: u32 = 0;
                        while (step < tile_len) : (step += 1) {
                            try std.testing.expectEqual((k0 + step) % tc.ring, slot);
                            for (0..3) |qi| {
                                var dot_qk: f32 = 0.0;
                                for (0..HEAD_DIM) |d| {
                                    const qv: f32 = @as(f32, @floatCast(q_h[(row_us * 3 + qi) * HEAD_DIM + d])) * INV_SQRT_HEAD_DIM_F32;
                                    const kv: f32 = @floatCast(k_cache_h[slot * HEAD_DIM + d]);
                                    dot_qk += qv * kv;
                                }
                                const s2 = (dot_qk + bias_lane[qi][step]) * LOG2E_F32;
                                const has_prev = l_w[qi] > 0.0;
                                const new_m = if (has_prev) @max(m_w[qi], s2) else s2;
                                const alpha: f32 = if (has_prev) @exp2(m_w[qi] - new_m) else 0.0;
                                const prob: f32 = if (has_prev) @exp2(s2 - new_m) else 1.0;
                                m_w[qi] = new_m;
                                l_w[qi] = l_w[qi] * alpha + prob;
                                for (0..HEAD_DIM) |d| {
                                    const vv: f32 = @floatCast(v_cache_h[slot * HEAD_DIM + d]);
                                    acc_w[qi][d] = acc_w[qi][d] * alpha + prob * vv;
                                }
                            }
                            const slot_next = slot + 1;
                            slot = if (slot_next >= tc.ring) 0 else slot_next;
                        }
                        const k0_mod_next = k0_mod + stride_mod;
                        k0_mod = if (k0_mod_next >= tc.ring) (k0_mod_next - tc.ring) else k0_mod_next;
                        k0 += wave_stride;
                    }
                    for (0..3) |qi| {
                        shared_m[qi][wy_us] = m_w[qi];
                        shared_l[qi][wy_us] = l_w[qi];
                        shared_acc[qi][wy_us] = acc_w[qi];
                    }
                }
                for (0..3) |qi| {
                    var gm: f32 = -1e30;
                    var any_l = false;
                    for (0..4) |s| {
                        if (shared_l[qi][s] > 0.0) {
                            gm = if (any_l) @max(gm, shared_m[qi][s]) else shared_m[qi][s];
                            any_l = true;
                        }
                    }
                    var ws: [4]f32 = @splat(0.0);
                    var gl: f32 = 0.0;
                    for (0..4) |s| {
                        if (shared_l[qi][s] > 0.0) {
                            ws[s] = @exp2(shared_m[qi][s] - gm);
                            gl += shared_l[qi][s] * ws[s];
                        }
                    }
                    const base = ((row_us * 3 + qi) * tc.num_splits + sp_us) * ATTN_SPLIT_STRIDE;
                    for (0..HEAD_DIM) |d| {
                        var o: f32 = 0.0;
                        for (0..4) |s| o += shared_acc[qi][s][d] * ws[s];
                        split_out[base + d] = o;
                    }
                    split_out[base + HEAD_DIM] = gm;
                    split_out[base + HEAD_DIM + 1] = gl;
                }
            }
            // Reduce splits with sink + sigmoid gate and compare bit-tightly against scalar FP32 reference.
            for (0..3) |qi| {
                const m_sink = sink[row_us * 3 + qi] * LOG2E_F32;
                var gm_all: f32 = m_sink;
                for (0..tc.num_splits) |sp_us| {
                    const base = ((row_us * 3 + qi) * tc.num_splits + sp_us) * ATTN_SPLIT_STRIDE;
                    const sl = split_out[base + HEAD_DIM + 1];
                    if (sl > 0.0) gm_all = @max(gm_all, split_out[base + HEAD_DIM]);
                }
                var gl_all: f32 = @exp2(m_sink - gm_all);
                var acc_all: [HEAD_DIM]f32 = @splat(0.0);
                for (0..tc.num_splits) |sp_us| {
                    const base = ((row_us * 3 + qi) * tc.num_splits + sp_us) * ATTN_SPLIT_STRIDE;
                    const sl = split_out[base + HEAD_DIM + 1];
                    if (sl > 0.0) {
                        const w = @exp2(split_out[base + HEAD_DIM] - gm_all);
                        gl_all += sl * w;
                        for (0..HEAD_DIM) |d| acc_all[d] += split_out[base + d] * w;
                    }
                }
                // Scalar reference over [kv_lo, kv_hi).
                const scores = try a.alloc(f32, total_kv);
                defer a.free(scores);
                var max_s: f32 = m_sink;
                for (0..total_kv) |ki| {
                    const kp = kv_lo + @as(u32, @intCast(ki));
                    const sl = kp % tc.ring;
                    var dot_qk: f32 = 0.0;
                    for (0..HEAD_DIM) |d| {
                        dot_qk += @as(f32, @floatCast(q_h[(row_us * 3 + qi) * HEAD_DIM + d])) * @as(f32, @floatCast(k_cache_h[sl * HEAD_DIM + d]));
                    }
                    var rb: f32 = 0.0;
                    const dist = pos - kp;
                    if (tc.has_rel and dist < REL_EXTENT) {
                        for (0..D_REL) |ri| {
                            rb += @as(f32, @floatCast(r_h[(row_us * 3 + qi) * D_REL + ri])) * @as(f32, @floatCast(rel_bias_h[dist * D_REL + ri]));
                        }
                    }
                    const s2 = (dot_qk * INV_SQRT_HEAD_DIM_F32 + rb) * LOG2E_F32;
                    scores[ki] = s2;
                    if (s2 > max_s) max_s = s2;
                }
                var denom: f32 = @exp2(m_sink - max_s);
                var acc_ref: [HEAD_DIM]f32 = @splat(0.0);
                for (0..total_kv) |ki| {
                    const kp = kv_lo + @as(u32, @intCast(ki));
                    const sl = kp % tc.ring;
                    const p = @exp2(scores[ki] - max_s);
                    denom += p;
                    for (0..HEAD_DIM) |d| acc_ref[d] += p * @as(f32, @floatCast(v_cache_h[sl * HEAD_DIM + d]));
                }
                for (0..HEAD_DIM) |d| {
                    const sig = 1.0 / (1.0 + @exp(-gate[(row_us * 3 + qi) * HEAD_DIM + d]));
                    const got = (acc_all[d] / gl_all) * sig;
                    const exp = (acc_ref[d] / denom) * sig;
                    try std.testing.expect(@abs(got - exp) < 1e-5);
                }
            }
        }
    }
}
