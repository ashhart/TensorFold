//! Part 29 of 34 of kernels_inkling2_prefill.zig: tests.
const spv = @import("spv.zig");
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const LOOP_CTRL_GATE_RANK = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_GATE_RANK;
const LOOP_CTRL_WMMA_TILE_M = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_M;
const LOOP_CTRL_WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_N;
const TypeKind = @import("kernels_inkling2_prefill_13.zig").TypeKind;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const buildInk2LoopCtrlUpBlendWmmaK64V4 = @import("kernels_inkling2_prefill_12.zig").buildInk2LoopCtrlUpBlendWmmaK64V4;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const packF16PairBitsRef = @import("kernels_inkling2_prefill_25.zig").packF16PairBitsRef;
const readLdsV4F16Ref = @import("kernels_inkling2_prefill_25.zig").readLdsV4F16Ref;
const refSafeTanhF32 = @import("kernels_inkling2_prefill_17.zig").refSafeTanhF32;
const std = @import("kernels_inkling2_prefill_01.zig").std;

test "wave 20b aliased shared_w v4f32 LoopCtrlUpBlendWmmaK64V4 parity across h_dim 64 67 130 2304" {
    const a = std.testing.allocator;

    // 1. Verify exact 28,160 B aliased LDS budget (4 KiB smaller than Wave 19) and SPIR-V v4f32/shared_w epilogue structure.
    const lds_bytes: u32 = (LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4 + 2 * LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 2 * LOOP_CTRL_WMMA_TILE_M * 4;
    try std.testing.expectEqual(@as(u32, 28160), lds_bytes);
    try std.testing.expect(lds_bytes <= 32768);

    {
        const words = try buildInk2LoopCtrlUpBlendWmmaK64V4(a);
        defer a.free(words);
        const bound = words[3];
        const type_kind = try a.alloc(TypeKind, bound);
        defer a.free(type_kind);
        @memset(type_kind, .unknown);
        const type_bits = try a.alloc(u32, bound);
        defer a.free(type_bits);
        @memset(type_bits, 0);
        const type_elem = try a.alloc(u32, bound);
        defer a.free(type_elem);
        @memset(type_elem, 0);
        const type_vec_len = try a.alloc(u32, bound);
        defer a.free(type_vec_len);
        @memset(type_vec_len, 0);
        const ptr_pointee = try a.alloc(u32, bound);
        defer a.free(ptr_pointee);
        @memset(ptr_pointee, 0);
        const ptr_sc = try a.alloc(u32, bound);
        defer a.free(ptr_sc);
        @memset(ptr_sc, 0);
        const const_u32 = try a.alloc(u32, bound);
        defer a.free(const_u32);
        @memset(const_u32, 0);
        const id_type = try a.alloc(u32, bound);
        defer a.free(id_type);
        @memset(id_type, 0);

        var in_fn = false;
        var coop_store_v4_stride4: u32 = 0;
        var wg_v4u32_loads: u32 = 0;
        var psb_v4f32_align16_loads: u32 = 0;
        var psb_v4f32_align16_stores: u32 = 0;

        var pos: usize = 5;
        while (pos < words.len) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos .. pos + wc];
            if (!in_fn) {
                switch (op) {
                    spv.Op.type_int => {
                        type_kind[inst[1]] = .int_ty;
                        type_bits[inst[1]] = inst[2];
                    },
                    spv.Op.type_float => {
                        type_kind[inst[1]] = .float_ty;
                        type_bits[inst[1]] = inst[2];
                    },
                    spv.Op.type_vector => {
                        type_kind[inst[1]] = .vec_ty;
                        type_elem[inst[1]] = inst[2];
                        type_vec_len[inst[1]] = inst[3];
                    },
                    spv.Op.type_pointer => {
                        type_kind[inst[1]] = .ptr_ty;
                        ptr_sc[inst[1]] = inst[2];
                        ptr_pointee[inst[1]] = inst[3];
                    },
                    spv.Op.constant => {
                        id_type[inst[2]] = inst[1];
                        if (wc == 4) const_u32[inst[2]] = inst[3];
                    },
                    spv.Op.variable => {
                        id_type[inst[2]] = inst[1];
                    },
                    spv.Op.function => in_fn = true,
                    else => {},
                }
            } else if (op == spv.Op.function_end) {
                in_fn = false;
            } else {
                const has_res = switch (op) {
                    spv.Op.label, spv.Op.store, spv.Op.branch, spv.Op.branch_conditional, spv.Op.selection_merge, spv.Op.loop_merge, spv.Op.control_barrier, spv.Op.ret, spv.Op.coop_mat_store_khr => false,
                    else => true,
                };
                if (has_res and wc >= 3) id_type[inst[2]] = inst[1];

                if (op == spv.Op.coop_mat_store_khr and wc >= 5) {
                    const pty = id_type[inst[1]];
                    const pe = ptr_pointee[pty];
                    const is_v4u32 = type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .int_ty and type_bits[type_elem[pe]] == 32;
                    if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32 and const_u32[inst[4]] == 4) {
                        coop_store_v4_stride4 += 1;
                    }
                } else if (op == spv.Op.load and wc >= 4) {
                    const pty = id_type[inst[3]];
                    const rt = inst[1];
                    if (ptr_sc[pty] == spv.StorageClass.workgroup) {
                        if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .int_ty and type_bits[type_elem[rt]] == 32) {
                            wg_v4u32_loads += 1;
                        }
                    } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer and wc >= 6 and (inst[4] & 0x2) != 0 and inst[5] == 16) {
                        if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 32) {
                            psb_v4f32_align16_loads += 1;
                        }
                    }
                } else if (op == spv.Op.store and wc >= 5) {
                    const pty = id_type[inst[1]];
                    const pe = ptr_pointee[pty];
                    if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer and (inst[3] & 0x2) != 0 and inst[4] == 16) {
                        if (type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .float_ty and type_bits[type_elem[pe]] == 32) {
                            psb_v4f32_align16_stores += 1;
                        }
                    }
                }
            }
            pos += wc;
        }
        try std.testing.expectEqual(@as(u32, 4), coop_store_v4_stride4);
        try std.testing.expectEqual(@as(u32, 8), wg_v4u32_loads);
        try std.testing.expectEqual(@as(u32, 12), psb_v4f32_align16_loads);
        try std.testing.expectEqual(@as(u32, 4), psb_v4f32_align16_stores);
    }

    // 2. End-to-end Wave 20b aliased shared_w[0..511] + v4f32/scalar epilogue parity across h_dim = 64, 67, 130, 2304.
    const shapes = [_][2]usize{
        .{ 1, 64 },
        .{ 63, 64 },
        .{ 65, 67 },
        .{ 77, 130 },
        .{ 130, 2304 },
    };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_v4: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4;
    const k_dim: usize = LOOP_CTRL_GATE_RANK;
    const sentinel: f32 = -777.5;

    for (shapes) |sh| {
        const rows = sh[0];
        const h_dim = sh[1];
        const h_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(h_buf);
        const b0_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b0_buf);
        const b1_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b1_buf);
        const msg_w = try a.alloc(f32, rows * 2);
        defer a.free(msg_w);
        const zeta_f16 = try a.alloc(f16, rows * k_dim);
        defer a.free(zeta_f16);
        const forget_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(forget_f16);
        const gain_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(gain_f16);
        const out_k64 = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_k64);
        const out_ref = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_ref);
        const cov_k64 = try a.alloc(u8, rows * h_dim);
        defer a.free(cov_k64);
        @memset(out_k64, sentinel);
        @memset(out_ref, sentinel);
        @memset(cov_k64, 0);

        for (0..rows) |r| {
            const rf: f32 = @floatFromInt(r);
            const c0 = 0.2 + 0.03 * @mod(rf, 19.0);
            msg_w[r * 2 + 0] = c0;
            msg_w[r * 2 + 1] = 1.0 - c0;
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const z_raw: f32 = if (r == 0 and k < 8) 3.25 else @sin(rf * 0.37 + kf * 0.19) * 0.5;
                zeta_f16[r * k_dim + k] = @floatCast(z_raw);
            }
            for (0..h_dim) |d| {
                const df: f32 = @floatFromInt(d);
                h_buf[r * h_dim + d] = @cos(rf * 0.23 - df * 0.013) * 1.2;
                b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.019) * 0.9;
                b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.011) * 0.8;
            }
        }
        for (0..h_dim) |d| {
            const df: f32 = @floatFromInt(d);
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const f_raw: f32 = if (d == 0 and k < 8) 2.5 else @sin(df * 0.07 + kf * 0.11) * 0.3;
                const g_raw: f32 = if (d == 1 and k < 8) -2.5 else @cos(df * 0.05 - kf * 0.23) * 0.3;
                forget_f16[d * k_dim + k] = @floatCast(f_raw);
                gain_f16[d * k_dim + k] = @floatCast(g_raw);
            }
        }

        const h_aligned4 = (h_dim & 3) == 0;
        const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
        for (0..n_wg_y) |wg_y| {
            const wg_m0 = wg_y * LOOP_CTRL_WMMA_TILE_M;
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * LOOP_CTRL_WMMA_TILE_N;
                const full_sim = (n_wg_x <= 4) or (wg_x == 0) or (wg_x == n_wg_x / 2) or (wg_x + 1 == n_wg_x);
                if (!full_sim) continue;

                var shared_z_v4 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4][4]u32);
                var shared_w_v4 = std.mem.zeroes([2 * w_half_v4][4]u32);
                var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var acc = std.mem.zeroes([8][4][16][16]f32);

                for (0..LOOP_CTRL_WMMA_TILE_M) |tid| {
                    const c_row = wg_m0 + tid;
                    if (c_row < rows) {
                        shared_c0[tid] = msg_w[c_row * 2 + 0];
                        shared_c1[tid] = msg_w[c_row * 2 + 1];
                    }
                }
                for (0..256) |tid| {
                    const r_idx = tid >> 2;
                    const q_idx = tid & 3;
                    const col_off = q_idx << 4;
                    const lds_base = r_idx * LDS_STRIDE_K64_V4 + (q_idx << 1);
                    const wg_lds_base = lds_base + w_half_v4;
                    const z_gm = wg_m0 + r_idx;
                    const w_gn = wg_n0 + r_idx;
                    for (0..2) |vi| {
                        var zv4: [4]u32 = .{ 0, 0, 0, 0 };
                        var fv4: [4]u32 = .{ 0, 0, 0, 0 };
                        var gv4: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const k0 = col_off + vi * 8 + pi * 2;
                            const z0: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0] else 0.0;
                            const z1: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0 + 1] else 0.0;
                            const f0: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0] else 0.0;
                            const f1: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0 + 1] else 0.0;
                            const g0: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0] else 0.0;
                            const g1: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0 + 1] else 0.0;
                            zv4[pi] = packF16PairBitsRef(z0, z1);
                            fv4[pi] = packF16PairBitsRef(f0, f1);
                            gv4[pi] = packF16PairBitsRef(g0, g1);
                        }
                        shared_z_v4[lds_base + vi] = zv4;
                        shared_w_v4[lds_base + vi] = fv4;
                        shared_w_v4[wg_lds_base + vi] = gv4;
                    }
                }

                for (0..8) |ly| {
                    const half = ly >> 2;
                    const w = ly & 3;
                    const wm_off = (w >> 1) << 5;
                    const wn_off = (w & 1) << 5;
                    const w_row_base = half * LOOP_CTRL_WMMA_TILE_N + wn_off;
                    var ks_v4: usize = 0;
                    while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                        for (0..4) |ri| {
                            for (0..16) |mi| {
                                const ar = wm_off + tile_dm[ri] + mi;
                                for (0..16) |ni| {
                                    const br = w_row_base + tile_dn[ri] + ni;
                                    var s = acc[ly][ri][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_z_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_w_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ri][mi][ni] = s;
                                }
                            }
                        }
                    }
                }

                // Simulate exact Wave 20b aliased shared_w[0..511] (8 slots x 64 v4u32, stride=4) + v4f32/scalar epilogue.
                for (0..4) |ri| {
                    for (0..8) |ly| {
                        const base_v4 = ly << 6;
                        for (0..16) |mi| {
                            for (0..4) |c4| {
                                var qv: [4]u32 = undefined;
                                for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ri][mi][c4 * 4 + ci]);
                                shared_w_v4[base_v4 + mi * 4 + c4] = qv;
                            }
                        }
                    }
                    for (0..256) |tid| {
                        const ep_slot = tid >> 6;
                        const ep_q = tid & 63;
                        const ep_r = ep_q >> 2;
                        const ep_c = (ep_q & 3) << 2;
                        const lm = ((ep_slot >> 1) << 5) + tile_dm[ri] + ep_r;
                        const gm = wg_m0 + lm;
                        const gn = wg_n0 + ((ep_slot & 1) << 5) + tile_dn[ri] + ep_c;
                        if (gm < rows and gn < h_dim) {
                            const f_v4 = shared_w_v4[tid];
                            const g_v4 = shared_w_v4[tid + 256];
                            const c0_r = shared_c0[lm];
                            const c1_r = shared_c1[lm];
                            if (h_aligned4 and gn + 4 <= h_dim) {
                                try std.testing.expectEqual(@as(usize, 0), ((gm * h_dim + gn) * 4) % 16);
                                for (0..4) |ci| {
                                    const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                    const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                    const idx = gm * h_dim + gn + ci;
                                    const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                    out_k64[idx] = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);
                                    cov_k64[idx] += 1;
                                }
                            } else {
                                for (0..4) |ci| {
                                    if (gn + ci < h_dim) {
                                        const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                        const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                        const idx = gm * h_dim + gn + ci;
                                        const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                        out_k64[idx] = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);
                                        cov_k64[idx] += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                const m_end = @min(wg_m0 + LOOP_CTRL_WMMA_TILE_M, rows);
                const n_end = @min(wg_n0 + LOOP_CTRL_WMMA_TILE_N, h_dim);
                for (wg_m0..m_end) |r| {
                    const c0_r = msg_w[r * 2 + 0];
                    const c1_r = msg_w[r * 2 + 1];
                    for (wg_n0..n_end) |d| {
                        var f_acc: f32 = 0.0;
                        var g_acc: f32 = 0.0;
                        var f_ref64: f64 = 0.0;
                        var g_ref64: f64 = 0.0;
                        for (0..k_dim) |k| {
                            const zv: f32 = @floatCast(zeta_f16[r * k_dim + k]);
                            const fw: f32 = @floatCast(forget_f16[d * k_dim + k]);
                            const gw: f32 = @floatCast(gain_f16[d * k_dim + k]);
                            f_acc = @mulAdd(f32, zv, fw, f_acc);
                            g_acc = @mulAdd(f32, zv, gw, g_acc);
                            f_ref64 += @as(f64, zv) * @as(f64, fw);
                            g_ref64 += @as(f64, zv) * @as(f64, gw);
                        }
                        const fv = refSafeTanhF32(f_acc);
                        const gv = refSafeTanhF32(g_acc);
                        const hv = h_buf[r * h_dim + d];
                        const mv = @mulAdd(f32, c0_r, b0_buf[r * h_dim + d], c1_r * b1_buf[r * h_dim + d]);
                        out_ref[r * h_dim + d] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);

                        try std.testing.expectEqual(@as(u8, 1), cov_k64[r * h_dim + d]);
                        try std.testing.expectEqual(@as(u32, @bitCast(out_ref[r * h_dim + d])), @as(u32, @bitCast(out_k64[r * h_dim + d])));

                        const fv64 = std.math.tanh(std.math.clamp(f_ref64, -15.0, 15.0));
                        const gv64 = std.math.tanh(std.math.clamp(g_ref64, -15.0, 15.0));
                        const mv64 = @as(f64, c0_r) * @as(f64, b0_buf[r * h_dim + d]) + @as(f64, c1_r) * @as(f64, b1_buf[r * h_dim + d]);
                        const exp64: f32 = @floatCast((1.0 - fv64) * @as(f64, hv) + gv64 * mv64);
                        try std.testing.expect(@abs(out_k64[r * h_dim + d] - exp64) < 5e-4);
                    }
                }
            }
        }
        for (rows * h_dim..out_k64.len) |idx| {
            try std.testing.expectEqual(sentinel, out_k64[idx]);
        }
    }
}
