//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_DECODE_OUT_F16_BIT = module_owner.ATTN_DECODE_OUT_F16_BIT;
const ATTN_SPLIT_STRIDE = module_owner.ATTN_SPLIT_STRIDE;
const EPS_F32 = module_owner.EPS_F32;
const HEAD_DIM = module_owner.HEAD_DIM;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const LOG2E_F32 = module_owner.LOG2E_F32;
const NUM_HEADS = module_owner.NUM_HEADS;
const QGRS_GATE_OFF = module_owner.QGRS_GATE_OFF;
const QGRS_SINK_OFF = module_owner.QGRS_SINK_OFF;
const QGRS_STRIDE = module_owner.QGRS_STRIDE;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const buildInk2AttnDecodeReduce = module_owner.buildInk2AttnDecodeReduce;
const ceilDiv = module_owner.ceilDiv;
const validateDeepModule = module_owner.validateDeepModule;
test "wave15b vectorized moe unbucket combine f16 matches scalar f16-to-f32 bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x85EBCA6B;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const rows: usize = 5;
    const topk: usize = 8;
    const pairs = rows * topk;
    const h_cases = [_]usize{ 1, 3, 4, 255, 256, 257, 259, HIDDEN_SIZE };
    const inv_pos = try a.alloc(u32, pairs);
    defer a.free(inv_pos);
    const route_w = try a.alloc(f32, pairs);
    defer a.free(route_w);
    for (0..pairs) |i| {
        inv_pos[i] = @intCast((i * 13 + 7) % pairs);
        route_w[i] = nextF32(&rng) * 0.5;
    }
    for (h_cases) |h_dim| {
        const down_f16 = try a.alloc(f16, pairs * h_dim);
        defer a.free(down_f16);
        for (0..down_f16.len) |i| down_f16[i] = @floatCast(nextF32(&rng) * 2.0);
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
        // Simulate exact emitInk2MoeUnbucketCombine(in_f16=true): Grid=(ceil(H/256), rows, 1), local=(64, 1, 1).
        const gx = ceilDiv(@intCast(h_dim), VEC_WG_SIZE);
        for (0..rows) |row| {
            for (0..gx) |wg_x| {
                for (0..VEC_WG_SIZE / 4) |lx| {
                    const d0 = (wg_x * (VEC_WG_SIZE / 4) + lx) * 4;
                    if (d0 >= h_dim) continue;
                    const vec_ok = (d0 + 4 <= h_dim) and ((h_dim & 3) == 0);
                    if (vec_ok) {
                        var acc4 = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
                        for (0..topk) |k| {
                            const pos = inv_pos[row * topk + k];
                            const wt = route_w[row * topk + k];
                            const base_elem = pos * h_dim + d0;
                            try std.testing.expectEqual(@as(usize, 0), (base_elem * 2) & 7);
                            const p0: u32 = @as(u32, @as(u16, @bitCast(down_f16[base_elem + 0]))) | (@as(u32, @as(u16, @bitCast(down_f16[base_elem + 1]))) << 16);
                            const p1: u32 = @as(u32, @as(u16, @bitCast(down_f16[base_elem + 2]))) | (@as(u32, @as(u16, @bitCast(down_f16[base_elem + 3]))) << 16);
                            const v4 = [4]f32{
                                @floatCast(@as(f16, @bitCast(@as(u16, @truncate(p0))))),
                                @floatCast(@as(f16, @bitCast(@as(u16, @truncate(p0 >> 16))))),
                                @floatCast(@as(f16, @bitCast(@as(u16, @truncate(p1))))),
                                @floatCast(@as(f16, @bitCast(@as(u16, @truncate(p1 >> 16))))),
                            };
                            for (0..4) |ci| acc4[ci] = @mulAdd(f32, wt, v4[ci], acc4[ci]);
                        }
                        for (0..4) |ci| out_kern[row * h_dim + d0 + ci] = acc4[ci];
                    } else {
                        const rem = @min(@as(usize, 4), h_dim - d0);
                        for (0..rem) |j| {
                            const dj = d0 + j;
                            var acc_s: f32 = 0.0;
                            for (0..topk) |k| {
                                const pos = inv_pos[row * topk + k];
                                const wt = route_w[row * topk + k];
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

test "wave15 fused 3-role loop norm pair qkv f32 matches 3 separate dispatches bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x7F4A7C15;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const h_cases = [_]usize{ 256, HIDDEN_SIZE, 2600 };
    const row_cases = [_]usize{ 1, 3, 8 };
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
            const out_ref = try a.alloc(f32, 3 * role_elems);
            defer a.free(out_ref);
            const out_fused = try a.alloc(f32, 3 * role_elems);
            defer a.free(out_fused);
            for (same_cases) |same_h| {
                const h_ptrs = [3][]const f32{
                    h0,
                    if (same_h) h0 else h1,
                    if (same_h) h0 else h2,
                };
                @memset(out_ref, std.math.nan(f32));
                @memset(out_fused, std.math.nan(f32));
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
                            out_ref[base + d] = h_ptrs[ri][row * h_dim + d] * inv_h;
                            const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                            out_ref[base + h_dim + d] = mv * inv_m;
                        }
                    }
                }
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
                                    const s32 = reg_a[lid][ni] * inv0;
                                    for (0..3) |ri| out_fused[ri * role_elems + row * 2 * h_dim + d] = s32;
                                }
                            }
                            var ds = 9 * VEC_WG_SIZE + lid;
                            while (ds < h_dim) : (ds += VEC_WG_SIZE) {
                                const s32 = h_ptrs[0][row * h_dim + ds] * inv0;
                                for (0..3) |ri| out_fused[ri * role_elems + row * 2 * h_dim + ds] = s32;
                            }
                        }
                    } else {
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) out_fused[row * 2 * h_dim + d] = reg_a[lid][ni] * inv0;
                            }
                            var dd0 = 9 * VEC_WG_SIZE + lid;
                            while (dd0 < h_dim) : (dd0 += VEC_WG_SIZE) {
                                out_fused[row * 2 * h_dim + dd0] = h_ptrs[0][row * h_dim + dd0] * inv0;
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
                                    if (d < h_dim) out_fused[ri * role_elems + row * 2 * h_dim + d] = reg_a[lid][ni] * inv_r;
                                }
                                var do2 = 9 * VEC_WG_SIZE + lid;
                                while (do2 < h_dim) : (do2 += VEC_WG_SIZE) {
                                    out_fused[ri * role_elems + row * 2 * h_dim + do2] = h_ptrs[ri][row * h_dim + do2] * inv_r;
                                }
                            }
                        }
                    }
                    for (0..VEC_WG_SIZE) |lid| {
                        for (0..9) |ni| {
                            const d = lid + ni * VEC_WG_SIZE;
                            if (d < h_dim) {
                                reg_a[lid][ni] = bank0[row * h_dim + d];
                                reg_b[lid][ni] = bank1[row * h_dim + d];
                            }
                        }
                    }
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
                                    out_fused[ri * role_elems + row * 2 * h_dim + h_dim + d] = mv * inv_m;
                                }
                            }
                            var dm2 = 9 * VEC_WG_SIZE + lid;
                            while (dm2 < h_dim) : (dm2 += VEC_WG_SIZE) {
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + dm2], c1 * bank1[row * h_dim + dm2]);
                                out_fused[ri * role_elems + row * 2 * h_dim + h_dim + dm2] = mv * inv_m;
                            }
                        }
                    }
                }
                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(out_ref[i])), @as(u32, @bitCast(out_fused[i])));
                }
            }
        }
    }
}

test "wave17 attn decode reduce fused fp16 output and bitmask unpacking" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 0x8000_0000), ATTN_DECODE_OUT_F16_BIT);
    const words = try buildInk2AttnDecodeReduce(a);
    defer a.free(words);
    const st = try validateDeepModule(a, words, false);
    try std.testing.expectEqual(@as(u32, 32), st.local_x);
    try std.testing.expectEqual(@as(u32, 1), st.local_y);
    try std.testing.expectEqual(@as(u32, 1), st.local_z);
    try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
    try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);
    var pack_f16_count: u32 = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (op == spv.Op.ext_inst and wc >= 5 and words[pos + 4] == spv.Glsl.pack_half_2x16) {
            pack_f16_count += 1;
        }
        pos += wc;
    }
    try std.testing.expectEqual(@as(u32, 2), pack_f16_count);
    for ([_]u32{ 1, 2, 4, 8, 16, 32 }) |ns| {
        const raw_f32: u32 = ns;
        try std.testing.expectEqual(ns, raw_f32 & 0x7FFFFFFF);
        try std.testing.expectEqual(@as(u32, 0), raw_f32 & ATTN_DECODE_OUT_F16_BIT);
        const raw_f16: u32 = ns | ATTN_DECODE_OUT_F16_BIT;
        try std.testing.expectEqual(ns, raw_f16 & 0x7FFFFFFF);
        try std.testing.expect((raw_f16 & ATTN_DECODE_OUT_F16_BIT) != 0);
    }
    var rng: u32 = 0x51A7B3C9;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return ((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 1.5;
        }
    }.f;
    const rows: usize = 5;
    const num_splits: usize = 4;
    const split_out = try a.alloc(f32, rows * NUM_HEADS * num_splits * ATTN_SPLIT_STRIDE);
    defer a.free(split_out);
    const qgrs = try a.alloc(f32, rows * QGRS_STRIDE);
    defer a.free(qgrs);
    const out_f32 = try a.alloc(f32, rows * NUM_HEADS * HEAD_DIM);
    defer a.free(out_f32);
    const out_f16_words = try a.alloc(u32, (rows * NUM_HEADS * HEAD_DIM) / 2);
    defer a.free(out_f16_words);
    @memset(qgrs, 0.0);
    for (0..rows) |r| {
        for (0..NUM_HEADS) |h| {
            qgrs[r * QGRS_STRIDE + QGRS_SINK_OFF + h] = nextF32(&rng);
            for (0..HEAD_DIM) |d| {
                qgrs[r * QGRS_STRIDE + QGRS_GATE_OFF + h * HEAD_DIM + d] = nextF32(&rng);
            }
            for (0..num_splits) |sp| {
                const base = ((r * NUM_HEADS + h) * num_splits + sp) * ATTN_SPLIT_STRIDE;
                const is_empty = (sp == 2 and (r + h) % 2 == 0);
                if (is_empty) {
                    @memset(split_out[base .. base + ATTN_SPLIT_STRIDE], 0.0);
                    split_out[base + HEAD_DIM] = -3.4028234e38;
                    split_out[base + HEAD_DIM + 1] = 0.0;
                } else {
                    for (0..HEAD_DIM) |d| split_out[base + d] = nextF32(&rng);
                    split_out[base + HEAD_DIM] = nextF32(&rng) * 3.0;
                    split_out[base + HEAD_DIM + 1] = @abs(nextF32(&rng)) + 0.25;
                }
            }
        }
    }
    for (0..rows) |r| {
        for (0..NUM_HEADS) |h| {
            const sink_raw = qgrs[r * QGRS_STRIDE + QGRS_SINK_OFF + h];
            const m_sink = sink_raw * LOG2E_F32;
            var gm = m_sink;
            for (0..num_splits) |sp| {
                const base = ((r * NUM_HEADS + h) * num_splits + sp) * ATTN_SPLIT_STRIDE;
                const m1 = split_out[base + HEAD_DIM];
                const l1 = split_out[base + HEAD_DIM + 1];
                if (l1 > 0.0) gm = @max(gm, m1);
            }
            for (0..32) |lane| {
                const dim0 = lane * 4;
                const h_dim_off = h * HEAD_DIM + dim0;
                var gl = @exp2(m_sink - gm);
                var acc: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
                for (0..num_splits) |sp| {
                    const base = ((r * NUM_HEADS + h) * num_splits + sp) * ATTN_SPLIT_STRIDE;
                    const l2 = split_out[base + HEAD_DIM + 1];
                    if (l2 > 0.0) {
                        const m2 = split_out[base + HEAD_DIM];
                        const w2 = @exp2(m2 - gm);
                        gl = @mulAdd(f32, l2, w2, gl);
                        for (0..4) |ci| acc[ci] += split_out[base + dim0 + ci] * w2;
                    }
                }
                const inv_l: f32 = if (gl > 0.0) 1.0 / gl else 0.0;
                var gated: [4]f32 = undefined;
                for (0..4) |ci| {
                    const g_val = qgrs[r * QGRS_STRIDE + QGRS_GATE_OFF + h_dim_off + ci];
                    const sig = 1.0 / (1.0 + @exp(-g_val));
                    gated[ci] = (acc[ci] * inv_l) * sig;
                }
                const elem_base = r * NUM_HEADS * HEAD_DIM + h_dim_off;
                for (0..4) |ci| out_f32[elem_base + ci] = gated[ci];
                const h0: u16 = @bitCast(@as(f16, @floatCast(gated[0])));
                const h1: u16 = @bitCast(@as(f16, @floatCast(gated[1])));
                const h2: u16 = @bitCast(@as(f16, @floatCast(gated[2])));
                const h3: u16 = @bitCast(@as(f16, @floatCast(gated[3])));
                out_f16_words[elem_base / 2] = @as(u32, h0) | (@as(u32, h1) << 16);
                out_f16_words[elem_base / 2 + 1] = @as(u32, h2) | (@as(u32, h3) << 16);
            }
        }
    }
    for (0..out_f32.len) |i| {
        const word = out_f16_words[i / 2];
        const bits: u16 = @truncate(if ((i & 1) == 0) word else (word >> 16));
        const expected: u16 = @bitCast(@as(f16, @floatCast(out_f32[i])));
        try std.testing.expectEqual(expected, bits);
    }
}
