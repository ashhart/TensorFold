//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const EPS_F32 = module_owner.EPS_F32;
const HIDDEN_SIZE = module_owner.HIDDEN_SIZE;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
test "wave23 128-bit loop norm pair and qkv fused parity" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5723_100F;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const dot4 = struct {
        fn f(x: [4]f32) f32 {
            return (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]);
        }
    }.f;
    const wgReduce = struct {
        fn f(sq: *const [VEC_WG_SIZE]f32) f32 {
            var tot: f32 = 0.0;
            for (0..8) |wg| {
                var sg: f32 = 0.0;
                for (0..32) |l| sg += sq[wg * 32 + l];
                tot += sg;
            }
            return tot;
        }
    }.f;
    const h_cases = [_]usize{ 13, 64, HIDDEN_SIZE, 4096 };
    const row_cases = [_]usize{ 1, 5 };
    const same_cases = [_]bool{ true, false };
    var saw_v4_cached = false;
    var saw_v4_spill = false;
    var saw_scalar = false;
    for (h_cases) |h_dim| {
        const vec4_ok = (h_dim & 3) == 0;
        if (vec4_ok) {
            if (h_dim > 3 * 4 * VEC_WG_SIZE) saw_v4_spill = true else saw_v4_cached = true;
        } else {
            saw_scalar = true;
        }
        const h_f32: f32 = @floatFromInt(h_dim);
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
            for (0..h0.len) |i| h0[i] = nextF32(&rng) * 1.5;
            for (0..h1.len) |i| h1[i] = nextF32(&rng) * 1.5;
            for (0..h2.len) |i| h2[i] = nextF32(&rng) * 1.5;
            for (0..bank0.len) |i| bank0[i] = nextF32(&rng);
            for (0..bank1.len) |i| bank1[i] = nextF32(&rng);
            for (0..msg_w.len) |i| msg_w[i] = nextF32(&rng);
            const role_elems = rows * 2 * h_dim;
            const sep_f32 = try a.alloc(f32, 3 * role_elems);
            defer a.free(sep_f32);
            const sep_f16 = try a.alloc(u16, 3 * role_elems);
            defer a.free(sep_f16);
            const qkv_f32 = try a.alloc(f32, 3 * role_elems);
            defer a.free(qkv_f32);
            const qkv_f16 = try a.alloc(u16, 3 * role_elems);
            defer a.free(qkv_f16);
            for (same_cases) |same_h| {
                const h_ptrs = [3][]const f32{
                    h0,
                    if (same_h) h0 else h1,
                    if (same_h) h0 else h2,
                };
                @memset(sep_f32, std.math.nan(f32));
                @memset(sep_f16, 0xBEEF);
                @memset(qkv_f32, std.math.nan(f32));
                @memset(qkv_f16, 0xBEEF);
                // 1. Simulate 3 separate dispatches of LoopNormPair and LoopNormPairF16.
                for (0..3) |ri| {
                    for (0..rows) |row| {
                        const c0 = msg_w[(ri * rows + row) * 2 + 0];
                        const c1 = msg_w[(ri * rows + row) * 2 + 1];
                        const dst_base = ri * role_elems + row * 2 * h_dim;
                        for ([_]bool{ true, false }) |is_h| {
                            const dst_off = dst_base + (if (is_h) @as(usize, 0) else h_dim);
                            var sq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                            if (vec4_ok) {
                                var vals_v4: [VEC_WG_SIZE][3][4]f32 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    for (0..3) |ki| {
                                        const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                        if (dk < h_dim) {
                                            try std.testing.expectEqual(@as(usize, 0), ((row * h_dim + dk) * 4) & 15);
                                            var q: [4]f32 = undefined;
                                            if (is_h) {
                                                for (0..4) |ci| q[ci] = h_ptrs[ri][row * h_dim + dk + ci];
                                            } else {
                                                for (0..4) |ci| q[ci] = @mulAdd(f32, c0, bank0[row * h_dim + dk + ci], c1 * bank1[row * h_dim + dk + ci]);
                                            }
                                            vals_v4[lid][ki] = q;
                                            sq_t[lid] += dot4(q);
                                        }
                                    }
                                    var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                    while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                        var q: [4]f32 = undefined;
                                        if (is_h) {
                                            for (0..4) |ci| q[ci] = h_ptrs[ri][row * h_dim + de + ci];
                                        } else {
                                            for (0..4) |ci| q[ci] = @mulAdd(f32, c0, bank0[row * h_dim + de + ci], c1 * bank1[row * h_dim + de + ci]);
                                        }
                                        sq_t[lid] += dot4(q);
                                    }
                                }
                                const inv: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    for (0..3) |ki| {
                                        const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                        if (dk < h_dim) {
                                            try std.testing.expectEqual(@as(usize, 0), ((dst_off + dk) * 4) & 15);
                                            try std.testing.expectEqual(@as(usize, 0), ((dst_off + dk) * 2) & 7);
                                            for (0..4) |ci| {
                                                const s = vals_v4[lid][ki][ci] * inv;
                                                sep_f32[dst_off + dk + ci] = s;
                                                sep_f16[dst_off + dk + ci] = @bitCast(@as(f16, @floatCast(s)));
                                            }
                                        }
                                    }
                                    var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                    while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                        for (0..4) |ci| {
                                            const v = if (is_h)
                                                h_ptrs[ri][row * h_dim + de + ci]
                                            else
                                                @mulAdd(f32, c0, bank0[row * h_dim + de + ci], c1 * bank1[row * h_dim + de + ci]);
                                            const s = v * inv;
                                            sep_f32[dst_off + de + ci] = s;
                                            sep_f16[dst_off + de + ci] = @bitCast(@as(f16, @floatCast(s)));
                                        }
                                    }
                                }
                            } else {
                                for (0..VEC_WG_SIZE) |lid| {
                                    var d = lid;
                                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                                        const v = if (is_h)
                                            h_ptrs[ri][row * h_dim + d]
                                        else
                                            @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                        sq_t[lid] = @mulAdd(f32, v, v, sq_t[lid]);
                                    }
                                }
                                const inv: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    var d = lid;
                                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                                        const v = if (is_h)
                                            h_ptrs[ri][row * h_dim + d]
                                        else
                                            @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                        const s = v * inv;
                                        sep_f32[dst_off + d] = s;
                                        sep_f16[dst_off + d] = @bitCast(@as(f16, @floatCast(s)));
                                    }
                                }
                            }
                        }
                    }
                }
                // 2. Simulate fused LoopNormPairQkvF32 and LoopNormPairQkvF16 (loading b0/b1 once per quad).
                for (0..rows) |row| {
                    var reg_a: [VEC_WG_SIZE][3][4]f32 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                    var reg_b: [VEC_WG_SIZE][3][4]f32 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                    var sq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                    if (vec4_ok) {
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..3) |ki| {
                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                if (dk < h_dim) {
                                    for (0..4) |ci| reg_a[lid][ki][ci] = h_ptrs[0][row * h_dim + dk + ci];
                                    sq_t[lid] += dot4(reg_a[lid][ki]);
                                }
                            }
                            var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                            while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                var q: [4]f32 = undefined;
                                for (0..4) |ci| q[ci] = h_ptrs[0][row * h_dim + de + ci];
                                sq_t[lid] += dot4(q);
                            }
                        }
                        const inv0: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                        if (same_h) {
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..3) |ki| {
                                    const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                    if (dk < h_dim) {
                                        for (0..4) |ci| {
                                            const s = reg_a[lid][ki][ci] * inv0;
                                            const s16: u16 = @bitCast(@as(f16, @floatCast(s)));
                                            for (0..3) |ri| {
                                                const o = ri * role_elems + row * 2 * h_dim + dk + ci;
                                                qkv_f32[o] = s;
                                                qkv_f16[o] = s16;
                                            }
                                        }
                                    }
                                }
                                var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                    for (0..4) |ci| {
                                        const s = h_ptrs[0][row * h_dim + de + ci] * inv0;
                                        const s16: u16 = @bitCast(@as(f16, @floatCast(s)));
                                        for (0..3) |ri| {
                                            const o = ri * role_elems + row * 2 * h_dim + de + ci;
                                            qkv_f32[o] = s;
                                            qkv_f16[o] = s16;
                                        }
                                    }
                                }
                            }
                        } else {
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..3) |ki| {
                                    const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                    if (dk < h_dim) {
                                        for (0..4) |ci| {
                                            const s = reg_a[lid][ki][ci] * inv0;
                                            const o = row * 2 * h_dim + dk + ci;
                                            qkv_f32[o] = s;
                                            qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                        }
                                    }
                                }
                                var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                    for (0..4) |ci| {
                                        const s = h_ptrs[0][row * h_dim + de + ci] * inv0;
                                        const o = row * 2 * h_dim + de + ci;
                                        qkv_f32[o] = s;
                                        qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                    }
                                }
                            }
                            for (1..3) |ri| {
                                @memset(&sq_t, 0.0);
                                for (0..VEC_WG_SIZE) |lid| {
                                    for (0..3) |ki| {
                                        const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                        if (dk < h_dim) {
                                            for (0..4) |ci| reg_a[lid][ki][ci] = h_ptrs[ri][row * h_dim + dk + ci];
                                            sq_t[lid] += dot4(reg_a[lid][ki]);
                                        }
                                    }
                                    var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                    while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                        var q: [4]f32 = undefined;
                                        for (0..4) |ci| q[ci] = h_ptrs[ri][row * h_dim + de + ci];
                                        sq_t[lid] += dot4(q);
                                    }
                                }
                                const inv_r: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    for (0..3) |ki| {
                                        const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                        if (dk < h_dim) {
                                            for (0..4) |ci| {
                                                const s = reg_a[lid][ki][ci] * inv_r;
                                                const o = ri * role_elems + row * 2 * h_dim + dk + ci;
                                                qkv_f32[o] = s;
                                                qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                            }
                                        }
                                    }
                                    var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                    while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                        for (0..4) |ci| {
                                            const s = h_ptrs[ri][row * h_dim + de + ci] * inv_r;
                                            const o = ri * role_elems + row * 2 * h_dim + de + ci;
                                            qkv_f32[o] = s;
                                            qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                        }
                                    }
                                }
                            }
                        }
                        var b01_quad_loads: usize = 0;
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..3) |ki| {
                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                if (dk < h_dim) {
                                    for (0..4) |ci| {
                                        reg_a[lid][ki][ci] = bank0[row * h_dim + dk + ci];
                                        reg_b[lid][ki][ci] = bank1[row * h_dim + dk + ci];
                                    }
                                    b01_quad_loads += 1;
                                }
                            }
                        }
                        try std.testing.expectEqual(@min(h_dim, 3 * 4 * VEC_WG_SIZE) / 4, b01_quad_loads);
                        for (0..3) |ri| {
                            const c0 = msg_w[(ri * rows + row) * 2 + 0];
                            const c1 = msg_w[(ri * rows + row) * 2 + 1];
                            @memset(&sq_t, 0.0);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..3) |ki| {
                                    const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                    if (dk < h_dim) {
                                        var mv: [4]f32 = undefined;
                                        for (0..4) |ci| mv[ci] = @mulAdd(f32, c0, reg_a[lid][ki][ci], c1 * reg_b[lid][ki][ci]);
                                        sq_t[lid] += dot4(mv);
                                    }
                                }
                                var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                    var mv: [4]f32 = undefined;
                                    for (0..4) |ci| mv[ci] = @mulAdd(f32, c0, bank0[row * h_dim + de + ci], c1 * bank1[row * h_dim + de + ci]);
                                    sq_t[lid] += dot4(mv);
                                }
                            }
                            const inv_m: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..3) |ki| {
                                    const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                    if (dk < h_dim) {
                                        for (0..4) |ci| {
                                            const mv = @mulAdd(f32, c0, reg_a[lid][ki][ci], c1 * reg_b[lid][ki][ci]);
                                            const s = mv * inv_m;
                                            const o = ri * role_elems + row * 2 * h_dim + h_dim + dk + ci;
                                            qkv_f32[o] = s;
                                            qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                        }
                                    }
                                }
                                var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                    for (0..4) |ci| {
                                        const mv = @mulAdd(f32, c0, bank0[row * h_dim + de + ci], c1 * bank1[row * h_dim + de + ci]);
                                        const s = mv * inv_m;
                                        const o = ri * role_elems + row * 2 * h_dim + h_dim + de + ci;
                                        qkv_f32[o] = s;
                                        qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                    }
                                }
                            }
                        }
                    } else {
                        for (0..VEC_WG_SIZE) |lid| {
                            var d = lid;
                            while (d < h_dim) : (d += VEC_WG_SIZE) {
                                const v = h_ptrs[0][row * h_dim + d];
                                sq_t[lid] = @mulAdd(f32, v, v, sq_t[lid]);
                            }
                        }
                        const inv0: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                        if (same_h) {
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const s = h_ptrs[0][row * h_dim + d] * inv0;
                                    const s16: u16 = @bitCast(@as(f16, @floatCast(s)));
                                    for (0..3) |ri| {
                                        const o = ri * role_elems + row * 2 * h_dim + d;
                                        qkv_f32[o] = s;
                                        qkv_f16[o] = s16;
                                    }
                                }
                            }
                        } else {
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const s = h_ptrs[0][row * h_dim + d] * inv0;
                                    const o = row * 2 * h_dim + d;
                                    qkv_f32[o] = s;
                                    qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                }
                            }
                            for (1..3) |ri| {
                                @memset(&sq_t, 0.0);
                                for (0..VEC_WG_SIZE) |lid| {
                                    var d = lid;
                                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                                        const v = h_ptrs[ri][row * h_dim + d];
                                        sq_t[lid] = @mulAdd(f32, v, v, sq_t[lid]);
                                    }
                                }
                                const inv_r: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    var d = lid;
                                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                                        const s = h_ptrs[ri][row * h_dim + d] * inv_r;
                                        const o = ri * role_elems + row * 2 * h_dim + d;
                                        qkv_f32[o] = s;
                                        qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                    }
                                }
                            }
                        }
                        for (0..3) |ri| {
                            const c0 = msg_w[(ri * rows + row) * 2 + 0];
                            const c1 = msg_w[(ri * rows + row) * 2 + 1];
                            @memset(&sq_t, 0.0);
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                    sq_t[lid] = @mulAdd(f32, mv, mv, sq_t[lid]);
                                }
                            }
                            const inv_m: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                    const s = mv * inv_m;
                                    const o = ri * role_elems + row * 2 * h_dim + h_dim + d;
                                    qkv_f32[o] = s;
                                    qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                }
                            }
                        }
                    }
                }
                // 3. Verify 0-ULP bit-for-bit parity between Qkv fused and 3 separate dispatches, and vs exact F64 reference.
                for (0..sep_f32.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(sep_f32[i])), @as(u32, @bitCast(qkv_f32[i])));
                    try std.testing.expectEqual(sep_f16[i], qkv_f16[i]);
                    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(qkv_f32[i])))), qkv_f16[i]);
                }
                for (0..3) |ri| {
                    for (0..rows) |row| {
                        const c0: f64 = @floatCast(msg_w[(ri * rows + row) * 2 + 0]);
                        const c1: f64 = @floatCast(msg_w[(ri * rows + row) * 2 + 1]);
                        var sq_h64: f64 = 0.0;
                        var sq_m64: f64 = 0.0;
                        for (0..h_dim) |d| {
                            const hv: f64 = @floatCast(h_ptrs[ri][row * h_dim + d]);
                            const mv: f64 = c0 * @as(f64, @floatCast(bank0[row * h_dim + d])) + c1 * @as(f64, @floatCast(bank1[row * h_dim + d]));
                            sq_h64 += hv * hv;
                            sq_m64 += mv * mv;
                        }
                        const inv_h64 = 1.0 / @sqrt(sq_h64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, EPS_F32));
                        const inv_m64 = 1.0 / @sqrt(sq_m64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, EPS_F32));
                        const base = ri * role_elems + row * 2 * h_dim;
                        for (0..h_dim) |d| {
                            const rh: f32 = @floatCast(@as(f64, @floatCast(h_ptrs[ri][row * h_dim + d])) * inv_h64);
                            const rm: f32 = @floatCast((c0 * @as(f64, @floatCast(bank0[row * h_dim + d])) + c1 * @as(f64, @floatCast(bank1[row * h_dim + d]))) * inv_m64);
                            try std.testing.expect(@abs(qkv_f32[base + d] - rh) <= @max(@abs(rh) * 1e-5, 2e-6));
                            try std.testing.expect(@abs(qkv_f32[base + h_dim + d] - rm) <= @max(@abs(rm) * 1e-5, 2e-6));
                        }
                    }
                }
            }
        }
    }
    try std.testing.expect(saw_v4_cached);
    try std.testing.expect(saw_v4_spill);
    try std.testing.expect(saw_scalar);
}
