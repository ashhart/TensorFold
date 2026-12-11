//! kernels inkling2 implementation.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const ARGMAX_STAGE0_GROUPS = module_owner.ARGMAX_STAGE0_GROUPS;
const FFN_INTERMEDIATE = module_owner.FFN_INTERMEDIATE;
const MOE_DOWN_GEMV_ROWS_PER_WG = module_owner.MOE_DOWN_GEMV_ROWS_PER_WG;
const QK4_128_TILE_BYTES = module_owner.QK4_128_TILE_BYTES;
const VEC_WG_SIZE = module_owner.VEC_WG_SIZE;
const ceilDiv = module_owner.ceilDiv;
test "2-row-per-wave moe down combine qk4_128 odd h_dim and 9-tile dual-half tail exactness" {
    const a = std.testing.allocator;
    var rng: u32 = 0xCAFEBABE;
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
    const h_cases = [_]usize{ 1, 3, 7, 8, 9, 15, 16, 17 };
    const i_cases = [_]usize{ 128, 256, 384, 1024, FFN_INTERMEDIATE, 1408 };
    const num_exps: usize = 4;
    const topk: usize = 3;
    const rows: usize = 2;
    for (h_cases) |h_dim| {
        for (i_cases) |i_dim| {
            const n_tiles = i_dim >> 7;
            const tile_words = QK4_128_TILE_BYTES / 4;
            const w_words = try a.alloc(u32, num_exps * h_dim * n_tiles * tile_words);
            defer a.free(w_words);
            const act = try a.alloc(f32, rows * topk * i_dim);
            defer a.free(act);
            const route_ids = try a.alloc(u32, rows * topk);
            defer a.free(route_ids);
            const route_w = try a.alloc(f32, rows * topk);
            defer a.free(route_w);
            const out_ref = try a.alloc(f32, rows * h_dim);
            defer a.free(out_ref);
            const out_2row = try a.alloc(f32, rows * h_dim);
            defer a.free(out_2row);
            for (0..num_exps * h_dim * n_tiles) |ti| {
                const base = ti * tile_words;
                for (0..2) |hi| {
                    const sc: f16 = @floatCast(nextF32(&rng) * 0.25);
                    const bs: f16 = @floatCast(nextF32(&rng) * 0.25);
                    w_words[base + hi] = @as(u32, @as(u16, @bitCast(sc))) | (@as(u32, @as(u16, @bitCast(bs))) << 16);
                }
                for (2..tile_words) |wi| w_words[base + wi] = nextU32(&rng);
            }
            for (0..act.len) |i| act[i] = nextF32(&rng);
            for (0..rows * topk) |i| {
                route_ids[i] = @intCast((i * 3 + 1) % num_exps);
                route_w[i] = nextF32(&rng) * 0.5;
            }
            // Scalar reference QK4_128 GEMV + weighted combine.
            for (0..rows) |row| {
                for (0..h_dim) |r| {
                    var tot: f64 = 0.0;
                    for (0..topk) |ks| {
                        const slot = row * topk + ks;
                        const exp_id = route_ids[slot];
                        var acc: f64 = 0.0;
                        for (0..n_tiles) |t| {
                            const tb = ((exp_id * h_dim + r) * n_tiles + t) * tile_words;
                            for (0..2) |half| {
                                const hdr = w_words[tb + half];
                                const sc: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
                                const bs: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
                                for (0..8) |wj| {
                                    const word = w_words[tb + 2 + half * 8 + wj];
                                    for (0..8) |nib| {
                                        const q: f64 = @floatFromInt((word >> @intCast(nib * 4)) & 0xF);
                                        const xv: f64 = act[slot * i_dim + t * 128 + half * 64 + wj * 8 + nib];
                                        acc += (sc * q + bs) * xv;
                                    }
                                }
                            }
                        }
                        tot += @as(f64, route_w[slot]) * acc;
                    }
                    out_ref[row * h_dim + r] = @floatCast(tot);
                }
            }
            // Simulate exact 2-row-per-wave buildInk2MoeDownCombineQk4_128 grid and dual-half 9th-tile tail.
            @memset(out_2row, -999.0);
            const gx = ceilDiv(@intCast(h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
            const n_tiles_8 = n_tiles & ~@as(usize, 7);
            const n_tiles_2 = n_tiles & ~@as(usize, 1);
            const dotWord = struct {
                fn f(word: u32, x_slice: []const f32, dq_in: f32) f32 {
                    var dq = dq_in;
                    for (0..8) |ni| {
                        const q: f32 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                        dq = @mulAdd(f32, x_slice[ni], q, dq);
                    }
                    return dq;
                }
            }.f;
            for (0..rows) |row| {
                for (0..gx) |wg_x| {
                    for (0..MOE_DOWN_GEMV_ROWS_PER_WG / 2) |ly| {
                        const r0 = (wg_x * 4 + ly) * 2;
                        const r1 = r0 + 1;
                        if (r0 >= h_dim) continue;
                        const has_r1 = r1 < h_dim;
                        var total0: [32]f32 = @splat(0.0);
                        var total1: [32]f32 = @splat(0.0);
                        for (0..topk) |ks| {
                            const slot = row * topk + ks;
                            const exp_id = route_ids[slot];
                            const wt = route_w[slot];
                            var acc0: [32]f32 = @splat(0.0);
                            var acc1: [32]f32 = @splat(0.0);
                            var t: usize = 0;
                            while (t < n_tiles_8) : (t += 8) {
                                for (0..32) |lane| {
                                    const tile8_in = lane >> 2;
                                    const v4_in = lane & 3;
                                    const hdr_w = v4_in >> 1;
                                    const pay_w = 2 + v4_in * 4;
                                    const tb0 = ((exp_id * h_dim + r0) * n_tiles + (t + tile8_in)) * tile_words;
                                    const h0 = w_words[tb0 + hdr_w];
                                    const sc0: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h0)))));
                                    const bs0: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h0 >> 16)))));
                                    var sc1: f32 = 0.0;
                                    var bs1: f32 = 0.0;
                                    var w1_arr = [4]u32{ 0, 0, 0, 0 };
                                    if (has_r1) {
                                        const tb1 = ((exp_id * h_dim + r1) * n_tiles + (t + tile8_in)) * tile_words;
                                        const h1 = w_words[tb1 + hdr_w];
                                        sc1 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h1)))));
                                        bs1 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h1 >> 16)))));
                                        for (0..4) |wi| w1_arr[wi] = w_words[tb1 + pay_w + wi];
                                    }
                                    var dq0: f32 = 0.0;
                                    var dq1: f32 = 0.0;
                                    var sx: f32 = 0.0;
                                    for (0..4) |wi| {
                                        const k0 = t * 128 + lane * 32 + wi * 8;
                                        const xs = act[slot * i_dim + k0 .. slot * i_dim + k0 + 8];
                                        const s0 = (xs[0] + xs[1]) + (xs[2] + xs[3]);
                                        const s1 = (xs[4] + xs[5]) + (xs[6] + xs[7]);
                                        sx += s0 + s1;
                                        dq0 = dotWord(w_words[tb0 + pay_w + wi], xs, dq0);
                                        dq1 = dotWord(w1_arr[wi], xs, dq1);
                                    }
                                    acc0[lane] = @mulAdd(f32, sc0, dq0, @mulAdd(f32, bs0, sx, acc0[lane]));
                                    acc1[lane] = @mulAdd(f32, sc1, dq1, @mulAdd(f32, bs1, sx, acc1[lane]));
                                }
                            }
                            while (t < n_tiles_2) : (t += 2) {
                                for (0..32) |lane| {
                                    const tile2_in = lane >> 4;
                                    const w2_in = lane & 15;
                                    const hdr_w = w2_in >> 3;
                                    const pay_w = 2 + w2_in;
                                    const tb0 = ((exp_id * h_dim + r0) * n_tiles + (t + tile2_in)) * tile_words;
                                    const h0 = w_words[tb0 + hdr_w];
                                    const sc0: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h0)))));
                                    const bs0: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h0 >> 16)))));
                                    var sc1: f32 = 0.0;
                                    var bs1: f32 = 0.0;
                                    var w1_u: u32 = 0;
                                    if (has_r1) {
                                        const tb1 = ((exp_id * h_dim + r1) * n_tiles + (t + tile2_in)) * tile_words;
                                        const h1 = w_words[tb1 + hdr_w];
                                        sc1 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h1)))));
                                        bs1 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h1 >> 16)))));
                                        w1_u = w_words[tb1 + pay_w];
                                    }
                                    const k0 = t * 128 + lane * 8;
                                    const xs = act[slot * i_dim + k0 .. slot * i_dim + k0 + 8];
                                    const sx = ((xs[0] + xs[1]) + (xs[2] + xs[3])) + ((xs[4] + xs[5]) + (xs[6] + xs[7]));
                                    const dq0 = dotWord(w_words[tb0 + pay_w], xs, 0.0);
                                    const dq1 = dotWord(w1_u, xs, 0.0);
                                    acc0[lane] = @mulAdd(f32, sc0, dq0, @mulAdd(f32, bs0, sx, acc0[lane]));
                                    acc1[lane] = @mulAdd(f32, sc1, dq1, @mulAdd(f32, bs1, sx, acc1[lane]));
                                }
                            }
                            if (t < n_tiles) {
                                for (0..32) |lane| {
                                    const is_hi = lane >= 16;
                                    if (is_hi and !has_r1) continue;
                                    const w1_in = lane & 15;
                                    const hdr_w = w1_in >> 3;
                                    const pay_w = 2 + w1_in;
                                    const r_sel = if (is_hi) r1 else r0;
                                    try std.testing.expect(r_sel < h_dim);
                                    const tb = ((exp_id * h_dim + r_sel) * n_tiles + t) * tile_words;
                                    const h_raw = w_words[tb + hdr_w];
                                    const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h_raw)))));
                                    const bs: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h_raw >> 16)))));
                                    const k0 = t * 128 + w1_in * 8;
                                    const xs = act[slot * i_dim + k0 .. slot * i_dim + k0 + 8];
                                    const sx = ((xs[0] + xs[1]) + (xs[2] + xs[3])) + ((xs[4] + xs[5]) + (xs[6] + xs[7]));
                                    const dq = dotWord(w_words[tb + pay_w], xs, 0.0);
                                    if (is_hi) {
                                        acc1[lane] = @mulAdd(f32, sc, dq, @mulAdd(f32, bs, sx, acc1[lane]));
                                    } else {
                                        acc0[lane] = @mulAdd(f32, sc, dq, @mulAdd(f32, bs, sx, acc0[lane]));
                                    }
                                }
                            }
                            for (0..32) |lane| {
                                total0[lane] = @mulAdd(f32, wt, acc0[lane], total0[lane]);
                                total1[lane] = @mulAdd(f32, wt, acc1[lane], total1[lane]);
                            }
                        }
                        var sum0: f32 = 0.0;
                        var sum1: f32 = 0.0;
                        for (0..32) |lane| {
                            sum0 += total0[lane];
                            sum1 += total1[lane];
                        }
                        out_2row[row * h_dim + r0] = sum0;
                        if (has_r1) out_2row[row * h_dim + r1] = sum1;
                    }
                }
            }
            for (0..out_ref.len) |i| {
                const diff = @abs(out_ref[i] - out_2row[i]);
                try std.testing.expect(diff < 1e-4);
            }
        }
    }
}

test "parallel 2-stage argmax exact tie-breaking nan filtering and empty-group coverage" {
    const a = std.testing.allocator;
    const sentinel: u32 = 0xFFFFFFFF;
    const neg_max: f32 = -3.4028234e38;
    const betterPair = struct {
        fn f(av: f32, ai: u32, bv: f32, bi: u32) bool {
            if (bi == 0xFFFFFFFF) return false;
            if (ai == 0xFFFFFFFF) return true;
            return (bv > av) or (bv == av and bi < ai);
        }
    }.f;
    const simTwoStage = struct {
        fn run(logits: []const f32) u32 {
            var stage_v: [ARGMAX_STAGE0_GROUPS]f32 = @splat(neg_max);
            var stage_i: [ARGMAX_STAGE0_GROUPS]u32 = @splat(sentinel);
            const stride_all: usize = ARGMAX_STAGE0_GROUPS * VEC_WG_SIZE;
            for (0..ARGMAX_STAGE0_GROUPS) |wg_x| {
                var sh_v: [VEC_WG_SIZE]f32 = @splat(neg_max);
                var sh_i: [VEC_WG_SIZE]u32 = @splat(sentinel);
                for (0..VEC_WG_SIZE) |lid| {
                    var bv = neg_max;
                    var bi = sentinel;
                    var idx = wg_x * VEC_WG_SIZE + lid;
                    while (idx < logits.len) : (idx += stride_all) {
                        const v = logits[idx];
                        const is_fin = (@as(u32, @bitCast(v)) & 0x7F800000) != 0x7F800000;
                        if (is_fin and betterPair(bv, bi, v, @intCast(idx))) {
                            bv = v;
                            bi = @intCast(idx);
                        }
                    }
                    sh_v[lid] = bv;
                    sh_i[lid] = bi;
                }
                inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |st| {
                    for (0..st) |lid| {
                        if (betterPair(sh_v[lid], sh_i[lid], sh_v[lid + st], sh_i[lid + st])) {
                            sh_v[lid] = sh_v[lid + st];
                            sh_i[lid] = sh_i[lid + st];
                        }
                    }
                }
                stage_v[wg_x] = sh_v[0];
                stage_i[wg_x] = sh_i[0];
            }
            var s1_v = stage_v;
            var s1_i = stage_i;
            inline for (.{ 32, 16, 8, 4, 2, 1 }) |st| {
                for (0..st) |lid| {
                    if (betterPair(s1_v[lid], s1_i[lid], s1_v[lid + st], s1_i[lid + st])) {
                        s1_v[lid] = s1_v[lid + st];
                        s1_i[lid] = s1_i[lid + st];
                    }
                }
            }
            return if (s1_i[0] == sentinel) 0 else s1_i[0];
        }
    }.run;
    const refArgmax = struct {
        fn run(logits: []const f32) u32 {
            var bv = neg_max;
            var bi = sentinel;
            for (logits, 0..) |v, idx| {
                const is_fin = (@as(u32, @bitCast(v)) & 0x7F800000) != 0x7F800000;
                if (is_fin and betterPair(bv, bi, v, @intCast(idx))) {
                    bv = v;
                    bi = @intCast(idx);
                }
            }
            return if (bi == sentinel) 0 else bi;
        }
    }.run;
    const vocab_cases = [_]usize{ 0, 1, 7, 255, 256, 257, 16383, 16384, 16385, 33000 };
    var rng: u32 = 0xDEADBEEF;
    for (vocab_cases) |vocab| {
        const buf = try a.alloc(f32, vocab);
        defer a.free(buf);
        for (0..vocab) |i| {
            rng = rng *% 1664525 +% 1013904223;
            buf[i] = (@as(f32, @floatFromInt(rng >> 8)) / 16777216.0) * 20.0 - 10.0;
        }
        try std.testing.expectEqual(refArgmax(buf), simTwoStage(buf));
        // Cross-group exact tie: lower index must always win.
        if (vocab > 16384) {
            buf[16384] = 42.5;
            buf[257] = 42.5;
            buf[0] = std.math.nan(f32);
            buf[1] = std.math.inf(f32);
            buf[2] = -std.math.inf(f32);
            try std.testing.expectEqual(@as(u32, 257), simTwoStage(buf));
            try std.testing.expectEqual(refArgmax(buf), simTwoStage(buf));
        }
        // Within-group exact tie and signed zero tie.
        if (vocab >= 256) {
            @memset(buf, -500.0);
            buf[133] = 0.0;
            buf[5] = -0.0;
            try std.testing.expectEqual(@as(u32, 5), simTwoStage(buf));
            try std.testing.expectEqual(refArgmax(buf), simTwoStage(buf));
        }
        // All non-finite must deterministically return 0.
        if (vocab > 0) {
            for (0..vocab) |i| buf[i] = if ((i & 1) == 0) std.math.nan(f32) else std.math.inf(f32);
            try std.testing.expectEqual(@as(u32, 0), simTwoStage(buf));
            try std.testing.expectEqual(refArgmax(buf), simTwoStage(buf));
        }
    }
}
