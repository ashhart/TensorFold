const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Prompt rows on tiles keeping #952's bits: matmul, read-out, experts.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const tk = @import("cuda_tile_kernels.zig");

        const dims = wt.dims;
        const streams = wt.streams;
        const wide = wt.wide;
        const low = wt.low;
        const eps = wt.eps;
        const hc_sk = wt.hc_sk;
        const pss_n = (dims / 256) * streams;
        const Q4 = wt.Q4;
        const HcW = wt.HcW;
        const Kernels = parts.Kernels;
        const Scratch = parts.Scratch;
        /// qmm.cu's 16 x 64 lane tile's shared bytes.
        const qmm_smem: u32 = 9472;

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        fn cdiv(a: usize, b: usize) usize {
            return (a + b - 1) / b;
        }

        /// tile_of's sweep: row tiles a column pass keeps in 12 MiB of the input.
        fn sweepOf(m: usize, bm: usize, k: usize) usize {
            return @max(@as(usize, 1), @min(cdiv(m, bm), (12 << 20) / (bm * k * 2)));
        }

        /// Native lane one reduced fp32 slice at sk > 1: readers add +0.0f in a register (no zero slice).
        pub const reduced: usize = 0;

        /// Whether write-back reads tiles.reduced: ours does; captured Triton lacks WORLD=0 (two slices).
        pub fn reducedOk(tri: anytype) bool {
            const T = @TypeOf(tri);
            return if (@typeInfo(T) == .@"struct" and @hasDecl(T, "writebackOwned")) tri.writebackOwned() else true;
        }

        /// x [m, k] times w: the native lane, the 16-row tile, or the prompt tile.
        pub fn matmul(k: *const Kernels, stream: cuda.Stream, x: u64, xs: u64, w: Q4, out: u64, part: u64, native_part: u64, m: usize, sk: usize, reduced_ok: bool) !usize {
            if (w.isNative()) {
                if (sk == 1) {
                    try k.projectionMatmul(stream, x, w.k, m, w, out, native_part, .bf16);
                    return 1;
                }
                // native lane reduced its slices into one fp32 slice; readers add old zero slice +0
                try k.projectionMatmul(stream, x, w.k, m, w, part, native_part, .f32);
                if (reduced_ok) return reduced;
                // a captured writeback has no +0 variant: the old zero slice's clear, and its two slices summed
                const bytes = m * w.n * 4;
                try stream.d.check(stream.d.api.cuMemsetD8Async(part + bytes, 0, bytes, stream.handle), "cuMemsetD8Async");
                return 2;
            }
            // from 64 rows the prompt tile (flashnext_fact.cu), bit for bit the 16-row lane tile
            const big = m >= 64;
            const bm: usize = if (big) 64 else 16;
            const bn: usize = if (big) 128 else 64;
            var a: cuda.Args = .{};
            for ([_]u64{ x, xs, w.w.ptr, w.s.ptr, w.b.ptr, out, part }) |v| a.add(v);
            for ([_]usize{ m, w.n, w.k, sk, (w.n + 127) / 128 * 128, w.k, sweepOf(m, bm, w.k) }) |v| a.add(cint(v));
            const fold = big and sk > 1;
            const f = if (fold) k.tiles.fact_fold else if (big) k.tiles.fact else k.lane;
            if (f.handle == null) return error.UnsupportedQuantization;
            const shared: u32 = if (big) tk.fact_smem else qmm_smem;
            const z: usize = if (fold) 1 else sk;
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(m, bm) * cdiv(w.n, bn)), .z = @intCast(z) }, .block = .{ .x = if (big) 256 else 128 }, .shared = shared }, stream, &a);
            return z;
        }

        /// Rows [r0, r0 + n)'s read-out on flashnext_hcf.cu.
        pub fn readout(tri: anytype, k: *const Kernels, stream: cuda.Stream, s: *Scratch, hc_w: HcW, r0: usize, n: usize) !void {
            if (k.tiles.hcf_down.handle == null) return error.UnsupportedQuantization;
            const h = s.h + r0 * wide * 2;
            const pss = s.pss + r0 * pss_n * 4;
            const rinv = s.rinv + r0 * streams * 4;
            const act = s.act + r0 * low * 2;
            const xs_act = s.xs_act + r0 * (low / 32) * 4;
            const inj_ptr = if (hc_w.has_inj == 1) s.inj + r0 * streams * 2 else act;
            const nc = dims / 256;
            var a: cuda.Args = .{};
            for ([_]u64{ h, 0, hc_w.down.w.ptr, hc_w.down.s.ptr, hc_w.down.b.ptr, s.hc_part }) |v| a.add(v);
            for ([_]usize{ n, hc_w.n_down, wide, hc_sk, wide, sweepOf(n, 32, wide) }) |v| a.add(cint(v));
            a.add(pss);
            a.add(hc_w.scale.ptr);
            a.add(eps);
            for ([_]usize{ dims, nc, streams }) |v| a.add(cint(v));
            try cuda.launch.launch(k.tiles.hcf_down, .{ .grid = .{ .x = @intCast(cdiv(n, 32) * cdiv(hc_w.n_down, 192)) }, .block = .{ .x = 256 }, .shared = tk.hcf_down_smem }, stream, &a);
            try tri.hcReduceAct(s.hc_part, act, xs_act, inj_ptr, 1, n, streams, low, hc_w.n_down, hc_w.has_inj);
            var b: cuda.Args = .{};
            for ([_]u64{ act, xs_act, hc_w.up.w.ptr, hc_w.up.s.ptr, hc_w.up.b.ptr, s.proj }) |v| b.add(v);
            for ([_]usize{ n, wide, low, 1, low, sweepOf(n, 64, low) }) |v| b.add(cint(v));
            b.add(@as(u64, 0));
            b.add(@as(u64, 0));
            b.add(@as(f32, 0));
            for ([_]usize{ dims, nc, streams }) |v| b.add(cint(v));
            try cuda.launch.launch(k.tiles.hcf_up, .{ .grid = .{ .x = @intCast(cdiv(n, 64) * cdiv(wide, 128)) }, .block = .{ .x = 256 }, .shared = tk.hcf_up_smem }, stream, &b);
            try tri.hcRinv(pss, rinv, eps, n, dims, nc, streams);
            try tri.hcMixH(s.proj, h, rinv, hc_w.scale.ptr, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, n, dims, streams);
        }

        /// Rows of a prompt pass from which the BF16 read-out takes the fused tiles (TF_FLASHNEXT_READOUT_FUSED=1).
        pub const fused_rows: usize = 768;

        /// Whether readoutFused takes these weights: the BF16 read-out shapes.
        pub fn nativeFused(hc_w: HcW) bool {
            const down = hc_w.down.native orelse return false;
            const up = hc_w.up.native orelse return false;
            return down.mode == .bf16 and up.mode == .bf16 and down.scale == 1.0 and up.scale == 1.0 and streams == 4 and
                dims % 64 == 0 and down.k == wide and down.n == hc_w.n_down and down.n <= 336 and down.n % 2 == 0 and
                up.k == low and (low == 320 or low == 256) and up.n == wide;
        }

        /// The down tile whose CTAs take the fewest waves over `sms`.
        pub fn pickDown(n: usize, sms: usize) usize {
            var best: usize = 0;
            var best_cost: usize = std.math.maxInt(usize);
            for (tk.hcn_down_mt, 0..) |mt, i| {
                const cost = cdiv(cdiv(n, 16 * mt) * 2, @max(sms, 1)) * mt;
                if (cost <= best_cost) {
                    best = i;
                    best_cost = cost;
                }
            }
            return best;
        }

        /// The fused down over rows [0, n) on `f`, a tile of 16 * mt rows.
        pub fn fusedDown(f: cuda.Function, mt: usize, stream: cuda.Stream, h: u64, pss: u64, scale: u64, down: cuda.qmmf.Weight, part: u64, n: usize, e: f32) !void {
            var a: cuda.Args = .{};
            for ([_]u64{ h, pss, scale, down.codes, part }) |v| a.add(v);
            for ([_]usize{ n, down.n, down.k, cuda.qmmf.slices(down), dims, dims / 256, streams }) |v| a.add(cint(v));
            a.add(e);
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(n, 16 * mt) * 2) }, .block = .{ .x = 224 }, .shared = tk.hcnDownSmem(mt) }, stream, &a);
        }

        /// The fused up+mix over rows [0, n) on `f`.
        pub fn fusedUpMix(f: cuda.Function, stream: cuda.Stream, act: u64, up: cuda.qmmf.Weight, h: u64, pss: u64, scale: u64, mixed: u64, xsm: u64, n: usize, e: f32) !void {
            const mt = tk.hcn_up_mt;
            var b: cuda.Args = .{};
            for ([_]u64{ act, up.codes, h, pss, scale, mixed, xsm }) |v| b.add(v);
            for ([_]usize{ n, dims, dims / 256 }) |v| b.add(cint(v));
            b.add(e);
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(n, 16 * mt) * (dims / 32)) }, .block = .{ .x = 256 }, .shared = tk.hcnUpSmem(mt) }, stream, &b);
        }

        /// Rows [r0, r0 + n) of the BF16 read-out in three launches.
        pub fn readoutFused(tri: anytype, k: *const Kernels, stream: cuda.Stream, s: *Scratch, hc_w: HcW, r0: usize, n: usize) !void {
            const down = hc_w.down.native orelse return error.UnexpectedTensor;
            const up = hc_w.up.native orelse return error.UnexpectedTensor;
            if (n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor; // one slice within hc_part (hcPartRows)
            const h = s.h + r0 * wide * 2;
            const pss = s.pss + r0 * pss_n * 4;
            const act = s.act + r0 * low * 2;
            const xs_act = s.xs_act + r0 * (low / 32) * 4;
            const inj = if (hc_w.has_inj == 1) s.inj + r0 * streams * 2 else act;
            const di = pickDown(n, k.tiles.sms);
            try fusedDown(k.tiles.hcn_down[di], tk.hcn_down_mt[di], stream, h, pss, hc_w.scale.ptr, down, s.hc_part, n, eps);
            try tri.hcReduceAct(s.hc_part, act, xs_act, inj, 1, n, streams, low, hc_w.n_down, hc_w.has_inj);
            try fusedUpMix(k.tiles.hcn_up, stream, act, up, h, pss, hc_w.scale.ptr, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, n, eps);
        }

        /// Whether fn_hcn_mxfp8_down_act_2w_sk8 applies: M <= 16, MXFP8 scale 1, SK=8, K % 2048 == 0, and scratch fits.
        pub fn smallMxfp8DownEligible(down: cuda.qmmf.Weight, n: usize, n_down: usize, has_inj: usize, hc_part_bytes: usize) bool {
            const expect_n: usize = low + if (has_inj == 1) streams else 0;
            return n > 0 and n <= 16 and streams == 4 and down.mode == .mxfp8 and down.scale == 1.0 and
                down.k == wide and down.k % 2048 == 0 and cuda.qmmf.slices(down) == 8 and
                down.n == n_down and down.n == expect_n and
                cdiv(down.n, 16) <= tk.hcn_down_act_max_tiles and
                8 * n * n_down * 4 <= hc_part_bytes;
        }

        /// Whether fn_hcn_mxfp8_up_mix_dec16_k4{_n16} applies: M <= 16, low == 256, MXFP8 scale 1, SK=1.
        pub fn smallMxfp8UpEligible(up: cuda.qmmf.Weight, n: usize) bool {
            return n > 0 and n <= 16 and streams == 4 and low == 256 and dims % 32 == 0 and
                up.mode == .mxfp8 and up.scale == 1.0 and up.k == low and up.n == wide and
                cuda.qmmf.slices(up) == 1;
        }

        /// 2-warp SK=8 MXFP8 HC down + fused last-CTA reduce_act over rows [0, n) (M <= 16).
        pub fn downActSmallMxfp8(f: cuda.Function, pdl: bool, stream: cuda.Stream, norm: u64, down: cuda.qmmf.Weight, part: u64, cnt: u64, act: u64, inj: u64, n: usize, has_inj: usize) !void {
            var a: cuda.Args = .{};
            for ([_]u64{ norm, down.codes, down.scales, part, cnt, act, inj }) |v| a.add(v);
            for ([_]usize{ n, down.n, down.k, low, has_inj }) |v| a.add(cint(v));
            try cuda.launch.launch(f, .{
                .grid = .{ .x = @intCast(cdiv(down.n, 16) * 8) },
                .block = .{ .x = 64 },
                .pdl = pdl,
            }, stream, &a);
        }

        /// 16-col/CTA MXFP8 HC up+mix over rows [0, n) (M <= 16, low == 256), eliding XSM.
        pub fn upMixSmallMxfp8N16(f: cuda.Function, pdl: bool, stream: cuda.Stream, act: u64, up: cuda.qmmf.Weight, norm: u64, mixed: u64, n: usize) !void {
            var b: cuda.Args = .{};
            for ([_]u64{ act, up.codes, up.scales, norm, mixed }) |v| b.add(v);
            for ([_]usize{ n, dims }) |v| b.add(cint(v));
            try cuda.launch.launch(f, .{
                .grid = .{ .x = @intCast(dims / 16) },
                .block = .{ .x = 128 },
                .pdl = pdl,
            }, stream, &b);
        }

        /// 32-col/CTA MXFP8 HC up+mix over rows [0, n) (M <= 16, low == 256), writing XSM.
        pub fn upMixSmallMxfp8(f: cuda.Function, pdl: bool, stream: cuda.Stream, act: u64, up: cuda.qmmf.Weight, norm: u64, mixed: u64, xsm: u64, n: usize) !void {
            var b: cuda.Args = .{};
            for ([_]u64{ act, up.codes, up.scales, norm, mixed, xsm }) |v| b.add(v);
            for ([_]usize{ n, dims }) |v| b.add(cint(v));
            try cuda.launch.launch(f, .{
                .grid = .{ .x = @intCast(dims / 32) },
                .block = .{ .x = 128 },
                .pdl = pdl,
            }, stream, &b);
        }

        test "fused read-out: the down tile is the one whose waves over 48 SMs cost least" {
            try std.testing.expectEqual(@as(usize, 4), tk.hcn_down_mt[pickDown(3072, 48)]);
            try std.testing.expectEqual(@as(usize, 3), tk.hcn_down_mt[pickDown(2048, 48)]);
            try std.testing.expectEqual(@as(usize, 4), tk.hcn_down_mt[pickDown(1536, 48)]);
            try std.testing.expectEqual(@as(usize, 3), tk.hcn_down_mt[pickDown(1024, 48)]);
            try std.testing.expectEqual(@as(usize, 2), tk.hcn_down_mt[pickDown(64, 48)]);
        }

        test "fused read-out: small-M MXFP8 down+act and up+mix eligibility enforces shape, scale, SK and scratch bounds" {
            const n_down: usize = low + streams;
            const down = cuda.mxfp8.weight(0, 0, n_down, wide);
            const up = cuda.mxfp8.weight(0, 0, wide, low);
            const need_bytes = 8 * 16 * n_down * 4;
            try std.testing.expectEqual(@as(u32, 8), cuda.qmmf.slices(down));
            try std.testing.expectEqual(@as(u32, 1), cuda.qmmf.slices(up));
            try std.testing.expect(smallMxfp8DownEligible(down, 1, n_down, 1, need_bytes));
            try std.testing.expect(smallMxfp8DownEligible(down, 16, n_down, 1, need_bytes));
            try std.testing.expect(!smallMxfp8DownEligible(down, 0, n_down, 1, need_bytes));
            try std.testing.expect(!smallMxfp8DownEligible(down, 17, n_down, 1, need_bytes));
            try std.testing.expect(!smallMxfp8DownEligible(down, 16, n_down, 1, need_bytes - 4));
            try std.testing.expect(!smallMxfp8DownEligible(down, 1, n_down, 0, need_bytes));
            const mix_down = cuda.mxfp8.weight(0, 0, low, wide);
            try std.testing.expect(smallMxfp8DownEligible(mix_down, 1, low, 0, need_bytes));
            var bf16_down = down;
            bf16_down.mode = .bf16;
            try std.testing.expect(!smallMxfp8DownEligible(bf16_down, 8, n_down, 1, need_bytes));
            var scaled = down;
            scaled.scale = 0.5;
            try std.testing.expect(!smallMxfp8DownEligible(scaled, 8, n_down, 1, need_bytes));
            const expect_up = low == 256;
            try std.testing.expectEqual(expect_up, smallMxfp8UpEligible(up, 1));
            try std.testing.expectEqual(expect_up, smallMxfp8UpEligible(up, 16));
            try std.testing.expect(!smallMxfp8UpEligible(up, 0));
            try std.testing.expect(!smallMxfp8UpEligible(up, 17));
        }

        /// The grouped experts on flashnext_fexp.cu's 64-pair tiles (expert_rows' bits), wn column blocks a CTA.
        pub fn experts(stream: cuda.Stream, f: cuda.Function, wn: usize, x: u64, x_stride: usize, slot_n: usize, w: u64, kg: usize, nb: usize, plan: cuda.grouped.Plan, out: u64, n: usize, items: usize) !void {
            var a = cuda.experts.Affine4Experts.argsOf(x, x_stride, slot_n, w, kg, nb, plan, out, n);
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(items * cdiv(nb, wn)) }, .block = .{ .x = 256 }, .shared = tk.fexp_smem }, stream, &a);
        }

        /// `experts` reading scale/bias pairs through `table` when nonzero, otherwise the direct `experts` kernel.
        pub fn expertsMaybeIdx(stream: cuda.Stream, f: cuda.Function, f_idx: cuda.Function, wn: usize, x: u64, x_stride: usize, slot_n: usize, w: u64, table: u64, kg: usize, nb: usize, plan: cuda.grouped.Plan, out: u64, n: usize, items: usize) !void {
            if (table == 0) return experts(stream, f, wn, x, x_stride, slot_n, w, kg, nb, plan, out, n, items);
            var a = cuda.experts.RowsExperts.argsOfIdx(x, x_stride, slot_n, w, table, kg, nb, plan, out, n);
            try cuda.launch.launch(f_idx, .{ .grid = .{ .x = @intCast(items * cdiv(nb, wn)) }, .block = .{ .x = 256 }, .shared = tk.fexp_idx_smem }, stream, &a);
        }
    };
}
