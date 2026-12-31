const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Clean-room 0-ULP two-pass INT8-g16 QSA block pool and selector (160 B/block, -37.5% pooled VRAM).
        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const state = @import("cuda_batch_state.zig").NS(S);
        const g16 = core.contract.sym_int8_qsa.g16;

        pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_QSA_INT8";
        /// Bytes per pooled INT8-g16 block: 128 i8 + 8 f16 scales + 3 f32 bounds + 4B pad = 160 B (-37.5%).
        pub const block_bytes: usize = g16.int8_block_bytes;
        /// Rows compacted/rescored/finalized per candidate-scratch slice.
        pub const slice_rows: usize = 8;

        /// Whether TF_FLASHNEXT_QSA_INT8 is enabled (opt-in, default false; malformed text refused at startup).
        pub fn on() bool {
            return @import("sys").environment.read(bool, env_flag, false) catch false;
        }

        fn cdiv(a: usize, b: usize) usize {
            return (a + b - 1) / b;
        }

        fn alignUp(n: usize, a: usize) usize {
            return (n + a - 1) & ~(a - 1);
        }

        /// Offsets into the engine's INT8 QSA candidate/fail-closed scratch buffer for stride `nb`.
        pub const Layout = struct {
            cand_ids: usize,
            cand_sc: usize,
            cand_n: usize,
            row_nf: usize,
            total: usize,

            pub fn of(nb: usize) Layout {
                const cand_ids: usize = 0;
                const cand_sc = alignUp(slice_rows * nb * @sizeOf(i32), 256);
                const cand_n = alignUp(cand_sc + slice_rows * nb * @sizeOf(f32), 256);
                const row_nf = alignUp(cand_n + slice_rows * @sizeOf(i32), 256);
                const total = alignUp(row_nf + state.att_rows * @sizeOf(i32), 256);
                return .{ .cand_ids = cand_ids, .cand_sc = cand_sc, .cand_n = cand_n, .row_nf = row_nf, .total = total };
            }
        };

        /// Pure function of `score_grid = cdiv(blocks, 64)` so CUDA graph keys stay synchronized.
        pub fn rescoreCtas(blocks: usize) u32 {
            const sg = cdiv(blocks, 64);
            return @min(@as(u32, 256), @max(@as(u32, 1), @as(u32, @intCast(sg * 8))));
        }

        pub const Kernels = struct {
            mod: cuda.Module,
            pool: cuda.Function,
            pool_media: cuda.Function,
            pool_paged: cuda.Function,
            scores_r1: cuda.Function,
            scores_r8: cuda.Function,
            scores_r8_paged: cuda.Function,
            scores_gen: cuda.Function,
            compact: cuda.Function,
            rescore: cuda.Function,
            rescore_media: cuda.Function,
            rescore_paged: cuda.Function,
            finalize: cuda.Function,
            scratch: ?cuda.DeviceBuffer = null,
            scratch_nb: usize = 0,

            pub fn load(d: *const cuda.Driver) !Kernels {
                var mod = try cuda.Module.load(d, cuda.kernels.flashnext_qsa_int8);
                errdefer mod.unload();
                return .{
                    .mod = mod,
                    .pool = try mod.function("fn_qsa_pool_int8"),
                    .pool_media = try mod.function("fn_qsa_pool_int8_media"),
                    .pool_paged = try mod.function("fn_qsa_pool_int8_paged"),
                    .scores_r1 = try mod.function("fn_qsa_int8_scores_r1"),
                    .scores_r8 = try mod.function("fn_qsa_int8_scores_r8"),
                    .scores_r8_paged = try mod.function("fn_qsa_int8_scores_r8_paged"),
                    .scores_gen = try mod.function("fn_qsa_int8_scores_gen"),
                    .compact = try mod.function("fn_qsa_int8_compact"),
                    .rescore = try mod.function("fn_qsa_int8_rescore"),
                    .rescore_media = try mod.function("fn_qsa_int8_rescore_media"),
                    .rescore_paged = try mod.function("fn_qsa_int8_rescore_paged"),
                    .finalize = try mod.function("fn_qsa_int8_finalize"),
                };
            }

            pub fn deinit(k: *Kernels) void {
                if (k.scratch) |*b| b.free();
                k.scratch = null;
                k.scratch_nb = 0;
                k.mod.unload();
            }

            pub fn needsGrow(k: *const Kernels, nb: usize) bool {
                return k.scratch == null or k.scratch_nb < nb;
            }

            /// Caller must have drained the stream and cleared graphs before growing an existing buffer.
            pub fn grow(k: *Kernels, d: *const cuda.Driver, stream: cuda.Stream, nb: usize) !void {
                if (k.scratch) |*b| b.free();
                k.scratch = null;
                k.scratch_nb = 0;
                const lay = Layout.of(nb);
                var buf = try cuda.DeviceBuffer.alloc(d, lay.total);
                errdefer buf.free();
                // Zero once on alloc; fn_qsa_int8_finalize clears row_nf[r] = 0 after every row for graph replay.
                try buf.fill8(0, stream.handle);
                k.scratch = buf;
                k.scratch_nb = nb;
            }
        };

        /// Ensure the engine's INT8 QSA scratch covers stride `nb`, draining and clearing graphs on growth.
        pub fn reserve(e: anytype, nb: usize) !void {
            const qi = if (e.batch_k.qsa_int8) |*q| q else return;
            if (!qi.needsGrow(nb)) return;
            try e.complete();
            e.round_graph.clear();
            e.graphs.clear(e.gpa);
            try qi.grow(e.driver, e.stream.*, nb);
        }

        /// Pool `n` newly written indexer-key rows into 160 B/block INT8-g16 + exact FP64 round-up error bounds.
        pub fn pool(self: anytype, lw: anytype, ikc: u64, pooled: u64, pos: u64, n: usize) !void {
            const qi = &(self.k.qsa_int8 orelse return error.UnexpectedTensor);
            const pg = self.seq.pg;
            var a: cuda.Args = .{};
            a.add(ikc);
            a.add(pooled);
            a.add(pos);
            a.add(lw.ik_scale.ptr);
            a.add(self.s.inv);
            a.add(@as(f32, wt.eps));
            a.add(wt.cint(n));
            a.add(wt.cint(wt.half));
            a.add(wt.cint(wt.index_ratio));
            const f = if (self.seq.media) |m| blk: {
                a.add(m.image.rope);
                a.add(@as(i32, @intCast(m.image.n)));
                a.add(m.image.delta);
                break :blk qi.pool_media;
            } else if (pg.pt != 0) blk: {
                a.add(pg);
                break :blk qi.pool_paged;
            } else qi.pool;
            try cuda.launch.launch(f, .{
                .pdl = self.k.pdl,
                .grid = .{ .x = @intCast(n / wt.index_ratio + 2) },
                .block = .{ .x = wt.index_dim },
            }, self.stream, &a);
        }

        /// 0-ULP two-pass QSA block selection: Pass-1 INT8 screen -> compact -> exact BF16 rescore -> finalize.
        pub fn select(
            self: anytype,
            lw: anytype,
            ai: usize,
            iq: u64,
            pos: u64,
            ids: u64,
            nkr: u64,
            spr: u64,
            nb: usize,
            m: usize,
            ends: usize,
        ) !void {
            if (ends / wt.index_ratio <= wt.index_top) {
                // Dense fast-exit: all rows have complete <= top, fn_qsa_select writes nkr/spr without reading scores.
                var fa: cuda.Args = .{};
                fa.add(self.seq.scores);
                fa.add(pos);
                fa.add(ids);
                fa.add(nkr);
                fa.add(spr);
                fa.add(wt.cint(nb));
                fa.add(wt.cint(wt.index_idw));
                fa.add(wt.cint(wt.index_top));
                fa.add(wt.cint(wt.index_ratio));
                return cuda.launch.launch(self.k.select, .{
                    .pdl = self.k.pdl,
                    .grid = .{ .x = @intCast(m) },
                    .block = .{ .x = 1024 },
                }, self.stream, &fa);
            }
            const qi = &(self.k.qsa_int8 orelse return error.UnexpectedTensor);
            const sb = qi.scratch orelse return error.UnexpectedTensor;
            const lay = Layout.of(qi.scratch_nb);
            const cand_ids = sb.ptr + lay.cand_ids;
            const cand_sc = sb.ptr + lay.cand_sc;
            const cand_n = sb.ptr + lay.cand_n;
            const row_nf = sb.ptr + lay.row_nf;
            const pooled = self.seq.pooled[ai].ptr;
            const ikc = self.seq.ikc[ai].ptr;
            const pg = self.seq.pg;
            const blocks = @min(nb, cdiv(ends, wt.index_ratio));

            // Pass 1: quantized interval lower/upper bounds packed into self.seq.scores ([m, nb] u32).
            var sc: cuda.Args = .{};
            sc.add(iq);
            sc.add(pooled);
            sc.add(pos);
            sc.add(self.seq.scores);
            sc.add(row_nf);
            sc.add(wt.cint(nb));
            if (wt.index_heads != 4 and pg.pt == 0) sc.add(wt.cint(wt.index_heads));
            sc.add(wt.cint(wt.index_ratio));
            sc.add(wt.cint(wt.index_top));
            sc.add(wt.cint(m));
            if (pg.pt != 0) sc.add(pg);
            if (pg.pt != 0) {
                try cuda.launch.launch(qi.scores_r8_paged, .{
                    .pdl = self.k.pdl,
                    .grid = .{ .x = @intCast(cdiv(m, 8)), .y = @intCast(cdiv(blocks, 256)) },
                    .block = .{ .x = 256 },
                }, self.stream, &sc);
            } else if (wt.index_heads != 4) {
                try cuda.launch.launch(qi.scores_gen, .{
                    .pdl = self.k.pdl,
                    .grid = .{ .x = @intCast(m), .y = @intCast(cdiv(blocks, 128)) },
                    .block = .{ .x = 256 },
                }, self.stream, &sc);
            } else if (m == 1) {
                try cuda.launch.launch(qi.scores_r1, .{
                    .pdl = self.k.pdl,
                    .grid = .{ .x = 1, .y = @intCast(cdiv(blocks, 128)) },
                    .block = .{ .x = 256 },
                }, self.stream, &sc);
            } else {
                try cuda.launch.launch(qi.scores_r8, .{
                    .pdl = self.k.pdl,
                    .grid = .{ .x = @intCast(cdiv(m, 8)), .y = @intCast(cdiv(blocks, 256)) },
                    .block = .{ .x = 256 },
                }, self.stream, &sc);
            }

            // Pass 2 (sliced in 8-row groups): 8192-bin SMEM compact -> exact BF16 rescore -> exact radix finalize.
            const rctas = rescoreCtas(blocks);
            var r0: usize = 0;
            while (r0 < m) : (r0 += slice_rows) {
                const sm: u32 = @intCast(@min(slice_rows, m - r0));
                var ca: cuda.Args = .{};
                ca.add(self.seq.scores);
                ca.add(pos);
                ca.add(row_nf);
                ca.add(cand_ids);
                ca.add(cand_n);
                ca.add(nkr);
                ca.add(spr);
                ca.add(wt.cint(nb));
                ca.add(wt.cint(wt.index_top));
                ca.add(wt.cint(wt.index_ratio));
                ca.add(wt.cint(r0));
                try cuda.launch.launch(qi.compact, .{ .pdl = self.k.pdl, .grid = .{ .x = sm }, .block = .{ .x = 1024 } }, self.stream, &ca);

                var ra: cuda.Args = .{};
                ra.add(iq);
                ra.add(ikc);
                ra.add(lw.ik_scale.ptr);
                ra.add(self.s.inv);
                ra.add(@as(f32, wt.eps));
                ra.add(cand_ids);
                ra.add(cand_n);
                ra.add(cand_sc);
                ra.add(wt.cint(nb));
                ra.add(wt.cint(wt.index_heads));
                ra.add(wt.cint(wt.half));
                ra.add(wt.cint(wt.index_ratio));
                ra.add(wt.cint(r0));
                const rf = if (self.seq.media) |med| blk: {
                    ra.add(med.image.rope);
                    ra.add(@as(i32, @intCast(med.image.n)));
                    ra.add(med.image.delta);
                    break :blk qi.rescore_media;
                } else if (pg.pt != 0) blk: {
                    ra.add(pg);
                    break :blk qi.rescore_paged;
                } else qi.rescore;
                try cuda.launch.launch(rf, .{ .pdl = self.k.pdl, .grid = .{ .x = sm, .y = rctas }, .block = .{ .x = 128 } }, self.stream, &ra);

                var fa: cuda.Args = .{};
                fa.add(self.seq.scores);
                fa.add(cand_ids);
                fa.add(cand_sc);
                fa.add(cand_n);
                fa.add(pos);
                fa.add(row_nf);
                fa.add(ids);
                fa.add(nkr);
                fa.add(spr);
                fa.add(wt.cint(nb));
                fa.add(wt.cint(wt.index_idw));
                fa.add(wt.cint(wt.index_top));
                fa.add(wt.cint(wt.index_ratio));
                fa.add(wt.cint(r0));
                try cuda.launch.launch(qi.finalize, .{ .pdl = self.k.pdl, .grid = .{ .x = sm }, .block = .{ .x = 256 } }, self.stream, &fa);
            }
        }

        test "INT8-g16 QSA pooled block is 160 B (-37.5% vs 256 B BF16) and scratch layout is aligned and non-overlapping" {
            try std.testing.expectEqual(@as(usize, 160), block_bytes);
            try std.testing.expectEqual(@as(usize, 5 * 256 / 8), block_bytes);
            const lay = Layout.of(131072); // 512K tokens
            try std.testing.expectEqual(@as(usize, 0), lay.cand_ids % 256);
            try std.testing.expectEqual(@as(usize, 0), lay.cand_sc % 256);
            try std.testing.expectEqual(@as(usize, 0), lay.cand_n % 256);
            try std.testing.expectEqual(@as(usize, 0), lay.row_nf % 256);
            try std.testing.expect(lay.cand_sc >= lay.cand_ids + slice_rows * 131072 * 4);
            try std.testing.expect(lay.cand_n >= lay.cand_sc + slice_rows * 131072 * 4);
            try std.testing.expect(lay.row_nf >= lay.cand_n + slice_rows * 4);
            try std.testing.expect(lay.total >= lay.row_nf + state.att_rows * 4);
            // Total engine scratch at 512K context is ~8 MiB + 1.5 KiB (vs 120 MiB saved in pooled QSA cache).
            try std.testing.expect(lay.total < 9 * 1024 * 1024);
            try std.testing.expectEqual(@as(u32, 8), rescoreCtas(1));
            try std.testing.expectEqual(@as(u32, 256), rescoreCtas(32768));
            try std.testing.expectEqual(rescoreCtas(640), rescoreCtas(577));
        }
    };
}
