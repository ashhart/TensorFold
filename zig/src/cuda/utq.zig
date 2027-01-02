//! NVIDIA CUDA (`sm_80..sm_121`) runtime kernels and dispatch helpers for `utq.v1`.

const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
pub const reuse = @import("utq_reuse.zig");

/// Blackwell desktop (`sm_120`) and DGX Spark GB10 (`sm_121`) share the zero-spill UTQ decode accelerators.
pub fn supportsDecodeAccelerators(capability: u32) bool {
    return capability == 120 or capability == 121;
}

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub fn Backend(comptime utq: type) type {
    return struct {
        pub const CodebookId = utq.CodebookId;
        pub const mixed_supported_mask: u32 = reuse.mixedSupportedMask(utq);

        pub const ExpertTile = extern struct {
            expert: u32,
            m_start: u32,
            m_cnt: u32,
            pad: u32 = 0,
        };

        pub const FusedDenseDesc = extern struct {
            words: [4]u64 = .{ 0, 0, 0, 0 },
            scales: [4]u64 = .{ 0, 0, 0, 0 },
            rt_end: [4]u32 = .{ 0, 0, 0, 0 },
            col_off: [4]u32 = .{ 0, 0, 0, 0 },
            orig_n: [4]u32 = .{ 0, 0, 0, 0 },
            num_projs: u32 = 0,
            total_n_rt: u32 = 0,
            k: u32 = 0,
            out_stride: u32 = 0,
        };

        comptime {
            if (@sizeOf(ExpertTile) != 16) @compileError("ExpertTile ABI size mismatch");
            if (@sizeOf(FusedDenseDesc) != 128) @compileError("FusedDenseDesc ABI size mismatch");
        }

        pub const PairSpec = struct {
            cb: CodebookId,
            bpw_x2: u8,
        };

        pub const valid_pairs = [_]PairSpec{
            .{ .cb = .gauss128_i8, .bpw_x2 = 3 },
            .{ .cb = .gauss128_i8, .bpw_x2 = 4 },
            .{ .cb = .gauss128_i8, .bpw_x2 = 5 },
            .{ .cb = .gauss128_i8, .bpw_x2 = 6 },
            .{ .cb = .gauss128_i8, .bpw_x2 = 7 },
            .{ .cb = .gauss512_i8, .bpw_x2 = 8 },
            .{ .cb = .gauss512_i8, .bpw_x2 = 9 },
            .{ .cb = .gauss512_i8, .bpw_x2 = 10 },
            .{ .cb = .gauss512_i8, .bpw_x2 = 11 },
            .{ .cb = .gauss512_i8, .bpw_x2 = 12 },
            .{ .cb = .gauss1024_i8, .bpw_x2 = 8 },
            .{ .cb = .gauss1024_i8, .bpw_x2 = 9 },
            .{ .cb = .gauss1024_i8, .bpw_x2 = 10 },
            .{ .cb = .gauss1024_i8, .bpw_x2 = 11 },
            .{ .cb = .gauss1024_i8, .bpw_x2 = 12 },
        };

        /// Returns true iff `(bpw_x2, cb)` has compiled CUDA kernels in this module.
        pub fn supportedRateCodebook(bpw_x2: u8, cb: CodebookId) bool {
            return utq.luts.core15RateCodebook(bpw_x2, cb);
        }

        /// Bitmask of `pairBit` indices supported by compiled CUDA kernels.
        pub const supported_pair_mask: u32 = utq.feature_checks.core15_pair_mask;

        /// Maps a CUDA-supported `(cb, bpw_x2)` pair to its dense slot index, or null if unsupported.
        pub fn pairIndex(cb: CodebookId, bpw_x2: u8) ?usize {
            if (!supportedRateCodebook(bpw_x2, cb)) return null;
            return utq.plan.pairBit(cb, bpw_x2) orelse return null;
        }

        pub const DenseWeight = struct {
            words: u64,
            scales: u64,
            signs: u64,
            lut_i8: u64,
            n: u32,
            k: u32,
            eff_n: u32,
            eff_k: u32,
            bpw_x2: u8,
            codebook: CodebookId,
            e_rate_cb: u64 = 0,
            e_word_off: u64 = 0,
            pair_mask: u32 = 0,
            num_experts: u32,
            signs_shared: bool,
        };

        pub const MoeWeight = DenseWeight;

        /// Exact tight upper bound on 128-row expert tiles for `slots` routed slots across `num_experts` experts.
        pub fn maxExpertTiles(slots: u32, num_experts: u32) u32 {
            const k = @min(slots, num_experts);
            return k + ((slots - k) >> 7);
        }

        pub const FusedDensePlan = struct {
            desc: FusedDenseDesc,
            pair_idx: usize,
            total_n: u32,
        };

        /// Validates fused dense projections and builds the shared CUDA `FusedDenseDesc`.
        pub fn buildFusedDensePlan(
            ws: []const DenseWeight,
            out_cols: []const u32,
            out_stride: u32,
            require_same_signs: bool,
        ) !FusedDensePlan {
            if (ws.len == 0 or ws.len > 4 or ws.len != out_cols.len) return error.InvalidUtqShape;
            const w0 = ws[0];
            const pair_idx = pairIndex(w0.codebook, w0.bpw_x2) orelse return error.InvalidRateCodebook;
            if (w0.k == 0 or (w0.k % 128) != 0) return error.InvalidUtqShape;
            var desc: FusedDenseDesc = .{
                .num_projs = @intCast(ws.len),
                .total_n_rt = 0,
                .k = w0.k,
                .out_stride = out_stride,
            };
            var total_n: u32 = 0;
            for (ws, out_cols, 0..) |w, col, p| {
                if (w.n == 0 or (w.n % 32) != 0 or w.k != w0.k) return error.InvalidUtqShape;
                if (w.codebook != w0.codebook or w.bpw_x2 != w0.bpw_x2) return error.InvalidRateCodebook;
                if (w.lut_i8 != w0.lut_i8) return error.InvalidUtqShape;
                if (require_same_signs and w.signs != w0.signs) return error.InvalidUtqShape;
                const col_end = std.math.add(u32, col, w.n) catch return error.InvalidUtqShape;
                if (col_end > out_stride) return error.InvalidUtqShape;
                total_n = std.math.add(u32, total_n, w.n) catch return error.InvalidUtqShape;
                desc.words[p] = w.words;
                desc.scales[p] = w.scales;
                desc.orig_n[p] = w.n;
                desc.col_off[p] = col;
                desc.total_n_rt += w.n / 32;
                desc.rt_end[p] = desc.total_n_rt;
            }
            return .{ .desc = desc, .pair_idx = pair_idx, .total_n = total_n };
        }

        /// Keep a full projection when it fits. Otherwise reuse at most 32 MiB per strip, in whole 32-row tiles.
        pub fn denseStripRows(n: u32, k: u32, bytes: usize) u32 {
            if (k == 0 or k % 128 != 0 or n % 32 != 0) return 0;
            const tile = @as(usize, k) * 32 * @sizeOf(u16);
            const capacity = bytes / tile;
            const tiles = if (capacity >= n / 32) n / 32 else @min(capacity, @max(1, (32 << 20) / tile));
            return @as(u32, @min(tiles, 65535)) * 32;
        }

        pub const DenseKernel = enum { dec1, prefill };

        pub const DenseDispatch = struct {
            kernel: DenseKernel,
            grid_x: u32,
            grid_y: u32,
            block_x: u32,
            split_k: u32,
            reduce_scale: f32,
        };

        /// Select a row-invariant dense kernel for decode/verify batches M=1..16 via grid.y = rows.
        pub fn denseDispatch(n: u32, k: u32, rows: u32) DenseDispatch {
            const n_rt = n / 32;
            if (rows > 16) return .{ .kernel = .prefill, .grid_x = n_rt, .grid_y = (rows + 63) / 64, .block_x = 256, .split_k = 1, .reduce_scale = 1 };
            const split = pickSplitK(n, k);
            return .{ .kernel = .dec1, .grid_x = (n_rt + 1) / 2, .grid_y = rows, .block_x = 256, .split_k = split, .reduce_scale = utq.format.inv_128_f32 };
        }

        /// Derive Split-K from the layer shape so concurrency cannot change the reduction order.
        pub fn pickSplitK(n: u32, k: u32) u32 {
            if (n < 32 or k < 256) return 1;
            if (k >= 2048 and n <= 16384) return 8;
            const n_rt = n >> 5;
            const target_ctas: u32 = 256;
            if (n_rt >= target_ctas) return 1;
            const want = (target_ctas + n_rt - 1) / n_rt;
            return @max(@as(u32, 1), @min(@as(u32, 8), @min(want, k >> 7)));
        }

        /// Batch-invariant MoE Split-K: high split-K for wide-K gate/up, single-pass for narrow-K down.
        pub fn pickMoeSplitK(n: u32, k: u32, top_k: u32) u32 {
            if (n < 32 or k < 256) return 1;
            if (k >= 1024) return @min(@as(u32, 8), k >> 7);
            if ((n >> 5) * @max(top_k, 1) >= 256) return 1;
            return pickSplitK(n, k);
        }

        /// Validates Split-K decode batch bounds (`1`); larger batches use per-row grid.y or prompt prefill.
        pub fn validateDecodeSkBatch(b_actual: u32) !void {
            if (b_actual != 1) return error.UnsupportedBatchSize;
        }

        fn fmtZ(buf: []u8, comptime fmt_str: []const u8, args: anytype) ![:0]const u8 {
            if (buf.len == 0) return error.NoSpaceLeft;
            const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt_str, args);
            buf[s.len] = 0;
            return buf[0..s.len :0];
        }

        pub fn decodeSkName(buf: []u8, cb: CodebookId, bpw_x2: u8) ![:0]const u8 {
            if (!supportedRateCodebook(bpw_x2, cb)) return error.InvalidRateCodebook;
            return fmtZ(buf, "utq_dec_sk_cb{d}_r{d}_b1", .{ @backingInt(cb), bpw_x2 });
        }

        pub fn denseDecodeName(buf: []u8, cb: CodebookId, bpw_x2: u8) ![:0]const u8 {
            if (!supportedRateCodebook(bpw_x2, cb)) return error.InvalidRateCodebook;
            return fmtZ(buf, "utq_dense_dec_cb{d}_r{d}_b1", .{ @backingInt(cb), bpw_x2 });
        }

        pub fn prefillBf16Name(buf: []u8, cb: CodebookId, bpw_x2: u8) ![:0]const u8 {
            if (!supportedRateCodebook(bpw_x2, cb)) return error.InvalidRateCodebook;
            return fmtZ(buf, "utq_pre_bf16_cb{d}_r{d}", .{ @backingInt(cb), bpw_x2 });
        }

        pub fn dequantBf16Name(buf: []u8, cb: CodebookId, bpw_x2: u8) ![:0]const u8 {
            if (!supportedRateCodebook(bpw_x2, cb)) return error.InvalidRateCodebook;
            return fmtZ(buf, "utq_deq_bf16_cb{d}_r{d}", .{ @backingInt(cb), bpw_x2 });
        }

        pub const Kernels = struct {
            const FastOps = @import("utq_fast.zig").Fast(utq, Backend(utq));
            d: *const Driver,
            mod: Module,
            fast: FastOps,
            mixed_lookup: ?Function = null,
            mixed_grouped: ?Function = null,
            int8_gs64_bf16: Function,
            int8_gs64_splitk: Function,
            int8_gs64_splitk_reduce: Function,
            int8_gs64_tc: Function,
            prep_bf16: Function,
            prep_dense_bf16: Function,
            splitk_reduce: Function,
            dense_splitk_reduce: Function,
            build_expert_tiles: Function,
            swiglu: Function,
            splitk_reduce_swiglu: Function,
            bf16_gemm_scaled: Function,
            bf16_gemm_scaled_64: Function,
            dec_sk1: [valid_pairs.len]Function,
            dense_dec1: [valid_pairs.len]Function,
            pre_bf16: [valid_pairs.len]Function,
            prefill_mixed: Function,
            deq_bf16: [valid_pairs.len]Function,

            pub fn load(d: *const Driver) !Kernels {
                if (!kernels.available) return error.BuiltWithoutKernels;
                var mod = try Module.load(d, kernels.utq);
                errdefer mod.unload();
                return fromModule(d, mod);
            }

            pub fn fromModule(d: *const Driver, mod: Module) !Kernels {
                var out: Kernels = .{
                    .d = d,
                    .mod = mod,
                    .fast = try FastOps.fromModule(mod),
                    .int8_gs64_bf16 = try mod.function("utq_int8_gs64_bf16"),
                    .int8_gs64_splitk = try mod.function("utq_int8_gs64_splitk"),
                    .int8_gs64_splitk_reduce = try mod.function("utq_int8_gs64_splitk_reduce"),
                    .int8_gs64_tc = try mod.function("utq_int8_gs64_tc_bf16"),
                    .prep_bf16 = try mod.function("utq_prep_bf16_su"),
                    .prep_dense_bf16 = try mod.function("utq_prep_dense_bf16"),
                    .splitk_reduce = try mod.function("utq_splitk_reduce_f32"),
                    .dense_splitk_reduce = try mod.function("utq_dense_splitk_reduce_bf16"),
                    .build_expert_tiles = try mod.function("utq_build_expert_tiles"),
                    .swiglu = try mod.function("utq_swiglu_bf16"),
                    .splitk_reduce_swiglu = try mod.function("utq_splitk_reduce_swiglu_bf16"),
                    .bf16_gemm_scaled = try mod.function("utq_bf16_gemm_scaled"),
                    .bf16_gemm_scaled_64 = try mod.function("utq_bf16_gemm_scaled_64"),
                    .dec_sk1 = undefined,
                    .dense_dec1 = undefined,
                    .pre_bf16 = undefined,
                    .prefill_mixed = try mod.function("utq_prefill_mixed_bf16"),
                    .deq_bf16 = undefined,
                };
                var buf: [64]u8 = undefined;
                for (valid_pairs, 0..) |p, i| {
                    out.dec_sk1[i] = try mod.function(try decodeSkName(&buf, p.cb, p.bpw_x2));
                    out.dense_dec1[i] = try mod.function(try denseDecodeName(&buf, p.cb, p.bpw_x2));
                    out.pre_bf16[i] = try mod.function(try prefillBf16Name(&buf, p.cb, p.bpw_x2));
                    out.deq_bf16[i] = try mod.function(try dequantBf16Name(&buf, p.cb, p.bpw_x2));
                }
                return out;
            }

            pub fn unload(self: *Kernels) void {
                self.mod.unload();
                self.* = undefined;
            }

            pub fn launchPrepDenseBf16(
                self: *const Kernels,
                stream: Stream,
                x_bf16: u64,
                signs_bits: u64,
                x_rot_bf16: u64,
                orig_k: u32,
                pad_k: u32,
                n_tokens: u32,
            ) !void {
                var a: launch_.Args = .{};
                a.add(x_bf16);
                a.add(signs_bits);
                a.add(x_rot_bf16);
                a.add(orig_k);
                a.add(pad_k);
                a.add(n_tokens);
                const total_warps = n_tokens * (pad_k >> 7);
                const grid_x = (total_warps + 3) >> 2;
                try launch_.launch(self.prep_dense_bf16, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 128 } }, stream, &a);
            }

            pub fn loadDecodeAccelerators(self: *Kernels) !void {
                if (!supportsDecodeAccelerators(try self.d.currentCapability())) return;
                self.mixed_lookup = try self.mod.optionalFunction("utq_mixed_lookup_64");
                self.mixed_grouped = try self.mod.optionalFunction("utq_mixed_grouped_64");
                try self.fast.loadDenseReuse(self.mod);
            }

            pub fn tryMixedLookup(self: *const Kernels, stream: Stream, w: MoeWeight, x: u64, ids: u64, dst: u64, slots: u32, split: u32) !bool {
                const f = self.mixed_lookup orelse return false;
                return launchMixed(f, stream, w, x, ids, slots, null, dst, slots, split);
            }

            pub fn tryMixedGrouped(self: *const Kernels, stream: Stream, w: MoeWeight, x: u64, tiles: u64, n_tiles: u32, src_tok: u64, dst: u64, slots: u32, split: u32) !bool {
                const f = self.mixed_grouped orelse return false;
                return launchMixed(f, stream, w, x, tiles, n_tiles, src_tok, dst, slots, split);
            }

            // Grouped launches always take a token map argument, including a null pointer for pre-gathered rows.
            fn launchMixed(f: Function, stream: Stream, w: MoeWeight, x: u64, schedule: u64, count: u32, src_tok: ?u64, dst: u64, slots: u32, split: u32) !bool {
                if (count == 0 or !reuse.mixed(w, schedule, slots, split, mixed_supported_mask)) return false;
                const base = w.lut_i8 - w.codebook.offset();
                const small: u64 = base + CodebookId.gauss128_i8.offset();
                const large: u64 = base + CodebookId.gauss1024_i8.offset();
                var args: launch_.Args = .{};
                inline for (.{ w.words, w.scales, x, schedule }) |value| args.add(value);
                if (src_tok) |map| args.add(map);
                inline for (.{ dst, small, large, w.n, w.k, slots, split, w.e_rate_cb, w.e_word_off }) |value| args.add(value);
                try launch_.launch(f, .{
                    .grid = .{ .x = w.n >> 6, .y = count, .z = split },
                    .block = .{ .x = 256 },
                }, stream, &args);
                return true;
            }

            pub fn launchDecodeSk(
                self: *const Kernels,
                stream: Stream,
                cb: CodebookId,
                bpw_x2: u8,
                words: u64,
                scales: u64,
                x_rot_bf16: u64,
                expert_ids: u64,
                y_or_partial: u64,
                lut_i8: u64,
                n: u32,
                k: u32,
                n_groups: u32,
                b_actual: u32,
                split_k: u32,
                e_rate_cb: u64,
                e_word_off: u64,
            ) !void {
                const idx = pairIndex(cb, bpw_x2) orelse return error.InvalidRateCodebook;
                try validateDecodeSkBatch(b_actual);
                var a: launch_.Args = .{};
                a.add(words);
                a.add(scales);
                a.add(x_rot_bf16);
                a.add(expert_ids);
                a.add(y_or_partial);
                a.add(lut_i8);
                a.add(@as(i32, @intCast(n)));
                a.add(@as(i32, @intCast(k)));
                a.add(@as(i32, @intCast(n_groups)));
                a.add(@as(i32, @intCast(b_actual)));
                a.add(@as(i32, @intCast(split_k)));
                a.add(e_rate_cb);
                a.add(e_word_off);
                try launch_.launch(self.dec_sk1[idx], .{
                    .grid = .{ .x = n >> 5, .y = n_groups, .z = @max(split_k, 1) },
                    .block = .{ .x = 128 },
                }, stream, &a);
            }

            pub fn launchPrefillBf16(
                self: *const Kernels,
                stream: Stream,
                cb: CodebookId,
                bpw_x2: u8,
                words: u64,
                scales: u64,
                x_rot_bf16: u64,
                tiles: u64,
                y_f32: u64,
                lut_i8: u64,
                n: u32,
                k: u32,
                n_tiles: u32,
                dense: u64,
                rows: u32,
                e_rate_cb: u64,
                e_word_off: u64,
            ) !void {
                const idx = pairIndex(cb, bpw_x2) orelse return error.InvalidRateCodebook;
                var a: launch_.Args = .{};
                a.add(words);
                a.add(scales);
                a.add(x_rot_bf16);
                a.add(tiles);
                a.add(y_f32);
                a.add(lut_i8);
                a.add(@as(i32, @intCast(n)));
                a.add(@as(i32, @intCast(k)));
                a.add(dense);
                a.add(rows);
                a.add(e_rate_cb);
                a.add(e_word_off);
                try launch_.launch(self.pre_bf16[idx], .{
                    .grid = .{ .x = (n + 127) >> 7, .y = n_tiles },
                    .block = .{ .x = 256 },
                }, stream, &a);
            }

            pub fn launchMoePrefill(self: *const Kernels, stream: Stream, w: MoeWeight, x: u64, tiles: u64, dst: u64, count: u32) !void {
                if (w.pair_mask == 0 or w.pair_mask & ~supported_pair_mask != 0) return error.InvalidRateCodebook;
                if (@popCount(w.pair_mask) == 1) {
                    return self.launchPrefillBf16(stream, w.codebook, w.bpw_x2, w.words, w.scales, x, tiles, dst, w.lut_i8, w.n, w.k, count, 0, 0, w.e_rate_cb, w.e_word_off);
                }
                if (w.e_rate_cb == 0 or w.e_word_off == 0 or tiles == 0) return error.InvalidUtqDispatch;
                const base = w.lut_i8 - w.codebook.offset();
                var args: launch_.Args = .{};
                inline for (.{ w.words, w.scales, x, tiles, dst }) |v| args.add(v);
                inline for (.{ CodebookId.gauss128_i8, CodebookId.gauss512_i8, CodebookId.gauss1024_i8 }) |cb| args.add(base + cb.offset());
                inline for (.{ w.n, w.k, w.e_rate_cb, w.e_word_off }) |v| args.add(v);
                try launch_.launch(self.prefill_mixed, .{
                    .grid = .{ .x = (w.n + 127) >> 7, .y = count },
                    .block = .{ .x = 256 },
                }, stream, &args);
            }

            pub fn launchBf16Gemm(
                self: *const Kernels,
                stream: Stream,
                a_ptr: u64,
                b_ptr: u64,
                scales: u64,
                c_ptr: u64,
                m: u32,
                n: u32,
                k: u32,
                ldc: u32,
                col_off: u32,
            ) !void {
                const use64 = (m <= 64 or n <= 64);
                const bm: u32 = if (use64) 64 else 128;
                const tiles = ((m + bm - 1) / bm) * ((n + 127) / 128);
                var ga: launch_.Args = .{};
                inline for (.{ a_ptr, b_ptr, scales, c_ptr, m, n, k, ldc, col_off }) |v| ga.add(v);
                try launch_.launch(if (use64) self.bf16_gemm_scaled_64 else self.bf16_gemm_scaled, .{
                    .grid = .{ .x = tiles },
                    .block = .{ .x = 256 },
                }, stream, &ga);
            }

            /// `partial` holds the split-K sums; `partial_bytes` is checked before anything launches.
            pub fn launchInt8Gs64Bf16(self: *const Kernels, stream: Stream, w: u64, scales: u64, x: u64, y: u64, partial: u64, partial_bytes: usize, m: u32, n: u32, k: u32) !void {
                const plan = try gs64Plan(m, n, k);
                if (plan.partial_bytes > partial_bytes) return error.ScratchCapacityExceeded;
                const split = plan.path == .split;
                const f = switch (plan.path) {
                    .decode => self.int8_gs64_bf16,
                    .split => self.int8_gs64_splitk,
                    .tile => self.int8_gs64_tc,
                };
                var a: launch_.Args = .{};
                inline for (.{ w, scales, x, if (split) partial else y, m, n, k }) |v| a.add(v);
                try launch_.launch(f, plan.config, stream, &a);
                if (!split) return;
                const cells = m * n;
                var reduce: launch_.Args = .{};
                inline for (.{ partial, y, cells, plan.config.grid.z }) |v| reduce.add(v);
                try launch_.launch(self.int8_gs64_splitk_reduce, .{ .grid = .{ .x = 1 + (cells - 1) / 128 }, .block = .{ .x = 128 } }, stream, &reduce);
            }

            /// Prompt-path `int8_gs64` Tensor Core projection (invariant per row for every `m >= 1`).
            pub fn launchInt8Gs64Tile(self: *const Kernels, stream: Stream, w: u64, scales: u64, x: u64, y: u64, m: u32, n: u32, k: u32) !void {
                if (m == 0 or n == 0 or k == 0 or k % 64 != 0) return error.InvalidAuxShape;
                const rows = 1 + (m - 1) / 64;
                if (rows > 65535) return error.InvalidAuxShape;
                var a: launch_.Args = .{};
                inline for (.{ w, scales, x, y, m, n, k }) |v| a.add(v);
                try launch_.launch(self.int8_gs64_tc, .{ .grid = .{ .x = 1 + (n - 1) / 64, .y = rows }, .block = .{ .x = 256 } }, stream, &a);
            }

            /// Prompt-path BF16 Tensor Core dense projection (0-ULP identical across `rows = 1..8192`).
            pub fn launchDensePrefill(self: *const Kernels, stream: Stream, w: DenseWeight, rot: u64, deq_w: u64, deq_bytes: usize, dst: u64, rows: u32, ldc: u32, col_off: u32) !void {
                const i = pairIndex(w.codebook, w.bpw_x2) orelse return error.InvalidRateCodebook;
                const strip = denseStripRows(w.n, w.k, deq_bytes);
                if (rows >= 64 and deq_w != 0 and strip != 0) {
                    const stride = if (ldc == 0) w.n else ldc;
                    if (col_off > stride or w.n > stride - col_off) return error.InvalidUtqShape;
                    var row0: u32 = 0;
                    while (row0 < w.n) {
                        const n = @min(strip, w.n - row0);
                        var da: launch_.Args = .{};
                        inline for (.{ w.words, @as(u64, 0), w.lut_i8, deq_w, row0 >> 5, n, w.k }) |v| da.add(v);
                        try launch_.launch(self.deq_bf16[i], .{ .grid = .{ .x = w.k >> 7, .y = n >> 5 }, .block = .{ .x = 128 } }, stream, &da);
                        const scales = w.scales + @as(u64, row0) * @sizeOf(f32);
                        try self.launchBf16Gemm(stream, rot, deq_w, scales, dst, rows, n, w.k, stride, col_off + row0);
                        row0 += n;
                    }
                    return;
                }
                if (col_off != 0 or ldc != w.n) return error.InvalidUtqShape;
                return self.launchPrefillBf16(stream, w.codebook, w.bpw_x2, w.words, w.scales, rot, 0, 0, w.lut_i8, w.n, w.k, (rows + 63) / 64, dst, rows, 0, 0);
            }

            pub fn launchDense(self: *const Kernels, stream: Stream, w: DenseWeight, rot: u64, partial: u64, dst: u64, rows: u32) !void {
                return self.launchDenseWide(stream, w, rot, 0, 0, partial, dst, rows);
            }

            pub fn launchDenseWide(self: *const Kernels, stream: Stream, w: DenseWeight, rot: u64, deq_w: u64, deq_bytes: usize, partial: u64, dst: u64, rows: u32) !void {
                return self.launchDenseWideStrided(stream, w, rot, deq_w, deq_bytes, partial, dst, rows, w.n, 0);
            }

            pub fn launchDenseWideStrided(self: *const Kernels, stream: Stream, w: DenseWeight, rot: u64, deq_w: u64, deq_bytes: usize, partial: u64, dst: u64, rows: u32, ldc: u32, col_off: u32) !void {
                if (rows > 16) return self.launchDensePrefill(stream, w, rot, deq_w, deq_bytes, dst, rows, ldc, col_off);
                return self.launchFusedDense(stream, &.{w}, &.{col_off}, ldc, rot, partial, dst, rows);
            }

            pub fn launchFusedDense(self: *const Kernels, stream: Stream, ws: []const DenseWeight, out_cols: []const u32, out_stride: u32, rot: u64, partial: u64, dst: u64, rows: u32) !void {
                if (rows == 0 or rows > 16) return error.InvalidUtqShape;
                const plan = try buildFusedDensePlan(ws, out_cols, out_stride, false);
                const w0 = ws[0];
                const d = denseDispatch(plan.total_n, w0.k, rows);
                var args: launch_.Args = .{};
                inline for (.{ plan.desc, rot, partial, dst, w0.lut_i8, rows, d.split_k }) |v| args.add(v);
                try launch_.launch(self.dense_dec1[plan.pair_idx], .{ .grid = .{ .x = d.grid_x, .y = d.grid_y, .z = d.split_k }, .block = .{ .x = d.block_x } }, stream, &args);
                if (d.split_k == 1) return;
                var reduce: launch_.Args = .{};
                inline for (.{ plan.desc, partial, dst, rows, d.split_k, d.reduce_scale }) |v| reduce.add(v);
                try launch_.launch(self.dense_splitk_reduce, .{ .grid = .{ .x = 1 + (plan.total_n - 1) / 256, .y = rows }, .block = .{ .x = 256 } }, stream, &reduce);
            }
        };
    };
}

pub const Gs64Plan = struct {
    path: enum { decode, split, tile },
    config: launch_.Config,
    partial_bytes: usize = 0,
};

/// Up to 16 rows the path and grouping follow (n, k) alone, so a row's bits do not depend on its batch.
pub fn gs64Plan(m: u32, n: u32, k: u32) !Gs64Plan {
    if (m == 0 or n == 0 or k == 0 or k % 64 != 0) return error.InvalidAuxShape;
    if (m > 16) {
        const rows = 1 + (m - 1) / 64;
        if (rows > 65535) return error.InvalidAuxShape;
        return .{ .path = .tile, .config = .{ .grid = .{ .x = 1 + (n - 1) / 64, .y = rows }, .block = .{ .x = 256 } } };
    }
    if (n <= 32 and k >= 2048 and k % 256 == 0 and k / 256 <= 65535) {
        return .{
            .path = .split,
            .config = .{ .grid = .{ .x = n, .y = m, .z = k / 256 }, .block = .{ .x = 128 } },
            .partial_bytes = @as(usize, k / 256) * m * n * @sizeOf(f32),
        };
    }
    if (n > 32 and n <= 512 and k >= 1024) {
        return .{ .path = .decode, .config = .{ .grid = .{ .x = n, .y = m }, .block = .{ .x = 32 } } };
    }
    const units: u32 = if (k <= 512) 16 else 4;
    return .{ .path = .decode, .config = .{ .grid = .{ .x = 1 + (n - 1) / units, .y = m }, .block = .{ .x = 128 } } };
}

pub fn gs64Bytes(n: u32, k: u32) !struct { weight: usize, scales: usize } {
    _ = try gs64Plan(1, n, k);
    const count = try std.math.mul(usize, n, k);
    return .{ .weight = count, .scales = count / 64 * @sizeOf(f16) };
}
