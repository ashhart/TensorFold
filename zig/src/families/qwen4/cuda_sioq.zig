//! Unified pure-SIOQ0001 v0.9.8 CUDA loader and dispatcher for Qwen4 (reuses PR 4 sioq_hi6_lut64 / sioq_hsq4_g16).
const std = @import("std");
const cfg = @import("config.zig");
const sioq_reader = @import("sioq_reader.zig");
const sioq_gpu = @import("sioq_gpu.zig");
const moe_mod = @import("cuda_sioq_moe.zig");

pub const chunk_bytes: usize = 64 * 1024 * 1024;
pub const moe_tile: usize = moe_mod.moe_tile;

pub fn targetForCapability(sm: u32) !sioq_gpu.Target {
    if (sm >= 80) return .sm12x;
    return error.UnsupportedCudaArch;
}

/// Exact match to sioq_gen_signs (1 SplitMix64 word per 64 signs, bit 1 -> +1.0f, bit 0 -> -1.0f).
fn fillSplitMixSignsF32(seed: u64, out: []f32) void {
    var st: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) {
            st +%= 0x9E3779B97F4A7C15;
            var x: u64 = st;
            x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
            x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
            bits = x ^ (x >> 31);
        }
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1.0 else -1.0;
    }
}

pub fn Runtime(comptime C: type) type {
    const M = moe_mod.MoeTypes(C);
    return struct {
        const Self = @This();

        const TensorBuf = struct {
            desc: sioq_gpu.Desc,
            data: C.DeviceBuffer,
            scales: C.DeviceBuffer,
            aux: ?C.DeviceBuffer = null,
            sign_ptr: u64 = 0,

            fn deinit(self: *TensorBuf) void {
                if (self.aux) |*b| b.free();
                self.scales.free();
                self.data.free();
                self.* = undefined;
            }
        };

        a: std.mem.Allocator,
        driver: *const C.Driver,
        target: sioq_gpu.Target,
        stats: sioq_gpu.ManifestStats,
        dense_kernels: C.sioq_hi6_lut64.Kernels,
        hsq4_kernels: ?C.sioq_hi6_lut64_ops.Hsq4Kernels = null,
        dense_list: std.ArrayList(*TensorBuf) = .empty,
        dense_by_id: []?*TensorBuf = &.{},
        dense: std.StringHashMapUnmanaged(*TensorBuf) = .empty,
        moe: std.StringHashMapUnmanaged(TensorBuf) = .empty,
        owned_keys: std.ArrayList([]u8) = .empty,
        signs_buf: ?C.DeviceBuffer = null,
        act_i8: ?C.DeviceBuffer = null,
        act_scales: ?C.DeviceBuffer = null,
        act_scales_row: ?C.DeviceBuffer = null,
        out_f32: ?C.DeviceBuffer = null,
        act_i8_cap: usize = 0,
        act_scales_cap: usize = 0,
        act_scales_row_cap: usize = 0,
        out_f32_cap: usize = 0,
        nvfp4_moe: ?M.Nvfp4Moe = null,
        hsq4_moe: ?M.Hsq4Moe = null,
        reset_nvfp4: bool = false,

        pub fn matches(io: std.Io, dir: []const u8) bool {
            return sioq_reader.hasPureSioq(io, dir);
        }

        pub fn planBytes(store: *const sioq_reader.Store, sm: u32, p: *cfg.Problem) !usize {
            const target = targetForCapability(sm) catch return p.reject("CUDA SM unsupported for Qwen4 SiOQ");
            const stats = try sioq_gpu.admitStore(store, target, p);
            const total = std.math.add(u64, stats.total_bytes, 64 * 1024 * 1024) catch return error.Qwen4WeightsDoNotFit;
            return std.math.cast(usize, total) orelse error.Qwen4WeightsDoNotFit;
        }

        fn uploadChunked(driver: *const C.Driver, src: []const u8) !C.DeviceBuffer {
            var buf = try C.DeviceBuffer.alloc(driver, src.len);
            errdefer buf.free();
            var off: usize = 0;
            while (off < src.len) {
                const n = @min(chunk_bytes, src.len - off);
                try buf.upload(off, src[off..][0..n]);
                off += n;
            }
            return buf;
        }

        fn uploadDesc(driver: *const C.Driver, store: *const sioq_reader.Store, d: sioq_gpu.Desc) !TensorBuf {
            const slices = try sioq_gpu.resolveSlices(store, d);
            var data = try uploadChunked(driver, slices.data);
            errdefer data.free();
            var scales = try uploadChunked(driver, slices.scales);
            errdefer scales.free();
            const aux: ?C.DeviceBuffer = if (slices.aux.len > 0) try uploadChunked(driver, slices.aux) else null;
            return .{ .desc = d, .data = data, .scales = scales, .aux = aux };
        }

        pub fn ensureScratch(self: *Self, stream: C.Stream, m: usize, k: usize) !void {
            const nb = k / 128;
            const need_i8 = try std.math.mul(usize, m, k);
            const need_sc = try std.math.mul(usize, m, nb);
            if (need_i8 > self.act_i8_cap) {
                try stream.synchronize();
                var nb_buf = try C.DeviceBuffer.alloc(self.driver, need_i8);
                errdefer nb_buf.free();
                if (self.act_i8) |*old| old.free();
                self.act_i8 = nb_buf;
                self.act_i8_cap = need_i8;
            }
            if (need_sc > self.act_scales_cap) {
                try stream.synchronize();
                var ns_buf = try C.DeviceBuffer.alloc(self.driver, need_sc * @sizeOf(f32));
                errdefer ns_buf.free();
                if (self.act_scales) |*old| old.free();
                self.act_scales = ns_buf;
                self.act_scales_cap = need_sc;
            }
            if (m > self.act_scales_row_cap) {
                try stream.synchronize();
                var nr_buf = try C.DeviceBuffer.alloc(self.driver, m * @sizeOf(f32));
                errdefer nr_buf.free();
                if (self.act_scales_row) |*old| old.free();
                self.act_scales_row = nr_buf;
                self.act_scales_row_cap = m;
            }
        }

        pub fn load(a: std.mem.Allocator, g: anytype, sm: u32, sms: usize, store: *const sioq_reader.Store, rows: usize, p: *cfg.Problem) !Self {
            if (!C.kernels.available) return error.BuiltWithoutKernels;
            const driver = g.backend.driver;
            const target = targetForCapability(sm) catch return p.reject("CUDA SM unsupported for Qwen4 SiOQ");
            const stats = try sioq_gpu.admitStore(store, target, p);
            const reset_nvfp4 = target == .sm12x and try @import("sys").environment.read(bool, "TF_SIOQ_RESET_NVFP4", false);

            var dense_kernels = try C.sioq_hi6_lut64.Kernels.load(driver);
            errdefer dense_kernels.unload();

            var hsq4_kernels: ?C.sioq_hi6_lut64_ops.Hsq4Kernels = null;
            if (stats.hsq4_g16_moe > 0) hsq4_kernels = try C.sioq_hi6_lut64_ops.Hsq4Kernels.load(driver);
            errdefer if (hsq4_kernels) |*hk| hk.unload();

            const dense_by_id = try a.alloc(?*TensorBuf, store.header_info.tensor_count);
            @memset(dense_by_id, null);

            var self: Self = .{
                .a = a,
                .driver = driver,
                .target = target,
                .stats = stats,
                .dense_kernels = dense_kernels,
                .hsq4_kernels = hsq4_kernels,
                .dense_by_id = dense_by_id,
                .reset_nvfp4 = reset_nvfp4,
            };
            errdefer self.deinit();

            var idx = try sioq_gpu.Index.build(a, store, target, p);
            defer idx.deinit();

            var sign_offsets: std.AutoHashMapUnmanaged(moe_mod.SignKey, usize) = .empty;
            defer sign_offsets.deinit(a);
            var total_sign_floats: usize = 0;
            var max_k: usize = 128;

            for (0..store.header_info.tensor_count) |i| {
                const d = try sioq_gpu.parseDesc(store.descAt(i));
                if (std.mem.startsWith(u8, d.name, "model.visual.") or std.mem.startsWith(u8, d.name, "mtp.")) continue;
                if (d.tier == 25 or d.isNative() or d.isMoeBank() or d.isPleTable()) continue;
                const key = try a.dupe(u8, sioq_gpu.canonStem(d.name));
                var key_owned = false;
                errdefer if (!key_owned) a.free(key);
                var tb_val = try uploadDesc(driver, store, d);
                var tb_owned = false;
                errdefer if (!tb_owned) tb_val.deinit();
                const tb_ptr = try a.create(TensorBuf);
                errdefer if (!tb_owned) a.destroy(tb_ptr);
                tb_ptr.* = tb_val;
                try self.dense_list.append(a, tb_ptr);
                tb_owned = true;
                self.dense_by_id[i] = tb_ptr;
                try self.dense.put(a, key, tb_ptr);
                try self.owned_keys.append(a, key);
                key_owned = true;
                if (d.cols > max_k) max_k = d.cols;
                if (d.usesRotation() and d.rot_seed_right != 0) {
                    const gop = try sign_offsets.getOrPut(a, .{ .seed = d.rot_seed_right, .cols = d.cols });
                    if (!gop.found_existing) {
                        gop.value_ptr.* = total_sign_floats;
                        total_sign_floats += d.cols;
                    }
                }
            }

            if (total_sign_floats > 0) {
                const host_signs = try a.alloc(f32, total_sign_floats);
                defer a.free(host_signs);
                var sit = sign_offsets.iterator();
                while (sit.next()) |kv| fillSplitMixSignsF32(kv.key_ptr.seed, host_signs[kv.value_ptr.*..][0..kv.key_ptr.cols]);
                const sbuf = try uploadChunked(driver, std.mem.sliceAsBytes(host_signs));
                self.signs_buf = sbuf;
                for (self.dense_list.items) |tb| {
                    const d = tb.desc;
                    if (d.usesRotation() and d.rot_seed_right != 0) {
                        tb.sign_ptr = sbuf.ptr + @as(u64, sign_offsets.get(.{ .seed = d.rot_seed_right, .cols = d.cols }).?) * @sizeOf(f32);
                    }
                }
            }

            try self.ensureScratch(g.backend.stream, @max(@as(usize, 1), @min(rows, 2048)), max_k);
            if (target == .sm12x and stats.nvfp4_moe > 0) {
                self.nvfp4_moe = try M.loadNvfp4(a, g, sms, store, &idx, rows, p);
            } else if (stats.hsq4_g16_moe > 0) {
                self.hsq4_moe = try M.loadHsq4(a, g, store, &idx, &self, uploadDesc, uploadChunked, fillSplitMixSignsF32, p);
            }

            std.log.info(
                "qwen4 cuda sioq: target={s} abi={d} shards={d} hi6_lut64={d} hi6_unif={d} nvfp4_moe={d} hsq4_moe={d} sign_floats={d} reset_nvfp4={any}",
                .{ @tagName(target), stats.layout_abi, stats.shard_count, stats.hi6_lut64, stats.hi6_unif, stats.nvfp4_moe, stats.hsq4_g16_moe, total_sign_floats, self.reset_nvfp4 },
            );
            return self;
        }

        pub fn deinit(self: *Self) void {
            if (self.hsq4_moe) |*hm| {
                if (hm.signs_buf) |*b| b.free();
                self.a.free(hm.layers);
            }
            if (self.nvfp4_moe) |*m| m.deinit();
            if (self.out_f32) |*b| b.free();
            if (self.act_scales_row) |*b| b.free();
            if (self.act_scales) |*b| b.free();
            if (self.act_i8) |*b| b.free();
            if (self.signs_buf) |*b| b.free();
            self.dense.deinit(self.a);
            for (self.dense_list.items) |tb| {
                tb.deinit();
                self.a.destroy(tb);
            }
            self.dense_list.deinit(self.a);
            if (self.dense_by_id.len > 0) self.a.free(self.dense_by_id);
            var mit = self.moe.iterator();
            while (mit.next()) |kv| kv.value_ptr.deinit();
            self.moe.deinit(self.a);
            for (self.owned_keys.items) |k| self.a.free(k);
            self.owned_keys.deinit(self.a);
            if (self.hsq4_kernels) |*hk| hk.unload();
            self.dense_kernels.unload();
            self.* = undefined;
        }

        /// Dispatch native BF16 Tensor Core prefill (M >= 16, K % 32 == 0, 16B aligned).
        pub fn projectBf16Tc(self: *const Self, stream: C.Stream, x_ptr: u64, w_ptr: u64, y_ptr: u64, m: u32, n: u32, k: u32) !bool {
            if (m < 16 or (k & 31) != 0 or ((x_ptr | w_ptr) & 15) != 0) return false;
            try self.dense_kernels.bf16TcPrefill(stream, x_ptr, w_ptr, y_ptr, m, n, k);
            return true;
        }

        /// Dispatch a quantized dense/head matrix by 1-based descriptor id (Model.Matrix.sioq_hi_id).
        pub fn projectDenseById(self: *Self, stream: C.Stream, id: u32, x: anytype, y: anytype) !void {
            if (id == 0 or id - 1 >= self.dense_by_id.len) return error.MissingSioqTensor;
            const tb = self.dense_by_id[id - 1] orelse return error.MissingSioqTensor;
            const d = tb.desc;
            if (x.rows == 0 or x.rows != y.rows or x.width != d.cols or y.width != d.rows) return error.Qwen4ProjectionShape;
            if ((x.kind != .bf16 and x.kind != .f32) or (y.kind != .bf16 and y.kind != .f32)) return error.Qwen4ProjectionShape;
            if (!d.isHi6Lut64() and !d.isHi6Unif()) return error.UnsupportedSioqTier;
            const m: u32 = @intCast(x.rows);
            try self.ensureScratch(stream, x.rows, d.cols);
            const per_row = (d.act_mode == 2);
            try self.dense_kernels.quantFwht128I8(stream, per_row, x.kind == .f32, d.usesRotation(), x.buffer.ptr + x.offset, tb.sign_ptr, self.act_i8.?.ptr, self.act_scales.?.ptr, m, d.cols);
            return self.dense_kernels.hi6GemmQ4(stream, d.isHi6Lut64(), per_row, y.kind == .bf16, self.act_i8.?.ptr, self.act_scales.?.ptr, tb.data.ptr, tb.scales.ptr, y.buffer.ptr + y.offset, m, d.rows, d.cols);
        }

        /// Dispatch a quantized dense/head matrix (HI6_LUT64 or uniform HI6) with pre-quantized INT8 activations.
        pub fn projectDense(self: *const Self, stream: C.Stream, name: []const u8, act_i8: u64, act_scales_blk128: u64, out_c: u64, m: u32) !void {
            const tb = self.dense.get(sioq_gpu.canonStem(name)) orelse return error.MissingSioqTensor;
            const d = tb.desc;
            if (d.isHi6Lut64()) return self.dense_kernels.hi6Lut64Gemm(stream, act_i8, act_scales_blk128, tb.data.ptr, tb.scales.ptr, out_c, m, d.rows, d.cols);
            if (d.isHi6Unif()) return self.dense_kernels.hi6UnifGemm(stream, act_i8, act_scales_blk128, tb.data.ptr, tb.scales.ptr, out_c, m, d.rows, d.cols);
            return error.UnsupportedSioqTier;
        }

        pub fn expertsForward(self: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            if (self.hsq4_moe) |*hm| return M.forwardHsq4(self, hm, g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            const m = if (self.nvfp4_moe) |*v| v else return error.Qwen4RoutedLayer;
            return M.forwardNvfp4(m, g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
        }
    };
}
