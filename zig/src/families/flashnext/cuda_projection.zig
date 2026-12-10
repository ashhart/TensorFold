const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // Owned affine or native lane projections; packed device views borrow these exact buffers.
        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");

        pub const Part = struct {
            w: cuda.DeviceBuffer,
            s: cuda.DeviceBuffer,
            weight: cuda.qmmf.Weight,
        };

        pub const Projection = struct {
            w: cuda.DeviceBuffer,
            s: cuda.DeviceBuffer,
            b: cuda.DeviceBuffer,
            n: usize,
            k: usize,
            native: ?cuda.qmmf.Weight = null,
            /// Per-part NVFP4 weights retained when joined checkpoint parts carry distinct weight_scale_2 scalars.
            parts: [6]Part = undefined,
            parts_len: u8 = 0,
            affine8: ?cuda.qlinear.AffineN = null,

            /// An EXL3 checkpoint's projection: stored-layout EXL3 parts (and dense BF16 ones) a row.
            exl3: ?*@import("exl3/pack/cuda_exl3_load.zig").NS(S).Proj = null,
            /// True when joined NVFP4 parts are held separately.
            pub fn isSplitParts(self: Projection) bool {
                return if (self.native) |nw| nw.n == 0 else false;
            }

            pub fn isNative(self: Projection) bool {
                return self.native != null or self.affine8 != null;
            }

            pub fn free(self: *Projection) void {
                if (self.exl3) |e| e.destroy();
                self.w.free();
                self.s.free();
                self.b.free();
                if (self.isSplitParts()) {
                    for (self.parts[0..self.parts_len]) |*part| {
                        part.w.free();
                        part.s.free();
                    }
                    self.parts_len = 0;
                }
            }

            pub fn empty(d: *const cuda.Driver) Projection {
                const z: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
                return .{ .w = z, .s = z, .b = z, .n = 0, .k = 0 };
            }
        };

        /// GPU packer for MLX 8-bit group-32 projections: uploads raw codes/scales/biases and tiles them on the device.
        pub const Affine8Packer = struct {
            d: *const cuda.Driver,
            stream: cuda.Stream,
            affine8_mod: cuda.Module,
            pack_mod: cuda.Module,
            pack8_g32_fn: cuda.Function,
            scales_fn: cuda.Function,

            pub fn init(d: *const cuda.Driver) !Affine8Packer {
                if (!cuda.kernels.available) return error.BuiltWithoutKernels;
                var stream = try cuda.Stream.init(d, false);
                errdefer stream.deinit();
                var affine8_mod = try cuda.Module.load(d, cuda.kernels.affine8);
                errdefer affine8_mod.unload();
                var pack_mod = try cuda.Module.load(d, cuda.kernels.affine4_pack);
                errdefer pack_mod.unload();
                return .{
                    .d = d,
                    .stream = stream,
                    .affine8_mod = affine8_mod,
                    .pack_mod = pack_mod,
                    .pack8_g32_fn = try affine8_mod.function("tf_affine8_pack8_g32"),
                    .scales_fn = try pack_mod.function(cuda.qlinear.symbols.pack_scales),
                };
            }

            pub fn deinit(self: *Affine8Packer) void {
                self.pack_mod.unload();
                self.affine8_mod.unload();
                self.stream.deinit();
                self.* = undefined;
            }

            pub fn ensure(slot: *?Affine8Packer, d: *const cuda.Driver) !*const Affine8Packer {
                if (slot.*) |*p| {
                    if (p.d == d) return p;
                    p.deinit();
                    slot.* = null;
                }
                slot.* = try Affine8Packer.init(d);
                return &slot.*.?;
            }

            pub fn drop(slot: *?Affine8Packer) void {
                if (slot.*) |*p| p.deinit();
                slot.* = null;
            }

            /// Pack row-major MLX 8-bit group-32 planes into a tiled `Projection`.
            pub fn pack(self: *const Affine8Packer, words: []const u8, scales: []const u8, biases: []const u8, n: usize, k: usize) !Projection {
                if (n == 0 or k == 0 or k % 32 != 0) return error.UnexpectedTensor;
                const kg = k / 32;
                if (words.len != try std.math.mul(usize, n, k) or scales.len != try std.math.mul(usize, try std.math.mul(usize, n, kg), 2) or biases.len != scales.len)
                    return error.UnexpectedTensor;
                const lay = cuda.qlinear.AffineN.layoutGroup(n, k, 8, 32);
                var p = Projection.empty(self.d);
                errdefer p.free();
                p.n = n;
                p.k = k;
                {
                    var raw_w = try cuda.DeviceBuffer.fromHost(self.d, words);
                    defer raw_w.free();
                    p.w = try cuda.DeviceBuffer.alloc(self.d, lay.words);
                    const total: u64 = @as(u64, lay.npad / 64) * kg * 512;
                    var g: cuda.Args = .{};
                    g.add(raw_w.ptr);
                    for ([_]usize{ 8, n, k / 4, kg }) |v| g.add(@as(c_int, @intCast(v)));
                    g.add(p.w.ptr);
                    g.add(@as(c_longlong, @intCast(total)));
                    try cuda.launch.launch(self.pack8_g32_fn, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &g);
                    try self.stream.synchronize();
                }
                {
                    var raw_s = try cuda.DeviceBuffer.fromHost(self.d, scales);
                    defer raw_s.free();
                    var raw_b = try cuda.DeviceBuffer.fromHost(self.d, biases);
                    defer raw_b.free();
                    p.s = try cuda.DeviceBuffer.alloc(self.d, lay.scales);
                    p.b = try cuda.DeviceBuffer.alloc(self.d, lay.scales);
                    // tf_transpose_pad16 bounds-checks col < n and zero-fills rows n..npad-1.
                    const cells = @as(u64, kg) * lay.npad;
                    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast((cells + 255) / 256) }, .block = .{ .x = 256 } };
                    var gs: cuda.Args = .{};
                    gs.add(raw_s.ptr);
                    for ([_]usize{ n, kg, lay.npad }) |v| gs.add(@as(c_int, @intCast(v)));
                    gs.add(p.s.ptr);
                    try cuda.launch.launch(self.scales_fn, cfg, self.stream, &gs);
                    var gb: cuda.Args = .{};
                    gb.add(raw_b.ptr);
                    for ([_]usize{ n, kg, lay.npad }) |v| gb.add(@as(c_int, @intCast(v)));
                    gb.add(p.b.ptr);
                    try cuda.launch.launch(self.scales_fn, cfg, self.stream, &gb);
                    try self.stream.synchronize();
                }
                p.affine8 = .{ .w = p.w.ptr, .s = p.s.ptr, .b = p.b.ptr, .n = n, .k = k, .npad = lay.npad, .bits = 8, .group = 32 };
                return p;
            }
        };

        /// The drafter's recode window; thread-local, so another thread's load never inherits it.
        pub threadlocal var recode: @import("mtp_weights.zig").Format = .checkpoint;
        /// The BF16 bytes the open window re-coded, for the drafter's startup line.
        pub threadlocal var recoded: usize = 0;
        /// The BF16 bytes the open window left as the checkpoint stores them, for the same line.
        pub threadlocal var kept: usize = 0;

        /// Opens the window on this thread: the loader is single-threaded during head init and a nested open is a bug.
        pub fn openWindow(format: @import("mtp_weights.zig").Format) void {
            std.debug.assert(recode == .checkpoint);
            recode = format;
            recoded = 0;
            kept = 0;
        }

        /// Closes the window, so later loads on this thread repack as stored.
        pub fn closeWindow() void {
            recode = .checkpoint;
        }

        /// Scoped TF_FLASHNEXT_MTP_WEIGHTS window around the drafter's own linear loads.
        pub const MtpWindow = struct {
            weights: @import("mtp_weights.zig").Format,
            pub fn begin() !MtpWindow {
                const w = try @import("mtp_weights.zig").format();
                openWindow(w);
                return .{ .weights = w };
            }
            pub fn reset(_: MtpWindow) void {
                closeWindow();
            }
            pub fn finish(self: MtpWindow) void {
                closeWindow();
                if (self.weights != .checkpoint) std.log.info("flashnext: TF_FLASHNEXT_MTP_WEIGHTS={s} re-coded {d} MiB of the drafter's BF16 linears and left {d} MiB as stored", .{ @tagName(self.weights), recoded >> 20, kept >> 20 });
            }
        };

        /// Under mxfp8 a drafter linear stored as anything but BF16 stops load by name rather than loading as stored.
        pub fn recodable(prefix: []const u8, dtype: core.safetensors.DType) !void {
            if (recode == .checkpoint or dtype == .bf16) return;
            if (!@import("builtin").is_test) std.log.err("TF_FLASHNEXT_MTP_WEIGHTS=mxfp8: {s} is stored as {s}, and mxfp8 re-codes BF16 linears only; unset it or set checkpoint", .{ prefix, @tagName(dtype) });
            return error.InvalidEnvironment;
        }

        /// A BF16 tensor loaded for `prefix`: re-coded under mxfp8 unless `mtp_weights` leaves that linear as stored.
        pub fn denseFor(prefix: []const u8, gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
            // the format is chosen per call and handed down; the window itself is not touched
            if (recode == .mxfp8 and @import("mtp_weights.zig").kept(prefix)) {
                kept += t.bytes.len;
                return denseAs(.checkpoint, gpa, driver, t);
            }
            return denseAs(recode, gpa, driver, t);
        }

        /// Repack the checkpoint's BF16 bits without rounding or widening the resident weight.
        pub fn dense(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
            return denseAs(recode, gpa, driver, t);
        }

        fn denseAs(format: @import("mtp_weights.zig").Format, gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
            if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
                return error.UnexpectedTensor;
            const n = t.dim(0);
            const k = t.dim(1);
            const count = try std.math.mul(usize, n, k);
            if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
            switch (format) {
                .checkpoint => {},
                .mxfp8 => {
                    recoded += t.bytes.len;
                    return @import("cuda_mtp_mxfp8.zig").NS(S).project(gpa, driver, t.bytes, n, k);
                },
            }
            const input = try gpa.alloc(u16, count);
            defer gpa.free(input);
            for (input, 0..) |*v, i| v.* = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
            const tiled = try gpa.alloc(u16, cuda.nvfp4.padded(n) * k);
            defer gpa.free(tiled);
            cuda.qmmf.packBf16(tiled, input, n, k);
            var p = Projection.empty(driver);
            p.w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(tiled));
            p.n = n;
            p.k = k;
            p.native = cuda.modelopt.bf16Weight(p.w.ptr, n, k);
            return p;
        }

        /// Permute E4M3 codes and UE8M0 group-32 scales; never apply calibration as another scale.
        pub fn mxfp8(gpa: std.mem.Allocator, driver: *const cuda.Driver, w: core.safetensors.Tensor, s: core.safetensors.Tensor) !Projection {
            if (w.rank != 2 or w.dtype != .f8_e4m3 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 64 != 0)
                return error.UnexpectedTensor;
            const n = w.dim(0);
            const k = w.dim(1);
            const count = try std.math.mul(usize, n, k);
            if (w.bytes.len != count or !s.is(.u8, &.{ n, k / 32 }) or s.bytes.len != count / 32)
                return error.UnexpectedTensor;
            const codes = try gpa.alloc(u8, cuda.mxfp8.padded(n) * k);
            defer gpa.free(codes);
            const scales = try gpa.alloc(u8, codes.len / 32);
            defer gpa.free(scales);
            cuda.mxfp8.packCodes(codes, w.bytes, n, k);
            cuda.mxfp8.packScales(scales, s.bytes, n, k);
            var p = Projection.empty(driver);
            p.w = try cuda.DeviceBuffer.fromHost(driver, codes);
            errdefer p.w.free();
            p.s = try cuda.DeviceBuffer.fromHost(driver, scales);
            p.n = n;
            p.k = k;
            p.native = cuda.mxfp8.weight(p.w.ptr, p.s.ptr, n, k);
            return p;
        }

        /// NVFP4 e2m1 codes [n, k/2], e4m3 group-16 scales [n, k/16], and f32 global scale packed for qmmf.
        pub fn nvfp4(gpa: std.mem.Allocator, driver: *const cuda.Driver, w: core.safetensors.Tensor, s: core.safetensors.Tensor, global_scale: f32) !Projection {
            if (w.rank != 2 or w.dtype != .u8 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 32 != 0)
                return error.UnexpectedTensor;
            const n = w.dim(0);
            const k = w.dim(1) * 2;
            if (w.bytes.len != n * (k / 2) or !s.is(.f8_e4m3, &.{ n, k / 16 }) or s.bytes.len != n * (k / 16))
                return error.UnexpectedTensor;
            const npad = cuda.nvfp4.padded(n);
            const words = try gpa.alloc(u32, npad / 64 * (k / 64) * 512);
            defer gpa.free(words);
            const scales = try gpa.alloc(u8, npad * (k / 16));
            defer gpa.free(scales);
            cuda.nvfp4.packWords(words, w.bytes, n, k);
            cuda.nvfp4.packScales(scales, s.bytes, n, k);
            var p = Projection.empty(driver);
            p.w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(words));
            errdefer p.w.free();
            p.s = try cuda.DeviceBuffer.fromHost(driver, scales);
            p.n = n;
            p.k = k;
            p.native = cuda.nvfp4.weight(p.w.ptr, p.s.ptr, global_scale, n, k);
            return p;
        }

        /// UE8M0 scale byte matching qmmf.cu::e8m0f: 0 -> 2^-127, 255 -> NaN, else 2^(b-127).
        inline fn ue8m0(b: u8) f32 {
            return @bitCast(if (b == 0) @as(u32, 0x0040_0000) else if (b == 255) @as(u32, 0x7FC0_0000) else @as(u32, b) << 23);
        }

        /// Dequantize all or selected rows of an MXFP8 projection into BF16 u16s, preserving NaNs.
        pub fn dequantMicroBf16(a: std.mem.Allocator, codes: []const u8, scales: []const u8, n: usize, k: usize, ids: ?[]const u32) ![]u16 {
            const out_rows = if (ids) |s| s.len else n;
            const out = try a.alloc(u16, try std.math.mul(usize, out_rows, k));
            errdefer a.free(out);
            const sg = k / 32;
            for (0..out_rows) |oi| {
                const ri: usize = if (ids) |s| s[oi] else oi;
                if (ri >= n) return error.UnexpectedTensor;
                const crow = codes[ri * k ..][0..k];
                const srow = scales[ri * sg ..][0..sg];
                const dst = out[oi * k ..][0..k];
                for (0..sg) |g| {
                    const sc = ue8m0(srow[g]);
                    for (0..32) |j| dst[g * 32 + j] = core.quant.convert.bf16(@as(f32, @floatCast(core.quant.fp8.e4m3(crow[g * 32 + j]))) * sc);
                }
            }
            return out;
        }

        /// Dequantize NVFP4 rows to BF16 u16s with core/nvfp4_rows.zig rounding.
        pub fn dequantNvfp4Bf16(a: std.mem.Allocator, codes: []const u8, scales: []const u8, gs: f32, n: usize, k: usize, ids: ?[]const u32) ![]u16 {
            const out_rows = if (ids) |s| s.len else n;
            const out = try a.alloc(u16, try std.math.mul(usize, out_rows, k));
            errdefer a.free(out);
            const half_k = k / 2;
            const sg = k / 16;
            for (0..out_rows) |oi| {
                const ri: usize = if (ids) |s| s[oi] else oi;
                if (ri >= n) return error.UnexpectedTensor;
                const crow = codes[ri * half_k ..][0..half_k];
                const srow = scales[ri * sg ..][0..sg];
                const dst = out[oi * k ..][0..k];
                for (0..sg) |g| {
                    const sc: f32 = @floatCast(core.quant.fp8.e4m3(srow[g]));
                    for (0..8) |j| {
                        const b = crow[g * 8 + j];
                        const lo: f32 = @floatCast(core.quant.nvfp4.e2m1(b & 0xF));
                        const hi: f32 = @floatCast(core.quant.nvfp4.e2m1(b >> 4));
                        dst[g * 16 + j * 2] = core.quant.convert.bf16((lo * sc) * gs);
                        dst[g * 16 + j * 2 + 1] = core.quant.convert.bf16((hi * sc) * gs);
                    }
                }
            }
            return out;
        }
    };
}
