const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Routed experts: NVFP4 (whole experts a rank at --tp), or block FP8 at world 1.
        const std = @import("std");
        const core = @import("core");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const ex = cuda.experts.Nvfp4Experts;
        const slice = core.nvfp4_slice;
        const threads = @import("cuda_modelopt_threads.zig").NS(S);
        const fp8 = @import("cuda_fp8_experts_load.zig").NS(S);

        pub const Cut = struct {
            from: usize,
            to: usize,

            pub fn init(total_width: usize, world: usize, rank: usize) !Cut {
                if (world == 0 or rank >= world or total_width == 0 or total_width % world != 0) return error.UnevenExpertSplit;
                const part = total_width / world;
                if (part % 32 != 0) return error.UnevenExpertSplit;
                return .{ .from = rank * part, .to = (rank + 1) * part };
            }

            pub fn width(self: Cut) usize {
                return self.to - self.from;
            }
        };

        /// A rank's routed experts at --tp: `count / world` whole ones from `first`.
        pub const Experts = struct {
            first: usize,
            count: usize,

            pub fn init(total: usize, world: usize, rank: usize) !Experts {
                if (world == 0 or rank >= world or total == 0 or total % world != 0) return error.UnevenExpertSplit;
                return .{ .first = rank * (total / world), .count = total / world };
            }
        };

        pub const Owned = struct {
            up: cuda.DeviceBuffer,
            down: cuda.DeviceBuffer,
            up_scale: cuda.DeviceBuffer,
            down_scale: cuda.DeviceBuffer,
            width: usize,
            dims: usize,
            count: usize,
            /// The global id of the rank's first expert (0 at world 1); `count` experts from it are this rank's.
            first: usize = 0,
            /// NVFP4 with projection scales, FP8 with block scales, or unscaled BF16.
            format: cuda.experts.Format = .nvfp4,

            pub fn free(self: *Owned) void {
                self.up.free();
                self.down.free();
                self.up_scale.free();
                self.down_scale.free();
                self.* = undefined;
            }

            pub fn view(self: *const Owned) cuda.experts.Layer {
                return .{ .format = self.format, .up = self.up.ptr, .down = self.down.ptr, .up_scale = self.up_scale.ptr, .down_scale = self.down_scale.ptr, .width = self.width, .dims = self.dims, .experts = self.count, .swiglu = self.format == .bf16 };
            }
        };

        /// Own only the selected rectangle; the exclusive loader store releases every borrowed plane before return.
        pub fn readPart(a: std.mem.Allocator, store: anytype, name: []const u8, cut: Cut, down: bool, dims: usize, full_width: usize) !slice.Linear {
            defer store.release();
            var buf: [512]u8 = undefined;
            const w = try store.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}));
            const n = if (down) dims else full_width;
            const k = if (down) full_width else dims;
            if (!w.is(.u8, &.{ n, k / 2 })) return error.UnexpectedTensor;
            var linear = try slice.read(store, a, name, .{ .from = if (down) 0 else cut.from, .to = if (down) dims else cut.to }, .{ .from = if (down) cut.from else 0, .to = if (down) cut.to else dims });
            errdefer linear.deinit(a);
            if (!std.math.isFinite(linear.global) or linear.global <= 0) return error.UnsupportedQuantization;
            return linear;
        }

        /// Fused BF16 gate/up and down matrices, split at whole expert boundaries.
        pub fn loadBf16(d: *const cuda.Driver, stream: cuda.Stream, store: *wt.Store, prefix: []const u8, world: usize, rank: usize) !Owned {
            const Pack = cuda.experts.Bf16Experts;
            const own = try Experts.init(wt.experts_n, world, rank);
            defer store.release();
            var name: [256]u8 = undefined;
            const gu = try store.get(try std.fmt.bufPrint(&name, "{s}.experts.gate_up_proj", .{prefix}));
            const dw = try store.get(try std.fmt.bufPrint(&name, "{s}.experts.down_proj", .{prefix}));
            if (!gu.is(.bf16, &.{ wt.experts_n, 2 * wt.moe_w, wt.dims }) or
                !dw.is(.bf16, &.{ wt.experts_n, wt.dims, wt.moe_w })) return error.UnexpectedTensor;
            const up_bytes = Pack.bytes(1, 2 * wt.moe_w, wt.dims);
            const down_bytes = Pack.bytes(1, wt.dims, wt.moe_w);

            var up = try cuda.DeviceBuffer.alloc(d, own.count * up_bytes);
            errdefer up.free();
            var down = try cuda.DeviceBuffer.alloc(d, own.count * down_bytes);
            errdefer down.free();
            const batch = @min(16, own.count);
            var stage = try cuda.DeviceBuffer.alloc(d, batch * @max(up_bytes, down_bytes));
            defer stage.free();
            var packer = try Pack.load(d, 1);
            defer packer.unload();
            errdefer cuda.completion.drain(d, stream, "BF16 expert repack did not drain");
            const matrices = .{
                .{ gu.bytes, up.ptr, up_bytes, 2 * wt.moe_w, wt.dims },
                .{ dw.bytes, down.ptr, down_bytes, wt.dims, wt.moe_w },
            };
            inline for (matrices) |m| {
                const source, const destination, const bytes, const n, const k = m;
                var from: usize = 0;
                while (from < own.count) {
                    const count = @min(batch, own.count - from);
                    const start = (own.first + from) * bytes;
                    try stage.upload(0, source[start..][0 .. count * bytes]);
                    try packer.pack(stream, stage.ptr, .{ .stride = n * k, .ld = k, .in_out = false }, destination + from * bytes, count, n, k);
                    try stream.synchronize();
                    from += count;
                }
            }
            const empty: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
            return .{ .up = up, .down = down, .up_scale = empty, .down_scale = empty, .width = wt.moe_w, .dims = wt.dims, .count = own.count, .first = own.first, .format = .bf16 };
        }

        /// Pack one expert at a time with BF16 activations (W4A16); input_scale is validated as metadata.
        pub fn load(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize) !Owned {
            return loadShape(a, d, store, prefix, world, rank, wt.dims, wt.moe_w, wt.experts_n);
        }

        pub fn loadShape(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, world: usize, rank: usize, dims: usize, full_width: usize, count: usize) !Owned {
            const cut = try Cut.init(full_width, 1, 0); // every expert whole: --tp splits experts, not their channels
            const own = try Experts.init(count, world, rank);
            if (dims == 0 or dims % 32 != 0 or count == 0) return error.UnexpectedTensor;
            // F8_E4M3 weights load in their own loop; U8 (NVFP4) goes on to the threaded or one-expert paths below
            if (try formatOf(store, prefix) == .fp8g) return fp8.load(a, d, store, prefix, world, dims, full_width, count);
            // one GPU and the weight store: packed on threads (cuda_modelopt_threads.zig)
            if (comptime @typeInfo(@TypeOf(store)).pointer.child == wt.Store) {
                const n = try threads.configured();
                if (world == 1 and n > 1) return threads.load(a, d, store, prefix, dims, cut.width(), count, n);
            }
            const width = cut.width();
            const up_bytes = try packedBytes(width, dims, 2);
            const down_bytes = try packedBytes(dims, width, 1);
            const up_total = std.math.mul(usize, own.count, up_bytes) catch return error.UnexpectedTensor;
            const down_total = std.math.mul(usize, own.count, down_bytes) catch return error.UnexpectedTensor;
            const globals_count = std.math.mul(usize, own.count, 2) catch return error.UnexpectedTensor;
            var up = try cuda.DeviceBuffer.alloc(d, up_total);
            errdefer up.free();
            var down = try cuda.DeviceBuffer.alloc(d, down_total);
            errdefer down.free();
            const up_globals = try a.alloc(f32, globals_count);
            defer a.free(up_globals);
            const down_globals = try a.alloc(f32, own.count);
            defer a.free(down_globals);
            const packed_up = try a.alloc(u32, up_bytes / 4);
            defer a.free(packed_up);
            const packed_down = try a.alloc(u32, down_bytes / 4);
            defer a.free(packed_down);
            var buf: [512]u8 = undefined;
            for (0..own.count) |i| {
                const e = own.first + i;
                var gate = try readPart(a, store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_proj", .{ prefix, e }), cut, false, dims, full_width);
                defer gate.deinit(a);
                var value = try readPart(a, store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.up_proj", .{ prefix, e }), cut, false, dims, full_width);
                defer value.deinit(a);
                ex.packGateUp(packed_up, .{ gate.codes, gate.scales }, .{ value.codes, value.scales }, width, dims);
                try up.upload(i * up_bytes, std.mem.sliceAsBytes(packed_up));
                up_globals[i * 2] = gate.global;
                up_globals[i * 2 + 1] = value.global;
                var output = try readPart(a, store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj", .{ prefix, e }), cut, true, dims, full_width);
                defer output.deinit(a);
                ex.packOne(packed_down, output.codes, output.scales, dims, width);
                try down.upload(i * down_bytes, std.mem.sliceAsBytes(packed_down));
                down_globals[i] = output.global;
            }
            var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_globals));
            errdefer us.free();
            const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_globals));
            return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = own.count, .first = own.first };
        }

        /// The layer's format from its first expert's gate weight dtype; the loader's next release returns the borrow.
        fn formatOf(store: anytype, prefix: []const u8) !cuda.experts.Format {
            var buf: [512]u8 = undefined;
            const w = try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.0.gate_proj.weight", .{prefix}));
            errdefer store.release(); // a refused dtype returns the borrow here; the loaders return it otherwise
            return switch (w.dtype) {
                .u8 => .nvfp4,
                .f8_e4m3 => .fp8g,
                else => error.UnsupportedQuantization,
            };
        }

        test "expert-parallel ranges give each rank whole experts and cover every expert once" {
            const a = try Experts.init(512, 2, 0);
            const b = try Experts.init(512, 2, 1);
            try std.testing.expectEqual(@as(usize, 0), a.first);
            try std.testing.expectEqual(a.count, b.first);
            try std.testing.expectEqual(@as(usize, 512), b.first + b.count);
            try std.testing.expectEqual(Experts{ .first = 0, .count = 512 }, try Experts.init(512, 1, 0));
            try std.testing.expectError(error.UnevenExpertSplit, Experts.init(512, 2, 2));
            try std.testing.expectError(error.UnevenExpertSplit, Experts.init(511, 2, 0));
        }

        test "intermediate-channel cuts cover the source once and preserve 32-input kernel groups" {
            const a = try Cut.init(640, 2, 0);
            const b = try Cut.init(640, 2, 1);
            try std.testing.expectEqual(@as(usize, 0), a.from);
            try std.testing.expectEqual(@as(usize, 320), a.to);
            try std.testing.expectEqual(a.to, b.from);
            try std.testing.expectEqual(@as(usize, 640), b.to);
            try std.testing.expectEqual(a.width(), b.width());
            try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 0, 0));
            try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 2, 2));
            try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 3, 0));
            try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 32, 0));
        }

        pub fn packedBytes(n: usize, k: usize, parts: usize) !usize {
            var size = std.math.mul(usize, n / ex.cols, k / 32) catch return error.UnexpectedTensor;
            for ([_]usize{ parts, ex.words, 4 }) |factor| size = std.math.mul(usize, size, factor) catch return error.UnexpectedTensor;
            return size;
        }

        test "expert packed extents reject overflow before device allocation" {
            try std.testing.expectEqual(ex.bytes(1, 320, 2560, 2), try packedBytes(320, 2560, 2));
            try std.testing.expectError(error.UnexpectedTensor, packedBytes(std.math.maxInt(usize), std.math.maxInt(usize), 2));
        }
    };
}
