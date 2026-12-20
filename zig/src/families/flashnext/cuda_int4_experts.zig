const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! GPTQ int4 routed experts and lm_head on the device: the checkpoint's AutoGPTQ v1 tensors, packed.
        const std = @import("std");
        const core = @import("core");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const int4 = cuda.int4;
        const Tensor = core.safetensors.Tensor;
        const Why = core.modelopt.Why;

        /// One layer's routed experts on the device, whole experts at world 1.
        pub const Layer = struct {
            up: cuda.DeviceBuffer,
            up_s: cuda.DeviceBuffer,
            down: cuda.DeviceBuffer,
            down_s: cuda.DeviceBuffer,
            width: usize,
            dims: usize,
            count: usize,

            pub fn free(self: *Layer) void {
                self.up.free();
                self.up_s.free();
                self.down.free();
                self.down_s.free();
                self.* = undefined;
            }

            /// The kernels' view of the layer's tables.
            pub fn view(self: *const Layer) int4.Experts {
                return .{ .up = self.up.ptr, .up_s = self.up_s.ptr, .down = self.down.ptr, .down_s = self.down_s.ptr, .width = @intCast(self.width), .dims = @intCast(self.dims) };
            }
        };

        /// What a matrix's three tensors must hold for `n` outputs and `k` inputs.
        pub fn shapeOk(qweight: Tensor, scales: Tensor, qzeros: Tensor, n: usize, k: usize) bool {
            return qweight.is(.i32, &.{ k / 8, n }) and scales.is(.f16, &.{ k / int4.checkpoint_group, n }) and
                qzeros.is(.i32, &.{ k / int4.checkpoint_group, n / 8 });
        }

        /// One matrix of the checkpoint's three byte planes into the kernel's word and scale order.
        pub fn packMatrix(qweight: []const u8, scales: []const u8, qzeros: []const u8, n: usize, k: usize, words: []u32, halves: []u16) !void {
            if (n == 0 or k == 0 or n % 8 != 0 or k % int4.checkpoint_group != 0) return error.UnexpectedTensor;
            if (qzeros.len != k / int4.checkpoint_group * (n / 8) * 4) return error.UnexpectedTensor;
            if (!int4.zerosAreSymmetric(qzeros)) return error.UnsupportedQuantization;
            const src: int4.Source = .{ .qweight = qweight, .scales = scales, .n_full = n, .k_full = k };
            const whole: int4.Slice = .{ .n0 = 0, .n = n, .k0 = 0, .k = k, .gs = int4.checkpoint_group };
            try int4.packWords(src, whole, words);
            try int4.packScales(src, whole, halves);
        }

        /// Where expert `e`'s matrices sit in a layer's tables: element offsets into the word and the scale buffers.
        pub const Offsets = struct { words: usize, scales: usize };

        /// Expert `e`'s `m`-th matrix of `mats` (gate then up: 2; down: 1), each `n` outputs by `k` inputs.
        pub fn offsets(e: usize, m: usize, mats: usize, n: usize, k: usize) Offsets {
            const at = e * mats + m;
            return .{ .words = at * int4.wordsOf(n, k), .scales = at * int4.scalesOf(n, k) };
        }

        pub const Planes = struct { qweight: Tensor, scales: Tensor, qzeros: Tensor };

        /// One of a matrix's three tensors; one absent from the checkpoint is refused naming it.
        fn plane(store: *wt.Store, name: []const u8, tail: []const u8, why: *Why) !Tensor {
            var buf: [512]u8 = undefined;
            const full = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail });
            return store.get(full) catch |err| {
                if (err == error.MissingTensor) why.set("{s}: not in the checkpoint; a GPTQ int4 matrix stores qweight, scales and qzeros", .{full});
                return err;
            };
        }

        /// `name`'s three tensors, the refusal kept in `why` (host only: reads the index and tensors).
        pub fn planesWhy(store: *wt.Store, name: []const u8, n: usize, k: usize, why: *Why) !Planes {
            const p: Planes = .{
                .qweight = try plane(store, name, "qweight", why),
                .scales = try plane(store, name, "scales", why),
                .qzeros = try plane(store, name, "qzeros", why),
            };
            if (!shapeOk(p.qweight, p.scales, p.qzeros, n, k)) {
                why.set("{s} is not a GPTQ group-128 int4 matrix of {d} outputs and {d} inputs", .{ name, n, k });
                return error.UnexpectedTensor;
            }
            return p;
        }

        fn planes(store: *wt.Store, name: []const u8, n: usize, k: usize) !Planes {
            var why: Why = .{};
            return planesWhy(store, name, n, k, &why) catch |err| {
                std.log.err("flashnext: {s}", .{why.text()});
                return err;
            };
        }

        fn pack(store: *wt.Store, name: []const u8, n: usize, k: usize, words: []u32, halves: []u16) !void {
            defer store.release();
            const p = try planes(store, name, n, k);
            packMatrix(p.qweight.bytes, p.scales.bytes, p.qzeros.bytes, n, k, words, halves) catch |err| {
                if (err == error.UnsupportedQuantization) std.log.err("flashnext: {s} has asymmetric zero points; only AutoGPTQ v1 symmetric int4 is served", .{name});
                return err;
            };
        }

        /// Whether the layer under `prefix` stores GPTQ int4 routed experts.
        pub fn present(store: *const wt.Store, prefix: []const u8) bool {
            var buf: [512]u8 = undefined;
            return store.has(std.fmt.bufPrint(&buf, "{s}.experts.0.gate_proj.qweight", .{prefix}) catch return false);
        }

        /// Every expert of the layer packed and uploaded: `up` holds [expert][gate, up], `down` [expert].
        pub fn load(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, width: usize, dims: usize, count: usize) !Layer {
            if (width == 0 or dims == 0 or count == 0) return error.UnexpectedTensor;
            const up_words = int4.wordsOf(width, dims);
            const up_halves = int4.scalesOf(width, dims);
            const down_words = int4.wordsOf(dims, width);
            const down_halves = int4.scalesOf(dims, width);
            var up = try cuda.DeviceBuffer.alloc(d, count * 2 * up_words * 4);
            errdefer up.free();
            var up_s = try cuda.DeviceBuffer.alloc(d, count * 2 * up_halves * 2);
            errdefer up_s.free();
            var down = try cuda.DeviceBuffer.alloc(d, count * down_words * 4);
            errdefer down.free();
            var down_s = try cuda.DeviceBuffer.alloc(d, count * down_halves * 2);
            errdefer down_s.free();
            const words = try a.alloc(u32, @max(up_words, down_words));
            defer a.free(words);
            const halves = try a.alloc(u16, @max(up_halves, down_halves));
            defer a.free(halves);
            var buf: [512]u8 = undefined;
            for (0..count) |e| {
                for ([_][]const u8{ "gate_proj", "up_proj" }, 0..) |proj, m| {
                    try pack(store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.{s}", .{ prefix, e, proj }), width, dims, words[0..up_words], halves[0..up_halves]);
                    const at = offsets(e, m, 2, width, dims);
                    try up.upload(at.words * 4, std.mem.sliceAsBytes(words[0..up_words]));
                    try up_s.upload(at.scales * 2, std.mem.sliceAsBytes(halves[0..up_halves]));
                }
                try pack(store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj", .{ prefix, e }), dims, width, words[0..down_words], halves[0..down_halves]);
                const at = offsets(e, 0, 1, dims, width);
                try down.upload(at.words * 4, std.mem.sliceAsBytes(words[0..down_words]));
                try down_s.upload(at.scales * 2, std.mem.sliceAsBytes(halves[0..down_halves]));
            }
            return .{ .up = up, .up_s = up_s, .down = down, .down_s = down_s, .width = width, .dims = dims, .count = count };
        }

        /// How the output head loads: a GPTQ head stores `lm_head.qweight` and no `lm_head.weight`.
        pub const HeadRoute = enum { gptq, other };

        /// The head's route from what the checkpoint holds; a GPTQ head serves whole on one GPU, `--tp` is refused.
        pub fn headRoute(has_qweight: bool, shard_head: bool, world: usize) !HeadRoute {
            if (!has_qweight) return .other;
            if (shard_head or world != 1) return error.BadHeadSharding;
            return .gptq;
        }

        /// The head: one packed matrix [vocab outputs, dims inputs] and its scales on the device.
        pub const Head = struct {
            w: cuda.DeviceBuffer,
            s: cuda.DeviceBuffer,
            n: usize,
            k: usize,

            pub fn free(self: *Head) void {
                self.w.free();
                self.s.free();
                self.* = undefined;
            }

            pub fn mat(self: *const Head) int4.Mat {
                return .{ .w = self.w.ptr, .s = self.s.ptr, .n = @intCast(self.n), .k = @intCast(self.k) };
            }
        };

        pub fn loadHead(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, name: []const u8, n: usize, k: usize) !Head {
            const words = try a.alloc(u32, int4.wordsOf(n, k));
            defer a.free(words);
            const halves = try a.alloc(u16, int4.scalesOf(n, k));
            defer a.free(halves);
            try pack(store, name, n, k, words, halves);
            var w = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(words));
            errdefer w.free();
            const s = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(halves));
            return .{ .w = w, .s = s, .n = n, .k = k };
        }

        /// The GPTQ head when the checkpoint has one (null otherwise); a head shard or a world over one GPU is refused.
        pub fn loadGptqHead(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, vocab: usize, dims: usize, shard_head: bool, world: usize) !?Head {
            if (try headRoute(store.has("language_model.lm_head.qweight"), shard_head, world) != .gptq) return null;
            return try loadHead(a, d, store, "language_model.lm_head", vocab, dims);
        }

        /// Whether the int4 kernels are needed: a GPTQ head, or any layer whose routed experts are int4.
        pub fn served(head: bool, layers: anytype) bool {
            for (layers) |*l| if (l.native_experts) |ne| if (ne.int4 != null) return true;
            return head;
        }

        // ---- tests --------------------------------------------------------------------------------------------------

        /// A checkpoint matrix with codes q(n, k) = (3 n + 5 k) % 16 and scales that name their column and group.
        fn fixture(a: std.mem.Allocator, n: usize, k: usize) !struct { qw: []u8, sc: []u8, qz: []u8 } {
            const qw = try a.alloc(u8, k / 8 * n * 4);
            errdefer a.free(qw);
            @memset(qw, 0);
            for (0..n) |col| for (0..k) |row| {
                const at = ((row / 8) * n + col) * 4;
                var word = std.mem.readInt(u32, qw[at..][0..4], .little);
                word |= @as(u32, @intCast((3 * col + 5 * row) % 16)) << @intCast(4 * (row % 8));
                std.mem.writeInt(u32, qw[at..][0..4], word, .little);
            };
            const sc = try a.alloc(u8, k / int4.checkpoint_group * n * 2);
            errdefer a.free(sc);
            for (0..sc.len / 2) |i| std.mem.writeInt(u16, sc[2 * i ..][0..2], @intCast(0x3c00 + i), .little);
            const qz = try a.alloc(u8, k / int4.checkpoint_group * (n / 8) * 4);
            @memset(qz, 0x77);
            return .{ .qw = qw, .sc = sc, .qz = qz };
        }

        test "int4 load: packMatrix reproduces every code and scale the kernel's order names" {
            const a = std.testing.allocator;
            const n = 16;
            const k = 256;
            const f = try fixture(a, n, k);
            defer a.free(f.qw);
            defer a.free(f.sc);
            defer a.free(f.qz);
            const words = try a.alloc(u32, int4.wordsOf(n, k));
            defer a.free(words);
            const halves = try a.alloc(u16, int4.scalesOf(n, k));
            defer a.free(halves);
            try packMatrix(f.qw, f.sc, f.qz, n, k, words, halves);
            // word [n8 tile][group][lane][b]: lane l holds column 8 tile + l / 4, inputs 8 (l % 4) .. + 7 of 32
            const kg = k / int4.checkpoint_group;
            for (0..n / 8) |nt| for (0..kg) |g| for (0..32) |lane| for (0..4) |b| {
                const w = words[((nt * kg + g) * 32 + lane) * 4 + b];
                const col = nt * 8 + lane / 4;
                const base = g * int4.checkpoint_group + b * 32 + (lane % 4) * 8;
                // the kernel's nibble order: nibble 2i holds input 2i... of the eight, nibble 2i + 4 holds input 2i + 1
                for (0..4) |i| {
                    const even: u32 = @intCast((3 * col + 5 * (base + 2 * i)) % 16);
                    const odd: u32 = @intCast((3 * col + 5 * (base + 2 * i + 1)) % 16);
                    try std.testing.expectEqual(even, (w >> @intCast(4 * i)) & 0xF);
                    try std.testing.expectEqual(odd, (w >> @intCast(4 * (i + 4))) & 0xF);
                }
            };
            for (0..n / 8) |nt| for (0..kg) |g| for (0..8) |c| {
                const want = std.mem.readInt(u16, f.sc[(g * n + nt * 8 + c) * 2 ..][0..2], .little);
                try std.testing.expectEqual(want, halves[(nt * kg + g) * 8 + c]);
            };
        }

        test "int4 load: packMatrix refuses asymmetric zero points, short planes and shapes the kernel cannot take" {
            const a = std.testing.allocator;
            const f = try fixture(a, 16, 128);
            defer a.free(f.qw);
            defer a.free(f.sc);
            defer a.free(f.qz);
            var words: [int4.wordsOf(16, 128)]u32 = undefined;
            var halves: [int4.scalesOf(16, 128)]u16 = undefined;
            try packMatrix(f.qw, f.sc, f.qz, 16, 128, &words, &halves);
            f.qz[3] = 0x78;
            try std.testing.expectError(error.UnsupportedQuantization, packMatrix(f.qw, f.sc, f.qz, 16, 128, &words, &halves));
            f.qz[3] = 0x77;
            try std.testing.expectError(error.UnexpectedTensor, packMatrix(f.qw, f.sc, f.qz[4..], 16, 128, &words, &halves));
            try std.testing.expectError(error.UnexpectedTensor, packMatrix(f.qw, f.sc, f.qz, 12, 128, &words, &halves));
            try std.testing.expectError(error.UnexpectedTensor, packMatrix(f.qw, f.sc, f.qz, 16, 96, &words, &halves));
            try std.testing.expectError(error.BadLength, packMatrix(f.qw[4..], f.sc, f.qz, 16, 128, &words, &halves));
            try std.testing.expectError(error.BadLength, packMatrix(f.qw, f.sc[2..], f.qz, 16, 128, &words, &halves));
            var short: [int4.wordsOf(16, 128) - 1]u32 = undefined;
            try std.testing.expectError(error.BadLength, packMatrix(f.qw, f.sc, f.qz, 16, 128, &short, &halves));
        }

        test "int4 load: a layer's tables put an expert's gate then its up, then the next expert" {
            const w = 640;
            const d = 2560;
            const g0 = offsets(0, 0, 2, w, d);
            const up0 = offsets(0, 1, 2, w, d);
            const g1 = offsets(1, 0, 2, w, d);
            try std.testing.expectEqual(@as(usize, 0), g0.words);
            try std.testing.expectEqual(int4.wordsOf(w, d), up0.words);
            try std.testing.expectEqual(2 * int4.wordsOf(w, d), g1.words);
            try std.testing.expectEqual(int4.scalesOf(w, d), up0.scales);
            try std.testing.expectEqual(2 * int4.scalesOf(w, d), g1.scales);
            const d1 = offsets(3, 0, 1, d, w);
            try std.testing.expectEqual(3 * int4.wordsOf(d, w), d1.words);
            try std.testing.expectEqual(3 * int4.scalesOf(d, w), d1.scales);
        }

        test "int4 load: the head route: a GPTQ head loads whole on one GPU and refuses sharding and --tp by name" {
            try std.testing.expectEqual(HeadRoute.other, try headRoute(false, false, 1));
            try std.testing.expectEqual(HeadRoute.other, try headRoute(false, true, 2));
            try std.testing.expectEqual(HeadRoute.gptq, try headRoute(true, false, 1));
            try std.testing.expectError(error.BadHeadSharding, headRoute(true, true, 1));
            try std.testing.expectError(error.BadHeadSharding, headRoute(true, false, 2));
            try std.testing.expectError(error.BadHeadSharding, headRoute(true, true, 2));
        }

        test "int4 load: the kernels are loaded for a GPTQ head or any int4 layer, and for nothing else" {
            const L = struct { native_experts: ?struct { int4: ?u8 } };
            const none = [_]L{ .{ .native_experts = null }, .{ .native_experts = .{ .int4 = null } } };
            const some = [_]L{ .{ .native_experts = null }, .{ .native_experts = .{ .int4 = 1 } } };
            try std.testing.expect(!served(false, none[0..]));
            try std.testing.expect(served(true, none[0..]));
            try std.testing.expect(served(false, some[0..]));
        }
    };
}
