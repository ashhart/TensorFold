const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! MXFP8 stitching through a store that moves on every read; BF16 cuts.
        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");
        const Cut = @import("cuda_modelopt_experts.zig").NS(S).Cut;
        const source = @import("cuda_projection_load.zig").NS(S);
        const Tensor = core.safetensors.Tensor;

        const Fake = struct {
            scratch: [1024]u8 = undefined,
            bad: enum { none, weight, scale, extent, width, missing } = .none,

            pub fn tensor(self: *Fake, name: []const u8) !Tensor {
                const part: usize = if (std.mem.startsWith(u8, name, "root.a.")) 0 else if (std.mem.startsWith(u8, name, "root.b.")) 1 else return error.MissingTensor;
                const n: usize = if (part == 0) 3 else 5;
                const k: usize = if (self.bad == .width and part == 1) 128 else 64;
                const scale = std.mem.endsWith(u8, name, ".weight_scale");
                if (scale and self.bad == .missing) return error.MissingTensor;
                if (!scale and !std.mem.endsWith(u8, name, ".weight")) return error.MissingTensor;
                const cols = if (scale) k / 32 else k;
                const len = n * cols;
                @memset(&self.scratch, 0xee);
                for (self.scratch[0..len], 0..) |*v, i| v.* = @truncate(i * 17 + part * 53 + @as(usize, if (scale) 129 else 7));
                return .{
                    .dtype = if (scale) (if (self.bad == .scale) .f8_e4m3 else .u8) else (if (self.bad == .weight) .bf16 else .f8_e4m3),
                    .rank = 2,
                    .shape = .{ n, cols, 1, 1, 1 },
                    .bytes = self.scratch[0 .. len - @as(usize, if (self.bad == .extent) 1 else 0)],
                };
            }
        };

        fn trial(a: std.mem.Allocator) !void {
            var fake: Fake = .{};
            var value = try source.readStitched(a, &fake, "root", &.{ ".a", ".b" });
            defer value.deinit(a);
            try std.testing.expectEqual(@as(usize, 8), value.n);
            try std.testing.expectEqual(@as(usize, 64), value.k);
            for (0..2) |part| {
                const start: usize = if (part == 0) 0 else 3;
                const n: usize = if (part == 0) 3 else 5;
                for (0..n * 64) |i| try std.testing.expectEqual(@as(u8, @truncate(i * 17 + part * 53 + 7)), value.codes[start * 64 + i]);
                for (0..n * 2) |i| try std.testing.expectEqual(@as(u8, @truncate(i * 17 + part * 53 + 129)), value.scales[start * 2 + i]);
            }
        }

        test "MXFP8 fusion owns each shard plane and preserves exact output row order" {
            try trial(std.testing.allocator);
        }

        test "MXFP8 fusion cleans every partial allocation on failure" {
            try std.testing.checkAllAllocationFailures(std.testing.allocator, trial, .{});
        }

        test "MXFP8 source refuses incompatible shapes, dtypes, extents and missing scales" {
            const a = std.testing.allocator;
            for ([_]@FieldType(Fake, "bad"){ .weight, .scale, .extent, .width }) |bad| {
                var fake: Fake = .{ .bad = bad };
                try std.testing.expectError(error.UnexpectedTensor, source.readStitched(a, &fake, "root", &.{ ".a", ".b" }));
            }
            var fake: Fake = .{ .bad = .missing };
            try std.testing.expectError(error.MissingTensor, source.readMicro(a, &fake, "root.a"));
            try std.testing.expectError(error.UnexpectedTensor, source.readStitched(a, &fake, "root", &.{}));
            try std.testing.expectError(error.UnexpectedTensor, source.readStitched(a, &fake, "root", &.{ ".a", ".a", ".a", ".a", ".a", ".a", ".a" }));
        }

        const rows6 = 6;
        const cols256 = 256;

        /// A [6, 256] BF16 tensor whose every element holds a distinct value.
        fn dense(bytes: *[rows6 * cols256 * 2]u8) Tensor {
            for (0..rows6 * cols256) |i| std.mem.writeInt(u16, bytes[i * 2 ..][0..2], @intCast(i + 1), .little);
            return .{ .dtype = .bf16, .rank = 2, .shape = .{ rows6, cols256, 1, 1, 1 }, .bytes = bytes };
        }

        fn at(bytes: []const u8, i: usize) u16 {
            return std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        }

        test "BF16 row and column cuts equal the source, and two ranks cover every element once" {
            const a = std.testing.allocator;
            var bytes: [rows6 * cols256 * 2]u8 = undefined;
            const t = dense(&bytes);
            var seen: [rows6 * cols256]u8 = @splat(0);
            for (0..2) |r| {
                const cut = try Cut.init(cols256, 2, r);
                const cols = try source.cutBytes(a, t, cut, .cols);
                defer a.free(cols);
                try std.testing.expectEqual(rows6 * 128 * 2, cols.len);
                for (0..rows6) |row| for (0..128) |c| {
                    const v = at(cols, row * 128 + c);
                    try std.testing.expectEqual(at(t.bytes, row * cols256 + cut.from + c), v);
                    seen[v - 1] += 1;
                };
                const half: Cut = .{ .from = 3 * r, .to = 3 * r + 3 };
                const rows = try source.cutBytes(a, t, half, .rows);
                defer a.free(rows);
                try std.testing.expectEqualSlices(u8, t.bytes[half.from * cols256 * 2 ..][0 .. 3 * cols256 * 2], rows);
                for (0..rows.len / 2) |i| seen[at(rows, i) - 1] += 1;
            }
            for (seen) |count| try std.testing.expectEqual(@as(u8, 2), count);
        }

        fn cutTrial(a: std.mem.Allocator) !void {
            var bytes: [rows6 * cols256 * 2]u8 = undefined;
            const t = dense(&bytes);
            for ([_]source.Axis{ .rows, .cols }) |axis| {
                const out = try source.cutBytes(a, t, .{ .from = 2, .to = if (axis == .rows) 4 else 66 }, axis);
                a.free(out);
            }
        }

        test "BF16 cuts free every allocation on failure" {
            try std.testing.checkAllAllocationFailures(std.testing.allocator, cutTrial, .{});
        }

        const Plain = struct {
            t: Tensor,

            pub fn tensor(self: *Plain, _: []const u8) !Tensor {
                return self.t;
            }
        };

        test "BF16 cuts refuse other formats, a wrong extent and a column width not a multiple of 64" {
            const a = std.testing.allocator;
            var bytes: [rows6 * cols256 * 2]u8 = undefined;
            const t = dense(&bytes);
            const half: Cut = .{ .from = 128, .to = 256 };
            var other = t;
            other.dtype = .f8_e4m3;
            try std.testing.expectError(error.UnexpectedTensor, source.cutBytes(a, other, half, .cols));
            var short = t;
            short.bytes = t.bytes[0 .. t.bytes.len - 2];
            try std.testing.expectError(error.UnexpectedTensor, source.cutBytes(a, short, half, .cols));
            try std.testing.expectError(error.UnexpectedTensor, source.cutBytes(a, t, .{ .from = 128, .to = 320 }, .cols));
            try std.testing.expectError(error.UnexpectedTensor, source.cutBytes(a, t, .{ .from = 3, .to = 7 }, .rows));
            try std.testing.expectError(error.UnexpectedTensor, source.cutBytes(a, t, .{ .from = 4, .to = 4 }, .rows));
            try std.testing.expectError(error.UnexpectedTensor, source.cutBytes(a, t, try Cut.init(cols256, 8, 1), .cols));
            // the refusals return before the driver is touched
            const d: *const cuda.Driver = undefined;
            var unsupported = t;
            unsupported.dtype = .u32;
            var store: Plain = .{ .t = unsupported };
            try std.testing.expectError(error.UnsupportedQuantization, source.loadCut(a, d, &store, "p", rows6, cols256, half, .cols));
            store.t = t;
            try std.testing.expectError(error.UnexpectedTensor, source.loadCut(a, d, &store, "p", rows6, 512, half, .cols));
        }

        const heads_cut = @import("heads_cut.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const Ranges = source.Ranges;
        const qmmf = cuda.qmmf;
        const k64 = 64;

        /// The whole checkpoint parts at 64 inputs, each read into one buffer that the next read overwrites.
        const Whole = struct {
            scratch: []u8,
            dtype: @FieldType(Tensor, "dtype") = .bf16,

            const names = [_][]const u8{ "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj" };
            const counts = [_]usize{ 10240, 6144, 48, 48, 12288, 512, 512, 640 };

            fn part(name: []const u8) !usize {
                if (!std.mem.startsWith(u8, name, "root.") or !std.mem.endsWith(u8, name, ".weight")) return error.MissingTensor;
                const stem = name["root.".len .. name.len - ".weight".len];
                for (names, 0..) |n, i| if (std.mem.eql(u8, n, stem)) return i;
                return error.MissingTensor;
            }

            fn value(p: usize, i: usize) u16 {
                const x: u32 = @truncate((i + p * 0x1000003) *% 0x9E3779B1);
                return @truncate(x >> 16);
            }

            pub fn tensor(self: *Whole, name: []const u8) !Tensor {
                const p = try part(name);
                const n = counts[p];
                const len = switch (self.dtype) {
                    .f8_e4m3 => n * k64,
                    .u32 => n * (k64 / 8) * 4,
                    else => n * k64 * 2,
                };
                @memset(self.scratch, 0xee);
                for (0..n * k64) |i| std.mem.writeInt(u16, self.scratch[i * 2 ..][0..2], value(p, i), .little);
                return .{ .dtype = self.dtype, .rank = 2, .shape = .{ n, if (self.dtype == .u32) k64 / 8 else k64, 1, 1, 1 }, .bytes = self.scratch[0..len] };
            }
        };

        fn wholeStore(a: std.mem.Allocator) !Whole {
            return .{ .scratch = try a.alloc(u8, 12288 * k64 * 2) };
        }

        test "the head split keeps each stitched part's ranged rows in order, and two ranks cover every row" {
            const a = std.testing.allocator;
            var fake = try wholeStore(a);
            defer a.free(fake.scratch);
            for ([_]bool{ true, false }) |linear| {
                const parts = if (linear) heads_cut.delta_parts else heads_cut.attention_parts;
                const first: usize = if (linear) 0 else 4;
                var seen: [4][12288]u8 = @splat(@splat(0));
                for (0..2) |r| {
                    const s = if (linear) try heads_cut.delta(.half, r) else try heads_cut.attention(.half, r);
                    try std.testing.expectEqual(@as(usize, if (linear) 8240 else 7296), s.n);
                    const bytes = try source.stitchCut(a, &fake, "root", &parts, &s.ranges, s.n, k64);
                    defer a.free(bytes);
                    try std.testing.expectEqual(s.n * k64 * 2, bytes.len);
                    var pos: usize = 0;
                    for (parts, s.ranges, 0..) |name, kept, i| {
                        var name_buf: [64]u8 = undefined;
                        const whole = try a.dupe(u8, (try fake.tensor(try std.fmt.bufPrint(&name_buf, "root{s}.weight", .{name}))).bytes);
                        defer a.free(whole);
                        try std.testing.expectEqual(Whole.counts[first + i] * k64 * 2, whole.len);
                        for (kept.items()) |c| {
                            const len = c.width() * k64 * 2;
                            try std.testing.expectEqualSlices(u8, whole[c.from * k64 * 2 ..][0..len], bytes[pos..][0..len]);
                            for (c.from..c.to) |row| seen[i][row] += 1;
                            pos += len;
                        }
                    }
                    try std.testing.expectEqual(bytes.len, pos);
                }
                for (0..4) |i| for (seen[i][0..Whole.counts[first + i]]) |count| {
                    try std.testing.expectEqual(@as(u8, if (!linear and i == 3) 2 else 1), count);
                };
            }
        }

        fn expectRanges(want: []const [2]usize, got: Ranges) !void {
            try std.testing.expectEqual(want.len, got.len);
            for (want, got.items()) |w, c| {
                try std.testing.expectEqual(w[0], c.from);
                try std.testing.expectEqual(w[1], c.to);
            }
        }

        test "each rank's ranges are the design's: q, k, v, z, b, a, the attention heads, the indexer whole" {
            for (0..2) |r| {
                const d = try heads_cut.delta(.half, r);
                const qkv = [_][2]usize{ .{ 1024 * r, 1024 * r + 1024 }, .{ 2048 + 1024 * r, 3072 + 1024 * r }, .{ 4096 + 3072 * r, 7168 + 3072 * r } };
                try expectRanges(&qkv, d.ranges[0]);
                try expectRanges(&.{.{ 3072 * r, 3072 * r + 3072 }}, d.ranges[1]);
                for (d.ranges[2..]) |kept| try expectRanges(&.{.{ 24 * r, 24 * r + 24 }}, kept);
                try expectRanges(&qkv, try heads_cut.convChannels(.half, r));
                const t = try heads_cut.attention(.half, r);
                try expectRanges(&.{.{ 6144 * r, 6144 * r + 6144 }}, t.ranges[0]);
                for (t.ranges[1..3]) |kept| try expectRanges(&.{.{ 256 * r, 256 * r + 256 }}, kept);
                try expectRanges(&.{.{ 0, 640 }}, t.ranges[3]);
            }
            const whole = try heads_cut.delta(.full, 0);
            try std.testing.expectEqual(@as(usize, 16480), whole.n);
            try expectRanges(&.{.{ 0, 6144 }}, whole.ranges[1]);
            try std.testing.expectEqual(@as(usize, 13952), (try heads_cut.attention(.full, 0)).n);
            try std.testing.expectError(error.UnevenHeadSplit, heads_cut.delta(.full, 1));
            try std.testing.expectError(error.UnevenHeadSplit, heads_cut.attention(.half, 2));
            try std.testing.expectError(error.UnevenHeadSplit, heads_cut.delta(.{ .nk = 8, .nv = 24, .q = 24, .kv = 2 }, 0));
            try std.testing.expectError(error.UnevenHeadSplit, heads_cut.valueHeads(.{ .nk = 0, .nv = 24, .q = 12, .kv = 1 }, 0));
            try std.testing.expectError(error.UnevenHeadSplit, heads_cut.valueHeads(.{ .nk = 8, .nv = 0x80000018, .q = 12, .kv = 1 }, 0));
        }

        test "a cut projection pins the whole stitched shape's K slices, so each kept row plans as the whole one does" {
            for ([_]bool{ true, false }) |linear| {
                const whole_n: usize = if (linear) 16480 else 13952;
                for (0..2) |r| {
                    const s = if (linear) try heads_cut.delta(.half, r) else try heads_cut.attention(.half, r);
                    try std.testing.expectEqual(qmmf.splitK(whole_n, 2560), s.sk);
                    try std.testing.expect(qmmf.splitK(s.n, 2560) != s.sk);
                    const w = try qmmf.pinned(cuda.modelopt.bf16Weight(0, s.n, 2560), s.sk);
                    for ([_]bool{ true, false }) |cl| for ([_]usize{ 1, 16, 64, 1536 }) |m| {
                        try std.testing.expectEqual(qmmf.plan(m, whole_n, 2560, cl), qmmf.planFor(m, w, cl));
                    };
                }
            }
        }

        test "conv1d keeps the rank's q, k and v channels, and A_log and dt_bias its 24 value heads" {
            const a = std.testing.allocator;
            const whole = try a.alloc(u8, 10240 * 4 * 2);
            defer a.free(whole);
            for (0..10240 * 4) |i| std.mem.writeInt(u16, whole[i * 2 ..][0..2], Whole.value(9, i), .little);
            const t: Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 10240, 1, 4, 1, 1 }, .bytes = whole };
            var values: [48]f32 = undefined;
            for (&values, 0..) |*v, i| v.* = @floatFromInt(i);
            for (0..2) |r| {
                const local = try heads_cut.convRows(a, t, .half, r);
                defer a.free(local);
                try std.testing.expectEqual(@as(usize, 5120 * 4 * 2), local.len);
                for (0..5120) |row| {
                    const channel = if (row < 1024) 1024 * r + row else if (row < 2048) 2048 + 1024 * r + row - 1024 else 4096 + 3072 * r + row - 2048;
                    try std.testing.expectEqualSlices(u8, whole[channel * 8 ..][0..8], local[row * 8 ..][0..8]);
                }
                const kept = try heads_cut.valueSlice(&values, .half, r);
                try std.testing.expectEqual(@as(usize, 24), kept.len);
                for (kept, 0..) |v, i| try std.testing.expectEqual(@as(f32, @floatFromInt(24 * r + i)), v);
            }
            var short = t;
            short.bytes = whole[0 .. whole.len - 2];
            try std.testing.expectError(error.UnexpectedTensor, heads_cut.convRows(a, short, .half, 0));
            var other = t;
            other.dtype = .f32;
            try std.testing.expectError(error.UnexpectedTensor, heads_cut.convRows(a, other, .half, 0));
            try std.testing.expectError(error.UnexpectedTensor, heads_cut.valueSlice(values[0..24], .half, 0));
        }

        test "stitched cuts refuse affine and F32 parts, other widths and a wrong local row count" {
            const a = std.testing.allocator;
            var fake = try wholeStore(a);
            defer a.free(fake.scratch);
            const s = try heads_cut.delta(.half, 0);
            // the refusals return before the driver is touched
            const d: *const cuda.Driver = undefined;
            for ([_]@FieldType(Tensor, "dtype"){ .f32, .u32 }) |dtype| {
                fake.dtype = dtype;
                try std.testing.expectError(error.UnsupportedQuantization, source.loadStitchedCut(a, d, &fake, "root", &heads_cut.delta_parts, &s.ranges, s.n, k64, s.sk));
            }
            fake.dtype = .bf16;
            try std.testing.expectError(error.UnexpectedTensor, source.loadStitchedCut(a, d, &fake, "root", &heads_cut.delta_parts, &s.ranges, s.n, 128, s.sk));
            try std.testing.expectError(error.UnexpectedTensor, source.loadStitchedCut(a, d, &fake, "root", &heads_cut.delta_parts, &s.ranges, s.n + 1, k64, s.sk));
            try std.testing.expectError(error.UnexpectedTensor, source.loadStitchedCut(a, d, &fake, "root", heads_cut.delta_parts[0..3], &s.ranges, s.n, k64, s.sk));
            try std.testing.expectError(error.BadSplit, source.loadStitchedCut(a, d, &fake, "root", &heads_cut.delta_parts, &s.ranges, s.n, k64, 3));
            var past = s.ranges;
            past[2] = Ranges.of(&.{.{ .from = 40, .to = 64 }});
            try std.testing.expectError(error.UnexpectedTensor, source.stitchCut(a, &fake, "root", &heads_cut.delta_parts, &past, s.n, k64));
        }

        const FakeNvfp4 = struct {
            scratch: [1024]u8 = undefined,
            gs_b: f32 = 0.25,
            bad: enum { none, weight, scale, scale2, extent, width, missing } = .none,

            pub fn tensor(self: *FakeNvfp4, name: []const u8) !Tensor {
                const part: usize = if (std.mem.startsWith(u8, name, "root.a.")) 0 else if (std.mem.startsWith(u8, name, "root.b.")) 1 else return error.MissingTensor;
                const n: usize = if (part == 0) 3 else 5;
                const k: usize = if (self.bad == .width and part == 1) 128 else 64;
                if (std.mem.endsWith(u8, name, ".weight_scale_2")) {
                    if (self.bad == .missing) return error.MissingTensor;
                    const gs: f32 = if (part == 0) 0.25 else self.gs_b;
                    std.mem.writeInt(u32, self.scratch[0..4], @bitCast(gs), .little);
                    return .{ .dtype = if (self.bad == .scale2) .bf16 else .f32, .rank = 0, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = self.scratch[0..4] };
                }
                const is_scale = std.mem.endsWith(u8, name, ".weight_scale");
                if (!is_scale and !std.mem.endsWith(u8, name, ".weight")) return error.MissingTensor;
                const cols = if (is_scale) k / 16 else k / 2;
                const len = n * cols;
                @memset(&self.scratch, 0xee);
                for (self.scratch[0..len], 0..) |*v, i| v.* = @truncate(i * 19 + part * 47 + @as(usize, if (is_scale) 97 else 11));
                return .{
                    .dtype = if (is_scale) (if (self.bad == .scale) .u8 else .f8_e4m3) else (if (self.bad == .weight) .bf16 else .u8),
                    .rank = 2,
                    .shape = .{ n, cols, 1, 1, 1 },
                    .bytes = self.scratch[0 .. len - @as(usize, if (self.bad == .extent) 1 else 0)],
                };
            }
        };

        fn nvfp4StitchTrial(a: std.mem.Allocator) !void {
            var fake: FakeNvfp4 = .{};
            var value = try source.readStitchedNvfp4(a, &fake, "root", &.{ ".a", ".b" });
            defer value.deinit(a);
            try std.testing.expectEqual(@as(usize, 8), value.n);
            try std.testing.expectEqual(@as(usize, 64), value.k);
            try std.testing.expectEqual(@as(f32, 0.25), value.global_scale);
            for (0..2) |part| {
                const start: usize = if (part == 0) 0 else 3;
                const n: usize = if (part == 0) 3 else 5;
                for (0..n * 32) |i| try std.testing.expectEqual(@as(u8, @truncate(i * 19 + part * 47 + 11)), value.codes[start * 32 + i]);
                for (0..n * 4) |i| try std.testing.expectEqual(@as(u8, @truncate(i * 19 + part * 47 + 97)), value.scales[start * 4 + i]);
            }
        }

        test "NVFP4 stitching owns each shard plane, preserves row order and refuses mismatched or non-finite global scales" {
            const a = std.testing.allocator;
            try nvfp4StitchTrial(a);
            try std.testing.checkAllAllocationFailures(a, nvfp4StitchTrial, .{});
            for ([_]@FieldType(FakeNvfp4, "bad"){ .weight, .scale, .scale2, .extent, .width }) |bad| {
                var fake: FakeNvfp4 = .{ .bad = bad };
                try std.testing.expectError(error.UnexpectedTensor, source.readStitchedNvfp4(a, &fake, "root", &.{ ".a", ".b" }));
            }
            var diff: FakeNvfp4 = .{ .gs_b = 0.5 };
            try std.testing.expectError(error.UnexpectedTensor, source.readStitchedNvfp4(a, &diff, "root", &.{ ".a", ".b" }));
            var nan_gs: FakeNvfp4 = .{ .gs_b = std.math.nan(f32) };
            try std.testing.expectError(error.UnexpectedTensor, source.readNvfp4(a, &nan_gs, "root.b"));
            var miss: FakeNvfp4 = .{ .bad = .missing };
            try std.testing.expectError(error.MissingTensor, source.readNvfp4(a, &miss, "root.a"));
        }

        test "MXFP8 and NVFP4 row and column cuts match the whole tensor's codes and scales" {
            const a = std.testing.allocator;
            var mc: [rows6 * cols256]u8 = undefined;
            var ms: [rows6 * (cols256 / 32)]u8 = undefined;
            for (&mc, 0..) |*b, i| b.* = @truncate(i * 13 + 3);
            for (&ms, 0..) |*b, i| b.* = @truncate(i * 29 + 5);
            const micro: source.Micro = .{ .n = rows6, .k = cols256, .codes = &mc, .scales = &ms };
            for (0..2) |r| {
                const rcut: Cut = .{ .from = 3 * r, .to = 3 * r + 3 };
                var rc = try source.cutMicro(a, micro, rcut, .rows);
                defer rc.deinit(a);
                try std.testing.expectEqualSlices(u8, mc[rcut.from * cols256 ..][0 .. 3 * cols256], rc.codes);
                try std.testing.expectEqualSlices(u8, ms[rcut.from * 8 ..][0 .. 3 * 8], rc.scales);
                const ccut = try Cut.init(cols256, 2, r);
                var cc = try source.cutMicro(a, micro, ccut, .cols);
                defer cc.deinit(a);
                for (0..rows6) |row| {
                    try std.testing.expectEqualSlices(u8, mc[row * cols256 + ccut.from ..][0..128], cc.codes[row * 128 ..][0..128]);
                    try std.testing.expectEqualSlices(u8, ms[row * 8 + ccut.from / 32 ..][0..4], cc.scales[row * 4 ..][0..4]);
                }
            }
            try std.testing.expectError(error.UnexpectedTensor, source.cutMicro(a, micro, .{ .from = 16, .to = 80 }, .cols));
            try std.testing.expectError(error.UnexpectedTensor, source.cutMicro(a, micro, .{ .from = 0, .to = 32 }, .cols));

            var nc: [rows6 * (cols256 / 2)]u8 = undefined;
            var ns: [rows6 * (cols256 / 16)]u8 = undefined;
            for (&nc, 0..) |*b, i| b.* = @truncate(i * 17 + 9);
            for (&ns, 0..) |*b, i| b.* = @truncate(i * 23 + 1);
            const fp4: source.Nvfp4 = .{ .n = rows6, .k = cols256, .codes = &nc, .scales = &ns, .global_scale = 0.75 };
            for (0..2) |r| {
                const rcut: Cut = .{ .from = 3 * r, .to = 3 * r + 3 };
                var rc = try source.cutNvfp4(a, fp4, rcut, .rows);
                defer rc.deinit(a);
                try std.testing.expectEqual(fp4.global_scale, rc.global_scale);
                try std.testing.expectEqualSlices(u8, nc[rcut.from * 128 ..][0 .. 3 * 128], rc.codes);
                try std.testing.expectEqualSlices(u8, ns[rcut.from * 16 ..][0 .. 3 * 16], rc.scales);
                const ccut = try Cut.init(cols256, 2, r);
                var cc = try source.cutNvfp4(a, fp4, ccut, .cols);
                defer cc.deinit(a);
                try std.testing.expectEqual(fp4.global_scale, cc.global_scale);
                for (0..rows6) |row| {
                    try std.testing.expectEqualSlices(u8, nc[row * 128 + ccut.from / 2 ..][0..64], cc.codes[row * 64 ..][0..64]);
                    try std.testing.expectEqualSlices(u8, ns[row * 16 + ccut.from / 16 ..][0..8], cc.scales[row * 8 ..][0..8]);
                }
            }
            try std.testing.expectError(error.UnexpectedTensor, source.cutNvfp4(a, fp4, .{ .from = 8, .to = 72 }, .cols));
            try std.testing.expectError(error.UnexpectedTensor, source.cutNvfp4(a, fp4, .{ .from = 0, .to = 32 }, .cols));
        }

        test "stitchCutMicro and stitchCutNvfp4 slice ranged rows across parts and match whole-part bytes" {
            const a = std.testing.allocator;
            const parts = [_][]const u8{ ".a", ".b" };
            const ranges = [_]Ranges{
                Ranges.of(&.{ .{ .from = 0, .to = 1 }, .{ .from = 2, .to = 3 } }),
                Ranges.of(&.{.{ .from = 1, .to = 4 }}),
            };
            var mf: Fake = .{};
            var m_whole_a = try source.readMicro(a, &mf, "root.a");
            defer m_whole_a.deinit(a);
            var m_whole_b = try source.readMicro(a, &mf, "root.b");
            defer m_whole_b.deinit(a);
            var m_cut = try source.stitchCutMicro(a, &mf, "root", &parts, &ranges, 5, 64);
            defer m_cut.deinit(a);
            try std.testing.expectEqualSlices(u8, m_whole_a.codes[0..64], m_cut.codes[0..64]);
            try std.testing.expectEqualSlices(u8, m_whole_a.codes[2 * 64 ..][0..64], m_cut.codes[64..128]);
            try std.testing.expectEqualSlices(u8, m_whole_b.codes[64..][0 .. 3 * 64], m_cut.codes[128..][0 .. 3 * 64]);
            try std.testing.expectEqualSlices(u8, m_whole_a.scales[0..2], m_cut.scales[0..2]);
            try std.testing.expectEqualSlices(u8, m_whole_a.scales[4..6], m_cut.scales[2..4]);
            try std.testing.expectEqualSlices(u8, m_whole_b.scales[2..8], m_cut.scales[4..10]);

            var nf: FakeNvfp4 = .{};
            var n_whole_a = try source.readNvfp4(a, &nf, "root.a");
            defer n_whole_a.deinit(a);
            var n_whole_b = try source.readNvfp4(a, &nf, "root.b");
            defer n_whole_b.deinit(a);
            var n_cut = try source.stitchCutNvfp4(a, &nf, "root", &parts, &ranges, 5, 64);
            defer n_cut.deinit(a);
            try std.testing.expectEqual(@as(f32, 0.25), n_cut.global_scale);
            try std.testing.expectEqualSlices(u8, n_whole_a.codes[0..32], n_cut.codes[0..32]);
            try std.testing.expectEqualSlices(u8, n_whole_a.codes[2 * 32 ..][0..32], n_cut.codes[32..64]);
            try std.testing.expectEqualSlices(u8, n_whole_b.codes[32..][0 .. 3 * 32], n_cut.codes[64..][0 .. 3 * 32]);
            try std.testing.expectEqualSlices(u8, n_whole_a.scales[0..4], n_cut.scales[0..4]);
            try std.testing.expectEqualSlices(u8, n_whole_a.scales[8..12], n_cut.scales[4..8]);
            try std.testing.expectEqualSlices(u8, n_whole_b.scales[4..16], n_cut.scales[8..20]);
            var diff: FakeNvfp4 = .{ .gs_b = 0.5 };
            try std.testing.expectError(error.UnexpectedTensor, source.stitchCutNvfp4(a, &diff, "root", &parts, &ranges, 5, 64));
            // Per-part loaders retain distinct weight_scale_2 values (0.25 and 0.5) without recalibrating codes or scales.
            var raw_parts = try source.readNvfp4Parts(a, &diff, "root", &parts);
            defer raw_parts.deinit(a);
            try std.testing.expect(!raw_parts.same_scale and raw_parts.len == 2 and raw_parts.n == 8 and raw_parts.k == 64);
            try std.testing.expectEqual(@as(f32, 0.25), raw_parts.items[0].value.global_scale);
            try std.testing.expectEqual(@as(f32, 0.5), raw_parts.items[1].value.global_scale);
            try std.testing.expectEqualSlices(u8, n_whole_a.codes, raw_parts.items[0].value.codes);
            try std.testing.expectEqualSlices(u8, n_whole_a.scales, raw_parts.items[0].value.scales);
            try std.testing.expectEqualSlices(u8, n_whole_b.codes, raw_parts.items[1].value.codes);
            try std.testing.expectEqualSlices(u8, n_whole_b.scales, raw_parts.items[1].value.scales);
            var cut_parts = try source.cutNvfp4Parts(a, &diff, "root", &parts, &ranges, 5, 64);
            defer cut_parts.deinit(a);
            try std.testing.expect(!cut_parts.same_scale and cut_parts.len == 2 and cut_parts.n == 5);
            try std.testing.expectEqual(@as(usize, 3), cut_parts.items[0].whole_n);
            try std.testing.expectEqual(@as(usize, 5), cut_parts.items[1].whole_n);
            try std.testing.expectEqual(@as(f32, 0.25), cut_parts.items[0].value.global_scale);
            try std.testing.expectEqual(@as(f32, 0.5), cut_parts.items[1].value.global_scale);
            try std.testing.expectEqualSlices(u8, n_whole_a.codes[0..32], cut_parts.items[0].value.codes[0..32]);
            try std.testing.expectEqualSlices(u8, n_whole_a.codes[64..96], cut_parts.items[0].value.codes[32..64]);
            try std.testing.expectEqualSlices(u8, n_whole_b.codes[32..128], cut_parts.items[1].value.codes);
            try std.testing.expectEqualSlices(u8, n_whole_b.scales[4..16], cut_parts.items[1].value.scales);
        }

        const DequantStore = struct {
            mode: enum { mxfp8, nvfp4 },
            codes: []const u8,
            scales: []const u8,
            gs: f32 = 1.0,
            gs_buf: [4]u8 = undefined,
            n: usize,
            k: usize,

            pub fn tensor(self: *DequantStore, name: []const u8) !Tensor {
                if (std.mem.endsWith(u8, name, ".weight_scale_2")) {
                    std.mem.writeInt(u32, &self.gs_buf, @bitCast(self.gs), .little);
                    return .{ .dtype = .f32, .rank = 0, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = &self.gs_buf };
                }
                if (std.mem.endsWith(u8, name, ".weight_scale")) {
                    return switch (self.mode) {
                        .mxfp8 => .{ .dtype = .u8, .rank = 2, .shape = .{ self.n, self.k / 32, 1, 1, 1 }, .bytes = self.scales },
                        .nvfp4 => .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ self.n, self.k / 16, 1, 1, 1 }, .bytes = self.scales },
                    };
                }
                if (std.mem.endsWith(u8, name, ".weight")) {
                    return switch (self.mode) {
                        .mxfp8 => .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ self.n, self.k, 1, 1, 1 }, .bytes = self.codes },
                        .nvfp4 => .{ .dtype = .u8, .rank = 2, .shape = .{ self.n, self.k / 2, 1, 1, 1 }, .bytes = self.codes },
                    };
                }
                return error.MissingTensor;
            }
        };

        fn isBf16Nan(bits: u16) bool {
            return (bits & 0x7FFF) > 0x7F80;
        }

        test "dequantRowsBf16 decodes known MXFP8 and NVFP4 bytes, preserves NaNs and matches nvfp4_rows rounding" {
            const a = std.testing.allocator;
            // MXFP8: 2 rows x 64 cols (2 UE8M0 scale groups per row)
            var m_codes: [2 * 64]u8 = @splat(0x38); // E4M3 1.0
            m_codes[1] = 0xC0; // -2.0
            m_codes[2] = 0x01; // subnormal 2^-9
            m_codes[3] = 0x7E; // 448.0
            m_codes[4] = 0x7F; // +NaN
            m_codes[5] = 0xFF; // -NaN
            m_codes[64] = 0x40; // row 1 col 0: 2.0
            const m_scales = [_]u8{ 127, 128, 0, 255 }; // 1.0, 2.0; row 1: 2^-127, NaN
            var ms: DequantStore = .{ .mode = .mxfp8, .codes = &m_codes, .scales = &m_scales, .n = 2, .k = 64 };
            const m_all = try source.dequantRowsBf16(a, &ms, "p", 2, 64, null);
            defer a.free(m_all);
            try std.testing.expectEqual(@as(u16, 0x3F80), m_all[0]); // 1.0 * 1.0
            try std.testing.expectEqual(@as(u16, 0xC000), m_all[1]); // -2.0 * 1.0
            try std.testing.expectEqual(@as(u16, 0x3B00), m_all[2]); // 2^-9 * 1.0
            try std.testing.expectEqual(@as(u16, 0x43E0), m_all[3]); // 448.0 * 1.0
            try std.testing.expect(isBf16Nan(m_all[4]) and isBf16Nan(m_all[5])); // E4M3 NaNs preserved
            try std.testing.expectEqual(@as(u16, 0x4000), m_all[32]); // 1.0 * 2.0 (group 1)
            try std.testing.expectEqual(@as(u16, 0x0080), m_all[64]); // 2.0 * 2^-127 = 2^-126
            try std.testing.expect(isBf16Nan(m_all[96])); // UE8M0 255 NaN preserved
            const m_sel = try source.dequantRowsBf16(a, &ms, "p", 2, 64, &.{ 1, 0 });
            defer a.free(m_sel);
            try std.testing.expectEqualSlices(u16, m_all[64..128], m_sel[0..64]);
            try std.testing.expectEqualSlices(u16, m_all[0..64], m_sel[64..128]);
            try std.testing.expectError(error.UnexpectedTensor, source.dequantRowsBf16(a, &ms, "p", 2, 64, &.{2}));

            // NVFP4: 2 rows x 64 cols (4 E4M3 scale groups per row)
            var n_codes: [2 * 32]u8 = @splat(0x00);
            n_codes[0] = 0xA3; // lo=1.5, hi=-1.0
            n_codes[1] = 0xF7; // lo=6.0, hi=-6.0
            n_codes[32] = 0x03; // row 1 col 0: lo=1.5 (rounding-order vector)
            const n_scales = [_]u8{ 0x38, 0x7F, 0x38, 0x38, 0x05, 0x38, 0x38, 0x38 };
            var ns: DequantStore = .{ .mode = .nvfp4, .codes = &n_codes, .scales = &n_scales, .gs = 0.5, .n = 2, .k = 64 };
            const n_all = try source.dequantRowsBf16(a, &ns, "p", 2, 64, null);
            defer a.free(n_all);
            try std.testing.expectEqual(@as(u16, 0x3F40), n_all[0]); // 1.5 * 1.0 * 0.5 = 0.75
            try std.testing.expectEqual(@as(u16, 0xBF00), n_all[1]); // -1.0 * 1.0 * 0.5 = -0.5
            try std.testing.expectEqual(@as(u16, 0x4040), n_all[2]); // 6.0 * 1.0 * 0.5 = 3.0
            try std.testing.expectEqual(@as(u16, 0xC040), n_all[3]); // -6.0 * 1.0 * 0.5 = -3.0
            try std.testing.expect(isBf16Nan(n_all[16])); // E4M3 group scale 0x7F NaN preserved
            // Exact rounding order matching core/nvfp4_rows.zig: (1.5 * e4m3(0x05)) * 0x42891112 -> 0x3F81
            ns.gs = @bitCast(@as(u32, 0x4289_1112));
            const n_round = try source.dequantRowsBf16(a, &ns, "p", 2, 64, &.{1});
            defer a.free(n_round);
            try std.testing.expectEqual(@as(u16, 0x3F81), n_round[0]);
        }
    };
}
