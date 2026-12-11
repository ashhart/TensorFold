//! Device qualification inputs and an independent ordered lane reference for all v4 books at Qwen4 input widths.
const std = @import("std");
const ex = struct {
    pub const codec = @import("exlr8_codec.zig");
    pub const job = @import("exlr8_job.zig");
};
const T = ex.codec.Trellis;
pub const DenseCase = struct { format: @import("exlr8_dense.zig").Format, group: u8 = 32, input: bool = false, native_mxfp4: bool = false };
pub const dense_cases = [_]DenseCase{
    .{ .format = .int8, .group = 16 },                .{ .format = .int8, .group = 32 },
    .{ .format = .int8, .group = 64 },                .{ .format = .int8, .group = 128 },
    .{ .format = .int8, .group = 16, .input = true }, .{ .format = .int8, .group = 32, .input = true },
    .{ .format = .int8, .group = 64, .input = true }, .{ .format = .int8, .group = 128, .input = true },
    .{ .format = .fp8_b32 },                          .{ .format = .fp8_b32, .input = true },
    .{ .format = .bf16, .native_mxfp4 = true },       .{ .format = .row_trellis },
    .{ .format = .mxfp8 },
};
pub const Data = struct {
    a: std.mem.Allocator,
    t: T,
    blocks: usize,
    bytes: []u8,
    bases: []u64,
    scales: []f16,
    x: []f32,
    values: []f32,
    dense_job: ?ex.job.DenseJob = null,
    pub fn init(a: std.mem.Allocator, t: T, blocks: usize) !Data {
        const bytes = try a.alloc(u8, blocks * 64 * t.tileBytes());
        errdefer a.free(bytes);
        const bases = try a.alloc(u64, blocks);
        errdefer a.free(bases);
        const scales = try a.alloc(f16, blocks);
        errdefer a.free(scales);
        const x = try a.alloc(f32, 32 * blocks * 128);
        errdefer a.free(x);
        for (bytes, 0..) |*v, i| v.* = @truncate(37 * i + 11 + i / t.tileBytes());
        for (bases, scales, 0..) |*base, *scale, i| {
            base.* = i * 64 * t.tileBytes();
            scale.* = 0.25 + @as(f16, @floatFromInt(i % 5)) * 0.125;
        }
        for (x, 0..) |*v, i| v.* = @as(f32, if (i & 1 == 0) 1 else -1) / @as(f32, @floatFromInt(i % 37 + 3));
        const values = try a.alloc(f32, blocks * 16384);
        errdefer a.free(values);
        for (0..blocks) |b| for (0..64) |tile| {
            try t.decode(bytes[(b * 64 + tile) * t.tileBytes() ..][0..t.tileBytes()], values[b * 16384 + tile / 8 * 16 * 128 + tile % 8 * 16 ..], 128);
        };
        return .{ .a = a, .t = t, .blocks = blocks, .bytes = bytes, .bases = bases, .scales = scales, .x = x, .values = values };
    }
    pub fn initDense(a: std.mem.Allocator, t: T, blocks: usize, kind: DenseCase) !Data {
        var result = try init(a, t, blocks);
        errdefer result.deinit();
        const dense = @import("exlr8_dense.zig");
        const ins = blocks * 128;
        if (kind.native_mxfp4) {
            const bytes = try a.alloc(u8, 68 * ins);
            defer a.free(bytes);
            const code_bytes = 64 * ins;
            for (bytes[0..code_bytes], 0..) |*v, i| v.* = @truncate(17 * i + 3);
            for (bytes[code_bytes..], 0..) |*v, i| v.* = @intCast(125 + i % 5);
            const n: @import("exlr8_native.zig").Native = .{ .store = .mxfp4, .hidden = ins, .down = false, .bytes = bytes, .checksum = @import("xxhash64.zig").hash(0, bytes) };
            var p = @import("exlr8_pack.zig").Pack.init(a);
            defer p.deinit();
            const linear = try p.native(n);
            const values = try a.alloc(f32, 128 * ins);
            defer a.free(values);
            try n.decode(values);
            const raw = try a.dupe(u8, p.bytes.items);
            a.free(result.bytes);
            result.bytes = raw;
            result.dense_job = p.dense_jobs.items[linear.job];
            @memset(result.scales, 1);
            for (0..ins) |i| {
                for (0..128) |o| result.values[i / 128 * 16384 + i % 128 * 128 + o] = values[o * ins + i];
            }
            return result;
        }
        const codes = try a.alloc(u8, if (kind.format == .row_trellis) 128 * ins / 256 * t.tileBytes() else 128 * ins);
        defer a.free(codes);
        for (codes, 0..) |*v, i| v.* = if (kind.format == .int8) @bitCast(@as(i8, @intCast(@as(i16, @intCast(i % 255)) - 127))) else @truncate(37 * i + 11);
        var m: dense.Matrix = .{ .record = .{ .format = kind.format, .out = 128, .in = ins, .k = 0, .side = if (kind.input) .input else .output, .channels = 128, .rotation = 0, .solve = 0, .group = kind.group }, .book = t.book, .checksum = null, .data = undefined };
        var scales: []u8 = &.{};
        defer a.free(scales);
        if (kind.format == .int8) {
            scales = try a.alloc(u8, 128 * ins / kind.group * 2);
            for (0..scales.len / 2) |i| std.mem.writeInt(u16, scales[2 * i ..][0..2], @bitCast(@as(f16, 0.03125) * @as(f16, @floatFromInt(i % 7 + 1))), .little);
            m.data[0] = tensor(.i8, if (kind.input) &.{ blocks, 128, 128 } else &.{ 128, ins }, codes);
            m.data[1] = tensor(.f16, if (kind.input) &.{ blocks, 128, 128 / @as(usize, kind.group) } else &.{ 128, ins / @as(usize, kind.group) }, scales);
        } else if (kind.format == .fp8_b32 or kind.format == .mxfp8) {
            for (codes, 0..) |*v, i| v.* = @intCast(i % 120);
            scales = try a.alloc(u8, (if (kind.format == .mxfp8) @as(usize, 128) else 4) * ins / 32);
            for (scales, 0..) |*v, i| v.* = @intCast(125 + i % 5);
            if (kind.format == .mxfp8) {
                scales[0] = 0;
                scales[1] = 1;
                scales[2] = 2;
            }
            m.data[0] = tensor(.u8, if (kind.input) &.{ blocks, 128, 128 } else &.{ 128, ins }, codes);
            m.data[1] = tensor(.u8, if (kind.format == .mxfp8) &.{ 128, ins / 32 } else if (kind.input) &.{ blocks, 4, 4 } else &.{ 4, ins / 32 }, scales);
        } else if (kind.format == .row_trellis) {
            m.record.halves = t.halves;
            m.record.channels = 1;
            scales = try a.alloc(u8, (ins + 128) * 2);
            for (0..scales.len / 2) |i| std.mem.writeInt(u16, scales[2 * i ..][0..2], 0x3c00, .little);
            m.data = .{ tensor(.u8, &.{ 128, ins / 256 * t.tileBytes() }, codes), tensor(.f16, &.{ins}, scales[0 .. ins * 2]), tensor(.f16, &.{128}, scales[ins * 2 ..]) };
        } else return error.UnsupportedExlr8ContractFormat;
        try m.check();
        var p = @import("exlr8_pack.zig").Pack.init(a);
        defer p.deinit();
        const linear = try p.linear(m, .{ 0, 128 }, .{ 0, ins });
        const weights = try a.alloc(f32, ins * 128);
        defer a.free(weights);
        try m.rows(0, 128, weights);
        const packed_bytes = try a.dupe(u8, p.bytes.items);
        a.free(result.bytes);
        result.bytes = packed_bytes;
        result.dense_job = p.dense_jobs.items[linear.rows.job];
        @memset(result.scales, 1);
        for (0..ins) |i| {
            for (0..128) |o| result.values[i / 128 * 16384 + i % 128 * 128 + o] = weights[o * ins + i];
        }
        return result;
    }
    fn tensor(dtype: @import("safetensors.zig").DType, shape: []const usize, bytes: []const u8) @import("safetensors.zig").Tensor {
        var value: @import("safetensors.zig").Tensor = .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = @splat(1), .bytes = bytes };
        @memcpy(value.shape[0..shape.len], shape);
        return value;
    }
    pub fn deinit(d: Data) void {
        d.a.free(d.bytes);
        d.a.free(d.bases);
        d.a.free(d.scales);
        d.a.free(d.x);
        d.a.free(d.values);
    }
    pub fn job(d: Data) ex.job.Job {
        return .{ .k = d.t.gpuTag(), .blocks = @intCast(d.blocks), .base = 0, .in_scale = 0, .raw = 1 };
    }
    pub fn reference(d: Data, rows: usize, out: []f32) !void {
        if (out.len != rows * 128) return error.InvalidReferenceRows;
        if (d.dense_job != null) {
            for (0..rows) |row| for (0..128) |col| {
                var lanes: [32]f32 = @splat(0);
                for (0..d.blocks) |ib| for (0..32) |lane| for (0..4) |n| {
                    const i = ib * 128 + 4 * lane + n;
                    lanes[lane] = @mulAdd(f32, d.values[ib * 16384 + (4 * lane + n) * 128 + col], d.x[row * d.blocks * 128 + i], lanes[lane]);
                };
                var step: usize = 16;
                while (step != 0) : (step /= 2) {
                    const old = lanes;
                    for (0..32) |lane| lanes[lane] = old[lane] + old[lane ^ step];
                }
                out[row * 128 + col] = lanes[0];
            };
            return;
        }
        for (0..rows) |row| for (0..128) |col| {
            var total: [4]f32 = @splat(0);
            for (0..d.blocks) |ib| {
                var part: [4]f32 = @splat(0);
                for (0..8) |r| for (0..4) |q| {
                    for (0..4) |n| {
                        const w = d.values[ib * 16384 + (r * 16 + 2 * q + n % 2 + 8 * (n / 2)) * 128 + col];
                        const i = row * d.blocks * 128 + ib * 128 + r * 16 + 2 * q + n % 2 + 8 * (n / 2);
                        part[q] = @mulAdd(f32, w, d.x[i], part[q]);
                    }
                };
                for (0..4) |q| total[q] = @mulAdd(f32, @as(f32, d.scales[ib]), part[q], total[q]);
            }
            out[row * 128 + col] = (total[0] + total[1]) + (total[2] + total[3]);
        };
    }
};

/// A backend supplies guarded buffers and real launches; every contract hook retains those actual device bindings.
pub fn Context(comptime contract: type, comptime Backend: type) type {
    return struct {
        const Self = @This();
        const c = contract.spec;
        const g = contract.gates;
        const vtable = g.hooks(Self);
        const served16 = [_]c.Shape{ .{ .rows = 16, .n = 128, .k = 2048 }, .{ .rows = 4, .n = 128, .k = 512 }, .{ .rows = 1, .n = 128, .k = 6144 }, .{ .rows = 1, .n = 128, .k = 8192 } };
        const served32 = [_]c.Shape{ .{ .rows = 32, .n = 128, .k = 2048 }, .{ .rows = 4, .n = 128, .k = 512 }, .{ .rows = 32, .n = 128, .k = 6144 }, .{ .rows = 32, .n = 128, .k = 8192 } };
        rig: Backend,
        t: T,
        name: []const u8,
        data: ?Data = null,
        shape: c.Shape = undefined,
        control: ?c.Gate = null,
        dense: ?DenseCase = null,
        max_rows: usize = 16,
        calls: usize = 0,
        baseline: []f32 = &.{},
        pub fn kernel(self: *Self) g.Kernel {
            return .{ .spec = .{ .name = self.name, .accum = .f32, .depth = if (self.dense == null) trellisDepth else denseDepth, .ops = 2, .out = .f32, .replaces = "EXLR8 ordered FP32 lane reference", .served = if (self.max_rows == 32) &served32 else &served16, .tiles = .{ .{ .size = if (self.max_rows == 32) 32 else 4 }, .{}, if (self.dense != null and self.dense.?.format == .row_trellis) c.Tile{ .size = 256, .step = 256, .min = 256 } else c.Tile{ .size = 128, .step = 128, .min = 128 } }, .sums = .{ .f16 = 4, .bf16 = 4, .exact = false, .why = "sixteen finite terms keep every FP32 simulation inside the live lane depth bound" } }, .ctx = self, .vt = &vtable, .control = self.control };
        }
        fn trellisDepth(shape: c.Shape) usize {
            return shape.k / 128 + 34;
        }
        fn denseDepth(shape: c.Shape) usize {
            return shape.k / 32 + 5;
        }
        pub fn prepare(self: *Self, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > self.max_rows or shape.n != 128 or shape.k == 0 or shape.k > 8192 or shape.k % 128 != 0) return false;
            self.rig.reset();
            if (self.data) |d| d.deinit();
            self.data = null;
            self.data = if (self.dense) |kind| try Data.initDense(self.rig.a, self.t, shape.k / 128, kind) else try Data.init(self.rig.a, self.t, shape.k / 128);
            self.shape = shape;
            self.calls = 0;
            const d = &self.data.?;
            var random = std.Random.DefaultPrng.init(seed);
            for (d.x) |*v| v.* = if (fill == .stress) 0 else random.random().float(f32) * 2 - 1;
            if (fill == .stress) {
                // Sixteen finite terms need at most 48 product/sum roundings, below either live lane depth.
                for (0..32) |row| for (0..16) |j| {
                    const segment = shape.k / 16;
                    const i = j * segment + (37 * j + 11) % segment;
                    d.x[row * shape.k + i] = 0x1p26 * (1 + @as(f32, @floatFromInt(j)) * 0.037139);
                };
            }
            if (fill == .nonfinite) {
                d.x[0] = std.math.nan(f32);
                d.x[1] = std.math.inf(f32);
                d.x[2] = -std.math.inf(f32);
            }
            try self.rig.prepare(d.*, shape.rows, self.control);
            return true;
        }
        pub fn run(self: *Self) !void {
            try self.rig.run(self.shape.rows, self.control, self.calls);
            self.calls += 1;
        }
        pub fn count(self: *Self) usize {
            return self.shape.rows * 128;
        }
        pub fn reference(self: *Self, want: []f64, mag: []f64) !void {
            const d = self.data.?;
            for (0..self.shape.rows) |row| for (0..128) |col| {
                var sum: f64 = 0;
                var magnitude: f64 = 0;
                for (0..self.shape.k) |i| {
                    const term = @as(f64, d.values[i / 128 * 16384 + i % 128 * 128 + col]) *
                        @as(f64, d.x[row * self.shape.k + i]) * @as(f64, d.scales[i / 128]);
                    sum += term;
                    magnitude += @abs(term);
                }
                want[row * 128 + col] = sum;
                mag[row * 128 + col] = magnitude;
            };
        }
        pub fn replaced(self: *Self) ![]const u8 {
            self.rig.a.free(self.baseline);
            self.baseline = try self.rig.a.alloc(f32, self.count());
            try self.data.?.reference(self.shape.rows, self.baseline);
            return std.mem.sliceAsBytes(self.baseline);
        }
        pub fn simulate(self: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            const d = self.data.?;
            const terms = try self.rig.a.alloc(f64, self.shape.k);
            defer self.rig.a.free(terms);
            for (0..self.shape.rows) |row| for (0..128) |col| {
                for (terms, 0..) |*v, i| v.* = @as(f64, d.values[i / 128 * 16384 + i % 128 * 128 + col]) *
                    @as(f64, d.x[row * self.shape.k + i]) * @as(f64, d.scales[i / 128]);
                out[row * 128 + col] = contract.rows.sumIn(acc, order, terms);
            };
        }
        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            if (self.data) |d| d.deinit();
            self.rig.a.free(self.baseline);
            self.baseline = &.{};
        }
    };
}
