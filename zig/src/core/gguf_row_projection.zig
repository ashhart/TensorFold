//! GGUF affine row projections on Metal: compact bit streams with FP32 scales and biases, group 16 or 32.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

/// Output columns a simdgroup and simdgroups a threadgroup (the kernel's RPS and SG).
pub const columns = 4;
pub const groups = 2;
pub const threads = 32 * groups;

/// The code widths the kernels unpack.
pub const bit_widths = [_]u8{ 2, 3, 4, 5, 6, 8 };

/// The GGUF block layout and independent reference the device check reads from this one module.
pub const affine = @import("gguf_repack.zig");
pub const TensorKind = @import("gguf_tensor.zig").Kind;
pub const ref = @import("gguf_repack_ref.zig");

/// Matrix [n, k] as core/gguf_repack stores it: words [n][k*bits/32], FP32 scales, biases [n][k/group].
pub const Weights = struct {
    w: mtl.Buffer,
    w_off: usize = 0,
    scales: mtl.Buffer,
    s_off: usize = 0,
    biases: mtl.Buffer,
    b_off: usize = 0,
    n: usize,
    k: usize,
    group: usize,
    bits: u8,

    pub fn validate(x: Weights) !void {
        if (std.mem.indexOfScalar(u8, &bit_widths, x.bits) == null) return error.UnsupportedRowBits;
        if (x.n == 0 or x.n % (columns * groups) != 0 or x.n > std.math.maxInt(i32)) return error.UnsupportedRowShape;
        if (x.k == 0 or x.k % 16 != 0 or x.k > std.math.maxInt(i32)) return error.UnsupportedRowShape;
        if (x.group < 16 or x.group % 16 != 0 or x.k % x.group != 0 or 512 % x.group != 0) return error.UnsupportedRowShape;
        if ((x.k * x.bits) % 32 != 0) return error.UnsupportedRowShape;
        if (x.w_off % 4 != 0 or x.s_off % 4 != 0 or x.b_off % 4 != 0) return error.UnsupportedRowAlignment;
    }
};

/// The affine format a GGUF tensor kind repacks to, checked against its block width in elements.
pub fn formatForKind(kind: @import("gguf_tensor.zig").Kind, k: usize) !@import("gguf_repack.zig").Format {
    const f = try @import("gguf_repack.zig").format(kind);
    const block = kind.block();
    if (k == 0 or k % block.values != 0) return error.InvalidBlockShape;
    return .{ .bits = f.bits, .group = f.group };
}

pub const Pipelines = struct {
    plain: [bit_widths.len]mtl.Pipeline,
    strided: [bit_widths.len]mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.core_gguf_row_projection, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        inline for (bit_widths, 0..) |bits, i| {
            p.plain[i] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_gguf_row_projection_q{d}", .{bits}), false);
            p.strided[i] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_gguf_row_projection_strided_q{d}", .{bits}), false);
        }
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.plain) |x| x.deinit();
        for (p.strided) |x| x.deinit();
    }
};

/// Dispatch: pipeline, dims (K, N, GS, rows, LD), grid; buffers x, W, S, B, dims, out 0-5.
pub const Call = struct { pipeline: mtl.Pipeline, dims: [5]i32, groups: usize, threads: usize = 32 * groups };

/// y[rows, n] = x[rows, k] W^T, x and y bf16 rows, W packed by core/gguf_repack.
pub fn call(p: *const Pipelines, w: Weights, rows: usize) !Call {
    try w.validate();
    if (rows == 0 or rows > std.math.maxInt(i32)) return error.NoRows;
    const i = std.mem.indexOfScalar(u8, &bit_widths, w.bits).?;
    return .{ .pipeline = p.plain[i], .dims = .{ @intCast(w.k), @intCast(w.n), @intCast(w.group), @intCast(rows), @intCast(w.n) }, .groups = w.n / (columns * groups) };
}

/// `call` with output row m at y + m * `stride` values.
pub fn callStrided(p: *const Pipelines, w: Weights, rows: usize, stride: usize) !Call {
    try w.validate();
    if (rows == 0 or rows > std.math.maxInt(i32)) return error.NoRows;
    if (stride < w.n or stride > std.math.maxInt(i32)) return error.UnsupportedRowStride;
    const i = std.mem.indexOfScalar(u8, &bit_widths, w.bits).?;
    return .{ .pipeline = p.strided[i], .dims = .{ @intCast(w.k), @intCast(w.n), @intCast(w.group), @intCast(rows), @intCast(stride) }, .groups = w.n / (columns * groups) };
}

/// Encode one launch binding x, W, S, B, dims and out to buffers 0-5.
pub fn encode(e: mtl.ComputeEncoder, c: Call, w: Weights, x: mtl.Buffer, x_off: usize, out: mtl.Buffer, out_off: usize) void {
    e.setPipeline(c.pipeline);
    e.setBuffer(x, x_off, 0);
    e.setBuffer(w.w, w.w_off, 1);
    e.setBuffer(w.scales, w.s_off, 2);
    e.setBuffer(w.biases, w.b_off, 3);
    e.setValue(c.dims, 4);
    e.setBuffer(out, out_off, 5);
    e.dispatchGroups(mtl.Size.of(c.groups, 1, 1), mtl.Size.of(c.threads, 1, 1));
}

test "GGUF row projection serves all ten plain formats at their own widths and groups" {
    const Kind = @import("gguf_tensor.zig").Kind;
    const cases = [_]struct { Kind, usize, u8 }{
        .{ .q6_k, 16, 6 }, .{ .q3_k, 16, 3 }, .{ .q2_k, 16, 2 },
        .{ .q4_k, 32, 4 }, .{ .q5_k, 32, 5 }, .{ .q8_0, 32, 8 },
        .{ .q4_0, 32, 4 }, .{ .q4_1, 32, 4 }, .{ .q5_0, 32, 5 },
        .{ .q5_1, 32, 5 },
    };
    for (cases) |item| {
        const f = try formatForKind(item[0], 768);
        try std.testing.expectEqual(item[1], f.group);
        try std.testing.expectEqual(item[2], f.bits);
        try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 64, .k = 768, .group = f.group, .bits = f.bits }).validate();
    }
    try std.testing.expectError(error.InvalidBlockShape, formatForKind(.q6_k, 128));
    try std.testing.expectError(error.InvalidBlockShape, formatForKind(.q6_k, 0));
    try std.testing.expectError(error.UnsupportedRepackType, formatForKind(.f32, 768));
    try std.testing.expectError(error.UnsupportedRepackType, formatForKind(.q8_k, 768));
}

test "GGUF row projection refuses unsupported widths, shapes, groups, words and alignments" {
    const base = Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 64, .k = 256, .group = 32, .bits = 4 };
    try base.validate();
    try std.testing.expectError(error.UnsupportedRowBits, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 64, .k = 256, .group = 32, .bits = 7 }).validate());
    try std.testing.expectError(error.UnsupportedRowShape, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 12, .k = 256, .group = 32, .bits = 4 }).validate());
    try std.testing.expectError(error.UnsupportedRowShape, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 64, .k = 256, .group = 24, .bits = 4 }).validate());
    for ([_]u8{ 3, 5 }) |bits| {
        try std.testing.expectError(error.UnsupportedRowShape, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 64, .k = 48, .group = 16, .bits = bits }).validate());
    }
    try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 64, .k = 48, .group = 16, .bits = 6 }).validate();
    try std.testing.expectError(error.UnsupportedRowAlignment, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .w_off = 2, .n = 64, .k = 256, .group = 32, .bits = 4 }).validate());
    try std.testing.expectError(error.UnsupportedRowAlignment, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .s_off = 2, .n = 64, .k = 256, .group = 32, .bits = 4 }).validate());
    try std.testing.expectError(error.UnsupportedRowAlignment, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .b_off = 2, .n = 64, .k = 256, .group = 32, .bits = 4 }).validate());
    const p: Pipelines = undefined;
    try std.testing.expectError(error.NoRows, call(&p, base, 0));
    try std.testing.expectError(error.NoRows, callStrided(&p, base, 0, 64));
    try std.testing.expectError(error.UnsupportedRowStride, callStrided(&p, base, 2, 63));
    try std.testing.expectError(error.UnsupportedRowStride, callStrided(&p, base, 2, @as(usize, std.math.maxInt(i32)) + 1));
}
