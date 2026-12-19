//! Reusable chunked GPU EXL3 -> BF16 row-slice dequantization for load-time weight conversions.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const exl3 = @import("exl3_projection.zig");

const DequantArgs = extern struct {
    k: u32,
    n: u32,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    row_start: u32,
    row_count: u32,
    out_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

/// Exact byte size required for a BF16 [row_count, out_stride] destination slice.
pub fn rowsBf16Bytes(row_count: usize, out_stride: usize) !usize {
    if (row_count == 0 or out_stride == 0) return error.InvalidExl3Rows;
    return std.math.mul(usize, try std.math.mul(usize, row_count, out_stride), 2);
}

pub const Pipelines = struct {
    dequant_rows_bf16: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, ks.core_exl3_dequant);
    }

    pub fn loadSource(device: mtl.Device, source: []const u8) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, "tf_exl3_dequant_rows_bf16", false);
        errdefer pipe.deinit();
        if (pipe.simdWidth() != 32 or pipe.maxThreads() < 128) return error.UnsupportedExl3Simd;
        return .{ .dequant_rows_bf16 = pipe };
    }

    pub fn deinit(self: *Pipelines) void {
        self.dequant_rows_bf16.deinit();
    }

    /// Dequantizes output rows [row_start..row_start+row_count) into row-major BF16 out[row_count, out_stride].
    pub fn encodeRowsBf16(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        out: exl3.View,
        row_start: usize,
        row_count: usize,
        out_stride: usize,
    ) !void {
        const storage_bytes = try m.storageBytes();
        const su_bytes = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
        const sv_bytes = m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1);
        try exl3.check(m.trellis, storage_bytes, 2);
        try exl3.check(m.suh, su_bytes, 2);
        try exl3.check(m.svh, sv_bytes, 2);
        if (row_count == 0 or row_start > m.n or row_count > m.n - row_start) return error.InvalidExl3Rows;
        if (out_stride < m.k) return error.InvalidExl3Stride;
        const out_end = try std.math.add(usize, try std.math.mul(usize, row_count - 1, out_stride), m.k);
        const out_bytes = try std.math.mul(usize, out_end, 2);
        try exl3.check(out, out_bytes, 2);
        try exl3.disjoint(m.trellis, storage_bytes, out, out_bytes);
        try exl3.disjoint(m.suh, su_bytes, out, out_bytes);
        try exl3.disjoint(m.svh, sv_bytes, out, out_bytes);

        const nb_start = row_start / 128;
        const nb_end = (row_start + row_count + 127) / 128;
        const args = DequantArgs{
            .k = @intCast(m.k),
            .n = @intCast(m.n),
            .halves = m.width.halves,
            .codebook = @intCast(@backingInt(m.codebook)),
            .su_signs = @intFromBool(m.suh_format == .packed_signs),
            .sv_signs = @intFromBool(m.svh_format == .packed_signs),
            .row_start = @intCast(row_start),
            .row_count = @intCast(row_count),
            .out_stride = out_stride,
            .tile_k_stride = try m.kStride(),
            .tile_n_stride = m.nStride(),
        };
        e.setPipeline(self.dequant_rows_bf16);
        exl3.bind(e, m.trellis, 0);
        exl3.bind(e, m.suh, 1);
        exl3.bind(e, m.svh, 2);
        exl3.bind(e, out, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(m.k / 128, nb_end - nb_start, 1), mtl.Size.of(128, 1, 1));
    }
};

test "DequantArgs layout and rowsBf16Bytes validation" {
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(DequantArgs));
    try std.testing.expectEqual(@as(usize, 65536), try rowsBf16Bytes(256, 128));
    try std.testing.expectError(error.InvalidExl3Rows, rowsBf16Bytes(0, 128));
    try std.testing.expectError(error.InvalidExl3Rows, rowsBf16Bytes(16, 0));
    try std.testing.expectError(error.Overflow, rowsBf16Bytes(std.math.maxInt(usize), 2));
}
