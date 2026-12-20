//! Opt-in dense Metal 4 NAX INT8 (W*A8) EXL3 prefill pipelines over K-contiguous `exl3_nax` repacked slabs.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const exl3 = @import("exl3_projection.zig");
const nax = @import("exl3_nax.zig");

pub const FastKind = nax.FastKind;

/// Recommended minimum prefill row count where INT8 NAX outperforms FP16 NAX.
pub const min_rows: usize = 64;
/// Upper K bound guaranteeing |sum(x_i8 * w_i8)| <= 127 * 128 * K < INT32_MAX even under adversarial stress inputs.
pub const max_k: usize = 131_072;
/// Target SLC-resident W8 chunk budget (32 MiB) so transient decoded weights stay in Apple Silicon cache.
pub const slc_w8_target_bytes: usize = 32 << 20;

/// Uniform INT8 weight scale for `mul1` (4 * fp16(0x1EEE)) and `mcg` (1/32).
pub const w_scale_mul1: f32 = 0.027069091796875;
pub const w_scale_mcg: f32 = 0.03125;

pub fn wScale(codebook: exl3.format.Codebook) !f32 {
    return switch (codebook) {
        .mul1 => w_scale_mul1,
        .mcg => w_scale_mcg,
        .inst3 => error.UnsupportedExl3Width,
    };
}

const QuantArgs = extern struct {
    rows: u32,
    k: u32,
    su_signs: u32,
    has_input_ids: u32,
    x_stride: u64,
};

const DecodeArgs = extern struct {
    k: u32,
    n_start: u32,
    n_count: u32,
    pad0: u32 = 0,
};

const MatmulArgs = extern struct {
    rows: u32,
    k: u32,
    n_start: u32,
    n_count: u32,
    sv_signs: u32,
    has_bias: u32,
    output_f32: u32,
    has_output_ids: u32,
    w_scale: f32,
    pad0: u32 = 0,
    y_stride: u64,
};

fn validateK(k: usize) !void {
    if (k == 0 or k % 128 != 0 or k > max_k) return error.UnsupportedExl3Shape;
}

fn validateN(n: usize) !void {
    if (n == 0 or n % 128 != 0 or n > std.math.maxInt(u32)) return error.UnsupportedExl3Shape;
}

fn validateRows(rows: usize) !void {
    if (rows == 0 or rows > std.math.maxInt(u32) - 63) return error.InvalidExl3Rows;
}

/// Byte offset of FP32 row scales `XS[rows]` inside the packed `quant` buffer (`XQ[rows, k]` followed by `XS[rows]`).
pub fn quantScalesOffset(k: usize, rows: usize) !usize {
    try validateK(k);
    try validateRows(rows);
    const xq_raw = try std.math.mul(usize, rows, k);
    return std.mem.alignForward(usize, xq_raw, 16);
}

/// Exact byte size of packed INT8 activations + FP32 row scales (`XQ[rows, k]` + `XS[rows]`, 16-byte aligned).
pub fn quantBytes(k: usize, rows: usize) !usize {
    const scales_off = try quantScalesOffset(k, rows);
    const xs_bytes = std.mem.alignForward(usize, try std.math.mul(usize, rows, 4), 16);
    return std.math.add(usize, scales_off, xs_bytes);
}

/// Minimum transient W8 scratch bytes for one 128-column N-chunk (`128 * K`).
pub fn minW8Bytes(k: usize) !usize {
    try validateK(k);
    return std.math.mul(usize, 128, k);
}

/// Number of N columns decoded per chunk given `cap_bytes` of transient W8 scratch (multiple of 128, capped at SLC).
pub fn chunkCols(k: usize, n: usize, cap_bytes: usize) !usize {
    try validateK(k);
    try validateN(n);
    const min_b = try minW8Bytes(k);
    if (cap_bytes < min_b) return error.ScratchTooSmall;
    const budget = @min(cap_bytes, @max(slc_w8_target_bytes, min_b));
    const cols_raw = (budget / k) & ~@as(usize, 127);
    return @min(n, @max(@as(usize, 128), cols_raw));
}

/// Recommended transient W8 scratch bytes for `[K, N]` (capped at `slc_w8_target_bytes` for SLC residency).
pub fn recommendedW8Bytes(k: usize, n: usize) !usize {
    const cols = try chunkCols(k, n, slc_w8_target_bytes);
    return std.math.mul(usize, cols, k);
}

/// Minimum total scratch bytes for `encode()` (`quantBytes + 128 * K`).
pub fn minScratchBytes(k: usize, rows: usize) !usize {
    return std.math.add(usize, try quantBytes(k, rows), try minW8Bytes(k));
}

/// Recommended total scratch bytes for `encode()` (`quantBytes + recommendedW8Bytes`).
pub fn scratchBytes(k: usize, n: usize, rows: usize) !usize {
    return std.math.add(usize, try quantBytes(k, rows), try recommendedW8Bytes(k, n));
}

pub const Pipelines = struct {
    rot_quant: mtl.Pipeline,
    mm64_4sg: mtl.Pipeline,
    mm64_8sg: mtl.Pipeline,
    decode: [std.enums.values(FastKind).len]mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, ks.core_exl3_nax_int8);
    }

    pub fn loadSource(device: mtl.Device, source: []const u8) !Pipelines {
        if (!device.tensorUnits()) return error.UnsupportedDevice;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const rot_quant = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_i8_rot_quant", false);
        errdefer rot_quant.deinit();
        const mm64_4sg = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_i8_mm64_4sg", false);
        errdefer mm64_4sg.deinit();
        const mm64_8sg = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_i8_mm64_8sg", false);
        errdefer mm64_8sg.deinit();
        if (rot_quant.maxThreads() < 256 or mm64_4sg.maxThreads() < 128 or mm64_8sg.maxThreads() < 256)
            return error.PipelineLimit;

        const all_kinds = std.enums.values(FastKind);
        var decode: [all_kinds.len]mtl.Pipeline = undefined;
        var built: usize = 0;
        errdefer for (decode[0..built]) |p| p.deinit();

        inline for (all_kinds, 0..) |k, i| {
            var buf: [64]u8 = undefined;
            const name = try std.fmt.bufPrintSentinel(&buf, "tf_exl3_nax_i8_decode_{s}", .{@tagName(k)}, 0);
            const p = try mtl.Pipeline.init(device, lib, name, false);
            errdefer p.deinit();
            if (p.maxThreads() < 256) return error.PipelineLimit;
            decode[i] = p;
            built += 1;
        }
        return .{ .rot_quant = rot_quant, .mm64_4sg = mm64_4sg, .mm64_8sg = mm64_8sg, .decode = decode };
    }

    pub fn deinit(self: *Pipelines) void {
        for (self.decode) |p| p.deinit();
        self.mm64_8sg.deinit();
        self.mm64_4sg.deinit();
        self.rot_quant.deinit();
    }

    /// Stage 1 without a trailing barrier: rotates BF16 `x` with `m.suh` + H_128 and quantizes rows to `quant` (XQ+XS).
    pub fn encodeQuantIn(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        x: exl3.View,
        quant: exl3.View,
        r: exl3.Rows,
    ) !void {
        try validateK(m.k);
        try validateRows(r.count);
        if (r.grouped) return error.InvalidExl3GroupedRows;
        if (r.routes != null) return error.InvalidExl3Rows;
        if (r.x_stride < m.k) return error.InvalidExl3Stride;
        if (r.input_ids != null and r.input_rows == 0) return error.InvalidExl3Capacity;
        const xrows = if (r.input_ids != null) r.input_rows else r.count;
        const xend = try std.math.add(usize, try std.math.mul(usize, xrows - 1, r.x_stride), m.k);
        const xbytes = try std.math.mul(usize, xend, 2);
        const qbytes = try quantBytes(m.k, r.count);
        const scales_off = try quantScalesOffset(m.k, r.count);
        const su_bytes = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
        try exl3.check(x, xbytes, 2);
        try exl3.check(m.suh, su_bytes, 2);
        try exl3.check(quant, qbytes, 16);
        try exl3.disjoint(x, xbytes, quant, qbytes);
        try exl3.disjoint(m.suh, su_bytes, quant, qbytes);
        if (r.input_ids) |ids| {
            const id_bytes = try std.math.mul(usize, r.count, 4);
            try exl3.check(ids, id_bytes, 4);
            try exl3.disjoint(ids, id_bytes, quant, qbytes);
        }
        const args = QuantArgs{
            .rows = @intCast(r.count),
            .k = @intCast(m.k),
            .su_signs = @intFromBool(m.suh_format == .packed_signs),
            .has_input_ids = @intFromBool(r.input_ids != null),
            .x_stride = r.x_stride,
        };
        const xs = exl3.View{ .buffer = quant.buffer, .offset = quant.offset + scales_off };
        e.setPipeline(self.rot_quant);
        exl3.bind(e, x, 0);
        exl3.bind(e, m.suh, 1);
        exl3.bind(e, quant, 2);
        exl3.bind(e, xs, 3);
        e.setValue(args, 4);
        exl3.bind(e, r.input_ids orelse xs, 5);
        e.dispatchGroups(mtl.Size.of(r.count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Stage 2a without a trailing barrier: decodes `[n_start .. n_start + n_count)` of `repacked` into `w8`.
    pub fn encodeDecodeW8(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        kind: FastKind,
        repacked: mtl.Buffer,
        repacked_off: usize,
        w8: exl3.View,
        n_start: usize,
        n_count: usize,
    ) !void {
        try m.validate();
        try validateK(m.k);
        try validateN(m.n);
        if (FastKind.from(m.codebook, m.width.halves) != kind) return error.UnsupportedExl3Width;
        if (n_count == 0 or n_start % 128 != 0 or n_count % 128 != 0 or n_start > m.n or n_count > m.n - n_start)
            return error.UnsupportedExl3Shape;
        const rep_bytes = try nax.repackedBytes(m.k, m.n, m.width);
        const w8_bytes = try std.math.mul(usize, n_count, m.k);
        const rep_view = exl3.View{ .buffer = repacked, .offset = repacked_off };
        try exl3.check(rep_view, rep_bytes, 16);
        try exl3.check(w8, w8_bytes, 16);
        try exl3.disjoint(rep_view, rep_bytes, w8, w8_bytes);
        const args = DecodeArgs{
            .k = @intCast(m.k),
            .n_start = @intCast(n_start),
            .n_count = @intCast(n_count),
        };
        e.setPipeline(self.decode[@backingInt(kind)]);
        e.setBuffer(repacked, repacked_off, 0);
        exl3.bind(e, w8, 1);
        e.setValue(args, 2);
        e.dispatchGroups(mtl.Size.of(n_count / 32, m.k / 128, 1), mtl.Size.of(256, 1, 1));
    }

    /// Stage 2b without a trailing barrier: Metal 4 NAX INT8 matmul + fused H_128/svh/bias epilogue for one N-chunk.
    pub fn encodeMatmulChunk(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        quant: exl3.View,
        w8: exl3.View,
        y: exl3.View,
        r: exl3.Rows,
        n_start: usize,
        n_count: usize,
    ) !void {
        try m.validate();
        try validateK(m.k);
        try validateN(m.n);
        try validateRows(r.count);
        if (r.grouped) return error.InvalidExl3GroupedRows;
        if (r.routes != null) return error.InvalidExl3Rows;
        if (r.y_stride < m.n) return error.InvalidExl3Stride;
        if (r.output_ids != null and r.output_rows == 0) return error.InvalidExl3Capacity;
        if (n_count == 0 or n_start % 128 != 0 or n_count % 128 != 0 or n_start > m.n or n_count > m.n - n_start)
            return error.UnsupportedExl3Shape;
        const w_scale = try wScale(m.codebook);
        const qbytes = try quantBytes(m.k, r.count);
        const scales_off = try quantScalesOffset(m.k, r.count);
        const w8_bytes = try std.math.mul(usize, n_count, m.k);
        const yrows = if (r.output_ids != null) r.output_rows else r.count;
        const elem_bytes: usize = if (r.output == .f32) 4 else 2;
        const yend = try std.math.add(usize, try std.math.mul(usize, yrows - 1, r.y_stride), m.n);
        const ybytes = try std.math.mul(usize, yend, elem_bytes);
        const sv_bytes = m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1);
        try exl3.check(quant, qbytes, 16);
        try exl3.check(w8, w8_bytes, 16);
        try exl3.check(m.svh, sv_bytes, 2);
        try exl3.check(y, ybytes, elem_bytes);
        try exl3.disjoint(quant, qbytes, y, ybytes);
        try exl3.disjoint(w8, w8_bytes, y, ybytes);
        try exl3.disjoint(m.svh, sv_bytes, y, ybytes);
        if (m.bias) |b| {
            const b_bytes = try std.math.mul(usize, m.n, 2);
            try exl3.check(b, b_bytes, 2);
            try exl3.disjoint(b, b_bytes, y, ybytes);
        }
        if (r.output_ids) |ids| {
            const id_bytes = try std.math.mul(usize, r.count, 4);
            try exl3.check(ids, id_bytes, 4);
            try exl3.disjoint(ids, id_bytes, y, ybytes);
        }
        const args = MatmulArgs{
            .rows = @intCast(r.count),
            .k = @intCast(m.k),
            .n_start = @intCast(n_start),
            .n_count = @intCast(n_count),
            .sv_signs = @intFromBool(m.svh_format == .packed_signs),
            .has_bias = @intFromBool(m.bias != null),
            .output_f32 = @intFromBool(r.output == .f32),
            .has_output_ids = @intFromBool(r.output_ids != null),
            .w_scale = w_scale,
            .y_stride = r.y_stride,
        };
        const xs = exl3.View{ .buffer = quant.buffer, .offset = quant.offset + scales_off };
        const tiles = ((r.count + 63) / 64) * (n_count / 128);
        const use_8sg = tiles <= 128;
        e.setPipeline(if (use_8sg) self.mm64_8sg else self.mm64_4sg);
        exl3.bind(e, quant, 0);
        exl3.bind(e, xs, 1);
        exl3.bind(e, w8, 2);
        exl3.bind(e, m.svh, 3);
        exl3.bind(e, m.bias orelse m.svh, 4);
        exl3.bind(e, y, 5);
        e.setValue(args, 6);
        exl3.bind(e, r.output_ids orelse xs, 7);
        e.dispatchGroups(mtl.Size.of(tiles, 1, 1), mtl.Size.of(if (use_8sg) 256 else 128, 1, 1));
    }

    /// Composable Stage 2: N-chunked W8 decode + Metal 4 NAX INT8 matmul with fused rot_out from pre-quantized `quant`.
    pub fn encodeMatmul(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        kind: FastKind,
        repacked: mtl.Buffer,
        repacked_off: usize,
        quant: exl3.View,
        w8: exl3.View,
        w8_cap_bytes: usize,
        y: exl3.View,
        r: exl3.Rows,
    ) !void {
        const cols_per_chunk = try chunkCols(m.k, m.n, w8_cap_bytes);
        const qbytes = try quantBytes(m.k, r.count);
        try exl3.disjoint(quant, qbytes, w8, try std.math.mul(usize, cols_per_chunk, m.k));
        var n0: usize = 0;
        while (n0 < m.n) : (n0 += cols_per_chunk) {
            const nc = @min(cols_per_chunk, m.n - n0);
            if (n0 > 0) e.barrier();
            try self.encodeDecodeW8(e, m, kind, repacked, repacked_off, w8, n0, nc);
            e.barrier();
            try self.encodeMatmulChunk(e, m, quant, w8, y, r, n0, nc);
        }
    }

    /// Full opt-in Metal 4 NAX INT8 EXL3 projection (`rot_quant` -> N-chunked `decode_w8` + `mm64` fused `rot_out`).
    pub fn encode(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        kind: FastKind,
        repacked: mtl.Buffer,
        repacked_off: usize,
        x: exl3.View,
        y: exl3.View,
        scratch: exl3.View,
        r: exl3.Rows,
    ) !void {
        try m.validate();
        try validateK(m.k);
        try validateN(m.n);
        try validateRows(r.count);
        if (FastKind.from(m.codebook, m.width.halves) != kind) return error.UnsupportedExl3Width;
        const qbytes = try quantBytes(m.k, r.count);
        const min_s = try minScratchBytes(m.k, r.count);
        try exl3.check(scratch, min_s, 16);
        const avail_w8 = scratch.buffer.length() - scratch.offset - qbytes;
        const w8 = exl3.View{ .buffer = scratch.buffer, .offset = scratch.offset + qbytes };
        try self.encodeQuantIn(e, m, x, scratch, r);
        e.barrier();
        try self.encodeMatmul(e, m, kind, repacked, repacked_off, scratch, w8, avail_w8, y, r);
        e.barrier();
    }
};

test "exl3_nax_int8 size, scale, and SLC chunk helpers validate geometry" {
    try std.testing.expectEqual(@as(f32, 0.027069091796875), try wScale(.mul1));
    try std.testing.expectEqual(@as(f32, 0.03125), try wScale(.mcg));
    try std.testing.expectError(error.UnsupportedExl3Width, wScale(.inst3));
    try std.testing.expectEqual(@as(usize, 65536), try quantScalesOffset(256, 256));
    try std.testing.expectEqual(@as(usize, 66560), try quantBytes(256, 256));
    try std.testing.expectEqual(@as(usize, 256 * 128), try minW8Bytes(256));
    try std.testing.expectEqual(@as(usize, 4992), try chunkCols(6656, 19968, slc_w8_target_bytes));
    try std.testing.expectEqual(@as(usize, 128), try chunkCols(6656, 19968, 6656 * 128));
    try std.testing.expectError(error.ScratchTooSmall, chunkCols(6656, 19968, 6656 * 128 - 1));
    try std.testing.expectError(error.UnsupportedExl3Shape, validateK(max_k + 128));
    try std.testing.expectError(error.UnsupportedExl3Shape, validateK(64));
    try std.testing.expectError(error.UnsupportedExl3Shape, validateN(64));
    try std.testing.expectError(error.InvalidExl3Rows, validateRows(0));
}
