//! Dense Metal 4 NAX K-contiguous EXL3 projection pipelines, composable stages, and one-shot GPU K-repack.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const exl3 = @import("exl3_projection.zig");

/// All valid dense Metal 4 NAX (codebook, halves) widths for H in 4..16 (2.0..8.0 bpw, incl. 2.5 and 3.5 half-bits).
pub const FastKind = enum {
    mul1_4,
    mcg_4,
    mul1_5,
    mcg_5,
    mul1_6,
    mcg_6,
    mul1_7,
    mcg_7,
    mul1_8,
    mcg_8,
    mul1_10,
    mcg_10,
    mul1_12,
    mcg_12,
    mul1_14,
    mcg_14,
    mul1_16,
    mcg_16,

    pub fn from(cb: exl3.format.Codebook, h: u16) ?FastKind {
        return switch (cb) {
            .mul1 => switch (h) {
                4 => .mul1_4,
                5 => .mul1_5,
                6 => .mul1_6,
                7 => .mul1_7,
                8 => .mul1_8,
                10 => .mul1_10,
                12 => .mul1_12,
                14 => .mul1_14,
                16 => .mul1_16,
                else => null,
            },
            .mcg => switch (h) {
                4 => .mcg_4,
                5 => .mcg_5,
                6 => .mcg_6,
                7 => .mcg_7,
                8 => .mcg_8,
                10 => .mcg_10,
                12 => .mcg_12,
                14 => .mcg_14,
                16 => .mcg_16,
                else => null,
            },
            .inst3 => null,
        };
    }

    pub fn codebook(self: FastKind) exl3.format.Codebook {
        return switch (self) {
            .mul1_4, .mul1_5, .mul1_6, .mul1_7, .mul1_8, .mul1_10, .mul1_12, .mul1_14, .mul1_16 => .mul1,
            .mcg_4, .mcg_5, .mcg_6, .mcg_7, .mcg_8, .mcg_10, .mcg_12, .mcg_14, .mcg_16 => .mcg,
        };
    }

    pub fn halves(self: FastKind) u16 {
        return switch (self) {
            .mul1_4, .mcg_4 => 4,
            .mul1_5, .mcg_5 => 5,
            .mul1_6, .mcg_6 => 6,
            .mul1_7, .mcg_7 => 7,
            .mul1_8, .mcg_8 => 8,
            .mul1_10, .mcg_10 => 10,
            .mul1_12, .mcg_12 => 12,
            .mul1_14, .mcg_14 => 14,
            .mul1_16, .mcg_16 => 16,
        };
    }

    pub fn suffix(self: FastKind) []const u8 {
        return @tagName(self);
    }
};

/// Selects the prefill (`rows > 64`) reduction kernel: `split_k4` matches main bit-for-bit; `seq_128x64` is sequential.
pub const PrefillMode = enum { split_k4, seq_128x64 };

pub const KindPipes = struct {
    m8: mtl.Pipeline,
    m16: mtl.Pipeline,
    m32: mtl.Pipeline,
    m64: mtl.Pipeline,
    prefill: mtl.Pipeline,
    prefill_seq: mtl.Pipeline,

    pub fn deinit(self: *KindPipes) void {
        self.prefill_seq.deinit();
        self.prefill.deinit();
        self.m64.deinit();
        self.m32.deinit();
        self.m16.deinit();
        self.m8.deinit();
    }
};

const RepackArgs = extern struct {
    k_tiles: u32,
    n_pairs: u32,
    tile_u16: u32,
    pad0: u32 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

const NaxArgs = extern struct {
    rows: u32,
    k: u32,
    n: u32,
    pad0: u32 = 0,
};

/// Exact byte size of a K-contiguous repacked trellis for a [K, N] EXL3 matrix.
pub fn repackedBytes(k: usize, n: usize, width: exl3.format.Width) !usize {
    try exl3.shape(k, n);
    if (width.halves < 2 or width.halves > 16 or (width.isHalf() and width.halves > 7))
        return error.UnsupportedExl3Width;
    const tiles = try std.math.mul(usize, k / 16, n / 16);
    return std.math.mul(usize, tiles, @as(usize, width.halves) * 16);
}

/// Exact byte size of the contiguous FP32 intermediate sums plane [rows, N].
pub fn sumsBytes(n: usize, rows: usize) !usize {
    if (n == 0 or n % 128 != 0 or n > std.math.maxInt(u32)) return error.UnsupportedExl3Shape;
    if (rows == 0 or rows > std.math.maxInt(u32) - 7) return error.InvalidExl3Rows;
    return std.math.mul(usize, try std.math.mul(usize, rows, n), 4);
}

/// Stage 1 without a trailing barrier: rotates BF16 `x` with `m.suh` into contiguous FP16 `rotated` [r.count, m.k].
pub fn encodeRotateIn(
    base: *const exl3.Pipelines,
    e: mtl.ComputeEncoder,
    m: exl3.Matrix,
    x: exl3.View,
    rotated: exl3.View,
    r: exl3.Rows,
) !void {
    if (m.k == 0 or m.k % 128 != 0 or m.k > std.math.maxInt(u32)) return error.UnsupportedExl3Shape;
    if (r.count == 0 or r.count > std.math.maxInt(u32) - 7) return error.InvalidExl3Rows;
    if (r.grouped) return error.InvalidExl3GroupedRows;
    if (r.routes != null) return error.InvalidExl3Rows;
    if (r.x_stride < m.k) return error.InvalidExl3Stride;
    if (r.input_ids != null and r.input_rows == 0) return error.InvalidExl3Capacity;
    const xrows = if (r.input_ids != null) r.input_rows else r.count;
    const xend = try std.math.add(usize, try std.math.mul(usize, xrows - 1, r.x_stride), m.k);
    const xbytes = try std.math.mul(usize, xend, 2);
    const rot_bytes = try exl3.rotatedBytes(m.k, r.count);
    const su_bytes = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
    try exl3.check(x, xbytes, 2);
    try exl3.check(m.suh, su_bytes, 2);
    try exl3.check(rotated, rot_bytes, 16);
    try exl3.disjoint(x, xbytes, rotated, rot_bytes);
    try exl3.disjoint(m.suh, su_bytes, rotated, rot_bytes);
    if (r.input_ids) |ids| {
        const id_bytes = try std.math.mul(usize, r.count, 4);
        try exl3.check(ids, id_bytes, 4);
        try exl3.disjoint(ids, id_bytes, rotated, rot_bytes);
    }
    const a = exl3.Args{
        .k = @intCast(m.k),
        .n = @intCast(m.k),
        .rows = @intCast(r.count),
        .halves = 0,
        .codebook = 0,
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = @intFromBool(r.input_ids != null),
        .output_ids = 0,
        .routed = 0,
        .expert_id = 0,
        .repeat = 1,
        .x_stride = r.x_stride,
        .y_stride = m.k,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    e.setPipeline(base.rotate_in);
    exl3.bind(e, x, 0);
    exl3.bind(e, m.suh, 1);
    exl3.bind(e, rotated, 2);
    e.setValue(a, 3);
    exl3.bind(e, r.input_ids orelse rotated, 4);
    exl3.bind(e, rotated, 5);
    exl3.bind(e, rotated, 6);
    e.dispatchGroups(mtl.Size.of(m.k / 128, r.count, 1), mtl.Size.of(32, 1, 1));
}

/// Stage 3 without a trailing barrier: rotates FP32 `sums` [r.count, m.n] with `m.svh` and optional `m.bias` into `y`.
pub fn encodeRotateOut(
    base: *const exl3.Pipelines,
    e: mtl.ComputeEncoder,
    m: exl3.Matrix,
    sums: exl3.View,
    y: exl3.View,
    r: exl3.Rows,
) !void {
    if (m.n == 0 or m.n % 128 != 0 or m.n > std.math.maxInt(u32)) return error.UnsupportedExl3Shape;
    if (r.count == 0 or r.count > std.math.maxInt(u32) - 7) return error.InvalidExl3Rows;
    if (r.grouped) return error.InvalidExl3GroupedRows;
    if (r.routes != null) return error.InvalidExl3Rows;
    if (r.y_stride < m.n) return error.InvalidExl3Stride;
    if (r.output_ids != null and r.output_rows == 0) return error.InvalidExl3Capacity;
    const yrows = if (r.output_ids != null) r.output_rows else r.count;
    const elem_bytes: usize = if (r.output == .f32) 4 else 2;
    const yend = try std.math.add(usize, try std.math.mul(usize, yrows - 1, r.y_stride), m.n);
    const ybytes = try std.math.mul(usize, yend, elem_bytes);
    const sbytes = try sumsBytes(m.n, r.count);
    const sv_bytes = m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1);
    try exl3.check(sums, sbytes, 16);
    try exl3.check(m.svh, sv_bytes, 2);
    try exl3.check(y, ybytes, elem_bytes);
    try exl3.disjoint(sums, sbytes, y, ybytes);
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
    const a = exl3.Args{
        .k = @intCast(m.n),
        .n = @intCast(m.n),
        .rows = @intCast(r.count),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
        .output_f32 = @intFromBool(r.output == .f32),
        .input_ids = 0,
        .output_ids = @intFromBool(r.output_ids != null),
        .routed = 0,
        .expert_id = 0,
        .repeat = 1,
        .x_stride = m.n,
        .y_stride = r.y_stride,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    const bias = m.bias orelse m.svh;
    e.setPipeline(base.rotate_out);
    exl3.bind(e, sums, 0);
    exl3.bind(e, m.svh, 1);
    exl3.bind(e, bias, 2);
    exl3.bind(e, y, 3);
    e.setValue(a, 4);
    exl3.bind(e, r.output_ids orelse sums, 5);
    exl3.bind(e, sums, 6);
    exl3.bind(e, sums, 7);
    e.dispatchGroups(mtl.Size.of(m.n / 128, r.count, 1), mtl.Size.of(32, 1, 1));
}

pub const Pipelines = struct {
    repack: mtl.Pipeline,
    kinds: [std.enums.values(FastKind).len]KindPipes,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, ks.core_exl3_nax);
    }

    pub fn loadSource(device: mtl.Device, source: []const u8) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const repack = try mtl.Pipeline.init(device, lib, "tf_exl3_repack_k", false);
        errdefer repack.deinit();

        const all_kinds = std.enums.values(FastKind);
        var kinds: [all_kinds.len]KindPipes = undefined;
        var built: usize = 0;
        errdefer for (kinds[0..built]) |*kp| kp.deinit();

        inline for (all_kinds, 0..) |k, i| {
            var b0: [64]u8 = undefined;
            var b1: [64]u8 = undefined;
            var b2: [64]u8 = undefined;
            var b3: [64]u8 = undefined;
            var b4: [64]u8 = undefined;
            var b5: [64]u8 = undefined;
            const n8 = try std.fmt.bufPrintSentinel(&b0, "tf_exl3_nax_{s}_m8", .{@tagName(k)}, 0);
            const n16 = try std.fmt.bufPrintSentinel(&b1, "tf_exl3_nax_{s}_m16", .{@tagName(k)}, 0);
            const n32 = try std.fmt.bufPrintSentinel(&b2, "tf_exl3_nax_{s}_m32", .{@tagName(k)}, 0);
            const n64 = try std.fmt.bufPrintSentinel(&b3, "tf_exl3_nax_{s}_m64", .{@tagName(k)}, 0);
            const npf = try std.fmt.bufPrintSentinel(&b4, "tf_exl3_nax_{s}_prefill", .{@tagName(k)}, 0);
            const npfs = try std.fmt.bufPrintSentinel(&b5, "tf_exl3_nax_{s}_prefill_seq", .{@tagName(k)}, 0);
            const m8 = try mtl.Pipeline.init(device, lib, n8, false);
            errdefer m8.deinit();
            const m16 = try mtl.Pipeline.init(device, lib, n16, false);
            errdefer m16.deinit();
            const m32 = try mtl.Pipeline.init(device, lib, n32, false);
            errdefer m32.deinit();
            const m64 = try mtl.Pipeline.init(device, lib, n64, false);
            errdefer m64.deinit();
            const pf = try mtl.Pipeline.init(device, lib, npf, false);
            errdefer pf.deinit();
            const pfs = try mtl.Pipeline.init(device, lib, npfs, false);
            kinds[i] = .{ .m8 = m8, .m16 = m16, .m32 = m32, .m64 = m64, .prefill = pf, .prefill_seq = pfs };
            built += 1;
        }
        return .{ .repack = repack, .kinds = kinds };
    }

    pub fn deinit(self: *Pipelines) void {
        for (&self.kinds) |*kp| kp.deinit();
        self.repack.deinit();
    }

    pub fn encodeRepack(self: *const Pipelines, e: mtl.ComputeEncoder, m: exl3.Matrix, dst: mtl.Buffer, dst_off: usize) !void {
        const src_bytes = try m.storageBytes();
        const dst_bytes = try repackedBytes(m.k, m.n, m.width);
        const dst_view = exl3.View{ .buffer = dst, .offset = dst_off };
        try exl3.check(m.trellis, src_bytes, 2);
        try exl3.check(dst_view, dst_bytes, 16);
        try exl3.disjoint(m.trellis, src_bytes, dst_view, dst_bytes);
        const args = RepackArgs{
            .k_tiles = @intCast(m.k / 16),
            .n_pairs = @intCast(m.n / 32),
            .tile_u16 = m.width.halves * 8,
            .tile_k_stride = try m.kStride(),
            .tile_n_stride = m.nStride(),
        };
        e.setPipeline(self.repack);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 0);
        e.setBuffer(dst, dst_off, 1);
        e.setValue(args, 2);
        e.dispatchGroups(mtl.Size.of(m.k / 16, m.n / 32, 1), mtl.Size.of(32, 1, 1));
    }

    /// Stage 2 without a trailing barrier: NAX K-contiguous matmul using main's bit-exact `split_k4` prefill.
    pub fn encodeMatmul(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        kind: FastKind,
        repacked: mtl.Buffer,
        repacked_off: usize,
        rotated: exl3.View,
        sums: exl3.View,
        rows: usize,
    ) !void {
        return self.encodeMatmulPrefill(e, m, kind, repacked, repacked_off, rotated, sums, rows, .split_k4);
    }

    /// Stage 2 without a trailing barrier, choosing the prefill (`rows > 64`) kernel (`split_k4` or `seq_128x64`).
    pub fn encodeMatmulPrefill(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        kind: FastKind,
        repacked: mtl.Buffer,
        repacked_off: usize,
        rotated: exl3.View,
        sums: exl3.View,
        rows: usize,
        prefill_mode: PrefillMode,
    ) !void {
        try m.validate();
        if (FastKind.from(m.codebook, m.width.halves) != kind) return error.UnsupportedExl3Width;
        const rep_bytes = try repackedBytes(m.k, m.n, m.width);
        const rot_bytes = try exl3.rotatedBytes(m.k, rows);
        const sbytes = try sumsBytes(m.n, rows);
        const rep_view = exl3.View{ .buffer = repacked, .offset = repacked_off };
        try exl3.check(rep_view, rep_bytes, 16);
        try exl3.check(rotated, rot_bytes, 16);
        try exl3.check(sums, sbytes, 16);
        try exl3.disjoint(rotated, rot_bytes, sums, sbytes);
        try exl3.disjoint(rep_view, rep_bytes, sums, sbytes);

        const kp = &self.kinds[@backingInt(kind)];
        const na = NaxArgs{ .rows = @intCast(rows), .k = @intCast(m.k), .n = @intCast(m.n) };
        if (rows <= 64) {
            const pipe = if (rows <= 8) kp.m8 else if (rows <= 16) kp.m16 else if (rows <= 32) kp.m32 else kp.m64;
            e.setPipeline(pipe);
            exl3.bind(e, rotated, 0);
            e.setBuffer(repacked, repacked_off, 1);
            exl3.bind(e, sums, 2);
            e.setValue(na, 3);
            e.dispatchGroups(mtl.Size.of(m.n / 32, 1, 1), mtl.Size.of(256, 1, 1));
        } else switch (prefill_mode) {
            .split_k4 => {
                e.setPipeline(kp.prefill);
                exl3.bind(e, rotated, 0);
                e.setBuffer(repacked, repacked_off, 1);
                exl3.bind(e, sums, 2);
                e.setValue(na, 3);
                e.dispatchGroups(mtl.Size.of(m.n / 32, (rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
            },
            .seq_128x64 => {
                e.setPipeline(kp.prefill_seq);
                exl3.bind(e, rotated, 0);
                e.setBuffer(repacked, repacked_off, 1);
                exl3.bind(e, sums, 2);
                e.setValue(na, 3);
                e.dispatchGroups(mtl.Size.of(m.n / 64, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
            },
        }
    }

    /// Runs rotate_in -> Metal 4 NAX K-contiguous matmul -> rotate_out using the caller's EXL3 scratch.
    pub fn encode(
        self: *const Pipelines,
        base: *const exl3.Pipelines,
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
        _ = try exl3.matrixArgs(m, x, y, scratch, r);
        if (r.routes != null) return error.InvalidExl3Rows;
        if (FastKind.from(m.codebook, m.width.halves) != kind) return error.UnsupportedExl3Width;
        const rep_bytes = try repackedBytes(m.k, m.n, m.width);
        const rep_view = exl3.View{ .buffer = repacked, .offset = repacked_off };
        try exl3.check(rep_view, rep_bytes, 16);
        const yrows = if (r.output_ids != null) r.output_rows else r.count;
        const elem_bytes: usize = if (r.output == .f32) 4 else 2;
        const ybytes = ((yrows - 1) * r.y_stride + m.n) * elem_bytes;
        const scratch_bytes = try exl3.scratchBytes(m.k, m.n, r.count);
        try exl3.readonly(rep_view, rep_bytes, y, ybytes, scratch, scratch_bytes);
        const rotated = scratch;
        const sums = exl3.View{
            .buffer = scratch.buffer,
            .offset = scratch.offset + try exl3.rotatedBytes(m.k, r.count),
        };
        try encodeRotateIn(base, e, m, x, rotated, r);
        e.barrier();
        try self.encodeMatmul(e, m, kind, repacked, repacked_off, rotated, sums, r.count);
        e.barrier();
        try encodeRotateOut(base, e, m, sums, y, r);
        e.barrier();
    }
};

test "FastKind covers all valid mul1 and mcg EXL3 widths in H=4..16 and rejects invalid pairs" {
    const valid_h = [_]u16{ 4, 5, 6, 7, 8, 10, 12, 14, 16 };
    for ([_]exl3.format.Codebook{ .mul1, .mcg }) |cb| {
        for (valid_h) |h| {
            const k = FastKind.from(cb, h) orelse return error.TestUnexpectedResult;
            try std.testing.expectEqual(cb, k.codebook());
            try std.testing.expectEqual(h, k.halves());
        }
        for ([_]u16{ 0, 1, 2, 3, 9, 11, 13, 15, 17 }) |h| {
            try std.testing.expectEqual(@as(?FastKind, null), FastKind.from(cb, h));
        }
    }
    for (valid_h) |h| {
        try std.testing.expectEqual(@as(?FastKind, null), FastKind.from(.inst3, h));
    }
    try std.testing.expectEqual(@as(usize, 18), std.enums.values(FastKind).len);
}

test "repackedBytes and sumsBytes validate geometry and overflow" {
    try std.testing.expectEqual(@as(usize, 65536), try repackedBytes(256, 256, .{ .halves = 16 }));
    try std.testing.expectEqual(@as(usize, 20480), try repackedBytes(256, 256, .{ .halves = 5 }));
    try std.testing.expectEqual(@as(usize, 16384), try repackedBytes(256, 256, .{ .halves = 4 }));
    try std.testing.expectError(error.UnsupportedExl3Shape, repackedBytes(128, 64, .{ .halves = 8 }));
    try std.testing.expectError(error.UnsupportedExl3Width, repackedBytes(128, 128, .{ .halves = 1 }));
    for ([_]u16{ 9, 11, 13, 15, 17 }) |h| {
        try std.testing.expectError(error.UnsupportedExl3Width, repackedBytes(128, 128, .{ .halves = h }));
    }
    try std.testing.expectEqual(@as(usize, 8192), try sumsBytes(256, 8));
    try std.testing.expectError(error.InvalidExl3Rows, sumsBytes(128, 0));
    try std.testing.expectError(error.UnsupportedExl3Shape, sumsBytes(64, 1));
}
