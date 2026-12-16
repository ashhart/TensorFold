//! GGUF tensor raw/F32/F16 reads and QK4/QK3 repacking orchestration.
const std = @import("std");
const builtin = @import("builtin");
const owner = @import("gguf.zig");
const deq = @import("gguf_dequant.zig");
const pack = @import("gguf_pack.zig");
const Error = owner.Error;
const TensorInfo = owner.TensorInfo;
const GgufFile = owner.GgufFile;
const MAX_STREAM_CHUNK = owner.MAX_STREAM_CHUNK;
const MAX_THREADS = owner.MAX_THREADS;
const QK4_256_TILE_ELEMS = owner.QK4_256_TILE_ELEMS;
const QK4_256_TILE_BYTES = owner.QK4_256_TILE_BYTES;
const QK3_128_TILE_ELEMS = owner.QK3_128_TILE_ELEMS;
const QK3_128_TILE_BYTES = owner.QK3_128_TILE_BYTES;
const f32ToF16Bits = deq.f32ToF16Bits;
const dequantSingleBlock = deq.dequantSingleBlock;
const dequantBlocksToF32 = deq.dequantBlocksToF32;
const PackMode = pack.PackMode;
const RepackWorkerCtx = pack.RepackWorkerCtx;
const repackWorkerEntry = pack.repackWorkerEntry;
const repackRowsDispatch = pack.repackRowsDispatch;

fn validateReadSize(t: TensorInfo, n: usize) Error!void {
    const block_elems = t.ggml_type.blockElems() orelse return error.UnsupportedGgmlType;
    const block_bytes = t.ggml_type.blockBytes() orelse return error.UnsupportedGgmlType;
    if (n % block_elems != 0) return error.InvalidTensorSize;
    const expected = std.math.mul(u64, n / block_elems, block_bytes) catch return error.InvalidTensorSize;
    if (expected != t.byte_len) return error.InvalidTensorSize;
}

pub const Methods = struct {
    pub fn readTensorRaw(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo) Error![]u8 {
        const len: usize = std.math.cast(usize, t.byte_len) orelse return error.OutOfMemory;
        const dst = try a.alloc(u8, len);
        errdefer a.free(dst);
        try self.readTensorRawSlice(t, 0, dst);
        return dst;
    }

    pub fn readTensorRawSlice(self: *GgufFile, t: TensorInfo, byte_off: u64, dst: []u8) Error!void {
        const end = std.math.add(u64, byte_off, @as(u64, dst.len)) catch return error.OutOfBounds;
        if (end > t.byte_len) return error.OutOfBounds;
        const file_off = std.math.add(u64, t.data_offset, byte_off) catch return error.OutOfBounds;
        try self.file.readAt(file_off, dst);
    }

    pub fn readTensorAsF32(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo) Error![]f32 {
        if (!t.ggml_type.canDequant()) return error.UnsupportedGgmlType;
        const n_elems = t.elemCountChecked() orelse return error.InvalidTensorSize;
        const n_usize: usize = std.math.cast(usize, n_elems) orelse return error.OutOfMemory;
        if (n_usize != 0) try validateReadSize(t, n_usize);
        const out = try a.alloc(f32, n_usize);
        errdefer a.free(out);
        if (n_usize == 0) return out;

        if (t.ggml_type == .f32 and builtin.cpu.arch.endian() == .little) {
            if (t.byte_len != n_elems * 4) return error.InvalidTensorSize;
            try self.readTensorRawSlice(t, 0, std.mem.sliceAsBytes(out));
            return out;
        }

        const blk_elems: usize = @intCast(t.ggml_type.blockElems() orelse return error.UnsupportedGgmlType);
        const blk_bytes: usize = @intCast(t.ggml_type.blockBytes() orelse return error.UnsupportedGgmlType);
        if (n_usize % blk_elems != 0) return error.InvalidTensorSize;
        const total_blocks = n_usize / blk_elems;
        if (@as(u64, total_blocks) * @as(u64, blk_bytes) != t.byte_len) return error.InvalidTensorSize;

        const batch_blocks = @min(total_blocks, @max(@as(usize, 1), MAX_STREAM_CHUNK / blk_bytes));
        const raw_buf = try a.alloc(u8, batch_blocks * blk_bytes);
        defer a.free(raw_buf);

        var blk_done: usize = 0;
        while (blk_done < total_blocks) {
            const cur_blocks = @min(batch_blocks, total_blocks - blk_done);
            const raw_slice = raw_buf[0 .. cur_blocks * blk_bytes];
            try self.readTensorRawSlice(t, @as(u64, blk_done) * @as(u64, blk_bytes), raw_slice);
            dequantBlocksToF32(t.ggml_type, raw_slice, out[blk_done * blk_elems ..][0 .. cur_blocks * blk_elems]);
            blk_done += cur_blocks;
        }
        return out;
    }

    pub fn readTensorAsF16(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo) Error![]u16 {
        if (!t.ggml_type.canDequant()) return error.UnsupportedGgmlType;
        const n_elems = t.elemCountChecked() orelse return error.InvalidTensorSize;
        const n_usize: usize = std.math.cast(usize, n_elems) orelse return error.OutOfMemory;
        if (n_usize != 0) try validateReadSize(t, n_usize);
        const out = try a.alloc(u16, n_usize);
        errdefer a.free(out);
        if (n_usize == 0) return out;

        if (t.ggml_type == .f16 and builtin.cpu.arch.endian() == .little) {
            if (t.byte_len != n_elems * 2) return error.InvalidTensorSize;
            try self.readTensorRawSlice(t, 0, std.mem.sliceAsBytes(out));
            return out;
        }

        const blk_elems: usize = @intCast(t.ggml_type.blockElems() orelse return error.UnsupportedGgmlType);
        const blk_bytes: usize = @intCast(t.ggml_type.blockBytes() orelse return error.UnsupportedGgmlType);
        if (n_usize % blk_elems != 0) return error.InvalidTensorSize;
        const total_blocks = n_usize / blk_elems;
        if (@as(u64, total_blocks) * @as(u64, blk_bytes) != t.byte_len) return error.InvalidTensorSize;

        const batch_blocks = @min(total_blocks, @max(@as(usize, 1), MAX_STREAM_CHUNK / blk_bytes));
        const raw_buf = try a.alloc(u8, batch_blocks * blk_bytes);
        defer a.free(raw_buf);

        var tmp_f32: [256]f32 = undefined;
        var blk_done: usize = 0;
        while (blk_done < total_blocks) {
            const cur_blocks = @min(batch_blocks, total_blocks - blk_done);
            const raw_slice = raw_buf[0 .. cur_blocks * blk_bytes];
            try self.readTensorRawSlice(t, @as(u64, blk_done) * @as(u64, blk_bytes), raw_slice);
            for (0..cur_blocks) |bi| {
                const elem_base = (blk_done + bi) * blk_elems;
                dequantSingleBlock(t.ggml_type, raw_slice[bi * blk_bytes ..][0..blk_bytes], tmp_f32[0..blk_elems]);
                for (0..blk_elems) |j| {
                    out[elem_base + j] = f32ToF16Bits(tmp_f32[j]);
                }
            }
            blk_done += cur_blocks;
        }
        return out;
    }

    pub fn packTensorToQk4_256(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo, dst: []u8) Error!void {
        try self.packTensorInternal(a, t, dst, .qk4_256);
    }

    pub fn packTensorToQk4_128(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo, dst: []u8) Error!void {
        try self.packTensorInternal(a, t, dst, .qk4_128);
    }

    pub fn packTensorToQk3_128(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo, dst: []u8) Error!void {
        try self.packTensorInternal(a, t, dst, .qk3_128);
    }

    pub fn packFusedToQk4_256(self: *GgufFile, a: std.mem.Allocator, tensors: []const TensorInfo, dst: []u8) Error!void {
        if (tensors.len == 0) {
            if (dst.len != 0) return error.BufferSizeMismatch;
            return;
        }
        const k0 = tensors[0].dims[0];
        if (k0 == 0 or (k0 % QK4_256_TILE_ELEMS) != 0) return error.InvalidShape;
        const k_usize: usize = std.math.cast(usize, k0) orelse return error.InvalidShape;
        const row_dst = std.math.mul(usize, k_usize / QK4_256_TILE_ELEMS, QK4_256_TILE_BYTES) catch return error.InvalidShape;

        var total_bytes: usize = 0;
        for (tensors) |t| {
            if (t.n_dims == 0 or t.dims[0] != k0) return error.InvalidShape;
            const rows = t.rowCountChecked() orelse return error.InvalidShape;
            const seg = std.math.mul(usize, rows, row_dst) catch return error.InvalidShape;
            total_bytes = std.math.add(usize, total_bytes, seg) catch return error.InvalidShape;
        }
        if (dst.len != total_bytes) return error.BufferSizeMismatch;

        var dst_off: usize = 0;
        for (tensors) |t| {
            const seg_bytes = (t.rowCountChecked() orelse return error.InvalidShape) * row_dst;
            try self.packTensorToQk4_256(a, t, dst[dst_off .. dst_off + seg_bytes]);
            dst_off += seg_bytes;
        }
    }

    pub fn packFusedToQk3_128(self: *GgufFile, a: std.mem.Allocator, tensors: []const TensorInfo, dst: []u8) Error!void {
        if (tensors.len == 0) {
            if (dst.len != 0) return error.BufferSizeMismatch;
            return;
        }
        const k0 = tensors[0].dims[0];
        if (k0 == 0 or (k0 % QK3_128_TILE_ELEMS) != 0) return error.InvalidShape;
        const k_usize: usize = std.math.cast(usize, k0) orelse return error.InvalidShape;
        const row_dst = std.math.mul(usize, k_usize / QK3_128_TILE_ELEMS, QK3_128_TILE_BYTES) catch return error.InvalidShape;

        var total_bytes: usize = 0;
        for (tensors) |t| {
            if (t.n_dims == 0 or t.dims[0] != k0) return error.InvalidShape;
            const rows = t.rowCountChecked() orelse return error.InvalidShape;
            const seg = std.math.mul(usize, rows, row_dst) catch return error.InvalidShape;
            total_bytes = std.math.add(usize, total_bytes, seg) catch return error.InvalidShape;
        }
        if (dst.len != total_bytes) return error.BufferSizeMismatch;

        var dst_off: usize = 0;
        for (tensors) |t| {
            const seg_bytes = (t.rowCountChecked() orelse return error.InvalidShape) * row_dst;
            try self.packTensorToQk3_128(a, t, dst[dst_off .. dst_off + seg_bytes]);
            dst_off += seg_bytes;
        }
    }

    pub fn packTensorInternal(
        self: *GgufFile,
        a: std.mem.Allocator,
        t: TensorInfo,
        dst: []u8,
        comptime mode: PackMode,
    ) Error!void {
        const tile_elems: u32 = mode.tileElems();
        const tile_bytes: u32 = mode.tileBytes();
        if (!t.ggml_type.canDequant()) return error.UnsupportedGgmlType;
        if (t.n_dims == 0) return error.InvalidShape;
        const k_u64 = t.dims[0];
        if (k_u64 == 0 or (k_u64 % tile_elems) != 0) return error.InvalidShape;
        const k: usize = std.math.cast(usize, k_u64) orelse return error.InvalidShape;
        const total_rows = t.rowCountChecked() orelse return error.InvalidShape;
        const tiles_per_row = k / tile_elems;
        const row_dst_bytes = std.math.mul(usize, tiles_per_row, tile_bytes) catch return error.InvalidShape;
        const expected_dst = std.math.mul(usize, total_rows, row_dst_bytes) catch return error.InvalidShape;
        if (dst.len != expected_dst) return error.BufferSizeMismatch;
        if (total_rows == 0) return;

        const blk_elems: usize = @intCast(t.ggml_type.blockElems() orelse return error.UnsupportedGgmlType);
        const blk_bytes: usize = @intCast(t.ggml_type.blockBytes() orelse return error.UnsupportedGgmlType);
        if (k % blk_elems != 0) return error.InvalidShape;
        const row_raw_bytes = std.math.mul(usize, k / blk_elems, blk_bytes) catch return error.InvalidTensorSize;
        const total_raw = std.math.mul(u64, @as(u64, total_rows), @as(u64, row_raw_bytes)) catch return error.InvalidTensorSize;
        if (total_raw != t.byte_len) return error.InvalidTensorSize;

        const batch_rows = @min(total_rows, @max(@as(usize, 1), MAX_STREAM_CHUNK / row_raw_bytes));
        const raw_buf = try a.alloc(u8, batch_rows * row_raw_bytes);
        defer a.free(raw_buf);

        const cpus = std.Thread.getCpuCount() catch 4;
        const max_threads: usize = @min(@max(cpus, 1), MAX_THREADS);

        var row_base: usize = 0;
        while (row_base < total_rows) {
            const cur_rows = @min(batch_rows, total_rows - row_base);
            const raw_slice = raw_buf[0 .. cur_rows * row_raw_bytes];
            try self.readTensorRawSlice(t, @as(u64, row_base) * @as(u64, row_raw_bytes), raw_slice);
            try validatePackInput(t.ggml_type, raw_slice);
            const dst_slice = dst[row_base * row_dst_bytes ..][0 .. cur_rows * row_dst_bytes];

            const n_threads: usize = if (cur_rows >= 64) @min(max_threads, cur_rows / 16) else 1;
            if (n_threads <= 1) {
                repackRowsDispatch(mode, .{
                    .ggml_type = t.ggml_type,
                    .raw = raw_slice,
                    .dst = dst_slice,
                    .k = k,
                    .row_raw_bytes = row_raw_bytes,
                    .row_dst_bytes = row_dst_bytes,
                    .row_start = 0,
                    .row_end = cur_rows,
                });
            } else {
                var threads: [MAX_THREADS]?std.Thread = @splat(null);
                const chunk = (cur_rows + n_threads - 1) / n_threads;
                for (1..n_threads) |ti| {
                    const rs = ti * chunk;
                    if (rs >= cur_rows) break;
                    const re = @min(cur_rows, rs + chunk);
                    const wctx = RepackWorkerCtx{
                        .ggml_type = t.ggml_type,
                        .raw = raw_slice,
                        .dst = dst_slice,
                        .k = k,
                        .row_raw_bytes = row_raw_bytes,
                        .row_dst_bytes = row_dst_bytes,
                        .row_start = rs,
                        .row_end = re,
                    };
                    threads[ti] = std.Thread.spawn(.{}, repackWorkerEntry(mode), .{wctx}) catch blk: {
                        repackRowsDispatch(mode, wctx);
                        break :blk null;
                    };
                }
                // Run the first slice on the calling thread while workers execute in parallel.
                repackRowsDispatch(mode, .{
                    .ggml_type = t.ggml_type,
                    .raw = raw_slice,
                    .dst = dst_slice,
                    .k = k,
                    .row_raw_bytes = row_raw_bytes,
                    .row_dst_bytes = row_dst_bytes,
                    .row_start = 0,
                    .row_end = @min(cur_rows, chunk),
                });
                for (threads) |th_opt| {
                    if (th_opt) |th| th.join();
                }
            }
            row_base += cur_rows;
        }
    }
};

// Byte offsets of each block's f16 scales (d, then m or dmin): one non-finite scale makes its block non-finite.
fn blockScaleOffsets(gt: owner.GgmlType) []const usize {
    return switch (gt) {
        .q4_0, .q5_0, .q8_0 => &.{0},
        .q4_1, .q5_1, .q4_k, .q5_k => &.{ 0, 2 },
        .q6_k => &.{208},
        else => &.{},
    };
}

// The pack quantizer's min/max skips NaN and clamps infinities: a non-finite input would pack as a finite code.
fn validatePackInput(gt: owner.GgmlType, raw: []const u8) Error!void {
    const scale_offs = blockScaleOffsets(gt);
    if (scale_offs.len > 0) {
        const blk: usize = @intCast(gt.blockBytes().?);
        if (raw.len % blk != 0) return error.InvalidTensorSize;
        var off: usize = 0;
        while (off < raw.len) : (off += blk) {
            for (scale_offs) |so| {
                if ((std.mem.readInt(u16, raw[off + so ..][0..2], .little) & 0x7c00) == 0x7c00) return error.InvalidTensorSize;
            }
        }
        return;
    }
    const width: usize = switch (gt) {
        .f32 => 4,
        .f16, .bf16 => 2,
        else => return,
    };
    if (raw.len % width != 0) return error.InvalidTensorSize;
    var off: usize = 0;
    while (off < raw.len) : (off += width) {
        const nonfinite = switch (gt) {
            .f32 => (std.mem.readInt(u32, raw[off..][0..4], .little) & 0x7f800000) == 0x7f800000,
            .f16 => (std.mem.readInt(u16, raw[off..][0..2], .little) & 0x7c00) == 0x7c00,
            .bf16 => (std.mem.readInt(u16, raw[off..][0..2], .little) & 0x7f80) == 0x7f80,
            else => unreachable,
        };
        if (nonfinite) return error.InvalidTensorSize;
    }
}

test {
    _ = @import("gguf_read_admission_test.zig");
}

test "scalar GGUF packing refuses non-finite weights and keeps finite bytes" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "weights.bin" });
    defer a.free(path);
    const Case = struct { gt: owner.GgmlType, width: usize, bad: u32, one: u32 };
    const cases = [_]Case{
        .{ .gt = .f32, .width = 4, .bad = 0x7fc00001, .one = 0x3f800000 },
        .{ .gt = .f16, .width = 2, .bad = 0x7e01, .one = 0x3c00 },
        .{ .gt = .bf16, .width = 2, .bad = 0x7fc1, .one = 0x3f80 },
        .{ .gt = .f32, .width = 4, .bad = 0x7f800000, .one = 0x3f800000 },
        .{ .gt = .f32, .width = 4, .bad = 0xff800000, .one = 0x3f800000 },
        .{ .gt = .f16, .width = 2, .bad = 0xfc00, .one = 0x3c00 },
        .{ .gt = .bf16, .width = 2, .bad = 0x7f80, .one = 0x3f80 },
    };
    for (cases) |c| {
        for ([_]bool{ true, false }) |bad| {
            var raw: [512]u8 = @splat(0);
            for (0..128) |i| {
                const bits = if (bad and i == 1) c.bad else c.one;
                if (c.width == 4) {
                    std.mem.writeInt(u32, raw[i * 4 ..][0..4], bits, .little);
                } else {
                    std.mem.writeInt(u16, raw[i * 2 ..][0..2], @intCast(bits), .little);
                }
            }
            try tmp.dir.writeFile(io, .{ .sub_path = "weights.bin", .data = raw[0 .. 128 * c.width] });
            var gf = GgufFile{ .a = a, .file = try @import("gguf_io.zig").RawFile.open(a, path) };
            defer gf.close();
            const tensor = TensorInfo{
                .name = "w",
                .n_dims = 2,
                .dims = .{ 128, 1, 1, 1 },
                .ggml_type = c.gt,
                .data_offset = 0,
                .byte_len = 128 * c.width,
            };
            var dst: [72]u8 = @splat(0xa5);
            if (bad) {
                try t.expectError(error.InvalidTensorSize, Methods.packTensorToQk4_128(&gf, a, tensor, &dst));
                const untouched: [72]u8 = @splat(0xa5);
                try t.expectEqualSlices(u8, &untouched, &dst);
            } else {
                try Methods.packTensorToQk4_128(&gf, a, tensor, &dst);
                var want: [72]u8 = @splat(0);
                want[3] = 0x3c;
                want[7] = 0x3c;
                try t.expectEqualSlices(u8, &want, &dst);
            }
        }
    }
}

test "block GGUF packing refuses a non-finite block scale and keeps finite blocks packing" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "weights.bin" });
    defer a.free(path);
    const Case = struct { gt: owner.GgmlType, blk: usize, scale_off: usize, bad: u16 };
    const cases = [_]Case{
        .{ .gt = .q8_0, .blk = 34, .scale_off = 0, .bad = 0x7e00 },
        .{ .gt = .q4_1, .blk = 20, .scale_off = 2, .bad = 0x7c00 },
        .{ .gt = .q4_k, .blk = 144, .scale_off = 2, .bad = 0xfc00 },
        .{ .gt = .q6_k, .blk = 210, .scale_off = 208, .bad = 0x7e01 },
    };
    for (cases) |c| {
        for ([_]bool{ true, false }) |bad| {
            const n_blk = 256 / @as(usize, @intCast(c.gt.blockElems().?));
            var raw: [256 * 2]u8 = @splat(0);
            for (0..n_blk) |b| std.mem.writeInt(u16, raw[b * c.blk ..][0..2], 0x3c00, .little);
            if (bad) std.mem.writeInt(u16, raw[(n_blk - 1) * c.blk + c.scale_off ..][0..2], c.bad, .little);
            try tmp.dir.writeFile(io, .{ .sub_path = "weights.bin", .data = raw[0 .. n_blk * c.blk] });
            var gf = GgufFile{ .a = a, .file = try @import("gguf_io.zig").RawFile.open(a, path) };
            defer gf.close();
            const tensor = TensorInfo{
                .name = "w",
                .n_dims = 2,
                .dims = .{ 256, 1, 1, 1 },
                .ggml_type = c.gt,
                .data_offset = 0,
                .byte_len = n_blk * c.blk,
            };
            var dst: [144]u8 = @splat(0xa5);
            if (bad) {
                try t.expectError(error.InvalidTensorSize, Methods.packTensorToQk4_128(&gf, a, tensor, &dst));
                const untouched: [144]u8 = @splat(0xa5);
                try t.expectEqualSlices(u8, &untouched, &dst);
            } else {
                try Methods.packTensorToQk4_128(&gf, a, tensor, &dst);
            }
        }
    }
}
