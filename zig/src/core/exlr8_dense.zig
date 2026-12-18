//! EXLR8 dense and vocabulary matrices: the int64[8] records, formats 1-7 as HF weights (out, in), block checksums.

const std = @import("std");
const Io = std.Io;
const st = @import("safetensors.zig");
const codec = @import("exlr8_codec.zig");
const xxh = @import("xxhash64.zig");
const meta = @import("exlr8_metadata.zig");
const descriptions = @import("exlr8_descriptions.zig");
const job = @import("exlr8_job.zig");

pub const Format = enum(u8) { trellis = 1, int4 = 2, mxfp8 = 3, fp8_block = 4, fp8_row = 5, bf16 = 6, fp32 = 7, fp8_b32 = 8, row_trellis = 9, int8 = 10 };
/// Which channels a tensor-parallel shard splits: none, outputs, or inputs.
pub const Side = enum(u8) { replicated = 0, output = 1, input = 2 };

/// format, out, in, K (trellis only), side, channels per shard, shared input rotation (0 own), solve method.
pub const Record = struct {
    format: Format,
    out: usize,
    in: usize,
    k: u8,
    side: Side,
    channels: usize,
    rotation: u8,
    solve: u8,
    halves: u8 = 0,
    group: u8 = 32,

    pub fn halfWidth(r: Record) u8 {
        return if (r.halves != 0) r.halves else 2 * r.k;
    }

    pub fn parse(t: st.Tensor) !Record {
        if (!t.is(.i64, &.{8})) return error.BadExlr8Record;
        const f = try descriptions.fields(t);
        if (f[3] < -12 or f[3] > 6) return error.BadExlr8Record;
        const r: Record = .{
            .format = std.enums.fromInt(Format, std.math.cast(u8, f[0]) orelse 0) orelse return error.BadExlr8Record,
            .out = std.math.cast(usize, f[1]) orelse return error.BadExlr8Record,
            .in = std.math.cast(usize, f[2]) orelse return error.BadExlr8Record,
            .k = if (f[3] < 0) 0 else std.math.cast(u8, f[3]) orelse return error.BadExlr8Record,
            .halves = if (f[3] < 0) std.math.cast(u8, -f[3]) orelse return error.BadExlr8Record else 0,
            .side = std.enums.fromInt(Side, std.math.cast(u8, f[4]) orelse 9) orelse return error.BadExlr8Record,
            .channels = std.math.cast(usize, f[5]) orelse return error.BadExlr8Record,
            .rotation = std.math.cast(u8, f[6]) orelse return error.BadExlr8Record,
            .solve = std.math.cast(u8, f[7]) orelse return error.BadExlr8Record,
        };
        if (r.k > 6 or r.halves > 12) return error.BadExlr8Record;
        if (r.out == 0 or r.in == 0 or (r.format == .trellis or r.format == .row_trellis) != (r.halfWidth() != 0) or r.halfWidth() > 12 or r.format == .int8) return error.BadExlr8Record;
        return r;
    }

    /// The dense kernels' format number (int4 sharded by input has its own layout); trellis has its own kernels.
    pub fn kernelFormat(r: Record) !u32 {
        return switch (r.format) {
            .trellis => error.TrellisHasItsOwnKernels,
            .int8 => 4096 | @as(u32, r.group) | (if (r.side == .input) @as(u32, 256) else 0),
            .fp8_b32 => if (r.side == .input) 264 else 8,
            .int4 => if (r.side == .input) job.dense_int4_in else @backingInt(r.format),
            else => @backingInt(r.format),
        };
    }

    /// 128-channel blocks on the sharded side (output rows when replicated): one checksum each.
    pub fn blocks(r: Record) usize {
        return std.math.divCeil(usize, if (r.side == .input) r.in else r.out, 128) catch unreachable;
    }
};

/// The data tensors of each format, in checksum order.
pub fn parts(f: Format) []const []const u8 {
    return switch (f) {
        .trellis => &.{ "trellis", "suh", "svh" },
        .row_trellis => &.{ "rows", "suh", "svh" },
        .int8 => &.{ "q8", "s8" },
        .fp8_b32 => &.{ "fp8", "e8m0" },
        .int4 => &.{ "q4", "s4" },
        .mxfp8 => &.{ "fp8", "e8m0" },
        .fp8_block, .fp8_row => &.{ "fp8", "scale" },
        .bf16 => &.{"bf16"},
        .fp32 => &.{"fp32"},
    };
}

pub const files = @import("exlr8_dense_files.zig");
pub const decode = @import("exlr8_dense_decode.zig").decode;
pub const Matrix = struct {
    record: Record,
    data: [3]st.Tensor,
    checksum: ?st.Tensor,
    book: codec.Trellis.Book = .mcg,
    base_verified: bool = false,
    source_file: bool = false,

    /// M.record and its data tensors, every shape checked against the record.
    pub fn get(f: *const st.File, name: []const u8) !Matrix {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const view = try meta.View.parse(arena.allocator(), f.map.memory);
        if (view.meta.contains("rows")) return (try files.Split.fromView(view, arena.allocator(), name)).matrix;
        return fromView(view, arena.allocator(), name);
    }
    pub fn fromView(view: meta.View, arena: std.mem.Allocator, name: []const u8) !Matrix {
        var buf: [512]u8 = undefined;
        const rec = try descriptions.parse(view, arena, name, view.get(try std.fmt.bufPrint(&buf, "{s}.record", .{name})) orelse return error.MissingExlr8Tensor);
        return fromRecord(view, arena, name, rec);
    }
    pub fn fromRecord(view: meta.View, arena: std.mem.Allocator, name: []const u8, rec: Record) !Matrix {
        var buf: [512]u8 = undefined;
        var m: Matrix = .{ .record = rec, .source_file = true, .data = undefined, .checksum = view.get(try std.fmt.bufPrint(&buf, "{s}.checksum", .{name})) };
        for (parts(rec.format), 0..) |part, i| {
            const full = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, part });
            if (i == 0 and (rec.format == .trellis or rec.format == .row_trellis)) {
                const selected = try view.resolve(arena, full, rec.halfWidth(), 1);
                if (selected.ids != null) return error.DenseExlr8MixedCodebook;
                m.data[i] = selected.tensor;
                m.book = selected.single.book;
            } else m.data[i] = view.get(full) orelse return error.MissingExlr8Tensor;
        }
        try m.check();
        return m;
    }

    pub fn check(m: Matrix) !void {
        const r = m.record;
        if (r.format == .int8 and (r.group < 16 or r.group > 128 or !std.math.isPowerOfTwo(r.group))) return error.BadExlr8Group;
        if (r.format == .trellis or r.format == .row_trellis) _ = try codec.Trellis.init(r.halfWidth(), m.book);
        const ok = switch (r.format) {
            .trellis => m.data[0].is(.u8, &.{ std.math.divExact(usize, if (r.side == .input) r.in else r.out, 128) catch return error.BadExlr8Shape, std.math.mul(usize, if (r.side == .input) r.out else r.in, 8 * @as(usize, r.halfWidth())) catch return error.BadExlr8Shape }) and
                m.data[1].is(.f16, &.{r.in}) and m.data[2].is(.f16, &.{r.out}),
            .row_trellis => r.in % 256 == 0 and m.data[0].is(.u8, &.{ r.out, r.in / 256 * 16 * r.halfWidth() }) and
                m.data[1].is(.f16, &.{r.in}) and m.data[2].is(.f16, &.{r.out}),
            .int8 => if (r.side == .input)
                m.data[0].is(.i8, &.{ r.in / 128, r.out, 128 }) and m.data[1].is(.f16, &.{ r.in / 128, r.out, 128 / @as(usize, r.group) })
            else
                m.data[0].is(.i8, &.{ r.out, r.in }) and m.data[1].is(.f16, &.{ r.out, r.in / @as(usize, r.group) }),
            .fp8_b32 => if (r.side == .input)
                m.data[0].is(.u8, &.{ r.in / 128, r.out, 128 }) and m.data[1].is(.u8, &.{ r.in / 128, try std.math.divCeil(usize, r.out, 32), 4 })
            else
                m.data[0].is(.u8, &.{ r.out, r.in }) and m.data[1].is(.u8, &.{ try std.math.divCeil(usize, r.out, 32), try std.math.divCeil(usize, r.in, 32) }),
            .int4 => if (r.side == .input)
                m.data[0].is(.u8, &.{ r.in / 128, r.out, 64 }) and m.data[1].is(.f16, &.{ r.in / 128, r.out, 4 })
            else
                m.data[0].is(.u8, &.{ r.out, r.in / 2 }) and m.data[1].is(.f16, &.{ r.out, r.in / 32 }),
            .mxfp8 => m.data[0].is(.u8, &.{ r.out, r.in }) and m.data[1].is(.u8, &.{ r.out, r.in / 32 }),
            .fp8_block => m.data[0].is(.u8, &.{ r.out, r.in }) and m.data[1].is(.f32, &.{ try std.math.divCeil(usize, r.out, 128), try std.math.divCeil(usize, r.in, 128) }),
            .fp8_row => m.data[0].is(.u8, &.{ r.out, r.in }) and m.data[1].is(.f32, &.{r.out}),
            .bf16 => m.data[0].is(.bf16, &.{ r.out, r.in }),
            .fp32 => m.data[0].is(.f32, &.{ r.out, r.in }),
        };
        const group: usize = switch (r.format) {
            .trellis, .row_trellis => 128,
            .int8 => if (r.side == .input) 128 else r.group,
            .fp8_b32 => if (r.side == .input) 128 else 1,
            .int4, .mxfp8 => if (r.side == .input) 128 else 32,
            else => 1,
        };
        if (!ok or r.in % group != 0 or (r.format == .trellis and r.out % 128 != 0)) return error.BadExlr8Shape;
        if (r.format == .int8) {
            for (m.data[0].bytes) |q| if (q == 128) return error.BadExlr8Int8Code;
            for (0..m.data[1].bytes.len / 2) |i| {
                const scale = f16At(m.data[1], i);
                if (!std.math.isFinite(scale) or scale < 0) return error.BadExlr8Int8Scale;
            }
        }
        if (m.checksum) |c| if (!c.is(.u64, &.{r.blocks()})) return error.BadExlr8Shape;
    }

    fn f16At(t: st.Tensor, i: usize) f32 {
        return @as(f16, @bitCast(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)));
    }
    fn f32At(t: st.Tensor, i: usize) f32 {
        return @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
    }

    /// Rows [row0, row0 + n) of the HF weight (out, in) in fp32, for every format but trellis.
    pub fn rows(m: Matrix, row0: usize, n: usize, out: []f32) !void {
        const r = m.record;
        if (r.format == .trellis) return error.TrellisNeedsCodebook;
        if (r.format == .row_trellis) return @import("exlr8_dense_decode.zig").rowTrellis(m, row0, n, out);
        if (row0 > r.out or n > r.out - row0 or out.len != (std.math.mul(usize, n, r.in) catch return error.BadExlr8Rows)) return error.BadExlr8Rows;
        for (0..n) |ro| for (0..r.in) |i| {
            const o = row0 + ro;
            out[ro * r.in + i] = switch (r.format) {
                .int8 => blk: {
                    const at = if (r.side == .input) ((i / 128) * r.out + o) * 128 + i % 128 else o * r.in + i;
                    const scale = f16At(m.data[1], at / r.group);
                    break :blk @as(f32, @floatFromInt(@as(i8, @bitCast(m.data[0].bytes[at])))) * scale;
                },
                .fp8_b32 => blk: {
                    const at = if (r.side == .input) ((i / 128) * r.out + o) * 128 + i % 128 else o * r.in + i;
                    const sc = if (r.side == .input) ((i / 128) * ((r.out + 31) / 32) + o / 32) * 4 + (i % 128) / 32 else (o / 32) * ((r.in + 31) / 32) + i / 32;
                    break :blk codec.scaleQuantized(codec.e4m3Value(m.data[0].bytes[at]), m.data[1].bytes[sc]);
                },
                .int4 => blk: {
                    const q, const s = if (r.side == .input)
                        .{ m.data[0].bytes[((i / 128) * r.out + o) * 64 + (i % 128) / 2], f16At(m.data[1], ((i / 128) * r.out + o) * 4 + (i % 128) / 32) }
                    else
                        .{ m.data[0].bytes[o * (r.in / 2) + i / 2], f16At(m.data[1], o * (r.in / 32) + i / 32) };
                    const nibble: i32 = if (i % 2 == 0) q & 15 else q >> 4;
                    break :blk @as(f32, @floatFromInt(nibble - 8)) * s;
                },
                .mxfp8 => codec.scaleQuantized(codec.e4m3Value(m.data[0].bytes[o * r.in + i]), m.data[1].bytes[o * (r.in / 32) + i / 32]),
                .fp8_block => codec.e4m3Value(m.data[0].bytes[o * r.in + i]) * f32At(m.data[1], (o / 128) * (std.math.divCeil(usize, r.in, 128) catch unreachable) + i / 128),
                .fp8_row => codec.e4m3Value(m.data[0].bytes[o * r.in + i]) * f32At(m.data[1], o),
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, m.data[0].bytes[2 * (o * r.in + i) ..][0..2], .little)) << 16),
                .fp32 => f32At(m.data[0], o * r.in + i),
                .trellis, .row_trellis => unreachable,
            };
        };
    }

    /// The trellis tiles as E4M3 codes T (in, out); entries are output columns, or input rows on side 2.
    pub fn trellisCodes(m: Matrix, book: *const codec.Codebook, out: []u8) !void {
        const r = m.record;
        if (m.book != .mcg or r.halfWidth() != 2 * r.k) return error.Exlr8NeedsValueDecoder;
        if (r.format != .trellis or out.len != r.in * r.out) return error.BadExlr8Rows;
        const entry = m.data[0].dim(1);
        if (r.side == .input) {
            for (0..r.in / 128) |g| try codec.decodeRun(book, r.k, .in_major, m.data[0].bytes[g * entry ..][0..entry], 128, r.out, out[g * 128 * r.out ..][0 .. 128 * r.out]);
            return;
        }
        var cols: [128 * 128]u8 = undefined;
        for (0..r.out / 128) |g| for (0..r.in / 128) |b| {
            const tiles = 64 * codec.tileBytes(r.k);
            try codec.decodeRun(book, r.k, .out_major, m.data[0].bytes[g * entry + b * tiles ..][0..tiles], 128, 128, &cols);
            for (0..128) |row| @memcpy(out[(b * 128 + row) * r.out + g * 128 ..][0..128], cols[row * 128 ..][0..128]);
        };
    }

    pub fn suh(m: Matrix, out: []f32) void {
        for (out, 0..) |*v, i| v.* = f16At(m.data[1], i);
    }
    pub fn svh(m: Matrix, out: []f32) void {
        for (out, 0..) |*v, i| v.* = f16At(m.data[2], i);
    }

    /// Every stored block checksum against xxhash64 of the bytes the format names; false on the first mismatch.
    pub fn verify(m: Matrix) !bool {
        if (m.base_verified) return true;
        const c = m.checksum orelse return error.NoExlr8Checksums;
        const r = m.record;
        for (0..r.blocks()) |b| {
            var x = xxh.Hasher.init(0);
            switch (r.format) {
                .trellis => {
                    const own: usize, const other: usize = if (r.side == .input) .{ 1, 2 } else .{ 2, 1 };
                    x.update(rowBytes(m.data[0], b, 1));
                    x.update(rowBytes(m.data[own], 128 * b, 128));
                    x.update(m.data[other].bytes);
                },
                .fp8_block => {
                    x.update(rowBytes(m.data[0], 128 * b, 128));
                    x.update(rowBytes(m.data[1], b, 1));
                },
                .row_trellis => {
                    x.update(rowBytes(m.data[0], 128 * b, 128));
                    x.update(rowBytes(m.data[2], 128 * b, 128));
                    x.update(m.data[1].bytes);
                },
                .fp8_b32 => if (r.side == .input) {
                    x.update(rowBytes(m.data[0], b, 1));
                    x.update(rowBytes(m.data[1], b, 1));
                } else {
                    x.update(rowBytes(m.data[0], 128 * b, 128));
                    x.update(rowBytes(m.data[1], 4 * b, 4));
                },
                .int4, .int8 => if (r.side == .input) {
                    x.update(rowBytes(m.data[0], b, 1));
                    x.update(rowBytes(m.data[1], b, 1));
                } else for (parts(r.format), 0..) |_, i| x.update(rowBytes(m.data[i], 128 * b, 128)),
                else => for (parts(r.format), 0..) |_, i| x.update(rowBytes(m.data[i], 128 * b, 128)),
            }
            if (x.final() != std.mem.readInt(u64, c.bytes[8 * b ..][0..8], .little)) return false;
        }
        return true;
    }
};

/// Rows [row, row + n) of a tensor along its first dimension, both ends clipped to its rows.
fn rowBytes(t: st.Tensor, row: usize, n: usize) []const u8 {
    const stride = t.bytes.len / t.dim(0);
    const end = @min(row + n, t.dim(0));
    return t.bytes[@min(row, end) * stride .. end * stride];
}

/// Tensors stored as shipped (norms, biases, router corrections): every name no matrix owns, in header order.
pub fn plainNames(gpa: std.mem.Allocator, f: *const st.File) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const allocator = arena.allocator();
    const view = try meta.View.parse(allocator, f.map.memory);
    var excluded: std.StringHashMapUnmanaged(void) = .empty;
    var buf: [512]u8 = undefined;
    for (f.names.keys()) |key| if (std.mem.endsWith(u8, key, ".record")) {
        const base = key[0 .. key.len - 7];
        const matrix = if (view.meta.contains("rows")) (try files.Split.fromView(view, allocator, base)).matrix else try Matrix.fromView(view, allocator, base);
        try excluded.put(allocator, key, {});
        try excluded.put(allocator, try allocator.dupe(u8, try std.fmt.bufPrint(&buf, "{s}.checksum", .{base})), {});
        for (parts(matrix.record.format), 0..) |_, i| for (f.names.keys()) |name| {
            const tensor = f.get(name).?;
            if (tensor.bytes.ptr == matrix.data[i].bytes.ptr and tensor.bytes.len == matrix.data[i].bytes.len)
                try excluded.put(allocator, name, {});
        };
    };
    for (f.names.keys()) |key| {
        if (!std.mem.startsWith(u8, key, "__pad.") and !excluded.contains(key)) try out.append(gpa, key);
    }
    return out.toOwnedSlice(gpa);
}

/// Every matrix name in a dense or vocabulary file (tensors named M.record), in header order.
pub fn names(gpa: std.mem.Allocator, f: *const st.File) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(gpa);
    for (f.names.keys()) |k| if (std.mem.endsWith(u8, k, ".record")) try out.append(gpa, k[0 .. k.len - ".record".len]);
    return out.toOwnedSlice(gpa);
}

test "records parse every field and refuse an unknown format, side or a trellis without a width" {
    var bytes: [64]u8 = undefined;
    const fields = [8]i64{ 1, 16384, 2048, 4, 1, 256, 2, 1 };
    for (fields, 0..) |v, i| std.mem.writeInt(i64, bytes[8 * i ..][0..8], v, .little);
    var t: st.Tensor = .{ .dtype = .i64, .rank = 1, .shape = .{ 8, 1, 1, 1, 1 }, .bytes = &bytes };
    const r = try Record.parse(t);
    try std.testing.expectEqual(Format.trellis, r.format);
    try std.testing.expectEqual(@as(usize, 128), r.blocks());
    try std.testing.expectEqual(@as(u8, 2), r.rotation);
    std.mem.writeInt(i64, bytes[32..40], 2, .little);
    try std.testing.expectEqual(@as(usize, 16), (try Record.parse(t)).blocks());
    std.mem.writeInt(i64, bytes[0..8], 99, .little);
    try std.testing.expectError(error.BadExlr8Record, Record.parse(t));
    std.mem.writeInt(i64, bytes[0..8], 6, .little);
    try std.testing.expectError(error.BadExlr8Record, Record.parse(t));
    t.bytes = bytes[0..56];
    t.shape[0] = 7;
    try std.testing.expectError(error.BadExlr8Record, Record.parse(t));
}

test "an fp32 matrix (format 7, which the GLM-5.3 release does not use) reads as stored and checks its blocks" {
    var vals: [2 * 32]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25 - 3;
    const data = std.mem.sliceAsBytes(&vals);
    var rec: [64]u8 = undefined;
    for ([8]i64{ 7, 2, 32, 0, 0, 0, 0, 0 }, 0..) |v, i| std.mem.writeInt(i64, rec[8 * i ..][0..8], v, .little);
    var sum: [8]u8 = undefined;
    std.mem.writeInt(u64, &sum, xxh.hash(0, data), .little);
    const m: Matrix = .{
        .record = try Record.parse(.{ .dtype = .i64, .rank = 1, .shape = .{ 8, 1, 1, 1, 1 }, .bytes = &rec }),
        .data = .{ .{ .dtype = .f32, .rank = 2, .shape = .{ 2, 32, 1, 1, 1 }, .bytes = data }, undefined, undefined },
        .checksum = .{ .dtype = .u64, .rank = 1, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = &sum },
    };
    try m.check();
    var out: [64]f32 = undefined;
    try m.rows(0, 2, &out);
    try std.testing.expectEqualSlices(f32, &vals, &out);
    try std.testing.expect(try m.verify());
    sum[0] ^= 1;
    try std.testing.expect(!try m.verify());
}

/// A trellis record sharded by input with out = 2^60 (`out * 16 * k` is 2^64), beside tensors a file could hold.
fn checkWrapped() !void {
    var rec: [64]u8 = undefined;
    for ([8]i64{ 1, 1 << 60, 128, 1, 2, 0, 0, 0 }, 0..) |v, i| std.mem.writeInt(i64, rec[8 * i ..][0..8], v, .little);
    const scales: [256]u8 = @splat(0);
    const m: Matrix = .{
        .record = try Record.parse(.{ .dtype = .i64, .rank = 1, .shape = .{ 8, 1, 1, 1, 1 }, .bytes = &rec }),
        .data = .{
            .{ .dtype = .u8, .rank = 2, .shape = .{ 1, 0, 1, 1, 1 }, .bytes = &.{} },
            .{ .dtype = .f16, .rank = 1, .shape = .{ 128, 1, 1, 1, 1 }, .bytes = &scales },
            .{ .dtype = .f16, .rank = 1, .shape = .{ 128, 1, 1, 1, 1 }, .bytes = &scales },
        },
        .checksum = null,
    };
    try std.testing.expectError(error.BadExlr8Shape, m.check());
}

// In a child: if check's trellis width `out * 16 * k` is unchecked, a safe build panics and only this test fails
test "a trellis record whose row width wraps past 2^64 is refused, not compared at the wrapped width" {
    try std.testing.expectEqual(@import("sys").isolate.Outcome.passed, try @import("sys").isolate.run(checkWrapped, .{}));
}

/// An fp32 record sharded by input, 300 inputs over one output row: checksum blocks 1 and 2 start past that row.
fn verifyPastRows() !void {
    var vals: [300]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(i);
    const data = std.mem.sliceAsBytes(&vals);
    var rec: [64]u8 = undefined;
    for ([8]i64{ 7, 1, 300, 0, 2, 0, 0, 0 }, 0..) |v, i| std.mem.writeInt(i64, rec[8 * i ..][0..8], v, .little);
    var sums: [24]u8 = @splat(0);
    std.mem.writeInt(u64, sums[0..8], xxh.hash(0, data), .little);
    const m: Matrix = .{
        .record = try Record.parse(.{ .dtype = .i64, .rank = 1, .shape = .{ 8, 1, 1, 1, 1 }, .bytes = &rec }),
        .data = .{ .{ .dtype = .f32, .rank = 2, .shape = .{ 1, 300, 1, 1, 1 }, .bytes = data }, undefined, undefined },
        .checksum = .{ .dtype = .u64, .rank = 1, .shape = .{ 3, 1, 1, 1, 1 }, .bytes = &sums },
    };
    try m.check();
    try std.testing.expect(!try m.verify());
}

// In a child: if a block's first row is not clipped to the tensor, a safe build panics and only this test fails
test "an input-sharded row-major matrix wider than it is tall hashes nothing past its rows and does not verify" {
    try std.testing.expectEqual(@import("sys").isolate.Outcome.passed, try @import("sys").isolate.run(verifyPastRows, .{}));
}
