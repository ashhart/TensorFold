//! Clean-room Metal launchers for BF16-in/BF16-out `utq.v1`, `int8_gs64` and BF16 projections at any row count.

const std = @import("std");
const utq = @import("core").utq;
const layout = @import("layout.zig");
const sources = @import("kernel_sources");
const proj = @import("proj.zig");

pub const dense_source: []const u8 = sources.core_utq_proj;
pub const aux_source: []const u8 = sources.core_utq_aux;
/// Accumulation is 16 contiguous K chunks at every shape below, so all of them give identical bits.
pub const Shape = enum {
    /// One SIMD group per chunk, one row per group: the shortest dependent chains.
    narrow,
    /// One SIMD group per chunk, eight rows per group.
    quick,
    /// Four chunks per SIMD group, sixteen rows per group: the most work per decoded weight.
    wide,

    pub fn threads(s: Shape) usize {
        return if (s == .wide) 128 else 512;
    }

    pub fn rows(s: Shape) usize {
        return switch (s) {
            .narrow => 1,
            .quick => 8,
            .wide => layout.wide_rows,
        };
    }

    pub fn denseRows(s: Shape) usize {
        return if (s == .wide) layout.dense_rows else s.rows();
    }

    /// Threadgroup bytes of the chunk sums a quick or wide group folds.
    pub fn sumBytes(s: Shape) usize {
        return s.threads() * s.rows() * 4;
    }

    /// The fastest shape on `groups` 32-output groups per row, from M5 Ultra dispatch times.
    pub fn pick(rows_: usize, groups: usize) Shape {
        const work = rows_ * groups;
        if (rows_ == 1 or work <= 128) return .narrow;
        return if (work < 8192) .quick else .wide;
    }
};
/// Largest padded input a narrow group rotates in threadgroup memory; wider inputs take a quick group.
pub const narrow_k_max: usize = 8192;

/// A sibling may read the previous rotation only during one immutable input span.
pub const Rotation = struct {
    input: u64,
    signs: u64,
    scratch: u64,
    rows: usize,
    k: usize,
    n_cb: usize,

    pub fn matches(key: Rotation, saved: ?Rotation) bool {
        return std.meta.eql(key, saved orelse return false);
    }
};

pub fn dispatchRotation(enc: anytype, k_pad: usize, rows: usize) void {
    const blocks = k_pad / utq.format.hadamard_block;
    const groups = (blocks + layout.rot_blocks - 1) / layout.rot_blocks;
    enc.dispatchGroups(.{ .width = groups, .height = rows, .depth = 1 }, .{ .width = 32 * layout.rot_blocks, .height = 1, .depth = 1 });
    enc.barrier();
}

/// One trellis code: half-bit rate and pinned codebook.
pub const Code = struct {
    bpw_x2: u8,
    cb: utq.CodebookId,

    pub fn eql(a: Code, b: Code) bool {
        return a.bpw_x2 == b.bpw_x2 and a.cb == b.cb;
    }
};

/// Exact C-ABI argument layout matching `UtqDenseArgs` in `utq_proj.metal`.
pub const DenseArgs = extern struct {
    n_rt: u32,
    n_cb: u32,
    eff_n: u32,
    eff_k: u32,
    rows: u32,
    bpw_x2: u32,
    cb_shift: u32,
    lut_off: u32,
    y_stride: u32,
    pad: [3]u32 = @splat(0),
};

/// Exact C-ABI argument layout matching `UtqAuxArgs` in `utq_aux.metal`.
pub const AuxArgs = extern struct {
    n: u32,
    k: u32,
    rows: u32,
    y_stride: u32,
};

comptime {
    if (@sizeOf(DenseArgs) != 48 or @sizeOf(AuxArgs) != 16) @compileError("UTQ dense argument ABI mismatch");
}

pub fn cast(v: usize) !u32 {
    return std.math.cast(u32, v) orelse return error.InvalidUtqDispatch;
}

/// Validates a projection shape, its code and its output stride before any index reaches the shader.
pub fn makeDenseArgs(n_rt: usize, n_cb: usize, eff_n: usize, eff_k: usize, rows: usize, code: Code, y_stride: usize) !DenseArgs {
    const p = try proj.makeProjArgs(n_rt, n_cb, eff_n, rows, code.bpw_x2, code.cb);
    _ = try proj.makeRotArgs(eff_k, n_cb * utq.format.tile_cols, rows);
    if (y_stride < eff_n) return error.InvalidUtqDispatch;
    return .{
        .n_rt = p.n_rt,
        .n_cb = p.n_cb,
        .eff_n = p.eff_n,
        .eff_k = try cast(eff_k),
        .rows = p.rows,
        .bpw_x2 = p.bpw_x2,
        .cb_shift = p.cb_shift,
        .lut_off = p.lut_off,
        .y_stride = try cast(y_stride),
    };
}

/// Weight encodings the auxiliary kernels read; both share one accumulation order.
pub const AuxKind = enum { int8_gs64, bf16 };

/// Validates an auxiliary projection shape and its output stride.
pub fn makeAuxArgs(kind: AuxKind, n: usize, k: usize, rows: usize, y_stride: usize) !AuxArgs {
    if (n == 0 or k == 0 or rows == 0 or k % @as(usize, if (kind == .bf16) 8 else 64) != 0 or y_stride < n) return error.InvalidUtqDispatch;
    _ = try cast(std.math.mul(usize, n, k) catch return error.InvalidUtqDispatch);
    return .{ .n = try cast(n), .k = try cast(k), .rows = try cast(rows), .y_stride = try cast(y_stride) };
}

/// BF16 rotation scratch a wide projection of `rows` rows reads.
pub const rotBytes = @import("layout.zig").rotBytes;

/// Prefixes `source` with the constants that specialize its tile decode for `code`.
pub fn specialize(a: std.mem.Allocator, source: []const u8, code: Code) ![]u8 {
    if (!layout.supportedRateCodebook(utq, code.bpw_x2, code.cb)) return error.InvalidRateCodebook;
    return std.fmt.allocPrint(a, "#define UTQ_X2 {d}u\n#define UTQ_SHIFT {d}u\n#define UTQ_LUT {d}u\n{s}", .{ code.bpw_x2, code.cb.shift(), code.cb.offset(), source });
}

/// Parameterized dense and auxiliary pipelines, specialized for every trellis code a checkpoint stores.
pub fn DenseFor(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Ref = struct { buf: M.Buffer, off: usize = 0 };
        /// One dense trellis matrix as the store maps it.
        pub const Matrix = struct {
            words: Ref,
            scales: Ref,
            signs: Ref,
            code: Code,
            n_rt: usize,
            n_cb: usize,
            eff_n: usize,
            eff_k: usize,
        };
        const Entry = struct { code: Code, rot: M.Pipeline, rows: M.Pipeline, wide: M.Pipeline };

        a: std.mem.Allocator,
        entries: std.ArrayList(Entry) = .empty,
        /// Narrow and wide pipelines per `AuxKind`.
        aux: [2][2]M.Pipeline,
        /// Tests pin one group shape; serving picks it per dispatch.
        shape: ?Shape = null,

        pub fn load(a: std.mem.Allocator, device: M.Device, codes: []const Code) !Self {
            const lib = try M.Library.fromSource(device, aux_source, M.CompileOptions.mlx());
            defer lib.deinit();
            var aux: [2][2]M.Pipeline = undefined;
            const names = [_][]const u8{ "utq_int8_rows", "utq_int8_wide", "utq_bf16_rows", "utq_bf16_wide" };
            var made: usize = 0;
            errdefer for (0..made) |i| aux[i / 2][i % 2].deinit();
            for (names, 0..) |name, i| {
                aux[i / 2][i % 2] = try M.Pipeline.init(device, lib, name, false);
                made += 1;
                if (aux[i / 2][i % 2].maxThreads() < Shape.quick.threads()) return error.Gate5LimitsFailed;
            }
            var out: Self = .{ .a = a, .aux = aux };
            errdefer out.dropEntries();
            for (codes) |code| if (out.find(code) == null) try out.add(device, code);
            return out;
        }

        fn add(s: *Self, device: M.Device, code: Code) !void {
            const text = try specialize(s.a, dense_source, code);
            defer s.a.free(text);
            const lib = try M.Library.fromSource(device, text, M.CompileOptions.mlx());
            defer lib.deinit();
            const rot = try M.Pipeline.init(device, lib, "utq_rot_rows", false);
            errdefer rot.deinit();
            const rows = try M.Pipeline.init(device, lib, "utq_dense_rows", false);
            errdefer rows.deinit();
            const wide = try M.Pipeline.init(device, lib, "utq_dense_wide", false);
            errdefer wide.deinit();
            if (rows.maxThreads() < Shape.narrow.threads() or wide.maxThreads() < Shape.quick.threads()) return error.Gate5LimitsFailed;
            try s.entries.append(s.a, .{ .code = code, .rot = rot, .rows = rows, .wide = wide });
        }

        fn dropEntries(s: *Self) void {
            for (s.entries.items) |e| {
                e.wide.deinit();
                e.rows.deinit();
                e.rot.deinit();
            }
            s.entries.deinit(s.a);
        }

        pub fn deinit(s: *Self) void {
            s.dropEntries();
            for (s.aux) |pair| for (pair) |pipe| pipe.deinit();
            s.* = undefined;
        }

        fn find(s: *const Self, code: Code) ?*const Entry {
            for (s.entries.items) |*e| if (e.code.eql(code)) return e;
            return null;
        }

        fn shapeOf(s: *const Self, w: Matrix, rows: usize) Shape {
            const picked = s.shape orelse Shape.pick(rows, w.n_rt);
            return if (picked == .narrow and w.n_cb * utq.format.tile_cols > narrow_k_max) .quick else picked;
        }

        /// Rotates `rows` BF16 rows by the signs of `w` into `out`, which holds `rotBytes`.
        pub fn rotate(s: *const Self, enc: M.ComputeEncoder, w: Matrix, x: Ref, out: Ref, rows: usize) !void {
            const e = s.find(w.code) orelse return error.InvalidRateCodebook;
            const k_pad = w.n_cb * utq.format.tile_cols;
            enc.setPipeline(e.rot);
            inline for (.{ x, w.signs, out }, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
            enc.setValue(try proj.makeRotArgs(w.eff_k, k_pad, rows), 3);
            dispatchRotation(enc, k_pad, rows);
        }

        /// Projects `rows` BF16 rows; `rot` holds `rotBytes` of BF16 scratch for the shapes that share it.
        pub fn encode(s: *const Self, enc: M.ComputeEncoder, w: Matrix, lut: Ref, x: Ref, y: Ref, rows: usize, y_stride: usize, rot: ?Ref) !void {
            try s.encodeShared(enc, w, lut, x, y, rows, y_stride, rot, null);
        }

        pub fn encodeShared(s: *const Self, enc: M.ComputeEncoder, w: Matrix, lut: Ref, x: Ref, y: Ref, rows: usize, y_stride: usize, rot: ?Ref, saved: ?*?Rotation) !void {
            const e = s.find(w.code) orelse return error.InvalidRateCodebook;
            const args = try makeDenseArgs(w.n_rt, w.n_cb, w.eff_n, w.eff_k, rows, w.code, y_stride);
            const k_pad = w.n_cb * utq.format.tile_cols;
            const shape = s.shapeOf(w, rows);
            if (shape == .narrow) {
                enc.setPipeline(e.rows);
                inline for (.{ w.words, w.scales, w.signs, lut, x, y }, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
                enc.setValue(args, 6);
                enc.setThreadgroupMemory(k_pad * 2, 0);
                enc.dispatchGroups(.{ .width = w.n_rt, .height = rows, .depth = 1 }, .{ .width = shape.threads(), .height = 1, .depth = 1 });
                enc.barrier();
                return;
            }
            const scratch = rot orelse return error.InvalidUtqDispatch;
            if (saved) |cache| {
                const key: Rotation = .{
                    .input = x.buf.gpuAddress() + x.off,
                    .signs = w.signs.buf.gpuAddress() + w.signs.off,
                    .scratch = scratch.buf.gpuAddress() + scratch.off,
                    .rows = rows,
                    .k = w.eff_k,
                    .n_cb = w.n_cb,
                };
                if (!key.matches(cache.*)) {
                    cache.* = null;
                    try s.rotate(enc, w, x, scratch, rows);
                    cache.* = key;
                }
            } else try s.rotate(enc, w, x, scratch, rows);
            enc.setPipeline(e.wide);
            inline for (.{ w.words, w.scales, scratch, lut, y }, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
            enc.setValue(args, 5);
            enc.setThreadgroupMemory(shape.threads() * shape.denseRows() * @sizeOf(f32), 0);
            enc.dispatchGroups(.{ .width = w.n_rt, .height = std.math.divCeil(usize, rows, shape.denseRows()) catch unreachable, .depth = 1 }, .{ .width = shape.threads(), .height = 1, .depth = 1 });
            enc.barrier();
        }

        /// Projects BF16 rows through an auxiliary matrix; BF16 weights bind their own buffer as unread scales.
        pub fn encodeAux(s: *const Self, enc: M.ComputeEncoder, kind: AuxKind, w: Ref, scales: Ref, x: Ref, y: Ref, args: AuxArgs) void {
            const groups = (args.n + 31) / 32;
            const shape = s.shape orelse Shape.pick(args.rows, groups);
            enc.setPipeline(s.aux[@backingInt(kind)][@intFromBool(shape != .narrow)]);
            inline for (.{ w, scales, x, y }, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
            enc.setValue(args, 4);
            if (shape != .narrow) enc.setThreadgroupMemory(shape.sumBytes(), 0);
            const high = std.math.divCeil(usize, args.rows, shape.rows()) catch unreachable;
            enc.dispatchGroups(.{ .width = groups, .height = high, .depth = 1 }, .{ .width = shape.threads(), .height = 1, .depth = 1 });
            enc.barrier();
        }
    };
}

test "utq metal dense host: argument guards, specialization text, and scratch sizes" {
    const code: Code = .{ .bpw_x2 = 10, .cb = .gauss1024_i8 };
    const p = try makeDenseArgs(16, 256, 512, 2048, 3, code, 512);
    try std.testing.expectEqual(@as(u32, 640), p.lut_off);
    try std.testing.expectError(error.InvalidUtqDispatch, makeDenseArgs(16, 256, 512, 2048, 3, code, 511));
    try std.testing.expectError(error.InvalidUtqDispatch, makeDenseArgs(16, 256, 512, 2049, 3, code, 512));
    try std.testing.expectError(error.InvalidRateCodebook, specialize(std.testing.allocator, "", .{ .bpw_x2 = 5, .cb = .gauss1024_i8 }));
    const text = try specialize(std.testing.allocator, "x", code);
    defer std.testing.allocator.free(text);
    try std.testing.expectEqualStrings("#define UTQ_X2 10u\n#define UTQ_SHIFT 22u\n#define UTQ_LUT 640u\nx", text);
    try std.testing.expectError(error.InvalidUtqDispatch, makeAuxArgs(.int8_gs64, 4, 100, 1, 4));
    try std.testing.expectEqual(@as(u32, 8192), (try makeAuxArgs(.int8_gs64, 4, 8192, 1, 4)).k);
    try std.testing.expectEqual(@as(u32, 104), (try makeAuxArgs(.bf16, 4, 104, 1, 4)).k);
    try std.testing.expectEqual(@as(usize, 8192), Shape.wide.sumBytes());
    try std.testing.expectEqual(@as(usize, 16384), Shape.quick.sumBytes());
    try std.testing.expectEqual(Shape.quick, Shape.pick(8, 256));
    try std.testing.expectEqual(Shape.narrow, Shape.pick(1, 7760));
    try std.testing.expectEqual(Shape.wide, Shape.pick(512, 256));
    try std.testing.expectEqual(@as(usize, 3 * 2048 * 2), try rotBytes(2048, 3));
}

test "rotation reuse is scoped to the same input, signs, shape and scratch" {
    const Spy = struct {
        pub const Pipeline = enum { rotate, narrow, wide };
        pub const Buffer = struct {
            address: u64,

            pub fn gpuAddress(b: Buffer) u64 {
                return b.address;
            }
        };

        pub const ComputeEncoder = *@This();
        rotations: usize = 0,
        products: usize = 0,

        pub fn setPipeline(s: *@This(), pipe: Pipeline) void {
            if (pipe == .rotate) s.rotations += 1 else s.products += 1;
        }

        pub fn setBuffer(_: *@This(), _: Buffer, _: usize, _: usize) void {}
        pub fn setThreadgroupMemory(_: *@This(), _: usize, _: usize) void {}
        pub fn setValue(_: *@This(), _: anytype, _: usize) void {}
        pub fn dispatchGroups(_: *@This(), _: anytype, _: anytype) void {}
        pub fn barrier(_: *@This()) void {}
    };
    const code: Code = .{ .bpw_x2 = 8, .cb = .gauss1024_i8 };
    const D = DenseFor(Spy);
    const a = std.testing.allocator;
    var d: D = .{ .a = a, .aux = undefined, .shape = .wide };
    defer d.entries.deinit(a);
    try d.entries.append(a, .{ .code = code, .rot = .rotate, .rows = .narrow, .wide = .wide });
    const buf: D.Ref = .{ .buf = .{ .address = 4096 } };
    var m: D.Matrix = .{ .words = buf, .scales = buf, .signs = buf, .code = code, .n_rt = 2, .n_cb = 32, .eff_n = 64, .eff_k = 256 };
    var spy: Spy = .{};
    var saved: ?Rotation = null;
    var input = buf;
    var scratch = buf;
    for (0..3) |i| {
        m.words.off = 1024 * i;
        try d.encodeShared(&spy, m, buf, input, buf, 33, 192, scratch, &saved);
    }
    try std.testing.expectEqual(@as(usize, 1), spy.rotations);
    try std.testing.expectEqual(@as(usize, 3), spy.products);
    for (0..8) |i| {
        switch (i) {
            0 => m.signs.off += 4,
            1 => m.signs.buf.address += 4096,
            2 => input.off += 2,
            3 => m.eff_k -= 1,
            4 => m.n_cb += 16,
            5 => scratch.off += 256,
            6 => {},
            7 => saved = null,
            else => unreachable,
        }
        try d.encodeShared(&spy, m, buf, input, buf, if (i >= 6) 32 else 33, 192, scratch, &saved);
        try std.testing.expectEqual(i + 2, spy.rotations);
    }
}
