//! Clean-room Metal `utq.v1` rotation and packed trellis projection launchers with checked C-ABI parameters.

const std = @import("std");
const utq = @import("core").utq;
const layout = @import("layout.zig");
const sources = @import("kernel_sources");

pub const shader_source: []const u8 = sources.core_utq_proj;
pub const kernel_rot = "utq_rot_bf16";
pub const kernel_proj = "utq_proj_bf16";
pub const tg_threads: usize = 128;
pub const tg_memory_bytes: usize = 512;

/// Exact C-ABI argument layout matching `UtqRotArgs` in `utq_proj.metal`.
pub const RotArgs = extern struct {
    orig_k: u32,
    k_pad: u32,
    rows: u32,
    pad0: u32 = 0,
};

/// Exact C-ABI argument layout matching `UtqProjArgs` in `utq_proj.metal`.
pub const ProjArgs = extern struct {
    n_rt: u32,
    n_cb: u32,
    eff_n: u32,
    rows: u32,
    bpw_x2: u32,
    cb_shift: u32,
    lut_off: u32,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(RotArgs) != 16 or @alignOf(RotArgs) != 4) @compileError("UtqRotArgs ABI mismatch");
    if (@sizeOf(ProjArgs) != 32 or @alignOf(ProjArgs) != 4) @compileError("UtqProjArgs ABI mismatch");
}

fn checkU32Mul(a: usize, b: usize) !u32 {
    const p = std.math.mul(usize, a, b) catch return error.InvalidUtqDispatch;
    return std.math.cast(u32, p) orelse return error.InvalidUtqDispatch;
}

/// Validates input-rotation dimensions and shader u32 index products before GPU dispatch.
pub fn makeRotArgs(orig_k: usize, k_pad: usize, rows: usize) !RotArgs {
    if (rows == 0 or k_pad == 0 or (k_pad % utq.format.hadamard_block) != 0) return error.InvalidUtqDispatch;
    if (orig_k == 0 or orig_k > k_pad) return error.InvalidUtqDispatch;
    _ = try checkU32Mul(rows, orig_k);
    _ = try checkU32Mul(rows, k_pad);
    return .{
        .orig_k = std.math.cast(u32, orig_k) orelse return error.InvalidUtqDispatch,
        .k_pad = std.math.cast(u32, k_pad) orelse return error.InvalidUtqDispatch,
        .rows = std.math.cast(u32, rows) orelse return error.InvalidUtqDispatch,
    };
}

/// Validates packed trellis projection dimensions, `(bpw_x2, codebook)`, and shader u32 index products.
pub fn makeProjArgs(n_rt: usize, n_cb: usize, eff_n: usize, rows: usize, bpw_x2: u8, cb: utq.CodebookId) !ProjArgs {
    if (!layout.supportedRateCodebook(utq, bpw_x2, cb)) return error.InvalidRateCodebook;
    if (rows == 0 or n_rt == 0 or n_cb == 0 or eff_n == 0) return error.InvalidUtqDispatch;
    const n_pad = std.math.mul(usize, n_rt, utq.format.tile_rows) catch return error.InvalidUtqDispatch;
    if (eff_n > n_pad) return error.InvalidUtqDispatch;
    const k_pad = std.math.mul(usize, n_cb, utq.format.tile_cols) catch return error.InvalidUtqDispatch;
    if ((k_pad % utq.format.hadamard_block) != 0) return error.InvalidUtqDispatch;
    const tiles = try checkU32Mul(n_rt, n_cb);
    _ = try checkU32Mul(tiles, utq.format.tileWords(bpw_x2));
    _ = try checkU32Mul(rows, k_pad);
    _ = try checkU32Mul(rows, eff_n);
    return .{
        .n_rt = std.math.cast(u32, n_rt) orelse return error.InvalidUtqDispatch,
        .n_cb = std.math.cast(u32, n_cb) orelse return error.InvalidUtqDispatch,
        .eff_n = std.math.cast(u32, eff_n) orelse return error.InvalidUtqDispatch,
        .rows = std.math.cast(u32, rows) orelse return error.InvalidUtqDispatch,
        .bpw_x2 = bpw_x2,
        .cb_shift = cb.shift(),
        .lut_off = @intCast(cb.offset()),
    };
}

/// Parameterized Metal projection pipeline pair suitable for live Metal and CPU host stubs.
pub fn PipelinesFor(comptime M: type) type {
    return struct {
        const Self = @This();

        pub const Ref = struct {
            buf: M.Buffer,
            off: usize = 0,
        };

        rot: M.Pipeline,
        proj: M.Pipeline,

        /// Compiles `utq_proj.metal` and builds `utq_rot_bf16` and `utq_proj_bf16` pipelines.
        pub fn load(device: M.Device) !Self {
            return loadSource(device, shader_source);
        }

        /// Compiles an explicit Metal source string (used by planted contract controls).
        pub fn loadSource(device: M.Device, src: []const u8) !Self {
            const lib = try M.Library.fromSource(device, src, M.CompileOptions.mlx());
            defer lib.deinit();
            const rot = try M.Pipeline.init(device, lib, kernel_rot, false);
            errdefer rot.deinit();
            const proj = try M.Pipeline.init(device, lib, kernel_proj, false);
            errdefer proj.deinit();
            return .{ .rot = rot, .proj = proj };
        }

        pub fn deinit(self: Self) void {
            self.proj.deinit();
            self.rot.deinit();
        }

        /// Verifies compiled pipeline thread and static threadgroup-memory limits against declared 512 B bound.
        pub fn checkCompiledLimits(self: Self) !void {
            if (self.rot.maxThreads() < tg_threads or self.rot.staticThreadgroupBytes() > tg_memory_bytes) return error.Gate5LimitsFailed;
            if (self.proj.maxThreads() < tg_threads or self.proj.staticThreadgroupBytes() > tg_memory_bytes) return error.Gate5LimitsFailed;
        }

        /// Encodes BF16 `signs * FWHT-128` input rotation on `enc`.
        pub fn encodeRotate(
            self: Self,
            enc: M.ComputeEncoder,
            x_in: Ref,
            signs: Ref,
            x_rot: Ref,
            args: RotArgs,
        ) void {
            enc.setPipeline(self.rot);
            enc.setBuffer(x_in.buf, x_in.off, 0);
            enc.setBuffer(signs.buf, signs.off, 1);
            enc.setBuffer(x_rot.buf, x_rot.off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(
                .{ .width = args.k_pad / utq.format.hadamard_block, .height = args.rows, .depth = 1 },
                .{ .width = tg_threads, .height = 1, .depth = 1 },
            );
        }

        /// Encodes packed `utq.v1` trellis projection over pre-rotated BF16 scratch on `enc`.
        pub fn encodeProject(
            self: Self,
            enc: M.ComputeEncoder,
            words: Ref,
            scales: Ref,
            x_rot: Ref,
            lut_i8: Ref,
            y_out: Ref,
            args: ProjArgs,
        ) void {
            enc.setPipeline(self.proj);
            enc.setBuffer(words.buf, words.off, 0);
            enc.setBuffer(scales.buf, scales.off, 1);
            enc.setBuffer(x_rot.buf, x_rot.off, 2);
            enc.setBuffer(lut_i8.buf, lut_i8.off, 3);
            enc.setBuffer(y_out.buf, y_out.off, 4);
            enc.setValue(args, 5);
            enc.dispatchGroups(
                .{ .width = args.n_rt, .height = args.rows, .depth = 1 },
                .{ .width = tg_threads, .height = 1, .depth = 1 },
            );
        }
    };
}

test "utq metal proj host: ABI layouts, u32 overflow guards, and dispatch validation" {
    const rot = try makeRotArgs(190, 256, 4);
    try std.testing.expectEqual(@as(u32, 190), rot.orig_k);
    try std.testing.expectEqual(@as(u32, 256), rot.k_pad);
    try std.testing.expectError(error.InvalidUtqDispatch, makeRotArgs(0, 128, 1));
    try std.testing.expectError(error.InvalidUtqDispatch, makeRotArgs(129, 128, 1));
    try std.testing.expectError(error.InvalidUtqDispatch, makeRotArgs(64, 64, 1));
    try std.testing.expectError(error.InvalidUtqDispatch, makeRotArgs(128, 128, 0x0400_0000));

    const p = try makeProjArgs(2, 32, 45, 4, 6, .gauss128_i8);
    try std.testing.expectEqual(@as(u32, 45), p.eff_n);
    try std.testing.expectEqual(@as(u32, 25), p.cb_shift);
    try std.testing.expectEqual(@as(u32, 0), p.lut_off);

    const p2 = try makeProjArgs(2, 16, 64, 1, 10, .gauss1024_i8);
    try std.testing.expectEqual(@as(u32, 22), p2.cb_shift);
    try std.testing.expectEqual(@as(u32, 640), p2.lut_off);

    try std.testing.expectError(error.InvalidRateCodebook, makeProjArgs(1, 16, 32, 1, 5, .gauss1024_i8));
    try std.testing.expectError(error.InvalidUtqDispatch, makeProjArgs(1, 16, 33, 1, 6, .gauss128_i8));
    try std.testing.expectError(error.InvalidUtqDispatch, makeProjArgs(1, 8, 32, 1, 6, .gauss128_i8));
    try std.testing.expectError(error.InvalidUtqDispatch, makeProjArgs(100_000, 100_000, 32, 1, 6, .gauss128_i8));
}
