//! Qwen4 Metal 4 NAX uint8 dense, fused SwiGLU, HC up-mix, and in-place N16 engine.
const std = @import("std");
const hc_nax = @import("metal_nax_q8.zig");

pub const source: []const u8 = @embedFile("metal_nax_q8_dense.metal");
pub const metal_std = hc_nax.metal_std;

/// Metal 4.0 with precise fp32 functions for SwiGLU and HC activations; shared by loader and inventories.
pub fn compileOptions(comptime M: type) M.CompileOptions {
    return hc_nax.compileOptions(M);
}

/// Device capability gate matching `metal_nax_q8.available`.
pub fn available(device: anytype) bool {
    return hc_nax.available(device);
}

pub const pipe_names = [_][:0]const u8{
    "tf_nax_u8_m8_s1",
    "tf_nax_u8_m8_s2",
    "tf_nax_u8_m8_s4",
    "tf_nax_u8_m8_s8",
    "tf_nax_u8_m16_s1",
    "tf_nax_u8_m16_s2",
    "tf_nax_u8_m16_s4",
    "tf_nax_u8_m16_s8",
    "tf_nax_u8_gu_swiglu_m8_s2",
    "tf_nax_u8_gu_swiglu_m8_s4",
    "tf_nax_u8_gu_swiglu_m16_s2",
    "tf_nax_u8_gu_swiglu_m16_s4",
    "tf_nax_u8_hc_upmix_128_m8",
    "tf_nax_u8_hc_upmix_128_m16",
    "tf_nax_u8_n16_m8_s8",
    "tf_nax_u8_n16_m8_s16",
    "tf_nax_u8_n16_m16_s8",
    "tf_nax_u8_n16_m16_s16",
};

pub const DenseArgs = extern struct {
    m: u32,
    n: u32,
    k: u32,
    y_stride: u32,
    m_ext: u32,
};

pub const HcUpArgs = extern struct {
    m: u32,
    hidden: u32,
    streams: u32,
    k: u32,
    m_ext: u32,
};

comptime {
    if (@sizeOf(DenseArgs) != 20 or @sizeOf(HcUpArgs) != 20) @compileError("NAX dense argument layout differs from metal_nax_q8_dense.metal");
}

pub fn Engine(comptime M: type) type {
    const P = @import("metal_nax_q8_pack.zig").Pack(M);
    return struct {
        const Self = @This();
        pub const Weight = P.Weight;
        pub const Mlx8Src = P.Mlx8Src;
        pub const Bf16Src = P.Bf16Src;
        pub const packMlx8Concat = P.packMlx8Concat;
        pub const packBf16ConcatToQ8 = P.packBf16ConcatToQ8;
        pub const packHcDownInjectN32 = P.packHcDownInjectN32;

        pipes: [pipe_names.len]M.Pipeline,

        /// Compiles all 18 dense/SwiGLU/HC-upmix pipelines; refuses devices without Metal 4 tensor units.
        pub fn load(device: M.Device) !Self {
            if (!available(device)) return error.Unsupported;
            const lib = try M.Library.fromSource(device, source, compileOptions(M));
            defer lib.deinit();
            var pipes: [pipe_names.len]M.Pipeline = undefined;
            var made: usize = 0;
            errdefer for (pipes[0..made]) |p| p.deinit();
            for (pipe_names, 0..) |name, i| {
                pipes[i] = try M.Pipeline.init(device, lib, name, false);
                made = i + 1;
            }
            return .{ .pipes = pipes };
        }

        pub fn deinit(self: *Self) void {
            for (self.pipes) |p| p.deinit();
            self.* = undefined;
        }

        fn chooseNsg(n: u32, k: u32) u32 {
            const n_tiles = n >> 5;
            const k_tiles = k >> 6;
            const want: u32 = if (n_tiles <= 96) 8 else if (n_tiles <= 320) 4 else if (n_tiles <= 512) 2 else 4;
            if (want >= 8 and k_tiles >= 8) return 8;
            if (want >= 4 and k_tiles >= 4) return 4;
            if (want >= 2 and k_tiles >= 2) return 2;
            return 1;
        }

        fn nsgIndex(nsg: u32) usize {
            return switch (nsg) {
                1 => 0,
                2 => 1,
                4 => 2,
                else => 3,
            };
        }

        pub fn encodeDense(
            self: *const Self,
            enc: M.ComputeEncoder,
            w: Weight,
            x_buf: M.Buffer,
            x_off: usize,
            y_buf: M.Buffer,
            y_off: usize,
            rows: usize,
            y_stride: usize,
            emit_barrier: bool,
        ) error{InvalidNaxPack}!void {
            if (w.n_tile != 32 or (w.n & 31) != 0) return error.InvalidNaxPack;
            const is_m8 = (rows <= 8);
            const args: DenseArgs = .{
                .m = @intCast(rows),
                .n = w.n,
                .k = w.k,
                .y_stride = @intCast(y_stride),
                .m_ext = hc_nax.safeMExt(x_buf.length(), x_off, rows, w.k),
            };
            const k_tiles = w.k >> 6;
            if (w.n <= 2560 and k_tiles >= 16) {
                const use_s16 = (k_tiles >= 32);
                const nsg: usize = if (use_s16) 16 else 8;
                const pidx: usize = (if (is_m8) @as(usize, 14) else @as(usize, 16)) + @intFromBool(use_s16);
                enc.setPipeline(self.pipes[pidx]);
                enc.setBuffer(x_buf, x_off, 0);
                enc.setBuffer(w.words, 0, 1);
                enc.setBuffer(w.sb, 0, 2);
                enc.setBuffer(y_buf, y_off, 3);
                enc.setValue(args, 4);
                const gy: usize = if (is_m8) 1 else (rows + 15) / 16;
                enc.dispatchGroups(M.Size.of(w.n / 16, gy, 1), M.Size.of(32 * nsg, 1, 1));
                if (emit_barrier) enc.barrier();
                return;
            }
            const nsg = chooseNsg(w.n, w.k);
            const pidx: usize = (if (is_m8) @as(usize, 0) else @as(usize, 4)) + nsgIndex(nsg);
            enc.setPipeline(self.pipes[pidx]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w.words, 0, 1);
            enc.setBuffer(w.sb, 0, 2);
            enc.setBuffer(y_buf, y_off, 3);
            enc.setValue(args, 4);
            const gy: usize = if (is_m8) 1 else (rows + 15) / 16;
            enc.dispatchGroups(M.Size.of(w.n / 32, gy, 1), M.Size.of(32 * nsg, 1, 1));
            if (emit_barrier) enc.barrier();
        }

        /// Fused gate+up SwiGLU where `w` holds concatenated [gate(N/2), up(N/2)] in N32 tiles.
        pub fn encodeGuSwiglu(
            self: *const Self,
            enc: M.ComputeEncoder,
            w: Weight,
            x_buf: M.Buffer,
            x_off: usize,
            y_buf: M.Buffer,
            y_off: usize,
            rows: usize,
            emit_barrier: bool,
        ) error{InvalidNaxPack}!void {
            if (w.n_tile != 32 or (w.n & 63) != 0) return error.InvalidNaxPack;
            const n_half = w.n >> 1;
            const n_tiles = n_half >> 5;
            const k_tiles = w.k >> 6;
            const nsg: u32 = if (n_tiles <= 256 and k_tiles >= 4) 4 else 2;
            const is_m8 = (rows <= 8);
            const pidx: usize = (if (is_m8) @as(usize, 8) else @as(usize, 10)) + @intFromBool(nsg == 4);
            const args: DenseArgs = .{
                .m = @intCast(rows),
                .n = w.n,
                .k = w.k,
                .y_stride = n_half,
                .m_ext = hc_nax.safeMExt(x_buf.length(), x_off, rows, w.k),
            };
            enc.setPipeline(self.pipes[pidx]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w.words, 0, 1);
            enc.setBuffer(w.sb, 0, 2);
            enc.setBuffer(y_buf, y_off, 3);
            enc.setValue(args, 4);
            const gy: usize = if (is_m8) 1 else (rows + 15) / 16;
            enc.dispatchGroups(M.Size.of(n_tiles, gy, 1), M.Size.of(32 * nsg, 1, 1));
            if (emit_barrier) enc.barrier();
        }

        /// One-pass HC up-mix over N16-packed up weights (streams == 4, K == 256, hidden % 16 == 0).
        pub fn encodeHcUpMix(
            self: *const Self,
            enc: M.ComputeEncoder,
            w: Weight,
            low_buf: M.Buffer,
            low_off: usize,
            normed_buf: M.Buffer,
            normed_off: usize,
            mixed_buf: M.Buffer,
            mixed_off: usize,
            rows: usize,
            hidden: usize,
            streams: usize,
            emit_barrier: bool,
        ) error{InvalidNaxPack}!void {
            if (w.n_tile != 16 or (hidden & 15) != 0) return error.InvalidNaxPack;
            const is_m8 = (rows <= 8);
            const pidx: usize = if (is_m8) 12 else 13;
            const args: HcUpArgs = .{
                .m = @intCast(rows),
                .hidden = @intCast(hidden),
                .streams = @intCast(streams),
                .k = w.k,
                .m_ext = hc_nax.safeMExt(low_buf.length(), low_off, rows, w.k),
            };
            enc.setPipeline(self.pipes[pidx]);
            enc.setBuffer(low_buf, low_off, 0);
            enc.setBuffer(w.words, 0, 1);
            enc.setBuffer(w.sb, 0, 2);
            enc.setBuffer(normed_buf, normed_off, 3);
            enc.setBuffer(mixed_buf, mixed_off, 4);
            enc.setValue(args, 5);
            const gy: usize = if (is_m8) 1 else (rows + 15) / 16;
            enc.dispatchGroups(M.Size.of(hidden / 16, gy, 1), M.Size.of(256, 1, 1));
            if (emit_barrier) enc.barrier();
        }
    };
}
