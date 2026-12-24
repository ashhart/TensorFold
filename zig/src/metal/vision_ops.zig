//! Shared Metal vision-tower GEMM pipeline set and elementwise/norm compute dispatch helpers.
const std = @import("std");
const types = @import("types.zig");
const device_mod = @import("device.zig");
const library_mod = @import("library.zig");
const command_mod = @import("command.zig");

const RealMetal = struct {
    pub const Device = device_mod.Device;
    pub const Library = library_mod.Library;
    pub const Pipeline = library_mod.Pipeline;
    pub const ComputeEncoder = command_mod.ComputeEncoder;
    pub const Size = types.Size;
};

/// Parameterized vision ops bound to Metal module `M` (real `metal` or recording stub).
pub fn For(comptime M: type) type {
    return struct {
        /// 12-pipeline `tfp::gemm_nax` family set: `[bf16_nt, f32_nt, f32_nn][M % 64 == 0][N % 128 == 0]`.
        pub const GemmSet = struct {
            pipelines: [3][2][2]M.Pipeline,

            pub const kinds = [_][]const u8{ "bf16_nt", "f32_nt", "f32_nn" };

            /// Compile all 12 `{prefix}_gemm_{kind}_{m}{n}` pipelines from `lib`, rolling back on failure.
            pub fn init(device: M.Device, lib: M.Library, comptime prefix: []const u8) !@This() {
                var self: @This() = undefined;
                const flat: *[12]M.Pipeline = @ptrCast(&self.pipelines);
                var made: usize = 0;
                errdefer for (0..made) |i| flat[i].deinit();
                for (kinds, 0..) |kind, ki| for (0..2) |m| for (0..2) |n| {
                    var buf: [64]u8 = undefined;
                    const full = try std.fmt.bufPrint(&buf, "{s}_gemm_{s}_{d}{d}", .{ prefix, kind, m, n });
                    self.pipelines[ki][m][n] = try M.Pipeline.init(device, lib, full, false);
                    made += 1;
                };
                return self;
            }

            pub fn deinit(self: *@This()) void {
                for (&self.pipelines) |*a| for (a) |*b| for (b) |p| p.deinit();
            }

            /// Pack the 16-word parameter block for `tfp::gemm_nax`.
            pub fn gemmParams(rows: u32, cols: u32, k: u32, lda: u32, ldb: u32, ldd: u32, sa: usize, sb: usize, sd: usize) [16]i32 {
                const tn = (cols + 127) / 128;
                const tm = (rows + 63) / 64;
                var p: [16]i32 = @splat(0);
                const vals = [_]usize{ rows, cols, k, lda, ldb, ldd, tn, tm, 2, k / 256, sa, sb, sd, 0, 0 };
                for (vals, 0..) |x, i| p[i] = @intCast(x);
                return p;
            }

            /// Dispatch `d [batch, rows, cols] = a x b` (kind 0: bf16 a b^T, 1: fp32 a b^T, 2: fp32 a b).
            pub fn dispatch(
                self: *const @This(),
                e: M.ComputeEncoder,
                kind: usize,
                a: anytype,
                b: anytype,
                d: anytype,
                rows: u32,
                cols: u32,
                k: u32,
                lda: u32,
                ldb: u32,
                ldd: u32,
                batch: u32,
                sa: usize,
                sb: usize,
                sd: usize,
            ) void {
                const tn = (cols + 127) / 128;
                const tm = (rows + 63) / 64;
                e.setPipeline(self.pipelines[kind][@intFromBool(rows % 64 == 0)][@intFromBool(cols % 128 == 0)]);
                e.setBuffer(a.buf, a.off, 0);
                e.setBuffer(b.buf, b.off, 1);
                const p = gemmParams(rows, cols, k, lda, ldb, ldd, sa, sb, sd);
                e.setBytes(std.mem.asBytes(&p), 2);
                e.setBuffer(d.buf, d.off, 3);
                e.dispatchThreads(M.Size.of(@as(usize, tn << 2) * 32, (tm + 3) / 4 * 4, @as(usize, batch) * 2), M.Size.of(32, 4, 2));
            }

            /// Dispatch `y [rows, cols] (rows ldy apart) = x [rows, k] w^T` in bf16 (w stored as `[cols, k]`).
            pub fn linear(
                self: *const @This(),
                e: M.ComputeEncoder,
                x: anytype,
                w: anytype,
                y: anytype,
                rows: u32,
                cols: u32,
                k: u32,
                ldy: u32,
            ) void {
                self.dispatch(e, 0, x, w, y, rows, cols, k, k, k, ldy, 1, 0, 0, 0);
            }
        };

        /// Dispatch one 1-threadgroup-per-row LayerNorm over `(x, w, b) -> y`.
        pub fn layerNorm(e: M.ComputeEncoder, pipe: M.Pipeline, x: anytype, w: anytype, b: anytype, y: anytype, rows: u32, width: u32, eps: f32) void {
            e.setPipeline(pipe);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(w.buf, w.off, 1);
            e.setBuffer(b.buf, b.off, 2);
            e.setBuffer(y.buf, y.off, 3);
            e.setValue(extern struct { rows: u32, width: u32, eps: f32 }{ .rows = rows, .width = width, .eps = eps }, 4);
            e.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
        }

        /// Dispatch in-place row bias addition `y[r, c] += b[c]`.
        pub fn biasAdd(e: M.ComputeEncoder, pipe: M.Pipeline, y: anytype, b: anytype, rows: u32, width: u32) void {
            e.setPipeline(pipe);
            e.setBuffer(y.buf, y.off, 0);
            e.setBuffer(b.buf, b.off, 1);
            e.setValue(width, 2);
            e.dispatchThreads(M.Size.of(width, rows, 1), M.Size.of(256, 1, 1));
        }

        /// Dispatch in-place bias + GELU activation `y = gelu(y + b)`.
        pub fn biasGelu(e: M.ComputeEncoder, pipe: M.Pipeline, y: anytype, b: anytype, rows: u32, width: u32, exact: bool) void {
            e.setPipeline(pipe);
            e.setBuffer(y.buf, y.off, 0);
            e.setBuffer(b.buf, b.off, 1);
            e.setValue([2]u32{ width, @intFromBool(exact) }, 2);
            e.dispatchThreads(M.Size.of(width, rows, 1), M.Size.of(256, 1, 1));
        }

        /// Dispatch residual bias addition `x += y + b`.
        pub fn residualAdd(e: M.ComputeEncoder, pipe: M.Pipeline, x: anytype, y: anytype, b: anytype, rows: u32, width: u32) void {
            e.setPipeline(pipe);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(y.buf, y.off, 1);
            e.setBuffer(b.buf, b.off, 2);
            e.setValue(width, 3);
            e.dispatchThreads(M.Size.of(width, rows, 1), M.Size.of(256, 1, 1));
        }

        /// Dispatch a pipeline over buffer refs with an optional trailing `u32` constant.
        pub fn run(e: M.ComputeEncoder, pipe: M.Pipeline, bufs: anytype, grid: [3]usize, group: [3]usize, groups: bool, value: ?u32) void {
            e.setPipeline(pipe);
            for (bufs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
            if (value) |v| e.setValue(v, bufs.len);
            const a = M.Size.of(grid[0], grid[1], grid[2]);
            const b = M.Size.of(group[0], group[1], group[2]);
            if (groups) e.dispatchGroups(a, b) else e.dispatchThreads(a, b);
        }
    };
}

const Default = For(RealMetal);
pub const GemmSet = Default.GemmSet;
pub const layerNorm = Default.layerNorm;
pub const biasAdd = Default.biasAdd;
pub const biasGelu = Default.biasGelu;
pub const residualAdd = Default.residualAdd;
pub const run = Default.run;

test "vision_ops: gemmParams packs tile counts and strides" {
    const p = GemmSet.gemmParams(130, 260, 512, 512, 512, 260, 1024, 2048, 4096);
    try std.testing.expectEqual(@as(i32, 130), p[0]);
    try std.testing.expectEqual(@as(i32, 260), p[1]);
    try std.testing.expectEqual(@as(i32, 512), p[2]);
    try std.testing.expectEqual(@as(i32, 3), p[6]);
    try std.testing.expectEqual(@as(i32, 3), p[7]);
    try std.testing.expectEqual(@as(i32, 2), p[8]);
    try std.testing.expectEqual(@as(i32, 2), p[9]);
    try std.testing.expectEqual(@as(i32, 1024), p[10]);
    try std.testing.expectEqual(@as(i32, 2048), p[11]);
    try std.testing.expectEqual(@as(i32, 4096), p[12]);
}
