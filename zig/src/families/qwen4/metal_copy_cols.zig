//! Pure-copy 2D column writer replacing per-row blit loops for wide Metal projections.
const std = @import("std");

const CopyColsArgs = extern struct { src_stride: u64, dst_stride: u64, width: u32, rows: u32 };

pub const source: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct CopyColsArgs { ulong src_stride; ulong dst_stride; uint width; uint rows; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_copy_cols_u16(
    \\    const device ushort* src [[buffer(0)]],
    \\    device ushort* dst [[buffer(1)]],
    \\    constant CopyColsArgs& a [[buffer(2)]],
    \\    uint2 tid [[thread_position_in_grid]]) {
    \\    if (tid.y >= a.rows) return;
    \\    const ulong srow = ulong(tid.y) * a.src_stride;
    \\    const ulong drow = ulong(tid.y) * a.dst_stride;
    \\    const bool vec_ok = (((a.width | uint(a.src_stride) | uint(a.dst_stride)) & 7u) == 0u) &&
    \\                        ((((ulong)(src + srow) | (ulong)(dst + drow)) & 15ul) == 0ul);
    \\    if (vec_ok) {
    \\        const uint nw = a.width >> 3u;
    \\        if (tid.x < nw) {
    \\            ((device uint4*)(dst + drow))[tid.x] = ((const device uint4*)(src + srow))[tid.x];
    \\        }
    \\    } else if (tid.x < a.width) {
    \\        dst[drow + tid.x] = src[srow + tid.x];
    \\    }
    \\}
;

/// Holds the optional qwen4_copy_cols_u16 compute pipeline and dispatches aligned uint4 or scalar ushort copies.
pub fn CopyCols(comptime M: type) type {
    const has_pipe = @hasDecl(M, "Pipeline");
    const Pipe = if (has_pipe) ?M.Pipeline else ?void;
    return struct {
        const Self = @This();
        pipe: Pipe = null,

        pub fn load(device: M.Device) Self {
            if (comptime has_pipe and @hasDecl(M.Library, "fromSourceNoLog") and @hasDecl(M.Pipeline, "initOptional")) {
                if (M.Library.fromSourceNoLog(device, source, M.CompileOptions.mlx())) |lib| {
                    defer lib.deinit();
                    if (M.Pipeline.initOptional(device, lib, "qwen4_copy_cols_u16", false)) |p| {
                        if (p.maxThreads() >= 256) return .{ .pipe = p };
                        p.deinit();
                    } else |_| {}
                } else |_| {}
            }
            return .{};
        }

        pub fn deinit(self: *Self) void {
            if (comptime has_pipe) if (self.pipe) |p| p.deinit();
            self.pipe = null;
        }

        /// Copies `y` into columns `col..col+y.width` of `out` using a single compute dispatch when available.
        pub fn runFor(g: anytype, out: anytype, col: usize, y: anytype) !void {
            return g.copy_cols.run(g, out, col, y);
        }

        /// Copies `y` into columns `col..col+y.width` of `out`, falling back to per-row copies when unavailable.
        pub fn run(self: *const Self, g: anytype, out: anytype, col: usize, y: anytype) !void {
            if (y.rows != out.rows or y.kind != .bf16 or out.kind != .bf16) return error.Qwen4ProjectionShape;
            if (col > out.width or y.width > out.width - col) return error.Qwen4ProjectionShape;
            if (y.rows == 0 or y.width == 0) return;
            if (y.rows > 1) if (comptime has_pipe) if (self.pipe) |cp| {
                const args: CopyColsArgs = .{ .src_stride = @intCast(y.width), .dst_stride = @intCast(out.width), .width = @intCast(y.width), .rows = @intCast(y.rows) };
                const enc = try g.encoder();
                enc.setPipeline(cp);
                enc.setBuffer(y.buffer, y.offset, 0);
                enc.setBuffer(out.buffer, out.offset + col * 2, 1);
                enc.setBytes(std.mem.asBytes(&args), 2);
                const aligned_vec = (((y.width | out.width) & 7) == 0) and (((y.offset | (out.offset + col * 2)) & 15) == 0);
                const x_threads: usize = if (aligned_vec) (y.width >> 3) else y.width;
                enc.dispatchThreads(M.Size.of(x_threads, y.rows, 1), M.Size.of(@min(x_threads, 256), 1, 1));
                enc.barrier();
                return;
            };
            for (0..y.rows) |r| try g.backend.copy(out.buffer, out.offset + (r * out.width + col) * 2, y.buffer, y.offset + r * y.width * 2, y.width * 2);
        }
    };
}

test "CopyCols validates shape and bounds and copies rows in fallback mode" {
    const FakeBuf = struct { id: u8 };
    const FakeBackend = struct {
        copies: usize = 0,
        last_dst: usize = 0,
        last_src: usize = 0,
        last_len: usize = 0,
        fn copy(self: *@This(), _: FakeBuf, dst_off: usize, _: FakeBuf, src_off: usize, n: usize) !void {
            self.copies += 1;
            self.last_dst = dst_off;
            self.last_src = src_off;
            self.last_len = n;
        }
    };
    const FakeM = struct {
        pub const Device = void;
    };
    const FakeGpu = struct { backend: FakeBackend = .{} };
    const Kind = enum { bf16, f32 };
    const Tensor = struct { buffer: FakeBuf = .{ .id = 0 }, offset: usize = 0, rows: usize, width: usize, kind: Kind = .bf16 };
    const cc = CopyCols(FakeM){};
    var g = FakeGpu{};
    try std.testing.expectError(error.Qwen4ProjectionShape, cc.run(&g, Tensor{ .rows = 2, .width = 16 }, 0, Tensor{ .rows = 3, .width = 8 }));
    try std.testing.expectError(error.Qwen4ProjectionShape, cc.run(&g, Tensor{ .rows = 2, .width = 16 }, 12, Tensor{ .rows = 2, .width = 8 }));
    try std.testing.expectError(error.Qwen4ProjectionShape, cc.run(&g, Tensor{ .rows = 2, .width = 16 }, 0, Tensor{ .rows = 2, .width = 8, .kind = .f32 }));
    try cc.run(&g, Tensor{ .rows = 2, .width = 16, .offset = 64 }, 4, Tensor{ .rows = 2, .width = 8, .offset = 16 });
    try std.testing.expectEqual(@as(usize, 2), g.backend.copies);
    try std.testing.expectEqual(@as(usize, 64 + (1 * 16 + 4) * 2), g.backend.last_dst);
    try std.testing.expectEqual(@as(usize, 16 + 1 * 8 * 2), g.backend.last_src);
    try std.testing.expectEqual(@as(usize, 16), g.backend.last_len);
}

test "CopyCols compute path dispatches aligned uint4, scalar ushort, and single-row fallback with barrier" {
    const FakeBuf = struct { id: u8 };
    const FakeSize = struct {
        width: usize,
        height: usize,
        depth: usize,
        pub fn of(w: usize, h: usize, d: usize) @This() {
            return .{ .width = w, .height = h, .depth = d };
        }
    };
    const FakeEncoder = struct {
        pipelines: usize = 0,
        buffers: usize = 0,
        bytes: usize = 0,
        dispatches: usize = 0,
        barriers: usize = 0,
        last_grid: FakeSize = FakeSize.of(0, 0, 0),
        last_tg: FakeSize = FakeSize.of(0, 0, 0),
        fn setPipeline(self: *@This(), _: u8) void {
            self.pipelines += 1;
        }
        fn setBuffer(self: *@This(), _: FakeBuf, _: usize, _: usize) void {
            self.buffers += 1;
        }
        fn setBytes(self: *@This(), _: []const u8, _: usize) void {
            self.bytes += 1;
        }
        fn dispatchThreads(self: *@This(), grid: FakeSize, tg: FakeSize) void {
            self.dispatches += 1;
            self.last_grid = grid;
            self.last_tg = tg;
        }
        fn barrier(self: *@This()) void {
            self.barriers += 1;
        }
    };
    const FakeBackend = struct {
        copies: usize = 0,
        fn copy(self: *@This(), _: FakeBuf, _: usize, _: FakeBuf, _: usize, _: usize) !void {
            self.copies += 1;
        }
    };
    const FakeM = struct {
        pub const Device = void;
        pub const Pipeline = u8;
        pub const Size = FakeSize;
    };
    const FakeGpu = struct {
        backend: FakeBackend = .{},
        enc: FakeEncoder = .{},
        fn encoder(self: *@This()) !*FakeEncoder {
            return &self.enc;
        }
    };
    const Kind = enum { bf16 };
    const Tensor = struct { buffer: FakeBuf = .{ .id = 0 }, offset: usize = 0, rows: usize, width: usize, kind: Kind = .bf16 };
    const cc = CopyCols(FakeM){ .pipe = 7 };
    var g = FakeGpu{};
    try cc.run(&g, Tensor{ .rows = 4, .width = 32 }, 8, Tensor{ .rows = 4, .width = 16 });
    try std.testing.expectEqual(@as(usize, 0), g.backend.copies);
    try std.testing.expectEqual(@as(usize, 1), g.enc.dispatches);
    try std.testing.expectEqual(@as(usize, 1), g.enc.barriers);
    try std.testing.expectEqual(FakeSize.of(2, 4, 1), g.enc.last_grid);
    try std.testing.expectEqual(FakeSize.of(2, 1, 1), g.enc.last_tg);
    try cc.run(&g, Tensor{ .rows = 4, .width = 32 }, 1, Tensor{ .rows = 4, .width = 16 });
    try std.testing.expectEqual(@as(usize, 2), g.enc.dispatches);
    try std.testing.expectEqual(@as(usize, 2), g.enc.barriers);
    try std.testing.expectEqual(FakeSize.of(16, 4, 1), g.enc.last_grid);
    try std.testing.expectEqual(FakeSize.of(16, 1, 1), g.enc.last_tg);
    try cc.run(&g, Tensor{ .rows = 1, .width = 32 }, 8, Tensor{ .rows = 1, .width = 16 });
    try std.testing.expectEqual(@as(usize, 2), g.enc.dispatches);
    try std.testing.expectEqual(@as(usize, 2), g.enc.barriers);
    try std.testing.expectEqual(@as(usize, 1), g.backend.copies);
}
