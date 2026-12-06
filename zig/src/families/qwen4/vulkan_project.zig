//! Adapts a Qwen4 Graph matrix and arena tensors to Vulkan's BF16 projection.
const std = @import("std");
const vk = @import("vulkan");
const Storage = @import("vulkan_storage.zig").Backend;

pub const Projector = struct {
    storage: *Storage,
    kernels: vk.qwen4_dense.Projection,

    pub fn run(p: *Projector, matrix: anytype, x: anytype, y: anytype) !void {
        if (x.kind != .bf16 or y.kind != .bf16 or matrix.params.format != .bf16 or matrix.params.group != 64)
            return error.Qwen4VulkanWeightFormat;
        if (matrix.params.n < 1 or matrix.params.k < 1 or x.rows != y.rows or
            y.width != matrix.params.n or x.width != matrix.params.k)
            return error.Qwen4ProjectionShape;
        const shape: vk.qwen4_dense.Params = .{
            .rows = std.math.cast(u32, x.rows) orelse return error.Qwen4ProjectionShape,
            .n = @intCast(matrix.params.n),
            .k = @intCast(matrix.params.k),
        };
        try vk.orExit(p.kernels.run(p.storage.commands, shape, .{ .buffer = &x.buffer, .byte_offset = x.offset }, .{ .buffer = &matrix.weight }, .{ .buffer = &y.buffer, .byte_offset = y.offset }, p.storage.timeout_ns));
    }
};

test "the Vulkan Qwen4 graph projection refuses a mismatched tensor before acquiring a stream" {
    const Tensor = struct { buffer: vk.Buffer, offset: usize, rows: usize, width: usize, kind: enum { bf16, f32 } };
    const Matrix = struct { weight: vk.Buffer, params: struct { n: i32, k: i32, format: enum { bf16, fp8 }, group: i32 } };
    const x: Tensor = .{ .buffer = undefined, .offset = 0, .rows = 2, .width = 2048, .kind = .bf16 };
    var y: Tensor = .{ .buffer = undefined, .offset = 0, .rows = 2, .width = 512, .kind = .bf16 };
    const m: Matrix = .{ .weight = undefined, .params = .{ .n = 512, .k = 2048, .format = .bf16, .group = 64 } };
    var p: Projector = undefined;
    y.kind = .f32;
    try std.testing.expectError(error.Qwen4VulkanWeightFormat, p.run(m, x, y));
    y.kind = .bf16;
    y.width -= 1;
    try std.testing.expectError(error.Qwen4ProjectionShape, p.run(m, x, y));
}
