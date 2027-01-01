//! XPU Flash Next TFQ6 fails closed: XPU has no exact A16 TFQ6 kernel and online A8 quantization is disallowed.
const std = @import("std");
const ze = @import("ze");
const Dev = @import("xpu_store.zig").Dev;
const Allocator = std.mem.Allocator;

const Pack = @import("xpu_tfqpacks.zig").Pack;

pub const Weights = struct { data: *anyopaque, table: *anyopaque };
pub const Kernels = struct { prepare: ze.H, project: ze.H, sum: ze.H, shared: ze.H, dense: ze.H, hc_down: ze.H, hc_upmix: ze.H };
pub const Scratch = struct {
    codes: *anyopaque,
    scales: *anyopaque,
    gate: *anyopaque,
    activation: *anyopaque,
    down: *anyopaque,

    pub fn init(_: *Dev, _: usize) error{UnsupportedTfqProjection}!Scratch {
        return error.UnsupportedTfqProjection;
    }
};

pub fn checkCheckpoint(_: Allocator, _: std.Io, _: []const u8, _: Pack) error{UnsupportedTfqProjection}!void {
    return error.UnsupportedTfqProjection;
}

pub fn load(_: Allocator, _: std.Io, _: []const u8, _: Pack, _: usize, _: []Dev, _: []Weights) error{UnsupportedTfqProjection}!void {
    return error.UnsupportedTfqProjection;
}

pub fn forward(_: *Dev, _: Weights, _: Scratch, _: *anyopaque, _: *anyopaque, _: u32, _: i32, _: i32) error{UnsupportedTfqProjection}!void {
    return error.UnsupportedTfqProjection;
}

test "xpu_tfq fails closed because XPU only had online A8 activation quantization" {
    var dummy: u8 = 0;
    const p: *anyopaque = @ptrCast(&dummy);
    var dev: Dev = undefined;
    try std.testing.expectError(error.UnsupportedTfqProjection, Scratch.init(&dev, 1));
    try std.testing.expectError(error.UnsupportedTfqProjection, checkCheckpoint(std.testing.allocator, std.testing.io, "", .balanced));
    try std.testing.expectError(error.UnsupportedTfqProjection, load(std.testing.allocator, std.testing.io, "", .balanced, 0, &.{}, &.{}));
    try std.testing.expectError(
        error.UnsupportedTfqProjection,
        forward(&dev, .{ .data = p, .table = p }, .{ .codes = p, .scales = p, .gate = p, .activation = p, .down = p }, p, p, 1, 0, 1),
    );
}
