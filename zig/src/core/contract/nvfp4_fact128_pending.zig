//! FACT128 launch geometry and 5-SM nvcc 13.0.88 resources; later compilers stay pending.
const std = @import("std");
const registry = @import("registry.zig");

pub const records = [_]registry.CudaRecord{
    .{
        .launch = .{ .name = "nvfp4_experts tf_nvfp4_fact128_swiglu", .symbol = "tf_nvfp4_fact128_swiglu", .image = "nvfp4_experts", .threads = 256, .dynamic = 51200, .opt_in = true },
        .usage = .{ .{ .regs = 249, .static = 0, .bound = 256 }, .{ .regs = 249, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 } },
        .later_pending = true,
    },
    .{
        .launch = .{ .name = "nvfp4_experts tf_nvfp4_fact128_down_f32", .symbol = "tf_nvfp4_fact128_down_f32", .image = "nvfp4_experts", .threads = 256, .dynamic = 41984 },
        .usage = .{ .{ .regs = 182, .static = 0, .bound = 256 }, .{ .regs = 184, .static = 0, .bound = 256 }, .{ .regs = 186, .static = 0, .bound = 256 }, .{ .regs = 144, .static = 0, .bound = 256 }, .{ .regs = 144, .static = 0, .bound = 256 } },
        .later_pending = true,
    },
};

test "FACT128 records fit every served SM under nvcc 13.0.88" {
    for (records) |record| try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{record}, false));
}
