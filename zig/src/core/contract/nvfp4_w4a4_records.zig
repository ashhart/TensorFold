//! W4A4 NVFP4 expert tiles (nvfp4_experts_w4a4_sm120.cu) nvcc 13.3 launch and resource records.
const std = @import("std");
const registry = @import("registry.zig");

const image = "nvfp4_experts_w4a4_sm120";

pub const records = [_]registry.CudaRecord{
    .{
        .launch = .{ .name = image ++ " tf_nvfp4_quant_act_b16", .symbol = "tf_nvfp4_quant_act_b16", .image = image, .threads = 256 },
        .usage = .{ .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } },
    },
    .{
        .launch = .{ .name = image ++ " tf_nvfp4_w4a4_swiglu_sm120", .symbol = "tf_nvfp4_w4a4_swiglu_sm120", .image = image, .threads = 256 },
        .usage = .{ .{ .regs = 4, .static = 0, .bound = 256 }, .{ .regs = 4, .static = 0, .bound = 256 }, .{ .regs = 4, .static = 0, .bound = 256 }, .{ .regs = 126, .static = 36864, .bound = 256 }, .{ .regs = 126, .static = 36864, .bound = 256 } },
    },
    .{
        .launch = .{ .name = image ++ " tf_nvfp4_w4a4_down_f32_sm120", .symbol = "tf_nvfp4_w4a4_down_f32_sm120", .image = image, .threads = 256 },
        .usage = .{ .{ .regs = 4, .static = 0, .bound = 256 }, .{ .regs = 4, .static = 0, .bound = 256 }, .{ .regs = 4, .static = 0, .bound = 256 }, .{ .regs = 119, .static = 27648, .bound = 256 }, .{ .regs = 119, .static = 27648, .bound = 256 } },
    },
};

test "W4A4 records fit every served SM under nvcc 13.3" {
    for (records) |record| try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{record}, false));
}
