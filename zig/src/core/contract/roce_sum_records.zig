//! Flash Next's TP2 RoCE FP32 rank sum as roce_launch.zig launches it; five-SM usage as nvcc 13.0 compiles it.
const r = @import("registry.zig");
pub const records = [_]r.CudaRecord{
    .{ .launch = .{ .name = "Flash Next TP2 roce_sum_f32", .symbol = "roce_sum_f32", .image = "roce_gather", .threads = 512, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 512 }, .{ .regs = 40, .static = 0, .bound = 512 }, .{ .regs = 40, .static = 0, .bound = 512 }, .{ .regs = 40, .static = 0, .bound = 512 }, .{ .regs = 40, .static = 0, .bound = 512 } } },
};
