//! GLM TP2 fused RoCE epilogues as roce_fuse_launch.zig launches them; five-SM usage as nvcc 13.0.88 compiles them.
const r = @import("registry.zig");

pub const records = [_]r.CudaRecord{
    .{
        .launch = .{ .name = "GLM TP2 roce_gather_hc_post", .symbol = "roce_gather_hc_post", .image = "roce_gather", .threads = 512, .min_sm = 80 },
        .usage = .{
            .{ .regs = 47, .static = 0, .bound = 512 },
            .{ .regs = 55, .static = 0, .bound = 512 },
            .{ .regs = 55, .static = 0, .bound = 512 },
            .{ .regs = 40, .static = 0, .bound = 512 },
            .{ .regs = 40, .static = 0, .bound = 512 },
        },
        .later_pending = true,
    },
    .{
        .launch = .{ .name = "GLM TP2 roce_gather_residual_add", .symbol = "roce_gather_residual_add", .image = "roce_gather", .threads = 512, .min_sm = 80 },
        .usage = .{
            .{ .regs = 32, .static = 0, .bound = 512 },
            .{ .regs = 40, .static = 0, .bound = 512 },
            .{ .regs = 40, .static = 0, .bound = 512 },
            .{ .regs = 40, .static = 0, .bound = 512 },
            .{ .regs = 40, .static = 0, .bound = 512 },
        },
        .later_pending = true,
    },
};
