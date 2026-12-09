//! HC row sharing: 5-SM nvcc 13.0.88 resources; later compilers stay pending.
const registry = @import("registry.zig");
pub const cuda = [_]registry.CudaRecord{
    .{
        .launch = .{ .name = "glm_glue tf_glm_hc_partial8_rows", .symbol = "tf_glm_hc_partial8_rows", .image = "glm_glue", .threads = 1024, .min_sm = 80 },
        .usage = .{ .{ .regs = 62, .static = 784, .bound = 1024 }, .{ .regs = 64, .static = 784, .bound = 1024 }, .{ .regs = 64, .static = 784, .bound = 1024 }, .{ .regs = 62, .static = 784, .bound = 1024 }, .{ .regs = 64, .static = 784, .bound = 1024 } },
        .later_pending = true,
    },
    .{
        .launch = .{ .name = "glm_glue tf_glm_hc_partial8_rows_control", .symbol = "tf_glm_hc_partial8_rows_control", .image = "glm_glue", .threads = 1024, .min_sm = 80 },
        .usage = .{ .{ .regs = 62, .static = 784, .bound = 1024 }, .{ .regs = 64, .static = 784, .bound = 1024 }, .{ .regs = 64, .static = 784, .bound = 1024 }, .{ .regs = 64, .static = 784, .bound = 1024 }, .{ .regs = 64, .static = 784, .bound = 1024 } },
        .later_pending = true,
    },
};
