//! Pending nvcc resource usage for the raw AffineN decode kernels in affine8.cu.
const registry = @import("registry.zig");

pub const cuda = [_]registry.CudaRecord{
    .{
        .launch = .{ .name = "affine8 raw 6-bit head decode", .symbol = "tf_affine6_raw_gemv", .image = "affine8", .threads = 128, .dynamic = 51072, .opt_in = true },
        .usage = .{
            .{ .regs = 64, .static = 0, .bound = 128 },
            .{ .regs = 48, .static = 0, .bound = 128 },
            .{ .regs = 48, .static = 0, .bound = 128 },
            .{ .regs = 56, .static = 1024, .bound = 128 },
            .{ .regs = 56, .static = 1024, .bound = 128 },
        },
    },
    .{
        .launch = .{ .name = "affine8 raw 8-bit head decode", .symbol = "tf_affine8_raw_gemv", .image = "affine8", .threads = 128, .dynamic = 63360, .opt_in = true },
        .usage = .{
            .{ .regs = 72, .static = 0, .bound = 128 },
            .{ .regs = 64, .static = 0, .bound = 128 },
            .{ .regs = 64, .static = 0, .bound = 128 },
            .{ .regs = 64, .static = 1024, .bound = 128 },
            .{ .regs = 64, .static = 1024, .bound = 128 },
        },
    },
};
