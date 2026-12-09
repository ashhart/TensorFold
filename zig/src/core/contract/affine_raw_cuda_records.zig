//! nvcc 13.0.88 five-SM resource usage for the raw AffineN decode kernels in affine8.cu; later compilers stay pending.
const registry = @import("registry.zig");

pub const cuda = [_]registry.CudaRecord{
    .{
        .launch = .{ .name = "affine8 raw 6-bit head decode", .symbol = "tf_affine6_raw_gemv", .image = "affine8", .threads = 128, .dynamic = 51072, .opt_in = true },
        .usage = .{
            .{ .regs = 64, .static = 0, .bound = 128 },
            .{ .regs = 48, .static = 0, .bound = 128 },
            .{ .regs = 48, .static = 0, .bound = 128 },
            .{ .regs = 64, .static = 0, .bound = 128 },
            .{ .regs = 64, .static = 0, .bound = 128 },
        },
        .later_pending = true,
    },
    .{
        .launch = .{ .name = "affine8 raw 8-bit head decode", .symbol = "tf_affine8_raw_gemv", .image = "affine8", .threads = 128, .dynamic = 63360, .opt_in = true },
        .usage = .{
            .{ .regs = 72, .static = 0, .bound = 128 },
            .{ .regs = 64, .static = 0, .bound = 128 },
            .{ .regs = 64, .static = 0, .bound = 128 },
            .{ .regs = 64, .static = 0, .bound = 128 },
            .{ .regs = 64, .static = 0, .bound = 128 },
        },
        .later_pending = true,
    },
};
