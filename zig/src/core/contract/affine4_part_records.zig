//! tf_transpose_part16's launch declaration and compiler usage measured with nvcc 13.0.88 and 13.3.73.
const registry = @import("registry.zig");

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "cuda affine4_pack tf_transpose_part16 (84 metadata groups, exact uint16 copy)", .symbol = "tf_transpose_part16", .image = "affine4_pack", .threads = 256 }, .usage = .{ .{ .regs = 16, .static = 0 }, .{ .regs = 16, .static = 0 }, .{ .regs = 16, .static = 0 }, .{ .regs = 16, .static = 0 }, .{ .regs = 16, .static = 0 } } },
};

pub const nvcc_133 = [_]registry.Override{
    .{ .name = "cuda affine4_pack tf_transpose_part16 (84 metadata groups, exact uint16 copy)", .usage = .{ .{ .regs = 16, .static = 0 }, .{ .regs = 16, .static = 0 }, .{ .regs = 16, .static = 0 }, .{ .regs = 16, .static = 0 }, .{ .regs = 16, .static = 0 } } },
};
