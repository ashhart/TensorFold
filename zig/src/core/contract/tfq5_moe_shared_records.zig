//! TFQ5 MoE launches with a shared expert's blocks (tfq5.cu): nvcc 13.0 usage on five SMs; 13.3 in pending_133.zig.
const reg = @import("registry.zig");
const U = @FieldType(reg.CudaRecord, "usage");
const measured = [_]struct { []const u8, u32, U }{
    .{ "tf_tfq5_moe_gu_swiglu_sx", 256, .{ .{ .regs = 213, .static = 13312, .bound = 256 }, .{ .regs = 213, .static = 13312, .bound = 256 }, .{ .regs = 213, .static = 13312, .bound = 256 }, .{ .regs = 48, .static = 13312, .bound = 256 }, .{ .regs = 48, .static = 13312, .bound = 256 } } },
    .{ "tf_tfq5_moe_down_sx", 256, .{ .{ .regs = 207, .static = 5120, .bound = 256 }, .{ .regs = 207, .static = 5120, .bound = 256 }, .{ .regs = 207, .static = 5120, .bound = 256 }, .{ .regs = 48, .static = 5120, .bound = 256 }, .{ .regs = 48, .static = 5120, .bound = 256 } } },
};
pub const cuda = blk: {
    var out: [measured.len]reg.CudaRecord = undefined;
    for (measured, &out) |m, *r| r.* = .{
        .launch = .{ .name = "tfq5 " ++ m[0], .symbol = m[0], .image = "tfq5", .threads = m[1], .min_sm = 80 },
        .usage = m[2],
        .later_pending = true,
    };
    break :blk out;
};
