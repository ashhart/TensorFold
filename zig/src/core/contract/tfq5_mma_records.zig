//! Opt-in TFQ5 MMA MoE launches (tfq5.cu): nvcc 13.0 usage on five SMs; 13.3 in measurements/pending_133.zig.
const reg = @import("registry.zig");
const U = @FieldType(reg.CudaRecord, "usage");
const measured = [_]struct { []const u8, U }{
    .{ "tf_tfq5_moe_gu_mma", .{ .{ .regs = 167, .static = 39696, .bound = 256 }, .{ .regs = 168, .static = 39696, .bound = 256 }, .{ .regs = 168, .static = 39696, .bound = 256 }, .{ .regs = 128, .static = 39696, .bound = 256 }, .{ .regs = 128, .static = 39696, .bound = 256 } } },
    .{ "tf_tfq5_moe_down_mma", .{ .{ .regs = 128, .static = 39696, .bound = 256 }, .{ .regs = 128, .static = 39696, .bound = 256 }, .{ .regs = 128, .static = 39696, .bound = 256 }, .{ .regs = 128, .static = 39696, .bound = 256 }, .{ .regs = 128, .static = 39696, .bound = 256 } } },
};
pub const cuda = blk: {
    var out: [measured.len]reg.CudaRecord = undefined;
    for (measured, &out) |m, *r| r.* = .{
        .launch = .{ .name = "tfq5 " ++ m[0], .symbol = m[0], .image = "tfq5", .threads = 256, .min_sm = 80 },
        .usage = m[1],
        .later_pending = true,
    };
    break :blk out;
};
