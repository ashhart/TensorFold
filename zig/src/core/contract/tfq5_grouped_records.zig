//! Grouped TFQ5 MoE launches (tfq5.cu): nvcc 13.0 usage on five SMs; 13.3 in measurements/pending_133.zig.
const reg = @import("registry.zig");
const U = @FieldType(reg.CudaRecord, "usage");
const measured = [_]struct { []const u8, u32, U }{
    .{ "tf_tfq5_moe_gu_grouped", 256, .{ .{ .regs = 179, .static = 28804, .bound = 256 }, .{ .regs = 191, .static = 28804, .bound = 256 }, .{ .regs = 191, .static = 28804, .bound = 256 }, .{ .regs = 128, .static = 28804, .bound = 256 }, .{ .regs = 128, .static = 28804, .bound = 256 } } },
    .{ "tf_tfq5_moe_finish_grouped", 32, .{ .{ .regs = 31, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 }, .{ .regs = 31, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 } } },
    .{ "tf_tfq5_moe_down_grouped", 256, .{ .{ .regs = 182, .static = 20612, .bound = 256 }, .{ .regs = 183, .static = 20612, .bound = 256 }, .{ .regs = 183, .static = 20612, .bound = 256 }, .{ .regs = 163, .static = 20612, .bound = 256 }, .{ .regs = 163, .static = 20612, .bound = 256 } } },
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
