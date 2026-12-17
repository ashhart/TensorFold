//! TFQ v6's A8 MoE launches on CUDA: the X-ahead prepasses and the two batched kernels that read them.
const registry = @import("registry.zig");

/// nvcc 13.0's usage (`kernel-contract-limits` on the sm_80/86/89/120/121 images), the compiler of the release fatbins.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "tfq6 moe tf_tfq6_moe_prep_x_a8_pf", .symbol = "tf_tfq6_moe_prep_x_a8_pf", .image = "tfq6", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "tfq6 moe tf_tfq6_moe_a8_xq", .symbol = "tf_tfq6_moe_a8_xq", .image = "tfq6", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 23, .static = 0, .bound = 256 }, .{ .regs = 24, .static = 0, .bound = 256 }, .{ .regs = 24, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_swiglu_a8_batched", .symbol = "tf_tfq6_moe_gu_swiglu_a8_batched", .image = "tfq6", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 128, .static = 42304, .bound = 256 }, .{ .regs = 128, .static = 42304, .bound = 256 }, .{ .regs = 128, .static = 42304, .bound = 256 }, .{ .regs = 128, .static = 42304, .bound = 256 }, .{ .regs = 128, .static = 42304, .bound = 256 } } },
    .{ .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8_batched", .symbol = "tf_tfq6_moe_down_a8_batched", .image = "tfq6", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 125, .static = 34112, .bound = 256 }, .{ .regs = 126, .static = 34112, .bound = 256 }, .{ .regs = 126, .static = 34112, .bound = 256 }, .{ .regs = 127, .static = 34112, .bound = 256 }, .{ .regs = 127, .static = 34112, .bound = 256 } } },
};

test "TFQ v6 A8 CUDA: every launch is in the live registry and fits every SM" {
    const t = @import("std").testing;
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(@import("std").mem.eql(u8, active.launch.name, r.launch.name));
        try t.expectEqual(@as(usize, 1), found);
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
    }
}
