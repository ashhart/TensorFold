//! TFQ v6's A8 MoE launches on CUDA: X-ahead prepasses, batched projections and BF16 prompt tiles.
const registry = @import("registry.zig");

/// nvcc 13.0 usage (`kernel-contract-limits` on sm_80/86/89/120/121 images), compiler of the release fatbins.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "tfq6 moe tf_tfq6_moe_prep_x_a8_pf", .symbol = "tf_tfq6_moe_prep_x_a8_pf", .image = "tfq6", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "tfq6 moe tf_tfq6_moe_a8_xq", .symbol = "tf_tfq6_moe_a8_xq", .image = "tfq6", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 23, .static = 0, .bound = 256 }, .{ .regs = 24, .static = 0, .bound = 256 }, .{ .regs = 24, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_swiglu_a8_batched", .symbol = "tf_tfq6_moe_gu_swiglu_a8_batched", .image = "tfq6", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 128, .static = 42304, .bound = 256 }, .{ .regs = 128, .static = 42304, .bound = 256 }, .{ .regs = 128, .static = 42304, .bound = 256 }, .{ .regs = 128, .static = 42304, .bound = 256 }, .{ .regs = 128, .static = 42304, .bound = 256 } } },
    .{ .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8_batched", .symbol = "tf_tfq6_moe_down_a8_batched", .image = "tfq6", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 125, .static = 34112, .bound = 256 }, .{ .regs = 126, .static = 34112, .bound = 256 }, .{ .regs = 126, .static = 34112, .bound = 256 }, .{ .regs = 127, .static = 34112, .bound = 256 }, .{ .regs = 127, .static = 34112, .bound = 256 } } },
    .{ .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8_32", .symbol = "tf_tfq6_moe_down_a8_32", .image = "tfq6", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 104, .static = 17792, .bound = 256 }, .{ .regs = 104, .static = 17792, .bound = 256 }, .{ .regs = 104, .static = 17792, .bound = 256 }, .{ .regs = 124, .static = 17792, .bound = 256 }, .{ .regs = 124, .static = 17792, .bound = 256 } }, .later_pending = true },
};

/// The strip kernels have a live measurement on sm_121. Keep other targets pending.
fn strip(comptime symbol: []const u8) registry.CudaRecord {
    var usage = registry.none;
    for (@import("limits.zig").sms, &usage) |sm, *u| {
        if (sm.sm == 121) u.* = .{ .regs = 128, .static = 34432, .bound = 256 };
    }
    return .{
        .launch = .{ .name = "tfq6 moe " ++ symbol, .symbol = symbol, .image = "tfq6", .threads = 256, .min_sm = 80 },
        .usage = usage,
        .later_pending = true,
    };
}

pub const pending = [_]registry.CudaRecord{
    strip("tf_tfq6_moe_gu_a8_strip_32"),
    strip("tf_tfq6_moe_down_a8_strip_32"),
};

test "TFQ v6 A8 CUDA: unique launches and only the unmeasured strip targets pending" {
    const t = @import("std").testing;
    for (cuda ++ pending, 0..) |r, i| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(@import("std").mem.eql(u8, active.launch.symbol, r.launch.symbol));
        try t.expectEqual(@as(usize, 1), found);
        const missing: usize = if (i < cuda.len) 0 else 4;
        try t.expectEqual(missing, try registry.checkCuda(t.allocator, &.{r}, true));
        if (i >= cuda.len) for (@import("limits.zig").sms, r.usage) |sm, u| {
            try t.expectEqual(sm.sm == 121, u.regs != 0);
        };
    }
}
