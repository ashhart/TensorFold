//! Inkling 2's inkling2_ops, inkling2_rows images: every SM's compile records (nvcc 13.0, 13.2, 13.3).
const registry = @import("registry.zig");

/// nvcc 13.0's usage (nvcc -cubin per SM at the images' flags), the compiler of the release fatbins; 13.2 pending.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_embed", .symbol = "tf_ink2_embed", .image = "inkling2_ops", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 21, .static = 128, .bound = 256 }, .{ .regs = 19, .static = 128, .bound = 256 }, .{ .regs = 19, .static = 128, .bound = 256 }, .{ .regs = 22, .static = 128, .bound = 256 }, .{ .regs = 22, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_mix", .symbol = "tf_ink2_mix", .image = "inkling2_ops", .threads = 512, .min_sm = 80 }, .usage = .{ .{ .regs = 64, .static = 45712, .bound = 512 }, .{ .regs = 62, .static = 45712, .bound = 512 }, .{ .regs = 62, .static = 45712, .bound = 512 }, .{ .regs = 72, .static = 45712, .bound = 512 }, .{ .regs = 72, .static = 45712, .bound = 512 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_mix_roles", .symbol = "tf_ink2_mix_roles", .image = "inkling2_ops", .threads = 512, .min_sm = 80 }, .usage = .{ .{ .regs = 64, .static = 45712, .bound = 512 }, .{ .regs = 64, .static = 45712, .bound = 512 }, .{ .regs = 64, .static = 45712, .bound = 512 }, .{ .regs = 74, .static = 45712, .bound = 512 }, .{ .regs = 74, .static = 45712, .bound = 512 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_mix_reg", .symbol = "tf_ink2_mix_reg", .image = "inkling2_ops", .threads = 512, .min_sm = 80 }, .usage = .{ .{ .regs = 102, .static = 3616, .bound = 512 }, .{ .regs = 107, .static = 3616, .bound = 512 }, .{ .regs = 107, .static = 3616, .bound = 512 }, .{ .regs = 98, .static = 3616, .bound = 512 }, .{ .regs = 98, .static = 3616, .bound = 512 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_mix_roles_reg", .symbol = "tf_ink2_mix_roles_reg", .image = "inkling2_ops", .threads = 512, .min_sm = 80 }, .usage = .{ .{ .regs = 111, .static = 3616, .bound = 512 }, .{ .regs = 113, .static = 3616, .bound = 512 }, .{ .regs = 113, .static = 3616, .bound = 512 }, .{ .regs = 100, .static = 3616, .bound = 512 }, .{ .regs = 100, .static = 3616, .bound = 512 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_mix_rows", .symbol = "tf_ink2_mix_rows", .image = "inkling2_ops", .threads = 512, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 656, .bound = 512 }, .{ .regs = 40, .static = 656, .bound = 512 }, .{ .regs = 40, .static = 656, .bound = 512 }, .{ .regs = 40, .static = 656, .bound = 512 }, .{ .regs = 40, .static = 656, .bound = 512 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_rowdot", .symbol = "tf_ink2_rowdot", .image = "inkling2_ops", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 38, .static = 0, .bound = 256 }, .{ .regs = 38, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_rowdot_stream", .symbol = "tf_ink2_rowdot_stream", .image = "inkling2_ops", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 78, .static = 24576, .bound = 128 }, .{ .regs = 86, .static = 24576, .bound = 128 }, .{ .regs = 86, .static = 24576, .bound = 128 }, .{ .regs = 58, .static = 24576, .bound = 128 }, .{ .regs = 58, .static = 24576, .bound = 128 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_rowdot_small", .symbol = "tf_ink2_rowdot_small", .image = "inkling2_ops", .threads = 64, .dynamic = 49152, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 64 }, .{ .regs = 44, .static = 0, .bound = 64 }, .{ .regs = 40, .static = 0, .bound = 64 }, .{ .regs = 31, .static = 0, .bound = 64 }, .{ .regs = 31, .static = 0, .bound = 64 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_topk", .symbol = "tf_ink2_topk", .image = "inkling2_ops", .threads = 512, .min_sm = 80 }, .usage = .{ .{ .regs = 24, .static = 384, .bound = 512 }, .{ .regs = 23, .static = 384, .bound = 512 }, .{ .regs = 23, .static = 384, .bound = 512 }, .{ .regs = 36, .static = 384, .bound = 512 }, .{ .regs = 36, .static = 384, .bound = 512 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_conv", .symbol = "tf_ink2_conv", .image = "inkling2_ops", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_conv_rewind", .symbol = "tf_ink2_conv_rewind", .image = "inkling2_ops", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 26, .static = 0, .bound = 128 }, .{ .regs = 28, .static = 0, .bound = 128 }, .{ .regs = 28, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_softcap", .symbol = "tf_ink2_softcap", .image = "inkling2_ops", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 16, .static = 0, .bound = 0 }, .{ .regs = 18, .static = 0, .bound = 0 }, .{ .regs = 18, .static = 0, .bound = 0 }, .{ .regs = 16, .static = 0, .bound = 0 }, .{ .regs = 16, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_top1", .symbol = "tf_ink2_top1", .image = "inkling2_ops", .threads = 1024, .min_sm = 80 }, .usage = .{ .{ .regs = 13, .static = 256, .bound = 1024 }, .{ .regs = 16, .static = 256, .bound = 1024 }, .{ .regs = 16, .static = 256, .bound = 1024 }, .{ .regs = 18, .static = 256, .bound = 1024 }, .{ .regs = 18, .static = 256, .bound = 1024 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_race1", .symbol = "tf_ink2_race1", .image = "inkling2_ops", .threads = 1024, .min_sm = 80 }, .usage = .{ .{ .regs = 19, .static = 256, .bound = 1024 }, .{ .regs = 20, .static = 256, .bound = 1024 }, .{ .regs = 20, .static = 256, .bound = 1024 }, .{ .regs = 24, .static = 256, .bound = 1024 }, .{ .regs = 24, .static = 256, .bound = 1024 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_tobf", .symbol = "tf_ink2_tobf", .image = "inkling2_ops", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 12, .static = 0, .bound = 0 }, .{ .regs = 12, .static = 0, .bound = 0 }, .{ .regs = 12, .static = 0, .bound = 0 }, .{ .regs = 12, .static = 0, .bound = 0 }, .{ .regs = 12, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_put_words", .symbol = "tf_ink2_put_words", .image = "inkling2_ops", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 8, .static = 0, .bound = 0 }, .{ .regs = 8, .static = 0, .bound = 0 }, .{ .regs = 8, .static = 0, .bound = 0 }, .{ .regs = 10, .static = 0, .bound = 0 }, .{ .regs = 10, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_rowdot_tiles", .symbol = "tf_ink2_rowdot_tiles", .image = "inkling2_rows", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 98, .static = 24576, .bound = 256 }, .{ .regs = 98, .static = 24576, .bound = 256 }, .{ .regs = 98, .static = 24576, .bound = 256 }, .{ .regs = 106, .static = 24576, .bound = 256 }, .{ .regs = 106, .static = 24576, .bound = 256 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_rowdot_tiles_bf16", .symbol = "tf_ink2_rowdot_tiles_bf16", .image = "inkling2_rows", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 97, .static = 24576, .bound = 256 }, .{ .regs = 97, .static = 24576, .bound = 256 }, .{ .regs = 97, .static = 24576, .bound = 256 }, .{ .regs = 95, .static = 24576, .bound = 256 }, .{ .regs = 95, .static = 24576, .bound = 256 } } },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged", .symbol = "tf_ink2_rowdot_tiles_bf16_staged", .image = "inkling2_rows", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 125, .static = 12288, .bound = 256 }, .{ .regs = 125, .static = 12288, .bound = 256 }, .{ .regs = 125, .static = 12288, .bound = 256 }, .{ .regs = 125, .static = 12288, .bound = 256 }, .{ .regs = 125, .static = 12288, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_prompt_tail", .symbol = "tf_ink2_prompt_tail", .image = "inkling2_rows", .threads = 32, .min_sm = 80 }, .usage = .{ .{ .regs = 26, .static = 0, .bound = 32 }, .{ .regs = 30, .static = 0, .bound = 32 }, .{ .regs = 26, .static = 0, .bound = 32 }, .{ .regs = 24, .static = 0, .bound = 32 }, .{ .regs = 24, .static = 0, .bound = 32 } } },
};
/// nvcc 13.2's, where it differs: pending (no 13.2 compiler measured).
pub const cuda_132 = [_]registry.Override{};
/// The 64x16 prompt kernel's fixed source: sm_121 measured live by nvcc 13.0.88 (161 registers); other SMs pending.
const prompt_64x16_usage = blk: {
    var usage = registry.none;
    usage[4] = .{ .regs = 161, .static = 20480, .bound = 256 };
    break :blk usage;
};
/// Decode row-dot tiles: sm_121 measured live by nvcc 13.0.88 (57 and 59 registers); other SMs pending.
const rowdot_rows16_usage = blk: {
    var usage = registry.none;
    usage[4] = .{ .regs = 57, .static = 16384, .bound = 256 };
    break :blk usage;
};
const rowdot_rows16_bf16_usage = blk: {
    var usage = registry.none;
    usage[4] = .{ .regs = 59, .static = 16384, .bound = 256 };
    break :blk usage;
};
pub const pending = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_rowdot_bf16_64x16", .symbol = "tf_ink2_rowdot_bf16_64x16", .image = "inkling2_rows", .threads = 256, .min_sm = 80 }, .usage = prompt_64x16_usage, .later_pending = true },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_rowdot_rows16", .symbol = "tf_ink2_rowdot_rows16", .image = "inkling2_rows", .threads = 256, .min_sm = 80 }, .usage = rowdot_rows16_usage, .later_pending = true },
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_rowdot_rows16_bf16", .symbol = "tf_ink2_rowdot_rows16_bf16", .image = "inkling2_rows", .threads = 256, .min_sm = 80 }, .usage = rowdot_rows16_bf16_usage, .later_pending = true },
};
/// Unmeasured decode conv launch awaiting five-SM nvcc cubin receipts on a CUDA runner.
pub const conv_v2_pending = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "inkling2 ops tf_ink2_conv_v2", .symbol = "tf_ink2_conv_v2", .image = "inkling2_ops", .threads = 32, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
};
/// nvcc 13.3's, where it differs.
pub const cuda_133 = [_]registry.Override{
    .{ .name = "inkling2 ops tf_ink2_mix", .usage = .{ .{ .regs = 76, .static = 45712, .bound = 512 }, .{ .regs = 76, .static = 45712, .bound = 512 }, .{ .regs = 76, .static = 45712, .bound = 512 }, .{ .regs = 74, .static = 45712, .bound = 512 }, .{ .regs = 74, .static = 45712, .bound = 512 } } },
    .{ .name = "inkling2 ops tf_ink2_rowdot", .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 } } },
    .{ .name = "inkling2 ops tf_ink2_rowdot_tiles", .usage = .{ .{ .regs = 98, .static = 24576, .bound = 256 }, .{ .regs = 98, .static = 24576, .bound = 256 }, .{ .regs = 98, .static = 24576, .bound = 256 }, .{ .regs = 114, .static = 24576, .bound = 256 }, .{ .regs = 114, .static = 24576, .bound = 256 } } },
    .{ .name = "inkling2 ops tf_ink2_prompt_tail", .usage = .{ .{ .regs = 26, .static = 0, .bound = 32 }, .{ .regs = 30, .static = 0, .bound = 32 }, .{ .regs = 26, .static = 0, .bound = 32 }, .{ .regs = 23, .static = 0, .bound = 32 }, .{ .regs = 23, .static = 0, .bound = 32 } } },
};

test "Inkling 2 glue: pending launches record their measured SMs at nvcc 13.0 and keep the rest pending" {
    const std = @import("std");
    const limits = @import("limits.zig");
    try std.testing.expectEqual(@as(usize, 3), pending.len);
    try std.testing.expectEqual(limits.Usage{ .regs = 161, .static = 20480, .bound = 256 }, pending[0].usage[4]);
    try std.testing.expectEqual(limits.Usage{ .regs = 57, .static = 16384, .bound = 256 }, pending[1].usage[4]);
    try std.testing.expectEqual(limits.Usage{ .regs = 59, .static = 16384, .bound = 256 }, pending[2].usage[4]);
    for (pending) |r| {
        for (cuda) |measured| try std.testing.expect(!std.mem.eql(u8, measured.launch.symbol, r.launch.symbol));
        for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 } }) |v| {
            const u = registry.usageFor(r, v);
            for (u[0..4]) |other| try std.testing.expectEqual(@as(u32, 0), other.regs);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(std.testing.allocator);
            try std.testing.expectEqual(@as(usize, 0), try limits.cuda(r.launch, u[4], limits.sms[4], &out, std.testing.allocator));
        }
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 4 } }) |v|
            try std.testing.expectEqualDeep(registry.none, registry.usageFor(r, v));
        try std.testing.expectEqual(@as(usize, 4), try registry.checkCuda(std.testing.allocator, &.{r}, true));
    }
}

test "Inkling 2 glue: every launch is registered once and qualifies" {
    const std = @import("std");
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
    }
}
