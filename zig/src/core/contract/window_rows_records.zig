//! window_rows.cu's launches on CUDA (head dims 256 and 512) and window_pages.cu's, read by kernel-contract-limits.
const registry = @import("registry.zig");

/// nvcc 13.0's usage, the compiler of the release fatbins.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "window_rows tf_wrows_part_256", .symbol = "tf_wrows_part_256", .image = "window_rows", .threads = 256 }, .usage = .{ .{ .regs = 128, .static = 46208, .bound = 256 }, .{ .regs = 128, .static = 46208, .bound = 256 }, .{ .regs = 128, .static = 46208, .bound = 256 }, .{ .regs = 128, .static = 46208, .bound = 256 }, .{ .regs = 128, .static = 46208, .bound = 256 } } },
    .{ .launch = .{ .name = "window_rows tf_wrows_merge_256", .symbol = "tf_wrows_merge_256", .image = "window_rows", .threads = 256 }, .usage = .{ .{ .regs = 48, .static = 128, .bound = 256 }, .{ .regs = 48, .static = 128, .bound = 256 }, .{ .regs = 48, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "window_rows tf_wrows_prompt_256", .symbol = "tf_wrows_prompt_256", .image = "window_rows", .threads = 256, .dynamic = 81920, .opt_in = true }, .usage = .{ .{ .regs = 240, .static = 144, .bound = 256 }, .{ .regs = 242, .static = 144, .bound = 256 }, .{ .regs = 242, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 } } },
    .{ .launch = .{ .name = "window_rows tf_wrows_prompt_256_p32", .symbol = "tf_wrows_prompt_256_p32", .image = "window_rows", .threads = 256, .dynamic = 81920, .opt_in = true }, .usage = .{ .{ .regs = 252, .static = 144, .bound = 256 }, .{ .regs = 251, .static = 144, .bound = 256 }, .{ .regs = 251, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 } } },
    .{ .launch = .{ .name = "window_rows tf_wrows_part_512", .symbol = "tf_wrows_part_512", .image = "window_rows", .threads = 256, .dynamic = 65536, .opt_in = true }, .usage = .{ .{ .regs = 166, .static = 17536, .bound = 256 }, .{ .regs = 174, .static = 17536, .bound = 256 }, .{ .regs = 174, .static = 17536, .bound = 256 }, .{ .regs = 128, .static = 17536, .bound = 256 }, .{ .regs = 128, .static = 17536, .bound = 256 } } },
    .{ .launch = .{ .name = "window_rows tf_wrows_merge_512", .symbol = "tf_wrows_merge_512", .image = "window_rows", .threads = 256 }, .usage = .{ .{ .regs = 62, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "window_rows tf_wrows_prompt_512", .symbol = "tf_wrows_prompt_512", .image = "window_rows", .threads = 256, .dynamic = 81920, .opt_in = true }, .usage = .{ .{ .regs = 241, .static = 144, .bound = 256 }, .{ .regs = 242, .static = 144, .bound = 256 }, .{ .regs = 242, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 } } },
    .{ .launch = .{ .name = "window_rows tf_wrows_prompt_512_p32", .symbol = "tf_wrows_prompt_512_p32", .image = "window_rows", .threads = 256, .dynamic = 81920, .opt_in = true }, .usage = .{ .{ .regs = 249, .static = 144, .bound = 256 }, .{ .regs = 251, .static = 144, .bound = 256 }, .{ .regs = 251, .static = 144, .bound = 256 }, .{ .regs = 254, .static = 144, .bound = 256 }, .{ .regs = 254, .static = 144, .bound = 256 } } },
    .{ .launch = .{ .name = "window_pages tf_wrows_part_256_pg", .symbol = "tf_wrows_part_256_pg", .image = "window_pages", .threads = 256 }, .usage = .{ .{ .regs = 156, .static = 46208, .bound = 256 }, .{ .regs = 156, .static = 46208, .bound = 256 }, .{ .regs = 156, .static = 46208, .bound = 256 }, .{ .regs = 127, .static = 46208, .bound = 256 }, .{ .regs = 127, .static = 46208, .bound = 256 } } },
    .{ .launch = .{ .name = "window_pages tf_wrows_merge_256_pg", .symbol = "tf_wrows_merge_256_pg", .image = "window_pages", .threads = 256 }, .usage = .{ .{ .regs = 48, .static = 128, .bound = 256 }, .{ .regs = 60, .static = 128, .bound = 256 }, .{ .regs = 60, .static = 128, .bound = 256 }, .{ .regs = 60, .static = 128, .bound = 256 }, .{ .regs = 60, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "window_pages tf_wrows_prompt_256_pg", .symbol = "tf_wrows_prompt_256_pg", .image = "window_pages", .threads = 256, .dynamic = 81920, .opt_in = true }, .usage = .{ .{ .regs = 246, .static = 144, .bound = 256 }, .{ .regs = 246, .static = 144, .bound = 256 }, .{ .regs = 246, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 } } },
    .{ .launch = .{ .name = "window_pages tf_wrows_prompt_256_p32_pg", .symbol = "tf_wrows_prompt_256_p32_pg", .image = "window_pages", .threads = 256, .dynamic = 81920, .opt_in = true }, .usage = .{ .{ .regs = 250, .static = 144, .bound = 256 }, .{ .regs = 251, .static = 144, .bound = 256 }, .{ .regs = 251, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 } } },
    .{ .launch = .{ .name = "window_pages tf_wrows_part_512_pg", .symbol = "tf_wrows_part_512_pg", .image = "window_pages", .threads = 256, .dynamic = 65536, .opt_in = true }, .usage = .{ .{ .regs = 155, .static = 17536, .bound = 256 }, .{ .regs = 160, .static = 17536, .bound = 256 }, .{ .regs = 160, .static = 17536, .bound = 256 }, .{ .regs = 128, .static = 17536, .bound = 256 }, .{ .regs = 128, .static = 17536, .bound = 256 } } },
    .{ .launch = .{ .name = "window_pages tf_wrows_merge_512_pg", .symbol = "tf_wrows_merge_512_pg", .image = "window_pages", .threads = 256 }, .usage = .{ .{ .regs = 56, .static = 128, .bound = 256 }, .{ .regs = 56, .static = 128, .bound = 256 }, .{ .regs = 56, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 }, .{ .regs = 64, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "window_pages tf_wrows_prompt_512_pg", .symbol = "tf_wrows_prompt_512_pg", .image = "window_pages", .threads = 256, .dynamic = 81920, .opt_in = true }, .usage = .{ .{ .regs = 250, .static = 144, .bound = 256 }, .{ .regs = 251, .static = 144, .bound = 256 }, .{ .regs = 251, .static = 144, .bound = 256 }, .{ .regs = 253, .static = 144, .bound = 256 }, .{ .regs = 253, .static = 144, .bound = 256 } } },
    .{ .launch = .{ .name = "window_pages tf_wrows_prompt_512_p32_pg", .symbol = "tf_wrows_prompt_512_p32_pg", .image = "window_pages", .threads = 256, .dynamic = 81920, .opt_in = true }, .usage = .{ .{ .regs = 255, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 }, .{ .regs = 255, .static = 144, .bound = 256 } } },
    .{ .launch = .{ .name = "window_pages tf_wrows_put", .symbol = "tf_wrows_put", .image = "window_pages", .threads = 128 }, .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 44, .static = 0, .bound = 128 }, .{ .regs = 44, .static = 0, .bound = 128 }, .{ .regs = 38, .static = 0, .bound = 128 }, .{ .regs = 38, .static = 0, .bound = 128 } } },
};

/// Later compilers need fresh measurements after the decode partials and merge changed.
pub fn unmeasuredLater(name: []const u8, release: ?@import("limits.zig").Nvcc) bool {
    const v = release orelse return false;
    if (v.major < 13 or (v.major == 13 and v.minor < 2)) return false;
    const mem = @import("std").mem;
    for (cuda) |r| if (mem.eql(u8, r.launch.name, name))
        return mem.startsWith(u8, r.launch.symbol, "tf_wrows_part_") or
            mem.startsWith(u8, r.launch.symbol, "tf_wrows_merge_");
    return false;
}

test "window rows retain release receipts and refuse stale later decode resources" {
    const t = @import("std").testing;
    var pending: usize = 0;
    for (cuda) |r| {
        try t.expectEqual(r.usage, registry.usageFor(r, .{ .major = 13, .minor = 0 }));
        try t.expectEqual(r.usage, registry.usageFor(r, null));
        if (!unmeasuredLater(r.launch.name, .{ .major = 13, .minor = 2 })) continue;
        pending += 1;
        for ([_]@import("limits.zig").Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |v|
            try t.expectEqual(registry.none, registry.usageFor(r, v));
    }
    try t.expectEqual(@as(usize, 8), pending);
}
