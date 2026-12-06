//! ByteHinge kernel launch limits measured with nvcc 13.0 through 13.4.
const registry = @import("registry.zig");
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "embed_rows bh_embed_equal", .symbol = "bh_embed_equal", .image = "embed_rows", .threads = 256 }, .usage = .{ .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "embed_rows bh_embed_lookup", .symbol = "bh_embed_lookup", .image = "embed_rows", .threads = 256 }, .usage = .{ .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "embed_rows bh_embed_lookup_short", .symbol = "bh_embed_lookup_short", .image = "embed_rows", .threads = 128 }, .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "embed_rows bh_embed_pack", .symbol = "bh_embed_pack", .image = "embed_rows", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 } } },
    .{ .launch = .{ .name = "embed_rows bh_embed_restore", .symbol = "bh_embed_restore", .image = "embed_rows", .threads = 128 }, .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 } } },
};
pub const cuda_131 = [_]registry.Override{
    .{ .name = "embed_rows bh_embed_pack", .usage = .{ .{ .regs = 32, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 }, .{ .regs = 32, .static = 4, .bound = 256 } } },
    .{ .name = "embed_rows bh_embed_restore", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
};
pub const cuda_132 = [_]registry.Override{
    .{ .name = "embed_rows bh_embed_pack", .usage = .{ .{ .regs = 32, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 }, .{ .regs = 30, .static = 4, .bound = 256 }, .{ .regs = 30, .static = 4, .bound = 256 } } },
    .{ .name = "embed_rows bh_embed_restore", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 36, .static = 0, .bound = 128 }, .{ .regs = 36, .static = 0, .bound = 128 } } },
};
pub const cuda_133 = [_]registry.Override{
    .{ .name = "embed_rows bh_embed_lookup_short", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 30, .static = 0, .bound = 128 }, .{ .regs = 30, .static = 0, .bound = 128 } } },
    .{ .name = "embed_rows bh_embed_restore", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 30, .static = 0, .bound = 128 }, .{ .regs = 30, .static = 0, .bound = 128 } } },
};
pub const cuda_134 = [_]registry.Override{
    .{ .name = "embed_rows bh_embed_lookup_short", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 32, .static = 0, .bound = 128 } } },
    .{ .name = "embed_rows bh_embed_restore", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 32, .static = 0, .bound = 128 } } },
};

/// Add this codec's measured overrides to the matching compiler release, preserving every other launch.
pub fn withCompilerSets(comptime base: anytype) [base.len + 1]registry.CudaSet {
    var sets = [_]registry.CudaSet{.{ .release = .{ .major = 13, .minor = 1 }, .usage = &cuda_131 }} ++ base;
    for (base, 1..) |set, i| {
        if (!registry.newer(set.release, sets[i - 1].release))
            @compileError("ByteHinge CUDA compiler records require unique releases in ascending order");
        if (set.release.major != 13) continue;
        const extra: []const registry.Override = switch (set.release.minor) {
            2 => &cuda_132,
            3 => &cuda_133,
            4 => &cuda_134,
            else => continue,
        };
        sets[i].usage = &(set.usage[0..set.usage.len].* ++ extra[0..extra.len].*);
    }
    return sets;
}
