//! NemoChonk CUDA chunk-parallel DSA Top-K launches (nc_dsa_topk_par.cu): all 4 symbols across sm_80..sm_121.
const std = @import("std");
const registry = @import("registry.zig");

pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "nemochonk_dsa_topk nc_dsa_ix_topk_par_init", .symbol = "nc_dsa_ix_topk_par_init", .image = "nc_dsa_topk_par", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 46, .static = 8300, .bound = 256 }, .{ .regs = 48, .static = 8300, .bound = 256 }, .{ .regs = 48, .static = 8300, .bound = 256 }, .{ .regs = 56, .static = 8300, .bound = 256 }, .{ .regs = 56, .static = 8300, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_dsa_topk nc_dsa_ix_topk_par_hist", .symbol = "nc_dsa_ix_topk_par_hist", .image = "nc_dsa_topk_par", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 34, .static = 8240, .bound = 256 }, .{ .regs = 34, .static = 8240, .bound = 256 }, .{ .regs = 34, .static = 8240, .bound = 256 }, .{ .regs = 40, .static = 8240, .bound = 256 }, .{ .regs = 40, .static = 8240, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_dsa_topk nc_dsa_ix_topk_par_count", .symbol = "nc_dsa_ix_topk_par_count", .image = "nc_dsa_topk_par", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 40, .static = 64, .bound = 256 }, .{ .regs = 40, .static = 64, .bound = 256 }, .{ .regs = 40, .static = 64, .bound = 256 }, .{ .regs = 45, .static = 64, .bound = 256 }, .{ .regs = 45, .static = 64, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_dsa_topk nc_dsa_ix_topk_par_scatter", .symbol = "nc_dsa_ix_topk_par_scatter", .image = "nc_dsa_topk_par", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 46, .static = 80, .bound = 256 }, .{ .regs = 46, .static = 80, .bound = 256 }, .{ .regs = 46, .static = 80, .bound = 256 }, .{ .regs = 37, .static = 80, .bound = 256 }, .{ .regs = 37, .static = 80, .bound = 256 } } },
};

pub const cuda_132 = [_]registry.Override{};

test "NemoChonk nc_dsa_topk_par records: all 4 symbols unique, on nc_dsa_topk_par image, fit every SM" {
    try std.testing.expectEqual(@as(usize, 4), cuda.len);
    for (cuda, 0..) |r, i| {
        try std.testing.expect(std.mem.startsWith(u8, r.launch.symbol, "nc_dsa_ix_topk_par_"));
        try std.testing.expectEqualStrings("nc_dsa_topk_par", r.launch.image);
        try std.testing.expectEqual(@as(u32, 80), r.launch.min_sm);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
        for (cuda[i + 1 ..]) |o| try std.testing.expect(!std.mem.eql(u8, r.launch.symbol, o.launch.symbol));
    }
}
