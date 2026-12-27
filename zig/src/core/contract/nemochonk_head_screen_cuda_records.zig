//! NemoChonk CUDA 0-ULP Certified 4-bit Shadow Proxy LM Head (nc_head_screen.cu): 14 symbols across sm_80..sm_121.
const std = @import("std");
const registry = @import("registry.zig");

pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_pack_lbf11", .symbol = "nc_hs_pack_lbf11", .image = "nc_head_screen", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_pack_bf16", .symbol = "nc_hs_pack_bf16", .image = "nc_head_screen", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 52, .static = 0, .bound = 128 }, .{ .regs = 52, .static = 0, .bound = 128 }, .{ .regs = 52, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_xnorm", .symbol = "nc_hs_xnorm", .image = "nc_head_screen", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 68, .bound = 256 }, .{ .regs = 33, .static = 68, .bound = 256 }, .{ .regs = 33, .static = 68, .bound = 256 }, .{ .regs = 36, .static = 68, .bound = 256 }, .{ .regs = 36, .static = 68, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_scan_r1", .symbol = "nc_hs_scan_r1", .image = "nc_head_screen", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 48, .static = 48, .bound = 128 }, .{ .regs = 45, .static = 48, .bound = 128 }, .{ .regs = 45, .static = 48, .bound = 128 }, .{ .regs = 48, .static = 48, .bound = 128 }, .{ .regs = 48, .static = 48, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_scan_mr", .symbol = "nc_hs_scan_mr", .image = "nc_head_screen", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 56, .static = 240, .bound = 128 }, .{ .regs = 56, .static = 240, .bound = 128 }, .{ .regs = 56, .static = 240, .bound = 128 }, .{ .regs = 56, .static = 240, .bound = 128 }, .{ .regs = 56, .static = 240, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_scan_r8", .symbol = "nc_hs_scan_r8", .image = "nc_head_screen", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 72, .static = 480, .bound = 128 }, .{ .regs = 72, .static = 480, .bound = 128 }, .{ .regs = 72, .static = 480, .bound = 128 }, .{ .regs = 96, .static = 480, .bound = 128 }, .{ .regs = 96, .static = 480, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_seed_lbf11", .symbol = "nc_hs_seed_lbf11", .image = "nc_head_screen", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 68, .bound = 256 }, .{ .regs = 40, .static = 68, .bound = 256 }, .{ .regs = 40, .static = 68, .bound = 256 }, .{ .regs = 40, .static = 68, .bound = 256 }, .{ .regs = 40, .static = 68, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_seed_bf16", .symbol = "nc_hs_seed_bf16", .image = "nc_head_screen", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 68, .bound = 256 }, .{ .regs = 40, .static = 68, .bound = 256 }, .{ .regs = 40, .static = 68, .bound = 256 }, .{ .regs = 44, .static = 68, .bound = 256 }, .{ .regs = 44, .static = 68, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_filter_compact", .symbol = "nc_hs_filter_compact", .image = "nc_head_screen", .threads = 1024, .min_sm = 80 }, .usage = .{ .{ .regs = 24, .static = 320, .bound = 1024 }, .{ .regs = 24, .static = 320, .bound = 1024 }, .{ .regs = 24, .static = 320, .bound = 1024 }, .{ .regs = 36, .static = 320, .bound = 1024 }, .{ .regs = 36, .static = 320, .bound = 1024 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_rescore_lbf11", .symbol = "nc_hs_rescore_lbf11", .image = "nc_head_screen", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 96, .static = 0, .bound = 128 }, .{ .regs = 96, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_rescore_bf16", .symbol = "nc_hs_rescore_bf16", .image = "nc_head_screen", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 116, .static = 0, .bound = 128 }, .{ .regs = 116, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_fallback_lbf11", .symbol = "nc_hs_fallback_lbf11", .image = "nc_head_screen", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 52, .static = 32, .bound = 128 }, .{ .regs = 52, .static = 32, .bound = 128 }, .{ .regs = 52, .static = 32, .bound = 128 }, .{ .regs = 47, .static = 32, .bound = 128 }, .{ .regs = 47, .static = 32, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_fallback_bf16", .symbol = "nc_hs_fallback_bf16", .image = "nc_head_screen", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 32, .bound = 128 }, .{ .regs = 40, .static = 32, .bound = 128 }, .{ .regs = 40, .static = 32, .bound = 128 }, .{ .regs = 40, .static = 32, .bound = 128 }, .{ .regs = 40, .static = 32, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_head_screen nc_hs_finalize", .symbol = "nc_hs_finalize", .image = "nc_head_screen", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 28, .static = 64, .bound = 256 }, .{ .regs = 29, .static = 64, .bound = 256 }, .{ .regs = 29, .static = 64, .bound = 256 }, .{ .regs = 31, .static = 64, .bound = 256 }, .{ .regs = 31, .static = 64, .bound = 256 } } },
};

pub const cuda_132 = [_]registry.Override{};

test "NemoChonk nc_head_screen records: all 14 symbols unique, on nc_head_screen image, fit every SM" {
    try std.testing.expectEqual(@as(usize, 14), cuda.len);
    for (cuda, 0..) |r, i| {
        try std.testing.expect(std.mem.startsWith(u8, r.launch.symbol, "nc_hs_"));
        try std.testing.expectEqualStrings("nc_head_screen", r.launch.image);
        try std.testing.expectEqual(@as(u32, 80), r.launch.min_sm);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
        for (cuda[i + 1 ..]) |o| try std.testing.expect(!std.mem.eql(u8, r.launch.symbol, o.launch.symbol));
    }
}
