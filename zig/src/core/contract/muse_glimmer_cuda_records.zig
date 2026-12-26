//! Muse-Glimmer-1.5 CUDA vision and DFlash-2 BF16 block-embed launches; 13.0/13.2 pending, 13.3 measured.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const R = registry.CudaRecord;

fn rec(comptime img: []const u8, comptime sym: []const u8, comptime threads: u32) R {
    return .{
        .launch = .{ .name = img ++ " " ++ sym, .symbol = sym, .image = img, .threads = threads, .min_sm = 80 },
        .usage = registry.none,
        .later_pending = true,
    };
}

pub const pending = [_]R{
    rec("muse_glimmer_vision", "tf_mg_vis_patch_embed", 128),
    rec("muse_glimmer_vision", "tf_mg_vis_layer_norm", 256),
    rec("muse_glimmer_vision", "tf_mg_vis_rms_norm_weightless", 256),
    rec("muse_glimmer_vision", "tf_mg_vis_add_bias", 256),
    rec("muse_glimmer_vision", "tf_mg_vis_bias_gelu", 256),
    rec("muse_glimmer_vision", "tf_mg_vis_gelu", 256),
    rec("muse_glimmer_vision", "tf_mg_vis_bias_res_add", 256),
    rec("muse_glimmer_vision", "tf_mg_vis_permute", 256),
    rec("muse_glimmer_vision", "tf_mg_vis_rope2d", 256),
    rec("muse_glimmer_vision", "tf_mg_vis_attn", 128),
    rec("muse_glimmer_vision", "tf_mg_vis_video_pool", 256),
    rec("muse_glimmer_vision", "tf_mg_vis_pixel_shuffle", 256),
    rec("muse_glimmer_vision", "tf_mg_embed_override_f32", 256),
    rec("muse_glimmer_dflash2", "tf_mg_df_block_embed_bf16", 256),
};

/// Measured five-SM (sm_80/86/89/120/121) usage from nvcc 13.3.73 (`kernel-contract-limits`).
pub const cuda_133 = [_]registry.Override{
    .{ .name = "muse_glimmer_vision tf_mg_vis_patch_embed", .usage = .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 32, .static = 0, .bound = 128 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_layer_norm", .usage = .{ .{ .regs = 26, .static = 32, .bound = 256 }, .{ .regs = 26, .static = 32, .bound = 256 }, .{ .regs = 26, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_rms_norm_weightless", .usage = .{ .{ .regs = 23, .static = 32, .bound = 256 }, .{ .regs = 26, .static = 32, .bound = 256 }, .{ .regs = 26, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_add_bias", .usage = .{ .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_bias_gelu", .usage = .{ .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_gelu", .usage = .{ .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_bias_res_add", .usage = .{ .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_permute", .usage = .{ .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_rope2d", .usage = .{ .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 19, .static = 0, .bound = 256 }, .{ .regs = 19, .static = 0, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_attn", .usage = .{ .{ .regs = 48, .static = 6144, .bound = 128 }, .{ .regs = 40, .static = 6144, .bound = 128 }, .{ .regs = 40, .static = 6144, .bound = 128 }, .{ .regs = 36, .static = 6144, .bound = 128 }, .{ .regs = 36, .static = 6144, .bound = 128 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_video_pool", .usage = .{ .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_vis_pixel_shuffle", .usage = .{ .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 } } },
    .{ .name = "muse_glimmer_vision tf_mg_embed_override_f32", .usage = .{ .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 } } },
    .{ .name = "muse_glimmer_dflash2 tf_mg_df_block_embed_bf16", .usage = .{ .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 } } },
};

test "muse_glimmer CUDA records: 14 served launches are unique, pending on 13.0/13.2, and fit all SMs on 13.3" {
    for (pending, 0..) |r, i| {
        for (pending[i + 1 ..]) |o| try std.testing.expect(!std.mem.eql(u8, r.launch.symbol, o.launch.symbol));
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(r, .{ .major = 13, .minor = 0 }));
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(r, .{ .major = 13, .minor = 2 }));
        var measured = r;
        measured.usage = registry.usageFor(r, .{ .major = 13, .minor = 3 });
        try std.testing.expect(!std.meta.eql(measured.usage, registry.none));
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{measured}, true));
    }
    try std.testing.expectEqual(@as(usize, 14), pending.len);
    try std.testing.expectEqual(@as(usize, 14), cuda_133.len);
}
