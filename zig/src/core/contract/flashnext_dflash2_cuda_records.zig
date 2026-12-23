//! Flash Next CUDA DFlash2 launch geometry and 5-SM compiler usage receipts (nvcc 13.0, 13.2, 13.3).
const limits = @import("limits.zig");
const registry = @import("registry.zig");
const C = registry.CudaRecord;

fn usageOf(comptime bound: u32, comptime regs: [5]u32, comptime static: u32) [limits.sms.len]limits.Usage {
    var usage: [limits.sms.len]limits.Usage = undefined;
    inline for (regs, 0..) |r, i| usage[i] = .{ .regs = r, .static = static, .bound = bound };
    return usage;
}

fn record(comptime name: []const u8, comptime symbol: []const u8, comptime threads: u32, comptime bound: u32, comptime regs: [5]u32, comptime static: u32) C {
    return .{
        .launch = .{ .name = name, .symbol = symbol, .image = "flashnext_dflash2", .threads = threads, .min_sm = 80 },
        .usage = usageOf(bound, regs, static),
    };
}

/// nvcc 13.0.88 usage across sm_80/86/89/120/121 under exact glue flags (0 bytes local memory on every SM).
pub const cuda = [_]C{
    record("flashnext_dflash2 tf_fn_df2_rope_init", "tf_fn_df2_rope_init", 64, 64, .{ 28, 30, 30, 30, 30 }, 0),
    record("flashnext_dflash2 tf_fn_df2_embed", "tf_fn_df2_embed", 256, 256, .{ 16, 16, 16, 34, 34 }, 0),
    record("flashnext_dflash2 tf_fn_df2_norm16", "tf_fn_df2_norm16", 256, 256, .{ 21, 22, 22, 29, 29 }, 32),
    record("flashnext_dflash2 tf_fn_df2_norm", "tf_fn_df2_norm", 256, 256, .{ 20, 20, 20, 40, 40 }, 32),
    record("flashnext_dflash2 tf_fn_df2_conv", "tf_fn_df2_conv", 256, 256, .{ 20, 20, 20, 22, 22 }, 0),
    record("flashnext_dflash2 tf_fn_df2_ctx_kv", "tf_fn_df2_ctx_kv", 32, 32, .{ 36, 34, 36, 40, 40 }, 512),
    record("flashnext_dflash2 tf_fn_df2_block_qkv", "tf_fn_df2_block_qkv", 32, 32, .{ 34, 36, 36, 38, 38 }, 512),
    record("flashnext_dflash2 tf_fn_df2_attend", "tf_fn_df2_attend", 256, 256, .{ 42, 60, 60, 56, 56 }, 19488),
    record("flashnext_dflash2 tf_fn_df2_attend_merge", "tf_fn_df2_attend_merge", 32, 32, .{ 56, 54, 51, 54, 54 }, 0),
    record("flashnext_dflash2 tf_fn_df2_silu_mul", "tf_fn_df2_silu_mul", 256, 256, .{ 16, 16, 16, 16, 16 }, 0),
    record("flashnext_dflash2 tf_fn_df2_topk16_split", "tf_fn_df2_topk16_split", 256, 256, .{ 64, 64, 64, 103, 103 }, 108),
    record("flashnext_dflash2 tf_fn_df2_topk16_merge", "tf_fn_df2_topk16_merge", 32, 32, .{ 28, 32, 28, 27, 27 }, 0),
    record("flashnext_dflash2 tf_fn_df2_walk", "tf_fn_df2_walk", 256, 256, .{ 31, 34, 34, 36, 36 }, 516),
    record("flashnext_dflash2 tf_fn_df2_walk_sampled", "tf_fn_df2_walk_sampled", 256, 256, .{ 34, 37, 37, 40, 40 }, 516),
    record("flashnext_dflash2 tf_fn_df2_gather_taps", "tf_fn_df2_gather_taps", 256, 256, .{ 32, 34, 34, 26, 26 }, 0),
    record("flashnext_dflash2 tf_fn_df2_ctx_kv_batch", "tf_fn_df2_ctx_kv_batch", 32, 32, .{ 42, 44, 42, 56, 56 }, 512),
};

/// nvcc 13.2.86 usage where it differs from nvcc 13.0.88 on sm_120/121 (0 bytes local memory on every SM).
pub const cuda_132 = [_]registry.Override{
    .{ .name = "flashnext_dflash2 tf_fn_df2_attend_merge", .usage = usageOf(32, .{ 56, 54, 51, 53, 53 }, 0) },
    .{ .name = "flashnext_dflash2 tf_fn_df2_ctx_kv", .usage = usageOf(32, .{ 36, 34, 36, 42, 42 }, 512) },
    .{ .name = "flashnext_dflash2 tf_fn_df2_walk_sampled", .usage = usageOf(256, .{ 34, 37, 37, 38, 38 }, 516) },
    .{ .name = "flashnext_dflash2 tf_fn_df2_ctx_kv_batch", .usage = usageOf(32, .{ 42, 44, 42, 52, 52 }, 512) },
};

/// nvcc 13.3.73 usage where it differs from nvcc 13.2.86 on sm_120/121 (0 bytes local memory on every SM).
pub const cuda_133 = [_]registry.Override{
    .{ .name = "flashnext_dflash2 tf_fn_df2_rope_init", .usage = usageOf(64, .{ 28, 30, 30, 28, 28 }, 0) },
    .{ .name = "flashnext_dflash2 tf_fn_df2_topk16_split", .usage = usageOf(256, .{ 64, 64, 64, 106, 106 }, 108) },
};

test "Flash Next DFlash2 launch records cover all 16 production symbols and qualify across 5 SMs" {
    const std = @import("std");
    try std.testing.expectEqual(@as(usize, 16), cuda.len);
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 } }) |rel| {
            var rr = r;
            rr.usage = registry.usageFor(r, rel);
            try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{rr}, true));
        }
    }
}
