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

/// nvcc 13.0 usage across sm_80/86/89/120/121 under exact glue flags (0 bytes register spill on every SM).
pub const cuda = [_]C{
    record("flashnext_dflash2 tf_fn_df2_embed", "tf_fn_df2_embed", 256, 256, .{ 16, 16, 16, 34, 34 }, 0),
    record("flashnext_dflash2 tf_fn_df2_norm16", "tf_fn_df2_norm16", 256, 256, .{ 21, 22, 22, 29, 29 }, 32),
    record("flashnext_dflash2 tf_fn_df2_norm", "tf_fn_df2_norm", 256, 256, .{ 20, 20, 20, 40, 40 }, 32),
    record("flashnext_dflash2 tf_fn_df2_conv", "tf_fn_df2_conv", 256, 256, .{ 20, 20, 20, 22, 22 }, 0),
    record("flashnext_dflash2 tf_fn_df2_ctx_kv", "tf_fn_df2_ctx_kv", 32, 32, .{ 42, 42, 42, 60, 60 }, 512),
    record("flashnext_dflash2 tf_fn_df2_block_qkv", "tf_fn_df2_block_qkv", 32, 32, .{ 42, 42, 42, 56, 56 }, 512),
    record("flashnext_dflash2 tf_fn_df2_attend", "tf_fn_df2_attend", 32, 32, .{ 64, 128, 82, 80, 80 }, 0),
    record("flashnext_dflash2 tf_fn_df2_attend_merge", "tf_fn_df2_attend_merge", 32, 32, .{ 56, 54, 51, 54, 54 }, 0),
    record("flashnext_dflash2 tf_fn_df2_silu_mul", "tf_fn_df2_silu_mul", 256, 256, .{ 16, 16, 16, 16, 16 }, 0),
    record("flashnext_dflash2 tf_fn_df2_topk16", "tf_fn_df2_topk16", 256, 256, .{ 40, 40, 40, 52, 52 }, 3076),
    record("flashnext_dflash2 tf_fn_df2_walk", "tf_fn_df2_walk", 256, 256, .{ 31, 34, 34, 36, 36 }, 516),
    record("flashnext_dflash2 tf_fn_df2_walk_sampled", "tf_fn_df2_walk_sampled", 256, 256, .{ 32, 38, 38, 40, 40 }, 516),
    record("flashnext_dflash2 tf_fn_df2_gather_taps", "tf_fn_df2_gather_taps", 256, 256, .{ 32, 34, 34, 26, 26 }, 0),
    record("flashnext_dflash2 tf_fn_df2_ctx_kv_batch", "tf_fn_df2_ctx_kv_batch", 32, 32, .{ 42, 44, 42, 60, 60 }, 512),
};

/// nvcc 13.2 usage where it differs from nvcc 13.0 on sm_120/121 (0 bytes spill on every SM).
pub const cuda_132 = [_]registry.Override{
    .{ .name = "flashnext_dflash2 tf_fn_df2_attend_merge", .usage = usageOf(32, .{ 56, 54, 51, 53, 53 }, 0) },
    .{ .name = "flashnext_dflash2 tf_fn_df2_block_qkv", .usage = usageOf(32, .{ 42, 42, 42, 46, 46 }, 512) },
    .{ .name = "flashnext_dflash2 tf_fn_df2_ctx_kv", .usage = usageOf(32, .{ 42, 42, 42, 52, 52 }, 512) },
    .{ .name = "flashnext_dflash2 tf_fn_df2_topk16", .usage = usageOf(256, .{ 40, 40, 40, 20, 20 }, 3076) },
};

/// nvcc 13.3 matches nvcc 13.2 on every Flash Next DFlash2 symbol across all 5 SMs.
pub const cuda_133 = cuda_132;

test "Flash Next DFlash2 launch records cover all 14 production symbols and qualify across 5 SMs" {
    const std = @import("std");
    try std.testing.expectEqual(@as(usize, 14), cuda.len);
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
    }
}
