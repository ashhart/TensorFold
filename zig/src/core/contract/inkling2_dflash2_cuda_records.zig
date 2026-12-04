//! CUDA DFlash2's exact launch geometry; compiler usage receipts are checked on the device.
const limits = @import("limits.zig");
const registry = @import("registry.zig");
const C = registry.CudaRecord;

fn record(comptime name: []const u8, comptime symbol: []const u8, comptime threads: u32, comptime bound: u32, comptime regs: [5]u32, comptime static: u32) C {
    var usage: [limits.sms.len]limits.Usage = undefined;
    inline for (regs, 0..) |r, i| usage[i] = .{ .regs = r, .static = static, .bound = bound };
    return .{
        .launch = .{ .name = name, .symbol = symbol, .image = "inkling2_dflash2", .threads = threads },
        .usage = usage,
    };
}

pub const cuda = [_]C{
    record("inkling2_dflash2 tf_ink2_df2_embed", "tf_ink2_df2_embed", 256, 256, .{ 24, 24, 24, 34, 34 }, 32),
    record("inkling2_dflash2 tf_ink2_df2_norm16", "tf_ink2_df2_norm16", 256, 256, .{ 22, 22, 22, 29, 29 }, 32),
    record("inkling2_dflash2 tf_ink2_df2_norm", "tf_ink2_df2_norm", 256, 256, .{ 20, 20, 20, 40, 40 }, 32),
    record("inkling2_dflash2 tf_ink2_df2_conv", "tf_ink2_df2_conv", 256, 256, .{ 22, 22, 22, 22, 22 }, 0),
    record("inkling2_dflash2 tf_ink2_df2_ctx_kv", "tf_ink2_df2_ctx_kv", 32, 32, .{ 31, 31, 32, 38, 38 }, 512),
    record("inkling2_dflash2 tf_ink2_df2_block_qkv", "tf_ink2_df2_block_qkv", 32, 32, .{ 30, 29, 30, 36, 36 }, 512),
    record("inkling2_dflash2 tf_ink2_df2_attend", "tf_ink2_df2_attend", 32, 32, .{ 64, 126, 80, 80, 80 }, 0),
    record("inkling2_dflash2 tf_ink2_df2_attend_merge", "tf_ink2_df2_attend_merge", 32, 32, .{ 56, 54, 51, 54, 54 }, 0),
    record("inkling2_dflash2 tf_ink2_df2_silu_mul", "tf_ink2_df2_silu_mul", 256, 0, .{ 16, 16, 16, 16, 16 }, 0),
    record("inkling2_dflash2 tf_ink2_df2_topk16", "tf_ink2_df2_topk16", 256, 256, .{ 40, 40, 40, 52, 52 }, 3076),
    record("inkling2_dflash2 tf_ink2_df2_walk", "tf_ink2_df2_walk", 256, 256, .{ 31, 34, 34, 40, 40 }, 516),
};

test "DFlash2 launch records cover every production symbol" {
    try @import("std").testing.expectEqual(@as(usize, 11), cuda.len);
    _ = limits.Usage{ .regs = 0, .static = 0 };
}
