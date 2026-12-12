//! Qwen4 DFlash2 CUDA launches; usage derived from cubin ELF images by kernel-contract-limits.
const std = @import("std");
const limits = @import("limits.zig");
const registry = @import("registry.zig");
const C = registry.CudaRecord;

fn record(comptime sym: [:0]const u8, comptime threads: u32, comptime bound: u32, comptime regs: [5]u32, comptime static: u32) C {
    var usage: [limits.sms.len]limits.Usage = undefined;
    inline for (regs, 0..) |r, i| usage[i] = .{ .regs = r, .static = static, .bound = bound };
    return .{
        .launch = .{ .name = "fitq_qwen4_dflash2 " ++ sym, .symbol = sym, .image = "fitq_qwen4_dflash2", .threads = threads },
        .usage = usage,
    };
}

pub const cuda = [_]C{
    record("q4_df2_tap_copy", 256, 256, .{ 12, 12, 12, 12, 12 }, 0),
    record("q4_df2_build_resid", 256, 256, .{ 14, 14, 14, 16, 16 }, 0),
    record("q4_df2_norm16", 256, 256, .{ 21, 22, 22, 29, 29 }, 32),
    record("q4_df2_norm", 256, 256, .{ 20, 20, 20, 40, 40 }, 32),
    record("q4_df2_conv", 256, 256, .{ 20, 20, 20, 22, 22 }, 0),
    record("q4_df2_ctx_kv", 32, 32, .{ 32, 31, 32, 35, 35 }, 512),
    record("q4_df2_block_qkv", 32, 32, .{ 33, 32, 35, 34, 34 }, 512),
    record("q4_df2_attend", 32, 32, .{ 96, 128, 96, 96, 96 }, 0),
    record("q4_df2_attend_merge", 32, 32, .{ 56, 54, 51, 53, 53 }, 0),
    record("q4_df2_silu_mul_gu", 256, 256, .{ 20, 20, 20, 19, 19 }, 0),
    record("q4_df2_topk16", 256, 256, .{ 40, 40, 40, 20, 20 }, 3076),
    record("q4_df2_walk", 256, 256, .{ 31, 34, 34, 40, 40 }, 516),
};

test "qwen4 dflash2 cuda records: every launch is unique, registered once, and fits every SM" {
    try std.testing.expectEqual(@as(usize, 12), cuda.len);
    for (cuda, 0..) |r, i| {
        for (cuda[i + 1 ..]) |t| try std.testing.expect(!std.mem.eql(u8, r.launch.symbol, t.launch.symbol));
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
    }
}
