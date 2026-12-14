//! Gemma 4's opt-in fused per-layer gather (gemma4_ple_gather): launch geometry only; resources pending until measured.
const registry = @import("registry.zig");
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "gemma4_ple_gather tf_gemma4_ple_gather_bf16", .symbol = "tf_gemma4_ple_gather_bf16", .image = "gemma4_ple_gather", .threads = 64 }, .usage = @splat(.{ .regs = 0, .static = 0 }) },
    .{ .launch = .{ .name = "gemma4_ple_gather tf_gemma4_ple_gather_f16", .symbol = "tf_gemma4_ple_gather_f16", .image = "gemma4_ple_gather", .threads = 64 }, .usage = @splat(.{ .regs = 0, .static = 0 }) },
};
test "Gemma 4 fused PLE gather: both launches are registered unmeasured, so no compiled resource check passes them yet" {
    const std = @import("std");
    try std.testing.expectEqual(@as(usize, 2), records.len);
    for (records) |r| {
        for (r.usage) |u| try std.testing.expectEqual(@as(u32, 0), u.regs);
        for (registry.cuda_pending) |p| {
            if (std.mem.eql(u8, p.launch.symbol, r.launch.symbol)) break;
        } else return error.TestUnexpectedResult;
    }
}
