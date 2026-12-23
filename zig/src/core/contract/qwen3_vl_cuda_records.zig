//! Qwen3-VL's own CUDA launches: QK-norm + 3D mRoPE [24,20,20] and DeepStack residual injection.
const std = @import("std");
const registry = @import("registry.zig");

/// Contract launch records for the Qwen3-VL CUDA image.
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "qwen3_vl tf_q3vl_qk_mrope", .symbol = "tf_q3vl_qk_mrope", .image = "qwen3_vl", .threads = 64, .min_sm = 80 }, .usage = .{ .{ .regs = 25, .static = 8, .bound = 64 }, .{ .regs = 23, .static = 8, .bound = 64 }, .{ .regs = 23, .static = 8, .bound = 64 }, .{ .regs = 27, .static = 8, .bound = 64 }, .{ .regs = 27, .static = 8, .bound = 64 } }, .later_pending = true },
    .{ .launch = .{ .name = "qwen3_vl tf_q3vl_deepstack_add", .symbol = "tf_q3vl_deepstack_add", .image = "qwen3_vl", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 } }, .later_pending = true },
};

test "Qwen3-VL CUDA: every launch is in the live registry and fits every SM" {
    const t = std.testing;
    for (records) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try t.expectEqual(@as(usize, 1), found);
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
    }
}
