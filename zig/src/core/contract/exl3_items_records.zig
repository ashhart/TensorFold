//! EXL3 item projections, compiled with nvcc 13.0.88 for the five recorded SMs.
const std = @import("std");
const registry = @import("registry.zig");

pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "exl3_experts tf_exl3_gateup_fold_2", .symbol = "tf_exl3_gateup_fold_2", .image = "exl3_experts", .threads = 128 }, .usage = .{ .{ .regs = 155, .static = 32832 }, .{ .regs = 128, .static = 32832 }, .{ .regs = 128, .static = 32832 }, .{ .regs = 147, .static = 32832 }, .{ .regs = 147, .static = 32832 } }, .later_pending = true },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_down_items_2", .symbol = "tf_exl3_down_items_2", .image = "exl3_experts", .threads = 128 }, .usage = .{ .{ .regs = 157, .static = 32832 }, .{ .regs = 128, .static = 32832 }, .{ .regs = 128, .static = 32832 }, .{ .regs = 148, .static = 32832 }, .{ .regs = 148, .static = 32832 } }, .later_pending = true },
};

test "EXL3 item launches fit the five measured targets" {
    try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &cuda, true));
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}
