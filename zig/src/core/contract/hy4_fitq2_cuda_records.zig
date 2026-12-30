//! Hy4-flash FITQ 2.0 CUDA MoE launches (`hy4_fitq2`) 5-SM records.
const std = @import("std");
const registry = @import("registry.zig");
const U = @import("limits.zig").Usage;

fn sameS(b: u32, s: u32, r80: u32, r86: u32, r89: u32, r120: u32, r121: u32) [5]U {
    return .{
        .{ .regs = r80, .static = s, .bound = b },
        .{ .regs = r86, .static = s, .bound = b },
        .{ .regs = r89, .static = s, .bound = b },
        .{ .regs = r120, .static = s, .bound = b },
        .{ .regs = r121, .static = s, .bound = b },
    };
}

pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_rot_in", .symbol = "tf_hy4_fitq2_rot_in", .image = "hy4_fitq2", .threads = 128 }, .usage = sameS(128, 2560, 32, 40, 40, 40, 40) },
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_moe_pack", .symbol = "tf_hy4_fitq2_moe_pack", .image = "hy4_fitq2", .threads = 256 }, .usage = sameS(256, 1152, 33, 40, 40, 40, 40) },
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_moe_gu_c8", .symbol = "tf_hy4_fitq2_moe_gu_c8", .image = "hy4_fitq2", .threads = 256 }, .usage = sameS(256, 1024, 76, 76, 76, 76, 76) },
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_moe_gu_c7", .symbol = "tf_hy4_fitq2_moe_gu_c7", .image = "hy4_fitq2", .threads = 256 }, .usage = sameS(256, 1024, 80, 80, 80, 78, 78) },
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_moe_gu_any", .symbol = "tf_hy4_fitq2_moe_gu_any", .image = "hy4_fitq2", .threads = 256 }, .usage = sameS(256, 1024, 79, 78, 78, 114, 114) },
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_moe_gu_epilogue", .symbol = "tf_hy4_fitq2_moe_gu_epilogue", .image = "hy4_fitq2", .threads = 128 }, .usage = sameS(128, 4608, 40, 40, 40, 48, 48) },
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_moe_dn_c8", .symbol = "tf_hy4_fitq2_moe_dn_c8", .image = "hy4_fitq2", .threads = 256 }, .usage = sameS(256, 1024, 76, 64, 64, 64, 64) },
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_moe_dn_c7", .symbol = "tf_hy4_fitq2_moe_dn_c7", .image = "hy4_fitq2", .threads = 256 }, .usage = sameS(256, 1024, 80, 80, 80, 78, 78) },
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_moe_dn_any", .symbol = "tf_hy4_fitq2_moe_dn_any", .image = "hy4_fitq2", .threads = 256 }, .usage = sameS(256, 1024, 64, 64, 64, 80, 80) },
    .{ .launch = .{ .name = "hy4_fitq2 tf_hy4_fitq2_moe_dn_epilogue_f32", .symbol = "tf_hy4_fitq2_moe_dn_epilogue_f32", .image = "hy4_fitq2", .threads = 128 }, .usage = sameS(128, 2560, 32, 40, 40, 40, 40) },
};

test "Hy4 FITQ 2.0 CUDA: every launch is in the live registry and fits every SM" {
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
    }
}
