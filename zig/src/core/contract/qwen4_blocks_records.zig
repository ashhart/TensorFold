//! Qwen4's opt-in TFP6 expert blocks and one-threadgroup router: threads and threadgroup bytes their sources reserve.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
const registry = @import("registry.zig");

/// metal_tfq6_blocks.metal under Metal 3.1: quant, gate/up and down are one simdgroup, dot four with xs[16][32] float4.
const blocks = [_]M{
    .{ .name = "qwen4-native blocks tfq6_block_quant", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native blocks tfq6_block_dot", .threads = 128, .reserved = 128, .tg_memory = 16 * 32 * 16 },
    .{ .name = "qwen4-native blocks tfq6_block_gate_up", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native blocks tfq6_block_down", .threads = 32, .reserved = 32, .tg_memory = 0 },
};
/// q4_route_group's vals[256], part[1024] and chosen[q4_top = 8] words, with q4_route's four planted faults.
const route_group = [_]M{
    .{ .name = "qwen4-native group q4_route_group", .threads = 1024, .reserved = 1024, .tg_memory = (256 + 1024 + 8) * 4 },
    .{ .name = "qwen4-native group bad_nan q4_route_group", .threads = 1024, .reserved = 1024, .tg_memory = (256 + 1024 + 8) * 4 },
    .{ .name = "qwen4-native group bad_repeat q4_route_group", .threads = 1024, .reserved = 1024, .tg_memory = (256 + 1024 + 8) * 4 },
    .{ .name = "qwen4-native group bad_tail q4_route_group", .threads = 1024, .reserved = 1024, .tg_memory = (256 + 1024 + 8) * 4 },
    .{ .name = "qwen4-native group bad_sums q4_route_group", .threads = 1024, .reserved = 1024, .tg_memory = (256 + 1024 + 8) * 4 },
};
/// TF_QWEN4_EXPERT_BLOCKS_CHECK's keep and count kernels, retained in the router library with 32-thread groups.
const check = [_]M{
    .{ .name = "qwen4-native group q4_check_keep", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native group q4_check_count", .threads = 32, .reserved = 32, .tg_memory = 0 },
};
pub const metal = blocks ++ route_group ++ check;

test "Qwen4 expert blocks and grouped router: each record is in the limits gate once and fits every Apple family" {
    for (metal) |record| {
        var found: usize = 0;
        for (registry.all_metal) |active| if (std.mem.eql(u8, active.name, record.name)) {
            try std.testing.expectEqualDeep(record, active);
            found += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkMetal(std.testing.allocator, &.{record}, true));
    }
}
