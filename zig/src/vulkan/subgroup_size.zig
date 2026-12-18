//! Shared full-wave32 stage admission, testable without Vulkan headers or a device.
const std = @import("std");

pub fn required(features: anytype, props: anytype, local: [3]u32, compute_stage: u32) ?u32 {
    if (!features.subgroup_size_control or !features.compute_full_subgroups) return null;
    if (props.requiredSubgroupSizeStages & compute_stage == 0) return null;
    if (props.minSubgroupSize > 32 or props.maxSubgroupSize < 32) return null;
    const threads = @as(u64, local[0]) * local[1] * local[2];
    if (local[0] == 0 or local[0] % 32 != 0) return null;
    if (threads > @as(u64, props.maxComputeWorkgroupSubgroups) * 32) return null;
    return 32;
}

pub fn shuffle32(features: anytype, props: anytype, stages: u32, ops: u32, compute_stage: u32, want: u32) bool {
    if (stages & compute_stage == 0 or ops & want != want) return false;
    return required(features, props, .{ 256, 1, 1 }, compute_stage) != null;
}

test "norm full-wave32 admission requires both features, compute stage, width and full workgroup capacity" {
    const Features = struct { subgroup_size_control: bool = true, compute_full_subgroups: bool = true };
    const Props = struct {
        requiredSubgroupSizeStages: u32 = 0x20,
        minSubgroupSize: u32 = 8,
        maxSubgroupSize: u32 = 64,
        maxComputeWorkgroupSubgroups: u32 = 8,
    };
    const t = std.testing;
    const group = [3]u32{ 256, 1, 1 };
    try t.expectEqual(@as(?u32, 32), required(Features{}, Props{}, group, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{ .subgroup_size_control = false }, Props{}, group, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{ .compute_full_subgroups = false }, Props{}, group, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{}, Props{ .requiredSubgroupSizeStages = 0x10 }, group, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{}, Props{ .minSubgroupSize = 64 }, group, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{}, Props{ .maxSubgroupSize = 16 }, group, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{}, Props{ .maxComputeWorkgroupSubgroups = 7 }, group, 0x20));
    try t.expectEqual(@as(?u32, 32), required(Features{}, Props{ .minSubgroupSize = 32, .maxSubgroupSize = 32 }, group, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{}, Props{}, .{ 255, 1, 1 }, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{}, Props{}, .{ 16, 16, 1 }, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{}, Props{}, .{ 0, 1, 1 }, 0x20));
    try t.expectEqual(@as(?u32, 32), required(Features{}, Props{}, .{ 32, 8, 1 }, 0x20));
    try t.expectEqual(@as(?u32, null), required(Features{}, Props{}, .{ 32, 9, 1 }, 0x20));
    for (0..4) |mask| {
        const features = Features{
            .subgroup_size_control = mask & 1 != 0,
            .compute_full_subgroups = mask & 2 != 0,
        };
        for (0..4) |ops| for ([_]u32{ 0, 0x10, 0x20, 0x30 }) |stages| {
            const want = mask == 3 and ops == 3 and stages & 0x20 != 0;
            try t.expectEqual(want, shuffle32(features, Props{}, stages, @intCast(ops), 0x20, 3));
        };
        try t.expect(!shuffle32(features, Props{ .maxComputeWorkgroupSubgroups = 7 }, 0x20, 3, 0x20, 3));
        try t.expect(!shuffle32(features, Props{ .minSubgroupSize = 64 }, 0x20, 3, 0x20, 3));
    }
}
