//! The shared-id prompt kernels use resource records measured on their current ABI.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_gu", .symbol = "tf_exl3_prompt_gu", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_down", .symbol = "tf_exl3_prompt_down", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_gu_k6", .symbol = "tf_exl3_prompt_gu_k6", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_down_k6", .symbol = "tf_exl3_prompt_down_k6", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_gu_m4", .symbol = "tf_exl3_prompt_gu_m4", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_down_m4", .symbol = "tf_exl3_prompt_down_m4", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_gu_m6", .symbol = "tf_exl3_prompt_gu_m6", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_down_m6", .symbol = "tf_exl3_prompt_down_m6", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_gu_m8", .symbol = "tf_exl3_prompt_gu_m8", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_down_m8", .symbol = "tf_exl3_prompt_down_m8", .image = "exl3_experts", .threads = 256 }, .usage = registry.none },
};

pub fn owns(name: []const u8) bool {
    for (records) |r| if (std.mem.eql(u8, r.launch.name, name)) return true;
    return false;
}

test "EXL3 prompt: unmeasured compiler usage stays pending" {
    for (records) |r| for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 1 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 4 } }) |version| {
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(r, version));
    };
    try std.testing.expectEqual(@as(usize, 50), try registry.checkCuda(std.testing.allocator, &records, true));
}

test "EXL3 prompt: CUDA 13.3 has launch-bound measurements on every registered SM" {
    for (records) |r| {
        const usages = registry.usageFor(r, .{ .major = 13, .minor = 3 });
        var receipt = false; // a launch with a 13.3 receipt in measurements/pending_133.zig; the others stay pending
        for (@import("measurements/pending_133.zig").records) |o| receipt = receipt or std.mem.eql(u8, o.name, r.launch.name);
        if (!receipt) {
            try std.testing.expectEqualDeep(registry.none, usages);
            continue;
        }
        for (usages) |u| {
            try std.testing.expect(u.regs > 0 and u.static > 0);
            try std.testing.expectEqual(@as(u32, 256), u.bound);
        }
    }
}
