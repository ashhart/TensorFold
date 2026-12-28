//! Thor (sm_110) speculative dead-row MoE mask launch limits; compiled cubin usage is read on sm_110.
const std = @import("std");
const limits = @import("limits.zig");
const reg = @import("registry.zig");

pub const records = [_]reg.CudaRecord{.{
    .launch = .{
        .name = "Thor speculative dead-row MoE pick mask",
        .symbol = "tf_thor_vl1_mask_picks",
        .image = "thor_vl1_mask",
        .threads = 256,
        .min_sm = 110,
        .max_sm = 110,
    },
    .usage = reg.none,
}};

test "Thor VL1 mask launch counts on sm_110 alone and skips release SMs" {
    for (records) |r| {
        for (limits.sms, r.usage) |t, u| {
            const want: reg.TargetDecision = if (t.sm < 110) .below_minimum else .above_maximum;
            try std.testing.expectEqual(want, reg.targetDecision(r, t, u));
        }
        try std.testing.expectEqual(
            reg.TargetDecision.applicable,
            reg.targetDecision(r, limits.thor, .{ .regs = 16, .static = 0, .bound = r.launch.threads }),
        );
    }
    try std.testing.expectEqual(@as(usize, 0), try reg.checkCuda(std.testing.allocator, &records, true));
}
