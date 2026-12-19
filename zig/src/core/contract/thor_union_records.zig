//! Thor 262K sparse union pre-pass resources are read from the compiled sm_110 cubin by the limits runner.
const std = @import("std");
const limits = @import("limits.zig");
const reg = @import("registry.zig");

pub const records = [_]reg.CudaRecord{.{
    .launch = .{
        .name = "Thor 262K sparse union pre-pass",
        .symbol = "tf_thor_union",
        .image = "thor_union",
        .threads = 512,
        .min_sm = 110,
        .max_sm = 110,
    },
    .usage = reg.none,
}};

test "Thor union launch counts on sm_110 alone and skips release SMs" {
    for (records) |r| {
        for (limits.sms, r.usage) |t, u| {
            const want: reg.TargetDecision = if (t.sm < 110) .below_minimum else .above_maximum;
            try std.testing.expectEqual(want, reg.targetDecision(r, t, u));
        }
        try std.testing.expectEqual(
            reg.TargetDecision.applicable,
            reg.targetDecision(r, limits.thor, .{ .regs = 48, .static = 45824, .bound = r.launch.threads }),
        );
    }
    try std.testing.expectEqual(@as(usize, 0), try reg.checkCuda(std.testing.allocator, &records, true));
}
