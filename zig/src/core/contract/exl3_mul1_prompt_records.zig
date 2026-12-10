//! Mul1 4-bit prompt GEMMs, fused rot_in, and FIXED_K2=8 grouped decode on CUDA (exl3_experts.cu).
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn usage(regs: [5]u32, static: u32, bound: u32) [5]limits.Usage {
    var out: [5]limits.Usage = undefined;
    for (&out, regs) |*u, count| u.* = .{ .regs = count, .static = static, .bound = bound };
    return out;
}

/// Five-SM nvcc 13.0.88 usage for all five mul1 kernels; nvcc 13.3 usage is in pending_133.zig.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "exl3_experts tf_exl3_grouped_mul1_k8_nt4", .symbol = "tf_exl3_grouped_mul1_k8_nt4", .image = "exl3_experts", .threads = 128, .min_sm = 80 }, .usage = usage(.{ 80, 72, 72, 79, 79 }, 16448, 0), .later_pending = true },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_grouped_mul1_k8_nt2", .symbol = "tf_exl3_grouped_mul1_k8_nt2", .image = "exl3_experts", .threads = 128, .min_sm = 80 }, .usage = usage(.{ 56, 55, 55, 64, 64 }, 8256, 0), .later_pending = true },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_experts_rot_in_fused", .symbol = "tf_exl3_experts_rot_in_fused", .image = "exl3_experts", .threads = 256, .min_sm = 80 }, .usage = usage(.{ 29, 30, 30, 26, 26 }, 0, 256), .later_pending = true },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_gu_mul1", .symbol = "tf_exl3_prompt_gu_mul1", .image = "exl3_experts", .threads = 256, .min_sm = 80 }, .usage = usage(.{ 126, 128, 128, 121, 121 }, 48256, 256), .later_pending = true },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_down_mul1", .symbol = "tf_exl3_prompt_down_mul1", .image = "exl3_experts", .threads = 256, .min_sm = 80 }, .usage = usage(.{ 122, 122, 122, 127, 127 }, 33408, 256), .later_pending = true },
};

test "exl3 mul1 prompt and k8 records fit all five SMs on measured releases" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(a, &cuda, true));
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqualDeep(r.usage, registry.usageFor(r, .{ .major = 13, .minor = 0 }));
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(r, .{ .major = 13, .minor = 2 }));
        const u_133 = registry.usageFor(r, .{ .major = 13, .minor = 3 });
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        for (limits.sms, u_133) |t, u| {
            try std.testing.expect(u.regs > 0);
            try std.testing.expectEqual(@as(usize, 0), try limits.cuda(r.launch, u, t, &out, a));
        }
    }
}
