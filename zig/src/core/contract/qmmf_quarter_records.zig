//! BF16 16-column quarter tiles and grouped BF16 quarter launches on CUDA (qmmf.cu), 64 threads, 16384 B dynamic smem.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

/// Usage zero (no nvcc 13.0 record yet); nvcc 13.3's five-SM receipts are in measurements/pending_133.zig.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "qmmf BF16 16-row quarter tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi16ELi1ELi2ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 64, .dynamic = 16384, .min_sm = 80 }, .usage = registry.none },
    .{ .launch = .{ .name = "qmmf BF16 16-row quarter tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi16ELi1ELi2ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 64, .dynamic = 16384, .cluster = 8, .min_sm = 90 }, .usage = registry.none },
    .{ .launch = .{ .name = "qmmf BF16 16-row quarter tile, fp32 out", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi16ELi1ELi2ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 64, .dynamic = 16384, .min_sm = 80 }, .usage = registry.none },
    .{ .launch = .{ .name = "qmmf BF16 16-row quarter tile, fp32 out, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi16ELi1ELi2ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 64, .dynamic = 16384, .cluster = 8, .min_sm = 90 }, .usage = registry.none },
    .{ .launch = .{ .name = "qmmf group BF16 quarter", .symbol = "tf_qmmf_group_bf16_quarter", .image = "qmmf", .threads = 64, .dynamic = 16384, .min_sm = 80 }, .usage = registry.none },
    .{ .launch = .{ .name = "qmmf group BF16 quarter, cluster of 8", .symbol = "tf_qmmf_group_bf16_quarter_c", .image = "qmmf", .threads = 64, .dynamic = 16384, .cluster = 8, .min_sm = 90 }, .usage = registry.none },
};

test "qmmf quarter records stay pending on 13.0 and fit all applicable SMs on 13.3" {
    const a = std.testing.allocator;
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(r, .{ .major = 13, .minor = 0 }));
        const usage_133 = registry.usageFor(r, .{ .major = 13, .minor = 3 });
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        for (limits.sms, usage_133) |t, u| {
            if (registry.targetDecision(r, t, u) != .applicable) continue;
            try std.testing.expect(u.regs > 0);
            try std.testing.expectEqual(@as(usize, 0), try limits.cuda(r.launch, u, t, &out, a));
        }
    }
}
