//! BF16 16-column quarter tiles and grouped BF16 quarter launches on CUDA (qmmf.cu), 64 threads, 16384 B dynamic smem.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn usage(regs: [5]u32) [5]limits.Usage {
    var out: [5]limits.Usage = undefined;
    for (&out, regs) |*u, count| u.* = .{ .regs = count, .static = 0, .bound = 64 };
    return out;
}

/// Five-SM nvcc 13.0.88 receipts inline; nvcc 13.3 receipts are in measurements/pending_133.zig.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "qmmf BF16 16-row quarter tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi16ELi1ELi2ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 64, .dynamic = 16384, .min_sm = 80 }, .usage = usage(.{ 64, 64, 64, 40, 40 }) },
    .{ .launch = .{ .name = "qmmf BF16 16-row quarter tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi16ELi1ELi2ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 64, .dynamic = 16384, .cluster = 8, .min_sm = 90 }, .usage = usage(.{ 51, 62, 51, 40, 40 }) },
    .{ .launch = .{ .name = "qmmf BF16 16-row quarter tile, fp32 out", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi16ELi1ELi2ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 64, .dynamic = 16384, .min_sm = 80 }, .usage = usage(.{ 64, 64, 64, 40, 40 }) },
    .{ .launch = .{ .name = "qmmf BF16 16-row quarter tile, fp32 out, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi16ELi1ELi2ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 64, .dynamic = 16384, .cluster = 8, .min_sm = 90 }, .usage = usage(.{ 51, 62, 51, 40, 40 }) },
    .{ .launch = .{ .name = "qmmf group BF16 quarter", .symbol = "tf_qmmf_group_bf16_quarter", .image = "qmmf", .threads = 64, .dynamic = 16384, .min_sm = 80 }, .usage = usage(.{ 71, 71, 71, 39, 39 }) },
    .{ .launch = .{ .name = "qmmf group BF16 quarter, cluster of 8", .symbol = "tf_qmmf_group_bf16_quarter_c", .image = "qmmf", .threads = 64, .dynamic = 16384, .cluster = 8, .min_sm = 90 }, .usage = usage(.{ 56, 63, 56, 37, 37 }) },
};

test "qmmf quarter records fit all applicable SMs on nvcc 13.0 and 13.3" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(a, &cuda, true));
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqualDeep(r.usage, registry.usageFor(r, .{ .major = 13, .minor = 0 }));
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 3 } }) |rel| {
            const u_rel = registry.usageFor(r, rel);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            for (limits.sms, u_rel) |t, u| {
                if (registry.targetDecision(r, t, u) != .applicable) continue;
                try std.testing.expect(u.regs > 0);
                try std.testing.expectEqual(@as(usize, 0), try limits.cuda(r.launch, u, t, &out, a));
            }
        }
    }
}
