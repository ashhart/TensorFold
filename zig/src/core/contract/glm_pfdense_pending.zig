//! GLM's fused EXL3 prefill (TF_GLM_DENSE_EXL3): DeepSeek V4.1's pfdense source in GLM's own images, unmeasured.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

/// The three tiles GLM launches a width (cuda_dense_exl3_ops.zig Pfd); no nvcc receipt yet, so gate 5 refuses them.
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "glm_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE", .image = "glm_pfdense_k8", .threads = 256, .dynamic = 47104, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE", .image = "glm_pfdense_k8", .threads = 128, .dynamic = 40960, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE", .image = "glm_pfdense_k8", .threads = 128, .dynamic = 32768, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE", .image = "glm_pfdense_k10", .threads = 256, .dynamic = 48640, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE", .image = "glm_pfdense_k10", .threads = 128, .dynamic = 43008, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE", .image = "glm_pfdense_k10", .threads = 128, .dynamic = 34816, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE", .image = "glm_pfdense_k12", .threads = 256, .dynamic = 50176, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE", .image = "glm_pfdense_k12", .threads = 128, .dynamic = 45056, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE", .image = "glm_pfdense_k12", .threads = 128, .dynamic = 36864, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE", .image = "glm_pfdense_k16", .threads = 256, .dynamic = 53248, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE", .image = "glm_pfdense_k16", .threads = 128, .dynamic = 49152, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "glm_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE", .symbol = "_ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE", .image = "glm_pfdense_k16", .threads = 128, .dynamic = 40960, .opt_in = true, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
};

test "GLM pfdense: each launch is registered once, at DeepSeek's geometry, and refuses every SM until measured" {
    const t = std.testing;
    for (records) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try t.expectEqual(@as(usize, 1), found);
        try t.expectEqual(@as(usize, limits.sms.len), try registry.checkCuda(t.allocator, &.{r}, true));
        const twin = for (registry.all_cuda) |d| {
            if (std.mem.startsWith(u8, d.launch.image, "dsv41_") and std.mem.eql(u8, d.launch.image[6..], r.launch.image[4..]) and
                std.mem.eql(u8, d.launch.symbol, r.launch.symbol)) break d;
        } else return error.MissingDeepSeekRecord;
        try t.expectEqual(twin.launch.threads, r.launch.threads);
        try t.expectEqual(twin.launch.dynamic, r.launch.dynamic);
        try t.expectEqual(twin.launch.opt_in, r.launch.opt_in);
    }
}
