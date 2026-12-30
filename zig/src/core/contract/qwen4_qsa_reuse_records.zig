//! Qwen4 MTP QSA reuse launch records; qualify each compiler release independently.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const Usage = limits.Usage;

const guard_usage: [limits.sms.len]Usage = .{
    .{ .regs = 12, .static = 3072, .bound = 256 },
    .{ .regs = 12, .static = 3072, .bound = 256 },
    .{ .regs = 12, .static = 3072, .bound = 256 },
    .{ .regs = 16, .static = 3072, .bound = 256 },
    .{ .regs = 16, .static = 3072, .bound = 256 },
};
const score_usage: [limits.sms.len]Usage = .{
    .{ .regs = 225, .static = 32768, .bound = 256 },
    .{ .regs = 225, .static = 32768, .bound = 256 },
    .{ .regs = 225, .static = 32768, .bound = 256 },
    .{ .regs = 220, .static = 32768, .bound = 256 },
    .{ .regs = 220, .static = 32768, .bound = 256 },
};
const select_usage: [limits.sms.len]Usage = .{
    .{ .regs = 48, .static = 1168, .bound = 1024 },
    .{ .regs = 54, .static = 1168, .bound = 1024 },
    .{ .regs = 54, .static = 1168, .bound = 1024 },
    .{ .regs = 63, .static = 1168, .bound = 1024 },
    .{ .regs = 63, .static = 1168, .bound = 1024 },
};

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "flashnext_batch_qwen4 fn_qsa_reuse_guard", .symbol = "fn_qsa_reuse_guard", .image = "flashnext_batch_qwen4", .threads = 256 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "flashnext_batch_qwen4 fn_qsa_scores_reuse", .symbol = "fn_qsa_scores_reuse", .image = "flashnext_batch_qwen4", .threads = 256 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "flashnext_batch_qwen4 fn_qsa_select_reuse", .symbol = "fn_qsa_select_reuse", .image = "flashnext_batch_qwen4", .threads = 1024 }, .usage = registry.none, .later_pending = true },
};

/// The 13.5 override, refreshed from kernel-contract-limits after each kernel change.
pub const cuda_135 = [_]registry.Override{
    .{ .name = "flashnext_batch_qwen4 fn_qsa_reuse_guard", .usage = guard_usage },
    .{ .name = "flashnext_batch_qwen4 fn_qsa_scores_reuse", .usage = score_usage },
    .{ .name = "flashnext_batch_qwen4 fn_qsa_select_reuse", .usage = select_usage },
};

test "Qwen4 QSA reuse compiler records remain pending until nvcc 13.5" {
    const none = registry.none;
    for (records, cuda_135) |record, release_135| {
        try std.testing.expectEqualDeep(none, registry.usageFor(record, .{ .major = 13, .minor = 0 }));
        for ([_]u32{ 2, 3, 4 }) |minor|
            try std.testing.expectEqualDeep(none, registry.usageFor(record, .{ .major = 13, .minor = minor }));
        try std.testing.expectEqualDeep(release_135.usage, registry.usageFor(record, .{ .major = 13, .minor = 5 }));
        try std.testing.expectEqualDeep(release_135.usage, registry.usageFor(record, .{ .major = 14, .minor = 0 }));
    }
}
