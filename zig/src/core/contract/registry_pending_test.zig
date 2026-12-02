//! Missing 13.0 resources still refuse qualification after measured rows are restored.
const std = @import("std");
const registry = @import("registry.zig");
test {
    _ = @import("qwen3_asr_cuda_records.zig");
}
const limits = @import("limits.zig");
const pending_132 = @import("pending_132.zig");
const none = registry.none;
const cuda_pending = registry.cuda_pending;
const dsv41_pending = registry.dsv41_pending;
const cuda = registry.cuda;
const checkCuda = registry.checkCuda;
const targetDecision = registry.targetDecision;
const TargetDecision = registry.TargetDecision;
test "CUDA lane resources distinguish recorded launches from missing receipts" {
    for (cuda_pending) |r| {
        try std.testing.expect(r.launch.threads > 0);
        var missing: usize = 0;
        for (limits.sms, r.usage) |sm, usage| {
            if (targetDecision(r, sm, usage) != .applicable) continue;
            if (usage.regs == 0) missing += 1 else {
                var text: std.ArrayList(u8) = .empty;
                defer text.deinit(std.testing.allocator);
                try std.testing.expectEqual(@as(usize, 0), try limits.cuda(r.launch, usage, sm, &text, std.testing.allocator));
            }
        }
        try std.testing.expectEqual(missing, try checkCuda(std.testing.allocator, &.{r}, true));
        for (cuda) |measured| try std.testing.expect(!std.mem.eql(u8, r.launch.symbol, measured.launch.symbol));
    }
}

test "DeepSeek recorded resources fit and missing applicable receipts still refuse" {
    for (dsv41_pending) |record| {
        const applicable = targetDecision(record, limits.sms[4], record.usage[4]) == .applicable;
        const missing = std.meta.eql(none, record.usage);
        try std.testing.expectEqual(applicable and missing, (try checkCuda(std.testing.allocator, &.{record}, true)) > 0);
    }
}

test "optional shared-memory variants are N/A while supported variants still require measured usage" {
    const t = limits.sms[4];
    const a = std.testing.allocator;
    var oversized: usize = 0;
    for (dsv41_pending) |r| if (r.launch.dynamic > t.smem_optin) {
        try std.testing.expectEqual(TargetDecision.optional_shared_limit, targetDecision(r, t, r.usage[4]));
        try std.testing.expectEqual(@as(usize, 0), try checkCuda(a, &.{r}, true));
        oversized += 1;
    };
    try std.testing.expectEqual(@as(usize, 7), oversized);
    const supported = dsv41_pending[0];
    try std.testing.expectEqual(TargetDecision.applicable, targetDecision(supported, t, supported.usage[4]));
    try std.testing.expectEqual(@as(usize, 0), try checkCuda(a, &.{supported}, true));
    var unmeasured = supported;
    unmeasured.usage = none;
    try std.testing.expect(try checkCuda(a, &.{unmeasured}, true) > 0);
}

test "Dory resources qualify all five measured SMs and preserve pending later compilers" {
    for (@import("dory_cuda_records.zig").cuda) |r| {
        try std.testing.expectEqual(@as(usize, 0), try checkCuda(std.testing.allocator, &.{r}, true));
        try std.testing.expectEqual(r.usage, registry.usageFor(r, .{ .major = 13, .minor = 0 }));
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 14, .minor = 0 } }) |version|
            try std.testing.expectEqual(pending_132.lookup(r.launch.name, version) orelse none, registry.usageFor(r, version));
    }
}

test "targeted CUDA launches still refuse every missing applicable receipt" {
    var record: registry.CudaRecord = .{
        .launch = .{ .name = "targeted fixture", .symbol = "tf_targeted_fixture", .image = "fixture", .threads = 128, .min_sm = 120 },
        .usage = none,
    };
    try std.testing.expectEqual(@as(usize, 2), try checkCuda(std.testing.allocator, &.{record}, true));
    record.usage[3] = .{ .regs = 32, .static = 0, .bound = 128 };
    try std.testing.expectEqual(@as(usize, 1), try checkCuda(std.testing.allocator, &.{record}, true));
    record.usage[4] = record.usage[3];
    try std.testing.expectEqual(@as(usize, 0), try checkCuda(std.testing.allocator, &.{record}, true));
}

test {
    _ = @import("flashnext_heads_records.zig"); // its own test: the TP=2 DeltaNet twins' records
    _ = @import("moetile_records.zig"); // its own test: the shared down's slot-output entries
    _ = @import("qmmf_prompt_records.zig"); // its own test: the 128-row BF16 prompt entries
}

test "Unlimited-OCR-2's CUDA launches: nvcc 13.0's, 13.2's and 13.3's measured usage fit all five SMs, each once" {
    for (@import("uocr_cuda_records.zig").cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try checkCuda(std.testing.allocator, &.{r}, true));
        try std.testing.expectEqual(r.usage, registry.usageFor(r, .{ .major = 13, .minor = 0 }));
        for ([_]u8{ 2, 3 }) |minor| {
            var measured = r;
            measured.usage = registry.usageFor(r, .{ .major = 13, .minor = minor });
            try std.testing.expect(!std.meta.eql(measured.usage, none));
            try std.testing.expectEqual(@as(usize, 0), try checkCuda(std.testing.allocator, &.{measured}, true));
        }
    }
}
