//! Missing 13.0 resources still refuse qualification after measured rows are restored.
const std = @import("std");
const registry = @import("registry.zig");
test {
    _ = @import("qwen3_asr_cuda_records.zig");
}
const limits = @import("limits.zig");
const none = registry.none;
const cuda_pending = registry.cuda_pending;
const dsv41_pending = registry.dsv41_pending;
const cuda = registry.cuda;
const checkCuda = registry.checkCuda;
const targetDecision = registry.targetDecision;
const TargetDecision = registry.TargetDecision;

test {
    _ = @import("flashnext_exl3_pending.zig");
}
test "EXL3 prompt resource records select measured CUDA 13.4 usage without changing older compiler records" {
    const record = for (cuda) |candidate| {
        if (std.mem.eql(u8, candidate.launch.name, "exl3_candidate tf_exl3_prompt_2")) break candidate;
    } else return error.MissingExl3PromptRecord;
    const older = registry.usageFor(record, .{ .major = 13, .minor = 3 });
    const current = registry.usageFor(record, .{ .major = 13, .minor = 4 });
    for (current, 0..) |usage, index| {
        try std.testing.expectEqual(@as(u32, if (index < 3) 80 else 77), usage.regs);
        try std.testing.expectEqual(@as(u32, if (index < 3) 80 else 79), older[index].regs);
        try std.testing.expectEqual(@as(u32, 32768), usage.static);
        try std.testing.expectEqual(@as(u32, 256), usage.bound);
    }
}
test "unmeasured CUDA records cannot pass a compiled resource check" {
    for (cuda_pending) |r| {
        if (!std.meta.eql(none, r.usage)) continue;
        try std.testing.expectEqual(limits.sms.len, try checkCuda(std.testing.allocator, &.{r}, true));
    }
}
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
        try std.testing.expectEqual(none, registry.usageFor(r, .{ .major = 13, .minor = 2 }));
        if (!std.mem.startsWith(u8, r.launch.symbol, "tf_dense_rows_scaled_"))
            try std.testing.expectEqual(none, registry.usageFor(r, .{ .major = 14, .minor = 0 }));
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
    _ = @import("qmmf_bf16_tails_records.zig"); // its own test: BF16 narrow/prompt tails and reduce_cols
    _ = @import("qmmf_prompt_records.zig"); // its own test: the 128-row BF16 prompt entries
    _ = @import("qmmf_sk1_pending.zig"); // its own test: the four physical SK1 nvcc 13.0 receipts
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

fn cudaRecord(symbol: []const u8) !registry.CudaRecord {
    for (cuda_pending ++ @import("dory_cuda_records.zig").cuda ++ cuda) |r|
        if (std.mem.eql(u8, symbol, r.launch.symbol)) return r;
    return error.MissingCudaRecord;
}

fn expectUsage(r: registry.CudaRecord, version: limits.Nvcc, regs: [5]u32, local: [5]u32, static: u32, bound: u32) !void {
    var expected: [5]limits.Usage = undefined;
    for (&expected, regs, local) |*u, reg, bytes| u.* = .{ .regs = reg, .static = static, .bound = bound, .local = bytes };
    try std.testing.expectEqualDeep(expected, registry.usageFor(r, version));
}

fn expectDensePending(version: ?limits.Nvcc) !void {
    inline for (.{ "c4_1", "c4_4", "c4_16", "c2_32" }) |suffix| {
        inline for (.{ "", "scaled_" }) |scaled| {
            inline for (.{ "tf_dense_rows_", "tf_ctl_dense_rows_" }) |stem| {
                const r = try cudaRecord(stem ++ scaled ++ suffix);
                try std.testing.expectEqualDeep(none, registry.usageFor(r, version));
            }
        }
    }
}

test "dense rows release records carry nvcc 13.0 measurements" {
    inline for (.{
        .{ "c4_1", [5]u32{ 63, 64, 64, 64, 64 }, [5]u32{ 63, 64, 64, 69, 69 } },
        .{ "c4_4", [5]u32{ 80, 80, 80, 84, 84 }, [5]u32{ 80, 80, 80, 84, 84 } },
        .{ "c4_16", [5]u32{ 128, 128, 128, 127, 127 }, [5]u32{ 128, 128, 128, 127, 127 } },
        .{ "c2_32", [5]u32{ 128, 128, 128, 128, 128 }, [5]u32{ 128, 128, 128, 128, 128 } },
    }) |row| {
        inline for (.{ .{ "", row[1] }, .{ "scaled_", row[2] } }) |pair| {
            inline for (.{ "tf_dense_rows_", "tf_ctl_dense_rows_" }) |stem| {
                const r = try cudaRecord(stem ++ pair[0] ++ row[0]);
                try expectUsage(r, .{ .major = 13, .minor = 0 }, pair[1], @splat(0), 0, 256);
                try std.testing.expectEqualDeep(registry.usageFor(r, .{ .major = 13, .minor = 0 }), registry.usageFor(r, null));
            }
        }
    }
}

test "dense rows later records remain pending below nvcc 13.5" {
    for ([_]u32{ 2, 3, 4 }) |minor| try expectDensePending(.{ .major = 13, .minor = minor });
}

test "dense rows nvcc 13.5 measurements remain the newest at or below 14.0" {
    inline for (.{
        .{ "c4_1", [5]u32{ 63, 64, 64, 64, 64 }, [5]u32{ 0, 0, 0, 0, 0 } },
        .{ "c4_4", [5]u32{ 80, 80, 80, 80, 80 }, [5]u32{ 0, 0, 0, 0, 0 } },
        .{ "c4_16", [5]u32{ 128, 128, 128, 128, 128 }, [5]u32{ 0, 0, 0, 32, 32 } },
        .{ "c2_32", [5]u32{ 128, 128, 128, 128, 128 }, [5]u32{ 8, 8, 8, 48, 48 } },
    }) |row| {
        inline for (.{ "", "scaled_" }) |scaled| {
            inline for (.{ "tf_dense_rows_", "tf_ctl_dense_rows_" }) |stem| {
                const r = try cudaRecord(stem ++ scaled ++ row[0]);
                for ([_]limits.Nvcc{ .{ .major = 13, .minor = 5 }, .{ .major = 14, .minor = 0 } }) |version|
                    try expectUsage(r, version, row[1], row[2], 0, 256);
            }
        }
    }
}

test "dense rows inherited scaled records retain their compiler-specific values" {
    inline for (.{
        .{ "1", [5]u32{ 30, 40, 40, 38, 38 }, [5]u32{ 30, 40, 40, 38, 38 }, [5]u32{ 30, 40, 40, 38, 38 } },
        .{ "4", [5]u32{ 38, 38, 38, 45, 45 }, [5]u32{ 38, 38, 38, 40, 40 }, [5]u32{ 38, 38, 38, 40, 40 } },
        .{ "16", [5]u32{ 79, 79, 79, 98, 98 }, [5]u32{ 79, 79, 79, 98, 98 }, [5]u32{ 79, 79, 79, 96, 96 } },
        .{ "32", [5]u32{ 127, 127, 127, 180, 180 }, [5]u32{ 127, 127, 127, 180, 180 }, [5]u32{ 127, 127, 127, 180, 180 } },
    }) |row| {
        const r = try cudaRecord("tf_dense_rows_scaled_" ++ row[0]);
        try expectUsage(r, .{ .major = 13, .minor = 0 }, row[1], @splat(0), 0, 256);
        for ([_]u32{ 2, 4 }) |minor|
            try std.testing.expectEqualDeep(none, registry.usageFor(r, .{ .major = 13, .minor = minor }));
        try expectUsage(r, .{ .major = 13, .minor = 3 }, row[2], @splat(0), 0, 256);
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 5 }, .{ .major = 14, .minor = 0 } }) |version|
            try expectUsage(r, version, row[3], @splat(0), 0, 256);
    }
}

test "MHC nvcc 13.4 selection is unchanged by the dense rows compiler floor" {
    inline for (.{
        .{ "qwen35_mhc_enter", [5]u32{ 18, 18, 18, 17, 17 }, 0, 0 },
        .{ "qwen35_mhc_route", [5]u32{ 40, 40, 40, 39, 39 }, 1068, 0 },
        .{ "qwen35_mhc_merge", [5]u32{ 28, 29, 29, 28, 28 }, 0, 0 },
        .{ "qwen35_mhc_leave", [5]u32{ 22, 24, 24, 18, 18 }, 0, 0 },
        .{ "tf_q35_tap", [5]u32{ 28, 26, 26, 26, 26 }, 0, 256 },
    }) |row| {
        const r = try cudaRecord(row[0]);
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 4 }, .{ .major = 13, .minor = 5 }, .{ .major = 14, .minor = 0 } }) |version|
            try expectUsage(r, version, row[1], @splat(0), row[2], row[3]);
    }
}

test "dense rows compiler set starts at nvcc 13.5" {
    try std.testing.expectEqual(limits.Nvcc{ .major = 13, .minor = 4 }, registry.setFor(.{ .major = 13, .minor = 4 }));
    try std.testing.expectEqual(limits.Nvcc{ .major = 13, .minor = 5 }, registry.setFor(.{ .major = 13, .minor = 5 }));
    try std.testing.expectEqual(limits.Nvcc{ .major = 13, .minor = 5 }, registry.setFor(.{ .major = 14, .minor = 0 }));
}
