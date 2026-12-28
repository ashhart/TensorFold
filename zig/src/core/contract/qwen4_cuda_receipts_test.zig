//! Five-SM base receipts and measured CUDA 13.5 Qwen4 overrides stay separate by compiler and SM.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const fast = @import("weight_only_fast_records.zig");
const tiles = @import("projection_tile_records.zig");
const hcn = @import("qwen4_hcn_rows.zig");
const m1_opt = @import("qwen4_m1_opt_records.zig");
const utq_cuda = @import("utq_cuda_records.zig");
const qwen4_135 = @import("measurements/qwen4_135_sm120_121.zig");
fn fiveSm(name: []const u8) bool {
    for (fast.cuda ++ tiles.cuda ++ hcn.cuda) |r| if (std.mem.eql(u8, r.launch.name, name)) return true;
    return false;
}
fn isM1Opt(name: []const u8) bool {
    for (m1_opt.cuda) |r| if (std.mem.eql(u8, r.launch.name, name)) return true;
    return false;
}
fn isHcnGs64Pending(name: []const u8) bool {
    for (utq_cuda.qwen4_hcn_gs64) |r| if (std.mem.eql(u8, r.launch.name, name)) return true;
    return false;
}
fn isM1OptPending(name: []const u8) bool {
    for (m1_opt.pending) |r| if (std.mem.eql(u8, r.launch.name, name)) return true;
    return false;
}
fn qwen4GdnReceipt(name: []const u8) ?[limits.sms.len]limits.Usage {
    for (qwen4_135.records) |r| if (std.mem.eql(u8, r.name, name)) return r.usage;
    return null;
}
fn qwen4GdnPendingResidentThreads(symbol: []const u8) ?u32 {
    if (std.mem.eql(u8, symbol, "qwen4_gdn_m1_step_save")) return 1536;
    if (std.mem.eql(u8, symbol, "qwen4_gdn_prepare")) return 1152;
    if (std.mem.eql(u8, symbol, "qwen4_gdn_recur")) return 768;
    if (std.mem.eql(u8, symbol, "qwen4_gdn_recur_fast")) return 1024;
    if (std.mem.eql(u8, symbol, "qwen4_gdn_finish")) return 1536;
    return null;
}

/// Resource-bound upper limit on resident threads; the live SM query checks the block-slot cap.
fn resourceBoundResidentThreads(launch: limits.CudaLaunch, usage: limits.Usage, sm: limits.Sm) u32 {
    if (usage.regs == 0 or launch.threads == 0) return 0;
    const block_registers = limits.blockRegs(usage.regs, launch.threads);
    const by_registers = sm.regs_sm / block_registers;
    const by_threads = sm.threads_sm / launch.threads;
    const shared = usage.static + launch.dynamic;
    const by_shared = if (shared == 0) by_threads else sm.smem_optin / shared;
    return @min(by_registers, @min(by_threads, by_shared)) * launch.threads;
}
test "Qwen4 CUDA receipts: compiler resources are checked only on measured SMs" {
    const t = std.testing;
    const a = t.allocator;
    var count: usize = 0;
    var five: usize = 0;
    var m1_count: usize = 0;
    for (registry.all_cuda) |record| {
        if (!std.mem.startsWith(u8, record.launch.image, "qwen4_")) continue;
        if (std.mem.eql(u8, record.launch.symbol, "q4_exlr8_jobs")) {
            const measured = registry.usageFor(record, .{ .major = 13, .minor = 0 });
            try t.expectEqualDeep(limits.Usage{ .regs = 36, .static = 0, .bound = 32 }, measured[4]);
            for (measured[0..4]) |missing| try t.expectEqualDeep(limits.Usage{ .regs = 0, .static = 0 }, missing);
            try t.expectEqual(@as(usize, 4), try registry.checkCuda(a, &.{record}, true));
            for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            try t.expectEqual(@as(u32, 32), record.launch.threads);
            continue;
        }
        // The prompt GDN image carries sm_121 records only; its own test below checks them.
        if (std.mem.eql(u8, record.launch.image, "qwen4_prompt_state")) continue;
        if (std.mem.eql(u8, record.launch.image, "qwen4_paged_attn")) {
            // The opt-in paged score twin is unmeasured until its first device receipt; no compiler qualifies it.
            for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            continue;
        }
        if (fiveSm(record.launch.name)) {
            // The fast projection launches carry a five-SM 13.0 receipt; later compilers stay pending.
            five += 1;
            try t.expect(record.later_pending);
            try t.expectEqual(@as(usize, 0), try registry.checkCuda(a, &.{record}, true));
            for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            continue;
        }
        if (isM1OptPending(record.launch.name)) {
            // Keep measured 13.5 GDN receipts explicit; leave other Qwen4 M1 launches pending.
            for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            if (qwen4GdnReceipt(record.launch.name)) |receipt| {
                const expected_resident = qwen4GdnPendingResidentThreads(record.launch.symbol) orelse return error.MissingQwen4GdnOccupancyReceipt;
                for ([_]limits.Nvcc{ .{ .major = 13, .minor = 5 }, .{ .major = 14, .minor = 0 } }) |version|
                    try t.expectEqualDeep(receipt, registry.usageFor(record, version));
                for (limits.sms[3..5], receipt[3..5]) |sm, usage| {
                    try t.expectEqual(@as(u32, 0), usage.local); // no local-memory spills
                    try t.expectEqual(record.launch.threads, usage.bound);
                    try t.expectEqual(expected_resident, resourceBoundResidentThreads(record.launch, usage, sm));
                    var text: std.ArrayList(u8) = .empty;
                    defer text.deinit(a);
                    try t.expectEqual(@as(usize, 0), try limits.cuda(record.launch, usage, sm, &text, a));
                }
            } else {
                for ([_]limits.Nvcc{ .{ .major = 13, .minor = 5 }, .{ .major = 14, .minor = 0 } }) |version|
                    try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            }
            continue;
        }
        if (isM1Opt(record.launch.name)) {
            // The M=1 opt launches carry five-SM 13.3 receipts; Qwen4 GDN also has measured 13.5 SM120/121 rows.
            m1_count += 1;
            try t.expect(record.later_pending);
            for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            var fresh = record;
            fresh.usage = registry.usageFor(record, .{ .major = 13, .minor = 3 });
            try t.expectEqual(@as(usize, 0), try registry.checkCuda(a, &.{fresh}, true));
            if (qwen4GdnReceipt(record.launch.name)) |receipt| {
                try t.expectEqualDeep(receipt, registry.usageFor(record, .{ .major = 13, .minor = 5 }));
                try t.expectEqualDeep(receipt, registry.usageFor(record, .{ .major = 14, .minor = 0 }));
                for (limits.sms[3..5], receipt[3..5]) |sm, usage| {
                    try t.expectEqual(@as(u32, 0), usage.local); // no local-memory spills
                    try t.expectEqual(record.launch.threads, usage.bound);
                    try t.expectEqual(sm.threads_sm, resourceBoundResidentThreads(record.launch, usage, sm));
                    var text: std.ArrayList(u8) = .empty;
                    defer text.deinit(a);
                    try t.expectEqual(@as(usize, 0), try limits.cuda(record.launch, usage, sm, &text, a));
                }
            } else {
                for ([_]?limits.Nvcc{ .{ .major = 13, .minor = 5 }, .{ .major = 14, .minor = 0 } }) |version|
                    try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            }
            continue;
        }
        if (isHcnGs64Pending(record.launch.name)) {
            // The HCN gs64 launches carry five-SM 13.2 receipts; earlier and later compilers stay pending.
            try t.expect(record.later_pending);
            for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 14, .minor = 0 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            var fresh = record;
            fresh.usage = registry.usageFor(record, .{ .major = 13, .minor = 2 });
            try t.expectEqual(@as(usize, 0), try registry.checkCuda(a, &.{fresh}, true));
            continue;
        }
        if (qwen4GdnReceipt(record.launch.name)) |receipt| {
            count += 1;
            try t.expect(record.later_pending);
            try t.expectEqualDeep(record.usage, registry.usageFor(record, null));
            try t.expectEqualDeep(record.usage, registry.usageFor(record, .{ .major = 13, .minor = 1 }));
            for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 13, .minor = 4 } }) |version|
                try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
            for ([_]limits.Nvcc{ .{ .major = 13, .minor = 5 }, .{ .major = 14, .minor = 0 } }) |version|
                try t.expectEqualDeep(receipt, registry.usageFor(record, version));
            for (receipt[3..5]) |usage| {
                try t.expect(usage.regs > 0);
                try t.expectEqual(record.launch.threads, usage.bound);
                try t.expectEqual(@as(u32, 0), usage.local); // no local-memory spills
            }
            var fresh = record;
            fresh.usage = receipt;
            // This compiler receipt covers SM120 and SM121; keep the three absent target records explicit.
            var unmeasured: usize = 0;
            for (receipt) |usage| if (usage.regs == 0) {
                unmeasured += 1;
            };
            try t.expectEqual(unmeasured, try registry.checkCuda(a, &.{fresh}, true));
            for (limits.sms[3..5], receipt[3..5]) |sm, usage| {
                var text: std.ArrayList(u8) = .empty;
                defer text.deinit(a);
                try t.expectEqual(@as(usize, 0), try limits.cuda(record.launch, usage, sm, &text, a));
                try t.expectEqual(@as(u32, 1024), resourceBoundResidentThreads(record.launch, usage, sm));
            }
            continue;
        }
        count += 1;
        const measured = registry.usageFor(record, .{ .major = 13, .minor = 0 });
        try t.expect(measured[4].regs > 0);
        try t.expect(record.later_pending);
        try t.expectEqualDeep(record.usage, registry.usageFor(record, null));
        try t.expectEqualDeep(record.usage, registry.usageFor(record, .{ .major = 13, .minor = 1 }));
        const audit_only = std.mem.startsWith(u8, record.launch.symbol, "q4_") or std.mem.eql(u8, record.launch.symbol, "tf_qwen4_gdn_save_conv");
        if (audit_only) try t.expectEqualDeep(registry.none, record.usage);
        for (record.usage[0..4]) |missing| try t.expectEqualDeep(limits.Usage{ .regs = 0, .static = 0 }, missing);
        try t.expectEqual(@as(usize, if (audit_only) 5 else 4), try registry.checkCuda(a, &.{record}, true));
        var fresh = record;
        fresh.usage = measured;
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(a, &.{fresh}, true));
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(a);
        try t.expectEqual(@as(usize, 0), try limits.cuda(record.launch, measured[4], limits.sms[4], &text, a));
        try t.expectEqual(@as(u32, 0), record.launch.dynamic);
        try t.expectEqual(record.launch.threads, measured[4].bound);
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |version|
            try t.expectEqualDeep(registry.none, registry.usageFor(record, version));
        var absent = record;
        absent.usage = registry.none;
        try t.expectEqual(@as(usize, 5), try registry.checkCuda(a, &.{absent}, true));
    }
    try t.expectEqual(@as(usize, 33 + 3 * 5 + 6), count);
    try t.expectEqual(fast.cuda.len + tiles.cuda.len + hcn.cuda.len, five);
    try t.expectEqual(m1_opt.cuda.len, m1_count);
}

test "Qwen4 routed FP8 prompt records cover both launches on sm_121 only" {
    const t = std.testing;
    for ([_][]const u8{ "tf_q4wide_up", "tf_q4wide_down" }) |symbol| {
        var found: usize = 0;
        for (registry.all_cuda) |r| {
            if (!std.mem.eql(u8, r.launch.symbol, symbol)) continue;
            found += 1;
            try t.expectEqualStrings("q4wide_fp8", r.launch.image);
            try t.expectEqual(@as(u32, 128), r.launch.threads);
            try t.expectEqual(@as(u32, 0), r.launch.dynamic);
            try t.expectEqual(@as(u32, 1), r.launch.cluster);
            try t.expectEqual(@as(usize, 4), try registry.checkCuda(t.allocator, &.{r}, true));
            try t.expectEqualDeep(limits.Usage{ .regs = 182, .static = 32768, .bound = 128 }, r.usage[4]);
            try t.expectEqualDeep(registry.none, registry.usageFor(r, .{ .major = 13, .minor = 2 }));
        }
        try t.expectEqual(@as(usize, 1), found);
    }
}

test "q4wide dense keeps the sm_121 compile separate from missing targets and later compilers" {
    var count: usize = 0;
    for (registry.all_cuda) |record| {
        if (!std.mem.eql(u8, record.launch.symbol, "tf_q4wide_dense")) continue;
        count += 1;
        try std.testing.expectEqualStrings("q4wide_dense", record.launch.image);
        try std.testing.expectEqual(256, record.launch.threads);
        try std.testing.expectEqual(0, record.launch.dynamic);
        const measured = registry.usageFor(record, .{ .major = 13, .minor = 0 });
        for (limits.sms, measured) |sm, u| {
            if (sm.sm == 121) {
                try std.testing.expectEqualDeep(limits.Usage{ .regs = 255, .static = 2 * 24576, .bound = 256 }, u);
            } else try std.testing.expectEqual(0, u.regs);
        }
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(record, .{ .major = 13, .minor = 2 }));
    }
    try std.testing.expectEqual(1, count);
}

test "Qwen4 GB10-only q4wide_dense launches apply only on GB10 and fit the measured image" {
    const t = std.testing;
    for ([_][]const u8{ "tf_q4wide_bf16_64", "tf_q4wide_bf16_32", "tf_q4wide_bf16_tiny", "tf_q4wide_hc_norm" }, [_]u32{ 256, 128, 128, 256 }, [_]u32{ 248, 179, 36, 40 }, [_]u32{ 49152, 24576, 0, 260 }) |symbol, threads, regs, shared| {
        var found: usize = 0;
        for (registry.all_cuda) |record| {
            if (!std.mem.eql(u8, record.launch.symbol, symbol)) continue;
            found += 1;
            try t.expectEqualStrings("q4wide_dense", record.launch.image);
            try t.expectEqual(threads, record.launch.threads);
            try t.expectEqual(0, record.launch.dynamic);
            try t.expectEqual(121, record.launch.max_sm);
            const measured = registry.usageFor(record, .{ .major = 13, .minor = 0 });
            for (limits.sms, measured) |sm, u| {
                try t.expectEqual(sm.sm == 121, registry.targetDecision(record, sm, u) == .applicable);
                if (sm.sm == 121) {
                    try t.expectEqualDeep(limits.Usage{ .regs = regs, .static = shared, .bound = threads }, u);
                } else try t.expectEqual(0, u.regs);
            }
            try t.expectEqual(0, try registry.checkCuda(t.allocator, &.{record}, true));
            try t.expectEqualDeep(registry.none, registry.usageFor(record, .{ .major = 13, .minor = 2 }));
        }
        try t.expectEqual(1, found);
    }
}

test "Qwen4 prompt GDN records keep the strip kernels on sm_121 beside the generic prompt" {
    const t = std.testing;
    const want = [_]struct { []const u8, u32, limits.Usage }{
        .{ "qwen4_gdn_prompt", 80, .{ .regs = 61, .static = 2060, .bound = 1024 } },
        .{ "qwen4_gdn_prepare", 121, .{ .regs = 53, .static = 0, .bound = 128 } },
        .{ "qwen4_gdn_recur", 121, .{ .regs = 80, .static = 0, .bound = 64 } },
        .{ "qwen4_gdn_finish", 121, .{ .regs = 19, .static = 516, .bound = 128 } },
    };
    for (want) |w| {
        var found: usize = 0;
        for (registry.all_cuda) |record| {
            if (!std.mem.eql(u8, record.launch.symbol, w[0])) continue;
            if (!std.mem.eql(u8, record.launch.image, "qwen4_prompt_state")) continue;
            found += 1;
            try t.expectEqual(w[1], record.launch.min_sm);
            try t.expectEqual(w[2].bound, record.launch.threads);
            const measured = registry.usageFor(record, .{ .major = 13, .minor = 0 });
            for (limits.sms, measured) |sm, u| {
                if (sm.sm == 121) try t.expectEqualDeep(w[2], u) else try t.expectEqual(0, u.regs);
                if (w[1] == 121) try t.expectEqual(sm.sm == 121, registry.targetDecision(record, sm, u) == .applicable);
            }
            try t.expectEqualDeep(registry.none, registry.usageFor(record, .{ .major = 13, .minor = 2 }));
        }
        try t.expectEqual(1, found);
    }
}

test "Qwen4 production strip launches remain distinct from prompt-state launches" {
    for ([_][]const u8{ "qwen4_gdn_prepare", "qwen4_gdn_recur", "qwen4_gdn_recur_fast", "qwen4_gdn_finish" }) |symbol| {
        var found: usize = 0;
        for (registry.all_cuda) |record| {
            if (!std.mem.eql(u8, record.launch.symbol, symbol) or !std.mem.eql(u8, record.launch.image, "qwen4_gdn")) continue;
            found += 1;
            try std.testing.expectEqualDeep(registry.none, record.usage);
        }
        try std.testing.expectEqual(1, found);
    }
}
