//! Host unit tests for 3-tier residency, direct IO, prefetch execution, overflow checks, and OOM.

const std = @import("std");
const cache = @import("cache.zig");
const direct_file = @import("direct_file.zig");

fn makeColdPattern(gpa: std.mem.Allocator, total_experts: u32, slab_bytes: usize) ![]u8 {
    const buf = try gpa.alloc(u8, @as(usize, total_experts) * slab_bytes);
    for (0..total_experts) |e| {
        const base = e * slab_bytes;
        for (0..slab_bytes) |i| {
            buf[base + i] = @truncate((e *% 37) ^ (i *% 13) ^ 0xA5);
        }
    }
    return buf;
}

test "tier cache: bit-exact 3-tier hits, LFU/LRU promotion, transport hooks, and victim swap" {
    const gpa = std.testing.allocator;
    const slab_bytes: usize = 256;
    const total_experts: u32 = 8;
    const cold = try makeColdPattern(gpa, total_experts, slab_bytes);
    defer gpa.free(cold);

    const SpyTransport = struct {
        copies: u32 = 0,
        swaps: u32 = 0,
        fn copy(ctx: ?*anyopaque, dst: []u8, src: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.copies += 1;
            @memcpy(dst, src);
        }
        fn swap(ctx: ?*anyopaque, vram_dst: []u8, ram_src: []u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.swaps += 1;
            for (vram_dst, ram_src) |*v, *r| {
                const tmp = v.*;
                v.* = r.*;
                r.* = tmp;
            }
        }
    };
    var spy = SpyTransport{};

    var tc = try cache.TierCache.init(gpa, .{
        .total_experts = total_experts,
        .vram_slots = 2,
        .ram_slots = 2,
        .slab_bytes = slab_bytes,
        .promote_threshold = 2,
        .decay_interval = 32,
        .transport = .{ .ctx = &spy, .copyRamToVramFn = SpyTransport.copy, .swapVramRamFn = SpyTransport.swap },
    }, .{ .memory = cold });
    defer tc.deinit();

    try tc.seedInitial();
    const initial = tc.census();
    try std.testing.expectEqual(@as(u32, 2), initial.vram_hot_experts);
    try std.testing.expectEqual(@as(u32, 2), initial.ram_warm_experts);
    try std.testing.expectEqual(@as(u32, 4), initial.ssd_cold_experts);
    try std.testing.expectEqual(@as(u16, 100), @as(u16, initial.vram_hot_pct) + initial.ram_warm_pct + initial.ssd_cold_pct);

    const h0 = try tc.acquire(0);
    try std.testing.expectEqual(cache.Tier.vram_hot, h0.source_tier);
    try std.testing.expectEqualSlices(u8, cold[0..slab_bytes], h0.data);
    try tc.release(0);

    const w2 = try tc.acquire(2);
    try std.testing.expectEqual(cache.Tier.ram_warm, w2.source_tier);
    try std.testing.expectEqual(cache.Tier.vram_hot, w2.resident_tier);
    try std.testing.expect(w2.promoted);
    try std.testing.expectEqualSlices(u8, cold[2 * slab_bytes .. 3 * slab_bytes], w2.data);
    try tc.release(2);
    try std.testing.expectEqual(@as(u32, 1), spy.swaps);
    try std.testing.expectEqual(@as(u64, 1), tc.telemetry.transport_ops);

    const v1 = try tc.acquire(1);
    try std.testing.expectEqual(cache.Tier.ram_warm, v1.source_tier);
    try std.testing.expectEqualSlices(u8, cold[slab_bytes .. 2 * slab_bytes], v1.data);
    try tc.release(1);

    const c6 = try tc.acquire(6);
    try std.testing.expectEqual(cache.Tier.ssd_cold, c6.source_tier);
    try std.testing.expectEqualSlices(u8, cold[6 * slab_bytes .. 7 * slab_bytes], c6.data);
    try tc.release(6);

    const rates = tc.telemetry.hitRates();
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), rates.vram + rates.ram + rates.ssd, 1e-9);
    try std.testing.expect(tc.telemetry.promotionsPerSec(500_000_000) >= 2.0);
}

test "tier cache: pinned slots fail closed against eviction and reject double release" {
    const gpa = std.testing.allocator;
    const cold = try makeColdPattern(gpa, 4, 64);
    defer gpa.free(cold);

    var tc = try cache.TierCache.init(gpa, .{
        .total_experts = 4,
        .vram_slots = 1,
        .ram_slots = 1,
        .slab_bytes = 64,
        .promote_threshold = 4,
    }, .{ .memory = cold });
    defer tc.deinit();
    try tc.seedInitial();

    _ = try tc.acquire(0);
    _ = try tc.acquire(1);
    try std.testing.expectError(error.NoEvictableSlot, tc.acquire(2));
    try tc.release(1);
    try std.testing.expectError(error.ExpertNotPinned, tc.release(1));
    try std.testing.expectError(error.ExpertNotPinned, tc.release(3));
    try std.testing.expectError(error.InvalidExpertId, tc.acquire(99));

    const c2 = try tc.acquire(2);
    try std.testing.expectEqualSlices(u8, cold[128..192], c2.data);
    try tc.release(2);
    try tc.release(0);
}

test "tier cache: DirectFile OS cache-bypass open and checked I/O overflow arithmetic" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const slab_bytes: usize = 777;
    const total_experts: u32 = 6;
    const cold = try makeColdPattern(gpa, total_experts, slab_bytes);
    defer gpa.free(cold);

    const prefix_pad: usize = 333;
    const file_img = try gpa.alloc(u8, prefix_pad + cold.len);
    defer gpa.free(file_img);
    @memset(file_img[0..prefix_pad], 0xEE);
    @memcpy(file_img[prefix_pad..], cold);

    try tmp.dir.writeFile(io, .{ .sub_path = "experts.bin", .data = file_img });
    var df = try direct_file.DirectFile.openInDir(io, tmp.dir, "experts.bin");
    defer df.close(io);

    // T01-6: overflow near maxInt(u64) and maxInt(usize) must return error.Overflow cleanly.
    try std.testing.expectError(error.Overflow, cache.DirectIoDescriptor.plan(std.math.maxInt(u64) - 10, 64, 4096));
    try std.testing.expectError(error.Overflow, cache.DirectIoDescriptor.plan(std.math.maxInt(u64) - 100, 100, 4096));
    try std.testing.expectError(error.Overflow, cache.alignForwardChecked(u64, std.math.maxInt(u64) - 1, 4096));
    try std.testing.expectError(error.Overflow, cache.TierCache.init(gpa, .{
        .total_experts = 1,
        .vram_slots = 1,
        .ram_slots = 0,
        .slab_bytes = std.math.maxInt(usize) - 16,
    }, .{ .direct_file = .{ .io = io, .file = &df, .base_offset = 0 } }));

    // Base offset overflow in loadFromCold must return error.Overflow rather than trap.
    var bad_off = try cache.TierCache.init(gpa, .{
        .total_experts = 2,
        .vram_slots = 1,
        .ram_slots = 1,
        .slab_bytes = slab_bytes,
    }, .{ .direct_file = .{ .io = io, .file = &df, .base_offset = std.math.maxInt(u64) - 16 } });
    defer bad_off.deinit();
    try std.testing.expectError(error.Overflow, bad_off.acquire(1));

    var tc = try cache.TierCache.init(gpa, .{
        .total_experts = total_experts,
        .vram_slots = 1,
        .ram_slots = 2,
        .slab_bytes = slab_bytes,
    }, .{ .direct_file = .{ .io = io, .file = &df, .base_offset = prefix_pad, .alignment = 4096 } });
    defer tc.deinit();

    for (0..total_experts) |e| {
        const eid: u32 = @intCast(e);
        const got = try tc.acquire(eid);
        try std.testing.expectEqualSlices(u8, cold[e * slab_bytes .. (e + 1) * slab_bytes], got.data);
        try tc.release(eid);
    }
}

test "tier cache: async prefetch planner and executePrefetch move slabs bit-exactly" {
    const gpa = std.testing.allocator;
    const cold = try makeColdPattern(gpa, 6, 128);
    defer gpa.free(cold);

    var tc = try cache.TierCache.init(gpa, .{
        .total_experts = 6,
        .vram_slots = 2,
        .ram_slots = 2,
        .slab_bytes = 128,
    }, .{ .memory = cold });
    defer tc.deinit();
    try tc.seedInitial();

    var ops: [8]cache.PrefetchOp = undefined;
    const req = [_]u32{ 0, 2, 2, 4, 1, 5, 3 };
    const plan = try cache.planPrefetch(&tc, &req, .{
        .overlap_stage = .shared_expert,
        .stage_compute_us = 100.0,
        .pcie_bw_gbps = 32.0,
        .nvme_bw_gbps = 6.0,
        .max_inflight = 2,
        .max_bytes_per_stage = 1024,
    }, &ops);

    try std.testing.expectEqual(@as(usize, 2), plan.skipped_hot);
    try std.testing.expectEqual(@as(usize, 1), plan.skipped_duplicate);
    try std.testing.expectEqual(@as(usize, 2), plan.queued_count);
    try std.testing.expectEqual(cache.TransferKind.ram_to_vram, ops[0].kind);
    try std.testing.expectEqual(cache.TransferKind.ssd_to_ram, ops[1].kind);

    // Dispatch planned prefetch ops and verify residency + bit-exact bytes in target tiers.
    const report = try cache.executePrefetch(&tc, ops[0..plan.queued_count]);
    try std.testing.expectEqual(@as(usize, 2), report.completed);
    try std.testing.expectEqual(@as(usize, 256), report.bytes_transferred);
    try std.testing.expectEqual(cache.Tier.vram_hot, try tc.expertTier(2));
    try std.testing.expectEqual(cache.Tier.ram_warm, try tc.expertTier(4));

    const got2 = try tc.acquire(2);
    try std.testing.expectEqual(cache.Tier.vram_hot, got2.source_tier);
    try std.testing.expectEqualSlices(u8, cold[2 * 128 .. 3 * 128], got2.data);
    try tc.release(2);
}

test "tier cache: OOM unwind leaves zero leaked allocations" {
    const gpa = std.testing.allocator;
    const cold = try makeColdPattern(gpa, 4, 128);
    defer gpa.free(cold);

    var fail_idx: usize = 0;
    var failures: usize = 0;
    var succeeded = false;
    while (fail_idx < 16) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx, .resize_fail_index = 0 });
        const res = cache.TierCache.init(failing.allocator(), .{
            .total_experts = 4,
            .vram_slots = 1,
            .ram_slots = 1,
            .slab_bytes = 128,
        }, .{ .memory = cold });
        if (res) |*tc| {
            var owned = tc.*;
            owned.deinit();
            succeeded = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            failures += 1;
        }
    }
    try std.testing.expect(failures >= 6);
    try std.testing.expect(succeeded);
}
