//! Boundary and token-capacity regression tests for Inkling 2 Mini shared-KV VMM pool (#7697).
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const shared_kv = @import("loop_shared_kv.zig");
const SplitLayout = shared_kv.SplitLayout;
const VmmPool = shared_kv.VmmPool;
const SlotState = shared_kv.SlotState;
const verifyBlockExact = shared_kv.verifyBlockExact;

test "Inkling 2 Mini shared KV: GPU page budget and block dimensions refuse overflow instead of wrapping" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &prec);
    const split = try SplitLayout.init(&c.text, &p, 64, 64);
    const max = std.math.maxInt(u32);
    var pool = try VmmPool.init(std.testing.allocator, split, 2, max, split.global_bytes);
    defer pool.deinit();
    pool.used_gpu_pages = max - 1;
    try std.testing.expectError(error.OutOfGpuPages, pool.activateSlot(0, 64));
    try std.testing.expectEqual(@as(u32, max - 1), pool.used_gpu_pages);
    pool.used_gpu_pages = 0;
    try pool.activateSlot(0, 64);
    try pool.markIdle(0);
    const global = try arena.allocator().alloc(u8, @intCast(split.global_bytes));
    @memset(global, 0x5a);
    try pool.offloadIdle(0, global);
    pool.used_gpu_pages = max - 1;
    try std.testing.expectError(error.OutOfGpuPages, pool.restoreOffloaded(0, global));
    try std.testing.expectEqual(SlotState.offloaded, pool.slots[0].state);
    pool.used_gpu_pages = 0;
    pool.used_host_bytes = std.math.maxInt(u64);
    try pool.activateSlot(1, 64);
    try pool.markIdle(1);
    try std.testing.expectError(error.HostSwapBudgetExceeded, pool.offloadIdle(1, global));
    pool.used_host_bytes = split.global_bytes;
    const huge = std.math.maxInt(usize) / 2 + 1;
    const one = [_]f64{1.0};
    try std.testing.expectError(error.BadBufferSize, verifyBlockExact(huge, &.{0}, &one, &one, &.{0.5}, &.{ 0.5, 0.5 }, false));
    const half = std.math.maxInt(usize) / 2;
    try std.testing.expectError(error.BadBufferSize, verifyBlockExact(half, &.{ 0, 0 }, &one, &one, &.{ 0.5, 0.5 }, &.{ 0.5, 0.5, 0.5 }, false));
    var wide_text = c.text;
    wide_text.max_context = 2_147_483_712;
    const wide = try SplitLayout.init(&wide_text, &p, 2_147_483_712, 2_147_483_648);
    try std.testing.expectEqual(@as(u32, 2), wide.pages_per_global);
    try std.testing.expectEqual(wide.global_count, wide.globalPagesForTokens(1));
    try std.testing.expectEqual(wide.global_count * 2, wide.globalPagesForTokens(2_147_483_712));
    try std.testing.expectEqual(wide.global_count * 2, wide.globalPagesForTokens(max));
}

test "Inkling 2 Mini shared KV: activate and restore reject live token counts above layout capacity without mutation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: config.Why = .{};
    const c = try config.parse(a, @import("config_test.zig").mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &prec);

    // Witness: 64-token layout backed by 256-token global pages (1 page per global visit).
    const split = try SplitLayout.init(&c.text, &p, 64, 256);
    try std.testing.expectEqual(@as(u32, 64), split.context);
    try std.testing.expectEqual(@as(u32, 1), split.pages_per_global);
    var pool = try VmmPool.init(std.testing.allocator, split, 2, split.global_count * 4, split.global_bytes * 2);
    defer pool.deinit();

    // Activating 65 or 257 tokens on a 64-token layout must fail closed with zero state/counter mutation.
    for ([_]u32{ 65, 257 }) |too_many| {
        try std.testing.expectError(error.TokenLimitExceeded, pool.activateSlot(0, too_many));
        try std.testing.expectEqual(SlotState.free, pool.slots[0].state);
        try std.testing.expectEqual(@as(u32, 0), pool.slots[0].live_tokens);
        try std.testing.expectEqual(@as(u32, 0), pool.slots[0].gpu_pages);
        try std.testing.expectEqual(@as(u32, 0), pool.used_gpu_pages);
    }

    // Idle slot re-activation above capacity preserves existing idle state, live_tokens, and page counts.
    try pool.activateSlot(0, 64);
    try pool.markIdle(0);
    const pages_before = pool.used_gpu_pages;
    try std.testing.expectError(error.TokenLimitExceeded, pool.activateSlot(0, 257));
    try std.testing.expectEqual(SlotState.idle, pool.slots[0].state);
    try std.testing.expectEqual(@as(u32, 64), pool.slots[0].live_tokens);
    try std.testing.expectEqual(pages_before, pool.slots[0].gpu_pages);
    try std.testing.expectEqual(pages_before, pool.used_gpu_pages);

    // Offloaded restore with an over-limit live_tokens count fails closed before touching buffers or counters.
    const global = try a.alloc(u8, @intCast(split.global_bytes));
    @memset(global, 0x3c);
    try pool.offloadIdle(0, global);
    const dst = try a.alloc(u8, @intCast(split.global_bytes));
    @memset(dst, 0xaa);
    pool.slots[0].live_tokens = 257;
    try std.testing.expectError(error.TokenLimitExceeded, pool.restoreOffloaded(0, dst));
    try std.testing.expectEqual(SlotState.offloaded, pool.slots[0].state);
    try std.testing.expectEqual(@as(u32, 0), pool.used_gpu_pages);
    try std.testing.expectEqual(split.global_bytes, pool.used_host_bytes);
    try std.testing.expect(pool.slots[0].host_buf != null);
    try std.testing.expectEqual(@as(u8, 0xaa), dst[0]);

    // Restoring the valid 64-token count succeeds and recovers exact bytes.
    pool.slots[0].live_tokens = 64;
    try pool.restoreOffloaded(0, dst);
    try std.testing.expectEqual(SlotState.active, pool.slots[0].state);
    try std.testing.expectEqualSlices(u8, global, dst);
}
