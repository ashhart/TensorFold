//! Host unit and failure-injection lifetime tests for Day0PrefixCache.
const std = @import("std");
const dm = @import("day0_model.zig");
const dpc = @import("day0_prefix_cache.zig");
const gpu = @import("gpu.zig");
const index_mod = @import("prefix_index.zig");
const Mock = @import("exact_accel_faults.zig").Mock;

fn mockDay0Model(ctx: *gpu.Context) !dm.Day0Model {
    var m: dm.Day0Model = undefined;
    m.cfg = .{
        .hidden = 16,
        .intermediate = 32,
        .layers = 1,
        .attn_layers = 1,
        .linear_layers = 0,
        .heads = 2,
        .kv_heads = 1,
        .head_dim = 4,
        .vocab = 32,
        .max_pos = 16,
        .eps = 1e-5,
        .rope_theta = 10000.0,
        .kv_dtype = .bf16,
    };
    m.kv = .{
        .k_buf = try ctx.allocDeviceBuffer(256),
        .v_buf = try ctx.allocDeviceBuffer(256),
        .conv_states = null,
        .delta_states = null,
        .layer_stride_bytes = 256,
        .capacity = 16,
        .pos = 4,
    };
    return m;
}

test "day0 prefix cache: auto budget scales safely with device heap and handles tight VRAM" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(dpc.fallback_budget_bytes, dpc.autoBudgetBytes(0, 0));
    try std.testing.expectEqual(@as(u64, 0), dpc.autoBudgetBytes(8 * gib, 8 * gib - (256 << 20)));
    try std.testing.expectEqual(dpc.max_auto_budget_bytes, dpc.autoBudgetBytes(24 * gib, 4 * gib));
    try std.testing.expectEqual((4 * gib - dpc.vram_margin_bytes) / 4, dpc.autoBudgetBytes(8 * gib, 4 * gib));
}

test "day0 prefix cache: pure-attention reuses live prefix and partial slots leaving final token for exact logits" {
    const a = std.testing.allocator;
    var idx = try index_mod.PrefixIndex.init(a, dpc.max_slots);
    defer idx.deinit();

    const live = [_]u32{ 10, 20, 30, 40, 50 };
    const turn2 = [_]u32{ 10, 20, 30, 40, 50, 60 };
    const d1 = dpc.planReuse(&idx, &live, true, false, &turn2, false);
    try std.testing.expectEqual(.live, d1.source);
    try std.testing.expectEqual(@as(u32, 5), d1.matched_len);

    const d_exact = dpc.planReuse(&idx, &live, true, false, &live, true);
    try std.testing.expectEqual(.live, d_exact.source);
    try std.testing.expectEqual(@as(u32, 4), d_exact.matched_len);

    const conv_a = [_]u32{ 1, 2, 3, 4, 5, 6 };
    try idx.commitMeta(0, &conv_a, index_mod.hashTokenPrefix(&conv_a), false, 99);
    const conv_a_follow = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
    const d_slot = dpc.planReuse(&idx, &live, true, false, &conv_a_follow, false);
    try std.testing.expectEqual(.slot, d_slot.source);
    try std.testing.expectEqual(@as(u32, 6), d_slot.matched_len);

    const d_inv = dpc.planReuse(&idx, &live, false, false, &turn2, false);
    try std.testing.expectEqual(.cold, d_inv.source);
}

test "day0 prefix cache: hybrid GDN never truncates recurrent state and allows greedy exact hit" {
    const a = std.testing.allocator;
    var idx = try index_mod.PrefixIndex.init(a, dpc.max_slots);
    defer idx.deinit();

    const p1 = [_]u32{ 1, 2, 3, 4 };
    try idx.commitMeta(0, &p1, index_mod.hashTokenPrefix(&p1), true, 77);

    const diverged = [_]u32{ 1, 2, 3, 9, 10 };
    try std.testing.expectEqual(.cold, dpc.planReuse(&idx, &p1, true, true, &diverged, false).source);

    const greedy_hit = dpc.planReuse(&idx, &.{}, false, true, &p1, false);
    try std.testing.expectEqual(.slot, greedy_hit.source);
    try std.testing.expectEqual(@as(?u32, 77), greedy_hit.exact_next_tok);
    try std.testing.expectEqual(.cold, dpc.planReuse(&idx, &.{}, false, true, &p1, true).source);

    const p2 = [_]u32{ 1, 2, 3, 4, 5 };
    const live_cont = dpc.planReuse(&idx, &p1, true, true, &p2, false);
    try std.testing.expectEqual(.live, live_cont.source);
    try std.testing.expectEqual(@as(u32, 4), live_cont.matched_len);
}

test "day0 prefix cache: timed-out and uncertain save retain snapshot buffers until confirmed drain" {
    const a = std.testing.allocator;
    var bytes: [64]u8 = @splat(0);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    var m = try mockDay0Model(&ctx);
    defer m.kv.deinit(&ctx);
    var cache = try dpc.Day0PrefixCache.init(a, &ctx);
    defer cache.deinit();

    // (a) Timed-out waitIdle during save must defer destruction of new snapshot buffers.
    Mock.wait_fails = true;
    cache.commitPrompt(&m, &.{ 1, 2, 3, 4 }, 5);
    try std.testing.expect(Mock.outstanding);
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 0), Mock.destroys);
    try std.testing.expectEqual(@as(usize, 0), Mock.frees);
    try std.testing.expectEqual(@as(u64, 0), cache.used_kv_bytes);
    try std.testing.expectError(error.GpuTimeout, ctx.waitIdle());
    try std.testing.expectEqual(@as(usize, 0), Mock.destroys);

    Mock.wait_fails = false;
    try ctx.waitIdle();
    try std.testing.expectEqual(@as(usize, 2), Mock.destroys);
    try std.testing.expectEqual(@as(usize, 2), Mock.frees);
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 0), ctx.dma_buffers.items.len);

    // (b) Ambiguous submit failure during save must also defer destruction until confirmed drain.
    Mock.submit_fails = true;
    Mock.submit_uncertain = true;
    Mock.wait_fails = true;
    cache.commitPrompt(&m, &.{ 1, 2, 3, 4 }, 5);
    try std.testing.expect(ctx.uncertain_submission);
    try std.testing.expect(Mock.outstanding);
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 2), Mock.destroys);
    try std.testing.expectEqual(@as(usize, 2), Mock.frees);

    Mock.submit_fails = false;
    Mock.submit_uncertain = false;
    Mock.wait_fails = false;
    try ctx.waitIdle();
    try std.testing.expectEqual(@as(usize, 4), Mock.destroys);
    try std.testing.expectEqual(@as(usize, 4), Mock.frees);
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 0), ctx.dma_buffers.items.len);
}

test "day0 prefix cache: timed-out restore and teardown retain slot and KV buffers until confirmed drain" {
    const a = std.testing.allocator;
    var bytes: [64]u8 = @splat(0);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    var m = try mockDay0Model(&ctx);
    var cache = try dpc.Day0PrefixCache.init(a, &ctx);

    cache.commitPrompt(&m, &.{ 1, 2, 3, 4 }, 9);
    cache.commitPrompt(&m, &.{ 5, 6, 7, 8 }, 10);
    try std.testing.expect(cache.used_kv_bytes > 0);
    try std.testing.expectEqual(@as(usize, 0), Mock.destroys);

    cache.invalidateLive();
    Mock.wait_fails = true;
    try std.testing.expectError(error.GpuTimeout, cache.preparePrefill(&m, &.{ 1, 2, 3, 4, 11 }, false));
    try std.testing.expect(Mock.outstanding);
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 0), Mock.destroys);

    cache.deinit();
    m.kv.deinit(&ctx);
    try std.testing.expect(Mock.outstanding);
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 0), Mock.destroys);
    try std.testing.expectEqual(@as(usize, 0), Mock.frees);

    Mock.wait_fails = false;
    try ctx.waitIdle();
    try std.testing.expectEqual(@as(usize, 6), Mock.destroys);
    try std.testing.expectEqual(@as(usize, 6), Mock.frees);
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 0), ctx.dma_buffers.items.len);
}

test "day0 prefix cache: 4-slot timed-out restore teardown under OOM loses zero buffers or device bytes" {
    const a = std.testing.allocator;
    var bytes: [64]u8 = @splat(0);
    var ctx = Mock.init(a, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    var m = try mockDay0Model(&ctx);
    var cache = try dpc.Day0PrefixCache.init(a, &ctx);

    const prompts = [_][4]u32{ .{ 1, 2, 3, 4 }, .{ 5, 6, 7, 8 }, .{ 9, 10, 11, 12 }, .{ 13, 14, 15, 16 } };
    for (prompts, 0..) |pr, idx| cache.commitPrompt(&m, &pr, @intCast(20 + idx));
    try std.testing.expectEqual(@as(usize, 10), Mock.creates);
    try std.testing.expectEqual(@as(usize, 0), Mock.destroys);

    cache.invalidateLive();
    Mock.wait_fails = true;
    try std.testing.expectError(error.GpuTimeout, cache.preparePrefill(&m, &.{ 1, 2, 3, 4, 99 }, false));

    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    ctx.a = failing.allocator();
    cache.deinit();
    m.kv.deinit(&ctx);
    ctx.a = a;

    try std.testing.expect(Mock.outstanding);
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 0), Mock.destroys);
    try std.testing.expectEqual(@as(usize, 0), Mock.frees);

    Mock.wait_fails = false;
    try ctx.waitIdle();
    try std.testing.expectEqual(@as(usize, 10), Mock.destroys);
    try std.testing.expectEqual(@as(usize, 10), Mock.frees);
    try std.testing.expectEqual(@as(u64, 0), ctx.device_bytes_allocated);
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 0), ctx.dma_buffers.items.len);
}
