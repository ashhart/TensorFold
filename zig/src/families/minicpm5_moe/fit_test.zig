//! The release's memory plan: stored weights, 28 KiB of BF16 keys and values a token, admission against a budget.
const std = @import("std");
const cfg = @import("config.zig");
const fit = @import("fit.zig");
const checkpoint = @import("checkpoint.zig");
const releaseConfig = @import("layout_test.zig").releaseConfig;

fn release(a: std.mem.Allocator) !checkpoint.Checkpoint {
    return .{ .config = try releaseConfig(a), .layout = .tfq, .stored_bytes = 2656162688, .expert_bytes = 27 * 300 << 20, .files = 1 };
}

test "fit: the release's key/value cache is 28 layers x keys and values x 2 heads x 128 x BF16 a token" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try releaseConfig(arena.allocator());
    try std.testing.expectEqual(@as(u64, 28 * 2 * 2 * 128 * 2), fit.kvPerToken(c));
    try std.testing.expectEqual(@as(u64, 28672), fit.kvPerToken(c));
    // logits, 3 hidden rows, q and gate, keys and values, attention, the routed and shared MLP rows twice, router
    try std.testing.expectEqual(@as(u64, 4 * (130560 + 3 * 2048 + 8192 + 512 + 4096 + 2 * 8704 + 160)), fit.scratchPerRow(c));
}

test "fit: the full window plans weights plus 15 GB of cache; a shorter context or more rows scale only the cache" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const k = try release(a);
    var why: []const u8 = "";
    const full = (try fit.plan(a, k, null, 1, &why)).?;
    try std.testing.expectEqual(k.stored_bytes + k.expert_bytes, full.weights);
    try std.testing.expectEqual(@as(u64, 28672 * 524288), full.kv);
    try std.testing.expectEqual(@as(u64, 15032385536), full.kv);
    const short = (try fit.plan(a, k, 32768, 4, &why)).?;
    try std.testing.expectEqual(full.weights, short.weights);
    try std.testing.expectEqual(@as(u64, 28672 * 32768 * 4), short.kv);
    try std.testing.expectEqual(4 * fit.scratchPerRow(k.config), short.scratch);
    try std.testing.expect((try fit.plan(a, k, 524289, 1, &why)) == null);
    try std.testing.expectEqualStrings("--context 524289 exceeds this model's 524288-token window", why);
    try std.testing.expect((try fit.plan(a, k, 1024, 0, &why)) == null);
}

test "fit: admission passes at the exact total and refuses one byte short, naming the context that fits" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const k = try release(a);
    var why: []const u8 = "";
    const p = (try fit.plan(a, k, 65536, 1, &why)).?;
    try std.testing.expect(try fit.admit(a, p, k.config, p.total(), &why));
    try std.testing.expect(!try fit.admit(a, p, k.config, p.total() - 1, &why));
    try std.testing.expect(std.mem.endsWith(u8, why, "at most 65535 positions fit"));
    try std.testing.expect(!try fit.admit(a, p, k.config, p.weights, &why));
    try std.testing.expect(std.mem.endsWith(u8, why, "at most 0 positions fit"));
    const bf16: checkpoint.Checkpoint = .{ .config = k.config, .layout = .bf16, .stored_bytes = 30 << 30, .expert_bytes = 27 << 30, .files = 7 };
    try std.testing.expectEqual(@as(u64, 30 << 30), (try fit.plan(a, bf16, 4096, 1, &why)).?.weights);
}
