const std = @import("std");
const t = std.testing;
const api = @import("root.zig");
const support = @import("test_support.zig");

fn allocationScenario(allocator: std.mem.Allocator) !void {
    const cfg = support.config();
    var manager = try api.KvRingWindow.init(allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(1);
    const input = support.contents(16);
    _ = try manager.appendBlocks(sequence, &input);
    _ = try manager.planPrefixResume(sequence, support.request(cfg, &input));
    _ = try manager.rollbackToToken(sequence, 113);
    _ = try manager.lookupPhysicalBlock(sequence, 14);
    try manager.verifyInvariants();
    _ = try manager.evictSequence(sequence);
    try manager.verifyInvariants();
}

test "every init allocation failure releases all owned arrays" {
    try t.checkAllAllocationFailures(t.allocator, allocationScenario, .{});
}

test "an allocator that refuses all further allocations proves every hot path uses preallocated storage" {
    const cfg = support.config();
    var failing = t.FailingAllocator.init(t.allocator, .{});
    var manager = try api.KvRingWindow.init(failing.allocator(), cfg);
    defer manager.deinit();
    const allocation_count = failing.alloc_index;
    failing.fail_index = allocation_count;
    failing.resize_fail_index = failing.resize_index;
    const sequence = try manager.createSequence(1);
    const input = support.contents(32);
    _ = try manager.appendBlocks(sequence, &input);
    _ = try manager.appendBlocks(sequence, &.{});
    _ = try manager.planPrefixResume(sequence, support.request(cfg, &input));
    _ = try manager.planPrefixResume(sequence, support.request(cfg, input[0..5]));
    var req = support.request(cfg, &input);
    req.attend_from_token = 16;
    try t.expectError(error.EvictedWindowHole, manager.planPrefixResume(sequence, req));
    try t.expectError(error.EvictedWindowHole, manager.rollbackToToken(sequence, 24));
    try t.expectError(error.EvictedWindowHole, manager.lookupPhysicalBlock(sequence, 2));
    _ = try manager.lookupPhysicalBlock(sequence, 31);
    _ = try manager.rollbackToToken(sequence, 235);
    _ = try manager.appendBlocks(sequence, input[29..]);
    try manager.verifyInvariants();
    _ = try manager.rollbackToToken(sequence, 16);
    _ = try manager.appendBlocks(sequence, input[2..]);
    _ = try manager.rollbackToToken(sequence, 0);
    _ = try manager.evictSequence(sequence);
    _ = try manager.createSequence(1);
    try manager.verifyInvariants();
    try t.expectEqual(allocation_count, failing.alloc_index);
    try t.expect(!failing.has_induced_failure);
}

test "invalid and overflowing geometries fail before allocator calls" {
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    const allocator = failing.allocator();
    var cfg = support.config();
    cfg.window_blocks = 0;
    try t.expectError(error.InvalidConfig, api.KvRingWindow.init(allocator, cfg));
    cfg = support.config();
    cfg.max_sequences = 0;
    try t.expectError(error.InvalidConfig, api.KvRingWindow.init(allocator, cfg));
    cfg = support.config();
    cfg.block_tokens = 0;
    try t.expectError(error.InvalidConfig, api.KvRingWindow.init(allocator, cfg));
    cfg = support.config();
    cfg.sink_blocks = std.math.maxInt(usize);
    try t.expectError(error.Overflow, api.KvRingWindow.init(allocator, cfg));
    cfg = support.config();
    cfg.max_sequences = std.math.maxInt(usize);
    try t.expectError(error.Overflow, api.KvRingWindow.init(allocator, cfg));
    cfg = support.config();
    cfg.window_blocks = std.math.maxInt(usize) / 4;
    cfg.max_sequences = 1;
    try t.expectError(error.Overflow, api.KvRingWindow.init(allocator, cfg));
    try t.expect(!failing.has_induced_failure);
}
