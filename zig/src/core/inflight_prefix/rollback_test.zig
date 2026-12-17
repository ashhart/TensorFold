const std = @import("std");
const testing = std.testing;
const api = @import("root.zig");
const seal: api.RevisionSeal = @splat(7);
const config: api.Config = .{ .block_tokens = 2, .max_requests = 4, .max_blocks = 4, .max_request_blocks = 4 };

fn allocationScenario(allocator: std.mem.Allocator) !void {
    var c = try api.Coordinator.init(allocator, config);
    defer c.deinit();
    const a = try c.registerRequest(seal, &.{ 1, 2, 3, 4 }, false);
    const claimed = (try c.claimNext(a.request_id)).?;
    const before = c.counters;
    const b = c.registerRequest(seal, &.{ 1, 2, 5, 6 }, false) catch |err| {
        try testing.expectEqual(@as(usize, 1), c.requestCount());
        try testing.expectEqual(@as(usize, 2), c.blockCount());
        try testing.expectEqual(before, c.counters);
        try testing.expectEqual(a.request_id, c.blockInfo(claimed.key).?.leader.?);
        try testing.expect(c.blockInfo(claimed.key).?.claimed);
        return err;
    };
    try c.commitBlock(claimed);
    const before_bypass = c.counters;
    const bypass = c.registerRequest(seal, &.{ 1, 2, 3, 4 }, true) catch |err| {
        try testing.expectEqual(@as(usize, 2), c.requestCount());
        try testing.expectEqual(@as(usize, 3), c.blockCount());
        try testing.expectEqual(before_bypass, c.counters);
        return err;
    };
    const before_cached = c.counters;
    const cached = c.registerRequest(seal, &.{ 1, 2 }, false) catch |err| {
        try testing.expectEqual(@as(usize, 3), c.requestCount());
        try testing.expectEqual(before_cached, c.counters);
        return err;
    };
    try testing.expectEqual(@as(usize, 1), cached.plan.cached_blocks);
    try c.cancelRequest(a.request_id);
    const b_work = (try c.claimNext(b.request_id)).?;
    try c.commitBlock(b_work);
    try c.finishRequest(b.request_id);
    try c.cancelRequest(bypass.request_id);
    try c.finishRequest(cached.request_id);
    try testing.expectEqual(@as(usize, 0), c.requestCount());
    try testing.expectEqual(@as(usize, 0), c.inflightCount());
}

test "every allocation failure rolls back joins, bypass and cached registrations without leaks" {
    try testing.checkAllAllocationFailures(testing.allocator, allocationScenario, .{});
}

test "bounded capacities reject atomically and committed entries stay pinned until requests retire" {
    var c = try api.Coordinator.init(testing.allocator, .{
        .block_tokens = 2,
        .max_requests = 2,
        .max_blocks = 2,
        .max_request_blocks = 2,
    });
    defer c.deinit();
    const a = try c.registerRequest(seal, &.{ 1, 2, 3, 4 }, false);
    const work = (try c.claimNext(a.request_id)).?;
    const before = c.counters;
    const next_id = c.next_id;
    try testing.expectError(error.BlockCapacity, c.registerRequest(seal, &.{ 1, 2, 5, 6 }, false));
    try testing.expectError(error.RequestTooLarge, c.registerRequest(seal, &.{ 1, 2, 3, 4, 5, 6 }, true));
    try testing.expectEqual(before, c.counters);
    try testing.expectEqual(next_id, c.next_id);
    try testing.expectEqual(@as(usize, 1), c.requestCount());
    try testing.expectEqual(@as(usize, 2), c.blockCount());
    try testing.expect(c.blockInfo(work.key).?.claimed);
    const bypass = try c.registerRequest(seal, &.{ 7, 8, 9, 10 }, true);
    try testing.expectEqual(@as(usize, 2), bypass.plan.private_blocks);
    try testing.expectError(error.RequestCapacity, c.registerRequest(seal, &.{ 1, 2 }, false));
    try c.cancelRequest(bypass.request_id);
    const b = try c.registerRequest(seal, &.{ 1, 2, 3, 4 }, false);
    try testing.expectEqual(@as(usize, 2), b.plan.shared_inflight_blocks);
    try c.commitBlock(work);
    try c.commitBlock((try c.claimNext(a.request_id)).?);
    var removed: [2]api.Key = undefined;
    try testing.expectEqual(@as(usize, 0), c.evictCommitted(&removed));
    try c.finishRequest(a.request_id);
    try testing.expectEqual(@as(usize, 0), c.evictCommitted(&removed));
    try c.finishRequest(b.request_id);
    try testing.expectEqual(@as(usize, 0), c.evictCommitted(removed[0..0]));
    try testing.expectEqual(@as(usize, 1), c.evictCommitted(removed[0..1]));
    try testing.expectEqual(@as(usize, 1), c.evictCommitted(&removed));
    try testing.expectEqual(@as(usize, 0), c.blockCount());
    const fresh = try c.registerRequest(seal, &.{ 1, 2, 3, 4 }, false);
    try testing.expectEqual(@as(usize, 2), fresh.plan.private_blocks);
    try c.cancelRequest(fresh.request_id);
    try testing.expectEqual(@as(usize, 0), c.inflightCount());
}

test "invalid and stale work cannot commit another block or a reused request slot" {
    var c = try api.Coordinator.init(testing.allocator, config);
    defer c.deinit();
    const a = try c.registerRequest(seal, &.{ 1, 2, 3, 4 }, false);
    const forged: api.Work = .{
        .request_id = a.request_id,
        .block_index = 0,
        .key = api.blockKey(seal, api.root_parent, &.{ 1, 2 }),
    };
    try testing.expectError(error.InvalidWork, c.commitBlock(forged));
    const work = (try c.claimNext(a.request_id)).?;
    var changed = work;
    changed.block_index = 1;
    try testing.expectError(error.InvalidWork, c.commitBlock(changed));
    changed = work;
    changed.key[0] ^= 1;
    try testing.expectError(error.InvalidWork, c.commitBlock(changed));
    changed = work;
    changed.block_index = 99;
    try testing.expectError(error.InvalidWork, c.commitBlock(changed));
    try c.cancelRequest(a.request_id);
    const b = try c.registerRequest(seal, &.{ 1, 2, 3, 4 }, false);
    try testing.expect(b.request_id > a.request_id);
    try testing.expectError(error.UnknownRequest, c.commitBlock(work));
    try testing.expectError(error.UnknownRequest, c.claimNext(a.request_id));
    try testing.expectError(error.UnknownRequest, c.requestStatus(a.request_id));
    try testing.expectError(error.UnknownRequest, c.finishRequest(a.request_id));
    try c.cancelRequest(b.request_id);
    const bypass = try c.registerRequest(seal, &.{ 1, 2 }, true);
    var invalid = forged;
    invalid.request_id = bypass.request_id;
    try testing.expectError(error.InvalidWork, c.commitBlock(invalid));
    try c.cancelRequest(bypass.request_id);
    c.next_id = std.math.maxInt(api.RequestId);
    try testing.expectError(error.IdExhausted, c.registerRequest(seal, &.{ 1, 2 }, false));
    try testing.expectEqual(@as(usize, 0), c.requestCount());
}

test "configuration refuses zero limits before allocating" {
    inline for (@typeInfo(api.Config).@"struct".field_names) |name| {
        var invalid = config;
        @field(invalid, name) = 0;
        try testing.expectError(error.InvalidConfig, api.Coordinator.init(testing.allocator, invalid));
    }
}
