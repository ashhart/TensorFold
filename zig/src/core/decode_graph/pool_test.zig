const std = @import("std");
const testing = std.testing;
const graphs = @import("graph_pool.zig");
const replay = @import("replay_plan.zig");
const f = @import("fixtures.zig");

test "decode graph pool: deterministic LRU and explicit invalidation" {
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(testing.allocator, 2, 2, 1, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    const a = f.key();
    var b = a;
    b.signature.kv_table_generation += 1;
    var c = b;
    c.signature.kv_table_generation += 1;
    try pool.install(try f.plan(a), 10);
    try pool.install(try f.plan(b), 20);
    try f.qualify(&pool, a);
    var output: [5]replay.Patch = undefined;
    const hit = pool.prepare(a, f.values(0), &output).replay;
    try pool.cancel(hit.lease);
    try pool.install(try f.plan(c), 30);
    try testing.expectEqualSlices(usize, &.{20}, ledger.handles[0..ledger.count]);
    try testing.expectEqual(replay.Reason.miss, pool.prepare(b, f.values(0), &output).eager);
    try testing.expect(try pool.invalidate(a));
    try testing.expect(!try pool.invalidate(a));
    try testing.expectEqualSlices(usize, &.{ 20, 10 }, ledger.handles[0..ledger.count]);
}

test "decode graph pool: eviction pins the executable until every fence completes" {
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(testing.allocator, 1, 2, 7, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    const a = f.key();
    var b = a;
    b.buffers[0].generation += 1;
    try pool.install(try f.plan(a), 10);
    try f.qualify(&pool, a);
    var output: [5]replay.Patch = undefined;
    const first = pool.prepare(a, f.values(0), &output).replay.lease;
    const second = pool.prepare(a, f.values(1), &output).replay.lease;
    try pool.submit(first, pool.makeFence(10));
    try pool.submit(second, pool.makeFence(20));
    try testing.expectError(error.InFlight, pool.cancel(first));
    try testing.expectError(error.InFlight, pool.deinit());
    try pool.install(try f.plan(b), 20);
    try testing.expectEqual(@as(usize, 0), ledger.count);
    try pool.complete(pool.makeFence(10));
    try testing.expectEqual(@as(usize, 0), ledger.count);
    try pool.complete(pool.makeFence(9));
    try testing.expectEqual(@as(usize, 0), ledger.count);
    try pool.close();
    try testing.expectEqualSlices(usize, &.{20}, ledger.handles[0..ledger.count]);
    try testing.expectEqual(replay.Reason.closed, pool.prepare(b, f.values(0), &output).eager);
    try pool.complete(pool.makeFence(20));
    try pool.complete(pool.makeFence(20));
    try testing.expectEqualSlices(usize, &.{ 20, 10 }, ledger.handles[0..ledger.count]);
    try testing.expectError(error.StaleLease, pool.cancel(second));
}

test "decode graph pool: retired generations, canceled pins and reused slots" {
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(testing.allocator, 1, 2, 1, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    const k = f.key();
    var output: [5]replay.Patch = undefined;
    try pool.install(try f.plan(k), 1);
    try f.qualify(&pool, k);
    const old = pool.prepare(k, f.values(0), &output).replay.lease;
    try testing.expect(try pool.invalidate(k));
    try testing.expectError(error.InvalidatedLease, pool.submit(old, pool.makeFence(1)));
    try pool.install(try f.plan(k), 2);
    try f.qualify(&pool, k);
    const new = pool.prepare(k, f.values(0), &output).replay.lease;
    try testing.expect(old.generation != new.generation);
    try testing.expectEqual(replay.Reason.busy, pool.prepare(k, f.values(0), &output).eager);
    try pool.close();
    try testing.expectEqual(@as(usize, 0), ledger.count);
    try pool.cancel(old);
    try testing.expectEqualSlices(usize, &.{1}, ledger.handles[0..ledger.count]);
    try testing.expectError(error.StaleLease, pool.cancel(old));
    try pool.cancel(new);
    try testing.expectEqualSlices(usize, &.{ 1, 2 }, ledger.handles[0..ledger.count]);
}

test "decode graph pool: invalid fences, lease ABA and ownership fail closed" {
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(testing.allocator, 1, 1, 1, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    var other = try graphs.Pool.init(testing.allocator, 1, 1, 2, &ledger, f.Ledger.destroy);
    defer other.deinit() catch unreachable;
    try testing.expect(other.incarnation > pool.incarnation);
    const k = f.key();
    try pool.install(try f.plan(k), 1);
    try f.qualify(&pool, k);
    var output: [5]replay.Patch = undefined;
    const old = pool.prepare(k, f.values(0), &output).replay.lease;
    try testing.expectError(error.StaleLease, other.cancel(old));
    try pool.cancel(old);
    const new = pool.prepare(k, f.values(0), &output).replay.lease;
    try testing.expectError(error.StaleLease, pool.submit(old, pool.makeFence(1)));
    try testing.expectError(error.InvalidFence, pool.submit(new, .{ .incarnation = pool.incarnation, .timeline = 2, .value = 1 }));
    try testing.expectError(error.InvalidFence, pool.submit(new, pool.makeFence(0)));
    try pool.submit(new, pool.makeFence(1));
    try testing.expectError(error.AlreadySubmitted, pool.submit(new, pool.makeFence(2)));
    try testing.expectError(error.InvalidFence, pool.complete(.{ .incarnation = pool.incarnation, .timeline = 2, .value = 1 }));
    try testing.expectError(error.InvalidFence, pool.complete(pool.makeFence(2)));
    try pool.complete(pool.makeFence(1));
    const third = pool.prepare(k, f.values(0), &output).replay.lease;
    try testing.expectError(error.InvalidFence, pool.submit(third, pool.makeFence(1)));
    try pool.cancel(third);
}

test "decode graph pool: ownership errors, generation exhaustion and warmup" {
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(testing.allocator, 1, 1, 1, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    const k = f.key();
    var plan = try f.plan(k);
    try plan.qualify(f.proof, f.proof);
    try testing.expectError(error.InvalidExecutable, pool.install(plan, 0));
    try pool.install(plan, 1);
    var output: [5]replay.Patch = undefined;
    try testing.expectEqual(replay.Reason.warmup, pool.prepare(k, f.values(0), &output).eager);
    try testing.expectError(error.AlreadyPresent, pool.install(plan, 2));
    var changed = k;
    changed.signature.draft_horizon = 1;
    try testing.expectError(error.DuplicateExecutable, pool.install(try f.plan(changed), 1));
    try f.qualify(&pool, k);
    const hit = pool.prepare(k, f.values(0), &output).replay.lease;
    try testing.expectError(error.InFlight, f.qualify(&pool, k));
    try testing.expect(try pool.invalidate(k));
    try testing.expectError(error.DuplicateExecutable, pool.install(try f.plan(changed), 1));
    try pool.cancel(hit);
    pool.serial = std.math.maxInt(u64);
    try testing.expectError(error.GenerationExhausted, pool.install(plan, 2));
    pool.serial = 100;
    try pool.install(plan, 2);
    try f.qualify(&pool, k);
    pool.serial = std.math.maxInt(u64);
    try testing.expectEqual(replay.Reason.busy, pool.prepare(k, f.values(0), &output).eager);
    try pool.close();
    try testing.expectError(error.Closed, pool.install(plan, 3));
}

fn allocateOnce(allocator: std.mem.Allocator) !void {
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(allocator, 2, 3, 1, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    try pool.install(try f.plan(f.key()), 1);
}

test "decode graph pool: init allocation failures leak no memory" {
    try testing.checkAllAllocationFailures(testing.allocator, allocateOnce, .{});
    var ledger: f.Ledger = .{};
    try testing.expectError(error.InvalidCapacity, graphs.Pool.init(testing.allocator, 0, 1, 1, &ledger, f.Ledger.destroy));
}

fn reusePoolAtSameAddress(pool: *graphs.Pool) !void {
    var ledger: f.Ledger = .{};
    pool.* = try graphs.Pool.init(testing.allocator, 1, 1, 7, &ledger, f.Ledger.destroy);
    var initialized = true;
    defer if (initialized) pool.deinit() catch unreachable;
    const k = f.key();
    var output: [5]replay.Patch = undefined;
    try pool.install(try f.plan(k), 1);
    try f.qualify(pool, k);
    const old = pool.prepare(k, f.values(0), &output).replay.lease;
    const old_fence: graphs.Fence = pool.makeFence(1);
    try pool.submit(old, old_fence);
    try pool.complete(old_fence);
    try pool.deinit();
    initialized = false;
    pool.* = try graphs.Pool.init(testing.allocator, 1, 1, 7, &ledger, f.Ledger.destroy);
    initialized = true;
    try pool.install(try f.plan(k), 1);
    try f.qualify(pool, k);
    const current = pool.prepare(k, f.values(0), &output).replay.lease;
    try testing.expectEqual(old.owner, current.owner);
    try testing.expectEqual(old.slot, current.slot);
    try testing.expectEqual(old.serial, current.serial);
    try testing.expectEqual(old.generation, current.generation);
    try testing.expectEqual(old.executable, current.executable);
    try testing.expect(current.incarnation > old.incarnation);
    try testing.expectError(error.StalePoolIncarnation, pool.cancel(old));
    try testing.expectError(error.StalePoolIncarnation, pool.submit(old, pool.makeFence(1)));
    try testing.expectError(error.StalePoolIncarnation, pool.submit(current, old_fence));
    const current_fence = pool.makeFence(1);
    try pool.submit(current, current_fence);
    try testing.expect(try pool.invalidate(k));
    try testing.expectError(error.StalePoolIncarnation, pool.complete(old_fence));
    try testing.expectEqual(@as(usize, 1), ledger.count);
    try testing.expectError(error.InFlight, pool.deinit());
    try pool.complete(current_fence);
    try testing.expectEqualSlices(usize, &.{ 1, 1 }, ledger.handles[0..ledger.count]);
}

test "decode graph pool: stack address reuse rejects stale leases and completion" {
    var pool: graphs.Pool = undefined;
    try reusePoolAtSameAddress(&pool);
}

test "decode graph pool: heap address reuse rejects stale leases and completion" {
    const pool = try testing.allocator.create(graphs.Pool);
    defer testing.allocator.destroy(pool);
    try reusePoolAtSameAddress(pool);
}
