const std = @import("std");
const testing = std.testing;
const api = @import("root.zig");
const Coordinator = api.Coordinator;
const seal: api.RevisionSeal = @splat(0x11);
const config: api.Config = .{ .block_tokens = 2, .max_requests = 8, .max_blocks = 64, .max_request_blocks = 16 };

fn prompt(comptime blocks: usize, shared: usize, branch: u32) [blocks * 2]u32 {
    var tokens: [blocks * 2]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast(i + 1);
    for (tokens[shared * 2 ..]) |*token| token.* += branch * 100;
    return tokens;
}

fn commitNext(c: *Coordinator, id: api.RequestId, index: usize) !api.Work {
    const work = (try c.claimNext(id)).?;
    try testing.expectEqual(index, work.block_index);
    try testing.expectEqual(null, try c.claimNext(id));
    try c.commitBlock(work);
    try testing.expectError(error.InvalidWork, c.commitBlock(work));
    return work;
}

fn expectPlan(plan: api.JoinPlan, cached: usize, shared: usize, private: usize, bypass: bool) !void {
    try testing.expectEqual(cached, plan.cached_blocks);
    try testing.expectEqual(shared, plan.shared_inflight_blocks);
    try testing.expectEqual(private, plan.private_blocks);
    try testing.expectEqual(bypass, plan.bypass_active);
}

fn reference(state: [4]u64, tokens: []const u32) [4]u64 {
    var result = state;
    for (tokens) |token| {
        for (&result, 0..) |*word, i| word.* = (word.* *% 0x100000001b3) ^ (@as(u64, token) + i);
    }
    return result;
}

test "four non-identical agents save exactly 18 blocks with bit-identical synthetic KV" {
    var c = try Coordinator.init(testing.allocator, config);
    defer c.deinit();
    const a = prompt(10, 10, 0);
    const b = prompt(10, 7, 1);
    const cc = prompt(9, 7, 2);
    const d = prompt(10, 4, 3);
    const prompts = [_][]const u32{ &a, &b, &cc, &d };
    var ids: [4]api.RequestId = undefined;
    for (prompts, 0..) |tokens, i| {
        const registration = try c.registerRequest(seal, tokens, false);
        ids[i] = registration.request_id;
        const shared = [_]usize{ 0, 7, 7, 4 };
        try expectPlan(registration.plan, 0, shared[i], tokens.len / 2 - shared[i], false);
    }
    try testing.expectEqual(@as(u64, 3), c.counters.requests_joined);
    try testing.expectEqual(@as(u64, 18), c.counters.blocks_deduped_inflight);
    try testing.expectEqual(@as(usize, 21), c.blockCount());
    try testing.expectEqual(null, try c.claimNext(ids[1]));
    try testing.expectEqual(null, try c.claimNext(ids[2]));
    try testing.expectEqual(null, try c.claimNext(ids[3]));
    var computed: std.AutoHashMap(api.Key, [4]u64) = .init(testing.allocator);
    defer computed.deinit();
    var progress = true;
    while (progress) {
        progress = false;
        for (ids, prompts) |id, tokens| {
            if (try c.claimNext(id)) |work| {
                try testing.expect(!computed.contains(work.key));
                var parent = api.root_parent;
                for (0..work.block_index) |index| parent = api.blockKey(seal, parent, tokens[index * 2 ..][0..2]);
                const previous = if (work.block_index == 0) [_]u64{ 0, 0, 0, 0 } else computed.get(parent).?;
                try computed.put(work.key, reference(previous, tokens[work.block_index * 2 ..][0..2]));
                try c.commitBlock(work);
                progress = true;
            }
        }
    }
    try testing.expectEqual(@as(usize, 21), computed.count());
    try testing.expectEqual(@as(usize, 0), c.inflightCount());
    for (ids, prompts) |id, tokens| {
        var last = api.root_parent;
        for (0..tokens.len / 2) |i| last = api.blockKey(seal, last, tokens[i * 2 ..][0..2]);
        try testing.expectEqual(reference(.{ 0, 0, 0, 0 }, tokens), computed.get(last).?);
        try c.finishRequest(id);
    }
    const cached = try c.registerRequest(seal, &b, false);
    try expectPlan(cached.plan, 10, 0, 0, false);
    try testing.expectEqual(null, try c.claimNext(cached.request_id));
    try testing.expectEqual(@as(u64, 10), c.counters.blocks_reused_committed);
    try c.finishRequest(cached.request_id);
    try testing.expectEqual(api.Counters{
        .requests_joined = 3,
        .blocks_deduped_inflight = 18,
        .blocks_reused_committed = 10,
    }, c.counters);
}

test "mid-prefill cancellation promotes earliest follower and failure hands off again" {
    var c = try Coordinator.init(testing.allocator, config);
    defer c.deinit();
    const a = prompt(10, 10, 0);
    const b = prompt(10, 7, 1);
    const cc = prompt(9, 7, 2);
    const leader = (try c.registerRequest(seal, &a, false)).request_id;
    const follower = (try c.registerRequest(seal, &b, false)).request_id;
    const third = (try c.registerRequest(seal, &cc, false)).request_id;
    for (0..4) |i| _ = try commitNext(&c, leader, i);
    const stale = (try c.claimNext(leader)).?;
    try c.cancelRequest(leader);
    try testing.expectError(error.UnknownRequest, c.commitBlock(stale));
    try testing.expectEqual(@as(usize, 4), (try c.requestStatus(follower)).complete_blocks);
    try testing.expectEqual(@as(u64, 3), c.counters.leader_promotions);
    try testing.expectEqual(@as(u64, 3), c.counters.cancel_reaps);
    for (0..3) |i| _ = try commitNext(&c, follower, i + 4);
    const third_private = (try c.claimNext(third)).?;
    try testing.expectEqual(@as(usize, 7), third_private.block_index);
    try c.commitBlock(third_private);
    const private_stale = (try c.claimNext(follower)).?;
    try c.failRequest(follower);
    try testing.expectError(error.UnknownRequest, c.commitBlock(private_stale));
    _ = try commitNext(&c, third, 8);
    try c.finishRequest(third);
    try testing.expectEqual(@as(usize, 0), c.inflightCount());
    try testing.expectEqual(@as(usize, 0), c.requestCount());
    try testing.expectEqual(@as(usize, 9), c.blockCount());
    try testing.expectEqual(@as(u64, 6), c.counters.cancel_reaps);
}

test "successive leader failures promote C on shared work and all-cancel reaps every orphan" {
    var c = try Coordinator.init(testing.allocator, config);
    defer c.deinit();
    const a = prompt(10, 10, 0);
    const b = prompt(10, 7, 1);
    const cc = prompt(9, 7, 2);
    const leader = (try c.registerRequest(seal, &a, false)).request_id;
    const follower = (try c.registerRequest(seal, &b, false)).request_id;
    const third = (try c.registerRequest(seal, &cc, false)).request_id;
    for (0..4) |i| _ = try commitNext(&c, leader, i);
    try c.cancelRequest(leader);
    const stale = (try c.claimNext(follower)).?;
    try c.failRequest(follower);
    try testing.expectError(error.UnknownRequest, c.commitBlock(stale));
    try testing.expectEqual(third, c.blockInfo(stale.key).?.leader.?);
    _ = try commitNext(&c, third, 4);
    try c.cancelRequest(third);
    try testing.expectEqual(api.Counters{
        .requests_joined = 2,
        .blocks_deduped_inflight = 14,
        .leader_promotions = 6,
        .cancel_reaps = 10,
    }, c.counters);
    try testing.expectEqual(@as(usize, 0), c.inflightCount());
    try testing.expectEqual(@as(usize, 5), c.blockCount());
    try testing.expectEqual(@as(usize, 0), c.requestCount());
    var removed: [16]api.Key = undefined;
    try testing.expectEqual(@as(usize, 5), c.evictCommitted(&removed));
    try testing.expectEqual(@as(usize, 0), c.blockCount());
}

test "canceling an earlier follower and reusing its slot preserves arrival order" {
    var c = try Coordinator.init(testing.allocator, config);
    defer c.deinit();
    const tokens = prompt(2, 2, 0);
    const a = (try c.registerRequest(seal, &tokens, false)).request_id;
    const b = (try c.registerRequest(seal, &tokens, false)).request_id;
    const cc = (try c.registerRequest(seal, &tokens, false)).request_id;
    try c.cancelRequest(b);
    const d = (try c.registerRequest(seal, &tokens, false)).request_id;
    try c.cancelRequest(a);
    try testing.expectEqual(null, try c.claimNext(d));
    _ = try commitNext(&c, cc, 0);
    try c.cancelRequest(cc);
    _ = try commitNext(&c, d, 1);
    try c.finishRequest(d);
    try testing.expectError(error.UnknownRequest, c.cancelRequest(a));
    try testing.expectEqual(@as(u64, 3), c.counters.leader_promotions);
    try testing.expectEqual(@as(u64, 0), c.counters.cancel_reaps);
}

test "revision fields seal every KV setting and block keys bind parent and canonical tokens" {
    const revision: api.Revision = .{
        .weights_revision = "weights-v1",
        .model_arch = "arch",
        .kv_dtype = "bf16",
        .kv_layout = "paged",
        .rope_settings = "theta=10000",
        .loop_settings = "visits=1",
    };
    const original = revision.seal();
    inline for (@typeInfo(api.Revision).@"struct".field_names) |name| {
        var changed = revision;
        @field(changed, name) = "different";
        try testing.expect(!std.mem.eql(u8, &original, &changed.seal()));
    }
    var ambiguous = revision;
    ambiguous.weights_revision = "weights-v";
    ambiguous.model_arch = "1arch";
    try testing.expect(!std.mem.eql(u8, &original, &ambiguous.seal()));
    const first = api.blockKey(seal, api.root_parent, &.{ 0x01020304, 0xa0b0c0d0 });
    try testing.expectEqualStrings("0c28ced7084befe21c8f3649967f6cfaf6a750d12c8fe42127021166558792d7", &std.fmt.bytesToHex(first, .lower));
    const second = api.blockKey(seal, first, &.{ 0x01020304, 0xa0b0c0d0 });
    try testing.expect(!std.mem.eql(u8, &first, &second));
    const different = api.blockKey(seal, api.root_parent, &.{ 0x04030201, 0xa0b0c0d0 });
    try testing.expect(!std.mem.eql(u8, &first, &different));
    var c = try Coordinator.init(testing.allocator, config);
    defer c.deinit();
    const tokens = prompt(2, 2, 0);
    const a = try c.registerRequest(original, &tokens, false);
    const b = try c.registerRequest(ambiguous.seal(), &tokens, false);
    try expectPlan(b.plan, 0, 0, 2, false);
    _ = try commitNext(&c, a.request_id, 0);
    _ = try commitNext(&c, a.request_id, 1);
    const again = try c.registerRequest(ambiguous.seal(), &tokens, false);
    try expectPlan(again.plan, 0, 2, 0, false);
    try testing.expectEqual(@as(usize, 4), c.blockCount());
    _ = try commitNext(&c, b.request_id, 0);
    _ = try commitNext(&c, b.request_id, 1);
    try c.finishRequest(a.request_id);
    try c.finishRequest(b.request_id);
    try c.finishRequest(again.request_id);
}

test "bypass neither reads committed or in-flight blocks nor publishes to normal peers" {
    var c = try Coordinator.init(testing.allocator, config);
    defer c.deinit();
    const tokens = prompt(3, 3, 0);
    const normal = (try c.registerRequest(seal, &tokens, false)).request_id;
    const first = try commitNext(&c, normal, 0);
    const bypass = try c.registerRequest(seal, &tokens, true);
    try expectPlan(bypass.plan, 0, 0, 3, true);
    for (0..3) |i| _ = try commitNext(&c, bypass.request_id, i);
    try testing.expectEqual(@as(usize, 1), (try c.requestStatus(normal)).complete_blocks);
    const peer = try c.registerRequest(seal, &tokens, false);
    try expectPlan(peer.plan, 1, 2, 0, false);
    try c.cancelRequest(normal);
    try testing.expectEqual(@as(u64, 2), c.counters.leader_promotions);
    _ = try commitNext(&c, peer.request_id, 1);
    _ = try commitNext(&c, peer.request_id, 2);
    try c.finishRequest(bypass.request_id);
    try c.finishRequest(peer.request_id);
    var removed: [3]api.Key = undefined;
    try testing.expectEqual(@as(usize, 3), c.evictCommitted(&removed));
    const solo = try c.registerRequest(seal, &tokens, true);
    const unshared = try c.registerRequest(seal, &tokens, false);
    try expectPlan(unshared.plan, 0, 0, 3, false);
    const solo_work = (try c.claimNext(solo.request_id)).?;
    try c.cancelRequest(solo.request_id);
    try testing.expectError(error.UnknownRequest, c.commitBlock(solo_work));
    try testing.expectEqual(unshared.request_id, c.blockInfo(first.key).?.leader.?);
    try c.cancelRequest(unshared.request_id);
    try testing.expectEqual(@as(usize, 0), c.inflightCount());
    try testing.expectEqual(@as(u64, 2), c.counters.bypass_requests);
    try testing.expectEqual(@as(u64, 3), c.counters.cancel_reaps);
}

test "empty prompts and partial tails stay private and only full blocks coalesce" {
    var c = try Coordinator.init(testing.allocator, config);
    defer c.deinit();
    const empty = try c.registerRequest(seal, &.{}, false);
    try expectPlan(empty.plan, 0, 0, 0, false);
    try c.finishRequest(empty.request_id);
    const short = try c.registerRequest(seal, &.{9}, true);
    try testing.expectEqual(@as(usize, 1), short.plan.tail_tokens);
    try testing.expectEqual(null, try c.claimNext(short.request_id));
    try c.finishRequest(short.request_id);
    const a = try c.registerRequest(seal, &.{ 1, 2, 3 }, false);
    const b = try c.registerRequest(seal, &.{ 1, 2, 4 }, false);
    try expectPlan(b.plan, 0, 1, 0, false);
    try testing.expectEqual(@as(usize, 1), b.plan.tail_tokens);
    try testing.expectError(error.NotComplete, c.finishRequest(a.request_id));
    _ = try commitNext(&c, a.request_id, 0);
    try testing.expectEqual(@as(usize, 1), (try c.requestStatus(b.request_id)).tail_tokens);
    try c.finishRequest(a.request_id);
    try c.finishRequest(b.request_id);
}

test {
    _ = @import("rollback_test.zig");
}
