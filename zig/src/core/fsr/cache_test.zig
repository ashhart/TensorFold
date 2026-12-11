const std = @import("std");
const Cache = @import("cache.zig").Cache;
const absent = @import("cache.zig").absent;
const a = std.testing.allocator;

fn fill(c: *Cache, keys: []const usize) !void {
    try c.protect(keys);
    errdefer c.release();
    for (keys) |k| if (try c.reserve(k, false)) |t| try c.publish(t);
}

test "FSR CLOCK protects the whole incoming union before evicting early misses" {
    var c = try Cache.init(a, 8, 3);
    defer c.deinit();
    try fill(&c, &.{ 0, 1, 2 });
    c.release();
    const stable = (try c.resident(2)).?;
    try fill(&c, &.{ 3, 2, 3 });
    try std.testing.expectEqual(stable, (try c.resident(2)).?);
    try std.testing.expect(try c.resident(3) != null);
    try std.testing.expectEqual(@as(usize, 3), c.slots.len);
    c.release();
    try std.testing.expectError(error.ActiveUnionExceedsPool, c.protect(&.{ 0, 1, 2, 3 }));
    try std.testing.expectError(error.InvalidExpert, c.protect(&.{ 0, 8 }));
    for (c.demand) |x| try std.testing.expect(!x);
}

test "FSR an expert used once leaves before one used again, and counts wear off" {
    var c = try Cache.init(a, 8, 2);
    defer c.deinit();
    try fill(&c, &.{0}); // read, used once
    c.release();
    try fill(&c, &.{1});
    c.release();
    try fill(&c, &.{1}); // used again
    c.release();
    try fill(&c, &.{2}); // needs a slot: 0 leaves, 1 stays
    c.release();
    try std.testing.expect(try c.peek(0) == null);
    try std.testing.expect(try c.peek(1) != null);
    for (0..4) |_| {
        // every miss wears 1 down: a burst of new experts displaces it however often it was used before
        try fill(&c, &.{2});
        c.release();
    }
    try fill(&c, &.{3});
    c.release();
    try fill(&c, &.{4});
    c.release();
    try fill(&c, &.{5});
    c.release();
    try std.testing.expect(try c.peek(1) == null);
}

test "FSR reads publish all components atomically and cannot replace leased consumers" {
    var c = try Cache.init(a, 4, 1);
    defer c.deinit();
    try c.protect(&.{0});
    const t = (try c.reserve(0, false)).?;
    try std.testing.expectEqual(absent, c.map[0]);
    try std.testing.expectError(error.NoEvictableSlot, c.reserve(1, true));
    try c.abort(t);
    try std.testing.expectEqual(absent, c.map[0]);
    const retry = (try c.reserve(0, false)).?;
    try std.testing.expectError(error.StaleRead, c.publish(t));
    try c.publish(retry);
    try std.testing.expectError(error.NoEvictableSlot, c.reserve(1, true));
    try std.testing.expectError(error.DemandStillLeased, c.protect(&.{1}));
    c.release();
    try c.protect(&.{1});
    const next = (try c.reserve(1, false)).?;
    try std.testing.expectEqual(absent, c.map[0]);
    try c.abort(next);
    c.release();
}

test "FSR correct and wrong forecasts use safe capacity and demand joins its own read" {
    var c = try Cache.init(a, 6, 3);
    defer c.deinit();
    try fill(&c, &.{0});
    const hit = (try c.reserve(1, true)).?;
    const wrong = (try c.reserve(2, true)).?;
    try std.testing.expect(try c.reserve(1, true) == null);
    try c.publish(wrong);
    c.release();
    try c.protect(&.{1});
    try std.testing.expect(try c.reserve(1, false) == null);
    try std.testing.expectEqual(hit.generation, c.pending(1).?.generation);
    try c.publish(hit);
    try std.testing.expect(try c.resident(1) != null);
    c.release();
    try fill(&c, &.{ 3, 4, 5 });
    for ([_]usize{ 3, 4, 5 }) |key| try std.testing.expect(c.map[key] >= 0);
    c.release();
}

test "FSR publishes into the borrowed GPU map and never frees its owner" {
    var map: [8]i32 = undefined;
    var c = try Cache.initMap(std.testing.allocator, &map, 2);
    try c.protect(&.{5});
    const ticket = (try c.reserve(5, false)).?;
    try std.testing.expectEqual(absent, map[5]);
    try c.publish(ticket);
    try std.testing.expectEqual(@as(i32, @intCast(ticket.slot)), map[5]);
    c.release();
    c.deinit();
    map[0] = 17;
    try std.testing.expectEqual(@as(i32, 17), map[0]);
}

test "FSR forecast cannot spend demand's counts or promote unused predictions" {
    var c = try Cache.init(a, 8, 3);
    defer c.deinit();
    try fill(&c, &.{ 0, 1, 2 });
    c.release();
    try fill(&c, &.{ 0, 1, 2 }); // used again: each holds a count
    c.release();
    const result = c.reserve(3, true);
    if (result) |ticket| {
        if (ticket) |t| try c.abort(t);
        return error.ForecastEvictedRecentDemand;
    } else |err| try std.testing.expectEqual(error.NoEvictableSlot, err);
    for (c.slots) |s| try std.testing.expectEqual(@as(u2, 1), s.uses);
    try fill(&c, &.{3}); // demand's hand takes them off
    c.release();
    const predicted = (try c.reserve(4, true)).?;
    try c.publish(predicted);
    try std.testing.expectEqual(@as(u2, 0), c.slots[predicted.slot].uses);
    try std.testing.expect(try c.peek(4) != null);
    try std.testing.expectEqual(@as(u2, 0), c.slots[predicted.slot].uses);
    _ = try c.resident(4);
    try std.testing.expectEqual(@as(u2, 1), c.slots[predicted.slot].uses);
}

test "FSR a forecast gives back the expert it displaced, unless that expert moved" {
    var c = try Cache.init(a, 8, 2);
    defer c.deinit();
    try c.protect(&.{ 0, 1 });
    for ([_]usize{ 0, 1 }) |k| try c.publish((try c.reserve(k, false)).?);
    c.release();
    for (c.slots) |*s| s.uses = 0;
    const slot = c.map[0];
    const unread = (try c.reserve(2, true)).?;
    try std.testing.expectEqual(absent, c.map[0]);
    try c.giveBack(unread);
    try std.testing.expectEqual(slot, c.map[0]);
    try std.testing.expectEqual(absent, c.map[2]);
    try std.testing.expect(c.pending(2) == null and try c.peek(0) != null);
    c.hand = 0;
    const first = (try c.reserve(2, true)).?; // displaces 0
    const moved = (try c.reserve(0, true)).?; // 0 is being read into the other slot
    try c.giveBack(first);
    try std.testing.expectEqual(absent, c.map[0]);
    try std.testing.expectEqual(absent, c.map[2]);
    try c.publish(moved);
    try std.testing.expect(c.map[0] >= 0);
    const empty = (try c.reserve(3, true)).?; // the empty slot: nothing to give back
    try c.giveBack(empty);
    try std.testing.expectEqual(absent, c.map[3]);
}

test "FSR occupancy, hits and evictions at a glance" {
    var c = try Cache.init(a, 8, 2);
    defer c.deinit();
    try fill(&c, &.{0});
    c.release();
    try fill(&c, &.{1});
    c.release();
    var o = c.occupancy();
    try std.testing.expectEqual(@as(usize, 2), o.held);
    try std.testing.expectEqual(@as(usize, 2), o.capacity);
    try std.testing.expectEqual(@as(u64, 0), o.evictions);
    try std.testing.expectEqual(@as(u64, 0), o.hits);
    // a resident hit, and one eviction when the third expert takes the last used-once slot
    _ = try c.resident(0);
    try fill(&c, &.{2});
    c.release();
    o = c.occupancy();
    try std.testing.expectEqual(@as(usize, 2), o.held);
    try std.testing.expectEqual(@as(u64, 1), o.evictions);
    try std.testing.expectEqual(@as(u64, 1), o.hits);
    try std.testing.expect(try c.peek(2) != null);
}

test "FSR heat: the coldest unleased expert leaves, and of equals the one whose group is demanded last" {
    var c = try Cache.init(a, 12, 3);
    defer c.deinit();
    // four groups of three keys; the owner's counts
    var heat = [_]u32{ 5, 1, 9, 2, 2, 0, 0, 0, 0, 7, 0, 0 };
    c.heat = .{ .of = &heat, .per = 3, .groups = 4, .here = 0 };
    try fill(&c, &.{ 0, 1, 2 });
    c.release();
    try fill(&c, &.{9}); // key 1 is the coldest
    c.release();
    try std.testing.expect(try c.peek(1) == null);
    try std.testing.expect(try c.peek(0) != null and try c.peek(2) != null and try c.peek(9) != null);
    // a demand's own keys are never its victims, however cold
    heat[9] = 0;
    try fill(&c, &.{ 9, 10 });
    try std.testing.expect(try c.peek(9) != null and try c.peek(0) == null and try c.peek(2) != null);
    c.release();
    // equal heat: after group 1's demand, group 0 comes round last (after groups 2 and 3)
    heat[2] = 2;
    heat[9] = 2;
    heat[10] = 2;
    c.heat.?.here = 1;
    try fill(&c, &.{3});
    c.release();
    try std.testing.expect(try c.peek(2) == null and try c.peek(9) != null and try c.peek(10) != null);
    // a read-ahead takes the coldest too, and gives the slot back when its read never starts
    heat[10] = 1;
    const t = (try c.reserve(4, true)).?;
    try std.testing.expect(try c.peek(10) == null);
    try c.giveBack(t);
    try std.testing.expect(try c.peek(10) != null and try c.peek(4) == null);
}

test "FSR heat: unset, the same demands evict as CLOCK did, and use counts are left alone under heat" {
    const order = [_][]const usize{ &.{ 0, 1, 2 }, &.{3}, &.{ 0, 4 }, &.{ 5, 1 }, &.{ 2, 3 }, &.{6}, &.{ 0, 6 } };
    var clock = try Cache.init(a, 8, 3);
    defer clock.deinit();
    var plain = try Cache.init(a, 8, 3);
    defer plain.deinit();
    for (order) |keys| {
        for ([_]*Cache{ &clock, &plain }) |c| {
            try fill(c, keys);
            c.release();
        }
        try std.testing.expectEqualSlices(i32, clock.map, plain.map);
    }
    try std.testing.expect(clock.heat == null and clock.evictions == plain.evictions and clock.evictions > 0);
    // with heat the hand and the use counts take no part: flat heat evicts in slot order, whatever the counts are
    const flat: [8]u32 = @splat(1);
    var hot = try Cache.init(a, 8, 3);
    defer hot.deinit();
    hot.heat = .{ .of = &flat, .per = 8, .groups = 1 };
    try fill(&hot, &.{ 0, 1, 2 });
    hot.release();
    for (0..3) |_| _ = try hot.resident(0);
    const hand = hot.hand;
    try fill(&hot, &.{3});
    hot.release();
    try std.testing.expect(try hot.peek(0) == null and try hot.peek(3) != null);
    try std.testing.expectEqual(hand, hot.hand);
}

test "FSR read-ahead is counted as used, late or wasted" {
    var c = try Cache.init(a, 8, 3);
    defer c.deinit();
    for ([_]usize{ 4, 5, 6 }) |k| try c.publish((try c.reserve(k, true)).?); // read ahead for the group 4..7
    try fill(&c, &.{4}); // demanded at the group's next demand
    c.release();
    c.passed(4, 4);
    try fill(&c, &.{5}); // demanded one round later
    c.release();
    c.passed(4, 4);
    try std.testing.expectEqual(@as(u64, 0), c.ahead_wasted);
    try fill(&c, &.{ 5, 0 }); // 6 leaves without a demand; a second use of 5 counts nothing
    c.release();
    try std.testing.expect(try c.peek(6) == null);
    try std.testing.expectEqual(@as(u64, 1), c.ahead_used);
    try std.testing.expectEqual(@as(u64, 1), c.ahead_late);
    try std.testing.expectEqual(@as(u64, 1), c.ahead_wasted);
    try fill(&c, &.{1}); // displacing a demanded expert is not a wasted read-ahead
    c.release();
    try std.testing.expectEqual(@as(u64, 1), c.ahead_wasted);
}

test "FSR a forecast that gives its slot back leaves the read-ahead it displaced uncounted" {
    var c = try Cache.init(a, 8, 1);
    defer c.deinit();
    try c.publish((try c.reserve(4, true)).?);
    const unread = (try c.reserve(5, true)).?; // displaces 4, which nothing demanded
    try std.testing.expectEqual(@as(u64, 1), c.ahead_wasted);
    try c.giveBack(unread);
    try std.testing.expectEqual(@as(u64, 0), c.ahead_wasted);
    try fill(&c, &.{4});
    c.release();
    try std.testing.expectEqual(@as(u64, 1), c.ahead_used);
}
