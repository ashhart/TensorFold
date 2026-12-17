const std = @import("std");
const Index = @import("suffix_index.zig").Index;
const a = std.testing.allocator;
const t = std.testing;
const key = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
const cont = [_]u32{ 31, 32, 33, 34, 35, 36, 37, 38 };

test "indexed suffix: all four n-grams require two agreeing historical continuations" {
    for ([_]usize{ 3, 4, 5, 10 }) |n| {
        const history = try std.mem.concat(a, u32, &.{ key[0..n], &cont, &.{99}, key[0..n], &cont, &.{98}, key[0..n] });
        defer a.free(history);
        var x = try Index.init(a, 128);
        defer x.deinit();
        try t.expectEqual(@as(usize, 0), x.propose(history[0 .. n + cont.len], key[0..n], 8).len);
        try t.expectEqualSlices(u32, &cont, x.propose(history, &.{}, 8));
        try t.expectEqual(n, x.matched);
        try t.expectEqual(@as(usize, 3), x.propose(history, &.{}, 3).len);
        try t.expectEqual(@as(usize, 0), x.propose(history, &.{}, 0).len);
    }
}

test "indexed suffix: divergent continuations offer only their exact common prefix" {
    const history = try std.mem.concat(a, u32, &.{ &key, &cont, &.{99}, &key, cont[0..3], &.{88}, &key });
    defer a.free(history);
    var x = try Index.init(a, 128);
    defer x.deinit();
    try t.expectEqualSlices(u32, cont[0..3], x.propose(history, &.{}, 8));
    const divergent = try std.mem.concat(a, u32, &.{ &key, &cont, &.{99}, &key, &.{88}, &key });
    defer a.free(divergent);
    x.reset();
    try t.expectEqual(@as(usize, 0), x.propose(divergent, &.{}, 8).len);
}

test "indexed suffix: repeated speculative tails are queries and never corroborating evidence" {
    const history = key ++ cont;
    var x = try Index.init(a, 128);
    defer x.deinit();
    for (0..20) |_| try t.expectEqual(@as(usize, 0), x.propose(&history, &key, 8).len);
    try t.expectEqual(history.len, x.indexed);
    const twice = history ++ .{99} ++ history;
    try t.expectEqualSlices(u32, &cont, x.propose(&twice, &key, 8));
    try t.expectEqual(twice.len, x.indexed);
    try t.expectEqualSlices(u32, cont[0..7], x.propose(twice[0 .. twice.len - 1], &(.{38} ++ key), 8));
}

test "indexed suffix: rejection backoff grows exponentially once per verified round and resets on success" {
    const history = key ++ cont ++ .{99} ++ key ++ cont ++ .{98} ++ key;
    var x = try Index.init(a, 128);
    defer x.deinit();
    for (1..10) |failure| {
        try t.expect(x.propose(&history, &.{}, 8).len > 0);
        x.observe(8, if (failure == 1) 3 else 0);
        const delay = @as(u32, 1) << @intCast(@min(8, failure));
        for (0..delay) |_| {
            for (0..3) |_| try t.expectEqual(@as(usize, 0), x.propose(&history, &.{}, 8).len);
            x.round();
        }
    }
    x.observe(8, 8);
    try t.expectEqual(@as(u8, 0), x.failures);
    try t.expect(x.propose(&history, &.{}, 8).len > 0);
    x.observe(0, 0);
    try t.expectEqual(@as(u32, 0), x.cooldown);
}

test "indexed suffix: incremental ring eviction bounds memory and cannot reuse stale occurrences" {
    var x = try Index.init(a, 64);
    defer x.deinit();
    const storage = x.heads.capacity();
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(a);
    for (0..4096) |i| {
        try history.append(a, @intCast(i));
        x.sync(history.items);
        try t.expect(x.heads.count() <= x.nodes.len);
        try t.expectEqual(storage, x.heads.capacity());
        if (i % 17 == 0) try t.expectEqual(@as(usize, 0), x.propose(history.items, &key, 8).len);
    }
    const old = key ++ cont ++ .{99} ++ key ++ cont ++ .{98};
    x.reset();
    x.sync(&old);
    try t.expectEqualSlices(u32, &cont, x.propose(&old, &key, 8));
    try history.appendSlice(a, &key);
    try t.expectEqual(@as(usize, 0), x.propose(history.items, &.{}, 8).len);
    try t.expectEqual(history.items.len - 64, x.start);
    x.reset();
    for (0..100) |_| x.sync(&old);
    try t.expectEqualSlices(u32, &cont, x.propose(&old, &key, 8));
}

test "indexed suffix: incremental queries equal rebuilding the retained history" {
    var rng = std.Random.DefaultPrng.init(8045);
    var history: [800]u32 = undefined;
    var incremental = try Index.init(a, 64);
    defer incremental.deinit();
    var rebuilt = try Index.init(a, 64);
    defer rebuilt.deinit();
    for (&history, 0..) |*v, i| {
        v.* = rng.random().uintLessThan(u32, 4);
        rebuilt.reset();
        const got = incremental.propose(history[0 .. i + 1], &.{}, 16);
        try t.expectEqualSlices(u32, rebuilt.propose(history[0 .. i + 1], &.{}, 16), got);
        try t.expectEqual(rebuilt.matched, incremental.matched);
    }
}

fn allocations(allocator: std.mem.Allocator) !void {
    var x = try Index.init(allocator, 64);
    defer x.deinit();
    const history = key ++ cont ++ .{99} ++ key ++ cont ++ .{98} ++ key;
    try t.expectEqualSlices(u32, &cont, x.propose(&history, &.{}, 8));
}

test "indexed suffix: allocation failures free every partially initialized buffer" {
    try std.testing.checkAllAllocationFailures(a, allocations, .{});
    try t.expectError(error.BadSuffixCapacity, Index.init(a, 31));
    try t.expectError(error.BadSuffixCapacity, Index.init(a, 32769));
}
