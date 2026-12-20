const std = @import("std");
const proposer = @import("proposer.zig");
const t = std.testing;

fn compare(chain: *proposer.SuffixLookup, list: *proposer.SuffixLookup, history: []const u32, tail: []const u32, room: i64) !void {
    const want = try list.proposeAfter(history, tail, room);
    const got = try chain.proposeAfter(history, tail, room);
    try t.expectEqualSlices(u32, want, got);
    try t.expectEqual(list.last_match, chain.last_match);
    try t.expectEqual(list.last_end, chain.last_end);
    try t.expectEqual(list.last_source, chain.last_source);
    try t.expectEqual(list.proposals, chain.proposals);
    try t.expectEqual(list.proposed_tokens, chain.proposed_tokens);
}

test "packed prompt lookup: every n-gram width matches the legacy list across growth tails caps and rewinds" {
    var history: [4096]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x7057);
    const r = rng.random();
    for (&history, 0..) |*token, i| token.* = if (i > 701 and i % 3 != 0) history[i - 701] else r.uintLessThan(u32, 13);
    for (1..proposer.max_ngram + 1) |n| for ([_]usize{ 0, 1, 4 }) |cap| {
        var chain = try proposer.SuffixLookup.init(t.allocator, .{ .ngram = n, .min_match = @intCast(n), .max_scan = cap });
        defer chain.deinit();
        var list = try proposer.SuffixLookup.init(t.allocator, .{ .ngram = n, .min_match = @intCast(n), .max_scan = cap, .chain = false });
        defer list.deinit();
        var end: usize = 0;
        while (end <= history.len) : (end += 31) {
            try compare(&chain, &list, history[0..end], &.{}, 15);
            try compare(&chain, &list, history[0..end], &.{ 1, 2, 3 }, 7);
        }
        try compare(&chain, &list, history[0..512], &.{}, 0);
        try compare(&chain, &list, history[0..513], &.{}, 9);
        history[500] +%= 1;
        try compare(&chain, &list, history[0..503], &.{}, 15);
        try compare(&chain, &list, &history, &.{}, 15);
        history[16] +%= 0x80000000;
        try compare(&chain, &list, &history, &.{}, 15);
    };
}

test "packed prompt lookup: repeated and full-width token ids keep exact recency and observation state" {
    const words = [_]u32{ 0, 0xffffffff, 0x80000000, 7, 0xfffffffe, 1, 2, 3 };
    var history: [2048]u32 = undefined;
    for (&history, 0..) |*word, i| word.* = words[i % words.len];
    for ([_]i64{ 0, 20 }) |vote| {
        var chain = try proposer.SuffixLookup.init(t.allocator, .{ .ngram = 3, .min_match = 4, .vote_below = vote });
        defer chain.deinit();
        var list = try proposer.SuffixLookup.init(t.allocator, .{ .ngram = 3, .min_match = 4, .vote_below = vote, .chain = false });
        defer list.deinit();
        for (16..history.len) |end| {
            try compare(&chain, &list, history[0..end], &.{}, 15);
            const accepted: i64 = if (end % 5 == 0) 0 else 3;
            try chain.observe(4, accepted);
            try list.observe(4, accepted);
            try t.expectEqual(list.silent_for, chain.silent_for);
            try t.expectEqual(list.silenced_rounds, chain.silenced_rounds);
        }
    }
}

test "packed prompt lookup: retained index stays below sixteen bytes per token at one million" {
    const count = 1 << 20;
    const history = try t.allocator.alloc(u32, count);
    defer t.allocator.free(history);
    for (history, 0..) |*token, i| token.* = @intCast((i *% 2654435761) % 200003);
    @memcpy(history[count - 64 ..], history[8192 .. 8192 + 64]);
    var tracking = t.FailingAllocator.init(t.allocator, .{});
    var chain = try proposer.SuffixLookup.init(tracking.allocator(), .{ .ngram = 3, .min_match = 4 });
    defer chain.deinit();
    const start = std.Io.Clock.awake.now(t.io);
    const got = try chain.propose(history, 15);
    const ns = start.durationTo(std.Io.Clock.awake.now(t.io)).toNanoseconds();
    const held = tracking.allocated_bytes - tracking.freed_bytes;
    std.debug.print("PACKED_LOOKUP tokens={d} retained_bytes={d} build_and_query_ns={d}\n", .{ count, held, ns });
    try t.expect(got.len != 0);
    try t.expect(held <= count * 16);
    var list = try proposer.SuffixLookup.init(t.allocator, .{ .ngram = 3, .min_match = 4, .chain = false });
    defer list.deinit();
    try t.expectEqualSlices(u32, got, try list.propose(history, 15));
    try compare(&chain, &list, history, &.{}, 15);
    try compare(&chain, &list, history, &.{ history[8192 + 64], history[8192 + 65] }, 15);
}

test "packed prompt lookup: failed growth leaves the previous history searchable and retries exactly" {
    var failures: usize = 0;
    for (0..12) |offset| {
        var tracking = t.FailingAllocator.init(t.allocator, .{});
        var chain = try proposer.SuffixLookup.init(tracking.allocator(), .{ .ngram = 2, .min_match = 2 });
        defer chain.deinit();
        const short = [_]u32{ 1, 2, 3, 4, 5, 6, 1, 2, 3 };
        _ = try chain.propose(&short, 3);
        var longer: [1024]u32 = undefined;
        for (&longer, 0..) |*word, i| word.* = @intCast(i % 23);
        @memcpy(longer[0..short.len], &short);
        tracking.fail_index = tracking.alloc_index + offset;
        if (chain.propose(&longer, 9)) |_| {} else |err| {
            try t.expectEqual(error.OutOfMemory, err);
            failures += 1;
        }
        tracking.fail_index = std.math.maxInt(usize);
        var list = try proposer.SuffixLookup.init(t.allocator, .{ .ngram = 2, .min_match = 2, .chain = false });
        defer list.deinit();
        _ = try list.propose(&short, 3);
        const want = try list.propose(&longer, 9);
        try t.expectEqualSlices(u32, want, try chain.propose(&longer, 9));
        try t.expectEqual(list.last_match, chain.last_match);
        try t.expectEqual(list.last_end, chain.last_end);
    }
    try t.expect(failures >= 2);
}
