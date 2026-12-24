//! Reducer proofs: chunks of every rank arriving interleaved in any order publish the canonical bytes, in order.
const std = @import("std");
const schedule = @import("schedule.zig");
const accumulator = @import("accumulator.zig");
const Reducer = @import("reducer.zig").Reducer;
const t = @import("testing.zig");

const Mode = enum { in_order, reversed, random };

/// The canonical bytes of the whole tensor, element by element from testing.zig's canonical sum.
fn expected(s: schedule.Schedule, ranks: []const []u8, out: []u8) void {
    var vals: [accumulator.max_world]f32 = undefined;
    for (0..@intCast(s.cfg.elems)) |i| {
        for (ranks, 0..) |buf, r| vals[r] = accumulator.load(s.cfg.elem, buf, i);
        accumulator.store(s.cfg.elem, out, i, t.canonical(vals[0..ranks.len]));
    }
}

const Stats = struct { backpressured: u64 = 0, published: u64 = 0 };

/// Sends every rank's chunks: random: any open chunk, ranks shuffled; reversed: furthest chunk, top rank first.
fn drive(gpa: std.mem.Allocator, r: *Reducer, ranks: []const []u8, mode: Mode, rand: std.Random) !Stats {
    const s = r.sched;
    const world = s.cfg.world;
    const orders = try gpa.alloc([accumulator.max_world]u8, s.chunks);
    defer gpa.free(orders);
    const sent = try gpa.alloc(u8, s.chunks);
    defer gpa.free(sent);
    @memset(sent, 0);
    for (orders) |*o| {
        for (o[0..world], 0..) |*x, k| x.* = @intCast(if (mode == .reversed) world - 1 - k else k);
        if (mode == .random) rand.shuffle(u8, o[0..world]);
    }
    var st: Stats = .{};
    var left: u64 = @as(u64, s.chunks) * world;
    while (left > 0) {
        const hi = @min(s.chunks, r.next + s.cfg.slots);
        var c: u32 = switch (mode) {
            .in_order => r.next,
            .reversed => hi - 1,
            .random => rand.intRangeLessThan(u32, r.next, hi),
        };
        while (sent[c] == world) c = if (mode == .reversed) c - 1 else if (c + 1 < hi) c + 1 else r.next;
        if (mode == .random and hi < s.chunks and rand.boolean()) { // one past the window: held back
            try std.testing.expectError(error.Backpressure, r.arrive(hi, 0, &.{}));
            st.backpressured += 1;
        }
        const ch = s.chunk(c);
        const rank = orders[c][sent[c]];
        try r.arrive(c, rank, ranks[rank][@intCast(ch.offset)..][0..@intCast(ch.bytes)]);
        sent[c] += 1;
        left -= 1;
        st.published += try r.publish();
    }
    return st;
}

fn proveConfig(cfg: schedule.Config, seed: u64) !void {
    const gpa = std.testing.allocator;
    const s = try schedule.Schedule.init(cfg);
    var prng = std.Random.DefaultPrng.init(seed);
    var bufs: [accumulator.max_world][]u8 = undefined;
    for (bufs[0..cfg.world]) |*b| b.* = try gpa.alloc(u8, @intCast(s.tensorBytes()));
    defer for (bufs[0..cfg.world]) |b| gpa.free(b);
    t.fillRanks(cfg.elem, prng.random(), bufs[0..cfg.world], @intCast(cfg.elems));
    const want = try gpa.alloc(u8, @intCast(s.tensorBytes()));
    defer gpa.free(want);
    expected(s, bufs[0..cfg.world], want);
    const out = try gpa.alloc(u8, @intCast(s.tensorBytes()));
    defer gpa.free(out);
    for ([_]Mode{ .in_order, .reversed, .random, .random }) |mode| {
        @memset(out, 0xa5);
        var r = try Reducer.init(gpa, s, out);
        defer r.deinit(gpa);
        const st = try drive(gpa, &r, bufs[0..cfg.world], mode, prng.random());
        try std.testing.expect(r.done());
        try std.testing.expectEqual(@as(u64, s.chunks), st.published);
        try std.testing.expect(r.held_most <= cfg.slots); // backpressure bounds the chunks held
        try std.testing.expectEqualSlices(u8, want, out);
    }
}

test "tp reducer: interleaved, reversed and random rank and chunk arrivals publish canonical bytes, TP=2/4/8" {
    var seed: u64 = 1;
    const elems = [_]schedule.Elem{ .f32, .bf16 };
    for ([_]u64{ 0, 1, 7, 64, 65, 1021, 4099 }) |n| for (schedule.worlds) |w| for (elems) |e| {
        for ([_]u64{ 64, 256 }) |cb| for ([_]u32{ 3, 5 }) |slots| {
            try proveConfig(.{ .elems = n, .elem = e, .world = w, .chunk_bytes = cb, .slots = slots }, seed);
            seed += 1;
        };
    };
}

test "tp reducer: a full window holds back the next chunk, and published or unknown chunks are refused" {
    const gpa = std.testing.allocator;
    const s = try schedule.Schedule.init(.{ .elems = 64, .world = 2, .chunk_bytes = 64, .slots = 3 });
    try std.testing.expectEqual(@as(u32, 4), s.chunks);
    var out: [256]u8 = undefined;
    try std.testing.expectError(error.WrongLength, Reducer.init(gpa, s, out[0..255]));
    var r = try Reducer.init(gpa, s, &out);
    defer r.deinit(gpa);
    const ones: [16]f32 = @splat(1);
    const row = std.mem.sliceAsBytes(&ones);
    for (0..3) |c| try r.arrive(@intCast(c), 1, row); // chunks 0..2 fill the window, rank 0 still missing
    try std.testing.expectError(error.Backpressure, r.arrive(3, 0, row));
    try std.testing.expectError(error.InvalidChunk, r.arrive(4, 0, row));
    try std.testing.expectError(error.DuplicateRank, r.arrive(1, 1, row));
    try std.testing.expectEqual(@as(u32, 3), r.held_most);
    try std.testing.expectEqual(@as(u32, 0), try r.publish()); // chunk 0 is not complete: nothing goes out
    try r.arrive(1, 0, row);
    try std.testing.expectEqual(@as(u32, 0), try r.publish()); // chunk 1 is complete but waits for chunk 0
    try r.arrive(0, 0, row);
    try std.testing.expectEqual(@as(u32, 2), try r.publish());
    try std.testing.expectError(error.Published, r.arrive(0, 1, row));
    try r.arrive(3, 0, row); // the window moved on
    try std.testing.expect(!r.done());
}

test "tp reducer: zero elements need no chunk, no step and no staging" {
    const s = try schedule.Schedule.init(.{ .elems = 0, .world = 8, .chunk_bytes = 64 });
    try std.testing.expectEqual(@as(u32, 0), s.chunks);
    try std.testing.expectEqual(@as(u32, 0), s.steps());
    try std.testing.expectEqual(@as(u64, 0), s.stagingBytes());
    var empty: [0]u8 = .{};
    var r = try Reducer.init(std.testing.allocator, s, &empty);
    defer r.deinit(std.testing.allocator);
    try std.testing.expect(r.done());
    try std.testing.expectEqual(@as(u32, 0), try r.publish());
}
