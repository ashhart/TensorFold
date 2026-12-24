//! Accumulator proofs: every arrival order of 2, 4 and all 8! orders of 8 ranks writes the canonical bytes.
const std = @import("std");
const bf16_round = @import("bf16_round");
const schedule = @import("schedule.zig");
const accumulator = @import("accumulator.zig");
const t = @import("testing.zig");
const Elem = schedule.Elem;
const Accumulator = accumulator.Accumulator;

const elems = 2 * t.nasty.len; // every nasty row, then random values

/// The canonical bytes of the ranks' sum, from testing.zig's own canonical sum.
fn expected(elem: Elem, ranks: []const []u8, out: []u8) void {
    var vals: [accumulator.max_world]f32 = undefined;
    for (0..elems) |i| {
        for (ranks, 0..) |buf, r| vals[r] = accumulator.load(elem, buf, i);
        accumulator.store(elem, out, i, t.canonical(vals[0..ranks.len]));
    }
}

/// Heap's algorithm: calls visit with every permutation of order exactly once.
fn permutations(order: []u8, visit: anytype) !void {
    var c: [accumulator.max_world]usize = @splat(0);
    try visit.run(order);
    var i: usize = 1;
    while (i < order.len) {
        if (c[i] < i) {
            if (i % 2 == 0) std.mem.swap(u8, &order[0], &order[i]) else std.mem.swap(u8, &order[c[i]], &order[i]);
            try visit.run(order);
            c[i] += 1;
            i = 1;
        } else {
            c[i] = 0;
            i += 1;
        }
    }
}

const Prove = struct {
    elem: Elem,
    acc: *Accumulator,
    ranks: []const []u8,
    want: []const u8,
    got: []u8,
    seen: usize = 0,
    naive_differs: usize = 0,

    fn run(p: *Prove, order: []const u8) !void {
        try p.acc.reset(elems);
        for (order, 0..) |r, k| {
            try p.acc.arrive(r, p.ranks[r]);
            try std.testing.expectEqual(k + 1 == order.len, p.acc.complete());
        }
        try p.acc.commit(p.got);
        try std.testing.expectEqualSlices(u8, p.want, p.got);
        p.seen += 1;
        // the same values summed in arrival order instead: some orders must give other bits
        for (0..elems) |i| {
            var naive = accumulator.load(p.elem, p.ranks[order[0]], i);
            for (order[1..]) |r| naive = t.refAdd(naive, accumulator.load(p.elem, p.ranks[r], i));
            var bytes: [4]u8 = undefined;
            accumulator.store(p.elem, &bytes, 0, naive);
            const n = p.elem.size();
            if (!std.mem.eql(u8, bytes[0..n], p.want[i * n ..][0..n])) {
                p.naive_differs += 1;
                break;
            }
        }
    }
};

fn proveWorld(elem: Elem, world: u8, want_orders: usize) !void {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7e9_0000 + @as(u64, world));
    var bufs: [accumulator.max_world][]u8 = undefined;
    for (bufs[0..world]) |*b| b.* = try gpa.alloc(u8, elems * elem.size());
    defer for (bufs[0..world]) |b| gpa.free(b);
    t.fillRanks(elem, prng.random(), bufs[0..world], elems);
    const want = try gpa.alloc(u8, elems * elem.size());
    defer gpa.free(want);
    const got = try gpa.alloc(u8, elems * elem.size());
    defer gpa.free(got);
    expected(elem, bufs[0..world], want);
    var acc = try Accumulator.init(gpa, world, elem, elems);
    defer acc.deinit(gpa);
    var p = Prove{ .elem = elem, .acc = &acc, .ranks = bufs[0..world], .want = want, .got = got };
    var order: [accumulator.max_world]u8 = undefined;
    for (order[0..world], 0..) |*o, r| o.* = @intCast(r);
    try permutations(order[0..world], &p);
    try std.testing.expectEqual(want_orders, p.seen);
    try std.testing.expect(p.naive_differs > 0); // arrival-order summation diverges on these inputs
}

test "tp accumulator: all 2 and all 24 arrival orders of TP=2 and TP=4 write the canonical bytes, f32 and bf16" {
    for ([_]Elem{ .f32, .bf16 }) |e| {
        try proveWorld(e, 2, 2);
        try proveWorld(e, 4, 24);
    }
}

test "tp accumulator: all 40320 arrival orders of TP=8 write the canonical bytes, f32 and bf16" {
    try proveWorld(.f32, 8, 40320);
    try proveWorld(.bf16, 8, 40320);
}

fn sum(world: u8, vals: []const u32, order: []const u8) !u32 {
    var acc = try Accumulator.init(std.testing.allocator, world, .f32, 1);
    defer acc.deinit(std.testing.allocator);
    try acc.reset(1);
    for (order) |r| try acc.arrive(r, std.mem.asBytes(&vals[r]));
    var out: [4]u8 = undefined;
    try acc.commit(&out);
    return std.mem.readInt(u32, &out, .little);
}

test "tp accumulator: cancellation, signed zeros, Inf - Inf and NaN payloads give the rank-order bits only" {
    const Case = struct { vals: [4]u32, want: u32, naive_order: [4]u8, naive: u32 };
    const cases = [_]Case{
        // ((2^24 + 1) - 2^24) + 1 = 1, but 2^24 - 2^24 + 1 + 1 = 2
        .{
            .vals = .{ 0x4b80_0000, 0x3f80_0000, 0xcb80_0000, 0x3f80_0000 },
            .want = 0x3f80_0000,
            .naive_order = .{ 0, 2, 1, 3 },
            .naive = 0x4000_0000,
        },
        // max + max overflows to Inf first; max - max first stays finite
        .{
            .vals = .{ 0x7f7f_ffff, 0x7f7f_ffff, 0xff7f_ffff, 0x3f80_0000 },
            .want = 0x7f80_0000,
            .naive_order = .{ 0, 2, 1, 3 },
            .naive = 0x7f7f_ffff,
        },
        // -0 + -0 + -0 + -0 stays -0; the start is rank 0 itself, never +0
        .{
            .vals = .{ 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000 },
            .want = 0x8000_0000,
            .naive_order = .{ 3, 2, 1, 0 },
            .naive = 0x8000_0000,
        },
        // Inf + -Inf is the canonical NaN, then it stays
        .{
            .vals = .{ 0x7f80_0000, 0xff80_0000, 0x3f80_0000, 0x7f80_0000 },
            .want = accumulator.canonical_nan,
            .naive_order = .{ 0, 3, 2, 1 },
            .naive = accumulator.canonical_nan,
        },
        // the first NaN in rank order wins, quiet: rank 1's signalling payload, not rank 2's
        .{
            .vals = .{ 0x3f80_0000, 0x7fa0_0002, 0xffc0_0003, 0x7fc0_0001 },
            .want = 0x7fe0_0002,
            .naive_order = .{ 2, 1, 0, 3 },
            .naive = 0xffc0_0003,
        },
        // subnormals and the smallest normal add exactly in any order: 1 - 8388607 + 8388608 + 3 ulps
        .{
            .vals = .{ 0x0000_0001, 0x807f_ffff, 0x0080_0000, 0x0000_0003 },
            .want = 0x0000_0005,
            .naive_order = .{ 3, 1, 2, 0 },
            .naive = 0x0000_0005,
        },
        // (2^-24 + 1) + 2^-24 - 1 = 0, but 2^-24 + 2^-24 + 1 - 1 = 2^-23
        .{
            .vals = .{ 0x3380_0000, 0x3f80_0000, 0x3380_0000, 0xbf80_0000 },
            .want = 0x0000_0000,
            .naive_order = .{ 0, 2, 1, 3 },
            .naive = 0x3400_0000,
        },
    };
    for (cases) |c| {
        var order = [_]u8{ 0, 1, 2, 3 };
        try std.testing.expectEqual(c.want, try sum(4, &c.vals, &order));
        // every arrival order: the same bits
        var p = struct {
            vals: [4]u32,
            want: u32,
            fn run(self: *@This(), o: []const u8) !void {
                try std.testing.expectEqual(self.want, try sum(4, &self.vals, o));
            }
        }{ .vals = c.vals, .want = c.want };
        try permutations(&order, &p);
        // what summing in that arrival order would give instead
        var naive: f32 = @bitCast(c.vals[c.naive_order[0]]);
        for (c.naive_order[1..]) |r| naive = t.refAdd(naive, @bitCast(c.vals[r]));
        try std.testing.expectEqual(c.naive, @as(u32, @bitCast(naive)));
    }
}

test "tp accumulator: bf16 in, fp32 sum, bf16 out rounds once to nearest even as bf16_round does" {
    const Case = struct { a: u16, b: u16, want: u16 };
    const cases = [_]Case{
        .{ .a = 0x3f80, .b = 0x3b80, .want = 0x3f80 }, // 1 + 2^-8: a tie, to the even 1
        .{ .a = 0x3f80, .b = 0x3c40, .want = 0x3f82 }, // 1 + 3 * 2^-8: a tie, to the even 1 + 2^-6
        .{ .a = 0x3f80, .b = 0x3bc0, .want = 0x3f81 }, // 1 + 1.5 * 2^-8: past the tie, up
        .{ .a = 0x7f7f, .b = 0x7f7f, .want = 0x7f80 }, // overflow to Inf
        .{ .a = 0x7fa0, .b = 0x3f80, .want = 0x7fe0 }, // a signalling NaN comes out quiet
        .{ .a = 0x8000, .b = 0x8000, .want = 0x8000 }, // -0 + -0
        .{ .a = 0x0001, .b = 0x0001, .want = 0x0002 }, // subnormals add exactly
    };
    for (cases) |c| {
        var acc = try Accumulator.init(std.testing.allocator, 2, .bf16, 1);
        defer acc.deinit(std.testing.allocator);
        for ([_][2]u8{ .{ 0, 1 }, .{ 1, 0 } }) |order| {
            try acc.reset(1);
            const vals = [2]u16{ c.a, c.b };
            for (order) |r| try acc.arrive(r, std.mem.asBytes(&vals[r]));
            var out: [2]u8 = undefined;
            try acc.commit(&out);
            const got = std.mem.readInt(u16, &out, .little);
            try std.testing.expectEqual(c.want, got);
            try std.testing.expectEqual(bf16_round.bits(bf16_round.value(c.a) + bf16_round.value(c.b)), got);
        }
    }
}

test "tp accumulator: wrong rank, rank twice, wrong length, early commit and oversized chunk are refused" {
    const gpa = std.testing.allocator;
    var acc = try Accumulator.init(gpa, 4, .f32, 3);
    defer acc.deinit(gpa);
    try std.testing.expectError(error.TooLong, acc.reset(4));
    try acc.reset(3);
    const row = [_]f32{ 1, 2, 3 };
    var out: [12]u8 = undefined;
    try std.testing.expectError(error.InvalidRank, acc.arrive(4, std.mem.sliceAsBytes(&row)));
    try std.testing.expectError(error.WrongLength, acc.arrive(1, std.mem.sliceAsBytes(row[0..2])));
    try acc.arrive(2, std.mem.sliceAsBytes(&row));
    try std.testing.expectError(error.DuplicateRank, acc.arrive(2, std.mem.sliceAsBytes(&row)));
    try std.testing.expectError(error.Incomplete, acc.commit(&out));
    for ([_]usize{ 3, 0, 1 }) |r| try acc.arrive(r, std.mem.sliceAsBytes(&row));
    try std.testing.expectError(error.WrongLength, acc.commit(out[0..8]));
    try acc.commit(&out);
    var sums: [3]f32 = undefined;
    @memcpy(std.mem.asBytes(&sums), &out);
    try std.testing.expectEqualSlices(f32, &.{ 4, 8, 12 }, &sums);
}
