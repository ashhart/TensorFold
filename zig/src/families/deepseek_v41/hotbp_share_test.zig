//! HotBP's hot-set share at the bottom of f64: subnormal energies beside signed zeros, against exact ratios.
const std = @import("std");
const hotbp = @import("hotbp.zig");
const t = std.testing;
const Bits = std.DynamicBitSetUnmanaged;

const tiny = std.math.floatTrueMin(f64);

fn bits(gpa: std.mem.Allocator, n: usize, ids: []const usize) !Bits {
    var s = try Bits.initEmpty(gpa, n);
    for (ids) |i| s.set(i);
    return s;
}

fn same(want: f64, got: f64) !void {
    try t.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(got)));
}

test "HotBP hot set share: the smallest subnormal beside +0.0 or -0.0 carries all of the energy or none" {
    const gpa = t.allocator;
    const sets = [_][]const usize{ &.{}, &.{0}, &.{1}, &.{ 0, 1 } };
    for ([_]f64{ 0.0, -0.0 }) |z| {
        for ([_][2]f64{ .{ tiny, z }, .{ z, tiny } }, 0..) |en, at| for (sets) |ids| {
            var h = try bits(gpa, 2, ids);
            defer h.deinit(gpa);
            const share = try hotbp.captured(&en, &h);
            try same(if (h.isSet(at)) 1 else 0, share);
        };
        for (sets) |ids| {
            var h = try bits(gpa, 2, ids);
            defer h.deinit(gpa);
            try same(0, try hotbp.captured(&.{ z, z }, &h));
            try same(0, try hotbp.captured(&.{ z, -z }, &h));
        }
    }
    const mixed = [_]f64{ tiny, -0.0, 3 * tiny, 0.0, tiny };
    for ([_][]const usize{ &.{}, &.{ 0, 2 }, &.{ 1, 3 }, &.{ 2, 3 }, &.{ 0, 1, 2, 3, 4 } }, [_]f64{ 0, 0.8, 0, 0.6, 1 }) |ids, want| {
        var h = try bits(gpa, mixed.len, ids);
        defer h.deinit(gpa);
        try same(want, try hotbp.captured(&mixed, &h));
    }
}

test "HotBP hot set share: subnormal multiples with signed zeros give the exact ratio of their integers" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x7504_5);
    const random = prng.random();
    for (0..300) |_| {
        const n = 1 + random.uintLessThan(usize, 64);
        const en = try gpa.alloc(f64, n);
        defer gpa.free(en);
        var h = try Bits.initEmpty(gpa, n);
        defer h.deinit(gpa);
        var all: u64 = 0;
        var kept: u64 = 0;
        for (en, 0..) |*e, i| {
            const units = if (random.boolean()) 0 else random.uintLessThan(u64, 1 << 20);
            e.* = if (units == 0 and random.boolean()) -0.0 else @as(f64, @floatFromInt(units)) * tiny;
            all += units;
            if (random.boolean()) {
                h.set(i);
                kept += units;
            }
        }
        const want: f64 = if (all == 0) 0 else @as(f64, @floatFromInt(kept)) / @as(f64, @floatFromInt(all));
        try same(want, try hotbp.captured(en, &h));
    }
}

test "HotBP hot set share: signed zeros added anywhere leave a share's bits unchanged at every magnitude" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x7504_6);
    const random = prng.random();
    for (0..300) |_| {
        const n = 1 + random.uintLessThan(usize, 32);
        const scale = random.intRangeAtMost(i32, -1074, 1000);
        const en = try gpa.alloc(f64, n);
        defer gpa.free(en);
        const padded = try gpa.alloc(f64, 3 * n);
        defer gpa.free(padded);
        var h = try Bits.initEmpty(gpa, n);
        defer h.deinit(gpa);
        var hp = try Bits.initEmpty(gpa, 3 * n);
        defer hp.deinit(gpa);
        for (en, 0..) |*e, i| {
            e.* = std.math.ldexp(1 + random.float(f64), scale + random.intRangeAtMost(i32, -8, 0));
            const hot = random.boolean();
            if (hot) h.set(i);
            padded[3 * i ..][0..3].* = .{ if (random.boolean()) 0.0 else -0.0, e.*, -0.0 };
            if (hot) hp.set(3 * i + 1);
            if (random.boolean()) hp.set(3 * i);
            if (random.boolean()) hp.set(3 * i + 2);
        }
        const share = try hotbp.captured(en, &h);
        try t.expect(share >= 0 and share <= 1 and !std.math.signbit(share));
        try same(share, try hotbp.captured(padded, &hp));
    }
}
