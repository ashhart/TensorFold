//! Tests for EXL3 round swap prefetch, line budgets, and overflow hot-set preservation.
const std = @import("std");
const offload = @import("../offload/exl3_offload.zig");
const round_ = @import("exl3_round.zig");

const testing = std.testing;
const shape = offload.shape;
const Vram = offload.Vram;
const Line = offload.Line;
const Options = round_.Options;
const Round = round_.Round;

const Fix = struct {
    slots: [16]u16 = undefined,
    line: [16]Line = undefined,
    stamp: [16]u32 = undefined,
    lay: [16]u8 = undefined,
    v: Vram = undefined,
    counts: [shape.layers][shape.experts]u32 = @splat(@splat(0)),
    r: Round = undefined,

    fn init(f: *Fix, lines: usize, max_picks: usize) !void {
        f.v = Vram.init(f.slots[0..lines], f.line[0..lines], f.stamp[0..lines], f.lay[0..lines]);
        f.counts = @splat(@splat(0));
        f.r = try Round.init(testing.allocator, lines, max_picks);
    }
    fn deinit(f: *Fix) void {
        f.r.deinit(testing.allocator);
    }
    fn go(f: *Fix, picks: []const i32, now: u32, round: u32, opt: Options) !void {
        return round_.plan(&f.v, 3, picks, &f.counts, now, round, opt, &f.r);
    }
    fn resident(f: *const Fix, id: u16) bool {
        return offload.residentAt(f.v, 3, id);
    }
};

test "swap rounds prefetch the hottest non-held experts within the copy budget, only into colder lines" {
    var f: Fix = .{};
    try f.init(4, 16);
    defer f.deinit();
    const opt: Options = .{ .swap_every = 4, .prefetch_bytes = 200, .line_bytes = 100 };
    // lifetime counts: 30 hot (5), 31 warm (3), never in a line yet
    f.counts[3][30] = 5;
    f.counts[3][31] = 3;
    f.counts[3][32] = 1;
    try f.go(&[_]i32{ 1, 2 }, 1, 1, opt);
    try testing.expectEqual(@as(usize, 0), f.r.n_prefetch); // round 1: not a swap round
    try f.go(&[_]i32{ 1, 2 }, 4, 4, opt);
    // two empty lines, budget 2: 30 and 31 in flight
    try testing.expectEqual(@as(usize, 2), f.r.n_prefetch);
    try testing.expectEqual(@as(u16, 30), f.r.prefetch()[0].id);
    try testing.expectEqual(@as(u16, 31), f.r.prefetch()[1].id);
    try testing.expectEqual(Line.inflight, f.line[f.r.prefetch()[0].line]);
    try testing.expect(!f.resident(30));
    try offload.reapAt(&f.v, 3, 30, 5);
    try offload.reapAt(&f.v, 3, 31, 5);
    // round 8: 32 (count 1) is not hotter than any resident outside the round (30: 5, 31: 3) -> nothing evicted
    try f.go(&[_]i32{ 1, 2 }, 8, 8, opt);
    try testing.expectEqual(@as(usize, 0), f.r.n_prefetch);
    // heat 32 above 31: it replaces 31, never 1 or 2 (in this round)
    f.counts[3][32] = 9;
    try f.go(&[_]i32{ 1, 2 }, 12, 12, opt);
    try testing.expectEqual(@as(usize, 1), f.r.n_prefetch);
    try testing.expectEqual(@as(u16, 31), f.r.prefetch()[0].evicted);
}

test "line budget: free memory after reserve and the family's other bytes, at least min lines a layer" {
    const line: u64 = 1_843_200;
    // 12 GiB free, 1 GiB reserve, 5.5 GiB for KV and scratch: 5.5 GiB / (48 x 1,843,200 B) = 66 lines a layer
    try testing.expectEqual(@as(usize, 66), try round_.linesFor(12 << 30, 1 << 30, (11 << 30) / 2, line, 48, 10));
    try testing.expectEqual(@as(usize, 10), try round_.linesFor(10 * 48 * line + 100, 100, 0, line, 48, 10));
    try testing.expectError(error.PoolTooSmall, round_.linesFor(10 * 48 * line - 1, 0, 0, line, 48, 10));
    try testing.expectError(error.PoolTooSmall, round_.linesFor(1 << 30, 2 << 30, 0, line, 48, 10));
}

test "exl3: overflow_cap protects hottest pass-0 lines across multi-pass overflow rounds" {
    var f: Fix = .{};
    try f.init(16, 64);
    defer f.deinit();
    var warm: [12]i32 = undefined;
    for (&warm, 0..) |*p, i| p.* = @intCast(i + 1);
    try f.go(&warm, 1, 1, .{ .overflow_cap = 4 });
    for (1..13) |id| try testing.expect(f.resident(@intCast(id)));

    var big: [30]i32 = undefined;
    for (0..12) |i| big[i] = @intCast(i + 1);
    for (12..30) |i| big[i] = @intCast(89 + i); // 101..118
    try f.go(&big, 2, 2, .{ .overflow_cap = 4 });
    try testing.expectEqual(@as(usize, 5), f.r.n_passes);
    for (1..13) |id| try testing.expect(f.resident(@intCast(id)));
}
