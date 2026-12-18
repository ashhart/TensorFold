//! Shared KV at 1, 16, 32, 64 and 128 lanes: solo parity, allocation failures, planted faults and misuse by name.
const std = @import("std");
const kv = @import("shared_kv.zig");
const reads = @import("kv_reads.zig");
const parity = @import("shared_kv_test.zig").parity;
const t = std.testing;

test "unbounded shared kv: 1, 16, 32, 64 and 128 lanes match each lane's solo run token, mask and read for bit" {
    for ([_]usize{ 1, 16, 32, 64, 128 }) |lanes| for ([_]u64{ 0x5eed, 0xd13 }) |seed| try parity(t.allocator, lanes, 5, seed, null);
}

test "unbounded shared kv: lane state past 16 is allocated, sized by the shape and released" {
    var c = try kv.Cache.init(t.allocator, .{ .lanes = 128, .prompt_capacity = 2, .round_capacity = 3, .kv_heads = 1, .head_dim = 2 });
    defer c.deinit();
    try t.expectEqual(@as(usize, 128), c.counts.len);
    try t.expectEqual(@as(usize, 128), c.round_positions.len);
    try t.expectEqual(@as(usize, 128), c.active.bit_length);
    try t.expectError(error.Overflow, kv.Cache.init(t.allocator, .{ .lanes = std.math.maxInt(usize), .prompt_capacity = 0, .round_capacity = 2, .kv_heads = 1, .head_dim = 1 }));
    try t.expectError(error.InvalidKvShape, kv.Cache.init(t.allocator, .{ .lanes = 1 << 31, .prompt_capacity = 0, .round_capacity = 2, .kv_heads = 1, .head_dim = 1 }));
    try t.expectError(error.InvalidKvShape, kv.Cache.init(t.allocator, .{ .lanes = 0, .prompt_capacity = 1, .round_capacity = 1, .kv_heads = 1, .head_dim = 1 }));
    var mask: [128 * 5]u8 = undefined;
    const r = try kv.beginBits(&c, std.math.maxInt(u64));
    for (0..128) |lane| {
        if (lane < 64) try c.put(r, lane, @intCast(lane), &.{ 1, 2 }, &.{ 3, 4 }) else try t.expectError(error.InvalidLane, c.slot(r, lane));
    }
    try c.visibility(try c.current(r), 5, &mask);
    try c.commit(r);
    try t.expectEqual(@as(u32, 1), try c.position(63));
    try t.expectEqual(@as(u32, 0), try c.position(64));
}

fn cycle(a: std.mem.Allocator, lanes: usize) !void {
    var c = try kv.Cache.init(a, .{ .lanes = lanes, .prompt_capacity = 1, .round_capacity = 2, .kv_heads = 1, .head_dim = 2 });
    defer c.deinit();
    try c.appendPrompt(&.{7}, &.{ 1, 2 }, &.{ 3, 4 });
    var m = try c.shape.mask(a, true);
    defer m.deinit(a);
    const r = try c.begin(m);
    for (0..lanes) |lane| try c.put(r, lane, @intCast(lane), &.{ 5, 6 }, &.{ 7, 8 });
    const view = try c.current(r);
    const out = try a.alloc(u8, lanes * view.keys);
    defer a.free(out);
    try c.visibility(view, lanes, out);
    const sel = [_]reads.Selection{.{ .lane = @intCast(lanes - 1), .slots = &.{ 0, @intCast(lanes) } }};
    const read = try kv.attendShared(a, &c, view, 0, &.{ 0.5, 0.25 }, &sel, 1);
    a.free(read.output);
    try c.commit(r);
}

test "unbounded shared kv: every allocation failure at 17, 64 and 128 lanes leaks nothing" {
    for ([_]usize{ 17, 64, 128 }) |lanes| try t.checkAllAllocationFailures(t.allocator, cycle, .{lanes});
}

fn firstOwn(c: *const kv.Cache, valid: u8) ?usize {
    for (c.prompt_len..c.committed().keys) |slot| if (c.valid[slot] == valid) return slot;
    return null;
}

const plants = struct {
    fn keyBit(c: *kv.Cache) void {
        c.k[firstOwn(c, 1).? * c.shape.rowElements()] ^= 1;
    }
    fn valueBit(c: *kv.Cache) void {
        c.v[firstOwn(c, 1).? * c.shape.rowElements() + 1] ^= 0x40;
    }
    fn promptKey(c: *kv.Cache) void {
        c.k[1] ^= 2;
    }
    fn token(c: *kv.Cache) void {
        c.tokens[firstOwn(c, 1).?] +%= 1;
    }
    fn promptToken(c: *kv.Cache) void {
        c.tokens[0] +%= 1;
    }
    fn position(c: *kv.Cache) void {
        c.positions[firstOwn(c, 1).?] += 1;
    }
    fn countDrift(c: *kv.Cache) void {
        c.counts[c.shape.lanes - 1] += 1;
    }
    fn holeShown(c: *kv.Cache) void {
        c.valid[firstOwn(c, 0).?] = 1;
    }
    fn ownHidden(c: *kv.Cache) void {
        c.valid[firstOwn(c, 1).?] = 0;
    }
    fn laneSwap(c: *kv.Cache) void {
        const at = firstOwn(c, 1).?;
        const row = c.shape.rowElements();
        const other = c.prompt_len + (at - c.prompt_len + 1) % c.shape.lanes;
        std.mem.swap(u16, &c.k[at * row], &c.k[other * row]);
        std.mem.swap(u32, &c.tokens[at], &c.tokens[other]);
    }
};

test "unbounded shared kv: ten planted corruptions at 32 and 128 lanes are caught by name" {
    const cases = [_]struct { plant: *const fn (*kv.Cache) void, want: anyerror }{
        .{ .plant = plants.keyBit, .want = error.AttentionMismatch },
        .{ .plant = plants.valueBit, .want = error.AttentionMismatch },
        .{ .plant = plants.promptKey, .want = error.AttentionMismatch },
        .{ .plant = plants.token, .want = error.TokenMismatch },
        .{ .plant = plants.promptToken, .want = error.TokenMismatch },
        .{ .plant = plants.position, .want = error.PositionMismatch },
        .{ .plant = plants.countDrift, .want = error.PositionMismatch },
        .{ .plant = plants.holeShown, .want = error.VisibilityMismatch },
        .{ .plant = plants.ownHidden, .want = error.VisibilityMismatch },
        .{ .plant = plants.laneSwap, .want = error.AttentionMismatch },
    };
    for ([_]usize{ 32, 128 }) |lanes| for (cases) |case| try t.expectError(case.want, parity(t.allocator, lanes, 4, 0x5eed, case.plant));
}

test "unbounded shared kv: misuse at 128 lanes is refused by name and leaves the round intact" {
    const a = t.allocator;
    var c = try kv.Cache.init(a, .{ .lanes = 128, .prompt_capacity = 0, .round_capacity = 2, .kv_heads = 1, .head_dim = 1 });
    defer c.deinit();
    var short = try kv.Mask.initFull(a, 127);
    defer short.deinit(a);
    try t.expectError(error.InvalidActiveLanes, c.begin(short));
    var none = try c.shape.mask(a, false);
    defer none.deinit(a);
    try t.expectError(error.InvalidActiveLanes, c.begin(none));
    var some = try c.shape.mask(a, false);
    defer some.deinit(a);
    some.set(3);
    some.set(127);
    const old = try c.begin(some);
    try t.expectError(error.RoundInFlight, c.begin(some));
    try t.expectError(error.InvalidLane, c.put(old, 4, 1, &.{1}, &.{2}));
    try t.expectError(error.InvalidLane, c.put(old, 128, 1, &.{1}, &.{2}));
    try c.put(old, 127, 1, &.{1}, &.{2});
    try t.expectError(error.LaneAlreadyWritten, c.put(old, 127, 1, &.{1}, &.{2}));
    try t.expectError(error.RoundNotReady, c.commit(old));
    try t.expectError(error.AliasedKvInput, c.put(old, 3, 1, c.k[0..1], &.{2}));
    try t.expectError(error.AliasedKvInput, c.put(old, 3, 1, std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(c.counts[0..1]))[0..1], &.{2}));
    for ([_]kv.Mask{ c.active, c.filled }) |m| { // the lane bit words too
        const words = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(m.masks[0..1]));
        try t.expectError(error.AliasedKvInput, c.put(old, 3, 1, &.{2}, words[0..1]));
    }
    try c.put(old, 3, 2, &.{3}, &.{4});
    const stale = try c.current(old);
    try c.abort(old);
    const next = try c.begin(some);
    try t.expectEqual(old.base, next.base);
    try t.expectError(error.StaleRound, c.put(old, 3, 1, &.{1}, &.{2}));
    var mask: [128]u8 = undefined;
    try t.expectError(error.StaleRound, c.visibility(stale, 1, &mask));
    try t.expectError(error.InvalidVisibility, c.visibility(.{ .keys = 0 }, 0, &.{}));
    try t.expectEqual(@as(usize, 0), c.filled.count());
    try t.expectEqual(@as(usize, 2), c.active.count());
}
