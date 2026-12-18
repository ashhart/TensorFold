//! Linux-host bounds, wraparound, and unchanged valid backlog planning.
const std = @import("std");
const b = @import("drafter_bounds.zig");
const backlog = @import("drafter_backlog.zig");
const t = std.testing;
const limit: u64 = std.math.maxInt(u32);
const Plan = backlog.Plan(2048, 64);

fn propose(committed: u64, begin: u64, end: u64) b.Error!b.Proposal {
    return b.proposal(2048, 16, committed, begin, end);
}

test "drafter bounds: fresh and empty tails preserve positions and the sliding context" {
    const p = try propose(100, 20, 90);
    try t.expectEqual(b.ContextSpan{ .slot = 90, .first_pos = 90, .rows = 10 }, p.fresh);
    try t.expectEqual(@as(u32, 20), p.ctx_begin);
    try t.expectEqual(@as(u32, 100), p.ctx_end);
    const empty = try propose(100, 20, 100);
    try t.expectEqual(@as(u32, 0), empty.fresh.rows);
    try t.expectEqual(@as(u32, 100), empty.ctx_end);
    const reset = try propose(0, 0, 0);
    try t.expectEqual(@as(u32, 0), reset.ctx_begin);
    try t.expectEqual(@as(u32, 0), reset.fresh.rows);
    const full = try propose(4096, 0, 4080);
    try t.expectEqual(@as(u32, 16), full.fresh.rows);
    try t.expectEqual(@as(u32, 2049), full.ctx_begin);
}

test "drafter bounds: reversed ranges and oversized fresh tails return typed errors" {
    try t.expectError(error.InvalidContextRange, propose(99, 0, 100));
    try t.expectError(error.InvalidContextRange, propose(100, 91, 90));
    try t.expectError(error.InvalidContextRange, propose(0, 0, std.math.maxInt(u64)));
    try t.expectError(error.TooManyFreshRows, propose(107, 0, 90));
    try t.expectError(error.TooManyFreshRows, propose(limit - 16, 0, 0));
    try t.expectError(error.PositionOverflow, propose(limit + 1, 0, limit + 1));
    try t.expectError(error.PositionOverflow, propose(limit + 2, 0, limit + 1));
    try t.expectError(error.PositionOverflow, propose(limit + 1, 0, 0));
    try t.expectError(error.PositionOverflow, propose(std.math.maxInt(u64), 0, 0));
}

test "drafter bounds: all draft shader positions including attention lookahead fit u32" {
    const last = try propose(limit - 16, limit - 100, limit - 16);
    try t.expectEqual(@as(u32, @intCast(limit - 16)), last.ctx_end);
    try t.expectError(error.PositionOverflow, propose(limit - 15, 0, limit - 15));
    try t.expectError(error.PositionOverflow, propose(limit, 0, limit));
    try b.draftEnd(limit - 16, 16);
    try t.expectError(error.PositionOverflow, b.draftEnd(limit - 15, 16));
}

test "drafter bounds: fused tails end at the ring boundary and refuse crossing it" {
    const end = try propose(2048, 2000, 2032);
    try t.expectEqual(@as(u32, 16), end.fresh.rows);
    const wrapped = try propose(2049, 2000, 2048);
    try t.expectEqual(@as(u32, 0), wrapped.fresh.slot);
    try t.expectEqual(@as(u32, 1), wrapped.fresh.rows);
    try t.expectError(error.InvalidRingSpan, propose(2049, 2000, 2047));
    const split = try Plan.make(2049, 2000, 2047);
    try t.expectEqualSlices(backlog.Chunk, &.{.{ .slot = 2047, .first_pos = 2047, .rows = 1 }}, split.chunks());
    const tail = try propose(2049, split.ctx_begin, split.ctx_end);
    try t.expectEqual(@as(u32, 0), tail.fresh.slot);
    try t.expectEqual(@as(u32, 1), tail.fresh.rows);
}

test "drafter bounds: projection spans guard rows, slots, position alignment and overflow" {
    const edge = try b.contextSpan(2048, 64, 2047, 4095, 1);
    try t.expectEqual(@as(u32, 1), edge.rows);
    _ = try b.contextSpan(2048, 64, 0, 4096, 64);
    _ = try b.contextSpan(2048, 64, 2047, @intCast(limit), 1);
    try t.expectError(error.InvalidContextRows, b.contextSpan(2048, 64, 0, 0, 0));
    try t.expectError(error.InvalidContextRows, b.contextSpan(2048, 64, 0, 0, 65));
    try t.expectError(error.InvalidRingSpan, b.contextSpan(2048, 64, 2048, 0, 1));
    try t.expectError(error.InvalidRingSpan, b.contextSpan(2048, 64, std.math.maxInt(u32), 0, 1));
    try t.expectError(error.InvalidRingSpan, b.contextSpan(2048, 64, 2047, 2047, 2));
    try t.expectError(error.InvalidRingSpan, b.contextSpan(2048, 64, 1, 0, 1));
    const last_slot: u32 = @intCast(limit % 53);
    _ = try b.contextSpan(53, 17, last_slot, @intCast(limit), 1);
    try t.expectError(error.PositionOverflow, b.contextSpan(53, 17, last_slot, @intCast(limit), 2));
}

test "drafter bounds: backlog refuses bad state before planning and supports the last u32 position" {
    try t.expectError(error.InvalidContextRange, Plan.make(10, 0, 11));
    try t.expectError(error.InvalidContextRange, Plan.make(10, 10, 9));
    try t.expectError(error.PositionOverflow, Plan.make(limit + 1, 0, limit + 1));
    try t.expectError(error.PositionOverflow, Plan.make(limit + 1, 0, 0));
    try t.expectError(error.PositionOverflow, Plan.make(std.math.maxInt(u64), 0, 0));
    const last = try Plan.make(limit, 0, 0);
    for (last.chunks()) |c| _ = try b.contextSpan(2048, 64, c.slot, c.first_pos, c.rows);
    try t.expect(last.ctx_end <= limit);
    try t.expect(limit - last.ctx_end <= 16);
    try t.expect(last.ctx_begin <= last.ctx_end);
}

test "drafter bounds: every small ring wrap leaves a bounded contiguous proposal tail" {
    const P = backlog.Plan(53, 17);
    for (0..220) |committed| {
        for (0..committed + 1) |end| {
            const p = try P.make(committed, 0, end);
            for (p.chunks()) |c| _ = try b.contextSpan(53, 17, c.slot, c.first_pos, c.rows);
            const tail = try b.proposal(53, 16, committed, p.ctx_begin, p.ctx_end);
            try t.expect(tail.fresh.rows <= 16);
            if (tail.fresh.rows > 0) {
                _ = try b.contextSpan(53, 17, tail.fresh.slot, tail.fresh.first_pos, tail.fresh.rows);
            }
            try t.expectEqual(@as(u32, @intCast(committed)), tail.ctx_end);
        }
    }
}

test {
    _ = @import("drafter_backlog_test.zig");
}
