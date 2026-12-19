const std = @import("std");
const t = std.testing;
const collective = @import("collective.zig");
const c1 = @import("c1_pipeline.zig");

fn nextPermutation(order: []u32) bool {
    var pivot = order.len - 1;
    while (pivot > 0 and order[pivot - 1] >= order[pivot]) : (pivot -= 1) {}
    if (pivot == 0) return false;
    var swap = order.len - 1;
    while (order[swap] <= order[pivot - 1]) : (swap -= 1) {}
    std.mem.swap(u32, &order[pivot - 1], &order[swap]);
    std.mem.reverse(u32, order[pivot..]);
    return true;
}

fn expectBits(expected: []const f32, actual: []const f32) !void {
    try t.expectEqual(expected.len, actual.len);
    for (expected, actual) |a, b| try t.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
}

test "graph TP signed modular sequences cross both wrap seams without resetting markers" {
    const compare = collective.SeqCompare.reached;
    try t.expect(compare(0x80000000, 0x7fffffff));
    try t.expect(!compare(0x7fffffff, 0x80000000));
    try t.expect(compare(0, 0xffffffff));
    try t.expect(!compare(0xffffffff, 0));
    try t.expect(compare(0, 0));
    try t.expect(!compare(0x80000000, 0));
    for ([_]u32{ 0x7ffffffe, 0xfffffffe }) |completed| {
        var control = try collective.StepControl.init(4, completed, 2);
        var expected = completed +% 1;
        for (0..3) |_| {
            try t.expectEqual(expected, control.current());
            try t.expectError(error.PeerTimeout, control.waitReady(expected));
            for ([_]u32{ 3, 1, 0, 2 }) |rank| try control.publish(rank, expected);
            try control.waitReady(expected);
            for (0..4) |rank| try control.consume(@intCast(rank), expected);
            expected +%= 1;
            try t.expectEqual(expected, try control.advance(expected -% 1));
        }
    }
}

test "graph TP watchdog refuses missing ready and consumed peers and protects the next replay" {
    var control = try collective.StepControl.init(2, 100, 3);
    try control.publish(0, 101);
    const before = control;
    try t.expectError(error.PeerTimeout, control.waitReady(101));
    try t.expectError(error.PeerTimeout, control.consume(0, 101));
    try t.expectError(error.PeerTimeout, control.advance(101));
    try t.expectEqualDeep(before, control);
    try t.expectError(error.InvalidRank, control.publish(2, 101));
    try t.expectError(error.InvalidStep, control.publish(1, 102));
    try t.expectError(error.DuplicateRank, control.publish(0, 101));
    try control.publish(1, 101);
    try control.consume(1, 101);
    try t.expectError(error.PeerTimeout, control.advance(101));
    try t.expectError(error.DuplicateRank, control.consume(1, 101));
    try control.consume(0, 101);
    try t.expectEqual(@as(u32, 102), try control.advance(101));
    try t.expectError(error.InvalidStep, control.consume(0, 101));
    try t.expectError(error.PeerTimeout, control.waitReady(102));
    var zero = try collective.StepControl.init(2, 0, 0);
    try zero.publish(0, 1);
    try zero.publish(1, 1);
    try t.expectError(error.PeerTimeout, zero.waitReady(1));
    try t.expectError(error.InvalidWorld, collective.StepControl.init(3, 0, 1));
}

const cancellation = [_][4]f32{
    .{ 16777216, -16777216, 1.0e20, 0.5 },
    .{ 1, -1, 3, 0x1p-26 },
    .{ -16777216, 16777216, -1.0e20, -0.5 },
    .{ 1, -1, 4, 0x1p-26 },
};

fn arrivalSum(order: []const u32) [4]f32 {
    @setFloatMode(.strict);
    var result: [4]f32 = @splat(0);
    for (order) |rank| {
        for (&result, cancellation[rank]) |*out, value| out.* += value;
    }
    return result;
}

test "graph TP all 24 arrivals give 0 ULP FP32 rank-order sums while planted arrival sums drift" {
    var sum = try collective.FixedOrder.init(t.allocator, 4, 4, 0xfffffffe, 4);
    defer sum.deinit(t.allocator);
    const stable_values = sum.values.ptr;
    const expected = [_]f32{ 1, -1, 4, 0x1p-26 };
    var order = [_]u32{ 0, 1, 2, 3 };
    var permutations: u32 = 0;
    var drifts: u32 = 0;
    while (true) {
        const seq = sum.control.current();
        for (order) |rank| try sum.submit(rank, seq, &cancellation[rank]);
        for (0..4) |rank| {
            var output: [4]f32 = undefined;
            try sum.reduce(@intCast(rank), seq, &output);
            try expectBits(&expected, &output);
        }
        const naive = arrivalSum(&order);
        if (@as(u32, @bitCast(naive[0])) != @as(u32, @bitCast(expected[0]))) drifts += 1;
        _ = try sum.control.advance(seq);
        try t.expect(sum.values.ptr == stable_values);
        permutations += 1;
        if (!nextPermutation(&order)) break;
    }
    try t.expectEqual(@as(u32, 24), permutations);
    try t.expect(drifts > 0);
    const planted = arrivalSum(&.{ 3, 1, 0, 2 });
    try t.expectEqual(@as(f32, 2), planted[0]);
    try t.expectEqual(@as(f32, 1), expected[0]);
}

test "graph TP worlds 2 and 8 retain rank order with reverse and rotated arrivals" {
    for ([_]u32{ 2, 8 }) |world| {
        var sum = try collective.FixedOrder.init(t.allocator, world, 4, 3, 1);
        defer sum.deinit(t.allocator);
        var expected: [4]f32 = undefined;
        for (0..4) |col| {
            var value: f32 = cancellation[0][col];
            for (1..world) |rank| value += cancellation[rank % 4][col];
            expected[col] = value;
        }
        for (0..world) |rotation| {
            const seq = sum.control.current();
            for (0..world) |i| {
                const rank: u32 = @intCast((world - 1 - i + rotation) % world);
                try sum.submit(rank, seq, &cancellation[rank % 4]);
            }
            for (0..world) |rank| {
                var output: [4]f32 = undefined;
                try sum.reduce(@intCast(rank), seq, &output);
                try expectBits(&expected, &output);
            }
            _ = try sum.control.advance(seq);
        }
    }
}

test "graph TP incomplete reduction leaves output untouched and refuses shape and alias errors" {
    var sum = try collective.FixedOrder.init(t.allocator, 2, 4, 0, 2);
    defer sum.deinit(t.allocator);
    try sum.submit(0, 1, &cancellation[0]);
    const saved = sum.values[0..4].*;
    try t.expectError(error.DuplicateRank, sum.submit(0, 1, &cancellation[1]));
    try expectBits(&saved, sum.values[0..4]);
    var output: [4]f32 = @splat(99);
    try t.expectError(error.PeerTimeout, sum.reduce(0, 1, &output));
    try expectBits(&@as([4]f32, @splat(99)), &output);
    try t.expectError(error.InvalidShape, sum.reduce(0, 1, output[0..3]));
    try t.expectError(error.InvalidShape, sum.submit(1, 1, output[0..3]));
    try t.expectError(error.AliasedOutput, sum.reduce(0, 1, sum.values[0..4]));
    try sum.submit(1, 1, &cancellation[1]);
    try sum.reduce(0, 1, &output);
    try t.expectError(error.DuplicateRank, sum.reduce(0, 1, &output));
    try t.expectError(error.InvalidShape, collective.FixedOrder.init(t.allocator, 2, 0, 0, 1));
    try t.expectError(error.InvalidShape, collective.FixedOrder.init(t.allocator, 8, std.math.maxInt(usize), 0, 1));
}

const keys = [_]c1.Identity{
    .{ .request_id = 1, .slot_id = 1, .node_id = 1 },
    .{ .request_id = 1, .slot_id = 1, .node_id = 2 },
    .{ .request_id = 1, .slot_id = 2, .node_id = 0 },
    .{ .request_id = 2, .slot_id = 0, .node_id = 0 },
};

fn request(key: c1.Identity, probability: f32, limit: u32) c1.Request {
    return .{ .key = key, .acceptance_probability = probability, .max_draft_rows = limit };
}

test "graph TP C1 budget is identical on all 24 rank permutations with complete identity tie breaks" {
    var order = [_]u32{ 0, 1, 2, 3 };
    var permutations: u32 = 0;
    while (true) {
        var requests: [4]c1.Request = undefined;
        for (order, &requests) |rank, *entry| entry.* = request(keys[rank], 0.5, 10);
        var plan = try c1.StepPlan.init(t.allocator, &requests, .{ .total_row_budget = 10, .max_batch = 4 });
        defer plan.deinit(t.allocator);
        try t.expectEqual(@as(u32, 10), plan.view.total_rows);
        try t.expectEqual(@as(u32, 6), plan.view.draft_rows);
        for (plan.view.allocations, keys, [_]u32{ 2, 2, 1, 1 }) |entry, key, drafts| {
            try t.expect(c1.Identity.equal(key, entry.request.key));
            try t.expectEqual(drafts, entry.draft_rows);
            try t.expectEqual(drafts + 1, entry.verify_rows);
        }
        permutations += 1;
        if (!nextPermutation(&order)) break;
    }
    try t.expectEqual(@as(u32, 24), permutations);
}

test "graph TP C1 marginal probability cutoff, admission and exact row costs are hard limits" {
    const requests = [_]c1.Request{ request(keys[1], 0.5, 20), request(keys[0], 0.5, 20) };
    var scratch: [2]c1.Allocation = undefined;
    const cutoff = try c1.planInto(&requests, .{ .total_row_budget = 100, .max_batch = 2 }, &scratch);
    try t.expectEqual(@as(u32, 8), cutoff.total_rows);
    try t.expectEqual(@as(u32, 3), cutoff.allocations[0].draft_rows);
    const equal = try c1.planInto(&requests, .{
        .total_row_budget = 100,
        .max_batch = 2,
        .marginal_cutoff = 0.125,
    }, &scratch);
    try t.expectEqual(@as(u32, 6), equal.total_rows);
    const capped = try c1.planInto(&requests, .{ .total_row_budget = 3, .max_batch = 2 }, &scratch);
    try t.expectEqual(@as(u32, 3), capped.total_rows);
    try t.expectEqual(@as(u32, 1), capped.allocations[0].draft_rows);
    try t.expectEqual(@as(u32, 0), capped.allocations[1].draft_rows);
    const one = try c1.planInto(&requests, .{ .total_row_budget = 1, .max_batch = 10 }, &scratch);
    try t.expectEqual(@as(usize, 1), one.allocations.len);
    try t.expect(c1.Identity.equal(keys[0], one.allocations[0].request.key));
    for ([_]c1.RoundBudget{
        .{ .total_row_budget = 0, .max_batch = 10 },
        .{ .total_row_budget = 10, .max_batch = 0 },
    }) |budget| try t.expectEqual(@as(usize, 0), (try c1.planInto(&requests, budget, &scratch)).allocations.len);
    const mixed = [_]c1.Request{ request(keys[0], 0, 10), request(keys[1], 1, 2) };
    const limited = try c1.planInto(&mixed, .{ .total_row_budget = 100, .max_batch = 2 }, &scratch);
    try t.expectEqual(@as(u32, 0), limited.allocations[0].draft_rows);
    try t.expectEqual(@as(u32, 2), limited.allocations[1].draft_rows);
    const priority = [_]c1.Request{ request(keys[0], 0.5, 10), request(keys[1], 0.9, 10) };
    const favored = try c1.planInto(&priority, .{ .total_row_budget = 3, .max_batch = 2 }, &scratch);
    try t.expectEqual(@as(u32, 1), favored.allocations[1].draft_rows);
}

test "graph TP C1 rejects invalid probabilities, duplicate branches and undersized scratch" {
    var scratch: [2]c1.Allocation = undefined;
    const budget: c1.RoundBudget = .{ .total_row_budget = 10, .max_batch = 2 };
    for ([_]f32{ -0.1, 1.1, std.math.nan(f32), std.math.inf(f32) }) |bad| {
        const requests = [_]c1.Request{request(keys[0], bad, 1)};
        try t.expectError(error.InvalidProbability, c1.StepPlan.init(t.allocator, &requests, budget));
        try t.expectError(error.InvalidProbability, c1.planInto(&.{}, .{
            .total_row_budget = 1,
            .max_batch = 1,
            .marginal_cutoff = bad,
        }, &scratch));
    }
    const duplicate = [_]c1.Request{ request(keys[0], 0.5, 1), request(keys[0], 0.9, 2) };
    try t.expectError(error.DuplicateIdentity, c1.StepPlan.init(t.allocator, &duplicate, budget));
    try t.expectError(error.InsufficientScratch, c1.planInto(&duplicate, budget, scratch[0..1]));
}

fn initialKv(position: u64) c1.KvState {
    return .{
        .committed_pos = position,
        .compressed_len = position / 2,
        .pending_carry = @intCast(position % 2),
        .swa_ring_head = @intCast(position % 8),
        .lineage_gen_id = 40,
    };
}

fn expectKv(position: u64, state: c1.KvState) !void {
    try t.expectEqual(position, state.committed_pos);
    try t.expectEqual(position / 2, state.compressed_len);
    try t.expectEqual(@as(u1, @intCast(position % 2)), state.pending_carry);
    try t.expectEqual(@as(u32, @intCast(position % 8)), state.swa_ring_head);
}

test "graph TP C1 every odd and even prefix keeps 2 to 1 carry and exact rollback state" {
    for (0..2) |parity| for (0..8) |accepted| {
        const position: u64 = 6 + parity;
        var round = try c1.KvRound.init(keys[0], initialKv(position), 8);
        const ticket = try round.begin(7);
        const baseline = round.state;
        try round.verify(ticket);
        try round.accept(ticket, @intCast(accepted));
        try expectKv(position + accepted, round.state);
        try round.rollback(ticket);
        try t.expectEqualDeep(baseline, round.state);
        try t.expectEqual(c1.Phase.idle, round.phase);
        try t.expectError(error.StaleLineage, round.commit(ticket));
        const fresh = try round.begin(7);
        try t.expect(fresh.lineage_gen_id > ticket.lineage_gen_id);
        try round.verify(fresh);
        try round.accept(fresh, @intCast(accepted));
        try round.commit(fresh);
        try expectKv(position + accepted, round.state);
    };
}

test "graph TP C1 stale generations and sibling tickets cannot contaminate another branch" {
    var left = try c1.KvRound.init(keys[0], initialKv(3), 8);
    var right = try c1.KvRound.init(keys[1], initialKv(3), 8);
    const first = try left.begin(5);
    const sibling = try right.begin(5);
    const right_before = right;
    try t.expectError(error.StaleLineage, right.verify(first));
    try t.expectError(error.StaleLineage, right.accept(first, 1));
    try t.expectError(error.StaleLineage, right.rollback(first));
    try t.expectError(error.StaleLineage, right.commit(first));
    try t.expectEqualDeep(right_before, right);
    try left.verify(first);
    try left.accept(first, 3);
    try left.rollback(first);
    const fresh = try left.begin(5);
    const left_before = left;
    try t.expectError(error.StaleLineage, left.verify(first));
    try t.expectError(error.StaleLineage, left.accept(first, 1));
    try t.expectError(error.StaleLineage, left.rollback(first));
    try t.expectError(error.StaleLineage, left.commit(first));
    try t.expectEqualDeep(left_before, left);
    try left.verify(fresh);
    try left.accept(fresh, 1);
    try left.commit(fresh);
    try right.verify(sibling);
    try right.accept(sibling, 2);
    try right.commit(sibling);
    try expectKv(4, left.state);
    try expectKv(5, right.state);
}

test "graph TP C1 invalid phases, overacceptance and exhausted counters refuse without mutation" {
    var round = try c1.KvRound.init(keys[0], initialKv(7), 8);
    const ticket = try round.begin(3);
    const before = round;
    try t.expectError(error.RoundActive, round.begin(1));
    try t.expectError(error.InvalidPhase, round.accept(ticket, 1));
    try t.expectError(error.InvalidPhase, round.commit(ticket));
    try t.expectEqualDeep(before, round);
    try round.verify(ticket);
    const verifying = round;
    try t.expectError(error.AcceptanceOverflow, round.accept(ticket, 4));
    try t.expectError(error.InvalidPhase, round.verify(ticket));
    try t.expectEqualDeep(verifying, round);
    try round.rollback(ticket);
    try expectKv(7, round.state);
    var exhausted = initialKv(7);
    exhausted.lineage_gen_id = std.math.maxInt(u64);
    round = try c1.KvRound.init(keys[0], exhausted, 8);
    try t.expectError(error.LineageExhausted, round.begin(0));
    try t.expectEqualDeep(exhausted, round.state);
    const limit = initialKv(std.math.maxInt(u64));
    round = try c1.KvRound.init(keys[0], limit, 8);
    try t.expectError(error.PositionOverflow, round.begin(1));
    try t.expectEqualDeep(limit, round.state);
    var invalid = initialKv(3);
    invalid.pending_carry = 0;
    try t.expectError(error.InvalidKvState, c1.KvRound.init(keys[0], invalid, 8));
    try t.expectError(error.InvalidKvState, c1.KvRound.init(keys[0], initialKv(3), 0));
}

test "graph TP C1 resize failure fallback and every OOM free all prepared storage" {
    var requests: [96]c1.Request = undefined;
    for (&requests, 0..) |*entry, id| entry.* = request(.{
        .request_id = id,
        .slot_id = 0,
        .node_id = 0,
    }, 0.5, 5);
    const budget: c1.RoundBudget = .{ .total_row_budget = 128, .max_batch = 96 };
    var fallback = t.FailingAllocator.init(t.allocator, .{ .resize_fail_index = 0 });
    var plan = try c1.StepPlan.init(fallback.allocator(), &requests, budget);
    try t.expect(fallback.allocations > 1);
    try t.expectEqual(@as(usize, 0), fallback.resize_index);
    const allocations = fallback.allocations;
    plan.deinit(fallback.allocator());
    try t.expectEqual(fallback.allocated_bytes, fallback.freed_bytes);
    for (0..allocations) |fail| {
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail, .resize_fail_index = 0 });
        try t.expectError(error.OutOfMemory, c1.StepPlan.init(failing.allocator(), &requests, budget));
        try t.expect(failing.has_induced_failure);
        try t.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        try t.expectEqual(failing.allocations, failing.deallocations);
    }
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0, .resize_fail_index = 0 });
    try t.expectError(error.OutOfMemory, collective.FixedOrder.init(failing.allocator(), 4, 4, 0, 1));
    try t.expectEqual(failing.allocated_bytes, failing.freed_bytes);
}
