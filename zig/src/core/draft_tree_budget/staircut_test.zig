const std = @import("std");
const t = std.testing;
const api = @import("root.zig");
const Node = api.TreeNode;
const Candidate = api.Candidate;

fn candidate(id: u16, parent: u16, token: u32, kind: api.DrafterKind, score: u16) Candidate {
    return .{ .id = id, .parent_idx = parent, .token_id = token, .drafter_kind = kind, .score_bps = score };
}

fn cut(policy: api.StaircutPolicy, table: api.StairTable, candidates: []const Candidate) !struct { nodes: [64]Node, count: u16 } {
    var out: [64]Node = undefined;
    const count = try api.cutToStaircase(policy, table, candidates, &out);
    return .{ .nodes = out, .count = count };
}

fn verified(nodes: []const Node) !api.VerifiedTree {
    return api.VerifiedTree.init(nodes, 64, 16);
}

// A star of 15 root children: eight strong continuations, then seven weak ones.
fn star(weak_score: u16) [16]Candidate {
    var pool: [16]Candidate = undefined;
    pool[0] = candidate(0, 0, 100, .root, 10000);
    for (1..9) |i| pool[i] = candidate(@intCast(i), 0, 200 + @as(u32, @intCast(i)), .solospec, 9000);
    for (9..16) |i| pool[i] = candidate(@intCast(i), 0, 200 + @as(u32, @intCast(i)), .mtp, weak_score);
    return pool;
}

const flat = [_]api.StairKnot{.{ .rows = 1, .nanos = 80 }};
const step9 = [_]api.StairKnot{ .{ .rows = 1, .nanos = 80 }, .{ .rows = 9, .nanos = 160 } };
const mild9 = [_]api.StairKnot{ .{ .rows = 1, .nanos = 80 }, .{ .rows = 9, .nanos = 110 } };

test "stair table holds flat spans, steps at knots and never invents a price" {
    const table: api.StairTable = .{ .knots = &step9 };
    try table.validate();
    try t.expectEqual(80, table.cost(1));
    try t.expectEqual(80, table.cost(8));
    try t.expectEqual(160, table.cost(9));
    try t.expectEqual(160, table.cost(64)); // flat past the last measured knot
    const lower: api.StairTable = .{ .knots = &[_]api.StairKnot{.{ .rows = 4, .nanos = 50 }} };
    try t.expectEqual(50, lower.cost(1)); // below the first knot pays the first knot
    try t.expectError(error.InvalidStairTable, (api.StairTable{ .knots = &.{} }).validate());
    try t.expectError(error.InvalidStairTable, (api.StairTable{ .knots = &[_]api.StairKnot{
        .{ .rows = 9, .nanos = 80 }, .{ .rows = 9, .nanos = 90 },
    } }).validate());
    try t.expectError(error.InvalidStairTable, (api.StairTable{ .knots = &[_]api.StairKnot{
        .{ .rows = 1, .nanos = 80 }, .{ .rows = 5, .nanos = 90 }, .{ .rows = 5, .nanos = 95 },
    } }).validate());
}

test "a flat staircase keeps every strong node the budget admits" {
    const pool = star(9000);
    const got = try cut(.{}, .{ .knots = &flat }, &pool);
    try t.expectEqual(16, got.count);
    _ = try verified(got.nodes[0..got.count]);
}

test "the knot's price jump cuts a weak tail just under the step" {
    const pool = star(500);
    // Rows 1..8 verify at 80ns; row 9 pays 160ns — the weak tail's q cannot cover the jump.
    const got = try cut(.{}, .{ .knots = &step9 }, &pool);
    try t.expectEqual(8, got.count);
    for (got.nodes[1..got.count]) |node| try t.expectEqual(9000, node.score_bps);
    _ = try verified(got.nodes[0..got.count]);
}

test "a strong tail covers a mild jump while a weak tail stays under it" {
    // The 80->110ns step: a 9500-q tail pays the new ratio, a 500-q tail does not.
    const strong = try cut(.{}, .{ .knots = &mild9 }, &star(9500));
    try t.expectEqual(16, strong.count);
    const weak = try cut(.{}, .{ .knots = &mild9 }, &star(500));
    try t.expectEqual(8, weak.count);
}

test "a doubling step is never crossed, even by a perfect tail" {
    // Expected caps at one token per node: a 2x step can only tie, and ties keep the smaller tree.
    const perfect = try cut(.{}, .{ .knots = &step9 }, &star(10000));
    try t.expectEqual(8, perfect.count);
    const near = try cut(.{}, .{ .knots = &step9 }, &star(9500));
    try t.expectEqual(8, near.count);
}

test "calibration shrinks q and pulls the cut earlier" {
    const pool = star(3000);
    const full = try cut(.{ .calibration_bps = 10000 }, .{ .knots = &mild9 }, &pool);
    const damped = try cut(.{ .calibration_bps = 3000 }, .{ .knots = &mild9 }, &pool);
    try t.expect(damped.count < full.count);
}

test "expected committed tokens cap at one plus the kept count" {
    // A perfect chain saturates every q; on a flat table the whole chain pays and is kept.
    var pool: [9]Candidate = undefined;
    pool[0] = candidate(0, 0, 100, .root, 10000);
    for (1..9) |i| pool[i] = candidate(@intCast(i), @intCast(i - 1), 300 + @as(u32, @intCast(i)), .solospec, 10000);
    const got = try cut(.{}, .{ .knots = &flat }, &pool);
    try t.expectEqual(9, got.count);
}

test "ancestors enter before their descendants however deep the chain" {
    var pool: [5]Candidate = undefined;
    pool[0] = candidate(0, 0, 100, .root, 10000);
    pool[1] = candidate(30, 20, 60, .mtp, 9000); // the entry point, listed first
    pool[2] = candidate(10, 0, 20, .solospec, 7000);
    pool[3] = candidate(20, 10, 30, .dspark, 6000);
    pool[4] = candidate(40, 30, 70, .solospec, 5000);
    const got = try cut(.{}, .{ .knots = &flat }, &pool);
    try t.expectEqual(5, got.count);
    // The chain arrives in root-first order: positions 1..4 hold tokens 20,30,60,70.
    const tokens = [_]u32{ 20, 30, 60, 70 };
    for (got.nodes[1..5], tokens) |node, token| try t.expectEqual(token, node.token_id);
    for (got.nodes[1..5], 1..) |node, i| try t.expectEqual(i - 1, node.parent_idx);
    _ = try verified(got.nodes[0..got.count]);
}

test "duplicate siblings across drafters alias one node and keep the descendants" {
    var pool: [6]Candidate = undefined;
    pool[0] = candidate(0, 0, 100, .root, 10000);
    pool[1] = candidate(10, 0, 20, .solospec, 9000);
    pool[2] = candidate(11, 0, 20, .mtp, 8500); // same token under the root: an alias
    pool[3] = candidate(12, 10, 30, .dspark, 8000);
    pool[4] = candidate(13, 11, 40, .solospec, 7500); // hangs off the alias's twin
    pool[5] = candidate(14, 0, 50, .mtp, 7000);
    const got = try cut(.{}, .{ .knots = &flat }, &pool);
    var saw_20: u16 = 0;
    for (got.nodes[1..got.count], 1..) |node, i| {
        if (node.token_id == 20) {
            saw_20 += 1;
            try t.expectEqual(@as(u16, 0), node.parent_idx);
            // Both children attach to the single emitted 20.
            for (got.nodes[1..got.count]) |other| {
                if (other.token_id == 30 or other.token_id == 40) try t.expectEqual(i, other.parent_idx);
            }
        }
    }
    try t.expectEqual(1, saw_20);
    _ = try verified(got.nodes[0..got.count]);
}

test "candidate order never changes the cut" {
    const pool = star(500);
    var shuffled = pool;
    std.mem.reverse(Candidate, shuffled[1..]);
    const a = try cut(.{}, .{ .knots = &step9 }, &pool);
    const b = try cut(.{}, .{ .knots = &step9 }, &shuffled);
    try t.expectEqual(a.count, b.count);
    try t.expectEqualSlices(Node, a.nodes[0..a.count], b.nodes[0..b.count]);
}

test "a budget that fills mid-chain keeps the emitted ancestors" {
    var pool: [4]Candidate = undefined;
    pool[0] = candidate(0, 0, 100, .root, 10000);
    pool[1] = candidate(10, 0, 20, .solospec, 9000);
    pool[2] = candidate(20, 10, 30, .solospec, 8000);
    pool[3] = candidate(30, 20, 40, .solospec, 7000);
    // Budget three nodes: the chain's tail cannot fit, the ancestors stay.
    const got = try cut(.{ .max_tree_nodes = 3 }, .{ .knots = &flat }, &pool);
    try t.expectEqual(3, got.count);
    try t.expectEqual(20, got.nodes[1].token_id);
    try t.expectEqual(30, got.nodes[2].token_id);
    try t.expectEqual(1, got.nodes[2].parent_idx);
    _ = try verified(got.nodes[0..got.count]);
}

test "min_branch_score gates entry points but never ancestors" {
    var pool: [4]Candidate = undefined;
    pool[0] = candidate(0, 0, 100, .root, 10000);
    pool[1] = candidate(10, 0, 20, .solospec, 100); // below the gate: an ancestor only
    pool[2] = candidate(20, 10, 30, .solospec, 9000);
    pool[3] = candidate(30, 0, 40, .mtp, 200);
    const got = try cut(.{ .min_branch_score_bps = 1000 }, .{ .knots = &flat }, &pool);
    try t.expectEqual(3, got.count); // root, the ancestor, its strong child
    try t.expectEqual(20, got.nodes[1].token_id);
    try t.expectEqual(30, got.nodes[2].token_id);
}

test "policy table candidates and output capacity all fail closed" {
    var pool: [2]Candidate = undefined;
    pool[0] = candidate(0, 0, 100, .root, 10000);
    pool[1] = candidate(10, 0, 20, .solospec, 9000);
    var out: [4]Node = undefined;
    try t.expectError(error.InvalidPolicy, api.cutToStaircase(.{ .calibration_bps = 10001 }, .{ .knots = &flat }, &pool, &out));
    try t.expectError(error.InvalidPolicy, api.cutToStaircase(.{ .max_tree_nodes = 0 }, .{ .knots = &flat }, &pool, &out));
    try t.expectError(error.InvalidStairTable, api.cutToStaircase(.{}, .{ .knots = &.{} }, &pool, &out));
    try t.expectError(error.OrphanCandidate, api.cutToStaircase(.{}, .{ .knots = &flat }, &.{pool[1]}, &out));
    var tiny: [1]Node = undefined;
    try t.expectError(error.OutputTooSmall, api.cutToStaircase(.{}, .{ .knots = &flat }, &pool, &tiny));
}

test "the cut answer verifies as a tree under the shared spec" {
    const pool = star(9500);
    const got = try cut(.{}, .{ .knots = &step9 }, &pool);
    const tree = try verified(got.nodes[0..got.count]);
    var masks: [64]u64 = undefined;
    try api.buildAncestorMasks(&tree, &masks);
    try t.expectEqual(1, masks[0]);
    for (masks[1..got.count], 1..) |mask, i| try t.expect(mask & (@as(u64, 1) << @as(u6, @intCast(i))) != 0);
}

test "stair boundary: root price widens both fixed costs before addition" {
    const pool = [_]Candidate{
        candidate(0, 0, 100, .root, 10000),
        candidate(1, 0, 200, .mtp, 9000),
    };
    const max = std.math.maxInt(u64);
    const expensive = [_]api.StairKnot{.{ .rows = 1, .nanos = max }};
    for ([_]api.StaircutPolicy{
        .{ .draft_ns = 1 },
        .{ .commit_ns = 1 },
        .{ .draft_ns = max, .commit_ns = max },
    }) |policy| {
        const got = try cut(policy, .{ .knots = &expensive }, &pool);
        try t.expectEqual(2, got.count);
    }
    const exact = [_]api.StairKnot{.{ .rows = 1, .nanos = max - 2 }};
    try t.expectEqual(2, (try cut(.{ .draft_ns = 1, .commit_ns = 1 }, .{ .knots = &exact }, &pool)).count);
}

test "stair boundary: later knot price cannot wrap to favor an expensive tree" {
    const pool = [_]Candidate{
        candidate(0, 0, 100, .root, 10000),
        candidate(1, 0, 200, .mtp, 9000),
    };
    const steps = [_]api.StairKnot{
        .{ .rows = 1, .nanos = 1 },
        .{ .rows = 2, .nanos = std.math.maxInt(u64) },
    };
    for ([_]api.StaircutPolicy{ .{ .draft_ns = 1 }, .{ .commit_ns = 1 } }) |policy| {
        const got = try cut(policy, .{ .knots = &steps }, &pool);
        try t.expectEqual(1, got.count);
    }
}

test "stair boundary: aliases cannot exhaust the candidate shortlist" {
    var pool: [194]Candidate = undefined;
    pool[0] = candidate(0, 0, 100, .root, 10000);
    for (pool[1..193], 1..) |*entry, i| entry.* = candidate(@intCast(i), 0, 200, .mtp, 9000);
    pool[193] = candidate(193, 0, 300, .solospec, 8000);
    const distinct = [_]Candidate{ pool[0], pool[1], pool[193] };
    for ([_]u16{ 3, 64 }) |cap| {
        const policy: api.StaircutPolicy = .{ .max_tree_nodes = cap };
        const want = try cut(policy, .{ .knots = &flat }, &distinct);
        const got = try cut(policy, .{ .knots = &flat }, &pool);
        try t.expectEqual(3, got.count);
        try t.expectEqualDeep(want.nodes[0..want.count], got.nodes[0..got.count]);
        std.mem.reverse(Candidate, &pool);
        const reversed = try cut(policy, .{ .knots = &flat }, &pool);
        try t.expectEqualDeep(got.nodes[0..got.count], reversed.nodes[0..reversed.count]);
        std.mem.reverse(Candidate, &pool);
        _ = try verified(got.nodes[0..got.count]);
    }
}
