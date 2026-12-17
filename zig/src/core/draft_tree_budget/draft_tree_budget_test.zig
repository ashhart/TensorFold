const std = @import("std");
const t = std.testing;
const api = @import("root.zig");
const Node = api.TreeNode;
const Candidate = api.Candidate;

fn node(token: u32, parent: u16, kind: api.DrafterKind, score: u16) Node {
    return .{ .token_id = token, .parent_idx = parent, .drafter_kind = kind, .score_bps = score };
}

fn candidate(id: u16, parent: u16, token: u32, kind: api.DrafterKind, score: u16) Candidate {
    return .{ .id = id, .parent_idx = parent, .token_id = token, .drafter_kind = kind, .score_bps = score };
}

const proposals = [_]Candidate{
    candidate(0, 0, 100, .root, 10000),
    candidate(10, 0, 20, .solospec, 9000),
    candidate(11, 0, 10, .mtp, 9000),
    candidate(12, 0, 20, .dspark, 9000),
    candidate(20, 10, 30, .suffix_ngram, 8000),
    candidate(21, 12, 40, .mtp, 8000),
    candidate(22, 11, 50, .dspark, 9000),
    candidate(30, 21, 60, .solospec, 7000),
};

fn hybrid() !api.VerifiedTree {
    var output: [64]Node = undefined;
    const count = try api.pruneToTree(.{}, &proposals, 64, &output);
    return api.VerifiedTree.init(output[0..count], 64, 16);
}

test "deep chains reach bit 63 with exact self and ancestor masks" {
    var nodes: [64]Node = undefined;
    nodes[0] = node(0, 0, .root, 10000);
    for (nodes[1..], 1..) |*item, i| item.* = node(@intCast(i), @intCast(i - 1), .mtp, 10000);
    const tree = try api.VerifiedTree.init(&nodes, 64, 63);
    var masks: [64]u64 = undefined;
    try api.buildAncestorMasks(&tree, &masks);
    for (masks[0..63], 1..) |mask, bits| try t.expectEqual((@as(u64, 1) << @intCast(bits)) - 1, mask);
    try t.expectEqual(std.math.maxInt(u64), masks[63]);
    var path: [64]u16 = undefined;
    const accepted = try api.resolveAcceptedPath(&tree, std.math.maxInt(u64), &path);
    try t.expectEqual(@as(u16, 64), accepted.path_len);
    try t.expectEqual(@as(u16, 0), accepted.rollback_count);
    for (path, 0..) |index, i| try t.expectEqual(@as(u16, @intCast(i)), index);
    try t.expectError(error.DepthExceeded, api.VerifiedTree.init(&nodes, 64, 16));
}

test "wide fan out masks contain only root and self" {
    var nodes: [64]Node = undefined;
    nodes[0] = node(0, 0, .root, 10000);
    for (nodes[1..], 1..) |*item, i| item.* = node(@intCast(i), 0, .solospec, 10000);
    const tree = try api.VerifiedTree.init(&nodes, 64, 1);
    var masks: [64]u64 = undefined;
    try api.buildAncestorMasks(&tree, &masks);
    try t.expectEqual(@as(u64, 1), masks[0]);
    for (masks[1..], 1..) |mask, i| try t.expectEqual(@as(u64, 1) | (@as(u64, 1) << @intCast(i)), mask);
    var path: [2]u16 = undefined;
    const accepted = try api.resolveAcceptedPath(&tree, std.math.maxInt(u64), &path);
    try t.expectEqualSlices(u16, &.{ 0, 1 }, &path);
    try t.expectEqual(@as(u16, 62), accepted.rollback_count);
}

test "hybrid drafters have exact masks and duplicate parents retain all descendants" {
    const tree = try hybrid();
    try t.expectEqual(@as(u16, 7), tree.len);
    const expected = [_]Node{
        node(100, 0, .root, 10000),   node(10, 0, .mtp, 9000),          node(20, 0, .solospec, 9000),
        node(50, 1, .dspark, 9000),   node(30, 2, .suffix_ngram, 8000), node(40, 2, .mtp, 8000),
        node(60, 5, .solospec, 7000),
    };
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected), std.mem.sliceAsBytes(tree.nodes()));
    var masks: [7]u64 = undefined;
    try api.buildAncestorMasks(&tree, &masks);
    try t.expectEqualSlices(u64, &.{ 1, 3, 5, 11, 21, 37, 101 }, &masks);
    try t.expectEqual(@as(usize, 12), @sizeOf(Node));
}

test "tree limits root identity scores topological order and sibling uniqueness fail closed" {
    var nodes = [_]Node{ node(1, 0, .root, 10000), node(2, 0, .mtp, 10000), node(3, 1, .mtp, 10000) };
    try t.expectError(error.InvalidNodeCount, api.VerifiedTree.init(&.{}, 64, 16));
    try t.expectError(error.InvalidNodeCount, api.VerifiedTree.init(&nodes, 2, 16));
    for ([_]u16{ 0, 65, 65535 }) |limit|
        try t.expectError(error.InvalidLimits, api.VerifiedTree.init(&nodes, limit, 16));
    for ([_]u16{ 0, 64, 65535 }) |depth|
        try t.expectError(error.InvalidLimits, api.VerifiedTree.init(&nodes, 64, depth));
    nodes[0].drafter_kind = .mtp;
    try t.expectError(error.InvalidRoot, api.VerifiedTree.init(&nodes, 64, 16));
    nodes[0].drafter_kind = .root;
    nodes[0].parent_idx = 1;
    try t.expectError(error.InvalidRoot, api.VerifiedTree.init(&nodes, 64, 16));
    nodes[0].parent_idx = 0;
    nodes[1].drafter_kind = .root;
    try t.expectError(error.InvalidRoot, api.VerifiedTree.init(&nodes, 64, 16));
    nodes[1].drafter_kind = .mtp;
    for ([_]u16{ 1, 2, 65535 }) |parent| {
        nodes[1].parent_idx = parent;
        try t.expectError(error.InvalidParent, api.VerifiedTree.init(&nodes, 64, 16));
    }
    nodes[1].parent_idx = 0;
    nodes[1].score_bps = 10001;
    try t.expectError(error.InvalidScore, api.VerifiedTree.init(&nodes, 64, 16));
    nodes[1].score_bps = 10000;
    try t.expectError(error.DepthExceeded, api.VerifiedTree.init(&nodes, 64, 1));
    nodes[2] = nodes[1];
    try t.expectError(error.DuplicateSibling, api.VerifiedTree.init(&nodes, 64, 16));
}

test "tree owns its validated copy and rejects corrupted state before any output write" {
    var input = [_]Node{ node(1, 0, .root, 10000), node(2, 0, .mtp, 9000) };
    var tree = try api.VerifiedTree.init(&input, 64, 16);
    input[1].parent_idx = 1;
    var masks = [_]u64{ 77, 88 };
    try api.buildAncestorMasks(&tree, &masks);
    try t.expectEqualSlices(u64, &.{ 1, 3 }, &masks);
    tree.storage[1].parent_idx = 1;
    try t.expectError(error.InvalidParent, api.buildAncestorMasks(&tree, &masks));
    try t.expectEqualSlices(u64, &.{ 1, 3 }, &masks);
    var path = [_]u16{99};
    try t.expectError(error.InvalidParent, api.resolveAcceptedPath(&tree, 0, &path));
    try t.expectEqual(@as(u16, 99), path[0]);
    tree.len = 65;
    try t.expectError(error.InvalidNodeCount, api.buildAncestorMasks(&tree, &masks));
}

test "accepted path root fallback deepest branch canonical tie and gaps" {
    const tree = try hybrid();
    var path: [7]u16 = undefined;
    const cases = [_]struct { mask: u64, expected: []const u16 }{
        .{ .mask = 0, .expected = &.{0} },
        .{ .mask = 1, .expected = &.{0} },
        .{ .mask = 0b1111111, .expected = &.{ 0, 2, 5, 6 } },
        .{ .mask = 0b0111110, .expected = &.{ 0, 1, 3 } },
        .{ .mask = 0b1100000, .expected = &.{0} },
        .{ .mask = 0b1000100, .expected = &.{ 0, 2 } },
        .{ .mask = 0b0100100, .expected = &.{ 0, 2, 5 } },
    };
    for (cases) |case| {
        const result = try api.resolveAcceptedPath(&tree, case.mask, &path);
        try t.expectEqualSlices(u16, case.expected, path[0..result.path_len]);
        try t.expectEqual(tree.len - result.path_len, result.rollback_count);
    }
}

test "every target mask agrees with an independent root path oracle" {
    const tree = try hybrid();
    var output: [7]u16 = undefined;
    for (0..128) |mask| {
        var best: usize = 0;
        var best_length: usize = 1;
        for (1..tree.len) |i| {
            var cursor = i;
            var length: usize = 1;
            var valid = true;
            while (cursor != 0) {
                if (mask & (@as(usize, 1) << @intCast(cursor)) == 0) valid = false;
                cursor = tree.storage[cursor].parent_idx;
                length += 1;
            }
            if (valid and length > best_length) {
                best = i;
                best_length = length;
            }
        }
        const result = try api.resolveAcceptedPath(&tree, @intCast(mask), &output);
        try t.expectEqual(@as(u16, @intCast(best_length)), result.path_len);
        try t.expectEqual(@as(u16, @intCast(best)), output[result.path_len - 1]);
        for (output[1..result.path_len]) |index|
            try t.expect(mask & (@as(usize, 1) << @intCast(index)) != 0);
    }
}

test "short output buffers and unknown target bits leave caller storage untouched" {
    const tree = try hybrid();
    var masks = [_]u64{77};
    try t.expectError(error.OutputTooSmall, api.buildAncestorMasks(&tree, &masks));
    try t.expectEqual(@as(u64, 77), masks[0]);
    var path = [_]u16{99};
    try t.expectError(error.OutputTooSmall, api.resolveAcceptedPath(&tree, 127, &path));
    try t.expectError(error.OutputTooSmall, api.resolveAcceptedPath(&tree, 0, &.{}));
    try t.expectError(error.InvalidTargetMask, api.resolveAcceptedPath(&tree, 128, &path));
    try t.expectEqual(@as(u16, 99), path[0]);
    var output = [_]Node{node(99, 0, .root, 1)};
    try t.expectError(error.OutputTooSmall, api.pruneToTree(.{}, &proposals, 7, &output));
    try t.expectEqual(@as(u32, 99), output[0].token_id);
}

test "six input permutations give identical node bytes and ancestor masks at every budget" {
    const orders = [_][8]usize{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 }, .{ 7, 6, 5, 4, 3, 2, 1, 0 },
        .{ 2, 3, 4, 5, 6, 7, 0, 1 }, .{ 4, 0, 6, 2, 7, 3, 1, 5 },
        .{ 1, 3, 5, 7, 0, 2, 4, 6 }, .{ 6, 2, 0, 7, 5, 1, 4, 3 },
    };
    for (1..9) |limit| {
        var reference: [64]Node = undefined;
        const count = try api.pruneToTree(.{}, &proposals, @intCast(limit), &reference);
        const tree = try api.VerifiedTree.init(reference[0..count], 64, 16);
        var masks: [64]u64 = undefined;
        try api.buildAncestorMasks(&tree, &masks);
        for (orders) |order| {
            var shuffled: [8]Candidate = undefined;
            for (order, 0..) |index, i| shuffled[i] = proposals[index];
            var output: [64]Node = undefined;
            const got = try api.pruneToTree(.{}, &shuffled, @intCast(limit), &output);
            try t.expectEqual(count, got);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(reference[0..count]), std.mem.sliceAsBytes(output[0..got]));
            const result = try api.VerifiedTree.init(output[0..got], 64, 16);
            var got_masks: [64]u64 = undefined;
            try api.buildAncestorMasks(&result, &got_masks);
            try t.expectEqualSlices(u64, masks[0..count], got_masks[0..got]);
        }
    }
}

test "score threshold drops descendants of excluded parents and root always survives" {
    var output: [64]Node = undefined;
    var policy: api.BudgetPolicy = .{ .min_branch_score_bps = 9000 };
    try t.expectEqual(@as(u16, 4), try api.pruneToTree(policy, &proposals, 64, &output));
    policy.min_branch_score_bps = 10000;
    try t.expectEqual(@as(u16, 1), try api.pruneToTree(policy, &proposals, 64, &output));
    const orphaned_by_score = [_]Candidate{
        candidate(2, 1, 3, .mtp, 10000), candidate(0, 0, 1, .root, 0), candidate(1, 0, 2, .mtp, 1),
    };
    try t.expectEqual(@as(u16, 1), try api.pruneToTree(policy, &orphaned_by_score, 64, &output));
    try t.expectEqual(@as(u16, 1), try api.pruneToTree(.{}, &proposals, 1, &output));
}

test "candidate errors are rejected even when they would have been pruned" {
    var output = [_]Node{node(99, 0, .root, 1)};
    var bad = proposals;
    try t.expectError(error.InvalidCandidates, api.pruneToTree(.{}, &.{}, 1, &output));
    bad[7].parent_idx = 999;
    try t.expectError(error.OrphanCandidate, api.pruneToTree(.{}, &bad, 1, &output));
    bad = proposals;
    bad[7].parent_idx = bad[7].id;
    try t.expectError(error.CyclicCandidates, api.pruneToTree(.{}, &bad, 1, &output));
    bad[5].parent_idx = bad[7].id;
    bad[7].parent_idx = bad[5].id;
    try t.expectError(error.CyclicCandidates, api.pruneToTree(.{}, &bad, 1, &output));
    bad = proposals;
    bad[7].id = bad[6].id;
    try t.expectError(error.DuplicateCandidateId, api.pruneToTree(.{}, &bad, 1, &output));
    bad = proposals;
    bad[0].drafter_kind = .solospec;
    try t.expectError(error.InvalidCandidates, api.pruneToTree(.{}, &bad, 1, &output));
    bad = proposals;
    bad[0].parent_idx = 11;
    try t.expectError(error.InvalidCandidates, api.pruneToTree(.{}, &bad, 1, &output));
    bad = proposals;
    bad[7].drafter_kind = .root;
    try t.expectError(error.InvalidCandidates, api.pruneToTree(.{}, &bad, 1, &output));
    bad = proposals;
    bad[7].score_bps = 10001;
    try t.expectError(error.InvalidCandidates, api.pruneToTree(.{}, &bad, 1, &output));
    try t.expectError(error.DepthExceeded, api.pruneToTree(.{ .max_depth = 2 }, &proposals, 1, &output));
    try t.expectEqual(@as(u32, 99), output[0].token_id);
}

test "candidate pools can exceed the mask capacity while output stays bounded and canonical" {
    var input: [81]Candidate = undefined;
    input[0] = candidate(0, 0, 1000, .root, 0);
    for (input[1..], 1..) |*item, i| item.* = candidate(@intCast(i), 0, @intCast(81 - i), .mtp, 10000);
    var output: [64]Node = undefined;
    const count = try api.pruneToTree(.{}, &input, 64, &output);
    try t.expectEqual(@as(u16, 64), count);
    for (output[1..], 1..) |item, i| try t.expectEqual(@as(u32, @intCast(i)), item.token_id);
    const tree = try api.VerifiedTree.init(&output, 64, 16);
    var masks: [64]u64 = undefined;
    try api.buildAncestorMasks(&tree, &masks);
    try t.expectEqual(@as(u64, 1) | (@as(u64, 1) << 63), masks[63]);
    var excessive: [65]Node = undefined;
    @memcpy(excessive[0..64], &output);
    excessive[64] = node(100, 0, .mtp, 10000);
    try t.expectError(error.InvalidNodeCount, api.VerifiedTree.init(&excessive, 64, 16));
}

test "depth sixteen boundary and duplicate sibling score dominance preserve connectivity" {
    var chain: [18]Candidate = undefined;
    chain[0] = candidate(0, 0, 100, .root, 10000);
    for (chain[1..], 1..) |*item, i| item.* = candidate(@intCast(i), @intCast(i - 1), @intCast(i), .mtp, 10000);
    var output: [64]Node = undefined;
    try t.expectEqual(@as(u16, 17), try api.pruneToTree(.{}, chain[0..17], 64, &output));
    const tree = try api.VerifiedTree.init(output[0..17], 64, 16);
    var masks: [17]u64 = undefined;
    try api.buildAncestorMasks(&tree, &masks);
    try t.expectEqual(@as(u64, 131071), masks[16]);
    try t.expectError(error.DepthExceeded, api.pruneToTree(.{}, &chain, 1, &output));
    const duplicate = [_]Candidate{
        candidate(0, 0, 100, .root, 0),       candidate(1, 0, 1, .mtp, 1),
        candidate(2, 0, 1, .solospec, 10000), candidate(3, 1, 2, .suffix_ngram, 10000),
    };
    try t.expectEqual(@as(u16, 3), try api.pruneToTree(.{ .min_branch_score_bps = 9000 }, &duplicate, 64, &output));
    try t.expectEqual(api.DrafterKind.solospec, output[1].drafter_kind);
    try t.expectEqual(@as(u16, 10000), output[1].score_bps);
    try t.expectEqual(@as(u16, 1), output[2].parent_idx);
    try t.expectEqual(@as(u16, 1), try api.pruneToTree(.{ .max_tree_nodes = 1 }, &duplicate, 1, &output));
}

test "all policy boundaries stream counts and aggregate root capacity fail closed" {
    const invalid = [_]api.BudgetPolicy{
        .{ .max_tree_nodes = 0 },          .{ .max_tree_nodes = 65 },          .{ .max_depth = 0 },                .{ .max_depth = 17 },
        .{ .max_batch_verify_tokens = 0 }, .{ .min_branch_score_bps = 10001 }, .{ .backoff_reject_threshold = 0 },
    };
    var output: [64]Node = undefined;
    for (invalid) |policy| {
        try t.expectError(error.InvalidPolicy, policy.validate());
        try t.expectError(error.InvalidPolicy, api.allocateStreamBudget(policy, 1, &.{}));
        try t.expectError(error.InvalidPolicy, api.pruneToTree(policy, &proposals, 1, &output));
    }
    for ([_]u16{ 0, 65, 65535 }) |streams|
        try t.expectError(error.InvalidStreamCount, api.allocateStreamBudget(.{}, streams, &.{}));
    try t.expectError(error.InsufficientBatchBudget, api.allocateStreamBudget(.{ .max_batch_verify_tokens = 3 }, 4, &.{}));
    for ([_]u16{ 0, 65 }) |limit|
        try t.expectError(error.InvalidStreamBudget, api.pruneToTree(.{}, &proposals, limit, &output));
    try t.expectError(error.InvalidStreamBudget, api.pruneToTree(.{ .max_batch_verify_tokens = 2 }, &proposals, 3, &output));
    try (api.BudgetPolicy{ .max_tree_nodes = 1, .max_depth = 1, .min_branch_score_bps = 10000 }).validate();
}

test "integer concurrency budget is monotone capacity safe and acceptance adaptive" {
    const stats = [_]api.DrafterStats{try api.DrafterStats.init(10000, 2500)};
    const widths = [_]u16{ 1, 4, 16, 64 };
    const expected = [_]u16{ 64, 16, 4, 1 };
    for (widths, expected) |width, want| try t.expectEqual(want, try api.allocateStreamBudget(.{}, width, &stats));
    var previous: u16 = 64;
    for (1..65) |width| {
        const budget = try api.allocateStreamBudget(.{}, @intCast(width), &stats);
        try t.expect(budget <= previous);
        try t.expect(@as(usize, budget) * width <= 64);
        previous = budget;
    }
    const half = [_]api.DrafterStats{try api.DrafterStats.init(5000, 2500)};
    try t.expectEqual(@as(u16, 32), try api.allocateStreamBudget(.{}, 1, &half));
    try t.expectEqual(@as(u16, 1), try api.allocateStreamBudget(.{}, 1, &.{}));
    try t.expectEqual(@as(u16, 64), try api.allocateStreamBudget(.{ .max_batch_verify_tokens = std.math.maxInt(u32) }, 64, &stats));
}

test "EMA integer rounding reject backoff and acceptance recovery" {
    var stats = [_]api.DrafterStats{ try api.DrafterStats.init(10000, 2500), try api.DrafterStats.init(10000, 10000) };
    try stats[0].recordOutcome(3, 1);
    try t.expectEqual(@as(u16, 8333), stats[0].ema_accept_bps);
    for (0..3) |_| for (&stats) |*item| try item.recordOutcome(4, 0);
    for (stats) |item| try t.expect(item.shouldBackoff(3));
    try t.expectEqual(@as(u16, 1), try api.allocateStreamBudget(.{}, 1, &stats));
    try stats[1].recordOutcome(10, 10);
    try t.expect(!stats[1].shouldBackoff(3));
    try t.expectEqual(@as(u16, 64), try api.allocateStreamBudget(.{}, 1, &stats));
    try t.expectEqual(@as(u64, 22), stats[1].total_proposed);
    try t.expectEqual(@as(u64, 10), stats[1].total_accepted);
    const before = stats[1];
    try stats[1].recordOutcome(0, 0);
    try t.expectEqualDeep(before, stats[1]);
}

test "EMA full width ratios saturation and atomic overflow" {
    var stats = try api.DrafterStats.init(0, 10000);
    try stats.recordOutcome(std.math.maxInt(u64), std.math.maxInt(u64) - 1);
    try t.expectEqual(@as(u16, 9999), stats.ema_accept_bps);
    const before = stats;
    try t.expectError(error.CounterOverflow, stats.recordOutcome(1, 1));
    try t.expectEqualDeep(before, stats);
    try t.expectError(error.InvalidOutcome, stats.recordOutcome(0, 1));
    try t.expectEqualDeep(before, stats);
    stats = try api.DrafterStats.init(1234, 0);
    stats.consecutive_rejects = 65535;
    try stats.recordOutcome(1, 0);
    try t.expectEqual(@as(u16, 65535), stats.consecutive_rejects);
    try t.expectEqual(@as(u16, 1234), stats.ema_accept_bps);
    try stats.recordOutcome(1, 1);
    try t.expectEqual(@as(u16, 0), stats.consecutive_rejects);
    try t.expectError(error.InvalidStats, api.DrafterStats.init(10001, 1));
    try t.expectError(error.InvalidStats, api.DrafterStats.init(1, 10001));
    stats.total_accepted = stats.total_proposed + 1;
    try t.expectError(error.InvalidStats, stats.recordOutcome(1, 0));
    try t.expectError(error.InvalidStats, api.allocateStreamBudget(.{}, 1, &.{stats}));
}

fn allocationTrial(allocator: std.mem.Allocator) !void {
    const output = try allocator.alloc(Node, 64);
    defer allocator.free(output);
    const masks = try allocator.alloc(u64, 64);
    defer allocator.free(masks);
    const path = try allocator.alloc(u16, 64);
    defer allocator.free(path);
    for (0..8) |_| {
        var stats = [_]api.DrafterStats{try api.DrafterStats.init(10000, 5000)};
        const limit = try api.allocateStreamBudget(.{}, 4, &stats);
        const count = try api.pruneToTree(.{}, &proposals, limit, output);
        const tree = try api.VerifiedTree.init(output[0..count], 64, 16);
        try api.buildAncestorMasks(&tree, masks);
        const result = try api.resolveAcceptedPath(&tree, 127, path);
        try stats[0].recordOutcome(count - 1, result.path_len - 1);
    }
}

test "all caller allocation failures unwind without leaks in every optimization mode" {
    try t.checkAllAllocationFailures(t.allocator, allocationTrial, .{});
}
