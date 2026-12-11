//! A drafter chain with one runner-up leaf per depth; target verification owns every accepted token.
const std = @import("std");
const accept = @import("accept.zig");

/// Draft parents exclude the pending row, as in Backend.tree; the caller owns both returned slices.
pub fn plan(a: std.mem.Allocator, chain: []const u32, second: []const u32, budget: usize) !accept.Tree {
    if (chain.len != second.len) return error.CombRowCount;
    const spine = @min(chain.len, budget);
    if (spine > std.math.maxInt(i32)) return error.CombTooLarge;
    var leaves: usize = 0;
    for (chain[0..spine], second[0..spine]) |first, other| {
        if (first != other and leaves < budget - spine) leaves += 1;
    }
    const count = try std.math.add(usize, spine, leaves);
    if (count > std.math.maxInt(i32)) return error.CombTooLarge;
    const tokens = try a.alloc(u32, count);
    errdefer a.free(tokens);
    const parents = try a.alloc(i32, count);
    @memcpy(tokens[0..spine], chain[0..spine]);
    for (parents[0..spine], 0..) |*p, depth| p.* = @as(i32, @intCast(depth)) - 1;
    var at = spine;
    for (chain[0..spine], second[0..spine], 0..) |first, other, depth| {
        if (at == count) break;
        if (first == other) continue;
        tokens[at] = other;
        parents[at] = @as(i32, @intCast(depth)) - 1;
        at += 1;
    }
    return .{ .tokens = tokens, .parents = parents };
}

test "comb: the full spine precedes runner-up leaves with the same context" {
    const a = std.testing.allocator;
    const tree = try plan(a, &.{ 10, 20, 30 }, &.{ 11, 21, 31 }, 6);
    defer a.free(tree.tokens);
    defer a.free(tree.parents);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30, 11, 21, 31 }, tree.tokens);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, -1, 0, 1 }, tree.parents);
    for (tree.parents, 0..) |p, row| try std.testing.expect(p < @as(i32, @intCast(row)));
}

test "comb: every budget keeps a parent-closed spine and never repeats a sibling" {
    const a = std.testing.allocator;
    for (0..9) |budget| {
        const tree = try plan(a, &.{ 10, 20, 30 }, &.{ 10, 21, 31 }, budget);
        defer a.free(tree.tokens);
        defer a.free(tree.parents);
        try std.testing.expectEqual(@min(budget, 5), tree.tokens.len);
        const spine = @min(budget, 3);
        try std.testing.expectEqualSlices(u32, (&[_]u32{ 10, 20, 30 })[0..spine], tree.tokens[0..spine]);
        const clean = try accept.sanitizeTree(a, tree.tokens, tree.parents, budget);
        defer a.free(clean.tokens);
        defer a.free(clean.parents);
        try std.testing.expectEqualSlices(u32, tree.tokens, clean.tokens);
        try std.testing.expectEqualSlices(i32, tree.parents, clean.parents);
    }
    try std.testing.expectError(error.CombRowCount, plan(a, &.{1}, &.{}, 0));
    const empty = try plan(a, &.{}, &.{}, 100);
    defer a.free(empty.tokens);
    defer a.free(empty.parents);
    try std.testing.expectEqual(@as(usize, 0), empty.tokens.len);
}

fn allocationCase(a: std.mem.Allocator) !void {
    const tree = try plan(a, &.{ 1, 2, 3 }, &.{ 4, 5, 6 }, 6);
    defer a.free(tree.tokens);
    defer a.free(tree.parents);
}

test "comb: both output allocations unwind on failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, allocationCase, .{});
}

test {
    _ = @import("comb_test.zig");
}
