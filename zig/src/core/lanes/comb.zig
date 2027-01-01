//! A drafter chain with runner-up leaves and per-stream rate pricing; target verification owns every accepted token.
const std = @import("std");
const accept = @import("accept.zig");
pub const accept_tree = accept.Tree;
const Cost = @import("config.zig").Cost;

/// Result of comb row pricing: spine depth, leaf count, chosen leaf depths (bit d => depth d), and expected tok/ms.
pub const Priced = struct {
    spine: usize = 0,
    leaves: usize = 0,
    leaf_mask: u64 = 0,
    expected_tokens: f64 = 1.0,
    tok_per_ms: f64 = 0.0,
};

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

/// Prices spine length vs runner-up leaves from per-depth acceptance rates; ties prefer chain-only (0 leaves).
pub fn price(
    chain: []const u32,
    second: []const u32,
    chain_rates: []const f64,
    leaf_rates: []const f64,
    budget: usize,
    costs: []const Cost,
    draft_ms: f64,
) !Priced {
    if (chain.len != second.len or chain.len != chain_rates.len or chain.len != leaf_rates.len)
        return error.CombRowCount;
    const max_d = @min(chain.len, @min(budget, 64));
    var surv: [65]f64 = undefined;
    var gain: [64]f64 = undefined;
    surv[0] = 1.0;
    for (0..max_d) |d| {
        const p1 = clamp01(chain_rates[d]);
        const p2 = @min(clamp01(leaf_rates[d]), 1.0 - p1);
        gain[d] = if (chain[d] != second[d]) surv[d] * p2 else 0.0;
        surv[d + 1] = surv[d] * p1;
    }
    const base_ms = windowMs(costs, 1) + @max(0.0, draft_ms);
    var best: Priced = .{ .spine = 0, .leaves = 0, .leaf_mask = 0, .expected_tokens = 1.0, .tok_per_ms = if (base_ms > 0.0) 1.0 / base_ms else 0.0 };
    for (1..max_d + 1) |spine| {
        var spine_exp: f64 = 1.0;
        for (1..spine + 1) |k| spine_exp += surv[k];
        var order: [64]usize = undefined;
        var avail: usize = 0;
        for (0..spine) |d| {
            if (chain[d] != second[d] and gain[d] > 0.0) {
                order[avail] = d;
                avail += 1;
            }
        }
        // Sort candidate leaf depths by expected gain descending, breaking ties by shallower depth.
        for (0..avail) |i| {
            var best_j = i;
            for (i + 1..avail) |j| {
                const ga = gain[order[j]];
                const gb = gain[order[best_j]];
                if (ga > gb or (ga == gb and order[j] < order[best_j])) best_j = j;
            }
            std.mem.swap(usize, &order[i], &order[best_j]);
        }
        const max_leaves = @min(avail, budget - spine);
        var leaf_exp: f64 = 0.0;
        var mask: u64 = 0;
        for (0..max_leaves + 1) |leaves| {
            if (leaves > 0) {
                const d = order[leaves - 1];
                leaf_exp += gain[d];
                mask |= @as(u64, 1) << @intCast(d);
            }
            const total_rows = 1 + spine + leaves;
            const ms = windowMs(costs, total_rows) + @max(0.0, draft_ms);
            if (!(ms > 0.0)) continue;
            const exp_tok = spine_exp + leaf_exp;
            const rate = exp_tok / ms;
            const better = rate > best.tok_per_ms or (rate == best.tok_per_ms and leaves == 0 and best.leaves > 0);
            if (better) {
                best = .{ .spine = spine, .leaves = leaves, .leaf_mask = mask, .expected_tokens = exp_tok, .tok_per_ms = rate };
            }
        }
    }
    return best;
}

/// Builds the parent-closed comb tree chosen by `price`; leaves==0 yields an exact chain identical to chain-only runs.
pub fn planPriced(
    a: std.mem.Allocator,
    chain: []const u32,
    second: []const u32,
    chain_rates: []const f64,
    leaf_rates: []const f64,
    budget: usize,
    costs: []const Cost,
    draft_ms: f64,
) !accept.Tree {
    const p = try price(chain, second, chain_rates, leaf_rates, budget, costs, draft_ms);
    const count = try std.math.add(usize, p.spine, p.leaves);
    if (count > std.math.maxInt(i32)) return error.CombTooLarge;
    const tokens = try a.alloc(u32, count);
    errdefer a.free(tokens);
    const parents = try a.alloc(i32, count);
    @memcpy(tokens[0..p.spine], chain[0..p.spine]);
    for (parents[0..p.spine], 0..) |*par, depth| par.* = @as(i32, @intCast(depth)) - 1;
    var at = p.spine;
    for (0..p.spine) |depth| {
        if ((p.leaf_mask & (@as(u64, 1) << @intCast(depth))) == 0) continue;
        tokens[at] = second[depth];
        parents[at] = @as(i32, @intCast(depth)) - 1;
        at += 1;
    }
    std.debug.assert(at == count);
    return .{ .tokens = tokens, .parents = parents };
}

fn clamp01(x: f64) f64 {
    if (!std.math.isFinite(x) or x <= 0.0) return 0.0;
    return if (x >= 1.0) 1.0 else x;
}

fn windowMs(costs: []const Cost, width: usize) f64 {
    if (costs.len == 0) return @floatFromInt(width);
    var lo: ?Cost = null;
    var hi: ?Cost = null;
    for (costs) |c| {
        if (c.width == width) return c.ms;
        if (c.width < width and (lo == null or c.width > lo.?.width)) lo = c;
        if (c.width > width and (hi == null or c.width < hi.?.width)) hi = c;
    }
    if (lo != null and hi != null) {
        const span: f64 = @floatFromInt(hi.?.width - lo.?.width);
        const off: f64 = @floatFromInt(width - lo.?.width);
        return lo.?.ms + (hi.?.ms - lo.?.ms) * (off / span);
    }
    if (lo) |c| return c.ms * (@as(f64, @floatFromInt(width)) / @as(f64, @floatFromInt(@max(c.width, 1))));
    return hi.?.ms;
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
