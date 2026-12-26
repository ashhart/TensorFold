//! Window rows as chains or trees, the accepted path and tree trimming (Python lane_tree, sanitize_tree).
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Each row's parent row (row 0 is the pending token): a chain when `parents` (drafts' parents) is null.
pub fn rowParents(gpa: Allocator, rows: usize, parents: ?[]const i32) ![]i32 {
    const out = try gpa.alloc(i32, rows);
    for (out, 0..) |*o, r| {
        if (r == 0) {
            o.* = -1;
        } else if (parents) |p| {
            const q = p[r - 1];
            o.* = if (q < 0) 0 else q + 1;
        } else o.* = @intCast(r - 1);
    }
    return out;
}

/// Each row's depth (its distance from row 0); parents must precede their children.
pub fn depths(gpa: Allocator, parents: []const i32) ![]u32 {
    const out = try gpa.alloc(u32, parents.len);
    errdefer gpa.free(out);
    for (parents, 0..) |q, row| {
        if (q < 0) {
            out[row] = 0;
        } else {
            if (q >= @as(i32, @intCast(row))) return error.ParentAfterChild;
            out[row] = out[@intCast(q)] + 1;
        }
    }
    return out;
}

pub fn isChain(parents: []const i32) bool {
    for (parents, 0..) |q, row| if (q != @as(i32, @intCast(row)) - 1) return false;
    return true;
}

/// Rows of the accepted path from row 0: follow the first child (by row) whose token is the target's pick.
pub fn acceptPath(gpa: Allocator, tokens: []const u32, parents: []const i32, picks: []const u32) ![]u32 {
    var path: std.ArrayList(u32) = .empty;
    errdefer path.deinit(gpa);
    try path.append(gpa, 0);
    while (true) {
        const at = path.items[path.items.len - 1];
        const want = picks[at];
        var next: ?u32 = null;
        for (parents, 0..) |q, row| {
            if (q == @as(i32, @intCast(at)) and tokens[row] == want) {
                next = @intCast(row);
                break;
            }
        }
        try path.append(gpa, next orelse break);
    }
    return path.toOwnedSlice(gpa);
}

/// The target's pick at an accepted row's parent: the reply's token, never the draft's proposal.
pub fn targetPick(picks: []const u32, parents: []const i32, row: u32) u32 {
    return picks[@intCast(parents[@intCast(row)])];
}

pub const Tree = struct { tokens: []u32, parents: []i32 };

pub const Chain = struct { tokens: []u32, indices: []usize };

pub const TreeChain = struct { indices: []const usize = &.{}, len: usize = 0 };

pub const PlannedTokens = struct { tokens: []const u32, parents: ?[]const i32 = null, chain: TreeChain = .{} };

/// First-child trunk starting from the pending root (`-1`), keeping each node's original tree index.
pub fn principalChain(gpa: Allocator, tokens: []const u32, parents: []const i32) !Chain {
    const n = @min(tokens.len, parents.len);
    var out_t: std.ArrayList(u32) = .empty;
    errdefer out_t.deinit(gpa);
    var out_i: std.ArrayList(usize) = .empty;
    errdefer out_i.deinit(gpa);
    var expected: i32 = -1;
    for (0..n) |i| {
        if (parents[i] != expected) continue;
        try out_t.append(gpa, tokens[i]);
        try out_i.append(gpa, i);
        expected = @intCast(i);
    }
    return .{ .tokens = try out_t.toOwnedSlice(gpa), .indices = try out_i.toOwnedSlice(gpa) };
}

/// Duplicate host draft tokens, flattening a branching tree to its principal chain when `flatten` is set.
pub fn planTokens(gpa: Allocator, tokens: []const u32, parents: ?[]const i32, flatten: bool) !PlannedTokens {
    const tree_p = if (parents) |ps| if (!isChain(ps)) ps else null else null;
    if (tree_p != null and flatten) {
        const ch = try principalChain(gpa, tokens, tree_p.?);
        return .{ .tokens = ch.tokens, .chain = .{ .indices = ch.indices, .len = tokens.len } };
    }
    return .{
        .tokens = try gpa.dupe(u32, tokens),
        .parents = if (tree_p) |ps| try gpa.dupe(i32, ps) else null,
    };
}

/// Remap per-node tree chances onto the indices selected by `principalChain`.
pub fn gatherChances(gpa: Allocator, raw: []const f64, indices: []const usize) ![]f64 {
    const out = try gpa.alloc(f64, indices.len);
    for (out, indices) |*o, idx| o.* = raw[idx];
    return out;
}

/// The first `budget` nodes, dropping orphaned subtrees and nodes whose parents do not precede them.
pub fn sanitizeTree(gpa: Allocator, tokens: []const u32, parents: []const i32, budget: usize) !Tree {
    const n = @min(budget, @min(tokens.len, parents.len));
    const kept = try gpa.alloc(i32, n);
    defer gpa.free(kept);
    @memset(kept, -1);
    var out_t: std.ArrayList(u32) = .empty;
    errdefer out_t.deinit(gpa);
    var out_p: std.ArrayList(i32) = .empty;
    errdefer out_p.deinit(gpa);
    for (0..n) |i| {
        const q = parents[i];
        if (q >= 0 and (q >= @as(i32, @intCast(i)) or kept[@intCast(q)] < 0)) continue;
        kept[i] = @intCast(out_t.items.len);
        try out_t.append(gpa, tokens[i]);
        try out_p.append(gpa, if (q < 0) -1 else kept[@intCast(q)]);
    }
    return .{ .tokens = try out_t.toOwnedSlice(gpa), .parents = try out_p.toOwnedSlice(gpa) };
}

test "accept path follows matching children" {
    const gpa = std.testing.allocator;
    const parents = [_]i32{ -1, 0, 0, 1 };
    const path = try acceptPath(gpa, &.{ 5, 6, 7, 8 }, &parents, &.{ 7, 9, 9, 9 });
    defer gpa.free(path);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2 }, path);
    const chain = try rowParents(gpa, 3, null);
    defer gpa.free(chain);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1 }, chain);
}

test "accept path keeps root when every draft differs" {
    const gpa = std.testing.allocator;
    const path = try acceptPath(gpa, &.{ 5, 6, 7, 8 }, &.{ -1, 0, 0, 1 }, &.{ 9, 9, 9, 9 });
    defer gpa.free(path);
    try std.testing.expectEqualSlices(u32, &.{0}, path);
}

test "sanitize drops orphans" {
    const gpa = std.testing.allocator;
    const t = try sanitizeTree(gpa, &.{ 1, 2, 3, 4 }, &.{ -1, 0, 5, 2 }, 4);
    defer gpa.free(t.tokens);
    defer gpa.free(t.parents);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, t.tokens);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0 }, t.parents);
}

test "principal chain extracts first-child trunk and remaps chances" {
    const gpa = std.testing.allocator;
    const ch = try principalChain(gpa, &.{ 10, 20, 30, 40, 50, 60 }, &.{ -1, -1, 0, -1, 2, 1 });
    defer gpa.free(ch.tokens);
    defer gpa.free(ch.indices);
    try std.testing.expectEqualSlices(u32, &.{ 10, 30, 50 }, ch.tokens);
    try std.testing.expectEqualSlices(usize, &.{ 0, 2, 4 }, ch.indices);

    const probs = try gatherChances(gpa, &.{ 0.9, 0.4, 0.7, 0.2, 0.5, 0.3 }, ch.indices);
    defer gpa.free(probs);
    try std.testing.expectEqualSlices(f64, &.{ 0.9, 0.7, 0.5 }, probs);

    const empty = try principalChain(gpa, &.{ 10, 20 }, &.{ 0, 1 });
    defer gpa.free(empty.tokens);
    defer gpa.free(empty.indices);
    try std.testing.expectEqual(@as(usize, 0), empty.tokens.len);
}

test {
    _ = @import("accept_formal_test.zig");
}
