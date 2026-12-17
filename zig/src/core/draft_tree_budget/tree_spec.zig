const std = @import("std");

pub const MAX_TREE_NODES = 64;
pub const DrafterKind = enum(u32) { root, solospec, mtp, dspark, suffix_ngram };

// The explicit layout has no padding, so equal fields also give equal output bytes.
pub const TreeNode = extern struct {
    token_id: u32,
    parent_idx: u16,
    score_bps: u16,
    drafter_kind: DrafterKind,
};

pub const TreeError = error{
    InvalidLimits,
    InvalidNodeCount,
    InvalidRoot,
    InvalidParent,
    InvalidScore,
    DepthExceeded,
    DuplicateSibling,
    OutputTooSmall,
    InvalidTargetMask,
};

pub const VerifiedTree = struct {
    storage: [MAX_TREE_NODES]TreeNode,
    len: u16,
    max_depth: u16,

    // Root depth is zero; ownership of the copy prevents later changes to the input slice.
    pub fn init(input: []const TreeNode, max_nodes: u16, max_depth: u16) TreeError!VerifiedTree {
        try validate(input, max_nodes, max_depth);
        var tree: VerifiedTree = .{
            .storage = std.mem.zeroes([MAX_TREE_NODES]TreeNode),
            .len = @intCast(input.len),
            .max_depth = max_depth,
        };
        @memcpy(tree.storage[0..input.len], input);
        return tree;
    }

    pub fn nodes(self: *const VerifiedTree) []const TreeNode {
        return self.storage[0..self.len];
    }

    fn check(self: *const VerifiedTree) TreeError!void {
        if (self.len == 0 or self.len > MAX_TREE_NODES) return error.InvalidNodeCount;
        try validate(self.nodes(), MAX_TREE_NODES, self.max_depth);
    }
};

fn validate(nodes: []const TreeNode, max_nodes: u16, max_depth: u16) TreeError!void {
    if (max_nodes == 0 or max_nodes > MAX_TREE_NODES or max_depth == 0 or max_depth >= MAX_TREE_NODES)
        return error.InvalidLimits;
    if (nodes.len == 0 or nodes.len > max_nodes) return error.InvalidNodeCount;
    if (nodes[0].drafter_kind != .root or nodes[0].parent_idx != 0) return error.InvalidRoot;
    var depths: [MAX_TREE_NODES]u16 = @splat(0);
    for (nodes, 0..) |node, i| {
        if (node.score_bps > 10000) return error.InvalidScore;
        if (i == 0) continue;
        if (node.drafter_kind == .root) return error.InvalidRoot;
        if (node.parent_idx >= i) return error.InvalidParent;
        depths[i] = depths[node.parent_idx] + 1;
        if (depths[i] > max_depth) return error.DepthExceeded;
        for (nodes[1..i]) |previous| {
            if (node.parent_idx == previous.parent_idx and node.token_id == previous.token_id)
                return error.DuplicateSibling;
        }
    }
}

pub fn buildAncestorMasks(tree: *const VerifiedTree, out_masks: []u64) TreeError!void {
    try tree.check();
    if (out_masks.len < tree.len) return error.OutputTooSmall;
    for (tree.nodes(), 0..) |node, i| {
        const bit = @as(u64, 1) << @as(u6, @intCast(i));
        out_masks[i] = if (i == 0) bit else out_masks[node.parent_idx] | bit;
    }
}

pub const AcceptedPath = struct {
    path_len: u16,
    rollback_count: u16,
};

// Node zero is an already committed anchor, never a newly accepted speculative token.
pub fn resolveAcceptedPath(
    tree: *const VerifiedTree,
    target_matches: u64,
    out_indices: []u16,
) TreeError!AcceptedPath {
    try tree.check();
    if (tree.len < 64 and target_matches >> @as(u6, @intCast(tree.len)) != 0)
        return error.InvalidTargetMask;
    var valid: [MAX_TREE_NODES]bool = @splat(false);
    var depths: [MAX_TREE_NODES]u16 = @splat(0);
    valid[0] = true;
    var best: u16 = 0;
    for (tree.nodes()[1..], 1..) |node, i| {
        depths[i] = depths[node.parent_idx] + 1;
        valid[i] = valid[node.parent_idx] and (target_matches & (@as(u64, 1) << @intCast(i)) != 0);
        if (valid[i] and depths[i] > depths[best]) best = @intCast(i);
    }
    const count = depths[best] + 1;
    if (out_indices.len < count) return error.OutputTooSmall;
    var cursor = best;
    var remaining = count;
    while (remaining != 0) {
        remaining -= 1;
        out_indices[remaining] = cursor;
        cursor = tree.storage[cursor].parent_idx;
    }
    return .{ .path_len = count, .rollback_count = tree.len - count };
}
