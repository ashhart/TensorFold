const std = @import("std");
const spec = @import("tree_spec.zig");
const TreeNode = spec.TreeNode;

pub const BudgetError = error{
    InvalidPolicy,
    InvalidStats,
    InvalidOutcome,
    CounterOverflow,
    InvalidStreamCount,
    InsufficientBatchBudget,
    InvalidStreamBudget,
    InvalidCandidates,
    OrphanCandidate,
    CyclicCandidates,
    DepthExceeded,
    DuplicateCandidateId,
    OutputTooSmall,
};

pub const DrafterStats = struct {
    ema_accept_bps: u16,
    ema_alpha_bps: u16,
    consecutive_rejects: u16 = 0,
    total_proposed: u64 = 0,
    total_accepted: u64 = 0,

    pub fn init(initial_accept_bps: u16, alpha_bps: u16) BudgetError!DrafterStats {
        const result: DrafterStats = .{ .ema_accept_bps = initial_accept_bps, .ema_alpha_bps = alpha_bps };
        try result.validate();
        return result;
    }

    pub fn validate(self: DrafterStats) BudgetError!void {
        if (self.ema_accept_bps > 10000 or self.ema_alpha_bps > 10000 or
            self.total_accepted > self.total_proposed) return error.InvalidStats;
    }

    // Zero proposals are a no-op; overflow leaves the entire statistics record unchanged.
    pub fn recordOutcome(self: *DrafterStats, proposed: u64, accepted: u64) BudgetError!void {
        try self.validate();
        if (accepted > proposed) return error.InvalidOutcome;
        if (proposed == 0) return;
        const proposed_sum = @addWithOverflow(self.total_proposed, proposed);
        const accepted_sum = @addWithOverflow(self.total_accepted, accepted);
        if (proposed_sum[1] != 0 or accepted_sum[1] != 0) return error.CounterOverflow;
        const sample: u32 = @intCast(@as(u128, accepted) * 10000 / proposed);
        const alpha: u32 = self.ema_alpha_bps;
        self.ema_accept_bps = @intCast((@as(u32, self.ema_accept_bps) * (10000 - alpha) + sample * alpha) / 10000);
        self.consecutive_rejects = if (accepted == 0) self.consecutive_rejects +| 1 else 0;
        self.total_proposed = proposed_sum[0];
        self.total_accepted = accepted_sum[0];
    }

    pub fn shouldBackoff(self: DrafterStats, max_consecutive_rejects: u16) bool {
        return self.consecutive_rejects >= max_consecutive_rejects;
    }
};

pub const BudgetPolicy = struct {
    max_tree_nodes: u16 = 64,
    max_depth: u16 = 16,
    max_batch_verify_tokens: u32 = 64,
    min_branch_score_bps: u16 = 0,
    backoff_reject_threshold: u16 = 3,

    pub fn validate(self: BudgetPolicy) BudgetError!void {
        if (self.max_tree_nodes == 0 or self.max_tree_nodes > spec.MAX_TREE_NODES or
            self.max_depth == 0 or self.max_depth > 16 or self.max_batch_verify_tokens == 0 or
            self.min_branch_score_bps > 10000 or self.backoff_reject_threshold == 0)
            return error.InvalidPolicy;
    }
};

pub fn allocateStreamBudget(policy: BudgetPolicy, active_streams: u16, stats: []const DrafterStats) BudgetError!u16 {
    try policy.validate();
    if (active_streams == 0 or active_streams > 64) return error.InvalidStreamCount;
    const share = policy.max_batch_verify_tokens / active_streams;
    if (share == 0) return error.InsufficientBatchBudget;
    var best_acceptance: u32 = 0;
    for (stats) |drafter| {
        try drafter.validate();
        if (!drafter.shouldBackoff(policy.backoff_reject_threshold))
            best_acceptance = @max(best_acceptance, drafter.ema_accept_bps);
    }
    const useful = 1 + (@as(u32, policy.max_tree_nodes) - 1) * best_acceptance / 10000;
    return @intCast(@min(share, useful));
}

// IDs stay fixed across permutations; parent_idx names an ID, not a position in the input slice.
pub const Candidate = struct {
    id: u16,
    parent_idx: u16,
    token_id: u32,
    drafter_kind: spec.DrafterKind,
    score_bps: u16,
};

/// `id`'s slot when the input fills the id space, doubling as the empty marker.
const no_index: u16 = std.math.maxInt(u16);

/// `id`'s position in `candidates`, via the built index when there is one, else a scan.
fn findIn(indexed: ?[]const u16, candidates: []const Candidate, id: u16) ?usize {
    if (indexed) |by_id| {
        if (id >= by_id.len or by_id[id] == no_index) return null;
        return by_id[id];
    }
    for (candidates, 0..) |candidate, i| if (candidate.id == id) return i;
    return null;
}

fn find(indexed: ?[]const u16, candidates: []const Candidate, id: u16) BudgetError!Candidate {
    const i = findIn(indexed, candidates, id) orelse return error.OrphanCandidate;
    return candidates[i];
}

fn depthOf(indexed: ?[]const u16, candidates: []const Candidate, candidate: Candidate, max_depth: u16) BudgetError!u16 {
    var visited: [17]u16 = undefined;
    var depth: u16 = 0;
    var cursor = candidate;
    while (cursor.id != 0) {
        for (visited[0..depth]) |id| if (cursor.id == id) return error.CyclicCandidates;
        if (depth > max_depth) return error.DepthExceeded;
        visited[depth] = cursor.id;
        depth += 1;
        cursor = try find(indexed, candidates, cursor.parent_idx);
    }
    if (depth > max_depth) return error.DepthExceeded;
    return depth;
}

/// `id -> first position` over `0..=max_id`, or null when `no_index` would collide with a real index.
fn indexCandidates(by_id: *[65536]u16, candidates: []const Candidate) ?[]const u16 {
    if (candidates.len > no_index) return null;
    var max_id: u16 = 0;
    for (candidates) |c| max_id = @max(max_id, c.id);
    const m = by_id[0 .. @as(usize, max_id) + 1];
    @memset(m, no_index);
    for (candidates, 0..) |c, i| {
        if (m[c.id] == no_index) m[c.id] = @intCast(i);
    }
    return m;
}

fn validateCandidates(indexed: ?[]const u16, policy: BudgetPolicy, candidates: []const Candidate) BudgetError!Candidate {
    if (candidates.len == 0) return error.InvalidCandidates;
    const root = try find(indexed, candidates, 0);
    if (root.parent_idx != 0 or root.drafter_kind != .root) return error.InvalidCandidates;
    for (candidates, 0..) |candidate, i| {
        if (candidate.score_bps > 10000 or (candidate.id != 0 and candidate.drafter_kind == .root))
            return error.InvalidCandidates;
        if ((findIn(indexed, candidates, candidate.id) orelse unreachable) != i) return error.DuplicateCandidateId;
        _ = try depthOf(indexed, candidates, candidate, policy.max_depth);
    }
    return root;
}

// Following token paths merges duplicate parents and preserves descendants from every drafter.
fn parentInOutput(indexed: ?[]const u16, candidates: []const Candidate, candidate: Candidate, nodes: []const TreeNode) ?u16 {
    var tokens: [16]u32 = undefined;
    var count: usize = 0;
    var cursor = find(indexed, candidates, candidate.parent_idx) catch unreachable;
    while (cursor.id != 0) {
        tokens[count] = cursor.token_id;
        count += 1;
        cursor = find(indexed, candidates, cursor.parent_idx) catch unreachable;
    }
    var parent: u16 = 0;
    while (count != 0) {
        count -= 1;
        var found: ?u16 = null;
        for (nodes[1..], 1..) |node, i| {
            if (node.parent_idx == parent and node.token_id == tokens[count]) {
                found = @intCast(i);
                break;
            }
        }
        parent = found orelse return null;
    }
    return parent;
}

const Ranked = struct {
    candidate: Candidate,
    parent: u16,
    depth: u16,

    fn before(a: Ranked, b: Ranked) bool {
        if (a.depth != b.depth) return a.depth < b.depth;
        if (a.candidate.score_bps != b.candidate.score_bps) return a.candidate.score_bps > b.candidate.score_bps;
        if (a.parent != b.parent) return a.parent < b.parent;
        if (a.candidate.token_id != b.candidate.token_id) return a.candidate.token_id < b.candidate.token_id;
        return @backingInt(a.candidate.drafter_kind) < @backingInt(b.candidate.drafter_kind);
    }
};

fn toNode(candidate: Candidate, parent: u16) TreeNode {
    return .{
        .token_id = candidate.token_id,
        .parent_idx = parent,
        .drafter_kind = candidate.drafter_kind,
        .score_bps = candidate.score_bps,
    };
}

// Greedy breadth-first priority is canonical, with higher scores first within each depth.
pub fn pruneToTree(
    policy: BudgetPolicy,
    candidates: []const Candidate,
    stream_budget: u16,
    out_nodes: []TreeNode,
) BudgetError!u16 {
    try policy.validate();
    if (stream_budget == 0 or stream_budget > policy.max_tree_nodes or stream_budget > policy.max_batch_verify_tokens)
        return error.InvalidStreamBudget;
    // One `id -> position` pass: parent walks would otherwise re-scan `candidates` per hop — O(N^2 * depth).
    var by_id: [65536]u16 = undefined;
    const indexed = indexCandidates(&by_id, candidates);
    const root = try validateCandidates(indexed, policy, candidates);
    var selected: [spec.MAX_TREE_NODES]TreeNode = undefined;
    selected[0] = toNode(root, 0);
    var count: u16 = 1;
    while (count < stream_budget) {
        var best: ?Ranked = null;
        for (candidates) |candidate| {
            if (candidate.id == 0 or candidate.score_bps < policy.min_branch_score_bps) continue;
            const parent = parentInOutput(indexed, candidates, candidate, selected[0..count]) orelse continue;
            var duplicate = false;
            for (selected[1..count]) |node| {
                if (node.parent_idx == parent and node.token_id == candidate.token_id) duplicate = true;
            }
            if (duplicate) continue;
            const ranked: Ranked = .{
                .candidate = candidate,
                .parent = parent,
                .depth = try depthOf(indexed, candidates, candidate, policy.max_depth),
            };
            if (best == null or ranked.before(best.?)) best = ranked;
        }
        const next = best orelse break;
        selected[count] = toNode(next.candidate, next.parent);
        count += 1;
    }
    if (out_nodes.len < count) return error.OutputTooSmall;
    @memcpy(out_nodes[0..count], selected[0..count]);
    return count;
}
