//! Dual-branch and fork lineage types for the zero-copy multi-turn KV branch ledger.
const std = @import("std");

pub const NO_PARENT: u64 = 0;

pub const BranchKind = enum(u8) {
    keep_reasoning,
    stripped_reasoning,
    tool_fork,
    edit_resume,
};

pub const CheckpointAnchor = struct {
    token_offset: u32,
    utf8_safe_boundary: bool,
    prefix_sha256: [32]u8,
    shared_pages: u32,
};

pub const BranchNode = struct {
    branch_id: u64,
    parent_branch_id: u64,
    kind: BranchKind,
    anchor: CheckpointAnchor,
    delta_pages: u32,
    root_checkpoint_pages: u32 = 0,
    pinned_refs: u32,
    generation: u64,
    weight_revision_sha: [32]u8,
};

pub const ConfigError = error{
    ZeroMaxBranches,
    ZeroMaxPhysicalPages,
};

pub const LedgerError = error{
    UnsafeUtf8Boundary,
    InvalidSharedPages,
    InvalidCheckpointPages,
    AnchorOutOfBounds,
    InvalidTokenRange,
    PageCountOverflow,
    ParentNotFound,
    BranchNotFound,
    WeightRevisionMismatch,
    BranchCapacityExhausted,
    PageBudgetExhausted,
    BranchPinned,
    BranchHasChildren,
    PinCountOverflow,
    NotPinned,
    ChildCountOverflow,
    CounterOverflow,
};

pub const Config = struct {
    max_branches: u32,
    max_physical_pages: u32,

    pub fn validate(self: Config) ConfigError!void {
        if (self.max_branches == 0) return error.ZeroMaxBranches;
        if (self.max_physical_pages == 0) return error.ZeroMaxPhysicalPages;
    }
};

pub const RootReq = struct {
    kind: BranchKind = .keep_reasoning,
    anchor: CheckpointAnchor,
    total_tokens: u32,
    delta_pages: u32,
    // Checkpoint pages are included in delta_pages and are required for a nonempty root checkpoint.
    root_checkpoint_pages: u32 = 0,
    weight_revision_sha: [32]u8,
};

pub const ForkReq = struct {
    parent_branch_id: u64,
    kind: BranchKind,
    anchor: CheckpointAnchor,
    total_tokens: u32,
    delta_pages: u32,
    weight_revision_sha: [32]u8,
};

pub const BranchMatch = struct {
    branch_id: u64,
    parent_branch_id: u64,
    kind: BranchKind,
    anchor: CheckpointAnchor,
    delta_pages: u32,
    root_checkpoint_pages: u32,
    total_tokens: u32,
    generation: u64,
};

pub const BranchInfo = struct {
    node: BranchNode,
    total_tokens: u32,
    child_count: u32,
};

pub const RollbackReceipt = struct {
    branch_id: u64,
    previous_total_tokens: u32,
    new_total_tokens: u32,
    preserved_shared_pages: u32,
    preserved_checkpoint_pages: u32,
    kept_delta_pages: u32,
    reclaimed_delta_pages: u32,
    generation: u64,
};

pub const ReclaimResult = struct {
    reclaimed_count: usize,
    reclaimed_pages: u32,
    satisfied: bool,
};

pub const Counters = struct {
    total_forks: u64,
    total_rollbacks: u64,
    total_reclaimed_pages: u64,
    next_branch_id: u64,
    next_generation: u64,
};

pub const LedgerStats = struct {
    active_branches: u32,
    max_branches: u32,
    used_physical_pages: u32,
    max_physical_pages: u32,
    total_forks: u64,
    total_rollbacks: u64,
    total_reclaimed_pages: u64,
    next_branch_id: u64,
    next_generation: u64,
};

/// Semantic order excludes creation IDs, LRU generations, pin counts, and child counts.
pub fn compareMatchSemantics(
    cand: BranchNode,
    cand_total_tokens: u32,
    best: BranchNode,
    best_total_tokens: u32,
) std.math.Order {
    const orders = [_]std.math.Order{
        std.math.order(best.anchor.token_offset, cand.anchor.token_offset),
        std.math.order(cand.delta_pages, best.delta_pages),
        std.math.order(kindRank(cand.kind), kindRank(best.kind)),
        std.math.order(cand_total_tokens, best_total_tokens),
        std.math.order(cand.anchor.shared_pages, best.anchor.shared_pages),
        std.mem.order(u8, &cand.anchor.prefix_sha256, &best.anchor.prefix_sha256),
        std.mem.order(u8, &cand.weight_revision_sha, &best.weight_revision_sha),
        std.math.order(cand.root_checkpoint_pages, best.root_checkpoint_pages),
        std.math.order(@intFromBool(best.anchor.utf8_safe_boundary), @intFromBool(cand.anchor.utf8_safe_boundary)),
    };
    for (orders) |order| if (order != .eq) return order;
    return .eq;
}

fn kindRank(kind: BranchKind) u8 {
    return switch (kind) {
        .keep_reasoning => 0,
        .stripped_reasoning => 1,
        .tool_fork => 2,
        .edit_resume => 3,
    };
}

/// Roots explicitly own checkpoint pages; all remaining owned pages belong to the post-checkpoint tail.
pub fn validateRootPages(anchor: CheckpointAnchor, total: u32, owned: u32, checkpoint: u32) LedgerError!void {
    if (anchor.token_offset > total) return error.InvalidTokenRange;
    if (checkpoint > owned) return error.InvalidCheckpointPages;
    if ((anchor.token_offset > 0) != (checkpoint > 0)) return error.InvalidCheckpointPages;
    if ((total > anchor.token_offset) != (owned > checkpoint)) return error.InvalidCheckpointPages;
}

/// Canonical reclamation order among unpinned leaf branches: lowest generation, lowest branch_id.
pub fn isEarlierReclaimCandidate(cand: BranchNode, best: BranchNode) bool {
    if (cand.generation != best.generation) {
        return cand.generation < best.generation;
    }
    return cand.branch_id < best.branch_id;
}

/// Pure integer page retention for rollback: preserves pages covering [anchor, new_anchor_token_offset).
pub fn computeKeptDeltaPages(
    anchor_token_offset: u32,
    old_total_tokens: u32,
    new_anchor_token_offset: u32,
    old_delta_pages: u32,
) u32 {
    std.debug.assert(new_anchor_token_offset >= anchor_token_offset);
    std.debug.assert(new_anchor_token_offset <= old_total_tokens);
    if (new_anchor_token_offset == old_total_tokens) return old_delta_pages;
    if (old_delta_pages == 0) return 0;
    const delta_tokens: u64 = @as(u64, old_total_tokens - anchor_token_offset);
    const kept_tokens: u64 = @as(u64, new_anchor_token_offset - anchor_token_offset);
    if (kept_tokens == 0) return 0;
    const numerator: u64 = kept_tokens * @as(u64, old_delta_pages) + (delta_tokens - 1);
    return @intCast(numerator / delta_tokens);
}

pub fn checkedTotalPages(shared_pages: u32, delta_pages: u32) LedgerError!u32 {
    return std.math.add(u32, shared_pages, delta_pages) catch error.PageCountOverflow;
}
