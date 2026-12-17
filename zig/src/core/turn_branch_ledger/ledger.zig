//! Bounded-memory BranchLedger tracking zero-copy shared KV branch lineages with zero hot-path allocations.
const builtin = @import("builtin");
const std = @import("std");
const lineage = @import("lineage.zig");

pub const NO_PARENT = lineage.NO_PARENT;
pub const BranchKind = lineage.BranchKind;
pub const CheckpointAnchor = lineage.CheckpointAnchor;
pub const BranchNode = lineage.BranchNode;
pub const Config = lineage.Config;
pub const ConfigError = lineage.ConfigError;
pub const LedgerError = lineage.LedgerError;
pub const RootReq = lineage.RootReq;
pub const ForkReq = lineage.ForkReq;
pub const BranchMatch = lineage.BranchMatch;
pub const BranchInfo = lineage.BranchInfo;
pub const RollbackReceipt = lineage.RollbackReceipt;
pub const ReclaimResult = lineage.ReclaimResult;
pub const Counters = lineage.Counters;
pub const LedgerStats = lineage.LedgerStats;

const Slot = struct {
    active: bool = false,
    parent_slot: ?u32 = null,
    total_tokens: u32 = 0,
    child_count: u32 = 0,
    node: BranchNode = undefined,
};

pub const BranchLedger = struct {
    allocator: std.mem.Allocator,
    config: Config,
    slots: []Slot,
    scratch_child_counts: []u32,
    scratch_removed: []bool,
    scratch_plan: []u32,
    active_branches: u32 = 0,
    used_physical_pages: u32 = 0,
    total_forks: u64 = 0,
    total_rollbacks: u64 = 0,
    total_reclaimed_pages: u64 = 0,
    next_branch_id: u64 = 1,
    next_generation: u64 = 1,

    pub fn init(
        allocator: std.mem.Allocator,
        config: Config,
    ) (ConfigError || std.mem.Allocator.Error)!BranchLedger {
        try config.validate();
        const cap: usize = @intCast(config.max_branches);
        const slots = try allocator.alloc(Slot, cap);
        errdefer allocator.free(slots);
        @memset(slots, Slot{});

        const scratch_child_counts = try allocator.alloc(u32, cap);
        errdefer allocator.free(scratch_child_counts);

        const scratch_removed = try allocator.alloc(bool, cap);
        errdefer allocator.free(scratch_removed);

        const scratch_plan = try allocator.alloc(u32, cap);
        errdefer allocator.free(scratch_plan);

        return BranchLedger{
            .allocator = allocator,
            .config = config,
            .slots = slots,
            .scratch_child_counts = scratch_child_counts,
            .scratch_removed = scratch_removed,
            .scratch_plan = scratch_plan,
        };
    }

    pub fn deinit(self: *BranchLedger) void {
        self.allocator.free(self.scratch_plan);
        self.allocator.free(self.scratch_removed);
        self.allocator.free(self.scratch_child_counts);
        self.allocator.free(self.slots);
        self.* = undefined;
    }

    /// Creates a root branch after atomic preflight validation of boundary, budget, and lifetime counters.
    pub fn createRoot(self: *BranchLedger, req: RootReq) LedgerError!u64 {
        if (!req.anchor.utf8_safe_boundary) return error.UnsafeUtf8Boundary;
        if (req.anchor.shared_pages != 0) return error.InvalidSharedPages;
        try lineage.validateRootPages(req.anchor, req.total_tokens, req.delta_pages, req.root_checkpoint_pages);
        if (self.active_branches >= self.config.max_branches) return error.BranchCapacityExhausted;

        const next_used_pages = checkedPageAddition(
            self.used_physical_pages,
            req.delta_pages,
            self.config.max_physical_pages,
        ) catch |err| return err;

        const branch_id = self.next_branch_id;
        const after_branch_id = std.math.add(u64, self.next_branch_id, 1) catch return error.CounterOverflow;
        const generation = self.next_generation;
        const after_generation = std.math.add(u64, self.next_generation, 1) catch return error.CounterOverflow;

        const free_idx = self.findFreeSlot() orelse return error.BranchCapacityExhausted;
        self.slots[free_idx] = Slot{
            .active = true,
            .parent_slot = null,
            .total_tokens = req.total_tokens,
            .child_count = 0,
            .node = BranchNode{
                .branch_id = branch_id,
                .parent_branch_id = NO_PARENT,
                .kind = req.kind,
                .anchor = req.anchor,
                .delta_pages = req.delta_pages,
                .root_checkpoint_pages = req.root_checkpoint_pages,
                .pinned_refs = 0,
                .generation = generation,
                .weight_revision_sha = req.weight_revision_sha,
            },
        };
        self.active_branches += 1;
        self.used_physical_pages = next_used_pages;
        self.next_branch_id = after_branch_id;
        self.next_generation = after_generation;
        return branch_id;
    }

    /// Forks a child branch sharing ancestor pages with preflight checks before any state mutation.
    pub fn forkBranch(self: *BranchLedger, req: ForkReq) LedgerError!u64 {
        if (req.parent_branch_id == NO_PARENT) return error.ParentNotFound;
        const parent_idx = self.findSlotById(req.parent_branch_id) orelse return error.ParentNotFound;
        const parent = &self.slots[parent_idx];

        if (!std.mem.eql(u8, &parent.node.weight_revision_sha, &req.weight_revision_sha)) {
            return error.WeightRevisionMismatch;
        }
        if (!req.anchor.utf8_safe_boundary) return error.UnsafeUtf8Boundary;
        if (req.anchor.token_offset > parent.total_tokens) return error.AnchorOutOfBounds;
        if (req.total_tokens < req.anchor.token_offset) return error.InvalidTokenRange;

        const parent_total_pages = try lineage.checkedTotalPages(
            parent.node.anchor.shared_pages,
            parent.node.delta_pages,
        );
        if (req.anchor.shared_pages > parent_total_pages) return error.InvalidSharedPages;
        _ = try lineage.checkedTotalPages(req.anchor.shared_pages, req.delta_pages);

        if (self.active_branches >= self.config.max_branches) return error.BranchCapacityExhausted;
        const next_used_pages = try checkedPageAddition(
            self.used_physical_pages,
            req.delta_pages,
            self.config.max_physical_pages,
        );
        const next_parent_children = std.math.add(u32, parent.child_count, 1) catch {
            return error.ChildCountOverflow;
        };

        const branch_id = self.next_branch_id;
        const after_branch_id = std.math.add(u64, self.next_branch_id, 1) catch return error.CounterOverflow;
        const generation = self.next_generation;
        const after_generation = std.math.add(u64, self.next_generation, 1) catch return error.CounterOverflow;
        const after_forks = std.math.add(u64, self.total_forks, 1) catch return error.CounterOverflow;

        const free_idx = self.findFreeSlot() orelse return error.BranchCapacityExhausted;
        self.slots[free_idx] = Slot{
            .active = true,
            .parent_slot = parent_idx,
            .total_tokens = req.total_tokens,
            .child_count = 0,
            .node = BranchNode{
                .branch_id = branch_id,
                .parent_branch_id = req.parent_branch_id,
                .kind = req.kind,
                .anchor = req.anchor,
                .delta_pages = req.delta_pages,
                .pinned_refs = 0,
                .generation = generation,
                .weight_revision_sha = req.weight_revision_sha,
            },
        };
        self.slots[parent_idx].child_count = next_parent_children;
        self.active_branches += 1;
        self.used_physical_pages = next_used_pages;
        self.next_branch_id = after_branch_id;
        self.next_generation = after_generation;
        self.total_forks = after_forks;
        return branch_id;
    }

    /// Deterministically picks the deepest exact-digest match under canonical permutation-invariant tie-breaks.
    pub fn matchBestBranch(
        self: *const BranchLedger,
        weight_revision_sha: [32]u8,
        query_prefix_sha256: [32]u8,
        max_token_offset: u32,
    ) ?BranchMatch {
        var best_idx: ?usize = null;
        for (self.slots, 0..) |slot, idx| {
            if (!slot.active) continue;
            if (!slot.node.anchor.utf8_safe_boundary) continue;
            if (slot.node.anchor.token_offset > max_token_offset) continue;
            if (!std.mem.eql(u8, &slot.node.weight_revision_sha, &weight_revision_sha)) continue;
            if (!std.mem.eql(u8, &slot.node.anchor.prefix_sha256, &query_prefix_sha256)) continue;
            if (best_idx) |cur_idx| {
                if (self.isBetterMatch(idx, cur_idx)) {
                    best_idx = idx;
                }
            } else {
                best_idx = idx;
            }
        }
        const winner = best_idx orelse return null;
        const slot = self.slots[winner];
        return BranchMatch{
            .branch_id = slot.node.branch_id,
            .parent_branch_id = slot.node.parent_branch_id,
            .kind = slot.node.kind,
            .anchor = slot.node.anchor,
            .delta_pages = slot.node.delta_pages,
            .root_checkpoint_pages = slot.node.root_checkpoint_pages,
            .total_tokens = slot.total_tokens,
            .generation = slot.node.generation,
        };
    }

    /// Rolls a leaf branch back to new_anchor_token_offset, preserving shared pages and sibling lineages.
    pub fn rollbackToAnchor(
        self: *BranchLedger,
        branch_id: u64,
        new_anchor_token_offset: u32,
    ) LedgerError!RollbackReceipt {
        const idx = self.findSlotById(branch_id) orelse return error.BranchNotFound;
        const slot = &self.slots[idx];
        if (slot.node.pinned_refs > 0) return error.BranchPinned;
        if (slot.child_count > 0) return error.BranchHasChildren;
        if (new_anchor_token_offset < slot.node.anchor.token_offset or
            new_anchor_token_offset > slot.total_tokens)
        {
            return error.AnchorOutOfBounds;
        }

        const checkpoint_pages = slot.node.root_checkpoint_pages;
        if (slot.parent_slot == null) {
            try lineage.validateRootPages(
                slot.node.anchor,
                slot.total_tokens,
                slot.node.delta_pages,
                checkpoint_pages,
            );
        }
        const kept_delta_pages = checkpoint_pages + lineage.computeKeptDeltaPages(
            slot.node.anchor.token_offset,
            slot.total_tokens,
            new_anchor_token_offset,
            slot.node.delta_pages - checkpoint_pages,
        );
        const reclaimed_delta_pages = slot.node.delta_pages - kept_delta_pages;

        const after_rollbacks = std.math.add(u64, self.total_rollbacks, 1) catch return error.CounterOverflow;
        const after_reclaimed = std.math.add(
            u64,
            self.total_reclaimed_pages,
            @as(u64, reclaimed_delta_pages),
        ) catch return error.CounterOverflow;
        const generation = self.next_generation;
        const after_generation = std.math.add(u64, self.next_generation, 1) catch return error.CounterOverflow;

        const prev_total_tokens = slot.total_tokens;
        slot.total_tokens = new_anchor_token_offset;
        slot.node.delta_pages = kept_delta_pages;
        slot.node.generation = generation;
        std.debug.assert(self.used_physical_pages >= reclaimed_delta_pages);
        self.used_physical_pages -= reclaimed_delta_pages;
        self.total_rollbacks = after_rollbacks;
        self.total_reclaimed_pages = after_reclaimed;
        self.next_generation = after_generation;

        return RollbackReceipt{
            .branch_id = branch_id,
            .previous_total_tokens = prev_total_tokens,
            .new_total_tokens = new_anchor_token_offset,
            .preserved_shared_pages = slot.node.anchor.shared_pages,
            .preserved_checkpoint_pages = checkpoint_pages,
            .kept_delta_pages = kept_delta_pages,
            .reclaimed_delta_pages = reclaimed_delta_pages,
            .generation = generation,
        };
    }

    pub fn pin(self: *BranchLedger, branch_id: u64) LedgerError!u32 {
        const idx = self.findSlotById(branch_id) orelse return error.BranchNotFound;
        const next_refs = std.math.add(u32, self.slots[idx].node.pinned_refs, 1) catch {
            return error.PinCountOverflow;
        };
        self.slots[idx].node.pinned_refs = next_refs;
        return next_refs;
    }

    pub fn unpin(self: *BranchLedger, branch_id: u64) LedgerError!u32 {
        const idx = self.findSlotById(branch_id) orelse return error.BranchNotFound;
        if (self.slots[idx].node.pinned_refs == 0) return error.NotPinned;
        self.slots[idx].node.pinned_refs -= 1;
        return self.slots[idx].node.pinned_refs;
    }

    /// Advances a branch's LRU generation counter after preflight overflow verification.
    pub fn touch(self: *BranchLedger, branch_id: u64) LedgerError!u64 {
        const idx = self.findSlotById(branch_id) orelse return error.BranchNotFound;
        const generation = self.next_generation;
        const after_generation = std.math.add(u64, self.next_generation, 1) catch return error.CounterOverflow;
        self.slots[idx].node.generation = generation;
        self.next_generation = after_generation;
        return generation;
    }

    /// Reclaims unpinned leaf branches in deterministic LRU order; preflight-checks counter overflow atomically.
    pub fn reclaimUnpinned(
        self: *BranchLedger,
        needed_pages: u32,
        out_reclaimed: []u64,
    ) LedgerError!ReclaimResult {
        if (needed_pages == 0) {
            return ReclaimResult{
                .reclaimed_count = 0,
                .reclaimed_pages = 0,
                .satisfied = true,
            };
        }

        for (self.slots, 0..) |slot, i| {
            self.scratch_child_counts[i] = slot.child_count;
            self.scratch_removed[i] = false;
        }

        var planned_count: usize = 0;
        var planned_pages: u32 = 0;
        var planned_total_reclaimed: u64 = self.total_reclaimed_pages;

        while (planned_pages < needed_pages and planned_count < out_reclaimed.len) {
            var best_idx: ?u32 = null;
            for (self.slots, 0..) |slot, i| {
                if (!slot.active or self.scratch_removed[i]) continue;
                if (slot.node.pinned_refs > 0) continue;
                if (self.scratch_child_counts[i] > 0) continue;
                const idx_u32: u32 = @intCast(i);
                if (best_idx) |cur| {
                    if (lineage.isEarlierReclaimCandidate(slot.node, self.slots[cur].node)) {
                        best_idx = idx_u32;
                    }
                } else {
                    best_idx = idx_u32;
                }
            }
            const chosen = best_idx orelse break;
            const delta = self.slots[chosen].node.delta_pages;
            planned_total_reclaimed = std.math.add(
                u64,
                planned_total_reclaimed,
                @as(u64, delta),
            ) catch return error.CounterOverflow;

            self.scratch_plan[planned_count] = chosen;
            planned_count += 1;
            self.scratch_removed[chosen] = true;
            planned_pages += delta;
            if (self.slots[chosen].parent_slot) |p_idx| {
                std.debug.assert(self.scratch_child_counts[p_idx] > 0);
                self.scratch_child_counts[p_idx] -= 1;
            }
        }

        for (self.scratch_plan[0..planned_count], 0..) |slot_idx, out_i| {
            const slot = &self.slots[slot_idx];
            out_reclaimed[out_i] = slot.node.branch_id;
            if (slot.parent_slot) |p_idx| {
                const parent = &self.slots[p_idx];
                std.debug.assert(parent.active);
                std.debug.assert(parent.node.branch_id == slot.node.parent_branch_id);
                std.debug.assert(parent.child_count > 0);
                parent.child_count -= 1;
            }
            std.debug.assert(self.used_physical_pages >= slot.node.delta_pages);
            self.used_physical_pages -= slot.node.delta_pages;
            slot.* = Slot{};
            self.active_branches -= 1;
        }
        self.total_reclaimed_pages = planned_total_reclaimed;

        return ReclaimResult{
            .reclaimed_count = planned_count,
            .reclaimed_pages = planned_pages,
            .satisfied = planned_pages >= needed_pages,
        };
    }

    pub fn getBranch(self: *const BranchLedger, branch_id: u64) ?BranchNode {
        const idx = self.findSlotById(branch_id) orelse return null;
        return self.slots[idx].node;
    }

    pub fn getBranchInfo(self: *const BranchLedger, branch_id: u64) ?BranchInfo {
        const idx = self.findSlotById(branch_id) orelse return null;
        const slot = self.slots[idx];
        return BranchInfo{
            .node = slot.node,
            .total_tokens = slot.total_tokens,
            .child_count = slot.child_count,
        };
    }

    pub fn snapshotStats(self: *const BranchLedger) LedgerStats {
        return LedgerStats{
            .active_branches = self.active_branches,
            .max_branches = self.config.max_branches,
            .used_physical_pages = self.used_physical_pages,
            .max_physical_pages = self.config.max_physical_pages,
            .total_forks = self.total_forks,
            .total_rollbacks = self.total_rollbacks,
            .total_reclaimed_pages = self.total_reclaimed_pages,
            .next_branch_id = self.next_branch_id,
            .next_generation = self.next_generation,
        };
    }

    pub fn setCountersForTest(self: *BranchLedger, counters: Counters) void {
        if (!builtin.is_test) @compileError("setCountersForTest is restricted to test builds");
        self.total_forks = counters.total_forks;
        self.total_rollbacks = counters.total_rollbacks;
        self.total_reclaimed_pages = counters.total_reclaimed_pages;
        self.next_branch_id = counters.next_branch_id;
        self.next_generation = counters.next_generation;
    }

    /// Compare full semantic lineages leaf to root; shorter equal prefixes precede longer ones.
    fn isBetterMatch(self: *const BranchLedger, cand_idx: usize, best_idx: usize) bool {
        var cand: ?u32 = @intCast(cand_idx);
        var best: ?u32 = @intCast(best_idx);
        while (cand != null and best != null) {
            const a = self.slots[cand.?];
            const b = self.slots[best.?];
            const order = lineage.compareMatchSemantics(a.node, a.total_tokens, b.node, b.total_tokens);
            if (order != .eq) return order == .lt;
            cand = a.parent_slot;
            best = b.parent_slot;
        }
        if (cand != null or best != null) return cand == null;
        return self.slots[cand_idx].node.branch_id < self.slots[best_idx].node.branch_id;
    }

    fn findSlotById(self: *const BranchLedger, branch_id: u64) ?u32 {
        if (branch_id == NO_PARENT) return null;
        for (self.slots, 0..) |slot, idx| {
            if (slot.active and slot.node.branch_id == branch_id) {
                return @intCast(idx);
            }
        }
        return null;
    }

    fn findFreeSlot(self: *const BranchLedger) ?u32 {
        for (self.slots, 0..) |slot, idx| {
            if (!slot.active) return @intCast(idx);
        }
        return null;
    }
};

fn checkedPageAddition(current: u32, delta: u32, max_pages: u32) LedgerError!u32 {
    const sum = std.math.add(u32, current, delta) catch return error.PageBudgetExhausted;
    if (sum > max_pages) return error.PageBudgetExhausted;
    return sum;
}
