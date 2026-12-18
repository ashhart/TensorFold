//! Bounded multi-tool merge-point tracking and cryptographic branch seal registry.
const builtin = @import("builtin");
const std = @import("std");
const lineage = @import("lineage.zig");
const ledger_mod = @import("ledger.zig");
const seal_mod = @import("seal.zig");
const div_mod = @import("divergence.zig");

pub const NO_PARENT = lineage.NO_PARENT;
pub const BranchKind = lineage.BranchKind;
pub const LedgerError = lineage.LedgerError;
pub const BranchLedger = ledger_mod.BranchLedger;
pub const Sha256 = seal_mod.Sha256;
pub const Digest = seal_mod.Digest;
pub const ReasoningBranchMode = seal_mod.ReasoningBranchMode;
pub const ModelLineage = seal_mod.ModelLineage;
pub const PrefixLineageSeal = seal_mod.PrefixLineageSeal;
pub const DivergenceKind = div_mod.DivergenceKind;
pub const DivergenceReport = div_mod.DivergenceReport;
pub const resolveReasoningMode = div_mod.resolveReasoningMode;
pub const analyzeDivergence = div_mod.analyzeDivergence;

pub const MAX_MERGE_SOURCES: usize = 16;

pub const TopologyConfigError = error{
    ZeroMaxBranches,
    ZeroMaxMerges,
};

pub const TopologyConfig = struct {
    max_branches: u32,
    max_merges: u32,

    pub fn validate(self: TopologyConfig) TopologyConfigError!void {
        if (self.max_branches == 0) return error.ZeroMaxBranches;
        if (self.max_merges == 0) return error.ZeroMaxMerges;
    }
};

pub const TopologyError = error{
    BranchNotFound,
    CycleDetected,
    InsufficientSources,
    TooManySources,
    DuplicateSourceBranch,
    WeightRevisionMismatch,
    DisjointLineages,
    ReasoningModeConflict,
    MergeCapacityExhausted,
    SealAlreadyBound,
    SealCapacityExhausted,
    SealModelMismatch,
    SealParentMismatch,
    SealIntegrityMismatch,
    ScratchCapacityExhausted,
    CounterOverflow,
    PageCountOverflow,
};

/// Permutation-invariant multi-tool fork merge plan anchored at the exact common ancestor.
pub const MergePlan = struct {
    common_ancestor_id: u64,
    weight_revision_sha: Digest,
    resolved_reasoning_mode: ?ReasoningBranchMode,
    shared_prefix_tokens: u32,
    shared_prefix_pages: u32,
    source_count: u32,
    sorted_sources: [MAX_MERGE_SOURCES]u64,
    unique_private_delta_pages: u32,
    reclaimable_leaf_pages: u32,
};

/// Sealed receipt recording a committed multi-tool merge branch and its canonical input set.
pub const MergePoint = struct {
    merge_id: u64,
    merged_branch_id: u64,
    common_ancestor_id: u64,
    resolved_reasoning_mode: ?ReasoningBranchMode,
    source_count: u32,
    sorted_sources: [MAX_MERGE_SOURCES]u64,
    preserved_shared_pages: u32,
    unique_private_delta_pages: u32,
    merged_delta_pages: u32,
    merge_seal: Digest,
};

/// Parameters to atomically fork and seal a merged continuation branch from parallel tool forks.
pub const MergeCommitReq = struct {
    source_branch_ids: []const u64,
    merged_kind: BranchKind = .edit_resume,
    merged_total_tokens: u32,
    merged_delta_pages: u32,
    utf8_safe_boundary: bool = true,
    merged_prefix_sha256: Digest,
    merged_kv_payload_sha256: Digest,
    model: ?ModelLineage = null,
};

pub const TopologyStats = struct {
    bound_seals: u32,
    max_branches: u32,
    recorded_merges: u32,
    max_merges: u32,
    next_merge_id: u64,
};

const SealSlot = struct {
    active: bool = false,
    branch_id: u64 = NO_PARENT,
    seal: PrefixLineageSeal = undefined,
};

/// Bounded-memory tracker for branch lineage seals and multi-tool merge convergence receipts.
pub const TopologyTracker = struct {
    allocator: std.mem.Allocator,
    config: TopologyConfig,
    seal_slots: []SealSlot,
    merges: []MergePoint,
    scratch_visited: []u64,
    bound_seals: u32 = 0,
    recorded_merges: u32 = 0,
    next_merge_id: u64 = 1,

    pub fn init(
        allocator: std.mem.Allocator,
        config: TopologyConfig,
    ) (TopologyConfigError || std.mem.Allocator.Error)!TopologyTracker {
        try config.validate();
        const b_cap: usize = @intCast(config.max_branches);
        const m_cap: usize = @intCast(config.max_merges);

        const seal_slots = try allocator.alloc(SealSlot, b_cap);
        errdefer allocator.free(seal_slots);
        @memset(seal_slots, SealSlot{});

        const merges = try allocator.alloc(MergePoint, m_cap);
        errdefer allocator.free(merges);

        const scratch_visited = try allocator.alloc(u64, b_cap);
        errdefer allocator.free(scratch_visited);

        return .{
            .allocator = allocator,
            .config = config,
            .seal_slots = seal_slots,
            .merges = merges,
            .scratch_visited = scratch_visited,
        };
    }

    pub fn deinit(self: *TopologyTracker) void {
        self.allocator.free(self.scratch_visited);
        self.allocator.free(self.merges);
        self.allocator.free(self.seal_slots);
        self.* = undefined;
    }

    /// Binds a verified PrefixLineageSeal to an active branch and enforces parent seal chaining.
    pub fn bindBranchSeal(
        self: *TopologyTracker,
        ledger: *const BranchLedger,
        branch_id: u64,
        bound: PrefixLineageSeal,
    ) TopologyError!void {
        const node = ledger.getBranch(branch_id) orelse return error.BranchNotFound;
        if (self.findSealIndex(branch_id) != null) return error.SealAlreadyBound;

        const derived_rev = bound.model.weightRevisionSha();
        if (!std.mem.eql(u8, &derived_rev, &node.weight_revision_sha)) {
            return error.SealModelMismatch;
        }
        if (node.parent_branch_id == NO_PARENT) {
            if (bound.parent_seal != null) return error.SealParentMismatch;
        } else if (self.getBranchSeal(node.parent_branch_id)) |parent_bound| {
            if (!seal_mod.optionalDigestEql(bound.parent_seal, parent_bound.seal)) {
                return error.SealParentMismatch;
            }
        }
        seal_mod.verifyBranchPrefixSeal(
            bound,
            bound.model,
            node.kind,
            bound.parent_seal,
            node.anchor.token_offset,
            node.anchor.shared_pages,
            node.anchor.prefix_sha256,
            bound.kv_payload_sha256,
        ) catch return error.SealIntegrityMismatch;

        const free_idx = self.findFreeSealSlot() orelse return error.SealCapacityExhausted;
        self.seal_slots[free_idx] = .{
            .active = true,
            .branch_id = branch_id,
            .seal = bound,
        };
        self.bound_seals += 1;
    }

    pub fn getBranchSeal(self: *const TopologyTracker, branch_id: u64) ?PrefixLineageSeal {
        const idx = self.findSealIndex(branch_id) orelse return null;
        return self.seal_slots[idx].seal;
    }

    /// Releases bound seal slots whose branches have been reclaimed from ledger.
    pub fn pruneReclaimedSeals(self: *TopologyTracker, ledger: *const BranchLedger) u32 {
        var pruned: u32 = 0;
        for (self.seal_slots) |*slot| {
            if (!slot.active) continue;
            if (ledger.getBranch(slot.branch_id) == null) {
                slot.* = SealSlot{};
                self.bound_seals -= 1;
                pruned += 1;
            }
        }
        return pruned;
    }

    /// Plans a permutation-invariant merge over parallel tool forks with deduplicated page accounting.
    pub fn planMultiForkMerge(
        self: *TopologyTracker,
        ledger: *const BranchLedger,
        source_branch_ids: []const u64,
    ) TopologyError!MergePlan {
        if (source_branch_ids.len < 2) return error.InsufficientSources;
        if (source_branch_ids.len > MAX_MERGE_SOURCES) return error.TooManySources;

        var sorted: [MAX_MERGE_SOURCES]u64 = @splat(NO_PARENT);
        const count = source_branch_ids.len;
        @memcpy(sorted[0..count], source_branch_ids);
        std.mem.sort(u64, sorted[0..count], {}, std.sort.asc(u64));
        for (1..count) |i| {
            if (sorted[i] == sorted[i - 1]) return error.DuplicateSourceBranch;
        }

        const first_info = ledger.getBranchInfo(sorted[0]) orelse return error.BranchNotFound;
        const rev = first_info.node.weight_revision_sha;
        var resolved_mode = try resolveReasoningMode(ledger, sorted[0]);
        var lca_id = sorted[0];

        for (sorted[1..count]) |src_id| {
            const info = ledger.getBranchInfo(src_id) orelse return error.BranchNotFound;
            if (!std.mem.eql(u8, &info.node.weight_revision_sha, &rev)) {
                return error.WeightRevisionMismatch;
            }
            const div = try analyzeDivergence(ledger, lca_id, src_id);
            lca_id = div.lca_branch_id orelse return error.DisjointLineages;

            const mode = try resolveReasoningMode(ledger, src_id);
            if (resolved_mode != null and mode != null and resolved_mode.? != mode.?) {
                return error.ReasoningModeConflict;
            }
            if (resolved_mode == null) resolved_mode = mode;
        }

        const lca_info = ledger.getBranchInfo(lca_id) orelse return error.BranchNotFound;
        const lca_total_pages = lineage.checkedTotalPages(
            lca_info.node.anchor.shared_pages,
            lca_info.node.delta_pages,
        ) catch return error.PageCountOverflow;

        var visited_count: usize = 0;
        var unique_delta_pages: u32 = 0;
        var reclaimable_leaf_pages: u32 = 0;
        var min_tok: u32 = lca_info.total_tokens;
        var min_shared: u32 = lca_total_pages;

        for (sorted[0..count]) |src_id| {
            const src_info = ledger.getBranchInfo(src_id) orelse return error.BranchNotFound;
            if (src_info.child_count == 0 and src_info.node.pinned_refs == 0) {
                reclaimable_leaf_pages = std.math.add(
                    u32,
                    reclaimable_leaf_pages,
                    src_info.node.delta_pages,
                ) catch return error.PageCountOverflow;
            }

            var cur_id = src_id;
            var guard: u32 = 0;
            while (cur_id != lca_id) {
                if (guard >= ledger.config.max_branches) return error.CycleDetected;
                const node = ledger.getBranch(cur_id) orelse return error.BranchNotFound;
                min_tok = @min(min_tok, node.anchor.token_offset);
                min_shared = @min(min_shared, node.anchor.shared_pages);

                if (!containsU64(self.scratch_visited[0..visited_count], cur_id)) {
                    if (visited_count >= self.scratch_visited.len) {
                        return error.ScratchCapacityExhausted;
                    }
                    self.scratch_visited[visited_count] = cur_id;
                    visited_count += 1;
                    unique_delta_pages = std.math.add(
                        u32,
                        unique_delta_pages,
                        node.delta_pages,
                    ) catch return error.PageCountOverflow;
                }
                cur_id = node.parent_branch_id;
                guard += 1;
            }
        }

        return .{
            .common_ancestor_id = lca_id,
            .weight_revision_sha = rev,
            .resolved_reasoning_mode = resolved_mode,
            .shared_prefix_tokens = min_tok,
            .shared_prefix_pages = min_shared,
            .source_count = @intCast(count),
            .sorted_sources = sorted,
            .unique_private_delta_pages = unique_delta_pages,
            .reclaimable_leaf_pages = reclaimable_leaf_pages,
        };
    }

    /// Atomically forks a merged continuation branch from the common ancestor and seals the merge.
    pub fn commitToolMerge(
        self: *TopologyTracker,
        ledger: *BranchLedger,
        req: MergeCommitReq,
    ) (TopologyError || LedgerError)!MergePoint {
        const plan = try self.planMultiForkMerge(ledger, req.source_branch_ids);
        if (seal_mod.reasoningModeForBranchKind(req.merged_kind)) |mk| {
            if (plan.resolved_reasoning_mode) |rm| {
                if (mk != rm) return error.ReasoningModeConflict;
            }
        }
        if (self.recorded_merges >= self.merges.len) return error.MergeCapacityExhausted;
        const merge_id = self.next_merge_id;
        const after_merge_id = std.math.add(u64, merge_id, 1) catch return error.CounterOverflow;

        var pending_seal: ?PrefixLineageSeal = null;
        var free_seal_idx: ?usize = null;
        if (req.model) |model| {
            const derived = model.weightRevisionSha();
            if (!std.mem.eql(u8, &derived, &plan.weight_revision_sha)) {
                return error.SealModelMismatch;
            }
            free_seal_idx = self.findFreeSealSlot() orelse return error.SealCapacityExhausted;
            const parent_digest = if (self.getBranchSeal(plan.common_ancestor_id)) |ps| ps.seal else null;
            pending_seal = seal_mod.computeBranchPrefixSeal(
                model,
                req.merged_kind,
                parent_digest,
                plan.shared_prefix_tokens,
                plan.shared_prefix_pages,
                req.utf8_safe_boundary,
                req.merged_prefix_sha256,
                req.merged_kv_payload_sha256,
            );
        }

        const merge_seal = self.computeMergeSeal(ledger, plan, req);
        const merged_branch_id = try ledger.forkBranch(.{
            .parent_branch_id = plan.common_ancestor_id,
            .kind = req.merged_kind,
            .anchor = .{
                .token_offset = plan.shared_prefix_tokens,
                .utf8_safe_boundary = req.utf8_safe_boundary,
                .prefix_sha256 = req.merged_prefix_sha256,
                .shared_pages = plan.shared_prefix_pages,
            },
            .total_tokens = req.merged_total_tokens,
            .delta_pages = req.merged_delta_pages,
            .weight_revision_sha = plan.weight_revision_sha,
        });

        const point = MergePoint{
            .merge_id = merge_id,
            .merged_branch_id = merged_branch_id,
            .common_ancestor_id = plan.common_ancestor_id,
            .resolved_reasoning_mode = plan.resolved_reasoning_mode,
            .source_count = plan.source_count,
            .sorted_sources = plan.sorted_sources,
            .preserved_shared_pages = plan.shared_prefix_pages,
            .unique_private_delta_pages = plan.unique_private_delta_pages,
            .merged_delta_pages = req.merged_delta_pages,
            .merge_seal = merge_seal,
        };
        self.merges[self.recorded_merges] = point;
        self.recorded_merges += 1;
        self.next_merge_id = after_merge_id;
        if (pending_seal) |ps| {
            self.seal_slots[free_seal_idx.?] = .{
                .active = true,
                .branch_id = merged_branch_id,
                .seal = ps,
            };
            self.bound_seals += 1;
        }
        return point;
    }

    pub fn getMergePoint(self: *const TopologyTracker, merge_id: u64) ?MergePoint {
        for (self.merges[0..self.recorded_merges]) |m| {
            if (m.merge_id == merge_id) return m;
        }
        return null;
    }

    pub fn getMergeForBranch(self: *const TopologyTracker, merged_branch_id: u64) ?MergePoint {
        for (self.merges[0..self.recorded_merges]) |m| {
            if (m.merged_branch_id == merged_branch_id) return m;
        }
        return null;
    }

    pub fn snapshotStats(self: *const TopologyTracker) TopologyStats {
        return .{
            .bound_seals = self.bound_seals,
            .max_branches = self.config.max_branches,
            .recorded_merges = self.recorded_merges,
            .max_merges = self.config.max_merges,
            .next_merge_id = self.next_merge_id,
        };
    }

    pub fn setNextMergeIdForTest(self: *TopologyTracker, next_id: u64) void {
        if (!builtin.is_test) @compileError("setNextMergeIdForTest is restricted to test builds");
        self.next_merge_id = next_id;
    }

    fn computeMergeSeal(
        self: *const TopologyTracker,
        ledger: *const BranchLedger,
        plan: MergePlan,
        req: MergeCommitReq,
    ) Digest {
        var h = Sha256.init(.{});
        h.update("tf.turn_branch_ledger.merge_seal.v1\x00");
        hashLe(&h, u64, plan.common_ancestor_id);
        h.update(&plan.weight_revision_sha);
        const mode_tag: u8 = if (plan.resolved_reasoning_mode) |m| @backingInt(m) else 0xff;
        h.update(&.{mode_tag});
        hashLe(&h, u32, plan.shared_prefix_tokens);
        hashLe(&h, u32, plan.shared_prefix_pages);
        hashLe(&h, u32, plan.source_count);
        for (plan.sorted_sources[0..plan.source_count]) |src_id| {
            hashLe(&h, u64, src_id);
            const node = ledger.getBranch(src_id).?;
            h.update(&node.anchor.prefix_sha256);
            if (self.getBranchSeal(src_id)) |bound| {
                h.update(&.{1});
                h.update(&bound.seal);
            } else {
                h.update(&.{0});
            }
        }
        h.update(&.{@backingInt(req.merged_kind)});
        hashLe(&h, u32, req.merged_total_tokens);
        hashLe(&h, u32, req.merged_delta_pages);
        h.update(&req.merged_prefix_sha256);
        h.update(&req.merged_kv_payload_sha256);
        var out: Digest = undefined;
        h.final(&out);
        return out;
    }

    fn findSealIndex(self: *const TopologyTracker, branch_id: u64) ?usize {
        if (branch_id == NO_PARENT) return null;
        for (self.seal_slots, 0..) |slot, i| {
            if (slot.active and slot.branch_id == branch_id) return i;
        }
        return null;
    }

    fn findFreeSealSlot(self: *const TopologyTracker) ?usize {
        for (self.seal_slots, 0..) |slot, i| {
            if (!slot.active) return i;
        }
        return null;
    }
};

fn containsU64(haystack: []const u64, needle: u64) bool {
    for (haystack) |v| {
        if (v == needle) return true;
    }
    return false;
}

fn hashLe(h: *Sha256, comptime T: type, value: T) void {
    const le = std.mem.nativeToLittle(T, value);
    h.update(std.mem.asBytes(&le));
}
