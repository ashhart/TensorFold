//! Watermark-driven GC compaction and structural invariant auditing for BranchLedger.
const builtin = @import("builtin");
const std = @import("std");
const lineage = @import("lineage.zig");
const ledger_mod = @import("ledger.zig");

pub const NO_PARENT = lineage.NO_PARENT;
pub const Config = lineage.Config;
pub const BranchLedger = ledger_mod.BranchLedger;

pub const WatermarkError = error{
    ZeroMaxBranches,
    ZeroMaxPhysicalPages,
    InvalidPageWatermarks,
    PageWatermarkExceedsBudget,
    InvalidBranchWatermarks,
    BranchWatermarkExceedsBudget,
};

pub const GcError = error{
    LedgerCapacityMismatch,
    CounterOverflow,
};

pub const InvariantError = error{
    ActiveCountMismatch,
    PhysicalPageCountMismatch,
    PhysicalPageBudgetExceeded,
    InvalidBranchId,
    DuplicateBranchId,
    UnsafeUtf8Boundary,
    RootParentInvalid,
    RootSharedPagesInvalid,
    RootPagesInvalid,
    ParentSlotOutOfBounds,
    ParentSlotInactive,
    ParentIdMismatch,
    WeightRevisionMismatch,
    AnchorOutOfBounds,
    SharedPagesExceedParent,
    ChildCountMismatch,
    CycleDetected,
};

/// Dual-axis high/low watermark policy for bounded physical-page and branch-slot GC compaction.
pub const WatermarkPolicy = struct {
    page_high_watermark: u32,
    page_low_watermark: u32,
    branch_high_watermark: u32,
    branch_low_watermark: u32,
    max_fragmentation_holes: u32 = 0,

    pub fn validate(self: WatermarkPolicy, ledger_cfg: Config) WatermarkError!void {
        if (ledger_cfg.max_branches == 0) return error.ZeroMaxBranches;
        if (ledger_cfg.max_physical_pages == 0) return error.ZeroMaxPhysicalPages;
        if (self.page_high_watermark == 0 or self.page_low_watermark > self.page_high_watermark) {
            return error.InvalidPageWatermarks;
        }
        if (self.page_high_watermark > ledger_cfg.max_physical_pages) {
            return error.PageWatermarkExceedsBudget;
        }
        if (self.branch_high_watermark == 0 or self.branch_low_watermark > self.branch_high_watermark) {
            return error.InvalidBranchWatermarks;
        }
        if (self.branch_high_watermark > ledger_cfg.max_branches) {
            return error.BranchWatermarkExceedsBudget;
        }
    }
};

/// Point-in-time pressure telemetry over pages, branch slots, and sparse table fragmentation.
pub const PressureSnapshot = struct {
    used_pages: u32,
    active_branches: u32,
    sparse_holes: u32,
    trailing_span: u32,
    page_pressure: bool,
    branch_pressure: bool,
    fragmentation_pressure: bool,
    pages_above_low: u32,
    branches_above_low: u32,
};

/// Deterministic receipt emitted by watermark GC and dense slot-table compaction.
pub const CompactionReceipt = struct {
    triggered_by_pages: bool,
    triggered_by_branches: bool,
    triggered_by_fragmentation: bool,
    reclaimed_branches: u32,
    reclaimed_pages: u32,
    pages_before: u32,
    pages_after: u32,
    branches_before: u32,
    branches_after: u32,
    holes_before: u32,
    holes_after: u32,
    relocated_slots: u32,
    page_watermark_satisfied: bool,
    branch_watermark_satisfied: bool,
    compaction_generation: u64,
};

pub const GcStats = struct {
    compaction_generation: u64,
    total_compactions: u64,
    total_relocated_slots: u64,
};

/// Bounded-memory watermark GC and dense O(N) slot compactor with zero hot-path allocations.
pub const GcCompactor = struct {
    allocator: std.mem.Allocator,
    max_branches: u32,
    policy: WatermarkPolicy,
    scratch_child_counts: []u32,
    scratch_removed: []bool,
    scratch_protected: []bool,
    scratch_plan: []u32,
    scratch_remap: []u32,
    compaction_generation: u64 = 1,
    total_compactions: u64 = 0,
    total_relocated_slots: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        ledger_cfg: Config,
        policy: WatermarkPolicy,
    ) (WatermarkError || std.mem.Allocator.Error)!GcCompactor {
        try policy.validate(ledger_cfg);
        const cap: usize = @intCast(ledger_cfg.max_branches);

        const scratch_child_counts = try allocator.alloc(u32, cap);
        errdefer allocator.free(scratch_child_counts);

        const scratch_removed = try allocator.alloc(bool, cap);
        errdefer allocator.free(scratch_removed);

        const scratch_protected = try allocator.alloc(bool, cap);
        errdefer allocator.free(scratch_protected);

        const scratch_plan = try allocator.alloc(u32, cap);
        errdefer allocator.free(scratch_plan);

        const scratch_remap = try allocator.alloc(u32, cap);
        errdefer allocator.free(scratch_remap);

        return .{
            .allocator = allocator,
            .max_branches = ledger_cfg.max_branches,
            .policy = policy,
            .scratch_child_counts = scratch_child_counts,
            .scratch_removed = scratch_removed,
            .scratch_protected = scratch_protected,
            .scratch_plan = scratch_plan,
            .scratch_remap = scratch_remap,
        };
    }

    pub fn deinit(self: *GcCompactor) void {
        self.allocator.free(self.scratch_remap);
        self.allocator.free(self.scratch_plan);
        self.allocator.free(self.scratch_protected);
        self.allocator.free(self.scratch_removed);
        self.allocator.free(self.scratch_child_counts);
        self.* = undefined;
    }

    /// Evaluates page, branch-slot, and table-hole pressure without mutating ledger state.
    pub fn evaluatePressure(self: *const GcCompactor, ledger: *const BranchLedger) PressureSnapshot {
        const span = trailingActiveSpan(ledger);
        const holes: u32 = if (span > ledger.active_branches) span - ledger.active_branches else 0;
        const used_pages = ledger.used_physical_pages;
        const active = ledger.active_branches;
        const page_pressure = used_pages >= self.policy.page_high_watermark and
            used_pages > self.policy.page_low_watermark;
        const branch_pressure = active >= self.policy.branch_high_watermark and
            active > self.policy.branch_low_watermark;
        const frag_pressure = self.policy.max_fragmentation_holes > 0 and
            holes >= self.policy.max_fragmentation_holes;
        return .{
            .used_pages = used_pages,
            .active_branches = active,
            .sparse_holes = holes,
            .trailing_span = span,
            .page_pressure = page_pressure,
            .branch_pressure = branch_pressure,
            .fragmentation_pressure = frag_pressure,
            .pages_above_low = if (used_pages > self.policy.page_low_watermark)
                used_pages - self.policy.page_low_watermark
            else
                0,
            .branches_above_low = if (active > self.policy.branch_low_watermark)
                active - self.policy.branch_low_watermark
            else
                0,
        };
    }

    /// Atomically reclaims unpinned unprotected leaves down to low watermarks and compacts slots.
    pub fn compactIfNeeded(
        self: *GcCompactor,
        ledger: *BranchLedger,
        protected_branch_ids: []const u64,
        out_reclaimed: []u64,
    ) GcError!CompactionReceipt {
        if (ledger.slots.len != self.max_branches) return error.LedgerCapacityMismatch;
        const snap = self.evaluatePressure(ledger);
        if (!snap.page_pressure and !snap.branch_pressure and !snap.fragmentation_pressure) {
            return .{
                .triggered_by_pages = false,
                .triggered_by_branches = false,
                .triggered_by_fragmentation = false,
                .reclaimed_branches = 0,
                .reclaimed_pages = 0,
                .pages_before = snap.used_pages,
                .pages_after = snap.used_pages,
                .branches_before = snap.active_branches,
                .branches_after = snap.active_branches,
                .holes_before = snap.sparse_holes,
                .holes_after = snap.sparse_holes,
                .relocated_slots = 0,
                .page_watermark_satisfied = true,
                .branch_watermark_satisfied = true,
                .compaction_generation = self.compaction_generation,
            };
        }

        const gen = self.compaction_generation;
        const after_gen = std.math.add(u64, gen, 1) catch return error.CounterOverflow;
        const after_compactions = std.math.add(u64, self.total_compactions, 1) catch {
            return error.CounterOverflow;
        };

        for (ledger.slots, 0..) |slot, i| {
            self.scratch_child_counts[i] = slot.child_count;
            self.scratch_removed[i] = false;
            self.scratch_protected[i] = slot.active and containsId(protected_branch_ids, slot.node.branch_id);
        }

        var planned_count: usize = 0;
        var planned_pages: u32 = 0;
        var projected_pages: u32 = snap.used_pages;
        var projected_branches: u32 = snap.active_branches;
        var planned_total_reclaimed: u64 = ledger.total_reclaimed_pages;

        while (planned_count < out_reclaimed.len) {
            const need_pages = snap.page_pressure and projected_pages > self.policy.page_low_watermark;
            const need_branches = snap.branch_pressure and projected_branches > self.policy.branch_low_watermark;
            if (!need_pages and !need_branches) break;

            var best_idx: ?u32 = null;
            for (ledger.slots, 0..) |slot, i| {
                if (!slot.active or self.scratch_removed[i]) continue;
                if (slot.node.pinned_refs > 0 or self.scratch_protected[i]) continue;
                if (self.scratch_child_counts[i] > 0) continue;
                const idx_u32: u32 = @intCast(i);
                if (best_idx) |cur| {
                    if (lineage.isEarlierReclaimCandidate(slot.node, ledger.slots[cur].node)) {
                        best_idx = idx_u32;
                    }
                } else {
                    best_idx = idx_u32;
                }
            }
            const chosen = best_idx orelse break;
            const delta = ledger.slots[chosen].node.delta_pages;
            planned_total_reclaimed = std.math.add(
                u64,
                planned_total_reclaimed,
                @as(u64, delta),
            ) catch return error.CounterOverflow;

            self.scratch_plan[planned_count] = chosen;
            planned_count += 1;
            self.scratch_removed[chosen] = true;
            planned_pages += delta;
            projected_pages -= delta;
            projected_branches -= 1;
            if (ledger.slots[chosen].parent_slot) |p_idx| {
                std.debug.assert(self.scratch_child_counts[p_idx] > 0);
                self.scratch_child_counts[p_idx] -= 1;
            }
        }

        const planned_relocated = self.countPlannedRelocations(ledger);
        const after_relocated = std.math.add(
            u64,
            self.total_relocated_slots,
            @as(u64, planned_relocated),
        ) catch return error.CounterOverflow;

        for (self.scratch_plan[0..planned_count], 0..) |slot_idx, out_i| {
            const slot = &ledger.slots[slot_idx];
            out_reclaimed[out_i] = slot.node.branch_id;
            if (slot.parent_slot) |p_idx| {
                const parent = &ledger.slots[p_idx];
                std.debug.assert(parent.active);
                std.debug.assert(parent.child_count > 0);
                parent.child_count -= 1;
            }
            std.debug.assert(ledger.used_physical_pages >= slot.node.delta_pages);
            ledger.used_physical_pages -= slot.node.delta_pages;
            slot.* = @TypeOf(ledger.slots[0]){};
            ledger.active_branches -= 1;
        }
        ledger.total_reclaimed_pages = planned_total_reclaimed;

        const relocated = self.compactSlotsDense(ledger);
        std.debug.assert(relocated == planned_relocated);

        self.compaction_generation = after_gen;
        self.total_compactions = after_compactions;
        self.total_relocated_slots = after_relocated;

        const span_after = trailingActiveSpan(ledger);
        const holes_after: u32 = if (span_after > ledger.active_branches)
            span_after - ledger.active_branches
        else
            0;
        std.debug.assert(holes_after == 0);

        return .{
            .triggered_by_pages = snap.page_pressure,
            .triggered_by_branches = snap.branch_pressure,
            .triggered_by_fragmentation = snap.fragmentation_pressure,
            .reclaimed_branches = @intCast(planned_count),
            .reclaimed_pages = planned_pages,
            .pages_before = snap.used_pages,
            .pages_after = ledger.used_physical_pages,
            .branches_before = snap.active_branches,
            .branches_after = ledger.active_branches,
            .holes_before = snap.sparse_holes,
            .holes_after = holes_after,
            .relocated_slots = relocated,
            .page_watermark_satisfied = !snap.page_pressure or
                ledger.used_physical_pages <= self.policy.page_low_watermark,
            .branch_watermark_satisfied = !snap.branch_pressure or
                ledger.active_branches <= self.policy.branch_low_watermark,
            .compaction_generation = gen,
        };
    }

    /// Defragments sparse slots densely into slots[0..active_branches] without evicting branches.
    pub fn compactSlotsOnly(self: *GcCompactor, ledger: *BranchLedger) GcError!CompactionReceipt {
        if (ledger.slots.len != self.max_branches) return error.LedgerCapacityMismatch;
        const snap = self.evaluatePressure(ledger);
        if (snap.sparse_holes == 0) {
            return .{
                .triggered_by_pages = false,
                .triggered_by_branches = false,
                .triggered_by_fragmentation = false,
                .reclaimed_branches = 0,
                .reclaimed_pages = 0,
                .pages_before = snap.used_pages,
                .pages_after = snap.used_pages,
                .branches_before = snap.active_branches,
                .branches_after = snap.active_branches,
                .holes_before = 0,
                .holes_after = 0,
                .relocated_slots = 0,
                .page_watermark_satisfied = true,
                .branch_watermark_satisfied = true,
                .compaction_generation = self.compaction_generation,
            };
        }

        const gen = self.compaction_generation;
        const after_gen = std.math.add(u64, gen, 1) catch return error.CounterOverflow;
        const after_compactions = std.math.add(u64, self.total_compactions, 1) catch {
            return error.CounterOverflow;
        };
        @memset(self.scratch_removed, false);
        const planned_relocated = self.countPlannedRelocations(ledger);
        const after_relocated = std.math.add(
            u64,
            self.total_relocated_slots,
            @as(u64, planned_relocated),
        ) catch return error.CounterOverflow;

        const relocated = self.compactSlotsDense(ledger);
        std.debug.assert(relocated == planned_relocated);

        self.compaction_generation = after_gen;
        self.total_compactions = after_compactions;
        self.total_relocated_slots = after_relocated;

        return .{
            .triggered_by_pages = false,
            .triggered_by_branches = false,
            .triggered_by_fragmentation = true,
            .reclaimed_branches = 0,
            .reclaimed_pages = 0,
            .pages_before = snap.used_pages,
            .pages_after = ledger.used_physical_pages,
            .branches_before = snap.active_branches,
            .branches_after = ledger.active_branches,
            .holes_before = snap.sparse_holes,
            .holes_after = 0,
            .relocated_slots = relocated,
            .page_watermark_satisfied = true,
            .branch_watermark_satisfied = true,
            .compaction_generation = gen,
        };
    }

    pub fn snapshotStats(self: *const GcCompactor) GcStats {
        return .{
            .compaction_generation = self.compaction_generation,
            .total_compactions = self.total_compactions,
            .total_relocated_slots = self.total_relocated_slots,
        };
    }

    pub fn setStatsForTest(self: *GcCompactor, stats: GcStats) void {
        if (!builtin.is_test) @compileError("setStatsForTest is restricted to test builds");
        self.compaction_generation = stats.compaction_generation;
        self.total_compactions = stats.total_compactions;
        self.total_relocated_slots = stats.total_relocated_slots;
    }

    fn countPlannedRelocations(self: *const GcCompactor, ledger: *const BranchLedger) u32 {
        var write_idx: usize = 0;
        var relocated: u32 = 0;
        for (ledger.slots, 0..) |slot, i| {
            if (!slot.active or self.scratch_removed[i]) continue;
            if (write_idx != i) relocated += 1;
            write_idx += 1;
        }
        return relocated;
    }

    fn compactSlotsDense(self: *GcCompactor, ledger: *BranchLedger) u32 {
        const SlotT = @TypeOf(ledger.slots[0]);
        var write_idx: u32 = 0;
        for (ledger.slots, 0..) |slot, i| {
            if (!slot.active) continue;
            self.scratch_remap[i] = write_idx;
            write_idx += 1;
        }
        var relocated: u32 = 0;
        for (0..ledger.slots.len) |i| {
            if (!ledger.slots[i].active) continue;
            const dest: usize = @intCast(self.scratch_remap[i]);
            if (dest != i) {
                ledger.slots[dest] = ledger.slots[i];
                relocated += 1;
            }
        }
        for (write_idx..ledger.slots.len) |i| {
            ledger.slots[i] = SlotT{};
        }
        for (ledger.slots[0..write_idx]) |*slot| {
            if (slot.parent_slot) |old_parent| {
                slot.parent_slot = self.scratch_remap[old_parent];
            }
        }
        return relocated;
    }
};

/// Audits every branch refcount, page total, parent pointer, UTF-8 flag, and acyclicity invariant.
pub fn verifyLedgerInvariants(ledger: *const BranchLedger) InvariantError!void {
    if (ledger.used_physical_pages > ledger.config.max_physical_pages) {
        return error.PhysicalPageBudgetExceeded;
    }
    var active_count: u32 = 0;
    var sum_pages: u64 = 0;

    for (ledger.slots, 0..) |slot, i| {
        if (!slot.active) continue;
        active_count += 1;
        sum_pages += @as(u64, slot.node.delta_pages);

        if (slot.node.branch_id == NO_PARENT) return error.InvalidBranchId;
        if (!slot.node.anchor.utf8_safe_boundary) return error.UnsafeUtf8Boundary;
        for (ledger.slots[0..i]) |earlier| {
            if (earlier.active and earlier.node.branch_id == slot.node.branch_id) {
                return error.DuplicateBranchId;
            }
        }

        if (slot.parent_slot) |p_idx| {
            if (p_idx >= ledger.slots.len) return error.ParentSlotOutOfBounds;
            const parent = ledger.slots[p_idx];
            if (!parent.active) return error.ParentSlotInactive;
            if (parent.node.branch_id != slot.node.parent_branch_id) return error.ParentIdMismatch;
            if (!std.mem.eql(u8, &parent.node.weight_revision_sha, &slot.node.weight_revision_sha)) {
                return error.WeightRevisionMismatch;
            }
            if (slot.node.anchor.token_offset > parent.total_tokens or
                slot.total_tokens < slot.node.anchor.token_offset)
            {
                return error.AnchorOutOfBounds;
            }
            const parent_total = lineage.checkedTotalPages(
                parent.node.anchor.shared_pages,
                parent.node.delta_pages,
            ) catch return error.SharedPagesExceedParent;
            if (slot.node.anchor.shared_pages > parent_total) return error.SharedPagesExceedParent;

            var walk: ?u32 = p_idx;
            var hops: usize = 0;
            while (walk) |cur| {
                if (hops >= ledger.slots.len) return error.CycleDetected;
                if (cur >= ledger.slots.len) return error.ParentSlotOutOfBounds;
                if (!ledger.slots[cur].active) return error.ParentSlotInactive;
                walk = ledger.slots[cur].parent_slot;
                hops += 1;
            }
        } else {
            if (slot.node.parent_branch_id != NO_PARENT) return error.RootParentInvalid;
            if (slot.node.anchor.shared_pages != 0) return error.RootSharedPagesInvalid;
            lineage.validateRootPages(
                slot.node.anchor,
                slot.total_tokens,
                slot.node.delta_pages,
                slot.node.root_checkpoint_pages,
            ) catch return error.RootPagesInvalid;
        }

        var actual_children: u32 = 0;
        for (ledger.slots) |other| {
            if (other.active and other.parent_slot != null and other.parent_slot.? == @as(u32, @intCast(i))) {
                actual_children += 1;
            }
        }
        if (actual_children != slot.child_count) return error.ChildCountMismatch;
    }

    if (active_count != ledger.active_branches) return error.ActiveCountMismatch;
    if (sum_pages != @as(u64, ledger.used_physical_pages)) return error.PhysicalPageCountMismatch;
}

fn trailingActiveSpan(ledger: *const BranchLedger) u32 {
    var i = ledger.slots.len;
    while (i > 0) {
        i -= 1;
        if (ledger.slots[i].active) return @intCast(i + 1);
    }
    return 0;
}

fn containsId(ids: []const u64, target: u64) bool {
    for (ids) |id| {
        if (id == target) return true;
    }
    return false;
}
