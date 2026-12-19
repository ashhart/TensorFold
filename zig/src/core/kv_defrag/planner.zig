const std = @import("std");
const Allocator = std.mem.Allocator;

pub const PlanError = error{
    OutOfMemory,
    InvalidPageSize,
    DuplicateLogicalBlock,
};

pub const ValidateError = PlanError || error{
    OutOfRangePage,
    SourceNotOccupied,
    DestinationOccupied,
    PageInUse,
    DuplicateSource,
    DuplicateDestination,
    OverlappingMove,
    LogicalBlockMismatch,
    ZeroOnReclaimRequired,
    BudgetExceeded,
    CapacityOverflow,
    FreeRunRegression,
};

/// Metadata for an occupied physical KV slot in the fixed-size pool.
pub const SlotOccupant = struct {
    logical_block_id: u64,
    seq_lineage: u64,
    active_leases: u32 = 0,
    pinned: bool = false,
    content_digest: [32]u8 = @splat(0),

    /// Only unleased and unpinned pages may relocate during compaction.
    pub fn isMovable(self: SlotOccupant) bool {
        return self.active_leases == 0 and !self.pinned;
    }
};

pub const Slot = ?SlotOccupant;

/// Exact physical pool fragmentation snapshot with basis-point external fragmentation (0..10000).
pub const FragmentationMetrics = struct {
    total_pages: usize = 0,
    occupied_pages: usize = 0,
    free_pages: usize = 0,
    movable_pages: usize = 0,
    immovable_pages: usize = 0,
    free_runs: usize = 0,
    largest_contiguous_free_run: usize = 0,
    trailing_contiguous_free_run: usize = 0,
    external_fragmentation_bps: u16 = 0,
};

/// Explicit per-tick idle budget that bounds compaction work so decode never stalls.
pub const CompactionBudget = struct {
    max_moves_per_tick: usize,
    max_bytes_per_tick: u64,
    page_bytes: u64,

    /// Effective move limit constrained by both count and byte budgets.
    pub fn effectiveMoveCap(self: CompactionBudget) PlanError!usize {
        if (self.page_bytes == 0) return error.InvalidPageSize;
        const by_bytes = self.max_bytes_per_tick / self.page_bytes;
        const clamped: usize = @intCast(@min(by_bytes, std.math.maxInt(usize)));
        return @min(self.max_moves_per_tick, clamped);
    }
};

/// Atomic copy-then-flip-then-zero relocation step from a movable tail slot to a low free hole.
pub const MoveStep = struct {
    src_page: usize,
    dst_page: usize,
    logical_block_id: u64,
    must_zero_src: bool = true,
};

/// Deterministic compaction plan with before/projected-after fragmentation telemetry.
pub const CompactionPlan = struct {
    allocator: Allocator,
    moves: []MoveStep,
    before: FragmentationMetrics,
    projected_after: FragmentationMetrics,
    planned_bytes: u64,
    effective_move_cap: usize,
    budget_exhausted: bool,
    skipped_immovable: usize,

    pub fn deinit(self: *CompactionPlan) void {
        self.allocator.free(self.moves);
        self.* = undefined;
    }
};

/// Basis-point external fragmentation: 0 when unfragmented, 1..10000 when free space is split.
pub fn externalFragmentationBps(free_pages: usize, largest_contiguous_free_run: usize) u16 {
    if (free_pages == 0 or largest_contiguous_free_run >= free_pages) return 0;
    const non_largest: u128 = @as(u128, free_pages - largest_contiguous_free_run);
    const denom: u128 = @as(u128, free_pages);
    return @intCast((non_largest * 10_000 + denom - 1) / denom);
}

/// Computes exact pool occupancy, free-run geometry and external fragmentation in one pass.
pub fn computeMetrics(slots: []const Slot) FragmentationMetrics {
    var occupied: usize = 0;
    var free: usize = 0;
    var movable: usize = 0;
    var immovable: usize = 0;
    var free_runs: usize = 0;
    var current_run: usize = 0;
    var largest_run: usize = 0;

    for (slots) |slot| {
        if (slot) |occ| {
            occupied += 1;
            if (occ.isMovable()) {
                movable += 1;
            } else {
                immovable += 1;
            }
            current_run = 0;
        } else {
            free += 1;
            if (current_run == 0) free_runs += 1;
            current_run += 1;
            if (current_run > largest_run) largest_run = current_run;
        }
    }

    return .{
        .total_pages = slots.len,
        .occupied_pages = occupied,
        .free_pages = free,
        .movable_pages = movable,
        .immovable_pages = immovable,
        .free_runs = free_runs,
        .largest_contiguous_free_run = largest_run,
        .trailing_contiguous_free_run = current_run,
        .external_fragmentation_bps = externalFragmentationBps(free, largest_run),
    };
}

fn metricsFromOccupancy(occupied_mask: []const bool, base: FragmentationMetrics) FragmentationMetrics {
    var free_runs: usize = 0;
    var current_run: usize = 0;
    var largest_run: usize = 0;

    for (occupied_mask) |is_occupied| {
        if (is_occupied) {
            current_run = 0;
        } else {
            if (current_run == 0) free_runs += 1;
            current_run += 1;
            if (current_run > largest_run) largest_run = current_run;
        }
    }

    return .{
        .total_pages = base.total_pages,
        .occupied_pages = base.occupied_pages,
        .free_pages = base.free_pages,
        .movable_pages = base.movable_pages,
        .immovable_pages = base.immovable_pages,
        .free_runs = free_runs,
        .largest_contiguous_free_run = largest_run,
        .trailing_contiguous_free_run = current_run,
        .external_fragmentation_bps = externalFragmentationBps(base.free_pages, largest_run),
    };
}

/// Verifies that no two occupied physical slots claim the same logical block id.
pub fn validatePool(allocator: Allocator, slots: []const Slot) PlanError!void {
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(allocator);

    for (slots) |slot| {
        if (slot) |occ| {
            const gop = try seen.getOrPut(allocator, occ.logical_block_id);
            if (gop.found_existing) return error.DuplicateLogicalBlock;
        }
    }
}

fn hasMovablePairInRange(slots: []const Slot, start_lo: usize, start_hi: usize) bool {
    var lo = start_lo;
    var hi = start_hi;
    while (lo < hi) {
        while (lo < hi and slots[lo] != null) : (lo += 1) {}
        while (lo < hi) {
            if (slots[hi]) |occ| {
                if (occ.isMovable()) break;
            }
            hi -= 1;
        }
        if (lo < hi) return true;
    }
    return false;
}

fn freeRunLengths(occupied_mask: []const bool, lengths: []usize) usize {
    @memset(lengths, 0);
    var idx: usize = 0;
    var largest: usize = 0;
    while (idx < occupied_mask.len) {
        if (occupied_mask[idx]) {
            idx += 1;
            continue;
        }
        const start = idx;
        while (idx < occupied_mask.len and !occupied_mask[idx]) : (idx += 1) {}
        @memset(lengths[start..idx], idx - start);
        largest = @max(largest, idx - start);
    }
    return largest;
}

fn findMonotonicMove(
    slots: []const Slot,
    occupied_mask: []bool,
    lengths: []usize,
    largest: usize,
) ?MoveStep {
    for (slots, 0..) |slot, dst| {
        if (slot != null or occupied_mask[dst]) continue;
        occupied_mask[dst] = true;
        const remaining = freeRunLengths(occupied_mask, lengths);
        var src = slots.len;
        while (src > dst + 1) {
            src -= 1;
            const occ = slots[src] orelse continue;
            if (!occupied_mask[src] or !occ.isMovable()) continue;

            // Filling a destination splits its run; freeing a source joins only its adjacent free runs.
            const left = if (src > 0) lengths[src - 1] else 0;
            const right = if (src + 1 < slots.len) lengths[src + 1] else 0;
            if (@max(remaining, left + 1 + right) < largest) continue;
            occupied_mask[dst] = false;
            return .{ .src_page = src, .dst_page = dst, .logical_block_id = occ.logical_block_id };
        }
        occupied_mask[dst] = false;
    }
    return null;
}

/// Plans deterministic, active-lease-safe moves with a non-decreasing largest free run.
pub fn planCompaction(
    allocator: Allocator,
    slots: []const Slot,
    budget: CompactionBudget,
) PlanError!CompactionPlan {
    const cap = try budget.effectiveMoveCap();
    try validatePool(allocator, slots);
    const before = computeMetrics(slots);

    if (slots.len == 0 or before.external_fragmentation_bps == 0 or before.movable_pages == 0) {
        return .{
            .allocator = allocator,
            .moves = try allocator.alloc(MoveStep, 0),
            .before = before,
            .projected_after = before,
            .planned_bytes = 0,
            .effective_move_cap = cap,
            .budget_exhausted = false,
            .skipped_immovable = 0,
        };
    }

    if (cap == 0) {
        return .{
            .allocator = allocator,
            .moves = try allocator.alloc(MoveStep, 0),
            .before = before,
            .projected_after = before,
            .planned_bytes = 0,
            .effective_move_cap = 0,
            .budget_exhausted = hasMovablePairInRange(slots, 0, slots.len - 1),
            .skipped_immovable = 0,
        };
    }

    var moves: std.ArrayList(MoveStep) = .empty;
    errdefer moves.deinit(allocator);

    const occupied_mask = try allocator.alloc(bool, slots.len);
    defer allocator.free(occupied_mask);
    const lengths = try allocator.alloc(usize, slots.len);
    defer allocator.free(lengths);
    for (slots, 0..) |slot, idx| {
        occupied_mask[idx] = slot != null;
    }
    var projected_after = before;
    while (moves.items.len < cap and projected_after.external_fragmentation_bps != 0) {
        const step = findMonotonicMove(slots, occupied_mask, lengths, projected_after.largest_contiguous_free_run) orelse
            break;
        try moves.append(allocator, step);
        occupied_mask[step.src_page] = false;
        occupied_mask[step.dst_page] = true;
        projected_after = metricsFromOccupancy(occupied_mask, before);
    }
    const budget_exhausted = moves.items.len == cap and projected_after.external_fragmentation_bps != 0 and
        findMonotonicMove(slots, occupied_mask, lengths, projected_after.largest_contiguous_free_run) != null;
    const owned = try moves.toOwnedSlice(allocator);
    const planned_bytes = @as(u64, @intCast(owned.len)) * budget.page_bytes;

    return .{
        .allocator = allocator,
        .moves = owned,
        .before = before,
        .projected_after = projected_after,
        .planned_bytes = planned_bytes,
        .effective_move_cap = cap,
        .budget_exhausted = budget_exhausted,
        .skipped_immovable = before.immovable_pages,
    };
}

/// Checks bounds, leases, pins, disjointness, zeroing, budget and every prefix's largest free run.
pub fn validatePlan(
    allocator: Allocator,
    slots: []const Slot,
    moves: []const MoveStep,
    budget: ?CompactionBudget,
) ValidateError!void {
    if (budget) |b| {
        const cap = try b.effectiveMoveCap();
        if (moves.len > cap) return error.BudgetExceeded;
        const total_bytes = std.math.mul(u64, @as(u64, @intCast(moves.len)), b.page_bytes) catch
            return error.CapacityOverflow;
        if (total_bytes > b.max_bytes_per_tick) return error.BudgetExceeded;
    }

    const marks = try allocator.alloc(u8, slots.len);
    defer allocator.free(marks);
    @memset(marks, 0);

    for (moves) |step| {
        if (step.src_page >= slots.len or step.dst_page >= slots.len) return error.OutOfRangePage;
        if (step.src_page == step.dst_page) return error.OverlappingMove;
        if (!step.must_zero_src) return error.ZeroOnReclaimRequired;

        const occ = slots[step.src_page] orelse return error.SourceNotOccupied;
        if (!occ.isMovable()) return error.PageInUse;
        if (occ.logical_block_id != step.logical_block_id) return error.LogicalBlockMismatch;
        if (slots[step.dst_page] != null) return error.DestinationOccupied;

        if (marks[step.src_page] == 1) return error.DuplicateSource;
        if (marks[step.src_page] == 2) return error.OverlappingMove;
        marks[step.src_page] = 1;

        if (marks[step.dst_page] == 2) return error.DuplicateDestination;
        if (marks[step.dst_page] == 1) return error.OverlappingMove;
        marks[step.dst_page] = 2;
    }

    const occupied_mask = try allocator.alloc(bool, slots.len);
    defer allocator.free(occupied_mask);
    for (slots, 0..) |slot, idx| occupied_mask[idx] = slot != null;
    const before = computeMetrics(slots);
    var largest = before.largest_contiguous_free_run;
    for (moves) |step| {
        occupied_mask[step.src_page] = false;
        occupied_mask[step.dst_page] = true;
        const after = metricsFromOccupancy(occupied_mask, before);
        if (after.largest_contiguous_free_run < largest) return error.FreeRunRegression;
        largest = after.largest_contiguous_free_run;
    }
}
