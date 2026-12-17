const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const planner = @import("planner.zig");

pub const ExecError = planner.ValidateError || error{
    DigestMismatch,
    ReclaimedPageNotZeroed,
    LogicalInvarianceViolated,
    AuditOrderViolation,
};

/// Ordered phases enforced for every relocated physical KV page.
pub const StepPhase = enum(u8) {
    stage_copy = 1,
    pointer_flip = 2,
    zero_source = 3,
};

/// Per-phase execution trace record verified after every compaction pass.
pub const AuditEvent = struct {
    step_index: usize,
    phase: StepPhase,
    src_page: usize,
    dst_page: usize,
    logical_block_id: u64,
};

/// Bit-exact compaction receipt proving SHA-256 invariance, zero-on-reclaim and metric transitions.
pub const ExecutionReceipt = struct {
    moves_applied: usize,
    bytes_copied: u64,
    bytes_zeroed: u64,
    logical_sha_before: [Sha256.digest_length]u8,
    logical_sha_after: [Sha256.digest_length]u8,
    metrics_before: planner.FragmentationMetrics,
    metrics_after: planner.FragmentationMetrics,
    reclaimed_pages_all_zero: bool,
    audit_events_verified: usize,
};

const LogicalEntry = struct {
    logical_block_id: u64,
    page_idx: usize,
};

fn logicalEntryLessThan(_: void, a: LogicalEntry, b: LogicalEntry) bool {
    return a.logical_block_id < b.logical_block_id;
}

/// Computes the SHA-256 digest of a raw KV page byte slice.
pub fn sha256Bytes(bytes: []const u8) [Sha256.digest_length]u8 {
    var hasher = Sha256.init(.{});
    hasher.update(bytes);
    var out: [Sha256.digest_length]u8 = undefined;
    hasher.final(&out);
    return out;
}

/// Simulated fixed-page physical KV store supporting atomic copy-flip-zero compaction.
pub const SimulatedPageStore = struct {
    allocator: Allocator,
    total_pages: usize,
    page_bytes: usize,
    slots: []planner.Slot,
    backing: []u8,
    staging: []u8,

    pub fn init(allocator: Allocator, total_pages: usize, page_bytes: usize) ExecError!SimulatedPageStore {
        if (page_bytes == 0) return error.InvalidPageSize;
        const backing_bytes = std.math.mul(usize, total_pages, page_bytes) catch
            return error.CapacityOverflow;

        const slots = try allocator.alloc(planner.Slot, total_pages);
        errdefer allocator.free(slots);
        @memset(slots, null);

        const backing = try allocator.alloc(u8, backing_bytes);
        errdefer allocator.free(backing);
        @memset(backing, 0);

        const staging = try allocator.alloc(u8, page_bytes);
        errdefer allocator.free(staging);
        @memset(staging, 0);

        return .{
            .allocator = allocator,
            .total_pages = total_pages,
            .page_bytes = page_bytes,
            .slots = slots,
            .backing = backing,
            .staging = staging,
        };
    }

    pub fn deinit(self: *SimulatedPageStore) void {
        self.allocator.free(self.staging);
        self.allocator.free(self.backing);
        self.allocator.free(self.slots);
        self.* = undefined;
    }

    fn pageRange(self: *const SimulatedPageStore, page_idx: usize) ExecError!struct { start: usize, end: usize } {
        if (page_idx >= self.total_pages) return error.OutOfRangePage;
        const start = page_idx * self.page_bytes;
        return .{ .start = start, .end = start + self.page_bytes };
    }

    pub fn pageSlice(self: *const SimulatedPageStore, page_idx: usize) ExecError![]const u8 {
        const range = try self.pageRange(page_idx);
        return self.backing[range.start..range.end];
    }

    pub fn pageSliceMut(self: *SimulatedPageStore, page_idx: usize) ExecError![]u8 {
        const range = try self.pageRange(page_idx);
        return self.backing[range.start..range.end];
    }

    /// Populates a free physical slot with exact KV bytes and records its SHA-256 content digest.
    pub fn writeBlock(
        self: *SimulatedPageStore,
        page_idx: usize,
        logical_block_id: u64,
        seq_lineage: u64,
        active_leases: u32,
        pinned: bool,
        payload: []const u8,
    ) ExecError!void {
        if (page_idx >= self.total_pages) return error.OutOfRangePage;
        if (payload.len != self.page_bytes) return error.InvalidPageSize;
        if (self.slots[page_idx] != null) return error.DestinationOccupied;

        for (self.slots) |slot| {
            if (slot) |occ| {
                if (occ.logical_block_id == logical_block_id) return error.DuplicateLogicalBlock;
            }
        }

        const dst = try self.pageSliceMut(page_idx);
        @memcpy(dst, payload);
        self.slots[page_idx] = .{
            .logical_block_id = logical_block_id,
            .seq_lineage = seq_lineage,
            .active_leases = active_leases,
            .pinned = pinned,
            .content_digest = sha256Bytes(payload),
        };
    }

    pub fn setLeases(self: *SimulatedPageStore, page_idx: usize, active_leases: u32) ExecError!void {
        if (page_idx >= self.total_pages) return error.OutOfRangePage;
        if (self.slots[page_idx]) |*occ| {
            occ.active_leases = active_leases;
        } else {
            return error.SourceNotOccupied;
        }
    }

    pub fn setPinned(self: *SimulatedPageStore, page_idx: usize, pinned: bool) ExecError!void {
        if (page_idx >= self.total_pages) return error.OutOfRangePage;
        if (self.slots[page_idx]) |*occ| {
            occ.pinned = pinned;
        } else {
            return error.SourceNotOccupied;
        }
    }

    /// Frees an unleased, unpinned physical slot and zeroes its backing memory on reclaim.
    pub fn freePageZeroed(self: *SimulatedPageStore, page_idx: usize) ExecError!void {
        if (page_idx >= self.total_pages) return error.OutOfRangePage;
        const occ = self.slots[page_idx] orelse return error.SourceNotOccupied;
        if (!occ.isMovable()) return error.PageInUse;
        self.slots[page_idx] = null;
        const dst = try self.pageSliceMut(page_idx);
        @memset(dst, 0);
    }

    /// Returns true iff every byte in the physical page backing store is zero (0x00).
    pub fn isPageZeroed(self: *const SimulatedPageStore, page_idx: usize) ExecError!bool {
        const bytes = try self.pageSlice(page_idx);
        for (bytes) |byte| {
            if (byte != 0) return false;
        }
        return true;
    }

    /// Returns true iff every byte in the staging buffer is zero (0x00).
    pub fn isStagingZeroed(self: *const SimulatedPageStore) bool {
        for (self.staging) |byte| {
            if (byte != 0) return false;
        }
        return true;
    }

    /// Finds the current physical page index holding `logical_block_id`, or null if absent.
    pub fn findLogicalBlock(self: *const SimulatedPageStore, logical_block_id: u64) ?usize {
        for (self.slots, 0..) |slot, idx| {
            if (slot) |occ| {
                if (occ.logical_block_id == logical_block_id) return idx;
            }
        }
        return null;
    }

    pub fn metrics(self: *const SimulatedPageStore) planner.FragmentationMetrics {
        return planner.computeMetrics(self.slots);
    }

    fn logicalContentSha256WithScratch(
        self: *const SimulatedPageStore,
        scratch: []LogicalEntry,
    ) ExecError![Sha256.digest_length]u8 {
        var count: usize = 0;
        for (self.slots, 0..) |slot, idx| {
            if (slot) |occ| {
                scratch[count] = .{
                    .logical_block_id = occ.logical_block_id,
                    .page_idx = idx,
                };
                count += 1;
            }
        }

        const active = scratch[0..count];
        std.mem.sort(LogicalEntry, active, {}, logicalEntryLessThan);

        var hasher = Sha256.init(.{});
        var count_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &count_le, @as(u64, @intCast(count)), .little);
        hasher.update(&count_le);

        for (active) |entry| {
            const occ = self.slots[entry.page_idx].?;
            const bytes = try self.pageSlice(entry.page_idx);
            const actual_digest = sha256Bytes(bytes);
            if (!std.mem.eql(u8, &actual_digest, &occ.content_digest)) {
                return error.DigestMismatch;
            }

            var id_le: [8]u8 = undefined;
            var lineage_le: [8]u8 = undefined;
            std.mem.writeInt(u64, &id_le, occ.logical_block_id, .little);
            std.mem.writeInt(u64, &lineage_le, occ.seq_lineage, .little);
            hasher.update(&id_le);
            hasher.update(&lineage_le);
            hasher.update(&occ.content_digest);
            hasher.update(bytes);
        }

        var out: [Sha256.digest_length]u8 = undefined;
        hasher.final(&out);
        return out;
    }

    /// Computes SHA-256 over all occupied logical blocks in sorted logical_block_id order.
    pub fn logicalContentSha256(
        self: *const SimulatedPageStore,
        allocator: Allocator,
    ) ExecError![Sha256.digest_length]u8 {
        const scratch = try allocator.alloc(LogicalEntry, self.total_pages);
        defer allocator.free(scratch);
        return self.logicalContentSha256WithScratch(scratch);
    }

    /// Applies moves via atomic stage-copy -> pointer-flip -> zero-source and verifies SHA-256 invariance.
    pub fn executePlan(
        self: *SimulatedPageStore,
        allocator: Allocator,
        moves: []const planner.MoveStep,
        budget: ?planner.CompactionBudget,
    ) ExecError!ExecutionReceipt {
        if (budget) |b| {
            if (b.page_bytes != self.page_bytes) return error.InvalidPageSize;
        }
        try planner.validatePool(allocator, self.slots);
        try planner.validatePlan(allocator, self.slots, moves, budget);

        const sort_scratch = try allocator.alloc(LogicalEntry, self.total_pages);
        defer allocator.free(sort_scratch);

        const audit_len = std.math.mul(usize, moves.len, 3) catch return error.CapacityOverflow;
        const audit = try allocator.alloc(AuditEvent, audit_len);
        defer allocator.free(audit);

        const bytes_copied = std.math.mul(u64, @as(u64, @intCast(moves.len)), @as(u64, @intCast(self.page_bytes))) catch
            return error.CapacityOverflow;

        const metrics_before = self.metrics();
        const sha_before = try self.logicalContentSha256WithScratch(sort_scratch);

        var audit_pos: usize = 0;
        for (moves, 0..) |step, step_idx| {
            const occ = self.slots[step.src_page].?;
            const src_bytes = try self.pageSliceMut(step.src_page);
            const dst_bytes = try self.pageSliceMut(step.dst_page);

            // Phase 1: stage-copy source bytes through staging buffer into destination page.
            @memcpy(self.staging, src_bytes);
            @memcpy(dst_bytes, self.staging);
            const staged_digest = sha256Bytes(dst_bytes);
            if (!std.mem.eql(u8, &staged_digest, &occ.content_digest)) {
                @memset(dst_bytes, 0);
                @memset(self.staging, 0);
                return error.DigestMismatch;
            }
            audit[audit_pos] = .{
                .step_index = step_idx,
                .phase = .stage_copy,
                .src_page = step.src_page,
                .dst_page = step.dst_page,
                .logical_block_id = step.logical_block_id,
            };
            audit_pos += 1;

            // Phase 2: atomic metadata pointer-flip from src_page to dst_page.
            self.slots[step.dst_page] = occ;
            self.slots[step.src_page] = null;
            audit[audit_pos] = .{
                .step_index = step_idx,
                .phase = .pointer_flip,
                .src_page = step.src_page,
                .dst_page = step.dst_page,
                .logical_block_id = step.logical_block_id,
            };
            audit_pos += 1;

            // Phase 3: zero-fill vacated source page and staging buffer to uphold zero-on-reclaim.
            @memset(src_bytes, 0);
            @memset(self.staging, 0);
            audit[audit_pos] = .{
                .step_index = step_idx,
                .phase = .zero_source,
                .src_page = step.src_page,
                .dst_page = step.dst_page,
                .logical_block_id = step.logical_block_id,
            };
            audit_pos += 1;
        }

        if (audit_pos != audit_len) return error.AuditOrderViolation;
        for (moves, 0..) |step, step_idx| {
            const base = step_idx * 3;
            const e0 = audit[base];
            const e1 = audit[base + 1];
            const e2 = audit[base + 2];
            if (e0.step_index != step_idx or e1.step_index != step_idx or e2.step_index != step_idx) {
                return error.AuditOrderViolation;
            }
            if (e0.phase != .stage_copy or e1.phase != .pointer_flip or e2.phase != .zero_source) {
                return error.AuditOrderViolation;
            }
            if (self.slots[step.src_page] != null) return error.ReclaimedPageNotZeroed;
            if (!try self.isPageZeroed(step.src_page)) return error.ReclaimedPageNotZeroed;
        }
        if (!self.isStagingZeroed()) return error.ReclaimedPageNotZeroed;

        const sha_after = try self.logicalContentSha256WithScratch(sort_scratch);
        if (!std.mem.eql(u8, &sha_before, &sha_after)) {
            return error.LogicalInvarianceViolated;
        }

        return .{
            .moves_applied = moves.len,
            .bytes_copied = bytes_copied,
            .bytes_zeroed = bytes_copied,
            .logical_sha_before = sha_before,
            .logical_sha_after = sha_after,
            .metrics_before = metrics_before,
            .metrics_after = self.metrics(),
            .reclaimed_pages_all_zero = true,
            .audit_events_verified = audit_pos,
        };
    }
};

/// Plans and executes one bounded compaction tick against `store`.
pub fn compactTick(
    store: *SimulatedPageStore,
    allocator: Allocator,
    budget: planner.CompactionBudget,
) ExecError!ExecutionReceipt {
    var plan = try planner.planCompaction(allocator, store.slots, budget);
    defer plan.deinit();
    return store.executePlan(allocator, plan.moves, budget);
}
