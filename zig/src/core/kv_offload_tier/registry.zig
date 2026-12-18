//! Deterministic LRU/priority KV offload eviction registry with active-transfer lease protection.

const std = @import("std");
const Allocator = std.mem.Allocator;
const envelope = @import("envelope.zig");
const types = @import("registry_types.zig");

pub const SpillKey = types.SpillKey;
pub const KvDtype = types.KvDtype;
pub const MissReason = types.MissReason;
pub const Priority = types.Priority;
pub const LeaseDirection = types.LeaseDirection;
pub const EntryState = types.EntryState;
pub const TransferLease = types.TransferLease;
pub const EvictionDecision = types.EvictionDecision;
pub const BeginSpillOutcome = types.BeginSpillOutcome;
pub const BeginRestoreOutcome = types.BeginRestoreOutcome;
pub const EvictKeyResult = types.EvictKeyResult;
pub const RegistryConfig = types.RegistryConfig;
pub const RegistryTelemetry = types.RegistryTelemetry;
pub const EntryView = types.EntryView;

const Entry = types.Entry;
const LeaseTarget = types.LeaseTarget;
const VictimCandidate = types.VictimCandidate;
const victimLessThan = types.victimLessThan;
const higherPriority = types.higherPriority;

/// Tracks offloaded KV pages, enforces strict byte budgets, and blocks eviction during active transfers.
pub const EvictionRegistry = struct {
    allocator: Allocator,
    config: RegistryConfig,
    entries: std.AutoHashMapUnmanaged(SpillKey, Entry) = .empty,
    active_leases: std.AutoHashMapUnmanaged(u64, LeaseTarget) = .empty,
    resident_bytes: u64 = 0,
    reserved_inflight_bytes: u64 = 0,
    access_clock: u64 = 0,
    next_lease_id: u64 = 0,
    next_generation: u64 = 0,
    telemetry: RegistryTelemetry = .{},

    pub fn init(allocator: Allocator, config: RegistryConfig) EvictionRegistry {
        return .{ .allocator = allocator, .config = config };
    }

    pub fn deinit(self: *EvictionRegistry) void {
        self.entries.deinit(self.allocator);
        self.active_leases.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn entryCount(self: *const EvictionRegistry) usize {
        return self.entries.count();
    }

    pub fn activeLeaseCount(self: *const EvictionRegistry) usize {
        return self.active_leases.count();
    }

    pub fn totalTrackedBytes(self: *const EvictionRegistry) u64 {
        return self.resident_bytes +| self.reserved_inflight_bytes;
    }

    pub fn isResident(self: *const EvictionRegistry, key: SpillKey) bool {
        const entry = self.entries.get(key) orelse return false;
        return entry.state == .resident;
    }

    pub fn isVerifiedResident(
        self: *const EvictionRegistry,
        key: SpillKey,
        kv_dtype: KvDtype,
        encoded_bytes: u64,
    ) bool {
        const entry = self.entries.get(key) orelse return false;
        return entry.state == .resident and entry.verified and
            entry.kv_dtype == kv_dtype and entry.disk_bytes == encoded_bytes;
    }

    pub fn isActiveSpillLease(self: *const EvictionRegistry, lease: TransferLease) bool {
        const rec = self.validateLease(lease, .spill) catch return false;
        const entry = self.entries.get(rec.key) orelse return false;
        return entry.generation == rec.generation and entry.spill_leases > 0;
    }

    pub fn hasActiveTransfer(self: *const EvictionRegistry, key: SpillKey) bool {
        const entry = self.entries.get(key) orelse return false;
        return entry.hasActiveLease();
    }

    pub fn entryLeaseCount(self: *const EvictionRegistry, key: SpillKey) u64 {
        const entry = self.entries.get(key) orelse return 0;
        return @as(u64, entry.spill_leases) + @as(u64, entry.restore_leases);
    }

    pub fn getView(self: *const EvictionRegistry, key: SpillKey) ?EntryView {
        const e = self.entries.get(key) orelse return null;
        return .{
            .disk_bytes = e.disk_bytes,
            .reserved_bytes = e.reserved_bytes,
            .kv_dtype = e.kv_dtype,
            .priority = e.priority,
            .last_access_tick = e.last_access_tick,
            .generation = e.generation,
            .spill_leases = e.spill_leases,
            .restore_leases = e.restore_leases,
            .state = e.state,
            .verified = e.verified,
        };
    }

    fn maxEncodedPageBytes(self: *const EvictionRegistry) u64 {
        return envelope.encodedSize(self.config.max_page_bytes) catch std.math.maxInt(u64);
    }

    fn checkCounters(self: *const EvictionRegistry) error{CounterOverflow}!void {
        if (self.access_clock == std.math.maxInt(u64)) return error.CounterOverflow;
        if (self.next_lease_id == std.math.maxInt(u64)) return error.CounterOverflow;
        if (self.next_generation == std.math.maxInt(u64)) return error.CounterOverflow;
    }

    fn nextTickAssumeRoom(self: *EvictionRegistry) u64 {
        self.access_clock += 1;
        return self.access_clock;
    }

    fn nextLeaseIdAssumeRoom(self: *EvictionRegistry) u64 {
        self.next_lease_id += 1;
        return self.next_lease_id;
    }

    fn nextGenAssumeRoom(self: *EvictionRegistry) u64 {
        self.next_generation += 1;
        return self.next_generation;
    }

    /// Registers a pre-existing on-disk page discovered during store startup before budget trimming.
    pub fn registerScannedResident(
        self: *EvictionRegistry,
        key: SpillKey,
        kv_dtype: KvDtype,
        disk_bytes: u64,
        priority: Priority,
    ) !void {
        try self.checkCounters();
        const existing_bytes: u64 = if (self.entries.get(key)) |e| e.disk_bytes else 0;
        const new_resident = std.math.add(u64, self.resident_bytes - existing_bytes, disk_bytes) catch {
            return error.ByteCounterOverflow;
        };
        if (!self.entries.contains(key)) try self.entries.ensureUnusedCapacity(self.allocator, 1);
        const tick = self.nextTickAssumeRoom();
        const gen = self.nextGenAssumeRoom();
        self.entries.putAssumeCapacity(key, .{
            .disk_bytes = disk_bytes,
            .reserved_bytes = 0,
            .kv_dtype = kv_dtype,
            .priority = priority,
            .last_access_tick = tick,
            .generation = gen,
            .spill_leases = 0,
            .restore_leases = 0,
            .state = .resident,
            .verified = false,
        });
        self.resident_bytes = new_resident;
    }

    fn planVictimsForLimit(
        self: *const EvictionRegistry,
        allocator: Allocator,
        exclude: ?SpillKey,
        extra_bytes: u64,
        target_max: u64,
    ) !struct { victims: std.ArrayList(VictimCandidate), fits: bool, saw_leased: bool } {
        var candidates: std.ArrayList(VictimCandidate) = .empty;
        errdefer candidates.deinit(allocator);
        var saw_leased = false;
        var base_bytes: u128 = @as(u128, self.resident_bytes) + @as(u128, self.reserved_inflight_bytes);
        if (exclude) |skip| {
            if (self.entries.get(skip)) |e| {
                base_bytes -= (@as(u128, e.disk_bytes) + @as(u128, e.reserved_bytes));
            }
        }
        const needed_total: u128 = base_bytes + @as(u128, extra_bytes);
        if (needed_total <= target_max) {
            return .{ .victims = candidates, .fits = true, .saw_leased = false };
        }
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            if (exclude) |skip| {
                if (std.mem.eql(u8, &kv.key_ptr.*, &skip)) continue;
            }
            const e = kv.value_ptr.*;
            if (e.hasActiveLease()) {
                saw_leased = true;
                continue;
            }
            try candidates.append(allocator, .{
                .key = kv.key_ptr.*,
                .disk_bytes = e.disk_bytes,
                .priority = e.priority,
                .last_access_tick = e.last_access_tick,
            });
        }
        std.mem.sort(VictimCandidate, candidates.items, {}, victimLessThan);
        var remaining = needed_total;
        var take: usize = 0;
        for (candidates.items) |cand| {
            if (remaining <= target_max) break;
            remaining -= cand.disk_bytes;
            take += 1;
        }
        candidates.shrinkRetainingCapacity(take);
        return .{ .victims = candidates, .fits = remaining <= target_max, .saw_leased = saw_leased };
    }

    fn applyVictims(
        self: *EvictionRegistry,
        victims: []const VictimCandidate,
        victims_out: ?*std.ArrayList(EvictionDecision),
        out_allocator: Allocator,
    ) !void {
        if (victims_out) |out| {
            try out.ensureUnusedCapacity(out_allocator, victims.len);
        }
        for (victims) |v| {
            if (self.entries.fetchRemove(v.key)) |removed| {
                self.resident_bytes -= removed.value.disk_bytes;
                self.telemetry.evictions += 1;
                self.telemetry.bytes_evicted +|= removed.value.disk_bytes;
                if (victims_out) |out| {
                    out.appendAssumeCapacity(.{
                        .key = v.key,
                        .disk_bytes = removed.value.disk_bytes,
                        .priority = removed.value.priority,
                        .last_access_tick = removed.value.last_access_tick,
                    });
                }
            }
        }
    }

    /// Evicts unleased cold entries until tracked usage fits within `config.max_bytes`.
    pub fn evictToBudget(
        self: *EvictionRegistry,
        victims_out: ?*std.ArrayList(EvictionDecision),
        out_allocator: Allocator,
    ) !usize {
        var plan = try self.planVictimsForLimit(self.allocator, null, 0, self.config.max_bytes);
        defer plan.victims.deinit(self.allocator);
        if (!plan.fits and plan.saw_leased) self.telemetry.evict_refused_active_lease += 1;
        const count = plan.victims.items.len;
        try self.applyVictims(plan.victims.items, victims_out, out_allocator);
        return count;
    }

    /// Attempts to evict one specific key; refuses immediately if any spill or restore lease is active.
    pub fn tryEvictKey(self: *EvictionRegistry, key: SpillKey) EvictKeyResult {
        const entry = self.entries.get(key) orelse return .not_found;
        if (entry.hasActiveLease()) {
            self.telemetry.evict_refused_active_lease += 1;
            return .refused_active_lease;
        }
        const removed = self.entries.fetchRemove(key).?;
        self.resident_bytes -= removed.value.disk_bytes;
        self.telemetry.evictions += 1;
        self.telemetry.bytes_evicted +|= removed.value.disk_bytes;
        return .evicted;
    }

    /// Reserves byte budget, evicts unleased victims if needed, and issues a spill lease atomically.
    pub fn beginSpill(
        self: *EvictionRegistry,
        key: SpillKey,
        kv_dtype: KvDtype,
        encoded_bytes: u64,
        priority: Priority,
        victims_out: ?*std.ArrayList(EvictionDecision),
        out_allocator: Allocator,
    ) !BeginSpillOutcome {
        if (encoded_bytes > self.maxEncodedPageBytes()) return .oversized_page;
        if (self.config.max_bytes == 0 or encoded_bytes > self.config.max_bytes) {
            self.telemetry.budget_exhausted += 1;
            return .budget_exhausted;
        }
        try self.checkCounters();
        if (self.entries.getPtr(key)) |existing| {
            if (existing.spill_leases > 0) return .spill_in_flight;
            if (existing.state == .resident and existing.verified and
                existing.disk_bytes == encoded_bytes and existing.kv_dtype == kv_dtype)
            {
                existing.priority = higherPriority(existing.priority, priority);
                existing.last_access_tick = self.nextTickAssumeRoom();
                return .already_resident;
            }
            if (existing.restore_leases > 0) return .spill_in_flight;
        }
        var plan = try self.planVictimsForLimit(self.allocator, key, encoded_bytes, self.config.max_bytes);
        defer plan.victims.deinit(self.allocator);
        if (!plan.fits) {
            if (plan.saw_leased) self.telemetry.evict_refused_active_lease += 1;
            self.telemetry.budget_exhausted += 1;
            return .budget_exhausted;
        }
        if (plan.saw_leased and plan.victims.items.len > 0) {
            self.telemetry.evict_refused_active_lease += 1;
        }
        if (!self.entries.contains(key)) try self.entries.ensureUnusedCapacity(self.allocator, 1);
        try self.active_leases.ensureUnusedCapacity(self.allocator, 1);
        try self.applyVictims(plan.victims.items, victims_out, out_allocator);
        const tick = self.nextTickAssumeRoom();
        const lease_id = self.nextLeaseIdAssumeRoom();
        const gen = self.nextGenAssumeRoom();
        const prev_disk = if (self.entries.get(key)) |e| e.disk_bytes else 0;
        self.resident_bytes -= prev_disk;
        self.entries.putAssumeCapacity(key, .{
            .disk_bytes = 0,
            .reserved_bytes = encoded_bytes,
            .kv_dtype = kv_dtype,
            .priority = priority,
            .last_access_tick = tick,
            .generation = gen,
            .spill_leases = 1,
            .restore_leases = 0,
            .state = .spilling,
            .verified = false,
        });
        self.reserved_inflight_bytes += encoded_bytes;
        self.active_leases.putAssumeCapacity(lease_id, .{
            .key = key,
            .generation = gen,
            .direction = .spill,
            .reserved_bytes = encoded_bytes,
        });
        self.telemetry.spills_begun += 1;
        return .{ .leased = .{
            .key = key,
            .lease_id = lease_id,
            .generation = gen,
            .direction = .spill,
            .reserved_bytes = encoded_bytes,
        } };
    }

    fn validateLease(self: *const EvictionRegistry, lease: TransferLease, want_dir: LeaseDirection) !LeaseTarget {
        const rec = self.active_leases.get(lease.lease_id) orelse return error.InvalidOrReleasedLease;
        if (rec.direction != want_dir or
            rec.generation != lease.generation or
            rec.reserved_bytes != lease.reserved_bytes or
            !std.mem.eql(u8, &rec.key, &lease.key))
        {
            return error.InvalidOrReleasedLease;
        }
        return rec;
    }

    fn checkSpillCommit(
        self: *EvictionRegistry,
        lease: TransferLease,
        expected_dtype: ?KvDtype,
        actual_disk_bytes: u64,
    ) !struct { rec: LeaseTarget, entry: *Entry } {
        const rec = self.validateLease(lease, .spill) catch |err| {
            self.telemetry.stale_lease_rejections += 1;
            return err;
        };
        const entry = self.entries.getPtr(rec.key) orelse {
            self.telemetry.stale_lease_rejections += 1;
            return error.InvalidOrReleasedLease;
        };
        if (entry.generation != rec.generation or entry.spill_leases == 0) {
            self.telemetry.stale_lease_rejections += 1;
            return error.InvalidOrReleasedLease;
        }
        if (expected_dtype) |want_dtype| {
            if (want_dtype != entry.kv_dtype) return error.DtypeMismatch;
            if (actual_disk_bytes != rec.reserved_bytes) return error.PayloadLengthMismatch;
        }
        if (self.access_clock == std.math.maxInt(u64)) return error.CounterOverflow;
        const new_total = (@as(u128, self.resident_bytes) + @as(u128, self.reserved_inflight_bytes)) -
            @as(u128, rec.reserved_bytes) + @as(u128, actual_disk_bytes);
        if (new_total > self.config.max_bytes) return error.BudgetExceeded;
        return .{ .rec = rec, .entry = entry };
    }

    /// Validates an active spill lease, dtype, exact byte size, counters, and budget before disk writes.
    pub fn preflightCommitSpill(
        self: *EvictionRegistry,
        lease: TransferLease,
        kv_dtype: KvDtype,
        actual_disk_bytes: u64,
    ) !void {
        _ = try self.checkSpillCommit(lease, kv_dtype, actual_disk_bytes);
    }

    /// Commits a finished spill transfer, promoting the entry to resident and releasing its spill lease.
    pub fn commitSpill(self: *EvictionRegistry, lease: TransferLease, actual_disk_bytes: u64) !void {
        const checked = try self.checkSpillCommit(lease, null, actual_disk_bytes);
        _ = self.active_leases.remove(lease.lease_id);
        checked.entry.spill_leases -= 1;
        checked.entry.reserved_bytes -= checked.rec.reserved_bytes;
        self.reserved_inflight_bytes -= checked.rec.reserved_bytes;
        self.resident_bytes = (self.resident_bytes - checked.entry.disk_bytes) + actual_disk_bytes;
        checked.entry.disk_bytes = actual_disk_bytes;
        checked.entry.state = .resident;
        checked.entry.verified = true;
        checked.entry.last_access_tick = self.nextTickAssumeRoom();
        self.telemetry.spills_committed += 1;
    }

    /// Aborts a failed or cancelled spill transfer, freeing its reserved budget and cleaning uncommitted state.
    pub fn abortSpill(self: *EvictionRegistry, lease: TransferLease) !void {
        const rec = self.validateLease(lease, .spill) catch |err| {
            self.telemetry.stale_lease_rejections += 1;
            return err;
        };
        const entry = self.entries.getPtr(rec.key) orelse return error.InvalidOrReleasedLease;
        if (entry.generation != rec.generation or entry.spill_leases == 0) return error.InvalidOrReleasedLease;
        _ = self.active_leases.remove(lease.lease_id);
        entry.spill_leases -= 1;
        entry.reserved_bytes -= rec.reserved_bytes;
        self.reserved_inflight_bytes -= rec.reserved_bytes;
        if (entry.state == .spilling and !entry.hasActiveLease()) {
            _ = self.entries.remove(rec.key);
        }
        self.telemetry.spills_aborted += 1;
    }

    /// Acquires a reference-counted restore lease preventing eviction while bytes are read from the tier.
    pub fn beginRestore(self: *EvictionRegistry, key: SpillKey) !BeginRestoreOutcome {
        const entry = self.entries.getPtr(key) orelse return .{ .miss = .not_found };
        switch (entry.state) {
            .spilling => return .{ .miss = .not_resident },
            .quarantined => return .{ .miss = .quarantined },
            .resident => {},
        }
        try self.checkCounters();
        if (entry.restore_leases == std.math.maxInt(u32)) return error.LeaseCountOverflow;
        try self.active_leases.ensureUnusedCapacity(self.allocator, 1);
        const lease_id = self.nextLeaseIdAssumeRoom();
        entry.restore_leases += 1;
        self.active_leases.putAssumeCapacity(lease_id, .{
            .key = key,
            .generation = entry.generation,
            .direction = .restore,
            .reserved_bytes = 0,
        });
        self.telemetry.restores_begun += 1;
        return .{ .leased = .{
            .key = key,
            .lease_id = lease_id,
            .generation = entry.generation,
            .direction = .restore,
            .reserved_bytes = 0,
        } };
    }

    /// Validates that `lease` is a live restore lease for an existing entry generation before reading disk.
    pub fn validateRestoreLease(self: *EvictionRegistry, lease: TransferLease) error{InvalidOrReleasedLease}!void {
        const rec = self.validateLease(lease, .restore) catch {
            self.telemetry.stale_lease_rejections += 1;
            return error.InvalidOrReleasedLease;
        };
        const entry = self.entries.get(rec.key) orelse {
            self.telemetry.stale_lease_rejections += 1;
            return error.InvalidOrReleasedLease;
        };
        if (entry.generation != rec.generation or entry.restore_leases == 0) {
            self.telemetry.stale_lease_rejections += 1;
            return error.InvalidOrReleasedLease;
        }
    }

    /// Releases a restore lease and reports true when a deferred quarantine entry is now ready to unlink.
    pub fn endRestore(self: *EvictionRegistry, lease: TransferLease, verified_dtype: ?KvDtype) !bool {
        const rec = self.validateLease(lease, .restore) catch |err| {
            self.telemetry.stale_lease_rejections += 1;
            return err;
        };
        const entry = self.entries.getPtr(rec.key) orelse return error.InvalidOrReleasedLease;
        if (entry.generation != rec.generation or entry.restore_leases == 0) return error.InvalidOrReleasedLease;
        if (verified_dtype) |dtype| {
            if (entry.state == .resident) {
                if (self.access_clock == std.math.maxInt(u64)) return error.CounterOverflow;
                entry.last_access_tick = self.nextTickAssumeRoom();
                entry.kv_dtype = dtype;
                entry.verified = true;
            }
        }
        _ = self.active_leases.remove(lease.lease_id);
        entry.restore_leases -= 1;
        self.telemetry.restores_completed += 1;
        if (entry.state == .quarantined and !entry.hasActiveLease()) {
            self.resident_bytes -= entry.disk_bytes;
            _ = self.entries.remove(rec.key);
            return true;
        }
        return false;
    }

    /// Releases a restore lease after detecting on-disk corruption; removes immediately only once leases drain.
    pub fn quarantineOnCorrupt(self: *EvictionRegistry, lease: TransferLease) !bool {
        const rec = self.validateLease(lease, .restore) catch |err| {
            self.telemetry.stale_lease_rejections += 1;
            return err;
        };
        const entry = self.entries.getPtr(rec.key) orelse return error.InvalidOrReleasedLease;
        if (entry.generation != rec.generation or entry.restore_leases == 0) return error.InvalidOrReleasedLease;
        _ = self.active_leases.remove(lease.lease_id);
        entry.restore_leases -= 1;
        self.telemetry.restores_completed += 1;
        if (entry.state != .quarantined) {
            entry.state = .quarantined;
            entry.verified = false;
            self.telemetry.quarantined_entries += 1;
        }
        if (!entry.hasActiveLease()) {
            self.resident_bytes -= entry.disk_bytes;
            _ = self.entries.remove(rec.key);
            return true;
        }
        return false;
    }

    /// Verifies exact accounting, lease refcounts, and byte-budget invariants across all entries.
    pub fn verifyInvariants(self: *const EvictionRegistry, enforce_budget: bool) !void {
        var sum_resident: u64 = 0;
        var sum_reserved: u64 = 0;
        var sum_leases: usize = 0;
        var eit = self.entries.iterator();
        while (eit.next()) |kv| {
            const e = kv.value_ptr.*;
            sum_resident = try std.math.add(u64, sum_resident, e.disk_bytes);
            sum_reserved = try std.math.add(u64, sum_reserved, e.reserved_bytes);
            sum_leases += e.spill_leases + e.restore_leases;
            if (e.state == .spilling and e.spill_leases == 0) return error.InvariantBroken;
            if (e.state == .quarantined and !e.hasActiveLease()) return error.InvariantBroken;
            if (e.spill_leases > 1) return error.InvariantBroken;
        }
        if (sum_resident != self.resident_bytes) return error.InvariantBroken;
        if (sum_reserved != self.reserved_inflight_bytes) return error.InvariantBroken;
        if (sum_leases != self.active_leases.count()) return error.InvariantBroken;
        var lit = self.active_leases.iterator();
        while (lit.next()) |kv| {
            const target = kv.value_ptr.*;
            const e = self.entries.get(target.key) orelse return error.InvariantBroken;
            if (e.generation != target.generation) return error.InvariantBroken;
            switch (target.direction) {
                .spill => if (e.spill_leases == 0) return error.InvariantBroken,
                .restore => if (e.restore_leases == 0) return error.InvariantBroken,
            }
        }
        if (enforce_budget) {
            const total = @as(u128, self.resident_bytes) + @as(u128, self.reserved_inflight_bytes);
            if (total > self.config.max_bytes) return error.InvariantBroken;
        }
    }
};
