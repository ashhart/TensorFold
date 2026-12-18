//! Shared data types for the KV offload eviction registry and active-transfer leases.

const key_mod = @import("key.zig");
const envelope = @import("envelope.zig");

pub const SpillKey = key_mod.SpillKey;
pub const KvDtype = key_mod.KvDtype;
pub const MissReason = envelope.MissReason;

/// Retention priority for offloaded KV pages; lower values are evicted before higher values.
pub const Priority = enum(u8) {
    idle_cold_prefix = 0,
    idle_shared_prefix = 1,
    preempted_batch = 2,
    preempted_interactive = 3,
};

pub const LeaseDirection = enum {
    spill,
    restore,
};

pub const EntryState = enum {
    spilling,
    resident,
    quarantined,
};

pub const TransferLease = struct {
    key: SpillKey,
    lease_id: u64,
    generation: u64,
    direction: LeaseDirection,
    reserved_bytes: u64,
};

pub const EvictionDecision = struct {
    key: SpillKey,
    disk_bytes: u64,
    priority: Priority,
    last_access_tick: u64,
};

pub const BeginSpillOutcome = union(enum) {
    leased: TransferLease,
    already_resident: void,
    spill_in_flight: void,
    budget_exhausted: void,
    oversized_page: void,
};

pub const BeginRestoreOutcome = union(enum) {
    leased: TransferLease,
    miss: MissReason,
};

pub const EvictKeyResult = enum {
    evicted,
    not_found,
    refused_active_lease,
};

pub const RegistryConfig = struct {
    max_bytes: u64 = 16 * 1024 * 1024 * 1024,
    max_page_bytes: u64 = 64 * 1024 * 1024,
};

pub const RegistryTelemetry = struct {
    spills_begun: u64 = 0,
    spills_committed: u64 = 0,
    spills_aborted: u64 = 0,
    restores_begun: u64 = 0,
    restores_completed: u64 = 0,
    evictions: u64 = 0,
    bytes_evicted: u64 = 0,
    evict_refused_active_lease: u64 = 0,
    budget_exhausted: u64 = 0,
    quarantined_entries: u64 = 0,
    stale_lease_rejections: u64 = 0,
};

pub const EntryView = struct {
    disk_bytes: u64,
    reserved_bytes: u64,
    kv_dtype: KvDtype,
    priority: Priority,
    last_access_tick: u64,
    generation: u64,
    spill_leases: u32,
    restore_leases: u32,
    state: EntryState,
    verified: bool,
};

pub const Entry = struct {
    disk_bytes: u64 = 0,
    reserved_bytes: u64 = 0,
    kv_dtype: KvDtype = .bf16,
    priority: Priority = .idle_cold_prefix,
    last_access_tick: u64 = 0,
    generation: u64 = 0,
    spill_leases: u32 = 0,
    restore_leases: u32 = 0,
    state: EntryState = .spilling,
    verified: bool = false,

    pub fn hasActiveLease(self: Entry) bool {
        return self.spill_leases > 0 or self.restore_leases > 0;
    }
};

pub const LeaseTarget = struct {
    key: SpillKey,
    generation: u64,
    direction: LeaseDirection,
    reserved_bytes: u64,
};

pub const VictimCandidate = struct {
    key: SpillKey,
    disk_bytes: u64,
    priority: Priority,
    last_access_tick: u64,
};

pub fn victimLessThan(_: void, a: VictimCandidate, b: VictimCandidate) bool {
    const pa = @backingInt(a.priority);
    const pb = @backingInt(b.priority);
    if (pa != pb) return pa < pb;
    if (a.last_access_tick != b.last_access_tick) return a.last_access_tick < b.last_access_tick;
    return key_mod.keyLessThan(a.key, b.key);
}

pub fn higherPriority(a: Priority, b: Priority) Priority {
    return if (@backingInt(a) >= @backingInt(b)) a else b;
}
