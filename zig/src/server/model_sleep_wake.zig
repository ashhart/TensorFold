//! GPU sleep/wake lifecycle state machine and safe NVMe KV spill guard.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Explicit lifecycle states for one GPU-resident model slot.
pub const LifecycleState = enum { unloaded, warming, resident, sleeping_host, sleeping_disk, waking, draining, faulted };

/// Backing tier from which a wake started.
pub const SleepOrigin = enum { sleeping_host, sleeping_disk };

/// Target state once an active drain finishes.
pub const DrainTarget = enum { sleeping_host, sleeping_disk, unloaded };

/// Policy governing behavior when the last client disconnects mid-wake.
pub const DisconnectPolicy = enum { complete_wake, rollback_to_sleep };

/// Action returned when a waking client disconnects, carrying a token for rollback ownership.
pub const DisconnectAction = union(enum) { keep_waking, begin_rollback: u64, not_a_waiter };

/// Result returned when an in-flight wake finishes.
pub const WakeCompletion = enum { resident, rolled_back };

/// Destination when an in-flight wake rolls back cleanly on failure or cancellation.
pub const WakeRollbackTarget = enum { to_origin, to_unloaded, to_faulted };

/// Configuration for one sleep/wake lifecycle state machine.
pub const LifecycleConfig = struct { disconnect_policy: DisconnectPolicy = .complete_wake };

/// Counters tracking sleep/wake transitions and mid-wake disconnects.
pub const LifecycleStats = struct { wakes_started: u64 = 0, wakes_completed: u64 = 0, wakes_rolled_back: u64 = 0, mid_wake_disconnects: u64 = 0, wake_timeouts: u64 = 0, sleeps_host: u64 = 0, sleeps_disk: u64 = 0, faults: u64 = 0 };

/// Liveness, readiness, and internal consistency snapshot for health probes.
pub const HealthStatus = struct { state: LifecycleState, live: bool, ready_for_inference: bool, accepts_requests: bool, wake_waiters: usize, active_requests: u32, healthy_invariant_ok: bool };

pub const LifecycleError = error{ OutOfMemory, InvalidTransition, ActiveRequests, NotResident, RequestUnderflow, RequestOverflow, SpillNotAdmitted, StaleGeneration, RollbackSuperseded };

/// Strict transition table guarding all 8 lifecycle states.
pub fn canTransition(from: LifecycleState, to: LifecycleState) bool {
    return switch (from) {
        .unloaded => to == .warming or to == .faulted,
        .warming => to == .resident or to == .unloaded or to == .faulted,
        .resident => to == .draining or to == .sleeping_host or to == .sleeping_disk or to == .unloaded or to == .faulted,
        .draining => to == .resident or to == .sleeping_host or to == .sleeping_disk or to == .unloaded or to == .faulted,
        .sleeping_host => to == .waking or to == .sleeping_disk or to == .unloaded or to == .faulted,
        .sleeping_disk => to == .waking or to == .unloaded or to == .faulted,
        .waking => to == .resident or to == .sleeping_host or to == .sleeping_disk or to == .unloaded or to == .faulted,
        .faulted => to == .unloaded,
    };
}

/// Lifecycle state machine with mid-wake disconnect resilience and generation fencing.
pub const SleepWakeMachine = struct {
    allocator: Allocator,
    config: LifecycleConfig,
    state: LifecycleState = .unloaded,
    active_requests: u32 = 0,
    drain_target: ?DrainTarget = null,
    wake_origin: ?SleepOrigin = null,
    wake_generation: u64 = 0,
    wake_started_ms: u64 = 0,
    rollback_pending: bool = false,
    cancel_seq: u64 = 0,
    active_cancel_token: ?u64 = null,
    wake_waiters: std.ArrayList(u64) = .empty,
    stats: LifecycleStats = .{},

    /// Initializes a machine in the unloaded state.
    pub fn init(allocator: Allocator, config: LifecycleConfig) SleepWakeMachine {
        return .{ .allocator = allocator, .config = config };
    }

    /// Releases wake waiter storage.
    pub fn deinit(self: *SleepWakeMachine) void {
        self.wake_waiters.deinit(self.allocator);
    }

    /// Starts initial model load from unloaded -> warming.
    pub fn beginWarmup(self: *SleepWakeMachine) LifecycleError!void {
        if (self.state != .unloaded) return error.InvalidTransition;
        try self.transition(.warming);
    }

    /// Marks warmup complete exclusively from warming -> resident.
    pub fn finishWarmup(self: *SleepWakeMachine) LifecycleError!void {
        if (self.state != .warming) return error.InvalidTransition;
        try self.transition(.resident);
    }

    /// Aborts warmup cleanly back to unloaded.
    pub fn abortWarmup(self: *SleepWakeMachine) LifecycleError!void {
        if (self.state != .warming) return error.InvalidTransition;
        try self.transition(.unloaded);
    }

    /// Admits an inference request only while resident.
    pub fn beginRequest(self: *SleepWakeMachine) LifecycleError!void {
        if (self.state != .resident) return error.NotResident;
        self.active_requests = std.math.add(u32, self.active_requests, 1) catch return error.RequestOverflow;
    }

    /// Completes an in-flight inference request.
    pub fn endRequest(self: *SleepWakeMachine) LifecycleError!void {
        if (self.active_requests == 0) return error.RequestUnderflow;
        self.active_requests -= 1;
    }

    /// Enters draining so active requests finish before sleeping or unloading.
    pub fn beginDrain(self: *SleepWakeMachine, target: DrainTarget) LifecycleError!void {
        if (self.state != .resident) return error.InvalidTransition;
        try self.transition(.draining);
        self.drain_target = target;
    }

    /// Cancels an active drain and restores resident serving.
    pub fn cancelDrain(self: *SleepWakeMachine) LifecycleError!void {
        if (self.state != .draining) return error.InvalidTransition;
        try self.transition(.resident);
        self.drain_target = null;
    }

    /// Finalizes a drain once active requests reach zero; disk targets require spill admission.
    pub fn completeDrain(self: *SleepWakeMachine, spill_admitted: bool) LifecycleError!void {
        if (self.state != .draining) return error.InvalidTransition;
        if (self.active_requests > 0) return error.ActiveRequests;
        const target = self.drain_target orelse return error.InvalidTransition;
        if (target == .sleeping_disk and !spill_admitted) return error.SpillNotAdmitted;
        const next: LifecycleState = switch (target) {
            .sleeping_host => .sleeping_host,
            .sleeping_disk => .sleeping_disk,
            .unloaded => .unloaded,
        };
        try self.transition(next);
        self.drain_target = null;
        if (target == .sleeping_host) self.stats.sleeps_host += 1;
        if (target == .sleeping_disk) self.stats.sleeps_disk += 1;
    }

    /// Sleeps an idle resident model into host RAM.
    pub fn sleepToHost(self: *SleepWakeMachine) LifecycleError!void {
        if (self.state != .resident) return error.InvalidTransition;
        if (self.active_requests > 0) return error.ActiveRequests;
        try self.transition(.sleeping_host);
        self.stats.sleeps_host += 1;
    }

    /// Sleeps an idle resident model to disk only after spill admission succeeds.
    pub fn sleepToDisk(self: *SleepWakeMachine, spill_admitted: bool) LifecycleError!void {
        if (!spill_admitted) return error.SpillNotAdmitted;
        if (self.state != .resident) return error.InvalidTransition;
        if (self.active_requests > 0) return error.ActiveRequests;
        try self.transition(.sleeping_disk);
        self.stats.sleeps_disk += 1;
    }

    /// Demotes a host-sleeping snapshot to disk only after spill admission succeeds.
    pub fn demoteHostToDisk(self: *SleepWakeMachine, spill_admitted: bool) LifecycleError!void {
        if (!spill_admitted) return error.SpillNotAdmitted;
        if (self.state != .sleeping_host) return error.InvalidTransition;
        try self.transition(.sleeping_disk);
        self.stats.sleeps_disk += 1;
    }

    /// Starts waking from sleeping_host or sleeping_disk and returns the wake generation.
    pub fn beginWake(self: *SleepWakeMachine, client_id: u64, now_ms: u64) LifecycleError!u64 {
        const origin: SleepOrigin = switch (self.state) {
            .sleeping_host => .sleeping_host,
            .sleeping_disk => .sleeping_disk,
            else => return error.InvalidTransition,
        };
        self.wake_waiters.clearRetainingCapacity();
        try self.wake_waiters.append(self.allocator, client_id);
        self.state = .waking;
        self.wake_origin = origin;
        self.wake_generation = bumpNonZero(self.wake_generation);
        self.wake_started_ms = now_ms;
        self.rollback_pending = false;
        self.active_cancel_token = null;
        self.stats.wakes_started += 1;
        return self.wake_generation;
    }

    /// Attaches a concurrent client to an in-flight wake, superseding any pending disconnect rollback.
    pub fn joinWake(self: *SleepWakeMachine, client_id: u64) LifecycleError!u64 {
        if (self.state != .waking or self.wake_origin == null) return error.InvalidTransition;
        if (std.mem.indexOfScalar(u64, self.wake_waiters.items, client_id) == null) {
            try self.wake_waiters.append(self.allocator, client_id);
        }
        self.rollback_pending = false;
        self.active_cancel_token = null;
        return self.wake_generation;
    }

    /// Handles a client disconnect mid-wake; issues a cancel token when rollback is requested.
    pub fn disconnectWakeWaiter(self: *SleepWakeMachine, client_id: u64) DisconnectAction {
        if (self.state != .waking) return .not_a_waiter;
        const pos = std.mem.indexOfScalar(u64, self.wake_waiters.items, client_id) orelse return .not_a_waiter;
        _ = self.wake_waiters.swapRemove(pos);
        self.stats.mid_wake_disconnects += 1;
        if (self.wake_waiters.items.len > 0 or self.config.disconnect_policy == .complete_wake) return .keep_waking;
        self.cancel_seq = bumpNonZero(self.cancel_seq);
        self.active_cancel_token = self.cancel_seq;
        self.rollback_pending = true;
        return .{ .begin_rollback = self.cancel_seq };
    }

    /// Commits a disconnect-triggered rollback only if its token was not superseded by a new waiter.
    pub fn commitDisconnectRollback(self: *SleepWakeMachine, generation: u64, cancel_token: u64) LifecycleError!void {
        if (self.state != .waking) return error.InvalidTransition;
        if (generation != self.wake_generation) return error.StaleGeneration;
        if (!self.rollback_pending or self.wake_waiters.items.len > 0 or self.active_cancel_token != cancel_token) {
            return error.RollbackSuperseded;
        }
        try self.rollbackWake(generation, .to_origin);
    }

    /// Completes a generation-matched wake into resident, or rolls back if disconnect rollback is pending.
    pub fn completeWake(self: *SleepWakeMachine, generation: u64, now_ms: u64) LifecycleError!WakeCompletion {
        _ = now_ms;
        if (self.state != .waking) return error.InvalidTransition;
        if (generation != self.wake_generation) return error.StaleGeneration;
        if (self.rollback_pending) {
            try self.rollbackWake(generation, .to_origin);
            return .rolled_back;
        }
        try self.transition(.resident);
        self.clearWakeState();
        self.stats.wakes_completed += 1;
        return .resident;
    }

    /// Unconditionally rolls back a generation-matched wake on wake failure or verified cancellation.
    pub fn rollbackWake(self: *SleepWakeMachine, generation: u64, target: WakeRollbackTarget) LifecycleError!void {
        if (self.state != .waking) return error.InvalidTransition;
        if (generation != self.wake_generation) return error.StaleGeneration;
        const origin = self.wake_origin orelse return error.InvalidTransition;
        const next: LifecycleState = switch (target) {
            .to_origin => if (origin == .sleeping_host) .sleeping_host else .sleeping_disk,
            .to_unloaded => .unloaded,
            .to_faulted => .faulted,
        };
        try self.transition(next);
        self.clearWakeState();
        self.wake_generation = bumpNonZero(self.wake_generation);
        if (next == .faulted) self.stats.faults += 1 else self.stats.wakes_rolled_back += 1;
    }

    /// Rolls back a stalled wake past `timeout_ms` and advances generation to fence late callbacks.
    pub fn expireWakeIfStalled(self: *SleepWakeMachine, now_ms: u64, timeout_ms: u64) bool {
        if (self.state != .waking or now_ms -| self.wake_started_ms < timeout_ms) return false;
        const origin = self.wake_origin orelse return false;
        self.state = if (origin == .sleeping_host) .sleeping_host else .sleeping_disk;
        self.clearWakeState();
        self.wake_generation = bumpNonZero(self.wake_generation);
        self.stats.wake_timeouts += 1;
        self.stats.wakes_rolled_back += 1;
        return true;
    }

    /// Unloads an idle model from resident, draining, sleeping_host, or sleeping_disk.
    pub fn unload(self: *SleepWakeMachine) LifecycleError!void {
        switch (self.state) {
            .resident, .draining, .sleeping_host, .sleeping_disk => {},
            else => return error.InvalidTransition,
        }
        if (self.active_requests > 0) return error.ActiveRequests;
        try self.transition(.unloaded);
        self.drain_target = null;
        self.clearWakeState();
    }

    /// Marks the model faulted on an unrecoverable device error.
    pub fn markFaulted(self: *SleepWakeMachine) LifecycleError!void {
        try self.transition(.faulted);
        self.active_requests = 0;
        self.drain_target = null;
        self.clearWakeState();
        self.stats.faults += 1;
    }

    /// Recovers from faulted back to unloaded after device cleanup.
    pub fn resetFromFault(self: *SleepWakeMachine) LifecycleError!void {
        if (self.state != .faulted) return error.InvalidTransition;
        try self.transition(.unloaded);
        self.active_requests = 0;
        self.drain_target = null;
        self.clearWakeState();
    }

    /// Reports health/readiness and verifies the non-stranded invariant.
    pub fn health(self: *const SleepWakeMachine) HealthStatus {
        const ready = self.state == .resident;
        const accepts = switch (self.state) {
            .resident, .sleeping_host, .sleeping_disk => true,
            .waking => self.wake_origin != null and !self.rollback_pending,
            else => false,
        };
        const no_stray = self.active_requests == 0 or self.state == .resident or self.state == .draining;
        const wake_ok = if (self.state == .waking) self.wake_origin != null else self.wake_origin == null and !self.rollback_pending;
        const cancel_ok = if (self.rollback_pending)
            self.active_cancel_token != null and self.wake_waiters.items.len == 0
        else
            self.active_cancel_token == null;
        return .{
            .state = self.state,
            .live = self.state != .faulted,
            .ready_for_inference = ready,
            .accepts_requests = accepts,
            .wake_waiters = self.wake_waiters.items.len,
            .active_requests = self.active_requests,
            .healthy_invariant_ok = (!ready or accepts) and no_stray and wake_ok and cancel_ok,
        };
    }

    fn transition(self: *SleepWakeMachine, next: LifecycleState) LifecycleError!void {
        if (!canTransition(self.state, next)) return error.InvalidTransition;
        self.state = next;
    }

    fn clearWakeState(self: *SleepWakeMachine) void {
        self.wake_origin = null;
        self.rollback_pending = false;
        self.active_cancel_token = null;
        self.wake_waiters.clearAndFree(self.allocator);
    }
};

fn bumpNonZero(v: u64) u64 {
    const next = v +% 1;
    return if (next == 0) 1 else next;
}

/// Linux statfs magic numbers matching spill_volume.zig for RAM-backed filesystem checks.
pub const tmpfs_magic: u32 = 0x01021994;
pub const ramfs_magic: u32 = 0x858458f6;

/// Filesystem family of a candidate KV spill directory.
pub const FilesystemKind = enum { ext4, xfs, btrfs, apfs, ntfs, tmpfs, ramfs, nfs, unknown };

/// Underlying block media class of a candidate KV spill directory.
pub const MediaKind = enum { nvme, ssd, rotational_hdd, ram_backed, network, unknown };

/// Probed properties of the spill target volume.
pub const SpillTarget = struct { fs_kind: FilesystemKind, media: MediaKind, free_bytes: u64 };

/// Why a KV spill write is being requested.
pub const SpillReason = enum { explicit_sleep, idle_eviction, preemption };

/// Safety policy governing NVMe KV spill admission.
pub const SpillPolicy = struct { enabled: bool = true, store_on_preemption: bool = false, allow_non_nvme_ssd: bool = false, min_free_headroom_bytes: u64 = 4 * (1 << 30), max_spill_bytes: u64 = 0 };

/// Reason a spill write was refused before touching disk.
pub const AdmissionDenial = enum { spill_disabled, preemption_spill_disabled, tmpfs_refused, ramfs_refused, rotational_hdd_refused, non_local_fs_refused, unsupported_media, insufficient_free_space, spill_cap_exceeded, byte_overflow };

/// Outcome of evaluating a spill write against policy and target constraints.
pub const AdmissionResult = union(enum) { allowed: struct { remaining_free_bytes: u64, projected_spilled_bytes: u64 }, denied: AdmissionDenial };

/// Classifies a Linux statfs f_type word (low 32 bits) into a FilesystemKind.
pub fn classifyLinuxFsMagic(magic: u64) FilesystemKind {
    return switch (@as(u32, @truncate(magic))) {
        tmpfs_magic => .tmpfs,
        ramfs_magic => .ramfs,
        0xef53 => .ext4,
        0x58465342 => .xfs,
        0x9123683e => .btrfs,
        0x6969 => .nfs,
        else => .unknown,
    };
}

/// Evaluates whether a spill write of `needed_bytes` is safe on `target` under `policy`.
pub fn evaluateAdmission(policy: SpillPolicy, target: SpillTarget, currently_spilled: u64, needed_bytes: u64, reason: SpillReason) AdmissionResult {
    if (!policy.enabled) return .{ .denied = .spill_disabled };
    if (reason == .preemption and !policy.store_on_preemption) return .{ .denied = .preemption_spill_disabled };
    if (target.fs_kind == .tmpfs or target.media == .ram_backed) return .{ .denied = .tmpfs_refused };
    if (target.fs_kind == .ramfs) return .{ .denied = .ramfs_refused };
    if (target.fs_kind == .nfs or target.media == .network) return .{ .denied = .non_local_fs_refused };
    if (target.media == .rotational_hdd) return .{ .denied = .rotational_hdd_refused };
    if (target.media == .unknown or (target.media == .ssd and !policy.allow_non_nvme_ssd)) return .{ .denied = .unsupported_media };
    const need_with_headroom = std.math.add(u64, needed_bytes, policy.min_free_headroom_bytes) catch return .{ .denied = .byte_overflow };
    if (need_with_headroom > target.free_bytes) return .{ .denied = .insufficient_free_space };
    const projected = std.math.add(u64, currently_spilled, needed_bytes) catch return .{ .denied = .byte_overflow };
    if (policy.max_spill_bytes > 0 and projected > policy.max_spill_bytes) return .{ .denied = .spill_cap_exceeded };
    return .{ .allowed = .{ .remaining_free_bytes = target.free_bytes - needed_bytes, .projected_spilled_bytes = projected } };
}

/// Cryptographic binding tying an on-disk KV spill entry to exact model/layout/gear state.
pub const SpillBinding = struct {
    weight_revision_hash: [32]u8,
    kv_layout_hash: [32]u8,
    loop_gear_tag: u64,

    pub fn eql(a: SpillBinding, b: SpillBinding) bool {
        return a.loop_gear_tag == b.loop_gear_tag and
            std.mem.eql(u8, &a.weight_revision_hash, &b.weight_revision_hash) and
            std.mem.eql(u8, &a.kv_layout_hash, &b.kv_layout_hash);
    }
};

/// Full spill key binding one KV slot to weight revision, KV layout, and loop gear tag.
pub const SpillKey = struct {
    slot_hash: [32]u8,
    binding: SpillBinding,

    /// Domain-separated SHA-256 digest of the slot and all binding fields.
    pub fn digest(self: SpillKey) [32]u8 {
        var h = Sha256.init(.{});
        h.update("tf.nvme.spill.v1\x00");
        h.update(&self.slot_hash);
        h.update(&self.binding.weight_revision_hash);
        h.update(&self.binding.kv_layout_hash);
        var tag_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &tag_le, self.binding.loop_gear_tag, .little);
        h.update(&tag_le);
        return h.finalResult();
    }
};

/// Convenience SHA-256 digest helper for slot, revision, and layout identifiers.
pub fn hashBytes(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    Sha256.hash(bytes, &out, .{});
    return out;
}

/// Deterministic 64-bit tag derived from a loop gear label.
pub fn hashTag(label: []const u8) u64 {
    return std.mem.readInt(u64, hashBytes(label)[0..8], .little);
}

pub const frame_magic: [8]u8 = "TFKVSPIL".*;
pub const frame_version: u32 = 1;
pub const header_len: usize = 164;

/// Why a spill lookup returned a cache miss.
pub const MissReason = enum { not_found, torn_header, bad_magic, unsupported_version, header_corrupt, torn_payload, checksum_mismatch, stale_binding };

/// Outcome of verifying a serialized spill frame against an expected SpillKey.
pub const VerifyOutcome = union(enum) { hit: []const u8, miss: MissReason };

/// Encodes a checksummed, binding-verified spill frame.
pub fn encodeFrame(allocator: Allocator, key: SpillKey, payload: []const u8) Allocator.Error![]u8 {
    const total = std.math.add(usize, header_len, payload.len) catch return error.OutOfMemory;
    const out = try allocator.alloc(u8, total);
    @memcpy(out[0..8], &frame_magic);
    std.mem.writeInt(u32, out[8..12], frame_version, .little);
    std.mem.writeInt(u32, out[12..16], 0, .little);
    const key_digest = key.digest();
    @memcpy(out[16..48], &key_digest);
    @memcpy(out[48..80], &key.binding.weight_revision_hash);
    @memcpy(out[80..112], &key.binding.kv_layout_hash);
    std.mem.writeInt(u64, out[112..120], key.binding.loop_gear_tag, .little);
    std.mem.writeInt(u64, out[120..128], payload.len, .little);
    const payload_sha = hashBytes(payload);
    @memcpy(out[128..160], &payload_sha);
    std.mem.writeInt(u32, out[160..164], std.hash.Crc32.hash(out[0..160]), .little);
    @memcpy(out[header_len..], payload);
    return out;
}

/// Verifies header CRC, payload length, key binding, and SHA-256 checksum on raw frame bytes.
pub fn verifyFrame(raw: []const u8, expected: SpillKey) VerifyOutcome {
    if (raw.len < header_len) return .{ .miss = .torn_header };
    if (!std.mem.eql(u8, raw[0..8], &frame_magic)) return .{ .miss = .bad_magic };
    if (std.mem.readInt(u32, raw[8..12], .little) != frame_version) return .{ .miss = .unsupported_version };
    if (std.mem.readInt(u32, raw[160..164], .little) != std.hash.Crc32.hash(raw[0..160])) return .{ .miss = .header_corrupt };
    const payload_len = std.mem.readInt(u64, raw[120..128], .little);
    const expected_total = std.math.add(u64, header_len, payload_len) catch return .{ .miss = .torn_payload };
    if (raw.len != expected_total) return .{ .miss = .torn_payload };
    const stored: SpillBinding = .{
        .weight_revision_hash = raw[48..80].*,
        .kv_layout_hash = raw[80..112].*,
        .loop_gear_tag = std.mem.readInt(u64, raw[112..120], .little),
    };
    const want_digest = expected.digest();
    if (!stored.eql(expected.binding) or !std.mem.eql(u8, raw[16..48], &want_digest)) return .{ .miss = .stale_binding };
    const payload = raw[header_len..];
    const actual_sha = hashBytes(payload);
    return if (std.mem.eql(u8, &actual_sha, raw[128..160])) .{ .hit = payload } else .{ .miss = .checksum_mismatch };
}

pub const StoreOutcome = union(enum) { stored: struct { frame_bytes: u64 }, denied: AdmissionDenial };

pub const SpillStats = struct { hits: u64 = 0, misses: u64 = 0, stores: u64 = 0, denied: u64 = 0, quarantined_torn: u64 = 0, quarantined_stale: u64 = 0, spilled_bytes: u64 = 0 };

/// Guarded NVMe spill store that enforces cumulative free-space budgets, bindings, and quarantine.
pub const SpillGuard = struct {
    allocator: Allocator,
    policy: SpillPolicy,
    target: SpillTarget,
    entries: std.AutoHashMapUnmanaged([32]u8, []u8) = .empty,
    stats: SpillStats = .{},

    /// Initializes an empty spill guard for one target volume and policy.
    pub fn init(allocator: Allocator, policy: SpillPolicy, target: SpillTarget) SpillGuard {
        return .{ .allocator = allocator, .policy = policy, .target = target };
    }

    /// Releases all stored frame buffers and index memory.
    pub fn deinit(self: *SpillGuard) void {
        var it = self.entries.valueIterator();
        while (it.next()) |buf| self.allocator.free(buf.*);
        self.entries.deinit(self.allocator);
    }

    /// Returns unreserved free bytes remaining in the volume budget after current spilled entries.
    pub fn remainingFreeBytes(self: *const SpillGuard) u64 {
        return self.target.free_bytes -| self.stats.spilled_bytes;
    }

    /// Updates the baseline budget from a fresh live free-space probe of the target volume.
    pub fn refreshFreeBytes(self: *SpillGuard, current_free_bytes: u64) void {
        self.target.free_bytes = current_free_bytes +| self.stats.spilled_bytes;
    }

    /// Evaluates cumulative admission, encodes a verified frame, and stores it under `key.slot_hash`.
    pub fn store(self: *SpillGuard, key: SpillKey, payload: []const u8, reason: SpillReason) Allocator.Error!StoreOutcome {
        const frame_len = std.math.add(u64, header_len, payload.len) catch {
            self.stats.denied += 1;
            return .{ .denied = .byte_overflow };
        };
        const existing_len: u64 = if (self.entries.get(key.slot_hash)) |old| old.len else 0;
        const base_spilled = self.stats.spilled_bytes -| existing_len;
        var effective_target = self.target;
        effective_target.free_bytes = self.target.free_bytes -| base_spilled;
        switch (evaluateAdmission(self.policy, effective_target, base_spilled, frame_len, reason)) {
            .denied => |why| {
                self.stats.denied += 1;
                return .{ .denied = why };
            },
            .allowed => {},
        }
        const frame = try encodeFrame(self.allocator, key, payload);
        errdefer self.allocator.free(frame);
        try self.replaceEntry(key.slot_hash, frame);
        self.stats.stores += 1;
        return .{ .stored = .{ .frame_bytes = frame.len } };
    }

    /// Loads raw external bytes into a slot index for verification and torn-file recovery.
    pub fn putRawFrame(self: *SpillGuard, slot_hash: [32]u8, raw_bytes: []const u8) Allocator.Error!void {
        const copy = try self.allocator.dupe(u8, raw_bytes);
        errdefer self.allocator.free(copy);
        try self.replaceEntry(slot_hash, copy);
    }

    /// Verifies and loads an entry; torn, corrupt, or stale frames are quarantined as cache misses.
    pub fn load(self: *SpillGuard, key: SpillKey) VerifyOutcome {
        const raw = self.entries.get(key.slot_hash) orelse {
            self.stats.misses += 1;
            return .{ .miss = .not_found };
        };
        switch (verifyFrame(raw, key)) {
            .hit => |payload| {
                self.stats.hits += 1;
                return .{ .hit = payload };
            },
            .miss => |why| {
                _ = self.evict(key.slot_hash);
                self.stats.misses += 1;
                if (why == .stale_binding) self.stats.quarantined_stale += 1 else self.stats.quarantined_torn += 1;
                return .{ .miss = why };
            },
        }
    }

    /// Removes and frees an entry from the guard if present, returning its budget to remaining free space.
    pub fn evict(self: *SpillGuard, slot_hash: [32]u8) bool {
        const removed = self.entries.fetchRemove(slot_hash) orelse return false;
        self.stats.spilled_bytes = self.stats.spilled_bytes -| removed.value.len;
        self.allocator.free(removed.value);
        return true;
    }

    fn replaceEntry(self: *SpillGuard, slot_hash: [32]u8, owned_bytes: []u8) Allocator.Error!void {
        const gop = try self.entries.getOrPut(self.allocator, slot_hash);
        if (gop.found_existing) {
            self.stats.spilled_bytes = self.stats.spilled_bytes -| gop.value_ptr.*.len;
            self.allocator.free(gop.value_ptr.*);
        }
        gop.value_ptr.* = owned_bytes;
        self.stats.spilled_bytes = self.stats.spilled_bytes +| owned_bytes.len;
    }
};
