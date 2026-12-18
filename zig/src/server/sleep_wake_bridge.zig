//! Bridges idle_unload.Manager transitions onto model_sleep_wake.SleepWakeMachine and SpillGuard.
const std = @import("std");
const api = @import("engine_api");
const server_mod = @import("server.zig");
const msw = @import("model_sleep_wake.zig");
const Allocator = std.mem.Allocator;

pub const LifecycleState = msw.LifecycleState;
pub const LifecycleConfig = msw.LifecycleConfig;
pub const LifecycleStats = msw.LifecycleStats;
pub const HealthStatus = msw.HealthStatus;
pub const DisconnectPolicy = msw.DisconnectPolicy;
pub const DisconnectAction = msw.DisconnectAction;
pub const WakeCompletion = msw.WakeCompletion;
pub const SpillPolicy = msw.SpillPolicy;
pub const SpillTarget = msw.SpillTarget;
pub const SpillKey = msw.SpillKey;
pub const SpillBinding = msw.SpillBinding;
pub const SpillReason = msw.SpillReason;
pub const StoreOutcome = msw.StoreOutcome;
pub const VerifyOutcome = msw.VerifyOutcome;
pub const SpillStats = msw.SpillStats;
pub const FilesystemKind = msw.FilesystemKind;
pub const MediaKind = msw.MediaKind;

/// Owned result of a synchronized spill restore; payload bytes are copied before unlocking.
pub const OwnedVerifyOutcome = union(enum) {
    hit: []u8,
    miss: msw.MissReason,

    /// Frees any owned payload slice returned by a hit.
    pub fn deinit(self: *OwnedVerifyOutcome, alloc: Allocator) void {
        switch (self.*) {
            .hit => |buf| {
                alloc.free(buf);
                self.* = .{ .miss = .not_found };
            },
            .miss => {},
        }
    }
};

/// Optional park/wake callbacks wiring framed SpillGuard capture and verified restore into Manager.
pub const SpillLifecycleHook = struct {
    ctx: *anyopaque,
    key: SpillKey,
    capture: *const fn (ctx: *anyopaque, alloc: Allocator) Allocator.Error!?[]u8,
    on_restore: ?*const fn (ctx: *anyopaque, outcome: *const OwnedVerifyOutcome) void = null,
};

/// Synchronized adapter keeping SleepWakeMachine invariants and framed in-memory SpillGuard live.
pub const Bridge = struct {
    gpa: ?Allocator = null,
    machine: ?msw.SleepWakeMachine = null,
    spill: ?msw.SpillGuard = null,
    spill_hook: ?SpillLifecycleHook = null,
    wake_seq: u64 = 0,
    active_wake_gen: ?u64 = null,
    active_wake_client: ?u64 = null,
    pending_wake_requests: u32 = 0,
    disk_sleep_admitted: bool = false,
    auto_park_spills: u64 = 0,
    auto_wake_restores: u64 = 0,

    /// Starts in the resident state to match a freshly opened server engine.
    pub fn init(gpa: Allocator, config: LifecycleConfig) Bridge {
        var machine = msw.SleepWakeMachine.init(gpa, config);
        machine.beginWarmup() catch unreachable;
        machine.finishWarmup() catch unreachable;
        return .{ .gpa = gpa, .machine = machine };
    }

    /// Releases wake-waiter and optional spill-guard allocations.
    pub fn deinit(self: *Bridge) void {
        if (self.spill) |*g| g.deinit();
        self.spill = null;
        self.spill_hook = null;
        if (self.machine) |*m| m.deinit();
        self.machine = null;
    }

    fn ensure(self: *Bridge, fallback_gpa: ?Allocator) ?*msw.SleepWakeMachine {
        if (self.machine) |*m| return m;
        const alloc = self.gpa orelse fallback_gpa orelse return null;
        self.gpa = alloc;
        var machine = msw.SleepWakeMachine.init(alloc, .{});
        machine.beginWarmup() catch unreachable;
        machine.finishWarmup() catch unreachable;
        self.machine = machine;
        return &self.machine.?;
    }

    /// Updates disconnect rollback policy for subsequent mid-wake client disconnects.
    pub fn setDisconnectPolicy(self: *Bridge, policy: DisconnectPolicy) void {
        const m = self.ensure(null) orelse return;
        m.config.disconnect_policy = policy;
    }

    /// Tracks an incoming request without violating SleepWakeMachine non-resident invariants.
    pub fn onRequestBegin(self: *Bridge) void {
        const m = self.ensure(null) orelse return;
        if (m.state == .resident) {
            m.beginRequest() catch {};
        } else {
            self.pending_wake_requests = self.pending_wake_requests +| 1;
        }
    }

    /// Releases one active or pending-wake request reference.
    pub fn onRequestEnd(self: *Bridge) void {
        const m = self.ensure(null) orelse return;
        if (m.active_requests > 0) {
            m.endRequest() catch {};
        } else if (self.pending_wake_requests > 0) {
            self.pending_wake_requests -= 1;
        }
    }

    /// Captures any registered prefix hook into the policy-gated framed SpillGuard before parking.
    pub fn onParkSpill(self: *Bridge) void {
        const hook = self.spill_hook orelse return;
        const gpa = self.gpa orelse return;
        const payload = (hook.capture(hook.ctx, gpa) catch return) orelse return;
        defer gpa.free(payload);
        const outcome = self.spillPrefix(hook.key, payload, .idle_eviction) catch return;
        switch (outcome) {
            .stored => self.auto_park_spills += 1,
            .denied => {},
        }
    }

    /// Verifies and delivers an owned copy of any registered spill frame upon wake publish.
    pub fn onWakeRestore(self: *Bridge) void {
        const hook = self.spill_hook orelse return;
        const gpa = self.gpa orelse return;
        var owned = self.restorePrefixOwned(gpa, hook.key) catch return;
        defer owned.deinit(gpa);
        if (owned == .hit) self.auto_wake_restores += 1;
        if (hook.on_restore) |cb| cb(hook.ctx, &owned);
    }

    /// Transitions resident -> draining before idle unload or switch teardown begins.
    pub fn onUnloadStart(self: *Bridge, for_switch: bool) void {
        if (!for_switch) self.onParkSpill();
        const m = self.ensure(null) orelse return;
        if (m.state != .resident) return;
        const target: msw.DrainTarget = if (for_switch)
            .unloaded
        else if (self.disk_sleep_admitted)
            .sleeping_disk
        else
            .sleeping_host;
        m.beginDrain(target) catch {};
    }

    /// Aborts a pending unload when a request wins the race or stand-in allocation fails.
    pub fn onUnloadCancelled(self: *Bridge) void {
        const m = self.ensure(null) orelse return;
        if (m.state != .draining) return;
        m.cancelDrain() catch {};
        self.promotePendingRequests();
    }

    /// Completes park into sleeping_host, sleeping_disk, unloaded, or faulted.
    pub fn onUnloadComplete(self: *Bridge, park_ok: bool, for_switch: bool) void {
        const m = self.ensure(null) orelse return;
        if (!park_ok and !for_switch) {
            m.markFaulted() catch {};
            self.active_wake_gen = null;
            self.active_wake_client = null;
            return;
        }
        if (m.state == .draining) {
            m.completeDrain(self.disk_sleep_admitted) catch {
                m.unload() catch {};
            };
        } else if (m.state == .resident) {
            if (for_switch) {
                m.unload() catch {};
            } else {
                m.sleepToHost() catch {};
            }
        }
    }

    /// Registers a primary waking client and enters waking (or warming from unloaded).
    pub fn onWakeBegin(self: *Bridge, now_ms: u64) error{OutOfMemory}!u64 {
        const client_id = self.nextClientId();
        const m = self.ensure(null) orelse return client_id;
        switch (m.state) {
            .sleeping_host, .sleeping_disk => {
                const gen = m.beginWake(client_id, now_ms) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return client_id,
                };
                self.active_wake_gen = gen;
                self.active_wake_client = client_id;
            },
            .unloaded => {
                m.beginWarmup() catch {};
                self.active_wake_gen = null;
                self.active_wake_client = client_id;
            },
            .waking => {
                _ = m.joinWake(client_id) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {},
                };
            },
            else => {},
        }
        return client_id;
    }

    /// Joins a concurrent waiting client onto an in-flight wake and returns its waiter ID.
    pub fn onWakeJoin(self: *Bridge) ?u64 {
        const m = self.ensure(null) orelse return null;
        if (m.state != .waking) return null;
        const client_id = self.nextClientId();
        _ = m.joinWake(client_id) catch return null;
        return client_id;
    }

    /// Notifies the state machine that a waking client disconnected mid-wake.
    pub fn onWakeDisconnect(self: *Bridge, client_id: u64) DisconnectAction {
        const m = self.ensure(null) orelse return .not_a_waiter;
        const action = m.disconnectWakeWaiter(client_id);
        if (self.active_wake_client == client_id and m.wake_waiters.items.len == 0) {
            self.active_wake_client = null;
        }
        return action;
    }

    /// Finalizes a wake into resident, or returns rolled_back when disconnect rollback triggered.
    pub fn onWakeComplete(self: *Bridge, now_ms: u64) WakeCompletion {
        const m = self.ensure(null) orelse return .resident;
        const result: WakeCompletion = switch (m.state) {
            .waking => blk: {
                const gen = self.active_wake_gen orelse break :blk .resident;
                break :blk m.completeWake(gen, now_ms) catch .rolled_back;
            },
            .warming => blk: {
                m.finishWarmup() catch {};
                break :blk .resident;
            },
            else => .resident,
        };
        self.active_wake_gen = null;
        self.active_wake_client = null;
        if (result == .resident) {
            self.promotePendingRequests();
            self.onWakeRestore();
        }
        return result;
    }

    /// Rolls back an in-flight wake or warmup cleanly after open failure or server stop.
    pub fn onWakeFailed(self: *Bridge) void {
        const m = self.ensure(null) orelse return;
        switch (m.state) {
            .waking => {
                if (self.active_wake_gen) |gen| {
                    m.rollbackWake(gen, .to_origin) catch {};
                }
            },
            .warming => m.abortWarmup() catch {},
            else => {},
        }
        self.active_wake_gen = null;
        self.active_wake_client = null;
    }

    /// Attaches a policy-gated in-memory framed SpillGuard for this server lifecycle.
    pub fn attachSpillGuard(self: *Bridge, gpa: Allocator, policy: SpillPolicy, target: SpillTarget) void {
        self.gpa = gpa;
        if (self.spill) |*old| old.deinit();
        self.spill = msw.SpillGuard.init(gpa, policy, target);
        self.disk_sleep_admitted = false;
    }

    /// Stores a verified prefix frame in the attached SpillGuard, enforcing filesystem/media policy.
    pub fn spillPrefix(self: *Bridge, key: SpillKey, payload: []const u8, reason: SpillReason) Allocator.Error!StoreOutcome {
        const guard = if (self.spill) |*g| g else return .{ .denied = .spill_disabled };
        const outcome = try guard.store(key, payload, reason);
        switch (outcome) {
            .stored => self.disk_sleep_admitted = true,
            .denied => {},
        }
        return outcome;
    }

    /// Verifies and returns an owned copy of the stored frame payload (safe after releasing lock).
    pub fn restorePrefixOwned(self: *Bridge, alloc: Allocator, key: SpillKey) Allocator.Error!OwnedVerifyOutcome {
        const guard = if (self.spill) |*g| g else return .{ .miss = .not_found };
        return switch (guard.load(key)) {
            .hit => |bytes| .{ .hit = try alloc.dupe(u8, bytes) },
            .miss => |why| .{ .miss = why },
        };
    }

    /// Injects raw frame bytes into the spill store so tests can exercise torn-frame quarantine.
    pub fn putRawSpillFrame(self: *Bridge, slot_hash: [32]u8, raw_bytes: []const u8) Allocator.Error!void {
        const guard = if (self.spill) |*g| g else return;
        try guard.putRawFrame(slot_hash, raw_bytes);
    }

    /// Returns the live liveness, readiness, and invariant snapshot.
    pub fn health(self: *const Bridge) HealthStatus {
        if (self.machine) |*m| return m.health();
        return .{
            .state = .resident,
            .live = true,
            .ready_for_inference = true,
            .accepts_requests = true,
            .wake_waiters = 0,
            .active_requests = 0,
            .healthy_invariant_ok = true,
        };
    }

    /// Returns cumulative lifecycle counters.
    pub fn stats(self: *const Bridge) LifecycleStats {
        if (self.machine) |*m| return m.stats;
        return .{};
    }

    /// Returns live spill statistics when a SpillGuard is attached.
    pub fn spillStats(self: *const Bridge) ?SpillStats {
        return if (self.spill) |*g| g.stats else null;
    }

    /// Thread-safe health query guarded by the caller's lifecycle mutex.
    pub fn lockedHealth(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io) HealthStatus {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        return self.health();
    }

    /// Thread-safe stats query guarded by the caller's lifecycle mutex.
    pub fn lockedStats(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io) LifecycleStats {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        return self.stats();
    }

    /// Thread-safe disconnect policy setter guarded by the caller's lifecycle mutex.
    pub fn lockedSetDisconnectPolicy(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io, policy: DisconnectPolicy) void {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        self.setDisconnectPolicy(policy);
    }

    /// Thread-safe park/wake spill hook registration guarded by the caller's lifecycle mutex.
    pub fn lockedSetSpillHook(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io, hook: ?SpillLifecycleHook) void {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        self.spill_hook = hook;
    }

    /// Thread-safe query for the primary waking client id during an active wake.
    pub fn lockedActiveWakeClient(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io) ?u64 {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        return self.active_wake_client;
    }

    /// Thread-safe disconnect notification for a mid-wake client cancellation.
    pub fn lockedDisconnectWakeWaiter(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io, client_id: u64) DisconnectAction {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        return self.onWakeDisconnect(client_id);
    }

    /// Thread-safe SpillGuard attachment guarded by the caller's lifecycle mutex.
    pub fn lockedAttachSpillGuard(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io, gpa: Allocator, policy: SpillPolicy, target: SpillTarget) void {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        self.attachSpillGuard(gpa, policy, target);
    }

    /// Thread-safe SpillGuard store guarded by the caller's lifecycle mutex.
    pub fn lockedSpillPrefix(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io, key: SpillKey, payload: []const u8, reason: SpillReason) Allocator.Error!StoreOutcome {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        return self.spillPrefix(key, payload, reason);
    }

    /// Thread-safe owned SpillGuard restore: copies verified hit bytes before unlocking.
    pub fn lockedRestorePrefix(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io, alloc: Allocator, key: SpillKey) Allocator.Error!OwnedVerifyOutcome {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        return self.restorePrefixOwned(alloc, key);
    }

    /// Thread-safe raw spill frame injection guarded by the caller's lifecycle mutex.
    pub fn lockedPutRawSpillFrame(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io, slot_hash: [32]u8, raw_bytes: []const u8) Allocator.Error!void {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        try self.putRawSpillFrame(slot_hash, raw_bytes);
    }

    /// Thread-safe SpillGuard stats query guarded by the caller's lifecycle mutex.
    pub fn lockedSpillStats(self: *Bridge, mutex: *std.Io.Mutex, io: std.Io) ?SpillStats {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);
        return self.spillStats();
    }

    fn nextClientId(self: *Bridge) u64 {
        self.wake_seq +%= 1;
        if (self.wake_seq == 0) self.wake_seq = 1;
        return self.wake_seq;
    }

    /// Attaches the default production SpillGuard (local policy-gated in-memory framed store).
    pub fn attachDefaultSpillGuard(self: *Bridge, gpa: Allocator) void {
        const gib: u64 = 1 << 30;
        self.attachSpillGuard(
            gpa,
            .{ .enabled = true, .min_free_headroom_bytes = 4 * gib },
            .{ .fs_kind = .ext4, .media = .nvme, .free_bytes = 64 * gib },
        );
    }

    /// Derives a model-bound SpillKey from engine Info, checkpoint directory, and model type.
    pub fn modelSpillKey(info: api.Info, dir: []const u8, model_type: []const u8) SpillKey {
        var rev_h = std.crypto.hash.sha2.Sha256.init(.{});
        rev_h.update("tf.sleep_wake.model_rev.v1\x00");
        rev_h.update(info.name);
        rev_h.update(&.{0});
        rev_h.update(dir);
        rev_h.update(&.{0});
        rev_h.update(model_type);
        rev_h.update(&.{0});
        rev_h.update(info.policy);
        var rev: [32]u8 = undefined;
        rev_h.final(&rev);

        var lay_h = std.crypto.hash.sha2.Sha256.init(.{});
        lay_h.update("tf.sleep_wake.kv_layout.v1\x00");
        var buf: [16]u8 = undefined;
        std.mem.writeInt(u32, buf[0..4], info.context_window, .little);
        std.mem.writeInt(u32, buf[4..8], info.lanes, .little);
        std.mem.writeInt(u32, buf[8..12], info.prefill_step, .little);
        std.mem.writeInt(u32, buf[12..16], @intFromBool(info.reasoning), .little);
        lay_h.update(&buf);
        var lay_digest: [32]u8 = undefined;
        lay_h.final(&lay_digest);
        const gear_tag = std.mem.readInt(u64, lay_digest[0..8], .little);

        return .{
            .slot_hash = msw.hashBytes("tf.sleep_wake.prompt_memo.slot0"),
            .binding = .{
                .weight_revision_hash = rev,
                .kv_layout_hash = lay_digest,
                .loop_gear_tag = gear_tag,
            },
        };
    }

    /// Captures and spills live server prompt_memo state before parking; never nests memo and manager locks.
    pub fn captureServerMemo(
        self: *Bridge,
        mutex: *std.Io.Mutex,
        io: std.Io,
        srv: *server_mod.Server,
        dir: []const u8,
        model_type: []const u8,
    ) void {
        const gpa = self.gpa orelse return;
        const snap = srv.prompt_memo.exportSnapshot(io, gpa) catch return;
        defer gpa.free(snap);
        if (snap.len == 0) return;
        const key = modelSpillKey(srv.info, dir, model_type);
        const out = self.lockedSpillPrefix(mutex, io, key, snap, .idle_eviction) catch return;
        switch (out) {
            .stored => srv.prompt_memo.clear(io),
            .denied => {},
        }
    }

    /// Restores verified server prompt_memo state after wake using an owned copy outside the manager lock.
    pub fn restoreServerMemo(
        self: *Bridge,
        mutex: *std.Io.Mutex,
        io: std.Io,
        srv: *server_mod.Server,
        info: api.Info,
        dir: []const u8,
        model_type: []const u8,
    ) void {
        const gpa = self.gpa orelse return;
        const key = modelSpillKey(info, dir, model_type);
        var res = self.lockedRestorePrefix(mutex, io, gpa, key) catch return;
        defer res.deinit(gpa);
        switch (res) {
            .hit => |bytes| _ = srv.prompt_memo.importSnapshot(io, bytes) catch {},
            .miss => {},
        }
    }

    fn promotePendingRequests(self: *Bridge) void {
        const m = self.ensure(null) orelse return;
        if (m.state != .resident) return;
        while (self.pending_wake_requests > 0) : (self.pending_wake_requests -= 1) {
            m.beginRequest() catch break;
        }
    }
};
