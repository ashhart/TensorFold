//! Boundary-safe USB4, Thunderbolt, and RDMA link-flap recovery with per-view endpoint ownership.
const std = @import("std");
const collective = @import("collective.zig");
const sr = @import("sendrecv.zig");
const policy_mod = @import("link_recovery_policy.zig");

pub const TransportKind = policy_mod.TransportKind;
pub const EndpointIdentity = policy_mod.EndpointIdentity;
pub const IdentityRejection = policy_mod.IdentityRejection;
pub const BackoffPolicy = policy_mod.BackoffPolicy;
pub const LinkState = policy_mod.LinkState;
pub const RecoveryMode = policy_mod.RecoveryMode;
pub const RecoveryStats = policy_mod.RecoveryStats;
pub const isValidIfaceName = policy_mod.isValidIfaceName;
pub const validateEndpointIdentity = policy_mod.validateEndpointIdentity;
pub const Controller = policy_mod.Controller;

/// Result returned by a transport reconnect hook: fresh sendrecv.Link plus verified identity.
pub const Reconnected = struct {
    link: sr.Link,
    identity: EndpointIdentity,
};

/// Transport callbacks invoked when a fabric link recovers or a retired endpoint drains all held views.
pub const ReconnectHooks = struct {
    ctx: *anyopaque,
    reconnect: *const fn (ctx: *anyopaque, attempt: u32) sr.Error!Reconnected,
    now_ms: *const fn (ctx: *anyopaque) u64,
    sleep_ms: *const fn (ctx: *anyopaque, delay_ms: u64) void,
    on_endpoint_drained: ?*const fn (ctx: *anyopaque, retired: sr.Link) void = null,
};

const max_endpoints = 8;
const max_tracked_peers = collective.max_ranks;
const max_views_per_peer = 8;
const data_magic: [4]u8 = .{ 'T', 'F', 'E', 'D' };
const data_frame_bytes = 24;

const EndpointSlot = struct {
    active: bool = false,
    retired: bool = false,
    release_faulted: bool = false,
    link: sr.Link = undefined,
    outstanding: u32 = 0,
};

const ViewEntry = struct {
    slot: u8 = 0,
    rejected: bool = false,
};

const PeerViews = struct {
    entries: [max_views_per_peer]ViewEntry = @splat(.{}),
    head: u8 = 0,
    len: u8 = 0,

    fn push(self: *PeerViews, entry: ViewEntry) bool {
        if (self.len >= max_views_per_peer) return false;
        const tail = (self.head + self.len) % max_views_per_peer;
        self.entries[tail] = entry;
        self.len += 1;
        return true;
    }

    fn peek(self: *const PeerViews) ?ViewEntry {
        if (self.len == 0) return null;
        return self.entries[self.head];
    }

    fn pop(self: *PeerViews) ?ViewEntry {
        if (self.len == 0) return null;
        const entry = self.entries[self.head];
        self.head = (self.head + 1) % max_views_per_peer;
        self.len -= 1;
        return entry;
    }

    fn peekRejected(self: *const PeerViews) bool {
        return self.len > 0 and self.entries[self.head].rejected;
    }

    fn removeSlot(self: *PeerViews, slot: u8) u32 {
        var kept: [max_views_per_peer]ViewEntry = @splat(.{});
        var new_len: u8 = 0;
        var removed: u32 = 0;
        var i: u8 = 0;
        while (i < self.len) : (i += 1) {
            const entry = self.entries[(self.head + i) % max_views_per_peer];
            if (entry.slot == slot) {
                removed += 1;
            } else {
                kept[new_len] = entry;
                new_len += 1;
            }
        }
        self.entries = kept;
        self.head = 0;
        self.len = new_len;
        return removed;
    }
};

/// Live sendrecv.Link adapter tracking unique endpoint ownership, FIFO release faults, and flap recovery.
pub const RecoveringLink = struct {
    endpoints: [max_endpoints]EndpointSlot = @splat(.{}),
    active_slot: u8 = 0,
    peer_views: [max_tracked_peers]PeerViews = @splat(.{}),
    total_outstanding_views: u32 = 0,
    expected_rank: u32,
    expected_size: u32,
    controller: Controller,
    hooks: ReconnectHooks,
    mode: RecoveryMode = .boundary_only,
    epoch_framed: bool = false,
    active_epoch: u64 = 0,
    active_step: u64 = 0,
    stale_frames_rejected: u64 = 0,
    release_failures: u64 = 0,

    const vtable: sr.Link.VTable = .{
        .rank = rankFn,
        .size = sizeFn,
        .send = sendFn,
        .next = nextFn,
        .release = releaseFn,
        .flush = flushFn,
    };

    /// Wraps an active sendrecv.Link in collective-boundary recovery mode with identity verification.
    pub fn init(inner: sr.Link, expected: EndpointIdentity, policy: BackoffPolicy, hooks: ReconnectHooks) RecoveringLink {
        return initMode(inner, expected, policy, hooks, .boundary_only);
    }

    /// Wraps an active sendrecv.Link with explicit boundary-only or point-to-point recovery mode.
    pub fn initMode(
        inner: sr.Link,
        expected: EndpointIdentity,
        policy: BackoffPolicy,
        hooks: ReconnectHooks,
        mode: RecoveryMode,
    ) RecoveringLink {
        var self: RecoveringLink = .{
            .expected_rank = inner.rank(),
            .expected_size = inner.size(),
            .controller = Controller.init(expected, policy),
            .hooks = hooks,
            .mode = mode,
        };
        self.endpoints[0] = .{ .active = true, .retired = false, .release_faulted = false, .link = inner, .outstanding = 0 };
        return self;
    }

    /// Exposes this recovering adapter as a standard fabric.sendrecv.Link.
    pub fn link(self: *RecoveringLink) sr.Link {
        return .{ .ptr = self, .vtable = &vtable };
    }

    /// Returns how many retired previous endpoints are still retained waiting for held views to release.
    pub fn retainedEndpointCount(self: *const RecoveringLink) usize {
        var count: usize = 0;
        for (self.endpoints) |ep| {
            if (ep.active and ep.retired) count += 1;
        }
        return count;
    }

    /// Returns whether any active or retired endpoint has recorded an unconsumed underlying release failure.
    pub fn hasFaultedEndpoint(self: *const RecoveringLink) bool {
        for (self.endpoints) |ep| {
            if (ep.active and ep.release_faulted) return true;
        }
        return false;
    }

    /// Enables per-message epoch/step framing so delayed old-epoch payloads fail closed on receive.
    pub fn enableEpochFraming(self: *RecoveringLink, epoch: u64, step: u64) void {
        self.epoch_framed = true;
        self.active_epoch = epoch;
        self.active_step = step;
    }

    /// Updates the active collective epoch and step stamped onto framed sends and verified on receives.
    pub fn setEpochStep(self: *RecoveringLink, epoch: u64, step: u64) void {
        self.active_epoch = epoch;
        self.active_step = step;
    }

    /// Reports whether `peer`'s FIFO head is an unconsumed rejected view waiting to drain before accepted views.
    pub fn hasPendingRejected(self: *const RecoveringLink, peer: u32) bool {
        return peer < max_tracked_peers and self.peer_views[peer].peekRejected();
    }

    /// Retries leading deferred or faulted rejected views for `peer`, stopping on transport failure.
    pub fn drainRejected(self: *RecoveringLink, peer: u32) sr.Error!usize {
        if (peer >= max_tracked_peers) return error.NoSuchRank;
        return self.drainRejectedHead(peer);
    }

    /// Abandons a retired release-faulted endpoint once caller views are dropped so its owner can destroy it.
    pub fn discardFaultedEndpoint(self: *RecoveringLink, link_ptr: *anyopaque) bool {
        const slot = self.findSlotByPtr(link_ptr) orelse return false;
        if (!self.endpoints[slot].retired or !self.endpoints[slot].release_faulted) return false;
        var removed: u32 = 0;
        for (&self.peer_views) |*pv| {
            removed += pv.removeSlot(slot);
        }
        std.debug.assert(removed == self.endpoints[slot].outstanding);
        const owner_link = self.endpoints[slot].link;
        self.total_outstanding_views -= removed;
        self.endpoints[slot] = .{};
        if (self.hooks.on_endpoint_drained) |cb| cb(self.hooks.ctx, owner_link);
        return true;
    }

    /// Reconnects at a collective boundary requiring zero held views and an empty candidate receive queue.
    pub fn recoverAtBoundary(self: *RecoveringLink) sr.Error!void {
        if (self.total_outstanding_views != 0) return error.Outstanding;
        return self.recoverEndpointInternal(true);
    }

    /// Reconnects and swaps the active endpoint, retaining any prior endpoint that still owns held views.
    pub fn recoverEndpoint(self: *RecoveringLink) sr.Error!void {
        return self.recoverEndpointInternal(false);
    }

    fn recoverEndpointInternal(self: *RecoveringLink, require_fresh_namespace: bool) sr.Error!void {
        if (self.endpoints[self.active_slot].outstanding > 0 and self.findFreeSlot() == null) {
            return error.Outstanding;
        }
        const now = self.hooks.now_ms(self.hooks.ctx);
        if (!self.controller.recordFlap(now)) return error.PeerDown;
        var attempt: u32 = 1;
        while (attempt <= self.controller.policy.max_attempts_per_op) : (attempt += 1) {
            const delay = self.controller.computeBackoffMs(attempt);
            self.controller.stats.reconnect_attempts += 1;
            self.controller.stats.total_backoff_ms += delay;
            self.hooks.sleep_ms(self.hooks.ctx, delay);
            const got = self.hooks.reconnect(self.hooks.ctx, attempt) catch |err| {
                if (attempt == self.controller.policy.max_attempts_per_op) {
                    self.controller.state = .degraded;
                    return err;
                }
                continue;
            };
            if (self.admitCandidate(got.link, got.identity, require_fresh_namespace) != null) return error.Protocol;
            try self.swapEndpoint(got.link);
            return;
        }
        self.controller.state = .degraded;
        return error.PeerDown;
    }

    fn isFreshNamespace(self: *const RecoveringLink, candidate: sr.Link) bool {
        if (self.findSlotByPtr(candidate.ptr) != null) return false;
        const n = candidate.size();
        const me = candidate.rank();
        for (0..n) |i| {
            const p: u32 = @intCast(i);
            if (p == me) continue;
            const queued = candidate.next(p) catch return false;
            if (queued != null) {
                candidate.release(p) catch {};
                return false;
            }
        }
        return true;
    }

    /// Resets a quarantined link after operator recovery and swaps in a verified, non-faulted endpoint.
    pub fn recoverManual(self: *RecoveringLink, fresh: sr.Link, observed: EndpointIdentity) ?IdentityRejection {
        const existing = self.findSlotByPtr(fresh.ptr);
        if (existing == null and self.endpoints[self.active_slot].outstanding > 0 and self.findFreeSlot() == null) {
            return .communicator_mismatch;
        }
        if (existing) |slot| {
            if (self.endpoints[slot].release_faulted) {
                self.controller.recordRejection(.stale_endpoint);
                return .stale_endpoint;
            }
        }
        self.controller.resetQuarantine();
        if (self.admitCandidate(fresh, observed, false)) |why| return why;
        self.swapEndpoint(fresh) catch return .communicator_mismatch;
        return null;
    }

    fn admitCandidate(
        self: *RecoveringLink,
        fresh: sr.Link,
        observed: EndpointIdentity,
        require_fresh_namespace: bool,
    ) ?IdentityRejection {
        if (validateEndpointIdentity(self.controller.expected, observed)) |why| {
            self.controller.recordRejection(why);
            return why;
        }
        if (fresh.rank() != self.expected_rank or fresh.size() != self.expected_size) {
            self.controller.recordRejection(.communicator_mismatch);
            return .communicator_mismatch;
        }
        if (self.findSlotByPtr(fresh.ptr)) |existing| {
            if (self.endpoints[existing].release_faulted) {
                self.controller.recordRejection(.stale_endpoint);
                return .stale_endpoint;
            }
        }
        if (require_fresh_namespace and !self.isFreshNamespace(fresh)) {
            self.controller.recordRejection(.stale_endpoint);
            return .stale_endpoint;
        }
        self.controller.markReconnected();
        return null;
    }

    fn findSlotByPtr(self: *const RecoveringLink, link_ptr: *anyopaque) ?u8 {
        for (self.endpoints, 0..) |ep, i| {
            if (ep.active and ep.link.ptr == link_ptr) return @intCast(i);
        }
        return null;
    }

    fn findFreeSlot(self: *const RecoveringLink) ?u8 {
        for (self.endpoints, 0..) |ep, i| {
            if (!ep.active) return @intCast(i);
        }
        return null;
    }

    fn swapEndpoint(self: *RecoveringLink, fresh: sr.Link) sr.Error!void {
        const old_slot = self.active_slot;
        if (self.findSlotByPtr(fresh.ptr)) |existing| {
            self.endpoints[existing].link = fresh;
            self.endpoints[existing].retired = false;
            self.active_slot = existing;
            if (existing != old_slot) {
                if (self.endpoints[old_slot].outstanding == 0) {
                    const old_link = self.endpoints[old_slot].link;
                    self.endpoints[old_slot] = .{};
                    if (self.hooks.on_endpoint_drained) |cb| cb(self.hooks.ctx, old_link);
                } else {
                    self.endpoints[old_slot].retired = true;
                }
            }
            return;
        }
        const old_link = self.endpoints[old_slot].link;
        if (self.endpoints[old_slot].outstanding == 0) {
            self.endpoints[old_slot] = .{ .active = true, .retired = false, .release_faulted = false, .link = fresh, .outstanding = 0 };
            if (self.hooks.on_endpoint_drained) |cb| cb(self.hooks.ctx, old_link);
            return;
        }
        const new_slot = self.findFreeSlot() orelse return error.Outstanding;
        self.endpoints[old_slot].retired = true;
        self.endpoints[new_slot] = .{ .active = true, .retired = false, .release_faulted = false, .link = fresh, .outstanding = 0 };
        self.active_slot = new_slot;
    }

    fn activeLink(self: *RecoveringLink) sr.Link {
        return self.endpoints[self.active_slot].link;
    }

    fn activeBlocked(self: *const RecoveringLink) bool {
        return self.controller.state == .quarantined or self.endpoints[self.active_slot].release_faulted;
    }

    fn selfPtr(ptr: *anyopaque) *RecoveringLink {
        return @ptrCast(@alignCast(ptr));
    }

    fn rankFn(ptr: *anyopaque) u32 {
        return selfPtr(ptr).expected_rank;
    }

    fn sizeFn(ptr: *anyopaque) u32 {
        return selfPtr(ptr).expected_size;
    }

    fn isRecoverable(err: sr.Error) bool {
        return err == error.PeerDown or err == error.PeerTimeout;
    }

    fn canAutoRecover(self: *const RecoveringLink, err: sr.Error) bool {
        return self.mode == .point_to_point and isRecoverable(err) and self.total_outstanding_views == 0;
    }

    fn validateDataFrame(self: *const RecoveringLink, peer: u32, raw: []const u8) bool {
        if (raw.len < data_frame_bytes) return false;
        if (!std.mem.eql(u8, raw[0..4], &data_magic)) return false;
        const from = std.mem.readInt(u32, raw[4..8], .little);
        const msg_epoch = std.mem.readInt(u64, raw[8..16], .little);
        const msg_step = std.mem.readInt(u64, raw[16..24], .little);
        return from == peer and msg_epoch == self.active_epoch and msg_step == self.active_step;
    }

    fn sendRaw(self: *RecoveringLink, peer: u32, payload: []const u8) sr.Error!void {
        self.activeLink().send(peer, payload) catch |err| {
            if (!self.canAutoRecover(err)) return err;
            try self.recoverEndpoint();
            return self.activeLink().send(peer, payload);
        };
    }

    fn sendFn(ptr: *anyopaque, peer: u32, bytes: []const u8) sr.Error!void {
        const self = selfPtr(ptr);
        if (self.activeBlocked()) return error.PeerDown;
        if (!self.epoch_framed) return self.sendRaw(peer, bytes);
        const total = std.math.add(usize, data_frame_bytes, bytes.len) catch return error.TooLarge;
        var stack: [16384]u8 = undefined;
        const heap: ?[]u8 = if (total > stack.len) std.heap.page_allocator.alloc(u8, total) catch return error.TooLarge else null;
        defer if (heap) |b| std.heap.page_allocator.free(b);
        const buf = heap orelse stack[0..total];
        @memcpy(buf[0..4], &data_magic);
        std.mem.writeInt(u32, buf[4..8], self.expected_rank, .little);
        std.mem.writeInt(u64, buf[8..16], self.active_epoch, .little);
        std.mem.writeInt(u64, buf[16..24], self.active_step, .little);
        @memcpy(buf[data_frame_bytes..], bytes);
        return self.sendRaw(peer, buf);
    }

    fn nextFn(ptr: *anyopaque, peer: u32) sr.Error!?[]const u8 {
        const self = selfPtr(ptr);
        if (self.activeBlocked()) return error.PeerDown;
        if (peer >= max_tracked_peers or self.peer_views[peer].len >= max_views_per_peer) {
            return error.Outstanding;
        }
        const maybe_view = self.activeLink().next(peer) catch |err| blk: {
            if (!self.canAutoRecover(err)) return err;
            try self.recoverEndpoint();
            break :blk try self.activeLink().next(peer);
        };
        if (maybe_view) |view| {
            if (self.epoch_framed and !self.validateDataFrame(peer, view)) {
                self.stale_frames_rejected += 1;
                self.controller.recordRejection(.stale_endpoint);
                if (self.hasEndpointPtr(peer, self.activeLink().ptr)) {
                    std.debug.assert(self.peer_views[peer].push(.{ .slot = self.active_slot, .rejected = true }));
                    self.endpoints[self.active_slot].outstanding += 1;
                    self.total_outstanding_views += 1;
                } else {
                    self.activeLink().release(peer) catch {
                        std.debug.assert(self.peer_views[peer].push(.{ .slot = self.active_slot, .rejected = true }));
                        self.endpoints[self.active_slot].outstanding += 1;
                        self.total_outstanding_views += 1;
                        self.recordReleaseFault(self.active_slot);
                    };
                }
                return error.Protocol;
            }
            std.debug.assert(self.peer_views[peer].push(.{ .slot = self.active_slot, .rejected = false }));
            self.endpoints[self.active_slot].outstanding += 1;
            self.total_outstanding_views += 1;
            return if (self.epoch_framed) view[data_frame_bytes..] else view;
        }
        return null;
    }

    fn hasEndpointPtr(self: *const RecoveringLink, peer: u32, link_ptr: *anyopaque) bool {
        const pv = &self.peer_views[peer];
        var i: u8 = 0;
        while (i < pv.len) : (i += 1) {
            const slot = pv.entries[(pv.head + i) % max_views_per_peer].slot;
            if (self.endpoints[slot].link.ptr == link_ptr) return true;
        }
        return false;
    }

    fn recordReleaseFault(self: *RecoveringLink, slot_idx: u8) void {
        self.endpoints[slot_idx].release_faulted = true;
        self.release_failures += 1;
        self.controller.state = .quarantined;
    }

    fn releaseHead(self: *RecoveringLink, peer: u32) sr.Error!void {
        const entry = self.peer_views[peer].peek() orelse return error.Protocol;
        const owner = &self.endpoints[entry.slot];
        const owner_link = owner.link;
        owner_link.release(peer) catch |err| {
            self.recordReleaseFault(entry.slot);
            return err;
        };
        _ = self.peer_views[peer].pop();
        owner.outstanding -= 1;
        self.total_outstanding_views -= 1;
        if (owner.retired and owner.outstanding == 0) {
            owner.* = .{};
            if (self.hooks.on_endpoint_drained) |cb| cb(self.hooks.ctx, owner_link);
        }
    }

    fn drainRejectedHead(self: *RecoveringLink, peer: u32) sr.Error!usize {
        var drained: usize = 0;
        while (self.peer_views[peer].peekRejected()) {
            try self.releaseHead(peer);
            drained += 1;
        }
        return drained;
    }

    fn releaseFn(ptr: *anyopaque, peer: u32) sr.Error!void {
        const self = selfPtr(ptr);
        if (peer < max_tracked_peers) {
            const drained_before = try self.drainRejectedHead(peer);
            if (self.peer_views[peer].peek() != null) {
                try self.releaseHead(peer);
                _ = try self.drainRejectedHead(peer);
                return;
            }
            if (drained_before > 0) return error.Protocol;
        }
        const active_slot = self.active_slot;
        self.activeLink().release(peer) catch |err| {
            if (err != error.Protocol) self.recordReleaseFault(active_slot);
            return err;
        };
    }

    fn flushFn(ptr: *anyopaque) sr.Error!void {
        const self = selfPtr(ptr);
        if (self.activeBlocked()) return error.PeerDown;
        self.activeLink().flush() catch |err| {
            if (!self.canAutoRecover(err)) return err;
            try self.recoverEndpoint();
            return self.activeLink().flush();
        };
    }
};
