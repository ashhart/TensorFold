const std = @import("std");
const Allocator = std.mem.Allocator;
const peer_mod = @import("peer.zig");
const audit_mod = @import("audit_header.zig");

pub const Backend = peer_mod.Backend;
pub const Digest = peer_mod.Digest;
pub const Peer = peer_mod.Peer;
pub const PeerRegistry = peer_mod.PeerRegistry;
pub const RegistryError = peer_mod.RegistryError;
pub const AuditDirectives = audit_mod.AuditDirectives;
pub const Header = audit_mod.Header;

pub const default_affinity_weight_us_per_bps: u64 = 10;

pub const RoutingPolicy = struct {
    require_exact_seal: bool = false,
    expected_seal: ?Digest = null,
    affinity_weight_us_per_bps: u64 = default_affinity_weight_us_per_bps,
    strict_positive_parallel: bool = false,
};

pub const RouteRequest = struct {
    weight_digest: Digest,
    audit: AuditDirectives = .{},
    require_exact_seal: bool = false,
};

pub const RouteDecision = struct {
    peer_id: []const u8,
    backend: Backend,
    exactness_seal: Digest,
    score: i128,
    est_queue_wait_us: u64,
    active_requests: u32,
    bypass_cache: bool,
};

/// Plain value handle: copies stay safe to pass to `release` after the peer is unregistered.
pub const Lease = struct {
    lease_id: u64,
    backend: Backend,
    exactness_seal: Digest,
    score: i128,
    bypass_cache: bool,
};

pub const RouteError = error{
    NoEligiblePeer,
    SealMismatch,
};

pub const AcquireError = RouteError || error{
    LeaseIdOverflow,
    OutOfMemory,
};

pub const HeaderAcquireError = AcquireError || audit_mod.ParseError;

pub const ReleaseError = error{
    UnknownLease,
    DoubleRelease,
    UnknownPeer,
};

/// Exact integer serving score: prefix-affinity weighted bonus minus estimated queue wait.
pub fn computeServingScore(
    kv_hit_ratio_bps: u16,
    est_queue_wait_us: u64,
    affinity_weight_us_per_bps: u64,
) i128 {
    const affinity_bonus: i128 = @as(i128, kv_hit_ratio_bps) * @as(i128, affinity_weight_us_per_bps);
    return affinity_bonus - @as(i128, est_queue_wait_us);
}

fn isBetterAuditCandidate(candidate: Peer, current: RouteDecision) bool {
    if (candidate.est_queue_wait_us != current.est_queue_wait_us) {
        return candidate.est_queue_wait_us < current.est_queue_wait_us;
    }
    if (candidate.active_requests != current.active_requests) {
        return candidate.active_requests < current.active_requests;
    }
    return std.mem.order(u8, candidate.peer_id, current.peer_id) == .lt;
}

fn isBetterServingCandidate(candidate: Peer, score: i128, current: RouteDecision) bool {
    if (score != current.score) return score > current.score;
    return std.mem.order(u8, candidate.peer_id, current.peer_id) == .lt;
}

/// Deterministic cross-vendor scheduler with exactness-seal enforcement and lease tracking.
pub const SwarmRouter = struct {
    allocator: Allocator,
    policy: RoutingPolicy,
    registry: PeerRegistry,
    active_leases: std.AutoHashMapUnmanaged(u64, []u8) = .empty,
    next_lease_id: u64 = 1,

    pub fn init(allocator: Allocator, policy: RoutingPolicy) SwarmRouter {
        return .{
            .allocator = allocator,
            .policy = policy,
            .registry = PeerRegistry.init(allocator, .{
                .strict_positive_parallel = policy.strict_positive_parallel,
            }),
        };
    }

    pub fn deinit(self: *SwarmRouter) void {
        var owners = self.active_leases.valueIterator();
        while (owners.next()) |owner| self.allocator.free(owner.*);
        self.active_leases.deinit(self.allocator);
        self.registry.deinit();
        self.* = undefined;
    }

    pub fn registerPeer(self: *SwarmRouter, peer: Peer) RegistryError!void {
        try self.registry.register(peer);
    }

    pub fn unregisterPeer(self: *SwarmRouter, peer_id: []const u8) RegistryError!void {
        try self.registry.unregister(peer_id);
    }

    pub fn setMaxParallel(self: *SwarmRouter, peer_id: []const u8, new_cap: u32) RegistryError!void {
        try self.registry.setMaxParallel(peer_id, new_cap);
    }

    pub fn setMaxParallelChecked(
        self: *SwarmRouter,
        peer_id: []const u8,
        new_cap: u32,
        strict_positive: bool,
    ) RegistryError!void {
        try self.registry.setMaxParallelChecked(peer_id, new_cap, strict_positive);
    }

    pub fn setHealth(self: *SwarmRouter, peer_id: []const u8, healthy: bool) RegistryError!void {
        try self.registry.setHealth(peer_id, healthy);
    }

    pub fn updateTelemetry(
        self: *SwarmRouter,
        peer_id: []const u8,
        kv_hit_ratio_bps: u16,
        est_queue_wait_us: u64,
    ) RegistryError!void {
        try self.registry.updateTelemetry(peer_id, kv_hit_ratio_bps, est_queue_wait_us);
    }

    pub fn updateSeal(self: *SwarmRouter, peer_id: []const u8, exactness_seal: Digest) RegistryError!void {
        try self.registry.updateSeal(peer_id, exactness_seal);
    }

    pub fn getPeer(self: *const SwarmRouter, peer_id: []const u8) ?Peer {
        return self.registry.get(peer_id);
    }

    pub fn peerCount(self: *const SwarmRouter) usize {
        return self.registry.count();
    }

    pub fn activeLeaseCount(self: *const SwarmRouter) usize {
        return self.active_leases.count();
    }

    /// Owning peer of an active lease; the slice is router-owned and valid only until that lease is released.
    pub fn leasePeerId(self: *const SwarmRouter, lease_id: u64) ?[]const u8 {
        return self.active_leases.get(lease_id);
    }

    /// Selects the winning peer without mutating active request counts or leases.
    pub fn select(self: *const SwarmRouter, req: RouteRequest) RouteError!RouteDecision {
        const require_seal = self.policy.require_exact_seal or
            req.require_exact_seal or
            self.policy.expected_seal != null or
            req.audit.required_seal != null;

        const expected_seal: ?Digest = blk: {
            if (self.policy.expected_seal) |pol_seal| {
                if (req.audit.required_seal) |req_seal| {
                    if (!std.mem.eql(u8, &pol_seal, &req_seal)) return error.SealMismatch;
                }
                break :blk pol_seal;
            }
            break :blk req.audit.required_seal;
        };

        if (expected_seal) |seal| {
            if (!peer_mod.isSealedDigest(seal)) return error.SealMismatch;
        }

        var had_pre_seal_candidate = false;
        var best: ?RouteDecision = null;

        for (self.registry.peers()) |candidate| {
            if (!candidate.healthy or !candidate.hasCapacity()) continue;
            if (!std.mem.eql(u8, &candidate.weight_digest, &req.weight_digest)) continue;
            had_pre_seal_candidate = true;

            if (require_seal) {
                if (!candidate.isSealed()) continue;
                if (expected_seal) |seal| {
                    if (!std.mem.eql(u8, &candidate.exactness_seal, &seal)) continue;
                }
            }

            const score: i128 = if (req.audit.bypass_cache)
                -@as(i128, candidate.est_queue_wait_us)
            else
                computeServingScore(
                    candidate.kv_hit_ratio_bps,
                    candidate.est_queue_wait_us,
                    self.policy.affinity_weight_us_per_bps,
                );

            const decision: RouteDecision = .{
                .peer_id = candidate.peer_id,
                .backend = candidate.backend,
                .exactness_seal = candidate.exactness_seal,
                .score = score,
                .est_queue_wait_us = candidate.est_queue_wait_us,
                .active_requests = candidate.active_requests,
                .bypass_cache = req.audit.bypass_cache,
            };

            if (best) |current| {
                const better = if (req.audit.bypass_cache)
                    isBetterAuditCandidate(candidate, current)
                else
                    isBetterServingCandidate(candidate, score, current);
                if (!better) continue;
            }
            best = decision;
        }

        if (best) |winner| return winner;
        if (require_seal and had_pre_seal_candidate) return error.SealMismatch;
        return error.NoEligiblePeer;
    }

    /// Selects a peer and atomically acquires an admission lease with zero mutation on error.
    pub fn acquire(self: *SwarmRouter, req: RouteRequest) AcquireError!Lease {
        if (self.next_lease_id == std.math.maxInt(u64)) return error.LeaseIdOverflow;
        const decision = try self.select(req);
        try self.active_leases.ensureUnusedCapacity(self.allocator, 1);
        const owner = try self.allocator.dupe(u8, decision.peer_id);

        self.registry.acquireSlot(decision.peer_id) catch unreachable;
        const lease_id = self.next_lease_id;
        self.next_lease_id += 1;
        self.active_leases.putAssumeCapacityNoClobber(lease_id, owner);

        return .{
            .lease_id = lease_id,
            .backend = decision.backend,
            .exactness_seal = decision.exactness_seal,
            .score = decision.score,
            .bypass_cache = decision.bypass_cache,
        };
    }

    pub fn acquireFromHeaders(
        self: *SwarmRouter,
        weight_digest: Digest,
        headers: []const Header,
        require_exact_seal: bool,
    ) HeaderAcquireError!Lease {
        const audit = try audit_mod.parseHeaders(headers);
        return self.acquire(.{
            .weight_digest = weight_digest,
            .audit = audit,
            .require_exact_seal = require_exact_seal,
        });
    }

    /// Releases a lease by its id alone; the owning peer comes from the router's own active entry.
    pub fn release(self: *SwarmRouter, lease: Lease) ReleaseError!void {
        const entry = self.active_leases.getEntry(lease.lease_id) orelse {
            if (lease.lease_id == 0 or lease.lease_id >= self.next_lease_id) return error.UnknownLease;
            return error.DoubleRelease;
        };
        const owner = entry.value_ptr.*;

        self.registry.releaseSlot(owner) catch |err| switch (err) {
            error.UnknownPeer => return error.UnknownPeer,
            error.DoubleRelease => return error.DoubleRelease,
            else => unreachable,
        };
        self.active_leases.removeByPtr(entry.key_ptr);
        self.allocator.free(owner);
    }
};
