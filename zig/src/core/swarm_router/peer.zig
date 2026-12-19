const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Digest = [32]u8;
pub const zero_digest: Digest = @splat(0);
pub const max_kv_hit_ratio_bps: u16 = 10_000;

pub const Backend = enum {
    metal,
    cuda,
    xpu,
    vulkan,
    cpu,

    pub fn name(self: Backend) []const u8 {
        return switch (self) {
            .metal => "metal",
            .cuda => "cuda",
            .xpu => "xpu",
            .vulkan => "vulkan",
            .cpu => "cpu",
        };
    }
};

pub const Peer = struct {
    peer_id: []const u8,
    backend: Backend,
    weight_digest: Digest,
    exactness_seal: Digest = zero_digest,
    max_parallel: u32,
    active_requests: u32 = 0,
    kv_hit_ratio_bps: u16 = 0,
    est_queue_wait_us: u64 = 0,
    healthy: bool = true,

    pub fn isSealed(self: Peer) bool {
        return isSealedDigest(self.exactness_seal);
    }

    pub fn hasCapacity(self: Peer) bool {
        return self.active_requests < self.max_parallel;
    }

    pub fn isDraining(self: Peer) bool {
        return self.active_requests >= self.max_parallel and self.active_requests > 0;
    }
};

pub const RegistryOptions = struct {
    strict_positive_parallel: bool = false,
};

pub const RegistryError = error{
    InvalidPeerId,
    DuplicatePeer,
    UnknownPeer,
    InvalidKvHitRatio,
    InvalidMaxParallel,
    PeerBusy,
    CapacityExceeded,
    DoubleRelease,
    OutOfMemory,
};

pub fn isSealedDigest(digest: Digest) bool {
    return !std.mem.eql(u8, &digest, &zero_digest);
}

pub fn validatePeerId(peer_id: []const u8) error{InvalidPeerId}!void {
    if (peer_id.len == 0) return error.InvalidPeerId;
    if (!std.unicode.utf8ValidateSlice(peer_id)) return error.InvalidPeerId;
}

/// Owns peer descriptors and exactness seals with no-mutation error guarantees.
pub const PeerRegistry = struct {
    allocator: Allocator,
    options: RegistryOptions,
    entries: std.ArrayList(Peer) = .empty,
    index: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn init(allocator: Allocator, options: RegistryOptions) PeerRegistry {
        return .{
            .allocator = allocator,
            .options = options,
        };
    }

    pub fn deinit(self: *PeerRegistry) void {
        for (self.entries.items) |entry| {
            self.allocator.free(entry.peer_id);
        }
        self.entries.deinit(self.allocator);
        self.index.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn count(self: *const PeerRegistry) usize {
        return self.entries.items.len;
    }

    pub fn peers(self: *const PeerRegistry) []const Peer {
        return self.entries.items;
    }

    pub fn get(self: *const PeerRegistry, peer_id: []const u8) ?Peer {
        const idx = self.index.get(peer_id) orelse return null;
        return self.entries.items[idx];
    }

    pub fn getConstPtr(self: *const PeerRegistry, peer_id: []const u8) ?*const Peer {
        const idx = self.index.get(peer_id) orelse return null;
        return &self.entries.items[idx];
    }

    pub fn register(self: *PeerRegistry, peer: Peer) RegistryError!void {
        try validatePeerId(peer.peer_id);
        if (peer.kv_hit_ratio_bps > max_kv_hit_ratio_bps) return error.InvalidKvHitRatio;
        if (self.options.strict_positive_parallel and peer.max_parallel == 0) {
            return error.InvalidMaxParallel;
        }
        if (self.index.contains(peer.peer_id)) return error.DuplicatePeer;

        try self.entries.ensureUnusedCapacity(self.allocator, 1);
        try self.index.ensureUnusedCapacity(self.allocator, 1);
        const owned_id = try self.allocator.dupe(u8, peer.peer_id);

        var stored = peer;
        stored.peer_id = owned_id;
        const idx = self.entries.items.len;
        self.entries.appendAssumeCapacity(stored);
        self.index.putAssumeCapacityNoClobber(owned_id, idx);
    }

    pub fn unregister(self: *PeerRegistry, peer_id: []const u8) RegistryError!void {
        const idx = self.index.get(peer_id) orelse return error.UnknownPeer;
        if (self.entries.items[idx].active_requests > 0) return error.PeerBusy;

        const removed_id = self.entries.items[idx].peer_id;
        const removed = self.index.remove(removed_id);
        std.debug.assert(removed);

        const last_idx = self.entries.items.len - 1;
        if (idx != last_idx) {
            const moved = self.entries.items[last_idx];
            self.entries.items[idx] = moved;
            const moved_idx = self.index.getPtr(moved.peer_id) orelse unreachable;
            moved_idx.* = idx;
        }
        self.entries.items.len = last_idx;
        self.allocator.free(removed_id);
    }

    /// Updates max_parallel at runtime without disturbing active_requests already in flight.
    pub fn setMaxParallel(self: *PeerRegistry, peer_id: []const u8, new_cap: u32) RegistryError!void {
        return self.setMaxParallelChecked(peer_id, new_cap, self.options.strict_positive_parallel);
    }

    pub fn setMaxParallelChecked(
        self: *PeerRegistry,
        peer_id: []const u8,
        new_cap: u32,
        strict_positive: bool,
    ) RegistryError!void {
        const idx = self.index.get(peer_id) orelse return error.UnknownPeer;
        if (strict_positive and new_cap == 0) return error.InvalidMaxParallel;
        self.entries.items[idx].max_parallel = new_cap;
    }

    pub fn setHealth(self: *PeerRegistry, peer_id: []const u8, healthy: bool) RegistryError!void {
        const idx = self.index.get(peer_id) orelse return error.UnknownPeer;
        self.entries.items[idx].healthy = healthy;
    }

    pub fn updateTelemetry(
        self: *PeerRegistry,
        peer_id: []const u8,
        kv_hit_ratio_bps: u16,
        est_queue_wait_us: u64,
    ) RegistryError!void {
        if (kv_hit_ratio_bps > max_kv_hit_ratio_bps) return error.InvalidKvHitRatio;
        const idx = self.index.get(peer_id) orelse return error.UnknownPeer;
        self.entries.items[idx].kv_hit_ratio_bps = kv_hit_ratio_bps;
        self.entries.items[idx].est_queue_wait_us = est_queue_wait_us;
    }

    pub fn updateSeal(self: *PeerRegistry, peer_id: []const u8, exactness_seal: Digest) RegistryError!void {
        const idx = self.index.get(peer_id) orelse return error.UnknownPeer;
        self.entries.items[idx].exactness_seal = exactness_seal;
    }

    pub fn acquireSlot(self: *PeerRegistry, peer_id: []const u8) RegistryError!void {
        const idx = self.index.get(peer_id) orelse return error.UnknownPeer;
        const entry = &self.entries.items[idx];
        if (entry.active_requests >= entry.max_parallel) return error.CapacityExceeded;
        entry.active_requests += 1;
    }

    pub fn releaseSlot(self: *PeerRegistry, peer_id: []const u8) RegistryError!void {
        const idx = self.index.get(peer_id) orelse return error.UnknownPeer;
        const entry = &self.entries.items[idx];
        if (entry.active_requests == 0) return error.DoubleRelease;
        entry.active_requests -= 1;
    }
};
