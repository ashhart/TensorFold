//! A backend's non-loading admission plan (#4816): the domains it charges and the ledger a close is proven by.
const std = @import("std");

/// One memory domain a plan charges: a device's VRAM or the host's own arena, with its capacity and owned bytes.
pub const Domain = struct {
    /// The domain's total capacity where the backend can read it (a device's full size, the host's RAM).
    capacity: ?u64 = null,
    /// The bytes free to allocate now, where the backend can read them.
    available: ?u64 = null,
    /// The bytes this process already owns in the domain when the plan was made.
    owned: u64 = 0,
    /// A configured ceiling for the domain (TENSORFOLD_CUDA_MEMORY_LIMIT_GB), when one applies.
    limit: ?u64 = null,
    /// The bytes the backend keeps free in the domain for its own work.
    reserve: u64 = 0,

    /// What a plan may still allocate: the free bytes less the reserve, under the limit and the capacity.
    pub fn room(d: Domain) ?u64 {
        const free = d.available orelse return null;
        var left = free -| d.reserve;
        if (d.limit) |l| left = @min(left, l -| d.owned);
        if (d.capacity) |c| left = @min(left, c -| d.owned);
        return left;
    }

    /// Room once a close gives back `closing` bytes: free plus those, less the reserve, under the limit and capacity.
    pub fn roomAfter(d: Domain, closing: u64) ?u64 {
        const free = d.available orelse return null;
        const released = @min(closing, d.owned);
        const kept = d.owned -| released;
        var left = (free +| released) -| d.reserve;
        if (d.limit) |l| left = @min(left, l -| kept);
        if (d.capacity) |c| left = @min(left, c -| kept);
        return left;
    }
};

/// How a backend proves a closed generation released the bytes it owned; .none refuses a switch.
pub const Release = enum { none, cuda_process_ledger };

/// A backend's non-loading admission plan for a checkpoint: the placement it resolved and what it needs, per domain.
pub const Plan = struct {
    /// The checkpoint after the backend's own resolution: aliases applied, effective rank/topology and vision tower.
    open: Open,
    /// The effective context window after the family's ceiling and the --context clamp; 0 when it cannot be read.
    context: u64 = 0,
    /// The bytes this rank's weights take, from the family's own plan (indexed tensors, split share, towers).
    weights: u64 = 0,
    /// Bytes the backend proves it must allocate on the device before it can serve this checkpoint.
    device_need: u64 = 0,
    /// The host-side bytes the same plan needs (pinned staging, host-mapped weights), where it can prove them.
    host_need: u64 = 0,
    device: Domain = .{},
    host: Domain = .{},
    /// The evidence this backend can give after a close; .none means a switch must not start.
    release: Release = .none,
    /// The bytes the release ledger documents as persistent across a close, per domain (tracked pools only).
    persistent: Owned = .{},
    /// What the backend cannot establish before loading; a switch refuses while this is non-empty.
    unavailable: []const u8 = "",
};

/// The bytes a process-owned ledger says are live now, per domain.
pub const Owned = struct {
    device: u64 = 0,
    host: u64 = 0,

    /// Per domain, `now` may not exceed the pre-load baseline by more than that domain's documented persistent pools.
    pub fn released(baseline: Owned, now: Owned, persistent: Owned) bool {
        return now.device <= baseline.device +| persistent.device and now.host <= baseline.host +| persistent.host;
    }

    /// What a close gives back in one domain: what the process owns less that domain's baseline and persistent pools.
    pub fn releasable(now: u64, baseline: u64, persistent: u64) u64 {
        return now -| (baseline +| persistent);
    }
};

const Open = @import("engine_api.zig").Open;
