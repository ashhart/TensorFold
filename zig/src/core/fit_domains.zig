//! The memory a plan may use, by physical domain and rank: measured room, reserves and aliased allocations.
const std = @import("std");
const plan = @import("low_memory_plan.zig");

pub const GiB: u64 = 1 << 30;

/// Where bytes live. A unified device and its host view share one physical pool; a discrete card never adds host RAM.
pub const Kind = enum { discrete, pinned_host, pageable_host, unified, carve_out, mapped_file, ssd };

/// How a backend derives the reserve: the CUDA/HIP card or host-shared formula, Metal's working-set margin, or given.
pub const Policy = enum { card, host_shared, metal_working_set, given };

pub const Domain = struct {
    kind: Kind,
    rank: u32 = 0,
    physical: u32 = 0, // views with the same number draw on one allocation pool
    total: ?u64,
    available: ?u64, // null: unknown, never replaced by the total
    held: u64 = 0,
    cap: ?u64 = null,
    reserve: u64,
    policy: Policy,
    measured: bool = true, // false: declared by a caller or a mock, so physical fit stays unestablished

    /// Room past the reserve and under the cap: min(sat(free - reserve), sat(cap - held)); free already counts `held`.
    pub fn usable(d: Domain) error{MeasurementUnavailable}!u64 {
        const free = d.available orelse return error.MeasurementUnavailable;
        const left = free -| d.reserve;
        return if (d.cap) |cap| @min(left, cap -| d.held) else left;
    }

    /// The planner's tier: the usable bytes above the reserve, so `TierLimit.usable` returns them exactly.
    pub fn tier(d: Domain) error{ MeasurementUnavailable, MemoryAccountingOverflow }!plan.TierLimit {
        const room = try d.usable();
        const limit = std.math.add(u64, room, d.reserve) catch return error.MemoryAccountingOverflow;
        return .{ .limit_bytes = limit, .reserve_bytes = d.reserve };
    }
};

/// The default reserve: max(1 GiB, total/32) on a card or carve-out, max(4 GiB, total/10) host-shared, 2 GiB on Metal.
pub fn defaultReserve(policy: Policy, total: u64) u64 {
    return switch (policy) {
        .card => @max(GiB, total / 32),
        .host_shared => @max(4 * GiB, total / 10),
        .metal_working_set => 2 * GiB,
        .given => 0,
    };
}

/// A fully available pool of `total` bytes under the default reserve of `policy`: a mock or capacity class, unmeasured.
pub fn declared(kind: Kind, policy: Policy, total: u64) Domain {
    return .{ .kind = kind, .total = total, .available = total, .reserve = defaultReserve(policy, total), .policy = policy, .measured = false };
}

/// Metal's room: the working-set ceiling less what the device already holds, with the 2 GiB margin as reserve.
pub fn metal(working_set: u64, allocated: u64) Domain {
    return .{ .kind = .unified, .total = working_set, .available = working_set -| allocated, .reserve = 2 * GiB, .policy = .metal_working_set };
}

/// The device domain every rank must fit: the smallest usable room, so a 24 and a 16 GiB rank plan at 16.
pub fn limiting(domains: []const Domain) error{ MeasurementUnavailable, NoDeviceDomain }!usize {
    var best: ?usize = null;
    var room: u64 = 0;
    for (domains, 0..) |d, i| {
        if (!device(d.kind)) continue;
        const r = try d.usable();
        if (best == null or r < room) {
            best = i;
            room = r;
        }
    }
    return best orelse error.NoDeviceDomain;
}

pub fn device(kind: Kind) bool {
    return kind == .discrete or kind == .unified or kind == .carve_out;
}

/// One allocation's bytes in a domain view; views of the same `backing` (one physical allocation) charge once.
pub const Charge = struct { domain: u32, backing: u64, bytes: u64 };

pub const Over = struct { domain: u32, charged: u64, usable: u64 };

pub const CheckError = error{ MeasurementUnavailable, MemoryAccountingOverflow, BadCharge };

/// The first domain view whose physical pool's charges, each backing counted once at its largest view, pass its room.
pub fn check(domains: []const Domain, charges: []const Charge) CheckError!?Over {
    for (charges) |c| if (c.domain >= domains.len) return error.BadCharge;
    for (domains, 0..) |d, i| {
        var charged: u64 = 0;
        for (charges, 0..) |c, n| {
            if (domains[c.domain].physical != d.physical or !firstOfBacking(domains, charges, n, d.physical)) continue;
            const bytes = largestOfBacking(domains, charges, c.backing, d.physical);
            charged = std.math.add(u64, charged, bytes) catch return error.MemoryAccountingOverflow;
        }
        const room = try d.usable();
        if (charged > room) return .{ .domain = @intCast(i), .charged = charged, .usable = room };
    }
    return null;
}

fn firstOfBacking(domains: []const Domain, charges: []const Charge, n: usize, physical: u32) bool {
    for (charges[0..n]) |c| if (c.backing == charges[n].backing and domains[c.domain].physical == physical) return false;
    return true;
}

fn largestOfBacking(domains: []const Domain, charges: []const Charge, backing: u64, physical: u32) u64 {
    var bytes: u64 = 0;
    for (charges) |c| {
        if (c.backing == backing and domains[c.domain].physical == physical) bytes = @max(bytes, c.bytes);
    }
    return bytes;
}
