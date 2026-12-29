//! The switch's admission and release rule (#4816): a backend's plan and its ledger are authoritative.
const std = @import("std");
const api = @import("engine_api");

/// What the switch makes of a backend plan before it touches the served model.
pub const Verdict = enum {
    fit,
    /// The backend cannot establish the plan, its release evidence, or a domain's capacity: never start.
    unavailable,
    /// The backend resolved a multi-rank or otherwise unsupported placement: never start.
    placement,
    /// The plan's device bytes exceed the device domain's room.
    too_large_device,
    /// The plan's host bytes exceed the host domain's room.
    too_large_host,
};

/// Whether `plan` may be admitted; a switch credits only what its close returns above the pre-load `baseline`.
pub fn verdict(plan: api.Plan, mode: Mode, baseline: api.Owned) Verdict {
    if (plan.release == .none) return .unavailable; // no per-domain release evidence: a close could not be proven
    if (plan.unavailable.len > 0) return .unavailable; // a planner input the backend cannot establish before loading
    if (plan.open.tp > 1 or plan.open.rank > 0) return .placement; // the effective, alias-resolved topology
    const device = deviceRoom(plan, mode, baseline) orelse return .unavailable; // no reading: never treated as free
    if (plan.device_need > device) return .too_large_device;
    if (plan.host_need > 0) {
        if (hostRoom(plan, mode, baseline) == null) return .unavailable;
        if (plan.host_need > hostRoom(plan, mode, baseline).?) return .too_large_host;
    }
    return .fit;
}

/// A plan's modes: `.cold` starts with nothing resident, `.switch` holds the outgoing model until its close.
pub const Mode = enum { cold, switch_preflight };

/// The device room a plan is judged by, in `mode`; null: no reading. A switch credits what its close returns.
pub fn deviceRoom(plan: api.Plan, mode: Mode, baseline: api.Owned) ?u64 {
    return switch (mode) {
        .cold => plan.device.room(),
        .switch_preflight => plan.device.roomAfter(api.Owned.releasable(plan.device.owned, baseline.device, plan.persistent.device)),
    };
}

/// The host room a plan is judged by, in `mode`; null: no reading. A switch credits what its close returns.
pub fn hostRoom(plan: api.Plan, mode: Mode, baseline: api.Owned) ?u64 {
    return switch (mode) {
        .cold => plan.host.room(),
        .switch_preflight => plan.host.roomAfter(api.Owned.releasable(plan.host.owned, baseline.host, plan.persistent.host)),
    };
}

/// The release rule: the backend's own ledger must come back to the pre-load baseline, with no percentage allowance.
pub fn releaseProven(baseline: api.Owned, now: api.Owned, persistent: api.Owned) bool {
    return api.Owned.released(baseline, now, persistent);
}

/// The refusal words for a plan the switch will not start.
pub fn reason(v: Verdict) []const u8 {
    return switch (v) {
        .fit => "",
        .unavailable => "the candidate's plan cannot be established before teardown (an unreadable capacity, a missing planner input, or no release evidence)",
        .placement => "the candidate resolves to a placement this switch does not re-plan (a multi-rank topology)",
        .too_large_device => "the candidate's device bytes exceed the device's free room",
        .too_large_host => "the candidate's host bytes exceed this host's free room",
    };
}

test "admission: an unavailable plan, a missing release ledger or an unknown domain capacity never starts" {
    const base: api.Plan = .{ .open = .{ .dir = "x", .model_type = "stub" }, .release = .cuda_process_ledger, .device = .{ .available = 10, .capacity = 10 } };
    var p = base;
    try std.testing.expectEqual(Verdict.fit, verdict(p, .cold, .{}));
    p.release = .none;
    try std.testing.expectEqual(Verdict.unavailable, verdict(p, .cold, .{}));
    p = base;
    p.unavailable = "the per-stream KV is established at load";
    try std.testing.expectEqual(Verdict.unavailable, verdict(p, .cold, .{}));
    p = base;
    p.device.available = null;
    try std.testing.expectEqual(Verdict.unavailable, verdict(p, .cold, .{}));
    // a device plan past its room is refused even with ample host capacity
    p = base;
    p.device_need = 11;
    p.host = .{ .available = 1 << 40, .capacity = 1 << 40 };
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p, .cold, .{}));
    p = base;
    p.host_need = 20;
    p.host = .{ .available = 10, .capacity = 10 };
    try std.testing.expectEqual(Verdict.too_large_host, verdict(p, .cold, .{}));
    p = base;
    p.open.tp = 2;
    try std.testing.expectEqual(Verdict.placement, verdict(p, .cold, .{}));
    // the reserve and the limit shrink the device's room, and the owned bytes count against the limit
    p = base;
    p.device = .{ .available = 10, .capacity = 10, .reserve = 2, .limit = 9 };
    p.device_need = 8;
    try std.testing.expectEqual(Verdict.fit, verdict(p, .cold, .{}));
    p.device_need = 9;
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p, .cold, .{}));
    p.device.owned = 2;
    p.device_need = 8;
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p, .cold, .{})); // 9 limit less 2 owned leaves 7
}

test "admission: a switch credits the bytes the outgoing close gives back, under the capacity and the limit" {
    const gib: u64 = 1 << 30;
    // a 24 GiB device: 16 GiB of model A is resident, 8 GiB free, 1 GiB kept for the backend
    const base: api.Plan = .{
        .open = .{ .dir = "x", .model_type = "stub" },
        .release = .cuda_process_ledger,
        .device = .{ .capacity = 24 * gib, .available = 8 * gib, .owned = 16 * gib, .reserve = gib },
    };
    // the cold reading cannot see A's bytes as free: that plan is the switch's, not the cold start's
    try std.testing.expectEqual(@as(?u64, 7 * gib), deviceRoom(base, .cold, .{}));
    try std.testing.expectEqual(@as(?u64, 23 * gib), deviceRoom(base, .switch_preflight, .{})); // 8 free + 16 returned - 1 reserve
    var p = base;
    p.weights = 16 * gib;
    p.device_need = 16 * gib;
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p, .cold, .{}));
    try std.testing.expectEqual(Verdict.fit, verdict(p, .switch_preflight, .{})); // A's 16 GiB make room for B's 16 GiB
    p.device_need = 24 * gib;
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p, .switch_preflight, .{})); // past the 23 GiB the close returns
    // a documented persistent pool stays charged: 4 GiB of A is never given back
    p.device_need = 20 * gib;
    p.persistent = .{ .device = 4 * gib };
    try std.testing.expectEqual(@as(?u64, 19 * gib), deviceRoom(p, .switch_preflight, .{}));
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p, .switch_preflight, .{}));
    // the credit never exceeds the capacity or the limit either
    p = base;
    p.persistent = .{};
    p.device.limit = 20 * gib;
    try std.testing.expectEqual(@as(?u64, 20 * gib), deviceRoom(p, .switch_preflight, .{})); // the limit less nothing kept
    p.device.limit = null;
    p.device.available = 32 * gib; // a reading past the card's own size cannot grow the room
    try std.testing.expectEqual(@as(?u64, 24 * gib), deviceRoom(p, .switch_preflight, .{}));
    // the host domain follows the same rule when a plan charges it
    p = base;
    p.device = .{ .available = 64 * gib, .capacity = 96 * gib };
    p.host_need = 32 * gib;
    p.host = .{ .capacity = 64 * gib, .available = 8 * gib, .owned = 24 * gib };
    try std.testing.expectEqual(Verdict.too_large_host, verdict(p, .cold, .{}));
    try std.testing.expectEqual(Verdict.fit, verdict(p, .switch_preflight, .{}));
    p.host_need = 33 * gib;
    try std.testing.expectEqual(Verdict.too_large_host, verdict(p, .switch_preflight, .{}));
}

test "release: the ledger must return to the baseline, and only documented persistent pools may remain" {
    const base: api.Owned = .{ .device = 100, .host = 50 };
    try std.testing.expect(releaseProven(base, base, .{}));
    try std.testing.expect(!releaseProven(base, .{ .device = 101, .host = 50 }, .{})); // one live byte is not a percentage
    try std.testing.expect(!releaseProven(base, .{ .device = 100, .host = 50 + 48 << 20 }, .{}));
    try std.testing.expect(releaseProven(base, .{ .device = 100 + 64, .host = 50 }, .{ .device = 64 })); // a documented tracked pool
    try std.testing.expect(!releaseProven(base, .{ .device = 100 + 65, .host = 50 }, .{ .device = 64 }));
    // the 16 GiB model whose close keeps 8 GiB charged on the device is never released
    const before: api.Owned = .{ .device = 0, .host = 0 };
    try std.testing.expect(!releaseProven(before, .{ .device = 8 << 30, .host = 0 }, .{}));
}

test "admission: a switch credits only what its close returns above the pre-load baseline" {
    const gib: u64 = 1 << 30;
    // A 24 GiB card, 4 GiB of the ledger already there before the model loaded, 16 GiB of A live, 8 GiB free
    const base: api.Plan = .{
        .open = .{ .dir = "x", .model_type = "stub" },
        .release = .cuda_process_ledger,
        .device = .{ .capacity = 24 * gib, .available = 8 * gib, .owned = 20 * gib },
    };
    const pre: api.Owned = .{ .device = 4 * gib, .host = 0 };
    // the credit is owned less (baseline + persistent): 20 - 4 = 16 GiB returns, not 20
    try std.testing.expectEqual(@as(?u64, 24 * gib), deviceRoom(base, .switch_preflight, .{}));
    try std.testing.expectEqual(@as(?u64, 20 * gib), deviceRoom(base, .switch_preflight, pre));
    var p = base;
    p.device_need = 21 * gib;
    // the old `owned - persistent` credit (24 GiB of room) would have admitted this; the baseline does not
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p, .switch_preflight, pre));
    p.device_need = 20 * gib;
    try std.testing.expectEqual(Verdict.fit, verdict(p, .switch_preflight, pre));
    // a documented persistent pool is charged on top of the baseline
    p.device_need = 20 * gib;
    p.persistent = .{ .device = gib };
    try std.testing.expectEqual(@as(?u64, 19 * gib), deviceRoom(p, .switch_preflight, pre));
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p, .switch_preflight, pre));
    // and the cold reading never sees the baseline or the credit: 8 free, under the 4 GiB the 24 GiB card leaves
    try std.testing.expectEqual(@as(?u64, 4 * gib), deviceRoom(p, .cold, pre));
}

test "admission: a switch preserves the host reserve after crediting only releasable pins" {
    const gib: u64 = 1 << 30;
    var p: api.Plan = .{
        .open = .{ .dir = "x", .model_type = "stub" },
        .release = .cuda_process_ledger,
        .device = .{ .capacity = 64 * gib, .available = 64 * gib },
        .host = .{ .capacity = 64 * gib, .available = 8 * gib, .owned = 24 * gib, .reserve = 2 * gib },
        .host_need = 26 * gib,
    };
    const baseline: api.Owned = .{ .host = 4 * gib };
    try std.testing.expectEqual(@as(?u64, 6 * gib), hostRoom(p, .cold, baseline));
    try std.testing.expectEqual(@as(?u64, 26 * gib), hostRoom(p, .switch_preflight, baseline));
    try std.testing.expectEqual(Verdict.fit, verdict(p, .switch_preflight, baseline));
    p.host_need += 1;
    try std.testing.expectEqual(Verdict.too_large_host, verdict(p, .switch_preflight, baseline));
}

test "admission: a persistent pool in one domain never relaxes the other domain's credit or proof" {
    const gib: u64 = 1 << 30;
    const base: api.Plan = .{
        .open = .{ .dir = "x", .model_type = "stub" },
        .release = .cuda_process_ledger,
        .device = .{ .capacity = 24 * gib, .available = 8 * gib, .owned = 16 * gib },
        .host = .{ .capacity = 64 * gib, .available = 8 * gib, .owned = 24 * gib },
    };
    // 4 GiB of device persistent pools do not touch the host's credit (24 owned - 0 baseline - 0 host persistent)
    var p = base;
    p.persistent = .{ .device = 4 * gib };
    p.host_need = 33 * gib; // 8 free + 24 returned = 32
    try std.testing.expectEqual(Verdict.too_large_host, verdict(p, .switch_preflight, .{}));
    p.persistent = .{ .host = 4 * gib };
    p.host_need = 28 * gib; // the host's own 4 GiB pool: 8 free + 20 returned
    try std.testing.expectEqual(Verdict.fit, verdict(p, .switch_preflight, .{}));
    p.host_need = 29 * gib;
    try std.testing.expectEqual(Verdict.too_large_host, verdict(p, .switch_preflight, .{}));
    try std.testing.expectEqual(@as(?u64, 24 * gib), deviceRoom(p, .switch_preflight, .{})); // 16 owned, no device pool
    // the same separation in the release proof
    const loaded: api.Owned = .{ .device = 16 * gib, .host = 24 * gib };
    try std.testing.expect(!releaseProven(.{}, loaded, .{ .device = 4 * gib })); // the host is still charged
    try std.testing.expect(releaseProven(.{}, loaded, .{ .device = 16 * gib, .host = 24 * gib }));
    try std.testing.expect(!releaseProven(.{}, loaded, .{ .device = 16 * gib })); // the host again
}
