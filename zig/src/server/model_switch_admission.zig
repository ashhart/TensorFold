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

/// Whether `plan` may be admitted: every domain it charges must have a taken reading and room for its need.
pub fn verdict(plan: api.Plan) Verdict {
    if (plan.release == .none) return .unavailable; // no per-domain release evidence: a close could not be proven
    if (plan.unavailable.len > 0) return .unavailable; // a planner input the backend cannot establish before loading
    if (plan.open.tp > 1 or plan.open.rank > 0) return .placement; // the effective, alias-resolved topology
    const device = plan.device.room() orelse return .unavailable; // a device with no reading is never treated as free
    if (plan.device_need > device) return .too_large_device;
    if (plan.host_need > 0) {
        const host = plan.host.room() orelse return .unavailable;
        if (plan.host_need > host) return .too_large_host;
    }
    return .fit;
}

/// The release rule: the backend's own ledger must come back to the pre-load baseline, with no percentage allowance.
pub fn releaseProven(baseline: api.Owned, now: api.Owned, persistent: u64) bool {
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
    try std.testing.expectEqual(Verdict.fit, verdict(p));
    p.release = .none;
    try std.testing.expectEqual(Verdict.unavailable, verdict(p));
    p = base;
    p.unavailable = "the per-stream KV is established at load";
    try std.testing.expectEqual(Verdict.unavailable, verdict(p));
    p = base;
    p.device.available = null;
    try std.testing.expectEqual(Verdict.unavailable, verdict(p));
    // a device plan past its room is refused even with ample host capacity
    p = base;
    p.device_need = 11;
    p.host = .{ .available = 1 << 40, .capacity = 1 << 40 };
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p));
    p = base;
    p.host_need = 20;
    p.host = .{ .available = 10, .capacity = 10 };
    try std.testing.expectEqual(Verdict.too_large_host, verdict(p));
    p = base;
    p.open.tp = 2;
    try std.testing.expectEqual(Verdict.placement, verdict(p));
    // the reserve and the limit shrink the device's room, and the owned bytes count against the limit
    p = base;
    p.device = .{ .available = 10, .capacity = 10, .reserve = 2, .limit = 9 };
    p.device_need = 8;
    try std.testing.expectEqual(Verdict.fit, verdict(p));
    p.device_need = 9;
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p));
    p.device.owned = 2;
    p.device_need = 8;
    try std.testing.expectEqual(Verdict.too_large_device, verdict(p)); // 9 limit less 2 owned leaves 7
}

test "release: the ledger must return to the baseline, and only documented persistent pools may remain" {
    const base: api.Owned = .{ .device = 100, .host = 50 };
    try std.testing.expect(releaseProven(base, base, 0));
    try std.testing.expect(!releaseProven(base, .{ .device = 101, .host = 50 }, 0)); // one live byte is not a percentage
    try std.testing.expect(!releaseProven(base, .{ .device = 100, .host = 50 + 48 << 20 }, 0));
    try std.testing.expect(releaseProven(base, .{ .device = 100 + 64, .host = 50 }, 64)); // a documented tracked pool
    try std.testing.expect(!releaseProven(base, .{ .device = 100 + 65, .host = 50 }, 64));
    // the 16 GiB model whose close keeps 8 GiB charged on the device is never released
    const before: api.Owned = .{ .device = 0, .host = 0 };
    try std.testing.expect(!releaseProven(before, .{ .device = 8 << 30, .host = 0 }, 0));
}
