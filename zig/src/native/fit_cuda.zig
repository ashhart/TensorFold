//! The CUDA fit adapter: live admission's pool (cuda_memory.zig) as fit domains, by the same reserve and cap rules.
const std = @import("std");
const core = @import("core");
const budget = @import("cuda_memory.zig");
const fit_domains = core.fit_domains;
const fit_contract = core.fit_contract;

/// The pool startup admission builds from these counts: the reserve and cap texts parse as at startup.
pub fn pool(free: u64, total: u64, unified: bool, reserve_text: ?[]const u8, limit_text: ?[]const u8) error{ BadReserve, BadLimit }!budget.Pool {
    const reserve = budget.reserveBytes(reserve_text, total, unified) catch return error.BadReserve;
    const limit = budget.limitBytes(limit_text) catch return error.BadLimit;
    return .{ .free = free, .total = total, .reserve = reserve, .limit = limit, .unified = unified };
}

/// One rank's pool as a domain; a unified device's counts are the host's, so its pool is one shared domain.
pub fn domain(p: budget.Pool, held: u64, rank: u32) fit_domains.Domain {
    return .{
        .kind = if (p.unified) .unified else .discrete,
        .rank = rank,
        .physical = rank,
        .total = p.total,
        .available = p.free,
        .held = held,
        .cap = p.limit,
        .reserve = p.reserve,
        .policy = if (p.unified) .host_shared else .card,
    };
}

/// A card's free bytes need a CUDA context, which `fit` does not open; the plan stays unmeasured rather than guessed.
pub fn measure(_: std.mem.Allocator, _: std.Io) !fit_contract.Measured {
    return .{ .backend = "cuda", .blocked = .{ .reason = .measurement_unavailable, .detail = "CUDA counts device memory when an engine opens its context; fit opens none" } };
}

const GiB = fit_domains.GiB;

test "auto fit: A05 the CUDA adapter's room is live admission's Pool.room for every reserve, cap and held count" {
    const Case = struct { free: u64, total: u64, unified: bool, reserve: ?[]const u8 = null, limit: ?[]const u8 = null, held: u64 = 0 };
    for ([_]Case{
        .{ .free = 16 * GiB, .total = 16 * GiB, .unified = false },
        .{ .free = 15 * GiB, .total = 24 * GiB, .unified = false, .limit = "10", .held = 3 * GiB },
        .{ .free = 120 * GiB, .total = 128 * GiB, .unified = true },
        .{ .free = 100 * GiB, .total = 128 * GiB, .unified = true, .reserve = "8", .held = GiB },
        .{ .free = GiB / 2, .total = 16 * GiB, .unified = false },
        .{ .free = 64 * GiB, .total = 64 * GiB, .unified = false, .limit = "2", .held = 3 * GiB },
    }) |c| {
        const p = try pool(c.free, c.total, c.unified, c.reserve, c.limit);
        const d = domain(p, c.held, 0);
        try std.testing.expectEqual(p.room(c.held), try d.usable());
        if (c.reserve == null) try std.testing.expectEqual(fit_domains.defaultReserve(d.policy, c.total), p.reserve);
    }
    try std.testing.expectError(error.BadReserve, pool(GiB, GiB, false, "nan", null));
    try std.testing.expectError(error.BadLimit, pool(GiB, GiB, false, null, "-1"));
    try std.testing.expectEqual(core.fit_receipt.Reason.measurement_unavailable, (try measure(std.testing.allocator, std.testing.io)).blocked.?.reason);
}

test "auto fit: A05 the CUDA adapter prices the oracle's discrete and shared 16 GiB cells exactly" {
    const checkpoint: [32]u8 = @splat(7);
    const MiB: u64 = 1 << 20;
    const model: core.low_memory_plan.Model = .{ .checkpoint = checkpoint, .weight_bytes = 8 * GiB, .max_context = 65536, .max_streams = 64, .kv = .{ .stream_bytes = 256 * MiB, .stream_token_bytes = 65536 }, .scratch = .{ .fixed_bytes = GiB } };
    const placements = [_]core.low_memory_plan.Placement{.{ .name = "resident", .checkpoint = checkpoint, .target = .{ .device = 8 * GiB } }};
    const limits: core.fit_request.Limits = .{ .trained_context = 65536, .default_context = 65536, .max_streams = 64, .cache_target = GiB, .cache_floor = GiB };
    for ([_]struct { bool, u32, u64 }{ .{ false, 65536, 15300820992 }, .{ true, 28672, 12884901888 } }) |cell| {
        const domains = [_]fit_domains.Domain{domain(try pool(16 * GiB, 16 * GiB, cell[0], null, null), 0, 0)};
        const r = fit_contract.decide(.{ .identity = .{ .checkpoint = checkpoint, .format = "safetensors", .family = "", .backend = "cuda", .architecture = "sm_121" }, .request = .{}, .family = .{ .name = "Mock", .limits = limits, .costs = .{ .model = model, .placements = &placements } }, .domains = &domains });
        try std.testing.expectEqual(cell[1], r.context);
        try std.testing.expectEqual(cell[2], r.peaks.?.device_total);
    }
}
