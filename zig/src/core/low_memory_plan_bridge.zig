//! deployment_fit's request answered by low_memory_plan.choose, so both APIs share one search and one byte ledger.
const std = @import("std");
const plan = @import("low_memory_plan.zig");
const deployment = @import("deployment_fit.zig");

/// The deployment plan `choose` admits: memory is the device tier, the source disk its SSD tier. An overflow refuses.
pub fn fit(host: deployment.Host, model: deployment.Model, placements: []const deployment.Placement, request: deployment.Request) !deployment.Plan {
    if (placements.len == 0 or placements.len > deployment.max_placements) return error.BadPlacementCount;
    var least: u64 = std.math.maxInt(u64);
    for (placements) |p| least = @min(least, p.resident);
    if (least == 0) return error.BadPlacement;
    var bridged: [deployment.max_placements]plan.Placement = undefined;
    for (placements, bridged[0..placements.len]) |p, *b| {
        if (p.expert_pool == 0 and p.source_disk != 0) return error.BadPlacement;
        // one weight total for every placement; the rest of each resident set and its scratch ride as its expert cache
        const extra = std.math.add(u64, p.resident - least, p.scratch) catch return error.NoDeploymentFit;
        b.* = .{ .name = p.name, .checkpoint = p.checkpoint, .target = .{ .device = least }, .device_expert_cache = extra, .ssd_expert_cache = p.source_disk, .device_available = p.available };
    }
    if (host.memory_reserve > host.memory_limit) return error.NoDeploymentFit;
    const limits: plan.MeasuredLimits = .{
        .device = .{ .limit_bytes = host.memory_limit, .reserve_bytes = host.memory_reserve },
        .ssd = .{ .limit_bytes = host.disk_free, .reserve_bytes = @min(host.disk_floor, host.disk_free) },
    };
    const m: plan.Model = .{
        .checkpoint = model.checkpoint,
        .weight_bytes = least,
        .max_context = model.max_context,
        .max_streams = model.max_streams,
        .kv = .{ .stream_bytes = model.stream_fixed, .stream_token_bytes = model.stream_token },
    };
    const r: plan.Request = .{ .context = request.context, .streams = request.streams, .exact_context = request.exact_context, .fixed_streams = request.fixed_streams, .context_step = deployment.quantum, .prompt_cache = request.prompt_cache };
    const d = plan.choose(.measured, limits, m, bridged[0..placements.len], r) catch |e| return switch (e) {
        error.MemoryAccountingOverflow => error.NoDeploymentFit,
        else => e,
    };
    const p = switch (d) {
        .admitted => |admitted| admitted,
        .refused => return error.NoDeploymentFit,
    };
    if (host.disk_floor > host.disk_free) return error.NoDeploymentFit; // deployment_fit holds the floor for every placement
    return .{
        .placement = placements[indexOf(bridged[0..placements.len], p.placement)],
        .context = p.context,
        .streams = p.streams,
        .prompt_cache = request.prompt_cache,
        .memory_used = p.peaks.device_total,
        .memory_headroom = p.deviceHeadroom(),
        .full_service = p.context == request.context and p.streams == request.streams,
    };
}

fn indexOf(bridged: []const plan.Placement, chosen: plan.Placement) usize {
    for (bridged, 0..) |b, i| {
        if (b.name.ptr == chosen.name.ptr and b.device_expert_cache == chosen.device_expert_cache and b.ssd_expert_cache == chosen.ssd_expert_cache) return i;
    }
    unreachable;
}
