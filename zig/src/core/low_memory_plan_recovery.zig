const std = @import("std");
const planner = @import("low_memory_plan.zig");
const Admission = @import("low_memory_plan_admission.zig").Admission;

/// Try approved placements in order. Active streams retain their context, concurrency and drafter.
pub fn recover(a: *Admission, measured: planner.MeasuredLimits, placements: []const planner.Placement, owner: anytype) !planner.Plan {
    if (a.pending != null) return error.PlanTransactionPending;
    if (placements.len == 0 or placements.len > planner.max_placements) return error.BadPlacementCount;
    const active = a.active;
    var request = active.request;
    if (a.leases != 0) {
        request.context = active.context;
        request.exact_context = true;
        request.streams = active.streams;
        request.fixed_streams = true;
        request.drafter = active.drafter;
        request.allow_without_drafter = false;
    }

    var candidates: [planner.max_placements]planner.Placement = undefined;
    @memcpy(candidates[0..placements.len], placements);
    var left = placements.len;
    while (left > 0) {
        const available = candidates[0..left];
        const decision = try planner.choose(active.envelope, measured, active.model, available, request);
        const selected = switch (decision) {
            .admitted => |p| planner.replacement(p, active.request, placements[0]),
            .refused => return error.NoSafePlacement,
        };
        if (selected.deviceHeadroom() >= a.promised) {
            if (std.mem.eql(u8, &selected.id, &active.id)) return active;
            if (try transition(a, selected, owner)) return a.active;
        }
        // A tighter ceiling may have a feasible alternative with the same checkpoint.
        const index = for (available, 0..) |p, i| {
            if (std.meta.eql(p, selected.placement)) break i;
        } else unreachable;
        std.mem.copyForwards(planner.Placement, available[index .. left - 1], available[index + 1 ..]);
        left -= 1;
    }
    return error.NoSafePlacement;
}

fn transition(a: *Admission, next: planner.Plan, owner: anytype) !bool {
    a.pending = next;
    var staged = true;
    defer if (staged) {
        owner.discard();
        a.rollback();
    };
    owner.stage(a.active, next) catch |err| {
        if (err == error.OutOfMemory or err == error.LaneMemory) return false;
        return err;
    };
    try a.commit(next.id);
    owner.publish();
    staged = false;
    return true;
}
