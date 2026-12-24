//! Model.lane_depth: one fixed head depth for every drafting lane, so its windows ignore its round's cohort.
const Engine = @import("engine.zig").Engine;
const win = @import("windows.zig");

/// A shared round's drafting lanes' next head depths: the lane depth within each lane's room, as a lone round's.
pub fn budgets(e: *Engine, plans: []const win.Plan, heads: []const usize, out: []i64) !void {
    for (heads, out) |i, *d| {
        var who = win.who(plans[i].stream);
        d.* = try e.rule.headDepth(&who, null, win.probe(e));
    }
}

/// Every held draft verified up to the lane depth: no cohort-sized row budget cuts one lane's window.
pub fn allocate(e: *Engine, plans: []win.Plan) !void {
    const a = e.arena.allocator();
    const most: u32 = @intCast(e.cfg.k.lane_depth);
    for (plans) |*p| {
        if (p.kind == .forced) continue;
        const keep: u32 = @intCast(@min(p.count(), most));
        if (p.kind == .head) p.stream.granted = keep;
        if (keep < p.count()) try @import("window_cut.zig").prefix(a, p, keep);
    }
}
