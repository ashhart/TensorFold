//! Give the oldest waiting prompt a floor while retaining shortest-first order.
const sched = @import("sched.zig");
const Seq = sched.Seq;
const grid = sched.grid;

fn target(x: *const Seq) u64 {
    if (x.save_at) |cut| if (x.done < cut) return cut;
    return x.n - 1;
}

const Reservation = struct {
    oldest: ?*Seq = null,
    rows: u64 = 0,

    pub fn end(r: *Reservation, x: *Seq, budget: u64) ?u64 {
        if (x == r.oldest) r.rows = 0;
        const spend = budget -| r.rows;
        if (spend == 0) return null;
        const next = sched.pieceEnd(x.done, target(x), spend, grid);
        // A mandatory grid step for a short request may exceed the unreserved rows.
        if (r.rows != 0 and next - x.done > spend) return null;
        return next;
    }
};

pub fn reserve(waiting: []const *Seq, s: sched.Settings, allow: bool, budget: u64) Reservation {
    if (s.oldest_pct == 0 or waiting.len < 2 or budget == 0) return .{};
    var first = waiting[0];
    for (waiting[1..]) |candidate| {
        if (candidate.submitted < first.submitted) first = candidate;
    }
    if (first == waiting[0] or (!allow and first.n - 1 - first.done > s.short)) return .{};
    const fraction: u64 = @intCast(@as(u128, budget) * @min(s.oldest_pct, 100) / 100);
    const share = @min(budget, @max(grid, fraction / grid * grid));
    return .{ .oldest = first, .rows = sched.pieceEnd(first.done, target(first), share, grid) - first.done };
}

test "small reservations protect a grid step even if the next short request would overrun" {
    const t = @import("std").testing;
    var old: Seq = .{ .submitted = 1, .n = 4097, .key = 1, .done = 0, .save_at = null };
    var new: Seq = .{ .submitted = 2, .n = 65, .key = 2, .done = 0, .save_at = null };
    for ([_]u64{ 1, 100 }) |pct| {
        var r = reserve(&.{ &new, &old }, .{ .oldest_pct = pct }, true, 23);
        try t.expectEqual(16, r.rows);
        try t.expectEqual(null, r.end(&new, 23));
        try t.expectEqual(16, r.end(&old, 23).?);
    }
    try t.expectEqual(0, reserve(&.{ &new, &old }, .{ .oldest_pct = 50 }, false, 128).rows);
}
