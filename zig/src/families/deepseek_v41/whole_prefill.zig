//! Cancellation boundaries for whole prompt replay. The pieces planner owns its own checks.
const std = @import("std");
const CancelCheck = @import("lanes").stream.CancelCheck;

/// The leader polls only between complete operations so peers can finish the same collective.
pub fn run(f: anytype, ids: []const u32, cancel: ?CancelCheck) !void {
    const pf = @import("forward_prefill.zig");
    const st = pf.state(f);
    if (cancel == null or st.mode != .replay) return f.prefill(ids);
    const rows: usize = if (st.k4) st.k4_rows else @intCast(f.opts.prefill_rows);
    if (rows == 0) return error.BadWindow;
    var pass = Pass.init(ids, rows, f.opts.pf_tbo, cancel.?);
    while (try pass.next()) |part| {
        if (part.ahead.len > 0) try f.prefillAhead(part.ahead);
        try f.prefill(part.ids);
    }
}

pub const Pass = struct {
    rest: []const u32,
    rows: usize,
    group: usize,
    cancel: CancelCheck,

    pub fn init(ids: []const u32, rows: usize, tbo: bool, cancel: CancelCheck) Pass {
        return .{ .rest = ids, .rows = rows, .group = if (tbo) 2 * rows else rows, .cancel = cancel };
    }

    const Part = struct { ids: []const u32, ahead: []const u32 };

    pub fn next(p: *Pass) error{Cancelled}!?Part {
        // Check even after the last dispatch: a cancelled cut must not start a snapshot or replay.
        if (p.cancel.check(p.cancel.ptr)) return error.Cancelled;
        if (p.rest.len == 0) return null;
        const ids = p.rest[0..@min(p.group, p.rest.len)];
        p.rest = p.rest[ids.len..];
        return .{ .ids = ids, .ahead = p.rest[0..@min(p.rows, p.rest.len)] };
    }
};

const Stop = struct {
    requested: bool = false,

    fn check(ptr: *anyopaque) bool {
        const stop: *Stop = @ptrCast(@alignCast(ptr));
        return stop.requested;
    }

    fn hook(s: *Stop) CancelCheck {
        return .{ .ptr = s, .check = check };
    }
};

test "whole prefill: cancel before dispatch, between groups and before a snapshot" {
    const t = std.testing;
    const ids: [9000]u32 = @splat(7);
    for ([_]bool{ false, true }) |tbo| {
        const width: usize = if (tbo) 8192 else 4096;
        for ([_]usize{ 0, width, ids.len }) |stop_at| {
            var stop: Stop = .{};
            var pass = Pass.init(&ids, 4096, tbo, stop.hook());
            var done: usize = 0;
            while (done < stop_at) done += (try pass.next()).?.ids.len;
            try t.expectEqual(stop_at, done);
            stop.requested = true;
            try t.expectError(error.Cancelled, pass.next());
        }
    }
}

test "whole prefill: a resumed range preserves every token and stops at the cache cut" {
    const t = std.testing;
    var ids: [10001]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    const cut = 9984;
    for ([_]bool{ false, true }) |tbo| {
        var stop: Stop = .{};
        var at: usize = 1024;
        var pass = Pass.init(ids[at..cut], 2048, tbo, stop.hook());
        while (try pass.next()) |part| {
            try t.expectEqualSlices(u32, ids[at..][0..part.ids.len], part.ids);
            at += part.ids.len;
            try t.expectEqualSlices(u32, ids[at..@min(at + 2048, cut)], part.ahead);
        }
        try t.expectEqual(@as(usize, cut), at);
    }
}
