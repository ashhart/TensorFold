//! Two forks of one kept page against eviction, flushes, deletes and cancelled requests, in every interleaving.
const std = @import("std");
const mc = @import("root.zig");

const Variant = enum {
    guarded,
    /// A fork pins the tree's node and takes no pool reference, so the pool still counts its page as reclaimable.
    pin_without_hold,
    /// A fork takes its pool reference and leaves the tree free to evict the state under it.
    hold_without_pin,
    /// A flush drops the state its forks still point at.
    flush_keeps_forks,
    /// A delete frees a fork that requests still hold.
    close_ignores_users,
};

const Phase = enum { none, open, lost };
const Fork = struct { phase: Phase = .none, closed: bool = false, users: u2 = 0 };
const Place = enum { idle, queued, running };
const Branch = struct { place: Place = .idle, on: u1 = 0 };

/// One kept state of one page, as the tree, the pool, the forks and the requests each count it.
const World = struct {
    kept: bool = false,
    pins: u2 = 0,
    /// The forks that name the page: together they are one of its holders.
    names: u2 = 0,
    refs: u3 = 0,
    fork: [2]Fork = @splat(.{}),
    branch: [2]Branch = @splat(.{}),
};

const Kind = enum { keep, evict, flush, open, close, attach, begin, cancel, finish };

const Move = struct {
    kind: Kind,
    b: u1 = 0,
    f: u1 = 0,

    pub fn format(m: Move, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.writeAll(@tagName(m.kind));
        switch (m.kind) {
            .keep, .evict, .flush => {},
            .open, .close => try w.print(" f{d}", .{m.f}),
            .attach => try w.print(" b{d} f{d}", .{ m.b, m.f }),
            .begin, .cancel, .finish => try w.print(" b{d}", .{m.b}),
        }
    }
};

fn ForkModel(comptime variant: Variant) type {
    return struct {
        pub const State = World;
        pub const Action = Move;

        pub fn next(s: World, out: *mc.Successors(World, Move)) !void {
            for ([_]Kind{ .keep, .evict, .flush }) |kind| try offer(s, .{ .kind = kind }, out);
            for (0..2) |f| for ([_]Kind{ .open, .close }) |kind| try offer(s, .{ .kind = kind, .f = @intCast(f) }, out);
            for (0..2) |b| {
                for (0..2) |f| try offer(s, .{ .kind = .attach, .b = @intCast(b), .f = @intCast(f) }, out);
                for ([_]Kind{ .begin, .cancel, .finish }) |kind| try offer(s, .{ .kind = kind, .b = @intCast(b) }, out);
            }
        }

        fn offer(s: World, m: Move, out: *mc.Successors(World, Move)) !void {
            if (step(s, m)) |t| try out.emit(m, t);
        }

        fn step(s: World, m: Move) ?World {
            var t = s;
            const x = &t.fork[m.f];
            const b = &t.branch[m.b];
            switch (m.kind) {
                .keep => {
                    if (s.kept or s.refs > 0) return null;
                    t.kept = true;
                    t.refs = 1;
                },
                .evict => {
                    if (!s.kept or s.pins > 0) return null;
                    t.kept = false;
                    t.refs -= 1;
                },
                .flush => {
                    if (!s.kept) return null;
                    if (variant != .flush_keeps_forks) for (0..2) |f| letGo(&t, @intCast(f));
                    t.kept = false;
                    t.refs -= 1;
                },
                .open => {
                    if (x.phase != .none or !s.kept) return null;
                    x.phase = .open;
                    if (variant != .hold_without_pin) t.pins += 1;
                    if (variant != .pin_without_hold) {
                        t.refs += @intFromBool(t.names == 0);
                        t.names += 1;
                    }
                },
                .close => {
                    if (x.phase == .none or x.closed) return null;
                    if (x.users == 0 or variant == .close_ignores_users) free(&t, m.f) else x.closed = true;
                },
                .attach => {
                    if (b.place != .idle or x.phase != .open or x.closed) return null;
                    x.users += 1;
                    b.* = .{ .place = .queued, .on = m.f };
                },
                .begin => {
                    if (b.place != .queued) return null;
                    if (t.fork[b.on].phase == .lost) {
                        ended(&t, m.b); // refused by name, nothing prefilled
                    } else {
                        t.refs += 1;
                        b.place = .running;
                    }
                },
                .cancel => {
                    if (b.place != .queued) return null;
                    ended(&t, m.b);
                },
                .finish => {
                    if (b.place != .running) return null;
                    t.refs -= 1;
                    ended(&t, m.b);
                },
            }
            return t;
        }

        /// The store lets the fork's state go; the fork stays until it is deleted, to refuse its requests by name.
        fn letGo(t: *World, f: u1) void {
            const x = &t.fork[f];
            if (x.phase != .open) return;
            x.phase = .lost;
            t.pins -|= 1;
            t.refs -= @intFromBool(t.names == 1);
            t.names -|= 1;
        }

        fn free(t: *World, f: u1) void {
            letGo(t, f);
            t.fork[f] = .{};
        }

        /// The branch is over: its fork has one user fewer, and a deleted fork goes with its last.
        fn ended(t: *World, b: u1) void {
            const f = t.branch[b].on;
            t.branch[b] = .{};
            const x = &t.fork[f];
            x.users -|= 1;
            if (x.closed and x.users == 0) free(t, f);
        }

        pub fn invariant(s: World) ?[]const u8 {
            var open: u3 = 0;
            for (s.fork) |x| open += @intFromBool(x.phase == .open);
            var running: u3 = 0;
            for (s.branch) |b| running += @intFromBool(b.place == .running);
            if (open > 0 and !s.kept) return "fork_names_a_dropped_state";
            if (s.refs == 1 and running == 0 and s.pins > 0) return "pinned_page_counted_reclaimable";
            for (s.branch) |b| if (b.place != .idle and s.fork[b.on].phase == .none) return "request_holds_a_freed_fork";
            if (s.pins > open or s.names > open) return "pin_outlives_its_fork";
            if (s.refs != running + @intFromBool(s.kept) + @intFromBool(s.names > 0)) return "holders_disagree";
            for (s.fork, 0..) |x, f| {
                var users: u2 = 0;
                for (s.branch) |b| users += @intFromBool(b.place != .idle and b.on == f);
                if (x.users != users) return "users_disagree";
            }
            return null;
        }
    };
}

test "every reachable state keeps an open fork's page pinned, its holders exact and its requests' fork alive" {
    const result = try mc.explore(ForkModel(.guarded), std.testing.allocator, .{}, .{});
    try std.testing.expectEqual(mc.Stats{ .states_visited = 313, .transitions_checked = 1525, .max_depth_reached = 10 }, result.ok);
}

fn failureTrace(comptime variant: Variant, reason: []const u8, want: []const u8) !World {
    const gpa = std.testing.allocator;
    const result = try mc.explore(ForkModel(variant), gpa, .{}, .{});
    defer result.deinit(gpa);
    try std.testing.expect(result == .invariant_failed);
    try std.testing.expectEqualStrings(reason, result.invariant_failed.reason);
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try mc.formatTrace(&w, result.invariant_failed.trace);
    try std.testing.expectEqualStrings(want, w.buffered());
    return mc.replay(ForkModel(variant), gpa, .{}, result.invariant_failed.trace.actions);
}

test "a pin with no pool reference leaves the page counted as one an eviction could free" {
    const last = try failureTrace(.pin_without_hold, "pinned_page_counted_reclaimable", "1: keep\n2: open f0\n");
    try std.testing.expectEqual(@as(u3, 1), last.refs);
}

test "a pool reference with no pin lets the tree drop the state its branches resume" {
    const last = try failureTrace(.hold_without_pin, "fork_names_a_dropped_state", "1: keep\n2: open f0\n3: evict\n");
    try std.testing.expectEqual(@as(u3, 1), last.refs); // the page itself survives, held for nobody
}

test "a flush that leaves its forks behind is caught at once" {
    const last = try failureTrace(.flush_keeps_forks, "fork_names_a_dropped_state", "1: keep\n2: open f0\n3: flush\n");
    try std.testing.expectEqual(@as(u2, 1), last.pins);
}

test "a delete that ignores a queued request frees the fork under it" {
    const last = try failureTrace(.close_ignores_users, "request_holds_a_freed_fork", "1: keep\n2: open f0\n3: attach b0 f0\n4: close f0\n");
    try std.testing.expectEqual(Branch{ .place = .queued, .on = 0 }, last.branch[0]);
}
