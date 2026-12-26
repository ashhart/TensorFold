//! Radix prefix eviction over root, child_a and leaf_b with pins, tool-pause pins and a cancellable evict lock.
const std = @import("std");
const mc = @import("root.zig");

const nodes = 3;
/// Each node's parent: child_a hangs under root, leaf_b under child_a.
const parent_of = [_]?u2{ null, 0, 1 };

const Variant = enum {
    guarded,
    /// Eviction ignores live children, so a parent can leave while its child stays.
    loose_parent_guard,
    /// A cancelled holder goes back to idle without releasing the lock.
    cancel_skips_release,
};

const Node = struct { live: bool = false, pinned: bool = false, paused: bool = false };
const LockPhase = enum { free, held, cancelling, released };
const Holder = enum { idle, running, cancelling, returning };

const Tree = struct {
    node: [nodes]Node = .{ .{ .live = true }, .{}, .{} },
    lock: LockPhase = .free,
    owner: ?u1 = null,
    /// The box queue and the training pass, the two holders that take the evict lock.
    holder: [2]Holder = @splat(.idle),
    /// A history bit: some holder released a lock it did not own.
    bad_release: bool = false,
};

const Kind = enum { insert, pin, unpin, pause, unpause, acquire, evict, cancel, release, settle };

const Move = struct {
    kind: Kind,
    /// The node for tree moves, the holder for lock moves.
    on: u2,
    /// The holder doing an eviction.
    by: u1 = 0,

    pub fn format(m: Move, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (m.kind == .evict) return w.print("h{d} evict n{d}", .{ m.by, m.on });
        const lock_move = @backingInt(m.kind) >= @backingInt(Kind.acquire);
        try w.print("{s} {s}{d}", .{ @tagName(m.kind), if (lock_move) "h" else "n", m.on });
    }
};

fn RadixModel(comptime variant: Variant) type {
    return struct {
        pub const State = Tree;
        pub const Action = Move;

        pub fn next(s: Tree, out: *mc.Successors(Tree, Move)) !void {
            for (0..nodes) |i| {
                const n: u2 = @intCast(i);
                for ([_]Kind{ .insert, .pin, .unpin, .pause, .unpause }) |kind|
                    if (treeStep(s, kind, n)) |t| try out.emit(.{ .kind = kind, .on = n }, t);
            }
            for (0..2) |i| {
                const h: u1 = @intCast(i);
                for (0..nodes) |n| if (evictStep(s, h, @intCast(n))) |t| try out.emit(.{ .kind = .evict, .on = @intCast(n), .by = h }, t);
                for ([_]Kind{ .acquire, .cancel, .release, .settle }) |kind|
                    if (lockStep(s, kind, h)) |t| try out.emit(.{ .kind = kind, .on = h }, t);
            }
        }

        fn hasLiveChild(s: Tree, n: u2) bool {
            for (parent_of, s.node) |p, c| if (p == n and c.live) return true;
            return false;
        }

        fn treeStep(s: Tree, kind: Kind, n: u2) ?Tree {
            var t = s;
            const node = &t.node[n];
            switch (kind) {
                .insert => if (node.live or (if (parent_of[n]) |p| !s.node[p].live else false)) return null else {
                    node.live = true;
                },
                .pin => if (node.live and !node.pinned) {
                    node.pinned = true;
                } else return null,
                .unpin => if (node.pinned) {
                    node.pinned = false;
                } else return null,
                .pause => if (node.live and !node.paused) {
                    node.paused = true;
                } else return null,
                .unpause => if (node.paused) {
                    node.paused = false;
                } else return null,
                else => unreachable,
            }
            return t;
        }

        fn evictStep(s: Tree, h: u1, n: u2) ?Tree {
            if (s.lock != .held or s.owner != h or s.holder[h] != .running) return null;
            const node = s.node[n];
            if (!node.live or node.pinned or node.paused) return null;
            if (variant != .loose_parent_guard and hasLiveChild(s, n)) return null;
            var t = s;
            t.node[n].live = false;
            return t;
        }

        fn lockStep(s: Tree, kind: Kind, h: u1) ?Tree {
            var t = s;
            switch (kind) {
                .acquire => if (s.lock == .free and s.holder[h] == .idle) {
                    t.lock = .held;
                    t.owner = h;
                    t.holder[h] = .running;
                } else return null,
                .cancel => if (s.holder[h] == .running) {
                    t.holder[h] = .cancelling;
                    t.lock = .cancelling;
                } else return null,
                .release => {
                    if (s.holder[h] != .running and s.holder[h] != .cancelling) return null;
                    if (variant == .cancel_skips_release and s.holder[h] == .cancelling) {
                        t.holder[h] = .idle;
                        return t;
                    }
                    if (s.owner != h) t.bad_release = true;
                    t.lock = .released;
                    t.owner = null;
                    t.holder[h] = .returning;
                },
                .settle => if (s.holder[h] == .returning) {
                    t.holder[h] = .idle;
                    t.lock = .free;
                } else return null,
                else => unreachable,
            }
            return t;
        }

        pub fn invariant(s: Tree) ?[]const u8 {
            for (parent_of, s.node) |p, c| if (p) |up| if (c.live and !s.node[up].live) return "parent_evicted_with_live_child";
            for (s.node) |c| if (!c.live and (c.pinned or c.paused)) return "pinned_prefix_evicted";
            if (s.bad_release) return "double_release";
            for (s.holder, 0..) |state, i| if (state == .idle and s.owner == @as(?u1, @intCast(i))) return "stuck_lock";
            if ((s.lock == .free or s.lock == .released) != (s.owner == null)) return "lock_owner_mismatch";
            if (s.owner) |o| if ((s.lock == .cancelling) != (s.holder[o] == .cancelling)) return "cancel_state_mismatch";
            return null;
        }
    };
}

test "every reachable radix state keeps parents under live children, pins live and the lock released on cancel" {
    const result = try mc.explore(RadixModel(.guarded), std.testing.allocator, .{}, .{});
    try std.testing.expectEqual(mc.Stats{ .states_visited = 595, .transitions_checked = 4231, .max_depth_reached = 10 }, result.ok);
}

fn failureTrace(comptime variant: Variant, reason: []const u8, want: []const u8) !Tree {
    const gpa = std.testing.allocator;
    const result = try mc.explore(RadixModel(variant), gpa, .{}, .{});
    defer result.deinit(gpa);
    try std.testing.expect(result == .invariant_failed);
    try std.testing.expectEqualStrings(reason, result.invariant_failed.reason);
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try mc.formatTrace(&w, result.invariant_failed.trace);
    try std.testing.expectEqualStrings(want, w.buffered());
    return mc.replay(RadixModel(variant), gpa, .{}, result.invariant_failed.trace.actions);
}

test "evicting a parent under a live child is caught in three steps" {
    const last = try failureTrace(.loose_parent_guard, "parent_evicted_with_live_child", "1: insert n1\n2: acquire h0\n3: h0 evict n0\n");
    try std.testing.expect(!last.node[0].live and last.node[1].live);
}

test "a cancelled holder that goes idle without releasing is caught as a stuck lock" {
    const last = try failureTrace(.cancel_skips_release, "stuck_lock", "1: acquire h0\n2: cancel h0\n3: release h0\n");
    try std.testing.expectEqual(Holder.idle, last.holder[0]);
    try std.testing.expectEqual(@as(?u1, 0), last.owner);
}
