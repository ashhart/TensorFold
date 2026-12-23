//! KV page lifecycle over two pages, a foreground request and an idle warm/spill pass, in every interleaving.
const std = @import("std");
const mc = @import("root.zig");

const Phase = enum { free, pinned_fg, resident, spilled, promoting, evicted };
const Page = struct { phase: Phase = .free, refs: u2 = 0 };
const pages = 2;

const Variant = enum {
    guarded,
    /// The idle pass may evict a foreground-pinned page, the bug class of #10947 and #11060.
    loose_evict_guard,
    /// A failed promote also drops the other page, the bug class of #9826 and #7242.
    fail_drops_neighbor,
};

const Kind = enum { fg_alloc, fg_pin, fg_release, fg_promote, promote_ok, promote_fail, idle_warm, idle_spill, idle_evict, idle_reclaim };

const Move = struct {
    kind: Kind,
    page: u1,

    pub fn format(a: Move, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("{s} page={d}", .{ @tagName(a.kind), a.page });
    }
};

const Pages = struct {
    page: [pages]Page = @splat(.{}),
    /// References the foreground request believes it holds on each page.
    fg_refs: [pages]u2 = @splat(0),
    /// The page an in-flight promote is restoring, at most one at a time.
    restore: ?u1 = null,
    /// A history bit: some failed promote changed a page other than its own target.
    neighbor_dropped: bool = false,
};

fn KvModel(comptime variant: Variant) type {
    return struct {
        pub const State = Pages;
        pub const Action = Move;

        pub fn next(s: Pages, out: *mc.Successors(Pages, Move)) !void {
            for (std.enums.values(Kind)) |kind| for (0..pages) |i| {
                const p: u1 = @intCast(i);
                if (step(s, kind, p)) |t| try out.emit(.{ .kind = kind, .page = p }, t);
            };
        }

        fn step(s: Pages, kind: Kind, p: u1) ?Pages {
            var t = s;
            const pg = &t.page[p];
            switch (kind) {
                .fg_alloc => if (pg.phase == .free) pin(&t, p) else return null,
                .fg_pin => if (pg.phase == .resident or (pg.phase == .pinned_fg and pg.refs < 2)) pin(&t, p) else return null,
                .fg_release => {
                    if (t.fg_refs[p] == 0) return null;
                    t.fg_refs[p] -= 1;
                    pg.refs -= 1;
                    if (pg.refs == 0) pg.phase = .resident;
                },
                .fg_promote => if (pg.phase == .spilled and t.restore == null) {
                    pg.phase = .promoting;
                    t.restore = p;
                } else return null,
                .promote_ok => if (pg.phase == .promoting) {
                    t.restore = null;
                    pin(&t, p);
                } else return null,
                .promote_fail => {
                    if (pg.phase != .promoting) return null;
                    pg.phase = .spilled;
                    t.restore = null;
                    const other = &t.page[1 - p];
                    if (variant == .fail_drops_neighbor and (other.phase == .resident or other.phase == .pinned_fg))
                        other.* = .{ .phase = .evicted };
                    if (!std.meta.eql(s.page[1 - p], t.page[1 - p])) t.neighbor_dropped = true;
                },
                .idle_warm => if (pg.phase == .free) {
                    pg.phase = .resident;
                } else return null,
                .idle_spill => if (pg.phase == .resident) {
                    pg.phase = .spilled;
                } else return null,
                .idle_evict => {
                    const loose = variant == .loose_evict_guard and pg.phase == .pinned_fg;
                    if (pg.phase != .resident and pg.phase != .spilled and !loose) return null;
                    pg.* = .{ .phase = .evicted };
                },
                .idle_reclaim => if (pg.phase == .evicted) {
                    pg.phase = .free;
                } else return null,
            }
            return t;
        }

        fn pin(t: *Pages, p: u1) void {
            t.page[p].phase = .pinned_fg;
            t.page[p].refs += 1;
            t.fg_refs[p] += 1;
        }

        pub fn invariant(s: Pages) ?[]const u8 {
            if (s.neighbor_dropped) return "failed_promote_dropped_neighbor";
            for (s.page, s.fg_refs, 0..) |pg, held, i| {
                if (held > 0 and (pg.phase == .evicted or pg.phase == .free)) return "fg_pinned_page_evicted";
                if (held > 0 and pg.phase != .pinned_fg) return "fg_pinned_page_overwritten";
                if (pg.refs != held) return "refcount_mismatch";
                if ((pg.phase == .pinned_fg) != (pg.refs > 0)) return "pin_without_refs";
                if ((pg.phase == .promoting) != (s.restore == @as(?u1, @intCast(i)))) return "orphan_promoting";
            }
            return null;
        }
    };
}

test "every reachable KV page state keeps foreground pins, refcounts and restores sound" {
    const gpa = std.testing.allocator;
    const result = try mc.explore(KvModel(.guarded), gpa, .{}, .{});
    try std.testing.expectEqual(mc.Stats{ .states_visited = 48, .transitions_checked = 176, .max_depth_reached = 5 }, result.ok);
}

test "an idle pass allowed to evict a pinned page is caught with the two-step trace" {
    const gpa = std.testing.allocator;
    const Model = KvModel(.loose_evict_guard);
    const result = try mc.explore(Model, gpa, .{}, .{});
    defer result.deinit(gpa);
    const failure = result.invariant_failed;
    try std.testing.expectEqualStrings("fg_pinned_page_evicted", failure.reason);
    const want = [_]Move{ .{ .kind = .fg_alloc, .page = 0 }, .{ .kind = .idle_evict, .page = 0 } };
    try std.testing.expectEqualSlices(Move, &want, failure.trace.actions);
    const last = try mc.replay(Model, gpa, .{}, failure.trace.actions);
    try std.testing.expectEqual(Phase.evicted, last.page[0].phase);
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try mc.formatTrace(&w, failure.trace);
    try std.testing.expectEqualStrings("1: fg_alloc page=0\n2: idle_evict page=0\n", w.buffered());
}

test "a failed promote that drops the other page is caught with the shortest trace" {
    const gpa = std.testing.allocator;
    const result = try mc.explore(KvModel(.fail_drops_neighbor), gpa, .{}, .{});
    defer result.deinit(gpa);
    const failure = result.invariant_failed;
    try std.testing.expectEqualStrings("failed_promote_dropped_neighbor", failure.reason);
    const want = [_]Move{
        .{ .kind = .fg_alloc, .page = 0 },
        .{ .kind = .idle_warm, .page = 1 },
        .{ .kind = .idle_spill, .page = 1 },
        .{ .kind = .fg_promote, .page = 1 },
        .{ .kind = .promote_fail, .page = 1 },
    };
    try std.testing.expectEqualSlices(Move, &want, failure.trace.actions);
}
