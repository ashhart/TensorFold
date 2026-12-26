//! A chain-only target with a drafter that grows trees: `lanes.drafted` over both, and those trees run as chains.
const std = @import("std");
const Allocator = std.mem.Allocator;
const lane = @import("lane.zig");

/// `lanes` is the lane engine's module, as for `Trees`.
pub fn Drafting(comptime lanes: type) type {
    const be = lanes.backend;
    const Stream = lanes.Stream;
    const Drafted = lanes.drafted.Drafted;
    const Trees = lane.Trees(lanes);
    return struct {
        const Self = @This();

        drafted: Drafted,
        trees: Trees,
        hooks: Trees.More,
        lead: std.AutoHashMapUnmanaged(*Stream, usize) = .empty, // a grown tree's first nodes that are one chain
        below: be.Backend.VTable = undefined, // Drafted's own, with `keep` from here
        table: be.Backend.VTable = undefined, // the one with trees, with `verify`, `tree` and `release` from here

        /// `hooks` are the target's: each gets the target's pointer. `again` has no effect, see `facts`.
        pub fn init(gpa: Allocator, target: be.Backend, drafter: lanes.drafter.Drafter, hooks: Trees.More) !Self {
            return .{ .drafted = try Drafted.init(gpa, target, drafter), .trees = .init(gpa), .hooks = hooks };
        }

        pub fn deinit(x: *Self) void {
            x.lead.deinit(x.drafted.gpa);
            x.trees.deinit();
            x.drafted.deinit();
        }

        /// The pair as one backend. It points into `x`, which must not move afterwards.
        pub fn backend(x: *Self) error{SplitVerify}!be.Backend {
            var b = x.drafted.backend();
            x.below = b.vtable.*;
            x.below.keep = keep;
            b.vtable = &x.below;
            const spare: ?Trees.Spare = if (x.hooks.spare != null) .{ .fork = fork, .adopt = adopt, .free = free } else null;
            b = try x.trees.wrap(b, treesOf, .{ .undo = undo, .spare = spare, .rows = x.hooks.rows });
            x.table = b.vtable.*;
            x.table.verify = verify;
            x.table.tree = tree;
            x.table.release = release;
            b.vtable = &x.table;
            return b;
        }

        /// Drafted's facts, with drafter-shaped lone trees only: Drafted keeps one verify's windows, not two.
        pub fn facts(x: *const Self, target: lanes.Model) lanes.Model {
            var m = x.drafted.facts(target);
            m.shared_trees = false;
            m.head_trees = false;
            return m;
        }

        fn self(ptr: *anyopaque) *Self {
            return @alignCast(@fieldParentPtr("drafted", @as(*Drafted, @ptrCast(@alignCast(ptr)))));
        }

        fn treesOf(ptr: *anyopaque) *Trees {
            return &self(ptr).trees;
        }

        /// Counts how a tree's first nodes land: a window counts only where it ran just those, in order.
        fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
            const x = self(ptr);
            try x.trees.over.verify(ptr, windows, out);
            for (windows) |w| if (x.drafted.lanes.getPtr(w.stream)) |l| {
                if (x.trees.branched(w.stream) or l.offered > (x.lead.get(w.stream) orelse 0)) l.offered = 0;
            };
        }

        fn tree(ptr: *anyopaque, s: *Stream, into: Allocator) anyerror!?lanes.stream.Held {
            const x = self(ptr);
            try x.lead.ensureUnusedCapacity(x.drafted.gpa, 1);
            const grown = try x.drafted.table.tree.?(ptr, s, into) orelse return null;
            const parents: []const i32 = grown.parents orelse &.{};
            var n: usize = 0;
            while (n < parents.len and parents[n] == @as(i64, @intCast(n)) - 1) n += 1;
            x.lead.putAssumeCapacity(s, n);
            return grown;
        }

        fn release(ptr: *anyopaque, s: *Stream) void {
            const x = self(ptr);
            _ = x.lead.remove(s);
            x.trees.over.release(ptr, s);
        }

        /// Drafted takes only the windows of its last verify, which had spare lanes too: a tree goes past it.
        fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
            const x = self(ptr);
            for (windows) |w| if (x.trees.branched(w.stream)) return x.drafted.target.keep(windows, paths);
            return x.drafted.table.keep(ptr, windows, paths);
        }

        fn undo(ptr: *anyopaque, w: be.Window) anyerror!void {
            const x = self(ptr);
            return x.hooks.undo(x.drafted.target.ptr, w);
        }

        fn fork(ptr: *anyopaque, s: *Stream) anyerror!?*Stream {
            const x = self(ptr);
            return x.hooks.spare.?.fork(x.drafted.target.ptr, s);
        }

        fn adopt(ptr: *anyopaque, s: *Stream, from: *Stream) anyerror!void {
            const x = self(ptr);
            return x.hooks.spare.?.adopt(x.drafted.target.ptr, s, from);
        }

        fn free(ptr: *anyopaque, s: *Stream) void {
            const x = self(ptr);
            x.hooks.spare.?.free(x.drafted.target.ptr, s);
        }
    };
}
