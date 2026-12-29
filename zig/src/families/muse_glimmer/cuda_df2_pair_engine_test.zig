//! Shared drafter passes under the real round scheduler: every reply equals its serial tokens as streams come and go.
const std = @import("std");
const lanes = @import("lanes");
const snap = @import("cuda_snapshot.zig");
const tree = @import("cuda_nvfp4_tree_test.zig");
const t = std.testing;

/// One request, with its prompt's own continuation as the reference.
const Talk = struct {
    s: lanes.Stream,
    want: []u32,
    prompt: usize,

    fn close(k: *Talk) void {
        k.s.deinit(t.allocator);
        t.allocator.free(k.want);
        t.allocator.destroy(k);
    }

    /// The reply so far, whole when `ended`, is the serial one.
    fn expect(k: *const Talk, ended: bool) !void {
        const got = k.s.emitted();
        if (ended) try t.expectEqual(@as(usize, @intCast(k.s.max_new)), got.len);
        try t.expectEqualSlices(u32, k.want[k.prompt..][0..got.len], got);
    }

    fn holdsTree(k: *const Talk) bool {
        return if (k.s.next) |n| n.parents != null else false;
    }
};

const Live = struct {
    r: *tree.Rig,
    trees: bool, // shared passes give trees, not chains alone
    h: tree.Host = undefined,

    /// A prompt of `len` tokens by `seed`, its reference known to the walks as number `ref`.
    fn talk(v: *Live, ref: usize, comptime len: usize, seed: u32, max_new: u32, reuse: lanes.stream.Reuse) !*Talk {
        const prompt = tree.promptOf(len, seed);
        const k = try t.allocator.create(Talk);
        k.want = try tree.serial(&prompt, max_new + 20);
        k.prompt = len;
        k.s = try lanes.Stream.init(t.allocator, .{ .id = "talk", .prompt = k.want[0..len], .max_new = max_new, .reuse = reuse });
        v.r.gpu.refs[ref] = k.want;
        return k;
    }

    fn steps(v: *Live, n: usize) !void {
        for (0..n) |_| try v.h.e.step();
    }

    fn passes(v: *Live) u64 {
        return if (v.r.dr.pair) |p| p.passes else 0;
    }

    /// Tree walks of lone rounds.
    fn ownWalks(v: *Live) usize {
        return v.r.gpu.walks.items.len - v.r.gpu.shared_trees;
    }

    /// Runs `n` rounds that must, or must not, draft through shared passes, which alone walk trees beside a stream.
    fn rounds(v: *Live, n: usize, shared: bool) !void {
        const before = v.passes();
        const own = v.ownWalks();
        const grown = v.r.gpu.shared_trees;
        try v.steps(n);
        try t.expectEqual(own, v.ownWalks());
        try t.expectEqual(grown + @as(usize, if (shared and v.r.dr.pair != null) 2 * n else 0), v.r.gpu.shared_trees);
        if (v.r.dr.pair != null) try t.expectEqual(before + @as(u64, if (shared) n else 0), v.passes());
    }

    /// Runs `k`, now alone, to its end, growing trees again and sharing nothing.
    fn alone(v: *Live, k: *Talk) !void {
        const before = v.passes();
        const walks = v.ownWalks();
        while (!k.s.finished) try v.h.e.step();
        try t.expect(v.ownWalks() > walks);
        try t.expectEqual(before, v.passes());
        try k.expect(true);
    }
};

const Setting = enum { apart, chains, trees };

/// `play` without shared passes, with ones whose walks give chains or trees, eagerly and by graph: both draft alike.
fn each(context: usize, comptime play: fn (*Live) anyerror!void) !void {
    for (std.enums.values(Setting)) |setting| {
        const shares = setting != .apart;
        var eager: [3]u64 = undefined;
        for ([_]bool{ false, true }) |graphs| {
            const r = try tree.Rig.init(.{ .streams = 3, .context = context, .graphs = graphs, .shares = shares, .chains = setting == .chains });
            defer r.deinit();
            var v: Live = .{ .r = r, .trees = setting == .trees };
            try v.h.init(r);
            defer v.h.deinit();
            try play(&v);
            try t.expectEqual(@as(usize, 0), r.gpu.corrupt);
            try t.expectEqual(shares, v.passes() > 0);
            // both streams have room here, so every shared pass walks two trees; an empty one costs a chain's walk
            try t.expectEqual(@as(usize, 2 * v.passes()), r.gpu.shared_trees);
            try t.expectEqual(if (setting == .chains) r.gpu.shared_trees else 0, r.gpu.shared_walks);
            // the walks get some of a chain right, so rounds keep part of what they verified
            try t.expect(v.h.e.accepted > 0 and v.h.e.accepted < v.h.e.drafted);
            const made = [3]u64{ v.h.e.drafted, v.h.e.accepted, v.h.e.shared_rounds };
            if (graphs) try t.expectEqual(eager, made) else eager = made;
        }
    }
}

test "pair rounds: one stream, two, then whichever is left, in either slot" {
    try each(256, struct {
        fn play(v: *Live) !void {
            for ([_][2]u32{ .{ 60, 150 }, .{ 150, 60 } }) |most| {
                const a = try v.talk(0, 40, 3, most[0], .{});
                defer a.close();
                const b = try v.talk(1, 70, 11, most[1], .{});
                defer b.close();
                try v.h.e.addStream(&a.s);
                try v.steps(3);
                try t.expect(a.holdsTree());
                try v.h.e.addStream(&b.s);
                try v.rounds(3, true);
                const last = if (most[0] > most[1]) a else b;
                const first = if (most[0] > most[1]) b else a;
                while (!first.s.finished) try v.h.e.step();
                try first.expect(true);
                try t.expect(!last.s.finished);
                try t.expectEqual(@as(usize, if (last == b) 1 else 0), v.r.mg.lanes_map.getPtr(&last.s).?.slot);
                try v.alone(last);
            }
        }
    }.play);
}

test "pair rounds: two streams, three, then two again, the pair left in either slots" {
    try each(256, struct {
        fn play(v: *Live) !void {
            for ([_]bool{ false, true }) |keep_first| {
                const a = try v.talk(0, 40, 3, if (keep_first) 150 else 60, .{});
                defer a.close();
                const b = try v.talk(1, 70, 11, 130, .{});
                defer b.close();
                const d = try v.talk(2, 20, 29, if (keep_first) 30 else 150, .{});
                defer d.close();
                for ([_]*Talk{ a, b }) |k| try v.h.e.addStream(&k.s);
                try v.rounds(3, true);
                try v.h.e.addStream(&d.s);
                try v.rounds(2, false);
                const gone = if (keep_first) d else a;
                while (!gone.s.finished) try v.h.e.step();
                try gone.expect(true);
                try v.rounds(3, true);
                while (!a.s.finished or !b.s.finished or !d.s.finished) try v.h.e.step();
                for ([_]*Talk{ a, b, d }) |k| try k.expect(true);
            }
        }
    }.play);
}

fn yes(_: *anyopaque) bool {
    return true;
}

test "pair rounds: a cancelled stream's slot, freed in a round or in its prompt, serves the next pair" {
    try each(256, struct {
        fn play(v: *Live) !void {
            const a = try v.talk(0, 40, 3, 90, .{});
            defer a.close();
            const b = try v.talk(1, 70, 11, 150, .{});
            defer b.close();
            for ([_]*Talk{ a, b }) |k| try v.h.e.addStream(&k.s);
            try v.rounds(4, true);
            try t.expectEqual(v.trees, a.holdsTree());
            a.s.finished = true; // the host ends a cancelled reply between rounds
            try v.steps(1);
            try a.expect(false);
            try t.expectEqual(@as(usize, 1), v.r.mg.lanes_map.count());
            // the slot goes to a prompt that is cancelled after its first chunk, and then to one that is served
            const c = try v.talk(2, 90, 29, 60, .{});
            defer c.close();
            try t.expect(!try v.h.e.fillStream(&c.s, true));
            try v.rounds(1, false);
            var none: u8 = 0;
            c.s.cancel_check = .{ .ptr = &none, .check = yes };
            try t.expectError(error.Cancelled, v.h.e.fillStream(&c.s, false));
            const d = try v.talk(2, 33, 41, 60, .{});
            defer d.close();
            try v.h.e.addStream(&d.s);
            try t.expectEqual(@as(usize, 0), v.r.mg.lanes_map.getPtr(&d.s).?.slot);
            try v.rounds(3, true); // the older stream sits in slot 1 and drafts first
            while (!d.s.finished) try v.h.e.step();
            try d.expect(true);
            try v.alone(b);
        }
    }.play);
}

test "pair rounds: both streams aborted with drafts held leave nothing to the next pair in their slots" {
    try each(256, struct {
        fn play(v: *Live) !void {
            for (0..2) |_| {
                const gone = [2]*Talk{ try v.talk(0, 40, 3, 90, .{}), try v.talk(1, 70, 11, 90, .{}) };
                defer for (gone) |k| k.close();
                for (gone) |k| try v.h.e.addStream(&k.s);
                try v.rounds(4, true);
                for (gone) |k| {
                    const l = v.r.mg.lanes_map.getPtr(&k.s).?;
                    try t.expect(l.held_count > 0 and l.held_is_tree == v.trees and k.holdsTree() == v.trees);
                    k.s.finished = true;
                }
                try v.steps(1);
                for (gone) |k| try k.expect(false);
                try t.expectEqual(@as(usize, 0), v.r.mg.lanes_map.count());
                // shorter prompts, so rows the aborted replies left lie past what the new ones have written
                const next = [2]*Talk{ try v.talk(0, 20, 29, 60, .{}), try v.talk(1, 33, 41, 60, .{}) };
                defer for (next) |k| k.close();
                for (next, 0..) |k, slot| {
                    try v.h.e.addStream(&k.s);
                    const l = v.r.mg.lanes_map.getPtr(&k.s).?;
                    try t.expectEqual(slot, l.slot);
                    try t.expect(l.len == k.prompt and l.rows.items.len == 0 and l.kept_applied and !l.last_was_tree);
                    try t.expectEqual(@TypeOf(l.ranks){}, l.ranks); // nor what its walks taught
                }
                try v.rounds(3, true);
                while (!next[0].s.finished or !next[1].s.finished) try v.h.e.step();
                for (next) |k| try k.expect(true);
            }
        }
    }.play);
}

const Keep = struct {
    r: *tree.Rig,
    saved: ?*snap.Snap = null,

    fn at(ptr: *anyopaque, s: *lanes.Stream, n: u32) void {
        const k: *Keep = @ptrCast(@alignCast(ptr));
        k.saved = k.r.mg.saveState(s, n) catch null;
    }
};

test "pair rounds: a prompt restored from the cache after shared passes grows trees alone, then pairs" {
    try each(256, struct {
        fn play(v: *Live) !void {
            var keep: Keep = .{ .r = v.r };
            const a = try v.talk(0, 40, 3, 60, .{ .marks = &.{32}, .hook = .{ .ptr = &keep, .at = Keep.at } });
            defer a.close();
            const b = try v.talk(1, 70, 11, 60, .{});
            defer b.close();
            for ([_]*Talk{ a, b }) |k| try v.h.e.addStream(&k.s);
            defer if (keep.saved) |k| v.r.mg.dropState(k);
            while (!a.s.finished or !b.s.finished) try v.h.e.step();
            try a.expect(true);
            try b.expect(true);
            const again = try v.talk(2, 40, 3, 100, .{ .saved = keep.saved.?, .at = 32 });
            defer again.close();
            try v.h.e.addStream(&again.s);
            try t.expect(!again.s.reuse_failed);
            try t.expectEqual(@as(u32, 32), again.s.cached);
            const walks = v.r.gpu.walks.items.len;
            try v.steps(3);
            try t.expect(v.r.gpu.walks.items.len > walks);
            const d = try v.talk(3, 33, 41, 40, .{});
            defer d.close();
            try v.h.e.addStream(&d.s);
            try v.rounds(3, true);
            while (!d.s.finished) try v.h.e.step();
            try d.expect(true);
            try v.alone(again);
        }
    }.play);
}

test "pair rounds: prompts of unequal lengths stay exact while both rings wrap again and again" {
    try each(512, struct {
        fn play(v: *Live) !void {
            // a ring holds 56 rows here: the first stream crosses its end three times, the second from its prompt on
            const a = try v.talk(0, 17, 3, 170, .{});
            defer a.close();
            const b = try v.talk(1, 211, 11, 170, .{});
            defer b.close();
            for ([_]*Talk{ a, b }) |k| try v.h.e.addStream(&k.s);
            try v.rounds(8, true);
            while (!a.s.finished or !b.s.finished) try v.h.e.step();
            try a.expect(true);
            try b.expect(true);
        }
    }.play);
}

test "pair rounds: a stream reading its prompt beside a held tree clears it, and pairs once its prompt is read" {
    try each(256, struct {
        fn play(v: *Live) !void {
            const a = try v.talk(0, 40, 3, 120, .{});
            defer a.close();
            const b = try v.talk(1, 90, 11, 60, .{});
            defer b.close();
            try v.h.e.addStream(&a.s);
            try v.steps(1);
            const l = v.r.mg.lanes_map.getPtr(&a.s).?;
            try t.expect(a.holdsTree() and l.held_is_tree);
            try t.expect(!try v.h.e.fillStream(&b.s, true)); // the first chunk of three, the tree still held
            const trees = v.r.gpu.ran(.kv_rows);
            try v.steps(1);
            // the held tree was verified as a tree; the round then drafted a chain and holds nothing of the walk
            try t.expect(v.r.gpu.ran(.kv_rows) > trees);
            try t.expect(!a.holdsTree() and !l.held_is_tree and l.held_count > 0);
            try t.expect(!try v.h.e.fillStream(&b.s, false));
            try v.rounds(1, false);
            try t.expectEqual(@as(u64, 0), v.passes());
            try t.expect(try v.h.e.fillStream(&b.s, false));
            const verified = v.r.gpu.ran(.kv_rows);
            try v.rounds(4, true);
            // the first of the four verifies two chains, the others the trees each drafts: three layers' rows a tree
            try t.expectEqual(verified + @as(usize, if (v.trees) 3 * 2 * 3 else 0), v.r.gpu.ran(.kv_rows));
            for ([_]*Talk{ a, b }) |k| {
                const lane = v.r.mg.lanes_map.getPtr(&k.s).?;
                try t.expectEqual([3]bool{ v.trees, v.trees, v.trees }, .{ lane.held_is_tree, lane.last_was_tree, k.holdsTree() });
            }
            while (!b.s.finished) try v.h.e.step();
            try b.expect(true);
            try v.alone(a);
        }
    }.play);
}

test "pair rounds: a tree held when the other stream joins at once goes in whole beside shared passes, and as a chain without" {
    try each(256, struct {
        fn play(v: *Live) !void {
            const a = try v.talk(0, 40, 3, 60, .{});
            defer a.close();
            const b = try v.talk(1, 20, 11, 60, .{});
            defer b.close();
            try v.h.e.addStream(&a.s);
            try v.steps(1);
            try t.expect(a.holdsTree());
            try v.h.e.addStream(&b.s);
            const trees = v.r.gpu.ran(.kv_rows);
            try v.rounds(1, true);
            // a tree's rows are stored once a layer, a chain's never
            try t.expectEqual(trees + @as(usize, if (v.r.dr.pair != null) 3 else 0), v.r.gpu.ran(.kv_rows));
            try t.expectEqual(v.trees, v.r.mg.lanes_map.getPtr(&a.s).?.held_is_tree);
            while (!a.s.finished or !b.s.finished) try v.h.e.step();
            try a.expect(true);
            try b.expect(true);
        }
    }.play);
}
