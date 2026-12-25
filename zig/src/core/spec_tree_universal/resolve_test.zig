//! The resolver without a family: its chains cover the tree, fit their room, and end on the host's accepted path.
const std = @import("std");
const tree = @import("tree.zig");
const resolve = @import("resolve.zig");

const Tree = tree.Tree;
const Chain = resolve.Chain;
const Resolver = resolve.Resolver;

/// A random tree of `n` rows and a draw for each, over few tokens so that rows often accept a child.
const Sample = struct {
    tokens: [tree.max_rows]u32 = undefined,
    parents: [tree.max_rows]i32 = undefined,
    draws: [tree.max_rows]u32 = undefined,

    fn init(r: std.Random, n: usize) Sample {
        var x: Sample = .{};
        for (0..n) |row| {
            x.parents[row] = if (row == 0) -1 else @intCast(row - 1 - r.uintLessThan(usize, @min(row, 5)));
            x.tokens[row] = r.uintLessThan(u32, 3);
            x.draws[row] = r.uintLessThan(u32, 3);
        }
        return x;
    }
};

/// The host's rule (lanes.accept.acceptPath): from row 0, the first child by row whose token is the row's draw.
fn hostPath(tokens: []const u32, parents: []const i32, draws: []const u32, out: *[tree.max_rows]u8) []const u8 {
    var n: usize = 1;
    out[0] = 0;
    next: while (true) {
        const at = out[n - 1];
        for (parents, tokens, 0..) |q, token, row| if (q == at and token == draws[at]) {
            out[n] = @intCast(row);
            n += 1;
            continue :next;
        };
        return out[0..n];
    }
}

test "every wave's chains run the due row first, fit their room, and resolve the host's path in few waves" {
    var prng = std.Random.DefaultPrng.init(6);
    const r = prng.random();
    var several: usize = 0;
    for (0..300) |_| {
        const n = r.intRangeAtMost(usize, 1, if (r.uintLessThan(u32, 8) == 0) tree.max_rows else 20);
        const x = Sample.init(r, n);
        const tokens, const parents, const draws = .{ x.tokens[0..n], x.parents[0..n], x.draws[0..n] };
        var buf: [tree.max_rows]u8 = undefined;
        const want = hostPath(tokens, parents, draws, &buf);
        const lanes = r.intRangeAtMost(usize, 1, 6);
        const room = r.uintLessThan(usize, 40);
        var v: Resolver = try .init(tokens, parents);
        var chains: [6]Chain = undefined;
        var waves: usize = 0;
        while (true) : (waves += 1) {
            const due = v.due.?;
            const now = v.wave(chains[0..lanes], room);
            try std.testing.expect(now.len > 0);
            var spare: usize = 0;
            for (now, 0..) |*c, i| {
                const rows = c.rows();
                try std.testing.expectEqual(@as(u8, 0), rows[0]);
                try std.testing.expect(std.mem.indexOfScalar(u8, rows, due) != null); // the path may still take it
                for (rows[1..], rows[0 .. rows.len - 1]) |row, up| try std.testing.expectEqual(@as(i32, up), parents[row]);
                if (i > 0) spare += rows.len;
                var got: [tree.max_rows]u32 = undefined;
                for (rows, got[0..rows.len]) |row, *g| g.* = draws[row];
                try v.take(c, got[0..rows.len]);
            }
            try std.testing.expect(spare <= room);
            try std.testing.expectError(error.NotResolved, v.winner(now));
            if (!v.advance()) continue;
            const won = try v.winner(now);
            try std.testing.expect(std.mem.startsWith(u8, now[won].rows(), want));
            break;
        }
        several += @intFromBool(waves > 0);
        try std.testing.expect(waves < want.len);
        try std.testing.expectEqualSlices(u8, want, v.accepted());
        try std.testing.expectEqual(@as(usize, 0), v.wave(&chains, room).len);
        var path: [tree.max_rows]u32 = undefined;
        for (want, path[0..want.len]) |row, *p| p.* = row;
        const keep = r.intRangeAtMost(usize, 1, want.len);
        try std.testing.expectEqual(keep, try v.kept(path[0..keep]));
        try std.testing.expectError(error.NotResolved, v.kept(&.{}));
        path[keep - 1] += 1;
        try std.testing.expectError(error.NotResolved, v.kept(path[0..keep]));
    }
    try std.testing.expect(several > 20);
}

test "one wave with a lane for each branch runs the whole tree" {
    // rows:            0  1  2  3  4  5  6
    const parents = [_]i32{ -1, 0, 1, 0, 3, 3, 1 };
    const tokens = [_]u32{ 9, 1, 2, 3, 4, 5, 6 };
    const v: Resolver = try .init(&tokens, &parents);
    var chains: [6]Chain = undefined;
    const now = v.wave(&chains, 64);
    const want = [_][]const u8{ &.{ 0, 1, 2 }, &.{ 0, 3, 4 }, &.{ 0, 3, 5 }, &.{ 0, 1, 6 } };
    try std.testing.expectEqual(want.len, now.len);
    for (want, now) |rows, *c| try std.testing.expectEqualSlices(u8, rows, c.rows());
    // room for one more three-row chain: the first in row order; for none, the path's own alone
    try std.testing.expectEqual(@as(usize, 2), v.wave(&chains, 5).len);
    try std.testing.expectEqual(@as(usize, 1), v.wave(&chains, 2).len);
}

test "draws that are missing or change are refused" {
    var v: Resolver = try .init(&.{ 9, 1, 2 }, &.{ -1, 0, 0 });
    var chains: [1]Chain = undefined;
    const first = v.wave(&chains, 0);
    try std.testing.expectError(error.TreeRows, v.take(&first[0], &.{2}));
    try std.testing.expectError(error.NoDraw, v.take(&first[0], &.{ 2, resolve.unrun }));
    try v.take(&first[0], &.{ 2, 5 });
    try std.testing.expect(!v.advance());
    const second = v.wave(&chains, 0);
    try std.testing.expectEqualSlices(u8, &.{ 0, 2 }, second[0].rows());
    try std.testing.expectError(error.BranchUnstable, v.take(&second[0], &.{ 1, 5 }));
}

test "trees are checked before anything runs" {
    const tokens: [tree.max_rows + 1]u32 = @splat(1);
    try std.testing.expectError(error.TreeRows, Tree.init(&.{}, null));
    try std.testing.expectError(error.TreeRows, Tree.init(&tokens, null));
    try std.testing.expectError(error.TreeRows, Tree.init(tokens[0..2], &.{-1}));
    for ([_][3]i32{ .{ 0, 0, 1 }, .{ -1, -1, 0 }, .{ -1, 1, 0 }, .{ -1, 2, 0 }, .{ -1, 0, 3 }, .{ -2, 0, 1 } }) |ps| {
        try std.testing.expectError(error.TreeParents, Tree.init(tokens[0..3], &ps));
    }
    const chain = try Tree.init(tokens[0..tree.max_rows], null);
    try std.testing.expect(chain.isChain());
    try std.testing.expectEqual(@as(u8, tree.max_rows - 1), chain.depth[tree.max_rows - 1]);
    const t = try Tree.init(tokens[0..4], &.{ -1, 0, 1, 0 });
    try std.testing.expect(!t.isChain());
    try t.checkDraws(&.{ 7, 8, 9, 8 });
    try std.testing.expectError(error.TreeDraws, t.checkDraws(&.{ 7, 8, 9, 9 }));
    try std.testing.expectError(error.TreeRows, t.checkDraws(&.{ 7, 8, 9 }));
    // equal siblings: the first by row is the one accepted, as the host's own rule has it
    try std.testing.expectEqual(@as(?u8, 1), t.child(0, 1));
    try std.testing.expectEqual(@as(?u8, null), t.child(0, 2));
}
