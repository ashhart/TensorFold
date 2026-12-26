//! Resolves a draft tree with chain windows alone: which chains to run, the path they accept, the one to keep.
const std = @import("std");
const tree = @import("tree.zig");

const Tree = tree.Tree;
const max_rows = tree.max_rows;

/// The draw of a row no chain has run; no vocabulary reaches this id.
pub const unrun: u32 = std.math.maxInt(u32);

pub const Error = tree.Error || error{ NoDraw, BranchUnstable, NotResolved };

/// A chain window of the tree: its tree rows from row 0, each the parent of the next.
pub const Chain = struct {
    at: [max_rows]u8 = undefined,
    n: u8 = 0,

    pub fn rows(c: *const Chain) []const u8 {
        return c.at[0..c.n];
    }
};

/// One tree window, from its first chains to the accepted path. The caller runs the chains; nothing here samples.
pub const Resolver = struct {
    tree: Tree,
    /// each row's draw by the target, `unrun` until a chain has run the row
    picks: [max_rows]u32 = @splat(unrun),
    path: [max_rows]u8 = undefined,
    path_n: u8 = 0,
    /// the accepted path's next row, which no chain has run yet; null once the path has ended
    due: ?u8 = 0,

    pub fn init(tokens: []const u32, parents: ?[]const i32) Error!Resolver {
        return .{ .tree = try .init(tokens, parents) };
    }

    /// The next chains, each from the window's start: the path's own, then others it may take, in `room` rows.
    pub fn wave(r: *const Resolver, out: []Chain, room: usize) []Chain {
        const due = r.due orelse return out[0..0];
        var covered: [max_rows]bool = @splat(false);
        var left = room;
        var n: usize = 0;
        for (due..r.tree.tokens.len) |head| {
            if (n == out.len) break;
            if (covered[head] or r.picks[head] != unrun or !r.tree.behind(head, due)) continue;
            const c = &out[n];
            c.n = @intCast(r.tree.through(head, &c.at).len);
            // the path's own chain is not part of `room`: without it the round could not end
            if (n > 0) {
                if (c.n > left) continue;
                left -= c.n;
            }
            for (c.rows()) |row| covered[row] = true;
            n += 1;
        }
        return out[0..n];
    }

    /// A chain's draws, one for each of its rows; a row run before must draw the same token again.
    pub fn take(r: *Resolver, c: *const Chain, draws: []const u32) Error!void {
        if (draws.len != c.n) return error.TreeRows;
        for (c.rows(), draws) |row, pick| {
            if (pick == unrun) return error.NoDraw;
            if (r.picks[row] != unrun and r.picks[row] != pick) return error.BranchUnstable;
            r.picks[row] = pick;
        }
    }

    /// Follow the draws; true once the accepted path has ended, false while its next row still has to run.
    pub fn advance(r: *Resolver) bool {
        var at = r.due orelse return true;
        while (r.picks[at] != unrun) {
            r.path[r.path_n] = at;
            r.path_n += 1;
            at = r.tree.child(at, r.picks[at]) orelse {
                r.due = null;
                return true;
            };
        }
        r.due = at;
        return false;
    }

    /// The accepted rows, row 0 first (so far, while `due` waits).
    pub fn accepted(r: *const Resolver) []const u8 {
        return r.path[0..r.path_n];
    }

    /// Which of the last wave's chains ran the whole accepted path, so that its state is the one to keep.
    pub fn winner(r: *const Resolver, chains: []const Chain) Error!usize {
        if (r.due == null) for (chains, 0..) |*c, i| if (std.mem.startsWith(u8, c.rows(), r.accepted())) return i;
        return error.NotResolved;
    }

    /// How many of the winning chain's rows the host's `path` keeps; it may end before the accepted one does.
    pub fn kept(r: *const Resolver, path: []const u32) Error!u32 {
        if (r.due != null or path.len == 0 or path.len > r.path_n) return error.NotResolved;
        for (path, r.path[0..path.len]) |row, mine| if (row != mine) return error.NotResolved;
        return @intCast(path.len);
    }
};
