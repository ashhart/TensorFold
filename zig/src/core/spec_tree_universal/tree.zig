//! A checked draft tree: row 0 is the stream's pending token, every other row a draft behind an earlier row.
const std = @import("std");

/// The most rows one tree holds, its pending row included.
pub const max_rows = 128;
/// No row: the end of a list of children.
pub const none: u8 = std.math.maxInt(u8);

pub const Error = error{ TreeRows, TreeParents, TreeDraws };

pub const Tree = struct {
    tokens: []const u32,
    /// a row's parent (row 0: none), its first child, its parent's next child, and its distance from row 0
    up: [max_rows]u8 = undefined,
    first: [max_rows]u8 = undefined,
    next: [max_rows]u8 = undefined,
    depth: [max_rows]u8 = undefined,

    /// Check and link the rows; children keep their row order, and null `parents` is a chain.
    pub fn init(tokens: []const u32, parents: ?[]const i32) Error!Tree {
        const n = tokens.len;
        if (n == 0 or n > max_rows) return error.TreeRows;
        if (parents) |ps| {
            if (ps.len != n) return error.TreeRows;
            if (ps[0] != -1) return error.TreeParents;
        }
        var t: Tree = .{ .tokens = tokens };
        var last: [max_rows]u8 = undefined;
        @memset(t.first[0..n], none);
        @memset(t.next[0..n], none);
        t.up[0] = none;
        t.depth[0] = 0;
        for (1..n) |row| {
            const q: i32 = if (parents) |ps| ps[row] else @intCast(row - 1);
            if (q < 0 or q >= row) return error.TreeParents;
            const p: usize = @intCast(q);
            if (t.first[p] == none) t.first[p] = @intCast(row) else t.next[last[p]] = @intCast(row);
            last[p] = @intCast(row);
            t.up[row] = @intCast(p);
            t.depth[row] = t.depth[p] + 1;
        }
        return t;
    }

    /// Every row's draw is keyed one position after its parent's, as the undrafted reply would key it.
    pub fn checkDraws(t: *const Tree, draws: []const u64) Error!void {
        if (draws.len != t.tokens.len) return error.TreeRows;
        for (1..draws.len) |row| if (draws[row] != draws[t.up[row]] + 1) return error.TreeDraws;
    }

    /// Whether every row's parent is the row before it.
    pub fn isChain(t: *const Tree) bool {
        for (1..t.tokens.len) |row| if (t.up[row] != row - 1) return false;
        return true;
    }

    /// The draft that the target's own draw `pick` after `row` accepts: the first child by row with that token.
    pub fn child(t: *const Tree, row: usize, pick: u32) ?u8 {
        var c = t.first[row];
        while (c != none) : (c = t.next[c]) if (t.tokens[c] == pick) return c;
        return null;
    }

    /// Whether `row` is `top` or a draft somewhere behind it.
    pub fn behind(t: *const Tree, row: usize, top: usize) bool {
        var at = row;
        while (at > top) at = t.up[at];
        return at == top;
    }

    /// The chain through `row`: its ancestors from row 0, the row itself, then first children down to a leaf.
    pub fn through(t: *const Tree, row: usize, out: *[max_rows]u8) []const u8 {
        var n: usize = @as(usize, t.depth[row]) + 1;
        var at = row;
        var i = n;
        while (i > 0) {
            i -= 1;
            out[i] = @intCast(at);
            at = t.up[at];
        }
        var down = t.first[row];
        while (down != none) : (down = t.first[down]) {
            out[n] = down;
            n += 1;
        }
        return out[0..n];
    }
};
