//! Reusable grammar checkpoints for topological draft rows; row zero is already committed.
const std = @import("std");
const grammar = @import("grammar.zig");
const Allocator = std.mem.Allocator;
const none = std.math.maxInt(usize);

const Node = struct {
    first: usize = none,
    next: usize = none,
    index: i32 = -1,
    depth: usize = 0,
    opened: ?usize = null,
    active: bool = false,
    kept: bool = false,
};
const Frame = struct { row: usize, child: usize, took: bool };

pub const View = struct { rows: []const u32, parents: []const i32, masks: []const u32 };
pub const Result = struct { accepted: usize, count: usize, bonus: ?u32, ended: bool };

/// Own once per concurrent walk; views remain valid until the next walk or deinit.
pub const Scratch = struct {
    nodes: []Node,
    stack: []Frame,
    rows: []u32,
    parents: []i32,
    bits: []u32,
    path: []u32,
    words: usize,
    taken: usize = 0,
    poisoned: bool = false,

    pub fn init(a: Allocator, capacity: usize, words: usize) !Scratch {
        if (capacity == 0 or capacity > std.math.maxInt(i32) or words == 0) return error.GrammarTreeCapacity;
        const bit_count = try std.math.mul(usize, capacity, words);
        const nodes = try a.alloc(Node, capacity);
        errdefer a.free(nodes);
        const stack = try a.alloc(Frame, capacity);
        errdefer a.free(stack);
        const rows = try a.alloc(u32, capacity);
        errdefer a.free(rows);
        const parents = try a.alloc(i32, capacity);
        errdefer a.free(parents);
        const bits = try a.alloc(u32, bit_count);
        errdefer a.free(bits);
        const path = try a.alloc(u32, capacity);
        return .{ .nodes = nodes, .stack = stack, .rows = rows, .parents = parents, .bits = bits, .path = path, .words = words };
    }

    pub fn deinit(s: *Scratch, a: Allocator) void {
        a.free(s.path);
        a.free(s.bits);
        a.free(s.parents);
        a.free(s.rows);
        a.free(s.stack);
        a.free(s.nodes);
        s.* = undefined;
    }

    fn validate(s: *Scratch, tokens: []const u32, parents: []const i32) !void {
        if (s.poisoned) return error.GrammarRollback;
        if (tokens.len == 0 or tokens.len != parents.len or tokens.len > s.nodes.len)
            return error.GrammarTreeCapacity;
        if (parents[0] != -1) return error.GrammarTreeParent;
        for (parents[1..], 1..) |p, i| {
            if (p < 0 or p >= @as(i32, @intCast(i))) return error.GrammarTreeParent;
        }
    }

    fn rollback(s: *Scratch, c: *grammar.Constraint, n: usize) !void {
        if (n == 0) return;
        c.rules.vtable.rollback(c.rules.ptr, n) catch {
            s.poisoned = true;
            s.taken = 0;
            return error.GrammarRollback;
        };
        s.taken -= n;
    }

    /// Prune before target masking; even an error restores every tentative transition still on the stack.
    pub fn walk(s: *Scratch, c: *grammar.Constraint, tokens: []const u32, parents: []const i32, forced: bool, comptime prune_masks: bool) !View {
        try s.validate(tokens, parents);
        if (c.words != s.words) return error.GrammarTreeCapacity;
        return s.walkInner(c, tokens, parents, forced, prune_masks) catch |err| {
            try s.rollback(c, s.taken);
            return err;
        };
    }

    fn walkInner(s: *Scratch, c: *grammar.Constraint, tokens: []const u32, parents: []const i32, forced: bool, comptime prune_masks: bool) !View {
        const n = tokens.len;
        @memset(s.nodes[0..n], .{});
        @memset(s.bits[0 .. n * s.words], std.math.maxInt(u32));
        for (s.nodes[0..n]) |*node| node.kept = forced;
        var i = n;
        while (i > 1) {
            i -= 1;
            const p: usize = @intCast(parents[i]);
            s.nodes[i].next = s.nodes[p].first;
            s.nodes[p].first = i;
        }
        s.nodes[0].kept = true;
        s.nodes[0].active = c.active;
        var filled = false;
        if (!c.finished()) {
            if (c.active) {
                try c.treeFill(s.bits[0..s.words], 0, null);
                filled = true;
            }
            s.stack[0] = .{ .row = 0, .child = s.nodes[0].first, .took = false };
            var height: usize = 1;
            while (height > 0) {
                const frame = &s.stack[height - 1];
                if (frame.child == none) {
                    if (frame.took) try s.rollback(c, 1);
                    height -= 1;
                    continue;
                }
                const child = frame.child;
                frame.child = s.nodes[child].next;
                const parent = s.nodes[frame.row];
                const node = &s.nodes[child];
                node.depth = parent.depth + 1;
                node.opened = c.treeOpened(tokens[child], node.depth, parent.opened);
                node.active = parent.active or tokens[child] == c.after;
                if (parent.active) {
                    const mask = s.bits[frame.row * s.words ..][0..s.words];
                    if (s.taken == c.rules.rollback_limit) continue;
                    if (prune_masks and !grammar.allows(mask, tokens[child])) continue;
                    if (!try c.rules.vtable.accept(c.rules.ptr, tokens[child])) continue;
                    s.taken += 1;
                    if (c.rules.vtable.terminated(c.rules.ptr)) {
                        try s.rollback(c, 1);
                        continue;
                    }
                }
                node.kept = true;
                if (node.active) {
                    try c.treeFill(s.bits[child * s.words ..][0..s.words], node.depth, node.opened);
                    filled = true;
                }
                s.stack[height] = .{ .row = child, .child = node.first, .took = parent.active };
                height += 1;
            }
        }
        var count: usize = 0;
        for (s.nodes[0..n], 0..) |*node, r| {
            if (!node.kept) continue;
            node.index = @intCast(count);
            s.rows[count] = @intCast(r);
            s.parents[count] = if (r == 0) -1 else s.nodes[@intCast(parents[r])].index;
            if (filled and count != r)
                @memcpy(s.bits[count * s.words ..][0..s.words], s.bits[r * s.words ..][0..s.words]);
            count += 1;
        }
        return .{ .rows = s.rows[0..count], .parents = s.parents[0..count], .masks = if (filled) s.bits[0 .. count * s.words] else &.{} };
    }

    /// Picks are keyed by compact view row; follow only matching children and one target bonus/recovery token.
    pub fn commit(s: *Scratch, c: *grammar.Constraint, view: View, tokens: []const u32, picks: []const u32, out: []u32) !Result {
        if (s.poisoned) return error.GrammarRollback;
        if (view.rows.len == 0 or picks.len != view.rows.len or out.len < view.rows.len)
            return error.GrammarTreeCapacity;
        if (c.finished()) return .{ .accepted = 0, .count = 0, .bonus = null, .ended = true };
        var row: usize = 0;
        var count: usize = 0;
        var accepted: usize = 0;
        var bonus: ?u32 = null;
        while (true) {
            const token = picks[row];
            if (view.masks.len > 0 and !grammar.allows(view.masks[row * s.words ..][0..s.words], token))
                return error.GrammarTreePick;
            s.path[count] = token;
            count += 1;
            const next = for (view.parents, 0..) |p, child| {
                if (p == @as(i32, @intCast(row)) and tokens[view.rows[child]] == token) break child;
            } else null;
            if (next) |child| {
                accepted += 1;
                row = child;
            } else {
                bonus = token;
                break;
            }
        }
        for (s.path[0..count], 0..) |token, j| {
            if (!try c.follow(token)) return error.GrammarTreePick;
            out[j] = token;
            if (c.finished()) return .{ .accepted = @min(accepted, j + 1), .count = j + 1, .bonus = if (j < accepted) null else bonus, .ended = true };
        }
        return .{ .accepted = accepted, .count = count, .bonus = bonus, .ended = c.finished() };
    }
};
