//! The radix store's eviction order: which kept state goes first, an entry at a node's end or one of its tails.
const std = @import("std");
const tree_mod = @import("prompt_radix_tree.zig");

const Tree = tree_mod.Tree;
const Node = tree_mod.Node;
const Entry = tree_mod.Entry;
const Found = tree_mod.Found;
const Key = tree_mod.Key;

/// Whether `x` is a less valuable state than `y`: unshared leaves before shared/branched cuts, then unhit, then older.
fn worse(x: *const Entry, y: *const Entry) bool {
    const xp = x.shared or x.branched;
    const yp = y.shared or y.branched;
    if (xp != yp) return !xp;
    if (x.hit != y.hit) return !x.hit;
    return x.used < y.used;
}

/// Whether a later prompt kept a state below `n`.
pub fn superseded(n: *const Node, born: u32) bool {
    for (n.kids.items) |k| {
        if (k.entry != null and k.entry.?.born > born) return true;
        for (k.tails.items) |e| if (e.born > born) return true;
        if (superseded(k, born)) return true;
    }
    return false;
}

/// Whether a later prompt kept a state past `f`: below its node, or for a tail only where it repeats its key.
pub fn supersededAt(f: Found, born: u32) bool {
    const n = f.node;
    const own = n.tokens[n.end - (if (n.parent) |p| p.end else 0) ..]; // the `ahead` words past its end (none at the root)
    const tl = f.entry().tail orelse {
        for (n.tails.items) |o| if (o.born > born and std.mem.startsWith(u32, o.tail.?.key, own)) return true; // inside the next page
        return superseded(n, born);
    };
    for (n.tails.items) |o| if (o.tail.?.r > tl.r and o.born > born and repeats(tl, n.end, o.tail.?.key, o.tail.?.images, o.tail.?.ns)) return true;
    for (n.kids.items) |k| {
        if (!repeats(tl, n.end, k.tokens, k.images, k.ns)) continue;
        if ((k.entry != null and k.entry.?.born > born) or superseded(k, born)) return true;
        for (k.tails.items) |o| if (o.born > born) return true;
    }
    return false;
}

/// Whether words from `at` (and their images and Ns) repeat tail `tl`'s key: its rows and the `ahead` words past them.
fn repeats(tl: tree_mod.Tail, at: usize, words: []const u32, images: []const tree_mod.Identity, ns: tree_mod.Ns) bool {
    if (!std.meta.eql(ns, tl.ns) or !std.mem.startsWith(u32, words, tl.key)) return false;
    return tree_mod.sameImages(images, tl.images, at, at + tl.key.len);
}

const Pick = struct {
    k: Key,
    moved: ?Found = null,
    oldest: ?Found = null,

    fn consider(p: *Pick, f: Found, prefix_matches: bool) void {
        const e = f.entry();
        const prompt = p.k.tokens;
        // A shared cut or branch point can only be evicted by the fallback ranking.
        const gone = !e.shared and !e.branched and
            ((prefix_matches and prompt.len > e.born and prompt.len > f.at() and
                (if (e.tail) |tl| tl.matches(f.node.end, p.k) else true)) or supersededAt(f, e.born));
        if (gone and (p.moved == null or e.used < p.moved.?.entry().used)) p.moved = f;
        if (p.oldest == null or worse(e, p.oldest.?.entry())) p.oldest = f;
    }
};

// Carry the parent's match down so every edge is checked at most once.
fn pick(n: *Node, p: *Pick, skip: ?*Node, prefix_matches: bool) void {
    if (n != skip and n.pins == 0) {
        if (n.entry != null) p.consider(.{ .node = n }, prefix_matches);
        for (0..n.tails.items.len) |i| p.consider(.{ .node = n, .tail = i }, prefix_matches);
    }
    for (n.kids.items) |kid| pick(kid, p, skip, prefix_matches and Tree.repeats(kid, p.k));
}

/// The state to free first, never at `skip`: one a later prompt extends (no branch point), oldest first; else worst.
pub fn victim(t: *const Tree, k: Key, skip: ?*Node) ?Found {
    var p: Pick = .{ .k = k };
    pick(t.root, &p, skip, true);
    return p.moved orelse p.oldest;
}

const Parts = struct {
    t: *const Tree,
    best: ?Found = null,

    fn consider(p: *Parts, f: Found) void {
        const e = f.entry();
        if (p.releases(e) and (p.best == null or worse(e, p.best.?.entry()))) p.best = f;
    }

    /// Whether dropping `e` releases an idle snapshot's holds or a sole-held part or tail page.
    fn releases(p: *const Parts, e: *const Entry) bool {
        const pages = p.t.pages;
        if (e.saved) |saved| if (p.t.family.vtable.reclaimable) |f| if (f(p.t.family.ptr, saved)) return true;
        for (e.parts) |part| for (part.ids) |id| if (pages.vtable.holders(pages.ptr, id) == 1) return true;
        if (e.tail) |tl| for (tl.ids) |id| if (pages.vtable.holders(pages.ptr, id) == 1) return true;
        return false;
    }
};

fn pickParts(n: *Node, p: *Parts) void {
    if (n.pins == 0) {
        if (n.entry != null) p.consider(.{ .node = n });
        for (0..n.tails.items.len) |i| p.consider(.{ .node = n, .tail = i });
    }
    for (n.kids.items) |k| pickParts(k, p);
}

/// The least valuable state that can release snapshot holds or sole-held part/tail pages, never a pinned one.
pub fn partVictim(t: *const Tree) ?Found {
    var p: Parts = .{ .t = t };
    pickParts(t.root, &p);
    return p.best;
}

test "a matching leaf must repeat its ancestors even when they cannot be evicted" {
    const a = std.testing.allocator;
    var root: Node = .{ .parent = null, .end = 0, .tokens = &.{}, .pages = &.{} };
    defer root.kids.deinit(a);
    var words = [_]u32{ 10, 20, 30, 40 };
    var left: Node = .{ .parent = &root, .end = 1, .tokens = words[0..1], .pages = &.{}, .pins = 1 };
    defer left.kids.deinit(a);
    var right: Node = .{ .parent = &root, .end = 1, .tokens = words[1..2], .pages = &.{} };
    defer right.kids.deinit(a);
    const entry: Entry = .{ .saved = null, .bytes = 0, .born = 2, .used = 2, .last = &.{}, .shared = false };
    var left_leaf: Node = .{ .parent = &left, .end = 2, .tokens = words[2..3], .pages = &.{}, .entry = entry };
    var right_leaf: Node = .{ .parent = &right, .end = 2, .tokens = words[2..3], .pages = &.{}, .entry = entry };
    right_leaf.entry.?.used = 1;
    try root.kids.appendSlice(a, &.{ &right, &left });
    try left.kids.append(a, &left_leaf);
    try right.kids.append(a, &right_leaf);
    const tree: Tree = .{ .gpa = a, .family = undefined, .pages = undefined, .page = 1, .ahead = 0, .root = &root };

    try std.testing.expectEqual(&left_leaf, victim(&tree, .{ .tokens = &.{ 10, 30, 40 } }, null).?.node);
    try std.testing.expectEqual(&right_leaf, victim(&tree, .{ .tokens = &.{ 20, 30, 40 } }, null).?.node);
    try std.testing.expectEqual(&right_leaf, victim(&tree, .{ .tokens = &.{ 10, 30, 40 } }, &left_leaf).?.node);
}
