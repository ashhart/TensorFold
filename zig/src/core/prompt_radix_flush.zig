//! Administrative shared-store flush: keep the newest complete states and the prefix pages they need.
const tree = @import("prompt_radix_tree.zig");
const observer_mod = @import("prompt_radix_observer.zig");
const Node = tree.Node;
const Found = tree.Found;
const Store = @import("prompt_radix.zig").Store;
const forks = @import("kv_fork/forks.zig");

/// What a `clear` dropped: the states and the bytes of their pages and snapshots.
pub const Cleared = struct { states: usize, bytes: u64 };

/// Every kept state and page dropped (a flush, or weights that moved): what it held, as `report` counts it.
pub fn clear(s: *Store) Cleared {
    return flush(s, 0) catch unreachable;
}

pub fn canFlush(s: *const Store, count: u32) bool {
    return count == 0 or !s.page_only;
}

/// A flush keeps the newest complete states and every prefix page they need; called only between passes.
pub fn flush(s: *Store, count: u32) error{UnsupportedRetain}!Cleared {
    if (!canFlush(s, count)) return error.UnsupportedRetain;
    forks.loseAll(s); // a flush drops what forks pin too: their requests are refused by name
    if (s.disk) |d| d.pressure(); // a cut that still waits for a tier pins a node this flush may drop
    if (s.shm) |x| x.clear();
    const before: Cleared = .{ .states = s.tree.snaps, .bytes = s.tree.held() };
    retain(&s.tree, count);
    s.shared_keys.clearRetainingCapacity();
    const out = Cleared{ .states = before.states - s.tree.snaps, .bytes = before.bytes - s.tree.held() };
    observer_mod.noteChange(s);
    return out;
}

pub fn retain(t: *tree.Tree, count: u32) void {
    if (count == 0 or t.snaps == 0) return t.clear();
    while (t.snaps > count) {
        var oldest: ?Found = null;
        visit(t.root, &oldest);
        t.evictAt(oldest.?);
    }
    while (empty(t.root)) |n| t.prune(n);
}

fn consider(f: Found, oldest: *?Found) void {
    if (oldest.* == null or f.entry().used < oldest.*.?.entry().used) oldest.* = f;
}

fn visit(n: *Node, oldest: *?Found) void {
    if (n.entry != null) consider(.{ .node = n }, oldest);
    for (n.tails.items, 0..) |_, i| consider(.{ .node = n, .tail = i }, oldest);
    for (n.kids.items) |k| visit(k, oldest);
}

fn empty(n: *Node) ?*Node {
    for (n.kids.items) |k| if (empty(k)) |leaf| return leaf;
    return if (n.parent != null and n.entry == null and n.tails.items.len == 0 and n.kids.items.len == 0) n else null;
}
