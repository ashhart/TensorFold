//! Drop states and page paths beneath an exact token prefix; streams retain their own adopted page holds.
const std = @import("std");
const radix = @import("prompt_radix.zig");
const forks = @import("kv_fork/forks.zig");
const Node = radix.Node;
const Tree = radix.Tree;

fn path(n: *const Node, prefix: []const u32) bool {
    if (n.parent) |p| {
        if (!path(p, prefix)) return false;
        const lo: usize = p.end;
        if (prefix.len <= lo) return true;
        const len = @min(n.tokens.len, prefix.len - lo);
        return std.mem.eql(u32, n.tokens[0..len], prefix[lo..][0..len]);
    }
    return true;
}

fn selected(n: *const Node, prefix: []const u32, salt: ?u64) bool {
    return n.ns.salt == salt and n.tokens.len + (if (n.parent) |p| p.end else @as(u32, 0)) >= prefix.len and path(n, prefix);
}

fn candidate(n: *Node, prefix: []const u32, salt: ?u64) ?radix.Found {
    if (n.pins == 0 and n.entry != null and selected(n, prefix, salt)) return .{ .node = n };
    for (n.tails.items, 0..) |e, i| {
        const tl = e.tail.?;
        if (n.pins > 0 or tl.ns.salt != salt or n.end + tl.key.len < prefix.len or !path(n, prefix[0..@min(prefix.len, n.end)])) continue;
        if (prefix.len > n.end and !std.mem.startsWith(u32, tl.key, prefix[n.end..])) continue;
        return .{ .node = n, .tail = i };
    }
    for (n.kids.items) |k| if (candidate(k, prefix, salt)) |f| return f;
    return null;
}

fn leaf(n: *Node, prefix: []const u32, salt: ?u64) ?*Node {
    for (n.kids.items) |k| if (leaf(k, prefix, salt)) |f| return f;
    return if (n.parent != null and n.pins == 0 and n.entry == null and n.tails.items.len == 0 and
        n.kids.items.len == 0 and selected(n, prefix, salt)) n else null;
}

fn keepPages(t: *const Tree, n: *const Node, prefix_len: usize) usize {
    const lo: usize = if (n.parent) |p| p.end else 0;
    const base = lo + t.ahead;
    if (prefix_len <= base) return 0;
    return @min(t.npages(n), (prefix_len - base - 1) / t.page);
}

pub fn forget(s: *radix.Store, prefix: []const u32, salt: ?u64) !radix.Cleared {
    if (s.shm != null) return error.PageDiskUnsupported; // other processes may hold a copy
    if (prefix.len == 0) return error.EmptyPrefix;
    if (s.disk != null) return error.PageDiskUnsupported;
    for (s.forks.list.items) |x| if (x.node) |n| if (selected(n, prefix, salt)) forks.lose(s, n); // forks let go
    defer @import("prompt_radix_observer.zig").noteChange(s);
    const before: radix.Cleared = .{ .states = s.tree.snaps, .bytes = s.tree.held() };
    if (s.page_only) {
        while (candidate(s.tree.root, prefix, salt)) |f| s.tree.dropState(f, .cleared);
        while (leaf(s.tree.root, prefix, salt)) |n| try s.tree.truncateLeaf(n, keepPages(&s.tree, n, prefix.len), .cleared);
    } else {
        while (candidate(s.tree.root, prefix, salt)) |f| s.tree.evictAtReason(f, .cleared);
        while (leaf(s.tree.root, prefix, salt)) |n| s.tree.dropLeaf(n, .cleared);
    }
    return .{ .states = before.states - s.tree.snaps, .bytes = before.bytes - s.tree.held() };
}
