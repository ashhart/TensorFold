//! Named pins on the paged prompt store: a fork keeps one kept state and every page below it for its branches.
const std = @import("std");
const radix = @import("../prompt_radix.zig");
const contract = @import("contract.zig");

const Store = radix.Store;
const Tree = radix.Tree;
const Node = radix.Node;
const Query = radix.Query;

/// The digest of the key that opened a fork (null: the server asks for none); no other key finds it.
pub const Owner = ?[32]u8;

/// What one store's forks may hold together: nothing until the store's owner gives them room.
pub const Limits = struct {
    forks: usize = 0,
    /// Distinct pool pages, at most what `room` leaves (their states' own pages count too).
    pages: usize = 0,
};

pub const Error = error{ ForkUnsupported, TooManyForks, ForkRoom, ForkNotCached, ForkNotFound, ForkLost, ForkMismatch, ForkUnaligned, OutOfMemory };

/// One fork. A request that names it holds this pointer until it ends, so it outlives its delete and its state.
pub const Fork = struct {
    id: contract.Id,
    owner: Owner,
    /// Tokens below its state: what no branch of it prefills.
    at: u32,
    ttl_ns: i96,
    /// When it goes, unless a request uses it by then.
    expires: i96,
    /// The node whose state it pins; null once the store dropped it (a flush, a forgotten prefix, a bad restore).
    node: ?*Node = null,
    /// The ids it names in the forks' holds: its path's from the root, then the state's own.
    pages: []const u32 = &.{},
    /// The most pages its state may hold that the family does not list.
    unlisted: usize = 0,
    /// Requests that named it and have not ended.
    users: u32 = 0,
    /// Deleted: no request finds it any more, and it goes with its last user.
    closed: bool = false,
};

/// One store's forks, a field of it, on the engine's thread as the store is.
pub const Forks = struct {
    limits: Limits = .{},
    list: std.ArrayList(*Fork) = .empty,
    /// One pool reference a page beside the tree's own, so the pool counts no page a fork pins as reclaimable.
    holds: radix.Parts.Holds = .{},
    /// Distinct states pinned, and the most pages they may hold unlisted.
    states: usize = 0,
    unlisted: usize = 0,
};

/// What a fork is opened with; the caller draws `id` at random.
pub const Open = struct {
    id: contract.Id,
    owner: Owner = null,
    /// The prompt, as its own pass would ask the store.
    q: Query,
    /// Tokens of it that every branch repeats: a chat's history, or a raw prefix whole.
    base: u32,
    /// The fewest tokens the fork may cover; null: up to the last cut the prompt's own chunks allow within `base`.
    least: ?u32 = null,
    ttl_ns: i96,
};

/// Pages of `total` that forks may hold: the rest takes a lone request of `need` beside `states` states of `own`.
pub fn room(total: usize, need: usize, states: usize, own: usize) usize {
    return total -| need -| states *| own; // no reclaim reaches the own pages of a state kept below a fork's
}

/// Pins the deepest kept state of `o.q` within `o.base`. It copies nothing and keeps no new state.
pub fn open(s: *Store, o: Open, now: i96) Error!*Fork {
    expire(s, now);
    const r = &s.forks;
    if (r.limits.forks == 0 or !s.on() or !supported(s)) return error.ForkUnsupported;
    if (r.list.items.len >= r.limits.forks) return error.TooManyForks;
    const node = covered(s, o) orelse return error.ForkNotCached;
    const x = try s.tree.gpa.create(Fork);
    errdefer s.tree.gpa.destroy(x);
    x.* = .{ .id = o.id, .owner = o.owner, .at = node.end, .ttl_ns = o.ttl_ns, .expires = now + o.ttl_ns };
    try r.list.ensureUnusedCapacity(s.tree.gpa, 1);
    try pin(s, x, node);
    // one kept state stays for the other prompts
    if (r.holds.count() + r.unlisted > r.limits.pages or r.states + 1 > s.limits.snaps) {
        release(s, x);
        return error.ForkRoom;
    }
    r.list.appendAssumeCapacity(x);
    return x;
}

/// A request names fork `id`: it holds it until `detach`, and its pass resumes at the fork's state or deeper.
pub fn attach(s: *Store, id: contract.Id, owner: Owner, q: Query, now: i96) error{ ForkNotFound, ForkLost, ForkMismatch, ForkUnaligned }!*Fork {
    expire(s, now);
    const x = s.forks.list.items[index(s, id, owner) orelse return error.ForkNotFound];
    var n: *Node = x.node orelse return error.ForkLost;
    if (q.key.len < x.at + s.past()) return error.ForkMismatch; // it adds nothing to prefill
    const k = Store.keyOf(q, q.key.len);
    while (n.parent) |up| : (n = up) if (!Tree.repeats(n, k)) return error.ForkMismatch;
    const f = s.find(q) orelse return error.ForkUnaligned; // where its pass will resume (Store.begin)
    if (q.key.len != q.prompt_len or f.at() < x.at) return error.ForkUnaligned;
    x.users += 1;
    return x;
}

/// Checked once a branch's pass has begun at `from`: at its fork or deeper, else it fails by name, unprefilled.
pub fn honoured(x: *const Fork, from: u32) error{ForkLost}!void {
    if (from < x.at) return error.ForkLost;
}

/// A request that attached `x` has ended: its idle time starts again, and a deleted fork goes with its last user.
pub fn detach(s: *Store, x: *Fork, now: i96) void {
    x.users -= 1;
    x.expires = now + x.ttl_ns;
    if (x.users == 0 and x.closed) remove(s, std.mem.indexOfScalar(*Fork, s.forks.list.items, x).?);
}

/// Deletes `owner`'s fork `id`: later requests miss it, and it goes as the last of its users (returned) ends.
pub fn close(s: *Store, id: contract.Id, owner: Owner, now: i96) error{ForkNotFound}!u32 {
    expire(s, now);
    const i = index(s, id, owner) orelse return error.ForkNotFound;
    const x = s.forks.list.items[i];
    const users = x.users;
    x.closed = true;
    if (users == 0) remove(s, i);
    return users;
}

/// Drops every fork that no request has used for its time to live.
pub fn expire(s: *Store, now: i96) void {
    var i = s.forks.list.items.len;
    while (i > 0) {
        i -= 1;
        const x = s.forks.list.items[i];
        if (x.users == 0 and now >= x.expires) remove(s, i);
    }
}

/// The store is about to drop `n`'s state: its forks let go first, and their requests are refused by name.
pub fn lose(s: *Store, n: *Node) void {
    for (s.forks.list.items) |x| if (x.node == n) release(s, x);
}

/// The store is about to drop every state (a flush, or weights that moved).
pub fn loseAll(s: *Store) void {
    for (s.forks.list.items) |x| release(s, x);
}

/// The store is closing, with no request left to hold a fork.
pub fn deinit(s: *Store) void {
    while (s.forks.list.items.len > 0) remove(s, s.forks.list.items.len - 1);
    s.forks.list.deinit(s.tree.gpa);
    s.forks.holds.deinit(s.tree.gpa);
}

pub fn refusal(e: Error) contract.Refusal {
    return switch (e) {
        error.ForkUnsupported => .unsupported,
        error.TooManyForks => .limit,
        error.ForkRoom => .no_room,
        error.ForkNotCached => .not_cached,
        error.ForkNotFound => .not_found,
        error.ForkLost => .lost,
        error.ForkMismatch => .mismatch,
        error.ForkUnaligned => .unaligned,
        error.OutOfMemory => .no_memory,
    };
}

/// Whether a pinned node is one state and all its pages: one state a node, its own pages listed if it has any.
fn supported(s: *const Store) bool {
    const f = s.tree.family.vtable;
    return !s.page_only and !s.tails and s.decl.specs.len == 0 and (f.reclaimable == null or f.pool_pages != null);
}

/// The deepest kept state of `o.q` within its base, or null when it covers less than the fork asks for.
fn covered(s: *const Store, o: Open) ?*Node {
    if (o.q.key.len != o.q.prompt_len) return null; // such a key resumes nothing (Schedule.keyed)
    var q = o.q;
    // cut so that the deepest state a lookup may find, and the lookahead it read, lie within the shared tokens
    q.key = q.key[0..@min(q.key.len, @as(usize, o.base) + s.past() - s.rules.lookahead)];
    q.prompt_len = @intCast(q.key.len);
    const f = s.find(q) orelse return null;
    const last: u32 = @intCast(q.key.len - s.past());
    const least = o.least orelse Store.WhySchedule.markAt(s.rules, q, last) orelse last;
    return if (f.at() >= least) f.node else null;
}

/// `x` pins `node`: every page a resume there reads is named in the forks' holds, and the node stays in the tree.
fn pin(s: *Store, x: *Fork, node: *Node) error{OutOfMemory}!void {
    const r = &s.forks;
    const e = node.entry.?;
    const f = s.tree.family;
    const own: []const u32 = if (f.vtable.pool_pages) |list| (if (e.saved) |saved| list(f.ptr, saved) else &.{}) else &.{};
    const path = node.end / s.tree.page * s.tree.per;
    const ids = try s.tree.gpa.alloc(u32, path + own.len);
    errdefer s.tree.gpa.free(ids);
    var end = path;
    var n = node;
    while (n.parent) |up| : (n = up) {
        end -= n.pages.len;
        @memcpy(ids[end..][0..n.pages.len], n.pages);
    }
    @memcpy(ids[path..], own);
    try r.holds.reserve(s.tree.gpa, ids.len);
    const first = !pinned(s, node); // nothing fails from here on
    for (ids) |id| r.holds.shareAssumeCapacity(s.tree.pages, id);
    node.pins += 1;
    x.node = node;
    x.pages = ids;
    if (f.vtable.pool_pages == null) x.unlisted = @intCast(std.math.divCeil(u64, e.bytes, @max(1, s.tree.pages.bytes)) catch unreachable);
    if (!first) return;
    r.states += 1;
    r.unlisted += x.unlisted;
}

/// `pin` undone, from the fork's own list of pages: what it took goes back whatever the tree looks like now.
fn release(s: *Store, x: *Fork) void {
    const node = x.node orelse return;
    const r = &s.forks;
    for (x.pages) |id| r.holds.drop(s.tree.pages, id);
    s.tree.gpa.free(x.pages);
    node.pins -= 1;
    x.node = null;
    x.pages = &.{};
    if (pinned(s, node)) return;
    r.states -= 1;
    r.unlisted -= x.unlisted;
}

fn pinned(s: *const Store, n: *Node) bool {
    for (s.forks.list.items) |x| if (x.node == n) return true;
    return false;
}

fn remove(s: *Store, i: usize) void {
    const x = s.forks.list.swapRemove(i);
    release(s, x);
    s.tree.gpa.destroy(x);
}

/// `owner`'s open fork `id`; another key's is the same miss as an unknown one.
fn index(s: *const Store, id: contract.Id, owner: Owner) ?usize {
    for (s.forks.list.items, 0..) |x, i| if (!x.closed and std.mem.eql(u8, &x.id, &id) and std.meta.eql(x.owner, owner)) return i;
    return null;
}

test "each reason to refuse a fork or its branch answers its own HTTP status and code" {
    const testing = std.testing;
    const cases = [_]struct { Error, u16, []const u8 }{
        .{ error.ForkMismatch, 400, "kv_fork_mismatch" },
        .{ error.ForkNotFound, 404, "kv_fork_not_found" },
        .{ error.ForkNotCached, 409, "kv_fork_not_cached" },
        .{ error.ForkLost, 409, "kv_fork_lost" },
        .{ error.ForkUnaligned, 409, "kv_fork_unaligned" },
        .{ error.TooManyForks, 429, "kv_fork_limit" },
        .{ error.ForkRoom, 429, "kv_fork_no_room" },
        .{ error.ForkUnsupported, 501, "kv_fork_unsupported" },
        .{ error.OutOfMemory, 503, "kv_fork_no_memory" },
    };
    try testing.expectEqual(@typeInfo(Error).error_set.error_names.?.len, cases.len); // a new reason needs a row
    for (cases) |c| {
        const told = refusal(c[0]);
        try testing.expectEqual(c[1], told.status());
        try testing.expectEqualStrings(c[2], told.code());
    }
}
