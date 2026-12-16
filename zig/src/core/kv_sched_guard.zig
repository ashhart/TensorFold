//! Live invariants for the paged KV pool and a step's batch slots, checked against the shadow a schedule keeps.
const std = @import("std");
const kv_pool = @import("kv_pool.zig");

/// Each broken invariant, by name.
pub const Fault = error{
    FreeListCorrupt,
    Conservation,
    DoubleLeased,
    LeakedPage,
    HolderMismatch,
    OwnershipMismatch,
    PromiseDrift,
    KeptPageChanged,
    CommittedMismatch,
    SlotDoubleLeased,
    SlotOrphan,
    SlotLeaked,
    SerialMismatch,
};

pub const Error = Fault || error{ OutOfMemory, BadConfig };

/// The pool's pages by holder: free, mapped by a stream, or held apart from streams (kept, or waiting on readers).
pub const Census = struct { total: usize, free: usize, leased: usize, reserved: usize, promised: usize };

/// One pool, the KV its pages hold (one u64 a token), and a prefix store's kept pages with their snapshots.
pub const World = struct {
    gpa: std.mem.Allocator,
    pool: kv_pool.Pool,
    page_tokens: u32,
    cells: []u64,
    kept: std.AutoArrayHashMapUnmanaged(u32, []u64) = .empty,
    maps: []u32, // check's scratch: streams mapping each page
    in_free: []bool, // check's scratch: pages on the free stack

    pub fn init(gpa: std.mem.Allocator, pages: u32, page_tokens: u32) Error!World {
        if (pages == 0 or page_tokens == 0) return error.BadConfig;
        var pool = try kv_pool.Pool.init(gpa, pages, @as(u64, page_tokens) * 8);
        errdefer pool.deinit();
        const cells = try gpa.alloc(u64, @as(usize, pages) * page_tokens);
        errdefer gpa.free(cells);
        @memset(cells, 0);
        const maps = try gpa.alloc(u32, pages);
        errdefer gpa.free(maps);
        const in_free = try gpa.alloc(bool, pages);
        return .{ .gpa = gpa, .pool = pool, .page_tokens = page_tokens, .cells = cells, .maps = maps, .in_free = in_free };
    }

    pub fn deinit(w: *World) void {
        for (w.kept.values()) |snap| w.gpa.free(snap);
        w.kept.deinit(w.gpa);
        w.gpa.free(w.in_free);
        w.gpa.free(w.maps);
        w.gpa.free(w.cells);
        w.pool.deinit();
    }

    pub fn page(w: *const World, id: u32) []u64 {
        return w.cells[@as(usize, id) * w.page_tokens ..][0..w.page_tokens];
    }

    /// The store keeps page `id` as it is now: one more holder, and a snapshot its bytes must keep matching.
    pub fn keep(w: *World, id: u32) Error!void {
        if (w.kept.contains(id)) return;
        const snap = try w.gpa.dupe(u64, w.page(id));
        errdefer w.gpa.free(snap);
        try w.kept.put(w.gpa, id, snap);
        w.pool.retain(id);
    }

    /// The store evicts its oldest kept page; false when it keeps none.
    pub fn evictOldest(w: *World) bool {
        if (w.kept.count() == 0) return false;
        const id = w.kept.keys()[0];
        w.gpa.free(w.kept.values()[0]);
        w.kept.orderedRemoveAt(0);
        w.pool.release(id);
        return true;
    }

    pub fn evictAll(w: *World) void {
        while (w.evictOldest()) {}
    }

    pub fn pagesFor(w: *const World, tokens: usize) usize {
        return std.math.divCeil(usize, tokens, w.page_tokens) catch unreachable;
    }
};

/// One stream's lifetime: its lease, the page table and budget it was given, and its committed and drafted tokens.
pub const Stream = struct {
    live: bool = false,
    lifetime: u64 = 0,
    lease: kv_pool.Lease = .{},
    budget: usize = 0, // pages promised in all: its table plus what it has not taken
    ids: std.ArrayList(u32) = .empty, // the table the schedule handed out, page for page
    committed: std.ArrayList(u64) = .empty,
    spec: std.ArrayList(u64) = .empty, // drafted past `committed`, until resolved
    written: u64 = 0, // tokens ever written, the next token's index
    copies: usize = 0, // kept pages copied before a write

    pub fn deinit(s: *Stream, gpa: std.mem.Allocator) void {
        s.ids.deinit(gpa);
        s.committed.deinit(gpa);
        s.spec.deinit(gpa);
        s.lease.ids.deinit(gpa);
        s.* = .{};
    }

    pub fn tokens(s: *const Stream) usize {
        return s.committed.items.len + s.spec.items.len;
    }

    /// A new lifetime promised `budget` pages; false, holding nothing, when the pool cannot promise them.
    pub fn open(s: *Stream, w: *World, lifetime: u64, budget: usize) bool {
        std.debug.assert(!s.live);
        s.* = .{ .lifetime = lifetime };
        w.pool.promise(&s.lease, budget) catch return false;
        s.live = true;
        s.budget = budget;
        return true;
    }

    /// The `n`th token a lifetime writes: a fixed function of both, so a solo replay writes the same values.
    pub fn value(lifetime: u64, n: u64) u64 {
        return (lifetime *% 0x9e3779b97f4a7c15) ^ (n *% 0xc2b2ae3d27d4eb4f) ^ (n >> 7);
    }

    /// Appends `k` tokens inside the budget; false, changing nothing, past it or with no page for a shared page's copy.
    pub fn write(s: *Stream, w: *World, k: usize, drafted: bool) Error!bool {
        if (w.pagesFor(s.tokens() + k) > s.budget) return false;
        if (k > 0 and !try s.ownLast(w)) return false;
        for (0..k) |_| {
            const at = s.tokens();
            try s.cover(w, w.pagesFor(at + 1));
            const v = value(s.lifetime, s.written);
            s.written += 1;
            w.page(s.ids.items[at / w.page_tokens])[at % w.page_tokens] = v;
            try (if (drafted) &s.spec else &s.committed).append(w.gpa, v);
        }
        return true;
    }

    /// A shared, partly written last page is copied first via a store-held unpromised page; never trimmed.
    fn ownLast(s: *Stream, w: *World) Error!bool {
        const head = s.tokens() % w.page_tokens;
        if (head == 0) return true;
        const i = s.ids.items.len - 1;
        const old = s.ids.items[i];
        if (w.pool.holders(old) == 1) return true;
        var fresh: [1]u32 = undefined;
        if (!w.pool.hold(&fresh)) return false;
        @memcpy(w.page(fresh[0])[0..head], w.page(old)[0..head]);
        w.pool.share(&s.lease, i, fresh[0]);
        w.pool.release(fresh[0]);
        s.ids.items[i] = fresh[0];
        s.copies += 1;
        return true;
    }

    fn cover(s: *Stream, w: *World, n: usize) Error!void {
        const old = s.lease.ids.items.len;
        w.pool.cover(&s.lease, n, null) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.PromiseDrift;
        try s.ids.appendSlice(w.gpa, s.lease.ids.items[old..]);
    }

    /// The table back to `n` pages; the rest return to the stream's promise.
    fn cut(s: *Stream, w: *World, n: usize) void {
        w.pool.trim(&s.lease, n);
        s.ids.shrinkRetainingCapacity(@min(n, s.ids.items.len));
    }

    /// Drafts resolved: the first `accept` commit, the rest roll back with the pages only they reached.
    pub fn resolve(s: *Stream, w: *World, accept: usize) Error!void {
        const n = @min(accept, s.spec.items.len);
        try s.committed.appendSlice(w.gpa, s.spec.items[0..n]);
        s.spec.clearRetainingCapacity();
        s.cut(w, w.pagesFor(s.committed.items.len));
    }

    /// The tokens `shrink` may drop now: down to the first row of the last page another holder shares, at most `d`.
    pub fn droppable(s: *const Stream, w: *const World, d: usize) usize {
        var floor: usize = 0;
        var j = s.ids.items.len;
        while (j > 0) {
            j -= 1;
            if (w.pool.holders(s.ids.items[j]) > 1) {
                floor = j * w.page_tokens + 1;
                break;
            }
        }
        return @min(d, s.committed.items.len -| floor);
    }

    /// The last `d` committed tokens dropped with the pages past the new end, none of them shared (see `droppable`).
    pub fn shrink(s: *Stream, w: *World, d: usize) void {
        std.debug.assert(s.spec.items.len == 0);
        s.committed.shrinkRetainingCapacity(s.committed.items.len - @min(d, s.committed.items.len));
        s.cut(w, w.pagesFor(s.committed.items.len));
    }

    /// The store keeps every full committed page this stream maps.
    pub fn keepFull(s: *Stream, w: *World) Error!void {
        for (s.ids.items[0 .. s.committed.items.len / w.page_tokens]) |id| try w.keep(id);
    }

    /// `extra` more pages promised; false, changing nothing, when the pool cannot.
    pub fn grow(s: *Stream, w: *World, extra: usize) bool {
        w.pool.promise(&s.lease, extra) catch return false;
        s.budget += extra;
        return true;
    }

    /// The committed tokens as the pages hold them, read through the stream's own lease.
    pub fn readBack(s: *const Stream, w: *const World, out: []u64) void {
        for (out[0..s.committed.items.len], 0..) |*o, i| o.* = w.page(s.lease.ids.items[i / w.page_tokens])[i % w.page_tokens];
    }

    /// The lifetime ends, finished or cancelled: its promise and every page it maps go back.
    pub fn end(s: *Stream, w: *World) void {
        w.pool.finish(&s.lease);
        s.deinit(w.gpa);
    }
};

/// A step's batch slots: each leased to one live stream at most, a stream in one at most, every one back by step end.
pub const StepSlots = struct {
    pub const most = 16;
    owner: [most]?u8 = @splat(null),
    n: u8,

    pub fn lease(t: *StepSlots, stream: u8) ?u8 {
        for (t.owner[0..t.n], 0..) |*o, i| if (o.* == null) {
            o.* = stream;
            return @intCast(i);
        };
        return null;
    }

    /// The stream's slot back, if it holds one.
    pub fn release(t: *StepSlots, stream: u8) void {
        for (t.owner[0..t.n]) |*o| if (o.* == stream) {
            o.* = null;
        };
    }

    pub fn releaseAll(t: *StepSlots) void {
        @memset(t.owner[0..t.n], null);
    }
};

/// Inside a step slots may be leased; between steps every one must be back.
pub const Phase = enum { in_step, between };

/// Every invariant, in a fixed order so each fault is named by the first one it breaks.
pub fn check(w: *World, streams: []const Stream, slots: *const StepSlots, phase: Phase) Fault!Census {
    const p = &w.pool;
    const total = p.total();
    if (p.nfree > total or p.cfree[0] != p.nfree) return error.FreeListCorrupt;
    @memset(w.in_free, false);
    for (p.free[0..p.nfree]) |id| {
        if (id >= total or w.in_free[id] or p.refs[id] != 0) return error.FreeListCorrupt;
        w.in_free[id] = true;
    }
    @memset(w.maps, 0);
    for (streams) |*s| {
        if (!s.live) {
            if (s.lease.ids.items.len != 0 or s.lease.promised != 0) return error.LeakedPage;
            continue;
        }
        for (s.lease.ids.items) |id| {
            if (id >= total) return error.OwnershipMismatch;
            if (w.maps[id] != 0) return error.DoubleLeased;
            w.maps[id] = 1;
        }
    }
    const pending = p.retired.pending.items;
    var leased: usize = 0;
    var reserved: usize = 0;
    var kept_n: usize = 0;
    var lone: usize = 0;
    for (0..total) |i| {
        const kept: u32 = @intFromBool(w.kept.contains(@intCast(i)));
        const waiting = std.mem.indexOfScalar(u32, pending, @intCast(i)) != null;
        if (p.refs[i] > 0 and w.maps[i] == 0 and kept == 0) return error.LeakedPage;
        if (p.leased[i] != w.maps[i] or p.refs[i] != w.maps[i] + kept) return error.HolderMismatch;
        leased += @intFromBool(w.maps[i] > 0);
        reserved += @intFromBool(w.maps[i] == 0 and (kept > 0 or waiting));
        kept_n += kept;
        lone += @intFromBool(p.refs[i] == 1 and p.leased[i] == 0);
    }
    if (p.nfree + leased + reserved != total) return error.Conservation;
    if (p.nleased != leased or p.nkept != kept_n or p.nreclaimable != lone) return error.HolderMismatch;
    var promised: usize = 0;
    for (streams) |*s| if (s.live) {
        if (s.lease.promised + s.lease.ids.items.len != s.budget) return error.PromiseDrift;
        promised += s.lease.promised;
    };
    if (promised != p.promised or p.cpromised[0] != p.promised or p.promised > p.nfree) return error.PromiseDrift;
    for (streams) |*s| if (s.live) {
        if (!std.mem.eql(u32, s.lease.ids.items, s.ids.items)) return error.OwnershipMismatch;
        if (s.ids.items.len != w.pagesFor(s.tokens())) return error.OwnershipMismatch;
    };
    for (w.kept.keys(), w.kept.values()) |id, snap| if (!std.mem.eql(u64, w.page(id), snap)) return error.KeptPageChanged;
    for (streams) |*s| if (s.live) {
        for (s.committed.items, 0..) |v, i| if (w.page(s.ids.items[i / w.page_tokens])[i % w.page_tokens] != v) return error.CommittedMismatch;
        const at = s.committed.items.len;
        for (s.spec.items, at..) |v, i| if (w.page(s.ids.items[i / w.page_tokens])[i % w.page_tokens] != v) return error.CommittedMismatch;
    };
    var in_slot: u32 = 0;
    for (slots.owner[0..slots.n]) |o| if (o) |i| {
        if (phase == .between) return error.SlotLeaked;
        if (i >= streams.len or !streams[i].live) return error.SlotOrphan;
        if (in_slot & (@as(u32, 1) << @intCast(i)) != 0) return error.SlotDoubleLeased;
        in_slot |= @as(u32, 1) << @intCast(i);
    };
    return .{ .total = total, .free = p.nfree, .leased = leased, .reserved = reserved, .promised = p.promised };
}
