//! Copy-on-write branches over shared KV pages, with snapshot rollback guarded by lineage generations.

const std = @import("std");
const page_pool = @import("page_pool.zig");

const Allocator = std.mem.Allocator;
const PageId = page_pool.PageId;
const PagePool = page_pool.PagePool;

pub const Handle = struct { index: u32, stamp: u32 };
pub const SnapshotId = struct { index: u32, stamp: u32 };

/// One stretch of history: a branch moves to a new generation on every fork and every rollback.
pub const LineageGenId = enum(u32) { _ };

pub const Error = error{ StaleHandle, StaleSnapshot, LineageMismatch, PageIndexOutOfRange, PositionOverflow };

/// Where the caller may write: `copied_from` is set when the old bytes were first copied into `page`.
pub const WriteTarget = struct { page: PageId, copied_from: ?PageId };

const GenRecord = struct {
    parent: ?LineageGenId,
    /// Tokens this generation inherited from its parent; later parent history is not its own.
    fork_len: u64,
};

const Branch = struct {
    pages: std.ArrayList(PageId),
    token_len: u64,
    gen: LineageGenId,
    stamp: u32 = 0,
    live: bool = true,
};

const Snapshot = struct {
    pages: []PageId,
    token_len: u64,
    gen: LineageGenId,
    stamp: u32 = 0,
    live: bool = true,
};

/// Not thread-safe: one scheduler thread serializes every call. Recurrent state pages ride along as pages.
pub const LineageTable = struct {
    pool: *PagePool,
    branches: std.ArrayList(Branch) = .empty,
    snapshots: std.ArrayList(Snapshot) = .empty,
    gens: std.ArrayList(GenRecord) = .empty,

    pub fn init(pool: *PagePool) LineageTable {
        return .{ .pool = pool };
    }

    pub fn deinit(t: *LineageTable, gpa: Allocator) void {
        for (t.branches.items) |*b| if (b.live) {
            for (b.pages.items) |p| t.pool.release(p);
            b.pages.deinit(gpa);
        };
        for (t.snapshots.items) |*s| if (s.live) {
            for (s.pages) |p| t.pool.unpin(p);
            gpa.free(s.pages);
        };
        t.branches.deinit(gpa);
        t.snapshots.deinit(gpa);
        t.gens.deinit(gpa);
        t.* = undefined;
    }

    /// Takes over one reference per page, as `PrefixTree.attach` hands them out; on error the caller keeps them.
    pub fn open(t: *LineageTable, gpa: Allocator, held: []const PageId, token_len: u64) !Handle {
        var list: std.ArrayList(PageId) = .empty;
        try list.appendSlice(gpa, held);
        errdefer list.deinit(gpa);
        const gen = try t.newGen(gpa, null, 0);
        errdefer _ = t.gens.pop();
        return t.addBranch(gpa, .{ .pages = list, .token_len = token_len, .gen = gen });
    }

    /// Zero-copy fork: both continuations get distinct generations below their common inherited history.
    pub fn forkBranch(t: *LineageTable, gpa: Allocator, parent: Handle) !Handle {
        const p = try t.branch(parent);
        for (p.pages.items) |page| if (!t.pool.canRetain(page)) return error.RefcountOverflow;
        var list: std.ArrayList(PageId) = .empty;
        try list.appendSlice(gpa, p.pages.items);
        errdefer list.deinit(gpa);
        const common_gen = p.gen;
        const fork_len = p.token_len;
        const parent_gen = try t.newGen(gpa, common_gen, fork_len);
        errdefer _ = t.gens.pop();
        const child_gen = try t.newGen(gpa, common_gen, fork_len);
        errdefer _ = t.gens.pop();
        const child = try t.addBranch(gpa, .{ .pages = list, .token_len = fork_len, .gen = child_gen });
        t.branches.items[parent.index].gen = parent_gen;
        for (list.items) |page| t.pool.retain(page) catch unreachable;
        return child;
    }

    pub fn close(t: *LineageTable, gpa: Allocator, h: Handle) Error!void {
        const b = try t.branch(h);
        for (b.pages.items) |p| t.pool.release(p);
        b.pages.deinit(gpa);
        b.live = false;
    }

    pub fn pages(t: *LineageTable, h: Handle) Error![]const PageId {
        return (try t.branch(h)).pages.items;
    }

    pub fn tokenLen(t: *LineageTable, h: Handle) Error!u64 {
        return (try t.branch(h)).token_len;
    }

    pub fn lineageGen(t: *LineageTable, h: Handle) Error!LineageGenId {
        return (try t.branch(h)).gen;
    }

    /// A private zeroed page for the decode tail, appended to the branch.
    pub fn appendPage(t: *LineageTable, gpa: Allocator, h: Handle) !PageId {
        const b = try t.branch(h);
        try b.pages.ensureUnusedCapacity(gpa, 1);
        const page = try t.pool.acquire();
        b.pages.appendAssumeCapacity(page);
        return page;
    }

    pub fn advance(t: *LineageTable, h: Handle, tokens: u64) Error!void {
        const b = try t.branch(h);
        const token_len = std.math.add(u64, b.token_len, tokens) catch return error.PositionOverflow;
        b.token_len = token_len;
    }

    /// Copies a page that others hold or a snapshot pins before the write; a sole unpinned holder writes in place.
    pub fn prepareWrite(t: *LineageTable, h: Handle, page_idx: usize) !WriteTarget {
        const b = try t.branch(h);
        if (page_idx >= b.pages.items.len) return error.PageIndexOutOfRange;
        const old = b.pages.items[page_idx];
        if (!t.pool.isShared(old)) return .{ .page = old, .copied_from = null };
        const fresh = try t.pool.duplicate(old);
        b.pages.items[page_idx] = fresh;
        t.pool.release(old);
        return .{ .page = fresh, .copied_from = old };
    }

    /// Pins every page of the branch as it stands, so neither writes nor eviction can change those bytes.
    pub fn snapshot(t: *LineageTable, gpa: Allocator, h: Handle) !SnapshotId {
        const b = try t.branch(h);
        const max_pins = std.math.maxInt(u32);
        for (b.pages.items) |p| if (t.pool.pinnedSnapshots(p) == max_pins) return error.RefcountOverflow;
        const copy = try gpa.dupe(PageId, b.pages.items);
        errdefer gpa.free(copy);
        const id = try t.addSnapshot(gpa, .{ .pages = copy, .token_len = b.token_len, .gen = b.gen });
        for (copy) |p| t.pool.pin(p) catch unreachable;
        return id;
    }

    pub fn dropSnapshot(t: *LineageTable, gpa: Allocator, id: SnapshotId) Error!void {
        const s = try t.snap(id);
        for (s.pages) |p| t.pool.unpin(p);
        gpa.free(s.pages);
        s.live = false;
    }

    /// True when the snapshot's history is this branch's own history up to the snapshot's length.
    pub fn sameLineage(t: *LineageTable, h: Handle, id: SnapshotId) Error!bool {
        const b = try t.branch(h);
        const s = try t.snap(id);
        var gen = b.gen;
        var limit = b.token_len;
        while (true) {
            if (gen == s.gen) return s.token_len <= limit;
            const rec = t.gens.items[@backingInt(gen)];
            gen = rec.parent orelse return false;
            limit = @min(limit, rec.fork_len);
        }
    }

    /// Restores the snapshot's pages exactly; a sibling's or superseded snapshot is refused even at equal length.
    pub fn rollback(t: *LineageTable, gpa: Allocator, h: Handle, id: SnapshotId) !void {
        if (!try t.sameLineage(h, id)) return error.LineageMismatch;
        const b = try t.branch(h);
        const s = try t.snap(id);
        for (s.pages) |p| if (!t.pool.canRetain(p)) return error.RefcountOverflow;
        var list: std.ArrayList(PageId) = .empty;
        try list.appendSlice(gpa, s.pages);
        errdefer list.deinit(gpa);
        const gen = try t.newGen(gpa, b.gen, s.token_len);
        for (list.items) |p| t.pool.retain(p) catch unreachable;
        for (b.pages.items) |p| t.pool.release(p);
        b.pages.deinit(gpa);
        b.pages = list;
        b.token_len = s.token_len;
        b.gen = gen;
    }

    fn newGen(t: *LineageTable, gpa: Allocator, parent: ?LineageGenId, fork_len: u64) !LineageGenId {
        if (t.gens.items.len == std.math.maxInt(u32)) return error.RefcountOverflow;
        try t.gens.append(gpa, .{ .parent = parent, .fork_len = fork_len });
        return @fromBackingInt(@intCast(@as(u32, @intCast(t.gens.items.len - 1))));
    }

    fn addBranch(t: *LineageTable, gpa: Allocator, b: Branch) Allocator.Error!Handle {
        const slot = try reuse(Branch, gpa, &t.branches, b);
        return .{ .index = slot.index, .stamp = slot.stamp };
    }

    fn addSnapshot(t: *LineageTable, gpa: Allocator, s: Snapshot) Allocator.Error!SnapshotId {
        const slot = try reuse(Snapshot, gpa, &t.snapshots, s);
        return .{ .index = slot.index, .stamp = slot.stamp };
    }

    /// Fills the first dead slot (with a bumped stamp) or appends one.
    fn reuse(comptime T: type, gpa: Allocator, list: *std.ArrayList(T), item: T) Allocator.Error!Handle {
        for (list.items, 0..) |*slot, i| if (!slot.live) {
            const stamp = slot.stamp +% 1;
            slot.* = item;
            slot.stamp = stamp;
            return .{ .index = @intCast(i), .stamp = stamp };
        };
        try list.append(gpa, item);
        return .{ .index = @intCast(list.items.len - 1), .stamp = 0 };
    }

    fn branch(t: *LineageTable, h: Handle) Error!*Branch {
        if (h.index >= t.branches.items.len) return error.StaleHandle;
        const b = &t.branches.items[h.index];
        if (!b.live or b.stamp != h.stamp) return error.StaleHandle;
        return b;
    }

    fn snap(t: *LineageTable, id: SnapshotId) Error!*Snapshot {
        if (id.index >= t.snapshots.items.len) return error.StaleSnapshot;
        const s = &t.snapshots.items[id.index];
        if (!s.live or s.stamp != id.stamp) return error.StaleSnapshot;
        return s;
    }
};
