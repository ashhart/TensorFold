//! Prefix tree tests: sixteen agents on one 64K-token prefix, and prefill coalescing through commit and abort.

const std = @import("std");
const cp = @import("root.zig");

const Allocator = std.mem.Allocator;
const PageId = cp.PageId;
const SeqId = cp.SeqId;
const Attach = cp.radix.Attach;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

pub const page_bytes = 32;

/// A host stand-in for device KV memory; the hooks check that a page is idle when it is zeroed.
pub const Store = struct {
    bytes: []u8,
    pool: ?*const cp.PagePool = null,
    zeroes: u64 = 0,
    copies: u64 = 0,
    zeroed_while_held: u64 = 0,

    pub fn page(s: *Store, id: PageId) []u8 {
        return s.bytes[@as(usize, @backingInt(id)) * page_bytes ..][0..page_bytes];
    }

    pub fn ops(s: *Store) cp.PageOps {
        return .{ .ctx = s, .zero_page = zero, .copy_page = copy };
    }

    pub fn isZero(s: *Store, id: PageId) bool {
        return std.mem.allEqual(u8, s.page(id), 0);
    }

    fn zero(ctx: *anyopaque, id: PageId) void {
        const s: *Store = @ptrCast(@alignCast(ctx));
        if (s.pool) |p| {
            const m = p.info(id);
            if (!m.live or m.refcount != 0 or m.pinned_snapshots != 0) s.zeroed_while_held += 1;
        }
        @memset(s.page(id), 0);
        s.zeroes += 1;
    }

    fn copy(ctx: *anyopaque, src: PageId, dst: PageId) void {
        const s: *Store = @ptrCast(@alignCast(ctx));
        @memcpy(s.page(dst), s.page(src));
        s.copies += 1;
    }
};

/// Pool, tree and lineage table over one store; `deinit` insists every page came back.
pub const Rig = struct {
    gpa: Allocator,
    store: Store,
    pool: cp.PagePool,
    tree: cp.PrefixTree,
    table: cp.LineageTable,

    pub fn init(r: *Rig, gpa: Allocator, capacity: u32, tokens_per_block: u32) !void {
        const bytes = try gpa.alloc(u8, @as(usize, capacity) * page_bytes);
        errdefer gpa.free(bytes);
        @memset(bytes, 0);
        r.gpa = gpa;
        r.store = .{ .bytes = bytes };
        r.pool = try cp.PagePool.init(gpa, capacity, r.store.ops());
        r.store.pool = &r.pool;
        r.tree = .init(&r.pool, tokens_per_block);
        r.table = .init(&r.pool);
    }

    pub fn deinit(r: *Rig) void {
        r.table.deinit(r.gpa);
        r.tree.deinit(r.gpa);
        if (r.pool.usedPages() != 0) @panic("a page reference was lost");
        if (r.store.zeroed_while_held != 0) @panic("a held page was zeroed");
        r.pool.deinit(r.gpa);
        r.gpa.free(r.store.bytes);
    }

    /// Writes this block's KV the way a prefill would: bytes that depend only on the tokens and the block index.
    pub fn fill(r: *Rig, page: PageId, tokens: []const cp.radix.Token, block: usize) !void {
        try expect(r.store.isZero(page));
        expected(r.store.page(page), tokens, block, r.tree.block_tokens);
    }

    /// Fills and commits every owned block in order, returning the sequences woken on the way.
    pub fn prefill(r: *Rig, a: *const Attach, tokens: []const cp.radix.Token, seq: SeqId) !std.ArrayList(SeqId) {
        var woken: std.ArrayList(SeqId) = .empty;
        errdefer woken.deinit(r.gpa);
        for (a.blocks(), 0..) |b, i| if (b.kind == .owned) {
            try r.fill(b.page, tokens, i);
            var wake = try r.tree.commit(b.node, seq);
            defer wake.deinit(r.gpa);
            try woken.appendSlice(r.gpa, wake.seqs.items);
        };
        return woken;
    }

    /// Opens a branch over the pages an attach holds; on failure the references go back to the pool.
    pub fn open(r: *Rig, a: *const cp.radix.Attach) !cp.cow_fork.Handle {
        var pages: std.ArrayList(PageId) = .empty;
        defer pages.deinit(r.gpa);
        errdefer releaseHeld(r, a);
        for (a.blocks()) |b| try pages.append(r.gpa, b.page);
        return r.table.open(r.gpa, pages.items, a.covered_tokens);
    }
};

pub fn releaseHeld(r: *Rig, a: *const cp.radix.Attach) void {
    if (a.wait_on != null) return;
    for (a.blocks()) |b| r.pool.release(b.page);
}

pub fn expected(out: []u8, tokens: []const cp.radix.Token, block: usize, per_block: u32) void {
    const words = tokens[block * per_block ..][0..per_block];
    var x = std.hash.Wyhash.hash(block, std.mem.sliceAsBytes(words));
    for (out) |*byte| {
        x +%= 0x9e3779b97f4a7c15;
        var z = x;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        byte.* = @truncate(z ^ (z >> 31));
    }
}

pub fn seqId(n: u32) SeqId {
    return @fromBackingInt(@intCast(n));
}

const prefix_tokens = 64 * 1024;
const block_tokens = 256;
const prefix_blocks = prefix_tokens / block_tokens;
const agents = 16;

fn agentPrompt(gpa: Allocator, agent: u32, suffix: usize) ![]cp.radix.Token {
    const out = try gpa.alloc(cp.radix.Token, prefix_tokens + suffix);
    for (out[0..prefix_tokens], 0..) |*t, i| t.* = @intCast((i * 2654435761) % 151_936);
    for (out[prefix_tokens..], 0..) |*t, i| t.* = @intCast(200_000 + agent * 1000 + i);
    return out;
}

fn checkBits(r: *Rig, pages: []const PageId, tokens: []const cp.radix.Token) !void {
    var want: [page_bytes]u8 = undefined;
    for (pages[0..prefix_blocks], 0..) |p, i| {
        expected(&want, tokens, i, block_tokens);
        try std.testing.expectEqualSlices(u8, &want, r.store.page(p));
    }
}

test "sixteen agents on one 64K-token prefix hold one physical copy of it" {
    const gpa = std.testing.allocator;
    var r: Rig = undefined;
    try r.init(gpa, prefix_blocks + agents, block_tokens);
    defer r.deinit();
    var handles: [agents]cp.cow_fork.Handle = undefined;
    var prompts: [agents][]cp.radix.Token = undefined;
    for (&prompts, 0..) |*p, i| p.* = try agentPrompt(gpa, @intCast(i), 100);
    defer for (prompts) |p| gpa.free(p);

    for (0..agents) |i| {
        var a = try r.tree.attach(gpa, seqId(@intCast(i)), 0xabc, prompts[i]);
        defer a.deinit(gpa);
        try expectEqual(@as(?cp.radix.NodeId, null), a.wait_on);
        try expectEqual(@as(usize, prefix_tokens), a.covered_tokens);
        const kind: cp.radix.BlockKind = if (i == 0) .owned else .shared;
        try expectEqual(@as(usize, prefix_blocks), a.count(kind));
        var woken = try r.prefill(&a, prompts[i], seqId(@intCast(i)));
        woken.deinit(gpa);
        handles[i] = try r.open(&a);
        const tail = try r.table.appendPage(gpa, handles[i]);
        try expect(r.store.isZero(tail));
        @memset(r.store.page(tail), @intCast(i + 1));
    }

    try expectEqual(@as(u32, prefix_blocks + agents), r.pool.usedPages());
    try expectEqual(@as(usize, prefix_blocks), r.tree.liveNodes());
    const first = try r.table.pages(handles[0]);
    for (handles) |h| {
        const pages = try r.table.pages(h);
        try std.testing.expectEqualSlices(PageId, first[0..prefix_blocks], pages[0..prefix_blocks]);
        try checkBits(&r, pages, prompts[0]);
    }
    for (first[0..prefix_blocks]) |p| try expectEqual(@as(u32, 1 + agents), r.pool.refcount(p));
    try expectEqual(@as(u64, 0), r.store.copies);
}

test "agents arriving mid-prefill wait on the exact blocks and attach to the same pages after commit" {
    const gpa = std.testing.allocator;
    var r: Rig = undefined;
    try r.init(gpa, prefix_blocks, block_tokens);
    defer r.deinit();
    const prompt = try agentPrompt(gpa, 0, 0);
    defer gpa.free(prompt);

    var first = try r.tree.attach(gpa, seqId(0), 7, prompt);
    defer first.deinit(gpa);
    try expectEqual(@as(usize, prefix_blocks), first.count(.owned));
    const last = first.blocks()[prefix_blocks - 1].node;
    for (1..agents) |i| {
        var w = try r.tree.attach(gpa, seqId(@intCast(i)), 7, prompt);
        defer w.deinit(gpa);
        try expectEqual(@as(?cp.radix.NodeId, last), w.wait_on);
        try expectEqual(@as(usize, prefix_blocks), w.count(.awaiting));
        for (w.blocks(), first.blocks()) |x, y| try expectEqual(y.page, x.page);
    }
    try expectEqual(@as(usize, agents - 1), r.tree.waiterCount(last));
    try expectEqual(@as(u32, prefix_blocks), r.pool.usedPages());
    for (first.blocks()) |b| try expectEqual(@as(u32, 2), r.pool.refcount(b.page));

    try std.testing.expectError(error.NotOwner, r.tree.commit(last, seqId(3)));
    try std.testing.expectError(error.ParentNotCommitted, r.tree.commit(last, seqId(0)));
    var woken = try r.prefill(&first, prompt, seqId(0));
    defer woken.deinit(gpa);
    try expectEqual(@as(usize, agents - 1), woken.items.len);
    for (woken.items, 1..) |s, i| try expectEqual(seqId(@intCast(i)), s);
    try std.testing.expectError(error.NotPrefilling, r.tree.commit(last, seqId(0)));

    var handles: [agents]cp.cow_fork.Handle = undefined;
    handles[0] = try r.open(&first);
    for (woken.items) |s| {
        var a = try r.tree.attach(gpa, s, 7, prompt);
        defer a.deinit(gpa);
        try expectEqual(@as(usize, prefix_blocks), a.count(.shared));
        handles[@backingInt(s)] = try r.open(&a);
    }
    try expectEqual(@as(u32, prefix_blocks), r.pool.usedPages());
    const pages0 = try r.table.pages(handles[0]);
    for (handles) |h| try std.testing.expectEqualSlices(PageId, pages0, try r.table.pages(h));
    for (pages0) |p| try expectEqual(@as(u32, 1 + agents), r.pool.refcount(p));
    try checkBits(&r, pages0, prompt);
}

test "an aborted prefill fails closed: half-written pages are zeroed and a waiter is promoted" {
    const gpa = std.testing.allocator;
    var r: Rig = undefined;
    try r.init(gpa, prefix_blocks * 2, block_tokens);
    defer r.deinit();
    const prompt = try agentPrompt(gpa, 0, 0);
    defer gpa.free(prompt);
    const done = 100;

    var first = try r.tree.attach(gpa, seqId(0), 7, prompt);
    defer first.deinit(gpa);
    for (first.blocks()[0..done], 0..) |b, i| {
        try r.fill(b.page, prompt, i);
        var wake = try r.tree.commit(b.node, seqId(0));
        wake.deinit(gpa);
    }
    for (first.blocks()[done..]) |b| @memset(r.store.page(b.page), 0xee);
    for (1..agents) |i| {
        var w = try r.tree.attach(gpa, seqId(@intCast(i)), 7, prompt);
        defer w.deinit(gpa);
        try expectEqual(@as(usize, done), w.count(.shared));
        try expectEqual(@as(usize, prefix_blocks - done), w.count(.awaiting));
    }
    const failed = first.blocks()[done].node;
    try std.testing.expectError(error.NotOwner, r.tree.abort(gpa, failed, seqId(5)));
    var wake = try r.tree.abort(gpa, failed, seqId(0));
    defer wake.deinit(gpa);
    try expectEqual(@as(usize, agents - 1), wake.seqs.items.len);
    try expectEqual(@as(usize, done), r.tree.liveNodes());
    for (first.blocks()[done..]) |b| try expectEqual(@as(?cp.InflightState, null), r.tree.state(b.node));
    try std.testing.expectError(error.StaleNode, r.tree.commit(failed, seqId(0)));

    const zeroes_before = r.store.zeroes;
    releaseHeld(&r, &first);
    try expectEqual(zeroes_before + (prefix_blocks - done), r.store.zeroes);
    for (0..r.pool.capacity()) |i| {
        const p: PageId = @fromBackingInt(@intCast(@as(u32, @intCast(i))));
        if (!r.pool.info(p).live) try expect(r.store.isZero(p));
    }

    const promoted = wake.seqs.items[0];
    var p = try r.tree.attach(gpa, promoted, 7, prompt);
    defer p.deinit(gpa);
    try expectEqual(@as(usize, done), p.count(.shared));
    try expectEqual(@as(usize, prefix_blocks - done), p.count(.owned));
    var handles: [agents - 1]cp.cow_fork.Handle = undefined;
    for (wake.seqs.items[1..]) |s| {
        var w = try r.tree.attach(gpa, s, 7, prompt);
        defer w.deinit(gpa);
        try expectEqual(@as(?cp.radix.NodeId, p.blocks()[prefix_blocks - 1].node), w.wait_on);
    }
    var woken = try r.prefill(&p, prompt, promoted);
    defer woken.deinit(gpa);
    try std.testing.expectEqualSlices(SeqId, wake.seqs.items[1..], woken.items);
    handles[0] = try r.open(&p);
    for (woken.items, 1..) |s, i| {
        var a = try r.tree.attach(gpa, s, 7, prompt);
        defer a.deinit(gpa);
        try expectEqual(@as(usize, prefix_blocks), a.count(.shared));
        handles[i] = try r.open(&a);
    }
    try expectEqual(@as(u32, prefix_blocks), r.pool.usedPages());
    for (handles) |h| try checkBits(&r, try r.table.pages(h), prompt);
}

test "abort wakes mixed-depth waiters in subtree preorder and preserves each node's enqueue order" {
    var r: Rig = undefined;
    try r.init(std.testing.allocator, 3, 4);
    defer r.deinit();
    const tokens = [_]cp.radix.Token{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var owner = try r.tree.attach(r.gpa, seqId(0), 7, &tokens);
    defer owner.deinit(r.gpa);
    defer releaseHeld(&r, &owner);
    for ([_]struct { seq: u32, len: usize }{
        .{ .seq = 1, .len = 12 },
        .{ .seq = 2, .len = 4 },
        .{ .seq = 3, .len = 4 },
    }) |arrival| {
        var waiter = try r.tree.attach(r.gpa, seqId(arrival.seq), 7, tokens[0..arrival.len]);
        waiter.deinit(r.gpa);
    }
    var wake = try r.tree.abort(r.gpa, owner.blocks()[0].node, seqId(0));
    defer wake.deinit(r.gpa);
    try std.testing.expectEqualSlices(SeqId, &.{ seqId(2), seqId(3), seqId(1) }, wake.seqs.items);
    try expectEqual(@as(usize, 0), r.tree.liveNodes());
}

test "different models never share a block and a hash collision is never trusted" {
    const gpa = std.testing.allocator;
    var r: Rig = undefined;
    try r.init(gpa, 8, 4);
    defer r.deinit();
    const tokens = [_]cp.radix.Token{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var a = try r.tree.attach(gpa, seqId(1), 1, &tokens);
    defer a.deinit(gpa);
    var b = try r.tree.attach(gpa, seqId(2), 2, &tokens);
    defer b.deinit(gpa);
    try expectEqual(@as(usize, 2), b.count(.owned));
    try expectEqual(@as(u32, 4), r.pool.usedPages());

    const idx = a.blocks()[0].node.index;
    r.tree.nodes.items[idx].tokens[3] = 99;
    var c = try r.tree.attach(gpa, seqId(3), 1, &tokens);
    defer c.deinit(gpa);
    try expectEqual(@as(usize, 0), c.blocks().len);
    try expectEqual(@as(usize, 0), c.covered_tokens);
    r.tree.nodes.items[idx].tokens[3] = 4;

    var woken = try r.prefill(&a, &tokens, seqId(1));
    woken.deinit(gpa);
    const child = a.blocks()[1].node.index;
    r.tree.nodes.items[child].parent = null;
    var d = try r.tree.attach(gpa, seqId(4), 1, &tokens);
    defer d.deinit(gpa);
    try expectEqual(@as(usize, 1), d.blocks().len);
    try expectEqual(@as(usize, 1), d.count(.shared));
    r.tree.nodes.items[child].parent = idx;
    releaseHeld(&r, &d);
    releaseHeld(&r, &a);
    releaseHeld(&r, &b);
}
