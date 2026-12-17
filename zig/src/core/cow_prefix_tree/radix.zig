//! Prefix tree of fixed-size token blocks over shared physical KV pages, with in-flight prefill coalescing.

const std = @import("std");
const page_pool = @import("page_pool.zig");

const Allocator = std.mem.Allocator;
const PageId = page_pool.PageId;
const PagePool = page_pool.PagePool;

pub const Token = u32;
pub const SeqId = enum(u32) { _ };
pub const InflightState = enum { committed, prefilling, failed };

/// A node slot plus its reuse stamp, so a handle to a dropped node can never name its successor.
pub const NodeId = struct { index: u32, stamp: u32 };

/// The lookup key of one block: the model, the block before it and the block's own tokens.
pub const Key = struct {
    model_seal_hash: u64,
    parent_block_hash: u64,
    block_tokens_hash: u64,
};

pub const BlockKind = enum { shared, awaiting, owned };

pub const Block = struct { kind: BlockKind, node: NodeId, page: PageId };

/// The walk of one request; `deinit` frees the list but never drops page references.
pub const Attach = struct {
    buf: []Block,
    len: usize,
    /// Set when the walk stopped behind another sequence's prefill: then nothing is held or created.
    wait_on: ?NodeId,
    /// Tokens the blocks cover; the caller prefills the rest privately.
    covered_tokens: usize,

    pub fn deinit(a: *Attach, gpa: Allocator) void {
        gpa.free(a.buf);
        a.* = undefined;
    }

    /// One entry per covered full block, in token order: shared, then awaiting or owned.
    pub fn blocks(a: *const Attach) []const Block {
        return a.buf[0..a.len];
    }

    pub fn count(a: *const Attach, kind: BlockKind) usize {
        var n: usize = 0;
        for (a.blocks()) |b| n += @intFromBool(b.kind == kind);
        return n;
    }
};

/// Sequences to resume; after a commit or an abort each one calls `attach` again.
pub const Wake = struct {
    seqs: std.ArrayList(SeqId) = .empty,

    pub fn deinit(w: *Wake, gpa: Allocator) void {
        w.seqs.deinit(gpa);
        w.* = undefined;
    }
};

pub const NodeError = error{ StaleNode, NotOwner, NotPrefilling, ParentNotCommitted };

const root_parent_hash: u64 = 0x9e37_79b9_7f4a_7c15;
const tokens_seed: u64 = 0x5eed_0b10_c770_cafe;
const chain_seed: u64 = 0x5eed_c4a1_0000_0001;

const Node = struct {
    key: Key,
    block_hash: u64,
    parent: ?u32,
    first_child: ?u32,
    /// Sibling link while live, free-list link while dead.
    next_sibling: ?u32,
    page: PageId,
    tokens: []Token,
    state: InflightState,
    owner: SeqId,
    waiters: std.ArrayList(SeqId),
    last_use: u64,
    stamp: u32,
    live: bool,
};

/// Not thread-safe: one scheduler thread serializes every call.
pub const PrefixTree = struct {
    pool: *PagePool,
    block_tokens: u32,
    nodes: std.ArrayList(Node) = .empty,
    index: std.AutoHashMapUnmanaged(Key, u32) = .empty,
    free_head: ?u32 = null,
    free_count: u32 = 0,
    clock: u64 = 0,

    /// The tree keeps one cache reference on every node's page; attached sequences hold one each on top.
    pub fn init(pool: *PagePool, block_tokens: u32) PrefixTree {
        std.debug.assert(block_tokens > 0);
        return .{ .pool = pool, .block_tokens = block_tokens };
    }

    pub fn deinit(t: *PrefixTree, gpa: Allocator) void {
        for (t.nodes.items) |*n| if (n.live) {
            t.pool.release(n.page);
            gpa.free(n.tokens);
            n.waiters.deinit(gpa);
        };
        t.nodes.deinit(gpa);
        t.index.deinit(gpa);
        t.* = undefined;
    }

    pub fn liveNodes(t: *const PrefixTree) usize {
        return t.nodes.items.len - t.free_count;
    }

    pub fn state(t: *const PrefixTree, id: NodeId) ?InflightState {
        const n = t.lookup(id) orelse return null;
        return n.state;
    }

    pub fn pageOf(t: *const PrefixTree, id: NodeId) ?PageId {
        const n = t.lookup(id) orelse return null;
        return n.page;
    }

    pub fn waiterCount(t: *const PrefixTree, id: NodeId) usize {
        const n = t.lookup(id) orelse return 0;
        return n.waiters.items.len;
    }

    pub fn keyOf(model_seal_hash: u64, parent_block_hash: u64, block: []const Token) Key {
        return .{
            .model_seal_hash = model_seal_hash,
            .parent_block_hash = parent_block_hash,
            .block_tokens_hash = std.hash.Wyhash.hash(tokens_seed, std.mem.sliceAsBytes(block)),
        };
    }

    pub fn chainHash(key: Key) u64 {
        const words = [3]u64{ key.model_seal_hash, key.parent_block_hash, key.block_tokens_hash };
        return std.hash.Wyhash.hash(chain_seed, std.mem.sliceAsBytes(&words));
    }

    /// Shares committed blocks, waits behind an in-flight prefill, or claims the missing blocks to prefill.
    pub fn attach(t: *PrefixTree, gpa: Allocator, seq: SeqId, model_seal: u64, tokens: []const Token) !Attach {
        const bt: usize = t.block_tokens;
        const total = tokens.len / bt;
        const blocks = try gpa.alloc(Block, total);
        errdefer gpa.free(blocks);
        t.clock += 1;

        var parent: ?u32 = null;
        var parent_hash = root_parent_hash;
        var matched: usize = 0;
        var wait_on: ?u32 = null;
        var collided = false;
        while (matched < total) {
            const block = tokens[matched * bt ..][0..bt];
            const key = keyOf(model_seal, parent_hash, block);
            const idx = t.index.get(key) orelse break;
            const n = &t.nodes.items[idx];
            if (n.parent != parent or !std.mem.eql(Token, n.tokens, block)) {
                collided = true;
                break;
            }
            std.debug.assert(n.state != .failed);
            if (n.state == .prefilling) wait_on = idx;
            const kind: BlockKind = if (wait_on == null) .shared else .awaiting;
            blocks[matched] = .{ .kind = kind, .node = t.idOf(idx), .page = n.page };
            parent = idx;
            parent_hash = n.block_hash;
            matched += 1;
        }

        if (wait_on) |w| {
            try t.nodes.items[w].waiters.append(gpa, seq);
            for (blocks[0..matched]) |b| t.nodes.items[b.node.index].last_use = t.clock;
            return .{ .buf = blocks, .len = matched, .wait_on = t.idOf(w), .covered_tokens = matched * bt };
        }

        for (blocks[0..matched]) |b| if (!t.pool.canRetain(b.page)) return error.RefcountOverflow;
        const fresh = if (collided) 0 else total - matched;
        try t.reserveNodes(gpa, fresh);
        try t.index.ensureUnusedCapacity(gpa, @intCast(fresh));
        const copies = try gpa.alloc([]Token, fresh);
        defer gpa.free(copies);
        var copied: usize = 0;
        errdefer for (copies[0..copied]) |c| gpa.free(c);
        while (copied < fresh) : (copied += 1) {
            copies[copied] = try gpa.dupe(Token, tokens[(matched + copied) * bt ..][0..bt]);
        }
        const pages = try gpa.alloc(PageId, fresh);
        defer gpa.free(pages);
        var acquired: usize = 0;
        errdefer for (pages[0..acquired]) |p| t.pool.release(p);
        while (acquired < fresh) : (acquired += 1) pages[acquired] = try t.pool.acquire();

        for (blocks[0..matched]) |b| {
            t.pool.retain(b.page) catch unreachable;
            t.nodes.items[b.node.index].last_use = t.clock;
        }
        var created: usize = 0;
        for (pages, copies) |page, block| {
            const key = keyOf(model_seal, parent_hash, block);
            if (t.index.contains(key)) {
                for (pages[created..], copies[created..]) |p, c| {
                    t.pool.release(p);
                    gpa.free(c);
                }
                break;
            }
            t.pool.retain(page) catch unreachable;
            const idx = t.insertAssumeCapacity(.{
                .key = key,
                .block_hash = chainHash(key),
                .parent = parent,
                .first_child = null,
                .next_sibling = null,
                .page = page,
                .tokens = block,
                .state = .prefilling,
                .owner = seq,
                .waiters = .empty,
                .last_use = t.clock,
                .stamp = 0,
                .live = true,
            });
            blocks[matched + created] = .{ .kind = .owned, .node = t.idOf(idx), .page = page };
            created += 1;
            parent = idx;
            parent_hash = t.nodes.items[idx].block_hash;
        }
        const covered = matched + created;
        return .{ .buf = blocks, .len = covered, .wait_on = null, .covered_tokens = covered * bt };
    }

    /// The owner finished writing this block's KV: later walks share it, and its waiters resume.
    pub fn commit(t: *PrefixTree, id: NodeId, seq: SeqId) NodeError!Wake {
        const n = try t.ownedPrefill(id, seq);
        if (n.parent) |p| if (t.nodes.items[p].state != .committed) return error.ParentNotCommitted;
        n.state = .committed;
        const wake: Wake = .{ .seqs = n.waiters };
        n.waiters = .empty;
        return wake;
    }

    /// Fails closed; wake order is subtree preorder, with enqueue order preserved within each node.
    pub fn abort(t: *PrefixTree, gpa: Allocator, id: NodeId, seq: SeqId) (NodeError || Allocator.Error)!Wake {
        const n = try t.ownedPrefill(id, seq);
        var waiting: usize = 0;
        var it = t.subtree(id.index);
        while (it.next()) |i| waiting += t.nodes.items[i].waiters.items.len;
        var wake: Wake = .{};
        try wake.seqs.ensureTotalCapacity(gpa, waiting);

        it = t.subtree(id.index);
        while (it.next()) |i| {
            const d = &t.nodes.items[i];
            std.debug.assert(d.state == .prefilling);
            d.state = .failed;
            wake.seqs.appendSliceAssumeCapacity(d.waiters.items);
        }
        t.unlinkChild(n.parent, id.index);
        for (t.nodes.items, 0..) |*d, i| if (d.live and d.state == .failed) t.drop(gpa, @intCast(i));
        return wake;
    }

    /// Drops least recently used committed leaves that only the tree holds and no snapshot pins.
    pub fn evict(t: *PrefixTree, gpa: Allocator, max_pages: usize) usize {
        var evicted: usize = 0;
        while (evicted < max_pages) : (evicted += 1) {
            var best: ?u32 = null;
            for (t.nodes.items, 0..) |n, i| {
                if (!n.live or n.state != .committed or n.first_child != null) continue;
                const m = t.pool.info(n.page);
                if (m.refcount != 1 or m.pinned_snapshots != 0) continue;
                if (best == null or n.last_use < t.nodes.items[best.?].last_use) best = @intCast(i);
            }
            const victim = best orelse break;
            t.unlinkChild(t.nodes.items[victim].parent, victim);
            t.drop(gpa, victim);
        }
        return evicted;
    }

    fn ownedPrefill(t: *PrefixTree, id: NodeId, seq: SeqId) NodeError!*Node {
        const n = t.lookupMut(id) orelse return error.StaleNode;
        if (n.state != .prefilling) return error.NotPrefilling;
        if (n.owner != seq) return error.NotOwner;
        return n;
    }

    fn lookup(t: *const PrefixTree, id: NodeId) ?*const Node {
        if (id.index >= t.nodes.items.len) return null;
        const n = &t.nodes.items[id.index];
        return if (n.live and n.stamp == id.stamp) n else null;
    }

    fn lookupMut(t: *PrefixTree, id: NodeId) ?*Node {
        if (id.index >= t.nodes.items.len) return null;
        const n = &t.nodes.items[id.index];
        return if (n.live and n.stamp == id.stamp) n else null;
    }

    fn idOf(t: *const PrefixTree, idx: u32) NodeId {
        return .{ .index = idx, .stamp = t.nodes.items[idx].stamp };
    }

    fn reserveNodes(t: *PrefixTree, gpa: Allocator, n: usize) Allocator.Error!void {
        if (n > t.free_count) try t.nodes.ensureUnusedCapacity(gpa, n - t.free_count);
    }

    fn insertAssumeCapacity(t: *PrefixTree, node: Node) u32 {
        var fresh = node;
        const idx: u32 = if (t.free_head) |h| blk: {
            const old = &t.nodes.items[h];
            t.free_head = old.next_sibling;
            t.free_count -= 1;
            fresh.stamp = old.stamp +% 1;
            old.* = fresh;
            break :blk h;
        } else blk: {
            t.nodes.appendAssumeCapacity(fresh);
            break :blk @intCast(t.nodes.items.len - 1);
        };
        t.index.putAssumeCapacityNoClobber(node.key, idx);
        if (node.parent) |p| {
            const pn = &t.nodes.items[p];
            t.nodes.items[idx].next_sibling = pn.first_child;
            pn.first_child = idx;
        }
        return idx;
    }

    fn unlinkChild(t: *PrefixTree, parent: ?u32, child: u32) void {
        const p = parent orelse return;
        var link = &t.nodes.items[p].first_child;
        while (link.*) |c| : (link = &t.nodes.items[c].next_sibling) {
            if (c == child) {
                link.* = t.nodes.items[c].next_sibling;
                return;
            }
        }
        unreachable;
    }

    /// Releases the tree's page reference, which reclaims (and zeroes) the page once nobody else holds it.
    fn drop(t: *PrefixTree, gpa: Allocator, idx: u32) void {
        const n = &t.nodes.items[idx];
        std.debug.assert(t.index.remove(n.key));
        t.pool.release(n.page);
        gpa.free(n.tokens);
        n.waiters.deinit(gpa);
        n.live = false;
        n.first_child = null;
        n.next_sibling = t.free_head;
        t.free_head = idx;
        t.free_count += 1;
    }

    const Subtree = struct {
        t: *const PrefixTree,
        top: u32,
        next_idx: ?u32,

        fn next(s: *Subtree) ?u32 {
            const cur = s.next_idx orelse return null;
            const nodes = s.t.nodes.items;
            if (nodes[cur].first_child) |c| {
                s.next_idx = c;
                return cur;
            }
            var up = cur;
            while (up != s.top) : (up = nodes[up].parent.?) {
                if (nodes[up].next_sibling) |sib| {
                    s.next_idx = sib;
                    return cur;
                }
            }
            s.next_idx = null;
            return cur;
        }
    };

    fn subtree(t: *const PrefixTree, top: u32) Subtree {
        return .{ .t = t, .top = top, .next_idx = top };
    }
};
