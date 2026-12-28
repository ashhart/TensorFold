const std = @import("std");
const block_hash = @import("block_hash.zig");

pub const PageId = u32;
pub const NO_PAGE: PageId = std.math.maxInt(PageId);

pub const PageState = enum(u8) { free, pinned, evictable };

pub const PoolConfig = struct { total_pages: u32, block_size: u32, model_digest: []const u8 };

pub const TreeError = error{
    InvalidPoolSize,
    InvalidBlockSize,
    PoolStorageOverflow,
    EmptyModelDigest,
    EmptyTenantId,
    InvalidBlockLength,
    DuplicateSequenceId,
    UnknownSequence,
    SequenceNotEmpty,
    EmptySequence,
    UncommittedSplitBlock,
    NotASplitBlock,
    SharedSplitBlock,
    OutputBufferTooSmall,
    OutOfPages,
    HashCollision,
    OutOfMemory,
};

pub const PrefixMatch = struct {
    matched_blocks: usize,
    matched_tokens: usize,
    last_digest: ?block_hash.BlockDigest,
};

pub const CommitResult = struct {
    page_id: PageId,
    deduplicated: bool,
    digest: block_hash.BlockDigest,
};

pub const CowSplitResult = struct {
    page_id: PageId,
    copy_from_page_id: ?PageId,
    copied: bool,
};

pub const PoolStats = struct {
    total_pages: u32,
    pinned_pages: u32,
    evictable_pages: u32,
    free_pages: u32,
    active_sequences: usize,
    indexed_blocks: usize,
    total_evictions: u64,
    total_cow_copies: u64,
    total_dedup_hits: u64,
};

const PageMeta = struct {
    state: PageState = .free,
    in_tree: bool = false,
    refcount: u32 = 0,
    child_count: u32 = 0,
    parent_page: PageId = NO_PAGE,
    lru_prev: PageId = NO_PAGE,
    lru_next: PageId = NO_PAGE,
    digest: block_hash.BlockDigest = @splat(0),
    tenant_digest: block_hash.BlockDigest = @splat(0),
};

const Sequence = struct {
    tenant_id: []u8,
    tenant_digest: block_hash.BlockDigest,
    blocks: std.ArrayList(PageId) = .empty,

    fn deinit(self: *Sequence, allocator: std.mem.Allocator) void {
        allocator.free(self.tenant_id);
        self.blocks.deinit(allocator);
    }
};

pub const PrefixTreeCow = struct {
    allocator: std.mem.Allocator,
    total_pages: u32,
    block_size: u32,
    model_digest: []u8,
    pages: []PageMeta,
    token_storage: []u32,
    free_stack: []PageId,
    free_len: u32,
    pinned_count: u32 = 0,
    evictable_count: u32 = 0,
    lru_head: PageId = NO_PAGE,
    lru_tail: PageId = NO_PAGE,
    block_index: std.AutoHashMapUnmanaged(block_hash.BlockDigest, PageId) = .empty,
    sequences: std.AutoHashMapUnmanaged(u64, Sequence) = .empty,
    total_evictions: u64 = 0,
    total_cow_copies: u64 = 0,
    total_dedup_hits: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, config: PoolConfig) TreeError!PrefixTreeCow {
        if (config.total_pages == 0 or config.total_pages == NO_PAGE) return error.InvalidPoolSize;
        if (config.block_size == 0) return error.InvalidBlockSize;
        if (config.model_digest.len == 0) return error.EmptyModelDigest;
        const token_slots = std.math.mul(usize, @as(usize, config.total_pages), @as(usize, config.block_size)) catch
            return error.PoolStorageOverflow;

        const model_copy = try allocator.dupe(u8, config.model_digest);
        errdefer allocator.free(model_copy);
        const pages = try allocator.alloc(PageMeta, @as(usize, config.total_pages));
        errdefer allocator.free(pages);
        const token_storage = try allocator.alloc(u32, token_slots);
        errdefer allocator.free(token_storage);
        @memset(token_storage, 0);
        const free_stack = try allocator.alloc(PageId, @as(usize, config.total_pages));
        errdefer allocator.free(free_stack);

        for (0..@as(usize, config.total_pages)) |i| {
            const pid: PageId = @intCast(config.total_pages - 1 - @as(u32, @intCast(i)));
            free_stack[i] = pid;
            pages[pid] = .{ .state = .free, .lru_prev = @intCast(i) };
        }
        return .{
            .allocator = allocator,
            .total_pages = config.total_pages,
            .block_size = config.block_size,
            .model_digest = model_copy,
            .pages = pages,
            .token_storage = token_storage,
            .free_stack = free_stack,
            .free_len = config.total_pages,
        };
    }

    pub fn deinit(self: *PrefixTreeCow) void {
        var it = self.sequences.valueIterator();
        while (it.next()) |seq| seq.deinit(self.allocator);
        self.sequences.deinit(self.allocator);
        self.block_index.deinit(self.allocator);
        self.allocator.free(self.free_stack);
        self.allocator.free(self.token_storage);
        self.allocator.free(self.pages);
        self.allocator.free(self.model_digest);
        self.* = undefined;
    }

    pub fn stats(self: PrefixTreeCow) PoolStats {
        return .{
            .total_pages = self.total_pages,
            .pinned_pages = self.pinned_count,
            .evictable_pages = self.evictable_count,
            .free_pages = self.free_len,
            .active_sequences = self.sequences.count(),
            .indexed_blocks = self.block_index.count(),
            .total_evictions = self.total_evictions,
            .total_cow_copies = self.total_cow_copies,
            .total_dedup_hits = self.total_dedup_hits,
        };
    }

    pub fn pageTokens(self: *const PrefixTreeCow, page_id: PageId) []const u32 {
        const start = @as(usize, page_id) * @as(usize, self.block_size);
        return self.token_storage[start .. start + @as(usize, self.block_size)];
    }

    fn pageTokensMut(self: *PrefixTreeCow, page_id: PageId) []u32 {
        const start = @as(usize, page_id) * @as(usize, self.block_size);
        return self.token_storage[start .. start + @as(usize, self.block_size)];
    }

    pub fn pageRefcount(self: *const PrefixTreeCow, page_id: PageId) ?u32 {
        return if (page_id < self.total_pages) self.pages[@as(usize, page_id)].refcount else null;
    }

    pub fn pageState(self: *const PrefixTreeCow, page_id: PageId) ?PageState {
        return if (page_id < self.total_pages) self.pages[@as(usize, page_id)].state else null;
    }

    pub fn sequencePages(self: *const PrefixTreeCow, seq_id: u64) ?[]const PageId {
        const seq = self.sequences.getPtr(seq_id) orelse return null;
        return seq.blocks.items;
    }

    pub fn createSequence(self: *PrefixTreeCow, seq_id: u64, tenant_id: []const u8) TreeError!void {
        if (tenant_id.len == 0) return error.EmptyTenantId;
        if (self.sequences.contains(seq_id)) return error.DuplicateSequenceId;
        const tenant_digest = block_hash.hashTenantScope(tenant_id, self.model_digest) catch return error.EmptyTenantId;
        try self.sequences.ensureUnusedCapacity(self.allocator, 1);
        const owned_tenant = try self.allocator.dupe(u8, tenant_id);
        self.sequences.putAssumeCapacityNoClobber(seq_id, .{
            .tenant_id = owned_tenant,
            .tenant_digest = tenant_digest,
        });
    }

    fn lookupVerifiedBlock(
        self: *const PrefixTreeCow,
        digest: block_hash.BlockDigest,
        parent_page: PageId,
        tenant_digest: *const block_hash.BlockDigest,
        block_tokens: []const u32,
    ) TreeError!?PageId {
        const pid = self.block_index.get(digest) orelse return null;
        const m = self.pages[@as(usize, pid)];
        if (!m.in_tree or m.parent_page != parent_page or
            !std.mem.eql(u8, &m.tenant_digest, tenant_digest) or
            !std.mem.eql(u32, self.pageTokens(pid), block_tokens))
        {
            return error.HashCollision;
        }
        return pid;
    }

    fn walkPrefix(
        self: *const PrefixTreeCow,
        tenant_id: []const u8,
        tenant_digest: *const block_hash.BlockDigest,
        tokens: []const u32,
        out_pages: ?[]PageId,
    ) TreeError!PrefixMatch {
        const bsize = @as(usize, self.block_size);
        var parent_digest: ?block_hash.BlockDigest = null;
        var prev_page: PageId = NO_PAGE;
        var matched: usize = 0;

        for (0..tokens.len / bsize) |blk| {
            const slice = tokens[blk * bsize .. (blk + 1) * bsize];
            const digest = block_hash.computeBlockDigest(
                parent_digest,
                tenant_id,
                self.model_digest,
                self.block_size,
                slice,
            ) catch unreachable;
            const pid = (self.lookupVerifiedBlock(digest, prev_page, tenant_digest, slice) catch break) orelse break;
            if (out_pages) |buf| {
                if (matched >= buf.len) return error.OutputBufferTooSmall;
                buf[matched] = pid;
            }
            matched += 1;
            prev_page = pid;
            parent_digest = digest;
        }
        return .{ .matched_blocks = matched, .matched_tokens = matched * bsize, .last_digest = parent_digest };
    }

    /// Walks the prefix tree for `tenant_id`, verifying exact block tokens and returning matched page IDs.
    pub fn matchPrefix(
        self: *const PrefixTreeCow,
        tenant_id: []const u8,
        tokens: []const u32,
        out_pages: []PageId,
    ) TreeError!PrefixMatch {
        if (tenant_id.len == 0) return error.EmptyTenantId;
        const td = block_hash.hashTenantScope(tenant_id, self.model_digest) catch return error.EmptyTenantId;
        return self.walkPrefix(tenant_id, &td, tokens, out_pages);
    }

    /// Atomically matches and pins the longest cached prefix for an empty sequence.
    pub fn attachPrefix(self: *PrefixTreeCow, seq_id: u64, tokens: []const u32) TreeError!PrefixMatch {
        const seq = self.sequences.getPtr(seq_id) orelse return error.UnknownSequence;
        if (seq.blocks.items.len != 0) return error.SequenceNotEmpty;
        const match = try self.walkPrefix(seq.tenant_id, &seq.tenant_digest, tokens, null);
        if (match.matched_blocks == 0) return match;

        try seq.blocks.ensureUnusedCapacity(self.allocator, match.matched_blocks);
        const bsize = @as(usize, self.block_size);
        var parent_digest: ?block_hash.BlockDigest = null;
        for (0..match.matched_blocks) |blk| {
            const slice = tokens[blk * bsize .. (blk + 1) * bsize];
            const digest = block_hash.computeBlockDigest(
                parent_digest,
                seq.tenant_id,
                self.model_digest,
                self.block_size,
                slice,
            ) catch unreachable;
            const pid = self.block_index.get(digest).?;
            self.incrementRef(pid);
            seq.blocks.appendAssumeCapacity(pid);
            parent_digest = digest;
        }
        return match;
    }

    /// Atomically forks a sequence by incrementing refcounts on every held page.
    pub fn forkSequence(self: *PrefixTreeCow, src_seq_id: u64, dst_seq_id: u64) TreeError!void {
        if (self.sequences.contains(dst_seq_id)) return error.DuplicateSequenceId;
        const src = self.sequences.getPtr(src_seq_id) orelse return error.UnknownSequence;
        const block_count = src.blocks.items.len;

        try self.sequences.ensureUnusedCapacity(self.allocator, 1);
        const src_after = self.sequences.getPtr(src_seq_id).?;
        const owned_tenant = try self.allocator.dupe(u8, src_after.tenant_id);
        errdefer self.allocator.free(owned_tenant);
        var dst_blocks: std.ArrayList(PageId) = .empty;
        errdefer dst_blocks.deinit(self.allocator);
        try dst_blocks.ensureTotalCapacity(self.allocator, block_count);
        dst_blocks.appendSliceAssumeCapacity(src_after.blocks.items);

        for (dst_blocks.items) |pid| self.incrementRef(pid);
        self.sequences.putAssumeCapacityNoClobber(dst_seq_id, .{
            .tenant_id = owned_tenant,
            .tenant_digest = src_after.tenant_digest,
            .blocks = dst_blocks,
        });
    }

    fn resolveParentDigest(self: *const PrefixTreeCow, blocks: []const PageId) TreeError!struct {
        parent_page: PageId,
        parent_digest: ?block_hash.BlockDigest,
    } {
        if (blocks.len == 0) return .{ .parent_page = NO_PAGE, .parent_digest = null };
        const parent_page = blocks[blocks.len - 1];
        if (!self.pages[@as(usize, parent_page)].in_tree) return error.UncommittedSplitBlock;
        return .{ .parent_page = parent_page, .parent_digest = self.pages[@as(usize, parent_page)].digest };
    }

    /// Commits a full block onto `seq_id`, deduplicating against existing tenant-scoped tree nodes.
    pub fn commitBlock(self: *PrefixTreeCow, seq_id: u64, block_tokens: []const u32) TreeError!CommitResult {
        if (block_tokens.len != @as(usize, self.block_size)) return error.InvalidBlockLength;
        const seq = self.sequences.getPtr(seq_id) orelse return error.UnknownSequence;
        const parent = try self.resolveParentDigest(seq.blocks.items);
        const digest = block_hash.computeBlockDigest(
            parent.parent_digest,
            seq.tenant_id,
            self.model_digest,
            self.block_size,
            block_tokens,
        ) catch unreachable;

        if (try self.lookupVerifiedBlock(digest, parent.parent_page, &seq.tenant_digest, block_tokens)) |existing| {
            try seq.blocks.ensureUnusedCapacity(self.allocator, 1);
            self.incrementRef(existing);
            seq.blocks.appendAssumeCapacity(existing);
            self.total_dedup_hits += 1;
            return .{ .page_id = existing, .deduplicated = true, .digest = digest };
        }

        try seq.blocks.ensureUnusedCapacity(self.allocator, 1);
        try self.block_index.ensureUnusedCapacity(self.allocator, 1);
        const new_page = try self.acquirePage();
        @memcpy(self.pageTokensMut(new_page), block_tokens);
        self.pages[@as(usize, new_page)] = .{
            .state = .pinned,
            .in_tree = true,
            .refcount = 1,
            .parent_page = parent.parent_page,
            .digest = digest,
            .tenant_digest = seq.tenant_digest,
        };
        self.pinned_count += 1;
        if (parent.parent_page != NO_PAGE) self.pages[@as(usize, parent.parent_page)].child_count += 1;
        self.block_index.putAssumeCapacityNoClobber(digest, new_page);
        seq.blocks.appendAssumeCapacity(new_page);
        return .{ .page_id = new_page, .deduplicated = false, .digest = digest };
    }

    /// Allocates an exclusive writable CoW copy of `seq_id`'s last block when shared or indexed.
    pub fn cowSplitLastBlock(self: *PrefixTreeCow, seq_id: u64) TreeError!CowSplitResult {
        const seq = self.sequences.getPtr(seq_id) orelse return error.UnknownSequence;
        if (seq.blocks.items.len == 0) return error.EmptySequence;

        const last_idx = seq.blocks.items.len - 1;
        const old_page = seq.blocks.items[last_idx];
        const old_meta = self.pages[@as(usize, old_page)];
        if (old_meta.refcount == 1 and !old_meta.in_tree) {
            return .{ .page_id = old_page, .copy_from_page_id = null, .copied = false };
        }

        const new_page = try self.acquirePage();
        @memcpy(self.pageTokensMut(new_page), self.pageTokens(old_page));
        self.pages[@as(usize, new_page)] = .{
            .state = .pinned,
            .in_tree = false,
            .refcount = 1,
            .tenant_digest = seq.tenant_digest,
        };
        self.pinned_count += 1;
        self.total_cow_copies += 1;
        seq.blocks.items[last_idx] = new_page;
        self.decrementRef(old_page);
        return .{ .page_id = new_page, .copy_from_page_id = old_page, .copied = true };
    }

    /// Seals an exclusively owned private split block into the prefix tree with new token contents.
    pub fn commitSplitBlock(self: *PrefixTreeCow, seq_id: u64, block_tokens: []const u32) TreeError!CommitResult {
        if (block_tokens.len != @as(usize, self.block_size)) return error.InvalidBlockLength;
        const seq = self.sequences.getPtr(seq_id) orelse return error.UnknownSequence;
        if (seq.blocks.items.len == 0) return error.EmptySequence;

        const last_idx = seq.blocks.items.len - 1;
        const split_page = seq.blocks.items[last_idx];
        if (self.pages[@as(usize, split_page)].in_tree) return error.NotASplitBlock;
        if (self.pages[@as(usize, split_page)].refcount != 1) return error.SharedSplitBlock;

        const parent = try self.resolveParentDigest(seq.blocks.items[0..last_idx]);
        const digest = block_hash.computeBlockDigest(
            parent.parent_digest,
            seq.tenant_id,
            self.model_digest,
            self.block_size,
            block_tokens,
        ) catch unreachable;

        if (try self.lookupVerifiedBlock(digest, parent.parent_page, &seq.tenant_digest, block_tokens)) |existing| {
            self.incrementRef(existing);
            seq.blocks.items[last_idx] = existing;
            self.decrementRef(split_page);
            self.total_dedup_hits += 1;
            return .{ .page_id = existing, .deduplicated = true, .digest = digest };
        }

        try self.block_index.ensureUnusedCapacity(self.allocator, 1);
        @memcpy(self.pageTokensMut(split_page), block_tokens);
        self.pages[@as(usize, split_page)].in_tree = true;
        self.pages[@as(usize, split_page)].parent_page = parent.parent_page;
        self.pages[@as(usize, split_page)].digest = digest;
        if (parent.parent_page != NO_PAGE) self.pages[@as(usize, parent.parent_page)].child_count += 1;
        self.block_index.putAssumeCapacityNoClobber(digest, split_page);
        return .{ .page_id = split_page, .deduplicated = false, .digest = digest };
    }

    /// Releases all pages held by `seq_id`, returning unreferenced leaves to the LRU pool.
    pub fn releaseSequence(self: *PrefixTreeCow, seq_id: u64) TreeError!void {
        var removed = self.sequences.fetchRemove(seq_id) orelse return error.UnknownSequence;
        defer removed.value.deinit(self.allocator);
        var idx = removed.value.blocks.items.len;
        while (idx > 0) {
            idx -= 1;
            self.decrementRef(removed.value.blocks.items[idx]);
        }
    }

    /// Evicts up to `max_count` unreferenced leaf pages in LRU order, never evicting pinned or parent nodes.
    pub fn evictLru(self: *PrefixTreeCow, max_count: u32) u32 {
        var evicted: u32 = 0;
        while (evicted < max_count and self.lru_head != NO_PAGE) : (evicted += 1) {
            self.evictLeafPage(self.lru_head);
        }
        return evicted;
    }

    fn acquirePage(self: *PrefixTreeCow) TreeError!PageId {
        if (self.free_len == 0) {
            if (self.lru_head == NO_PAGE) return error.OutOfPages;
            self.evictLeafPage(self.lru_head);
        }
        self.free_len -= 1;
        const pid = self.free_stack[@as(usize, self.free_len)];
        self.pages[@as(usize, pid)].lru_prev = NO_PAGE;
        return pid;
    }

    fn pushFree(self: *PrefixTreeCow, page_id: PageId) void {
        const slot = self.free_len;
        self.free_stack[@as(usize, slot)] = page_id;
        self.free_len += 1;
        self.pages[@as(usize, page_id)] = .{ .state = .free, .lru_prev = slot };
    }

    fn lruPushBack(self: *PrefixTreeCow, page_id: PageId) void {
        var m = &self.pages[@as(usize, page_id)];
        m.lru_prev = self.lru_tail;
        m.lru_next = NO_PAGE;
        if (self.lru_tail != NO_PAGE) self.pages[@as(usize, self.lru_tail)].lru_next = page_id else self.lru_head = page_id;
        self.lru_tail = page_id;
    }

    fn lruRemove(self: *PrefixTreeCow, page_id: PageId) void {
        const m = &self.pages[@as(usize, page_id)];
        if (m.lru_prev != NO_PAGE) self.pages[@as(usize, m.lru_prev)].lru_next = m.lru_next else self.lru_head = m.lru_next;
        if (m.lru_next != NO_PAGE) self.pages[@as(usize, m.lru_next)].lru_prev = m.lru_prev else self.lru_tail = m.lru_prev;
        m.lru_prev = NO_PAGE;
        m.lru_next = NO_PAGE;
    }

    fn incrementRef(self: *PrefixTreeCow, page_id: PageId) void {
        const m = &self.pages[@as(usize, page_id)];
        if (m.state == .evictable) {
            self.lruRemove(page_id);
            self.evictable_count -= 1;
            self.pinned_count += 1;
            m.state = .pinned;
        }
        m.refcount += 1;
    }

    fn decrementRef(self: *PrefixTreeCow, page_id: PageId) void {
        const m = &self.pages[@as(usize, page_id)];
        std.debug.assert(m.refcount > 0);
        m.refcount -= 1;
        if (m.refcount > 0) return;
        if (!m.in_tree) {
            self.pinned_count -= 1;
            self.pushFree(page_id);
        } else if (m.child_count == 0) {
            self.pinned_count -= 1;
            self.evictable_count += 1;
            m.state = .evictable;
            self.lruPushBack(page_id);
        }
    }

    fn evictLeafPage(self: *PrefixTreeCow, victim: PageId) void {
        const m = self.pages[@as(usize, victim)];
        std.debug.assert(m.state == .evictable and m.in_tree and m.refcount == 0 and m.child_count == 0);
        self.lruRemove(victim);
        self.evictable_count -= 1;
        std.debug.assert(self.block_index.remove(m.digest));
        self.pushFree(victim);
        self.total_evictions += 1;
        if (m.parent_page != NO_PAGE) {
            const p = &self.pages[@as(usize, m.parent_page)];
            std.debug.assert(p.child_count > 0);
            p.child_count -= 1;
            if (p.child_count == 0 and p.refcount == 0) {
                self.pinned_count -= 1;
                self.evictable_count += 1;
                p.state = .evictable;
                self.lruPushBack(m.parent_page);
            }
        }
    }

    /// Verifies exact conservation, refcount/child_count integrity, LRU leaf invariants, and parent links.
    pub fn verifyInvariants(self: *const PrefixTreeCow) bool {
        if (self.pinned_count + self.evictable_count + self.free_len != self.total_pages) return false;
        for (self.free_stack[0..@as(usize, self.free_len)], 0..) |pid, slot| {
            if (pid >= self.total_pages) return false;
            const m = self.pages[@as(usize, pid)];
            if (m.state != .free or m.in_tree or m.refcount != 0 or m.child_count != 0) return false;
            if (m.parent_page != NO_PAGE or m.lru_prev != @as(PageId, @intCast(slot))) return false;
        }
        var lru_walked: u32 = 0;
        var prev: PageId = NO_PAGE;
        var cur = self.lru_head;
        while (cur != NO_PAGE) : (lru_walked += 1) {
            if (cur >= self.total_pages or lru_walked >= self.total_pages) return false;
            const m = self.pages[@as(usize, cur)];
            if (m.state != .evictable or !m.in_tree or m.refcount != 0 or m.child_count != 0) return false;
            if (m.lru_prev != prev or self.block_index.get(m.digest) != cur) return false;
            prev = cur;
            cur = m.lru_next;
        }
        if (lru_walked != self.evictable_count or prev != self.lru_tail) return false;

        var counts = [3]u32{ 0, 0, 0 };
        var in_tree_count: usize = 0;
        for (self.pages, 0..) |m, pid_u| {
            const pid: PageId = @intCast(pid_u);
            counts[@backingInt(m.state)] += 1;
            if (m.state == .free and (m.in_tree or m.refcount != 0 or m.child_count != 0)) return false;
            if (m.state == .evictable and (!m.in_tree or m.refcount != 0 or m.child_count != 0)) return false;
            if (m.state == .pinned and (m.refcount == 0 and m.child_count == 0)) return false;
            if (m.state == .pinned and !m.in_tree and (m.child_count != 0 or m.parent_page != NO_PAGE)) return false;
            if (m.in_tree) {
                in_tree_count += 1;
                if (self.block_index.get(m.digest) != pid) return false;
                if (m.parent_page != NO_PAGE) {
                    if (m.parent_page >= self.total_pages) return false;
                    const pm = self.pages[@as(usize, m.parent_page)];
                    if (!pm.in_tree or pm.state != .pinned or pm.child_count == 0) return false;
                }
            }
            var kids: u32 = 0;
            for (self.pages) |o| {
                if (o.in_tree and o.parent_page == pid) kids += 1;
            }
            if (kids != m.child_count) return false;
            var refs: u32 = 0;
            var it = self.sequences.valueIterator();
            while (it.next()) |seq| {
                for (seq.blocks.items) |h| {
                    if (h == pid) refs += 1;
                }
            }
            if (refs != m.refcount) return false;
        }
        if (counts[0] != self.free_len or counts[1] != self.pinned_count or
            counts[2] != self.evictable_count or in_tree_count != self.block_index.count()) return false;
        var seq_it = self.sequences.valueIterator();
        while (seq_it.next()) |seq| {
            for (seq.blocks.items, 0..) |pid, i| {
                if (pid >= self.total_pages) return false;
                const m = self.pages[@as(usize, pid)];
                if (m.state != .pinned or m.refcount == 0) return false;
                if (m.in_tree and m.parent_page != (if (i == 0) NO_PAGE else seq.blocks.items[i - 1])) return false;
            }
        }
        return true;
    }
};
