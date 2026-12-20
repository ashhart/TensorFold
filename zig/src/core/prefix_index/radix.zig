const std = @import("std");
const Allocator = std.mem.Allocator;
const block_hash = @import("block_hash.zig");
const staging_mod = @import("staging.zig");
pub const lru_heap = @import("lru_heap.zig");
const types = @import("types.zig");

pub const Digest = types.Digest;
pub const PrefixScope = types.PrefixScope;
pub const HashError = types.HashError;
pub const ChainDigestFn = types.ChainDigestFn;
pub const IndexError = types.IndexError;
pub const Config = types.Config;
pub const BlockEntry = types.BlockEntry;
pub const InsertParams = types.InsertParams;
pub const InsertResult = types.InsertResult;
pub const MatchParams = types.MatchParams;
pub const MatchAccounting = types.MatchAccounting;
pub const MatchResult = types.MatchResult;
pub const IndexStats = types.IndexStats;

const BucketState = enum(u8) { empty = 0, occupied = 1, tombstone = 2 };
const Bucket = struct { state: BucketState = .empty, slot_index: u32 = 0, hash64: u64 = 0 };
const ArenaSlot = struct { active: bool = false, insert_epoch: u64 = 0, entry: BlockEntry = undefined };
const ProbeOutcome = union(enum) { hit: struct { slot_idx: u32, chain_digest: Digest }, miss: Digest, collision };

/// Bounded-memory, collision-verified multi-agent prefix-block index with refcounted LRU eviction.
pub const PrefixIndex = struct {
    block_tokens: u32,
    max_entries: u32,
    evict_on_insert: bool,
    live_count: u32,
    free_top: u32,
    tombstone_count: u32,
    rehash_count: u32,
    clock_tick: u64,
    insert_epoch: u64,
    arena: []ArenaSlot,
    free_slots: []u32,
    buckets: []Bucket,
    token_slab: []u32,
    lru_heap: lru_heap.Heap,
    unpinned_count: u32,
    staging: staging_mod.InsertStaging,
    chain_override_for_test: ?ChainDigestFn = null,

    /// Allocates the fixed open-addressed table, slot arena, token slab, and staging workspace once.
    pub fn init(allocator: Allocator, config: Config) IndexError!PrefixIndex {
        try block_hash.validateBlockTokens(config.block_tokens);
        if (config.max_entries == 0) return error.InvalidCapacity;
        const min_buckets = std.math.mul(usize, @as(usize, config.max_entries), 2) catch return error.CapacityOverflow;
        const table_cap_usize = std.math.ceilPowerOfTwo(usize, min_buckets) catch return error.CapacityOverflow;
        const table_cap = std.math.cast(u32, table_cap_usize) orelse return error.CapacityOverflow;
        const slab_len = std.math.mul(usize, @as(usize, config.max_entries), @as(usize, config.block_tokens)) catch {
            return error.CapacityOverflow;
        };

        const arena = try allocator.alloc(ArenaSlot, config.max_entries);
        errdefer allocator.free(arena);
        const free_slots = try allocator.alloc(u32, config.max_entries);
        errdefer allocator.free(free_slots);
        const buckets = try allocator.alloc(Bucket, table_cap);
        errdefer allocator.free(buckets);
        const token_slab = try allocator.alloc(u32, slab_len);
        errdefer allocator.free(token_slab);
        var staging = try staging_mod.InsertStaging.init(allocator, config.max_entries, table_cap);
        errdefer staging.deinit(allocator);
        const lru_items = try allocator.alloc(lru_heap.Item, 2 * @as(usize, config.max_entries));
        errdefer allocator.free(lru_items);

        @memset(arena, ArenaSlot{});
        @memset(buckets, Bucket{});
        @memset(token_slab, 0);
        for (free_slots, 0..) |*slot, i| slot.* = config.max_entries - 1 - @as(u32, @intCast(i));

        return .{
            .block_tokens = config.block_tokens,
            .max_entries = config.max_entries,
            .evict_on_insert = config.evict_on_insert,
            .live_count = 0,
            .free_top = config.max_entries,
            .tombstone_count = 0,
            .rehash_count = 0,
            .clock_tick = 0,
            .insert_epoch = 0,
            .arena = arena,
            .free_slots = free_slots,
            .buckets = buckets,
            .token_slab = token_slab,
            .lru_heap = .{ .items = lru_items },
            .unpinned_count = 0,
            .staging = staging,
        };
    }

    /// Releases all pre-allocated arena, bucket, token-slab, and staging memory.
    pub fn deinit(self: *PrefixIndex, allocator: Allocator) void {
        self.staging.deinit(allocator);
        allocator.free(self.lru_heap.items);
        allocator.free(self.token_slab);
        allocator.free(self.buckets);
        allocator.free(self.free_slots);
        allocator.free(self.arena);
        self.* = undefined;
    }

    /// Returns a deterministic snapshot of current occupancy, pins, tombstones, and clock state.
    pub fn stats(self: *const PrefixIndex) IndexStats {
        var pinned: u32 = 0;
        for (self.arena) |slot| {
            if (slot.active and slot.entry.ref_count > 0) pinned += 1;
        }
        return .{
            .max_entries = self.max_entries,
            .live_entries = self.live_count,
            .pinned_entries = pinned,
            .unpinned_entries = self.live_count - pinned,
            .table_capacity = @intCast(self.buckets.len),
            .tombstone_count = self.tombstone_count,
            .rehash_count = self.rehash_count,
            .clock_tick = self.clock_tick,
        };
    }

    /// Looks up a stored `BlockEntry` by its 256-bit chained digest without mutating LRU state.
    pub fn getEntry(self: *const PrefixIndex, chain_digest: Digest) ?BlockEntry {
        var probes: u32 = 0;
        const slot_idx = self.findSlot(chain_digest, &probes) orelse return null;
        return self.arena[slot_idx].entry;
    }

    /// Inserts all complete blocks of `params.tokens`, reusing exact existing prefix blocks atomically.
    pub fn insertPrefix(self: *PrefixIndex, params: InsertParams) IndexError!InsertResult {
        const num_blocks = try block_hash.fullBlockCount(params.tokens.len, self.block_tokens);
        if (num_blocks == 0) return .{};
        if (params.physical_block_ids.len < @as(usize, num_blocks)) return error.BlockIdSliceTooShort;
        if (num_blocks > self.max_entries) return error.IndexFull;
        try self.validateAndStageInsert(params, num_blocks);

        const tick = self.resolveTick(params.touch_tick);
        const epoch = self.advanceInsertEpoch();
        const width: usize = @as(usize, self.block_tokens);
        const staged = self.staging.slice();

        var res = InsertResult{ .total_blocks = num_blocks };
        for (staged) |item| {
            if (item.existing_slot) |slot_idx| {
                self.arena[slot_idx].entry.last_touch_tick = tick;
                self.arena[slot_idx].insert_epoch = epoch;
                if (self.arena[slot_idx].entry.ref_count == 0) lru_heap.pushItem(self, slot_idx);
                res.reused_blocks += 1;
            }
        }

        var prev = block_hash.zero_digest;
        for (staged, 0..) |item, idx| {
            const b: u32 = @intCast(idx);
            const chain = item.chain_digest;
            if (item.existing_slot == null) {
                if (self.free_top == 0) {
                    if (!self.evict_on_insert) unreachable;
                    if (!self.evictOneLruUnpinned(epoch, null)) unreachable;
                    res.evicted_blocks += 1;
                }
                const start = @as(usize, b) * width;
                const block = params.tokens[start .. start + width];
                const slice_digest = block_hash.tokenSliceDigest(block, self.block_tokens) catch unreachable;
                self.storeNewEntry(.{
                    .chain_digest = chain,
                    .parent_digest = prev,
                    .weight_revision_sha = params.weight_revision_sha,
                    .kv_format_id = params.kv_format_id,
                    .physical_block_id = params.physical_block_ids[b],
                    .depth_blocks = b + 1,
                    .ref_count = 0,
                    .last_touch_tick = tick,
                    .token_slice_digest = slice_digest,
                }, block, epoch);
                res.inserted_blocks += 1;
            }
            prev = chain;
        }
        return res;
    }

    /// Finds the longest collision-verified exact prefix match with separate lookup and verify counts.
    pub fn longestMatch(self: *const PrefixIndex, params: MatchParams, out_physical_block_ids: ?[]u64) IndexError!MatchResult {
        const num_blocks = try block_hash.fullBlockCount(params.tokens.len, self.block_tokens);
        if (num_blocks == 0) return .{};

        const width: usize = @as(usize, self.block_tokens);
        var result = MatchResult{};
        var prev = block_hash.zero_digest;
        var b: u32 = 0;
        while (b < num_blocks) : (b += 1) {
            const start = @as(usize, b) * width;
            switch (try self.probeVerifiedBlock(params, prev, params.tokens[start .. start + width], b, &result.accounting)) {
                .miss => break,
                .collision => {
                    result.collision_detected = true;
                    result.collision_block_index = b;
                    break;
                },
                .hit => |h| {
                    if (out_physical_block_ids) |out_ids| {
                        if (@as(usize, b) < out_ids.len) {
                            out_ids[b] = self.arena[h.slot_idx].entry.physical_block_id;
                            result.physical_block_ids_written += 1;
                        } else {
                            result.truncated_by_output_cap = true;
                        }
                    }
                    result.matched_blocks = b + 1;
                    result.matched_tokens = @as(usize, b + 1) * width;
                    prev = h.chain_digest;
                },
            }
        }
        return result;
    }

    /// Acquires (ref_count += 1, updates last_touch_tick) the longest verified prefix up to output cap.
    pub fn acquirePrefix(
        self: *PrefixIndex,
        params: MatchParams,
        out_physical_block_ids: ?[]u64,
        touch_tick: ?u64,
    ) IndexError!MatchResult {
        const num_blocks = try block_hash.fullBlockCount(params.tokens.len, self.block_tokens);
        if (num_blocks == 0) return .{};
        const limit: u32 = if (out_physical_block_ids) |out_ids|
            @min(num_blocks, std.math.cast(u32, out_ids.len) orelse num_blocks)
        else
            num_blocks;
        if (limit == 0) return .{ .truncated_by_output_cap = true };

        var resolved_tick: ?u64 = null;
        const width: usize = @as(usize, self.block_tokens);
        var result = MatchResult{};
        var prev = block_hash.zero_digest;
        var b: u32 = 0;
        while (b < limit) : (b += 1) {
            const start = @as(usize, b) * width;
            switch (try self.probeVerifiedBlock(params, prev, params.tokens[start .. start + width], b, &result.accounting)) {
                .miss => break,
                .collision => {
                    result.collision_detected = true;
                    result.collision_block_index = b;
                    break;
                },
                .hit => |h| {
                    const entry = &self.arena[h.slot_idx].entry;
                    if (entry.ref_count == std.math.maxInt(u32)) {
                        self.decrementRefs(params, b);
                        return error.RefCountOverflow;
                    }
                    const tick = resolved_tick orelse blk: {
                        const t = self.resolveTick(touch_tick);
                        resolved_tick = t;
                        break :blk t;
                    };
                    if (entry.ref_count == 0) self.unpinned_count -= 1;
                    entry.ref_count += 1;
                    entry.last_touch_tick = tick;
                    if (out_physical_block_ids) |out_ids| {
                        out_ids[b] = entry.physical_block_id;
                        result.physical_block_ids_written += 1;
                    }
                    result.matched_blocks = b + 1;
                    result.matched_tokens = @as(usize, b + 1) * width;
                    prev = h.chain_digest;
                },
            }
        }
        if (result.matched_blocks == limit and limit < num_blocks) result.truncated_by_output_cap = true;
        return result;
    }

    /// Atomically decrements `ref_count` across the first `block_count` verified blocks of `params`.
    pub fn releasePrefix(self: *PrefixIndex, params: MatchParams, block_count: u32) IndexError!u32 {
        if (block_count == 0) return 0;
        const num_blocks = try block_hash.fullBlockCount(params.tokens.len, self.block_tokens);
        if (block_count > num_blocks) return error.InvalidBlockCount;

        // Release never advances the clock, so its rank scratch can hold one slot per verified depth.
        const slots = self.staging.rank_scratch;
        const width: usize = @as(usize, self.block_tokens);
        var scratch_acct = MatchAccounting{};
        var prev = block_hash.zero_digest;
        var b: u32 = 0;
        while (b < block_count) : (b += 1) {
            const start = @as(usize, b) * width;
            switch (try self.probeVerifiedBlock(params, prev, params.tokens[start .. start + width], b, &scratch_acct)) {
                .miss => return error.BlockNotFound,
                .collision => return error.DigestCollision,
                .hit => |h| {
                    if (self.arena[h.slot_idx].entry.ref_count == 0) return error.RefCountUnderflow;
                    slots[b] = h.slot_idx;
                    prev = h.chain_digest;
                },
            }
        }
        for (slots[0..block_count]) |slot_idx| lru_heap.releaseRef(self, slot_idx);
        return block_count;
    }

    /// Evicts up to `max_evict` unpinned (`ref_count == 0`) blocks by lowest tick, then lowest physical ID.
    pub fn evictLruUnpinned(self: *PrefixIndex, max_evict: u32, out_evicted_ids: ?[]u64) u32 {
        var evicted: u32 = 0;
        while (evicted < max_evict) : (evicted += 1) {
            var dst: ?*u64 = null;
            if (out_evicted_ids) |ids| dst = if (evicted < ids.len) &ids[evicted] else null;
            if (!self.evictOneLruUnpinned(0, dst)) break;
        }
        return evicted;
    }

    /// Inserts a synthetic digest-collision entry for fail-closed collision-guard verification in tests.
    pub fn plantSyntheticCollisionForTest(self: *PrefixIndex, entry: BlockEntry, forged_tokens: []const u32) IndexError!void {
        if (forged_tokens.len != @as(usize, self.block_tokens)) return error.InvalidBlockLength;
        var probes: u32 = 0;
        if (self.findSlot(entry.chain_digest, &probes)) |slot_idx| {
            if (self.arena[slot_idx].entry.ref_count == 0) self.unpinned_count -= 1;
            self.arena[slot_idx].entry = entry;
            @memcpy(self.slotTokensMut(slot_idx), forged_tokens);
            if (entry.ref_count == 0) lru_heap.trackUnpinned(self, slot_idx);
            self.clock_tick = @max(self.clock_tick, entry.last_touch_tick);
            return;
        }
        if (self.free_top == 0) return error.IndexFull;
        self.clock_tick = @max(self.clock_tick, entry.last_touch_tick);
        self.storeNewEntry(entry, forged_tokens, 0);
    }

    fn chainBlock(self: *const PrefixIndex, rev: Digest, fmt: u32, prev: Digest, block: []const u32) HashError!Digest {
        if (self.chain_override_for_test) |f| return f(rev, fmt, prev, block, self.block_tokens);
        return block_hash.chainBlockDigest(rev, fmt, prev, block, self.block_tokens);
    }

    fn probeVerifiedBlock(
        self: *const PrefixIndex,
        params: MatchParams,
        prev: Digest,
        block: []const u32,
        block_index: u32,
        accounting: *MatchAccounting,
    ) HashError!ProbeOutcome {
        const chain = try self.chainBlock(params.weight_revision_sha, params.kv_format_id, prev, block);
        accounting.blocks_hashed += 1;
        accounting.lookup_steps += 1;

        var probes: u32 = 0;
        const slot_idx = self.findSlot(chain, &probes) orelse {
            accounting.hash_probes +|= probes;
            return .{ .miss = chain };
        };
        accounting.hash_probes +|= probes;

        const entry = &self.arena[slot_idx].entry;
        if (!matchesScopeAndChain(entry, params, prev, block_index + 1)) return .collision;
        const verified = try block_hash.verifyExactBlockTokens(
            block,
            self.slotTokensConst(slot_idx),
            entry.token_slice_digest,
            self.block_tokens,
        );
        accounting.tokens_compared += verified.tokens_compared;
        if (!verified.matched) return .collision;
        accounting.blocks_verified += 1;
        return .{ .hit = .{ .slot_idx = slot_idx, .chain_digest = chain } };
    }

    fn validateAndStageInsert(self: *PrefixIndex, params: InsertParams, num_blocks: u32) IndexError!void {
        const width: usize = @as(usize, self.block_tokens);
        const mp = MatchParams{
            .tokens = params.tokens,
            .weight_revision_sha = params.weight_revision_sha,
            .kv_format_id = params.kv_format_id,
        };
        var scratch_acct = MatchAccounting{};
        var prev = block_hash.zero_digest;
        var missing_blocks: u32 = 0;
        var reused_unpinned: u32 = 0;
        self.staging.begin();

        var b: u32 = 0;
        while (b < num_blocks) : (b += 1) {
            const start = @as(usize, b) * width;
            const block = params.tokens[start .. start + width];
            if (self.live_count > 0) {
                switch (try self.probeVerifiedBlock(mp, prev, block, b, &scratch_acct)) {
                    .collision => return error.DigestCollision,
                    .hit => |h| {
                        try self.staging.tryPushUnique(h.chain_digest, h.slot_idx);
                        if (self.arena[h.slot_idx].entry.ref_count == 0) reused_unpinned += 1;
                        prev = h.chain_digest;
                    },
                    .miss => |chain| {
                        try self.staging.tryPushUnique(chain, null);
                        missing_blocks += 1;
                        prev = chain;
                    },
                }
            } else {
                const chain = try self.chainBlock(params.weight_revision_sha, params.kv_format_id, prev, block);
                try self.staging.tryPushUnique(chain, null);
                missing_blocks += 1;
                prev = chain;
            }
        }
        const free_now = self.max_entries - self.live_count;
        if (missing_blocks <= free_now) return;
        if (!self.evict_on_insert) return error.IndexFull;

        if (missing_blocks - free_now > self.unpinned_count -| reused_unpinned) return error.AllEntriesPinned;
    }

    fn decrementRefs(self: *PrefixIndex, params: MatchParams, count: u32) void {
        const width: usize = @as(usize, self.block_tokens);
        var prev = block_hash.zero_digest;
        var b: u32 = 0;
        while (b < count) : (b += 1) {
            const start = @as(usize, b) * width;
            const chain = self.chainBlock(params.weight_revision_sha, params.kv_format_id, prev, params.tokens[start .. start + width]) catch unreachable;
            var probes: u32 = 0;
            const slot_idx = self.findSlot(chain, &probes) orelse unreachable;
            lru_heap.releaseRef(self, slot_idx);
            prev = chain;
        }
    }

    fn evictOneLruUnpinned(self: *PrefixIndex, skip_epoch: u64, out_id: ?*u64) bool {
        const item = self.lru_heap.evictOne(self, skip_epoch, self.staging.rank_scratch) orelse return false;
        if (out_id) |ptr| ptr.* = item.phys;
        self.removeSlot(item.slot_idx);
        return true;
    }

    fn resolveTick(self: *PrefixIndex, explicit_tick: ?u64) u64 {
        if (explicit_tick) |t| {
            self.clock_tick = @max(self.clock_tick, t);
            return t;
        }
        if (self.clock_tick == std.math.maxInt(u64)) self.renormalizeClock();
        self.clock_tick += 1;
        return self.clock_tick;
    }

    fn renormalizeClock(self: *PrefixIndex) void {
        var count: usize = 0;
        for (self.arena, 0..) |slot, idx| {
            if (slot.active) {
                self.staging.rank_scratch[count] = @intCast(idx);
                count += 1;
            }
        }
        if (count == 0) {
            self.clock_tick = 0;
            return;
        }
        const active = self.staging.rank_scratch[0..count];
        const Ctx = struct {
            arena: []const ArenaSlot,
            pub fn lessThan(ctx: @This(), a: u32, b: u32) bool {
                return ctx.arena[a].entry.last_touch_tick < ctx.arena[b].entry.last_touch_tick;
            }
        };
        std.sort.heap(u32, active, Ctx{ .arena = self.arena }, Ctx.lessThan);
        var rank: u64 = 1;
        var prev_tick = self.arena[active[0]].entry.last_touch_tick;
        self.arena[active[0]].entry.last_touch_tick = rank;
        for (active[1..]) |slot_idx| {
            const t = self.arena[slot_idx].entry.last_touch_tick;
            if (t != prev_tick) {
                rank += 1;
                prev_tick = t;
            }
            self.arena[slot_idx].entry.last_touch_tick = rank;
        }
        self.clock_tick = rank;
        self.lru_heap.len = 0;
        for (self.arena, 0..) |slot, idx| {
            if (slot.active and slot.entry.ref_count == 0) lru_heap.pushItem(self, @intCast(idx));
        }
    }

    fn advanceInsertEpoch(self: *PrefixIndex) u64 {
        if (self.insert_epoch == std.math.maxInt(u64)) {
            for (self.arena) |*slot| slot.insert_epoch = 0;
            self.insert_epoch = 0;
        }
        self.insert_epoch += 1;
        return self.insert_epoch;
    }

    fn storeNewEntry(self: *PrefixIndex, entry: BlockEntry, tokens: []const u32, epoch: u64) void {
        self.free_top -= 1;
        const slot_idx = self.free_slots[self.free_top];
        self.arena[slot_idx] = .{ .active = true, .insert_epoch = epoch, .entry = entry };
        @memcpy(self.slotTokensMut(slot_idx), tokens);
        self.insertBucket(slot_idx, entry.chain_digest);
        self.live_count += 1;
        if (entry.ref_count == 0) {
            lru_heap.trackUnpinned(self, slot_idx);
        }
    }

    fn removeSlot(self: *PrefixIndex, slot_idx: u32) void {
        const mask = self.buckets.len - 1;
        var idx: usize = @intCast(block_hash.digestToHash64(self.arena[slot_idx].entry.chain_digest) & mask);
        for (0..self.buckets.len) |_| {
            const b = &self.buckets[idx];
            if (b.state == .empty) unreachable;
            if (b.state == .occupied and b.slot_index == slot_idx) {
                b.* = .{ .state = .tombstone };
                self.tombstone_count += 1;
                break;
            }
            idx = (idx + 1) & mask;
        }
        if (self.arena[slot_idx].entry.ref_count == 0) self.unpinned_count -= 1;
        @memset(self.slotTokensMut(slot_idx), 0);
        self.arena[slot_idx] = .{};
        self.free_slots[self.free_top] = slot_idx;
        self.free_top += 1;
        self.live_count -= 1;
        if (self.tombstone_count > self.buckets.len / 4) self.rehashBuckets();
    }

    fn insertBucket(self: *PrefixIndex, slot_idx: u32, digest: Digest) void {
        const mask = self.buckets.len - 1;
        const h64 = block_hash.digestToHash64(digest);
        var idx: usize = @intCast(h64 & mask);
        var first_tombstone: ?usize = null;
        for (0..self.buckets.len) |_| {
            const b = &self.buckets[idx];
            if (b.state == .empty) {
                const target = first_tombstone orelse idx;
                if (first_tombstone != null) self.tombstone_count -= 1;
                self.buckets[target] = .{ .state = .occupied, .slot_index = slot_idx, .hash64 = h64 };
                return;
            }
            if (b.state == .tombstone and first_tombstone == null) first_tombstone = idx;
            idx = (idx + 1) & mask;
        }
        const target = first_tombstone orelse unreachable;
        self.tombstone_count -= 1;
        self.buckets[target] = .{ .state = .occupied, .slot_index = slot_idx, .hash64 = h64 };
    }

    fn rehashBuckets(self: *PrefixIndex) void {
        @memset(self.buckets, Bucket{});
        self.tombstone_count = 0;
        for (self.arena, 0..) |slot, idx| {
            if (slot.active) self.insertBucket(@intCast(idx), slot.entry.chain_digest);
        }
        self.rehash_count +|= 1;
    }

    fn findSlot(self: *const PrefixIndex, digest: Digest, out_probes: *u32) ?u32 {
        const mask = self.buckets.len - 1;
        const h64 = block_hash.digestToHash64(digest);
        var idx: usize = @intCast(h64 & mask);
        var probes: u32 = 0;
        while (probes < self.buckets.len) {
            probes += 1;
            const b = self.buckets[idx];
            if (b.state == .empty) break;
            if (b.state == .occupied and b.hash64 == h64 and
                std.mem.eql(u8, &self.arena[b.slot_index].entry.chain_digest, &digest))
            {
                out_probes.* = probes;
                return b.slot_index;
            }
            idx = (idx + 1) & mask;
        }
        out_probes.* = probes;
        return null;
    }

    fn slotTokensConst(self: *const PrefixIndex, slot_idx: u32) []const u32 {
        const start = @as(usize, slot_idx) * @as(usize, self.block_tokens);
        return self.token_slab[start .. start + @as(usize, self.block_tokens)];
    }

    fn slotTokensMut(self: *PrefixIndex, slot_idx: u32) []u32 {
        const start = @as(usize, slot_idx) * @as(usize, self.block_tokens);
        return self.token_slab[start .. start + @as(usize, self.block_tokens)];
    }
};

fn matchesScopeAndChain(entry: *const BlockEntry, params: MatchParams, prev: Digest, expected_depth: u32) bool {
    return entry.kv_format_id == params.kv_format_id and
        entry.depth_blocks == expected_depth and
        std.mem.eql(u8, &entry.weight_revision_sha, &params.weight_revision_sha) and
        std.mem.eql(u8, &entry.parent_digest, &prev);
}
