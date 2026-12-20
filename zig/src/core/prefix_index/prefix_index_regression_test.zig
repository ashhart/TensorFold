const std = @import("std");
const testing = std.testing;
const prefix_index = @import("root.zig");
const block_hash = prefix_index.block_hash;
const radix = prefix_index.radix;

fn makeDigest(tag: u8) prefix_index.Digest {
    var d: prefix_index.Digest = undefined;
    for (&d, 0..) |*byte, i| byte.* = tag ^ @as(u8, @truncate(i *% 31 +% 7));
    return d;
}

fn fillDeterministicTokens(buf: []u32, seed: u64) void {
    var state: u64 = seed ^ 0x9e3779b97f4a7c15;
    for (buf) |*tok| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        tok.* = @truncate((state >> 32) ^ state);
    }
}

fn matchParams(tokens: []const u32, rev: prefix_index.Digest, kv_format_id: u32) radix.MatchParams {
    return .{ .tokens = tokens, .weight_revision_sha = rev, .kv_format_id = kv_format_id };
}

fn insertParams(
    tokens: []const u32,
    rev: prefix_index.Digest,
    kv_format_id: u32,
    phys: []const u64,
    tick: ?u64,
) radix.InsertParams {
    return .{
        .tokens = tokens,
        .weight_revision_sha = rev,
        .kv_format_id = kv_format_id,
        .physical_block_ids = phys,
        .touch_tick = tick,
    };
}

const StateSnapshot = struct {
    live_count: u32,
    free_top: u32,
    tombstone_count: u32,
    rehash_count: u32,
    clock_tick: u64,
    insert_epoch: u64,
    free_slots: []u32,
    bucket_bytes: []u8,
    token_slab: []u32,
    active_flags: []bool,
    slot_epochs: []u64,
    slot_ticks: []u64,
    slot_refs: []u32,
    slot_phys: []u64,

    fn capture(allocator: std.mem.Allocator, index: *const radix.PrefixIndex) !StateSnapshot {
        const free_slots = try allocator.dupe(u32, index.free_slots);
        errdefer allocator.free(free_slots);
        const bucket_bytes = try allocator.dupe(u8, std.mem.sliceAsBytes(index.buckets));
        errdefer allocator.free(bucket_bytes);
        const token_slab = try allocator.dupe(u32, index.token_slab);
        errdefer allocator.free(token_slab);
        const active_flags = try allocator.alloc(bool, index.arena.len);
        errdefer allocator.free(active_flags);
        const slot_epochs = try allocator.alloc(u64, index.arena.len);
        errdefer allocator.free(slot_epochs);
        const slot_ticks = try allocator.alloc(u64, index.arena.len);
        errdefer allocator.free(slot_ticks);
        const slot_refs = try allocator.alloc(u32, index.arena.len);
        errdefer allocator.free(slot_refs);
        const slot_phys = try allocator.alloc(u64, index.arena.len);
        errdefer allocator.free(slot_phys);

        for (index.arena, 0..) |slot, i| {
            active_flags[i] = slot.active;
            slot_epochs[i] = slot.insert_epoch;
            slot_ticks[i] = if (slot.active) slot.entry.last_touch_tick else 0;
            slot_refs[i] = if (slot.active) slot.entry.ref_count else 0;
            slot_phys[i] = if (slot.active) slot.entry.physical_block_id else 0;
        }
        return .{
            .live_count = index.live_count,
            .free_top = index.free_top,
            .tombstone_count = index.tombstone_count,
            .rehash_count = index.rehash_count,
            .clock_tick = index.clock_tick,
            .insert_epoch = index.insert_epoch,
            .free_slots = free_slots,
            .bucket_bytes = bucket_bytes,
            .token_slab = token_slab,
            .active_flags = active_flags,
            .slot_epochs = slot_epochs,
            .slot_ticks = slot_ticks,
            .slot_refs = slot_refs,
            .slot_phys = slot_phys,
        };
    }

    fn deinit(self: *StateSnapshot, allocator: std.mem.Allocator) void {
        allocator.free(self.slot_phys);
        allocator.free(self.slot_refs);
        allocator.free(self.slot_ticks);
        allocator.free(self.slot_epochs);
        allocator.free(self.active_flags);
        allocator.free(self.token_slab);
        allocator.free(self.bucket_bytes);
        allocator.free(self.free_slots);
    }

    fn expectEqual(self: *const StateSnapshot, index: *const radix.PrefixIndex) !void {
        try testing.expectEqual(self.live_count, index.live_count);
        try testing.expectEqual(self.free_top, index.free_top);
        try testing.expectEqual(self.tombstone_count, index.tombstone_count);
        try testing.expectEqual(self.rehash_count, index.rehash_count);
        try testing.expectEqual(self.clock_tick, index.clock_tick);
        try testing.expectEqual(self.insert_epoch, index.insert_epoch);
        try testing.expectEqualSlices(u32, self.free_slots, index.free_slots);
        try testing.expectEqualSlices(u8, self.bucket_bytes, std.mem.sliceAsBytes(index.buckets));
        try testing.expectEqualSlices(u32, self.token_slab, index.token_slab);
        for (index.arena, 0..) |slot, i| {
            try testing.expectEqual(self.active_flags[i], slot.active);
            try testing.expectEqual(self.slot_epochs[i], slot.insert_epoch);
            if (slot.active) {
                try testing.expectEqual(self.slot_ticks[i], slot.entry.last_touch_tick);
                try testing.expectEqual(self.slot_refs[i], slot.entry.ref_count);
                try testing.expectEqual(self.slot_phys[i], slot.entry.physical_block_id);
            }
        }
    }
};

fn constantCollidingChain(
    weight_revision_sha: prefix_index.Digest,
    kv_format_id: u32,
    prev_chain_digest: prefix_index.Digest,
    block: []const u32,
    block_tokens: u32,
) block_hash.HashError!prefix_index.Digest {
    _ = weight_revision_sha;
    _ = kv_format_id;
    _ = prev_chain_digest;
    _ = block;
    _ = block_tokens;
    return makeDigest(0xEE);
}

fn nonAdjacentCollidingChain(
    weight_revision_sha: prefix_index.Digest,
    kv_format_id: u32,
    prev_chain_digest: prefix_index.Digest,
    block: []const u32,
    block_tokens: u32,
) block_hash.HashError!prefix_index.Digest {
    const first_digest = makeDigest(0xA1);
    const second_digest = makeDigest(0xA2);
    if (std.mem.eql(u8, &prev_chain_digest, &block_hash.zero_digest)) return first_digest;
    if (std.mem.eql(u8, &prev_chain_digest, &first_digest)) return second_digest;
    if (std.mem.eql(u8, &prev_chain_digest, &second_digest)) return first_digest;
    return block_hash.chainBlockDigest(weight_revision_sha, kv_format_id, prev_chain_digest, block, block_tokens);
}

fn reuseThenIntraBatchCollidingChain(
    weight_revision_sha: prefix_index.Digest,
    kv_format_id: u32,
    prev_chain_digest: prefix_index.Digest,
    block: []const u32,
    block_tokens: u32,
) block_hash.HashError!prefix_index.Digest {
    if (std.mem.eql(u8, &prev_chain_digest, &block_hash.zero_digest)) {
        return block_hash.chainBlockDigest(weight_revision_sha, kv_format_id, prev_chain_digest, block, block_tokens);
    }
    return makeDigest(0xDD);
}

test "intra-batch chained-digest collision on empty index fails atomically without mutation" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x81);

    var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = block_tokens, .max_entries = 8 });
    defer index.deinit(gpa);

    var snap = try StateSnapshot.capture(gpa, &index);
    defer snap.deinit(gpa);

    var two_blocks: [2 * block_tokens]u32 = undefined;
    fillDeterministicTokens(&two_blocks, 0xC011_0101);
    const two_phys = [_]u64{ 10, 20 };

    index.chain_override_for_test = constantCollidingChain;
    try testing.expectError(
        error.DigestCollision,
        index.insertPrefix(insertParams(&two_blocks, rev, 1, &two_phys, 42)),
    );
    try snap.expectEqual(&index);

    var three_blocks: [3 * block_tokens]u32 = undefined;
    fillDeterministicTokens(&three_blocks, 0xC011_0102);
    const three_phys = [_]u64{ 10, 20, 30 };

    index.chain_override_for_test = nonAdjacentCollidingChain;
    try testing.expectError(
        error.DigestCollision,
        index.insertPrefix(insertParams(&three_blocks, rev, 1, &three_phys, null)),
    );
    try snap.expectEqual(&index);

    index.chain_override_for_test = null;
    const ok = try index.insertPrefix(insertParams(&three_blocks, rev, 1, &three_phys, null));
    try testing.expectEqual(@as(u32, 3), ok.inserted_blocks);
    try testing.expectEqual(@as(u32, 3), (try index.longestMatch(matchParams(&three_blocks, rev, 1), null)).matched_blocks);
}

test "intra-batch chained-digest collision on nonempty index preserves all prior state" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x82);

    var index = try radix.PrefixIndex.init(gpa, .{
        .block_tokens = block_tokens,
        .max_entries = 6,
        .evict_on_insert = true,
    });
    defer index.deinit(gpa);

    var prefix: [3 * block_tokens]u32 = undefined;
    fillDeterministicTokens(&prefix, 0xC011_0201);
    _ = try index.insertPrefix(insertParams(prefix[0..block_tokens], rev, 2, &[_]u64{100}, 15));
    _ = try index.acquirePrefix(matchParams(prefix[0..block_tokens], rev, 2), null, 18);

    var other: [block_tokens]u32 = undefined;
    fillDeterministicTokens(&other, 0xC011_0202);
    _ = try index.insertPrefix(insertParams(&other, rev, 2, &[_]u64{200}, 19));

    var snap = try StateSnapshot.capture(gpa, &index);
    defer snap.deinit(gpa);

    index.chain_override_for_test = reuseThenIntraBatchCollidingChain;
    try testing.expectError(
        error.DigestCollision,
        index.insertPrefix(insertParams(&prefix, rev, 2, &[_]u64{ 100, 101, 102 }, 99)),
    );
    try snap.expectEqual(&index);

    index.chain_override_for_test = constantCollidingChain;
    try testing.expectError(
        error.DigestCollision,
        index.insertPrefix(insertParams(prefix[0 .. 2 * block_tokens], rev, 2, &[_]u64{ 301, 302 }, null)),
    );
    try snap.expectEqual(&index);

    index.chain_override_for_test = null;
    const ins = try index.insertPrefix(insertParams(&prefix, rev, 2, &[_]u64{ 100, 101, 102 }, null));
    try testing.expectEqual(@as(u32, 1), ins.reused_blocks);
    try testing.expectEqual(@as(u32, 2), ins.inserted_blocks);
}

test "release hashes each block once and keeps all pins on a late miss beyond capacity" {
    const Counter = struct {
        var calls: usize = 0;

        fn chain(
            revision: radix.Digest,
            format: u32,
            parent: radix.Digest,
            block: []const u32,
            width: u32,
        ) radix.HashError!radix.Digest {
            calls += 1;
            return block_hash.chainBlockDigest(revision, format, parent, block, width);
        }
    };
    const gpa = testing.allocator;
    const width = 16;
    var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = width, .max_entries = 2 });
    defer index.deinit(gpa);
    var tokens: [3 * width]u32 = undefined;
    fillDeterministicTokens(&tokens, 0xA11C_0002);
    const rev = makeDigest(0x87);
    _ = try index.insertPrefix(insertParams(tokens[0 .. 2 * width], rev, 1, &.{ 10, 20 }, null));
    const params = matchParams(&tokens, rev, 1);
    try testing.expectEqual(2, (try index.acquirePrefix(params, null, null)).matched_blocks);

    try testing.expectError(error.BlockNotFound, index.releasePrefix(params, 3));
    try testing.expectEqual(2, index.stats().pinned_entries);
    index.chain_override_for_test = Counter.chain;
    Counter.calls = 0;
    try testing.expectEqual(2, try index.releasePrefix(params, 2));
    try testing.expectEqual(0, index.stats().pinned_entries);
    try testing.expectEqual(2, Counter.calls);
}

test "explicit maxInt(u64) tick followed by automatic-tick insert and acquire preserves LRU order" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x83);

    var index = try radix.PrefixIndex.init(gpa, .{
        .block_tokens = block_tokens,
        .max_entries = 5,
        .evict_on_insert = false,
    });
    defer index.deinit(gpa);

    var prompts: [6][block_tokens]u32 = undefined;
    for (&prompts, 0..) |*p, i| fillDeterministicTokens(p, 0x71C0 + @as(u64, i) * 131);

    _ = try index.insertPrefix(insertParams(&prompts[0], rev, 1, &[_]u64{100}, 10));
    _ = try index.insertPrefix(insertParams(&prompts[1], rev, 1, &[_]u64{400}, 50));
    _ = try index.insertPrefix(insertParams(&prompts[2], rev, 1, &[_]u64{200}, 50));
    _ = try index.insertPrefix(insertParams(&prompts[3], rev, 1, &[_]u64{300}, std.math.maxInt(u64)));
    try testing.expectEqual(std.math.maxInt(u64), index.stats().clock_tick);

    var pre_fail = try StateSnapshot.capture(gpa, &index);
    defer pre_fail.deinit(gpa);
    index.chain_override_for_test = constantCollidingChain;
    var pair: [2 * block_tokens]u32 = undefined;
    fillDeterministicTokens(&pair, 0x71C9);
    try testing.expectError(
        error.DigestCollision,
        index.insertPrefix(insertParams(&pair, rev, 1, &[_]u64{ 901, 902 }, null)),
    );
    try pre_fail.expectEqual(&index);
    index.chain_override_for_test = null;

    const ins = try index.insertPrefix(insertParams(&prompts[4], rev, 1, &[_]u64{500}, null));
    try testing.expectEqual(@as(u32, 1), ins.inserted_blocks);
    try testing.expectEqual(@as(u64, 4), index.stats().clock_tick);

    try testing.expectError(
        error.IndexFull,
        index.insertPrefix(insertParams(&prompts[5], rev, 1, &[_]u64{600}, null)),
    );
    try testing.expectEqual(@as(u64, 4), index.stats().clock_tick);

    const acq = try index.acquirePrefix(matchParams(&prompts[0], rev, 1), null, null);
    try testing.expectEqual(@as(u32, 1), acq.matched_blocks);
    try testing.expectEqual(@as(u64, 5), index.stats().clock_tick);

    var evicted: [4]u64 = @splat(0);
    try testing.expectEqual(@as(u32, 4), index.evictLruUnpinned(4, &evicted));
    try testing.expectEqualSlices(u64, &[_]u64{ 200, 400, 300, 500 }, &evicted);
    try testing.expectEqual(@as(u32, 1), index.stats().live_entries);
}

test "explicit maxInt(u64) tick immediately followed by automatic-tick acquire and empty-index reset" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x84);

    var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = block_tokens, .max_entries = 4 });
    defer index.deinit(gpa);

    var p0: [block_tokens]u32 = undefined;
    var p1: [block_tokens]u32 = undefined;
    fillDeterministicTokens(&p0, 0xA001);
    fillDeterministicTokens(&p1, 0xA002);

    _ = try index.insertPrefix(insertParams(&p0, rev, 1, &[_]u64{11}, std.math.maxInt(u64)));
    try testing.expectEqual(std.math.maxInt(u64), index.stats().clock_tick);

    const acq = try index.acquirePrefix(matchParams(&p0, rev, 1), null, null);
    try testing.expectEqual(@as(u32, 1), acq.matched_blocks);
    try testing.expectEqual(@as(u64, 2), index.stats().clock_tick);

    try testing.expectEqual(@as(u32, 1), try index.releasePrefix(matchParams(&p0, rev, 1), 1));
    _ = try index.insertPrefix(insertParams(&p0, rev, 1, &[_]u64{11}, std.math.maxInt(u64)));
    try testing.expectEqual(@as(u32, 1), index.evictLruUnpinned(1, null));
    try testing.expectEqual(@as(u32, 0), index.stats().live_entries);
    try testing.expectEqual(std.math.maxInt(u64), index.stats().clock_tick);

    const ins = try index.insertPrefix(insertParams(&p1, rev, 1, &[_]u64{22}, null));
    try testing.expectEqual(@as(u32, 1), ins.inserted_blocks);
    try testing.expectEqual(@as(u64, 1), index.stats().clock_tick);
}

test "insert_epoch wraparound rehash_count saturation staging_gen wrap and refcount overflow" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x85);

    var index = try radix.PrefixIndex.init(gpa, .{
        .block_tokens = block_tokens,
        .max_entries = 2,
        .evict_on_insert = true,
    });
    defer index.deinit(gpa);

    var old_a: [block_tokens]u32 = undefined;
    var old_b: [block_tokens]u32 = undefined;
    var fresh: [2 * block_tokens]u32 = undefined;
    fillDeterministicTokens(&old_a, 0xE001);
    fillDeterministicTokens(&old_b, 0xE002);
    fillDeterministicTokens(&fresh, 0xE003);

    _ = try index.insertPrefix(insertParams(&old_a, rev, 1, &[_]u64{1}, 1));
    _ = try index.insertPrefix(insertParams(&old_b, rev, 1, &[_]u64{2}, 2));
    for (index.arena) |*slot| {
        if (slot.active) slot.insert_epoch = 1;
    }
    index.insert_epoch = std.math.maxInt(u64);
    index.staging.gen = std.math.maxInt(u32);
    index.rehash_count = std.math.maxInt(u32);

    const ins = try index.insertPrefix(insertParams(&fresh, rev, 1, &[_]u64{ 10, 20 }, null));
    try testing.expectEqual(@as(u32, 2), ins.evicted_blocks);
    try testing.expectEqual(@as(u32, 2), ins.inserted_blocks);
    try testing.expectEqual(@as(u64, 1), index.insert_epoch);
    try testing.expectEqual(@as(u32, 1), index.staging.gen);
    try testing.expectEqual(std.math.maxInt(u32), index.stats().rehash_count);

    var ids: [2]u64 = @splat(0);
    const m = try index.longestMatch(matchParams(&fresh, rev, 1), &ids);
    try testing.expectEqual(@as(u32, 2), m.matched_blocks);
    try testing.expectEqualSlices(u64, &[_]u64{ 10, 20 }, &ids);

    const d0 = try block_hash.chainBlockDigest(rev, 1, block_hash.zero_digest, fresh[0..block_tokens], block_tokens);
    const d1 = try block_hash.chainBlockDigest(rev, 1, d0, fresh[block_tokens..], block_tokens);
    for (index.arena, 0..) |slot, i| {
        if (slot.active and std.mem.eql(u8, &slot.entry.chain_digest, &d1)) {
            radix.lru_heap.forceRefCountForTest(&index, @intCast(i), std.math.maxInt(u32));
        }
    }
    try testing.expectError(error.RefCountOverflow, index.acquirePrefix(matchParams(&fresh, rev, 1), null, null));
    try testing.expectEqual(@as(u32, 0), index.getEntry(d0).?.ref_count);
}

test "evict_on_insert protects later reused blocks in the same prefix from churn" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x86);

    var index = try radix.PrefixIndex.init(gpa, .{
        .block_tokens = block_tokens,
        .max_entries = 3,
        .evict_on_insert = true,
    });
    defer index.deinit(gpa);

    var prefix: [3 * block_tokens]u32 = undefined;
    var filler_a: [block_tokens]u32 = undefined;
    var filler_b: [block_tokens]u32 = undefined;
    fillDeterministicTokens(&prefix, 0xF001);
    fillDeterministicTokens(&filler_a, 0xF002);
    fillDeterministicTokens(&filler_b, 0xF003);

    _ = try index.insertPrefix(insertParams(&prefix, rev, 1, &[_]u64{ 10, 20, 30 }, 1));
    _ = try index.acquirePrefix(matchParams(&prefix, rev, 1), null, 2);
    try testing.expectEqual(@as(u32, 2), try index.releasePrefix(matchParams(&prefix, rev, 1), 2));
    try testing.expectEqual(@as(u32, 2), index.evictLruUnpinned(2, null));

    const d0 = try block_hash.chainBlockDigest(rev, 1, block_hash.zero_digest, prefix[0..block_tokens], block_tokens);
    const d1 = try block_hash.chainBlockDigest(rev, 1, d0, prefix[block_tokens .. 2 * block_tokens], block_tokens);
    const d2 = try block_hash.chainBlockDigest(rev, 1, d1, prefix[2 * block_tokens .. 3 * block_tokens], block_tokens);
    for (index.arena, 0..) |slot, i| {
        if (slot.active and std.mem.eql(u8, &slot.entry.chain_digest, &d2)) {
            radix.lru_heap.forceUnpinnedForTest(&index, @intCast(i), 1);
        }
    }

    _ = try index.insertPrefix(insertParams(&filler_a, rev, 1, &[_]u64{40}, 10));
    _ = try index.insertPrefix(insertParams(&filler_b, rev, 1, &[_]u64{50}, 11));

    const ins = try index.insertPrefix(insertParams(&prefix, rev, 1, &[_]u64{ 110, 120, 999 }, 20));
    try testing.expectEqual(@as(u32, 1), ins.reused_blocks);
    try testing.expectEqual(@as(u32, 2), ins.inserted_blocks);
    try testing.expectEqual(@as(u32, 2), ins.evicted_blocks);

    var ids: [3]u64 = @splat(0);
    const m = try index.longestMatch(matchParams(&prefix, rev, 1), &ids);
    try testing.expectEqual(@as(u32, 3), m.matched_blocks);
    try testing.expectEqualSlices(u64, &[_]u64{ 110, 120, 30 }, &ids);
}

test "a reused unpinned block's refreshed tick governs eviction order" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x91);

    var index = try radix.PrefixIndex.init(gpa, .{
        .block_tokens = block_tokens,
        .max_entries = 3,
        .evict_on_insert = true,
    });
    defer index.deinit(gpa);

    var first: [block_tokens]u32 = undefined;
    var second: [block_tokens]u32 = undefined;
    var third: [block_tokens]u32 = undefined;
    fillDeterministicTokens(&first, 0xA001);
    fillDeterministicTokens(&second, 0xA002);
    fillDeterministicTokens(&third, 0xA003);

    _ = try index.insertPrefix(insertParams(&first, rev, 1, &[_]u64{10}, 1));
    _ = try index.insertPrefix(insertParams(&second, rev, 1, &[_]u64{20}, 2));
    // Re-inserting `first` touches it past `second`; the next eviction must take `second`.
    _ = try index.insertPrefix(insertParams(&first, rev, 1, &[_]u64{10}, 3));

    var evicted: [1]u64 = @splat(0);
    try testing.expectEqual(@as(u32, 1), index.evictLruUnpinned(1, &evicted));
    try testing.expectEqualSlices(u64, &[_]u64{20}, &evicted);
    try testing.expectEqual(@as(u32, 1), index.stats().live_entries);
    try testing.expectEqual(@as(u32, 1), index.stats().unpinned_entries);

    // The refreshed entry stays a verified prefix match after the eviction.
    var ids: [1]u64 = @splat(0);
    const m = try index.longestMatch(matchParams(&first, rev, 1), &ids);
    try testing.expectEqual(@as(u32, 1), m.matched_blocks);
    try testing.expectEqualSlices(u64, &[_]u64{10}, &ids);
}
