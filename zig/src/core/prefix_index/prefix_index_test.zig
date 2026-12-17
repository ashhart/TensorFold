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

test "512K-token exact prefix match and mid-prompt edit at block 8000" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 64;
    const total_blocks: u32 = 8192;
    const total_tokens: usize = @as(usize, total_blocks) * @as(usize, block_tokens);
    const rev_a = makeDigest(0x11);
    const fmt_id: u32 = 7;

    var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = block_tokens, .max_entries = total_blocks + 8 });
    defer index.deinit(gpa);

    const prompt = try gpa.alloc(u32, total_tokens);
    defer gpa.free(prompt);
    fillDeterministicTokens(prompt, 0x5120_0001);

    const phys_ids = try gpa.alloc(u64, total_blocks);
    defer gpa.free(phys_ids);
    for (phys_ids, 0..) |*id, i| id.* = 10_000 + @as(u64, i);

    const ins = try index.insertPrefix(insertParams(prompt, rev_a, fmt_id, phys_ids, null));
    try testing.expectEqual(total_blocks, ins.total_blocks);
    try testing.expectEqual(total_blocks, ins.inserted_blocks);
    try testing.expectEqual(@as(u32, 0), ins.reused_blocks);

    const matched_ids = try gpa.alloc(u64, total_blocks);
    defer gpa.free(matched_ids);

    const full_match = try index.longestMatch(matchParams(prompt, rev_a, fmt_id), matched_ids);
    try testing.expectEqual(total_blocks, full_match.matched_blocks);
    try testing.expectEqual(total_tokens, full_match.matched_tokens);
    try testing.expectEqual(total_blocks, full_match.physical_block_ids_written);
    try testing.expect(!full_match.truncated_by_output_cap);
    try testing.expect(!full_match.collision_detected);
    try testing.expectEqual(@as(?u32, null), full_match.collision_block_index);
    try testing.expectEqual(total_blocks, full_match.accounting.blocks_hashed);
    try testing.expectEqual(total_blocks, full_match.accounting.lookup_steps);
    try testing.expect(full_match.accounting.hash_probes >= total_blocks);
    try testing.expectEqual(total_blocks, full_match.accounting.blocks_verified);
    try testing.expectEqual(total_tokens, full_match.accounting.tokens_compared);
    try testing.expectEqualSlices(u64, phys_ids, matched_ids);

    const edit_block: u32 = 8000;
    const edited = try gpa.dupe(u32, prompt);
    defer gpa.free(edited);
    edited[@as(usize, edit_block) * @as(usize, block_tokens) + 19] ^= 0x1;

    @memset(matched_ids, 0);
    const edit_match = try index.longestMatch(matchParams(edited, rev_a, fmt_id), matched_ids);
    try testing.expectEqual(edit_block, edit_match.matched_blocks);
    try testing.expectEqual(@as(usize, edit_block) * @as(usize, block_tokens), edit_match.matched_tokens);
    try testing.expectEqual(edit_block, edit_match.physical_block_ids_written);
    try testing.expect(!edit_match.collision_detected);
    try testing.expectEqual(edit_block + 1, edit_match.accounting.blocks_hashed);
    try testing.expectEqual(edit_block + 1, edit_match.accounting.lookup_steps);
    try testing.expectEqual(edit_block, edit_match.accounting.blocks_verified);
    try testing.expectEqual(@as(usize, edit_block) * @as(usize, block_tokens), edit_match.accounting.tokens_compared);
    try testing.expectEqualSlices(u64, phys_ids[0..edit_block], matched_ids[0..edit_block]);

    const branch_len: u32 = edit_block + 4;
    const branch_phys = try gpa.alloc(u64, branch_len);
    defer gpa.free(branch_phys);
    @memcpy(branch_phys[0..edit_block], phys_ids[0..edit_block]);
    for (branch_phys[edit_block..], 0..) |*id, j| id.* = 90_000 + @as(u64, j);

    const branch_tokens = edited[0 .. @as(usize, branch_len) * @as(usize, block_tokens)];
    const branch_ins = try index.insertPrefix(insertParams(branch_tokens, rev_a, fmt_id, branch_phys, null));
    try testing.expectEqual(edit_block, branch_ins.reused_blocks);
    try testing.expectEqual(@as(u32, 4), branch_ins.inserted_blocks);

    const branch_match = try index.longestMatch(matchParams(branch_tokens, rev_a, fmt_id), matched_ids[0..branch_len]);
    try testing.expectEqual(branch_len, branch_match.matched_blocks);
    try testing.expectEqualSlices(u64, branch_phys, matched_ids[0..branch_len]);
}

test "planted synthetic digest collision fails closed and truncates to last verified block" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 64;
    const rev = makeDigest(0x22);
    const fmt_id: u32 = 3;

    var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = block_tokens, .max_entries = 16 });
    defer index.deinit(gpa);

    var tokens: [5 * block_tokens]u32 = undefined;
    fillDeterministicTokens(&tokens, 0xC011_1510);

    var chain_digests: [5]prefix_index.Digest = undefined;
    var slice_digests: [5]prefix_index.Digest = undefined;
    const count = try block_hash.chainPrefixDigests(
        &tokens,
        .{ .weight_revision_sha = rev, .kv_format_id = fmt_id, .block_tokens = block_tokens },
        &chain_digests,
        &slice_digests,
    );
    try testing.expectEqual(@as(u32, 5), count);

    const valid_phys = [_]u64{ 101, 102, 103 };
    _ = try index.insertPrefix(insertParams(tokens[0 .. 3 * block_tokens], rev, fmt_id, &valid_phys, 10));

    var forged_block3: [block_tokens]u32 = undefined;
    @memcpy(&forged_block3, tokens[3 * block_tokens .. 4 * block_tokens]);
    const mismatch_offset: usize = 37;
    forged_block3[mismatch_offset] ^= 0x8000_0001;
    const forged_slice_digest = try block_hash.tokenSliceDigest(&forged_block3, block_tokens);

    try index.plantSyntheticCollisionForTest(.{
        .chain_digest = chain_digests[3],
        .parent_digest = chain_digests[2],
        .weight_revision_sha = rev,
        .kv_format_id = fmt_id,
        .physical_block_id = 999,
        .depth_blocks = 4,
        .ref_count = 0,
        .last_touch_tick = 11,
        .token_slice_digest = forged_slice_digest,
    }, &forged_block3);
    try index.plantSyntheticCollisionForTest(.{
        .chain_digest = chain_digests[4],
        .parent_digest = chain_digests[3],
        .weight_revision_sha = rev,
        .kv_format_id = fmt_id,
        .physical_block_id = 1000,
        .depth_blocks = 5,
        .ref_count = 0,
        .last_touch_tick = 12,
        .token_slice_digest = slice_digests[4],
    }, tokens[4 * block_tokens .. 5 * block_tokens]);

    var out_ids: [5]u64 = @splat(0);
    const match = try index.longestMatch(matchParams(&tokens, rev, fmt_id), &out_ids);
    try testing.expect(match.collision_detected);
    try testing.expectEqual(@as(?u32, 3), match.collision_block_index);
    try testing.expectEqual(@as(u32, 3), match.matched_blocks);
    try testing.expectEqual(@as(usize, 3 * block_tokens), match.matched_tokens);
    try testing.expectEqual(@as(u32, 4), match.accounting.lookup_steps);
    try testing.expectEqual(@as(u32, 3), match.accounting.blocks_verified);
    try testing.expectEqual(@as(usize, 3 * block_tokens + mismatch_offset + 1), match.accounting.tokens_compared);
    try testing.expectEqualSlices(u64, &valid_phys, out_ids[0..3]);

    var acq_ids: [5]u64 = @splat(0);
    const acq = try index.acquirePrefix(matchParams(&tokens, rev, fmt_id), &acq_ids, 20);
    try testing.expect(acq.collision_detected);
    try testing.expectEqual(@as(u32, 3), acq.matched_blocks);
    try testing.expectEqual(@as(u32, 1), index.getEntry(chain_digests[2]).?.ref_count);
    try testing.expectEqual(@as(u32, 0), index.getEntry(chain_digests[3]).?.ref_count);

    const all_phys = [_]u64{ 101, 102, 103, 104, 105 };
    try testing.expectError(error.DigestCollision, index.insertPrefix(insertParams(&tokens, rev, fmt_id, &all_phys, null)));

    const stored_slices = [_][]const u32{
        tokens[0..block_tokens],
        tokens[block_tokens .. 2 * block_tokens],
        tokens[2 * block_tokens .. 3 * block_tokens],
        &forged_block3,
        tokens[4 * block_tokens .. 5 * block_tokens],
    };
    const exact = try block_hash.verifyExactPrefixTokens(&tokens, 5, block_tokens, &stored_slices, null);
    try testing.expectEqual(@as(u32, 3), exact.matched_blocks);
    try testing.expectEqual(@as(usize, 3 * block_tokens), exact.matched_tokens);
    try testing.expectEqual(@as(?u32, 3), exact.mismatch_block_index);
    try testing.expectEqual(@as(?usize, mismatch_offset), exact.mismatch_token_offset);

    var bad_slice_digests = slice_digests;
    bad_slice_digests[2][0] ^= 0xFF;
    const honest_slices = [_][]const u32{
        tokens[0..block_tokens],
        tokens[block_tokens .. 2 * block_tokens],
        tokens[2 * block_tokens .. 3 * block_tokens],
    };
    const digest_check = try block_hash.verifyExactPrefixTokens(
        &tokens,
        3,
        block_tokens,
        &honest_slices,
        &bad_slice_digests,
    );
    try testing.expectEqual(@as(u32, 2), digest_check.matched_blocks);
    try testing.expectEqual(@as(?u32, 2), digest_check.mismatch_block_index);
}

test "weight revision and kv_format_id isolation plus structural defense in depth" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 32;
    const rev_a = makeDigest(0x31);
    const rev_b = makeDigest(0x32);

    var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = block_tokens, .max_entries = 16 });
    defer index.deinit(gpa);

    var tokens: [4 * block_tokens]u32 = undefined;
    fillDeterministicTokens(&tokens, 0x1501_A7E0);
    const phys = [_]u64{ 501, 502, 503, 504 };
    _ = try index.insertPrefix(insertParams(&tokens, rev_a, 1, &phys, null));

    var out: [4]u64 = undefined;
    const wrong_rev = try index.longestMatch(matchParams(&tokens, rev_b, 1), &out);
    try testing.expectEqual(@as(u32, 0), wrong_rev.matched_blocks);
    try testing.expectEqual(@as(usize, 0), wrong_rev.matched_tokens);
    try testing.expectEqual(@as(u32, 1), wrong_rev.accounting.lookup_steps);
    try testing.expectEqual(@as(usize, 0), wrong_rev.accounting.tokens_compared);

    const wrong_fmt = try index.longestMatch(matchParams(&tokens, rev_a, 2), &out);
    try testing.expectEqual(@as(u32, 0), wrong_fmt.matched_blocks);
    try testing.expectEqual(@as(usize, 0), wrong_fmt.matched_tokens);
    try testing.expectEqual(@as(u32, 1), wrong_fmt.accounting.lookup_steps);
    try testing.expectEqual(@as(usize, 0), wrong_fmt.accounting.tokens_compared);

    const b0_rev_b = try block_hash.chainBlockDigest(rev_b, 1, block_hash.zero_digest, tokens[0..block_tokens], block_tokens);
    const b0_slice = try block_hash.tokenSliceDigest(tokens[0..block_tokens], block_tokens);
    try index.plantSyntheticCollisionForTest(.{
        .chain_digest = b0_rev_b,
        .parent_digest = block_hash.zero_digest,
        .weight_revision_sha = rev_a,
        .kv_format_id = 1,
        .physical_block_id = 888,
        .depth_blocks = 1,
        .ref_count = 0,
        .last_touch_tick = 5,
        .token_slice_digest = b0_slice,
    }, tokens[0..block_tokens]);

    const planted = try index.longestMatch(matchParams(&tokens, rev_b, 1), &out);
    try testing.expect(planted.collision_detected);
    try testing.expectEqual(@as(u32, 0), planted.matched_blocks);
    try testing.expectEqual(@as(usize, 0), planted.matched_tokens);
}

test "refcount acquire release and active pin eviction protection" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x44);

    var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = block_tokens, .max_entries = 8 });
    defer index.deinit(gpa);

    var tokens: [3 * block_tokens]u32 = undefined;
    fillDeterministicTokens(&tokens, 0xA11C_0001);
    const phys = [_]u64{ 10, 20, 30 };
    _ = try index.insertPrefix(insertParams(&tokens, rev, 4, &phys, 1));

    const mp = matchParams(&tokens, rev, 4);
    var acq_ids: [3]u64 = undefined;
    try testing.expectEqual(@as(u32, 3), (try index.acquirePrefix(mp, &acq_ids, 5)).matched_blocks);
    try testing.expectEqual(@as(u32, 3), (try index.acquirePrefix(mp, &acq_ids, 6)).matched_blocks);
    try testing.expectEqual(@as(u32, 3), index.stats().pinned_entries);
    try testing.expectEqual(@as(u32, 0), index.evictLruUnpinned(3, null));

    try testing.expectEqual(@as(u32, 3), try index.releasePrefix(mp, 3));
    try testing.expectEqual(@as(u32, 3), index.stats().pinned_entries);
    try testing.expectEqual(@as(u32, 0), index.evictLruUnpinned(3, null));

    try testing.expectEqual(@as(u32, 2), try index.releasePrefix(mp, 2));
    try testing.expectEqual(@as(u32, 1), index.stats().pinned_entries);
    try testing.expectEqual(@as(u32, 2), index.stats().unpinned_entries);

    try testing.expectError(error.RefCountUnderflow, index.releasePrefix(mp, 3));
    try testing.expectEqual(@as(u32, 1), index.stats().pinned_entries);

    var evicted: [3]u64 = @splat(0);
    try testing.expectEqual(@as(u32, 2), index.evictLruUnpinned(3, &evicted));
    try testing.expectEqualSlices(u64, &[_]u64{ 10, 20 }, evicted[0..2]);
    try testing.expectEqual(@as(u32, 1), index.stats().live_entries);
    try testing.expectError(error.BlockNotFound, index.releasePrefix(mp, 3));
}

test "bounded capacity deterministic LRU eviction tie-break and tombstone rehash" {
    const gpa = testing.allocator;
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x55);

    var index = try radix.PrefixIndex.init(gpa, .{
        .block_tokens = block_tokens,
        .max_entries = 4,
        .evict_on_insert = false,
    });
    defer index.deinit(gpa);

    var prompts: [5][block_tokens]u32 = undefined;
    for (&prompts, 0..) |*p, i| fillDeterministicTokens(p, 0xB000 + @as(u64, i) * 97);

    _ = try index.insertPrefix(insertParams(&prompts[0], rev, 1, &[_]u64{400}, 10));
    _ = try index.insertPrefix(insertParams(&prompts[1], rev, 1, &[_]u64{200}, 10));
    _ = try index.insertPrefix(insertParams(&prompts[2], rev, 1, &[_]u64{50}, 20));
    _ = try index.insertPrefix(insertParams(&prompts[3], rev, 1, &[_]u64{300}, 10));

    try testing.expectError(error.IndexFull, index.insertPrefix(insertParams(&prompts[4], rev, 1, &[_]u64{500}, 30)));
    try testing.expectEqual(@as(u32, 4), index.stats().live_entries);

    var evicted: [4]u64 = undefined;
    try testing.expectEqual(@as(u32, 4), index.evictLruUnpinned(4, &evicted));
    try testing.expectEqualSlices(u64, &[_]u64{ 200, 300, 400, 50 }, &evicted);
    try testing.expectEqual(@as(u32, 0), index.stats().live_entries);
    try testing.expect(index.stats().rehash_count >= 1);

    var auto_idx = try radix.PrefixIndex.init(gpa, .{
        .block_tokens = block_tokens,
        .max_entries = 2,
        .evict_on_insert = true,
    });
    defer auto_idx.deinit(gpa);

    _ = try auto_idx.insertPrefix(insertParams(&prompts[0], rev, 1, &[_]u64{11}, 1));
    _ = try auto_idx.insertPrefix(insertParams(&prompts[1], rev, 1, &[_]u64{22}, 2));
    _ = try auto_idx.acquirePrefix(matchParams(&prompts[0], rev, 1), null, 3);
    _ = try auto_idx.acquirePrefix(matchParams(&prompts[1], rev, 1), null, 4);

    try testing.expectError(
        error.AllEntriesPinned,
        auto_idx.insertPrefix(insertParams(&prompts[2], rev, 1, &[_]u64{33}, 5)),
    );

    _ = try auto_idx.releasePrefix(matchParams(&prompts[1], rev, 1), 1);
    const ins_evict = try auto_idx.insertPrefix(insertParams(&prompts[2], rev, 1, &[_]u64{33}, 6));
    try testing.expectEqual(@as(u32, 1), ins_evict.evicted_blocks);
    try testing.expectEqual(@as(u32, 1), ins_evict.inserted_blocks);
    try testing.expectEqual(@as(u32, 2), auto_idx.stats().live_entries);
}

test "negative controls block sizes overflow zero-block and repeatability" {
    const gpa = testing.allocator;
    const rev = makeDigest(0x66);

    for ([_]u32{ 0, 1, 8, 15, 24, 48, 1025, 2048 }) |bad_width| {
        try testing.expect(!block_hash.isValidBlockTokens(bad_width));
        try testing.expectError(
            error.InvalidBlockSize,
            radix.PrefixIndex.init(gpa, .{ .block_tokens = bad_width, .max_entries = 4 }),
        );
    }
    for ([_]u32{ 16, 32, 64, 128, 256, 512, 1024 }) |good_width| {
        try testing.expect(block_hash.isValidBlockTokens(good_width));
    }

    try testing.expectError(
        error.InvalidCapacity,
        radix.PrefixIndex.init(gpa, .{ .block_tokens = 16, .max_entries = 0 }),
    );
    try testing.expectError(
        error.CapacityOverflow,
        radix.PrefixIndex.init(gpa, .{ .block_tokens = 64, .max_entries = std.math.maxInt(u32) }),
    );

    var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = 32, .max_entries = 8 });
    defer index.deinit(gpa);

    var short_tokens: [31]u32 = undefined;
    fillDeterministicTokens(&short_tokens, 0x7777);
    try testing.expectEqual(@as(u32, 0), (try index.insertPrefix(insertParams(&[_]u32{}, rev, 1, &.{}, null))).total_blocks);
    try testing.expectEqual(@as(u32, 0), (try index.insertPrefix(insertParams(&short_tokens, rev, 1, &.{}, null))).total_blocks);
    const short_match = try index.longestMatch(matchParams(&short_tokens, rev, 1), null);
    try testing.expectEqual(@as(u32, 0), short_match.matched_blocks);
    try testing.expectEqual(@as(u32, 0), short_match.accounting.lookup_steps);

    var two_blocks: [64]u32 = undefined;
    fillDeterministicTokens(&two_blocks, 0x8888);
    try testing.expectError(error.BlockIdSliceTooShort, index.insertPrefix(insertParams(&two_blocks, rev, 1, &[_]u64{1}, null)));
    try testing.expectError(error.InvalidBlockCount, index.releasePrefix(matchParams(&two_blocks, rev, 1), 3));

    var ref_digest: ?prefix_index.Digest = null;
    for (0..16) |_| {
        const d0 = try block_hash.chainBlockDigest(rev, 9, block_hash.zero_digest, two_blocks[0..32], 32);
        const d1 = try block_hash.chainBlockDigest(rev, 9, d0, two_blocks[32..64], 32);
        if (ref_digest) |expected| {
            try testing.expectEqualSlices(u8, &expected, &d1);
        } else {
            ref_digest = d1;
        }
    }
}

fn allocationFailureScenario(allocator: std.mem.Allocator) !void {
    const block_tokens: u32 = 16;
    const rev = makeDigest(0x7A);
    var index = try radix.PrefixIndex.init(allocator, .{
        .block_tokens = block_tokens,
        .max_entries = 8,
        .evict_on_insert = true,
    });
    defer index.deinit(allocator);

    var prompt: [3 * block_tokens]u32 = undefined;
    fillDeterministicTokens(&prompt, 0x000A_110C);
    const phys = [_]u64{ 71, 72, 73 };
    const ins = try index.insertPrefix(insertParams(&prompt, rev, 2, &phys, null));
    try testing.expectEqual(@as(u32, 3), ins.inserted_blocks);

    var out: [3]u64 = undefined;
    const matched = try index.acquirePrefix(matchParams(&prompt, rev, 2), &out, null);
    try testing.expectEqual(@as(u32, 3), matched.matched_blocks);
    try testing.expectEqualSlices(u64, &phys, &out);
    try testing.expectEqual(@as(u32, 3), try index.releasePrefix(matchParams(&prompt, rev, 2), 3));
    try testing.expectEqual(@as(u32, 3), index.evictLruUnpinned(3, null));
}

test "checkAllAllocationFailures leaves zero leaks across init and lifecycle" {
    try testing.checkAllAllocationFailures(testing.allocator, allocationFailureScenario, .{});
}
