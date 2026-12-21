//! Host tests proving bit-exact async prefix hashing, chunked binary-search lookup, and RLE null codec.
const std = @import("std");
const testing = std.testing;
const prefix_index = @import("root.zig");
const async_hash = @import("async_hash.zig");
const block_hash = @import("block_hash.zig");
const radix = @import("radix.zig");

fn makeDigest(tag: u8) block_hash.Digest {
    var d: block_hash.Digest = undefined;
    for (&d, 0..) |*byte, i| byte.* = tag ^ @as(u8, @truncate(i *% 37 +% 13));
    return d;
}

fn fillTokens(buf: []u32, seed: u64) void {
    var s: u64 = seed ^ 0x9e3779b97f4a7c15;
    for (buf) |*tok| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        tok.* = @truncate((s >> 32) ^ s);
    }
}

test "async worker hashes chained SHA-256 prefix blocks bit-exact with sync block_hash off main thread" {
    const gpa = testing.allocator;
    const io = testing.io;
    var hasher = try async_hash.AsyncPrefixHasher.init(gpa, io, .{ .queue_capacity = 8 });
    defer hasher.deinit();

    const scope = block_hash.PrefixScope{
        .weight_revision_sha = makeDigest(0x41),
        .kv_format_id = 3,
        .block_tokens = 64,
    };
    const num_blocks: u32 = 256;
    const tokens = try gpa.alloc(u32, @as(usize, num_blocks) * 64 + 19);
    defer gpa.free(tokens);
    fillTokens(tokens, 0x1001);

    const sync_chain = try gpa.alloc(block_hash.Digest, num_blocks);
    defer gpa.free(sync_chain);
    const sync_slice = try gpa.alloc(block_hash.Digest, num_blocks);
    defer gpa.free(sync_slice);
    const sync_n = try block_hash.chainPrefixDigests(tokens, scope, sync_chain, sync_slice);
    try testing.expectEqual(num_blocks, sync_n);

    try hasher.submit(42, scope, tokens, true);
    var res = hasher.waitNext() orelse return error.TestUnexpectedResult;
    defer res.deinit(gpa);

    try testing.expectEqual(@as(u64, 42), res.job_id);
    try testing.expectEqual(@as(?block_hash.HashError, null), res.err);
    try testing.expectEqual(num_blocks, res.block_count);
    try testing.expectEqualSlices(block_hash.Digest, sync_chain, res.chain_digests);
    try testing.expectEqualSlices(block_hash.Digest, sync_slice, res.slice_digests.?);

    const caller_tid: u64 = @intCast(std.Thread.getCurrentId());
    try testing.expect(hasher.workerThreadId() != 0);
    try testing.expect(hasher.workerThreadId() != caller_tid);
    try testing.expectEqual(@as(u64, 1), hasher.jobs_completed.load(.acquire));
    try testing.expectEqual(@as(u64, num_blocks), hasher.blocks_hashed.load(.acquire));
}

test "async worker enforces bounded ring backpressure and preserves FIFO bit-exact batches" {
    const gpa = testing.allocator;
    const io = testing.io;
    try testing.expectError(
        error.InvalidQueueCapacity,
        async_hash.AsyncPrefixHasher.init(gpa, io, .{ .queue_capacity = 0 }),
    );
    try testing.expectError(
        error.InvalidQueueCapacity,
        async_hash.AsyncPrefixHasher.init(gpa, io, .{ .queue_capacity = 3 }),
    );

    var hasher = try async_hash.AsyncPrefixHasher.init(gpa, io, .{ .queue_capacity = 4 });
    defer hasher.deinit();

    const scope = block_hash.PrefixScope{
        .weight_revision_sha = makeDigest(0x55),
        .kv_format_id = 9,
        .block_tokens = 16,
    };
    var batch_tokens: [6][128]u32 = undefined;
    for (&batch_tokens, 0..) |*buf, i| fillTokens(buf, 0x2000 + @as(u64, i));

    var submitted: usize = 0;
    var received: usize = 0;
    while (submitted < batch_tokens.len) {
        hasher.submit(100 + @as(u64, submitted), scope, &batch_tokens[submitted], false) catch |err| {
            try testing.expectEqual(error.QueueFull, err);
            var done = hasher.waitNext() orelse return error.TestUnexpectedResult;
            defer done.deinit(gpa);
            var exp: [8]block_hash.Digest = undefined;
            _ = try block_hash.chainPrefixDigests(&batch_tokens[received], scope, &exp, null);
            try testing.expectEqual(100 + @as(u64, received), done.job_id);
            try testing.expectEqualSlices(block_hash.Digest, &exp, done.chain_digests);
            received += 1;
            continue;
        };
        submitted += 1;
    }
    while (received < batch_tokens.len) : (received += 1) {
        var done = hasher.waitNext() orelse return error.TestUnexpectedResult;
        defer done.deinit(gpa);
        var exp: [8]block_hash.Digest = undefined;
        _ = try block_hash.chainPrefixDigests(&batch_tokens[received], scope, &exp, null);
        try testing.expectEqual(100 + @as(u64, received), done.job_id);
        try testing.expectEqualSlices(block_hash.Digest, &exp, done.chain_digests);
    }
}

test "chunkedPrefixLookup(chunk=16) binary search matches longestMatch and fails closed on holes" {
    const gpa = testing.allocator;
    const scope = block_hash.PrefixScope{
        .weight_revision_sha = makeDigest(0x77),
        .kv_format_id = 4,
        .block_tokens = 16,
    };
    const total_blocks: u32 = 1024;
    var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = 16, .max_entries = total_blocks + 8 });
    defer index.deinit(gpa);

    const prompt = try gpa.alloc(u32, @as(usize, total_blocks) * 16);
    defer gpa.free(prompt);
    fillTokens(prompt, 0x7777);

    const phys = try gpa.alloc(u64, total_blocks);
    defer gpa.free(phys);
    for (phys, 0..) |*id, i| id.* = 5000 + @as(u64, i);

    _ = try index.insertPrefix(.{
        .tokens = prompt,
        .weight_revision_sha = scope.weight_revision_sha,
        .kv_format_id = scope.kv_format_id,
        .physical_block_ids = phys,
    });

    const edited = try gpa.dupe(u32, prompt);
    defer gpa.free(edited);
    const cut_block: u32 = 711;
    edited[@as(usize, cut_block) * 16 + 3] ^= 0xFF;

    const chains = try gpa.alloc(block_hash.Digest, total_blocks);
    defer gpa.free(chains);
    const slices = try gpa.alloc(block_hash.Digest, total_blocks);
    defer gpa.free(slices);
    _ = try block_hash.chainPrefixDigests(edited, scope, chains, slices);

    const out_ids = try gpa.alloc(u64, total_blocks);
    defer gpa.free(out_ids);
    const lookup = try async_hash.chunkedPrefixLookup(
        &index,
        chains,
        slices,
        scope,
        async_hash.default_lookup_chunk,
        out_ids,
    );
    try testing.expectEqual(cut_block, lookup.matched_blocks);
    try testing.expectEqual(@as(usize, cut_block) * 16, lookup.matched_tokens);
    try testing.expectEqual(cut_block, lookup.physical_block_ids_written);
    try testing.expect(!lookup.hole_truncated);
    try testing.expect(!lookup.collision_detected);
    try testing.expect(lookup.binary_search_probes <= 16);
    try testing.expectEqualSlices(u64, phys[0..cut_block], out_ids[0..cut_block]);

    // Compare against linear longestMatch for exact parity.
    const ref_ids = try gpa.alloc(u64, total_blocks);
    defer gpa.free(ref_ids);
    const ref = try index.longestMatch(.{
        .tokens = edited,
        .weight_revision_sha = scope.weight_revision_sha,
        .kv_format_id = scope.kv_format_id,
    }, ref_ids);
    try testing.expectEqual(ref.matched_blocks, lookup.matched_blocks);
    try testing.expectEqualSlices(u64, ref_ids[0..ref.matched_blocks], out_ids[0..lookup.matched_blocks]);

    // Pin blocks 0..63, then evict block 64 (oldest unpinned) to create an interior hole.
    var pin_ids: [64]u64 = undefined;
    _ = try index.acquirePrefix(.{
        .tokens = edited,
        .weight_revision_sha = scope.weight_revision_sha,
        .kv_format_id = scope.kv_format_id,
    }, &pin_ids, null);
    _ = index.evictLruUnpinned(1, null);
    const after_hole = try async_hash.chunkedPrefixLookup(
        &index,
        chains,
        slices,
        scope,
        async_hash.default_lookup_chunk,
        out_ids,
    );
    try testing.expectEqual(@as(u32, 64), after_hole.matched_blocks);
    try testing.expect(after_hole.hole_truncated);
    try testing.expect(!after_hole.collision_detected);
    _ = try index.releasePrefix(.{
        .tokens = edited,
        .weight_revision_sha = scope.weight_revision_sha,
        .kv_format_id = scope.kv_format_id,
    }, 64);

    // Evicting all remaining unpinned blocks removes block 0 and fails closed with 0 matched blocks.
    _ = index.evictLruUnpinned(total_blocks, null);
    const after_evict = try async_hash.chunkedPrefixLookup(
        &index,
        chains,
        slices,
        scope,
        async_hash.default_lookup_chunk,
        out_ids,
    );
    try testing.expectEqual(@as(u32, 0), after_evict.matched_blocks);
}

test "RLE null-block codec compresses sparse arrays and round-trips bit-exact" {
    const gpa = testing.allocator;
    var input: [512]?u64 = @splat(null);
    input[0] = 10;
    input[1] = 11;
    input[200] = 2000;
    input[201] = 2001;
    input[511] = 9999;

    const encoded = try async_hash.encodeRleNullBlocks(gpa, &input);
    defer gpa.free(encoded);
    try testing.expectEqual(@as(usize, 7), encoded.len);
    try testing.expectEqual(@as(usize, input.len), try async_hash.decodedRleLength(encoded));

    var decoded: [512]?u64 = undefined;
    const n = try async_hash.decodeRleNullBlocks(encoded, &decoded);
    try testing.expectEqual(@as(usize, 512), n);
    try testing.expectEqualSlices(?u64, &input, &decoded);

    const bad = [_]async_hash.RleSegment{.{ .null_run = 0 }};
    try testing.expectError(error.InvalidRleStream, async_hash.decodedRleLength(&bad));
    var tiny: [4]?u64 = undefined;
    try testing.expectError(error.BufferTooSmall, async_hash.decodeRleNullBlocks(encoded, &tiny));
}

test "chunkedPrefixLookup full-prefix hits below, at, and above chunk boundaries and maxInt chunk_size" {
    const gpa = testing.allocator;
    const scope = block_hash.PrefixScope{
        .weight_revision_sha = makeDigest(0x88),
        .kv_format_id = 6,
        .block_tokens = 16,
    };

    const lengths = [_]u32{ 1, 2, 15, 16, 17, 32, 33 };
    const chunks = [_]u32{ 1, 4, async_hash.default_lookup_chunk, std.math.maxInt(u32) };

    for (lengths) |n_blocks| {
        var index = try radix.PrefixIndex.init(gpa, .{ .block_tokens = 16, .max_entries = n_blocks + 4 });
        defer index.deinit(gpa);

        const prompt = try gpa.alloc(u32, @as(usize, n_blocks) * 16);
        defer gpa.free(prompt);
        fillTokens(prompt, 0x8800 + @as(u64, n_blocks));

        const phys = try gpa.alloc(u64, n_blocks);
        defer gpa.free(phys);
        for (phys, 0..) |*id, i| id.* = 7000 + @as(u64, i);

        _ = try index.insertPrefix(.{
            .tokens = prompt,
            .weight_revision_sha = scope.weight_revision_sha,
            .kv_format_id = scope.kv_format_id,
            .physical_block_ids = phys,
        });

        const chains = try gpa.alloc(block_hash.Digest, n_blocks);
        defer gpa.free(chains);
        const slices = try gpa.alloc(block_hash.Digest, n_blocks);
        defer gpa.free(slices);
        _ = try block_hash.chainPrefixDigests(prompt, scope, chains, slices);

        const out_ids = try gpa.alloc(u64, n_blocks);
        defer gpa.free(out_ids);

        for (chunks) |chunk_sz| {
            @memset(out_ids, 0);
            const full = try async_hash.chunkedPrefixLookup(&index, chains, slices, scope, chunk_sz, out_ids);
            try testing.expectEqual(n_blocks, full.matched_blocks);
            try testing.expectEqual(@as(usize, n_blocks) * 16, full.matched_tokens);
            try testing.expectEqual(n_blocks, full.physical_block_ids_written);
            try testing.expect(!full.hole_truncated and !full.collision_detected);
            try testing.expectEqualSlices(u64, phys, out_ids);
        }

        // Also test a last-block mismatch when n_blocks >= 2 with default and maxInt chunk sizes.
        if (n_blocks >= 2) {
            const edited = try gpa.dupe(u32, prompt);
            defer gpa.free(edited);
            edited[@as(usize, n_blocks - 1) * 16] ^= 1;
            _ = try block_hash.chainPrefixDigests(edited, scope, chains, slices);
            for ([_]u32{ async_hash.default_lookup_chunk, std.math.maxInt(u32) }) |chunk_sz| {
                const partial = try async_hash.chunkedPrefixLookup(&index, chains, slices, scope, chunk_sz, out_ids);
                try testing.expectEqual(n_blocks - 1, partial.matched_blocks);
                try testing.expectEqualSlices(u64, phys[0 .. n_blocks - 1], out_ids[0 .. n_blocks - 1]);
            }
        }
    }
}
