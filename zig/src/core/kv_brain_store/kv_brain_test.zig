const std = @import("std");
const testing = std.testing;
const kv_brain = @import("root.zig");
const key_mod = kv_brain.key;
const store_mod = kv_brain.store;

fn sampleSeal(block_tokens: u32) kv_brain.BlockSeal {
    const arch = kv_brain.hashModelArch(.{
        .arch_tag = "tf-qwen-dense",
        .num_layers = 64,
        .num_kv_heads = 8,
        .head_dim = 128,
        .weight_format = .tfq,
    });
    const layout = kv_brain.hashKvLayout(.{
        .kv_dtype = .bf16,
        .page_stride_bytes = 65536,
        .block_tokens = block_tokens,
        .layout_version = 1,
    });
    const rope = kv_brain.hashLoopGearAndRope(.{
        .loop_gear = 2,
        .rope_theta_bits = @bitCast(@as(f64, 1_000_000.0)),
        .rope_scale_bits = @bitCast(@as(f64, 1.0)),
        .rope_dim = 128,
        .yarn_factor_bits = 0,
        .sliding_window = 0,
    });
    var weight_rev: kv_brain.Digest = undefined;
    for (&weight_rev, 0..) |*b, i| b.* = @intCast((i * 17 + 3) & 0xff);
    return .{
        .weight_revision_sha256 = weight_rev,
        .model_arch_hash = arch,
        .kv_layout_hash = layout,
        .loop_gear_and_rope_hash = rope,
        .block_tokens = block_tokens,
    };
}

fn fillTokens(buf: []u32, seed: u32) void {
    for (buf, 0..) |*tok, i| tok.* = seed + @as(u32, @intCast(i * 13 + 7));
}

fn makePayload(allocator: std.mem.Allocator, len: usize, tag: u8) ![]u8 {
    const buf = try allocator.alloc(u8, len);
    for (buf, 0..) |*b, i| b.* = @intCast((i * 31 + tag) & 0xff);
    return buf;
}

test "chain-key 1-bit sensitivity across seal fields, parent key, and every token" {
    const seal = sampleSeal(16);
    var tokens: [16]u32 = undefined;
    fillTokens(&tokens, 100);
    var parent: kv_brain.BlockKey = undefined;
    for (&parent, 0..) |*b, i| b.* = @intCast((i * 7 + 11) & 0xff);

    const base_key = try kv_brain.deriveBlockKey(seal, parent, &tokens);
    const repeat_key = try kv_brain.deriveBlockKey(seal, parent, &tokens);
    try testing.expectEqualSlices(u8, &base_key, &repeat_key);

    for (0..32) |byte_idx| {
        for (0..8) |bit_idx| {
            const mask: u8 = @as(u8, 1) << @intCast(bit_idx);

            var mod_weight = seal;
            mod_weight.weight_revision_sha256[byte_idx] ^= mask;
            const k_weight = try kv_brain.deriveBlockKey(mod_weight, parent, &tokens);
            try testing.expect(!std.mem.eql(u8, &base_key, &k_weight));

            var mod_arch = seal;
            mod_arch.model_arch_hash[byte_idx] ^= mask;
            const k_arch = try kv_brain.deriveBlockKey(mod_arch, parent, &tokens);
            try testing.expect(!std.mem.eql(u8, &base_key, &k_arch));

            var mod_layout = seal;
            mod_layout.kv_layout_hash[byte_idx] ^= mask;
            const k_layout = try kv_brain.deriveBlockKey(mod_layout, parent, &tokens);
            try testing.expect(!std.mem.eql(u8, &base_key, &k_layout));

            var mod_rope = seal;
            mod_rope.loop_gear_and_rope_hash[byte_idx] ^= mask;
            const k_rope = try kv_brain.deriveBlockKey(mod_rope, parent, &tokens);
            try testing.expect(!std.mem.eql(u8, &base_key, &k_rope));

            var mod_parent = parent;
            mod_parent[byte_idx] ^= mask;
            const k_parent = try kv_brain.deriveBlockKey(seal, mod_parent, &tokens);
            try testing.expect(!std.mem.eql(u8, &base_key, &k_parent));
        }
    }

    for (0..tokens.len) |tok_idx| {
        for ([_]u5{ 0, 1, 7, 15, 31 }) |bit_pos| {
            var mod_tokens = tokens;
            mod_tokens[tok_idx] ^= (@as(u32, 1) << bit_pos);
            const k_tok = try kv_brain.deriveBlockKey(seal, parent, &mod_tokens);
            try testing.expect(!std.mem.eql(u8, &base_key, &k_tok));
        }
    }

    var bad_seal = seal;
    bad_seal.block_tokens = 0;
    try testing.expectError(error.InvalidBlockSize, kv_brain.deriveBlockKey(bad_seal, parent, &tokens));
    try testing.expectError(error.BlockTokenCountMismatch, kv_brain.deriveBlockKey(seal, parent, tokens[0..15]));
}

test "spec hashers distinguish TFQ layout, dtype, loop gear, and RoPE changes" {
    const h_bf16 = kv_brain.hashKvLayout(.{ .kv_dtype = .bf16, .page_stride_bytes = 4096, .block_tokens = 32 });
    const h_f16 = kv_brain.hashKvLayout(.{ .kv_dtype = .f16, .page_stride_bytes = 4096, .block_tokens = 32 });
    const h_b64 = kv_brain.hashKvLayout(.{ .kv_dtype = .bf16, .page_stride_bytes = 4096, .block_tokens = 64 });
    try testing.expect(!std.mem.eql(u8, &h_bf16, &h_f16));
    try testing.expect(!std.mem.eql(u8, &h_bf16, &h_b64));

    const r1 = kv_brain.hashLoopGearAndRope(.{
        .loop_gear = 1,
        .rope_theta_bits = @bitCast(@as(f64, 500_000.0)),
        .rope_scale_bits = @bitCast(@as(f64, 1.0)),
        .rope_dim = 128,
    });
    const r2 = kv_brain.hashLoopGearAndRope(.{
        .loop_gear = 2,
        .rope_theta_bits = @bitCast(@as(f64, 500_000.0)),
        .rope_scale_bits = @bitCast(@as(f64, 1.0)),
        .rope_dim = 128,
    });
    const r3 = kv_brain.hashLoopGearAndRope(.{
        .loop_gear = 1,
        .rope_theta_bits = @bitCast(@as(f64, 1_000_000.0)),
        .rope_scale_bits = @bitCast(@as(f64, 1.0)),
        .rope_dim = 128,
    });
    try testing.expect(!std.mem.eql(u8, &r1, &r2));
    try testing.expect(!std.mem.eql(u8, &r1, &r3));

    const hex = key_mod.formatHex(r1);
    const parsed = try key_mod.parseHex(&hex);
    try testing.expectEqualSlices(u8, &r1, &parsed);
    try testing.expectError(error.InvalidHexLength, key_mod.parseHex("abcd"));
}

test "edit-prefix preservation and split-boundary guard across block sizes" {
    const gpa = testing.allocator;
    for ([_]u32{ 16, 32, 64, 256 }) |block_tokens| {
        const seal = sampleSeal(block_tokens);
        const total_tokens: usize = @as(usize, block_tokens) * 5 + 7;
        const prompt_a = try gpa.alloc(u32, total_tokens);
        defer gpa.free(prompt_a);
        const prompt_b = try gpa.alloc(u32, total_tokens);
        defer gpa.free(prompt_b);
        fillTokens(prompt_a, 1000);

        const edit_positions = [_]usize{
            0,
            block_tokens - 1,
            block_tokens,
            block_tokens * 2 + 5,
            block_tokens * 4 + block_tokens - 1,
            block_tokens * 5 + 2,
        };
        for (edit_positions) |k| {
            @memcpy(prompt_b, prompt_a);
            prompt_b[k] ^= 0x55aa;
            const match = try kv_brain.longestExactPrefixBlocks(seal, prompt_a, prompt_b);
            const expected_blocks = k / block_tokens;
            try testing.expectEqual(expected_blocks, match.matched_blocks);
            try testing.expectEqual(expected_blocks * block_tokens, match.matched_tokens);
            try testing.expectEqual(k, match.first_diff_token);
            try testing.expect(match.split_boundary_safe);

            const chain_a = try kv_brain.deriveBlockChain(gpa, seal, prompt_a);
            defer gpa.free(chain_a);
            const chain_b = try kv_brain.deriveBlockChain(gpa, seal, prompt_b);
            defer gpa.free(chain_b);
            for (0..expected_blocks) |i| {
                try testing.expectEqualSlices(u8, &chain_a[i], &chain_b[i]);
            }
            for (expected_blocks..chain_a.len) |i| {
                try testing.expect(!std.mem.eql(u8, &chain_a[i], &chain_b[i]));
            }
        }
    }

    const seal = sampleSeal(4);
    const cached = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };
    const byte_ends = [_]usize{ 3, 6, 9, 14, 18, 22, 26, 30, 34, 38, 42, 46 };
    const mid_token_split = try kv_brain.longestExactPrefixBlocksWithByteBoundary(seal, &cached, &cached, &byte_ends, 12);
    try testing.expectEqual(@as(usize, 0), mid_token_split.matched_blocks);
    try testing.expectEqual(@as(usize, 3), mid_token_split.first_diff_token);
    try testing.expect(!mid_token_split.split_boundary_safe);

    const exact_boundary = try kv_brain.longestExactPrefixBlocksWithByteBoundary(seal, &cached, &cached, &byte_ends, 14);
    try testing.expectEqual(@as(usize, 1), exact_boundary.matched_blocks);
    try testing.expect(exact_boundary.split_boundary_safe);

    const merged_boundary_edited = [_]u32{ 10, 11, 12, 999, 14, 15, 16, 17, 18, 19, 20, 21 };
    const merged_check = try kv_brain.longestExactPrefixBlocksWithByteBoundary(
        seal,
        &cached,
        &merged_boundary_edited,
        &byte_ends,
        14,
    );
    try testing.expectEqual(@as(usize, 0), merged_check.matched_blocks);
    try testing.expectEqual(@as(usize, 3), merged_check.first_diff_token);
}

test "cross-restart edit-prefix preservation and weight-revision isolation" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const block_tokens: u32 = 16;
    const seal = sampleSeal(block_tokens);
    var prompt_a: [block_tokens * 5 + 4]u32 = undefined;
    fillTokens(&prompt_a, 42);
    const chain_a = try kv_brain.deriveBlockChain(gpa, seal, &prompt_a);
    defer gpa.free(chain_a);

    var expected_payloads: [5][]u8 = undefined;
    for (0..5) |i| expected_payloads[i] = try makePayload(gpa, 256 + i * 32, @intCast(i + 1));
    defer for (expected_payloads) |p| gpa.free(p);

    {
        var store = try kv_brain.Store.openAt(gpa, io, tmp.dir, "kv_brain_restart", .{ .max_bytes = 64 * 1024 });
        defer store.deinit();
        for (chain_a, 0..) |blk_key, i| {
            try testing.expectEqual(kv_brain.PutStatus.stored, try store.put(blk_key, expected_payloads[i]));
        }
        try testing.expectEqual(@as(usize, 5), store.blockCount());
        try testing.expectEqual(@as(u64, 5), store.telemetry.writes);
    }

    {
        var reopened = try kv_brain.Store.openAt(gpa, io, tmp.dir, "kv_brain_restart", .{ .max_bytes = 64 * 1024 });
        defer reopened.deinit();
        try testing.expectEqual(@as(usize, 5), reopened.blockCount());

        var prompt_b = prompt_a;
        const edit_k: usize = block_tokens * 3 + 5;
        prompt_b[edit_k] ^= 0x1;

        var restored = try reopened.restorePrefixChain(gpa, seal, &prompt_b);
        defer restored.deinit();
        try testing.expectEqual(@as(usize, 3), restored.preserved_blocks);
        try testing.expectEqual(@as(usize, 3 * block_tokens), restored.preserved_tokens);
        try testing.expectEqual(@as(usize, 5), restored.total_complete_blocks);
        try testing.expectEqual(@as(?kv_brain.MissReason, .not_found), restored.miss_reason);
        for (0..3) |i| {
            try testing.expectEqual(i, restored.blocks.items[i].block_index);
            try testing.expectEqualSlices(u8, &chain_a[i], &restored.blocks.items[i].key);
            try testing.expectEqualSlices(u8, expected_payloads[i], restored.blocks.items[i].payload);
        }
        try testing.expectEqual(@as(u64, 3), reopened.telemetry.hits);
        try testing.expectEqual(@as(u64, 1), reopened.telemetry.misses);
        try testing.expectEqual(@as(u64, 0), reopened.telemetry.compute_ns);
        const restore_ns = reopened.telemetry.restore_ns;
        reopened.recordComputeNs(12_345);
        try testing.expectEqual(@as(u64, 12_345), reopened.telemetry.compute_ns);
        try testing.expectEqual(restore_ns, reopened.telemetry.restore_ns);

        var updated_weights_seal = seal;
        updated_weights_seal.weight_revision_sha256[0] ^= 0x01;
        var stale_check = try reopened.restorePrefixChain(gpa, updated_weights_seal, &prompt_a);
        defer stale_check.deinit();
        try testing.expectEqual(@as(usize, 0), stale_check.preserved_blocks);
        try testing.expectEqual(@as(?kv_brain.MissReason, .not_found), stale_check.miss_reason);
    }
}

test "torn, truncated, corrupt, swapped, trailing-garbage, and stray tmp files return clean miss" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const seal = sampleSeal(16);
    var tokens: [16 * 8]u32 = undefined;
    fillTokens(&tokens, 777);
    const keys = try kv_brain.deriveBlockChain(gpa, seal, &tokens);
    defer gpa.free(keys);

    const payload = try makePayload(gpa, 512, 9);
    defer gpa.free(payload);

    var store = try kv_brain.Store.openAt(gpa, io, tmp.dir, "kv_corrupt", .{ .max_bytes = 128 * 1024 });
    var store_open = true;
    defer if (store_open) store.deinit();
    for (0..7) |i| {
        try testing.expectEqual(kv_brain.PutStatus.stored, try store.put(keys[i], payload));
    }

    var sub_dir = try tmp.dir.openDir(io, "kv_corrupt", .{ .iterate = true });
    defer sub_dir.close(io);

    const f0 = store_mod.blockFileName(keys[0]);
    try sub_dir.writeFile(io, .{ .sub_path = &f0, .data = "TFKVB001short" });
    var r0 = try store.get(gpa, keys[0]);
    switch (r0) {
        .miss => |reason| try testing.expectEqual(kv_brain.MissReason.truncated_header, reason),
        .hit => |*h| {
            h.deinit();
            return error.TestUnexpectedHit;
        },
    }
    try testing.expectError(error.FileNotFound, sub_dir.statFile(io, &f0, .{}));

    const f1 = store_mod.blockFileName(keys[1]);
    {
        const raw = try sub_dir.readFileAlloc(io, &f1, gpa, .limited(4096));
        defer gpa.free(raw);
        raw[0] = 'X';
        try sub_dir.writeFile(io, .{ .sub_path = &f1, .data = raw });
    }
    var r1 = try store.get(gpa, keys[1]);
    switch (r1) {
        .miss => |reason| try testing.expectEqual(kv_brain.MissReason.bad_magic, reason),
        .hit => |*h| {
            h.deinit();
            return error.TestUnexpectedHit;
        },
    }

    const f2 = store_mod.blockFileName(keys[2]);
    {
        const raw = try sub_dir.readFileAlloc(io, &f2, gpa, .limited(4096));
        defer gpa.free(raw);
        try sub_dir.writeFile(io, .{ .sub_path = &f2, .data = raw[0 .. raw.len - 17] });
    }
    var r2 = try store.get(gpa, keys[2]);
    switch (r2) {
        .miss => |reason| try testing.expectEqual(kv_brain.MissReason.length_mismatch, reason),
        .hit => |*h| {
            h.deinit();
            return error.TestUnexpectedHit;
        },
    }

    const f3 = store_mod.blockFileName(keys[3]);
    {
        const raw = try sub_dir.readFileAlloc(io, &f3, gpa, .limited(4096));
        defer gpa.free(raw);
        raw[store_mod.header_size + 77] ^= 0x04;
        try sub_dir.writeFile(io, .{ .sub_path = &f3, .data = raw });
    }
    var r3 = try store.get(gpa, keys[3]);
    switch (r3) {
        .miss => |reason| try testing.expectEqual(kv_brain.MissReason.checksum_mismatch, reason),
        .hit => |*h| {
            h.deinit();
            return error.TestUnexpectedHit;
        },
    }

    const f4 = store_mod.blockFileName(keys[4]);
    {
        const raw = try sub_dir.readFileAlloc(io, &f4, gpa, .limited(4096));
        defer gpa.free(raw);
        const extended = try gpa.alloc(u8, raw.len + 3);
        defer gpa.free(extended);
        @memcpy(extended[0..raw.len], raw);
        @memcpy(extended[raw.len..], "bad");
        try sub_dir.writeFile(io, .{ .sub_path = &f4, .data = extended });
    }
    var r4 = try store.get(gpa, keys[4]);
    switch (r4) {
        .miss => |reason| try testing.expectEqual(kv_brain.MissReason.length_mismatch, reason),
        .hit => |*h| {
            h.deinit();
            return error.TestUnexpectedHit;
        },
    }

    const f5 = store_mod.blockFileName(keys[5]);
    const f6 = store_mod.blockFileName(keys[6]);
    {
        const raw6 = try sub_dir.readFileAlloc(io, &f6, gpa, .limited(4096));
        defer gpa.free(raw6);
        try sub_dir.writeFile(io, .{ .sub_path = &f5, .data = raw6 });
    }
    var r5 = try store.get(gpa, keys[5]);
    switch (r5) {
        .miss => |reason| try testing.expectEqual(kv_brain.MissReason.key_mismatch, reason),
        .hit => |*h| {
            h.deinit();
            return error.TestUnexpectedHit;
        },
    }

    {
        const raw6 = try sub_dir.readFileAlloc(io, &f6, gpa, .limited(4096));
        defer gpa.free(raw6);
        std.mem.writeInt(u32, raw6[8..12], 99, .little);
        try sub_dir.writeFile(io, .{ .sub_path = &f6, .data = raw6 });
    }
    var r6 = try store.get(gpa, keys[6]);
    switch (r6) {
        .miss => |reason| try testing.expectEqual(kv_brain.MissReason.unsupported_version, reason),
        .hit => |*h| {
            h.deinit();
            return error.TestUnexpectedHit;
        },
    }

    const hex7 = key_mod.formatHex(keys[7]);
    var stray_buf: [96]u8 = undefined;
    const stray_name = try std.fmt.bufPrint(&stray_buf, "{s}.99.tmp", .{hex7});
    try sub_dir.writeFile(io, .{ .sub_path = stray_name, .data = "half-written-tmp" });
    var r7 = try store.get(gpa, keys[7]);
    switch (r7) {
        .miss => |reason| try testing.expectEqual(kv_brain.MissReason.not_found, reason),
        .hit => |*h| {
            h.deinit();
            return error.TestUnexpectedHit;
        },
    }

    try testing.expectEqual(@as(u64, 7), store.telemetry.corrupt_misses);
    try testing.expectEqual(kv_brain.PutStatus.stored, try store.put(keys[3], payload));
    var healed = try store.get(gpa, keys[3]);
    switch (healed) {
        .hit => |*h| {
            defer h.deinit();
            try testing.expectEqualSlices(u8, payload, h.payload);
        },
        .miss => return error.TestUnexpectedMiss,
    }

    store.deinit();
    store_open = false;
    var reopened = try kv_brain.Store.openAt(gpa, io, tmp.dir, "kv_corrupt", .{ .max_bytes = 128 * 1024 });
    defer reopened.deinit();
    try testing.expectEqual(@as(u64, 1), reopened.telemetry.stray_tmp_cleaned);
    try testing.expectError(error.FileNotFound, sub_dir.statFile(io, stray_name, .{}));
}

test "disk budget LRU eviction, active pin protection, and zero-budget handling" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const seal = sampleSeal(16);
    var tokens: [16 * 5]u32 = undefined;
    fillTokens(&tokens, 9001);
    const keys = try kv_brain.deriveBlockChain(gpa, seal, &tokens);
    defer gpa.free(keys);

    const payload_len: usize = 128;
    const disk_per_block: u64 = store_mod.header_size + payload_len;
    const payload = try makePayload(gpa, payload_len, 3);
    defer gpa.free(payload);

    var store = try kv_brain.Store.openAt(gpa, io, tmp.dir, "kv_lru", .{ .max_bytes = disk_per_block * 2 });
    var store_open = true;
    defer if (store_open) store.deinit();

    try testing.expectEqual(kv_brain.PutStatus.stored, try store.put(keys[0], payload));
    try testing.expectEqual(kv_brain.PutStatus.stored, try store.put(keys[1], payload));
    try testing.expectEqual(disk_per_block * 2, store.usedBytes());

    var pin0 = store.acquirePin(keys[0]) orelse return error.TestExpectedPin;
    try testing.expectEqual(@as(u32, 1), store.pinCount(keys[0]));

    try testing.expectEqual(kv_brain.PutStatus.stored, try store.put(keys[2], payload));
    try testing.expect(store.usedBytes() <= disk_per_block * 2);
    try testing.expect(store.contains(keys[0]));
    try testing.expect(!store.contains(keys[1]));
    try testing.expect(store.contains(keys[2]));
    try testing.expectEqual(@as(u64, 1), store.telemetry.evictions);
    try testing.expectEqual(@as(u64, 1), store.telemetry.pinned_evict_skips);

    var pin2 = store.acquirePin(keys[2]) orelse return error.TestExpectedPin;
    try testing.expectEqual(kv_brain.PutStatus.budget_exceeded, try store.put(keys[3], payload));
    try testing.expect(store.contains(keys[0]));
    try testing.expect(store.contains(keys[2]));
    try testing.expect(!store.contains(keys[3]));
    try testing.expectEqual(@as(u64, 1), store.telemetry.budget_skips);

    pin0.release();
    pin2.release();
    var touch0 = try store.get(gpa, keys[0]);
    switch (touch0) {
        .hit => |*h| h.deinit(),
        .miss => return error.TestUnexpectedMiss,
    }
    try testing.expectEqual(kv_brain.PutStatus.stored, try store.put(keys[3], payload));
    try testing.expect(store.contains(keys[0]));
    try testing.expect(!store.contains(keys[2]));
    try testing.expect(store.contains(keys[3]));

    var zero_store = try kv_brain.Store.openAt(gpa, io, tmp.dir, "kv_zero", .{ .max_bytes = 0 });
    defer zero_store.deinit();
    try testing.expectEqual(kv_brain.PutStatus.budget_exceeded, try zero_store.put(keys[0], payload));
    try testing.expectEqual(@as(u64, 0), zero_store.usedBytes());
    try testing.expectEqual(@as(usize, 0), zero_store.blockCount());

    store.deinit();
    store_open = false;
    var zero_reopen = try kv_brain.Store.openAt(gpa, io, tmp.dir, "kv_lru", .{ .max_bytes = 0 });
    defer zero_reopen.deinit();
    try testing.expectEqual(@as(u64, 0), zero_reopen.usedBytes());
    try testing.expectEqual(@as(usize, 0), zero_reopen.blockCount());
    try testing.expectEqual(@as(u64, 2), zero_reopen.telemetry.evictions);
}

test "oversized file, boundary-short headers, and allocation-failure safety" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const seal = sampleSeal(16);
    var tokens: [16 * 3]u32 = undefined;
    fillTokens(&tokens, 5150);
    const keys = try kv_brain.deriveBlockChain(gpa, seal, &tokens);
    defer gpa.free(keys);

    var store = try kv_brain.Store.openAt(gpa, io, tmp.dir, "kv_edge", .{
        .max_bytes = 64 * 1024,
        .max_block_payload_bytes = 256,
    });
    defer store.deinit();
    var sub_dir = try tmp.dir.openDir(io, "kv_edge", .{ .iterate = true });
    defer sub_dir.close(io);

    const f0 = store_mod.blockFileName(keys[0]);
    try sub_dir.writeFile(io, .{ .sub_path = &f0, .data = "" });
    const r0 = try store.get(gpa, keys[0]);
    try testing.expectEqual(kv_brain.MissReason.truncated_header, r0.miss);

    const f1 = store_mod.blockFileName(keys[1]);
    var almost_hdr: [store_mod.header_size - 1]u8 = @splat(0x41);
    try sub_dir.writeFile(io, .{ .sub_path = &f1, .data = &almost_hdr });
    const r1 = try store.get(gpa, keys[1]);
    try testing.expectEqual(kv_brain.MissReason.truncated_header, r1.miss);

    const f2 = store_mod.blockFileName(keys[2]);
    const giant = try gpa.alloc(u8, store_mod.header_size + 512);
    defer gpa.free(giant);
    @memset(giant, 0x7a);
    try sub_dir.writeFile(io, .{ .sub_path = &f2, .data = giant });
    const r2 = try store.get(gpa, keys[2]);
    try testing.expectEqual(kv_brain.MissReason.oversized_file, r2.miss);
    try testing.expectError(error.FileNotFound, sub_dir.statFile(io, &f2, .{}));

    const payload = try makePayload(gpa, 128, 19);
    defer gpa.free(payload);
    for (keys) |k| try testing.expectEqual(kv_brain.PutStatus.stored, try store.put(k, payload));

    const Harness = struct {
        fn run(alloc: std.mem.Allocator, s: *kv_brain.Store, blk_seal: kv_brain.BlockSeal, toks: []const u32) !void {
            const derived = try kv_brain.deriveBlockChain(alloc, blk_seal, toks);
            defer alloc.free(derived);
            var restored = try s.restorePrefixChain(alloc, blk_seal, toks);
            defer restored.deinit();
            try testing.expectEqual(@as(usize, 3), restored.preserved_blocks);
        }
    };
    try testing.checkAllAllocationFailures(gpa, Harness.run, .{ &store, seal, &tokens });
}

test {
    _ = @import("store_failure_test.zig");
    _ = @import("store_unknown_size_test.zig");
    _ = @import("store_accounting_boundary_test.zig");
}
