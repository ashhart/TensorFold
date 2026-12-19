//! Round-trip, security/path-traversal, two-tier verify, coalesced read-plan scatter, and OOM tests.
const std = @import("std");
const bm = @import("root.zig");
const t = std.testing;
const a = t.allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

fn writeSyntheticShard(dir: std.Io.Dir, rel_path: []const u8, header_json: []const u8, payload: []const u8) !void {
    const file = try dir.createFile(t.io, rel_path, .{ .truncate = true });
    defer file.close(t.io);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header_json.len, .little);
    try file.writePositionalAll(t.io, &len_buf, 0);
    try file.writePositionalAll(t.io, header_json, 8);
    if (payload.len > 0) try file.writePositionalAll(t.io, payload, 8 + header_json.len);
    try file.sync(t.io);
}

fn fillPattern(dst: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().bytes(dst);
}

fn patchTrailer(buf: []u8) void {
    const body = buf[0 .. buf.len - bm.trailer_bytes];
    var digest: [32]u8 = undefined;
    Sha256.hash(body, &digest, .{});
    @memcpy(buf[buf.len - bm.trailer_bytes ..], &digest);
}

test "round-trip binary TFBM encode/decode, deterministic bytes, trailer bit-flips, and truncation" {
    const shards = [_]bm.ShardRecord{
        .{
            .rel_path = "model-00001-of-00002.safetensors",
            .file_size = 4096,
            .header_len = 120,
            .header_sha256 = @splat(0x11),
            .content_sha256 = @splat(0x22),
            .mtime_ns = 1_700_000_000_123_456_789,
        },
        .{
            .rel_path = "model-00002-of-00002.safetensors",
            .file_size = 8192,
            .header_len = 248,
            .header_sha256 = @splat(0x33),
            .content_sha256 = @splat(0x44),
            .mtime_ns = 1_700_000_001_987_654_321,
        },
    };
    const tensors = [_]bm.TensorRecord{
        .{
            .name_hash = bm.hashTensorName("model.embed_tokens.weight"),
            .shard_idx = 0,
            .dtype = .bf16,
            .rank = 2,
            .byte_offset = 128,
            .byte_len = 1024,
            .shape_dims = .{ 32, 16, 0, 0, 0, 0, 0, 0 },
        },
        .{
            .name_hash = bm.hashTensorName("model.layers.0.input_layernorm.weight"),
            .shard_idx = 0,
            .dtype = .f32,
            .rank = 1,
            .byte_offset = 1152,
            .byte_len = 64,
            .shape_dims = .{ 16, 0, 0, 0, 0, 0, 0, 0 },
        },
        .{
            .name_hash = bm.hashTensorName("lm_head.weight"),
            .shard_idx = 1,
            .dtype = .f16,
            .rank = 3,
            .byte_offset = 256,
            .byte_len = 2048,
            .shape_dims = .{ 2, 16, 32, 0, 0, 0, 0, 0 },
        },
    };
    const m: bm.Manifest = .{
        .config_sha256 = @splat(0xaa),
        .tokenizer_sha256 = @splat(0xbb),
        .shards = &shards,
        .tensors = &tensors,
    };

    const bytes1 = try bm.encodeAlloc(a, m);
    defer a.free(bytes1);
    const bytes2 = try bm.encodeAlloc(a, m);
    defer a.free(bytes2);
    try t.expectEqualSlices(u8, bytes1, bytes2);

    var dec = try bm.decodeAlloc(a, bytes1);
    defer dec.deinit(a);
    try t.expectEqual(bm.format_version, dec.manifest.format_version);
    try t.expectEqualSlices(u8, &m.config_sha256, &dec.manifest.config_sha256);
    try t.expectEqualSlices(u8, &m.tokenizer_sha256, &dec.manifest.tokenizer_sha256);
    try t.expectEqual(shards.len, dec.manifest.shards.len);
    for (shards, dec.manifest.shards) |want, got| {
        try t.expectEqualStrings(want.rel_path, got.rel_path);
        try t.expectEqual(want.file_size, got.file_size);
        try t.expectEqual(want.header_len, got.header_len);
        try t.expectEqualSlices(u8, &want.header_sha256, &got.header_sha256);
        try t.expectEqualSlices(u8, &want.content_sha256, &got.content_sha256);
        try t.expectEqual(want.mtime_ns, got.mtime_ns);
    }
    try t.expectEqualDeep(m.tensors, dec.manifest.tensors);

    // Every truncation length 0..len-1 fails closed.
    for (0..bytes1.len) |cut| {
        if (bm.decodeAlloc(a, bytes1[0..cut])) |*ok| {
            var owned = ok.*;
            owned.deinit(a);
            return error.AcceptedTruncated;
        } else |_| {}
    }

    // Trailing byte fails closed with trailer mismatch (and forged-trailer trailing fails cleanly).
    const extended = try a.alloc(u8, bytes1.len + 1);
    defer a.free(extended);
    @memcpy(extended[0..bytes1.len], bytes1);
    extended[bytes1.len] = 0;
    try t.expectError(error.TrailerMismatch, bm.decodeAlloc(a, extended));
    patchTrailer(extended);
    try t.expectError(error.TrailingManifestBytes, bm.decodeAlloc(a, extended));

    // Flipping any byte in header, shards, tensors, or trailer triggers TrailerMismatch.
    const flipped = try a.dupe(u8, bytes1);
    defer a.free(flipped);
    for (0..flipped.len) |pos| {
        flipped[pos] ^= 0x80;
        try t.expectError(error.TrailerMismatch, bm.decodeAlloc(a, flipped));
        flipped[pos] ^= 0x80;
    }
}

test "strict path traversal, unsorted shards, OOB, and overlapping tensor range refusals" {
    const bad_paths = [_][]const u8{
        "",
        ".",
        "..",
        "../model.safetensors",
        "sub/../model.safetensors",
        "/etc/passwd",
        "\\windows\\system32",
        "C:\\model.safetensors",
        "C:model.safetensors",
        "sub//model.safetensors",
        "dir/",
        "a\x00b.safetensors",
        "bad\nname.safetensors",
        "sub/./model.safetensors",
    };
    for (bad_paths) |p| try t.expectError(error.InvalidPath, bm.validateRelPath(p));
    try bm.validateRelPath("shards/model-00001.safetensors");

    const long_path: [bm.max_path_bytes + 1]u8 = @splat('a');
    try t.expectError(error.InvalidPath, bm.validateRelPath(&long_path));

    const valid_shard: bm.ShardRecord = .{
        .rel_path = "a.safetensors",
        .file_size = 512,
        .header_len = 56,
        .header_sha256 = @splat(0),
        .content_sha256 = @splat(0),
        .mtime_ns = 1,
    };
    const shard_b: bm.ShardRecord = .{
        .rel_path = "b.safetensors",
        .file_size = 512,
        .header_len = 56,
        .header_sha256 = @splat(0),
        .content_sha256 = @splat(0),
        .mtime_ns = 1,
    };

    // Unsorted and duplicate shard paths fail closed.
    try t.expectError(error.UnsortedOrDuplicateShards, bm.validateManifest(.{
        .config_sha256 = @splat(0),
        .tokenizer_sha256 = @splat(0),
        .shards = &.{ shard_b, valid_shard },
        .tensors = &.{},
    }));
    try t.expectError(error.UnsortedOrDuplicateShards, bm.validateManifest(.{
        .config_sha256 = @splat(0),
        .tokenizer_sha256 = @splat(0),
        .shards = &.{ valid_shard, valid_shard },
        .tensors = &.{},
    }));

    // OOB tensor offsets, u64 overflow, invalid rank, non-zero trailing shape, and bad shard_idx.
    const oob_cases = [_]bm.TensorRecord{
        .{ .name_hash = 1, .shard_idx = 0, .dtype = .bf16, .rank = 1, .byte_offset = 63, .byte_len = 16, .shape_dims = .{ 8, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .name_hash = 2, .shard_idx = 0, .dtype = .bf16, .rank = 1, .byte_offset = 500, .byte_len = 16, .shape_dims = .{ 8, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .name_hash = 3, .shard_idx = 0, .dtype = .bf16, .rank = 1, .byte_offset = std.math.maxInt(u64) - 4, .byte_len = 16, .shape_dims = .{ 8, 0, 0, 0, 0, 0, 0, 0 } },
    };
    for (oob_cases) |tr| {
        try t.expectError(error.TensorOutOfBounds, bm.validateManifest(.{
            .config_sha256 = @splat(0),
            .tokenizer_sha256 = @splat(0),
            .shards = &.{valid_shard},
            .tensors = &.{tr},
        }));
    }
    try t.expectError(error.InvalidTensorShard, bm.validateManifest(.{
        .config_sha256 = @splat(0),
        .tokenizer_sha256 = @splat(0),
        .shards = &.{valid_shard},
        .tensors = &.{.{ .name_hash = 1, .shard_idx = 1, .dtype = .bf16, .rank = 0, .byte_offset = 64, .byte_len = 4 }},
    }));
    try t.expectError(error.InvalidTensorRank, bm.validateManifest(.{
        .config_sha256 = @splat(0),
        .tokenizer_sha256 = @splat(0),
        .shards = &.{valid_shard},
        .tensors = &.{.{ .name_hash = 1, .shard_idx = 0, .dtype = .bf16, .rank = 9, .byte_offset = 64, .byte_len = 4 }},
    }));
    try t.expectError(error.InvalidTensorShape, bm.validateManifest(.{
        .config_sha256 = @splat(0),
        .tokenizer_sha256 = @splat(0),
        .shards = &.{valid_shard},
        .tensors = &.{.{ .name_hash = 1, .shard_idx = 0, .dtype = .bf16, .rank = 1, .byte_offset = 64, .byte_len = 4, .shape_dims = .{ 2, 1, 0, 0, 0, 0, 0, 0 } }},
    }));

    // Overlapping tensor spans caught by verifyLayout and planShardReads.
    const overlap_m: bm.Manifest = .{
        .config_sha256 = @splat(0),
        .tokenizer_sha256 = @splat(0),
        .shards = &.{valid_shard},
        .tensors = &.{
            .{ .name_hash = 1, .shard_idx = 0, .dtype = .bf16, .rank = 1, .byte_offset = 64, .byte_len = 64, .shape_dims = .{ 32, 0, 0, 0, 0, 0, 0, 0 } },
            .{ .name_hash = 2, .shard_idx = 0, .dtype = .bf16, .rank = 1, .byte_offset = 96, .byte_len = 64, .shape_dims = .{ 32, 0, 0, 0, 0, 0, 0, 0 } },
        },
    };
    const verdict = try bm.verifyLayout(a, overlap_m);
    try t.expect(verdict == .corrupt and verdict.corrupt.reason == .overlapping_tensors);
    try t.expectError(error.OverlappingTensors, bm.planShardReads(a, overlap_m, .{}));
}

test "verifyFast, verifyFull, atomic writes, staleness detection, and symlink rejection" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const hdr1 = "{\"t0\":{\"dtype\":\"BF16\",\"shape\":[64],\"data_offsets\":[0,128]}}";
    const hdr2 = "{\"t1\":{\"dtype\":\"BF16\",\"shape\":[64],\"data_offsets\":[0,128]}}";
    var pay1: [128]u8 = undefined;
    var pay2: [128]u8 = undefined;
    fillPattern(&pay1, 101);
    fillPattern(&pay2, 202);

    try writeSyntheticShard(tmp.dir, "shard-0.safetensors", hdr1, &pay1);
    try writeSyntheticShard(tmp.dir, "shard-1.safetensors", hdr2, &pay2);

    const s0 = try bm.measureShard(t.io, tmp.dir, "shard-0.safetensors");
    const s1 = try bm.measureShard(t.io, tmp.dir, "shard-1.safetensors");
    const tensors = [_]bm.TensorRecord{
        .{ .name_hash = bm.hashTensorName("t0"), .shard_idx = 0, .dtype = .bf16, .rank = 1, .byte_offset = 8 + s0.header_len, .byte_len = 128, .shape_dims = .{ 64, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .name_hash = bm.hashTensorName("t1"), .shard_idx = 1, .dtype = .bf16, .rank = 1, .byte_offset = 8 + s1.header_len, .byte_len = 128, .shape_dims = .{ 64, 0, 0, 0, 0, 0, 0, 0 } },
    };
    const m: bm.Manifest = .{
        .config_sha256 = @splat(0x12),
        .tokenizer_sha256 = @splat(0x34),
        .shards = &.{ s0, s1 },
        .tensors = &tensors,
    };

    const bytes = try bm.encodeAlloc(a, m);
    defer a.free(bytes);

    // Atomic write + overwrite leaves exact bytes and verifies valid under both tiers.
    try bm.writeAtomic(t.io, tmp.dir, "boot.tfbm", bytes);
    try bm.writeAtomic(t.io, tmp.dir, "boot.tfbm", bytes);
    const on_disk = try tmp.dir.readFileAlloc(t.io, "boot.tfbm", a, .limited(1 << 20));
    defer a.free(on_disk);
    try t.expectEqualSlices(u8, bytes, on_disk);

    try t.expect((try bm.verifyFast(a, t.io, tmp.dir, on_disk)) == .valid);
    try t.expect((try bm.verifyFull(a, t.io, tmp.dir, on_disk)) == .valid);

    // 1. Payload byte flip with preserved size & mtime: verifyFull catches content corruption.
    {
        var pay1_bad = pay1;
        pay1_bad[0] ^= 0xff;
        try writeSyntheticShard(tmp.dir, "shard-0.safetensors", hdr1, &pay1_bad);
        const f = try tmp.dir.openFile(t.io, "shard-0.safetensors", .{ .mode = .read_write });
        defer f.close(t.io);
        try f.setTimestamps(t.io, .{ .modify_timestamp = .{ .new = .fromNanoseconds(@intCast(s0.mtime_ns)) } });
    }
    const v_content = try bm.verifyFull(a, t.io, tmp.dir, on_disk);
    try t.expect(v_content == .corrupt and v_content.corrupt.reason == .content_hash_mismatch and v_content.corrupt.shard_idx.? == 0);

    // 2. Header content mutation with preserved size & mtime: verifyFast catches header hash mismatch.
    {
        const hdr1_bad = "{\"t9\":{\"dtype\":\"BF16\",\"shape\":[64],\"data_offsets\":[0,128]}}";
        try writeSyntheticShard(tmp.dir, "shard-0.safetensors", hdr1_bad, &pay1);
        const f = try tmp.dir.openFile(t.io, "shard-0.safetensors", .{ .mode = .read_write });
        defer f.close(t.io);
        try f.setTimestamps(t.io, .{ .modify_timestamp = .{ .new = .fromNanoseconds(@intCast(s0.mtime_ns)) } });
    }
    const v_hdr = try bm.verifyFast(a, t.io, tmp.dir, on_disk);
    try t.expect(v_hdr == .stale and v_hdr.stale.reason == .header_hash_mismatch and v_hdr.stale.shard_idx.? == 0);

    // 3. Mtime bump catches stale mtime immediately.
    {
        try writeSyntheticShard(tmp.dir, "shard-0.safetensors", hdr1, &pay1);
        const f = try tmp.dir.openFile(t.io, "shard-0.safetensors", .{ .mode = .read_write });
        defer f.close(t.io);
        try f.setTimestamps(t.io, .{ .modify_timestamp = .{ .new = .fromNanoseconds(@intCast(s0.mtime_ns + 2_000_000_000)) } });
    }
    const v_mtime = try bm.verifyFast(a, t.io, tmp.dir, on_disk);
    try t.expect(v_mtime == .stale and v_mtime.stale.reason == .mtime_mismatch);

    // 4. Size mismatch catches truncated shard.
    try writeSyntheticShard(tmp.dir, "shard-0.safetensors", hdr1, pay1[0..64]);
    const v_size = try bm.verifyFast(a, t.io, tmp.dir, on_disk);
    try t.expect(v_size == .stale and v_size.stale.reason == .size_mismatch);

    // 5. Missing shard catches deletion cleanly.
    try tmp.dir.deleteFile(t.io, "shard-0.safetensors");
    const v_miss = try bm.verifyFast(a, t.io, tmp.dir, on_disk);
    try t.expect(v_miss == .stale and v_miss.stale.reason == .missing_shard);

    // 6. Symlink replacement is refused as corrupt (POSIX).
    if (@import("builtin").os.tag != .windows) {
        try tmp.dir.symLink(t.io, "shard-1.safetensors", "shard-0.safetensors", .{});
        const v_sym = try bm.verifyFast(a, t.io, tmp.dir, on_disk);
        try t.expect(v_sym == .corrupt and v_sym.corrupt.reason == .symlink_or_non_file);
    }
}

test "coalesced read planner reduces syscalls and scatters exact tensor bytes across shards" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const hdr = "{\"meta\":\"ok\"}";
    const data_start: u64 = 8 + hdr.len;
    const pay0_len: usize = 320 * 1024;
    const pay1_len: usize = 96 * 1024;
    const pay0 = try a.alloc(u8, pay0_len);
    defer a.free(pay0);
    const pay1 = try a.alloc(u8, pay1_len);
    defer a.free(pay1);
    fillPattern(pay0, 777);
    fillPattern(pay1, 888);

    try writeSyntheticShard(tmp.dir, "s0.safetensors", hdr, pay0);
    try writeSyntheticShard(tmp.dir, "s1.safetensors", hdr, pay1);
    const s0 = try bm.measureShard(t.io, tmp.dir, "s0.safetensors");
    const s1 = try bm.measureShard(t.io, tmp.dir, "s1.safetensors");

    // Mix out-of-order tensors, tight gaps (<= 16 KiB), large gap (> 16 KiB), oversized tensor, and empty tensor.
    var tensors: [22]bm.TensorRecord = undefined;
    var cursor: u64 = data_start;
    for (0..16) |i| {
        const len: u64 = 2048;
        tensors[15 - i] = .{
            .name_hash = @intCast(i + 1),
            .shard_idx = 0,
            .dtype = .bf16,
            .rank = 1,
            .byte_offset = cursor,
            .byte_len = len,
            .shape_dims = .{ len / 2, 0, 0, 0, 0, 0, 0, 0 },
        };
        cursor += len + 512;
    }
    // Large gap forces a split, followed by an oversized 80 KiB single tensor (> 64 KiB max_chunk).
    cursor += 32 * 1024;
    tensors[16] = .{ .name_hash = 100, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = cursor, .byte_len = 80 * 1024, .shape_dims = .{ 80 * 1024, 0, 0, 0, 0, 0, 0, 0 } };
    cursor += 80 * 1024;
    // Zero-length tensor on shard 0.
    tensors[17] = .{ .name_hash = 101, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = cursor, .byte_len = 0, .shape_dims = .{ 0, 0, 0, 0, 0, 0, 0, 0 } };
    // Four clustered tensors on shard 1.
    var c1: u64 = data_start;
    for (0..4) |i| {
        tensors[18 + i] = .{ .name_hash = @intCast(200 + i), .shard_idx = 1, .dtype = .f16, .rank = 1, .byte_offset = c1, .byte_len = 4096, .shape_dims = .{ 2048, 0, 0, 0, 0, 0, 0, 0 } };
        c1 += 4096 + 1024;
    }

    const m: bm.Manifest = .{
        .config_sha256 = @splat(1),
        .tokenizer_sha256 = @splat(2),
        .shards = &.{ s0, s1 },
        .tensors = &tensors,
    };

    var plan = try bm.planShardReads(a, m, .{ .merge_gap_bytes = 16 * 1024, .max_chunk_bytes = 64 * 1024 });
    defer plan.deinit(a);

    // 22 tensors coalesce into only 3 read chunks (over 7x fewer syscalls).
    try t.expectEqual(@as(usize, 3), plan.chunks.len);
    try t.expectEqual(tensors.len, plan.slices.len);
    try t.expect(plan.total_tensor_bytes <= plan.total_read_bytes);

    var sum_tensor_bytes: u64 = 0;
    for (tensors) |tr| sum_tensor_bytes += tr.byte_len;
    try t.expectEqual(sum_tensor_bytes, plan.total_tensor_bytes);

    // Execute every planned chunk read and verify byte-for-byte scatter against source payloads.
    const chunk_bufs = try a.alloc([]u8, plan.chunks.len);
    defer {
        for (chunk_bufs) |b| a.free(b);
        a.free(chunk_bufs);
    }
    for (plan.chunks, 0..) |chunk, ci| {
        chunk_bufs[ci] = try a.alloc(u8, @intCast(chunk.byte_len));
        try bm.readChunk(t.io, tmp.dir, m.shards[chunk.shard_idx].rel_path, chunk, chunk_bufs[ci]);
    }
    for (plan.slices, 0..) |sl, idx| {
        try t.expectEqual(@as(u32, @intCast(idx)), sl.tensor_idx);
        const tr = tensors[idx];
        try t.expectEqual(tr.shard_idx, sl.shard_idx);
        try t.expectEqual(tr.byte_len, sl.byte_len);
        const src_pay = if (tr.shard_idx == 0) pay0 else pay1;
        const rel_off: usize = @intCast(tr.byte_offset - data_start);
        const want = src_pay[rel_off .. rel_off + @as(usize, @intCast(tr.byte_len))];
        const got_off: usize = @intCast(sl.chunk_offset);
        const got = chunk_bufs[sl.chunk_idx][got_off .. got_off + @as(usize, @intCast(sl.byte_len))];
        try t.expectEqualSlices(u8, want, got);
    }
}

test "allocation failures leave zero leaks across encode, decode, verifyFull, and read planning" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const hdr = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[16],\"data_offsets\":[0,32]}}";
    var pay: [32]u8 = undefined;
    fillPattern(&pay, 999);
    try writeSyntheticShard(tmp.dir, "w.safetensors", hdr, &pay);
    const s0 = try bm.measureShard(t.io, tmp.dir, "w.safetensors");
    const m: bm.Manifest = .{
        .config_sha256 = @splat(0x55),
        .tokenizer_sha256 = @splat(0x66),
        .shards = &.{s0},
        .tensors = &.{.{ .name_hash = bm.hashTensorName("w"), .shard_idx = 0, .dtype = .bf16, .rank = 1, .byte_offset = 8 + s0.header_len, .byte_len = 32, .shape_dims = .{ 16, 0, 0, 0, 0, 0, 0, 0 } }},
    };

    const scenario = struct {
        fn run(alloc: std.mem.Allocator, dir: std.Io.Dir, man: bm.Manifest) !void {
            const bytes = try bm.encodeAlloc(alloc, man);
            defer alloc.free(bytes);
            var dec = try bm.decodeAlloc(alloc, bytes);
            defer dec.deinit(alloc);
            const v = try bm.verifyFull(alloc, t.io, dir, bytes);
            try t.expect(v == .valid);
            var plan = try bm.planShardReads(alloc, dec.manifest, .{});
            defer plan.deinit(alloc);
        }
    }.run;
    try t.checkAllAllocationFailures(a, scenario, .{ tmp.dir, m });
}
