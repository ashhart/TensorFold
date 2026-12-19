//! Regression tests for zero-tensor layouts, symlink confinement, single-open verify, and zero-byte gaps.
const std = @import("std");
const builtin = @import("builtin");
const bm = @import("root.zig");
const t = std.testing;
const a = t.allocator;

fn writeShard(dir: std.Io.Dir, rel_path: []const u8, header_json: []const u8, payload: []const u8) !void {
    const file = try dir.createFile(t.io, rel_path, .{ .truncate = true });
    defer file.close(t.io);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header_json.len, .little);
    try file.writePositionalAll(t.io, &len_buf, 0);
    try file.writePositionalAll(t.io, header_json, 8);
    if (payload.len > 0) try file.writePositionalAll(t.io, payload, 8 + header_json.len);
    try file.sync(t.io);
}

test "zero-tensor and all-zero-byte manifests verify cleanly without overflow" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const hdr = "{\"meta\":\"empty\"}";
    const pay = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try writeShard(tmp.dir, "empty.safetensors", hdr, &pay);
    const s0 = try bm.measureShard(t.io, tmp.dir, "empty.safetensors");
    const data_start = 8 + s0.header_len;

    // 1. Valid 0-tensor manifest.
    const empty_m: bm.Manifest = .{
        .config_sha256 = @splat(0x10),
        .tokenizer_sha256 = @splat(0x20),
        .shards = &.{s0},
        .tensors = &.{},
    };
    const empty_bytes = try bm.encodeAlloc(a, empty_m);
    defer a.free(empty_bytes);
    try t.expect((try bm.verifyLayout(a, empty_m)) == .valid);
    try t.expect((try bm.verifyFast(a, t.io, tmp.dir, empty_bytes)) == .valid);
    try t.expect((try bm.verifyFull(a, t.io, tmp.dir, empty_bytes)) == .valid);
    var empty_plan = try bm.planShardReads(a, empty_m, .{});
    defer empty_plan.deinit(a);
    try t.expectEqual(@as(usize, 0), empty_plan.chunks.len);
    try t.expectEqual(@as(usize, 0), empty_plan.slices.len);
    try t.expectEqual(@as(u64, 0), empty_plan.total_read_bytes);

    // 2. Valid all-0-byte tensor manifest.
    const zero_tensors = [_]bm.TensorRecord{
        .{ .name_hash = 1, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = data_start, .byte_len = 0 },
        .{ .name_hash = 2, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = data_start + 4, .byte_len = 0 },
    };
    const zero_m: bm.Manifest = .{
        .config_sha256 = @splat(0x30),
        .tokenizer_sha256 = @splat(0x40),
        .shards = &.{s0},
        .tensors = &zero_tensors,
    };
    const zero_bytes = try bm.encodeAlloc(a, zero_m);
    defer a.free(zero_bytes);
    try t.expect((try bm.verifyLayout(a, zero_m)) == .valid);
    try t.expect((try bm.verifyFast(a, t.io, tmp.dir, zero_bytes)) == .valid);
    try t.expect((try bm.verifyFull(a, t.io, tmp.dir, zero_bytes)) == .valid);
    var zero_plan = try bm.planShardReads(a, zero_m, .{});
    defer zero_plan.deinit(a);
    try t.expectEqual(@as(usize, 2), zero_plan.slices.len);
    try t.expectEqual(@as(u64, 0), zero_plan.total_read_bytes);
    try t.expectEqual(@as(u64, 0), zero_plan.total_tensor_bytes);
    var dummy: [0]u8 = .{};
    for (zero_plan.chunks) |ch| {
        try bm.readChunk(t.io, tmp.dir, s0.rel_path, ch, &dummy);
    }
}

test "nested real subdirectories pass while intermediate directory symlinks fail closed" {
    var outer = t.tmpDir(.{});
    defer outer.cleanup();

    try outer.dir.createDirPath(t.io, "model/shards/inner");
    try outer.dir.createDirPath(t.io, "model/real_a");
    try outer.dir.createDirPath(t.io, "secret");

    var model_dir = try outer.dir.openDir(t.io, "model", .{});
    defer model_dir.close(t.io);
    var secret_dir = try outer.dir.openDir(t.io, "secret", .{});
    defer secret_dir.close(t.io);

    const hdr = "{\"w\":{\"dtype\":\"U8\",\"shape\":[16],\"data_offsets\":[0,16]}}";
    const pay = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    try writeShard(model_dir, "shards/inner/s0.safetensors", hdr, &pay);

    // Positive check: nested real subdirectories work across measure, writeAtomic, verify, and readChunk.
    const nested = try bm.measureShard(t.io, model_dir, "shards/inner/s0.safetensors");
    const nested_m: bm.Manifest = .{
        .config_sha256 = @splat(0xaa),
        .tokenizer_sha256 = @splat(0xbb),
        .shards = &.{nested},
        .tensors = &.{.{
            .name_hash = 1,
            .shard_idx = 0,
            .dtype = .u8,
            .rank = 1,
            .byte_offset = 8 + nested.header_len,
            .byte_len = 16,
            .shape_dims = .{ 16, 0, 0, 0, 0, 0, 0, 0 },
        }},
    };
    const nested_bytes = try bm.encodeAlloc(a, nested_m);
    defer a.free(nested_bytes);
    try bm.writeAtomic(t.io, model_dir, "shards/inner/boot.tfbm", nested_bytes);
    try t.expect((try bm.verifyFast(a, t.io, model_dir, nested_bytes)) == .valid);
    try t.expect((try bm.verifyFull(a, t.io, model_dir, nested_bytes)) == .valid);
    var read_buf: [16]u8 = undefined;
    try bm.readChunk(t.io, model_dir, nested.rel_path, .{
        .shard_idx = 0,
        .file_offset = 8 + nested.header_len,
        .byte_len = 16,
        .useful_bytes = 16,
        .tensor_count = 1,
    }, &read_buf);
    try t.expectEqualSlices(u8, &pay, &read_buf);

    if (builtin.os.tag == .windows) return;

    // Negative POSIX check: intermediate symlink sub -> ../secret and real_a/link_b -> ../../secret.
    try writeShard(secret_dir, "escape.safetensors", hdr, &pay);
    var ext_rec = try bm.measureShard(t.io, secret_dir, "escape.safetensors");
    try model_dir.symLink(t.io, "../secret", "sub", .{ .is_directory = true });
    try model_dir.symLink(t.io, "../../secret", "real_a/link_b", .{ .is_directory = true });

    const escape_paths = [_][]const u8{ "sub/escape.safetensors", "real_a/link_b/escape.safetensors" };
    for (escape_paths) |esc_path| {
        ext_rec.rel_path = esc_path;
        const esc_m: bm.Manifest = .{
            .config_sha256 = @splat(0xcc),
            .tokenizer_sha256 = @splat(0xdd),
            .shards = &.{ext_rec},
            .tensors = &.{.{
                .name_hash = 9,
                .shard_idx = 0,
                .dtype = .u8,
                .rank = 1,
                .byte_offset = 8 + ext_rec.header_len,
                .byte_len = 16,
                .shape_dims = .{ 16, 0, 0, 0, 0, 0, 0, 0 },
            }},
        };
        const esc_bytes = try bm.encodeAlloc(a, esc_m);
        defer a.free(esc_bytes);

        const vf = try bm.verifyFast(a, t.io, model_dir, esc_bytes);
        try t.expect(vf == .corrupt and vf.corrupt.reason == .symlink_or_non_file);
        const vfull = try bm.verifyFull(a, t.io, model_dir, esc_bytes);
        try t.expect(vfull == .corrupt and vfull.corrupt.reason == .symlink_or_non_file);
        try t.expectError(error.SymlinkOrNotDir, bm.measureShard(t.io, model_dir, esc_path));
        try t.expectError(error.SymlinkOrNotDir, bm.readChunk(t.io, model_dir, esc_path, .{
            .shard_idx = 0,
            .file_offset = 8 + ext_rec.header_len,
            .byte_len = 16,
            .useful_bytes = 16,
            .tensor_count = 1,
        }, &read_buf));
    }

    try t.expectError(error.SymlinkOrNotDir, bm.writeAtomic(t.io, model_dir, "sub/boot.tfbm", nested_bytes));
    try t.expectError(error.FileNotFound, secret_dir.statFile(t.io, "boot.tfbm", .{ .follow_symlinks = false }));
    try model_dir.symLink(t.io, "shards/inner/boot.tfbm", "leaf_link.tfbm", .{});
    try t.expectError(error.NotRegularFile, bm.writeAtomic(t.io, model_dir, "leaf_link.tfbm", nested_bytes));
}

test "verifyFull runs layout check before disk I/O and catches header mismatch in single pass" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const missing_shard: bm.ShardRecord = .{
        .rel_path = "absent.safetensors",
        .file_size = 512,
        .header_len = 56,
        .header_sha256 = @splat(0x11),
        .content_sha256 = @splat(0x22),
        .mtime_ns = 1,
    };
    const overlap_m: bm.Manifest = .{
        .config_sha256 = @splat(1),
        .tokenizer_sha256 = @splat(2),
        .shards = &.{missing_shard},
        .tensors = &.{
            .{ .name_hash = 1, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = 64, .byte_len = 64, .shape_dims = .{ 64, 0, 0, 0, 0, 0, 0, 0 } },
            .{ .name_hash = 2, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = 96, .byte_len = 64, .shape_dims = .{ 64, 0, 0, 0, 0, 0, 0, 0 } },
        },
    };
    const overlap_bytes = try bm.encodeAlloc(a, overlap_m);
    defer a.free(overlap_bytes);
    const v_overlap = try bm.verifyFull(a, t.io, tmp.dir, overlap_bytes);
    try t.expect(v_overlap == .corrupt and v_overlap.corrupt.reason == .overlapping_tensors);

    const hdr_ok = "{\"t0\":{\"dtype\":\"U8\",\"shape\":[16],\"data_offsets\":[0,16]}}";
    const hdr_bad = "{\"t9\":{\"dtype\":\"U8\",\"shape\":[16],\"data_offsets\":[0,16]}}";
    const pay: [16]u8 = @splat(42);
    try writeShard(tmp.dir, "one.safetensors", hdr_ok, &pay);
    const rec = try bm.measureShard(t.io, tmp.dir, "one.safetensors");
    const m: bm.Manifest = .{
        .config_sha256 = @splat(3),
        .tokenizer_sha256 = @splat(4),
        .shards = &.{rec},
        .tensors = &.{.{ .name_hash = 1, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = 8 + rec.header_len, .byte_len = 16, .shape_dims = .{ 16, 0, 0, 0, 0, 0, 0, 0 } }},
    };
    const bytes = try bm.encodeAlloc(a, m);
    defer a.free(bytes);

    try writeShard(tmp.dir, "one.safetensors", hdr_bad, &pay);
    const f = try tmp.dir.openFile(t.io, "one.safetensors", .{ .mode = .read_write });
    defer f.close(t.io);
    try f.setTimestamps(t.io, .{ .modify_timestamp = .{ .new = .fromNanoseconds(@intCast(rec.mtime_ns)) } });
    const v_hdr = try bm.verifyFull(a, t.io, tmp.dir, bytes);
    try t.expect(v_hdr == .stale and v_hdr.stale.reason == .header_hash_mismatch);
}

test "zero-byte tensors never extend chunk reads or bridge real gaps above merge_gap_bytes" {
    const shard: bm.ShardRecord = .{
        .rel_path = "s0.safetensors",
        .file_size = 4096,
        .header_len = 56,
        .header_sha256 = @splat(0),
        .content_sha256 = @splat(0),
        .mtime_ns = 1,
    };
    const tensors = [_]bm.TensorRecord{
        .{ .name_hash = 1, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = 100, .byte_len = 100, .shape_dims = .{ 100, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .name_hash = 2, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = 1000, .byte_len = 0 },
        .{ .name_hash = 3, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = 1800, .byte_len = 100, .shape_dims = .{ 100, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .name_hash = 4, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = 2100, .byte_len = 0 },
        .{ .name_hash = 5, .shard_idx = 0, .dtype = .u8, .rank = 1, .byte_offset = 2200, .byte_len = 100, .shape_dims = .{ 100, 0, 0, 0, 0, 0, 0, 0 } },
    };
    const m: bm.Manifest = .{
        .config_sha256 = @splat(0),
        .tokenizer_sha256 = @splat(0),
        .shards = &.{shard},
        .tensors = &tensors,
    };

    var plan = try bm.planShardReads(a, m, .{ .merge_gap_bytes = 1024, .max_chunk_bytes = 64 * 1024 });
    defer plan.deinit(a);

    try t.expectEqual(@as(usize, 3), plan.chunks.len);
    try t.expectEqual(@as(u64, 100), plan.chunks[0].file_offset);
    try t.expectEqual(@as(u64, 100), plan.chunks[0].byte_len);
    try t.expectEqual(@as(u32, 1), plan.chunks[0].tensor_count);
    try t.expectEqual(@as(u64, 1800), plan.chunks[1].file_offset);
    try t.expectEqual(@as(u64, 500), plan.chunks[1].byte_len);
    try t.expectEqual(@as(u64, 200), plan.chunks[1].useful_bytes);
    try t.expectEqual(@as(u32, 3), plan.chunks[1].tensor_count);
    try t.expectEqual(@as(u64, 1000), plan.chunks[2].file_offset);
    try t.expectEqual(@as(u64, 0), plan.chunks[2].byte_len);
    try t.expectEqual(@as(u32, 1), plan.chunks[2].tensor_count);
    try t.expectEqual(@as(u64, 600), plan.total_read_bytes);
    try t.expectEqual(@as(u64, 300), plan.total_tensor_bytes);
    try t.expectEqual(@as(u32, 2), plan.slices[1].chunk_idx);
    try t.expectEqual(@as(u64, 0), plan.slices[1].chunk_offset);
    try t.expectEqual(@as(u32, 1), plan.slices[3].chunk_idx);
    try t.expectEqual(@as(u64, 300), plan.slices[3].chunk_offset);
}
