//! Host unit and fail-closed negative tests for the SiOQ v0.9.8 reader, validators, HI01, and C12.

const std = @import("std");
const t = @import("sioq_v098_types.zig");
const v = @import("sioq_v098_validate.zig");
const r = @import("sioq_v098_reader.zig");
const hi = @import("sioq_v098_hi.zig");
const c12 = @import("sioq_v098_c12.zig");

fn writeTestFile(dir: std.Io.Dir, name: []const u8, data: []const u8) !void {
    const f = try dir.createFile(std.testing.io, name, .{ .truncate = true });
    defer f.close(std.testing.io);
    try f.writeStreamingAll(std.testing.io, data);
}

fn tmpDirPath(tmp: *std.testing.TmpDir, buf: []u8) ![]const u8 {
    return std.fmt.bufPrint(buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

fn makeHeader(
    major: u16,
    minor: u16,
    shard_idx: u32,
    shard_cnt: u32,
    tensor_cnt: u32,
    flags: u32,
    abi: t.LayoutAbi,
) t.FileHeader {
    var hdr: t.FileHeader = std.mem.zeroes(t.FileHeader);
    hdr.magic = if (major == t.VERSION_MAJOR_V5) t.MAGIC_V5 else t.MAGIC_V6;
    hdr.version_major = major;
    hdr.version_minor = minor;
    hdr.header_bytes = @sizeOf(t.FileHeader);
    hdr.shard_index = shard_idx;
    hdr.shard_count = shard_cnt;
    hdr.tensor_count = tensor_cnt;
    hdr.max_shard_bytes = 16 * 1024 * 1024;
    hdr.tensor_table_offset = 8192;
    hdr.payload_offset = 4096;
    hdr.flags = flags;
    hdr.layout_abi = @backingInt(abi);
    hdr.payload_align_bytes = 4096;
    return hdr;
}

fn sealHeader(hdr: *t.FileHeader) void {
    hdr.header_crc32 = 0;
    hdr.header_crc32 = t.crc32c(std.mem.asBytes(hdr), 0);
}

fn makeHiHeader(fsz: usize, kind: hi.HiCompanionKind, flags: u32, sha: [32]u8) hi.HiCompanionHeader {
    var hdr: hi.HiCompanionHeader = std.mem.zeroes(hi.HiCompanionHeader);
    hdr.magic = hi.HI_COMPANION_MAGIC;
    hdr.version_major = hi.HI_HEADER_VERSION;
    hdr.header_bytes = @sizeOf(hi.HiCompanionHeader);
    hdr.layout_abi = @backingInt(t.LayoutAbi.nv_sm12x);
    hdr.payload_align_bytes = hi.HI_ALIGN_UNIVERSAL;
    hdr.cold_tier = @backingInt(t.Tier.nvfp4);
    hdr.hot_tier = @backingInt(t.Tier.mxfp4);
    hdr.companion_kind = @backingInt(kind);
    hdr.flags = flags;
    hdr.num_model_layers = 4;
    hdr.num_moe_layers = 2;
    hdr.first_moe_layer = 2;
    hdr.num_experts = 4;
    hdr.hidden_dim = 2048;
    hdr.moe_inter_dim = 512;
    hdr.sub_n_cols = 512;
    hdr.file_bytes = fsz;
    hdr.payload_offset = 65536;
    hdr.up_bytes = 32768;
    hdr.dn_bytes = 32768;
    hdr.expert_stride = 65536;
    hdr.target_weights_sha256 = sha;
    hdr.header_crc32 = t.crc32c(std.mem.asBytes(&hdr), 0);
    return hdr;
}

test "sioq_v098 wire types, crc32c, memory policy, and pop25" {
    try std.testing.expectEqual(@as(u32, 0xE3069283), t.crc32c("123456789", 0));
    try std.testing.expectEqual(std.hash.crc.@"CRC-32/ISCSI".hash("123456789"), t.crc32c("123456789", 0));
    try std.testing.expectEqual(@as(u16, 8), t.VERSION_MINOR);
    try std.testing.expect(t.tierIsHotFast(@backingInt(t.Tier.mxfp4)));
    try std.testing.expect(t.tierIsHotFast(@backingInt(t.Tier.nvfp4)));
    try std.testing.expect(t.tierIsHotFast(@backingInt(t.Tier.affine_q4_g64)));
    try std.testing.expect(t.tierIsHotFast(@backingInt(t.Tier.hi4)));
    try std.testing.expect(t.tierIsHotFast(@backingInt(t.Tier.hsq4)));
    try std.testing.expect(!t.tierIsHotFast(@backingInt(t.Tier.trellis_i8)));
    try std.testing.expectEqual(t.MemoryPolicy.metal_no_copy_16k, t.selectMemoryPolicy(.apple_nax, false));
    try std.testing.expectEqual(t.MemoryPolicy.hip_host_register_mapped_4k, t.selectMemoryPolicy(.amd_gfx115x, false));
    try std.testing.expectEqual(t.MemoryPolicy.cuda_chunked_64m_dmem, t.selectMemoryPolicy(.nv_sm12x, false));
    try std.testing.expectEqual(t.MemoryPolicy.cuda_host_register_mapped_4k, t.selectMemoryPolicy(.nv_sm12x, true));
    try std.testing.expectEqual(t.MemoryPolicy.discrete_chunked_64m_dmem, t.selectMemoryPolicy(.intel_xe2, false));
    try std.testing.expectEqual(t.MemoryPolicy.canonical_host_mmap_4k, t.selectMemoryPolicy(.canonical, false));

    var min_v: i8 = 127;
    var max_v: i8 = -128;
    for (0..65536) |s| {
        const q = t.pop25EvalI8(@intCast(s));
        min_v = @min(min_v, q);
        max_v = @max(max_v, q);
    }
    try std.testing.expect(min_v >= -12 and max_v <= 12 and min_v <= -9 and max_v >= 9);
}

test "sioq_v098 version minor gates and reserved ID refusals" {
    try std.testing.expect(v.tierSupportedByVersion(@backingInt(t.Tier.affine_q6_g64), t.VERSION_MAJOR_V7));
    try std.testing.expect(!v.tierSupportedByVersion(@backingInt(t.Tier.hi6), t.VERSION_MAJOR_V7));
    try std.testing.expect(v.tierSupportedByVersion(@backingInt(t.Tier.fp6_e3m2), t.VERSION_MAJOR_V9));
    try std.testing.expect(!v.tierSupportedByVersion(@backingInt(t.Tier.fp6_e3m2), t.VERSION_MAJOR_V8));
    try std.testing.expect(v.tierSupportedByVersionMinor(@backingInt(t.Tier.slab_trellis_i8), t.VERSION_MAJOR_V9, 7));
    try std.testing.expect(v.tierSupportedByVersionMinor(@backingInt(t.Tier.slab_trellis_i8), t.VERSION_MAJOR_V9, 8));
    try std.testing.expect(!v.tierSupportedByVersionMinor(@backingInt(t.Tier.slab_trellis_i8), t.VERSION_MAJOR_V9, 6));
    for ([_]u32{ 26, 29, 32, 99 }) |bad_t| {
        try std.testing.expect(!v.tierSupportedByVersionMinor(bad_t, t.VERSION_MAJOR_V9, 8));
    }
    try std.testing.expect(v.scaleModeSupportedByVersionMinor(@backingInt(t.ScaleMode.hi6_lut64_g128), 9, 8));
    try std.testing.expect(!v.scaleModeSupportedByVersionMinor(@backingInt(t.ScaleMode.hi6_lut64_g128), 9, 7));
    try std.testing.expect(!v.scaleModeSupportedByVersionMinor(@backingInt(t.ScaleMode.hi6_lut64_g128), 8, 99));
    for ([_]u32{ 18, 19, 20, 21, 23, 255 }) |bad_sm| {
        try std.testing.expect(!v.scaleModeIsValid(bad_sm));
        try std.testing.expect(!v.scaleModeSupportedByVersionMinor(bad_sm, 9, 8));
    }
    for ([_]u32{ 3, 4, 5, 6, 7, 9 }) |bad_cb| try std.testing.expect(!v.codebookIsValid(bad_cb));
    try std.testing.expect(v.actModeIsValid(@backingInt(t.ActMode.i8_blk128)));
    try std.testing.expect(!v.actModeIsValid(4));
    try std.testing.expect(v.rotationIsValid(2));
    try std.testing.expect(!v.rotationIsValid(3));
}

test "sioq_v098 scaleBufferIsFinite across all dtypes" {
    try std.testing.expect(!v.scaleBufferIsFinite(.raw, &.{}));
    try std.testing.expect(v.scaleBufferIsFinite(.raw, &.{0xFF}));
    try std.testing.expect(v.scaleBufferIsFinite(.fp16, &.{ 0x00, 0x3C, 0x00, 0xBC }));
    try std.testing.expect(!v.scaleBufferIsFinite(.fp16, &.{ 0x01, 0x7E }));
    try std.testing.expect(!v.scaleBufferIsFinite(.fp16, &.{ 0x00, 0x7C }));
    try std.testing.expect(!v.scaleBufferIsFinite(.fp16, &.{0x00}));
    try std.testing.expect(v.scaleBufferIsFinite(.bf16, &.{ 0x80, 0x3F }));
    try std.testing.expect(!v.scaleBufferIsFinite(.bf16, &.{ 0x80, 0x7F }));
    try std.testing.expect(v.scaleBufferIsFinite(.fp32, &.{ 0x00, 0x00, 0x80, 0x3F }));
    try std.testing.expect(!v.scaleBufferIsFinite(.fp32, &.{ 0x00, 0x00, 0x80, 0x7F }));
    try std.testing.expect(!v.scaleBufferIsFinite(.fp32, &.{ 0x00, 0x00 }));
    try std.testing.expect(v.scaleBufferIsFinite(.e4m3, &.{ 0x38, 0x7E }));
    try std.testing.expect(!v.scaleBufferIsFinite(.e4m3, &.{ 0x38, 0x7F }));
    try std.testing.expect(v.scaleBufferIsFinite(.ue8m0, &.{ 0x00, 0xFE }));
    try std.testing.expect(!v.scaleBufferIsFinite(.ue8m0, &.{ 0x7F, 0xFF }));
}

test "sioq_v098 direct multi-shard reader, aux_blob, CRC32C, and drafter SHA matching" {
    if (comptime !r.supported) {
        try std.testing.expectError(error.Unsupported, r.SioqLoader.open("nonexistent"));
        return;
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [256]u8 = undefined;
    const dir_path = try tmpDirPath(&tmp, &pbuf);

    var buf0: [8192 + 512]u8 = @splat(0);
    for (buf0[4096 .. 4096 + 64], 0..) |*b, i| b.* = @intCast((i * 13 + 5) & 0xFF);
    var desc_aux: t.TensorDesc = std.mem.zeroes(t.TensorDesc);
    const nm = "aux.future_optional";
    @memcpy(desc_aux.name[0..nm.len], nm);
    desc_aux.shard_index = 1;
    desc_aux.tier = @backingInt(t.Tier.aux_blob);
    desc_aux.data_offset = 4096;
    desc_aux.data_bytes = 64;
    var buf1: [8192]u8 = @splat(0);
    @memcpy(buf1[4096 .. 4096 + 64], buf0[4096 .. 4096 + 64]);
    desc_aux.payload_crc32 = t.crc32c(buf1[4096 .. 4096 + 64], 0);
    desc_aux.reserved[8] = 99;
    desc_aux.reserved[9] = 1;
    desc_aux.reserved[10] = 0;

    var kvp = t.KvProfile{
        .global_k_fmt = 4,
        .global_v_fmt = 5,
        .swa_kv_fmt = 1,
        .flags = t.KvProfileFlags.DAMP_STATE,
        .auto_q8_ctx_thr = 32768,
        .swa_window = 4096,
        .profile_crc32c = 0,
    };
    kvp.profile_crc32c = kvp.computeCrc();

    const w_sha: [32]u8 = @splat(0x22);
    const s_sha: [32]u8 = @splat(0x44);
    var hdr0 = makeHeader(9, 8, 0, 2, 1, t.HdrFlags.HAS_KV_PROFILE | t.HdrFlags.HAS_AUX_OPTIONAL, .nv_sm12x);
    hdr0.payload_bytes = 0;
    hdr0.weights_sha256 = w_sha;
    hdr0.source_sha256 = s_sha;
    @memcpy(hdr0.reserved[0..16], std.mem.asBytes(&kvp));
    sealHeader(&hdr0);

    var hdr1 = makeHeader(9, 8, 1, 2, 0, t.HdrFlags.HAS_KV_PROFILE | t.HdrFlags.HAS_AUX_OPTIONAL, .nv_sm12x);
    hdr1.payload_bytes = 64;
    hdr1.weights_sha256 = w_sha;
    hdr1.source_sha256 = s_sha;
    @memcpy(hdr1.reserved[0..16], std.mem.asBytes(&kvp));
    sealHeader(&hdr1);

    @memcpy(buf0[0..256], std.mem.asBytes(&hdr0));
    @memcpy(buf0[8192 .. 8192 + 256], std.mem.asBytes(&desc_aux));
    @memcpy(buf1[0..256], std.mem.asBytes(&hdr1));
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf0);
    try writeTestFile(tmp.dir, "model-00001.sioq", &buf1);

    var ldr = try r.SioqLoader.open(dir_path);
    defer ldr.close();
    try ldr.verifyAll();
    try std.testing.expect(ldr.findTensor(nm) != null);
    try std.testing.expect(t.kvProfileHasDamp(ldr.kvProfile().?));

    var target = ldr;
    target.header.drafter_target_sha256 = w_sha;
    try std.testing.expect(r.SioqLoader.drafterMatchesTarget(&target, &ldr));
    target.header.drafter_target_sha256 = s_sha;
    try std.testing.expect(r.SioqLoader.drafterMatchesTarget(&target, &ldr));
    target.header.drafter_target_sha256 = @splat(0);
    try std.testing.expect(!r.SioqLoader.drafterMatchesTarget(&target, &ldr));
    target.header.drafter_target_sha256 = @splat(0x99);
    try std.testing.expect(!r.SioqLoader.drafterMatchesTarget(&target, &ldr));

    try std.testing.expectError(error.Unsupported, r.SioqLoader.openWithCaps(dir_path, t.VERSION_MAJOR_V7, 0, false));

    buf1[4096] ^= 0xFF;
    try writeTestFile(tmp.dir, "model-00001.sioq", &buf1);
    var corrupt = try r.SioqLoader.open(dir_path);
    defer corrupt.close();
    try std.testing.expectError(error.BadCrc, corrupt.verifyAll());
    buf1[4096] ^= 0xFF;

    hdr1.layout_abi = @backingInt(t.LayoutAbi.apple_nax);
    sealHeader(&hdr1);
    @memcpy(buf1[0..256], std.mem.asBytes(&hdr1));
    try writeTestFile(tmp.dir, "model-00001.sioq", &buf1);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
    hdr1.layout_abi = @backingInt(t.LayoutAbi.nv_sm12x);
    sealHeader(&hdr1);
    @memcpy(buf1[0..256], std.mem.asBytes(&hdr1));
    try writeTestFile(tmp.dir, "model-00001.sioq", &buf1);

    desc_aux.reserved[10] = t.AUX_FLAG_REQUIRED;
    @memcpy(buf0[8192 .. 8192 + 256], std.mem.asBytes(&desc_aux));
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf0);
    try std.testing.expectError(error.Unsupported, r.SioqLoader.open(dir_path));

    hdr0.tensor_table_offset = 8193;
    sealHeader(&hdr0);
    @memcpy(buf0[0..256], std.mem.asBytes(&hdr0));
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf0);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));

    buf0[100] ^= 0x01;
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf0);
    try std.testing.expectError(error.BadCrc, r.SioqLoader.open(dir_path));
}

test "sioq_v098 fail-closed HI6_LUT64 LUT symmetry and finite scale validators" {
    if (comptime !r.supported) {
        try std.testing.expectError(error.Unsupported, r.SioqLoader.open("nonexistent"));
        return;
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [256]u8 = undefined;
    const dir_path = try tmpDirPath(&tmp, &pbuf);

    var buf: [16384]u8 = @splat(0);
    var hdr = makeHeader(9, 8, 0, 1, 1, 0, .nv_sm12x);
    hdr.tensor_table_offset = 4096;
    hdr.payload_offset = 8192;
    hdr.payload_bytes = 8192;
    sealHeader(&hdr);
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));

    var d: t.TensorDesc = std.mem.zeroes(t.TensorDesc);
    @memcpy(d.name[0..3], "w.0");
    d.tier = @backingInt(t.Tier.hi6);
    d.act_mode = @backingInt(t.ActMode.i8_blk128);
    d.scale_mode = @backingInt(t.ScaleMode.hi6_lut64_g128);
    d.rows = 2;
    d.cols = 128;
    d.data_offset = 8192;
    d.data_bytes = 2 * 32 * 3;
    d.scale_offset = 12288;
    d.scale_bytes = 64 + 4;
    for (buf[12288 .. 12288 + 64], 0..) |*b, i| b.* = @intCast(i);
    buf[12288 + 64] = 0x00;
    buf[12288 + 65] = 0x3C;
    buf[12288 + 66] = 0x00;
    buf[12288 + 67] = 0x3C;
    @memcpy(buf[4096 .. 4096 + 256], std.mem.asBytes(&d));
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf);

    var ok = try r.SioqLoader.open(dir_path);
    ok.close();

    buf[12288 + 7] = 0x80;
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
    buf[12288 + 7] = 7;

    buf[12288 + 64] = 0x01;
    buf[12288 + 65] = 0x7E;
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
    buf[12288 + 64] = 0x00;
    buf[12288 + 65] = 0x3C;

    d.act_mode = @backingInt(t.ActMode.i8_rot);
    @memcpy(buf[4096 .. 4096 + 256], std.mem.asBytes(&d));
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
    d.act_mode = @backingInt(t.ActMode.i8_blk128);

    hdr.version_minor = 7;
    sealHeader(&hdr);
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    @memcpy(buf[4096 .. 4096 + 256], std.mem.asBytes(&d));
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf);
    try std.testing.expectError(error.Unsupported, r.SioqLoader.open(dir_path));

    hdr.version_minor = 8;
    sealHeader(&hdr);
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    d.tier = @backingInt(t.Tier.fp6_e2m3);
    d.scale_mode = @backingInt(t.ScaleMode.ue8m0_raw);
    d.act_mode = @backingInt(t.ActMode.fp16);
    d.rows = 1;
    d.cols = 32;
    d.data_bytes = 24;
    d.scale_bytes = 1;
    buf[12288] = 0xFF;
    @memcpy(buf[4096 .. 4096 + 256], std.mem.asBytes(&d));
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
}

test "sioq_v098 SIOQHI01 companion and HI_FLAG_SHARED_SOURCE validation" {
    const alloc = std.testing.allocator;
    const sha: [32]u8 = @splat(0xAB);
    const fsz: usize = 65536 + 2 * 4 * 65536;
    const buf = try alloc.alloc(u8, fsz);
    defer alloc.free(buf);
    @memset(buf, 0);

    var hdr = makeHiHeader(fsz, .refinement_plane, hi.HI_FLAG_SEALED | hi.HI_FLAG_SCALE_SHARED, sha);
    @memcpy(buf[0..@sizeOf(hi.HiCompanionHeader)], std.mem.asBytes(&hdr));
    const parsed = try hi.validateHiCompanion(buf, sha);
    try std.testing.expectEqual(@as(u16, @backingInt(hi.HiCompanionKind.refinement_plane)), parsed.companion_kind);

    hdr.hot_tier = 26;
    hdr.header_crc32 = 0;
    hdr.header_crc32 = t.crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..@sizeOf(hi.HiCompanionHeader)], std.mem.asBytes(&hdr));
    try std.testing.expectError(error.Unsupported, hi.validateHiCompanion(buf, sha));

    hdr = makeHiHeader(fsz, .refinement_plane, hi.HI_FLAG_SEALED, sha);
    @memcpy(buf[0..@sizeOf(hi.HiCompanionHeader)], std.mem.asBytes(&hdr));
    var bad_sha = sha;
    bad_sha[0] ^= 1;
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, bad_sha));
    buf[16] ^= 0xFF;
    try std.testing.expectError(error.BadCrc, hi.validateHiCompanion(buf, sha));
    buf[16] ^= 0xFF;

    hdr.flags = 0;
    hdr.header_crc32 = 0;
    hdr.header_crc32 = t.crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..@sizeOf(hi.HiCompanionHeader)], std.mem.asBytes(&hdr));
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, sha));

    const src_sha: [32]u8 = @splat(0x5A);
    const other_w_sha: [32]u8 = @splat(0x33);
    hdr = makeHiHeader(fsz, .full_replace, hi.HI_FLAG_SEALED | hi.HI_FLAG_SHARED_SOURCE, src_sha);
    @memcpy(buf[0..@sizeOf(hi.HiCompanionHeader)], std.mem.asBytes(&hdr));
    const ss = try hi.validateHiCompanionEx(buf, other_w_sha, src_sha);
    try std.testing.expect((ss.flags & hi.HI_FLAG_SHARED_SOURCE) != 0);
    try std.testing.expectError(error.KeyMismatch, hi.validateHiCompanion(buf, other_w_sha));
    _ = try hi.validateHiCompanion(buf, src_sha);
    const zero_sha: [32]u8 = @splat(0);
    var bad_src = src_sha;
    bad_src[0] ^= 0xFF;
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanionEx(buf, other_w_sha, zero_sha));
    try std.testing.expectError(error.KeyMismatch, hi.validateHiCompanionEx(buf, other_w_sha, bad_src));
    for ([_]hi.HiCompanionKind{ .refinement_plane, .neuron_subslab, .rm13_halfbit }) |k| {
        hdr = makeHiHeader(fsz, k, hi.HI_FLAG_SEALED | hi.HI_FLAG_SHARED_SOURCE, src_sha);
        @memcpy(buf[0..@sizeOf(hi.HiCompanionHeader)], std.mem.asBytes(&hdr));
        try std.testing.expectError(error.Unsupported, hi.validateHiCompanionEx(buf, other_w_sha, src_sha));
    }
}

test "sioq_v098 validateKvChannelMean, validateSlabDescs, and validatePleTable" {
    var kv_blob: [128]u8 = @splat(0);
    const pbytes: usize = 2 * 2 * 4 * 2;
    var kv_hdr = t.KvChannelMeanHeader{
        .magic = t.KV_MEAN_MAGIC,
        .version = t.KV_MEAN_HEADER_VERSION,
        .dtype = @backingInt(t.KvMeanDtype.fp16),
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 4,
        .flags = t.KvMeanFlags.HAS_MU_K,
        .data_offset = 64,
        .payload_crc32 = t.crc32c(kv_blob[64 .. 64 + pbytes], 0),
        .header_crc32 = 0,
        .reserved = @splat(0),
    };
    kv_hdr.header_crc32 = t.crc32c(std.mem.asBytes(&kv_hdr), 0);
    @memcpy(kv_blob[0..64], std.mem.asBytes(&kv_hdr));
    _ = try v.validateKvChannelMean(&kv_blob);

    kv_blob[64] = 0x01;
    kv_blob[65] = 0x7E;
    kv_hdr.payload_crc32 = t.crc32c(kv_blob[64 .. 64 + pbytes], 0);
    kv_hdr.header_crc32 = 0;
    kv_hdr.header_crc32 = t.crc32c(std.mem.asBytes(&kv_hdr), 0);
    @memcpy(kv_blob[0..64], std.mem.asBytes(&kv_hdr));
    try std.testing.expectError(error.InvalidArg, v.validateKvChannelMean(&kv_blob));

    const slab_b: u32 = 4 * 1 * (8 * 128);
    const ok_slabs = [_]t.SlabDesc{
        .{ .rate_q4 = 8, .codebook = @backingInt(t.Codebook.pop25), .data_bytes = slab_b, .data_rel_off = 0 },
        .{ .rate_q4 = 8, .codebook = @backingInt(t.Codebook.pop25), .data_bytes = slab_b, .data_rel_off = slab_b },
    };
    try v.validateSlabDescs(&ok_slabs, 256, 128, slab_b * 2);
    const ov_slabs = [_]t.SlabDesc{
        .{ .rate_q4 = 8, .codebook = @backingInt(t.Codebook.pop25), .data_bytes = slab_b, .data_rel_off = 0 },
        .{ .rate_q4 = 8, .codebook = @backingInt(t.Codebook.pop25), .data_bytes = slab_b, .data_rel_off = 128 },
    };
    try std.testing.expectError(error.InvalidArg, v.validateSlabDescs(&ov_slabs, 256, 128, slab_b * 2));

    var ple_blob: [128]u8 = @splat(0);
    var ple_hdr = t.PleTableHeader{
        .magic = t.PLE_MAGIC,
        .version = t.PLE_HEADER_VERSION,
        .encoding = @backingInt(t.PleEncoding.nf4_row),
        .num_rows = 1,
        .row_dim = 16,
        .row_stride_bytes = 10,
        .data_offset = 64,
        .flags = 0,
        .header_crc32 = 0,
        .reserved = @splat(0),
    };
    ple_hdr.header_crc32 = t.crc32c(std.mem.asBytes(&ple_hdr), 0);
    @memcpy(ple_blob[0..64], std.mem.asBytes(&ple_hdr));
    _ = try v.validatePleTable(&ple_blob);
    try std.testing.expectEqual(@as(u32, 66), v.pleRowBytes(.nf4_row, 128));
    ple_blob[12] ^= 1;
    try std.testing.expectError(error.BadCrc, v.validatePleTable(&ple_blob));
}

test "sioq_v098_c12 exhaustive 65536/65536 0-ULP roundtrip and refusals" {
    const a = std.testing.allocator;
    const all = try a.alloc(u16, 65536);
    defer a.free(all);
    for (all, 0..) |*val, i| val.* = @intCast(i);

    const blob = try a.alloc(u8, try c12.maxBytes(all.len));
    defer a.free(blob);
    const used = try c12.encode(all, blob);
    try std.testing.expect(c12.isMagic(blob[0..used]));

    const dec = try a.alloc(u16, 65536);
    defer a.free(dec);
    try c12.decode(blob[0..used], dec);
    try std.testing.expectEqualSlices(u16, all, dec);

    const slice_out = try a.alloc(u16, 17 * 64);
    defer a.free(slice_out);
    try c12.decodeRowSlice(blob[0..used], 64, 123, 17, slice_out);
    try std.testing.expectEqualSlices(u16, all[123 * 64 .. (123 + 17) * 64], slice_out);

    const row_esc = try a.alloc(u32, 1024);
    defer a.free(row_esc);
    try c12.buildRowEscOffsets(blob[0..used], 1024, 64, row_esc);
    try std.testing.expectEqual(@as(u32, 0), row_esc[0]);

    const zeros: [24]u8 = @splat(0);
    try std.testing.expectError(error.BadMagic, c12.parse(&zeros));
    try std.testing.expectError(error.Truncated, c12.parse(blob[0 .. used - 1]));
    try std.testing.expectError(error.InvalidArg, c12.decode(blob[0..used], dec[0..10]));
    try std.testing.expectError(error.InvalidArg, c12.decodeRowSlice(blob[0..used], 48, 0, 1, slice_out[0..48]));
}

test "sioq_v098_c12 realistic BF16 weights compress under 12.6 bpw with 0-ULP exactness" {
    const a = std.testing.allocator;
    const n_elems: usize = 32 * 256;
    const src = try a.alloc(u16, n_elems);
    defer a.free(src);
    var rng = std.Random.DefaultPrng.init(0xC12_BEEF);
    const rand = rng.random();
    for (src) |*val| {
        var s: f32 = 0;
        for (0..6) |_| s += rand.float(f32) - 0.5;
        const bits: u32 = @bitCast(s * 0.04);
        val.* = @truncate(bits >> 16);
    }
    const blob = try a.alloc(u8, try c12.maxBytes(n_elems));
    defer a.free(blob);
    const used = try c12.encode(src, blob);
    const bpw = @as(f64, @floatFromInt(used)) * 8.0 / @as(f64, @floatFromInt(n_elems));
    try std.testing.expect(bpw < 12.6);

    const dec = try a.alloc(u16, n_elems);
    defer a.free(dec);
    try c12.decode(blob[0..used], dec);
    try std.testing.expectEqualSlices(u16, src, dec);
}

test "sioq_v098 rejects out-of-payload tensors, payload overflow, and metadata overlap" {
    var buf: [24576]u8 = @splat(0);
    var hdr = makeHeader(9, 8, 0, 1, 1, 0, .nv_sm12x);
    hdr.tensor_table_offset = 8192;
    hdr.payload_offset = 16384;
    hdr.payload_bytes = 256;
    sealHeader(&hdr);

    var d: t.TensorDesc = std.mem.zeroes(t.TensorDesc);
    @memcpy(d.name[0..4], "w.bf");
    d.tier = @backingInt(t.Tier.native_bf16);
    d.act_mode = @backingInt(t.ActMode.bf16);
    d.scale_mode = @backingInt(t.ScaleMode.none);
    d.rows = 8;
    d.cols = 16;
    d.data_offset = 0;
    d.data_bytes = 256;
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    d.payload_crc32 = t.crc32c(buf[0..256], 0);
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&d));
    try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, &buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
    if (comptime r.supported) {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var pbuf: [256]u8 = undefined;
        const dir_path = try tmpDirPath(&tmp, &pbuf);
        try writeTestFile(tmp.dir, "model-00000.sioq", &buf);
        try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));

        var ovf = hdr;
        ovf.payload_offset = std.math.maxInt(u64) - 1;
        ovf.payload_bytes = 4096;
        sealHeader(&ovf);
        try std.testing.expectError(error.Overflow, v.validateShardHeader(std.mem.asBytes(&ovf), 0));
        @memcpy(buf[0..256], std.mem.asBytes(&ovf));
        try writeTestFile(tmp.dir, "model-00000.sioq", &buf);
        try std.testing.expectError(error.Overflow, r.SioqLoader.open(dir_path));

        hdr.payload_bytes = 128;
        sealHeader(&hdr);
        d.data_offset = 16384;
        d.payload_crc32 = t.crc32c(buf[16384 .. 16384 + 256], 0);
        @memcpy(buf[0..256], std.mem.asBytes(&hdr));
        @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&d));
        try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, &buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
        try writeTestFile(tmp.dir, "model-00000.sioq", &buf);
        try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));

        hdr.tensor_table_offset = 16384;
        hdr.payload_bytes = 4096;
        sealHeader(&hdr);
        @memcpy(buf[0..256], std.mem.asBytes(&hdr));
        @memcpy(buf[16384 .. 16384 + 256], std.mem.asBytes(&d));
        try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, &buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
        try writeTestFile(tmp.dir, "model-00000.sioq", &buf);
        try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
    } else {
        var ovf = hdr;
        ovf.payload_offset = std.math.maxInt(u64) - 1;
        ovf.payload_bytes = 4096;
        sealHeader(&ovf);
        try std.testing.expectError(error.Overflow, v.validateShardHeader(std.mem.asBytes(&ovf), 0));
        hdr.payload_bytes = 128;
        sealHeader(&hdr);
        d.data_offset = 16384;
        try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, &buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
        hdr.tensor_table_offset = 16384;
        hdr.payload_bytes = 4096;
        sealHeader(&hdr);
        try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, &buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
    }
}

test "sioq_v098_c12 rejects u32 escape count overflow" {
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), try c12.checkedEscCount(std.math.maxInt(u32)));
    if (@sizeOf(usize) > @sizeOf(u32)) {
        try std.testing.expectError(error.Overflow, c12.checkedEscCount(@as(usize, std.math.maxInt(u32)) + 1));
    }
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), try c12.checkedEscAdd(std.math.maxInt(u32) - 1, 1));
    try std.testing.expectError(error.Overflow, c12.checkedEscAdd(std.math.maxInt(u32), 1));
}

test {
    _ = @import("sioq_v098_regress_test.zig");
}
