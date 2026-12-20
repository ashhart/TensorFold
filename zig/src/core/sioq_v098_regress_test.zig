//! Regression tests for SiOQ v0.9.8 dense tier sizes, multi-shard identity, and SIOQHI01 tables.

const std = @import("std");
const t = @import("sioq_v098_types.zig");
const v = @import("sioq_v098_validate.zig");
const r = @import("sioq_v098_reader.zig");
const hi = @import("sioq_v098_hi.zig");
const c12 = @import("sioq_v098_c12.zig");
const ts = @import("sioq_v098_tier_sizes.zig");

fn writeFile(dir: std.Io.Dir, name: []const u8, data: []const u8) !void {
    const f = try dir.createFile(std.testing.io, name, .{ .truncate = true });
    defer f.close(std.testing.io);
    try f.writeStreamingAll(std.testing.io, data);
}

fn tmpPath(tmp: *std.testing.TmpDir, buf: []u8) ![]const u8 {
    return std.fmt.bufPrint(buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

fn makeHdr(shard_idx: u32, shard_cnt: u32, tensor_cnt: u32, flags: u32) t.FileHeader {
    var hdr: t.FileHeader = std.mem.zeroes(t.FileHeader);
    hdr.magic = t.MAGIC_V6;
    hdr.version_major = t.VERSION_MAJOR_V9;
    hdr.version_minor = t.VERSION_MINOR;
    hdr.header_bytes = @sizeOf(t.FileHeader);
    hdr.shard_index = shard_idx;
    hdr.shard_count = shard_cnt;
    hdr.tensor_count = tensor_cnt;
    hdr.max_shard_bytes = 16 * 1024 * 1024;
    hdr.tensor_table_offset = 8192;
    hdr.payload_offset = 16384;
    hdr.flags = flags;
    hdr.layout_abi = @backingInt(t.LayoutAbi.nv_sm12x);
    hdr.payload_align_bytes = 4096;
    hdr.source_sha256 = @splat(0x44);
    hdr.weights_sha256 = @splat(0x22);
    hdr.header_crc32 = t.crc32c(std.mem.asBytes(&hdr), 0);
    return hdr;
}

fn sealHdr(hdr: *t.FileHeader) void {
    hdr.header_crc32 = 0;
    hdr.header_crc32 = t.crc32c(std.mem.asBytes(hdr), 0);
}

fn sealHi(hdr: *hi.HiCompanionHeader) void {
    hdr.header_crc32 = 0;
    hdr.header_crc32 = t.crc32c(std.mem.asBytes(hdr), 0);
}

fn makeBaseHi(fsz: usize, flags: u32, sha: [32]u8) hi.HiCompanionHeader {
    var hdr: hi.HiCompanionHeader = std.mem.zeroes(hi.HiCompanionHeader);
    hdr.magic = hi.HI_COMPANION_MAGIC;
    hdr.version_major = hi.HI_HEADER_VERSION;
    hdr.header_bytes = @sizeOf(hi.HiCompanionHeader);
    hdr.layout_abi = @backingInt(t.LayoutAbi.nv_sm12x);
    hdr.payload_align_bytes = hi.HI_ALIGN_UNIVERSAL;
    hdr.cold_tier = @backingInt(t.Tier.nvfp4);
    hdr.hot_tier = @backingInt(t.Tier.mxfp4);
    hdr.companion_kind = @backingInt(hi.HiCompanionKind.full_replace);
    hdr.flags = flags;
    hdr.num_model_layers = 4;
    hdr.num_moe_layers = 2;
    hdr.first_moe_layer = 2;
    hdr.num_experts = 2;
    hdr.hidden_dim = 2048;
    hdr.moe_inter_dim = 512;
    hdr.sub_n_cols = 512;
    hdr.file_bytes = fsz;
    hdr.payload_offset = 65536;
    hdr.up_bytes = 32768;
    hdr.dn_bytes = 32768;
    hdr.expert_stride = 65536;
    hdr.target_weights_sha256 = sha;
    sealHi(&hdr);
    return hdr;
}

test "sioq_v098 rejects truncated dense tiers and enforces exhaustive tier geometry" {
    const alloc = std.testing.allocator;
    const buf = try alloc.alloc(u8, 65536);
    defer alloc.free(buf);
    @memset(buf, 0);

    var hdr = makeHdr(0, 1, 1, 0);
    hdr.payload_bytes = 65536 - 16384;
    sealHdr(&hdr);
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));

    // Exact reproduction: 128x128 native_bf16 with 1-byte payload must fail open & validate.
    var d: t.TensorDesc = std.mem.zeroes(t.TensorDesc);
    @memcpy(d.name[0..4], "w.bf");
    d.tier = @backingInt(t.Tier.native_bf16);
    d.act_mode = @backingInt(t.ActMode.bf16);
    d.scale_mode = @backingInt(t.ScaleMode.none);
    d.rows = 128;
    d.cols = 128;
    d.data_offset = 16384;
    d.data_bytes = 1;
    d.payload_crc32 = t.crc32c(buf[16384..16385], 0);
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&d));
    if (comptime r.supported) {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var pbuf: [256]u8 = undefined;
        const dir_path = try tmpPath(&tmp, &pbuf);
        try writeFile(tmp.dir, "model-00000.sioq", buf);
        try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
    } else {
        try std.testing.expectError(error.Unsupported, r.SioqLoader.open("nonexistent"));
    }
    try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));

    // Valid 128x128 native_bf16 (32,768 B) opens and verifies cleanly.
    d.data_bytes = 128 * 128 * 2;
    d.payload_crc32 = t.crc32c(buf[16384 .. 16384 + 32768], 0);
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&d));
    if (comptime r.supported) {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var pbuf: [256]u8 = undefined;
        const dir_path = try tmpPath(&tmp, &pbuf);
        try writeFile(tmp.dir, "model-00000.sioq", buf);
        var ok = try r.SioqLoader.open(dir_path);
        defer ok.close();
        try ok.verifyAll();
    }

    // Direct validateTensorDesc checks for remaining formerly-unvalidated tiers.
    d.data_bytes = 1;
    for ([_]t.Tier{ .native_fp16, .native_fp32, .fp8_e4m3, .mxfp4, .draft_mxfp4, .i8_head }) |tier| {
        d.tier = @backingInt(tier);
        d.scale_mode = switch (tier) {
            .mxfp4, .draft_mxfp4 => @backingInt(t.ScaleMode.ue8m0_raw),
            .i8_head => @backingInt(t.ScaleMode.g32_fp16_i8head),
            else => @backingInt(t.ScaleMode.none),
        };
        try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
    }

    // engram_tans_fp8 is explicitly refused as unsupported.
    d.tier = @backingInt(t.Tier.engram_tans_fp8);
    d.scale_mode = @backingInt(t.ScaleMode.none);
    try std.testing.expectError(error.Unsupported, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));

    // mxfp4 ue8m0_top3_pack is explicitly refused as unsupported.
    d.tier = @backingInt(t.Tier.mxfp4);
    d.scale_mode = @backingInt(t.ScaleMode.ue8m0_top3_pack);
    d.data_bytes = 128 * 64;
    try std.testing.expectError(error.Unsupported, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));

    // Valid nvfp4 passes; non-finite global fp32 scale is refused.
    d.tier = @backingInt(t.Tier.nvfp4);
    d.scale_mode = @backingInt(t.ScaleMode.g16_e4m3_tensor);
    d.rows = 16;
    d.cols = 32;
    d.num_experts = 1;
    d.data_bytes = 16 * 16;
    d.scale_offset = 20480;
    d.scale_bytes = 4 + 16 * 2;
    buf[20480..][0..4].* = @bitCast(@as(f32, 1.0));
    try v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097);
    buf[20480..][0..4].* = @bitCast(std.math.inf(f32));
    try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
    buf[20480..][0..4].* = @bitCast(@as(f32, 1.0));
    buf[20484] = 0x7F; // E4M3 NaN
    try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));

    // Valid trellis_i8 passes; wrong data_bytes fails.
    d.tier = @backingInt(t.Tier.trellis_i8);
    d.scale_mode = @backingInt(t.ScaleMode.trellis_g128_f16);
    d.codebook = @backingInt(t.Codebook.pop25);
    d.rate_q4 = 8;
    d.rows = 32;
    d.cols = 128;
    d.data_bytes = 8 * 128;
    d.scale_bytes = 32 * 2;
    @memset(buf[20480 .. 20480 + 64], 0);
    buf[20480] = 0x00;
    buf[20481] = 0x3C;
    try v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097);
    d.data_bytes -= 1;
    try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
    hdr.version_minor = t.VERSION_MINOR;
    sealHdr(&hdr);
}

test "sioq_v098 rejects multi-shard header identity mismatches" {
    if (comptime !r.supported) {
        try std.testing.expectError(error.Unsupported, r.SioqLoader.open("nonexistent"));
        return;
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [256]u8 = undefined;
    const dir_path = try tmpPath(&tmp, &pbuf);

    var buf0: [16384]u8 = @splat(0);
    var buf1: [16384]u8 = @splat(0);
    const hdr0 = makeHdr(0, 2, 0, t.HdrFlags.WEIGHTS_SHA256);
    const base1 = makeHdr(1, 2, 0, t.HdrFlags.WEIGHTS_SHA256);
    @memcpy(buf0[0..256], std.mem.asBytes(&hdr0));
    @memcpy(buf1[0..256], std.mem.asBytes(&base1));
    try writeFile(tmp.dir, "model-00000.sioq", &buf0);
    try writeFile(tmp.dir, "model-00001.sioq", &buf1);
    var ok = try r.SioqLoader.open(dir_path);
    ok.close();

    // Differing source_sha256 with valid CRC32C must fail.
    var bad1 = base1;
    bad1.source_sha256[0] ^= 0xFF;
    sealHdr(&bad1);
    @memcpy(buf1[0..256], std.mem.asBytes(&bad1));
    try writeFile(tmp.dir, "model-00001.sioq", &buf1);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));

    // Differing weights_sha256 with valid CRC32C must fail.
    bad1 = base1;
    bad1.weights_sha256[31] ^= 0x01;
    sealHdr(&bad1);
    @memcpy(buf1[0..256], std.mem.asBytes(&bad1));
    try writeFile(tmp.dir, "model-00001.sioq", &buf1);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));

    // Differing profile with valid CRC32C must fail.
    bad1 = base1;
    bad1.profile = 7;
    sealHdr(&bad1);
    @memcpy(buf1[0..256], std.mem.asBytes(&bad1));
    try writeFile(tmp.dir, "model-00001.sioq", &buf1);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
}

test "sioq_v098 SIOQHI01 validates flags, layer map, and expert CRC32C tables" {
    const alloc = std.testing.allocator;
    const sha: [32]u8 = @splat(0x77);
    const total_recs: usize = 2 * 2;
    const lm_off: usize = 256;
    const crc_off: usize = 320;
    const fsz: usize = 65536 + total_recs * 65536;
    const buf = try alloc.alloc(u8, fsz);
    defer alloc.free(buf);
    @memset(buf, 0);

    for (0..total_recs) |idx| {
        const rec_off = 65536 + idx * 65536;
        buf[rec_off] = @intCast(idx + 1);
        const rec_crc = t.crc32c(buf[rec_off .. rec_off + 65536], 0);
        std.mem.writeInt(u32, buf[crc_off + idx * 4 ..][0..4], rec_crc, .little);
    }
    const valid_lm = [4]i32{ -1, 0, -1, 1 };
    for (valid_lm, 0..) |val, i| {
        std.mem.writeInt(i32, buf[lm_off + i * 4 ..][0..4], val, .little);
    }

    const both_flags = hi.HI_FLAG_SEALED | hi.HI_FLAG_HAS_LAYER_MAP | hi.HI_FLAG_HAS_EXPERT_CRC32;
    var hdr = makeBaseHi(fsz, both_flags, sha);
    hdr.layer_map_offset = lm_off;
    hdr.expert_crc_offset = crc_off;
    sealHi(&hdr);
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    _ = try hi.validateHiCompanion(buf, sha);

    // Unknown flag bit outside HI_FLAG_KNOWN_MASK must fail with Unsupported.
    var bad = hdr;
    bad.flags = both_flags | (1 << 6);
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.Unsupported, hi.validateHiCompanion(buf, sha));

    // Contiguous span overflowing num_model_layers without layer map must fail.
    bad = makeBaseHi(fsz, hi.HI_FLAG_SEALED, sha);
    bad.first_moe_layer = 3;
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, sha));

    // Out-of-file layer_map_offset and expert_crc_offset must fail.
    bad = hdr;
    bad.layer_map_offset = fsz + 64;
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, sha));

    bad = hdr;
    bad.expert_crc_offset = fsz + 64;
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, sha));

    // Overlapping layer map and payload must fail.
    bad = hdr;
    bad.layer_map_offset = 65536;
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, sha));

    // Overlapping layer map and expert CRC table must fail.
    bad = hdr;
    bad.expert_crc_offset = lm_off;
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, sha));

    // Duplicate MoE index and wrong count in layer map must fail.
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    std.mem.writeInt(i32, buf[lm_off + 12 ..][0..4], 0, .little);
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, sha));
    std.mem.writeInt(i32, buf[lm_off + 12 ..][0..4], 2, .little);
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, sha));
    std.mem.writeInt(i32, buf[lm_off + 12 ..][0..4], -1, .little);
    try std.testing.expectError(error.InvalidArg, hi.validateHiCompanion(buf, sha));
    std.mem.writeInt(i32, buf[lm_off + 12 ..][0..4], 1, .little);

    // Corrupt expert CRC32C entry must fail with BadCrc.
    buf[crc_off] ^= 0x01;
    try std.testing.expectError(error.BadCrc, hi.validateHiCompanion(buf, sha));

    // Invalid layout_abi, scale_mode, and rotation (including 0xffff) must fail with Unsupported.
    buf[crc_off] ^= 0x01;
    bad = hdr;
    bad.layout_abi = 0xffff;
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.Unsupported, hi.validateHiCompanion(buf, sha));

    bad = hdr;
    bad.scale_mode = 0xffff;
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.Unsupported, hi.validateHiCompanion(buf, sha));

    bad = hdr;
    bad.scale_mode = 18;
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.Unsupported, hi.validateHiCompanion(buf, sha));

    bad = hdr;
    bad.rotation = 0xffff;
    sealHi(&bad);
    @memcpy(buf[0..256], std.mem.asBytes(&bad));
    try std.testing.expectError(error.Unsupported, hi.validateHiCompanion(buf, sha));
}

test "sioq_v098 rejects bad mixed_expert_bank sub-tiers and sub-128 MXFP4 tiles" {
    const alloc = std.testing.allocator;
    const buf = try alloc.alloc(u8, 65536);
    defer alloc.free(buf);
    @memset(buf, 0);

    var hdr = makeHdr(0, 1, 1, 0);
    hdr.payload_bytes = 65536 - 16384;
    sealHdr(&hdr);

    // Exact reproduction: 128x128 mixed bank with 1 B data and 0-byte native_bf16 expert.
    var d: t.TensorDesc = std.mem.zeroes(t.TensorDesc);
    d.tier = @backingInt(t.Tier.mixed_expert_bank);
    d.act_mode = @backingInt(t.ActMode.bf16);
    d.scale_mode = @backingInt(t.ScaleMode.none);
    d.rows = 128;
    d.cols = 128;
    d.num_experts = 1;
    d.data_offset = 16384;
    d.data_bytes = 1;
    d.aux_offset = 57344;
    d.aux_bytes = @sizeOf(t.ExpertTierEntry);
    var e0: t.ExpertTierEntry = std.mem.zeroes(t.ExpertTierEntry);
    e0.sub_tier = @backingInt(t.Tier.native_bf16);
    @memcpy(buf[57344 .. 57344 + @sizeOf(t.ExpertTierEntry)], std.mem.asBytes(&e0));
    try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));

    // Valid 2-expert native_bf16 mixed bank passes; truncated expert or bad divisibility fails.
    d.num_experts = 2;
    d.data_bytes = 128 * 128 * 2;
    d.aux_bytes = 2 * @sizeOf(t.ExpertTierEntry);
    const e_bytes: u32 = 64 * 128 * 2;
    const ents = [2]t.ExpertTierEntry{
        .{ .expert_id = 0, .sub_tier = @backingInt(t.Tier.native_bf16), .rate_q4 = 0, .codebook = 0, .flags = 0, .data_bytes = e_bytes, .data_rel_off = 0, .scale_rel_off = 0, .scale_bytes = 0 },
        .{ .expert_id = 1, .sub_tier = @backingInt(t.Tier.native_bf16), .rate_q4 = 0, .codebook = 0, .flags = 0, .data_bytes = e_bytes, .data_rel_off = e_bytes, .scale_rel_off = 0, .scale_bytes = 0 },
    };
    @memcpy(buf[57344 .. 57344 + @sizeOf(@TypeOf(ents))], std.mem.asBytes(&ents));
    try v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097);

    var bad_ents = ents;
    bad_ents[1].data_bytes = e_bytes - 2;
    @memcpy(buf[57344 .. 57344 + @sizeOf(@TypeOf(bad_ents))], std.mem.asBytes(&bad_ents));
    try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));

    // Non-divisible rows / num_experts rejected.
    @memcpy(buf[57344 .. 57344 + @sizeOf(@TypeOf(ents))], std.mem.asBytes(&ents));
    d.rows = 127;
    try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
    d.rows = 128;

    // Container / unsupported sub-tiers rejected with Unsupported.
    for ([_]t.Tier{ .mixed_expert_bank, .slab_trellis_i8, .aux_blob, .engram_tans_fp8 }) |sub_t| {
        bad_ents = ents;
        bad_ents[0].sub_tier = @intCast(@backingInt(sub_t));
        @memcpy(buf[57344 .. 57344 + @sizeOf(@TypeOf(bad_ents))], std.mem.asBytes(&bad_ents));
        try std.testing.expectError(error.Unsupported, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));
    }

    // trellis_i8 sub-tier with mismatched scale_bytes rejected.
    d.num_experts = 1;
    d.rows = 32;
    d.cols = 128;
    d.scale_mode = @backingInt(t.ScaleMode.trellis_g128_f16);
    d.data_bytes = 8 * 128;
    d.scale_offset = 53248;
    d.scale_bytes = 32 * 2;
    d.aux_bytes = @sizeOf(t.ExpertTierEntry);
    var te: t.ExpertTierEntry = std.mem.zeroes(t.ExpertTierEntry);
    te.sub_tier = @backingInt(t.Tier.trellis_i8);
    te.codebook = @backingInt(t.Codebook.pop25);
    te.rate_q4 = 8;
    te.data_bytes = 8 * 128;
    te.scale_bytes = 32 * 2 - 2;
    buf[53248] = 0x00;
    buf[53249] = 0x3C;
    @memcpy(buf[57344 .. 57344 + @sizeOf(t.ExpertTierEntry)], std.mem.asBytes(&te));
    try std.testing.expectError(error.InvalidArg, v.validateTensorDesc(d, buf, 1, 4096, hdr, 9, 8, t.AUX_KNOWN_MASK_V097));

    // MXFP4 / draft_mxfp4 tile128_fp16 with sub-128 or non-multiple cols must fail.
    for ([_]t.Tier{ .mxfp4, .draft_mxfp4 }) |tier| {
        var md: t.TensorDesc = std.mem.zeroes(t.TensorDesc);
        md.tier = @backingInt(tier);
        md.scale_mode = @backingInt(t.ScaleMode.tile128_fp16);
        md.rows = 128;
        md.cols = 32;
        md.data_bytes = 128 * 16;
        md.scale_bytes = 0;
        try std.testing.expectError(error.InvalidArg, ts.validateTierSizes(md, 0));

        md.cols = 192;
        md.data_bytes = 128 * 96;
        md.scale_bytes = 2;
        try std.testing.expectError(error.InvalidArg, ts.validateTierSizes(md, 0));

        md.cols = 128;
        md.data_bytes = 128 * 64;
        md.scale_bytes = 2;
        try ts.validateTierSizes(md, 0);
    }

    var hd: t.TensorDesc = std.mem.zeroes(t.TensorDesc);
    hd.scale_mode = @backingInt(t.ScaleMode.hi4_g128_u4);
    hd.rows = 16;
    hd.cols = 64;
    try std.testing.expectError(error.InvalidArg, ts.hi4SuperBytes(hd));
}

test "sioq_v098 rejects duplicate names, shard ABI mismatches, and embedded NUL paths" {
    if (comptime !r.supported) {
        try std.testing.expectError(error.Unsupported, r.SioqLoader.open("nonexistent"));
        return;
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [256]u8 = undefined;
    const dir_path = try tmpPath(&tmp, &pbuf);

    var buf0: [32768]u8 = @splat(0);
    var buf1: [32768]u8 = @splat(0);
    var hdr0 = makeHdr(0, 2, 2, t.HdrFlags.WEIGHTS_SHA256);
    hdr0.payload_bytes = 32768 - 16384;
    hdr0.tile_m = 64;
    hdr0.tile_n = 64;
    hdr0.tile_k = 32;
    sealHdr(&hdr0);
    var base1 = makeHdr(1, 2, 0, t.HdrFlags.WEIGHTS_SHA256);
    base1.payload_bytes = 32768 - 16384;
    base1.tile_m = 64;
    base1.tile_n = 64;
    base1.tile_k = 32;
    sealHdr(&base1);

    var d0: t.TensorDesc = std.mem.zeroes(t.TensorDesc);
    @memcpy(d0.name[0..3], "w.0");
    d0.shard_index = 0;
    d0.tier = @backingInt(t.Tier.native_bf16);
    d0.scale_mode = @backingInt(t.ScaleMode.none);
    d0.rows = 4;
    d0.cols = 4;
    d0.data_offset = 16384;
    d0.data_bytes = 32;
    d0.payload_crc32 = t.crc32c(buf0[16384 .. 16384 + 32], 0);

    var d1 = d0;
    @memcpy(d1.name[0..3], "w.1");
    d1.shard_index = 1;
    d1.payload_crc32 = t.crc32c(buf1[16384 .. 16384 + 32], 0);

    @memcpy(buf0[0..256], std.mem.asBytes(&hdr0));
    @memcpy(buf0[8192 .. 8192 + 256], std.mem.asBytes(&d0));
    @memcpy(buf0[8192 + 256 .. 8192 + 512], std.mem.asBytes(&d1));
    @memcpy(buf1[0..256], std.mem.asBytes(&base1));
    try writeFile(tmp.dir, "model-00000.sioq", &buf0);
    try writeFile(tmp.dir, "model-00001.sioq", &buf1);
    var ok = try r.SioqLoader.open(dir_path);
    ok.close();

    // Embedded NUL in directory path must fail before C open truncation.
    var nul_buf: [300]u8 = undefined;
    @memcpy(nul_buf[0..dir_path.len], dir_path);
    const suffix = "\x00/ignored";
    @memcpy(nul_buf[dir_path.len .. dir_path.len + suffix.len], suffix);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(nul_buf[0 .. dir_path.len + suffix.len]));

    // Duplicate tensor name across shards must fail open.
    var dup = d1;
    @memcpy(dup.name[0..3], "w.0");
    @memcpy(buf0[8192 + 256 .. 8192 + 512], std.mem.asBytes(&dup));
    try writeFile(tmp.dir, "model-00000.sioq", &buf0);
    try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
    @memcpy(buf0[8192 + 256 .. 8192 + 512], std.mem.asBytes(&d1));
    try writeFile(tmp.dir, "model-00000.sioq", &buf0);

    // Later-shard unknown abi_flags returns Unsupported; altered abi_flags/tile_m/n/k return InvalidArg.
    var bad1 = base1;
    bad1.abi_flags = 1 << 15;
    sealHdr(&bad1);
    @memcpy(buf1[0..256], std.mem.asBytes(&bad1));
    try writeFile(tmp.dir, "model-00001.sioq", &buf1);
    try std.testing.expectError(error.Unsupported, r.SioqLoader.open(dir_path));

    inline for (.{ "abi_flags", "tile_m", "tile_n", "tile_k" }) |field| {
        bad1 = base1;
        @field(bad1, field) = if (comptime std.mem.eql(u8, field, "abi_flags")) t.AbiFlags.DISCRETE_STAGING else 128;
        sealHdr(&bad1);
        @memcpy(buf1[0..256], std.mem.asBytes(&bad1));
        try writeFile(tmp.dir, "model-00001.sioq", &buf1);
        try std.testing.expectError(error.InvalidArg, r.SioqLoader.open(dir_path));
    }
}

test "sioq_v098_c12 rejects exponent delta underflow and maxBytes overflow" {
    try std.testing.expectError(error.Overflow, c12.maxBytes(std.math.maxInt(usize)));
    try std.testing.expectEqual(@as(usize, 20), try c12.maxBytes(0));
    try std.testing.expectEqual(@as(usize, 16 + 1 + 16 + 32 + 4 + 32), try c12.maxBytes(32));

    // Craft SC12 blob with 1 block (32 elems), base_exp[0] = 0, delta[0] = 1 (would wrap to 255 / Inf).
    var blob: [16 + 1 + 16 + 32 + 4]u8 = @splat(0);
    std.mem.writeInt(u32, blob[0..4], c12.MAGIC, .little);
    std.mem.writeInt(u16, blob[4..6], c12.VERSION, .little);
    std.mem.writeInt(u16, blob[6..8], c12.FLAGS, .little);
    std.mem.writeInt(u64, blob[8..16], 32, .little);
    blob[16] = 0; // base_exp[0]
    blob[17] = 0x01; // nib 0 = 1 > base_exp 0

    var out: [32]u16 = @splat(0);
    try std.testing.expectError(error.InvalidArg, c12.decode(&blob, &out));
    try std.testing.expectError(error.InvalidArg, c12.decodeRowSlice(&blob, 32, 0, 1, &out));
}
