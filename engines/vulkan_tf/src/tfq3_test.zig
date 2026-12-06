//! TFQ3 TFPN v4 shard write/parse and header bounds checks (host, no device).
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const tfq3 = @import("tfq3.zig");

const is_windows = builtin.os.tag == .windows;

const Profile = tfq3.Profile;
const TfpnHeader = tfq3.TfpnHeader;
const TfpnTensorMeta = tfq3.TfpnTensorMeta;
const page_size = tfq3.page_size;
const flag_fwht128 = tfq3.flag_fwht128;
const block_size = tfq3.block_size;
const canonicalModule = tfq3.canonicalModule;
const expectedScaleCount = tfq3.expectedScaleCount;
const expectedWordCount = tfq3.expectedWordCount;
const parseTfpnV4Bytes = tfq3.parseTfpnV4Bytes;
const writeTfpnV4Shard = tfq3.writeTfpnV4Shard;
const listTffpwFiles = tfq3.listTffpwFiles;
const format_version_v4 = tfq3.format_version_v4;

test "tfq3 tffpw v4 shard write, parse, and profile checks" {
    const a = std.testing.allocator;
    const path = "/tmp/vktf_tfq3_test.tffpw";
    defer if (comptime !is_windows) {
        _ = std.c.unlink(path);
    };

    try std.testing.expectEqual(Profile.p3_5b, Profile.parse("3.5b").?);
    try std.testing.expectEqual(@as(u32, 3), Profile.p3_5b.bitsForModule("layers.0.mlp.gate_proj", 0));
    try std.testing.expectEqual(@as(u32, 4), Profile.p3_5b.bitsForModule("layers.0.self_attn.q_proj", 0));
    try std.testing.expectEqual(@as(u32, 4), Profile.p3b.bitsForModule("lm_head", 0));
    try std.testing.expectEqualStrings("layers.0.mlp.up_proj", canonicalModule("language_model.model.layers.0.mlp.up_proj.weight"));

    const r: u32 = 4;
    const c: u32 = 128;
    const n_blocks = expectedScaleCount(r, c);
    const n_words = expectedWordCount(r, c, 3);

    var meta = TfpnTensorMeta{
        .R = r,
        .C = c,
        .b_bits = 3,
        .sc_off = 0,
        .word_off = 0,
        .word_count = n_words,
        .snr_db = 18.5,
        .flags = flag_fwht128,
    };
    const mname = "layers.0.mlp.gate_proj";
    @memcpy(meta.name[0..mname.len], mname);

    const scales = try a.alloc(u16, n_blocks);
    defer a.free(scales);
    const biases = try a.alloc(u16, n_blocks);
    defer a.free(biases);
    const weights = try a.alloc(u32, n_words);
    defer a.free(weights);
    for (scales, 0..) |*s, i| s.* = @truncate(0x3800 + i);
    for (biases, 0..) |*b, i| b.* = @truncate(0xB800 + i);
    for (weights, 0..) |*w, i| w.* = @truncate(0x12345678 ^ (i *% 2654435761));

    const written = try writeTfpnV4Shard(a, path, &.{meta}, scales, biases, weights);
    try std.testing.expectEqual(@as(usize, 0), written % page_size);

    const mapped = try os.mapFile(a, path);
    defer os.unmapFile(mapped);
    try std.testing.expectEqual(written, mapped.len);

    const parsed = try parseTfpnV4Bytes(mapped);
    try std.testing.expectEqual(@as(u32, 1), parsed.hdr.num_tensors);
    try std.testing.expectEqualStrings(mname, parsed.metas[0].nameSlice());
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(parsed.scales));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(biases), std.mem.sliceAsBytes(parsed.biases));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(weights), std.mem.sliceAsBytes(parsed.weights));
}

test "tfq3 TFPN v4 header: bounds checks refuse offsets whose sums wrap u64" {
    const a = std.testing.allocator;
    const buf = try a.alloc(u8, 4 * page_size);
    defer a.free(buf);
    @memset(buf, 0);

    const good = TfpnHeader{
        .off_meta = @sizeOf(TfpnHeader),
        .off_scales = page_size,
        .off_biases = 2 * page_size,
        .off_weights = 3 * page_size,
        .total_weight_words = page_size / @sizeOf(u32),
    };
    @memcpy(buf[0..@sizeOf(TfpnHeader)], std.mem.asBytes(&good));
    _ = try parseTfpnV4Bytes(buf);

    const bad_headers = [_]TfpnHeader{
        // meta table end wraps u64 back below off_scales
        .{ .num_tensors = 1, .off_meta = std.math.maxInt(u64) - @sizeOf(TfpnTensorMeta) + 1, .off_scales = page_size, .off_biases = 2 * page_size, .off_weights = 3 * page_size, .total_weight_words = page_size / @sizeOf(u32) },
        // total_scale_halfs * 2 wraps to zero
        .{ .off_meta = @sizeOf(TfpnHeader), .off_scales = page_size, .off_biases = 2 * page_size, .off_weights = 3 * page_size, .total_scale_halfs = @as(u64, 1) << 63, .total_weight_words = page_size / @sizeOf(u32) },
        // total_weight_words * 4 wraps to zero
        .{ .off_meta = @sizeOf(TfpnHeader), .off_scales = page_size, .off_biases = 2 * page_size, .off_weights = 3 * page_size, .total_weight_words = @as(u64, 1) << 62 },
        // off_weights + wt_bytes wraps to an in-file offset
        .{ .off_meta = @sizeOf(TfpnHeader), .off_scales = page_size, .off_biases = 2 * page_size, .off_weights = std.math.maxInt(u64) - page_size + 1, .total_weight_words = page_size / @sizeOf(u32) },
    };
    for (bad_headers) |h| {
        @memcpy(buf[0..@sizeOf(TfpnHeader)], std.mem.asBytes(&h));
        try std.testing.expectError(error.Tfq3BadBounds, parseTfpnV4Bytes(buf));
    }

    // a tensor's word_off + word_count wraps below total_weight_words
    const hw = TfpnHeader{
        .num_tensors = 1,
        .off_meta = @sizeOf(TfpnHeader),
        .off_scales = page_size,
        .off_biases = 2 * page_size,
        .off_weights = 3 * page_size,
        .total_scale_halfs = expectedScaleCount(128, 128),
        .total_weight_words = page_size / @sizeOf(u32),
    };
    @memcpy(buf[0..@sizeOf(TfpnHeader)], std.mem.asBytes(&hw));
    const wc: u64 = @intCast(expectedWordCount(128, 128, 4));
    const meta = TfpnTensorMeta{
        .R = 128,
        .C = 128,
        .b_bits = 4,
        .word_off = std.math.maxInt(u64) - wc + 1,
        .word_count = wc,
    };
    @memcpy(buf[@sizeOf(TfpnHeader)..][0..@sizeOf(TfpnTensorMeta)], std.mem.asBytes(&meta));
    try std.testing.expectError(error.Tfq3BadBounds, parseTfpnV4Bytes(buf));
}

test "tfq3 TFPN v4: published control shard spans parse (joshuaswarren/tfq3-tfpn-control)" {
    const a = std.testing.allocator;
    // Published: huggingface.co/joshuaswarren/tfq3-tfpn-control @ 63f82c6b (v4/model_tfq3-00001.tffpw, 655360 B).
    const Span = struct { name: []const u8, r: u32, c: u32, bits: u32, sc_off: u32, word_off: u64, word_count: u64 };
    const published = [_]Span{
        .{ .name = "model.layers.0.self_attn.q_proj", .r = 256, .c = 512, .bits = 4, .sc_off = 0, .word_off = 0, .word_count = 16384 },
        .{ .name = "model.layers.0.mlp.gate_proj", .r = 512, .c = 256, .bits = 3, .sc_off = 4096, .word_off = 16384, .word_count = 12288 },
        .{ .name = "model.layers.0.mlp.up_proj", .r = 512, .c = 256, .bits = 3, .sc_off = 8192, .word_off = 28672, .word_count = 12288 },
        .{ .name = "model.layers.0.mlp.down_proj", .r = 256, .c = 512, .bits = 5, .sc_off = 12288, .word_off = 40960, .word_count = 20480 },
        .{ .name = "lm_head", .r = 1024, .c = 512, .bits = 4, .sc_off = 16384, .word_off = 61440, .word_count = 65536 },
    };
    var metas: [published.len]TfpnTensorMeta = undefined;
    var total_sc: u64 = 0;
    var total_wd: u64 = 0;
    for (published, 0..) |p, i| {
        metas[i] = .{ .R = p.r, .C = p.c, .b_bits = p.bits, .sc_off = p.sc_off, .word_off = p.word_off, .word_count = p.word_count, .snr_db = 18.5, .flags = flag_fwht128 };
        @memcpy(metas[i].name[0..p.name.len], p.name);
        total_sc += expectedScaleCount(p.r, p.c);
        total_wd += expectedWordCount(p.r, p.c, p.bits);
    }
    try std.testing.expectEqual(@as(u64, 32768), total_sc);
    try std.testing.expectEqual(@as(u64, 126976), total_wd);

    const scales = try a.alloc(u16, @intCast(total_sc));
    defer a.free(scales);
    @memset(scales, 0);
    const biases = try a.alloc(u16, @intCast(total_sc));
    defer a.free(biases);
    @memset(biases, 0);
    const weights = try a.alloc(u32, @intCast(total_wd));
    defer a.free(weights);
    @memset(weights, 0);

    const path = "/tmp/vktf_tfq3_published.tffpw";
    defer if (comptime !is_windows) {
        _ = std.c.unlink(path);
    };
    const file_len = try writeTfpnV4Shard(a, path, &metas, scales, biases, weights);
    try std.testing.expectEqual(@as(usize, 655360), file_len);

    const mapped = try os.mapFile(a, path);
    defer os.unmapFile(mapped);
    const parsed = try parseTfpnV4Bytes(mapped);
    try std.testing.expectEqual(format_version_v4, parsed.hdr.version);
    try std.testing.expectEqual(@as(u32, 32), parsed.hdr.block_size);
    try std.testing.expectEqual(@as(u64, 64), parsed.hdr.off_meta);
    try std.testing.expectEqual(@as(u64, 16384), parsed.hdr.off_scales);
    try std.testing.expectEqual(@as(u64, 81920), parsed.hdr.off_biases);
    try std.testing.expectEqual(@as(u64, 147456), parsed.hdr.off_weights);
    try std.testing.expectEqual(total_sc, parsed.hdr.total_scale_halfs);
    try std.testing.expectEqual(total_wd, parsed.hdr.total_weight_words);
    try std.testing.expectEqual(published.len, parsed.metas.len);
    for (published, 0..) |p, i| {
        const m = parsed.metas[i];
        try std.testing.expectEqualStrings(p.name, m.nameSlice());
        try std.testing.expectEqual(p.r, m.R);
        try std.testing.expectEqual(p.c, m.C);
        try std.testing.expectEqual(p.bits, m.b_bits);
        try std.testing.expectEqual(p.sc_off, m.sc_off);
        try std.testing.expectEqual(p.word_off, m.word_off);
        try std.testing.expectEqual(p.word_count, m.word_count);
    }
}
