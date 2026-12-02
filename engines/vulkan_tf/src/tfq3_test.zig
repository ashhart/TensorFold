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
