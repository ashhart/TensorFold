//! GGUF FWHT/QK3_128, v2 malformed header, and Inkling2/SPM metadata tests.
const std = @import("std");
const owner = @import("gguf.zig");
const deq = @import("gguf_dequant.zig");
const pack = @import("gguf_pack.zig");
const helpers = @import("gguf_test.zig");
const GgufFile = owner.GgufFile;
const GgmlType = owner.GgmlType;
const GgufValType = owner.GgufValType;
const QK3_128_TILE_ELEMS = owner.QK3_128_TILE_ELEMS;
const QK3_128_TILE_BYTES = owner.QK3_128_TILE_BYTES;
const FORMAT_QK3_128 = owner.FORMAT_QK3_128;
const qk3_128ByteSize = owner.qk3_128ByteSize;
const isInkling2Arch = owner.isInkling2Arch;
const isInkling2File = owner.isInkling2File;
const f32ToF16Bits = deq.f32ToF16Bits;
const fwht128InPlace = pack.fwht128InPlace;
const packChunk32Qk3 = pack.packChunk32Qk3;
const packGroup64Qk3 = pack.packGroup64Qk3;
const packQk3_128Tile = pack.packQk3_128Tile;
const TestWriter = helpers.TestWriter;
const testWriteFile = helpers.testWriteFile;
const testDeleteFile = helpers.testDeleteFile;
const dequantQk3_128TileForTest = helpers.dequantQk3_128TileForTest;

test "FWHT-128 involution and QK3_128 round-trip Gaussian dot SNR" {
    try std.testing.expectEqual(@as(u32, 128), QK3_128_TILE_ELEMS);
    try std.testing.expectEqual(@as(u32, 56), QK3_128_TILE_BYTES);
    try std.testing.expectEqual(@as(u32, 2), FORMAT_QK3_128);
    try std.testing.expectEqual(@as(usize, 2304 * 9 * 56), qk3_128ByteSize(2304, 1152));
    try std.testing.expectEqual(@as(usize, 2304 * 18 * 56), qk3_128ByteSize(2304, 2304));

    var prng = std.Random.DefaultPrng.init(0x5EED_1283);
    const rand = prng.random();

    // Verify Sylvester H_128 matrix equality, involution, and inner-product preservation.
    var orig: [128]f32 = undefined;
    var x_vec: [128]f32 = undefined;
    for (0..128) |i| {
        orig[i] = rand.floatNorm(f32);
        x_vec[i] = rand.floatNorm(f32);
    }
    var rot = orig;
    fwht128InPlace(&rot);

    const inv_s128: f64 = 1.0 / @sqrt(128.0);
    for (0..128) |i| {
        var acc: f64 = 0.0;
        for (0..128) |j| {
            const sign: f64 = if ((@popCount(i & j) & 1) == 0) 1.0 else -1.0;
            acc += sign * @as(f64, orig[j]);
        }
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc * inv_s128)), rot[i], 1e-5);
    }

    var x_rot = x_vec;
    fwht128InPlace(&x_rot);
    var dot_orig: f64 = 0.0;
    var dot_rot: f64 = 0.0;
    for (0..128) |i| {
        dot_orig += @as(f64, orig[i]) * @as(f64, x_vec[i]);
        dot_rot += @as(f64, rot[i]) * @as(f64, x_rot[i]);
    }
    try std.testing.expectApproxEqAbs(dot_orig, dot_rot, 1e-4);

    var back = rot;
    fwht128InPlace(&back);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(orig[i], back[i], 1e-6);
    }

    // Constant vector test exercises zero-scale guard in rotated group 1 (64..127 are all 0).
    var const_v: [128]f32 = @splat(1.25);
    var const_tile: [QK3_128_TILE_BYTES]u8 = undefined;
    packQk3_128Tile(&const_v, &const_tile);
    var const_rec: [128]f32 = undefined;
    dequantQk3_128TileForTest(&const_tile, &const_rec);
    fwht128InPlace(&const_rec);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.25), const_rec[i], 1e-2);
    }

    // Gaussian matrix weight + dot-product SNR check (3-bit uniform g64 with 3-clip LSQ hits ~15.35 dB).
    var x256: [256]f32 = undefined;
    for (0..256) |i| x256[i] = rand.floatNorm(f32);
    var x256_rot = x256;
    fwht128InPlace(x256_rot[0..128]);
    fwht128InPlace(x256_rot[128..256]);

    var w_sig: f64 = 0.0;
    var w_err: f64 = 0.0;
    var sig_pwr: f64 = 0.0;
    var err_pwr: f64 = 0.0;
    for (0..1024) |_| {
        var row: [256]f32 = undefined;
        for (0..256) |c| row[c] = rand.floatNorm(f32);

        var y_ref: f64 = 0.0;
        for (0..256) |c| y_ref += @as(f64, row[c]) * @as(f64, x256[c]);

        var y_q: f64 = 0.0;
        for (0..2) |ti| {
            var w_in: [128]f32 = row[ti * 128 ..][0..128].*;
            var tile: [QK3_128_TILE_BYTES]u8 = undefined;
            packQk3_128Tile(&w_in, &tile);
            var w_dec: [128]f32 = undefined;
            dequantQk3_128TileForTest(&tile, &w_dec);
            for (0..128) |c| {
                const wr = w_in[c];
                const dw = @as(f64, wr) - @as(f64, w_dec[c]);
                w_sig += @as(f64, wr) * @as(f64, wr);
                w_err += dw * dw;
                y_q += @as(f64, w_dec[c]) * @as(f64, x256_rot[ti * 128 + c]);
            }
        }
        const diff = y_ref - y_q;
        sig_pwr += y_ref * y_ref;
        err_pwr += diff * diff;
    }
    const weight_snr_db = 10.0 * @log10(w_sig / w_err);
    const dot_snr_db = 10.0 * @log10(sig_pwr / err_pwr);
    try std.testing.expect(weight_snr_db >= 15.3);
    try std.testing.expect(dot_snr_db > 14.8);

    // Outlier resilience: FWHT-128 keeps SNR > 15 dB even with 20x sparse spikes.
    var out_sig: f64 = 0.0;
    var out_err: f64 = 0.0;
    for (0..512) |_| {
        var row: [256]f32 = undefined;
        for (0..256) |c| row[c] = rand.floatNorm(f32);
        row[0] += 20.0;
        row[137] -= 20.0;
        var y_ref: f64 = 0.0;
        for (0..256) |c| y_ref += @as(f64, row[c]) * @as(f64, x256[c]);
        var y_q: f64 = 0.0;
        for (0..2) |ti| {
            var w_in: [128]f32 = row[ti * 128 ..][0..128].*;
            var tile: [QK3_128_TILE_BYTES]u8 = undefined;
            packQk3_128Tile(&w_in, &tile);
            var w_dec: [128]f32 = undefined;
            dequantQk3_128TileForTest(&tile, &w_dec);
            for (0..128) |c| {
                y_q += @as(f64, w_dec[c]) * @as(f64, x256_rot[ti * 128 + c]);
            }
        }
        const diff = y_ref - y_q;
        out_sig += y_ref * y_ref;
        out_err += diff * diff;
    }
    const outlier_snr_db = 10.0 * @log10(out_sig / out_err);
    try std.testing.expect(outlier_snr_db > 15.0);
}

test "QK3_128 v2 packed-3-bit chunk and v4u32 offset layout" {
    // Verify all 32 weights including every (q[30], q[31]) combination across 0..7.
    for (0..8) |v30| {
        for (0..8) |v31| {
            var q: [32]u32 = undefined;
            for (0..30) |i| q[i] = @intCast((i * 5 + v30 * 3 + v31) % 8);
            q[30] = @intCast(v30);
            q[31] = @intCast(v31);

            var raw: [12]u8 = undefined;
            packChunk32Qk3(&q, &raw);
            const w0 = std.mem.readInt(u32, raw[0..4], .little);
            const w1 = std.mem.readInt(u32, raw[4..8], .little);
            const w2 = std.mem.readInt(u32, raw[8..12], .little);

            for (0..10) |i| {
                const sh: u5 = @intCast(3 * i);
                try std.testing.expectEqual(q[i], (w0 >> sh) & 7);
                try std.testing.expectEqual(q[10 + i], (w1 >> sh) & 7);
                try std.testing.expectEqual(q[20 + i], (w2 >> sh) & 7);
            }
            const dec30: u32 = (w0 >> 30) | ((w2 >> 28) & 4);
            const dec31: u32 = (w1 >> 30) | ((w2 >> 29) & 4);
            try std.testing.expectEqual(q[30], dec30);
            try std.testing.expectEqual(q[31], dec31);
        }
    }

    // Verify exact v4u32 loads at byte offsets 0, 12, 28, 40 match [hdr0, c0, c1, hdr1, c2, c3].
    var vals: [128]f32 = undefined;
    for (0..64) |i| vals[i] = -2.0 + @as(f32, @floatFromInt(i % 8)) * 0.5;
    for (0..64) |i| vals[64 + i] = 1.0 + @as(f32, @floatFromInt((i * 3 + 1) % 8)) * 0.25;

    var tile: [QK3_128_TILE_BYTES]u8 = undefined;
    packGroup64Qk3(vals[0..64], tile[0..28]);
    packGroup64Qk3(vals[64..128], tile[28..56]);

    const hdr0 = std.mem.readInt(u32, tile[0..4], .little);
    const hdr1 = std.mem.readInt(u32, tile[28..32], .little);
    const exp_hdr0: u32 = @as(u32, f32ToF16Bits(0.5)) | (@as(u32, f32ToF16Bits(-2.0)) << 16);
    const exp_hdr1: u32 = @as(u32, f32ToF16Bits(0.25)) | (@as(u32, f32ToF16Bits(1.0)) << 16);
    try std.testing.expectEqual(exp_hdr0, hdr0);
    try std.testing.expectEqual(exp_hdr1, hdr1);

    const offsets = [_]usize{ 0, 12, 28, 40 };
    var v4s: [4][4]u32 = undefined;
    for (offsets, 0..) |off, c| {
        try std.testing.expectEqual((c >> 1) * 28 + (c & 1) * 12, off);
        try std.testing.expect(off + 16 <= QK3_128_TILE_BYTES);
        for (0..4) |w| v4s[c][w] = std.mem.readInt(u32, tile[off + w * 4 ..][0..4], .little);
    }
    try std.testing.expectEqual(hdr0, v4s[0][0]);
    try std.testing.expectEqual(v4s[0][3], v4s[1][0]);
    try std.testing.expectEqual(hdr1, v4s[2][0]);
    try std.testing.expectEqual(v4s[2][3], v4s[3][0]);

    var rec: [128]f32 = undefined;
    dequantQk3_128TileForTest(&tile, &rec);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(vals[i], rec[i], 1e-4);
    }
}

test "GGUF v2 and malformed header error handling without leaks" {
    const a = std.testing.allocator;
    const path = "/tmp/vulkan_tf_gguf_v2_err_test.gguf";
    defer testDeleteFile(a, path);

    // Valid minimal GGUF v2 file with 0 tensors, 1 KV.
    var w = TestWriter{ .a = a };
    defer w.deinit();
    try w.writeBytes("GGUF");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 0);
    try w.writeInt(u64, 1);
    try w.writeStr("general.name");
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeStr("tiny_v2");
    try w.alignTo(32);
    try testWriteFile(a, path, w.buf.items);

    var gf = try GgufFile.open(a, path);
    defer gf.close();
    try std.testing.expectEqual(@as(u32, 2), gf.version);
    try std.testing.expectEqualStrings("tiny_v2", gf.getString("general.name").?);
    try std.testing.expectError(error.MissingTokenizer, gf.readTokenizer(a));

    // Invalid magic.
    try testWriteFile(a, path, "NOPE\x03\x00\x00\x00");
    try std.testing.expectError(error.InvalidMagic, GgufFile.open(a, path));

    // Unsupported version (v1).
    try testWriteFile(a, path, "GGUF\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    try std.testing.expectError(error.UnsupportedVersion, GgufFile.open(a, path));

    // Truncated after 1 valid KV (must free KV without leaking!).
    var bad = TestWriter{ .a = a };
    defer bad.deinit();
    try bad.writeBytes("GGUF");
    try bad.writeInt(u32, 3);
    try bad.writeInt(u64, 1);
    try bad.writeInt(u64, 2);
    try bad.writeStr("keep.me");
    try bad.writeInt(u32, @backingInt(GgufValType.string));
    try bad.writeStr("allocated_value");
    try bad.writeStr("truncated.key");
    try testWriteFile(a, path, bad.buf.items);
    try std.testing.expectError(error.UnexpectedEof, GgufFile.open(a, path));

    // Out-of-bounds second tensor offset after a valid first tensor (must not double-free or leak).
    var oob = TestWriter{ .a = a };
    defer oob.deinit();
    try oob.writeBytes("GGUF");
    try oob.writeInt(u32, 3);
    try oob.writeInt(u64, 2);
    try oob.writeInt(u64, 0);
    try oob.writeStr("t_ok");
    try oob.writeInt(u32, 1);
    try oob.writeInt(u64, 4);
    try oob.writeInt(u32, @backingInt(GgmlType.f32));
    try oob.writeInt(u64, 0);
    try oob.writeStr("t_oob");
    try oob.writeInt(u32, 1);
    try oob.writeInt(u64, 4);
    try oob.writeInt(u32, @backingInt(GgmlType.f32));
    try oob.writeInt(u64, 4096);
    try oob.alignTo(32);
    for (0..16) |_| try oob.writeInt(u8, 0);
    try testWriteFile(a, path, oob.buf.items);
    try std.testing.expectError(error.UnexpectedEof, GgufFile.open(a, path));
}

test "isInkling2Arch, isInkling2File, getF64, and tokenizer scores/model_type/add_space_prefix" {
    try std.testing.expect(isInkling2Arch("inkling2_loop"));
    try std.testing.expect(isInkling2Arch("inkling2"));
    try std.testing.expect(!isInkling2Arch("llama"));
    try std.testing.expect(!isInkling2Arch("qwen2"));
    try std.testing.expect(!isInkling2Arch("gemma2"));
    try std.testing.expect(!isInkling2Arch(""));

    const a = std.testing.allocator;
    try std.testing.expect(!isInkling2File(a, "/tmp/not_a_gguf_dir"));
    try std.testing.expect(!isInkling2File(a, "/tmp/vulkan_tf_missing_gguf_test.gguf"));

    const path_ink = "/tmp/vulkan_tf_gguf_ink2_detect.gguf";
    defer testDeleteFile(a, path_ink);
    {
        var w = TestWriter{ .a = a };
        defer w.deinit();
        try w.writeBytes("GGUF");
        try w.writeInt(u32, 3);
        try w.writeInt(u64, 0);
        try w.writeInt(u64, 1);
        try w.writeStr("general.architecture");
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeStr("inkling2_loop");
        try w.alignTo(32);
        try testWriteFile(a, path_ink, w.buf.items);
        try std.testing.expect(isInkling2File(a, path_ink));
    }
    {
        var w = TestWriter{ .a = a };
        defer w.deinit();
        try w.writeBytes("GGUF");
        try w.writeInt(u32, 3);
        try w.writeInt(u64, 0);
        try w.writeInt(u64, 1);
        try w.writeStr("general.architecture");
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeStr("inkling2");
        try w.alignTo(32);
        try testWriteFile(a, path_ink, w.buf.items);
        try std.testing.expect(isInkling2File(a, path_ink));
    }

    const path_spm = "/tmp/vulkan_tf_gguf_spm_meta_test.gguf";
    defer testDeleteFile(a, path_spm);
    {
        var w = TestWriter{ .a = a };
        defer w.deinit();
        try w.writeBytes("GGUF");
        try w.writeInt(u32, 3);
        try w.writeInt(u64, 0);
        try w.writeInt(u64, 9);

        try w.writeStr("general.architecture");
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeStr("llama");

        try w.writeStr("test.f64");
        try w.writeInt(u32, @backingInt(GgufValType.float64));
        try w.writeInt(u64, @bitCast(@as(f64, 1_000_000.123456789)));

        try w.writeStr("test.f32");
        try w.writeInt(u32, @backingInt(GgufValType.float32));
        try w.writeInt(u32, @bitCast(@as(f32, 500_000.0)));

        try w.writeStr("test.u64");
        try w.writeInt(u32, @backingInt(GgufValType.uint64));
        try w.writeInt(u64, 10_000_000_000);

        try w.writeStr("test.i64");
        try w.writeInt(u32, @backingInt(GgufValType.int64));
        try w.writeInt(i64, -123_456_789);

        try w.writeStr("tokenizer.ggml.model");
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeStr("llama");

        try w.writeStr("tokenizer.ggml.add_space_prefix");
        try w.writeInt(u32, @backingInt(GgufValType.bool_));
        try w.writeInt(u8, 0);

        try w.writeStr("tokenizer.ggml.tokens");
        try w.writeInt(u32, @backingInt(GgufValType.array));
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeInt(u64, 3);
        try w.writeStr("<unk>");
        try w.writeStr("\xE2\x96\x81hello");
        try w.writeStr("\xE2\x96\x81world");

        try w.writeStr("tokenizer.ggml.scores");
        try w.writeInt(u32, @backingInt(GgufValType.array));
        try w.writeInt(u32, @backingInt(GgufValType.float32));
        try w.writeInt(u64, 3);
        try w.writeInt(u32, @bitCast(@as(f32, 0.0)));
        try w.writeInt(u32, @bitCast(@as(f32, -1.25)));
        try w.writeInt(u32, @bitCast(@as(f32, -3.5)));

        try w.alignTo(32);
        try testWriteFile(a, path_spm, w.buf.items);
    }

    try std.testing.expect(!isInkling2File(a, path_spm));

    var gf = try GgufFile.open(a, path_spm);
    defer gf.close();
    try std.testing.expectEqual(@as(f64, 1_000_000.123456789), gf.getF64("test.f64").?);
    try std.testing.expectEqual(@as(f64, 500_000.0), gf.getF64("test.f32").?);
    try std.testing.expectEqual(@as(f64, 10_000_000_000.0), gf.getF64("test.u64").?);
    try std.testing.expectEqual(@as(f64, -123_456_789.0), gf.getF64("test.i64").?);
    try std.testing.expectEqual(@as(?f64, null), gf.getF64("general.architecture"));
    try std.testing.expectEqual(@as(?f64, null), gf.getF64("missing.key"));

    var td = try gf.readTokenizer(a);
    defer td.deinit(a);
    try std.testing.expectEqualStrings("llama", td.model_type);
    try std.testing.expectEqual(@as(?bool, false), td.add_space_prefix);
    try std.testing.expectEqual(@as(usize, 3), td.scores.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), td.scores[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.25), td.scores[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -3.5), td.scores[2], 1e-6);

    // Verify fallback defaults when model_type, add_space_prefix, and valid scores are absent.
    const path_def = "/tmp/vulkan_tf_gguf_spm_def_test.gguf";
    defer testDeleteFile(a, path_def);
    {
        var w = TestWriter{ .a = a };
        defer w.deinit();
        try w.writeBytes("GGUF");
        try w.writeInt(u32, 3);
        try w.writeInt(u64, 0);
        try w.writeInt(u64, 2);

        try w.writeStr("tokenizer.ggml.tokens");
        try w.writeInt(u32, @backingInt(GgufValType.array));
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeInt(u64, 2);
        try w.writeStr("a");
        try w.writeStr("b");

        try w.writeStr("tokenizer.ggml.scores");
        try w.writeInt(u32, @backingInt(GgufValType.array));
        try w.writeInt(u32, @backingInt(GgufValType.float32));
        try w.writeInt(u64, 1);
        try w.writeInt(u32, @bitCast(@as(f32, -0.5)));

        try w.alignTo(32);
        try testWriteFile(a, path_def, w.buf.items);
    }

    var gf_def = try GgufFile.open(a, path_def);
    defer gf_def.close();
    var td_def = try gf_def.readTokenizer(a);
    defer td_def.deinit(a);
    try std.testing.expectEqualStrings("", td_def.model_type);
    try std.testing.expectEqual(@as(?bool, null), td_def.add_space_prefix);
    try std.testing.expectEqual(@as(usize, 0), td_def.scores.len);
}
