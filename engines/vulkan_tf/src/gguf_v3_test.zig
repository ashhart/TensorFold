//! GGUF v3 end-to-end streaming parser, tokenizer, dequant, and QK4 packing test.
const std = @import("std");
const owner = @import("gguf.zig");
const deq = @import("gguf_dequant.zig");
const helpers = @import("gguf_test.zig");
const GgufFile = owner.GgufFile;
const GgmlType = owner.GgmlType;
const GgufValType = owner.GgufValType;
const QK4_256_TILE_BYTES = owner.QK4_256_TILE_BYTES;
const QK4_128_TILE_BYTES = owner.QK4_128_TILE_BYTES;
const QK3_128_TILE_ELEMS = owner.QK3_128_TILE_ELEMS;
const QK3_128_TILE_BYTES = owner.QK3_128_TILE_BYTES;
const qk4_256ByteSize = owner.qk4_256ByteSize;
const qk4_128ByteSize = owner.qk4_128ByteSize;
const qk3_128ByteSize = owner.qk3_128ByteSize;
const f32ToF16Bits = deq.f32ToF16Bits;
const fwht128InPlace = owner.fwht128InPlace;
const TestWriter = helpers.TestWriter;
const testWriteFile = helpers.testWriteFile;
const testDeleteFile = helpers.testDeleteFile;
const dequantQk4_256TileForTest = helpers.dequantQk4_256TileForTest;
const dequantQk4_128TileForTest = helpers.dequantQk4_128TileForTest;
const dequantQk3_128TileForTest = helpers.dequantQk3_128TileForTest;

test "GGUF v3 end-to-end streaming parser, tokenizer, dequant, and multi-threaded QK4 packing" {
    const a = std.testing.allocator;
    const path = "/tmp/vulkan_tf_gguf_v3_test.gguf";
    defer testDeleteFile(a, path);

    var w = TestWriter{ .a = a };
    defer w.deinit();

    // Header: GGUF v3, 7 tensors, 14 metadata KVs.
    try w.writeBytes("GGUF");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 7);
    try w.writeInt(u64, 14);

    // 1. general.architecture (string)
    try w.writeStr("general.architecture");
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeStr("inkling2_loop");

    // 2. general.alignment (u32 = 64)
    try w.writeStr("general.alignment");
    try w.writeInt(u32, @backingInt(GgufValType.uint32));
    try w.writeInt(u32, 64);

    // 3. i32 metadata
    try w.writeStr("inkling2_loop.signed_val");
    try w.writeInt(u32, @backingInt(GgufValType.int32));
    try w.writeInt(i32, -42);

    // 4. f32 metadata
    try w.writeStr("inkling2_loop.attention.layer_norm_rms_epsilon");
    try w.writeInt(u32, @backingInt(GgufValType.float32));
    try w.writeInt(u32, @bitCast(@as(f32, 1e-6)));

    // 5. bool metadata
    try w.writeStr("inkling2_loop.loop.varying");
    try w.writeInt(u32, @backingInt(GgufValType.bool_));
    try w.writeInt(u8, 0);

    // 6. bool array
    try w.writeStr("inkling2_loop.attention.sliding_window_pattern");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.bool_));
    try w.writeInt(u64, 4);
    try w.writeBytes(&.{ 1, 1, 0, 1 });

    // 7. i32 array (verify getU32Array converts cleanly)
    try w.writeStr("inkling2_loop.layer_ids");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.int32));
    try w.writeInt(u64, 3);
    try w.writeInt(i32, 6);
    try w.writeInt(i32, 18);
    try w.writeInt(i32, 24);

    // 8. tokenizer.ggml.tokens (deferred string array)
    try w.writeStr("tokenizer.ggml.tokens");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeInt(u64, 4);
    try w.writeStr("hello");
    try w.writeStr(" world");
    try w.writeStr("<|end_message|>");
    try w.writeStr("<|message_user|>");

    // 9. tokenizer.ggml.token_type (deferred i32 array)
    try w.writeStr("tokenizer.ggml.token_type");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.int32));
    try w.writeInt(u64, 4);
    try w.writeInt(i32, 1);
    try w.writeInt(i32, 1);
    try w.writeInt(i32, 3);
    try w.writeInt(i32, 4);

    // 10. tokenizer.ggml.merges (deferred string array)
    try w.writeStr("tokenizer.ggml.merges");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeInt(u64, 2);
    try w.writeStr("h e");
    try w.writeStr("he llo");

    // 11. tokenizer.ggml.scores (skipped float32 array)
    try w.writeStr("tokenizer.ggml.scores");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.float32));
    try w.writeInt(u64, 4);
    for (0..4) |_| try w.writeInt(u32, 0);

    // 12. tokenizer.ggml.eos_token_id
    try w.writeStr("tokenizer.ggml.eos_token_id");
    try w.writeInt(u32, @backingInt(GgufValType.uint32));
    try w.writeInt(u32, 2);

    // 13. tokenizer.ggml.bos_token_id
    try w.writeStr("tokenizer.ggml.bos_token_id");
    try w.writeInt(u32, @backingInt(GgufValType.uint32));
    try w.writeInt(u32, 3);

    // 14. tokenizer.ggml.pre
    try w.writeStr("tokenizer.ggml.pre");
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeStr("o200k");

    // Prepare 7 synthetic tensor payloads aligned to 64 bytes.
    const t0_len: u64 = 16 * 4;
    const t0_off: u64 = 0;

    // t1: 2D BF16 [256, 80] (triggers multi-threaded packTensorToQk4_256)
    const t1_rows: u64 = 80;
    const t1_len: u64 = t1_rows * 256 * 2;
    const t1_off: u64 = std.mem.alignForward(u64, t0_off + t0_len, 64);

    // t2: 2D Q4_K [256, 2]
    const t2_len: u64 = 2 * 144;
    const t2_off: u64 = std.mem.alignForward(u64, t1_off + t1_len, 64);

    // t3: 2D F16 [256, 3] (for packFusedToQk4_256 with t2!)
    const t3_len: u64 = 3 * 256 * 2;
    const t3_off: u64 = std.mem.alignForward(u64, t2_off + t2_len, 64);

    // t4: 3D Q8_0 [384, 2, 2] (4 total rows, K=384=3*128 for packTensorToQk4_128!)
    const t4_len: u64 = 4 * (384 / 32) * 34;
    const t4_off: u64 = std.mem.alignForward(u64, t3_off + t3_len, 64);

    // t5: 3D Q5_0 [384, 2, 2] (4 total rows, K=384 for packTensorToQk4_128!)
    const t5_len: u64 = 4 * (384 / 32) * 22;
    const t5_off: u64 = std.mem.alignForward(u64, t4_off + t4_len, 64);

    // t6: 2D Q6_K [256, 2] (also verify K-quant -> QK4_128 path!)
    const t6_len: u64 = 2 * 210;
    const t6_off: u64 = std.mem.alignForward(u64, t5_off + t5_len, 64);

    // Tensor info table
    try w.writeStr("norm.weight");
    try w.writeInt(u32, 1);
    try w.writeInt(u64, 16);
    try w.writeInt(u32, @backingInt(GgmlType.f32));
    try w.writeInt(u64, t0_off);

    try w.writeStr("mt.bf16");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 256);
    try w.writeInt(u64, t1_rows);
    try w.writeInt(u32, @backingInt(GgmlType.bf16));
    try w.writeInt(u64, t1_off);

    try w.writeStr("proj.q4k");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 256);
    try w.writeInt(u64, 2);
    try w.writeInt(u32, @backingInt(GgmlType.q4_k));
    try w.writeInt(u64, t2_off);

    try w.writeStr("proj.f16");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 256);
    try w.writeInt(u64, 3);
    try w.writeInt(u32, @backingInt(GgmlType.f16));
    try w.writeInt(u64, t3_off);

    try w.writeStr("exp.down_q8");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 384);
    try w.writeInt(u64, 2);
    try w.writeInt(u64, 2);
    try w.writeInt(u32, @backingInt(GgmlType.q8_0));
    try w.writeInt(u64, t4_off);

    try w.writeStr("exp.down_q5");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 384);
    try w.writeInt(u64, 2);
    try w.writeInt(u64, 2);
    try w.writeInt(u32, @backingInt(GgmlType.q5_0));
    try w.writeInt(u64, t5_off);

    try w.writeStr("out.q6k");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 256);
    try w.writeInt(u64, 2);
    try w.writeInt(u32, @backingInt(GgmlType.q6_k));
    try w.writeInt(u64, t6_off);

    try w.alignTo(64);
    const data_start = w.buf.items.len;

    // t0: 16 f32s
    for (0..16) |i| {
        const v: f32 = @as(f32, @floatFromInt(i)) * 0.5 - 3.0;
        try w.writeInt(u32, @bitCast(v));
    }

    // t1: 80 x 256 bf16
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t1_off, w.buf.items.len);
    for (0..t1_rows) |r| {
        for (0..256) |c| {
            const v: f32 = -1.0 + @as(f32, @floatFromInt((r + c) % 16)) * 0.125;
            const bits: u32 = @bitCast(v);
            try w.writeInt(u16, @truncate(bits >> 16));
        }
    }

    // t2: 2 x Q4_K
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t2_off, w.buf.items.len);
    for (0..2) |r| {
        var blk: [144]u8 = @splat(0);
        std.mem.writeInt(u16, blk[0..2], f32ToF16Bits(0.125), .little);
        std.mem.writeInt(u16, blk[2..4], f32ToF16Bits(0.25), .little);
        for (0..4) |j| {
            blk[4 + j] = @intCast(j + 1 + r);
            blk[8 + j] = @intCast(j + 2);
            blk[12 + j] = @intCast(((j + 1) & 0xF) | (((j + 2) & 0xF) << 4));
        }
        for (0..128) |i| blk[16 + i] = @truncate((i + r * 3) & 0xFF);
        try w.writeBytes(&blk);
    }

    // t3: 3 x 256 f16
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t3_off, w.buf.items.len);
    for (0..3) |r| {
        for (0..256) |c| {
            const v: f32 = -0.5 + @as(f32, @floatFromInt((r * 5 + c) % 16)) * 0.125;
            try w.writeInt(u16, f32ToF16Bits(v));
        }
    }

    // t4: 4 x 12 blocks of Q8_0
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t4_off, w.buf.items.len);
    for (0..4 * 12) |bi| {
        var blk: [34]u8 = undefined;
        std.mem.writeInt(u16, blk[0..2], f32ToF16Bits(0.0625), .little);
        for (0..32) |j| blk[2 + j] = @bitCast(@as(i8, @intCast(@as(i32, @intCast((bi + j) % 31)) - 15)));
        try w.writeBytes(&blk);
    }

    // t5: 4 x 12 blocks of Q5_0
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t5_off, w.buf.items.len);
    for (0..4 * 12) |bi| {
        var blk: [22]u8 = undefined;
        std.mem.writeInt(u16, blk[0..2], f32ToF16Bits(0.125), .little);
        std.mem.writeInt(u32, blk[2..6], @as(u32, @truncate(bi * 0x0101_0101)), .little);
        for (0..16) |j| blk[6 + j] = @truncate((bi + j * 17) & 0xFF);
        try w.writeBytes(&blk);
    }

    // t6: 2 x Q6_K
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t6_off, w.buf.items.len);
    for (0..2) |r| {
        var blk: [210]u8 = undefined;
        for (0..128) |i| blk[i] = @truncate((i * 7 + r * 11) & 0xFF);
        for (0..64) |i| blk[128 + i] = @truncate((i * 19 + r) & 0xFF);
        for (0..16) |i| blk[192 + i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i % 7)) - 3)));
        std.mem.writeInt(u16, blk[208..210], f32ToF16Bits(0.0625), .little);
        try w.writeBytes(&blk);
    }

    try testWriteFile(a, path, w.buf.items);

    var gf = try GgufFile.open(a, path);
    defer gf.close();

    try std.testing.expectEqual(@as(u64, w.buf.items.len), gf.fileSize());
    try std.testing.expectEqualStrings("inkling2_loop", gf.getString("general.architecture").?);
    try std.testing.expectEqual(@as(u32, 64), gf.getU32("general.alignment").?);
    try std.testing.expectEqual(@as(i32, -42), gf.getI32("inkling2_loop.signed_val").?);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-6), gf.getF32("inkling2_loop.attention.layer_norm_rms_epsilon").?, 1e-9);
    try std.testing.expectEqual(false, gf.getBool("inkling2_loop.loop.varying").?);
    try std.testing.expectEqualSlices(bool, &.{ true, true, false, true }, gf.getBoolArray("inkling2_loop.attention.sliding_window_pattern").?);
    try std.testing.expectEqualSlices(u32, &.{ 6, 18, 24 }, gf.getU32Array("inkling2_loop.layer_ids").?);

    // Deferred tokenizer streaming check.
    var tok = try gf.readTokenizer(a);
    defer tok.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), tok.tokens.len);
    try std.testing.expectEqualStrings("hello", tok.tokens[0]);
    try std.testing.expectEqualStrings(" world", tok.tokens[1]);
    try std.testing.expectEqualStrings("<|end_message|>", tok.tokens[2]);
    try std.testing.expectEqualStrings("<|message_user|>", tok.tokens[3]);
    try std.testing.expectEqualSlices(i32, &.{ 1, 1, 3, 4 }, tok.token_types);
    try std.testing.expectEqual(@as(usize, 2), tok.merges.len);
    try std.testing.expectEqualStrings("h e", tok.merges[0]);
    try std.testing.expectEqualStrings("he llo", tok.merges[1]);
    try std.testing.expectEqual(@as(u32, 2), tok.eos_id);
    try std.testing.expectEqual(@as(?u32, 3), tok.bos_id);
    try std.testing.expectEqualStrings("o200k", tok.pre);

    // Raw & F32 & F16 reads.
    const t0 = gf.getTensor("norm.weight").?;
    const t0_f32 = try gf.readTensorAsF32(a, t0);
    defer a.free(t0_f32);
    const t0_f16 = try gf.readTensorAsF16(a, t0);
    defer a.free(t0_f16);
    for (0..16) |i| {
        const exp: f32 = @as(f32, @floatFromInt(i)) * 0.5 - 3.0;
        try std.testing.expectApproxEqAbs(exp, t0_f32[i], 1e-6);
        try std.testing.expectEqual(f32ToF16Bits(exp), t0_f16[i]);
    }
    const t0_raw = try gf.readTensorRaw(a, t0);
    defer a.free(t0_raw);
    try std.testing.expectEqual(@as(usize, 64), t0_raw.len);

    // Multi-threaded BF16 -> QK4_256 packing check.
    const t1 = gf.getTensor("mt.bf16").?;
    const t1_ref = try gf.readTensorAsF32(a, t1);
    defer a.free(t1_ref);
    const t1_packed = try a.alloc(u8, qk4_256ByteSize(t1.rowCount(), @intCast(t1.dims[0])));
    defer a.free(t1_packed);
    try gf.packTensorToQk4_256(a, t1, t1_packed);
    for (0..t1.rowCount()) |r| {
        var rec: [256]f32 = undefined;
        dequantQk4_256TileForTest(t1_packed[r * QK4_256_TILE_BYTES ..][0..QK4_256_TILE_BYTES], &rec);
        for (0..256) |c| {
            try std.testing.expectApproxEqAbs(t1_ref[r * 256 + c], rec[c], 1e-2);
        }
    }

    // Fused Q4_K + F16 -> QK4_256 packing check.
    const t2 = gf.getTensor("proj.q4k").?;
    const t3 = gf.getTensor("proj.f16").?;
    const t2_ref = try gf.readTensorAsF32(a, t2);
    defer a.free(t2_ref);
    const t3_ref = try gf.readTensorAsF32(a, t3);
    defer a.free(t3_ref);
    const fused_dst = try a.alloc(u8, qk4_256ByteSize(5, 256));
    defer a.free(fused_dst);
    try gf.packFusedToQk4_256(a, &.{ t2, t3 }, fused_dst);
    for (0..5) |r| {
        var rec: [256]f32 = undefined;
        dequantQk4_256TileForTest(fused_dst[r * QK4_256_TILE_BYTES ..][0..QK4_256_TILE_BYTES], &rec);
        const ref_row = if (r < 2) t2_ref[r * 256 ..][0..256] else t3_ref[(r - 2) * 256 ..][0..256];
        var max_range: f32 = 0.0;
        for (ref_row) |v| max_range = @max(max_range, @abs(v));
        const tol = @max(0.05, max_range * 0.1);
        for (0..256) |c| {
            try std.testing.expectApproxEqAbs(ref_row[c], rec[c], tol);
        }
    }

    // 3D Q8_0 and Q5_0 -> QK4_128 packing check (K=384 = 3 tiles, 4 total rows).
    for ([_][]const u8{ "exp.down_q8", "exp.down_q5" }) |name| {
        const te = gf.getTensor(name).?;
        try std.testing.expectEqual(@as(u32, 3), te.n_dims);
        try std.testing.expectEqual(@as(usize, 4), te.rowCount());
        const ref = try gf.readTensorAsF32(a, te);
        defer a.free(ref);
        const dst128 = try a.alloc(u8, qk4_128ByteSize(te.rowCount(), @intCast(te.dims[0])));
        defer a.free(dst128);
        try gf.packTensorToQk4_128(a, te, dst128);
        for (0..4) |r| {
            for (0..3) |ti| {
                var rec: [128]f32 = undefined;
                dequantQk4_128TileForTest(dst128[(r * 3 + ti) * QK4_128_TILE_BYTES ..][0..QK4_128_TILE_BYTES], &rec);
                const ref_tile = ref[r * 384 + ti * 128 ..][0..128];
                var rmin = ref_tile[0];
                var rmax = ref_tile[0];
                for (ref_tile[1..]) |v| {
                    if (v < rmin) rmin = v;
                    if (v > rmax) rmax = v;
                }
                const tol = @max(0.02, (rmax - rmin) / 25.0);
                for (0..128) |c| {
                    try std.testing.expectApproxEqAbs(ref_tile[c], rec[c], tol);
                }
            }
        }
    }

    // Q6_K -> QK4_128 check (256-elem K-block splits cleanly into 2 QK4_128 tiles).
    const t6 = gf.getTensor("out.q6k").?;
    try std.testing.expectEqual(t6_len, t6.byte_len);
    const t6_ref = try gf.readTensorAsF32(a, t6);
    defer a.free(t6_ref);
    const t6_128 = try a.alloc(u8, qk4_128ByteSize(2, 256));
    defer a.free(t6_128);
    try gf.packTensorToQk4_128(a, t6, t6_128);
    for (0..2) |r| {
        for (0..2) |ti| {
            var rec: [128]f32 = undefined;
            dequantQk4_128TileForTest(t6_128[(r * 2 + ti) * QK4_128_TILE_BYTES ..][0..QK4_128_TILE_BYTES], &rec);
            const ref_tile = t6_ref[r * 256 + ti * 128 ..][0..128];
            var rmin = ref_tile[0];
            var rmax = ref_tile[0];
            for (ref_tile[1..]) |v| {
                if (v < rmin) rmin = v;
                if (v > rmax) rmax = v;
            }
            const tol = @max(0.02, (rmax - rmin) / 25.0);
            for (0..128) |c| {
                try std.testing.expectApproxEqAbs(ref_tile[c], rec[c], tol);
            }
        }
    }

    // Multi-threaded BF16 -> QK3_128, 3D Q8_0/Q5_0 -> QK3_128, Q6_K -> QK3_128, and fused Q4_K+F16 -> QK3_128.
    const t1_qk3 = try a.alloc(u8, qk3_128ByteSize(t1.rowCount(), @intCast(t1.dims[0])));
    defer a.free(t1_qk3);
    try gf.packTensorToQk3_128(a, t1, t1_qk3);
    for (0..t1.rowCount()) |r| {
        for (0..2) |ti| {
            var rec: [128]f32 = undefined;
            dequantQk3_128TileForTest(t1_qk3[(r * 2 + ti) * QK3_128_TILE_BYTES ..][0..QK3_128_TILE_BYTES], &rec);
            fwht128InPlace(&rec);
            const ref_tile = t1_ref[r * 256 + ti * 128 ..][0..128];
            var mse: f64 = 0.0;
            var pwr: f64 = 0.0;
            for (0..128) |c| {
                const d = @as(f64, ref_tile[c]) - @as(f64, rec[c]);
                mse += d * d;
                pwr += @as(f64, ref_tile[c]) * @as(f64, ref_tile[c]);
            }
            try std.testing.expect(mse < pwr * 0.15);
        }
    }

    const fused_qk3 = try a.alloc(u8, qk3_128ByteSize(5, 256));
    defer a.free(fused_qk3);
    try gf.packFusedToQk3_128(a, &.{ t2, t3 }, fused_qk3);
    for (0..5) |r| {
        const ref_row = if (r < 2) t2_ref[r * 256 ..][0..256] else t3_ref[(r - 2) * 256 ..][0..256];
        for (0..2) |ti| {
            var rec: [128]f32 = undefined;
            dequantQk3_128TileForTest(fused_qk3[(r * 2 + ti) * QK3_128_TILE_BYTES ..][0..QK3_128_TILE_BYTES], &rec);
            fwht128InPlace(&rec);
            var mse: f64 = 0.0;
            var pwr: f64 = 0.0;
            for (0..128) |c| {
                const d = @as(f64, ref_row[ti * 128 + c]) - @as(f64, rec[c]);
                mse += d * d;
                pwr += @as(f64, ref_row[ti * 128 + c]) * @as(f64, ref_row[ti * 128 + c]);
            }
            try std.testing.expect(mse < pwr * 0.15);
        }
    }

    for ([_][]const u8{ "exp.down_q8", "exp.down_q5", "out.q6k" }) |name| {
        const te = gf.getTensor(name).?;
        const k_dim: usize = @intCast(te.dims[0]);
        const n_tiles_row = k_dim / QK3_128_TILE_ELEMS;
        const ref = try gf.readTensorAsF32(a, te);
        defer a.free(ref);
        const dst_q3 = try a.alloc(u8, qk3_128ByteSize(te.rowCount(), k_dim));
        defer a.free(dst_q3);
        try gf.packTensorToQk3_128(a, te, dst_q3);
        var total_err2: f64 = 0.0;
        var total_pwr: f64 = 0.0;
        for (0..te.rowCount()) |r| {
            for (0..n_tiles_row) |ti| {
                var rec: [128]f32 = undefined;
                dequantQk3_128TileForTest(dst_q3[(r * n_tiles_row + ti) * QK3_128_TILE_BYTES ..][0..QK3_128_TILE_BYTES], &rec);
                fwht128InPlace(&rec);
                for (0..128) |c| {
                    const rv = ref[r * k_dim + ti * 128 + c];
                    const d = @as(f64, rv) - @as(f64, rec[c]);
                    total_err2 += d * d;
                    total_pwr += @as(f64, rv) * @as(f64, rv);
                }
            }
        }
        try std.testing.expect(total_err2 < total_pwr * 0.1);
    }
}
