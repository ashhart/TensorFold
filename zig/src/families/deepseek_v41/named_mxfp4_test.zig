//! Host-only tests for opt-in release dense MXFP4 and head quantization, env parsing, and packing invariants.
const std = @import("std");
const testing = std.testing;
const mxfp4 = @import("named_mxfp4.zig");
const named = @import("named.zig");

fn dequantE2M1(nibble: u4) f32 {
    const mags = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const m = mags[@as(usize, nibble & 7)];
    return if ((nibble & 8) != 0) -m else m;
}

test "DeepSeek MXFP4: env parsers default strictly off and enforce strict mode tokens" {
    try testing.expectEqual(mxfp4.DenseMode.off, try mxfp4.parseDenseMode(null));
    try testing.expectEqual(mxfp4.DenseMode.off, try mxfp4.parseDenseMode("0"));
    try testing.expectEqual(mxfp4.DenseMode.shared, try mxfp4.parseDenseMode("shared"));
    try testing.expectEqual(mxfp4.DenseMode.attn, try mxfp4.parseDenseMode("attn"));
    try testing.expectEqual(mxfp4.DenseMode.all, try mxfp4.parseDenseMode("all"));
    try testing.expectEqual(mxfp4.DenseMode.ultra, try mxfp4.parseDenseMode("ultra"));
    try testing.expectError(error.InvalidEnvironment, mxfp4.parseDenseMode(""));
    try testing.expectError(error.InvalidEnvironment, mxfp4.parseDenseMode("bogus"));

    try testing.expectEqual(mxfp4.HeadMode.bf16, try mxfp4.parseHeadMode(null));
    try testing.expectEqual(mxfp4.HeadMode.bf16, try mxfp4.parseHeadMode("bf16"));
    try testing.expectEqual(mxfp4.HeadMode.fp8, try mxfp4.parseHeadMode("fp8"));
    try testing.expectEqual(mxfp4.HeadMode.mxfp4, try mxfp4.parseHeadMode("mxfp4"));
    try testing.expectError(error.InvalidEnvironment, mxfp4.parseHeadMode(" "));
    try testing.expectError(error.InvalidEnvironment, mxfp4.parseHeadMode("int4"));
}

test "DeepSeek MXFP4: mode tiers and geometry guards preserve default-off serving" {
    const targets = [_][]const u8{
        "L0.moe.shared.0.w1",
        "L0.attn.wo_b",
        "L0.attn.wo_a.0",
        "L0.attn.wq_a",
        "dspark.main_proj",
        "L0.engram.wkv",
        "L0.attn.ix_wq_b",
    };
    for (targets) |name| try testing.expect(!mxfp4.shouldDenseMxfp4For(.off, name, 256, 512));

    try testing.expect(mxfp4.shouldDenseMxfp4For(.shared, "L0.moe.shared.0.w1", 256, 512));
    try testing.expect(!mxfp4.shouldDenseMxfp4For(.shared, "L0.attn.wo_b", 256, 512));
    try testing.expect(mxfp4.shouldDenseMxfp4For(.attn, "L0.attn.wo_b", 256, 512));
    try testing.expect(!mxfp4.shouldDenseMxfp4For(.attn, "L0.attn.wq_a", 256, 512));
    try testing.expect(mxfp4.shouldDenseMxfp4For(.all, "L0.attn.wq_a", 256, 512));
    try testing.expect(mxfp4.shouldDenseMxfp4For(.all, "dspark.main_proj", 256, 512));
    try testing.expect(!mxfp4.shouldDenseMxfp4For(.all, "L0.engram.wkv", 256, 512));
    try testing.expect(mxfp4.shouldDenseMxfp4For(.ultra, "L0.engram.wkv", 256, 512));
    try testing.expect(mxfp4.shouldDenseMxfp4For(.ultra, "L0.attn.ix_wq_b", 256, 512));

    // Geometry guards reject narrow or unaligned weights even when ultra is enabled.
    try testing.expect(!mxfp4.shouldDenseMxfp4For(.ultra, "L0.moe.shared.0.w1", 32, 512));
    try testing.expect(!mxfp4.shouldDenseMxfp4For(.ultra, "L0.moe.shared.0.w1", 256, 128));
    try testing.expect(!mxfp4.shouldDenseMxfp4For(.ultra, "L0.moe.shared.0.w1", 96, 280));
}

test "DeepSeek MXFP4: scalar encoders and 1x32 UE8M0 nibble packing preserve exact round-trip bounds" {
    try testing.expectEqual(@as(f32, 1.0), mxfp4.ue8m0ToF32(127));
    try testing.expectEqual(@as(f32, 2.0), mxfp4.ue8m0ToF32(128));
    try testing.expectEqual(@as(f32, 0.5), mxfp4.ue8m0ToF32(126));
    try testing.expectEqual(@as(u8, 0x7E), mxfp4.f32ToE4M3(1000.0));
    try testing.expectEqual(@as(u8, 0xFE), mxfp4.f32ToE4M3(-1000.0));
    try testing.expectEqual(@as(u8, 0), mxfp4.f32ToE4M3(0.0));

    var out_v: f32 = 0.0;
    try testing.expectEqual(@as(u8, 0), mxfp4.f32ToE2M1(0.1, &out_v));
    try testing.expectEqual(@as(f32, 0.0), out_v);
    try testing.expectEqual(@as(u8, 3), mxfp4.f32ToE2M1(1.5, &out_v));
    try testing.expectEqual(@as(f32, 1.5), out_v);
    try testing.expectEqual(@as(u8, 7 | 8), mxfp4.f32ToE2M1(-6.0, &out_v));
    try testing.expectEqual(@as(f32, -6.0), out_v);

    const a = testing.allocator;
    const rows: usize = 64;
    const cols: usize = 64;
    const bf16_bytes = try a.alloc(u8, rows * cols * 2);
    defer a.free(bf16_bytes);
    @memset(bf16_bytes, 0);
    // Row 0 stays all zero (scale 127 and zero nibbles); row 1 holds exact E2M1 grid values * 0.5.
    const pattern = [_]f32{ 0.0, 0.25, -0.5, 0.75, -1.0, 1.5, -2.0, 3.0 };
    for (0..cols) |c| {
        const bits = named.bf16Round(pattern[c % pattern.len]);
        std.mem.writeInt(u16, bf16_bytes[(1 * cols + c) * 2 ..][0..2], bits, .little);
    }

    const q4 = try mxfp4.quantBf16ToMxfp4(a, bf16_bytes, rows, cols);
    defer a.free(q4.w);
    defer a.free(q4.s);
    try testing.expectEqual(rows * (cols / 2), q4.w.len);
    try testing.expectEqual(rows * (cols / 32), q4.s.len);
    try testing.expectEqual(@as(u8, 127), q4.s[0]);
    for (q4.w[0 .. cols / 2]) |b| try testing.expectEqual(@as(u8, 0), b);

    for (0..cols / 32) |g| {
        const sc = mxfp4.ue8m0ToF32(q4.s[1 * (cols / 32) + g]);
        for (0..16) |k| {
            const byte = q4.w[1 * (cols / 2) + g * 16 + k];
            const lo = dequantE2M1(@truncate(byte & 0xF)) * sc;
            const hi = dequantE2M1(@truncate(byte >> 4)) * sc;
            try testing.expectApproxEqAbs(pattern[(g * 32 + 2 * k) % pattern.len], lo, 1e-5);
            try testing.expectApproxEqAbs(pattern[(g * 32 + 2 * k + 1) % pattern.len], hi, 1e-5);
        }
    }

    // BF16 -> FP8 block -> MXFP4 preserves exact values on row 1 as well.
    const q8 = try mxfp4.quantBf16ToFp8Block(a, bf16_bytes, rows, cols);
    defer a.free(q8.w);
    defer a.free(q8.s);
    try testing.expectEqual(rows * cols, q8.w.len);
    try testing.expectEqual((rows / 32) * (cols / 32), q8.s.len);

    const q4_from8 = try mxfp4.quantFp8BlockToMxfp4(a, q8.w, q8.s, rows, cols);
    defer a.free(q4_from8.w);
    defer a.free(q4_from8.s);
    try testing.expectEqualSlices(u8, q4.s, q4_from8.s);
    try testing.expectEqualSlices(u8, q4.w, q4_from8.w);
}
