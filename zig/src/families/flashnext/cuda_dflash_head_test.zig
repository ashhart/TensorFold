//! WP-3A host unit tests for `cuda_dflash_head.zig` (env parsing, E2M1 nibble coding, NVFP4 & MXFP8 parity).
const std = @import("std");
const testing = std.testing;
const core = @import("core");
const dh = @import("cuda_dflash_head.zig");
const mtp = @import("cuda_mtp_mxfp8.zig");
const projection = @import("cuda_projection.zig");

fn bf16Bytes(gpa: std.mem.Allocator, vals: []const f32) ![]u8 {
    const out = try gpa.alloc(u8, vals.len * 2);
    for (vals, 0..) |v, i| {
        const b = core.quant.convert.bf16(v);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], b, .little);
    }
    return out;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "cuda_dflash_head: parseMode accepts valid modes and rejects invalid" {
    try testing.expectEqual(dh.Mode.bf16, try dh.parseMode(null));
    try testing.expectEqual(dh.Mode.bf16, try dh.parseMode(""));
    try testing.expectEqual(dh.Mode.bf16, try dh.parseMode("  \t "));
    try testing.expectEqual(dh.Mode.bf16, try dh.parseMode("bf16"));
    try testing.expectEqual(dh.Mode.mxfp8, try dh.parseMode("mxfp8"));
    try testing.expectEqual(dh.Mode.nvfp4, try dh.parseMode("nvfp4"));
    try testing.expectEqual(dh.Mode.nvfp4, try dh.parseMode(" nvfp4\n"));
    try testing.expectError(error.InvalidEnvironment, dh.parseMode("fp4"));
    try testing.expectError(error.InvalidEnvironment, dh.parseMode("int8"));
    try testing.expectError(error.InvalidEnvironment, dh.parseMode("1"));
}

test "cuda_dflash_head: E2M1 nibble encoder hits all representable levels and midpoints" {
    const pos_vals = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    for (pos_vals, 0..) |v, idx| {
        try testing.expectEqual(@as(u8, @intCast(idx)), dh.encodeE2m1Nibble(v));
        if (idx > 0) {
            try testing.expectEqual(@as(u8, @intCast(idx | 8)), dh.encodeE2m1Nibble(-v));
        }
    }
    try testing.expectEqual(@as(u8, 0), dh.encodeE2m1Nibble(0.24));
    try testing.expectEqual(@as(u8, 1), dh.encodeE2m1Nibble(0.26));
    try testing.expectEqual(@as(u8, 1), dh.encodeE2m1Nibble(0.74));
    try testing.expectEqual(@as(u8, 2), dh.encodeE2m1Nibble(0.76));
    try testing.expectEqual(@as(u8, 6), dh.encodeE2m1Nibble(4.99));
    try testing.expectEqual(@as(u8, 7), dh.encodeE2m1Nibble(5.01));
    try testing.expectEqual(@as(u8, 15), dh.encodeE2m1Nibble(-9.0));
}

test "cuda_dflash_head: NVFP4 roundtrip cosine >= 0.99, planted top-1 100%, edge values" {
    const gpa = testing.allocator;
    const n: usize = 256;
    const k: usize = 2048;
    const w = try gpa.alloc(f32, n * k);
    defer gpa.free(w);

    var prng = std.Random.DefaultPrng.init(0x3A50_9001);
    const rng = prng.random();
    for (w) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.15;
    // Edge rows: all-zero row 0, tiny subnormals row 1, large outlier row 2, planted winner row 42.
    @memset(w[0..k], 0.0);
    for (0..k) |j| w[k + j] = if (j % 2 == 0) 1.0e-5 else -1.0e-5;
    for (0..k) |j| w[2 * k + j] = if (j % 3 == 0) 10.0 else -0.5;

    var x: [k]f32 = undefined;
    for (&x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.2;
    for (0..k) |j| w[42 * k + j] = x[j] * 0.4;

    const raw = try bf16Bytes(gpa, w);
    defer gpa.free(raw);

    var enc = try dh.encodeNvfp4(gpa, raw, n, k);
    defer enc.deinit(gpa);

    const recon = try projection.dequantNvfp4Bf16(gpa, enc.codes, enc.scales, enc.global_scale, n, k, null);
    defer gpa.free(recon);

    // Check all-zero row reconstructs to exact zeros.
    for (0..k) |j| try testing.expectEqual(@as(f32, 0.0), bf16ToF32(recon[j]));

    // Check cosine similarity >= 0.992 across matrix.
    var dot: f64 = 0.0;
    var n_orig: f64 = 0.0;
    var n_rec: f64 = 0.0;
    for (0..n * k) |i| {
        const orig: f64 = @as(f64, bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)));
        const rec: f64 = @as(f64, bf16ToF32(recon[i]));
        dot += orig * rec;
        n_orig += orig * orig;
        n_rec += rec * rec;
    }
    const cos = dot / (@sqrt(n_orig) * @sqrt(n_rec));
    try testing.expect(cos >= 0.992);

    // Check planted top-1 argmax matches exact BF16 row 42.
    var best_orig_id: usize = 0;
    var best_orig_val: f64 = -std.math.inf(f64);
    var best_rec_id: usize = 0;
    var best_rec_val: f64 = -std.math.inf(f64);
    for (0..n) |r| {
        var so: f64 = 0.0;
        var sr: f64 = 0.0;
        for (0..k) |j| {
            const orig: f64 = @as(f64, bf16ToF32(std.mem.readInt(u16, raw[(r * k + j) * 2 ..][0..2], .little)));
            const rec: f64 = @as(f64, bf16ToF32(recon[r * k + j]));
            so += orig * @as(f64, x[j]);
            sr += rec * @as(f64, x[j]);
        }
        if (so > best_orig_val) {
            best_orig_val = so;
            best_orig_id = r;
        }
        if (sr > best_rec_val) {
            best_rec_val = sr;
            best_rec_id = r;
        }
    }
    try testing.expectEqual(@as(usize, 42), best_orig_id);
    try testing.expectEqual(best_orig_id, best_rec_id);
}

test "cuda_dflash_head: MXFP8 matches cuda_mtp_mxfp8 byte-for-byte and NVFP4 is deterministic across threads" {
    const gpa = testing.allocator;
    const n: usize = 4096;
    const k: usize = 128;
    const w = try gpa.alloc(f32, n * k);
    defer gpa.free(w);

    var prng = std.Random.DefaultPrng.init(0x3A50_9002);
    const rng = prng.random();
    for (w) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 3.5;

    const raw = try bf16Bytes(gpa, w);
    defer gpa.free(raw);

    // MXFP8 multi-threaded vs single-threaded cuda_mtp_mxfp8.encode.
    var enc_mx = try dh.encodeMxfp8(gpa, raw, n, k);
    defer enc_mx.deinit(gpa);
    const ref_codes = try gpa.alloc(u8, n * k);
    defer gpa.free(ref_codes);
    const ref_scales = try gpa.alloc(u8, n * (k / 32));
    defer gpa.free(ref_scales);
    mtp.encode(raw, n, k, ref_codes, ref_scales);
    try testing.expectEqualSlices(u8, ref_codes, enc_mx.codes);
    try testing.expectEqualSlices(u8, ref_scales, enc_mx.scales);

    // NVFP4 deterministic across repeated multi-threaded runs.
    var enc1 = try dh.encodeNvfp4(gpa, raw, n, k);
    defer enc1.deinit(gpa);
    var enc2 = try dh.encodeNvfp4(gpa, raw, n, k);
    defer enc2.deinit(gpa);
    try testing.expectEqual(enc1.global_scale, enc2.global_scale);
    try testing.expectEqualSlices(u8, enc1.codes, enc2.codes);
    try testing.expectEqualSlices(u8, enc1.scales, enc2.scales);
}
