//! Adversarial host tests for lossless LBF11 BF16 weight codec and Higham-certified ASCII_32K shortlist.

const std = @import("std");
const testing = std.testing;
const lbf11 = @import("lbf11_codec.zig");
const shortlist = @import("ascii_shortlist.zig");

fn gaussianF32(rng: std.Random, sigma: f32) f32 {
    const u1_raw = @max(rng.float(f64), 1e-12);
    const u2_raw = rng.float(f64);
    const r = @sqrt(-2.0 * @log(u1_raw));
    const z = r * @cos(2.0 * std.math.pi * u2_raw);
    return @floatCast(z * @as(f64, sigma));
}

test "LBF11 exhaustive 65536/65536 u16 BF16 bit-pattern bijection including -0, subnormals, inf, and all NaN payloads" {
    // Direct bit-split/merge bijection check across every single u16 value.
    for (0..65536) |bits_usize| {
        const bits: u16 = @intCast(bits_usize);
        const parts = lbf11.splitBf16(bits);
        try testing.expectEqual(bits, lbf11.mergeBf16(parts.sm, parts.exp));
    }

    // Full container round-trip across all 65,536 patterns in natural and shuffled orders across all tile modes.
    var all_bf16: [65536]u16 = undefined;
    for (&all_bf16, 0..) |*slot, i| slot.* = @intCast(i);

    for ([_]u32{ 64, 256, 1024, 4096 }) |tile_elems| {
        const blob = try lbf11.encode(testing.allocator, &all_bf16, tile_elems);
        defer testing.allocator.free(blob);

        const decoded = try lbf11.decodeAllAlloc(testing.allocator, blob);
        defer testing.allocator.free(decoded);
        try testing.expectEqualSlices(u16, &all_bf16, decoded);
        try testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(&all_bf16), std.mem.sliceAsBytes(decoded)));

        // Verify O(1) single-tile random access on first, middle, and last tiles without full decode.
        const hdr = try lbf11.verifyIntegrity(blob);
        const probes = [_]u32{ 0, hdr.tile_count / 2, hdr.tile_count - 1 };
        const tile_out = try testing.allocator.alloc(u16, tile_elems);
        defer testing.allocator.free(tile_out);
        for (probes) |ti| {
            const tlen = try hdr.tileLen(ti);
            try lbf11.decodeTile(blob, ti, tile_out[0..tlen]);
            const off: usize = @as(usize, ti) * tile_elems;
            try testing.expectEqualSlices(u16, all_bf16[off .. off + tlen], tile_out[0..tlen]);
        }
    }

    // Also test non-power-of-two tail length and mixed special values (-0.0, subnormals, +-inf, sNaN, qNaN).
    const specials = [_]u16{
        0x0000, 0x8000, 0x0001, 0x007F, 0x8001, 0x807F,
        0x7F80, 0xFF80, 0x7F81, 0x7FC0, 0x7FFF, 0xFF81,
        0xFFC0, 0xFFFF, 0x3F80, 0xBF80, 0x3F81,
    };
    const special_blob = try lbf11.encode(testing.allocator, &specials, 64);
    defer testing.allocator.free(special_blob);
    const special_out = try lbf11.decodeAllAlloc(testing.allocator, special_blob);
    defer testing.allocator.free(special_out);
    try testing.expectEqualSlices(u16, &specials, special_out);

    // Empty tensor round-trip.
    const empty_blob = try lbf11.encode(testing.allocator, &.{}, lbf11.default_tile_elems);
    defer testing.allocator.free(empty_blob);
    const empty_out = try lbf11.decodeAllAlloc(testing.allocator, empty_blob);
    defer testing.allocator.free(empty_out);
    try testing.expectEqual(@as(usize, 0), empty_out.len);
}

test "LBF11 delivers >= 25% net lossless bandwidth reduction on realistic transformer BF16 weights" {
    var prng = std.Random.DefaultPrng.init(0x5A17_1BF1);
    const rng = prng.random();
    const total_elems: usize = 65_536;
    const weights = try testing.allocator.alloc(u16, total_elems);
    defer testing.allocator.free(weights);

    // Realistic transformer linear projection weights: N(0, 0.02) converted to BF16.
    for (weights) |*w| {
        w.* = shortlist.f32ToBf16Rne(gaussianF32(rng, 0.02));
    }

    const blob = try lbf11.encode(testing.allocator, weights, lbf11.default_tile_elems);
    defer testing.allocator.free(blob);

    const stats = try lbf11.inspect(blob);
    try testing.expectEqual(@as(u64, total_elems), stats.total_elems);
    try testing.expectEqual(@as(u64, total_elems * 2), stats.raw_bytes);
    // Net ratio <= 7500 bps (>= 25% bandwidth/VRAM reduction including header, directory, and CRC32).
    try testing.expect(stats.ratioBps() <= 7500);
    // Verify exp3_escape (11-bit plane) was actually selected on the realistic distribution.
    try testing.expect(stats.mode_counts[@backingInt(lbf11.TileMode.exp3_escape)] > 0);

    const decoded = try lbf11.decodeAllAlloc(testing.allocator, blob);
    defer testing.allocator.free(decoded);
    try testing.expectEqualSlices(u16, weights, decoded);
}

test "LBF11 refuses bad magic, version, flags, tile size, truncation, bit-flip corruption, and bad tile bounds" {
    var prng = std.Random.DefaultPrng.init(0xC0DE_7711);
    const rng = prng.random();
    var weights: [300]u16 = undefined;
    for (&weights) |*w| w.* = shortlist.f32ToBf16Rne(gaussianF32(rng, 0.02));

    try testing.expectError(error.InvalidTileSize, lbf11.encode(testing.allocator, &weights, 0));
    try testing.expectError(error.InvalidTileSize, lbf11.encode(testing.allocator, &weights, 32));
    try testing.expectError(error.InvalidTileSize, lbf11.encode(testing.allocator, &weights, 100));
    try testing.expectError(error.InvalidTileSize, lbf11.encode(testing.allocator, &weights, 131072));

    const blob = try lbf11.encode(testing.allocator, &weights, 128);
    defer testing.allocator.free(blob);

    // Truncated buffer.
    try testing.expectError(error.TruncatedBuffer, lbf11.verifyIntegrity(blob[0..10]));
    try testing.expectError(error.TruncatedBuffer, lbf11.verifyIntegrity(blob[0 .. blob.len - 1]));

    // Bad magic.
    const bad_magic = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(bad_magic);
    bad_magic[0] = 'X';
    try testing.expectError(error.BadMagic, lbf11.verifyIntegrity(bad_magic));

    // Unsupported version.
    const bad_ver = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(bad_ver);
    std.mem.writeInt(u16, bad_ver[4..6], 99, .little);
    try testing.expectError(error.UnsupportedVersion, lbf11.verifyIntegrity(bad_ver));

    // Unsupported flags.
    const bad_flags = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(bad_flags);
    std.mem.writeInt(u16, bad_flags[6..8], 1, .little);
    try testing.expectError(error.UnsupportedFlags, lbf11.verifyIntegrity(bad_flags));

    // Single bit flip in payload rejected by CRC32.
    const flipped = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(flipped);
    flipped[flipped.len - 1] ^= 0x01;
    try testing.expectError(error.ChecksumMismatch, lbf11.verifyIntegrity(flipped));
    var out: [300]u16 = undefined;
    try testing.expectError(error.ChecksumMismatch, lbf11.decodeAll(flipped, &out));

    // Output length mismatch and out-of-bounds tile index.
    var wrong_out: [299]u16 = undefined;
    try testing.expectError(error.OutputLengthMismatch, lbf11.decodeAll(blob, &wrong_out));
    var tile_out: [128]u16 = undefined;
    try testing.expectError(error.TileOutOfBounds, lbf11.decodeTile(blob, 99, &tile_out));
    try testing.expectError(error.OutputLengthMismatch, lbf11.decodeTile(blob, 2, tile_out[0..128]));
}

test "ASCII_32K shortlist partitions pinned/special + ASCII tokens deterministically and rejects invalid IDs" {
    const pieces = [_][]const u8{
        "<|bos|>",
        "<|eos|>",
        "hello",
        "\xe4\xb8\xad",
        " world\n",
        "\xf0\x9f\x9a\x80",
        "code_42",
        "",
        "\x00raw",
        "!",
    };
    try testing.expectError(error.InvalidTokenId, shortlist.Shortlist.build(testing.allocator, &pieces, &.{10}, 8));

    // Pin non-ASCII token 3 plus special tokens 0 and 1, with cap = 5.
    var sl = try shortlist.Shortlist.build(testing.allocator, &pieces, &.{ 3, 0, 1, 3 }, 5);
    defer sl.deinit();

    // Pinned {0, 1, 3} + first 2 ASCII tokens {2, 4} = 5 shortlist entries, rest in tail.
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4 }, sl.shortlist_ids);
    try testing.expectEqualSlices(u32, &.{ 5, 6, 7, 8, 9 }, sl.tail_ids);
    for (sl.shortlist_ids) |id| try testing.expect(sl.contains(id));
    for (sl.tail_ids) |id| try testing.expect(!sl.contains(id));
    try testing.expect(!sl.contains(999));
}

test "Higham FP32 certification is 100% bit-exact on D=4096 Gaussian, peaked shortlist, outlier tail spike, and ties" {
    var prng = std.Random.DefaultPrng.init(0xD4096_A5C1);
    const rng = prng.random();
    const vocab: u32 = 384;
    const dim: usize = 4096;

    // Partition: 64 shortlist ASCII tokens + 320 non-ASCII tail tokens across 5 tail tiles of 64 rows.
    const pieces = try testing.allocator.alloc([]const u8, vocab);
    defer testing.allocator.free(pieces);
    for (pieces, 0..) |*p, i| {
        p.* = if (i < 64) "ascii_tok" else "\xe4\xb8\xad\xe6\x96\x87";
    }
    var sl = try shortlist.Shortlist.build(testing.allocator, pieces, &.{ 0, 1 }, 64);
    defer sl.deinit();

    const weights = try testing.allocator.alloc(u16, @as(usize, vocab) * dim);
    defer testing.allocator.free(weights);
    for (weights) |*w| {
        w.* = shortlist.f32ToBf16Rne(gaussianF32(rng, 0.02));
    }

    // Give ASCII token 17 1.25x norm, plant a 3x outlier on tail token 299, and exact-tie tail token 200.
    for (0..dim) |d| {
        weights[@as(usize, 17) * dim + d] = shortlist.f32ToBf16Rne(gaussianF32(rng, 0.025));
        weights[@as(usize, 299) * dim + d] = shortlist.f32ToBf16Rne(gaussianF32(rng, 0.06));
    }
    @memcpy(weights[@as(usize, 200) * dim ..][0..dim], weights[@as(usize, 10) * dim ..][0..dim]);

    var head = try shortlist.CertifiedHead.init(testing.allocator, &sl, weights, dim, 64);
    defer head.deinit();

    const x = try testing.allocator.alloc(f32, dim);
    defer testing.allocator.free(x);

    // Case 1: Peaked shortlist winner (17) certifies 4/5 tail tiles in O(1) and skips 63/64 rows in tile 3.
    for (0..dim) |d| {
        x[d] = shortlist.bf16ToF32(weights[@as(usize, 17) * dim + d]) * 4.0;
    }
    const r_peaked = try head.argmaxBf16(weights, x);
    const ref_peaked = shortlist.referenceArgmaxBf16(weights, vocab, dim, x);
    try testing.expectEqual(ref_peaked.token_id, r_peaked.token_id);
    try testing.expectEqual(@as(u32, @bitCast(ref_peaked.score)), @as(u32, @bitCast(r_peaked.score)));
    try testing.expectEqual(@as(u32, 17), r_peaked.token_id);
    try testing.expectEqual(@as(u32, 4), r_peaked.tail_tiles_certified_norm);
    try testing.expectEqual(@as(u32, 319), r_peaked.tail_rows_certified);
    try testing.expectEqual(@as(u32, 1), r_peaked.tail_rows_exact);
    try testing.expect(!r_peaked.fallback_full_scan);

    // Verify end-to-end LBF11 compressed LM-head argmax matches bit-for-bit without decompressing certified tiles.
    const lbf_blob = try lbf11.encode(testing.allocator, weights, 4096);
    defer testing.allocator.free(lbf_blob);
    const r_lbf = try head.argmaxLbf11(testing.allocator, lbf_blob, x);
    try testing.expectEqual(ref_peaked.token_id, r_lbf.token_id);
    try testing.expectEqual(@as(u32, @bitCast(ref_peaked.score)), @as(u32, @bitCast(r_lbf.score)));
    try testing.expectEqual(r_peaked.tail_rows_certified, r_lbf.tail_rows_certified);

    // Case 2: Adversarial 3x outlier spike in tail (token 299) wins -> Higham refuses false pruning and finds 299.
    for (0..dim) |d| {
        x[d] = shortlist.bf16ToF32(weights[@as(usize, 299) * dim + d]) * 2.0;
    }
    const r_spike = try head.argmaxBf16(weights, x);
    const ref_spike = shortlist.referenceArgmaxBf16(weights, vocab, dim, x);
    try testing.expectEqual(ref_spike.token_id, r_spike.token_id);
    try testing.expectEqual(@as(u32, @bitCast(ref_spike.score)), @as(u32, @bitCast(r_spike.score)));
    try testing.expectEqual(@as(u32, 299), r_spike.token_id);

    // Case 3: Exact tie between shortlist token 10 and tail token 200 -> deterministic lowest ID (10) wins.
    for (0..dim) |d| {
        x[d] = shortlist.bf16ToF32(weights[@as(usize, 10) * dim + d]);
    }
    const r_tie = try head.argmaxBf16(weights, x);
    const ref_tie = shortlist.referenceArgmaxBf16(weights, vocab, dim, x);
    try testing.expectEqual(ref_tie.token_id, r_tie.token_id);
    try testing.expectEqual(@as(u32, 10), r_tie.token_id);

    // Case 4: 8 random D=4096 Gaussian hidden states -> 0/8 mismatches vs full FP32 scan.
    for (0..8) |_| {
        for (x) |*xv| xv.* = gaussianF32(rng, 1.0);
        const got = try head.argmaxBf16(weights, x);
        const ref = shortlist.referenceArgmaxBf16(weights, vocab, dim, x);
        try testing.expectEqual(ref.token_id, got.token_id);
        try testing.expectEqual(@as(u32, @bitCast(ref.score)), @as(u32, @bitCast(got.score)));
    }

    // Case 5: Non-finite (NaN / Inf) and extreme overflow-range hidden state fail closed cleanly to full scan.
    x[0] = std.math.nan(f32);
    const r_nan = try head.argmaxBf16(weights, x);
    const ref_nan = shortlist.referenceArgmaxBf16(weights, vocab, dim, x);
    try testing.expect(r_nan.fallback_full_scan);
    try testing.expectEqual(ref_nan.token_id, r_nan.token_id);

    for (x) |*xv| xv.* = 1e35;
    const r_big = try head.argmaxBf16(weights, x);
    const ref_big = shortlist.referenceArgmaxBf16(weights, vocab, dim, x);
    try testing.expectEqual(ref_big.token_id, r_big.token_id);
}

test "Higham centroid bound certifies tight shifted tail cluster when raw norm bound alone cannot" {
    var prng = std.Random.DefaultPrng.init(0xCE17_01D5);
    const rng = prng.random();
    const vocab: u32 = 96;
    const dim: usize = 256;

    const pieces = try testing.allocator.alloc([]const u8, vocab);
    defer testing.allocator.free(pieces);
    for (pieces, 0..) |*p, i| p.* = if (i < 32) "tok" else "\xe2\x9c\x93";
    var sl = try shortlist.Shortlist.build(testing.allocator, pieces, &.{}, 32);
    defer sl.deinit();

    const weights = try testing.allocator.alloc(u16, @as(usize, vocab) * dim);
    defer testing.allocator.free(weights);
    for (0..32) |v| {
        for (0..dim) |d| weights[v * dim + d] = shortlist.f32ToBf16Rne(if (v == 5 and d == 0) 1.0 else 0.0);
    }
    // Tail rows point opposite to x[0]=+1 (`-2.0` + jitter), so norm exceeds tau=1 while centroid dot is -2.0.
    for (32..vocab) |v| {
        for (0..dim) |d| {
            const base: f32 = if (d == 0) -2.0 else 0.0;
            weights[v * dim + d] = shortlist.f32ToBf16Rne(base + gaussianF32(rng, 0.005));
        }
    }

    var head = try shortlist.CertifiedHead.init(testing.allocator, &sl, weights, dim, 32);
    defer head.deinit();

    var x: [dim]f32 = @splat(0.0);
    x[0] = 1.0;

    const got = try head.argmaxBf16(weights, &x);
    const ref = shortlist.referenceArgmaxBf16(weights, vocab, dim, &x);
    try testing.expectEqual(ref.token_id, got.token_id);
    try testing.expectEqual(@as(u32, 5), got.token_id);
    try testing.expectEqual(@as(u32, 0), got.tail_tiles_certified_norm);
    try testing.expectEqual(@as(u32, 2), got.tail_tiles_certified_centroid);
    try testing.expectEqual(@as(u32, 64), got.tail_rows_certified);
    try testing.expectEqual(@as(u32, 0), got.tail_rows_exact);
}

test "LBF11 and ASCII_32K shortlist unwind cleanly with zero leaks under checkAllAllocationFailures" {
    const Scenario = struct {
        fn run(allocator: std.mem.Allocator) !void {
            var weights: [256]u16 = undefined;
            for (&weights, 0..) |*w, i| w.* = shortlist.f32ToBf16Rne(@as(f32, @floatFromInt(i % 17)) * 0.01);

            const blob = try lbf11.encode(allocator, &weights, 64);
            defer allocator.free(blob);
            const dec = try lbf11.decodeAllAlloc(allocator, blob);
            defer allocator.free(dec);
            try testing.expectEqualSlices(u16, &weights, dec);

            const pieces = [_][]const u8{
                "<bos>", "hi", "\xe4\xb8\xad", "ok", "\xe6\x96\x87", "yes", "\xf0\x9f\x94\xa5", "no",
            };
            var sl = try shortlist.Shortlist.build(allocator, &pieces, &.{0}, 4);
            defer sl.deinit();

            var head = try shortlist.CertifiedHead.init(allocator, &sl, &weights, 32, 2);
            defer head.deinit();

            var x: [32]f32 = @splat(0.5);
            const res = try head.argmaxLbf11(allocator, blob, &x);
            try testing.expect(res.token_id < 8);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Scenario.run, .{});
}

fn recomputeContainerCrc32(blob: []u8) void {
    var hasher = std.hash.Crc32.init();
    hasher.update(blob[0..28]);
    hasher.update(blob[lbf11.header_bytes..]);
    std.mem.writeInt(u32, blob[28..32], hasher.final(), .little);
}

test "LBF11 refuses non-zero trailing pad bits in exp3_escape and exp4_escape tiles" {
    // Construct a 65-element tail tile (65*3=195 -> rem 3; 65*4=260 -> rem 4) for each palette mode.
    var w_exp3: [65]u16 = undefined;
    for (&w_exp3, 0..) |*slot, i| {
        const exp: u8 = @intCast(0x7A + (i % 4));
        slot.* = lbf11.mergeBf16(@intCast(i & 0x7F), exp);
    }
    const blob3 = try lbf11.encode(testing.allocator, &w_exp3, 128);
    defer testing.allocator.free(blob3);
    const stats3 = try lbf11.inspect(blob3);
    try testing.expectEqual(@as(u32, 1), stats3.mode_counts[@backingInt(lbf11.TileMode.exp3_escape)]);

    const pay3 = lbf11.header_bytes + lbf11.tile_entry_bytes;
    const code3_last = pay3 + 1 + 7 + 4 + 65 + ((65 * 3 + 7) / 8) - 1;
    const bad3 = try testing.allocator.dupe(u8, blob3);
    defer testing.allocator.free(bad3);
    bad3[code3_last] |= 0x80;
    recomputeContainerCrc32(bad3);
    const hdr3 = try lbf11.verifyIntegrity(bad3);
    var out65: [65]u16 = undefined;
    try testing.expectError(error.CorruptTile, lbf11.decodeTile(bad3, 0, &out65));
    try testing.expectError(error.CorruptTile, lbf11.decodeTileWithHeader(bad3, hdr3, 0, &out65));
    try testing.expectError(error.CorruptTile, lbf11.decodeAll(bad3, &out65));

    var w_exp4: [65]u16 = undefined;
    for (&w_exp4, 0..) |*slot, i| {
        const exp: u8 = @intCast(0x70 + (i % 12));
        slot.* = lbf11.mergeBf16(@intCast((i * 3) & 0x7F), exp);
    }
    const blob4 = try lbf11.encode(testing.allocator, &w_exp4, 128);
    defer testing.allocator.free(blob4);
    const stats4 = try lbf11.inspect(blob4);
    try testing.expectEqual(@as(u32, 1), stats4.mode_counts[@backingInt(lbf11.TileMode.exp4_escape)]);

    const pay4 = lbf11.header_bytes + lbf11.tile_entry_bytes;
    const code4_last = pay4 + 1 + 15 + 4 + 65 + ((65 * 4 + 7) / 8) - 1;
    const bad4 = try testing.allocator.dupe(u8, blob4);
    defer testing.allocator.free(bad4);
    bad4[code4_last] |= 0x80;
    recomputeContainerCrc32(bad4);
    const hdr4 = try lbf11.verifyIntegrity(bad4);
    try testing.expectError(error.CorruptTile, lbf11.decodeTile(bad4, 0, &out65));
    try testing.expectError(error.CorruptTile, lbf11.decodeTileWithHeader(bad4, hdr4, 0, &out65));
    try testing.expectError(error.CorruptTile, lbf11.decodeAll(bad4, &out65));
}

test "LBF11 refuses empty container with payload, overlapping or gapped directories, and truncated decodeTileWithHeader" {
    // 1. Empty container (tile_count == 0) carrying unreferenced payload bytes with a valid CRC32.
    var empty_with_pay: [lbf11.header_bytes + 4]u8 = @splat(0);
    @memcpy(empty_with_pay[0..4], &lbf11.magic);
    std.mem.writeInt(u16, empty_with_pay[4..6], lbf11.format_version, .little);
    std.mem.writeInt(u32, empty_with_pay[8..12], 64, .little);
    std.mem.writeInt(u32, empty_with_pay[24..28], 4, .little);
    recomputeContainerCrc32(&empty_with_pay);
    try testing.expectError(error.CorruptHeader, lbf11.Header.parse(&empty_with_pay));
    try testing.expectError(error.CorruptHeader, lbf11.verifyIntegrity(&empty_with_pay));

    // Build a valid 2-tile container (128 elements, tile_elems = 64) for directory coverage and bounds checks.
    var w128: [128]u16 = undefined;
    for (&w128, 0..) |*slot, i| slot.* = lbf11.mergeBf16(@intCast(i & 0x7F), @intCast(0x7C + (i % 3)));
    const blob = try lbf11.encode(testing.allocator, &w128, 64);
    defer testing.allocator.free(blob);
    const hdr = try lbf11.verifyIntegrity(blob);
    try testing.expectEqual(@as(u32, 2), hdr.tile_count);

    // 2. Overlapping tile directory: tile 1 points back to tile 0's offset 0 with valid CRC32.
    const overlap = try testing.allocator.dupe(u8, blob);
    defer testing.allocator.free(overlap);
    const tile1_dir = lbf11.header_bytes + lbf11.tile_entry_bytes;
    std.mem.writeInt(u32, overlap[tile1_dir..][0..4], 0, .little);
    recomputeContainerCrc32(overlap);
    try testing.expectError(error.CorruptTile, lbf11.verifyIntegrity(overlap));
    var out128: [128]u16 = undefined;
    try testing.expectError(error.CorruptTile, lbf11.decodeAll(overlap, &out128));

    // 3. Gapped tile directory: insert 1 unreferenced gap byte between tile 0 and tile 1 with valid CRC32.
    const pay_off = lbf11.header_bytes + @as(usize, hdr.tile_count) * lbf11.tile_entry_bytes;
    const t0_len = std.mem.readInt(u32, blob[lbf11.header_bytes + 4 ..][0..4], .little);
    const gapped = try testing.allocator.alloc(u8, blob.len + 1);
    defer testing.allocator.free(gapped);
    @memcpy(gapped[0 .. pay_off + t0_len], blob[0 .. pay_off + t0_len]);
    gapped[pay_off + t0_len] = 0xAA;
    @memcpy(gapped[pay_off + t0_len + 1 ..], blob[pay_off + t0_len ..]);
    std.mem.writeInt(u32, gapped[24..28], hdr.payload_bytes + 1, .little);
    std.mem.writeInt(u32, gapped[tile1_dir..][0..4], t0_len + 1, .little);
    recomputeContainerCrc32(gapped);
    try testing.expectError(error.CorruptTile, lbf11.verifyIntegrity(gapped));
    try testing.expectError(error.CorruptTile, lbf11.decodeAll(gapped, &out128));

    // 4. Trailing unreferenced payload byte after the final tile with valid CRC32.
    const trailing = try testing.allocator.alloc(u8, blob.len + 1);
    defer testing.allocator.free(trailing);
    @memcpy(trailing[0..blob.len], blob);
    trailing[blob.len] = 0x55;
    std.mem.writeInt(u32, trailing[24..28], hdr.payload_bytes + 1, .little);
    recomputeContainerCrc32(trailing);
    try testing.expectError(error.CorruptTile, lbf11.verifyIntegrity(trailing));
    try testing.expectError(error.CorruptTile, lbf11.decodeAll(trailing, &out128));

    // 5. Public decodeTileWithHeader rejects truncated and oversized buffers without panicking.
    var tile_out: [64]u16 = undefined;
    try testing.expectError(error.TruncatedBuffer, lbf11.decodeTileWithHeader(blob[0..0], hdr, 0, &tile_out));
    try testing.expectError(
        error.TruncatedBuffer,
        lbf11.decodeTileWithHeader(blob[0..lbf11.header_bytes], hdr, 0, &tile_out),
    );
    try testing.expectError(
        error.TruncatedBuffer,
        lbf11.decodeTileWithHeader(blob[0 .. blob.len - 1], hdr, 1, &tile_out),
    );
    try testing.expectError(error.TruncatedBuffer, lbf11.decodeTileWithHeader(trailing, hdr, 0, &tile_out));
}

test "LBF11 SIMD paths match bit-exact across tail lengths, sparse escapes, and corrupt SIMD-lane escape counts" {
    var prng = std.Random.DefaultPrng.init(0x51AD_1BF1);
    const rng = prng.random();
    const lengths = [_]usize{ 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65, 127, 128, 129 };
    for (lengths) |len| {
        const buf = try testing.allocator.alloc(u16, len);
        defer testing.allocator.free(buf);
        const out = try testing.allocator.alloc(u16, len);
        defer testing.allocator.free(out);

        for (0..4) |kind| {
            for (buf, 0..) |*slot, i| {
                const sm: u8 = rng.int(u8);
                const exp: u8 = switch (kind) {
                    0 => 0x7A,
                    1 => if (i == 0 or i == 15 or i == len - 1) 0x33 else @intCast(0x78 + (i % 5)),
                    2 => if (i == 1 or i == 16 or i == len - 1) 0x22 else @intCast(0x70 + (i % 13)),
                    else => @intCast((i * 19) & 0xFF),
                };
                slot.* = lbf11.mergeBf16(sm, exp);
            }
            const blob = try lbf11.encode(testing.allocator, buf, 64);
            defer testing.allocator.free(blob);
            try lbf11.decodeAll(blob, out);
            try testing.expectEqualSlices(u16, buf, out);
        }
    }

    // Corrupt escape count in an exp3_escape tile where an escape occurs inside the 16-wide SIMD path (index >= 16).
    var w64: [64]u16 = undefined;
    for (&w64, 0..) |*slot, i| {
        const exp: u8 = if (i == 17 or i == 25) 0x21 else @intCast(0x78 + (i % 7));
        slot.* = lbf11.mergeBf16(@intCast(i), exp);
    }
    const b3 = try lbf11.encode(testing.allocator, &w64, 64);
    defer testing.allocator.free(b3);
    const s3 = try lbf11.inspect(b3);
    try testing.expectEqual(@as(u32, 1), s3.mode_counts[@backingInt(lbf11.TileMode.exp3_escape)]);
    const bad3 = try testing.allocator.alloc(u8, b3.len - 1);
    defer testing.allocator.free(bad3);
    @memcpy(bad3, b3[0 .. b3.len - 1]);
    const pay_off = lbf11.header_bytes + lbf11.tile_entry_bytes;
    std.mem.writeInt(u32, bad3[24..28], @intCast(bad3.len - pay_off), .little);
    std.mem.writeInt(u32, bad3[lbf11.header_bytes + 4 ..][0..4], @intCast(bad3.len - pay_off), .little);
    std.mem.writeInt(u32, bad3[pay_off + 1 + 7 ..][0..4], 1, .little);
    recomputeContainerCrc32(bad3);
    var out64: [64]u16 = undefined;
    try testing.expectError(error.CorruptTile, lbf11.decodeAll(bad3, &out64));

    // Corrupt escape count in an exp4_escape tile where an escape occurs inside the 16-wide SIMD path (index >= 16).
    for (&w64, 0..) |*slot, i| {
        const exp: u8 = if (i == 18 or i == 31) 0x19 else @intCast(0x70 + (i % 15));
        slot.* = lbf11.mergeBf16(@intCast(i * 3), exp);
    }
    const b4 = try lbf11.encode(testing.allocator, &w64, 64);
    defer testing.allocator.free(b4);
    const s4 = try lbf11.inspect(b4);
    try testing.expectEqual(@as(u32, 1), s4.mode_counts[@backingInt(lbf11.TileMode.exp4_escape)]);
    const bad4 = try testing.allocator.alloc(u8, b4.len - 1);
    defer testing.allocator.free(bad4);
    @memcpy(bad4, b4[0 .. b4.len - 1]);
    std.mem.writeInt(u32, bad4[24..28], @intCast(bad4.len - pay_off), .little);
    std.mem.writeInt(u32, bad4[lbf11.header_bytes + 4 ..][0..4], @intCast(bad4.len - pay_off), .little);
    std.mem.writeInt(u32, bad4[pay_off + 1 + 15 ..][0..4], 1, .little);
    recomputeContainerCrc32(bad4);
    try testing.expectError(error.CorruptTile, lbf11.decodeAll(bad4, &out64));

    // Verify container CRC32 matches std.hash.Crc32 across varied unaligned lengths.
    var crc_buf: [73]u8 = undefined;
    for (&crc_buf, 0..) |*b, idx| b.* = @intCast((idx * 37 + 11) & 0xFF);
    const lbf_simd = @import("lbf11_simd.zig");
    for (0..crc_buf.len + 1) |len| {
        const expected = std.hash.Crc32.hash(crc_buf[0..len]);
        const got = lbf_simd.crc32Update(0xFFFF_FFFF, crc_buf[0..len]) ^ 0xFFFF_FFFF;
        try testing.expectEqual(expected, got);
    }
}
