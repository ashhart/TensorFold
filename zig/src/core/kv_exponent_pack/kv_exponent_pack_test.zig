//! Exhaustive bit-exactness, realistic KV compression, random access, and adversarial fuzz tests.
const std = @import("std");
const kv = @import("root.zig");
const bf16 = kv.bf16_plane;
const fp16 = kv.fp16_plane;
const t = std.testing;
const a = t.allocator;

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const rounding: u32 = 0x7fff + ((bits >> 16) & 1);
    return @truncate((bits +% rounding) >> 16);
}

fn f32ToFp16(x: f32) u16 {
    const clamped = std.math.clamp(x, -65504.0, 65504.0);
    const h: f16 = @floatCast(clamped);
    return @bitCast(h);
}

fn nextGaussian(rand: std.Random) f32 {
    const u1_val = @max(1.0e-7, rand.float(f64));
    const u2_val = rand.float(f64);
    const r = @sqrt(-2.0 * @log(u1_val));
    return @floatCast(r * @cos(2.0 * std.math.pi * u2_val));
}

fn patchCrc(buf: []u8) void {
    var crc = std.hash.Crc32.init();
    crc.update(buf[0..20]);
    crc.update(buf[kv.header_bytes..]);
    std.mem.writeInt(u32, buf[20..24], crc.final(), .little);
}

test "exhaustive 65536/65536 u16 round-trip bit-exactness for BF16 and FP16" {
    var all_u16: [65536]u16 = undefined;
    for (0..65536) |i| {
        const v: u16 = @intCast(i);
        all_u16[i] = v;
        const sb = bf16.splitBits(v);
        try t.expectEqual(v, bf16.joinBits(sb.exp, sb.sm));
        const sf = fp16.splitBits(v);
        try t.expect(sf.exp <= 31);
        try t.expect(sf.sm <= 0x7ff);
        try t.expectEqual(v, fp16.joinBits(sf.exp, sf.sm));
    }

    // Explicit check of +0.0, -0.0, subnormals, +/-Inf, signaling/quiet NaNs across full pages.
    for ([_]kv.Dtype{ .bf16, .fp16 }) |dtype| {
        const enc = try kv.encodePageAlloc(a, dtype, &all_u16);
        defer a.free(enc.bytes);
        try t.expectEqual(@as(usize, 65536 * 2), enc.stats.raw_bytes);
        try t.expect(enc.stats.packed_bytes <= try kv.maxEncodedSize(all_u16.len));

        const dec = try kv.decodePageAlloc(a, enc.bytes);
        defer a.free(dec.elems);
        try t.expectEqual(dtype, dec.header.dtype);
        try t.expectEqual(@as(u32, 65536), dec.header.elem_count);
        try t.expectEqual(@as(u32, 512), dec.header.block_count);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&all_u16), std.mem.sliceAsBytes(dec.elems));
    }

    // Non-multiple-of-128 tail lengths including empty page and single element.
    const edge_lens = [_]usize{ 0, 1, 2, 7, 15, 63, 127, 128, 129, 255, 257 };
    for ([_]kv.Dtype{ .bf16, .fp16 }) |dtype| {
        for (edge_lens) |len| {
            const slice = all_u16[0..len];
            const enc = try kv.encodePageAlloc(a, dtype, slice);
            defer a.free(enc.bytes);
            const dec = try kv.decodePageAlloc(a, enc.bytes);
            defer a.free(dec.elems);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(slice), std.mem.sliceAsBytes(dec.elems));
        }
    }
}

test "realistic RoPE-rotated Gaussian KV tensors achieve >=25% BF16 lossless reduction with memcmp 0" {
    const tokens: usize = 64;
    const head_dim: usize = 128;
    const total = tokens * head_dim;
    const bf16_kv = try a.alloc(u16, total);
    defer a.free(bf16_kv);
    const fp16_kv = try a.alloc(u16, total);
    defer a.free(fp16_kv);

    var prng = std.Random.DefaultPrng.init(0x5446_4b45_0053_0001);
    const rand = prng.random();
    var head: [head_dim]f32 = undefined;
    for (0..tokens) |tok| {
        for (&head) |*v| v.* = nextGaussian(rand) * 0.8;
        var d: usize = 0;
        while (d < head_dim) : (d += 2) {
            const exp_term = -@as(f64, @floatFromInt(d)) / @as(f64, @floatFromInt(head_dim));
            const theta = @as(f64, @floatFromInt(tok)) * std.math.pow(f64, 10000.0, exp_term);
            const c: f32 = @floatCast(@cos(theta));
            const s: f32 = @floatCast(@sin(theta));
            const x0 = head[d];
            const x1 = head[d + 1];
            head[d] = x0 * c - x1 * s;
            head[d + 1] = x0 * s + x1 * c;
        }
        const base = tok * head_dim;
        for (0..head_dim) |i| {
            bf16_kv[base + i] = f32ToBf16(head[i]);
            fp16_kv[base + i] = f32ToFp16(head[i]);
        }
    }

    const enc_bf16 = try kv.encodePageAlloc(a, .bf16, bf16_kv);
    defer a.free(enc_bf16.bytes);
    try t.expect(enc_bf16.stats.packed_bytes * 100 <= enc_bf16.stats.raw_bytes * 75);
    try t.expect(enc_bf16.stats.ratio_bps <= 7500);
    const dec_bf16 = try kv.decodePageAlloc(a, enc_bf16.bytes);
    defer a.free(dec_bf16.elems);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(bf16_kv), std.mem.sliceAsBytes(dec_bf16.elems));

    const enc_fp16 = try kv.encodePageAlloc(a, .fp16, fp16_kv);
    defer a.free(enc_fp16.bytes);
    try t.expect(enc_fp16.stats.packed_bytes < enc_fp16.stats.raw_bytes);
    const dec_fp16 = try kv.decodePageAlloc(a, enc_fp16.bytes);
    defer a.free(dec_fp16.elems);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(fp16_kv), std.mem.sliceAsBytes(dec_fp16.elems));
}

test "all four block modes (raw, const_exp, delta_bits 1..4, dict16 exact and escape) round-trip cleanly" {
    var block: [kv.block_elems]u16 = undefined;
    var buf: [bf16.max_block_bytes]u8 = undefined;
    var out: [kv.block_elems]u16 = undefined;

    for ([_]kv.Dtype{ .bf16, .fp16 }) |dtype| {
        const make = struct {
            fn val(dt: kv.Dtype, exp: u8, idx: usize) u16 {
                return switch (dt) {
                    .bf16 => bf16.joinBits(exp, @truncate(idx * 37 + 11)),
                    .fp16 => fp16.joinBits(exp & 0x1f, @truncate((idx * 131 + 17) & 0x7ff)),
                };
            }
        }.val;

        // 1. const_exp: all exponents identical.
        for (0..kv.block_elems) |i| block[i] = make(dtype, 15, i);
        const c_res = switch (dtype) {
            .bf16 => try bf16.encodeBlock(&block, &buf),
            .fp16 => try fp16.encodeBlock(&block, &buf),
        };
        try t.expectEqual(kv.BlockMode.const_exp, c_res.mode);
        switch (dtype) {
            .bf16 => try bf16.decodeBlock(buf[0..c_res.bytes], kv.block_elems, &out),
            .fp16 => try fp16.decodeBlock(buf[0..c_res.bytes], kv.block_elems, &out),
        }
        try t.expectEqualSlices(u16, &block, &out);

        // 2. delta_bits (1, 2, 3, 4 bits): contiguous exponent spans.
        const spans = [_]u8{ 1, 3, 7, 15 };
        for (spans) |span| {
            for (0..kv.block_elems) |i| block[i] = make(dtype, 10 + @as(u8, @intCast(i % (@as(usize, span) + 1))), i);
            const d_res = switch (dtype) {
                .bf16 => try bf16.encodeBlock(&block, &buf),
                .fp16 => try fp16.encodeBlock(&block, &buf),
            };
            try t.expectEqual(kv.BlockMode.delta_bits, d_res.mode);
            switch (dtype) {
                .bf16 => try bf16.decodeBlock(buf[0..d_res.bytes], kv.block_elems, &out),
                .fp16 => try fp16.decodeBlock(buf[0..d_res.bytes], kv.block_elems, &out),
            }
            try t.expectEqualSlices(u16, &block, &out);
        }

        // 3. dict16 exact: sparse non-contiguous exponents (span > 15, <= 4 distinct).
        const sparse = [_]u8{ 0, 10, 20, 31 };
        for (0..kv.block_elems) |i| block[i] = make(dtype, sparse[i % sparse.len], i);
        const p_res = switch (dtype) {
            .bf16 => try bf16.encodeBlock(&block, &buf),
            .fp16 => try fp16.encodeBlock(&block, &buf),
        };
        try t.expectEqual(kv.BlockMode.dict16, p_res.mode);
        switch (dtype) {
            .bf16 => try bf16.decodeBlock(buf[0..p_res.bytes], kv.block_elems, &out),
            .fp16 => try fp16.decodeBlock(buf[0..p_res.bytes], kv.block_elems, &out),
        }
        try t.expectEqualSlices(u16, &block, &out);

        // 4. dict16 with escape: 3 dominant exponents + 17 distinct rare outliers.
        for (0..kv.block_elems) |i| {
            const exp: u8 = if (i < 111) @intCast(12 + (i % 3)) else @intCast((i - 111) % 31);
            block[i] = make(dtype, exp, i);
        }
        const e_res = switch (dtype) {
            .bf16 => try bf16.encodeBlock(&block, &buf),
            .fp16 => try fp16.encodeBlock(&block, &buf),
        };
        try t.expectEqual(kv.BlockMode.dict16, e_res.mode);
        try t.expect(e_res.bytes < 1 + 2 * kv.block_elems);
        switch (dtype) {
            .bf16 => try bf16.decodeBlock(buf[0..e_res.bytes], kv.block_elems, &out),
            .fp16 => try fp16.decodeBlock(buf[0..e_res.bytes], kv.block_elems, &out),
        }
        try t.expectEqualSlices(u16, &block, &out);
    }

    // 5. raw bypass: 128 distinct BF16 exponents force verbatim raw mode.
    for (0..kv.block_elems) |i| block[i] = bf16.joinBits(@intCast(i * 2), @truncate(i));
    const r_res = try bf16.encodeBlock(&block, &buf);
    try t.expectEqual(kv.BlockMode.raw, r_res.mode);
    try t.expectEqual(@as(usize, 1 + 2 * kv.block_elems), r_res.bytes);
    try bf16.decodeBlock(buf[0..r_res.bytes], kv.block_elems, &out);
    try t.expectEqualSlices(u16, &block, &out);
}

test "incompressible uniform random pages fall back cleanly within strict worst-case bound" {
    const n: usize = 2048;
    const raw = try a.alloc(u16, n);
    defer a.free(raw);
    var prng = std.Random.DefaultPrng.init(0xdead_beef_cafe_babe);
    for (raw) |*v| v.* = prng.random().int(u16);

    for ([_]kv.Dtype{ .bf16, .fp16 }) |dtype| {
        const cap = try kv.maxEncodedSize(n);
        const enc = try kv.encodePageAlloc(a, dtype, raw);
        defer a.free(enc.bytes);
        try t.expect(enc.stats.packed_bytes <= cap);
        try t.expect(enc.stats.mode_counts[@backingInt(kv.BlockMode.raw)] > 0);
        const dec = try kv.decodePageAlloc(a, enc.bytes);
        defer a.free(dec.elems);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(raw), std.mem.sliceAsBytes(dec.elems));
    }
}

test "random-access decodeBlock and cross-block decodeRange match full page identically" {
    const n: usize = 400;
    var input: [n]u16 = undefined;
    for (0..n) |i| {
        const blk = i / kv.block_elems;
        const exp: u8 = switch (blk) {
            0 => 127,
            1 => @intCast(120 + (i % 4)),
            2 => @intCast((i * 19) % 256),
            else => @intCast(125 + (i % 2)),
        };
        input[i] = bf16.joinBits(exp, @truncate(i * 13 + 5));
    }

    const enc = try kv.encodePageAlloc(a, .bf16, &input);
    defer a.free(enc.bytes);

    // Out-of-order single-block decode including partial trailing block 3 (16 elements).
    var blk_buf: [kv.block_elems]u16 = undefined;
    for ([_]usize{ 3, 1, 2, 0 }) |b| {
        const count = try kv.decodeBlock(enc.bytes, b, &blk_buf);
        const start = b * kv.block_elems;
        try t.expectEqual(@min(kv.block_elems, n - start), count);
        try t.expectEqualSlices(u16, input[start .. start + count], blk_buf[0..count]);
    }
    try t.expectError(error.BlockIndexOutOfRange, kv.decodeBlock(enc.bytes, 4, &blk_buf));

    // Cross-block and boundary element slices.
    const ranges = [_][2]usize{ .{ 0, 0 }, .{ 0, 1 }, .{ 127, 2 }, .{ 125, 265 }, .{ 395, 5 }, .{ 0, n } };
    var range_buf: [n]u16 = undefined;
    for (ranges) |r| {
        try kv.decodeRange(enc.bytes, r[0], range_buf[0..r[1]]);
        try t.expectEqualSlices(u16, input[r[0] .. r[0] + r[1]], range_buf[0..r[1]]);
    }
    try t.expectError(error.RangeOutOfBounds, kv.decodeRange(enc.bytes, n, range_buf[0..1]));
    try t.expectError(error.RangeOutOfBounds, kv.decodeRange(enc.bytes, std.math.maxInt(usize), range_buf[0..1]));
}

test "adversarial truncation, bit flips, forged-CRC structural corruption, and allocation failure cleanup" {
    var input: [260]u16 = undefined;
    for (0..input.len) |i| {
        const exp: u8 = if (i < 128) @intCast(12 + (i % 3)) else @intCast((i % 7) * 3);
        input[i] = fp16.joinBits(exp, @truncate((i * 29 + 3) & 0x7ff));
    }
    const enc = try kv.encodePageAlloc(a, .fp16, &input);
    defer a.free(enc.bytes);

    var out: [260]u16 = undefined;
    try t.expectError(error.OutputLengthMismatch, kv.decodePage(enc.bytes, out[0..259]));

    // Every truncation length from 0 .. len-1 fails closed without panicking.
    for (0..enc.bytes.len) |cut| {
        try t.expectError(if (cut < kv.header_bytes) error.TruncatedHeader else error.TruncatedPage, kv.inspectHeader(enc.bytes[0..cut]));
    }

    // Trailing byte fails closed.
    const extra = try a.alloc(u8, enc.bytes.len + 1);
    defer a.free(extra);
    @memcpy(extra[0..enc.bytes.len], enc.bytes);
    extra[enc.bytes.len] = 0;
    try t.expectError(error.TrailingPageBytes, kv.decodePage(extra, &out));

    // Flipping any byte in header, offset table, or payload fails closed.
    const mutated = try a.dupe(u8, enc.bytes);
    defer a.free(mutated);
    for (0..mutated.len) |pos| {
        mutated[pos] ^= 0x01;
        if (kv.decodePage(mutated, &out)) |_| return error.AcceptedCorruptedByte else |_| {}
        mutated[pos] ^= 0x01;
    }

    // Forged-CRC structural corruptions exercise every internal validator cleanly.
    const forge = try a.dupe(u8, enc.bytes);
    defer a.free(forge);

    // Bad dtype with valid CRC.
    forge[6] = 9;
    patchCrc(forge);
    try t.expectError(error.InvalidDtype, kv.inspectHeader(forge));
    forge[6] = 1;

    // Bad block_elems_log2 with valid CRC.
    forge[7] = 6;
    patchCrc(forge);
    try t.expectError(error.InvalidBlockSize, kv.inspectHeader(forge));
    forge[7] = 7;

    // Mismatched block_count with valid CRC.
    std.mem.writeInt(u32, forge[12..16], 2, .little);
    patchCrc(forge);
    try t.expectError(error.InvalidBlockCount, kv.inspectHeader(forge));
    std.mem.writeInt(u32, forge[12..16], 3, .little);

    // Non-monotonic offset table with valid CRC.
    const saved_off = std.mem.readInt(u32, forge[kv.header_bytes + 4 ..][0..4], .little);
    std.mem.writeInt(u32, forge[kv.header_bytes + 4 ..][0..4], 0, .little);
    patchCrc(forge);
    try t.expectError(error.InvalidOffsetTable, kv.inspectHeader(forge));
    std.mem.writeInt(u32, forge[kv.header_bytes + 4 ..][0..4], saved_off, .little);

    // Corrupted block header tag with valid CRC.
    const payload_start = kv.header_bytes + 3 * 4;
    const saved_tag = forge[payload_start];
    forge[payload_start] = 0xe0;
    patchCrc(forge);
    try t.expectError(error.InvalidBlockHeader, kv.decodePage(forge, &out));
    forge[payload_start] = saved_tag;

    // Block-level forged errors: FP16 exponent > 31, BF16 delta overflow, bad padding, escape mismatch.
    var bad_fp16 = [_]u8{ 0x20, 32, 0, 0 };
    try t.expectError(error.InvalidBlockPayload, fp16.decodeBlock(&bad_fp16, 1, out[0..1]));
    var bad_bf16_delta = [_]u8{ 0x40, 255, 0x01, 0 };
    try t.expectError(error.InvalidBlockPayload, bf16.decodeBlock(&bad_bf16_delta, 1, out[0..1]));
    var bad_pad = [_]u8{ 0x40, 10, 0x80, 0 };
    try t.expectError(error.InvalidBlockPayload, bf16.decodeBlock(&bad_pad, 1, out[0..1]));
    var bad_esc = [_]u8{ 0x81, 1, 10, 11, 12, 0x00, 99, 0 };
    try t.expectError(error.InvalidBlockPayload, bf16.decodeBlock(&bad_esc, 1, out[0..1]));

    // Page size ceiling refusal.
    try t.expectError(error.PageTooLarge, kv.maxEncodedSize(kv.max_page_elems + 1));

    // Allocation failure hygiene.
    const allocScenario = struct {
        fn run(alloc: std.mem.Allocator, data: []const u16) !void {
            const e = try kv.encodePageAlloc(alloc, .bf16, data);
            defer alloc.free(e.bytes);
            const d = try kv.decodePageAlloc(alloc, e.bytes);
            defer alloc.free(d.elems);
        }
    }.run;
    try t.checkAllAllocationFailures(a, allocScenario, .{&input});
}
