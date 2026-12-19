const std = @import("std");
const kv = @import("root.zig");
const t = std.testing;
const H = kv.HEADER_BYTES;
const BH = kv.BUNDLE_HEADER_BYTES;
const BE = kv.BUNDLE_ENTRY_BYTES;
const tag_base: u64 = 0x51a9c3e701234567;
const bundle_tag: u64 = 0x9988776655443322;

const Rng = struct {
    state: u64,

    fn next(self: *Rng) u64 {
        var s = self.state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.state = s;
        return s;
    }

    fn uniform01(self: *Rng) f64 {
        return @as(f64, @floatFromInt(self.next() >> 11)) * (1.0 / 9007199254740992.0);
    }

    fn gaussian(self: *Rng) f64 {
        var sum: f64 = 0.0;
        for (0..12) |_| sum += self.uniform01();
        return sum - 6.0;
    }
};

fn f32ToBf16Bits(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

fn f32ToFp16Bits(x: f32) u16 {
    const f: f16 = @floatCast(x);
    return @bitCast(f);
}

fn fillGaussianPage(raw: []u8, dtype: kv.KvDtype, sigma: f64, seed: u64, mant_mask: u16, all_pos: bool) void {
    var rng: Rng = .{ .state = seed };
    for (0..raw.len / 2) |i| {
        var v = rng.gaussian() * sigma;
        if (all_pos and v < 0.0) v = -v;
        const f: f32 = @floatCast(v);
        var word = if (dtype == .bf16) f32ToBf16Bits(f) else f32ToFp16Bits(f);
        word &= mant_mask;
        std.mem.writeInt(u16, raw[2 * i ..][0..2], word, .little);
    }
}

fn checkRoundTrip(raw: []const u8, dtype: kv.KvDtype, tag: u64, encoded: []u8, decoded: []u8) !kv.EncodeReceipt {
    @memset(encoded, 0xa5);
    @memset(decoded, 0xcc);
    const receipt = try kv.encodePage(raw, dtype, tag, encoded);
    try t.expect(receipt.encoded_bytes <= try kv.maxEncodedSize(raw.len));
    const got = try kv.decodePage(encoded[0..receipt.encoded_bytes], dtype, tag, decoded);
    try t.expect(std.meta.eql(receipt, got));
    try t.expectEqualSlices(u8, raw, decoded[0..raw.len]);
    try t.expect(std.mem.allEqual(u8, decoded[raw.len..], 0xcc));
    try t.expect(std.mem.allEqual(u8, encoded[receipt.encoded_bytes..], 0xa5));
    return receipt;
}

fn expectPageRefused(encoded: []const u8, dtype: kv.KvDtype, tag: u64, out: []u8) !void {
    @memset(out, 0xcc);
    if (kv.decodePage(encoded, dtype, tag, out)) |_| return error.AcceptedCorruption else |_| {}
    try t.expect(std.mem.allEqual(u8, out, 0));
}

test "realistic zero-mean Gaussian BF16 KV pages compress beyond 1.35x despite alternating signs" {
    var raw: [kv.max_page_bytes]u8 = undefined;
    var encoded: [H + raw.len + 8]u8 = undefined;
    var decoded: [raw.len + 8]u8 = undefined;
    for ([_]f64{ 0.25, 1.0, 4.0 }, 0..) |sigma, idx| {
        fillGaussianPage(&raw, .bf16, sigma, 0x1001 + idx * 97, 0xffff, false);
        const receipt = try checkRoundTrip(&raw, .bf16, tag_base + idx, &encoded, &decoded);
        try t.expectEqual(kv.CodecMode.exp_plane_pack, receipt.mode);
        try t.expect(raw.len * 100 > receipt.encoded_bytes * 135);
        var again: [H + raw.len]u8 = undefined;
        const repeated = try kv.encodePage(&raw, .bf16, tag_base + idx, &again);
        try t.expectEqual(receipt.encoded_bytes, repeated.encoded_bytes);
        try t.expectEqualSlices(u8, encoded[0..receipt.encoded_bytes], again[0..repeated.encoded_bytes]);
    }
}

test "realistic zero-mean Gaussian FP16 KV pages compress cleanly and exceed 1.35x at BF16 precision" {
    var raw: [kv.max_page_bytes]u8 = undefined;
    var encoded: [H + raw.len + 8]u8 = undefined;
    var decoded: [raw.len + 8]u8 = undefined;
    fillGaussianPage(&raw, .fp16, 1.0, 0x2001, 0xffff, false);
    const full10 = try checkRoundTrip(&raw, .fp16, tag_base, &encoded, &decoded);
    try t.expectEqual(kv.CodecMode.exp_plane_pack, full10.mode);
    try t.expect(raw.len * 100 > full10.encoded_bytes * 115);

    fillGaussianPage(&raw, .fp16, 1.0, 0x2002, 0xfff8, false);
    const bf16_prec = try checkRoundTrip(&raw, .fp16, tag_base + 1, &encoded, &decoded);
    try t.expectEqual(kv.CodecMode.exp_plane_pack, bf16_prec.mode);
    try t.expect(raw.len * 100 > bf16_prec.encoded_bytes * 135);

    fillGaussianPage(&raw, .fp16, 1.0, 0x2003, 0xfffc, true);
    const pos_smooth = try checkRoundTrip(&raw, .fp16, tag_base + 2, &encoded, &decoded);
    try t.expectEqual(kv.CodecMode.exp_plane_pack, pos_smooth.mode);
    try t.expect(raw.len * 100 > pos_smooth.encoded_bytes * 135);
}

test "all 65536 BF16 and FP16 bit patterns survive exp_pack directly with zero bits lost" {
    var raw: [kv.max_page_bytes]u8 = undefined;
    var payload: [kv.max_page_bytes + 1024]u8 = undefined;
    var decoded: [kv.max_page_bytes]u8 = undefined;
    for ([_]kv.KvDtype{ .bf16, .fp16 }) |dtype| {
        for (0..2) |half| {
            for (0..raw.len / 2) |i| {
                const base_word: u16 = @intCast(half * 32768 + i);
                const word: u16 = if (i % 2 == 0) base_word else base_word ^ 0x8000;
                std.mem.writeInt(u16, raw[2 * i ..][0..2], word, .little);
            }
            const p = kv.exp_pack.plan(&raw, dtype);
            try t.expect(p.payload_len <= payload.len);
            try t.expect(kv.exp_pack.encode(&raw, dtype, &p, .{ .output = payload[0..p.payload_len] }));
            @memset(&decoded, 0xee);
            try kv.exp_pack.decode(payload[0..p.payload_len], dtype, &decoded);
            try t.expectEqualSlices(u8, &raw, &decoded);
            try t.expect(kv.exp_pack.encode(&decoded, dtype, &p, .{ .expected = payload[0..p.payload_len] }));
        }
    }
}

test "Fibonacci-skewed histograms clamp Huffman lengths to 12 bits with exact Kraft sum" {
    var raw: [kv.max_page_bytes]u8 = undefined;
    var encoded: [H + raw.len]u8 = undefined;
    var decoded: [raw.len]u8 = undefined;
    for ([_]kv.KvDtype{ .bf16, .fp16 }) |dtype| {
        var pos: usize = 0;
        var a: usize = 1;
        var b: usize = 1;
        var sym: u16 = 0;
        const limit: u16 = if (dtype == .bf16) 256 else 32;
        while (pos < raw.len / 2 and sym < limit) : (sym += 1) {
            const count = @min(a, raw.len / 2 - pos);
            for (0..count) |k| {
                const sign: u16 = @intCast((pos + k) & 1);
                const word: u16 = if (dtype == .bf16)
                    (sign << 15) | (sym << 7) | @as(u16, @truncate(k & 0x7f))
                else
                    (sign << 15) | ((sym & 0x1f) << 10) | @as(u16, @truncate(k & 0x3ff));
                std.mem.writeInt(u16, raw[2 * (pos + k) ..][0..2], word, .little);
            }
            pos += count;
            const next = a + b;
            a = b;
            b = next;
        }
        while (pos < raw.len / 2) : (pos += 1) {
            const word: u16 = if (dtype == .bf16) 0x3f80 | @as(u16, @truncate(pos & 0x7f)) else 0x3c00;
            std.mem.writeInt(u16, raw[2 * pos ..][0..2], word, .little);
        }
        const p = kv.exp_pack.plan(&raw, dtype);
        var kraft: u32 = 0;
        for (0..p.num_syms) |i| {
            try t.expect(p.lens[i] >= 1 and p.lens[i] <= kv.exp_pack.max_code_bits);
            kraft += @as(u32, 1) << @intCast(kv.exp_pack.max_code_bits - p.lens[i]);
        }
        try t.expectEqual(@as(u32, 4096), kraft);
        _ = try checkRoundTrip(&raw, dtype, tag_base, &encoded, &decoded);
    }
}

test "all sign modes mantissa shifts and single-exponent pages preserve exact bits" {
    var raw: [512]u8 = undefined;
    var payload: [1024]u8 = undefined;
    var decoded: [512]u8 = undefined;
    for ([_]kv.KvDtype{ .bf16, .fp16 }) |dtype| {
        const max_shift: usize = if (dtype == .bf16) 7 else 10;
        for (0..max_shift + 1) |shift| {
            for ([_]u8{ 0, 1, 2 }) |sign_kind| {
                for ([_]bool{ false, true }) |single_exp| {
                    const mask: u16 = if (shift == max_shift)
                        0
                    else
                        ((@as(u16, 1) << @intCast(max_shift)) - 1) & ~((@as(u16, 1) << @intCast(shift)) - 1);
                    for (0..raw.len / 2) |i| {
                        const sign: u16 = switch (sign_kind) {
                            0 => @intCast(i & 1),
                            1 => 0,
                            else => 1,
                        };
                        const exp: u16 = if (single_exp) 15 else @intCast(12 + (i % 5));
                        const mant: u16 = @as(u16, @intCast((i * 37 + 13) & 0x3ff)) & mask;
                        const word: u16 = if (dtype == .bf16)
                            (sign << 15) | (exp << 7) | (mant & 0x7f)
                        else
                            (sign << 15) | ((exp & 0x1f) << 10) | (mant & 0x3ff);
                        std.mem.writeInt(u16, raw[2 * i ..][0..2], word, .little);
                    }
                    const p = kv.exp_pack.plan(&raw, dtype);
                    try t.expect(kv.exp_pack.encode(&raw, dtype, &p, .{ .output = payload[0..p.payload_len] }));
                    @memset(&decoded, 0xdd);
                    try kv.exp_pack.decode(payload[0..p.payload_len], dtype, &decoded);
                    try t.expectEqualSlices(u8, &raw, &decoded);
                    try t.expect(kv.exp_pack.encode(&decoded, dtype, &p, .{ .expected = payload[0..p.payload_len] }));
                }
            }
        }
    }
}

test "every single bit flip in exp_plane_pack frames fails closed and zeroes output" {
    var raw: [128]u8 = undefined;
    var encoded: [H + raw.len]u8 = undefined;
    var decoded: [raw.len + 4]u8 = undefined;
    const cases = [_]struct { dtype: kv.KvDtype, mask: u16, all_pos: bool, seed: u64 }{
        .{ .dtype = .bf16, .mask = 0xffff, .all_pos = false, .seed = 0x301 },
        .{ .dtype = .bf16, .mask = 0xfffc, .all_pos = true, .seed = 0x302 },
        .{ .dtype = .fp16, .mask = 0xfff8, .all_pos = false, .seed = 0x303 },
    };
    for (cases) |c| {
        fillGaussianPage(&raw, c.dtype, 1.0, c.seed, c.mask, c.all_pos);
        const receipt = try kv.encodePage(&raw, c.dtype, tag_base, &encoded);
        try t.expectEqual(kv.CodecMode.exp_plane_pack, receipt.mode);
        for (0..receipt.encoded_bytes) |i| {
            for (0..8) |bit| {
                const bit_mask = @as(u8, 1) << @as(u3, @intCast(bit));
                encoded[i] ^= bit_mask;
                try expectPageRefused(encoded[0..receipt.encoded_bytes], c.dtype, tag_base, &decoded);
                encoded[i] ^= bit_mask;
            }
        }
    }
}

fn craftedExpFrame(dtype: kv.KvDtype, payload: []const u8, expected: kv.Error) !void {
    var wire: [H + 128]u8 = undefined;
    var out: [64]u8 = undefined;
    const header: kv.Header = .{
        .mode = .exp_plane_pack,
        .dtype = dtype,
        .raw_byte_len = out.len,
        .payload_byte_len = @intCast(payload.len),
        .raw_sha256 = @splat(0),
        .metadata_tag = tag_base,
    };
    try header.write(&wire);
    @memcpy(wire[H..][0..payload.len], payload);
    @memset(&out, 0xcc);
    try t.expectError(expected, kv.decodePage(wire[0 .. H + payload.len], dtype, tag_base, &out));
    try t.expect(std.mem.allEqual(u8, &out, 0));
}

test "adversarial exp_plane_pack tables flags padding and trailing bytes fail closed" {
    try craftedExpFrame(.bf16, &.{0}, error.TruncatedPayload);
    try craftedExpFrame(.bf16, &.{ 0x40, 0, 0 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x80, 0, 0 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x30, 0, 0 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x08, 0, 0 }, error.InvalidExpTable);
    try craftedExpFrame(.fp16, &.{ 0x0b, 0, 0 }, error.InvalidExpTable);
    try craftedExpFrame(.fp16, &.{ 0x00, 32, 0 }, error.InvalidExpTable);
    try craftedExpFrame(.fp16, &.{ 0x1a, 0, 32 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x17, 1, 10, 10, 0x11 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x17, 1, 12, 10, 0x11 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x17, 1, 10, 11, 0x10 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x17, 1, 10, 11, 0x1d }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x17, 2, 10, 11, 12, 0x21, 0x12 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x17, 1, 10, 11, 0x22 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x17, 2, 10, 11, 12, 0x11, 0x02 }, error.InvalidExpTable);
    try craftedExpFrame(.bf16, &.{ 0x17, 0, 0, 0 }, error.TrailingPayload);
    try craftedExpFrame(.bf16, &.{ 0x17, 1, 10, 11, 0x11, 0, 0, 0 }, error.TruncatedPayload);
    // 32 elements with 3 symbols (lens 1, 2, 2): 32 bits = 4 bytes, plus a non-zero pad on 1-bit tail.
    try craftedExpFrame(.bf16, &.{ 0x17, 2, 1, 2, 3, 0x21, 0x02, 0x80, 0, 0, 0, 0x01 }, error.NonCanonicalPayload);
}

test "version 1 raw and byte_plane_rle golden frames remain 100 percent backward compatible" {
    const raw: [64]u8 = @splat(0);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&raw, &digest, .{});

    var v1_rle: [H + 4]u8 = undefined;
    const rle_hdr: kv.Header = .{
        .mode = .byte_plane_rle,
        .dtype = .bf16,
        .raw_byte_len = raw.len,
        .payload_byte_len = 4,
        .raw_sha256 = digest,
        .metadata_tag = tag_base,
    };
    try rle_hdr.write(&v1_rle);
    v1_rle[H..].* = .{ 225, 0, 225, 0 };

    var decoded: [raw.len]u8 = @splat(0xcc);
    const got_rle = try kv.decodePage(&v1_rle, .bf16, tag_base, &decoded);
    try t.expectEqual(kv.CodecMode.byte_plane_rle, got_rle.mode);
    try t.expectEqualSlices(u8, &raw, &decoded);

    var v1_raw: [H + raw.len]u8 = undefined;
    const raw_hdr: kv.Header = .{
        .mode = .raw_passthrough,
        .dtype = .fp16,
        .raw_byte_len = raw.len,
        .payload_byte_len = raw.len,
        .raw_sha256 = digest,
        .metadata_tag = tag_base + 1,
    };
    try raw_hdr.write(&v1_raw);
    @memcpy(v1_raw[H..], &raw);
    @memset(&decoded, 0xcc);
    const got_raw = try kv.decodePage(&v1_raw, .fp16, tag_base + 1, &decoded);
    try t.expectEqual(kv.CodecMode.raw_passthrough, got_raw.mode);
    try t.expectEqualSlices(u8, &raw, &decoded);

    // Original single-exponent positive page: v1 RLE wire bytes still decode while v2 packs tighter.
    var ramp: [64]u8 = undefined;
    for (0..32) |i| {
        ramp[2 * i] = @intCast(i);
        ramp[2 * i + 1] = 0x3f;
    }
    var ramp_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&ramp, &ramp_digest, .{});
    var v1_ramp: [H + 35]u8 = undefined;
    const ramp_hdr: kv.Header = .{
        .mode = .byte_plane_rle,
        .dtype = .bf16,
        .raw_byte_len = ramp.len,
        .payload_byte_len = 35,
        .raw_sha256 = ramp_digest,
        .metadata_tag = tag_base + 2,
    };
    try ramp_hdr.write(&v1_ramp);
    v1_ramp[H .. H + 3].* = .{ 225, 0x3f, 31 };
    for (0..32) |i| v1_ramp[H + 3 + i] = @intCast(i);
    @memset(&decoded, 0xcc);
    const got_ramp_v1 = try kv.decodePage(&v1_ramp, .bf16, tag_base + 2, &decoded);
    try t.expectEqual(kv.CodecMode.byte_plane_rle, got_ramp_v1.mode);
    try t.expectEqualSlices(u8, &ramp, &decoded);
    var v2_ramp: [H + ramp.len]u8 = undefined;
    const got_ramp_v2 = try kv.encodePage(&ramp, .bf16, tag_base + 2, &v2_ramp);
    try t.expectEqual(kv.CodecMode.exp_plane_pack, got_ramp_v2.mode);
    try t.expectEqual(@as(usize, H + 31), got_ramp_v2.encoded_bytes);
}

test "multi-page bundle mixes all three codec modes and decodes pages in O(1) random order" {
    var p0: [4096]u8 = undefined;
    var p1: [4096]u8 = undefined;
    var p2: [4096]u8 = undefined;
    var p3: [4096]u8 = undefined;
    var p4: [2048]u8 = undefined;
    var p5: [2048]u8 = undefined;
    var rng: Rng = .{ .state = 0xfeedface1234 };
    for (&p0) |*b| b.* = @truncate(rng.next() >> 24);
    for (0..p1.len / 2) |i| {
        p1[2 * i] = @truncate(rng.next() >> 24);
        p1[2 * i + 1] = 0x3f;
    }
    fillGaussianPage(&p2, .bf16, 1.0, 0x5501, 0xffff, false);
    fillGaussianPage(&p3, .fp16, 1.0, 0x5502, 0xfff8, false);
    @memset(&p4, 0x3c);
    fillGaussianPage(&p5, .bf16, 0.5, 0x5503, 0xffff, false);

    const pages = [_]kv.PageInput{
        .{ .raw = &p0, .dtype = .bf16, .metadata_tag = tag_base + 0 },
        .{ .raw = &p1, .dtype = .bf16, .metadata_tag = tag_base + 1 },
        .{ .raw = &p2, .dtype = .bf16, .metadata_tag = tag_base + 2 },
        .{ .raw = &p3, .dtype = .fp16, .metadata_tag = tag_base + 3 },
        .{ .raw = &p4, .dtype = .fp16, .metadata_tag = tag_base + 4 },
        .{ .raw = &p5, .dtype = .bf16, .metadata_tag = tag_base + 5 },
    };
    const bound = try kv.maxBundleSize(&pages);
    const lens = [_]usize{ p0.len, p1.len, p2.len, p3.len, p4.len, p5.len };
    try t.expectEqual(bound, try kv.maxBundleSizeForLengths(&lens));

    var wire: [32768]u8 = @splat(0xa5);
    const receipt = try kv.encodeBundle(&pages, bundle_tag, wire[0 .. bound + 16]);
    try t.expectEqual(@as(u32, pages.len), receipt.page_count);
    try t.expectEqual(@as(u64, 20480), receipt.total_raw_bytes);
    try t.expect(receipt.mode_counts.raw_passthrough >= 1);
    try t.expect(receipt.mode_counts.byte_plane_rle >= 1);
    try t.expect(receipt.mode_counts.exp_plane_pack >= 1);
    try t.expect(std.mem.allEqual(u8, wire[receipt.encoded_bytes .. bound + 16], 0xa5));

    const verified = try kv.verifyBundle(wire[0..receipt.encoded_bytes], bundle_tag);
    try t.expect(std.meta.eql(receipt, verified));

    var out: [4096 + 8]u8 = undefined;
    for ([_]usize{ 5, 2, 0, 4, 1, 3 }) |idx| {
        @memset(&out, 0xcc);
        const page = pages[idx];
        const got = try kv.decodeBundlePage(
            wire[0..receipt.encoded_bytes],
            bundle_tag,
            idx,
            page.dtype,
            page.metadata_tag,
            &out,
        );
        try t.expectEqual(page.raw.len, got.raw_bytes);
        try t.expectEqualSlices(u8, page.raw, out[0..page.raw.len]);
        try t.expect(std.mem.allEqual(u8, out[page.raw.len..], 0xcc));
    }
}

test "bundle refuses single-bit corruption bad directory overlaps and wrong tags fail-closed" {
    var p0: [128]u8 = undefined;
    var p1: [128]u8 = undefined;
    fillGaussianPage(&p0, .bf16, 1.0, 0x7001, 0xffff, false);
    @memset(&p1, 0x3f);
    const pages = [_]kv.PageInput{
        .{ .raw = &p0, .dtype = .bf16, .metadata_tag = tag_base + 10 },
        .{ .raw = &p1, .dtype = .fp16, .metadata_tag = tag_base + 11 },
    };
    const bound = try kv.maxBundleSize(&pages);
    var wire: [1024]u8 = undefined;
    const receipt = try kv.encodeBundle(&pages, bundle_tag, wire[0..bound]);
    const valid = wire[0..receipt.encoded_bytes];

    for (0..valid.len) |i| {
        for (0..8) |bit| {
            const bit_mask = @as(u8, 1) << @as(u3, @intCast(bit));
            wire[i] ^= bit_mask;
            if (kv.verifyBundle(wire[0..receipt.encoded_bytes], bundle_tag)) |_| return error.AcceptedCorruption else |_| {}
            wire[i] ^= bit_mask;
        }
    }

    var out: [128]u8 = @splat(0xcc);
    try t.expectError(error.EmptyBundle, kv.maxBundleSize(&.{}));
    try t.expectError(error.OutputTooSmall, kv.encodeBundle(&pages, bundle_tag, wire[0 .. bound - 1]));
    try t.expectError(error.BundleTagMismatch, kv.verifyBundle(valid, bundle_tag + 1));
    try t.expectError(error.LengthMismatch, kv.verifyBundle(wire[0 .. receipt.encoded_bytes + 1], bundle_tag));
    try t.expectError(error.PageIndexOutOfRange, kv.decodeBundlePage(valid, bundle_tag, 2, .bf16, tag_base + 10, &out));
    try t.expect(std.mem.allEqual(u8, &out, 0));

    @memset(&out, 0xcc);
    try t.expectError(error.DtypeMismatch, kv.decodeBundlePage(valid, bundle_tag, 0, .fp16, tag_base + 10, &out));
    try t.expect(std.mem.allEqual(u8, &out, 0));

    @memset(&out, 0xcc);
    try t.expectError(error.MetadataMismatch, kv.decodeBundlePage(valid, bundle_tag, 0, .bf16, tag_base + 99, &out));
    try t.expect(std.mem.allEqual(u8, &out, 0));

    const snap = wire;
    try t.expectError(error.OverlappingBuffers, kv.decodeBundlePage(valid, bundle_tag, 0, .bf16, tag_base + 10, wire[0..128]));
    try t.expectEqualSlices(u8, &snap, &wire);

    const overlap_pages = [_]kv.PageInput{.{ .raw = wire[0..128], .dtype = .bf16, .metadata_tag = tag_base }};
    try t.expectError(error.OverlappingBuffers, kv.encodeBundle(&overlap_pages, bundle_tag, wire[0..bound]));
    try t.expectEqualSlices(u8, &snap, &wire);

    // Corrupt directory entry reserved field and verify random-access decode fails closed.
    wire[BH + 14] = 1;
    @memset(&out, 0xcc);
    try t.expectError(error.InvalidBundleDirectory, kv.decodeBundlePage(valid, bundle_tag, 0, .bf16, tag_base + 10, &out));
    try t.expect(std.mem.allEqual(u8, &out, 0));
    wire[BH + 14] = 0;

    // Corrupt directory entry offset to point inside directory; verify decodeBundlePage refuses.
    const saved_off = wire[BH .. BH + 4].*;
    std.mem.writeInt(u32, wire[BH..][0..4], BH, .little);
    @memset(&out, 0xcc);
    try t.expectError(error.InvalidBundleDirectory, kv.decodeBundlePage(valid, bundle_tag, 0, .bf16, tag_base + 10, &out));
    try t.expect(std.mem.allEqual(u8, &out, 0));
    wire[BH .. BH + 4].* = saved_off;

    // Corrupt directory mode mismatch relative to embedded frame header.
    const orig_mode = wire[BH + 12];
    wire[BH + 12] = if (orig_mode == 0) 1 else 0;
    @memset(&out, 0xcc);
    try t.expectError(error.InvalidBundleDirectory, kv.decodeBundlePage(valid, bundle_tag, 0, .bf16, tag_base + 10, &out));
    try t.expect(std.mem.allEqual(u8, &out, 0));
    wire[BH + 12] = orig_mode;
    try t.expectEqual(@as(usize, BH + 2 * BE), (try kv.readBundleEntry(valid, 0)).frame_offset);
}

test "deterministic fuzz corpus exercises all modes and bundle sizes without allocation" {
    var raw_storage: [4][2048]u8 = undefined;
    var bundle_buf: [16384]u8 = undefined;
    var decoded: [2048]u8 = undefined;
    var rng: Rng = .{ .state = 0xabcdef987654321 };
    for (0..64) |iter| {
        const n_pages = 1 + (iter % 4);
        var inputs: [4]kv.PageInput = undefined;
        for (0..n_pages) |p| {
            const len = 2 * (1 + (@as(usize, @truncate(rng.next())) % 1024));
            const dtype: kv.KvDtype = if ((iter + p) % 2 == 0) .bf16 else .fp16;
            switch ((iter + p) % 3) {
                0 => fillGaussianPage(raw_storage[p][0..len], dtype, 1.0, 1 + iter * 17 + p, 0xffff, false),
                1 => {
                    for (raw_storage[p][0..len]) |*b| b.* = @truncate(rng.next() >> 24);
                },
                else => {
                    @memset(raw_storage[p][0..len], @truncate(iter + p));
                },
            }
            inputs[p] = .{ .raw = raw_storage[p][0..len], .dtype = dtype, .metadata_tag = tag_base + iter * 8 + p };
        }
        const bound = try kv.maxBundleSize(inputs[0..n_pages]);
        const receipt = try kv.encodeBundle(inputs[0..n_pages], bundle_tag ^ iter, bundle_buf[0..bound]);
        const verified = try kv.verifyBundle(bundle_buf[0..receipt.encoded_bytes], bundle_tag ^ iter);
        try t.expect(std.meta.eql(receipt, verified));
        for (0..n_pages) |p| {
            _ = try kv.decodeBundlePage(
                bundle_buf[0..receipt.encoded_bytes],
                bundle_tag ^ iter,
                p,
                inputs[p].dtype,
                inputs[p].metadata_tag,
                decoded[0..inputs[p].raw.len],
            );
            try t.expectEqualSlices(u8, inputs[p].raw, decoded[0..inputs[p].raw.len]);
        }
    }
}

fn bundleAllocationSweep(allocator: std.mem.Allocator) !void {
    const p0 = try allocator.alloc(u8, 1024);
    defer allocator.free(p0);
    const p1 = try allocator.alloc(u8, 1024);
    defer allocator.free(p1);
    fillGaussianPage(p0, .bf16, 1.0, 0x9001, 0xffff, false);
    fillGaussianPage(p1, .fp16, 1.0, 0x9002, 0xfff8, false);
    const pages = [_]kv.PageInput{
        .{ .raw = p0, .dtype = .bf16, .metadata_tag = tag_base },
        .{ .raw = p1, .dtype = .fp16, .metadata_tag = tag_base + 1 },
    };
    const wire = try allocator.alloc(u8, try kv.maxBundleSize(&pages));
    defer allocator.free(wire);
    const out = try allocator.alloc(u8, 1024);
    defer allocator.free(out);
    const receipt = try kv.encodeBundle(&pages, bundle_tag, wire);
    _ = try kv.verifyBundle(wire[0..receipt.encoded_bytes], bundle_tag);
    _ = try kv.decodeBundlePage(wire[0..receipt.encoded_bytes], bundle_tag, 1, .fp16, tag_base + 1, out);
    try t.expectEqualSlices(u8, p1, out);
}

test "bundle and exp_plane_pack unwind cleanly on caller OOM and never allocate internally" {
    try t.checkAllAllocationFailures(t.allocator, bundleAllocationSweep, .{});
}
