const std = @import("std");
const kv = @import("root.zig");
const t = std.testing;
const tag: u64 = 0x0123456789abcdef;
const H = kv.HEADER_BYTES;

fn randomBytes(bytes: []u8, seed: u64) void {
    var state = seed;
    for (bytes) |*byte| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        byte.* = @truncate(state >> 24);
    }
}

fn correlated(bytes: []u8, dtype: kv.KvDtype) void {
    randomBytes(bytes, 0xdecafbad12345678);
    const exponents: [4]u8 = if (dtype == .bf16) .{ 0x3c, 0x3d, 0xbc, 0xbd } else .{ 0x30, 0x34, 0xb0, 0xb4 };
    for (0..bytes.len / 2) |i| bytes[2 * i + 1] = exponents[(i / 128) % 4];
}

fn roundTrip(raw: []const u8, dtype: kv.KvDtype, encoded: []u8, decoded: []u8) !kv.EncodeReceipt {
    @memset(encoded, 0xa5);
    @memset(decoded, 0xcc);
    const receipt = try kv.encodePage(raw, dtype, tag, encoded);
    try t.expect(receipt.encoded_bytes <= try kv.maxEncodedSize(raw.len));
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw, &digest, .{});
    try t.expectEqualSlices(u8, &digest, &receipt.raw_sha256);
    const got = try kv.decodePage(encoded[0..receipt.encoded_bytes], dtype, tag, decoded);
    try t.expect(std.meta.eql(receipt, got));
    try t.expectEqualSlices(u8, raw, decoded[0..raw.len]);
    try t.expect(std.mem.allEqual(u8, decoded[raw.len..], 0xcc));
    try t.expect(std.mem.allEqual(u8, encoded[receipt.encoded_bytes..], 0xa5));
    return receipt;
}

fn refused(encoded: []const u8, dtype: kv.KvDtype, expected_tag: u64, out: []u8) !void {
    @memset(out, 0xcc);
    if (kv.decodePage(encoded, dtype, expected_tag, out)) |_| {
        return error.AcceptedCorruption;
    } else |_| {}
    try t.expect(std.mem.allEqual(u8, out, 0));
}

fn expectRefusal(expected: kv.Error, encoded: []const u8, out: []u8) !void {
    @memset(out, 0xcc);
    try t.expectError(expected, kv.decodePage(encoded, .bf16, tag, out));
    try t.expect(std.mem.allEqual(u8, out, 0));
}

test "correlated BF16 and FP16 pages compress beyond 1.3 including the header" {
    var raw: [kv.max_page_bytes]u8 = undefined;
    var encoded: [H + raw.len + 8]u8 = undefined;
    var decoded: [raw.len + 8]u8 = undefined;
    for ([_]kv.KvDtype{ .bf16, .fp16 }) |dtype| {
        correlated(&raw, dtype);
        const receipt = try roundTrip(&raw, dtype, &encoded, &decoded);
        try t.expectEqual(kv.CodecMode.byte_plane_rle, receipt.mode);
        try t.expectEqual(@as(usize, 33591), receipt.encoded_bytes);
        try t.expect(raw.len * 10 > receipt.encoded_bytes * 13);
        var again: [H + raw.len]u8 = undefined;
        const repeated = try kv.encodePage(&raw, dtype, tag, &again);
        try t.expectEqual(receipt.encoded_bytes, repeated.encoded_bytes);
        try t.expectEqualSlices(u8, encoded[0..receipt.encoded_bytes], again[0..repeated.encoded_bytes]);
    }
}

test "random incompressible pages use exact bounded raw fallback" {
    var raw: [kv.max_page_bytes]u8 = undefined;
    var encoded: [H + raw.len]u8 = undefined;
    var decoded: [raw.len]u8 = undefined;
    for ([_]u64{ 1, 0x123456789abcdef, 0xfedcba987654321 }) |seed| {
        randomBytes(&raw, seed);
        for ([_]kv.KvDtype{ .bf16, .fp16 }) |dtype| {
            const receipt = try roundTrip(&raw, dtype, &encoded, &decoded);
            try t.expectEqual(kv.CodecMode.raw_passthrough, receipt.mode);
            try t.expectEqual(H + raw.len, receipt.encoded_bytes);
            try t.expectEqualSlices(u8, &raw, encoded[H..]);
        }
    }
}

test "all 65536 bit patterns including NaNs subnormals infinities and signed zero survive" {
    var raw: [kv.max_page_bytes]u8 = undefined;
    var encoded: [H + raw.len]u8 = undefined;
    var decoded: [raw.len]u8 = undefined;
    for (0..2) |half| {
        for (0..raw.len / 2) |i| {
            const word: u16 = @intCast(half * 32768 + i);
            raw[2 * i] = @truncate(word);
            raw[2 * i + 1] = @truncate(word >> 8);
        }
        for ([_]kv.KvDtype{ .bf16, .fp16 }) |dtype| _ = try roundTrip(&raw, dtype, &encoded, &decoded);
    }
}

test "page and PackBits boundaries preserve exact bytes and buffer guards" {
    var raw: [kv.max_page_bytes]u8 = undefined;
    var encoded: [H + raw.len + 8]u8 = undefined;
    var decoded: [raw.len + 8]u8 = undefined;
    for ([_]usize{ 2, 4, 6, 254, 256, 258, 510, 512, 514, 1024, 65536 }) |len| {
        for ([_]kv.KvDtype{ .bf16, .fp16 }) |dtype| {
            @memset(raw[0..len], 0xff);
            _ = try roundTrip(raw[0..len], dtype, &encoded, &decoded);
            randomBytes(raw[0..len], 0x456789);
            _ = try roundTrip(raw[0..len], dtype, &encoded, &decoded);
        }
    }
    const equal_payload = [_]u8{ 1, 0x3f, 2, 0x3f, 3, 0x3f };
    const equal = try roundTrip(&equal_payload, .bf16, &encoded, &decoded);
    try t.expectEqual(kv.CodecMode.raw_passthrough, equal.mode);
}

test "encoder validates lengths capacity overflow and rejects overlapping buffers" {
    var raw: [kv.max_page_bytes + 2]u8 = @splat(0);
    var encoded: [H + raw.len]u8 = @splat(0xa5);
    try t.expectError(error.InvalidRawLength, kv.encodePage(raw[0..0], .bf16, tag, &encoded));
    try t.expectError(error.InvalidRawLength, kv.encodePage(raw[0..3], .bf16, tag, &encoded));
    try t.expectError(error.PageTooLarge, kv.encodePage(&raw, .bf16, tag, &encoded));
    try t.expectError(error.OutputTooSmall, kv.encodePage(raw[0..2], .bf16, tag, encoded[0 .. H + 1]));
    try t.expect(std.mem.allEqual(u8, &encoded, 0xa5));
    try t.expectError(error.OverlappingBuffers, kv.encodePage(encoded[0..2], .bf16, tag, &encoded));
    try t.expect(std.mem.allEqual(u8, &encoded, 0xa5));
    try t.expectEqual(H, try kv.maxEncodedSize(0));
    try t.expectEqual(std.math.maxInt(usize), try kv.maxEncodedSize(std.math.maxInt(usize) - H));
    try t.expectError(error.SizeOverflow, kv.maxEncodedSize(std.math.maxInt(usize) - H + 1));
    try t.expectError(error.SizeOverflow, kv.maxEncodedSize(std.math.maxInt(usize)));
}

test "wire header has the documented fixed little endian bytes and raw digest" {
    const raw = [_]u8{ 0x00, 0x3f };
    var encoded: [H + 2]u8 = undefined;
    _ = try kv.encodePage(&raw, .fp16, tag, &encoded);
    const prefix = [_]u8{ 'T', 'F', 'K', 'V', 1, 0, 0, 1, 2, 0, 0, 0, 2, 0, 0, 0 };
    try t.expectEqualSlices(u8, &prefix, encoded[0..16]);
    const digest = std.fmt.hexToBytes;
    var expected: [32]u8 = undefined;
    _ = try digest(&expected, "0cd65a74756f9fd49c3a50100f647a91d9446331e7cc93bc83c0b9ca7e9856ab");
    try t.expectEqualSlices(u8, &expected, encoded[16..48]);
    try t.expectEqualSlices(u8, &.{ 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01 }, encoded[48..56]);
    try t.expectEqual(@as(usize, H), @sizeOf(kv.Header));
    try t.expectEqual(tag, (try kv.Header.read(&encoded)).metadata_tag);
}

test "every single bit in raw and compressed frames fails closed and clears output" {
    var raw: [64]u8 = undefined;
    var encoded: [H + raw.len]u8 = undefined;
    var decoded: [raw.len + 8]u8 = undefined;
    var mutations: usize = 0;
    for ([_]kv.KvDtype{ .bf16, .fp16 }) |dtype| {
        for ([_]bool{ false, true }) |compress| {
            if (compress) @memset(&raw, 0x3f) else randomBytes(&raw, 0x987654321);
            const receipt = try kv.encodePage(&raw, dtype, tag, &encoded);
            try t.expectEqual(compress, receipt.mode == .byte_plane_rle);
            for (0..receipt.encoded_bytes) |i| {
                for (0..8) |bit| {
                    const mask = @as(u8, 1) << @as(u3, @intCast(bit));
                    encoded[i] ^= mask;
                    try refused(encoded[0..receipt.encoded_bytes], dtype, tag, &decoded);
                    encoded[i] ^= mask;
                    mutations += 1;
                }
            }
        }
    }
    try t.expectEqual(@as(usize, 2880), mutations);
}

test "truncation at every offset and appended bytes fail in both modes" {
    var raw: [64]u8 = undefined;
    var encoded: [H + raw.len + 1]u8 = undefined;
    var decoded: [raw.len]u8 = undefined;
    for ([_]bool{ false, true }) |compress| {
        if (compress) @memset(&raw, 0) else randomBytes(&raw, 0x789abc);
        const receipt = try kv.encodePage(&raw, .bf16, tag, &encoded);
        for (0..receipt.encoded_bytes) |len| try refused(encoded[0..len], .bf16, tag, &decoded);
        encoded[receipt.encoded_bytes] = 0;
        try expectRefusal(error.LengthMismatch, encoded[0 .. receipt.encoded_bytes + 1], &decoded);
    }
}

test "a single token bit that preserves raw bytes still fails wire integrity" {
    var raw: [64]u8 = @splat(0);
    for (0..raw.len / 2) |i| raw[2 * i + 1] = 0x3f;
    raw[1] = 0x30;
    raw[3] = 0xff;
    raw[5] = 0xff;
    var encoded: [H + raw.len]u8 = undefined;
    var decoded: [raw.len]u8 = undefined;
    const receipt = try roundTrip(&raw, .bf16, &encoded, &decoded);
    try t.expectEqual(kv.CodecMode.byte_plane_rle, receipt.mode);
    try t.expectEqual(@as(u8, 2), encoded[H]);
    encoded[H] ^= 2;
    try expectRefusal(error.NonCanonicalPayload, encoded[0..receipt.encoded_bytes], &decoded);
}

test "compressed golden stream and unaligned buffers use the published wire format" {
    var raw: [64]u8 = @splat(0);
    for (0..raw.len / 2) |i| {
        raw[2 * i] = @intCast(i | ((i & 1) << 7));
        raw[2 * i + 1] = 0x3f;
    }
    var storage: [H + raw.len + 2]u8 = @splat(0xa5);
    var destination: [raw.len + 2]u8 = @splat(0xcc);
    const out = storage[1 .. storage.len - 1];
    const receipt = try kv.encodePage(&raw, .bf16, tag, out);
    try t.expectEqual(kv.CodecMode.byte_plane_rle, receipt.mode);
    try t.expectEqual(@as(usize, H + 35), receipt.encoded_bytes);
    try t.expectEqualSlices(u8, &.{ 225, 0x3f, 31 }, out[H .. H + 3]);
    for (0..32) |i| try t.expectEqual(@as(u8, @intCast(i | ((i & 1) << 7))), out[H + 3 + i]);
    _ = try kv.decodePage(out[0..receipt.encoded_bytes], .bf16, tag, destination[1 .. destination.len - 1]);
    try t.expectEqualSlices(u8, &raw, destination[1 .. destination.len - 1]);
    try t.expectEqual(@as(u8, 0xa5), storage[0]);
    try t.expectEqual(@as(u8, 0xa5), storage[storage.len - 1]);
    try t.expectEqual(@as(u8, 0xcc), destination[0]);
    try t.expectEqual(@as(u8, 0xcc), destination[destination.len - 1]);
}

test "deterministic mixed literal and repeat corpus preserves bytes at varied lengths" {
    var raw: [4096]u8 = undefined;
    var encoded: [H + raw.len]u8 = undefined;
    var decoded: [raw.len]u8 = undefined;
    for (0..256) |sample| {
        const len = 2 * (1 + (sample * 97) % (raw.len / 2));
        randomBytes(raw[0..len], 1 + sample);
        for (0..len / 2) |i| {
            if ((i / 3) % 4 == 0) raw[2 * i] = 0xff;
            if ((i / 129) % 3 != 0) raw[2 * i + 1] = 0x3f;
        }
        _ = try roundTrip(raw[0..len], if (sample % 2 == 0) .bf16 else .fp16, &encoded, &decoded);
    }
}

test "wrong page dtype digest and insufficient destination are refused" {
    const raw: [64]u8 = @splat(0x3f);
    var encoded: [H + raw.len]u8 = undefined;
    var decoded: [raw.len]u8 = undefined;
    const receipt = try kv.encodePage(&raw, .bf16, tag, &encoded);
    const wire = encoded[0..receipt.encoded_bytes];
    try refused(wire, .fp16, tag, &decoded);
    try refused(wire, .bf16, tag + 1, &decoded);
    try expectRefusal(error.OutputTooSmall, wire, decoded[0 .. raw.len - 1]);
    try expectRefusal(error.OutputTooSmall, wire, decoded[0..0]);
    encoded[16] ^= 1;
    try expectRefusal(error.ChecksumMismatch, wire, &decoded);
    encoded[16] ^= 1;
    encoded[H + 1] ^= 1;
    try expectRefusal(error.ChecksumMismatch, wire, &decoded);
    encoded[H + 1] ^= 1;
    const before = encoded;
    try t.expectError(error.OverlappingBuffers, kv.decodePage(wire, .bf16, tag, encoded[0..raw.len]));
    try t.expectEqualSlices(u8, &before, &encoded);
}

fn crafted(payload: []const u8, expected: kv.Error) !void {
    var wire: [H + 128]u8 = undefined;
    var out: [64]u8 = undefined;
    const header: kv.Header = .{
        .mode = .byte_plane_rle,
        .dtype = .bf16,
        .raw_byte_len = out.len,
        .payload_byte_len = @intCast(payload.len),
        .raw_sha256 = @splat(0),
        .metadata_tag = tag,
    };
    try header.write(&wire);
    @memcpy(wire[H..][0..payload.len], payload);
    try expectRefusal(expected, wire[0 .. H + payload.len], &out);
}

test "malformed RLE literals repeats plane boundaries and trailing garbage are rejected" {
    try crafted(&.{128}, error.InvalidRun);
    try crafted(&.{225}, error.TruncatedPayload);
    try crafted(&.{ 225, 0x3f }, error.TruncatedPayload);
    try crafted(&.{ 224, 0x3f }, error.InvalidRun);
    try crafted(&.{ 32, 0x3f }, error.InvalidRun);
    try crafted(&.{ 31, 0x3f }, error.TruncatedPayload);
    try crafted(&.{ 226, 0x3f, 255, 0x3f }, error.InvalidRun);
    try crafted(&.{ 225, 0x3f, 225, 0, 0 }, error.TrailingPayload);
}

test "invalid header lengths enums version and magic are rejected without writes escaping output" {
    const raw: [64]u8 = @splat(0);
    var wire: [H + raw.len]u8 = undefined;
    var out: [raw.len]u8 = undefined;
    const receipt = try kv.encodePage(&raw, .bf16, tag, &wire);
    const original = wire;
    const cases = [_]struct { offset: usize, value: u32, expected: kv.Error }{
        .{ .offset = 8, .value = 0, .expected = error.InvalidRawLength },
        .{ .offset = 8, .value = 63, .expected = error.InvalidRawLength },
        .{ .offset = 8, .value = 65538, .expected = error.PageTooLarge },
        .{ .offset = 8, .value = 0xfffffffe, .expected = error.PageTooLarge },
        .{ .offset = 12, .value = 0, .expected = error.InvalidPayloadLength },
        .{ .offset = 12, .value = 64, .expected = error.InvalidPayloadLength },
        .{ .offset = 12, .value = 0xffffffff, .expected = error.InvalidPayloadLength },
    };
    for (cases) |case| {
        wire = original;
        std.mem.writeInt(u32, wire[case.offset..][0..4], case.value, .little);
        try expectRefusal(case.expected, wire[0..receipt.encoded_bytes], &out);
    }
    wire = original;
    wire[6] = 3;
    try expectRefusal(error.InvalidMode, wire[0..receipt.encoded_bytes], &out);
    wire = original;
    wire[7] = 2;
    try expectRefusal(error.InvalidDtype, wire[0..receipt.encoded_bytes], &out);
    wire = original;
    wire[4] = 2;
    try expectRefusal(error.UnsupportedVersion, wire[0..receipt.encoded_bytes], &out);
    wire = original;
    wire[0] = 0;
    try expectRefusal(error.InvalidMagic, wire[0..receipt.encoded_bytes], &out);
}

fn allocationSweep(allocator: std.mem.Allocator) !void {
    const raw = try allocator.alloc(u8, 1024);
    defer allocator.free(raw);
    const encoded = try allocator.alloc(u8, try kv.maxEncodedSize(raw.len));
    defer allocator.free(encoded);
    const decoded = try allocator.alloc(u8, raw.len);
    defer allocator.free(decoded);
    for ([_]kv.KvDtype{ .bf16, .fp16 }) |dtype| {
        correlated(raw, dtype);
        _ = try roundTrip(raw, dtype, encoded, decoded);
        randomBytes(raw, 0xfeedface);
        _ = try roundTrip(raw, dtype, encoded, decoded);
    }
}

test "caller buffer allocation failures unwind while codec uses no allocator" {
    try t.checkAllAllocationFailures(t.allocator, allocationSweep, .{});
}
