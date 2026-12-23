//! Seeded properties of the lossless KV codec: bit-exact page and bundle round trips and tamper refusal.
const std = @import("std");
const prop = @import("root.zig");
const kv = @import("kv_compress_lossless");
const t = std.testing;
const Sha256 = std.crypto.hash.sha2.Sha256;

const Pattern = enum { zeros, constant, monotonic, exp_skew, edges, random, period };

const lengths = [_]usize{ 2, 4, 6, 10, 126, 130, 254, 256, 4094, 4096, 4098, 8192, 16_384, kv.max_page_bytes };

// Half the draws take a listed small, odd-element or page-aligned size; the rest are uniform even sizes to 8 KiB.
fn pickLength(rng: *prop.Rng, cap: usize) usize {
    const listed = rng.boolChance(1, 2);
    const len = if (listed) lengths[rng.range(usize, 0, lengths.len - 1)] else 2 * rng.range(usize, 1, @min(cap, 8192) / 2);
    return @min(len, cap);
}

fn fillPage(rng: *prop.Rng, dtype: kv.KvDtype, pattern: Pattern, page: []u8) void {
    const words = page.len / 2;
    const base: u16 = @truncate(rng.nextU64());
    for (0..words) |i| {
        const w: u16 = switch (pattern) {
            .zeros => 0,
            .constant => base,
            .monotonic => base +% @as(u16, @truncate(i)),
            // High-exponent skew as BF16 and FP8-like KV pages carry it: few exponents, noisy mantissas.
            .exp_skew => switch (dtype) {
                .bf16 => (@as(u16, rng.range(u8, 0, 1)) << 15) | (@as(u16, rng.range(u8, 0x7c, 0x7f)) << 7) |
                    rng.range(u16, 0, 0x7f),
                .fp16 => (@as(u16, rng.range(u8, 0, 1)) << 15) | (@as(u16, rng.range(u8, 0x0e, 0x10)) << 10) |
                    rng.range(u16, 0, 0x3ff),
            },
            .edges => switch (dtype) {
                .bf16 => prop.genBf16Bits(rng),
                .fp16 => fp16_edges[rng.range(usize, 0, fp16_edges.len - 1)] ^ @as(u16, rng.range(u8, 0, 1)),
            },
            .random => @truncate(rng.nextU64()),
            .period => @truncate(i % 3 *% 0x3c01),
        };
        std.mem.writeInt(u16, page[2 * i ..][0..2], w, .little);
    }
}

const fp16_edges = [_]u16{ 0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0x0001, 0x03ff, 0x0400, 0x7bff, 0x3c00 };

fn randomPage(rng: *prop.Rng, buf: []u8, cap: usize) struct { []u8, kv.KvDtype } {
    const dtype: kv.KvDtype = if (rng.boolChance(1, 2)) .bf16 else .fp16;
    const page = buf[0..pickLength(rng, cap)];
    fillPage(rng, dtype, std.enums.fromInt(Pattern, rng.range(u8, 0, 6)).?, page);
    return .{ page, dtype };
}

var raw_buf: [kv.max_page_bytes]u8 = undefined;
var enc_buf: [kv.HEADER_BYTES + kv.max_page_bytes]u8 = undefined;
var enc_again: [kv.HEADER_BYTES + kv.max_page_bytes]u8 = undefined;
var dec_buf: [kv.max_page_bytes + 16]u8 = undefined;

const PageRoundTrip = struct {
    modes: *[3]usize,
    dtypes: *[2]usize,

    pub fn run(self: PageRoundTrip, rng: *prop.Rng, _: usize) !void {
        const page, const dtype = randomPage(rng, &raw_buf, kv.max_page_bytes);
        const tag = rng.nextU64();
        const enc = try kv.encodePage(page, dtype, tag, &enc_buf);
        try t.expect(enc.encoded_bytes <= try kv.maxEncodedSize(page.len));
        try t.expectEqual(page.len, enc.raw_bytes);
        var digest: [32]u8 = undefined;
        Sha256.hash(page, &digest, .{});
        try t.expectEqualSlices(u8, &digest, &enc.raw_sha256);
        const again = try kv.encodePage(page, dtype, tag, &enc_again);
        try t.expectEqual(enc, again);
        try t.expectEqualSlices(u8, enc_buf[0..enc.encoded_bytes], enc_again[0..again.encoded_bytes]);
        @memset(&dec_buf, 0xa5);
        const dec = try kv.decodePage(enc_buf[0..enc.encoded_bytes], dtype, tag, &dec_buf);
        try t.expectEqual(enc, dec);
        try t.expectEqualSlices(u8, page, dec_buf[0..page.len]);
        for (dec_buf[page.len..]) |b| try t.expectEqual(@as(u8, 0xa5), b);
        const other: kv.KvDtype = if (dtype == .bf16) .fp16 else .bf16;
        try t.expectError(error.DtypeMismatch, kv.decodePage(enc_buf[0..enc.encoded_bytes], other, tag, &dec_buf));
        try t.expectError(error.MetadataMismatch, kv.decodePage(enc_buf[0..enc.encoded_bytes], dtype, ~tag, &dec_buf));
        try t.expectError(error.InvalidRawLength, kv.encodePage(raw_buf[0 .. page.len - 1], dtype, tag, &enc_again));
        self.modes[@backingInt(enc.mode)] += 1;
        self.dtypes[@backingInt(dtype)] += 1;
    }
};

test "prop kv: 160 seeded pages round-trip with 0 bit diff and matching receipts over every dtype and mode" {
    var modes: [3]usize = @splat(0);
    var dtypes: [2]usize = @splat(0);
    try prop.check(.{ .cases = 160 }, PageRoundTrip{ .modes = &modes, .dtypes = &dtypes });
    for (modes) |n| try t.expect(n > 0);
    for (dtypes) |n| try t.expect(n > 0);
}

const max_pages = 6;
const flips_per_bundle = 8;
const bundle_page_cap = 2048;
var bundle_raw: [max_pages][bundle_page_cap]u8 = undefined;
var bundle_buf: [kv.BUNDLE_HEADER_BYTES + max_pages * (kv.BUNDLE_ENTRY_BYTES + kv.HEADER_BYTES + bundle_page_cap)]u8 = undefined;
var page_out: [bundle_page_cap]u8 = undefined;

const BundleTamper = struct {
    flips: *usize,

    pub fn run(self: BundleTamper, rng: *prop.Rng, _: usize) !void {
        var pages: [max_pages]kv.PageInput = undefined;
        const n = rng.range(usize, 1, max_pages);
        const tag_base = rng.nextU64();
        for (pages[0..n], 0..) |*p, i| {
            const page, const dtype = randomPage(rng, &bundle_raw[i], bundle_page_cap);
            p.* = .{ .raw = page, .dtype = dtype, .metadata_tag = tag_base +% i };
        }
        const bundle_tag = rng.nextU64();
        const receipt = try kv.encodeBundle(pages[0..n], bundle_tag, &bundle_buf);
        const wire = bundle_buf[0..receipt.encoded_bytes];
        try t.expectEqual(receipt, try kv.verifyBundle(wire, bundle_tag));
        for (pages[0..n], 0..) |p, i| {
            const dec = try kv.decodeBundlePage(wire, bundle_tag, i, p.dtype, p.metadata_tag, &page_out);
            try t.expectEqualSlices(u8, p.raw, page_out[0..dec.raw_bytes]);
        }
        const dir_end = kv.BUNDLE_HEADER_BYTES + n * kv.BUNDLE_ENTRY_BYTES;
        for (0..flips_per_bundle) |k| {
            const bit = switch (k) {
                0 => rng.range(usize, 0, kv.BUNDLE_HEADER_BYTES * 8 - 1),
                1 => rng.range(usize, kv.BUNDLE_HEADER_BYTES * 8, dir_end * 8 - 1),
                else => rng.range(usize, 0, wire.len * 8 - 1),
            };
            wire[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
            defer wire[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
            self.flips.* += 1;
            if (kv.verifyBundle(wire, bundle_tag)) |_| return error.TamperAccepted else |_| {}
            for (pages[0..n], 0..) |p, i| try tamperedPage(wire, bundle_tag, bit / 8, p, i);
        }
        try t.expectEqual(receipt, try kv.verifyBundle(wire, bundle_tag));
    }
};

// A flip inside page i's directory entry or frame must refuse page i; elsewhere, success must stay bit-exact.
fn tamperedPage(wire: []const u8, bundle_tag: u64, byte: usize, p: kv.PageInput, i: usize) !void {
    const entry_lo = kv.BUNDLE_HEADER_BYTES + i * kv.BUNDLE_ENTRY_BYTES;
    var own = byte >= entry_lo and byte < entry_lo + kv.BUNDLE_ENTRY_BYTES;
    const offset = std.mem.readInt(u32, wire[entry_lo..][0..4], .little);
    const frame_len = std.mem.readInt(u32, wire[entry_lo + 4 ..][0..4], .little);
    if (!own and byte >= offset and byte - offset < frame_len) own = true;
    @memset(&page_out, 0x5a);
    if (kv.decodeBundlePage(wire, bundle_tag, i, p.dtype, p.metadata_tag, &page_out)) |dec| {
        if (own) return error.TamperedPageDecoded;
        try t.expectEqualSlices(u8, p.raw, page_out[0..dec.raw_bytes]);
    } else |_| {
        for (page_out) |b| try t.expectEqual(@as(u8, 0), b);
    }
}

test "prop kv: 64 seeded 1..6 page bundles round-trip and refuse every single-bit tamper" {
    var flips: usize = 0;
    try prop.check(.{ .cases = 64 }, BundleTamper{ .flips = &flips });
    try t.expectEqual(@as(usize, 64 * flips_per_bundle), flips);
}

// Negative control: a round trip that corrupts one byte after any 0xa5 input byte, layered on the real codec.
const PlantedCorrupt = struct {
    real_failures: *usize,

    pub fn fails(self: PlantedCorrupt, raw: []const u8) bool {
        var enc: [kv.HEADER_BYTES + 256]u8 = undefined;
        var out: [256]u8 = undefined;
        if (raw.len > out.len) return false;
        const r = kv.encodePage(raw, .bf16, 7, &enc) catch return false;
        const d = kv.decodePage(enc[0..r.encoded_bytes], .bf16, 7, &out) catch {
            self.real_failures.* += 1;
            return true;
        };
        if (!std.mem.eql(u8, raw, out[0..d.raw_bytes])) self.real_failures.* += 1;
        if (std.mem.findScalar(u8, raw, 0xa5)) |at| out[at] ^= 0x01;
        return !std.mem.eql(u8, raw, out[0..d.raw_bytes]);
    }
};

test "prop kv: shrinkSlice reduces a planted one-byte corruption to the same 2-byte page every run" {
    var rng = prop.Rng.init(prop.caseSeed((prop.Config{}).seed, 0));
    var input: [96]u8 = undefined;
    for (&input) |*b| b.* = rng.range(u8, 0, 0xa4);
    input[rng.range(usize, 0, input.len - 1)] = 0xa5;
    var real_failures: usize = 0;
    const pred: PlantedCorrupt = .{ .real_failures = &real_failures };
    try t.expect(pred.fails(&input));
    const first = try prop.shrinkSlice(u8, t.allocator, &input, pred);
    defer first.deinit(t.allocator);
    const second = try prop.shrinkSlice(u8, t.allocator, &input, pred);
    defer second.deinit(t.allocator);
    try t.expectEqual(@as(usize, 2), first.items.len);
    try t.expect(std.mem.findScalar(u8, first.items, 0xa5) != null);
    try t.expect(std.mem.findScalar(u8, first.items, 0) != null);
    try t.expect(first.steps > 0);
    try t.expectEqualSlices(u8, first.items, second.items);
    try t.expectEqual(first.steps, second.steps);
    try t.expectEqual(@as(usize, 0), real_failures);
}
