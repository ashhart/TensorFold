const std = @import("std");
const frame = @import("frame.zig");
const codec = @import("codec.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const BUNDLE_HEADER_BYTES: usize = 64;
pub const BUNDLE_ENTRY_BYTES: usize = 24;
pub const bundle_magic: [4]u8 = "TFKB".*;
pub const bundle_version: u16 = 1;
pub const max_bundle_pages: usize = 1024;
pub const max_bundle_bytes: usize = BUNDLE_HEADER_BYTES +
    max_bundle_pages * (BUNDLE_ENTRY_BYTES + frame.HEADER_BYTES + frame.max_page_bytes);

pub const Error = codec.Error || error{
    EmptyBundle,
    TooManyPages,
    BundleTooLarge,
    InvalidBundleHeader,
    InvalidBundleDirectory,
    BundleTagMismatch,
    BundleChecksumMismatch,
    PageIndexOutOfRange,
};

pub const PageInput = struct {
    raw: []const u8,
    dtype: frame.KvDtype,
    metadata_tag: u64,
};

pub const ModeCounts = struct {
    raw_passthrough: u32 = 0,
    byte_plane_rle: u32 = 0,
    exp_plane_pack: u32 = 0,
};

pub const BundleHeader = struct {
    magic: [4]u8 = bundle_magic,
    version: u16 = bundle_version,
    page_count: u32,
    total_byte_len: u32,
    bundle_tag: u64,
    total_raw_bytes: u64,
    bundle_sha256: [32]u8,
};

pub const BundleEntry = struct {
    frame_offset: u32,
    frame_byte_len: u32,
    raw_byte_len: u32,
    mode: frame.CodecMode,
    dtype: frame.KvDtype,
    metadata_tag: u64,
};

pub const BundleReceipt = struct {
    page_count: u32,
    total_raw_bytes: u64,
    encoded_bytes: usize,
    bundle_sha256: [32]u8,
    mode_counts: ModeCounts,
};

pub fn maxBundleSize(pages: []const PageInput) Error!usize {
    if (pages.len == 0) return error.EmptyBundle;
    if (pages.len > max_bundle_pages) return error.TooManyPages;
    var total = BUNDLE_HEADER_BYTES + pages.len * BUNDLE_ENTRY_BYTES;
    for (pages) |page| {
        try frame.validateRawLength(page.raw.len);
        const page_bound = try codec.maxEncodedSize(page.raw.len);
        total = std.math.add(usize, total, page_bound) catch return error.SizeOverflow;
    }
    if (total > max_bundle_bytes or total > std.math.maxInt(u32)) return error.BundleTooLarge;
    return total;
}

pub fn maxBundleSizeForLengths(raw_lens: []const usize) Error!usize {
    if (raw_lens.len == 0) return error.EmptyBundle;
    if (raw_lens.len > max_bundle_pages) return error.TooManyPages;
    var total = BUNDLE_HEADER_BYTES + raw_lens.len * BUNDLE_ENTRY_BYTES;
    for (raw_lens) |len| {
        try frame.validateRawLength(len);
        const page_bound = try codec.maxEncodedSize(len);
        total = std.math.add(usize, total, page_bound) catch return error.SizeOverflow;
    }
    if (total > max_bundle_bytes or total > std.math.maxInt(u32)) return error.BundleTooLarge;
    return total;
}

fn computeBundleSha256(header_prefix: *const [32]u8, body: []const u8) [32]u8 {
    var h = Sha256.init(.{});
    h.update(header_prefix);
    h.update(body);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return digest;
}

fn writeEntry(dst: []u8, entry: BundleEntry) void {
    std.mem.writeInt(u32, dst[0..4], entry.frame_offset, .little);
    std.mem.writeInt(u32, dst[4..8], entry.frame_byte_len, .little);
    std.mem.writeInt(u32, dst[8..12], entry.raw_byte_len, .little);
    dst[12] = @backingInt(entry.mode);
    dst[13] = @backingInt(entry.dtype);
    std.mem.writeInt(u16, dst[14..16], 0, .little);
    std.mem.writeInt(u64, dst[16..24], entry.metadata_tag, .little);
}

pub fn readBundleHeader(encoded: []const u8) Error!BundleHeader {
    if (encoded.len < BUNDLE_HEADER_BYTES) return error.TruncatedHeader;
    if (!std.mem.eql(u8, encoded[0..4], &bundle_magic)) return error.InvalidMagic;
    const ver = std.mem.readInt(u16, encoded[4..6], .little);
    if (ver != bundle_version) return error.UnsupportedVersion;
    if (std.mem.readInt(u16, encoded[6..8], .little) != 0) return error.InvalidBundleHeader;
    const page_count = std.mem.readInt(u32, encoded[8..12], .little);
    if (page_count == 0) return error.EmptyBundle;
    if (page_count > max_bundle_pages) return error.TooManyPages;
    const total_byte_len = std.mem.readInt(u32, encoded[12..16], .little);
    if (total_byte_len > max_bundle_bytes) return error.BundleTooLarge;
    const dir_end = BUNDLE_HEADER_BYTES + @as(usize, page_count) * BUNDLE_ENTRY_BYTES;
    if (total_byte_len < dir_end) return error.InvalidBundleHeader;
    const bundle_tag = std.mem.readInt(u64, encoded[16..24], .little);
    const total_raw_bytes = std.mem.readInt(u64, encoded[24..32], .little);
    const max_raw: u64 = @as(u64, page_count) * @as(u64, frame.max_page_bytes);
    if (total_raw_bytes == 0 or total_raw_bytes % 2 != 0 or total_raw_bytes > max_raw)
        return error.InvalidBundleHeader;
    return .{
        .magic = encoded[0..4].*,
        .version = ver,
        .page_count = page_count,
        .total_byte_len = total_byte_len,
        .bundle_tag = bundle_tag,
        .total_raw_bytes = total_raw_bytes,
        .bundle_sha256 = encoded[32..64].*,
    };
}

pub fn readBundleEntry(encoded: []const u8, page_index: usize) Error!BundleEntry {
    const header = try readBundleHeader(encoded);
    if (page_index >= header.page_count) return error.PageIndexOutOfRange;
    const offset = BUNDLE_HEADER_BYTES + page_index * BUNDLE_ENTRY_BYTES;
    if (encoded.len < offset + BUNDLE_ENTRY_BYTES) return error.TruncatedPayload;
    const raw = encoded[offset .. offset + BUNDLE_ENTRY_BYTES];
    if (std.mem.readInt(u16, raw[14..16], .little) != 0) return error.InvalidBundleDirectory;
    const mode = std.enums.fromInt(frame.CodecMode, raw[12]) orelse return error.InvalidMode;
    const dtype = std.enums.fromInt(frame.KvDtype, raw[13]) orelse return error.InvalidDtype;
    const raw_byte_len = std.mem.readInt(u32, raw[8..12], .little);
    try frame.validateRawLength(raw_byte_len);
    return .{
        .frame_offset = std.mem.readInt(u32, raw[0..4], .little),
        .frame_byte_len = std.mem.readInt(u32, raw[4..8], .little),
        .raw_byte_len = raw_byte_len,
        .mode = mode,
        .dtype = dtype,
        .metadata_tag = std.mem.readInt(u64, raw[16..24], .little),
    };
}

// Encodes N KV pages into a single random-access wire bundle without allocating; leaves tail bytes untouched.
pub fn encodeBundle(pages: []const PageInput, bundle_tag: u64, out: []u8) Error!BundleReceipt {
    const bound = try maxBundleSize(pages);
    if (out.len < bound) return error.OutputTooSmall;
    for (pages) |page| if (codec.overlaps(page.raw, out)) return error.OverlappingBuffers;

    const dir_end = BUNDLE_HEADER_BYTES + pages.len * BUNDLE_ENTRY_BYTES;
    var cursor: usize = dir_end;
    var total_raw: u64 = 0;
    var counts: ModeCounts = .{};

    for (pages, 0..) |page, idx| {
        const page_bound = try codec.maxEncodedSize(page.raw.len);
        const receipt = try codec.encodePage(page.raw, page.dtype, page.metadata_tag, out[cursor .. cursor + page_bound]);
        writeEntry(out[BUNDLE_HEADER_BYTES + idx * BUNDLE_ENTRY_BYTES ..][0..BUNDLE_ENTRY_BYTES], .{
            .frame_offset = @intCast(cursor),
            .frame_byte_len = @intCast(receipt.encoded_bytes),
            .raw_byte_len = @intCast(receipt.raw_bytes),
            .mode = receipt.mode,
            .dtype = page.dtype,
            .metadata_tag = page.metadata_tag,
        });
        cursor += receipt.encoded_bytes;
        total_raw += receipt.raw_bytes;
        switch (receipt.mode) {
            .raw_passthrough => counts.raw_passthrough += 1,
            .byte_plane_rle => counts.byte_plane_rle += 1,
            .exp_plane_pack => counts.exp_plane_pack += 1,
        }
    }

    out[0..4].* = bundle_magic;
    std.mem.writeInt(u16, out[4..6], bundle_version, .little);
    std.mem.writeInt(u16, out[6..8], 0, .little);
    std.mem.writeInt(u32, out[8..12], @intCast(pages.len), .little);
    std.mem.writeInt(u32, out[12..16], @intCast(cursor), .little);
    std.mem.writeInt(u64, out[16..24], bundle_tag, .little);
    std.mem.writeInt(u64, out[24..32], total_raw, .little);
    const digest = computeBundleSha256(out[0..32], out[BUNDLE_HEADER_BYTES..cursor]);
    out[32..64].* = digest;

    return .{
        .page_count = @intCast(pages.len),
        .total_raw_bytes = total_raw,
        .encoded_bytes = cursor,
        .bundle_sha256 = digest,
        .mode_counts = counts,
    };
}

// Verifies whole-bundle SHA-256, strict directory contiguity, and header agreement for every page.
pub fn verifyBundle(encoded: []const u8, expected_bundle_tag: u64) Error!BundleReceipt {
    const header = try readBundleHeader(encoded);
    if (header.bundle_tag != expected_bundle_tag) return error.BundleTagMismatch;
    if (encoded.len != header.total_byte_len) return error.LengthMismatch;
    const digest = computeBundleSha256(encoded[0..32], encoded[BUNDLE_HEADER_BYTES..]);
    if (!std.mem.eql(u8, &digest, &header.bundle_sha256)) return error.BundleChecksumMismatch;

    const dir_end = BUNDLE_HEADER_BYTES + @as(usize, header.page_count) * BUNDLE_ENTRY_BYTES;
    var expected_offset: usize = dir_end;
    var sum_raw: u64 = 0;
    var counts: ModeCounts = .{};

    for (0..header.page_count) |idx| {
        const entry = try readBundleEntry(encoded, idx);
        if (entry.frame_offset != expected_offset) return error.InvalidBundleDirectory;
        if (entry.frame_byte_len < frame.HEADER_BYTES) return error.InvalidBundleDirectory;
        const end = std.math.add(usize, entry.frame_offset, entry.frame_byte_len) catch
            return error.InvalidBundleDirectory;
        if (end > encoded.len) return error.InvalidBundleDirectory;
        const page_hdr = try frame.Header.read(encoded[entry.frame_offset..end]);
        if (page_hdr.mode != entry.mode or
            page_hdr.dtype != entry.dtype or
            page_hdr.raw_byte_len != entry.raw_byte_len or
            page_hdr.metadata_tag != entry.metadata_tag or
            frame.HEADER_BYTES + @as(usize, page_hdr.payload_byte_len) != entry.frame_byte_len)
            return error.InvalidBundleDirectory;
        expected_offset = end;
        sum_raw += entry.raw_byte_len;
        switch (entry.mode) {
            .raw_passthrough => counts.raw_passthrough += 1,
            .byte_plane_rle => counts.byte_plane_rle += 1,
            .exp_plane_pack => counts.exp_plane_pack += 1,
        }
    }
    if (expected_offset != encoded.len or sum_raw != header.total_raw_bytes)
        return error.InvalidBundleDirectory;
    return .{
        .page_count = header.page_count,
        .total_raw_bytes = sum_raw,
        .encoded_bytes = encoded.len,
        .bundle_sha256 = digest,
        .mode_counts = counts,
    };
}

// Random-access O(1) decode of one page from a bundle; clears output on any error except overlap.
pub fn decodeBundlePage(
    encoded: []const u8,
    expected_bundle_tag: u64,
    page_index: usize,
    expected_dtype: frame.KvDtype,
    expected_page_tag: u64,
    out: []u8,
) Error!codec.DecodeReceipt {
    if (codec.overlaps(encoded, out)) return error.OverlappingBuffers;
    errdefer @memset(out, 0);
    const header = try readBundleHeader(encoded);
    if (header.bundle_tag != expected_bundle_tag) return error.BundleTagMismatch;
    if (encoded.len != header.total_byte_len) return error.LengthMismatch;
    if (page_index >= header.page_count) return error.PageIndexOutOfRange;
    const entry = try readBundleEntry(encoded, page_index);
    const dir_end = BUNDLE_HEADER_BYTES + @as(usize, header.page_count) * BUNDLE_ENTRY_BYTES;
    if (entry.frame_offset < dir_end or entry.frame_byte_len < frame.HEADER_BYTES)
        return error.InvalidBundleDirectory;
    const end = std.math.add(usize, entry.frame_offset, entry.frame_byte_len) catch
        return error.InvalidBundleDirectory;
    if (end > encoded.len) return error.InvalidBundleDirectory;
    if (entry.dtype != expected_dtype) return error.DtypeMismatch;
    if (entry.metadata_tag != expected_page_tag) return error.MetadataMismatch;
    const receipt = try codec.decodePage(encoded[entry.frame_offset..end], expected_dtype, expected_page_tag, out);
    if (receipt.mode != entry.mode or receipt.raw_bytes != entry.raw_byte_len)
        return error.InvalidBundleDirectory;
    return receipt;
}
