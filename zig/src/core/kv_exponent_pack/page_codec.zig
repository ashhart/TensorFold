//! Self-describing, CRC32-verified, random-access page framing for lossless BF16/FP16 exponent-packed KV tiles.
const std = @import("std");
const bf16 = @import("bf16_plane.zig");
const fp16 = @import("fp16_plane.zig");

pub const magic: [4]u8 = "TFKE".*;
pub const version: u16 = 1;
pub const header_bytes: usize = 24;
pub const block_elems: usize = bf16.block_elems;
pub const block_elems_log2: u8 = 7;
pub const max_page_elems: usize = 1 << 20;

pub const Dtype = enum(u8) {
    bf16 = 0,
    fp16 = 1,
};

pub const BlockMode = bf16.BlockMode;

pub const CodecStats = struct {
    raw_bytes: usize = 0,
    packed_bytes: usize = 0,
    ratio_bps: u32 = 0,
    mode_counts: [4]u32 = .{ 0, 0, 0, 0 },
};

pub const PageHeader = struct {
    magic: [4]u8 = magic,
    version: u16 = version,
    dtype: Dtype,
    block_elems: u16 = block_elems,
    elem_count: u32,
    block_count: u32,
    payload_bytes: u32,
    crc32: u32,
};

pub const Error = error{
    PageTooLarge,
    OutputTooSmall,
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion,
    InvalidDtype,
    InvalidBlockSize,
    InvalidBlockCount,
    PayloadOverflow,
    TruncatedPage,
    TrailingPageBytes,
    ChecksumMismatch,
    InvalidOffsetTable,
    BlockIndexOutOfRange,
    RangeOutOfBounds,
    OutputLengthMismatch,
} || bf16.BlockError;

pub const EncodedAlloc = struct {
    bytes: []u8,
    stats: CodecStats,
};

pub const DecodedAlloc = struct {
    elems: []u16,
    header: PageHeader,
};

fn blockCountFor(elem_count: usize) Error!usize {
    if (elem_count > max_page_elems) return error.PageTooLarge;
    return (elem_count + block_elems - 1) / block_elems;
}

/// Strictly bounded worst-case encoded page size including header, offset table, and raw-bypass blocks.
pub fn maxEncodedSize(elem_count: usize) Error!usize {
    const blocks = try blockCountFor(elem_count);
    const table = std.math.mul(usize, blocks, 4) catch return error.PayloadOverflow;
    const raw_payload = std.math.mul(usize, elem_count, 2) catch return error.PayloadOverflow;
    const max_payload = std.math.add(usize, raw_payload, blocks) catch return error.PayloadOverflow;
    const with_table = std.math.add(usize, header_bytes, table) catch return error.PayloadOverflow;
    return std.math.add(usize, with_table, max_payload) catch return error.PayloadOverflow;
}

fn pageCrc32(header_prefix: []const u8, body: []const u8) u32 {
    var crc = std.hash.Crc32.init();
    crc.update(header_prefix);
    crc.update(body);
    return crc.final();
}

/// Encodes `elems` into `dst` as a self-describing CRC32-protected random-access page.
pub fn encodePage(dtype: Dtype, elems: []const u16, dst: []u8) Error!CodecStats {
    const blocks = try blockCountFor(elems.len);
    const table_bytes = blocks * 4;
    const payload_start = header_bytes + table_bytes;
    const max_need = try maxEncodedSize(elems.len);
    if (dst.len < max_need) return error.OutputTooSmall;

    var stats: CodecStats = .{ .raw_bytes = elems.len * 2 };
    var payload_pos: usize = 0;

    for (0..blocks) |b| {
        const elem_start = b * block_elems;
        const elem_end = @min(elem_start + block_elems, elems.len);
        const slice = elems[elem_start..elem_end];
        std.mem.writeInt(u32, dst[header_bytes + b * 4 ..][0..4], @intCast(payload_pos), .little);
        const out_slice = dst[payload_start + payload_pos ..];
        const enc = switch (dtype) {
            .bf16 => try bf16.encodeBlock(slice, out_slice),
            .fp16 => try fp16.encodeBlock(slice, out_slice),
        };
        payload_pos += enc.bytes;
        stats.mode_counts[@backingInt(enc.mode)] += 1;
    }

    const total_bytes = payload_start + payload_pos;
    @memcpy(dst[0..4], &magic);
    std.mem.writeInt(u16, dst[4..6], version, .little);
    dst[6] = @backingInt(dtype);
    dst[7] = block_elems_log2;
    std.mem.writeInt(u32, dst[8..12], @intCast(elems.len), .little);
    std.mem.writeInt(u32, dst[12..16], @intCast(blocks), .little);
    std.mem.writeInt(u32, dst[16..20], @intCast(payload_pos), .little);
    const crc = pageCrc32(dst[0..20], dst[header_bytes..total_bytes]);
    std.mem.writeInt(u32, dst[20..24], crc, .little);

    stats.packed_bytes = total_bytes;
    stats.ratio_bps = if (stats.raw_bytes == 0)
        0
    else
        @intCast(@min((stats.packed_bytes * 10_000) / stats.raw_bytes, std.math.maxInt(u32)));
    return stats;
}

/// Allocates and returns a tightly sized encoded page slice owned by the caller.
pub fn encodePageAlloc(a: std.mem.Allocator, dtype: Dtype, elems: []const u16) (Error || std.mem.Allocator.Error)!EncodedAlloc {
    const cap = try maxEncodedSize(elems.len);
    const buf = try a.alloc(u8, cap);
    errdefer a.free(buf);
    const stats = try encodePage(dtype, elems, buf);
    const shrunk = try a.realloc(buf, stats.packed_bytes);
    return .{ .bytes = shrunk, .stats = stats };
}

/// Validates header fields, total byte length, CRC32 checksum, and monotonic block offsets.
pub fn inspectHeader(src: []const u8) Error!PageHeader {
    if (src.len < header_bytes) return error.TruncatedHeader;
    if (!std.mem.eql(u8, src[0..4], &magic)) return error.InvalidMagic;
    const ver = std.mem.readInt(u16, src[4..6], .little);
    if (ver != version) return error.UnsupportedVersion;
    const dtype: Dtype = switch (src[6]) {
        0 => .bf16,
        1 => .fp16,
        else => return error.InvalidDtype,
    };
    if (src[7] != block_elems_log2) return error.InvalidBlockSize;

    const elem_count = std.mem.readInt(u32, src[8..12], .little);
    const block_count = std.mem.readInt(u32, src[12..16], .little);
    const payload_bytes = std.mem.readInt(u32, src[16..20], .little);
    const stored_crc = std.mem.readInt(u32, src[20..24], .little);

    const expect_blocks = try blockCountFor(elem_count);
    if (block_count != expect_blocks) return error.InvalidBlockCount;
    const max_payload = (try maxEncodedSize(elem_count)) - header_bytes - expect_blocks * 4;
    if (payload_bytes > max_payload) return error.PayloadOverflow;

    const table_bytes = std.math.mul(usize, expect_blocks, 4) catch return error.PayloadOverflow;
    const payload_start = std.math.add(usize, header_bytes, table_bytes) catch return error.PayloadOverflow;
    const total = std.math.add(usize, payload_start, payload_bytes) catch return error.PayloadOverflow;
    if (src.len < total) return error.TruncatedPage;
    if (src.len > total) return error.TrailingPageBytes;

    const actual_crc = pageCrc32(src[0..20], src[header_bytes..total]);
    if (actual_crc != stored_crc) return error.ChecksumMismatch;

    if (expect_blocks > 0) {
        var prev: u32 = std.mem.readInt(u32, src[header_bytes..][0..4], .little);
        if (prev != 0) return error.InvalidOffsetTable;
        for (1..expect_blocks) |b| {
            const off = std.mem.readInt(u32, src[header_bytes + b * 4 ..][0..4], .little);
            if (off <= prev or off >= payload_bytes) return error.InvalidOffsetTable;
            prev = off;
        }
        if (prev >= payload_bytes) return error.InvalidOffsetTable;
    } else if (payload_bytes != 0) {
        return error.InvalidOffsetTable;
    }

    return .{
        .dtype = dtype,
        .elem_count = elem_count,
        .block_count = block_count,
        .payload_bytes = payload_bytes,
        .crc32 = stored_crc,
    };
}

fn blockSlice(src: []const u8, hdr: PageHeader, block_index: usize) []const u8 {
    const blocks: usize = hdr.block_count;
    const payload_start = header_bytes + blocks * 4;
    const start = std.mem.readInt(u32, src[header_bytes + block_index * 4 ..][0..4], .little);
    const end = if (block_index + 1 < blocks)
        std.mem.readInt(u32, src[header_bytes + (block_index + 1) * 4 ..][0..4], .little)
    else
        hdr.payload_bytes;
    return src[payload_start + start .. payload_start + end];
}

fn decodeBlockInner(src: []const u8, hdr: PageHeader, block_index: usize, dst: []u16) Error!usize {
    const elem_start = block_index * block_elems;
    const count = @min(block_elems, @as(usize, hdr.elem_count) - elem_start);
    if (dst.len < count) return error.OutputTooSmall;
    const slice = blockSlice(src, hdr, block_index);
    switch (hdr.dtype) {
        .bf16 => try bf16.decodeBlock(slice, count, dst[0..count]),
        .fp16 => try fp16.decodeBlock(slice, count, dst[0..count]),
    }
    return count;
}

/// Decodes every block of an integrity-verified page into `dst` (`dst.len == header.elem_count`).
pub fn decodePage(src: []const u8, dst: []u16) Error!PageHeader {
    const hdr = try inspectHeader(src);
    if (dst.len != hdr.elem_count) return error.OutputLengthMismatch;
    for (0..hdr.block_count) |b| {
        const elem_start = b * block_elems;
        _ = try decodeBlockInner(src, hdr, b, dst[elem_start..]);
    }
    return hdr;
}

/// Allocates and returns the exact decoded `u16` page owned by the caller.
pub fn decodePageAlloc(a: std.mem.Allocator, src: []const u8) (Error || std.mem.Allocator.Error)!DecodedAlloc {
    const hdr = try inspectHeader(src);
    const out = try a.alloc(u16, hdr.elem_count);
    errdefer a.free(out);
    for (0..hdr.block_count) |b| {
        const elem_start = b * block_elems;
        _ = try decodeBlockInner(src, hdr, b, out[elem_start..]);
    }
    return .{ .elems = out, .header = hdr };
}

/// Random-access decode of a single tile `block_index` without decompressing earlier tiles.
pub fn decodeBlock(src: []const u8, block_index: usize, dst: []u16) Error!usize {
    const hdr = try inspectHeader(src);
    if (block_index >= hdr.block_count) return error.BlockIndexOutOfRange;
    return decodeBlockInner(src, hdr, block_index, dst);
}

/// Random-access decode of an arbitrary element slice `[start_elem .. start_elem + dst.len)`.
pub fn decodeRange(src: []const u8, start_elem: usize, dst: []u16) Error!void {
    const hdr = try inspectHeader(src);
    const end_elem = std.math.add(usize, start_elem, dst.len) catch return error.RangeOutOfBounds;
    if (end_elem > hdr.elem_count) return error.RangeOutOfBounds;
    if (dst.len == 0) return;

    const first_block = start_elem / block_elems;
    const last_block = (end_elem - 1) / block_elems;
    var tmp: [block_elems]u16 = undefined;
    var out_pos: usize = 0;

    for (first_block..last_block + 1) |b| {
        const count = try decodeBlockInner(src, hdr, b, &tmp);
        const blk_start = b * block_elems;
        const lo = if (b == first_block) start_elem - blk_start else 0;
        const hi = if (b == last_block) end_elem - blk_start else count;
        const take = hi - lo;
        @memcpy(dst[out_pos .. out_pos + take], tmp[lo..hi]);
        out_pos += take;
    }
}
