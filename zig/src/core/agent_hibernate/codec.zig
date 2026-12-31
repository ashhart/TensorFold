//! Lossless KV/logits/recurrent page framing over `kv_compress_lossless` (BF16, FP16, f32_split16).
const std = @import("std");
const kv = @import("kv_compress_lossless");
const Allocator = std.mem.Allocator;

pub const max_pages: usize = 65_536;

pub const KvLayout = enum(u8) {
    bf16 = 0,
    fp16 = 1,
    f32_split16 = 2,
};

pub const ModeCounts = kv.ModeCounts;

pub const CodecError = kv.Error || Allocator.Error || error{
    TruncatedSnapshot,
    InvalidSnapshotHeader,
    InvalidKvBytes,
    TooManySnapshotPages,
};

pub fn elemBytes(layout: KvLayout) usize {
    return switch (layout) {
        .bf16, .fp16 => 2,
        .f32_split16 => 4,
    };
}

fn pageDtype(layout: KvLayout) kv.KvDtype {
    return switch (layout) {
        .bf16, .f32_split16 => .bf16,
        .fp16 => .fp16,
    };
}

fn pageTag(section: u8, page_idx: u32, layout: KvLayout, plane: u8) u64 {
    return (@as(u64, section) << 56) | (@as(u64, @backingInt(layout)) << 48) | (@as(u64, plane) << 40) | page_idx;
}

fn recordMode(counts: *ModeCounts, mode: kv.CodecMode) void {
    switch (mode) {
        .raw_passthrough => counts.raw_passthrough += 1,
        .byte_plane_rle => counts.byte_plane_rle += 1,
        .exp_plane_pack => counts.exp_plane_pack += 1,
    }
}

/// Appends lossless `TFKV` pages for a byte stream (splitting IEEE-754 f32 into exact hi16+lo16 planes).
pub fn appendSection(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    raw: []const u8,
    layout: KvLayout,
    section_id: u8,
    counts: *ModeCounts,
) CodecError!u32 {
    if (raw.len == 0) return 0;
    const stride = elemBytes(layout);
    if (raw.len % stride != 0) return error.InvalidKvBytes;
    const dtype = pageDtype(layout);
    var page_count: u32 = 0;

    if (layout != .f32_split16) {
        var pos: usize = 0;
        const enc_buf = try gpa.alloc(u8, kv.HEADER_BYTES + kv.max_page_bytes);
        defer gpa.free(enc_buf);
        while (pos < raw.len) {
            if (page_count >= max_pages) return error.TooManySnapshotPages;
            const take: usize = @min(raw.len - pos, kv.max_page_bytes);
            const rec = try kv.encodePage(raw[pos .. pos + take], dtype, pageTag(section_id, page_count, layout, 0), enc_buf);
            recordMode(counts, rec.mode);
            var len_buf: [4]u8 = undefined;
            std.mem.writeInt(u32, &len_buf, @intCast(rec.encoded_bytes), .little);
            try out.appendSlice(gpa, &len_buf);
            try out.appendSlice(gpa, enc_buf[0..rec.encoded_bytes]);
            pos += take;
            page_count += 1;
        }
        return page_count;
    }

    const max_f32_per_chunk: usize = kv.max_page_bytes / 2;
    const hi_buf = try gpa.alloc(u8, kv.max_page_bytes);
    defer gpa.free(hi_buf);
    const lo_buf = try gpa.alloc(u8, kv.max_page_bytes);
    defer gpa.free(lo_buf);
    const enc_buf = try gpa.alloc(u8, kv.HEADER_BYTES + kv.max_page_bytes);
    defer gpa.free(enc_buf);

    const total_elems = raw.len / 4;
    var elem_pos: usize = 0;
    while (elem_pos < total_elems) {
        if (page_count + 2 > max_pages) return error.TooManySnapshotPages;
        const n: usize = @min(total_elems - elem_pos, max_f32_per_chunk);
        for (0..n) |i| {
            const word = std.mem.readInt(u32, raw[(elem_pos + i) * 4 ..][0..4], .little);
            std.mem.writeInt(u16, hi_buf[2 * i ..][0..2], @truncate(word >> 16), .little);
            std.mem.writeInt(u16, lo_buf[2 * i ..][0..2], @truncate(word & 0xffff), .little);
        }
        const plane_bytes: usize = n * 2;
        var len_buf: [4]u8 = undefined;

        const rec_hi = try kv.encodePage(hi_buf[0..plane_bytes], .bf16, pageTag(section_id, page_count, layout, 1), enc_buf);
        recordMode(counts, rec_hi.mode);
        std.mem.writeInt(u32, &len_buf, @intCast(rec_hi.encoded_bytes), .little);
        try out.appendSlice(gpa, &len_buf);
        try out.appendSlice(gpa, enc_buf[0..rec_hi.encoded_bytes]);
        page_count += 1;

        const rec_lo = try kv.encodePage(lo_buf[0..plane_bytes], .bf16, pageTag(section_id, page_count, layout, 2), enc_buf);
        recordMode(counts, rec_lo.mode);
        std.mem.writeInt(u32, &len_buf, @intCast(rec_lo.encoded_bytes), .little);
        try out.appendSlice(gpa, &len_buf);
        try out.appendSlice(gpa, enc_buf[0..rec_lo.encoded_bytes]);
        page_count += 1;
        elem_pos += n;
    }
    return page_count;
}

/// Decodes lossless `TFKV` pages back into exact raw bytes with fail-closed checksum checks.
pub fn decodeSection(
    gpa: Allocator,
    src: []const u8,
    cursor: *usize,
    page_count: u32,
    raw_len: usize,
    layout: KvLayout,
    section_id: u8,
) CodecError![]u8 {
    if (raw_len == 0) {
        if (page_count != 0) return error.InvalidSnapshotHeader;
        return try gpa.alloc(u8, 0);
    }
    const stride = elemBytes(layout);
    if (raw_len % stride != 0) return error.InvalidKvBytes;
    if (page_count == 0) return error.InvalidSnapshotHeader;
    if (page_count > max_pages) return error.TooManySnapshotPages;
    if (layout == .f32_split16 and page_count % 2 != 0) return error.InvalidSnapshotHeader;
    if (raw_len > @as(u64, page_count) * kv.max_page_bytes) return error.InvalidSnapshotHeader;
    if (cursor.* > src.len) return error.TruncatedSnapshot;
    const min_src = std.math.mul(usize, page_count, 4 + kv.HEADER_BYTES) catch return error.TruncatedSnapshot;
    if (min_src > src.len - cursor.*) return error.TruncatedSnapshot;
    const out = try gpa.alloc(u8, raw_len);
    errdefer gpa.free(out);
    const dtype = pageDtype(layout);

    if (layout != .f32_split16) {
        var written: usize = 0;
        for (0..page_count) |idx| {
            if (src.len - cursor.* < 4) return error.TruncatedSnapshot;
            const flen = std.mem.readInt(u32, src[cursor.*..][0..4], .little);
            cursor.* += 4;
            if (src.len - cursor.* < flen) return error.TruncatedSnapshot;
            const frame = src[cursor.* .. cursor.* + flen];
            cursor.* += flen;
            const rec = try kv.decodePage(frame, dtype, pageTag(section_id, @intCast(idx), layout, 0), out[written..]);
            written += rec.raw_bytes;
        }
        if (written != raw_len) return error.InvalidKvBytes;
        return out;
    }

    const hi_buf = try gpa.alloc(u8, kv.max_page_bytes);
    defer gpa.free(hi_buf);
    const lo_buf = try gpa.alloc(u8, kv.max_page_bytes);
    defer gpa.free(lo_buf);

    var elem_written: usize = 0;
    const total_elems = raw_len / 4;
    var idx: u32 = 0;
    while (idx < page_count) : (idx += 2) {
        if (src.len - cursor.* < 4) return error.TruncatedSnapshot;
        const flen_hi = std.mem.readInt(u32, src[cursor.*..][0..4], .little);
        cursor.* += 4;
        if (src.len - cursor.* < flen_hi) return error.TruncatedSnapshot;
        const rec_hi = try kv.decodePage(src[cursor.* .. cursor.* + flen_hi], .bf16, pageTag(section_id, idx, layout, 1), hi_buf);
        cursor.* += flen_hi;

        if (src.len - cursor.* < 4) return error.TruncatedSnapshot;
        const flen_lo = std.mem.readInt(u32, src[cursor.*..][0..4], .little);
        cursor.* += 4;
        if (src.len - cursor.* < flen_lo) return error.TruncatedSnapshot;
        const rec_lo = try kv.decodePage(src[cursor.* .. cursor.* + flen_lo], .bf16, pageTag(section_id, idx + 1, layout, 2), lo_buf);
        cursor.* += flen_lo;

        if (rec_hi.raw_bytes != rec_lo.raw_bytes or rec_hi.raw_bytes % 2 != 0) return error.InvalidKvBytes;
        const n = rec_hi.raw_bytes / 2;
        if (total_elems - elem_written < n) return error.InvalidKvBytes;
        for (0..n) |i| {
            const hi = std.mem.readInt(u16, hi_buf[2 * i ..][0..2], .little);
            const lo = std.mem.readInt(u16, lo_buf[2 * i ..][0..2], .little);
            std.mem.writeInt(u32, out[(elem_written + i) * 4 ..][0..4], (@as(u32, hi) << 16) | @as(u32, lo), .little);
        }
        elem_written += n;
    }
    if (elem_written != total_elems) return error.InvalidKvBytes;
    return out;
}
