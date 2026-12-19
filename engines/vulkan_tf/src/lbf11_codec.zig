//! Bit-exact lossless LBF11 BF16 weight codec with O(1) tile random access and IEEE CRC32 integrity verification.

const std = @import("std");

pub const magic = [4]u8{ 'L', 'B', '1', '1' };
pub const format_version: u16 = 1;
pub const header_bytes: usize = 32;
pub const tile_entry_bytes: usize = 8;
pub const default_tile_elems: u32 = 1024;
pub const min_tile_elems: u32 = 64;
pub const max_tile_elems: u32 = 65536;

pub const Error = error{
    InvalidTileSize,
    TruncatedBuffer,
    BadMagic,
    UnsupportedVersion,
    UnsupportedFlags,
    CorruptHeader,
    ChecksumMismatch,
    TileOutOfBounds,
    CorruptTile,
    OutputLengthMismatch,
    LengthOverflow,
};

/// Per-tile lossless encoding mode selected automatically for minimal exact byte size.
pub const TileMode = enum(u8) {
    raw = 0,
    exp3_escape = 1,
    exp4_escape = 2,
    const_exp = 3,
};

/// Fixed 32-byte little-endian container header with IEEE 802.3 CRC32 over header[0..28] and all trailing bytes.
pub const Header = struct {
    version: u16,
    flags: u16,
    tile_elems: u32,
    total_elems: u64,
    tile_count: u32,
    payload_bytes: u32,
    crc32: u32,

    pub fn parse(blob: []const u8) Error!Header {
        if (blob.len < header_bytes) return error.TruncatedBuffer;
        if (!std.mem.eql(u8, blob[0..4], &magic)) return error.BadMagic;
        const version = std.mem.readInt(u16, blob[4..6], .little);
        if (version != format_version) return error.UnsupportedVersion;
        const flags = std.mem.readInt(u16, blob[6..8], .little);
        if (flags != 0) return error.UnsupportedFlags;
        const tile_elems = std.mem.readInt(u32, blob[8..12], .little);
        try validateTileElems(tile_elems);
        const total_elems = std.mem.readInt(u64, blob[12..20], .little);
        const tile_count = std.mem.readInt(u32, blob[20..24], .little);
        const payload_bytes = std.mem.readInt(u32, blob[24..28], .little);
        const crc32 = std.mem.readInt(u32, blob[28..32], .little);

        const expected_tiles = try computeTileCount(total_elems, tile_elems);
        if (tile_count != expected_tiles) return error.CorruptHeader;
        if (tile_count == 0 and payload_bytes != 0) return error.CorruptHeader;

        const expected_len = try expectedBlobLen(tile_count, payload_bytes);
        if (blob.len != expected_len) return error.TruncatedBuffer;

        return .{
            .version = version,
            .flags = flags,
            .tile_elems = tile_elems,
            .total_elems = total_elems,
            .tile_count = tile_count,
            .payload_bytes = payload_bytes,
            .crc32 = crc32,
        };
    }

    pub fn tileLen(self: Header, tile_index: u32) Error!usize {
        if (tile_index >= self.tile_count) return error.TileOutOfBounds;
        try validateTileElems(self.tile_elems);
        const start = @as(u64, tile_index) * @as(u64, self.tile_elems);
        if (start >= self.total_elems) return error.CorruptHeader;
        const rem = self.total_elems - start;
        return @intCast(@min(rem, @as(u64, self.tile_elems)));
    }
};

/// O(1) tile directory entry storing payload-relative byte offset and exact encoded byte length.
pub const TileEntry = struct {
    offset: u32,
    byte_len: u32,
};

/// Summary statistics returned by `inspect` without allocating.
pub const Stats = struct {
    total_elems: u64,
    tile_count: u32,
    raw_bytes: u64,
    encoded_bytes: u64,
    mode_counts: [4]u32,

    pub fn ratioBps(self: Stats) u32 {
        if (self.raw_bytes == 0) return 10_000;
        const scaled: u128 = @as(u128, self.encoded_bytes) * 10_000;
        const q: u128 = scaled / @as(u128, self.raw_bytes);
        return @intCast(@min(q, std.math.maxInt(u32)));
    }
};

/// Bijective BF16 bit split: `sm = (sign << 7) | mantissa[6:0]`, `exp = bits[14:7]`.
pub inline fn splitBf16(bits: u16) struct { sm: u8, exp: u8 } {
    return .{
        .sm = @intCast(((bits >> 8) & 0x80) | (bits & 0x7F)),
        .exp = @truncate(bits >> 7),
    };
}

/// Bijective BF16 bit merge: exact inverse of `splitBf16` across all 65,536 `u16` patterns.
pub inline fn mergeBf16(sm: u8, exp: u8) u16 {
    return (@as(u16, sm & 0x80) << 8) | (@as(u16, exp) << 7) | @as(u16, sm & 0x7F);
}

pub fn validateTileElems(tile_elems: u32) Error!void {
    if (tile_elems < min_tile_elems or tile_elems > max_tile_elems) return error.InvalidTileSize;
    if ((tile_elems & (tile_elems - 1)) != 0) return error.InvalidTileSize;
}

fn computeTileCount(total_elems: u64, tile_elems: u32) Error!u32 {
    if (total_elems == 0) return 0;
    const te: u64 = tile_elems;
    const q = (total_elems - 1) / te + 1;
    if (q > std.math.maxInt(u32)) return error.LengthOverflow;
    return @intCast(q);
}

fn expectedBlobLen(tile_count: u32, payload_bytes: u32) Error!usize {
    const dir_bytes = std.math.mul(usize, @as(usize, tile_count), tile_entry_bytes) catch return error.LengthOverflow;
    const meta_bytes = std.math.add(usize, header_bytes, dir_bytes) catch return error.LengthOverflow;
    return std.math.add(usize, meta_bytes, @as(usize, payload_bytes)) catch return error.LengthOverflow;
}

fn computeCrc32(blob: []const u8) u32 {
    var hasher = std.hash.Crc32.init();
    hasher.update(blob[0..28]);
    hasher.update(blob[header_bytes..]);
    return hasher.final();
}

/// Verifies header bounds, tile directory integrity, and container-wide IEEE CRC32.
pub fn verifyIntegrity(blob: []const u8) Error!Header {
    const hdr = try Header.parse(blob);
    if (computeCrc32(blob) != hdr.crc32) return error.ChecksumMismatch;
    const dir_off = header_bytes;
    const pay_off = header_bytes + @as(usize, hdr.tile_count) * tile_entry_bytes;
    var expected_off: u64 = 0;
    var i: u32 = 0;
    while (i < hdr.tile_count) : (i += 1) {
        const entry = readTileEntry(blob, dir_off, i);
        if (entry.offset != expected_off or entry.byte_len == 0) return error.CorruptTile;
        const end = std.math.add(u64, entry.offset, entry.byte_len) catch return error.CorruptTile;
        if (end > hdr.payload_bytes) return error.CorruptTile;
        const mode_byte = blob[pay_off + @as(usize, entry.offset)];
        if (mode_byte > @backingInt(TileMode.const_exp)) return error.CorruptTile;
        expected_off = end;
    }
    if (expected_off != hdr.payload_bytes) return error.CorruptTile;
    return hdr;
}

/// Inspects a verified LBF11 container and returns size and per-mode tile counts.
pub fn inspect(blob: []const u8) Error!Stats {
    const hdr = try verifyIntegrity(blob);
    var counts = [4]u32{ 0, 0, 0, 0 };
    const pay_off = header_bytes + @as(usize, hdr.tile_count) * tile_entry_bytes;
    var i: u32 = 0;
    while (i < hdr.tile_count) : (i += 1) {
        const entry = readTileEntry(blob, header_bytes, i);
        counts[blob[pay_off + entry.offset]] += 1;
    }
    return .{
        .total_elems = hdr.total_elems,
        .tile_count = hdr.tile_count,
        .raw_bytes = hdr.total_elems * 2,
        .encoded_bytes = blob.len,
        .mode_counts = counts,
    };
}

/// Encodes `weights` (raw BF16 `u16` bit patterns) into a self-contained lossless LBF11 buffer.
pub fn encode(gpa: std.mem.Allocator, weights: []const u16, tile_elems: u32) (Error || std.mem.Allocator.Error)![]u8 {
    try validateTileElems(tile_elems);
    const tile_count = try computeTileCount(weights.len, tile_elems);
    const dir_bytes = std.math.mul(usize, @as(usize, tile_count), tile_entry_bytes) catch return error.LengthOverflow;
    const meta_bytes = std.math.add(usize, header_bytes, dir_bytes) catch return error.LengthOverflow;

    var entries = try gpa.alloc(TileEntry, tile_count);
    defer gpa.free(entries);

    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(gpa);

    const te: usize = tile_elems;
    var t: u32 = 0;
    while (t < tile_count) : (t += 1) {
        const start: usize = @as(usize, t) * te;
        const end: usize = @min(start + te, weights.len);
        const tile_off = payload.items.len;
        if (tile_off > std.math.maxInt(u32)) return error.LengthOverflow;
        try encodeTile(gpa, weights[start..end], &payload);
        const tile_len = payload.items.len - tile_off;
        if (tile_len > std.math.maxInt(u32)) return error.LengthOverflow;
        entries[t] = .{ .offset = @intCast(tile_off), .byte_len = @intCast(tile_len) };
    }

    if (payload.items.len > std.math.maxInt(u32)) return error.LengthOverflow;
    const total_bytes = std.math.add(usize, meta_bytes, payload.items.len) catch return error.LengthOverflow;
    const out = try gpa.alloc(u8, total_bytes);
    errdefer gpa.free(out);

    @memcpy(out[0..4], &magic);
    std.mem.writeInt(u16, out[4..6], format_version, .little);
    std.mem.writeInt(u16, out[6..8], 0, .little);
    std.mem.writeInt(u32, out[8..12], tile_elems, .little);
    std.mem.writeInt(u64, out[12..20], weights.len, .little);
    std.mem.writeInt(u32, out[20..24], tile_count, .little);
    std.mem.writeInt(u32, out[24..28], @intCast(payload.items.len), .little);
    std.mem.writeInt(u32, out[28..32], 0, .little);

    for (entries, 0..) |e, idx| {
        const off = header_bytes + idx * tile_entry_bytes;
        std.mem.writeInt(u32, out[off..][0..4], e.offset, .little);
        std.mem.writeInt(u32, out[off + 4 ..][0..4], e.byte_len, .little);
    }
    @memcpy(out[meta_bytes..], payload.items);

    const crc = computeCrc32(out);
    std.mem.writeInt(u32, out[28..32], crc, .little);
    return out;
}

/// Decodes a single tile by index in O(1) time after header bounds verification.
pub fn decodeTile(blob: []const u8, tile_index: u32, out: []u16) Error!void {
    const hdr = try Header.parse(blob);
    try decodeTileWithHeader(blob, hdr, tile_index, out);
}

/// Decodes a single tile using a pre-verified header (for zero-overhead repeated O(1) tile reads).
pub fn decodeTileWithHeader(blob: []const u8, hdr: Header, tile_index: u32, out: []u16) Error!void {
    const expected_len = try expectedBlobLen(hdr.tile_count, hdr.payload_bytes);
    if (blob.len != expected_len) return error.TruncatedBuffer;
    const expected_n = try hdr.tileLen(tile_index);
    if (out.len != expected_n) return error.OutputLengthMismatch;
    const pay_off = header_bytes + @as(usize, hdr.tile_count) * tile_entry_bytes;
    const entry = readTileEntry(blob, header_bytes, tile_index);
    const end = std.math.add(u64, entry.offset, entry.byte_len) catch return error.CorruptTile;
    if (entry.byte_len == 0 or end > hdr.payload_bytes) return error.CorruptTile;
    const tile_start = pay_off + @as(usize, entry.offset);
    const tile_end = pay_off + @as(usize, @intCast(end));
    try decodeTileBytes(blob[tile_start..tile_end], out);
}

/// Verifies container integrity (including CRC32) and decodes all BF16 weights bit-exact into `out`.
pub fn decodeAll(blob: []const u8, out: []u16) Error!void {
    const hdr = try verifyIntegrity(blob);
    if (out.len != hdr.total_elems) return error.OutputLengthMismatch;
    const te: usize = hdr.tile_elems;
    var t: u32 = 0;
    while (t < hdr.tile_count) : (t += 1) {
        const start: usize = @as(usize, t) * te;
        const n = try hdr.tileLen(t);
        try decodeTileWithHeader(blob, hdr, t, out[start .. start + n]);
    }
}

/// Allocates and decodes all BF16 weights from a verified LBF11 container.
pub fn decodeAllAlloc(gpa: std.mem.Allocator, blob: []const u8) (Error || std.mem.Allocator.Error)![]u16 {
    const hdr = try verifyIntegrity(blob);
    if (hdr.total_elems > std.math.maxInt(usize)) return error.LengthOverflow;
    const out = try gpa.alloc(u16, @intCast(hdr.total_elems));
    errdefer gpa.free(out);
    try decodeAll(blob, out);
    return out;
}

fn readTileEntry(blob: []const u8, dir_off: usize, tile_index: u32) TileEntry {
    const off = dir_off + @as(usize, tile_index) * tile_entry_bytes;
    return .{
        .offset = std.mem.readInt(u32, blob[off..][0..4], .little),
        .byte_len = std.mem.readInt(u32, blob[off + 4 ..][0..4], .little),
    };
}

fn packedBitsBytes(n: usize, bits_per_elem: usize) usize {
    return (n * bits_per_elem + 7) / 8;
}

fn encodeTile(gpa: std.mem.Allocator, tile: []const u16, out: *std.ArrayList(u8)) !void {
    const n = tile.len;
    var freq: [256]u32 = @splat(0);
    for (tile) |w| freq[splitBf16(w).exp] += 1;

    // Pick top 15 exponents deterministically (highest count first, lowest exponent value on ties).
    var top_exp: [15]u8 = @splat(0);
    var top_cnt: [15]u32 = @splat(0);
    var distinct: usize = 0;
    for (freq, 0..) |cnt, e_idx| {
        if (cnt == 0) continue;
        distinct += 1;
        var pos: usize = 15;
        while (pos > 0 and cnt > top_cnt[pos - 1]) : (pos -= 1) {}
        if (pos < 15) {
            var j: usize = 14;
            while (j > pos) : (j -= 1) {
                top_cnt[j] = top_cnt[j - 1];
                top_exp[j] = top_exp[j - 1];
            }
            top_cnt[pos] = cnt;
            top_exp[pos] = @intCast(e_idx);
        }
    }

    var covered7: usize = 0;
    for (top_cnt[0..7]) |c| covered7 += c;
    var covered15: usize = covered7;
    for (top_cnt[7..15]) |c| covered15 += c;

    const esc7: usize = n - covered7;
    const esc15: usize = n - covered15;

    const size_raw: usize = 1 + n * 2;
    const size_const: usize = if (distinct <= 1) 2 + n else std.math.maxInt(usize);
    const size_exp3: usize = 1 + 7 + 4 + n + packedBitsBytes(n, 3) + esc7;
    const size_exp4: usize = 1 + 15 + 4 + n + packedBitsBytes(n, 4) + esc15;

    var mode: TileMode = .raw;
    var best: usize = size_raw;
    if (size_const < best) {
        best = size_const;
        mode = .const_exp;
    }
    if (size_exp3 < best) {
        best = size_exp3;
        mode = .exp3_escape;
    }
    if (size_exp4 < best) {
        best = size_exp4;
        mode = .exp4_escape;
    }

    try out.ensureUnusedCapacity(gpa, best);
    switch (mode) {
        .raw => {
            out.appendAssumeCapacity(@backingInt(TileMode.raw));
            for (tile) |w| {
                var le: [2]u8 = undefined;
                std.mem.writeInt(u16, &le, w, .little);
                out.appendSliceAssumeCapacity(&le);
            }
        },
        .const_exp => {
            out.appendAssumeCapacity(@backingInt(TileMode.const_exp));
            const exp_val: u8 = if (n > 0) top_exp[0] else 0;
            out.appendAssumeCapacity(exp_val);
            for (tile) |w| out.appendAssumeCapacity(splitBf16(w).sm);
        },
        .exp3_escape => try emitPaletteTile(out, tile, .exp3_escape, 7, 3, top_exp[0..7], esc7),
        .exp4_escape => try emitPaletteTile(out, tile, .exp4_escape, 15, 4, top_exp[0..15], esc15),
    }
}

fn emitPaletteTile(
    out: *std.ArrayList(u8),
    tile: []const u16,
    mode: TileMode,
    comptime pal_len: usize,
    comptime code_bits: u4,
    palette: []const u8,
    esc_count: usize,
) !void {
    const n = tile.len;
    const esc_code: u8 = pal_len;
    var lut: [256]u8 = @splat(esc_code);
    for (palette, 0..) |e, idx| {
        if (lut[e] == esc_code) lut[e] = @intCast(idx);
    }

    out.appendAssumeCapacity(@backingInt(mode));
    out.appendSliceAssumeCapacity(palette[0..pal_len]);
    var esc_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &esc_le, @intCast(esc_count), .little);
    out.appendSliceAssumeCapacity(&esc_le);

    // Emit contiguous 8-bit sign+mantissa plane first for coalesced GPU loads.
    for (tile) |w| out.appendAssumeCapacity(splitBf16(w).sm);

    // Emit tightly packed 3-bit or 4-bit exponent selector codes.
    const code_bytes = packedBitsBytes(n, code_bits);
    const code_start = out.items.len;
    out.items.len += code_bytes;
    @memset(out.items[code_start .. code_start + code_bytes], 0);
    const codes_slice = out.items[code_start .. code_start + code_bytes];

    var written_esc: usize = 0;
    for (tile, 0..) |w, i| {
        const exp = splitBf16(w).exp;
        const code = lut[exp];
        writePackedCode(codes_slice, i, code_bits, code);
        if (code == esc_code) {
            out.appendAssumeCapacity(exp);
            written_esc += 1;
        }
    }
    std.debug.assert(written_esc == esc_count);
}

inline fn writePackedCode(buf: []u8, elem_idx: usize, comptime bits: u4, code: u8) void {
    const bit_pos = elem_idx * bits;
    const byte_idx = bit_pos >> 3;
    const shift: u3 = @intCast(bit_pos & 7);
    const val: u16 = @as(u16, code) << shift;
    buf[byte_idx] |= @truncate(val);
    if (@as(usize, shift) + bits > 8) {
        buf[byte_idx + 1] |= @truncate(val >> 8);
    }
}

inline fn readPackedCode(buf: []const u8, elem_idx: usize, comptime bits: u4) u8 {
    const bit_pos = elem_idx * bits;
    const byte_idx = bit_pos >> 3;
    const shift: u3 = @intCast(bit_pos & 7);
    const lo: u16 = buf[byte_idx];
    const hi: u16 = if (@as(usize, shift) + bits > 8) buf[byte_idx + 1] else 0;
    const word: u16 = lo | (hi << 8);
    const mask: u8 = (@as(u8, 1) << bits) - 1;
    return @as(u8, @truncate(word >> shift)) & mask;
}

fn decodeTileBytes(tile_bytes: []const u8, out: []u16) Error!void {
    if (tile_bytes.len < 1) return error.CorruptTile;
    const n = out.len;
    const mode: TileMode = switch (tile_bytes[0]) {
        0 => .raw,
        1 => .exp3_escape,
        2 => .exp4_escape,
        3 => .const_exp,
        else => return error.CorruptTile,
    };
    switch (mode) {
        .raw => {
            if (tile_bytes.len != 1 + n * 2) return error.CorruptTile;
            const raw = tile_bytes[1..];
            for (out, 0..) |*dst, i| {
                dst.* = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            }
        },
        .const_exp => {
            if (tile_bytes.len != 2 + n) return error.CorruptTile;
            const exp_val = tile_bytes[1];
            const sm_plane = tile_bytes[2..];
            for (out, sm_plane) |*dst, sm| dst.* = mergeBf16(sm, exp_val);
        },
        .exp3_escape => try decodePaletteTile(tile_bytes[1..], 7, 3, out),
        .exp4_escape => try decodePaletteTile(tile_bytes[1..], 15, 4, out),
    }
}

fn decodePaletteTile(body: []const u8, comptime pal_len: usize, comptime code_bits: u4, out: []u16) Error!void {
    const n = out.len;
    const meta_len = pal_len + 4;
    if (body.len < meta_len) return error.CorruptTile;
    const palette = body[0..pal_len];
    const esc_count: usize = std.mem.readInt(u32, body[pal_len..][0..4], .little);
    const code_bytes = packedBitsBytes(n, code_bits);
    const sm_off = meta_len;
    const code_off = std.math.add(usize, sm_off, n) catch return error.CorruptTile;
    const esc_off = std.math.add(usize, code_off, code_bytes) catch return error.CorruptTile;
    const expected_len = std.math.add(usize, esc_off, esc_count) catch return error.CorruptTile;
    if (body.len != expected_len) return error.CorruptTile;

    const sm_plane = body[sm_off..code_off];
    const codes = body[code_off..esc_off];
    const escapes = body[esc_off..expected_len];
    const rem_bits = (n * code_bits) & 7;
    if (rem_bits != 0 and (codes[code_bytes - 1] >> @intCast(rem_bits)) != 0) return error.CorruptTile;
    const esc_code: u8 = pal_len;

    var esc_cursor: usize = 0;
    for (out, 0..) |*dst, i| {
        const code = readPackedCode(codes, i, code_bits);
        const exp: u8 = if (code == esc_code) blk: {
            if (esc_cursor >= escapes.len) return error.CorruptTile;
            const e = escapes[esc_cursor];
            esc_cursor += 1;
            break :blk e;
        } else palette[code];
        dst.* = mergeBf16(sm_plane[i], exp);
    }
    if (esc_cursor != escapes.len) return error.CorruptTile;
}
