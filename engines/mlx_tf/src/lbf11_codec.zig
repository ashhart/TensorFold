//! LBF11: 100% bit-exact lossless BF16 weight codec with O(1) random tile decode and CRC32 integrity.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const magic: u32 = 0x3131_4642;
pub const format_version: u16 = 1;
pub const header_bytes: usize = 28;
pub const trailer_bytes: usize = 4;
pub const min_tile_elems: u32 = 16;
pub const max_tile_elems: u32 = 4096;
pub const default_tile_elems: u32 = 512;

pub const TileMode = enum(u8) {
    raw_u16 = 0,
    const_exp = 1,
    dict2_esc = 2,
    dict3_esc = 3,
    dict4_esc = 4,
};

pub const CodecError = error{
    InvalidTileConfig,
    SizeOverflow,
    BadMagic,
    UnsupportedVersion,
    UnsupportedFlags,
    PayloadTooShort,
    PayloadLengthMismatch,
    ChecksumMismatch,
    CorruptIndex,
    InvalidTileMode,
    CorruptTile,
    TileOutOfRange,
    OutputLengthMismatch,
};

pub const Error = CodecError || Allocator.Error;

pub const Header = struct {
    tile_elems: u32,
    total_elems: u64,
    tile_count: u32,

    pub fn write(h: Header, out: *[header_bytes]u8) void {
        std.mem.writeInt(u32, out[0..4], magic, .little);
        std.mem.writeInt(u16, out[4..6], format_version, .little);
        std.mem.writeInt(u16, out[6..8], 0, .little);
        std.mem.writeInt(u32, out[8..12], h.tile_elems, .little);
        std.mem.writeInt(u64, out[12..20], h.total_elems, .little);
        std.mem.writeInt(u32, out[20..24], h.tile_count, .little);
        std.mem.writeInt(u32, out[24..28], 0, .little);
    }

    pub fn read(bytes: []const u8) CodecError!Header {
        if (bytes.len < header_bytes + trailer_bytes) return error.PayloadTooShort;
        if (std.mem.readInt(u32, bytes[0..4], .little) != magic) return error.BadMagic;
        if (std.mem.readInt(u16, bytes[4..6], .little) != format_version) return error.UnsupportedVersion;
        if (std.mem.readInt(u16, bytes[6..8], .little) != 0) return error.UnsupportedFlags;
        if (std.mem.readInt(u32, bytes[24..28], .little) != 0) return error.UnsupportedFlags;
        const tile_elems = std.mem.readInt(u32, bytes[8..12], .little);
        try validateTileElems(tile_elems);
        const total_elems = std.mem.readInt(u64, bytes[12..20], .little);
        const tile_count = std.mem.readInt(u32, bytes[20..24], .little);
        const expected_tiles = try computeTileCount(total_elems, tile_elems);
        if (tile_count != expected_tiles) return error.CorruptIndex;
        return .{ .tile_elems = tile_elems, .total_elems = total_elems, .tile_count = tile_count };
    }
};

/// Bijective split of a BF16 word into its 8-bit exponent and packed (sign << 7 | mantissa) byte.
pub inline fn splitBf16(word: u16) struct { exp: u8, sm: u8 } {
    const exp: u8 = @truncate(word >> 7);
    const sm: u8 = @as(u8, @truncate((word >> 8) & 0x80)) | @as(u8, @truncate(word & 0x7F));
    return .{ .exp = exp, .sm = sm };
}

/// Exact inverse of `splitBf16` across all 65,536 u16 bit patterns.
pub inline fn joinBf16(exp: u8, sm: u8) u16 {
    return (@as(u16, sm & 0x80) << 8) | (@as(u16, exp) << 7) | @as(u16, sm & 0x7F);
}

pub fn validateTileElems(tile_elems: u32) CodecError!void {
    if (tile_elems < min_tile_elems or tile_elems > max_tile_elems or (tile_elems % 8) != 0) {
        return error.InvalidTileConfig;
    }
}

pub fn computeTileCount(total_elems: u64, tile_elems: u32) CodecError!u32 {
    try validateTileElems(tile_elems);
    if (total_elems == 0) return 0;
    const te: u64 = tile_elems;
    const tiles_u64 = (total_elems - 1) / te + 1;
    if (tiles_u64 > std.math.maxInt(u32)) return error.SizeOverflow;
    return @intCast(tiles_u64);
}

fn codeBytes(elem_count: usize, bits: u32) usize {
    return (elem_count * @as(usize, bits) + 7) / 8;
}

fn dictSizeForMode(mode: TileMode) usize {
    return switch (mode) {
        .dict2_esc => 3,
        .dict3_esc => 7,
        .dict4_esc => 15,
        else => 0,
    };
}

fn codeBitsForMode(mode: TileMode) u32 {
    return switch (mode) {
        .dict2_esc => 2,
        .dict3_esc => 3,
        .dict4_esc => 4,
        else => 0,
    };
}

const ExpRank = struct {
    exp: u8,
    count: u16,
};

fn rankExponents(words: []const u16, ranked_out: *[256]ExpRank) usize {
    var counts: [256]u16 = @splat(0);
    for (words) |w| {
        counts[splitBf16(w).exp] += 1;
    }
    var distinct: usize = 0;
    for (counts, 0..) |c, e| {
        if (c > 0) {
            ranked_out[distinct] = .{ .exp = @intCast(e), .count = c };
            distinct += 1;
        }
    }
    const Ctx = struct {
        fn lessThan(_: void, a: ExpRank, b: ExpRank) bool {
            if (a.count != b.count) return a.count > b.count;
            return a.exp < b.exp;
        }
    };
    std.mem.sort(ExpRank, ranked_out[0..distinct], {}, Ctx.lessThan);
    return distinct;
}

fn writePackedCodes(codes: []const u8, bits: u32, out: []u8) void {
    @memset(out, 0);
    var bit_pos: usize = 0;
    for (codes) |c| {
        const byte_idx = bit_pos >> 3;
        const shift: u3 = @intCast(bit_pos & 7);
        const val: u16 = @as(u16, c) << shift;
        out[byte_idx] |= @truncate(val);
        if (byte_idx + 1 < out.len) {
            out[byte_idx + 1] |= @truncate(val >> 8);
        }
        bit_pos += bits;
    }
}

fn readPackedCode(buf: []const u8, bit_pos: usize, bits: u32) u8 {
    const byte_idx = bit_pos >> 3;
    const shift: u3 = @intCast(bit_pos & 7);
    const lo: u16 = buf[byte_idx];
    const hi: u16 = if (byte_idx + 1 < buf.len) buf[byte_idx + 1] else 0;
    const mask: u16 = (@as(u16, 1) << @intCast(bits)) - 1;
    return @truncate(((lo | (hi << 8)) >> shift) & mask);
}

fn checkTrailingPadBitsZero(buf: []const u8, total_bits: usize) CodecError!void {
    const rem: u3 = @intCast(total_bits & 7);
    if (rem == 0 or buf.len == 0) return;
    const pad_mask: u8 = @as(u8, 0xFF) << rem;
    if ((buf[buf.len - 1] & pad_mask) != 0) return error.CorruptTile;
}

fn encodedDictBytes(elem_count: usize, mode: TileMode, esc_count: usize) usize {
    return 1 + dictSizeForMode(mode) + 2 + codeBytes(elem_count, codeBitsForMode(mode)) + esc_count + elem_count;
}

fn encodeTileInto(words: []const u16, out: *std.ArrayList(u8), gpa: Allocator) Error!void {
    const n = words.len;
    var ranked: [256]ExpRank = undefined;
    const distinct = rankExponents(words, &ranked);

    const raw_len = 1 + n * 2;
    var best_mode: TileMode = .raw_u16;
    var best_len: usize = raw_len;
    var best_esc: usize = 0;

    if (distinct == 1) {
        const const_len = 1 + 1 + n;
        if (const_len < best_len) {
            best_mode = .const_exp;
            best_len = const_len;
        }
    }

    inline for (.{ TileMode.dict2_esc, TileMode.dict3_esc, TileMode.dict4_esc }) |mode| {
        const k = @min(distinct, dictSizeForMode(mode));
        var covered: usize = 0;
        for (ranked[0..k]) |r| covered += r.count;
        const esc = n - covered;
        const cand_len = encodedDictBytes(n, mode, esc);
        if (cand_len < best_len) {
            best_mode = mode;
            best_len = cand_len;
            best_esc = esc;
        }
    }

    const start = out.items.len;
    try out.resize(gpa, start + best_len);
    const dst = out.items[start..];
    dst[0] = @backingInt(best_mode);

    switch (best_mode) {
        .raw_u16 => {
            for (words, 0..) |w, i| {
                std.mem.writeInt(u16, dst[1 + i * 2 ..][0..2], w, .little);
            }
        },
        .const_exp => {
            dst[1] = ranked[0].exp;
            for (words, 0..) |w, i| {
                dst[2 + i] = splitBf16(w).sm;
            }
        },
        .dict2_esc, .dict3_esc, .dict4_esc => {
            const dsize = dictSizeForMode(best_mode);
            const bits = codeBitsForMode(best_mode);
            const esc_code: u8 = @intCast(dsize);
            var lut: [256]u8 = @splat(esc_code);
            var dict: [15]u8 = @splat(0);
            const k = @min(distinct, dsize);
            for (0..k) |j| {
                dict[j] = ranked[j].exp;
                lut[ranked[j].exp] = @intCast(j);
            }
            @memcpy(dst[1 .. 1 + dsize], dict[0..dsize]);
            std.mem.writeInt(u16, dst[1 + dsize ..][0..2], @intCast(best_esc), .little);

            const cb = codeBytes(n, bits);
            const codes_off = 1 + dsize + 2;
            const esc_off = codes_off + cb;
            const sm_off = esc_off + best_esc;

            var code_scratch: [max_tile_elems]u8 = undefined;
            var esc_i: usize = 0;
            for (words, 0..) |w, i| {
                const sp = splitBf16(w);
                const code = lut[sp.exp];
                code_scratch[i] = code;
                if (code == esc_code) {
                    dst[esc_off + esc_i] = sp.exp;
                    esc_i += 1;
                }
                dst[sm_off + i] = sp.sm;
            }
            writePackedCodes(code_scratch[0..n], bits, dst[codes_off .. codes_off + cb]);
        },
    }
}

/// Encodes a slice of BF16 words into a self-describing, CRC32-sealed LBF11 container.
pub fn encode(gpa: Allocator, words: []const u16, tile_elems: u32) Error![]u8 {
    try validateTileElems(tile_elems);
    const tile_count = try computeTileCount(words.len, tile_elems);
    const index_entries = @as(usize, tile_count) + 1;
    const index_bytes = std.math.mul(usize, index_entries, @sizeOf(u64)) catch return error.SizeOverflow;

    var offsets = try gpa.alloc(u64, index_entries);
    defer gpa.free(offsets);

    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(gpa);
    const reserve = std.math.mul(usize, words.len, 2) catch return error.SizeOverflow;
    try payload.ensureTotalCapacity(gpa, reserve / 2 + 64);

    offsets[0] = 0;
    const te: usize = tile_elems;
    for (0..tile_count) |ti| {
        const lo = ti * te;
        const hi = @min(lo + te, words.len);
        try encodeTileInto(words[lo..hi], &payload, gpa);
        offsets[ti + 1] = payload.items.len;
    }

    const total_no_crc = std.math.add(
        usize,
        std.math.add(usize, header_bytes, index_bytes) catch return error.SizeOverflow,
        payload.items.len,
    ) catch return error.SizeOverflow;
    const total_len = std.math.add(usize, total_no_crc, trailer_bytes) catch return error.SizeOverflow;

    const out = try gpa.alloc(u8, total_len);
    const hdr: Header = .{
        .tile_elems = tile_elems,
        .total_elems = words.len,
        .tile_count = tile_count,
    };
    hdr.write(out[0..header_bytes]);
    var pos: usize = header_bytes;
    for (offsets) |off| {
        std.mem.writeInt(u64, out[pos..][0..8], off, .little);
        pos += 8;
    }
    @memcpy(out[pos .. pos + payload.items.len], payload.items);
    pos += payload.items.len;

    const crc = std.hash.Crc32.hash(out[0..pos]);
    std.mem.writeInt(u32, out[pos..][0..4], crc, .little);
    return out;
}

/// Validated zero-copy view over an LBF11 container supporting O(1) random tile decode.
pub const ContainerView = struct {
    header: Header,
    index_bytes: []const u8,
    payload: []const u8,

    /// Validates header, index monotonicity, exact byte length, and IEEE CRC32 trailer.
    pub fn open(bytes: []const u8) CodecError!ContainerView {
        const hdr = try Header.read(bytes);
        const stored_crc = std.mem.readInt(u32, bytes[bytes.len - trailer_bytes ..][0..4], .little);
        const actual_crc = std.hash.Crc32.hash(bytes[0 .. bytes.len - trailer_bytes]);
        if (stored_crc != actual_crc) return error.ChecksumMismatch;

        const index_entries = @as(usize, hdr.tile_count) + 1;
        const idx_len = std.math.mul(usize, index_entries, @sizeOf(u64)) catch return error.SizeOverflow;
        const payload_start = std.math.add(usize, header_bytes, idx_len) catch return error.SizeOverflow;
        if (bytes.len < payload_start + trailer_bytes) return error.PayloadTooShort;

        const payload_end = bytes.len - trailer_bytes;
        const payload = bytes[payload_start..payload_end];
        const index_slice = bytes[header_bytes..payload_start];

        const first_off = std.mem.readInt(u64, index_slice[0..8], .little);
        if (first_off != 0) return error.CorruptIndex;
        var prev_off: u64 = 0;
        for (1..index_entries) |i| {
            const off = std.mem.readInt(u64, index_slice[i * 8 ..][0..8], .little);
            if (off <= prev_off or off > payload.len) return error.CorruptIndex;
            prev_off = off;
        }
        if (prev_off != payload.len) return error.PayloadLengthMismatch;

        return .{
            .header = hdr,
            .index_bytes = index_slice,
            .payload = payload,
        };
    }

    pub fn tileLen(v: ContainerView, tile_idx: u32) CodecError!usize {
        if (tile_idx >= v.header.tile_count) return error.TileOutOfRange;
        const start = @as(u64, tile_idx) * @as(u64, v.header.tile_elems);
        const rem = v.header.total_elems - start;
        return @intCast(@min(rem, @as(u64, v.header.tile_elems)));
    }

    /// Returns the raw encoded byte slice for `tile_idx` in O(1) time.
    pub fn tileBytes(v: ContainerView, tile_idx: u32) CodecError![]const u8 {
        if (tile_idx >= v.header.tile_count) return error.TileOutOfRange;
        const idx: usize = tile_idx;
        const lo_u64 = std.mem.readInt(u64, v.index_bytes[idx * 8 ..][0..8], .little);
        const hi_u64 = std.mem.readInt(u64, v.index_bytes[(idx + 1) * 8 ..][0..8], .little);
        if (lo_u64 >= hi_u64 or hi_u64 > v.payload.len) return error.CorruptIndex;
        return v.payload[@intCast(lo_u64)..@intCast(hi_u64)];
    }

    /// Decodes a single tile in O(1) random-access time with exact bit-for-bit reconstruction.
    pub fn decodeTile(v: ContainerView, tile_idx: u32, out: []u16) CodecError!void {
        const n = try v.tileLen(tile_idx);
        if (out.len != n) return error.OutputLengthMismatch;
        const src = try v.tileBytes(tile_idx);
        try decodeTileBytes(src, out);
    }

    /// Decodes the entire container into `out` (length must match `header.total_elems`).
    pub fn decodeAllInto(v: ContainerView, out: []u16) CodecError!void {
        if (out.len != v.header.total_elems) return error.OutputLengthMismatch;
        const te: usize = v.header.tile_elems;
        for (0..v.header.tile_count) |ti| {
            const lo = ti * te;
            const n = try v.tileLen(@intCast(ti));
            try v.decodeTile(@intCast(ti), out[lo .. lo + n]);
        }
    }

    pub fn decodeAll(v: ContainerView, gpa: Allocator) Error![]u16 {
        if (v.header.total_elems > std.math.maxInt(usize)) return error.SizeOverflow;
        const out = try gpa.alloc(u16, @intCast(v.header.total_elems));
        errdefer gpa.free(out);
        try v.decodeAllInto(out);
        return out;
    }
};

fn decodeTileBytes(src: []const u8, out: []u16) CodecError!void {
    if (src.len == 0) return error.CorruptTile;
    const n = out.len;
    const mode = std.enums.fromInt(TileMode, src[0]) orelse return error.InvalidTileMode;

    switch (mode) {
        .raw_u16 => {
            if (src.len != 1 + n * 2) return error.CorruptTile;
            for (0..n) |i| {
                out[i] = std.mem.readInt(u16, src[1 + i * 2 ..][0..2], .little);
            }
        },
        .const_exp => {
            if (src.len != 2 + n) return error.CorruptTile;
            const exp = src[1];
            for (0..n) |i| {
                out[i] = joinBf16(exp, src[2 + i]);
            }
        },
        .dict2_esc, .dict3_esc, .dict4_esc => {
            const dsize = dictSizeForMode(mode);
            const bits = codeBitsForMode(mode);
            const esc_code: u8 = @intCast(dsize);
            if (src.len < 1 + dsize + 2) return error.CorruptTile;
            const dict = src[1 .. 1 + dsize];
            const esc_count: usize = std.mem.readInt(u16, src[1 + dsize ..][0..2], .little);
            if (esc_count > n) return error.CorruptTile;

            const cb = codeBytes(n, bits);
            const expected_len = encodedDictBytes(n, mode, esc_count);
            if (src.len != expected_len) return error.CorruptTile;

            const codes_off = 1 + dsize + 2;
            const esc_off = codes_off + cb;
            const sm_off = esc_off + esc_count;
            const codes_buf = src[codes_off .. codes_off + cb];
            try checkTrailingPadBitsZero(codes_buf, n * @as(usize, bits));

            var esc_i: usize = 0;
            for (0..n) |i| {
                const code = readPackedCode(codes_buf, i * @as(usize, bits), bits);
                const exp: u8 = if (code == esc_code) blk: {
                    if (esc_i >= esc_count) return error.CorruptTile;
                    const e = src[esc_off + esc_i];
                    esc_i += 1;
                    break :blk e;
                } else dict[code];
                out[i] = joinBf16(exp, src[sm_off + i]);
            }
            if (esc_i != esc_count) return error.CorruptTile;
        },
    }
}

/// Computes exact compression savings in basis points (10000 = 100%) using pure integer math.
pub fn savingsBps(raw_bytes: u64, encoded_bytes: u64) u64 {
    if (raw_bytes == 0 or encoded_bytes >= raw_bytes) return 0;
    const saved: u128 = raw_bytes - encoded_bytes;
    return @intCast((saved * 10_000) / @as(u128, raw_bytes));
}
