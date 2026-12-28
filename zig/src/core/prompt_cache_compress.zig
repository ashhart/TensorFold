//! Live lossless KV snapshot payload codec wrapping kv_compress_lossless with CRC-32 integrity and literal fallback.
const std = @import("std");
const Allocator = std.mem.Allocator;
const kv = @import("kv_compress_lossless");
const Crc32 = std.hash.Crc32;

pub const magic: [4]u8 = "TFKC".*;
pub const version: u16 = 1;
pub const header_bytes: usize = 28;
pub const chunk_header_bytes: usize = 6;
pub const min_compress_bytes: usize = 128;
pub const max_chunk_bytes: usize = kv.max_page_bytes;
pub const max_encoded_chunk_bytes: usize = max_chunk_bytes + 512;

pub const Dtype = enum(u8) {
    auto = 0,
    bf16 = 1,
    fp16 = 2,
    fp32 = 3,
};

pub const ChunkKind = enum(u8) {
    raw = 0,
    bf16 = 1,
    fp16 = 2,
    fp32_split = 3,
};

/// Number of `kv.encodePage` calls performed by `encodeChunk`; populated only in test builds.
pub var page_encodes: if (@import("builtin").is_test) usize else void = if (@import("builtin").is_test) 0 else {};

inline fn noteEncodePage() void {
    if (@import("builtin").is_test) page_encodes += 1;
}

pub const Error = error{
    OutOfMemory,
    TruncatedFrame,
    InvalidMagic,
    UnsupportedVersion,
    InvalidHeader,
    FrameChecksumMismatch,
    RawChecksumMismatch,
    LengthMismatch,
    CorruptChunk,
    OutputTooSmall,
};

pub const Header = struct {
    version: u16,
    encoding: u8,
    dtype: Dtype,
    raw_len: u64,
    chunk_count: u32,
    raw_crc32: u32,
    frame_crc32: u32,
};

pub const StoredPayload = struct {
    data: []u8,
    raw_len: usize,
    raw_crc32: u32,
    compressed: bool,
    dtype: Dtype,

    pub fn encode(gpa: Allocator, raw: []const u8, dtype: Dtype, enable: bool) Allocator.Error!StoredPayload {
        const raw_crc = crc32(raw);
        if (enable) {
            if (try encodeCompressed(gpa, raw, dtype)) |comp| {
                return .{ .data = comp, .raw_len = raw.len, .raw_crc32 = raw_crc, .compressed = true, .dtype = dtype };
            }
        }
        const copy = try gpa.dupe(u8, raw);
        return .{ .data = copy, .raw_len = raw.len, .raw_crc32 = raw_crc, .compressed = false, .dtype = dtype };
    }

    pub fn encodeOwned(gpa: Allocator, raw: []u8, dtype: Dtype, enable: bool) Allocator.Error!StoredPayload {
        const raw_crc = crc32(raw);
        if (enable) {
            if (try encodeCompressed(gpa, raw, dtype)) |comp| {
                gpa.free(raw);
                return .{ .data = comp, .raw_len = raw.len, .raw_crc32 = raw_crc, .compressed = true, .dtype = dtype };
            }
        }
        return .{ .data = raw, .raw_len = raw.len, .raw_crc32 = raw_crc, .compressed = false, .dtype = dtype };
    }

    pub fn deinit(self: *StoredPayload, gpa: Allocator) void {
        gpa.free(self.data);
        self.* = .{ .data = &.{}, .raw_len = 0, .raw_crc32 = 0, .compressed = false, .dtype = .auto };
    }

    pub fn storedBytes(self: *const StoredPayload) usize {
        return self.data.len;
    }

    /// Verifies integrity and restores exact raw bytes into `out`; clears `out` on any corruption.
    pub fn restoreInto(self: *const StoredPayload, out: []u8) Error!void {
        errdefer @memset(out, 0);
        if (out.len != self.raw_len) return error.LengthMismatch;
        if (self.compressed) {
            const decoded = try decodeInto(self.data, out);
            if (decoded != self.raw_len) return error.LengthMismatch;
            if (crc32(out) != self.raw_crc32) return error.RawChecksumMismatch;
            return;
        }
        if (self.data.len != self.raw_len) return error.LengthMismatch;
        if (crc32(self.data) != self.raw_crc32) return error.RawChecksumMismatch;
        @memcpy(out, self.data);
    }

    pub fn restoreAlloc(self: *const StoredPayload, gpa: Allocator) Error![]u8 {
        const out = try gpa.alloc(u8, self.raw_len);
        errdefer gpa.free(out);
        try self.restoreInto(out);
        return out;
    }
};

pub fn enabledFromEnv(default: bool) bool {
    return @import("sys").environment.read(bool, "TF_KV_COMPRESS_LOSSLESS", default) catch default;
}

pub fn crc32(bytes: []const u8) u32 {
    return Crc32.hash(bytes);
}

pub fn isCompressedFrame(bytes: []const u8) bool {
    return bytes.len >= header_bytes and std.mem.eql(u8, bytes[0..4], &magic);
}

fn frameCrc32(header_prefix: *const [24]u8, body: []const u8) u32 {
    var h = Crc32.init();
    h.update(header_prefix);
    h.update(body);
    return h.final();
}

pub fn chunkTagFor(index: u32, raw_len: u64) u64 {
    return chunkTag(index, raw_len);
}

fn chunkTag(index: u32, raw_len: u64) u64 {
    var buf: [12]u8 = undefined;
    std.mem.writeInt(u32, buf[0..4], index, .little);
    std.mem.writeInt(u64, buf[4..12], raw_len, .little);
    return std.hash.Wyhash.hash(0x5446_4b43_0001, &buf);
}

/// Parses a `TFKC` v1 header before streaming body chunks; caller verifies `frame_crc32` and `raw_crc32`.
pub fn parseHeaderUnverified(encoded: *const [header_bytes]u8) Error!Header {
    if (!std.mem.eql(u8, encoded[0..4], &magic)) return error.InvalidMagic;
    const ver = std.mem.readInt(u16, encoded[4..6], .little);
    if (ver != version) return error.UnsupportedVersion;
    const encoding = encoded[6];
    if (encoding != 1) return error.InvalidHeader;
    const dtype = std.enums.fromInt(Dtype, encoded[7]) orelse return error.InvalidHeader;
    const raw_len = std.mem.readInt(u64, encoded[8..16], .little);
    const chunk_count = std.mem.readInt(u32, encoded[16..20], .little);
    const raw_crc = std.mem.readInt(u32, encoded[20..24], .little);
    const frame_crc = std.mem.readInt(u32, encoded[24..28], .little);
    if (raw_len == 0 or chunk_count == 0) return error.InvalidHeader;
    return .{
        .version = ver,
        .encoding = encoding,
        .dtype = dtype,
        .raw_len = raw_len,
        .chunk_count = chunk_count,
        .raw_crc32 = raw_crc,
        .frame_crc32 = frame_crc,
    };
}

pub fn readHeader(encoded: []const u8) Error!Header {
    if (encoded.len < header_bytes) return error.TruncatedFrame;
    const hdr = try parseHeaderUnverified(encoded[0..header_bytes]);
    const actual_crc = frameCrc32(encoded[0..24], encoded[header_bytes..]);
    if (actual_crc != hdr.frame_crc32) return error.FrameChecksumMismatch;
    return hdr;
}

fn writeHeader(dst: []u8, dtype: Dtype, raw_len: u64, chunk_count: u32, raw_crc: u32) void {
    dst[0..4].* = magic;
    std.mem.writeInt(u16, dst[4..6], version, .little);
    dst[6] = 1;
    dst[7] = @backingInt(dtype);
    std.mem.writeInt(u64, dst[8..16], raw_len, .little);
    std.mem.writeInt(u32, dst[16..20], chunk_count, .little);
    std.mem.writeInt(u32, dst[20..24], raw_crc, .little);
    const fcrc = frameCrc32(dst[0..24], dst[header_bytes..]);
    std.mem.writeInt(u32, dst[24..28], fcrc, .little);
}

const Scratch = struct {
    enc_a: []u8,
    enc_b: []u8,
    enc_c: []u8,
    hi: []u8,
    lo: []u8,

    fn init(gpa: Allocator) Allocator.Error!Scratch {
        const cap = kv.HEADER_BYTES + max_chunk_bytes;
        const half = max_chunk_bytes / 2;
        const enc_a = try gpa.alloc(u8, cap);
        errdefer gpa.free(enc_a);
        const enc_b = try gpa.alloc(u8, cap);
        errdefer gpa.free(enc_b);
        const enc_c = try gpa.alloc(u8, cap);
        errdefer gpa.free(enc_c);
        const hi = try gpa.alloc(u8, half);
        errdefer gpa.free(hi);
        const lo = try gpa.alloc(u8, half);
        return .{ .enc_a = enc_a, .enc_b = enc_b, .enc_c = enc_c, .hi = hi, .lo = lo };
    }

    fn deinit(s: Scratch, gpa: Allocator) void {
        gpa.free(s.enc_a);
        gpa.free(s.enc_b);
        gpa.free(s.enc_c);
        gpa.free(s.hi);
        gpa.free(s.lo);
    }
};

fn encodeFp32Split(src: []const u8, tag: u64, scratch: Scratch, enc_hi: []u8, enc_lo: []u8, hi_out: *usize, lo_out: *usize) bool {
    if (src.len < 4 or src.len % 4 != 0) return false;
    const count = src.len / 4;
    const half_bytes = count * 2;
    const hi = scratch.hi[0..half_bytes];
    const lo = scratch.lo[0..half_bytes];
    for (0..count) |i| {
        lo[2 * i] = src[4 * i];
        lo[2 * i + 1] = src[4 * i + 1];
        hi[2 * i] = src[4 * i + 2];
        hi[2 * i + 1] = src[4 * i + 3];
    }
    noteEncodePage();
    const r_hi = kv.encodePage(hi, .bf16, tag, enc_hi) catch return false;
    noteEncodePage();
    const r_lo = kv.encodePage(lo, .bf16, tag ^ 0x55aa_55aa_55aa_55aa, enc_lo) catch return false;
    hi_out.* = r_hi.encoded_bytes;
    lo_out.* = r_lo.encoded_bytes;
    return 4 + r_hi.encoded_bytes + r_lo.encoded_bytes < src.len;
}

fn appendChunkHeader(out: *std.ArrayList(u8), gpa: Allocator, kind: ChunkKind, stored_len: usize) !void {
    var hdr: [chunk_header_bytes]u8 = undefined;
    hdr[0] = @backingInt(kind);
    hdr[1] = 0;
    std.mem.writeInt(u32, hdr[2..6], @intCast(stored_len), .little);
    try out.appendSlice(gpa, &hdr);
}

fn encodeChunk(out: *std.ArrayList(u8), gpa: Allocator, src: []const u8, dtype: Dtype, tag: u64, scratch: Scratch) !void {
    if (src.len >= 2 and src.len % 2 == 0) {
        switch (dtype) {
            .bf16, .fp16 => {
                const kv_dt: kv.KvDtype = if (dtype == .bf16) .bf16 else .fp16;
                noteEncodePage();
                if (kv.encodePage(src, kv_dt, tag, scratch.enc_a)) |rcpt| {
                    if (rcpt.encoded_bytes < src.len) {
                        const kind: ChunkKind = if (dtype == .bf16) .bf16 else .fp16;
                        try appendChunkHeader(out, gpa, kind, rcpt.encoded_bytes);
                        try out.appendSlice(gpa, scratch.enc_a[0..rcpt.encoded_bytes]);
                        return;
                    }
                } else |_| {}
            },
            .fp32 => {
                var hi_len: usize = 0;
                var lo_len: usize = 0;
                if (encodeFp32Split(src, tag, scratch, scratch.enc_a, scratch.enc_b, &hi_len, &lo_len)) {
                    try appendChunkHeader(out, gpa, .fp32_split, 4 + hi_len + lo_len);
                    var len_buf: [4]u8 = undefined;
                    std.mem.writeInt(u32, &len_buf, @intCast(hi_len), .little);
                    try out.appendSlice(gpa, &len_buf);
                    try out.appendSlice(gpa, scratch.enc_a[0..hi_len]);
                    try out.appendSlice(gpa, scratch.enc_b[0..lo_len]);
                    return;
                }
            },
            .auto => {
                const bf_plan = kv.exp_pack.plan(src, .bf16);
                const fp_plan = kv.exp_pack.plan(src, .fp16);
                const prefer: kv.KvDtype = if (fp_plan.payload_len < bf_plan.payload_len) .fp16 else .bf16;
                var best_kind: ChunkKind = .raw;
                var best_len: usize = src.len;
                var best_16_len: usize = 0;
                noteEncodePage();
                if (kv.encodePage(src, prefer, tag, scratch.enc_a)) |rcpt| {
                    if (rcpt.encoded_bytes < best_len) {
                        best_len = rcpt.encoded_bytes;
                        best_16_len = rcpt.encoded_bytes;
                        best_kind = if (prefer == .bf16) .bf16 else .fp16;
                    }
                } else |_| {}
                if (best_len * 100 > src.len * 85 and src.len >= 256 and src.len % 4 == 0) {
                    var hi_len: usize = 0;
                    var lo_len: usize = 0;
                    if (encodeFp32Split(src, tag, scratch, scratch.enc_b, scratch.enc_c, &hi_len, &lo_len) and 4 + hi_len + lo_len < best_len) {
                        try appendChunkHeader(out, gpa, .fp32_split, 4 + hi_len + lo_len);
                        var len_buf: [4]u8 = undefined;
                        std.mem.writeInt(u32, &len_buf, @intCast(hi_len), .little);
                        try out.appendSlice(gpa, &len_buf);
                        try out.appendSlice(gpa, scratch.enc_b[0..hi_len]);
                        try out.appendSlice(gpa, scratch.enc_c[0..lo_len]);
                        return;
                    }
                }
                if (best_kind != .raw) {
                    try appendChunkHeader(out, gpa, best_kind, best_16_len);
                    try out.appendSlice(gpa, scratch.enc_a[0..best_16_len]);
                    return;
                }
            },
        }
    }
    try appendChunkHeader(out, gpa, .raw, src.len);
    try out.appendSlice(gpa, src);
}

/// Losslessly compresses `raw` via kv_compress_lossless; returns null when incompressible (strictly < raw.len).
pub fn encodeCompressed(gpa: Allocator, raw: []const u8, dtype: Dtype) Allocator.Error!?[]u8 {
    if (raw.len < min_compress_bytes) return null;
    const scratch = try Scratch.init(gpa);
    defer scratch.deinit(gpa);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.resize(gpa, header_bytes);
    var offset: usize = 0;
    var chunk_index: u32 = 0;
    while (offset < raw.len) {
        const rem = raw.len - offset;
        var take = @min(rem, max_chunk_bytes);
        if (take > 2 and take % 2 != 0) take -= 1;
        const tag = chunkTag(chunk_index, raw.len);
        try encodeChunk(&out, gpa, raw[offset .. offset + take], dtype, tag, scratch);
        if (out.items.len >= raw.len) return null;
        offset += take;
        chunk_index += 1;
    }
    writeHeader(out.items, dtype, raw.len, chunk_index, crc32(raw));
    return try out.toOwnedSlice(gpa);
}

/// Decodes one verified `TFKC` chunk into `out_tail` using caller-owned bounded scratch buffers.
pub fn decodeChunkSlice(
    kind: ChunkKind,
    payload: []const u8,
    tag: u64,
    out_tail: []u8,
    hi_buf: *[max_chunk_bytes / 2]u8,
    lo_buf: *[max_chunk_bytes / 2]u8,
) Error!usize {
    return decodeChunk(kind, payload, tag, out_tail, hi_buf, lo_buf);
}

fn decodeChunk(
    kind: ChunkKind,
    payload: []const u8,
    tag: u64,
    out_tail: []u8,
    hi_buf: *[max_chunk_bytes / 2]u8,
    lo_buf: *[max_chunk_bytes / 2]u8,
) Error!usize {
    switch (kind) {
        .raw => {
            if (payload.len > out_tail.len) return error.OutputTooSmall;
            @memcpy(out_tail[0..payload.len], payload);
            return payload.len;
        },
        .bf16, .fp16 => {
            const dt: kv.KvDtype = if (kind == .bf16) .bf16 else .fp16;
            const rcpt = kv.decodePage(payload, dt, tag, out_tail) catch return error.CorruptChunk;
            return rcpt.raw_bytes;
        },
        .fp32_split => {
            if (payload.len < 4) return error.CorruptChunk;
            const hi_len = std.mem.readInt(u32, payload[0..4], .little);
            if (hi_len == 0 or 4 + @as(usize, hi_len) >= payload.len) return error.CorruptChunk;
            const hi_frame = payload[4 .. 4 + hi_len];
            const lo_frame = payload[4 + hi_len ..];
            const r_hi = kv.decodePage(hi_frame, .bf16, tag, hi_buf) catch return error.CorruptChunk;
            const r_lo = kv.decodePage(lo_frame, .bf16, tag ^ 0x55aa_55aa_55aa_55aa, lo_buf) catch return error.CorruptChunk;
            if (r_hi.raw_bytes != r_lo.raw_bytes or r_hi.raw_bytes % 2 != 0) return error.CorruptChunk;
            const total = r_hi.raw_bytes * 2;
            if (total > out_tail.len) return error.OutputTooSmall;
            const count = r_hi.raw_bytes / 2;
            for (0..count) |i| {
                out_tail[4 * i] = lo_buf[2 * i];
                out_tail[4 * i + 1] = lo_buf[2 * i + 1];
                out_tail[4 * i + 2] = hi_buf[2 * i];
                out_tail[4 * i + 3] = hi_buf[2 * i + 1];
            }
            return total;
        },
    }
}

/// Verifies frame CRC-32, per-chunk kv_compress_lossless SHA-256 + canonical encoding, and final raw CRC-32.
pub fn decodeInto(encoded: []const u8, out: []u8) Error!usize {
    errdefer @memset(out, 0);
    const hdr = try readHeader(encoded);
    if (hdr.raw_len > out.len) return error.OutputTooSmall;
    var hi_buf: [max_chunk_bytes / 2]u8 = undefined;
    var lo_buf: [max_chunk_bytes / 2]u8 = undefined;
    var cursor: usize = header_bytes;
    var written: usize = 0;
    for (0..hdr.chunk_count) |idx| {
        if (encoded.len - cursor < chunk_header_bytes) return error.TruncatedFrame;
        const kind = std.enums.fromInt(ChunkKind, encoded[cursor]) orelse return error.CorruptChunk;
        if (encoded[cursor + 1] != 0) return error.CorruptChunk;
        const stored_len = std.mem.readInt(u32, encoded[cursor + 2 ..][0..4], .little);
        cursor += chunk_header_bytes;
        if (stored_len == 0 or stored_len > encoded.len - cursor) return error.TruncatedFrame;
        const payload = encoded[cursor .. cursor + stored_len];
        cursor += stored_len;
        const tag = chunkTag(@intCast(idx), hdr.raw_len);
        const n = try decodeChunk(kind, payload, tag, out[written..], &hi_buf, &lo_buf);
        written += n;
    }
    if (cursor != encoded.len or written != hdr.raw_len) return error.LengthMismatch;
    if (crc32(out[0..written]) != hdr.raw_crc32) return error.RawChecksumMismatch;
    return written;
}

/// Verifies the full frame CRC-32 and decodes only enough leading chunks to populate `out`.
pub fn decodePrefix(encoded: []const u8, out: []u8) Error!void {
    errdefer @memset(out, 0);
    const hdr = try readHeader(encoded);
    if (out.len > hdr.raw_len) return error.LengthMismatch;
    if (out.len == 0) return;
    var hi_buf: [max_chunk_bytes / 2]u8 = undefined;
    var lo_buf: [max_chunk_bytes / 2]u8 = undefined;
    var chunk_out: [max_chunk_bytes]u8 = undefined;
    var cursor: usize = header_bytes;
    var filled: usize = 0;
    for (0..hdr.chunk_count) |idx| {
        if (encoded.len - cursor < chunk_header_bytes) return error.TruncatedFrame;
        const kind = std.enums.fromInt(ChunkKind, encoded[cursor]) orelse return error.CorruptChunk;
        if (encoded[cursor + 1] != 0) return error.CorruptChunk;
        const stored_len = std.mem.readInt(u32, encoded[cursor + 2 ..][0..4], .little);
        cursor += chunk_header_bytes;
        if (stored_len == 0 or stored_len > encoded.len - cursor) return error.TruncatedFrame;
        const payload = encoded[cursor .. cursor + stored_len];
        cursor += stored_len;
        const tag = chunkTag(@intCast(idx), hdr.raw_len);
        const n = try decodeChunk(kind, payload, tag, &chunk_out, &hi_buf, &lo_buf);
        const need = @min(n, out.len - filled);
        @memcpy(out[filled .. filled + need], chunk_out[0..need]);
        filled += need;
        if (filled == out.len) return;
    }
    return error.LengthMismatch;
}
