//! Torn-write-proof binary block envelope, independent payload SHA-256 verification and JSON manifest codec.
const std = @import("std");
const merkle = @import("merkle.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const Digest = merkle.Digest;
pub const ModelSeal = merkle.ModelSeal;
pub const BlockKey = merkle.BlockKey;

pub const magic = "TFKVBRN1";
pub const schema_version: u32 = 1;
pub const flag_has_recurrent: u32 = 1 << 0;
pub const known_flags_mask: u32 = flag_has_recurrent;

/// Fixed little-endian binary header: 96 meta + 168 seal + 16 lengths + 64 checksums = 344 bytes.
pub const header_size: usize = 96 + merkle.seal_encoded_size + 16 + 64;

/// Upper bound on one persisted block payload (256 MiB) to refuse forged length headers before allocation.
pub const max_payload_bytes: u64 = 256 * 1024 * 1024;

const payload_domain = "tensorfold.kv-brain.payload.v1\x00";
const header_domain = "tensorfold.kv-brain.header.v1\x00";

pub const EncodeError = error{
    PayloadTooLarge,
    RecurrentSizeMismatch,
    InvalidBlockTokens,
    OutOfMemory,
};

/// Decoded, authenticated header of a persisted NVMe KV + recurrent-state checkpoint block.
pub const BlockHeader = struct {
    version: u32,
    flags: u32,
    key: BlockKey,
    seal: ModelSeal,
    kv_bytes_len: u64,
    recurrent_bytes_len: u64,
    payload_sha256: Digest,

    pub fn totalEnvelopeBytes(self: BlockHeader) ?u64 {
        const payload = std.math.add(u64, self.kv_bytes_len, self.recurrent_bytes_len) catch return null;
        return std.math.add(u64, header_size, payload) catch null;
    }
};

/// Borrowed view into an authenticated envelope buffer; payload bytes are bit-exact and checksum-verified.
pub const VerifiedEnvelope = struct {
    header: BlockHeader,
    kv_bytes: []const u8,
    recurrent_bytes: []const u8,
};

/// Result of validating a persisted block envelope; malformed or stale files never crash or serve stale data.
pub const VerifyResult = union(enum) {
    valid: VerifiedEnvelope,
    miss_corrupt,
    miss_stale,
};

/// Header validation result; a usable block also requires full payload verification.
pub const HeaderVerifyResult = union(enum) {
    valid: BlockHeader,
    miss_corrupt,
    miss_stale,
};

/// Independent SHA-256 over both KV bytes and whole exact-precision GDN/Mamba recurrent-state bytes.
pub fn computePayloadSha256(kv_bytes: []const u8, recurrent_bytes: []const u8) Digest {
    var h = initPayloadHasher(kv_bytes.len, recurrent_bytes.len);
    h.update(kv_bytes);
    h.update(recurrent_bytes);
    return h.finalResult();
}

/// Seeds the payload checksum for incremental file verification with the same domain and lengths.
pub fn initPayloadHasher(kv_bytes_len: u64, recurrent_bytes_len: u64) Sha256 {
    var h = Sha256.init(.{});
    h.update(payload_domain);
    var lens: [16]u8 = undefined;
    std.mem.writeInt(u64, lens[0..8], kv_bytes_len, .little);
    std.mem.writeInt(u64, lens[8..16], recurrent_bytes_len, .little);
    h.update(&lens);
    return h;
}

fn computeHeaderSha256(header_prefix: *const [header_size - Sha256.digest_length]u8) Digest {
    var h = Sha256.init(.{});
    h.update(header_domain);
    h.update(header_prefix);
    return h.finalResult();
}

/// Encodes one block envelope using the current schema version.
pub fn encodeEnvelope(
    a: Allocator,
    seal: ModelSeal,
    key: BlockKey,
    kv_bytes: []const u8,
    recurrent_bytes: []const u8,
) EncodeError![]u8 {
    return encodeEnvelopeWithVersion(a, schema_version, seal, key, kv_bytes, recurrent_bytes);
}

/// Encodes one block envelope with an explicit schema version for version-mismatch testing and migration.
pub fn encodeEnvelopeWithVersion(
    a: Allocator,
    version: u32,
    seal: ModelSeal,
    key: BlockKey,
    kv_bytes: []const u8,
    recurrent_bytes: []const u8,
) EncodeError![]u8 {
    merkle.validateBlockTokens(key.block_tokens) catch return error.InvalidBlockTokens;
    if (seal.recurrent_state_bytes != recurrent_bytes.len) return error.RecurrentSizeMismatch;
    const payload_len = std.math.add(u64, kv_bytes.len, recurrent_bytes.len) catch return error.PayloadTooLarge;
    if (payload_len > max_payload_bytes) return error.PayloadTooLarge;
    const total_u64 = std.math.add(u64, header_size, payload_len) catch return error.PayloadTooLarge;
    const total = std.math.cast(usize, total_u64) orelse return error.PayloadTooLarge;
    const buf = try a.alloc(u8, total);
    errdefer {
        std.crypto.secureZero(u8, buf);
        a.free(buf);
    }
    const flags: u32 = if (recurrent_bytes.len > 0) flag_has_recurrent else 0;
    @memcpy(buf[0..8], magic);
    std.mem.writeInt(u32, buf[8..12], version, .little);
    std.mem.writeInt(u32, buf[12..16], flags, .little);
    @memcpy(buf[16..48], &key.digest);
    @memcpy(buf[48..80], &key.parent_digest);
    std.mem.writeInt(u32, buf[80..84], key.block_index, .little);
    std.mem.writeInt(u32, buf[84..88], key.block_tokens, .little);
    std.mem.writeInt(u32, buf[88..92], key.token_count, .little);
    std.mem.writeInt(u32, buf[92..96], 0, .little);
    seal.encode(buf[96 .. 96 + merkle.seal_encoded_size]);
    const len_off = 96 + merkle.seal_encoded_size;
    std.mem.writeInt(u64, buf[len_off .. len_off + 8], kv_bytes.len, .little);
    std.mem.writeInt(u64, buf[len_off + 8 .. len_off + 16], recurrent_bytes.len, .little);
    const payload_sha = computePayloadSha256(kv_bytes, recurrent_bytes);
    @memcpy(buf[len_off + 16 .. len_off + 48], &payload_sha);
    const hdr_sha = computeHeaderSha256(buf[0 .. header_size - Sha256.digest_length]);
    @memcpy(buf[header_size - Sha256.digest_length .. header_size], &hdr_sha);
    @memcpy(buf[header_size .. header_size + kv_bytes.len], kv_bytes);
    @memcpy(buf[header_size + kv_bytes.len .. total], recurrent_bytes);
    return buf;
}

/// Verifies a fixed-size header prefix without reading the payload; enforces size, magic, version and seal.
pub fn verifyHeaderBytes(
    raw_header: []const u8,
    actual_file_size: u64,
    expected_seal: ?ModelSeal,
    expected_key: ?BlockKey,
) HeaderVerifyResult {
    if (raw_header.len < header_size) return .miss_corrupt;
    if (!std.mem.eql(u8, raw_header[0..8], magic)) return .miss_corrupt;
    const hdr_sha = computeHeaderSha256(raw_header[0 .. header_size - Sha256.digest_length]);
    if (!std.mem.eql(u8, &hdr_sha, raw_header[header_size - Sha256.digest_length .. header_size])) return .miss_corrupt;
    const version = std.mem.readInt(u32, raw_header[8..12], .little);
    if (version != schema_version) return .miss_stale;
    const flags = std.mem.readInt(u32, raw_header[12..16], .little);
    if ((flags & ~known_flags_mask) != 0) return .miss_corrupt;
    const reserved = std.mem.readInt(u32, raw_header[92..96], .little);
    if (reserved != 0) return .miss_corrupt;
    const block_index = std.mem.readInt(u32, raw_header[80..84], .little);
    const block_tokens = std.mem.readInt(u32, raw_header[84..88], .little);
    const token_count = std.mem.readInt(u32, raw_header[88..92], .little);
    merkle.validateBlockTokens(block_tokens) catch return .miss_corrupt;
    const expected_tokens = std.math.mul(u64, @as(u64, block_index) + 1, block_tokens) catch return .miss_corrupt;
    if (expected_tokens != token_count) return .miss_corrupt;
    const seal = ModelSeal.decode(raw_header[96 .. 96 + merkle.seal_encoded_size]) orelse return .miss_corrupt;
    const len_off = 96 + merkle.seal_encoded_size;
    const kv_len = std.mem.readInt(u64, raw_header[len_off .. len_off + 8], .little);
    const rec_len = std.mem.readInt(u64, raw_header[len_off + 8 .. len_off + 16], .little);
    const has_rec_flag = (flags & flag_has_recurrent) != 0;
    if (has_rec_flag != (rec_len > 0)) return .miss_corrupt;
    if (seal.recurrent_state_bytes != rec_len) return .miss_corrupt;
    const payload_len = std.math.add(u64, kv_len, rec_len) catch return .miss_corrupt;
    if (payload_len > max_payload_bytes) return .miss_corrupt;
    const total = std.math.add(u64, header_size, payload_len) catch return .miss_corrupt;
    if (actual_file_size != total) return .miss_corrupt;
    const key = BlockKey{
        .digest = raw_header[16..48].*,
        .parent_digest = raw_header[48..80].*,
        .block_index = block_index,
        .block_tokens = block_tokens,
        .token_count = token_count,
    };
    if (expected_seal) |want_seal| {
        if (!seal.eql(want_seal)) return .miss_stale;
    }
    if (expected_key) |want_key| {
        if (!key.eql(want_key)) return .miss_stale;
    }
    return .{ .valid = .{
        .version = version,
        .flags = flags,
        .key = key,
        .seal = seal,
        .kv_bytes_len = kv_len,
        .recurrent_bytes_len = rec_len,
        .payload_sha256 = raw_header[len_off + 16 .. len_off + 48].*,
    } };
}

/// Verifies header and full independent SHA-256 payload checksum over KV and recurrent-state bytes.
pub fn verifyEnvelope(
    raw: []const u8,
    expected_seal: ?ModelSeal,
    expected_key: ?BlockKey,
) VerifyResult {
    const hdr = switch (verifyHeaderBytes(raw, raw.len, expected_seal, expected_key)) {
        .valid => |h| h,
        .miss_corrupt => return .miss_corrupt,
        .miss_stale => return .miss_stale,
    };
    const kv_len = std.math.cast(usize, hdr.kv_bytes_len) orelse return .miss_corrupt;
    const rec_len = std.math.cast(usize, hdr.recurrent_bytes_len) orelse return .miss_corrupt;
    const kv_slice = raw[header_size .. header_size + kv_len];
    const rec_slice = raw[header_size + kv_len .. header_size + kv_len + rec_len];
    const actual_sha = computePayloadSha256(kv_slice, rec_slice);
    if (!std.mem.eql(u8, &actual_sha, &hdr.payload_sha256)) return .miss_corrupt;
    return .{ .valid = .{
        .header = hdr,
        .kv_bytes = kv_slice,
        .recurrent_bytes = rec_slice,
    } };
}

/// Summary record emitted into the human-readable JSON manifest snapshot.
pub const ManifestEntry = struct {
    digest: Digest,
    seal_digest: Digest,
    block_index: u32,
    block_tokens: u32,
    token_count: u32,
    kv_bytes: u64,
    recurrent_bytes: u64,
    file_bytes: u64,
    pinned: bool,
};

/// Formats an ordered JSON manifest describing currently indexed NVMe blocks and byte accounting.
pub fn formatManifestJson(
    a: Allocator,
    max_bytes: u64,
    used_bytes: u64,
    entries: []const ManifestEntry,
) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.print(a, "{{\"schema_version\":{d},\"max_bytes\":{d},\"used_bytes\":{d},\"blocks\":[", .{
        schema_version,
        max_bytes,
        used_bytes,
    });
    for (entries, 0..) |e, idx| {
        if (idx > 0) try out.append(a, ',');
        const dig_hex = std.fmt.bytesToHex(e.digest, .lower);
        const seal_hex = std.fmt.bytesToHex(e.seal_digest, .lower);
        try out.print(
            a,
            "{{\"digest\":\"{s}\",\"seal\":\"{s}\",\"block_index\":{d},\"block_tokens\":{d}," ++
                "\"token_count\":{d},\"kv_bytes\":{d},\"recurrent_bytes\":{d},\"file_bytes\":{d},\"pinned\":{s}}}",
            .{
                dig_hex,
                seal_hex,
                e.block_index,
                e.block_tokens,
                e.token_count,
                e.kv_bytes,
                e.recurrent_bytes,
                e.file_bytes,
                if (e.pinned) "true" else "false",
            },
        );
    }
    try out.appendSlice(a, "]}\n");
    return out.toOwnedSlice(a);
}
