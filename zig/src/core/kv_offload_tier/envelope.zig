//! Torn-file-proof and bit-flip-proof binary envelope for spilled KV offload pages.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const key_mod = @import("key.zig");

pub const SpillKey = key_mod.SpillKey;
pub const KvDtype = key_mod.KvDtype;

pub const file_magic = "TFKVO001";
pub const format_version: u32 = 1;
pub const header_body_size: usize = 8 + 4 + 1 + 3 + 32 + 8 + 32;
pub const header_size: usize = header_body_size + Sha256.digest_length;
pub const file_extension = ".kvo";
pub const file_name_len: usize = 64 + file_extension.len;
const header_digest_domain = "tf.kv-offload-tier.envelope-header.v1";

pub const MissReason = enum {
    not_found,
    not_resident,
    quarantined,
    truncated_header,
    bad_magic,
    unsupported_version,
    corrupt_header,
    key_mismatch,
    dtype_mismatch,
    short_payload,
    trailing_bytes,
    checksum_mismatch,
    oversized_file,
    io_error,

    pub fn isCorrupt(self: MissReason) bool {
        return switch (self) {
            .not_found, .not_resident, .quarantined, .io_error => false,
            .truncated_header,
            .bad_magic,
            .unsupported_version,
            .corrupt_header,
            .key_mismatch,
            .dtype_mismatch,
            .short_payload,
            .trailing_bytes,
            .checksum_mismatch,
            .oversized_file,
            => true,
        };
    }
};

pub const VerifiedPayload = struct {
    kv_dtype: KvDtype,
    payload: []const u8,
};

pub const VerifyResult = union(enum) {
    ok: VerifiedPayload,
    miss: MissReason,
};

fn computeHeaderDigest(header_body: *const [header_body_size]u8) [Sha256.digest_length]u8 {
    var hasher = Sha256.init(.{});
    hasher.update(header_digest_domain);
    hasher.update(header_body);
    var out: [Sha256.digest_length]u8 = undefined;
    hasher.final(&out);
    return out;
}

pub fn fileNameForKey(key: SpillKey) [file_name_len]u8 {
    var out: [file_name_len]u8 = undefined;
    const hex = key_mod.formatHex(key);
    @memcpy(out[0..64], &hex);
    @memcpy(out[64..], file_extension);
    return out;
}

pub fn encodedSize(payload_len: u64) error{PayloadTooLarge}!u64 {
    return std.math.add(u64, header_size, payload_len) catch error.PayloadTooLarge;
}

/// Encodes the 120-byte sealed header with spill key, KV dtype, exact payload length, and dual SHA-256 digests.
pub fn encodeHeader(key: SpillKey, kv_dtype: KvDtype, payload: []const u8) [header_size]u8 {
    var hdr: [header_size]u8 = undefined;
    @memcpy(hdr[0..8], file_magic);
    std.mem.writeInt(u32, hdr[8..12], format_version, .little);
    hdr[12] = @backingInt(kv_dtype);
    hdr[13] = 0;
    hdr[14] = 0;
    hdr[15] = 0;
    @memcpy(hdr[16..48], &key);
    std.mem.writeInt(u64, hdr[48..56], @intCast(payload.len), .little);
    var payload_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(payload, &payload_digest, .{});
    @memcpy(hdr[56..88], &payload_digest);
    const hdr_digest = computeHeaderDigest(hdr[0..header_body_size]);
    @memcpy(hdr[88..header_size], &hdr_digest);
    return hdr;
}

/// Verifies an on-disk spill envelope; torn, short, trailing, swapped, or bit-flipped bytes always return a miss.
pub fn verifyEnvelope(raw: []const u8, expected_key: SpillKey, expected_dtype: ?KvDtype) VerifyResult {
    if (raw.len < header_size) return .{ .miss = .truncated_header };
    if (!std.mem.eql(u8, raw[0..8], file_magic)) return .{ .miss = .bad_magic };
    const version = std.mem.readInt(u32, raw[8..12], .little);
    if (version != format_version) return .{ .miss = .unsupported_version };
    const expected_hdr_digest = computeHeaderDigest(raw[0..header_body_size]);
    if (!std.mem.eql(u8, &expected_hdr_digest, raw[88..header_size])) {
        return .{ .miss = .corrupt_header };
    }
    if (raw[13] != 0 or raw[14] != 0 or raw[15] != 0) return .{ .miss = .corrupt_header };
    const kv_dtype = std.enums.fromInt(KvDtype, raw[12]) orelse return .{ .miss = .corrupt_header };
    if (!std.mem.eql(u8, raw[16..48], &expected_key)) return .{ .miss = .key_mismatch };
    if (expected_dtype) |want_dtype| {
        if (kv_dtype != want_dtype) return .{ .miss = .dtype_mismatch };
    }
    const declared_len = std.mem.readInt(u64, raw[48..56], .little);
    const payload = raw[header_size..];
    const actual_len: u64 = @intCast(payload.len);
    if (actual_len < declared_len) return .{ .miss = .short_payload };
    if (actual_len > declared_len) return .{ .miss = .trailing_bytes };
    var actual_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(payload, &actual_digest, .{});
    if (!std.mem.eql(u8, &actual_digest, raw[56..88])) return .{ .miss = .checksum_mismatch };
    return .{ .ok = .{ .kv_dtype = kv_dtype, .payload = payload } };
}

comptime {
    std.debug.assert(header_body_size == 88);
    std.debug.assert(header_size == 120);
}
