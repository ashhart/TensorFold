const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const BlockKey = @import("key.zig").BlockKey;

pub const file_magic = "TFKVB001";
pub const header_version: u32 = 1;
pub const header_size: usize = 8 + 4 + 32 + 8 + 32;
pub const file_extension = ".kvb";
pub const file_name_len: usize = 64 + file_extension.len;

pub const MissReason = enum {
    not_found,
    truncated_header,
    bad_magic,
    unsupported_version,
    key_mismatch,
    length_mismatch,
    checksum_mismatch,
    oversized_file,
    io_error,
};

pub const EnvelopeCheck = union(enum) {
    ok: []const u8,
    err: MissReason,
};

/// Encodes the fixed 84-byte little-endian binary header sealing magic, version, block key, length, and SHA-256.
pub fn encodeHeader(key: BlockKey, payload: []const u8) [header_size]u8 {
    var hdr: [header_size]u8 = undefined;
    @memcpy(hdr[0..8], file_magic);
    std.mem.writeInt(u32, hdr[8..12], header_version, .little);
    @memcpy(hdr[12..44], &key);
    std.mem.writeInt(u64, hdr[44..52], @intCast(payload.len), .little);
    var digest: [32]u8 = undefined;
    Sha256.hash(payload, &digest, .{});
    @memcpy(hdr[52..84], &digest);
    return hdr;
}

/// Validates an on-disk block envelope; truncation, trailing garbage, or any bit flip yields a miss reason.
pub fn decodeAndVerifyEnvelope(bytes: []const u8, expected_key: BlockKey) EnvelopeCheck {
    if (bytes.len < header_size) return .{ .err = .truncated_header };
    if (!std.mem.eql(u8, bytes[0..8], file_magic)) return .{ .err = .bad_magic };
    const version = std.mem.readInt(u32, bytes[8..12], .little);
    if (version != header_version) return .{ .err = .unsupported_version };
    if (!std.mem.eql(u8, bytes[12..44], &expected_key)) return .{ .err = .key_mismatch };
    const declared_len = std.mem.readInt(u64, bytes[44..52], .little);
    const payload = bytes[header_size..];
    if (declared_len != payload.len) return .{ .err = .length_mismatch };
    var actual_digest: [32]u8 = undefined;
    Sha256.hash(payload, &actual_digest, .{});
    if (!std.mem.eql(u8, &actual_digest, bytes[52..84])) return .{ .err = .checksum_mismatch };
    return .{ .ok = payload };
}
