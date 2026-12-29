//! Canonical `utq.v1` signed int8 codebooks (`gauss128_i8`, `gauss512_i8`, `gauss1024_i8`) and SHA-256 verification.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Packed 1,664-byte canonical `luts.bin` blob (cb0: 128 B, cb1: 512 B, cb2: 1024 B).
pub const canonical_blob: *const [1664]u8 = @embedFile("luts.bin");

pub const blob_bytes: usize = 1664;
pub const blob_sha256: *const [64]u8 = "b3250a49b3290b5904f3f77495dbe57601ca546e8bad47f712d7b704285efcbc";

pub const cb0_offset: usize = 0;
pub const cb0_size: usize = 128;
pub const cb0_shift: u5 = 25;
pub const cb0_sha256: *const [64]u8 = "aa6c06926a77149c7b67b85133a65713c8d2236701877be30701b06b589a43e9";

pub const cb1_offset: usize = 128;
pub const cb1_size: usize = 512;
pub const cb1_shift: u5 = 23;
pub const cb1_sha256: *const [64]u8 = "78d6360ee930903895b2d4951be44af853634b3cb0123cd5ba91257684a27b79";

pub const cb2_offset: usize = 640;
pub const cb2_size: usize = 1024;
pub const cb2_shift: u5 = 22;
pub const cb2_sha256: *const [64]u8 = "2dc4ad45759e26f61077cff63e76155ccb91b79e3a8b284a8b5dc4e0c46a6fee";

pub const Error = error{
    InvalidBlobSize,
    LutHashMismatch,
    UnknownCodebook,
};

pub const CodebookId = enum(u8) {
    gauss128_i8 = 0,
    gauss512_i8 = 1,
    gauss1024_i8 = 2,

    pub fn fromInt(raw: i64) ?CodebookId {
        return switch (raw) {
            0 => .gauss128_i8,
            1 => .gauss512_i8,
            2 => .gauss1024_i8,
            else => null,
        };
    }

    pub fn name(self: CodebookId) []const u8 {
        return switch (self) {
            .gauss128_i8 => "gauss128_i8",
            .gauss512_i8 => "gauss512_i8",
            .gauss1024_i8 => "gauss1024_i8",
        };
    }

    pub fn offset(self: CodebookId) usize {
        return switch (self) {
            .gauss128_i8 => cb0_offset,
            .gauss512_i8 => cb1_offset,
            .gauss1024_i8 => cb2_offset,
        };
    }

    pub fn size(self: CodebookId) usize {
        return switch (self) {
            .gauss128_i8 => cb0_size,
            .gauss512_i8 => cb1_size,
            .gauss1024_i8 => cb2_size,
        };
    }

    pub fn shift(self: CodebookId) u5 {
        return switch (self) {
            .gauss128_i8 => cb0_shift,
            .gauss512_i8 => cb1_shift,
            .gauss1024_i8 => cb2_shift,
        };
    }

    pub fn expectedSha256(self: CodebookId) *const [64]u8 {
        return switch (self) {
            .gauss128_i8 => cb0_sha256,
            .gauss512_i8 => cb1_sha256,
            .gauss1024_i8 => cb2_sha256,
        };
    }
};

/// Returns true iff `(bpw_x2, cb)` is one of the 24 legal `utq.v1` pairings (`1.0..8.0 bpw`).
pub fn validRateCodebook(bpw_x2: u8, cb: CodebookId) bool {
    if (bpw_x2 < 2 or bpw_x2 > 16) return false;
    return if (bpw_x2 <= 7) cb == .gauss128_i8 else (cb == .gauss512_i8 or cb == .gauss1024_i8);
}

/// Returns true iff `(bpw_x2, cb)` is one of the original 15 core `utq.v1` pairings (`1.5..6.0 bpw`).
pub fn core15RateCodebook(bpw_x2: u8, cb: CodebookId) bool {
    if (bpw_x2 < 3 or bpw_x2 > 12) return false;
    return validRateCodebook(bpw_x2, cb);
}

/// Returns the signed int8 codebook slice from the embedded canonical `luts.bin`.
pub fn slice(cb: CodebookId) []const i8 {
    return sliceFromBlob(canonical_blob, cb);
}

/// Returns the signed int8 codebook slice from a validated 1,664-byte LUT blob.
pub fn sliceFromBlob(blob: *const [blob_bytes]u8, cb: CodebookId) []const i8 {
    const raw = blob[cb.offset() .. cb.offset() + cb.size()];
    const ptr: [*]const i8 = @ptrCast(raw.ptr);
    return ptr[0..raw.len];
}

/// Computes lowercase hex SHA-256 of `data`.
pub fn sha256Hex(data: []const u8) [64]u8 {
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(data, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

/// Verifies a 1,664-byte LUT blob against the pinned `utq.v1` blob and per-codebook SHA-256 digests.
pub fn verifyBlob(bytes: []const u8) Error!void {
    if (bytes.len != blob_bytes) return error.InvalidBlobSize;
    if (!std.mem.eql(u8, &sha256Hex(bytes), blob_sha256)) return error.LutHashMismatch;
    inline for (.{ CodebookId.gauss128_i8, CodebookId.gauss512_i8, CodebookId.gauss1024_i8 }) |cb| {
        const chunk = bytes[cb.offset() .. cb.offset() + cb.size()];
        if (!std.mem.eql(u8, &sha256Hex(chunk), cb.expectedSha256())) return error.LutHashMismatch;
    }
}

/// Verifies the embedded canonical `luts.bin` blob against all pinned `utq.v1` digests.
pub fn verifyCanonical() Error!void {
    try verifyBlob(canonical_blob);
}

test "utq luts: embedded canonical blob matches pinned SHA-256 digests" {
    try verifyCanonical();
    try std.testing.expectEqual(@as(usize, 128), slice(.gauss128_i8).len);
    try std.testing.expectEqual(@as(usize, 512), slice(.gauss512_i8).len);
    try std.testing.expectEqual(@as(usize, 1024), slice(.gauss1024_i8).len);
    var bad: [blob_bytes]u8 = canonical_blob.*;
    bad[0] ^= 1;
    try std.testing.expectError(error.LutHashMismatch, verifyBlob(&bad));
    try std.testing.expectError(error.InvalidBlobSize, verifyBlob(canonical_blob[0..128]));
}

test "utq luts: valid bpw_x2 and codebook_id pairing matrix" {
    var count: usize = 0;
    var core_count: usize = 0;
    for (1..18) |r| {
        inline for (.{ CodebookId.gauss128_i8, CodebookId.gauss512_i8, CodebookId.gauss1024_i8 }) |cb| {
            if (validRateCodebook(@intCast(r), cb)) count += 1;
            if (core15RateCodebook(@intCast(r), cb)) core_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 24), count);
    try std.testing.expectEqual(@as(usize, 15), core_count);
    try std.testing.expect(validRateCodebook(2, .gauss128_i8));
    try std.testing.expect(validRateCodebook(13, .gauss1024_i8));
    try std.testing.expect(validRateCodebook(16, .gauss512_i8));
    try std.testing.expect(!validRateCodebook(1, .gauss128_i8));
    try std.testing.expect(!validRateCodebook(2, .gauss512_i8));
    try std.testing.expect(!validRateCodebook(17, .gauss1024_i8));
    try std.testing.expect(!validRateCodebook(5, .gauss1024_i8));
    try std.testing.expect(!validRateCodebook(8, .gauss128_i8));
}
