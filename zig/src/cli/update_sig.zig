//! Ed25519 release signature verification for `tensorfold update` checksum documents.
const std = @import("std");
const update = @import("update.zig");

pub const Ed25519 = std.crypto.sign.Ed25519;

/// Domain separation prefix matching the release signing contract in `Dockerfile`.
pub const checksum_domain = "tensorfold-native-checksum-v1\n";

/// Pinned release Ed25519 public key PEM from `packaging/runtime-trust.json`.
pub const release_public_key_pem =
    "-----BEGIN PUBLIC KEY-----\n" ++
    "MCowBQYDK2VwAyEA80FFo6a9/NXHNX9zBV3/2tM9AbC//mShbseG74mkkGw=\n" ++
    "-----END PUBLIC KEY-----\n";

/// ASN.1 SubjectPublicKeyInfo prefix for an Ed25519 public key (RFC 8410).
const ed25519_spki_prefix = [_]u8{ 0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00 };

pub const SigError = error{
    InvalidPublicKey,
    InvalidSignatureLength,
    InvalidSignature,
    ChecksumMismatch,
};

/// Decodes an Ed25519 SubjectPublicKeyInfo PEM block into a raw 32-byte public key.
pub fn parseSpkiPemPublicKey(pem: []const u8) SigError!Ed25519.PublicKey {
    const begin = "-----BEGIN PUBLIC KEY-----";
    const end = "-----END PUBLIC KEY-----";
    const start_idx = std.mem.indexOf(u8, pem, begin) orelse return error.InvalidPublicKey;
    const body_start = start_idx + begin.len;
    const end_idx = std.mem.indexOfPos(u8, pem, body_start, end) orelse return error.InvalidPublicKey;
    var b64_buf: [128]u8 = undefined;
    var b64_len: usize = 0;
    for (pem[body_start..end_idx]) |ch| {
        if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') continue;
        if (b64_len >= b64_buf.len) return error.InvalidPublicKey;
        b64_buf[b64_len] = ch;
        b64_len += 1;
    }
    const b64 = b64_buf[0..b64_len];
    const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return error.InvalidPublicKey;
    if (decoded_len != ed25519_spki_prefix.len + Ed25519.PublicKey.encoded_length) return error.InvalidPublicKey;
    var der: [ed25519_spki_prefix.len + Ed25519.PublicKey.encoded_length]u8 = undefined;
    std.base64.standard.Decoder.decode(&der, b64) catch return error.InvalidPublicKey;
    if (!std.mem.eql(u8, der[0..ed25519_spki_prefix.len], &ed25519_spki_prefix)) return error.InvalidPublicKey;
    var raw: [Ed25519.PublicKey.encoded_length]u8 = undefined;
    @memcpy(&raw, der[ed25519_spki_prefix.len..]);
    return Ed25519.PublicKey.fromBytes(raw) catch error.InvalidPublicKey;
}

/// Returns the pinned TensorFold release Ed25519 public key.
pub fn releasePublicKey() Ed25519.PublicKey {
    return parseSpkiPemPublicKey(release_public_key_pem) catch unreachable;
}

/// Verifies a raw 64-byte Ed25519 signature over `checksum_domain ++ checksum_doc`.
pub fn verifyChecksumSignature(checksum_doc: []const u8, signature_bytes: []const u8, public_key: Ed25519.PublicKey) SigError!void {
    if (signature_bytes.len != Ed25519.Signature.encoded_length) return error.InvalidSignatureLength;
    var sig_buf: [Ed25519.Signature.encoded_length]u8 = undefined;
    @memcpy(&sig_buf, signature_bytes);
    const sig = Ed25519.Signature.fromBytes(sig_buf);
    var verifier = sig.verifier(public_key) catch return error.InvalidSignature;
    verifier.update(checksum_domain);
    verifier.update(checksum_doc);
    verifier.verify() catch return error.InvalidSignature;
}

/// Verifies the Ed25519 checksum signature first, then validates the archive SHA-256 against the signed digest.
pub fn verifySignedArchive(
    archive_bytes: []const u8,
    expected_filename: ?[]const u8,
    checksum_doc: []const u8,
    signature_bytes: []const u8,
    public_key: Ed25519.PublicKey,
) (SigError || update.Sha256Error)!void {
    try verifyChecksumSignature(checksum_doc, signature_bytes, public_key);
    const expected_hex = try update.parseSha256Document(checksum_doc, expected_filename);
    if (!try update.verifySha256Bytes(archive_bytes, &expected_hex)) return error.ChecksumMismatch;
}

fn signChecksumForTest(kp: Ed25519.KeyPair, checksum_doc: []const u8) !Ed25519.Signature {
    var msg_buf: [512]u8 = undefined;
    const msg = try std.fmt.bufPrint(&msg_buf, "{s}{s}", .{ checksum_domain, checksum_doc });
    return kp.sign(msg, null);
}

test "update_sig: releasePublicKey parses pinned SPKI PEM cleanly" {
    const pk = releasePublicKey();
    const expected_bytes = [_]u8{
        0xf3, 0x41, 0x45, 0xa3, 0xa6, 0xbd, 0xfc, 0xd5, 0xc7, 0x35, 0x7f, 0x73, 0x05, 0x5d, 0xff, 0xda,
        0xd3, 0x3d, 0x01, 0xb0, 0xbf, 0xfe, 0x64, 0xa1, 0x6e, 0xc7, 0x86, 0xef, 0x89, 0xa4, 0x90, 0x6c,
    };
    try std.testing.expectEqualSlices(u8, &expected_bytes, &pk.toBytes());
    try std.testing.expectError(error.InvalidPublicKey, parseSpkiPemPublicKey("not a pem"));
}

test "update_sig: verifies Ed25519 signature before SHA-256 and rejects tampered checksum or signature" {
    const seed: [Ed25519.KeyPair.seed_length]u8 = @splat(0x42);
    const kp = try Ed25519.KeyPair.generateDeterministic(seed);
    const other_seed: [Ed25519.KeyPair.seed_length]u8 = @splat(0x99);
    const other_kp = try Ed25519.KeyPair.generateDeterministic(other_seed);

    const payload = "tensorfold release archive payload\n";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    var doc_buf: [160]u8 = undefined;
    const checksum_doc = try std.fmt.bufPrint(&doc_buf, "{s}  tensorfold-1.4.7-macos-arm64.tar.gz\n", .{hex});

    const sig = try signChecksumForTest(kp, checksum_doc);
    const sig_bytes = sig.toBytes();

    // Valid signature + valid archive passes.
    try verifySignedArchive(payload, "tensorfold-1.4.7-macos-arm64.tar.gz", checksum_doc, &sig_bytes, kp.public_key);

    // Tampered signature is refused before extraction.
    var bad_sig = sig_bytes;
    bad_sig[0] ^= 0x01;
    try std.testing.expectError(error.InvalidSignature, verifySignedArchive(payload, "tensorfold-1.4.7-macos-arm64.tar.gz", checksum_doc, &bad_sig, kp.public_key));

    // Truncated/missing signature is refused.
    try std.testing.expectError(error.InvalidSignatureLength, verifySignedArchive(payload, "tensorfold-1.4.7-macos-arm64.tar.gz", checksum_doc, sig_bytes[0..32], kp.public_key));

    // Wrong signing key is refused.
    try std.testing.expectError(error.InvalidSignature, verifySignedArchive(payload, "tensorfold-1.4.7-macos-arm64.tar.gz", checksum_doc, &sig_bytes, other_kp.public_key));

    // Attacker replaces both archive and checksum on the release host without the signing key: refused on signature!
    const evil_payload = "tampered archive payload\n";
    var evil_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(evil_payload, &evil_digest, .{});
    const evil_hex = std.fmt.bytesToHex(evil_digest, .lower);
    var evil_doc_buf: [160]u8 = undefined;
    const evil_doc = try std.fmt.bufPrint(&evil_doc_buf, "{s}  tensorfold-1.4.7-macos-arm64.tar.gz\n", .{evil_hex});
    try std.testing.expectError(error.InvalidSignature, verifySignedArchive(evil_payload, "tensorfold-1.4.7-macos-arm64.tar.gz", evil_doc, &sig_bytes, kp.public_key));

    // Valid checksum signature paired with a tampered archive fails SHA-256 check.
    try std.testing.expectError(error.ChecksumMismatch, verifySignedArchive(evil_payload, "tensorfold-1.4.7-macos-arm64.tar.gz", checksum_doc, &sig_bytes, kp.public_key));
}
