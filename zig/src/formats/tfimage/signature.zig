//! The Ed25519 signature over an image's ID, and which signers a host accepts.
const std = @import("std");
const Digest = @import("merkle.zig").Digest;

pub const Ed25519 = std.crypto.sign.Ed25519;
pub const size = 128;
pub const Error = error{ Unsigned, UntrustedSigner, BadSignature };

const domain = "tensorfold-image-signature-v1\n";
const unsigned: u32 = 0;
const ed25519: u32 = 1;

/// Which images to open. Anyone can alter a file and sign it again, so the key inside it is never proof by itself.
pub const Trust = union(enum) {
    /// Only what one of these keys signed.
    signers: []const Ed25519.PublicKey,
    /// Any intact image, signed or not. The caller has to compare the ID or accept the source some other way.
    anyone,
};

/// Parses a 32-byte raw or 64-hex Ed25519 public key, refusing non-canonical encodings.
pub fn parsePublicKey(bytes: []const u8) error{InvalidKey}!Ed25519.PublicKey {
    const trimmed = std.mem.trim(u8, bytes, " \t\r\n");
    if (trimmed.len == 64) {
        var raw: [32]u8 = undefined;
        if (decodeHexExact(trimmed, &raw)) {
            return Ed25519.PublicKey.fromBytes(raw) catch return error.InvalidKey;
        }
    }
    if (bytes.len == 32) {
        return Ed25519.PublicKey.fromBytes(bytes[0..32].*) catch return error.InvalidKey;
    }
    return error.InvalidKey;
}

/// Parses a 32-byte raw/64-hex seed or 64-byte raw/128-hex secret key, checking seed-to-public-key match.
pub fn parseKeyPair(bytes: []const u8) error{InvalidKey}!Ed25519.KeyPair {
    const trimmed = std.mem.trim(u8, bytes, " \t\r\n");
    if (trimmed.len == 64) {
        var seed: [32]u8 = undefined;
        if (decodeHexExact(trimmed, &seed)) {
            return Ed25519.KeyPair.generateDeterministic(seed) catch return error.InvalidKey;
        }
    }
    if (trimmed.len == 128) {
        var raw64: [64]u8 = undefined;
        if (decodeHexExact(trimmed, &raw64)) return keyPairFromRaw64(raw64);
    }
    if (bytes.len == 32) {
        return Ed25519.KeyPair.generateDeterministic(bytes[0..32].*) catch return error.InvalidKey;
    }
    if (bytes.len == 64) {
        return keyPairFromRaw64(bytes[0..64].*);
    }
    return error.InvalidKey;
}

fn keyPairFromRaw64(raw64: [64]u8) error{InvalidKey}!Ed25519.KeyPair {
    const kp = Ed25519.KeyPair.generateDeterministic(raw64[0..32].*) catch return error.InvalidKey;
    if (!std.mem.eql(u8, &kp.public_key.toBytes(), raw64[32..64])) return error.InvalidKey;
    return kp;
}

fn decodeHexExact(hex: []const u8, out: []u8) bool {
    if (hex.len != out.len * 2) return false;
    for (out, 0..) |*byte, i| {
        const hi = hexNibble(hex[2 * i]) orelse return false;
        const lo = hexNibble(hex[2 * i + 1]) orelse return false;
        byte.* = (@as(u8, hi) << 4) | lo;
    }
    return true;
}

fn hexNibble(c: u8) ?u4 {
    if (c >= '0' and c <= '9') return @intCast(c - '0');
    if (c >= 'a' and c <= 'f') return @intCast(c - 'a' + 10);
    if (c >= 'A' and c <= 'F') return @intCast(c - 'A' + 10);
    return null;
}

/// The block that ties `id` to `key`. The same two always give the same bytes.
pub fn sign(id: *const Digest, key: Ed25519.KeyPair) ![size]u8 {
    var message: [domain.len + 32]u8 = undefined;
    @memcpy(message[0..domain.len], domain);
    @memcpy(message[domain.len..], id);
    const sig = try key.sign(&message, null);
    var block: [size]u8 = @splat(0);
    std.mem.writeInt(u32, block[0..4], ed25519, .little);
    @memcpy(block[32..64], &key.public_key.toBytes());
    @memcpy(block[64..128], &sig.toBytes());
    return block;
}

/// The key that signed `id`, or null for an unsigned image. A signature that does not verify is always refused.
pub fn check(block: *const [size]u8, id: *const Digest, trust: Trust) Error!?[32]u8 {
    const algorithm = std.mem.readInt(u32, block[0..4], .little);
    if (algorithm == unsigned) {
        if (!std.mem.allEqual(u8, block, 0)) return error.BadSignature;
        return if (trust == .anyone) null else error.Unsigned;
    }
    if (algorithm != ed25519 or !std.mem.allEqual(u8, block[4..32], 0)) return error.BadSignature;
    const signer = block[32..64].*;
    switch (trust) {
        .anyone => {},
        .signers => |keys| for (keys) |trusted| {
            if (std.mem.eql(u8, &trusted.toBytes(), &signer)) break;
        } else return error.UntrustedSigner,
    }
    const key = Ed25519.PublicKey.fromBytes(signer) catch return error.BadSignature;
    const sig = Ed25519.Signature.fromBytes(block[64..128].*);
    var verifier = sig.verifier(key) catch return error.BadSignature;
    verifier.update(domain);
    verifier.update(id);
    verifier.verify() catch return error.BadSignature;
    return signer;
}

test "tfimage signature: only a listed key's signature over this ID is accepted" {
    const ours = try Ed25519.KeyPair.generateDeterministic(@splat(0x42));
    const theirs = try Ed25519.KeyPair.generateDeterministic(@splat(0x99));
    const id: Digest = @splat(7);
    const other: Digest = @splat(8);
    const block = try sign(&id, ours);
    const keys = [_]Ed25519.PublicKey{ theirs.public_key, ours.public_key };
    const trusted: Trust = .{ .signers = &keys };
    try std.testing.expectEqual(ours.public_key.toBytes(), (try check(&block, &id, trusted)).?);
    try std.testing.expectEqual(ours.public_key.toBytes(), (try check(&block, &id, .anyone)).?);
    try std.testing.expectError(error.BadSignature, check(&block, &other, trusted));
    try std.testing.expectError(error.BadSignature, check(&block, &other, .anyone));
    try std.testing.expectError(error.UntrustedSigner, check(&block, &id, .{ .signers = keys[0..1] }));
    try std.testing.expectError(error.UntrustedSigner, check(&block, &id, .{ .signers = &.{} }));
    // their key swapped in over our signature
    var swapped = block;
    @memcpy(swapped[32..64], &theirs.public_key.toBytes());
    try std.testing.expectError(error.BadSignature, check(&swapped, &id, trusted));
}

test "tfimage signature: an unsigned image is only for a caller who asks for no signer" {
    const id: Digest = @splat(7);
    var block: [size]u8 = @splat(0);
    try std.testing.expectEqual(@as(?[32]u8, null), try check(&block, &id, .anyone));
    try std.testing.expectError(error.Unsigned, check(&block, &id, .{ .signers = &.{} }));
    block[127] = 1;
    try std.testing.expectError(error.BadSignature, check(&block, &id, .anyone));
}

test "tfimage signature: key parsers accept raw and hex forms and fail closed on mismatches" {
    const seed: [32]u8 = @splat(0x2a);
    const kp = try Ed25519.KeyPair.generateDeterministic(seed);
    const seed_hex = std.fmt.bytesToHex(seed, .lower);
    const sk_raw = kp.secret_key.toBytes();
    const sk_hex = std.fmt.bytesToHex(sk_raw, .lower);
    const pk_raw = kp.public_key.toBytes();
    const pk_hex = std.fmt.bytesToHex(pk_raw, .lower);

    try std.testing.expectEqual(pk_raw, (try parseKeyPair(&seed)).public_key.toBytes());
    try std.testing.expectEqual(pk_raw, (try parseKeyPair(&seed_hex)).public_key.toBytes());
    try std.testing.expectEqual(pk_raw, (try parseKeyPair(&sk_raw)).public_key.toBytes());
    try std.testing.expectEqual(pk_raw, (try parseKeyPair(&sk_hex)).public_key.toBytes());
    try std.testing.expectEqual(pk_raw, (try parsePublicKey(&pk_raw)).toBytes());
    try std.testing.expectEqual(pk_raw, (try parsePublicKey(&pk_hex)).toBytes());
    try std.testing.expectEqual(pk_raw, (try parsePublicKey("  " ++ pk_hex ++ "\n")).toBytes());

    var bad_sk = sk_raw;
    bad_sk[63] ^= 1;
    try std.testing.expectError(error.InvalidKey, parseKeyPair(&bad_sk));
    try std.testing.expectError(error.InvalidKey, parseKeyPair("deadbeef"));
    try std.testing.expectError(error.InvalidKey, parsePublicKey("not-a-key"));
    const non_canonical: [32]u8 = @splat(0xff);
    try std.testing.expectError(error.InvalidKey, parsePublicKey(&non_canonical));
}
