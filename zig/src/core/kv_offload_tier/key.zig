//! Cryptographic spill key binding for lossless KV offload pages.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Digest = [Sha256.digest_length]u8;
pub const SpillKey = Digest;
pub const root_prefix_hash: Digest = @splat(0);

pub const key_domain = "tf.kv-offload-tier.spill-key.v1";
const rope_domain = "tf.kv-offload-tier.rope-config.v1";
const salt_domain = "tf.kv-offload-tier.page-salt.v1";
const prefix_domain = "tf.kv-offload-tier.token-prefix.v1";

pub const KvDtype = enum(u8) {
    bf16 = 1,
    f16 = 2,
    f32 = 3,
    fp8_e4m3 = 4,
    fp8_e5m2 = 5,
    q8_0 = 6,
};

pub const RopeConfig = struct {
    rope_theta_bits: u64,
    rope_scale_bits: u64,
    rope_dim: u32,
    yarn_factor_bits: u64 = 0,
    sliding_window: u32 = 0,
    mrope_section: [3]u32 = .{ 0, 0, 0 },
};

pub const PageSaltSpec = struct {
    layer_index: u32,
    page_index: u32,
    num_kv_heads: u32,
    head_dim: u32,
    page_tokens: u32,
    layout_version: u16 = 1,
};

/// Cryptographic binding inputs sealing each KV offload page against cross-model, RoPE, dtype, or prefix aliasing.
pub const KeySpec = struct {
    model_weight_sha256: Digest,
    rope_config_hash: Digest,
    kv_dtype: KvDtype,
    page_salt: Digest,
    token_prefix_hash: Digest,
};

fn updateU16(hasher: *Sha256, value: u16) void {
    var buf: [2]u8 = undefined;
    std.mem.writeInt(u16, &buf, value, .little);
    hasher.update(&buf);
}

fn updateU32(hasher: *Sha256, value: u32) void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, value, .little);
    hasher.update(&buf);
}

fn updateU64(hasher: *Sha256, value: u64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, value, .little);
    hasher.update(&buf);
}

fn updateLengthPrefixed(hasher: *Sha256, bytes: []const u8) void {
    updateU64(hasher, bytes.len);
    hasher.update(bytes);
}

/// Derives a canonical SHA-256 digest of RoPE and window geometry parameters.
pub fn hashRopeConfig(cfg: RopeConfig) Digest {
    var hasher = Sha256.init(.{});
    updateLengthPrefixed(&hasher, rope_domain);
    updateU64(&hasher, cfg.rope_theta_bits);
    updateU64(&hasher, cfg.rope_scale_bits);
    updateU32(&hasher, cfg.rope_dim);
    updateU64(&hasher, cfg.yarn_factor_bits);
    updateU32(&hasher, cfg.sliding_window);
    for (cfg.mrope_section) |sec| updateU32(&hasher, sec);
    var out: Digest = undefined;
    hasher.final(&out);
    return out;
}

/// Derives a canonical page salt sealing layer, page index, KV head shape, and layout version.
pub fn derivePageSalt(spec: PageSaltSpec) Digest {
    var hasher = Sha256.init(.{});
    updateLengthPrefixed(&hasher, salt_domain);
    updateU32(&hasher, spec.layer_index);
    updateU32(&hasher, spec.page_index);
    updateU32(&hasher, spec.num_kv_heads);
    updateU32(&hasher, spec.head_dim);
    updateU32(&hasher, spec.page_tokens);
    updateU16(&hasher, spec.layout_version);
    var out: Digest = undefined;
    hasher.final(&out);
    return out;
}

/// Chains a parent prefix hash with an exact sequence of token IDs.
pub fn hashTokenPrefix(parent_prefix_hash: Digest, tokens: []const u32) Digest {
    var hasher = Sha256.init(.{});
    updateLengthPrefixed(&hasher, prefix_domain);
    hasher.update(&parent_prefix_hash);
    updateU64(&hasher, tokens.len);
    for (tokens) |tok| updateU32(&hasher, tok);
    var out: Digest = undefined;
    hasher.final(&out);
    return out;
}

/// Derives a domain-separated SHA-256 spill key binding weights, RoPE, KV dtype, page salt, and token prefix.
pub fn deriveSpillKey(spec: KeySpec) SpillKey {
    var hasher = Sha256.init(.{});
    updateLengthPrefixed(&hasher, key_domain);
    hasher.update(&spec.model_weight_sha256);
    hasher.update(&spec.rope_config_hash);
    hasher.update(&.{@backingInt(spec.kv_dtype)});
    hasher.update(&spec.page_salt);
    hasher.update(&spec.token_prefix_hash);
    var out: SpillKey = undefined;
    hasher.final(&out);
    return out;
}

pub fn formatHex(key: SpillKey) [Sha256.digest_length * 2]u8 {
    return std.fmt.bytesToHex(key, .lower);
}

pub fn parseHex(hex: []const u8) !SpillKey {
    if (hex.len != Sha256.digest_length * 2) return error.InvalidHexLength;
    var out: SpillKey = undefined;
    _ = try std.fmt.hexToBytes(&out, hex);
    return out;
}

pub fn keyLessThan(a: SpillKey, b: SpillKey) bool {
    return std.mem.order(u8, &a, &b) == .lt;
}
