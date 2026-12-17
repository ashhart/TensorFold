//! Content-addressed prefix-chain keys and edit-prefix preservation for cross-restart KV blocks.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const Digest = [Sha256.digest_length]u8;
pub const BlockKey = Digest;
pub const root_parent_key: BlockKey = @splat(0);

pub const block_key_domain = "tf.kv-brain.block-key.v1";
const arch_domain = "tf.kv-brain.model-arch.v1";
const layout_domain = "tf.kv-brain.kv-layout.v1";
const rope_domain = "tf.kv-brain.loop-rope.v1";

pub const WeightFormat = enum(u16) {
    tfq = 1,
};

pub const KvDtype = enum(u8) {
    bf16 = 1,
    f16 = 2,
    f32 = 3,
    fp8_e4m3 = 4,
    q8_0 = 5,
};

pub const ModelArchSpec = struct {
    arch_tag: []const u8,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    weight_format: WeightFormat = .tfq,
};

pub const KvLayoutSpec = struct {
    kv_dtype: KvDtype,
    page_stride_bytes: u64,
    block_tokens: u32,
    layout_version: u16 = 1,
};

pub const LoopRopeSpec = struct {
    loop_gear: u32,
    rope_theta_bits: u64,
    rope_scale_bits: u64,
    rope_dim: u32,
    yarn_factor_bits: u64 = 0,
    sliding_window: u32 = 0,
};

/// Cryptographic seal binding a KV block chain to exact weights, architecture, KV layout, and RoPE/loop settings.
pub const BlockSeal = struct {
    weight_revision_sha256: Digest,
    model_arch_hash: Digest,
    kv_layout_hash: Digest,
    loop_gear_and_rope_hash: Digest,
    block_tokens: u32,

    pub fn validate(self: BlockSeal) !void {
        if (self.block_tokens == 0) return error.InvalidBlockSize;
    }
};

pub const PrefixMatch = struct {
    matched_blocks: usize,
    matched_tokens: usize,
    first_diff_token: usize,
    split_boundary_safe: bool,
    last_key: ?BlockKey,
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

fn updateBytes(hasher: *Sha256, bytes: []const u8) void {
    updateU64(hasher, bytes.len);
    hasher.update(bytes);
}

pub fn hashModelArch(spec: ModelArchSpec) Digest {
    var hasher = Sha256.init(.{});
    updateBytes(&hasher, arch_domain);
    updateBytes(&hasher, spec.arch_tag);
    updateU32(&hasher, spec.num_layers);
    updateU32(&hasher, spec.num_kv_heads);
    updateU32(&hasher, spec.head_dim);
    updateU16(&hasher, @backingInt(spec.weight_format));
    var out: Digest = undefined;
    hasher.final(&out);
    return out;
}

pub fn hashKvLayout(spec: KvLayoutSpec) Digest {
    var hasher = Sha256.init(.{});
    updateBytes(&hasher, layout_domain);
    hasher.update(&.{@backingInt(spec.kv_dtype)});
    updateU64(&hasher, spec.page_stride_bytes);
    updateU32(&hasher, spec.block_tokens);
    updateU16(&hasher, spec.layout_version);
    var out: Digest = undefined;
    hasher.final(&out);
    return out;
}

pub fn hashLoopGearAndRope(spec: LoopRopeSpec) Digest {
    var hasher = Sha256.init(.{});
    updateBytes(&hasher, rope_domain);
    updateU32(&hasher, spec.loop_gear);
    updateU64(&hasher, spec.rope_theta_bits);
    updateU64(&hasher, spec.rope_scale_bits);
    updateU32(&hasher, spec.rope_dim);
    updateU64(&hasher, spec.yarn_factor_bits);
    updateU32(&hasher, spec.sliding_window);
    var out: Digest = undefined;
    hasher.final(&out);
    return out;
}

/// Derives one chained block key from its parent key, cryptographic seal, and exact block token slice.
pub fn deriveBlockKey(seal: BlockSeal, parent_key: BlockKey, tokens: []const u32) !BlockKey {
    try seal.validate();
    if (tokens.len != seal.block_tokens) return error.BlockTokenCountMismatch;
    var hasher = Sha256.init(.{});
    updateBytes(&hasher, block_key_domain);
    hasher.update(&parent_key);
    hasher.update(&seal.weight_revision_sha256);
    hasher.update(&seal.model_arch_hash);
    hasher.update(&seal.kv_layout_hash);
    hasher.update(&seal.loop_gear_and_rope_hash);
    updateU32(&hasher, seal.block_tokens);
    for (tokens) |token_id| updateU32(&hasher, token_id);
    var out: BlockKey = undefined;
    hasher.final(&out);
    return out;
}

/// Derives keys for every complete block in `tokens`; any trailing partial block is excluded.
pub fn deriveBlockChain(allocator: Allocator, seal: BlockSeal, tokens: []const u32) ![]BlockKey {
    try seal.validate();
    const stride: usize = seal.block_tokens;
    const count = tokens.len / stride;
    const keys = try allocator.alloc(BlockKey, count);
    errdefer allocator.free(keys);
    var parent = root_parent_key;
    for (0..count) |i| {
        const start = i * stride;
        parent = try deriveBlockKey(seal, parent, tokens[start .. start + stride]);
        keys[i] = parent;
    }
    return keys;
}

pub fn firstDifferingToken(a: []const u32, b: []const u32) usize {
    const common = @min(a.len, b.len);
    for (0..common) |i| {
        if (a[i] != b[i]) return i;
    }
    return common;
}

/// Walks the content-addressed block chain and preserves every unchanged complete block before the first edit.
pub fn longestExactPrefixBlocks(
    seal: BlockSeal,
    cached_tokens: []const u32,
    edited_tokens: []const u32,
) !PrefixMatch {
    try seal.validate();
    const stride: usize = seal.block_tokens;
    const first_diff = firstDifferingToken(cached_tokens, edited_tokens);
    const max_blocks = first_diff / stride;
    var parent_a = root_parent_key;
    var parent_b = root_parent_key;
    var matched_blocks: usize = 0;
    var last_key: ?BlockKey = null;
    for (0..max_blocks) |i| {
        const start = i * stride;
        const end = start + stride;
        const key_a = try deriveBlockKey(seal, parent_a, cached_tokens[start..end]);
        const key_b = try deriveBlockKey(seal, parent_b, edited_tokens[start..end]);
        if (!std.mem.eql(u8, &key_a, &key_b)) break;
        parent_a = key_a;
        parent_b = key_b;
        matched_blocks += 1;
        last_key = key_a;
    }
    return .{
        .matched_blocks = matched_blocks,
        .matched_tokens = matched_blocks * stride,
        .first_diff_token = first_diff,
        .split_boundary_safe = true,
        .last_key = last_key,
    };
}

/// Adds a UTF-8 / token-merge split-boundary guard so edits splitting or merging a boundary token never reuse it.
pub fn longestExactPrefixBlocksWithByteBoundary(
    seal: BlockSeal,
    cached_tokens: []const u32,
    edited_tokens: []const u32,
    cached_token_byte_ends: []const usize,
    edit_byte_offset: usize,
) !PrefixMatch {
    try seal.validate();
    if (cached_token_byte_ends.len != cached_tokens.len) return error.ByteBoundaryLengthMismatch;
    var prev_end: usize = 0;
    var boundary_tokens: usize = 0;
    var split_safe = true;
    for (cached_token_byte_ends) |end_byte| {
        if (end_byte < prev_end) return error.NonMonotonicTokenBytes;
        if (end_byte < edit_byte_offset) {
            boundary_tokens += 1;
        } else if (end_byte == edit_byte_offset) {
            boundary_tokens += 1;
        } else {
            if (prev_end < edit_byte_offset) split_safe = false;
            break;
        }
        prev_end = end_byte;
    }
    const stride: usize = seal.block_tokens;
    const token_diff = firstDifferingToken(cached_tokens, edited_tokens);
    const effective_diff = @min(token_diff, boundary_tokens);
    const max_blocks = effective_diff / stride;
    var parent_a = root_parent_key;
    var parent_b = root_parent_key;
    var matched_blocks: usize = 0;
    var last_key: ?BlockKey = null;
    for (0..max_blocks) |i| {
        const start = i * stride;
        const end = start + stride;
        const key_a = try deriveBlockKey(seal, parent_a, cached_tokens[start..end]);
        const key_b = try deriveBlockKey(seal, parent_b, edited_tokens[start..end]);
        if (!std.mem.eql(u8, &key_a, &key_b)) break;
        parent_a = key_a;
        parent_b = key_b;
        matched_blocks += 1;
        last_key = key_a;
    }
    return .{
        .matched_blocks = matched_blocks,
        .matched_tokens = matched_blocks * stride,
        .first_diff_token = effective_diff,
        .split_boundary_safe = split_safe,
        .last_key = last_key,
    };
}

pub fn formatHex(key: BlockKey) [Sha256.digest_length * 2]u8 {
    return std.fmt.bytesToHex(key, .lower);
}

pub fn parseHex(hex: []const u8) !BlockKey {
    if (hex.len != Sha256.digest_length * 2) return error.InvalidHexLength;
    var out: BlockKey = undefined;
    _ = try std.fmt.hexToBytes(&out, hex);
    return out;
}
