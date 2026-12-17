//! Content-addressed model seals, rolling Merkle prefix keys and UTF-8-safe edit-prefix diffing.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const Digest = [Sha256.digest_length]u8;

pub const default_block_tokens: u32 = 64;
pub const max_block_tokens: u32 = 4096;
pub const seal_encoded_size: usize = 168;

const seal_domain = "tensorfold.kv-brain.model-seal.v1\x00";
const block_domain = "tensorfold.kv-brain.merkle-block.v1\x00";

pub const Error = error{
    InvalidBlockTokens,
    InvalidUtf8BoundaryMap,
    BufferTooSmall,
    TokenCountOverflow,
};

/// Canonical identity for model weights, tokenizer, RoPE, quantization, loop gear and recurrent layout.
pub const ModelSeal = struct {
    weight_revision: Digest,
    tokenizer: Digest,
    extra_fingerprint: Digest = @splat(0),
    arch_id: u32,
    kv_quant_kind: u16,
    rope_kind: u16,
    rope_theta_bits: u64,
    loop_gear: u32,
    head_dim: u32,
    kv_heads: u32,
    layers: u32,
    recurrent_state_bytes: u64 = 0,

    pub fn canonicalDigest(self: ModelSeal) Digest {
        var h = Sha256.init(.{});
        h.update(seal_domain);
        var encoded: [seal_encoded_size]u8 = undefined;
        self.encodeFields(&encoded);
        h.update(encoded[0 .. seal_encoded_size - Sha256.digest_length]);
        return h.finalResult();
    }

    pub fn eql(a: ModelSeal, b: ModelSeal) bool {
        return std.mem.eql(u8, &a.weight_revision, &b.weight_revision) and
            std.mem.eql(u8, &a.tokenizer, &b.tokenizer) and
            std.mem.eql(u8, &a.extra_fingerprint, &b.extra_fingerprint) and
            a.arch_id == b.arch_id and
            a.kv_quant_kind == b.kv_quant_kind and
            a.rope_kind == b.rope_kind and
            a.rope_theta_bits == b.rope_theta_bits and
            a.loop_gear == b.loop_gear and
            a.head_dim == b.head_dim and
            a.kv_heads == b.kv_heads and
            a.layers == b.layers and
            a.recurrent_state_bytes == b.recurrent_state_bytes;
    }

    pub fn encode(self: ModelSeal, out: *[seal_encoded_size]u8) void {
        self.encodeFields(out);
        var h = Sha256.init(.{});
        h.update(seal_domain);
        h.update(out[0 .. seal_encoded_size - Sha256.digest_length]);
        const digest = h.finalResult();
        @memcpy(out[seal_encoded_size - Sha256.digest_length ..], &digest);
    }

    pub fn decode(raw: *const [seal_encoded_size]u8) ?ModelSeal {
        const seal = ModelSeal{
            .weight_revision = raw[0..32].*,
            .tokenizer = raw[32..64].*,
            .extra_fingerprint = raw[64..96].*,
            .arch_id = std.mem.readInt(u32, raw[96..100], .little),
            .kv_quant_kind = std.mem.readInt(u16, raw[100..102], .little),
            .rope_kind = std.mem.readInt(u16, raw[102..104], .little),
            .rope_theta_bits = std.mem.readInt(u64, raw[104..112], .little),
            .loop_gear = std.mem.readInt(u32, raw[112..116], .little),
            .head_dim = std.mem.readInt(u32, raw[116..120], .little),
            .kv_heads = std.mem.readInt(u32, raw[120..124], .little),
            .layers = std.mem.readInt(u32, raw[124..128], .little),
            .recurrent_state_bytes = std.mem.readInt(u64, raw[128..136], .little),
        };
        const expected = seal.canonicalDigest();
        if (!std.mem.eql(u8, &expected, raw[136..168])) return null;
        return seal;
    }

    fn encodeFields(self: ModelSeal, out: *[seal_encoded_size]u8) void {
        @memcpy(out[0..32], &self.weight_revision);
        @memcpy(out[32..64], &self.tokenizer);
        @memcpy(out[64..96], &self.extra_fingerprint);
        std.mem.writeInt(u32, out[96..100], self.arch_id, .little);
        std.mem.writeInt(u16, out[100..102], self.kv_quant_kind, .little);
        std.mem.writeInt(u16, out[102..104], self.rope_kind, .little);
        std.mem.writeInt(u64, out[104..112], self.rope_theta_bits, .little);
        std.mem.writeInt(u32, out[112..116], self.loop_gear, .little);
        std.mem.writeInt(u32, out[116..120], self.head_dim, .little);
        std.mem.writeInt(u32, out[120..124], self.kv_heads, .little);
        std.mem.writeInt(u32, out[124..128], self.layers, .little);
        std.mem.writeInt(u64, out[128..136], self.recurrent_state_bytes, .little);
        @memset(out[136..168], 0);
    }
};

/// Rolling Merkle key for one aligned token block within a sealed model namespace.
pub const BlockKey = struct {
    digest: Digest,
    parent_digest: Digest,
    block_index: u32,
    block_tokens: u32,
    token_count: u32,

    pub fn eql(a: BlockKey, b: BlockKey) bool {
        return std.mem.eql(u8, &a.digest, &b.digest) and
            std.mem.eql(u8, &a.parent_digest, &b.parent_digest) and
            a.block_index == b.block_index and
            a.block_tokens == b.block_tokens and
            a.token_count == b.token_count;
    }
};

/// Optional UTF-8 byte map aligned to cached tokens to prevent mid-codepoint checkpoints.
pub const Utf8BoundaryMap = struct {
    bytes: []const u8,
    token_end_bytes: []const usize,
};

/// Exact edit-prefix result locating the largest safe aligned checkpoint before any edit.
pub const PrefixMatch = struct {
    first_diff_token: usize,
    checkpoint_tokens: usize,
    checkpoint_blocks: usize,
    utf8_stepbacks: usize,
};

pub fn validateBlockTokens(block_tokens: u32) Error!void {
    if (block_tokens == 0 or block_tokens > max_block_tokens) return error.InvalidBlockTokens;
}

/// Computes the next rolling block digest from the parent digest and one aligned token block.
pub fn stepBlockHash(parent: Digest, block_tokens: u32, block_index: u32, tokens: []const u32) Error!Digest {
    try validateBlockTokens(block_tokens);
    if (tokens.len != block_tokens) return error.InvalidBlockTokens;
    var h = Sha256.init(.{});
    h.update(block_domain);
    h.update(&parent);
    var meta: [12]u8 = undefined;
    std.mem.writeInt(u32, meta[0..4], block_tokens, .little);
    std.mem.writeInt(u32, meta[4..8], block_index, .little);
    std.mem.writeInt(u32, meta[8..12], @intCast(tokens.len), .little);
    h.update(&meta);
    var tok_buf: [64 * 4]u8 = undefined;
    var at: usize = 0;
    while (at < tokens.len) {
        const take: usize = @min(@as(usize, 64), tokens.len - at);
        for (tokens[at .. at + take], 0..) |tok, i| {
            std.mem.writeInt(u32, tok_buf[i * 4 ..][0..4], tok, .little);
        }
        h.update(tok_buf[0 .. take * 4]);
        at += take;
    }
    return h.finalResult();
}

/// Computes rolling Merkle block keys into caller-provided storage without heap allocation.
pub fn computeBlockChainInto(out: []BlockKey, seal: ModelSeal, block_tokens: u32, tokens: []const u32) Error!usize {
    try validateBlockTokens(block_tokens);
    const block_len: usize = block_tokens;
    const block_count = tokens.len / block_len;
    if (out.len < block_count) return error.BufferTooSmall;
    if (block_count > std.math.maxInt(u32)) return error.TokenCountOverflow;
    const total_covered = std.math.mul(usize, block_count, block_len) catch return error.TokenCountOverflow;
    if (total_covered > std.math.maxInt(u32)) return error.TokenCountOverflow;
    var parent = seal.canonicalDigest();
    for (0..block_count) |idx| {
        const start = idx * block_len;
        const block_idx: u32 = @intCast(idx);
        const digest = try stepBlockHash(parent, block_tokens, block_idx, tokens[start .. start + block_len]);
        out[idx] = .{
            .digest = digest,
            .parent_digest = parent,
            .block_index = block_idx,
            .block_tokens = block_tokens,
            .token_count = @intCast(start + block_len),
        };
        parent = digest;
    }
    return block_count;
}

/// Allocates and returns rolling Merkle block keys for all complete aligned blocks of `tokens`.
pub fn computeBlockChain(a: Allocator, seal: ModelSeal, block_tokens: u32, tokens: []const u32) (Error || Allocator.Error)![]BlockKey {
    try validateBlockTokens(block_tokens);
    const block_count = tokens.len / @as(usize, block_tokens);
    const out = try a.alloc(BlockKey, block_count);
    errdefer a.free(out);
    _ = try computeBlockChainInto(out, seal, block_tokens, tokens);
    return out;
}

/// Returns true iff `offset` lands on a valid UTF-8 codepoint boundary within `bytes`.
pub fn isUtf8CodepointBoundary(bytes: []const u8, offset: usize) bool {
    if (offset > bytes.len) return false;
    if (offset == 0) return true;
    if (offset < bytes.len and (bytes[offset] & 0xC0) == 0x80) return false;
    var lead_pos = offset - 1;
    var back: usize = 0;
    while (back < 3 and lead_pos > 0 and (bytes[lead_pos] & 0xC0) == 0x80) : (back += 1) {
        lead_pos -= 1;
    }
    if ((bytes[lead_pos] & 0xC0) == 0x80) return false;
    const seq_len = std.unicode.utf8ByteSequenceLength(bytes[lead_pos]) catch return false;
    if (lead_pos + seq_len != offset) return false;
    _ = std.unicode.utf8Decode(bytes[lead_pos..offset]) catch return false;
    return true;
}

fn validateUtf8Map(map: Utf8BoundaryMap, token_len: usize) Error!void {
    if (map.token_end_bytes.len != token_len) return error.InvalidUtf8BoundaryMap;
    var prev: usize = 0;
    for (map.token_end_bytes) |off| {
        if (off < prev or off > map.bytes.len) return error.InvalidUtf8BoundaryMap;
        prev = off;
    }
}

/// Finds the largest aligned, UTF-8-safe checkpoint boundary strictly before the first edited token.
pub fn longestMatchingPrefix(
    cached_tokens: []const u32,
    new_tokens: []const u32,
    block_tokens: u32,
    utf8_map: ?Utf8BoundaryMap,
) Error!PrefixMatch {
    try validateBlockTokens(block_tokens);
    if (utf8_map) |map| try validateUtf8Map(map, cached_tokens.len);
    const min_len = @min(cached_tokens.len, new_tokens.len);
    var diff: usize = 0;
    while (diff < min_len and cached_tokens[diff] == new_tokens[diff]) : (diff += 1) {}
    const block_len: usize = block_tokens;
    var blocks = diff / block_len;
    var stepbacks: usize = 0;
    if (utf8_map) |map| {
        while (blocks > 0) {
            const end_token = blocks * block_len;
            const byte_off = map.token_end_bytes[end_token - 1];
            if (isUtf8CodepointBoundary(map.bytes, byte_off)) break;
            blocks -= 1;
            stepbacks += 1;
        }
    }
    return .{
        .first_diff_token = diff,
        .checkpoint_tokens = blocks * block_len,
        .checkpoint_blocks = blocks,
        .utf8_stepbacks = stepbacks,
    };
}
