const std = @import("std");
const builtin = @import("builtin");
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Fixed 256-bit SHA-256 digest used for chained prefix-block keys and exact slice commitments.
pub const Digest = [Sha256.digest_length]u8;

/// Canonical zero chain seed used as the predecessor digest for block 0.
pub const zero_digest: Digest = @splat(0);

/// Minimum supported power-of-two token block width.
pub const min_block_tokens: u32 = 16;

/// Maximum supported power-of-two token block width.
pub const max_block_tokens: u32 = 1024;

/// Domain tag hashed ahead of every chained block digest to prevent cross-context reuse.
pub const chain_domain = "tensorfold.prefix-block-chain.v1\x00";

/// Domain tag hashed ahead of every single-block token-slice digest.
pub const slice_domain = "tensorfold.prefix-block-slice.v1\x00";

/// Errors raised during block-width validation, chaining, or exact token verification.
pub const HashError = error{
    InvalidBlockSize,
    InvalidBlockLength,
    PrefixLengthOverflow,
};

/// Immutable isolation namespace binding a prefix chain to one weight revision, KV layout, and block width.
pub const PrefixScope = struct {
    weight_revision_sha: Digest,
    kv_format_id: u32,
    block_tokens: u32,

    /// Validates that `block_tokens` is a power of two within `[16, 1024]`.
    pub fn validate(self: PrefixScope) HashError!void {
        return validateBlockTokens(self.block_tokens);
    }
};

/// Result of verifying candidate blocks token-for-token against stored slices and slice digests.
pub const BlockVerifyResult = struct {
    matched: bool,
    tokens_compared: usize,
    mismatch_offset: ?usize,
};

/// Result of fail-closed exact prefix verification across a contiguous sequence of candidate blocks.
pub const ExactVerifyResult = struct {
    matched_blocks: u32,
    matched_tokens: usize,
    tokens_compared: usize,
    mismatch_block_index: ?u32,
    mismatch_token_offset: ?usize,
};

/// Returns true iff `block_tokens` is a power of two in `[min_block_tokens, max_block_tokens]`.
pub fn isValidBlockTokens(block_tokens: u32) bool {
    return block_tokens >= min_block_tokens and
        block_tokens <= max_block_tokens and
        std.math.isPowerOfTwo(block_tokens);
}

/// Fails closed with `error.InvalidBlockSize` unless `block_tokens` is a power of two in `16..1024`.
pub fn validateBlockTokens(block_tokens: u32) HashError!void {
    if (!isValidBlockTokens(block_tokens)) return error.InvalidBlockSize;
}

/// Computes the number of complete `block_tokens`-wide blocks in `token_count`.
pub fn fullBlockCount(token_count: usize, block_tokens: u32) HashError!u32 {
    try validateBlockTokens(block_tokens);
    const blocks = token_count / @as(usize, block_tokens);
    return std.math.cast(u32, blocks) orelse error.PrefixLengthOverflow;
}

fn updateTokensLe(hasher: *Sha256, tokens: []const u32) void {
    if (comptime builtin.cpu.arch.endian() == .little) {
        hasher.update(std.mem.sliceAsBytes(tokens));
        return;
    }
    var buf: [256]u8 = undefined;
    var offset: usize = 0;
    while (offset < tokens.len) {
        const chunk = @min(tokens.len - offset, buf.len / 4);
        for (tokens[offset .. offset + chunk], 0..) |tok, idx| {
            std.mem.writeInt(u32, buf[idx * 4 ..][0..4], tok, .little);
        }
        hasher.update(buf[0 .. chunk * 4]);
        offset += chunk;
    }
}

/// Computes the canonical SHA-256 commitment for one fixed-size token block in little-endian order.
pub fn tokenSliceDigest(block: []const u32, block_tokens: u32) HashError!Digest {
    try validateBlockTokens(block_tokens);
    if (block.len != @as(usize, block_tokens)) return error.InvalidBlockLength;
    var h = Sha256.init(.{});
    h.update(slice_domain);
    var width_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &width_le, block_tokens, .little);
    h.update(&width_le);
    updateTokensLe(&h, block);
    return h.finalResult();
}

/// Chains one fixed-size token block onto `prev_chain_digest` under `(weight_revision_sha, kv_format_id)`.
pub fn chainBlockDigest(
    weight_revision_sha: Digest,
    kv_format_id: u32,
    prev_chain_digest: Digest,
    block: []const u32,
    block_tokens: u32,
) HashError!Digest {
    try validateBlockTokens(block_tokens);
    if (block.len != @as(usize, block_tokens)) return error.InvalidBlockLength;
    var h = Sha256.init(.{});
    h.update(chain_domain);
    h.update(&weight_revision_sha);
    var meta_le: [8]u8 = undefined;
    std.mem.writeInt(u32, meta_le[0..4], kv_format_id, .little);
    std.mem.writeInt(u32, meta_le[4..8], block_tokens, .little);
    h.update(&meta_le);
    h.update(&prev_chain_digest);
    updateTokensLe(&h, block);
    return h.finalResult();
}

/// Computes chained digests (and optional per-block slice digests) for every complete block of `tokens`.
pub fn chainPrefixDigests(
    tokens: []const u32,
    scope: PrefixScope,
    out_chain: []Digest,
    out_slice: ?[]Digest,
) HashError!u32 {
    const blocks = try fullBlockCount(tokens.len, scope.block_tokens);
    if (out_chain.len < @as(usize, blocks)) return error.InvalidBlockLength;
    if (out_slice) |slice_buf| {
        if (slice_buf.len < @as(usize, blocks)) return error.InvalidBlockLength;
    }
    const width: usize = @as(usize, scope.block_tokens);
    var prev = zero_digest;
    var b: u32 = 0;
    while (b < blocks) : (b += 1) {
        const start = @as(usize, b) * width;
        const block = tokens[start .. start + width];
        const next = try chainBlockDigest(
            scope.weight_revision_sha,
            scope.kv_format_id,
            prev,
            block,
            scope.block_tokens,
        );
        out_chain[b] = next;
        if (out_slice) |slice_buf| {
            slice_buf[b] = try tokenSliceDigest(block, scope.block_tokens);
        }
        prev = next;
    }
    return blocks;
}

/// Verifies one candidate block token-for-token and cross-checks its stored `expected_slice_digest`.
pub fn verifyExactBlockTokens(
    query_block: []const u32,
    stored_block: []const u32,
    expected_slice_digest: Digest,
    block_tokens: u32,
) HashError!BlockVerifyResult {
    try validateBlockTokens(block_tokens);
    const width: usize = @as(usize, block_tokens);
    if (query_block.len != width or stored_block.len != width) return error.InvalidBlockLength;
    var i: usize = 0;
    while (i < width) : (i += 1) {
        if (query_block[i] != stored_block[i]) {
            return .{ .matched = false, .tokens_compared = i + 1, .mismatch_offset = i };
        }
    }
    const actual_digest = try tokenSliceDigest(stored_block, block_tokens);
    if (!std.mem.eql(u8, &actual_digest, &expected_slice_digest)) {
        return .{ .matched = false, .tokens_compared = width, .mismatch_offset = 0 };
    }
    return .{ .matched = true, .tokens_compared = width, .mismatch_offset = null };
}

/// Fail-closed exact token-slice prefix verifier truncating cleanly at the first mismatched block.
pub fn verifyExactPrefixTokens(
    query_tokens: []const u32,
    candidate_blocks: u32,
    block_tokens: u32,
    stored_blocks: []const []const u32,
    expected_slice_digests: ?[]const Digest,
) HashError!ExactVerifyResult {
    try validateBlockTokens(block_tokens);
    const width: usize = @as(usize, block_tokens);
    const required_tokens = std.math.mul(usize, @as(usize, candidate_blocks), width) catch {
        return error.PrefixLengthOverflow;
    };
    if (query_tokens.len < required_tokens or stored_blocks.len < @as(usize, candidate_blocks)) {
        return error.InvalidBlockLength;
    }
    if (expected_slice_digests) |digests| {
        if (digests.len < @as(usize, candidate_blocks)) return error.InvalidBlockLength;
    }
    var total_compared: usize = 0;
    var b: u32 = 0;
    while (b < candidate_blocks) : (b += 1) {
        const start = @as(usize, b) * width;
        const query_block = query_tokens[start .. start + width];
        const stored_block = stored_blocks[b];
        if (stored_block.len != width) return error.InvalidBlockLength;
        var i: usize = 0;
        while (i < width) : (i += 1) {
            total_compared += 1;
            if (query_block[i] != stored_block[i]) {
                return .{
                    .matched_blocks = b,
                    .matched_tokens = start,
                    .tokens_compared = total_compared,
                    .mismatch_block_index = b,
                    .mismatch_token_offset = i,
                };
            }
        }
        if (expected_slice_digests) |digests| {
            const actual_digest = try tokenSliceDigest(stored_block, block_tokens);
            if (!std.mem.eql(u8, &actual_digest, &digests[b])) {
                return .{
                    .matched_blocks = b,
                    .matched_tokens = start,
                    .tokens_compared = total_compared,
                    .mismatch_block_index = b,
                    .mismatch_token_offset = 0,
                };
            }
        }
    }
    return .{
        .matched_blocks = candidate_blocks,
        .matched_tokens = required_tokens,
        .tokens_compared = total_compared,
        .mismatch_block_index = null,
        .mismatch_token_offset = null,
    };
}

/// Extracts the little-endian 64-bit bucket hash prefix from a 256-bit digest.
pub fn digestToHash64(digest: Digest) u64 {
    return std.mem.readInt(u64, digest[0..8], .little);
}
