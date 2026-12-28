const std = @import("std");

pub const Sha256 = std.crypto.hash.sha2.Sha256;
pub const BlockDigest = [Sha256.digest_length]u8;

const BLOCK_DOMAIN_TAG = "tensorfold.prefix_tree_cow.block.v1";
const TENANT_DOMAIN_TAG = "tensorfold.prefix_tree_cow.tenant.v1";

pub const HashError = error{
    EmptyTenantId,
    EmptyModelDigest,
    InvalidBlockSize,
    InvalidBlockLength,
};

fn updateLeU32(h: *Sha256, value: u32) void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, value, .little);
    h.update(&buf);
}

fn updateLeU64(h: *Sha256, value: u64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, value, .little);
    h.update(&buf);
}

fn updateLenPrefixedBytes(h: *Sha256, bytes: []const u8) void {
    updateLeU64(h, @intCast(bytes.len));
    h.update(bytes);
}

/// Computes a domain-separated digest binding tenant identity and model revision.
pub fn hashTenantScope(tenant_id: []const u8, model_digest: []const u8) HashError!BlockDigest {
    if (tenant_id.len == 0) return error.EmptyTenantId;
    if (model_digest.len == 0) return error.EmptyModelDigest;

    var h = Sha256.init(.{});
    updateLenPrefixedBytes(&h, TENANT_DOMAIN_TAG);
    updateLenPrefixedBytes(&h, tenant_id);
    updateLenPrefixedBytes(&h, model_digest);
    var out: BlockDigest = undefined;
    h.final(&out);
    return out;
}

/// Computes chained SHA-256 block key with strict length-prefixed domain separation and tenant binding.
pub fn computeBlockDigest(
    parent_digest: ?BlockDigest,
    tenant_id: []const u8,
    model_digest: []const u8,
    block_size: u32,
    tokens: []const u32,
) HashError!BlockDigest {
    if (tenant_id.len == 0) return error.EmptyTenantId;
    if (model_digest.len == 0) return error.EmptyModelDigest;
    if (block_size == 0) return error.InvalidBlockSize;
    if (tokens.len != @as(usize, block_size)) return error.InvalidBlockLength;

    var h = Sha256.init(.{});
    updateLenPrefixedBytes(&h, BLOCK_DOMAIN_TAG);
    if (parent_digest) |parent| {
        h.update(&[_]u8{1});
        h.update(&parent);
    } else {
        const zero_parent: BlockDigest = @splat(0);
        h.update(&[_]u8{0});
        h.update(&zero_parent);
    }
    updateLenPrefixedBytes(&h, tenant_id);
    updateLenPrefixedBytes(&h, model_digest);
    updateLeU32(&h, block_size);
    updateLeU64(&h, @intCast(tokens.len));
    for (tokens) |tok| {
        updateLeU32(&h, tok);
    }
    var out: BlockDigest = undefined;
    h.final(&out);
    return out;
}
