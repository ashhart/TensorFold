//! RFC 6962's hash tree over a list of digests: one root for all, and a short proof that one of them is in it.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Digest = [32]u8;

/// The most digests a proof holds: the list's length is a u32.
pub const longest = 32;

/// The root over `leaves` in their order; the root of none is the digest of nothing.
pub fn root(leaves: []const Digest) Digest {
    if (leaves.len == 0) return hash(&.{});
    if (leaves.len == 1) return hash(&.{ "\x00", &leaves[0] });
    const k = split(leaves.len);
    const left = root(leaves[0..k]);
    const right = root(leaves[k..]);
    return hash(&.{ "\x01", &left, &right });
}

/// What `holds` needs beside leaf `i` itself: the other half's root at each level, from the leaf up.
pub fn prove(leaves: []const Digest, i: usize, out: *[longest]Digest) []const Digest {
    if (leaves.len <= 1) return out[0..0];
    const k = split(leaves.len);
    const n = if (i < k) prove(leaves[0..k], i, out).len else prove(leaves[k..], i - k, out).len;
    out[n] = if (i < k) root(leaves[k..]) else root(leaves[0..k]);
    return out[0 .. n + 1];
}

/// Whether `leaf` is number `i` of the `n` digests whose root is `want`.
pub fn holds(leaf: Digest, i: usize, n: usize, proof: []const Digest, want: Digest) bool {
    if (i >= n) return false;
    const got = climb(leaf, i, n, proof) orelse return false;
    return std.mem.eql(u8, &got, &want);
}

/// The root that `proof` leads to, or null when its length is not that of a proof for `n` digests.
fn climb(leaf: Digest, i: usize, n: usize, proof: []const Digest) ?Digest {
    if (n == 1) return if (proof.len == 0) hash(&.{ "\x00", &leaf }) else null;
    if (proof.len == 0) return null;
    const k = split(n);
    const other = proof[proof.len - 1];
    const below = proof[0 .. proof.len - 1];
    if (i < k) {
        const left = climb(leaf, i, k, below) orelse return null;
        return hash(&.{ "\x01", &left, &other });
    }
    const right = climb(leaf, i - k, n - k, below) orelse return null;
    return hash(&.{ "\x01", &other, &right });
}

/// The largest power of two below `n`, which is at least 2: the left half's leaves.
fn split(n: usize) usize {
    return @as(usize, 1) << std.math.log2_int(usize, n - 1);
}

fn hash(parts: []const []const u8) Digest {
    var h = Sha256.init(.{});
    for (parts) |p| h.update(p);
    return h.finalResult();
}
