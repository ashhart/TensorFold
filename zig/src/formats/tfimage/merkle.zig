//! SHA-256 Merkle roots over 1 MiB leaves, hashed as RFC 6962 does so that a leaf can never pass for a node.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Digest = [32]u8;
pub const leaf_size = 1 << 20;

/// How many leaves a payload of `size` bytes has. No payload is empty.
pub fn leafCount(size: u64) u64 {
    std.debug.assert(size > 0);
    return (size - 1) / leaf_size + 1;
}

pub fn leafDigest(chunk: []const u8) Digest {
    var h = Sha256.init(.{});
    h.update(&[_]u8{0});
    h.update(chunk);
    return h.finalResult();
}

/// The root over at least one leaf. The left half is the widest complete tree that leaves some for the right.
pub fn rootOf(leaves: []const Digest) Digest {
    std.debug.assert(leaves.len > 0);
    if (leaves.len == 1) return leaves[0];
    var split: usize = 1;
    while (split * 2 < leaves.len) split *= 2;
    var h = Sha256.init(.{});
    h.update(&[_]u8{1});
    h.update(&rootOf(leaves[0..split]));
    h.update(&rootOf(leaves[split..]));
    return h.finalResult();
}

test "tfimage merkle: the Certificate Transparency reference leaves give their published roots" {
    const inputs = [_][]const u8{
        "",
        "\x00",
        "\x10",
        "\x20\x21",
        "\x30\x31",
        "\x40\x41\x42\x43",
        "\x50\x51\x52\x53\x54\x55\x56\x57",
        "\x60\x61\x62\x63\x64\x65\x66\x67\x68\x69\x6a\x6b\x6c\x6d\x6e\x6f",
    };
    const roots = [_][]const u8{
        "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
        "fac54203e7cc696cf0dfcb42c92a1d9dbaf70ad9e621f4bd8d98662f00e3c125",
        "aeb6bcfe274b70a14fb067a5e5578264db0fa9b51af5e0ba159158f329e06e77",
        "d37ee418976dd95753c1c73862b9398fa2a2cf9b4ff0fdfe8b30cd95209614b7",
        "4e3bbb1f7b478dcfe71fb631631519a3bca12c9aefca1612bfce4c13a86264d4",
        "76e67dadbcdf1e10e1b74ddc608abd2f98dfb16fbce75277b5232a127f2087ef",
        "ddb89be403809e325750d3d263cd78929c2942b7942a34b77e122c9594a74c8c",
        "5dc9da79a70659a9ad559cb701ded9a2ab9d823aad2f4960cfe370eff4604328",
    };
    var leaves: [inputs.len]Digest = undefined;
    for (inputs, roots, 0..) |input, want, i| {
        leaves[i] = leafDigest(input);
        const got = std.fmt.bytesToHex(rootOf(leaves[0 .. i + 1]), .lower);
        try std.testing.expectEqualStrings(want, &got);
    }
}

test "tfimage merkle: a new leaf starts every 1 MiB" {
    try std.testing.expectEqual(@as(u64, 1), leafCount(1));
    try std.testing.expectEqual(@as(u64, 1), leafCount(leaf_size));
    try std.testing.expectEqual(@as(u64, 2), leafCount(leaf_size + 1));
    try std.testing.expectEqual(@as(u64, 1 << 44), leafCount(std.math.maxInt(u64)));
}
