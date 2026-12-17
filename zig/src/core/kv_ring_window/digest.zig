const std = @import("std");
const t = @import("types.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

fn identity(hash: *Sha256, config: t.Config) void {
    hash.update(&config.weight_revision);
    var fields: [8]u8 = undefined;
    std.mem.writeInt(u32, fields[0..4], config.kv_format_id, .little);
    std.mem.writeInt(u32, fields[4..8], config.block_tokens, .little);
    hash.update(&fields);
}

pub fn genesisDigest(config: t.Config) t.Digest {
    var hash = Sha256.init(.{});
    hash.update("kv-ring-window/genesis/v1\x00");
    identity(&hash, config);
    return hash.finalResult();
}

pub fn chainDigest(config: t.Config, logical_block: u64, previous: t.Digest, content: t.Digest) t.Digest {
    var hash = Sha256.init(.{});
    hash.update("kv-ring-window/block/v1\x00");
    identity(&hash, config);
    var index: [8]u8 = undefined;
    std.mem.writeInt(u64, &index, logical_block, .little);
    hash.update(&index);
    hash.update(&previous);
    hash.update(&content);
    return hash.finalResult();
}
