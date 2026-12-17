const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Key = [32]u8;
pub const RevisionSeal = [32]u8;
pub const root_parent: Key = @splat(0);

// Every execution setting affecting KV belongs in these caller-supplied canonical fields.
pub const Revision = struct {
    weights_revision: []const u8,
    model_arch: []const u8,
    kv_dtype: []const u8,
    kv_layout: []const u8,
    rope_settings: []const u8,
    loop_settings: []const u8,

    pub fn seal(self: Revision) RevisionSeal {
        var hash = Sha256.init(.{});
        hash.update("TFQ.inflight-prefix.revision.v1\x00");
        inline for (@typeInfo(Revision).@"struct".field_names) |name| {
            const value = @field(self, name);
            var size: [8]u8 = undefined;
            std.mem.writeInt(u64, &size, @intCast(value.len), .little);
            hash.update(&size);
            hash.update(value);
        }
        return hash.finalResult();
    }
};

// Token IDs have canonical little-endian u32 encoding, independent of host byte order.
pub fn blockKey(revision_seal: RevisionSeal, parent_key: Key, tokens: []const u32) Key {
    var hash = Sha256.init(.{});
    hash.update("TFQ.inflight-prefix.block.v1\x00");
    hash.update(&parent_key);
    hash.update(&revision_seal);
    for (tokens) |token| {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, token, .little);
        hash.update(&bytes);
    }
    return hash.finalResult();
}
