//! Adapter identity in prompt, prefix and KV cache keys: `none` leaves a key as it is; an adapter salts it apart.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const identity_namespace = "tensorfold.runtime_lora.cache_identity.v1\x00";
pub const salt_namespace = "tensorfold.runtime_lora.request_salt.v1\x00";

/// What a request's cached prompt states are computed under: the shared base alone (`none`), or one adapter.
pub const CacheIdentity = union(enum) {
    none,
    adapter: [32]u8,

    /// Adapter `id`'s identity: its ID, manifest SHA-256 (config and weights), overlay digest, rank and scale bits.
    pub fn of(id: []const u8, manifest: [32]u8, overlays: [32]u8, rank: usize, scale: f64) CacheIdentity {
        var h = Sha256.init(.{});
        h.update(identity_namespace);
        int(&h, id.len);
        h.update(id);
        h.update(&manifest);
        h.update(&overlays);
        int(&h, rank);
        int(&h, @as(u64, @bitCast(scale)));
        return .{ .adapter = h.finalResult() };
    }

    pub fn eql(x: CacheIdentity, y: CacheIdentity) bool {
        return switch (x) {
            .none => y == .none,
            .adapter => |d| y == .adapter and std.mem.eql(u8, &d, &y.adapter),
        };
    }
};

fn int(h: *Sha256, value: u64) void {
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, value, .little);
    h.update(&bytes);
}

/// A request's state salt: `request_salt` itself for none; with an adapter, a nonzero mix of the salt and identity.
pub fn requestSalt(request_salt: u64, identity: CacheIdentity) u64 {
    const d = switch (identity) {
        .none => return request_salt,
        .adapter => |d| d,
    };
    var h = Sha256.init(.{});
    h.update(salt_namespace);
    int(&h, request_salt);
    h.update(&d);
    const out = std.mem.readInt(u64, h.finalResult()[0..8], .little);
    return if (out == 0) 1 else out;
}
