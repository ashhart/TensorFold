const std = @import("std");
const Hmac = std.crypto.auth.hmac.sha2.HmacSha256;

pub const Key = [32]u8;
pub const Nonce = [32]u8;
pub const Tag = [Hmac.mac_length]u8;
pub const domain = "tensorfold/cluster-rendezvous/hmac-sha256/v1";

pub const Join = struct {
    group_id: []const u8,
    peer_rank: u32,
    world_size: u32,
    challenge_nonce: Nonce,

    pub fn valid(self: Join) bool {
        return self.group_id.len > 0 and self.world_size > 0 and self.peer_rank < self.world_size;
    }
};

/// The transcript is domain || group length (u64 BE) || group || rank (u32 BE) || size (u32 BE) || nonce.
pub fn sign(key: Key, join: Join) error{InvalidJoin}!Tag {
    if (!join.valid()) return error.InvalidJoin;
    const group_len = std.math.cast(u64, join.group_id.len) orelse return error.InvalidJoin;
    var length: [8]u8 = undefined;
    var rank: [4]u8 = undefined;
    var size: [4]u8 = undefined;
    std.mem.writeInt(u64, &length, group_len, .big);
    std.mem.writeInt(u32, &rank, join.peer_rank, .big);
    std.mem.writeInt(u32, &size, join.world_size, .big);
    var mac = Hmac.init(&key);
    mac.update(domain);
    mac.update(&length);
    mac.update(join.group_id);
    mac.update(&rank);
    mac.update(&size);
    mac.update(&join.challenge_nonce);
    return mac.finalResult();
}

pub const ChallengeVerdict = enum { issued, invalid_peer, duplicate_nonce, capacity_exhausted };
pub const JoinVerdict = enum { accepted, drop_invalid, drop_unauthenticated, drop_unknown_challenge };
pub const Session = Rendezvous(64);

/// Single-owner bounded nonce set; consumed entries remain until a new session with a fresh key is created.
pub fn Rendezvous(comptime capacity: usize) type {
    if (capacity == 0) @compileError("rendezvous nonce capacity must be positive");
    return struct {
        const Self = @This();
        const Entry = struct { nonce: Nonce, peer_rank: u32, issued_ns: u64, consumed: bool = false };

        key: Key,
        group_id: []const u8,
        world_size: u32,
        max_age_ns: u64,
        entries: [capacity]Entry = undefined,
        count: usize = 0,

        /// Caller supplies a fresh random boot key and retains immutable group storage for the session lifetime.
        pub fn init(key: Key, group_id: []const u8, world_size: u32, max_age_ns: u64) error{ InvalidSession, InvalidMaxAge }!Self {
            if (max_age_ns == 0) return error.InvalidMaxAge;
            if (group_id.len == 0 or world_size == 0 or std.mem.allEqual(u8, &key, 0))
                return error.InvalidSession;
            return .{ .key = key, .group_id = group_id, .world_size = world_size, .max_age_ns = max_age_ns };
        }

        /// Caller supplies a random nonce and monotonic time; full storage preserves all nonce history.
        pub fn issueChallenge(self: *Self, peer_rank: u32, nonce: Nonce, issued_ns: u64) ChallengeVerdict {
            if (peer_rank >= self.world_size) return .invalid_peer;
            for (self.entries[0..self.count]) |entry| {
                if (std.crypto.timing_safe.eql(Nonce, entry.nonce, nonce)) return .duplicate_nonce;
            }
            if (self.count == capacity) return .capacity_exhausted;
            self.entries[self.count] = .{ .nonce = nonce, .peer_rank = peer_rank, .issued_ns = issued_ns };
            self.count += 1;
            return .issued;
        }

        /// Use the issuance clock; age <= max_age_ns is valid, and timing or MAC failures never consume entries.
        pub fn verify(self: *Self, join: Join, tag: Tag, now_ns: u64) error{
            ClockRegression,
            ChallengeExpired,
            ChallengeReplayed,
        }!JoinVerdict {
            if (!join.valid()) return .drop_invalid;
            if (join.world_size != self.world_size or !std.mem.eql(u8, join.group_id, self.group_id))
                return .drop_unauthenticated;
            for (self.entries[0..self.count]) |*entry| {
                if (!std.crypto.timing_safe.eql(Nonce, entry.nonce, join.challenge_nonce)) continue;
                if (entry.peer_rank != join.peer_rank) return .drop_unauthenticated;
                if (entry.consumed) return error.ChallengeReplayed;
                const age_ns = std.math.sub(u64, now_ns, entry.issued_ns) catch return error.ClockRegression;
                if (age_ns > self.max_age_ns) return error.ChallengeExpired;
                const expected = sign(self.key, join) catch return .drop_invalid;
                if (!std.crypto.timing_safe.eql(Tag, expected, tag)) return .drop_unauthenticated;
                entry.consumed = true;
                return .accepted;
            }
            return .drop_unknown_challenge;
        }
    };
}
