//! Sybil-resistant quorum consensus and anti-poisoning reputation; integer basis points and saturating i128 time only.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_peers = 512;
pub const max_genomes = 256;
pub const max_votes_per_genome = 64;
pub const max_genome_id_len = 96;
pub const min_key_len = 8;
pub const max_key_len = 64;
pub const max_trust_bps = 10000;
pub const initial_trust_bps = 2000;
pub const corroboration_gain_bps = 250;
pub const veto_min_trust_bps = 2000;
pub const ban_trust_bps = 500;
pub const max_poison_strikes = 2;
pub const vote_cooldown_ms = 1000;
pub const vote_window_ms = 60_000;
pub const max_votes_per_window = 8;
pub const promotion_min_peers = 3;
pub const promotion_min_exact_bps = 10000;
pub const override_min_peers = 5;
pub const override_min_trust_bps = 35000;

pub const VoteVerdict = enum {
    verified_exact,
    slower_or_neutral,
    exactness_mismatch,
};

pub const QuorumState = enum {
    pending,
    promoted,
    rejected,
    contested,
    quarantined,
};

pub fn isValidKeyId(key_id: []const u8) bool {
    if (key_id.len < min_key_len or key_id.len > max_key_len) return false;
    for (key_id) |c| {
        const valid = (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or
            (c >= '0' and c <= '9') or c == '_' or c == '-';
        if (!valid) return false;
    }
    return true;
}

pub fn isValidGenomeId(genome_id: []const u8) bool {
    if (genome_id.len == 0 or genome_id.len > max_genome_id_len) return false;
    for (genome_id) |c| {
        if (c == 0 or c >= 0x7f) return false;
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0b or c == 0x0c) return false;
    }
    return true;
}

pub const Peer = struct {
    key_buf: [max_key_len]u8 = @splat(0),
    key_len: u8 = 0,
    trust_bps: u16 = initial_trust_bps,
    corroborated_count: u32 = 0,
    rejected_count: u32 = 0,
    poison_strikes: u16 = 0,
    last_vote_ts_ms: i128 = 0,
    has_voted: bool = false,
    window_ts: [max_votes_per_window]i128 = @splat(0),
    window_count: u8 = 0,
    window_head: u8 = 0,
    banned: bool = false,

    pub fn key(self: *const Peer) []const u8 {
        return self.key_buf[0..self.key_len];
    }

    pub fn votingWeight(self: *const Peer) u16 {
        return if (self.banned) 0 else self.trust_bps;
    }
};

pub const TrustRegistry = struct {
    peers: [max_peers]Peer = @splat(.{}),
    count: usize = 0,

    pub fn peerIndex(self: *const TrustRegistry, key_id: []const u8) ?usize {
        for (self.peers[0..self.count], 0..) |*peer, index| {
            if (std.ascii.eqlIgnoreCase(peer.key(), key_id)) return index;
        }
        return null;
    }

    pub fn findPeer(self: *TrustRegistry, key_id: []const u8) ?*Peer {
        const index = self.peerIndex(key_id) orelse return null;
        return &self.peers[index];
    }

    pub fn findPeerConst(self: *const TrustRegistry, key_id: []const u8) ?*const Peer {
        const index = self.peerIndex(key_id) orelse return null;
        return &self.peers[index];
    }

    pub fn registerPeer(self: *TrustRegistry, key_id: []const u8) !*Peer {
        if (!isValidKeyId(key_id)) return error.InvalidKeyId;
        if (self.peerIndex(key_id)) |index| return &self.peers[index];
        if (self.count >= max_peers) return error.RegistryFull;
        const peer = &self.peers[self.count];
        peer.* = .{};
        @memcpy(peer.key_buf[0..key_id.len], key_id);
        peer.key_len = @intCast(key_id.len);
        self.count += 1;
        return peer;
    }

    pub fn recordCorroboration(self: *TrustRegistry, key_id: []const u8) !void {
        const peer = self.findPeer(key_id) orelse return error.UnknownPeer;
        peer.corroborated_count +|= 1;
        if (peer.banned) return;
        const raised: u32 = @as(u32, peer.trust_bps) + corroboration_gain_bps;
        peer.trust_bps = @intCast(@min(raised, max_trust_bps));
    }

    pub fn recordExactnessFailure(self: *TrustRegistry, key_id: []const u8) !void {
        const peer = self.findPeer(key_id) orelse return error.UnknownPeer;
        peer.rejected_count +|= 1;
        peer.poison_strikes +|= 1;
        if (peer.banned) return;
        peer.trust_bps /= 2;
        if (peer.poison_strikes >= max_poison_strikes or peer.trust_bps < ban_trust_bps) {
            peer.banned = true;
        }
    }

    fn admitVote(self: *TrustRegistry, index: usize, ts_ms: i128) !void {
        const peer = &self.peers[index];
        if (peer.banned) return error.PeerBanned;
        if (peer.has_voted) {
            const delta = ts_ms -| peer.last_vote_ts_ms;
            if (delta < vote_cooldown_ms) return error.RateLimited;
        }
        var active: usize = 0;
        for (peer.window_ts[0..peer.window_count]) |stamp| {
            const age = ts_ms -| stamp;
            if (age < vote_window_ms) active += 1;
        }
        if (active >= max_votes_per_window) return error.RateLimited;
        peer.window_ts[peer.window_head] = ts_ms;
        peer.window_head = @intCast((@as(usize, peer.window_head) + 1) % max_votes_per_window);
        if (peer.window_count < max_votes_per_window) peer.window_count += 1;
        peer.last_vote_ts_ms = ts_ms;
        peer.has_voted = true;
    }
};

pub const QuorumMetrics = struct {
    state: QuorumState,
    distinct_peers: u32,
    exact_peers: u32,
    exact_weight_bps: u64,
    down_weight_bps: u64,
    veto_count: u32,
    total_weight_bps: u64,
};

const Vote = struct {
    peer_index: u16 = 0,
    verdict: VoteVerdict = .slower_or_neutral,
    cleared: bool = false,
};

const GenomeEntry = struct {
    genome_buf: [max_genome_id_len]u8 = @splat(0),
    genome_len: u8 = 0,
    votes: [max_votes_per_genome]Vote = @splat(.{}),
    vote_count: u8 = 0,

    pub fn genomeId(self: *const GenomeEntry) []const u8 {
        return self.genome_buf[0..self.genome_len];
    }
};

pub const QuorumLedger = struct {
    entries: [max_genomes]GenomeEntry = @splat(.{}),
    count: usize = 0,

    pub fn findGenome(self: *QuorumLedger, genome_id: []const u8) ?*GenomeEntry {
        for (self.entries[0..self.count]) |*entry| {
            if (std.ascii.eqlIgnoreCase(entry.genomeId(), genome_id)) return entry;
        }
        return null;
    }

    pub fn findGenomeConst(self: *const QuorumLedger, genome_id: []const u8) ?*const GenomeEntry {
        for (self.entries[0..self.count]) |*entry| {
            if (std.ascii.eqlIgnoreCase(entry.genomeId(), genome_id)) return entry;
        }
        return null;
    }

    pub fn ensureGenome(self: *QuorumLedger, genome_id: []const u8) !*GenomeEntry {
        if (!isValidGenomeId(genome_id)) return error.InvalidGenomeId;
        if (self.findGenome(genome_id)) |entry| return entry;
        if (self.count >= max_genomes) return error.GenomeCapacityExceeded;
        const entry = &self.entries[self.count];
        entry.* = .{};
        @memcpy(entry.genome_buf[0..genome_id.len], genome_id);
        entry.genome_len = @intCast(genome_id.len);
        self.count += 1;
        return entry;
    }

    pub fn castVote(
        self: *QuorumLedger,
        registry: *TrustRegistry,
        genome_id: []const u8,
        peer_key: []const u8,
        verdict: VoteVerdict,
        ts_ms: i128,
    ) !void {
        if (!isValidGenomeId(genome_id)) return error.InvalidGenomeId;
        const peer_index = registry.peerIndex(peer_key) orelse return error.UnknownPeer;
        if (registry.peers[peer_index].banned) return error.PeerBanned;

        const existing = self.findGenome(genome_id);
        if (existing) |entry| {
            for (entry.votes[0..entry.vote_count]) |*vote| {
                if (vote.peer_index != peer_index) continue;
                if (vote.verdict != .exactness_mismatch and verdict == .exactness_mismatch) {
                    try registry.admitVote(peer_index, ts_ms);
                    vote.verdict = verdict;
                    vote.cleared = false;
                    return;
                }
                return error.DuplicateVote;
            }
            if (entry.vote_count >= max_votes_per_genome) return error.GenomeVoteCapacityExceeded;
        } else if (self.count >= max_genomes) {
            return error.GenomeCapacityExceeded;
        }

        try registry.admitVote(peer_index, ts_ms);
        const entry = try self.ensureGenome(genome_id);
        entry.votes[entry.vote_count] = .{
            .peer_index = @intCast(peer_index),
            .verdict = verdict,
        };
        entry.vote_count += 1;
    }

    fn evaluateEntry(entry: *const GenomeEntry, registry: *const TrustRegistry) QuorumMetrics {
        var distinct_peers: u32 = 0;
        var exact_peers: u32 = 0;
        var exact_weight: u64 = 0;
        var down_weight: u64 = 0;
        var veto_weight: u64 = 0;
        var veto_count: u32 = 0;

        for (entry.votes[0..entry.vote_count]) |vote| {
            const peer = registry.peers[vote.peer_index];
            if (peer.banned or peer.trust_bps == 0) continue;
            if (vote.verdict == .exactness_mismatch) {
                if (vote.cleared) continue;
                if (peer.trust_bps >= veto_min_trust_bps) {
                    distinct_peers += 1;
                    veto_count += 1;
                    veto_weight += peer.trust_bps;
                } else {
                    distinct_peers += 1;
                    down_weight += peer.trust_bps;
                }
                continue;
            }
            distinct_peers += 1;
            switch (vote.verdict) {
                .verified_exact => {
                    exact_peers += 1;
                    exact_weight += peer.trust_bps;
                },
                .slower_or_neutral => down_weight += peer.trust_bps,
                .exactness_mismatch => unreachable,
            }
        }

        const total_weight = exact_weight + down_weight + veto_weight;
        var state: QuorumState = .pending;
        if (veto_count > 0) {
            state = .quarantined;
        } else {
            const promoted = exact_peers >= promotion_min_peers and
                exact_weight >= promotion_min_exact_bps and
                exact_weight * 4 >= total_weight * 3;
            if (promoted) {
                state = .promoted;
            } else if (total_weight == 0) {
                state = .pending;
            } else if (down_weight > exact_weight) {
                state = .rejected;
            } else if (down_weight > 0) {
                state = .contested;
            }
        }

        return .{
            .state = state,
            .distinct_peers = distinct_peers,
            .exact_peers = exact_peers,
            .exact_weight_bps = exact_weight,
            .down_weight_bps = down_weight,
            .veto_count = veto_count,
            .total_weight_bps = total_weight,
        };
    }

    pub fn evaluate(
        self: *const QuorumLedger,
        registry: *const TrustRegistry,
        genome_id: []const u8,
    ) !QuorumMetrics {
        const entry = self.findGenomeConst(genome_id) orelse return error.GenomeNotFound;
        return evaluateEntry(entry, registry);
    }

    pub fn tryOverrideQuarantine(
        self: *QuorumLedger,
        registry: *const TrustRegistry,
        genome_id: []const u8,
    ) !bool {
        const entry = self.findGenome(genome_id) orelse return error.GenomeNotFound;
        const metrics = evaluateEntry(entry, registry);
        if (metrics.state != .quarantined) return false;
        if (metrics.exact_peers < override_min_peers or
            metrics.exact_weight_bps < override_min_trust_bps or
            metrics.exact_weight_bps * 4 < metrics.total_weight_bps * 3) return false;
        for (entry.votes[0..entry.vote_count]) |*vote| {
            if (vote.verdict == .exactness_mismatch) vote.cleared = true;
        }
        return true;
    }

    pub fn formatGenomeQuorumJson(
        self: *const QuorumLedger,
        registry: *const TrustRegistry,
        allocator: Allocator,
        genome_id: []const u8,
    ) (Allocator.Error || error{GenomeNotFound})![]u8 {
        const entry = self.findGenomeConst(genome_id) orelse return error.GenomeNotFound;
        const metrics = evaluateEntry(entry, registry);
        const record = .{
            .genome_id = entry.genomeId(),
            .state = @tagName(metrics.state),
            .distinct_peers = metrics.distinct_peers,
            .exact_weight_bps = metrics.exact_weight_bps,
            .down_weight_bps = metrics.down_weight_bps,
            .veto_count = metrics.veto_count,
        };
        var allocating: std.Io.Writer.Allocating = .init(allocator);
        errdefer allocating.deinit();
        std.json.Stringify.value(record, .{}, &allocating.writer) catch return error.OutOfMemory;
        return allocating.toOwnedSlice();
    }
};
