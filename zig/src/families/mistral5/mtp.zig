//! Mistral 5 MTP3 speculative decoding state, GDP snapshot/rollback coordination, and draft verification.
const std = @import("std");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const CUdeviceptr = cuda_api.CUdeviceptr;

pub const max_mtp_depth: usize = 7;

pub const VerifyResult = struct {
    /// Number of draft tokens accepted (0..draft_tokens.len).
    accepted_drafts: usize,
    /// Index into GDP snapshot ring to restore (0 = base verified token, k = k-th accepted draft).
    rollback_index: usize,
    /// Number of draft tokens actually proposed this round (may be < max depth on GPU early-exit).
    proposed_drafts: usize = 0,
    /// Final committed token sequence: accepted drafts + 1 bonus/correction token.
    emitted_count: usize,
    emitted: [max_mtp_depth + 1]u32,
};

pub const MtpStats = struct {
    rounds: u64 = 0,
    proposed_tokens: u64 = 0,
    accepted_tokens: u64 = 0,

    pub fn record(self: *MtpStats, proposed: usize, accepted: usize) void {
        self.rounds += 1;
        self.proposed_tokens += proposed;
        self.accepted_tokens += accepted;
    }

    pub fn meanAcceptLength(self: *const MtpStats) f64 {
        if (self.rounds == 0) return 0.0;
        return @as(f64, @floatFromInt(self.accepted_tokens)) / @as(f64, @floatFromInt(self.rounds));
    }

    pub fn acceptanceRate(self: *const MtpStats) f64 {
        if (self.proposed_tokens == 0) return 0.0;
        return @as(f64, @floatFromInt(self.accepted_tokens)) / @as(f64, @floatFromInt(self.proposed_tokens));
    }
};

/// Device pointers for one GDP layer's MTP3 rollback snapshot ring (depth + 1 states).
pub const GdpRollbackRing = struct {
    s_mat_snaps: CUdeviceptr = 0,
    q_conv_snaps: CUdeviceptr = 0,
    k_conv_snaps: CUdeviceptr = 0,
    v_conv_snaps: CUdeviceptr = 0,
    depth: u32 = max_mtp_depth,
};

/// Exact greedy verification of K proposed draft tokens against K+1 target-model argmax tokens.
pub fn verifyGreedyDrafts(draft_tokens: []const u32, target_next_tokens: []const u32) !VerifyResult {
    if (draft_tokens.len > max_mtp_depth) return error.MtpDepthTooLarge;
    if (target_next_tokens.len != draft_tokens.len + 1) return error.MtpVerifyLengthMismatch;

    var res = VerifyResult{
        .accepted_drafts = 0,
        .rollback_index = 0,
        .proposed_drafts = draft_tokens.len,
        .emitted_count = 0,
        .emitted = @splat(0),
    };

    var k: usize = 0;
    while (k < draft_tokens.len) : (k += 1) {
        if (target_next_tokens[k] == draft_tokens[k]) {
            res.emitted[res.emitted_count] = draft_tokens[k];
            res.emitted_count += 1;
            res.accepted_drafts += 1;
        } else {
            res.emitted[res.emitted_count] = target_next_tokens[k];
            res.emitted_count += 1;
            res.rollback_index = k;
            return res;
        }
    }
    // All K drafts accepted: emit the (K+1)-th bonus token from the target model.
    res.emitted[res.emitted_count] = target_next_tokens[draft_tokens.len];
    res.emitted_count += 1;
    res.rollback_index = draft_tokens.len;
    return res;
}

/// Computes the exact byte footprint of the GDP rollback ring for one slot across all GDP layers.
pub fn rollbackRingBytes(cfg: *const config_mod.Config, depth: usize) usize {
    const copies = depth + 1;
    const n_gdp = cfg.countKind(.gdp);
    const s_bytes = @as(usize, cfg.gdp.n_qk_heads) * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4;
    const q_dim = @as(usize, cfg.gdp.n_qk_heads) * cfg.gdp.qk_head_dim;
    const k_dim = q_dim * cfg.gdp.num_householder;
    const v_dim = @as(usize, cfg.gdp.n_v_heads) * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
    const conv_k_m1 = @as(usize, cfg.gdp.conv_kernel_size -| 1);
    const conv_bytes = (q_dim + k_dim + v_dim) * conv_k_m1 * 2;
    return n_gdp * (s_bytes + conv_bytes) * copies;
}

test "mistral5 mtp: greedy draft verification handles 0, partial, and full acceptance with exact rollback index" {
    // Full acceptance (3/3 drafts + 1 bonus = 4 emitted, rollback_index = 3).
    const full = try verifyGreedyDrafts(&.{ 10, 20, 30 }, &.{ 10, 20, 30, 40 });
    try std.testing.expectEqual(@as(usize, 3), full.accepted_drafts);
    try std.testing.expectEqual(@as(usize, 3), full.rollback_index);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30, 40 }, full.emitted[0..full.emitted_count]);

    // Partial acceptance (1/3 accepted, 2nd corrected -> 2 emitted, rollback_index = 1).
    const partial = try verifyGreedyDrafts(&.{ 10, 20, 30 }, &.{ 10, 99, 30, 40 });
    try std.testing.expectEqual(@as(usize, 1), partial.accepted_drafts);
    try std.testing.expectEqual(@as(usize, 1), partial.rollback_index);
    try std.testing.expectEqualSlices(u32, &.{ 10, 99 }, partial.emitted[0..partial.emitted_count]);

    // Zero acceptance (0/3 accepted -> 1 corrected emitted, rollback_index = 0).
    const none = try verifyGreedyDrafts(&.{ 10, 20, 30 }, &.{ 77, 20, 30, 40 });
    try std.testing.expectEqual(@as(usize, 0), none.accepted_drafts);
    try std.testing.expectEqual(@as(usize, 0), none.rollback_index);
    try std.testing.expectEqualSlices(u32, &.{77}, none.emitted[0..none.emitted_count]);

    var stats: MtpStats = .{};
    stats.record(3, full.accepted_drafts);
    stats.record(3, partial.accepted_drafts);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), stats.meanAcceptLength(), 1e-6);

    const full4 = try verifyGreedyDrafts(&.{ 10, 20, 30, 40 }, &.{ 10, 20, 30, 40, 50 });
    try std.testing.expectEqual(@as(usize, 4), full4.accepted_drafts);
    try std.testing.expectEqual(@as(usize, 4), full4.rollback_index);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30, 40, 50 }, full4.emitted[0..full4.emitted_count]);

    const full7 = try verifyGreedyDrafts(&.{ 1, 2, 3, 4, 5, 6, 7 }, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    try std.testing.expectEqual(@as(usize, 7), full7.accepted_drafts);
    try std.testing.expectEqual(@as(usize, 7), full7.rollback_index);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, full7.emitted[0..full7.emitted_count]);
}
