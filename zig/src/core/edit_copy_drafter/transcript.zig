//! Exact target-verification transcript verifier for greedy and position-seeded stochastic rounds.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const idx = @import("suffix_index.zig");
const arb = @import("arbiter.zig");

pub const Token = idx.Token;
pub const SuffixIndex = idx.SuffixIndex;
pub const SamplingMode = arb.SamplingMode;
pub const Arbiter = arb.Arbiter;
pub const ArbiterCounters = arb.ArbiterCounters;
pub const scale_bps = idx.scale_bps;
pub const max_supported_k = arb.max_supported_k;

pub const CandidateDist = struct {
    tokens: []const Token,
    weights: []const u64,
};

pub fn mixPositionSeed(seed: u64, pos: u64) u64 {
    var x = seed ^ (pos *% 0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

/// Deterministic integer target sampler for greedy and position-seeded stochastic verification.
pub fn samplePosition(
    dist: CandidateDist,
    mode: SamplingMode,
    seed: u64,
    pos: u64,
) error{InvalidDistribution}!Token {
    if (dist.tokens.len == 0 or dist.tokens.len != dist.weights.len) return error.InvalidDistribution;
    var total_weight: u64 = 0;
    for (dist.weights) |w| {
        total_weight = std.math.add(u64, total_weight, w) catch return error.InvalidDistribution;
    }
    if (total_weight == 0) return error.InvalidDistribution;
    if (mode == .greedy) {
        var best_tok = dist.tokens[0];
        var best_w = dist.weights[0];
        for (dist.tokens[1..], dist.weights[1..]) |tok, w| {
            if (w > best_w or (w == best_w and tok < best_tok)) {
                best_w = w;
                best_tok = tok;
            }
        }
        return best_tok;
    }
    const draw = mixPositionSeed(seed, pos) % total_weight;
    if (dist.tokens.len <= 64) {
        var order: [64]usize = undefined;
        for (0..dist.tokens.len) |i| order[i] = i;
        for (1..dist.tokens.len) |i| {
            const key = order[i];
            var j = i;
            while (j > 0 and dist.tokens[order[j - 1]] > dist.tokens[key]) : (j -= 1) {
                order[j] = order[j - 1];
            }
            order[j] = key;
        }
        var acc: u64 = 0;
        for (order[0..dist.tokens.len]) |i| {
            acc += dist.weights[i];
            if (draw < acc) return dist.tokens[i];
        }
        return dist.tokens[order[dist.tokens.len - 1]];
    }
    var acc: u64 = 0;
    for (dist.tokens, dist.weights) |tok, w| {
        acc += w;
        if (draw < acc) return tok;
    }
    return dist.tokens[dist.tokens.len - 1];
}

pub const TranscriptProof = struct {
    mode: SamplingMode,
    seed: u64,
    tokens_emitted: u64,
    rounds: u64,
    token_mismatches: u64,
    serial_sha256: [Sha256.digest_length]u8,
    speculative_sha256: [Sha256.digest_length]u8,
    copy_accepted_share_bps: u16,
    copy_draft_precision_bps: u16,
    spec_accepted_share_bps: u16,
    mean_tokens_per_round_x100: u32,
    counters: ArbiterCounters,

    pub fn isBitExact(self: TranscriptProof) bool {
        return self.token_mismatches == 0 and std.mem.eql(u8, &self.serial_sha256, &self.speculative_sha256);
    }
};

fn hashTokens(tokens: []const Token) [Sha256.digest_length]u8 {
    var h = Sha256.init(.{});
    var buf: [4]u8 = undefined;
    for (tokens) |tok| {
        std.mem.writeInt(u32, &buf, tok, .little);
        h.update(&buf);
    }
    return h.finalResult();
}

/// Prove drafted speculative decoding equals serial decoding token-for-token across greedy or seeded rounds.
pub fn verifyTranscript(
    allocator: Allocator,
    index: *SuffixIndex,
    arbiter: *Arbiter,
    prompt: []const Token,
    max_new_tokens: usize,
    mode: SamplingMode,
    seed: u64,
    target_oracle: anytype,
    neural_drafter: anytype,
) !TranscriptProof {
    var serial_ctx: std.ArrayList(Token) = .empty;
    defer serial_ctx.deinit(allocator);
    try serial_ctx.ensureTotalCapacity(allocator, prompt.len + max_new_tokens);
    try serial_ctx.appendSlice(allocator, prompt);
    const serial_out = try allocator.alloc(Token, max_new_tokens);
    defer allocator.free(serial_out);
    for (0..max_new_tokens) |step| {
        const tok = try target_oracle.nextToken(serial_ctx.items, mode, seed, @intCast(step));
        serial_out[step] = tok;
        try serial_ctx.append(allocator, tok);
    }
    const serial_hash = hashTokens(serial_out);
    index.reset();
    arbiter.reset();
    try index.appendSlice(prompt);
    var spec_ctx: std.ArrayList(Token) = .empty;
    defer spec_ctx.deinit(allocator);
    try spec_ctx.ensureTotalCapacity(allocator, prompt.len + max_new_tokens + max_supported_k);
    try spec_ctx.appendSlice(allocator, prompt);
    const spec_out = try allocator.alloc(Token, max_new_tokens);
    defer allocator.free(spec_out);
    var copy_buf: [max_supported_k]Token = undefined;
    var draft_buf: [max_supported_k]Token = undefined;
    var target_row: [max_supported_k + 1]Token = undefined;
    var committed_buf: [max_supported_k + 1]Token = undefined;
    var emitted: usize = 0;
    var rounds: u64 = 0;
    while (emitted < max_new_tokens) {
        const remaining = max_new_tokens - emitted;
        const max_draft: u16 = @intCast(@min(
            @as(usize, arbiter.config.max_draft_k),
            @min(remaining - 1, index.config.ring_capacity),
        ));
        if (max_draft == 0) {
            const plan = try arbiter.planRound(.{});
            const tok = try target_oracle.nextToken(spec_ctx.items, mode, seed, @intCast(emitted));
            try index.appendToken(tok);
            try spec_ctx.append(allocator, tok);
            spec_out[emitted] = tok;
            try arbiter.recordOutcome(.{
                .plan = plan,
                .copy_proposed = 0,
                .neural_proposed = 0,
                .accepted_total = 0,
                .bonus_emitted = true,
            });
            emitted += 1;
            rounds += 1;
            continue;
        }
        const proposal = try index.propose(max_draft, &copy_buf);
        const plan = try arbiter.planRound(proposal);
        const copy_take: u16 = @intCast(@min(@as(usize, plan.copy_tokens), @min(proposal.tokens.len, max_draft)));
        const neural_budget: u16 = @min(plan.neural_tokens, max_draft - copy_take);
        const committed_idx_len = index.len();
        const committed_ctx_len = spec_ctx.items.len;
        if (copy_take > 0) {
            @memcpy(draft_buf[0..copy_take], proposal.tokens[0..copy_take]);
            try index.appendSlice(draft_buf[0..copy_take]);
            try spec_ctx.appendSlice(allocator, draft_buf[0..copy_take]);
        }
        var neural_take: u16 = 0;
        if (neural_budget > 0) {
            const wrote = try neural_drafter.draftTokens(
                spec_ctx.items,
                neural_budget,
                draft_buf[copy_take .. copy_take + neural_budget],
            );
            neural_take = @intCast(@min(wrote, @as(usize, neural_budget)));
            if (neural_take > 0) {
                try index.appendSlice(draft_buf[copy_take .. copy_take + neural_take]);
                try spec_ctx.appendSlice(allocator, draft_buf[copy_take .. copy_take + neural_take]);
            }
        }
        const draft_len: usize = @as(usize, copy_take) + @as(usize, neural_take);
        for (0..draft_len + 1) |i| {
            target_row[i] = try target_oracle.nextToken(
                spec_ctx.items[0 .. committed_ctx_len + i],
                mode,
                seed,
                @intCast(emitted + i),
            );
        }
        const receipt = try Arbiter.verifyRound(
            draft_buf[0..draft_len],
            copy_take,
            target_row[0 .. draft_len + 1],
            &committed_buf,
        );
        spec_ctx.shrinkRetainingCapacity(committed_ctx_len + receipt.accepted_total);
        if (receipt.rejected_total > 0) {
            try index.rollbackTo(committed_idx_len + receipt.accepted_total);
        }
        try index.appendToken(receipt.bonus_token);
        try spec_ctx.append(allocator, receipt.bonus_token);
        @memcpy(spec_out[emitted .. emitted + receipt.emitted_total], committed_buf[0..receipt.emitted_total]);
        try arbiter.recordOutcome(.{
            .plan = plan,
            .copy_proposed = copy_take,
            .neural_proposed = neural_take,
            .accepted_total = receipt.accepted_total,
            .bonus_emitted = true,
        });
        emitted += receipt.emitted_total;
        rounds += 1;
    }
    if (!index.checkInvariants()) return error.InvariantViolation;
    var mismatches: u64 = 0;
    for (serial_out, spec_out) |s, p| {
        if (s != p) mismatches += 1;
    }
    const spec_hash = hashTokens(spec_out);
    const c = arbiter.counters;
    const copy_share: u16 = if (emitted > 0) @intCast((c.copy_tokens_accepted * scale_bps) / emitted) else 0;
    const copy_prec: u16 = if (c.copy_tokens_proposed > 0)
        @intCast((c.copy_tokens_accepted * scale_bps) / c.copy_tokens_proposed)
    else
        0;
    const spec_share: u16 = if (emitted > 0)
        @intCast(((c.copy_tokens_accepted + c.neural_tokens_accepted) * scale_bps) / emitted)
    else
        0;
    const mean_x100: u32 = if (rounds > 0) @intCast((@as(u64, emitted) * 100) / rounds) else 0;
    return .{
        .mode = mode,
        .seed = seed,
        .tokens_emitted = emitted,
        .rounds = rounds,
        .token_mismatches = mismatches,
        .serial_sha256 = serial_hash,
        .speculative_sha256 = spec_hash,
        .copy_accepted_share_bps = copy_share,
        .copy_draft_precision_bps = copy_prec,
        .spec_accepted_share_bps = spec_share,
        .mean_tokens_per_round_x100 = mean_x100,
        .counters = c,
    };
}
