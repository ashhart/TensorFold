//! File-rewrite simulation, stochastic/greedy transcript proofs, permutation invariance, and OOM tests.
const std = @import("std");
const t = std.testing;
const ecd = @import("root.zig");

const SuffixIndex = ecd.SuffixIndex;
const Arbiter = ecd.Arbiter;
const Token = ecd.Token;

const file_lines: usize = 376;
const tokens_per_line: usize = 8;
const file_tokens: usize = file_lines * tokens_per_line;

fn isPatchedLine(line: usize) bool {
    return (line >= 42 and line <= 44) or
        (line >= 118 and line <= 120) or
        (line >= 195 and line <= 197) or
        (line >= 271 and line <= 273) or
        (line >= 340 and line <= 342);
}

fn fillOriginalFile(out: []Token) void {
    std.debug.assert(out.len == file_tokens);
    for (0..file_lines) |line| {
        const base = line * tokens_per_line;
        const fn_id: Token = @intCast(line / 16);
        const line_id: Token = @intCast(line);
        out[base + 0] = 10 + (line_id % 4);
        out[base + 1] = 100 + fn_id;
        out[base + 2] = 2_000 + line_id * 3;
        out[base + 3] = 20 + (line_id % 5);
        out[base + 4] = 5_000 + line_id * 7 + fn_id;
        out[base + 5] = 30 + (line_id % 3);
        out[base + 6] = 9_000 + line_id * 11;
        out[base + 7] = 99;
    }
}

fn fillRewrittenFile(orig: []const Token, out: []Token) void {
    @memcpy(out, orig);
    for (0..file_lines) |line| {
        if (!isPatchedLine(line)) continue;
        const base = line * tokens_per_line;
        const line_id: Token = @intCast(line);
        out[base + 0] = 40_000 + line_id * 5;
        out[base + 1] = 40_001 + line_id * 5;
        out[base + 2] = 40_002 + line_id * 5;
        out[base + 3] = 40_003 + line_id * 5;
        out[base + 4] = 40_004 + line_id * 5;
        out[base + 5] = 45_000 + line_id;
        out[base + 6] = 46_000 + line_id;
        out[base + 7] = 99;
    }
}

const EditFileOracle = struct {
    target_file: []const Token,
    prompt_len: usize,

    pub fn nextToken(
        self: *const EditFileOracle,
        context: []const Token,
        mode: ecd.SamplingMode,
        seed: u64,
        output_pos: u64,
    ) !Token {
        const idx_pos: usize = @intCast(output_pos);
        const primary = self.target_file[idx_pos];
        const line = idx_pos / tokens_per_line;
        const prev_tok: Token = if (context.len > 0) context[context.len - 1] else 0;
        const ctx_tag: Token = (prev_tok ^ @as(Token, @truncate(context.len))) % 64;
        const cands = [_]Token{
            primary,
            60_000 + ctx_tag,
            61_000 + ctx_tag,
            62_000 + ctx_tag,
        };
        const weights: [4]u64 = if (isPatchedLine(line))
            .{ 55, 20, 15, 10 }
        else if (idx_pos % 200 == 0 and idx_pos > 0)
            .{ 96, 2, 1, 1 }
        else
            .{ 1_000, 0, 0, 0 };
        return ecd.samplePosition(.{ .tokens = &cands, .weights = &weights }, mode, seed, output_pos);
    }
};

const EditNeuralDrafter = struct {
    target_file: []const Token,
    prompt_len: usize,

    pub fn draftTokens(
        self: *const EditNeuralDrafter,
        context: []const Token,
        count: usize,
        out: []Token,
    ) !usize {
        if (context.len < self.prompt_len) return 0;
        const gen_pos = context.len - self.prompt_len;
        var wrote: usize = 0;
        while (wrote < count and gen_pos + wrote < self.target_file.len) : (wrote += 1) {
            const p = gen_pos + wrote;
            out[wrote] = if (p % 2 == 0) self.target_file[p] else self.target_file[p] +% 1;
        }
        return wrote;
    }
};

const ContextDependentOracle = struct {
    pub fn nextToken(
        self: *const ContextDependentOracle,
        context: []const Token,
        mode: ecd.SamplingMode,
        seed: u64,
        output_pos: u64,
    ) !Token {
        _ = self;
        const tail_len = @min(context.len, @as(usize, 4));
        const h = ecd.suffix_index.directHash(context[context.len - tail_len ..]);
        const base: Token = @intCast((h ^ (output_pos *% 17)) % 24);
        const cands = [_]Token{ base, base + 1, base + 2, base + 3 };
        const weights = [_]u64{ 45, 25, 20, 10 };
        return ecd.samplePosition(.{ .tokens = &cands, .weights = &weights }, mode, seed, output_pos);
    }
};

const ChaosNeuralDrafter = struct {
    pub fn draftTokens(
        self: *const ChaosNeuralDrafter,
        context: []const Token,
        count: usize,
        out: []Token,
    ) !usize {
        _ = self;
        for (0..count) |i| {
            const last: Token = if (context.len > 0) context[context.len - 1] else 7;
            out[i] = (last +% @as(Token, @intCast(i * 13 + 5))) % 32;
        }
        return count;
    }
};

const ConstantNeuralDrafter = struct {
    pub fn draftTokens(
        self: *const ConstantNeuralDrafter,
        context: []const Token,
        count: usize,
        out: []Token,
    ) !usize {
        _ = self;
        const seed_tok: Token = if (context.len > 0) context[context.len - 1] else 0;
        for (0..count) |i| out[i] = (seed_tok +% @as(Token, @intCast(i + 1))) % 24;
        return count;
    }
};

test "376-line code edit rewrite achieves >85% copy draft hit rate with 0 token diffs" {
    const orig = try t.allocator.alloc(Token, file_tokens);
    defer t.allocator.free(orig);
    const rewritten = try t.allocator.alloc(Token, file_tokens);
    defer t.allocator.free(rewritten);
    fillOriginalFile(orig);
    fillRewrittenFile(orig, rewritten);
    const header = [_]Token{ 80_001, 80_002, 80_003, 80_004, 80_005, 80_006, 80_007, 80_008 };
    const footer = [_]Token{ 81_001, 81_002, 81_003, 81_004 };
    const prompt = try t.allocator.alloc(Token, header.len + orig.len + footer.len);
    defer t.allocator.free(prompt);
    @memcpy(prompt[0..header.len], &header);
    @memcpy(prompt[header.len .. header.len + orig.len], orig);
    @memcpy(prompt[header.len + orig.len ..], &footer);
    var index = try SuffixIndex.init(t.allocator, .{
        .ring_capacity = 8_192,
        .bucket_count = 4_096,
        .memory_budget = 2 * 1024 * 1024,
        .max_candidates_per_order = 16,
        .max_verify_len = 32,
    });
    defer index.deinit();
    var arbiter = try Arbiter.init(.{ .max_draft_k = 16 });
    const oracle: EditFileOracle = .{ .target_file = rewritten, .prompt_len = prompt.len };
    const drafter: EditNeuralDrafter = .{ .target_file = rewritten, .prompt_len = prompt.len };
    for ([_]ecd.SamplingMode{ .greedy, .seeded_stochastic }) |mode| {
        const proof = try ecd.verifyTranscript(
            t.allocator,
            &index,
            &arbiter,
            prompt,
            file_tokens,
            mode,
            0xc0de_376_cafe,
            &oracle,
            &drafter,
        );
        try t.expect(proof.isBitExact());
        try t.expectEqual(@as(u64, 0), proof.token_mismatches);
        try t.expectEqual(@as(u64, file_tokens), proof.tokens_emitted);
        try t.expect(proof.copy_accepted_share_bps > 8_500);
        try t.expect(proof.copy_draft_precision_bps > 9_000);
        try t.expect(proof.mean_tokens_per_round_x100 > 800);
        try t.expect(proof.counters.rounds_copy_only > 100);
        try t.expect(proof.counters.rounds_hybrid > 0);
        try t.expect(proof.counters.rounds_neural_only > 0);
    }
}

test "drafter configs and adversarial neural drafts stay bit-exact with serial across modes" {
    const prompt = [_]Token{
        1, 2, 3, 4, 5, 6, 7,  8,  9,  10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8,
        4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    };
    const oracle: ContextDependentOracle = .{};
    const std_drafter: ConstantNeuralDrafter = .{};
    const chaos_drafter: ChaosNeuralDrafter = .{};
    var index = try SuffixIndex.init(t.allocator, .{
        .ring_capacity = 512,
        .bucket_count = 128,
        .memory_budget = 256 * 1024,
    });
    defer index.deinit();
    const configs = [_]ecd.ArbiterConfig{
        .{ .max_draft_k = 1 },
        .{ .max_draft_k = 4 },
        .{ .max_draft_k = 8 },
        .{ .max_draft_k = 16 },
        .{ .max_draft_k = 8, .neural_available = false },
    };
    for ([_]ecd.SamplingMode{ .greedy, .seeded_stochastic }) |mode| {
        var baseline_hash: ?[32]u8 = null;
        for (configs) |cfg| {
            var arb = try Arbiter.init(cfg);
            const p1 = try ecd.verifyTranscript(
                t.allocator,
                &index,
                &arb,
                &prompt,
                140,
                mode,
                0xfeed_face_2026,
                &oracle,
                &std_drafter,
            );
            try t.expect(p1.isBitExact());
            if (baseline_hash) |bh| {
                try t.expectEqualSlices(u8, &bh, &p1.speculative_sha256);
            } else {
                baseline_hash = p1.serial_sha256;
            }
            const p2 = try ecd.verifyTranscript(
                t.allocator,
                &index,
                &arb,
                &prompt,
                140,
                mode,
                0xfeed_face_2026,
                &oracle,
                &std_drafter,
            );
            try t.expectEqualDeep(p1, p2);
        }
        var chaos_arb = try Arbiter.init(.{ .max_draft_k = 12 });
        const p_chaos = try ecd.verifyTranscript(
            t.allocator,
            &index,
            &chaos_arb,
            &prompt,
            140,
            mode,
            0xfeed_face_2026,
            &oracle,
            &chaos_drafter,
        );
        try t.expect(p_chaos.isBitExact());
        try t.expectEqualSlices(u8, &baseline_hash.?, &p_chaos.speculative_sha256);
    }
}

test "samplePosition is permutation-invariant across greedy ties and seeded stochastic draws" {
    const base_tokens = [4]Token{ 17, 42, 99, 203 };
    const greedy_tie_weights = [4]u64{ 50, 100, 100, 25 };
    const stoch_weights = [4]u64{ 13, 37, 29, 21 };
    const perms = [_][4]usize{
        .{ 0, 1, 2, 3 }, .{ 0, 1, 3, 2 }, .{ 0, 2, 1, 3 }, .{ 0, 2, 3, 1 },
        .{ 0, 3, 1, 2 }, .{ 0, 3, 2, 1 }, .{ 1, 0, 2, 3 }, .{ 1, 0, 3, 2 },
        .{ 1, 2, 0, 3 }, .{ 1, 2, 3, 0 }, .{ 1, 3, 0, 2 }, .{ 1, 3, 2, 0 },
        .{ 2, 0, 1, 3 }, .{ 2, 0, 3, 1 }, .{ 2, 1, 0, 3 }, .{ 2, 1, 3, 0 },
        .{ 2, 3, 0, 1 }, .{ 2, 3, 1, 0 }, .{ 3, 0, 1, 2 }, .{ 3, 0, 2, 1 },
        .{ 3, 1, 0, 2 }, .{ 3, 1, 2, 0 }, .{ 3, 2, 0, 1 }, .{ 3, 2, 1, 0 },
    };
    for (0..64) |pos| {
        const ref_greedy = try ecd.samplePosition(
            .{ .tokens = &base_tokens, .weights = &greedy_tie_weights },
            .greedy,
            0x1234,
            pos,
        );
        try t.expectEqual(@as(Token, 42), ref_greedy);
        const ref_stoch = try ecd.samplePosition(
            .{ .tokens = &base_tokens, .weights = &stoch_weights },
            .seeded_stochastic,
            0x9876_5432,
            pos,
        );
        for (perms) |perm| {
            var pt: [4]Token = undefined;
            var pg: [4]u64 = undefined;
            var ps: [4]u64 = undefined;
            for (0..4) |i| {
                pt[i] = base_tokens[perm[i]];
                pg[i] = greedy_tie_weights[perm[i]];
                ps[i] = stoch_weights[perm[i]];
            }
            const g = try ecd.samplePosition(.{ .tokens = &pt, .weights = &pg }, .greedy, 0x1234, pos);
            const s = try ecd.samplePosition(.{ .tokens = &pt, .weights = &ps }, .seeded_stochastic, 0x9876_5432, pos);
            try t.expectEqual(ref_greedy, g);
            try t.expectEqual(ref_stoch, s);
        }
    }
    try t.expectError(error.InvalidDistribution, ecd.samplePosition(.{ .tokens = &.{}, .weights = &.{} }, .greedy, 0, 0));
    try t.expectError(
        error.InvalidDistribution,
        ecd.samplePosition(.{ .tokens = &.{ 1, 2 }, .weights = &.{ 0, 0 } }, .seeded_stochastic, 0, 0),
    );
    try t.expectError(
        error.InvalidDistribution,
        ecd.samplePosition(
            .{ .tokens = &.{ 1, 2 }, .weights = &.{ std.math.maxInt(u64), 1 } },
            .seeded_stochastic,
            0,
            0,
        ),
    );
}

test "live ring-wrap speculative transcript stays bit-exact through repeated wraps and rollbacks" {
    var index = try SuffixIndex.init(t.allocator, .{
        .ring_capacity = 32,
        .bucket_count = 16,
        .memory_budget = 64 * 1024,
        .max_candidates_per_order = 16,
        .max_verify_len = 16,
    });
    defer index.deinit();
    var arb = try Arbiter.init(.{ .max_draft_k = 8 });
    const oracle: ContextDependentOracle = .{};
    const drafter: ChaosNeuralDrafter = .{};
    var prompt: [40]Token = undefined;
    for (&prompt, 0..) |*v, i| v.* = @intCast(i % 16);
    const proof = try ecd.verifyTranscript(
        t.allocator,
        &index,
        &arb,
        &prompt,
        220,
        .seeded_stochastic,
        0xabcd_1234,
        &oracle,
        &drafter,
    );
    try t.expect(proof.isBitExact());
    try t.expectEqual(@as(u64, 220), proof.tokens_emitted);
    try t.expect(index.retainedStart() >= 220);
    try t.expect(index.checkInvariants());
    try t.expect(proof.counters.rollback_events > 0);
}

fn transcriptOomCase(allocator: std.mem.Allocator) !void {
    var index = try SuffixIndex.init(allocator, .{
        .ring_capacity = 64,
        .bucket_count = 16,
        .memory_budget = 64 * 1024,
    });
    defer index.deinit();
    var arb = try Arbiter.init(.{ .max_draft_k = 6 });
    const oracle: ContextDependentOracle = .{};
    const drafter: ConstantNeuralDrafter = .{};
    const prompt = [_]Token{ 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4 };
    const proof = try ecd.verifyTranscript(
        allocator,
        &index,
        &arb,
        &prompt,
        24,
        .seeded_stochastic,
        0x4242,
        &oracle,
        &drafter,
    );
    try t.expect(proof.isBitExact());
}

test "OOM allocation failures during verifyTranscript leak zero bytes" {
    try t.checkAllAllocationFailures(t.allocator, transcriptOomCase, .{});
}
