//! Shared fixture for the gate tests: a small bound plan, a sealed artifact, identical token streams and logits.

const std = @import("std");
const forge = @import("plan.zig");
const receipt = @import("receipt.zig");
const logits = receipt.logits;
const testing = std.testing;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const weights: forge.Digest = blk: {
    var d: forge.Digest = undefined;
    for (&d, 0..) |*b, i| b.* = @intCast(i + 1);
    break :blk d;
};

pub const art_len = 15392;
pub const n_tokens = 150;
pub const vocab = 64;
pub const n_logits = n_tokens * vocab;
pub const model_name = "tfq-27b \"dense\"\tv1";
pub const adapter_name = "solo/\u{e9}\u{1F600}\x01\x7f\\";

/// Built independently with a stock JSON encoder (string escaping) and SHA-256 (plan, logits, digests and seal).
pub const plan_hex = "b3c82bdf85a800804d6d1406f353e20f6ef4f59b3099c2e08f340241e80fc0ca";
pub const expected_doc =
    "{\"format\":\"tfq.solospec.receipt.v2\",\"target\":{\"name\":\"tfq-27b \\\"dense\\\"\\tv1\",\"we" ++
    "ight_sha256\":\"0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20\"},\"plan\":{\"" ++
    "format\":\"tfq.solospec.plan.v1\",\"sha256\":\"b3c82bdf85a800804d6d1406f353e20f6ef4f59b3099c2e08" ++
    "f340241e80fc0ca\"},\"adapter\":{\"name\":\"solo/é😀\\u0001\x7f\\\\\",\"sha256\":\"376e8afc98b27b0" ++
    "9c0491dab110433d889ef9733a060daec06ce0bd1e7cc5f76\",\"bytes\":15392,\"rank\":8,\"draft_depth\":4" ++
    ",\"params\":7168},\"exactness\":{\"tokens\":150,\"divergent_tokens\":0,\"stream_sha256\":\"ba290" ++
    "d2d35ab981de4cabfc571e45c2a64a899c7b543b0f23c507c6106ff44fd\",\"logits\":{\"dtype\":\"f32\",\"ro" ++
    "ws\":150,\"vocab\":64,\"bytes\":38400,\"divergent_bits\":0,\"sha256\":\"536a68d6f41429d7677861c7" ++
    "4e521f2490459784e8a1b96df2238e0891e08430\"}},\"acceptance\":{\"rounds\":100,\"mean_len_milli\":1" ++
    "500,\"floor_milli\":1500},\"speed\":{\"baseline_tok_s_milli\":50000,\"candidate_tok_s_milli\":80" ++
    "000,\"speedup_milli\":1600},\"seal\":\"e0e3fdebaa6cab984e0d1c6067347145ffc0cf3a6f1155cf0914c6558" ++
    "8126c6a\"}";

pub fn smallPlan() !forge.Plan {
    return forge.plan(.{
        .geometry = .{
            .hidden_dim = 64,
            .num_layers = 2,
            .vocab_size = vocab,
            .q_dim = 64,
            .kv_dim = 32,
            .intermediate_dim = 128,
            .target_weight_sha256 = weights,
            .target_weight_bytes = 1_000_000,
        },
        .adapter_rank = 8,
        .target_modules = .attention,
        .draft_depth = 4,
        .device_vram_bytes = std.math.maxInt(u64),
        .dtype_bytes = 2,
    }, .{});
}

pub fn trace(values: []const f32) logits.Trace {
    return .{ .rows = n_tokens, .vocab = vocab, .values = .{ .f32 = values } };
}

pub const Rig = struct {
    plan: forge.Plan,
    art: [art_len]u8,
    tokens: [n_tokens]u32,
    base_logits: [n_logits]f32,
    cand_logits: [n_logits]f32,
    model: receipt.Model,
    adapter: receipt.Adapter,
    m: receipt.Measurement,

    /// Seal the artifact as written: trailer over the body, declared digest over the whole file.
    pub fn reseal(r: *Rig) void {
        Sha256.hash(r.art[0 .. art_len - 32], r.art[art_len - 32 ..][0..32], .{});
        Sha256.hash(&r.art, &r.adapter.sha256, .{});
    }

    pub fn init(r: *Rig) !void {
        r.plan = try smallPlan();
        try testing.expectEqual(@as(u64, art_len), r.plan.artifact_bytes);
        for (&r.art, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
        @memcpy(r.art[0..8], forge.artifact_magic);
        for (&r.tokens, 0..) |*t, i| t.* = @intCast(i * 7919 % vocab);
        for (&r.base_logits, 0..) |*x, i| x.* = @floatFromInt(@as(i32, @intCast(i * 37 % 1001)) - 500);
        for (&r.base_logits) |*x| x.* /= 16;
        r.cand_logits = r.base_logits;
        r.model = .{ .name = model_name, .weight_sha256 = weights };
        r.adapter = .{
            .name = adapter_name,
            .target_weight_sha256 = weights,
            .sha256 = undefined,
            .bytes = &r.art,
        };
        r.reseal();
        r.m = .{
            .baseline_tokens = &r.tokens,
            .candidate_tokens = &r.tokens,
            .baseline_logits = trace(&r.base_logits),
            .candidate_logits = trace(&r.cand_logits),
            .verify_rounds = 100,
            .baseline = .{ .tokens = 1000, .elapsed_ns = 20_000_000_000 },
            .candidate = .{ .tokens = 1000, .elapsed_ns = 12_500_000_000 },
        };
    }

    /// Both runs cut to their first `n` tokens, with the matching logit rows.
    pub fn useTokens(r: *Rig, n: usize) void {
        r.m.baseline_tokens = r.tokens[0..n];
        r.m.candidate_tokens = r.tokens[0..n];
        r.m.baseline_logits = .{ .rows = n, .vocab = vocab, .values = .{ .f32 = r.base_logits[0 .. n * vocab] } };
        r.m.candidate_logits = .{ .rows = n, .vocab = vocab, .values = .{ .f32 = r.cand_logits[0 .. n * vocab] } };
    }

    pub fn verify(r: *const Rig, f: ?*receipt.Failure) receipt.Error!receipt.Seal {
        return receipt.verify(r.model, r.adapter, &r.plan, r.m, .{}, f);
    }

    pub fn expectRefused(r: *const Rig, want: receipt.Error) !void {
        var f: receipt.Failure = undefined;
        try testing.expectError(want, r.verify(&f));
        try testing.expectEqual(want, f.err);
    }
};
