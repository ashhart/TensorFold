const std = @import("std");
const config = @import("config.zig");
const index = @import("index.zig");

test "admitHip checks uniform FP8 PLE and exact BF16 projection element deltas" {
    const a = std.testing.allocator;
    var c = try config.parse(a, @embedFile("fixtures/config.json"));
    defer c.deinit();
    const bytes = @embedFile("fixtures/index.json");
    const hf_model = try std.mem.replaceOwned(u8, a, bytes, "\"language_model.model.", "\"model.language_model.");
    defer a.free(hf_model);
    const hf_nested = try std.mem.replaceOwned(u8, a, hf_model, "\"language_model.lm_head.", "\"lm_head.");
    defer a.free(hf_nested);
    const fp8_mix_1 = try std.mem.replaceOwned(u8, a, hf_nested, "ngram_embedding.shard_0.scales", "ngram_embedding.shard_0.weight_scale_inv");
    defer a.free(fp8_mix_1);
    const fp8_mix = try std.mem.replaceOwned(u8, a, fp8_mix_1, "ngram_embedding.shard_0.biases", "ngram_embedding.shard_0.unused");
    defer a.free(fp8_mix);
    try std.testing.expectError(error.IncompleteFlashAffine, index.admitHip(a, fp8_mix, &c));
    var fp8_all = try a.dupe(u8, hf_nested);
    defer a.free(fp8_all);
    for (0..c.ngram_shards) |si| {
        var b1: [64]u8 = undefined;
        var b2: [64]u8 = undefined;
        const tmp1 = try std.mem.replaceOwned(u8, a, fp8_all, try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.scales", .{si}), try std.fmt.bufPrint(&b2, "ngram_embedding.shard_{d}.weight_scale_inv", .{si}));
        defer a.free(tmp1);
        const tmp2 = try std.mem.replaceOwned(u8, a, tmp1, try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.biases", .{si}), try std.fmt.bufPrint(&b2, "ngram_embedding.shard_{d}.unused", .{si}));
        a.free(fp8_all);
        fp8_all = tmp2;
    }
    try std.testing.expect((try index.admitHip(a, fp8_all, &c)).fp8_ple);
    const fp8_shared_s = try std.mem.replaceOwned(u8, a, fp8_all, "ngram_embedding.shard_0.weight_scale_inv", "ngram_embedding.weight_scale");
    defer a.free(fp8_shared_s);
    try std.testing.expect((try index.admitHip(a, fp8_shared_s, &c)).fp8_ple);
    const fp8_ambig = try std.mem.replaceOwned(u8, a, fp8_all, "ngram_embedding.shard_0.unused", "ngram_embedding.shard_0.weight_scale");
    defer a.free(fp8_ambig);
    try std.testing.expectError(error.IncompleteFlashAffine, index.admitHip(a, fp8_ambig, &c));
    const dense_k1 = try std.mem.replaceOwned(u8, a, bytes, "model.hyper_connection_mixer.input_mix_weight_down.scales", "model.hyper_connection_mixer.input_mix_weight_down.unused_s");
    defer a.free(dense_k1);
    const dense_k2 = try std.mem.replaceOwned(u8, a, dense_k1, "model.hyper_connection_mixer.input_mix_weight_down.biases", "model.hyper_connection_mixer.input_mix_weight_down.unused_b");
    defer a.free(dense_k2);
    const inv_dense = try index.admit(a, dense_k2, &c);
    try std.testing.expectEqual(@as(u64, c.hc_lowrank) * (try c.wide()), inv_dense.bf16_replicated_elems);
    const dense_miss = try std.mem.replaceOwned(u8, a, dense_k2, "model.hyper_connection_mixer.input_mix_weight_up.weight", "model.hyper_connection_mixer.input_mix_weight_up.missing");
    defer a.free(dense_miss);
    try std.testing.expectError(error.MissingFlashTensor, index.admit(a, dense_miss, &c));
}

test "admitHipTfq6 admits sidecar MoE + raw BF16 PLE and refuses mixed PLE or missing routers" {
    const a = std.testing.allocator;
    var c = try config.parse(a, @embedFile("fixtures/config.json"));
    defer c.deinit();
    const bytes = @embedFile("fixtures/index.json");
    const hf_model = try std.mem.replaceOwned(u8, a, bytes, "\"language_model.model.", "\"model.language_model.");
    defer a.free(hf_model);
    const hf_nested = try std.mem.replaceOwned(u8, a, hf_model, "\"language_model.lm_head.", "\"lm_head.");
    defer a.free(hf_nested);
    const no_switch = try std.mem.replaceOwned(u8, a, hf_nested, ".mlp.switch_mlp.", ".mlp.moved_switch.");
    defer a.free(no_switch);
    const no_shared = try std.mem.replaceOwned(u8, a, no_switch, ".mlp.shared_expert.", ".mlp.moved_shared.");
    defer a.free(no_shared);
    // Strip all affine scales/biases from PLE shards to model uniform raw BF16 PLE
    const ple_s = try std.mem.replaceOwned(u8, a, no_shared, ".ngram_embedding.shard_0.scales", ".ngram_other.shard_0.scales");
    defer a.free(ple_s);
    const ple_b = try std.mem.replaceOwned(u8, a, ple_s, ".ngram_embedding.shard_0.biases", ".ngram_other.shard_0.biases");
    defer a.free(ple_b);
    // Test single-shard refusal first (mixed raw BF16 + affine PLE)
    try std.testing.expectError(error.IncompleteFlashAffine, index.admitHipTfq6(a, ple_b, &c));
    // Strip all shards' scales and biases uniformly
    var cur: []const u8 = no_shared;
    var owned: ?[]u8 = null;
    defer if (owned) |o| a.free(o);
    for (0..c.ngram_shards) |s| {
        var pat_s: [48]u8 = undefined;
        var rep_s: [48]u8 = undefined;
        var pat_b: [48]u8 = undefined;
        var rep_b: [48]u8 = undefined;
        const ps = try std.fmt.bufPrint(&pat_s, "ngram_embedding.shard_{d}.scales", .{s});
        const rs = try std.fmt.bufPrint(&rep_s, "ngram_other.raw_{d}.s", .{s});
        const pb = try std.fmt.bufPrint(&pat_b, "ngram_embedding.shard_{d}.biases", .{s});
        const rb = try std.fmt.bufPrint(&rep_b, "ngram_other.raw_{d}.b", .{s});
        const t1 = try std.mem.replaceOwned(u8, a, cur, ps, rs);
        errdefer a.free(t1);
        const t2 = try std.mem.replaceOwned(u8, a, t1, pb, rb);
        a.free(t1);
        if (owned) |o| a.free(o);
        owned = t2;
        cur = t2;
    }
    const inv = try index.admitHipTfq6(a, cur, &c);
    try std.testing.expect(inv.bf16_ple);
    try std.testing.expectError(error.MissingFlashTensor, index.admitHip(a, cur, &c));
    const no_gate = try std.mem.replaceOwned(u8, a, cur, ".mlp.gate.weight", ".mlp.other_gate.weight");
    defer a.free(no_gate);
    try std.testing.expectError(error.MissingFlashTensor, index.admitHipTfq6(a, no_gate, &c));
}
