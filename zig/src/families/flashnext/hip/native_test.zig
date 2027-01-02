//! Host admission tests for Flash Next on HIP (125B, 35B, and TFQ6 fixtures).
const std = @import("std");
const config = @import("../config.zig");
const index = @import("../index.zig");
const plan = @import("plan.zig");
const native = @import("native.zig");
const admit = native.admit;
const admitWithTfq6 = native.admitWithTfq6;

const gib: u64 = 1 << 30;

fn fixture(bits: u8) !config.Config {
    var buf: [16]u8 = undefined;
    const text = try std.mem.replaceOwned(u8, std.testing.allocator, @embedFile("../fixtures/config.json"), "\"bits\": 6", try std.fmt.bufPrint(&buf, "\"bits\": {d}", .{bits}));
    defer std.testing.allocator.free(text);
    return config.parse(std.testing.allocator, text);
}

test "admission: the 4-bit checkpoint on four V620s takes the model's window, on one it is refused with a reason" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture(4);
    defer c.deinit();
    const idx = @embedFile("../fixtures/index.json");
    var problem: []const u8 = "";
    const four = try admit(a, std.testing.allocator, &c, idx, 4, 0, 262144, 28 * gib, &problem);
    try std.testing.expect(four.fits and four.most >= 262144);
    const one = try admit(a, std.testing.allocator, &c, idx, 1, 0, 4096, 28 * gib, &problem);
    try std.testing.expect(!one.fits and one.most == 0);
    try std.testing.expectError(error.Refused, admit(a, std.testing.allocator, &c, idx, 3, 0, 4096, 28 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 3") != null);
    try std.testing.expectError(error.Refused, admit(a, std.testing.allocator, &c, "{\"weight_map\": {\"x\": \"a.safetensors\"}}", 4, 0, 4096, 28 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "lacks") != null);
}

test "admission: on two W7800s the 3-bit checkpoint takes the model's window and the 4-bit one a shorter window" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const idx = @embedFile("../fixtures/index.json");
    var problem: []const u8 = "";
    var q3 = try fixture(3);
    defer q3.deinit();
    var q4 = try fixture(4);
    defer q4.deinit();
    const three = try admit(a, std.testing.allocator, &q3, idx, 2, 0, 262144, 43 * gib, &problem);
    const four = try admit(a, std.testing.allocator, &q4, idx, 2, 0, 262144, 43 * gib, &problem);
    try std.testing.expect(three.fits);
    try std.testing.expect(!four.fits and four.most >= 65536);
    try std.testing.expect(four.weights > three.weights and four.host > three.host);
}

const cfg_35b_nested =
    \\{
    \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
    \\  "eos_token_id": [248046, 248044],
    \\  "model_type": "qwen4_moe",
    \\  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    \\  "text_config": {
    \\    "eos_token_id": 248044,
    \\    "hc_count": 4,
    \\    "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8, "hidden_size": 2048,
    \\    "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
    \\    "indexer_kv_heads": 1, "indexer_n_heads": 4,
    \\    "layer_types": [
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention"
    \\    ],
    \\    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    \\    "linear_num_value_heads": 32, "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
    \\    "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
    \\    "mtp": {"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null,
    \\      "num_hidden_layers": 1, "rope_theta": 10000000},
    \\    "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false, "ngram_size": 3,
    \\    "ngram_vocab_size_base": 10000000, "num_attention_heads": 16, "num_experts": 256,
    \\    "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2,
    \\    "output_gate_type": "sigmoid", "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4,
    \\    "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
    \\    "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
    \\      "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
    \\    "shared_expert_intermediate_size": 512, "split_ngram_parts": 128, "vocab_size": 248320
    \\  }
    \\}
;

/// Builds a 40-layer Qwen4-35B-A3B MLX 4-bit weight_map matching the published checkpoint layout.
fn build35bIndex(a: std.mem.Allocator, ngram_count: usize, extra_key: ?[]const u8, all_linear: bool) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    const sh = "model-00001-of-00007.safetensors";
    const put = struct {
        fn part(b: *std.ArrayList(u8), al: std.mem.Allocator, k: []const u8) !void {
            const sep: []const u8 = if (b.items[b.items.len - 1] == '{') "" else ",";
            try b.print(al, "{s}\"{s}\":\"{s}\"", .{ sep, k, sh });
        }
        fn mat(b: *std.ArrayList(u8), al: std.mem.Allocator, stem: []const u8) !void {
            for ([_][]const u8{ "weight", "scales", "biases" }) |s| {
                const sep: []const u8 = if (b.items[b.items.len - 1] == '{') "" else ",";
                try b.print(al, "{s}\"{s}.{s}\":\"{s}\"", .{ sep, stem, s, sh });
            }
        }
    };
    try out.appendSlice(a, "{\"metadata\":{\"total_size\":1},\"weight_map\":{");
    try put.mat(&out, a, "model.embed_tokens");
    try put.mat(&out, a, "lm_head");
    try put.part(&out, a, "model.hyper_connection_mixer.hc_norm.weight");
    try put.mat(&out, a, "model.hyper_connection_mixer.input_mix_weight_down");
    try put.mat(&out, a, "model.hyper_connection_mixer.input_mix_weight_up");
    try put.part(&out, a, "vision_tower.pos_embed.weight");
    var buf: [192]u8 = undefined;
    for (0..40) |i| {
        for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }) |hc| {
            try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}.hc_norm.weight", .{ i, hc }));
            try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}.input_mix_weight_down", .{ i, hc }));
            try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}.input_mix_weight_up", .{ i, hc }));
        }
        try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.gate.weight", .{i}));
        for ([_][]const u8{
            "mlp.shared_expert_gate",      "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj", "mlp.switch_mlp.gate_proj",    "mlp.switch_mlp.up_proj",
            "mlp.switch_mlp.down_proj",
        }) |s| try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}", .{ i, s }));
        if (all_linear or i % 4 != 3) {
            for ([_][]const u8{ "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj" }) |s|
                try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.{s}", .{ i, s }));
            for ([_][]const u8{ "A_log", "dt_bias", "conv1d.weight", "norm.weight" }) |s|
                try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.{s}", .{ i, s }));
        } else {
            for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj" }) |s|
                try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}", .{ i, s }));
            for ([_][]const u8{ "q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight" }) |s|
                try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}", .{ i, s }));
        }
        if (i == 1) {
            for ([_][]const u8{ "conv1d.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight" }) |s|
                try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.1.ple.{s}", .{s}));
            for ([_][]const u8{ "key_proj", "value_proj" }) |s|
                try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.1.ple.{s}", .{s}));
            for (0..ngram_count) |h|
                try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.1.ple.ple_embedding.ngram_embedding.{d}", .{h}));
        }
    }
    if (extra_key) |k| try put.part(&out, a, k);
    try out.appendSlice(a, "}}");
    return out.toOwnedSlice(a);
}

test "admission: nested 35B mlx-q4g64 fixture is admitted on one GPU; bad layouts refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gpa = std.testing.allocator;
    var c35 = try config.parse(gpa, cfg_35b_nested);
    defer c35.deinit();
    try std.testing.expectEqual(@as(usize, 1), c35.mtp.layers);
    const idx35 = try build35bIndex(a, 16, null, false);
    var problem: []const u8 = "";
    const ok = try admit(a, gpa, &c35, idx35, 1, 0, 32768, 48 * gib, &problem);
    try std.testing.expectEqual(@as(u8, 4), ok.spec.bits);
    try std.testing.expectEqual(@as(usize, 64), ok.spec.group);
    try std.testing.expect(!ok.has_mtp);
    try std.testing.expectEqual(@as(u64, 160_003_086 * 72), ok.host);
    try std.testing.expect(ok.fits and ok.most >= 32768);
    // partial MTP (only mtp.fc_embedding.weight), missing embed_tokens, and bad n-gram counts are refused
    const partial_mtp = try build35bIndex(a, 16, "mtp.fc_embedding.weight", false);
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35, partial_mtp, 1, 0, 32768, 48 * gib, &problem));
    const missing_embed = try std.mem.replaceOwned(u8, a, idx35, "\"model.embed_tokens.weight\"", "\"other.weight\"");
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35, missing_embed, 1, 0, 32768, 48 * gib, &problem));
    try std.testing.expectError(error.MissingFlashTensor, index.admit(gpa, idx35, &c35));
    try std.testing.expectError(error.MissingFlashTensor, index.admitHip(gpa, try build35bIndex(a, 15, null, false), &c35));
    try std.testing.expectError(error.MissingFlashTensor, index.admitHip(gpa, try build35bIndex(a, 17, null, false), &c35));
    const mixed_ngram = try build35bIndex(a, 16, "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", false);
    try std.testing.expectError(error.MissingFlashTensor, index.admitHip(gpa, mixed_ngram, &c35));
    // multiple PLE layers and all-linear schedules without sparse attention are refused cleanly
    var c35_two_ple = try config.parse(gpa, try std.mem.replaceOwned(u8, a, cfg_35b_nested, "\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [2, 3]"));
    defer c35_two_ple.deinit();
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35_two_ple, idx35, 1, 0, 4096, 48 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "PLE") != null);
    var c35_linear = try config.parse(gpa, try std.mem.replaceOwned(u8, a, cfg_35b_nested, "full_attention", "linear_attention"));
    defer c35_linear.deinit();
    const idx35_lin = try build35bIndex(a, 16, null, true);
    try std.testing.expectEqual(@as(u64, 0), plan.Fit.window(48 * gib, 1 * gib, 0, 0, 0));
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35_linear, idx35_lin, 1, 0, 4096, 48 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "sparse") != null);
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35, idx35, 12, 0, 4096, 48 * gib, &problem));
    // 125B with group=64 fails because ple_dim / 16 = 160 is not divisible by 64
    const g64_125 = try std.mem.replaceOwned(u8, gpa, @embedFile("../fixtures/config.json"), "\"group_size\": 32", "\"group_size\": 64");
    defer gpa.free(g64_125);
    var c125_64 = try config.parse(gpa, g64_125);
    defer c125_64.deinit();
    try std.testing.expectError(error.Refused, admit(a, gpa, &c125_64, @embedFile("../fixtures/index.json"), 4, 0, 4096, 48 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "divisible") != null);
    // group=128 is refused outright
    const g128_35 = try std.mem.replaceOwned(u8, gpa, cfg_35b_nested, "\"group_size\": 64", "\"group_size\": 128");
    defer gpa.free(g128_35);
    var c35_128 = try config.parse(gpa, g128_35);
    defer c35_128.deinit();
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35_128, idx35, 1, 0, 4096, 48 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "128") != null);
    // TFQ6 refuses multi-rank (--tp > 1) and FP16-activation GPUs, and admits raw BF16 PLE on non-group-aligned widths
    try std.testing.expectError(error.Refused, admitWithTfq6(a, gpa, &c35, idx35, 2, 0, 4096, 48 * gib, 16 * gib, true, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 1") != null);
    try std.testing.expectError(error.Refused, admitWithTfq6(a, gpa, &c35, idx35, 1, 0, 4096, 48 * gib, 16 * gib, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "BF16") != null);
    // Strip MLX scales/biases from 125B fixture PLE shards to test raw BF16 PLE with group=64 (160 cols/head)
    var raw_125: []const u8 = @embedFile("../fixtures/index.json");
    for (0..c125_64.ngram_shards) |s| {
        var ps: [48]u8 = undefined;
        var rs: [32]u8 = undefined;
        var pb: [48]u8 = undefined;
        var rb: [32]u8 = undefined;
        const t1 = try std.mem.replaceOwned(u8, a, raw_125, try std.fmt.bufPrint(&ps, "ngram_embedding.shard_{d}.scales", .{s}), try std.fmt.bufPrint(&rs, "ngram_other.s_{d}", .{s}));
        raw_125 = try std.mem.replaceOwned(u8, a, t1, try std.fmt.bufPrint(&pb, "ngram_embedding.shard_{d}.biases", .{s}), try std.fmt.bufPrint(&rb, "ngram_other.b_{d}", .{s}));
    }
    const cdna_bf16 = @import("hip").caps.Caps.of("gfx942:sramecc+:xnack-").?.act == .bf16;
    const v125 = try admitWithTfq6(a, gpa, &c125_64, raw_125, 1, 0, 4096, 96 * gib, 40 * gib, cdna_bf16, &problem);
    try std.testing.expect(v125.fits and !v125.has_mtp);
    // Raw BF16 PLE still requires ple_dim % group == 0 for quantized key_proj/value_proj
    c125_64.ple_dim = 2064;
    try std.testing.expectError(error.Refused, admitWithTfq6(a, gpa, &c125_64, raw_125, 1, 0, 4096, 96 * gib, 40 * gib, true, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "divisible") != null);
}

test "admission: TP>1 rank-0 full_draft_head adds unsharded lm_head for quantized and bf16 heads" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gpa = std.testing.allocator;
    var c35 = try config.parse(gpa, cfg_35b_nested);
    defer c35.deinit();
    const idx_q = try build35bIndex(a, 16, null, false);
    const idx_bf16 = try std.mem.replaceOwned(
        u8,
        a,
        try std.mem.replaceOwned(u8, a, idx_q, "\"lm_head.scales\"", "\"other.lm_head_s\""),
        "\"lm_head.biases\"",
        "\"other.lm_head_b\"",
    );
    var problem: []const u8 = "";
    const base = try native.admitWithDraft(a, gpa, &c35, idx_q, 2, 0, 4096, 32 * gib, 0, true, false, false, &problem);
    const q_draft = try native.admitWithDraft(a, gpa, &c35, idx_q, 2, 0, 4096, 32 * gib, 0, true, false, true, &problem);
    const bf16_base = try native.admitWithDraft(a, gpa, &c35, idx_bf16, 2, 0, 4096, 32 * gib, 0, true, false, false, &problem);
    const bf16_draft = try native.admitWithDraft(a, gpa, &c35, idx_bf16, 2, 0, 4096, 32 * gib, 0, true, false, true, &problem);
    const v: u64 = c35.vocab;
    const h: u64 = c35.hidden;
    const q_head = v * h * 4 / 8 + 4 * v * (h / 64);
    const bf16_head = v * h * 2;
    try std.testing.expectEqual(q_head, q_draft.weights - base.weights);
    try std.testing.expectEqual(bf16_head, bf16_draft.weights - bf16_base.weights);
    const tight = base.weights + native.scratch_bytes + try plan.streamBytes(&c35, 2) + 4096 * try plan.tokenBytesForRank(&c35, 2, 0, 2, false);
    const fits_plain = try native.admitWithDraft(a, gpa, &c35, idx_q, 2, 0, 4096, tight, 0, true, false, false, &problem);
    const fits_draft = try native.admitWithDraft(a, gpa, &c35, idx_q, 2, 0, 4096, tight, 0, true, false, true, &problem);
    try std.testing.expect(fits_plain.fits and !fits_draft.fits and fits_plain.most > fits_draft.most);
}
