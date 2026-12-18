//! Synthetic GGUF and JSON configuration regressions for existing architectures.
const std = @import("std");
const config = @import("config.zig");
const ModelConfig = config.ModelConfig;
const Arch = config.Arch;
const LayerKind = config.LayerKind;
const QuantFormat = config.QuantFormat;
const MoeStyle = config.MoeStyle;
const RopeType = config.RopeType;
const max_layers = config.max_layers;
const max_eos = config.max_eos;
const addEos = config.addEos;
const os = @import("os.zig");
const gguf = @import("gguf.zig");

const TestGgufKv = union(enum) {
    str: []const u8,
    u32_v: u32,
    f32_v: f32,
    f64_v: f64,
    tokens: []const []const u8,
};

const TestGgufEntry = struct {
    key: []const u8,
    val: TestGgufKv,
};

const TestGgufTensor = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64 = .{ 1, 1, 1, 1 },
};

fn testAppendInt(a: std.mem.Allocator, buf: *std.ArrayList(u8), comptime T: type, val: T) !void {
    var raw: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &raw, val, .little);
    try buf.appendSlice(a, &raw);
}

fn testAppendStr(a: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
    try testAppendInt(a, buf, u64, s.len);
    try buf.appendSlice(a, s);
}

fn writeSyntheticGguf(
    a: std.mem.Allocator,
    path: []const u8,
    kvs: []const TestGgufEntry,
    tensors: []const TestGgufTensor,
) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.appendSlice(a, "GGUF");
    try testAppendInt(a, &buf, u32, 3);
    try testAppendInt(a, &buf, u64, tensors.len);
    try testAppendInt(a, &buf, u64, kvs.len);

    for (kvs) |kv| {
        try testAppendStr(a, &buf, kv.key);
        switch (kv.val) {
            .str => |s| {
                try testAppendInt(a, &buf, u32, 8);
                try testAppendStr(a, &buf, s);
            },
            .u32_v => |v| {
                try testAppendInt(a, &buf, u32, 4);
                try testAppendInt(a, &buf, u32, v);
            },
            .f32_v => |v| {
                try testAppendInt(a, &buf, u32, 6);
                try testAppendInt(a, &buf, u32, @bitCast(v));
            },
            .f64_v => |v| {
                try testAppendInt(a, &buf, u32, 12);
                try testAppendInt(a, &buf, u64, @bitCast(v));
            },
            .tokens => |toks| {
                try testAppendInt(a, &buf, u32, 9);
                try testAppendInt(a, &buf, u32, 8);
                try testAppendInt(a, &buf, u64, toks.len);
                for (toks) |t| try testAppendStr(a, &buf, t);
            },
        }
    }

    var total_data: u64 = 0;
    for (tensors) |t| {
        try testAppendStr(a, &buf, t.name);
        try testAppendInt(a, &buf, u32, t.n_dims);
        var elems: u64 = 1;
        for (0..t.n_dims) |d| {
            try testAppendInt(a, &buf, u64, t.dims[d]);
            elems *= t.dims[d];
        }
        // Use F16 (ggml_type = 1) to keep synthetic tensor buffers tiny.
        try testAppendInt(a, &buf, u32, 1);
        try testAppendInt(a, &buf, u64, total_data);
        total_data = std.mem.alignForward(u64, total_data + elems * 2, 32);
    }

    while (buf.items.len % 32 != 0) try buf.append(a, 0);
    if (total_data > 0) {
        const start = buf.items.len;
        try buf.resize(a, start + @as(usize, @intCast(total_data)));
        @memset(buf.items[start..], 0);
    }

    try os.writeFile(a, path, buf.items);
}

fn deleteTempFile(a: std.mem.Allocator, path: []const u8) void {
    const z = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(z);
    if (@import("builtin").os.tag != .windows) _ = std.c.unlink(z.ptr);
}

test "loadFromGguf Llama-3, Qwen2.5, Qwen3, Gemma2, Gemma3, Mistral, Mixtral, Qwen3MoE, and errors" {
    const a = std.testing.allocator;
    const cache_dir = try os.getCacheDir(a);
    defer a.free(cache_dir);
    os.ensureDir(a, cache_dir);

    const path = try std.fs.path.join(a, &.{ cache_dir, "vktf_config_gguf_test.gguf" });
    defer a.free(path);
    defer deleteTempFile(a, path);

    // 1. Llama-3 with llama3 RoPE scaling and untied output.weight.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "llama" } },
        .{ .key = "llama.block_count", .val = .{ .u32_v = 32 } },
        .{ .key = "llama.embedding_length", .val = .{ .u32_v = 4096 } },
        .{ .key = "llama.feed_forward_length", .val = .{ .u32_v = 14336 } },
        .{ .key = "llama.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "llama.attention.head_count_kv", .val = .{ .u32_v = 8 } },
        .{ .key = "llama.vocab_size", .val = .{ .u32_v = 128256 } },
        .{ .key = "llama.context_length", .val = .{ .u32_v = 131072 } },
        .{ .key = "llama.rope.scaling.type", .val = .{ .str = "llama3" } },
        .{ .key = "llama.rope.scaling.factor", .val = .{ .f32_v = 8.0 } },
        .{ .key = "llama.rope.scaling.original_context_length", .val = .{ .u32_v = 8192 } },
        .{ .key = "tokenizer.ggml.bos_token_id", .val = .{ .u32_v = 128000 } },
        .{ .key = "tokenizer.ggml.eos_token_id", .val = .{ .u32_v = 128001 } },
    }, &.{
        .{ .name = "output.weight", .n_dims = 2, .dims = .{ 4, 4, 1, 1 } },
    });
    const llama_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expectEqual(Arch.qwen2_dense, llama_cfg.arch);
    try std.testing.expectEqual(@as(usize, 32), llama_cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 4096), llama_cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 14336), llama_cfg.intermediate_size);
    try std.testing.expectEqual(@as(usize, 32), llama_cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 8), llama_cfg.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 128), llama_cfg.head_dim);
    try std.testing.expectEqual(@as(usize, 128256), llama_cfg.vocab_size);
    try std.testing.expectEqual(@as(usize, 131072), llama_cfg.max_position);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), llama_cfg.rms_eps, 1e-8);
    try std.testing.expectEqual(@as(f64, 500_000.0), llama_cfg.rope_theta);
    try std.testing.expectEqual(@as(usize, 128), llama_cfg.rope_dims);
    try std.testing.expect(llama_cfg.rope_interleaved);
    try std.testing.expectEqual(RopeType.llama3, llama_cfg.rope_type);
    try std.testing.expectEqual(@as(f64, 8.0), llama_cfg.rope_factor);
    try std.testing.expectEqual(@as(f64, 8192.0), llama_cfg.rope_orig_max_pos);
    try std.testing.expect(!llama_cfg.rms_norm_add_one);
    try std.testing.expect(!llama_cfg.has_qk_norm);
    try std.testing.expect(!llama_cfg.has_qkv_bias);
    try std.testing.expect(!llama_cfg.has_post_norms);
    try std.testing.expect(!llama_cfg.tie_word_embeddings);
    try std.testing.expect(!llama_cfg.attn_output_gate);
    try std.testing.expectEqual(@as(?u32, 128000), llama_cfg.bos_token_id);
    try std.testing.expect(llama_cfg.isEos(128001));
    try std.testing.expect(llama_cfg.isEos(128009));

    // 2. Qwen2.5 with QKV bias, tied embeddings, and vocab from tokenizer.ggml.tokens.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "qwen2" } },
        .{ .key = "qwen2.block_count", .val = .{ .u32_v = 28 } },
        .{ .key = "qwen2.embedding_length", .val = .{ .u32_v = 3584 } },
        .{ .key = "qwen2.feed_forward_length", .val = .{ .u32_v = 18944 } },
        .{ .key = "qwen2.attention.head_count", .val = .{ .u32_v = 28 } },
        .{ .key = "qwen2.attention.head_count_kv", .val = .{ .u32_v = 4 } },
        .{ .key = "qwen2.context_length", .val = .{ .u32_v = 32768 } },
        .{ .key = "tokenizer.ggml.eos_token_id", .val = .{ .u32_v = 151643 } },
        .{ .key = "tokenizer.ggml.tokens", .val = .{ .tokens = &.{ "a", "b", "c", "d", "e" } } },
    }, &.{
        .{ .name = "blk.0.attn_q.bias", .n_dims = 1, .dims = .{ 4, 1, 1, 1 } },
    });
    const qwen2_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expectEqual(@as(usize, 5), qwen2_cfg.vocab_size);
    try std.testing.expect(!qwen2_cfg.rope_interleaved);
    try std.testing.expect(!qwen2_cfg.rms_norm_add_one);
    try std.testing.expect(qwen2_cfg.has_qkv_bias);
    try std.testing.expect(!qwen2_cfg.has_qk_norm);
    try std.testing.expect(qwen2_cfg.tie_word_embeddings);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-6), qwen2_cfg.rms_eps, 1e-9);
    try std.testing.expectEqual(@as(f64, 1_000_000.0), qwen2_cfg.rope_theta);
    try std.testing.expect(qwen2_cfg.isEos(151643));
    try std.testing.expect(qwen2_cfg.isEos(151645));

    // 3. Qwen3 with QK norm, explicit key_length, and vocab from token_embd.weight dims[1].
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "qwen3" } },
        .{ .key = "qwen3.block_count", .val = .{ .u32_v = 36 } },
        .{ .key = "qwen3.embedding_length", .val = .{ .u32_v = 2560 } },
        .{ .key = "qwen3.feed_forward_length", .val = .{ .u32_v = 9728 } },
        .{ .key = "qwen3.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "qwen3.attention.head_count_kv", .val = .{ .u32_v = 8 } },
        .{ .key = "qwen3.attention.key_length", .val = .{ .u32_v = 128 } },
        .{ .key = "qwen3.rope.freq_base", .val = .{ .f64_v = 1_000_000.0 } },
    }, &.{
        .{ .name = "token_embd.weight", .n_dims = 2, .dims = .{ 4, 16, 1, 1 } },
        .{ .name = "blk.0.attn_q_norm.weight", .n_dims = 1, .dims = .{ 4, 1, 1, 1 } },
    });
    const qwen3_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expectEqual(@as(usize, 128), qwen3_cfg.head_dim);
    try std.testing.expectEqual(@as(usize, 16), qwen3_cfg.vocab_size);
    try std.testing.expect(!qwen3_cfg.rope_interleaved);
    try std.testing.expect(!qwen3_cfg.rms_norm_add_one);
    try std.testing.expect(qwen3_cfg.has_qk_norm);
    try std.testing.expect(!qwen3_cfg.has_qkv_bias);
    try std.testing.expect(qwen3_cfg.tie_word_embeddings);
    try std.testing.expect(qwen3_cfg.isEos(151645));

    // 4. Gemma2 27B geometry verifying rms_norm_add_one == false, post norms, softcaps, and 144.0 scalar.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "gemma2" } },
        .{ .key = "gemma2.block_count", .val = .{ .u32_v = 4 } },
        .{ .key = "gemma2.embedding_length", .val = .{ .u32_v = 4608 } },
        .{ .key = "gemma2.feed_forward_length", .val = .{ .u32_v = 36864 } },
        .{ .key = "gemma2.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "gemma2.attention.head_count_kv", .val = .{ .u32_v = 16 } },
        .{ .key = "gemma2.attention.key_length", .val = .{ .u32_v = 128 } },
        .{ .key = "gemma2.vocab_size", .val = .{ .u32_v = 256000 } },
    }, &.{});
    const g2_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(g2_cfg.is_gemma);
    try std.testing.expect(g2_cfg.use_geglu);
    try std.testing.expect(!g2_cfg.rms_norm_add_one);
    try std.testing.expect(g2_cfg.has_post_norms);
    try std.testing.expect(!g2_cfg.rope_interleaved);
    try std.testing.expectEqual(@as(f32, 50.0), g2_cfg.attn_softcap);
    try std.testing.expectEqual(@as(f32, 30.0), g2_cfg.final_logit_softcap);
    try std.testing.expectEqual(@as(usize, 4096), g2_cfg.sliding_window);
    try std.testing.expectEqual(@as(f32, 144.0), g2_cfg.query_pre_attn_scalar);
    try std.testing.expect(!g2_cfg.has_dual_rope);
    try std.testing.expect(g2_cfg.layer_is_sliding[0]);
    try std.testing.expect(!g2_cfg.layer_is_sliding[1]);
    try std.testing.expect(g2_cfg.layer_is_sliding[2]);
    try std.testing.expect(!g2_cfg.layer_is_sliding[3]);
    try std.testing.expectApproxEqAbs(@as(f32, 68.0), g2_cfg.embed_scale, 0.5);
    try std.testing.expect(g2_cfg.isEos(1));
    try std.testing.expect(g2_cfg.isEos(107));
    try std.testing.expect(!g2_cfg.isEos(106));

    // 5. Gemma3 verifying dual RoPE, 5:1 sliding pattern, QK norm, linear scaling, and rms_norm_add_one == false.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "gemma3" } },
        .{ .key = "gemma3.block_count", .val = .{ .u32_v = 12 } },
        .{ .key = "gemma3.embedding_length", .val = .{ .u32_v = 2560 } },
        .{ .key = "gemma3.feed_forward_length", .val = .{ .u32_v = 10240 } },
        .{ .key = "gemma3.attention.head_count", .val = .{ .u32_v = 8 } },
        .{ .key = "gemma3.attention.head_count_kv", .val = .{ .u32_v = 4 } },
        .{ .key = "gemma3.attention.key_length", .val = .{ .u32_v = 256 } },
        .{ .key = "gemma3.vocab_size", .val = .{ .u32_v = 262144 } },
        .{ .key = "gemma3.rope.scaling.type", .val = .{ .str = "linear" } },
        .{ .key = "gemma3.rope.scaling.factor", .val = .{ .f32_v = 8.0 } },
        .{ .key = "gemma3.rope.local_freq_base", .val = .{ .f32_v = 10000.0 } },
        .{ .key = "tokenizer.ggml.eot_token_id", .val = .{ .u32_v = 106 } },
    }, &.{
        .{ .name = "blk.0.attn_q_norm.weight", .n_dims = 1, .dims = .{ 4, 1, 1, 1 } },
    });
    const g3_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(g3_cfg.is_gemma);
    try std.testing.expect(g3_cfg.use_geglu);
    try std.testing.expect(!g3_cfg.rms_norm_add_one);
    try std.testing.expect(g3_cfg.has_post_norms);
    try std.testing.expect(g3_cfg.has_qk_norm);
    try std.testing.expect(g3_cfg.has_dual_rope);
    try std.testing.expect(!g3_cfg.rope_interleaved);
    try std.testing.expectEqual(@as(f64, 1_000_000.0), g3_cfg.rope_theta);
    try std.testing.expectEqual(@as(f64, 10_000.0), g3_cfg.rope_local_theta);
    try std.testing.expectEqual(RopeType.linear, g3_cfg.rope_type);
    try std.testing.expectEqual(@as(f64, 8.0), g3_cfg.rope_factor);
    try std.testing.expectEqual(@as(usize, 1024), g3_cfg.sliding_window);
    try std.testing.expectEqual(@as(f32, 0.0), g3_cfg.attn_softcap);
    try std.testing.expectEqual(@as(f32, 0.0), g3_cfg.final_logit_softcap);
    try std.testing.expect(g3_cfg.layer_is_sliding[4]);
    try std.testing.expect(!g3_cfg.layer_is_sliding[5]);
    try std.testing.expect(g3_cfg.layer_is_sliding[10]);
    try std.testing.expect(!g3_cfg.layer_is_sliding[11]);

    // 6. Mistral with sliding window and interleaved RoPE.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "mistral" } },
        .{ .key = "mistral.block_count", .val = .{ .u32_v = 4 } },
        .{ .key = "mistral.embedding_length", .val = .{ .u32_v = 4096 } },
        .{ .key = "mistral.feed_forward_length", .val = .{ .u32_v = 14336 } },
        .{ .key = "mistral.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "mistral.attention.head_count_kv", .val = .{ .u32_v = 8 } },
        .{ .key = "mistral.attention.sliding_window", .val = .{ .u32_v = 4096 } },
        .{ .key = "mistral.vocab_size", .val = .{ .u32_v = 32000 } },
    }, &.{
        .{ .name = "output.weight", .n_dims = 2, .dims = .{ 4, 4, 1, 1 } },
    });
    const mistral_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(mistral_cfg.rope_interleaved);
    try std.testing.expect(!mistral_cfg.rms_norm_add_one);
    try std.testing.expectEqual(@as(f64, 10_000.0), mistral_cfg.rope_theta);
    try std.testing.expectEqual(@as(usize, 4096), mistral_cfg.sliding_window);
    try std.testing.expect(mistral_cfg.layer_is_sliding[0]);
    try std.testing.expect(mistral_cfg.layer_is_sliding[3]);
    try std.testing.expect(mistral_cfg.isEos(2));

    // 7. Mixtral under llama architecture (header-only MoE plus selective per-layer MoE).
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "llama" } },
        .{ .key = "llama.block_count", .val = .{ .u32_v = 3 } },
        .{ .key = "llama.embedding_length", .val = .{ .u32_v = 4096 } },
        .{ .key = "llama.expert_feed_forward_length", .val = .{ .u32_v = 14336 } },
        .{ .key = "llama.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "llama.attention.head_count_kv", .val = .{ .u32_v = 8 } },
        .{ .key = "llama.vocab_size", .val = .{ .u32_v = 32000 } },
        .{ .key = "llama.expert_count", .val = .{ .u32_v = 8 } },
        .{ .key = "llama.expert_used_count", .val = .{ .u32_v = 2 } },
        .{ .key = "tokenizer.ggml.eos_token_id", .val = .{ .u32_v = 2 } },
    }, &.{});
    const mixtral_hdr = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(mixtral_hdr.rope_interleaved);
    try std.testing.expectEqual(MoeStyle.swiglu_softmax, mixtral_hdr.moe_style);
    try std.testing.expect(mixtral_hdr.norm_topk_prob);
    try std.testing.expectEqual(@as(usize, 8), mixtral_hdr.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 2), mixtral_hdr.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 14336), mixtral_hdr.intermediate_size);
    try std.testing.expectEqual(@as(usize, 14336), mixtral_hdr.moe_intermediate_size);
    try std.testing.expect(mixtral_hdr.layer_is_moe[0]);
    try std.testing.expect(mixtral_hdr.layer_is_moe[1]);
    try std.testing.expect(mixtral_hdr.layer_is_moe[2]);

    // 8. Qwen3-MoE with YaRN scaling and per-layer router tensors.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "qwen3moe" } },
        .{ .key = "qwen3moe.block_count", .val = .{ .u32_v = 2 } },
        .{ .key = "qwen3moe.embedding_length", .val = .{ .u32_v = 2048 } },
        .{ .key = "qwen3moe.feed_forward_length", .val = .{ .u32_v = 6144 } },
        .{ .key = "qwen3moe.expert_feed_forward_length", .val = .{ .u32_v = 768 } },
        .{ .key = "qwen3moe.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "qwen3moe.attention.head_count_kv", .val = .{ .u32_v = 4 } },
        .{ .key = "qwen3moe.attention.key_length", .val = .{ .u32_v = 128 } },
        .{ .key = "qwen3moe.vocab_size", .val = .{ .u32_v = 151936 } },
        .{ .key = "qwen3moe.expert_count", .val = .{ .u32_v = 128 } },
        .{ .key = "qwen3moe.expert_used_count", .val = .{ .u32_v = 8 } },
        .{ .key = "qwen3moe.rope.scaling.type", .val = .{ .str = "yarn" } },
        .{ .key = "qwen3moe.rope.scaling.factor", .val = .{ .f32_v = 4.0 } },
        .{ .key = "qwen3moe.rope.scaling.original_context_length", .val = .{ .u32_v = 32768 } },
    }, &.{
        .{ .name = "blk.0.attn_q_norm.weight", .n_dims = 1, .dims = .{ 4, 1, 1, 1 } },
        .{ .name = "blk.0.ffn_gate_inp.weight", .n_dims = 2, .dims = .{ 4, 2, 1, 1 } },
        .{ .name = "output.weight", .n_dims = 2, .dims = .{ 4, 4, 1, 1 } },
    });
    const q3moe_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(!q3moe_cfg.rope_interleaved);
    try std.testing.expect(q3moe_cfg.has_qk_norm);
    try std.testing.expect(!q3moe_cfg.tie_word_embeddings);
    try std.testing.expectEqual(RopeType.yarn, q3moe_cfg.rope_type);
    try std.testing.expectEqual(@as(f64, 4.0), q3moe_cfg.rope_factor);
    try std.testing.expectEqual(@as(f64, 32768.0), q3moe_cfg.rope_orig_max_pos);
    try std.testing.expectEqual(MoeStyle.swiglu_softmax, q3moe_cfg.moe_style);
    try std.testing.expectEqual(@as(usize, 128), q3moe_cfg.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 8), q3moe_cfg.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 768), q3moe_cfg.moe_intermediate_size);
    try std.testing.expect(q3moe_cfg.layer_is_moe[0]);
    try std.testing.expect(!q3moe_cfg.layer_is_moe[1]);

    // 9. Unsupported architectures (Inkling-2 and unknown) fail cleanly.
    for ([_][]const u8{ "inkling2_loop", "inkling2", "mamba_unknown" }) |bad_arch| {
        try writeSyntheticGguf(a, path, &.{
            .{ .key = "general.architecture", .val = .{ .str = bad_arch } },
        }, &.{});
        try std.testing.expectError(error.UnsupportedArchitecture, ModelConfig.loadAuto(a, path));
    }

    // 10. Gemma 1 and layer count validation.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "gemma" } },
        .{ .key = "gemma.block_count", .val = .{ .u32_v = 2 } },
        .{ .key = "gemma.embedding_length", .val = .{ .u32_v = 2048 } },
        .{ .key = "gemma.feed_forward_length", .val = .{ .u32_v = 16384 } },
        .{ .key = "gemma.attention.head_count", .val = .{ .u32_v = 8 } },
        .{ .key = "gemma.attention.head_count_kv", .val = .{ .u32_v = 1 } },
        .{ .key = "gemma.attention.key_length", .val = .{ .u32_v = 256 } },
        .{ .key = "gemma.vocab_size", .val = .{ .u32_v = 256000 } },
    }, &.{});
    const g1_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(g1_cfg.is_gemma);
    try std.testing.expect(g1_cfg.use_geglu);
    try std.testing.expect(!g1_cfg.rms_norm_add_one);
    try std.testing.expect(!g1_cfg.has_post_norms);
    try std.testing.expect(!g1_cfg.has_dual_rope);
    try std.testing.expectEqual(@as(f32, 0.0), g1_cfg.attn_softcap);
    try std.testing.expectEqual(@as(usize, 0), g1_cfg.sliding_window);
    try std.testing.expect(!g1_cfg.layer_is_sliding[0]);

    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "llama" } },
        .{ .key = "llama.block_count", .val = .{ .u32_v = max_layers + 1 } },
    }, &.{});
    try std.testing.expectError(error.TooManyLayers, ModelConfig.loadAuto(a, path));

    // 11. loadAuto dispatches directory paths to HuggingFace config.json loader.
    const hf_dir = try std.fs.path.join(a, &.{ cache_dir, "vktf_config_hf_auto_test" });
    defer a.free(hf_dir);
    os.ensureDir(a, hf_dir);
    const hf_cfg_path = try std.fs.path.join(a, &.{ hf_dir, "config.json" });
    defer a.free(hf_cfg_path);
    defer deleteTempFile(a, hf_cfg_path);
    try os.writeFile(a, hf_cfg_path,
        \\{"model_type":"llama","hidden_size":1024,"intermediate_size":2816,"num_hidden_layers":4,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":1e-5}
    );
    const hf_cfg = try ModelConfig.loadAuto(a, hf_dir);
    try std.testing.expectEqual(@as(usize, 4), hf_cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 1024), hf_cfg.hidden_size);
    try std.testing.expect(!hf_cfg.rope_interleaved);
}

test "config refuses a model_type it does not know, instead of serving it as Qwen3.5" {
    const a = std.testing.allocator;
    const json = @import("config_json.zig");
    // the shape that parses as llama today, with the architecture swapped
    const known = "{\"model_type\":\"llama\",\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":4,\"rms_norm_eps\":1e-5}";
    const cfg = try json.parse(a, known);
    try std.testing.expectEqual(Arch.qwen2_dense, cfg.arch);
    const unknown = "{\"model_type\":\"qwen4_moe\",\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":4,\"rms_norm_eps\":1e-5}";
    try std.testing.expectError(error.UnsupportedModelType, json.parse(a, unknown));
}

test "config serves a Qwen3-VL text tower under its own model_type" {
    const a = std.testing.allocator;
    const json = @import("config_json.zig");
    // a real VL checkpoint names one architecture at the root and another on the text tower it serves
    const tower = "{\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":4,\"rms_norm_eps\":1e-5}";
    for ([_][]const u8{ "qwen3_vl_text", "qwen3_5_vl_text" }) |kind| {
        const body = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",{s}", .{ kind, tower[1..] });
        defer a.free(body);
        const cfg = try json.parse(a, body);
        try std.testing.expectEqual(Arch.qwen35_hybrid, cfg.arch);
    }
}

test "config refuses unusable MoE expert dims" {
    const a = std.testing.allocator;
    const cache_dir = try os.getCacheDir(a);
    defer a.free(cache_dir);
    os.ensureDir(a, cache_dir);
    const path = try std.fs.path.join(a, &.{ cache_dir, "vktf_moe_dims_test.gguf" });
    defer a.free(path);
    defer deleteTempFile(a, path);

    const base_kvs = [_]TestGgufEntry{
        .{ .key = "general.architecture", .val = .{ .str = "qwen3moe" } },
        .{ .key = "qwen3moe.block_count", .val = .{ .u32_v = 2 } },
        .{ .key = "qwen3moe.embedding_length", .val = .{ .u32_v = 2048 } },
        .{ .key = "qwen3moe.feed_forward_length", .val = .{ .u32_v = 6144 } },
        .{ .key = "qwen3moe.expert_feed_forward_length", .val = .{ .u32_v = 768 } },
        .{ .key = "qwen3moe.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "qwen3moe.attention.head_count_kv", .val = .{ .u32_v = 4 } },
        .{ .key = "qwen3moe.vocab_size", .val = .{ .u32_v = 151936 } },
        .{ .key = "qwen3moe.expert_count", .val = .{ .u32_v = 8 } },
    };

    // A routed-expert count of zero dispatches a router with top_k = 0.
    var kvs: [base_kvs.len + 1]TestGgufEntry = undefined;
    @memcpy(kvs[0..base_kvs.len], &base_kvs);
    kvs[base_kvs.len] = .{ .key = "qwen3moe.expert_used_count", .val = .{ .u32_v = 0 } };
    try writeSyntheticGguf(a, path, &kvs, &.{});
    try std.testing.expectError(error.InvalidMetadata, ModelConfig.loadAuto(a, path));

    // More experts per token than routed experts indexes past the router output.
    kvs[base_kvs.len] = .{ .key = "qwen3moe.expert_used_count", .val = .{ .u32_v = 16 } };
    try writeSyntheticGguf(a, path, &kvs, &.{});
    try std.testing.expectError(error.InvalidMetadata, ModelConfig.loadAuto(a, path));

    // In-range is accepted.
    kvs[base_kvs.len] = .{ .key = "qwen3moe.expert_used_count", .val = .{ .u32_v = 2 } };
    try writeSyntheticGguf(a, path, &kvs, &.{});
    const good = try ModelConfig.loadAuto(a, path);
    try std.testing.expectEqual(@as(usize, 2), good.num_experts_per_tok);

    // The same guard applies to HF config.json MoE models.
    const hf_dir = try std.fs.path.join(a, &.{ cache_dir, "vktf_moe_dims_hf" });
    defer a.free(hf_dir);
    os.ensureDir(a, hf_dir);
    const hf_cfg_path = try std.fs.path.join(a, &.{ hf_dir, "config.json" });
    defer a.free(hf_cfg_path);
    defer deleteTempFile(a, hf_cfg_path);
    const hf_head =
        \\{"model_type":"qwen3_moe","hidden_size":1024,"intermediate_size":2816,"num_hidden_layers":4,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"num_experts":8,"num_experts_per_tok":
    ;
    const hf_tail = "}";
    for ([_]struct { tok: usize, ok: bool }{ .{ .tok = 0, .ok = false }, .{ .tok = 16, .ok = false }, .{ .tok = 2, .ok = true } }) |case| {
        const json = try std.fmt.allocPrint(a, "{s}{d}{s}", .{ hf_head, case.tok, hf_tail });
        defer a.free(json);
        try os.writeFile(a, hf_cfg_path, json);
        if (case.ok) {
            const hf_good = try ModelConfig.loadAuto(a, hf_dir);
            try std.testing.expectEqual(case.tok, hf_good.num_experts_per_tok);
        } else {
            try std.testing.expectError(error.InvalidConfig, ModelConfig.loadAuto(a, hf_dir));
        }
    }
}

test "config with zero attention heads is refused" {
    const a = std.testing.allocator;
    const body = "{\"model_type\":\"llama\",\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":32000,\"num_attention_heads\":0,\"num_key_value_heads\":0}";
    try std.testing.expectError(error.InvalidConfig, ModelConfig.parseJsonBytes(a, body));
}

test "config.json malformed shapes refuse or tolerate instead of panicking" {
    const a = std.testing.allocator;

    // A minimal well-formed config parses end to end.
    const good = "{\"model_type\":\"qwen3\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000}";
    const cfg = try ModelConfig.parseJsonBytes(a, good);
    try std.testing.expectEqual(@as(usize, 2), cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 128), cfg.hidden_size);

    const req = "\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000";
    const bad = [_][]const u8{
        // Top level is not an object.
        "[1,2,3]",
        // text_config present but not an object.
        "{\"text_config\":\"x\"}",
        // model_type present but not a string.
        "{\"model_type\":42," ++ req ++ "}",
        // Required numeric keys missing, wrong-typed, negative, or zero.
        "{\"model_type\":\"qwen3\",\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000}",
        "{\"model_type\":\"qwen3\",\"num_hidden_layers\":\"2\",\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000}",
        "{\"model_type\":\"qwen3\",\"num_hidden_layers\":-2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000}",
        "{\"model_type\":\"qwen3\",\"num_hidden_layers\":0,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000}",
        "{\"model_type\":\"qwen3\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":0,\"vocab_size\":1000}",
        "{\"model_type\":\"qwen3\",\"num_hidden_layers\":2,\"hidden_size\":0.5,\"num_attention_heads\":4,\"vocab_size\":1000}",
        // Gemma 3/4 sliding-window pattern of zero would be a modulo by zero.
        "{\"model_type\":\"gemma3\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000,\"sliding_window_pattern\":0}",
        "{\"model_type\":\"gemma4\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000,\"sliding_window_pattern\":0}",
        // Shared-expert default product that overflows usize.
        "{\"model_type\":\"qwen3_moe\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000,\"intermediate_size\":9223372036854775807,\"n_shared_experts\":9223372036854775807}",
    };
    for (bad) |body| {
        const r = ModelConfig.parseJsonBytes(a, body);
        try std.testing.expectError(error.InvalidConfig, r);
    }

    // Wrong-typed or oversized optional fields are tolerated, not crashes.
    const tolerated = [_][]const u8{
        "{\"model_type\":\"qwen3\"," ++ req ++ ",\"layer_types\":{\"x\":1}}",
        "{\"model_type\":\"qwen3\"," ++ req ++ ",\"layer_types\":[5]}",
        "{\"model_type\":\"qwen3\"," ++ req ++ ",\"eos_token_id\":-3}",
        "{\"model_type\":\"qwen3\"," ++ req ++ ",\"eos_token_id\":[1,-2,\"x\"]}",
        "{\"model_type\":\"qwen3\"," ++ req ++ ",\"bos_token_id\":-5}",
        "{\"model_type\":\"qwen3\"," ++ req ++ ",\"num_experts\":\"8\"}",
        "{\"model_type\":\"qwen3\"," ++ req ++ ",\"full_attention_interval\":0}",
        "{\"model_type\":\"qwen3_moe\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000,\"mlp_only_layers\":[0.5,-1,\"x\"]}",
        "{\"model_type\":\"nemotron_h\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000,\"layers_block_type\":\"x\"}",
        "{\"model_type\":\"lfm2\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000,\"block_auto_adjust_ff_dim\":true,\"block_ffn_dim_multiplier\":1e300,\"block_ff_dim\":18446744073709551615}",
        "{\"model_type\":\"deepseek_v3\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000,\"qk_nope_head_dim\":18446744073709551615,\"qk_rope_head_dim\":18446744073709551615}",
        "{\"model_type\":\"qwen3\"," ++ req ++ ",\"partial_rotary_factor\":1e30}",
        "{\"model_type\":\"qwen3\"," ++ req ++ ",\"tie_word_embeddings\":\"yes\",\"attn_output_gate\":1}",
    };
    for (tolerated) |body| {
        var c = try ModelConfig.parseJsonBytes(a, body);
        _ = &c;
    }
}
