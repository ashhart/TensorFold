//! Tiny synthetic checkpoints: release-shaped config.json at toy sizes and safetensors images of seeded BF16 weights.
const std = @import("std");
const cfg = @import("config.zig");
const layout = @import("layout.zig");

/// The release's flags (no attention bias, MLP and convolution biases, tied head) at toy sizes.
pub const tiny =
    \\{"architectures": ["CohereAsrV2ForConditionalGeneration"], "model_type": "cohere_asr_v2", "dtype": "bfloat16",
    \\ "encoder_config": {"model_type": "cohere_asr_v2_encoder", "hidden_size": 16, "num_hidden_layers": 2,
    \\  "num_attention_heads": 2, "intermediate_size": 24, "hidden_act": "silu", "attention_bias": false, "mlp_bias": true,
    \\  "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    \\  "convolution_bias": true, "conv_kernel_size": 5, "subsampling_factor": 8, "subsampling_conv_channels": 4,
    \\  "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2, "num_mel_bins": 16, "attention_output_bias": true,
    \\  "feed_forward_residual_scale": 0.5, "qk_norm": true, "subsampling_act": "silu"},
    \\ "decoder_config": {"model_type": "cohere_asr_v2_decoder", "vocab_size": 40, "hidden_size": 16, "num_hidden_layers": 2,
    \\  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 6, "intermediate_size": 24, "hidden_act": "silu",
    \\  "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    \\  "attention_bias": false, "mlp_bias": false, "max_position_embeddings": 64, "pad_token_id": 2, "bos_token_id": 4,
    \\  "eos_token_id": 3, "encoder_hidden_size": 16},
    \\ "vocab_size": 40, "tie_word_embeddings": true, "is_encoder_decoder": true, "pad_token_id": 2, "bos_token_id": 4,
    \\ "eos_token_id": 3, "decoder_start_token_id": 13,
    \\ "alignment_head_config": {"model_type": "cohere_asr_v2_alignment_head", "word_timestamp_layer": 0, "vocab_size": 7,
    \\  "word_boundary_layer": 1, "hidden_size": 8, "kernel_size": 3, "word_boundary_dilations": [1, 2]}}
;

/// Every flag flipped: attention biases, no encoder MLP or conv bias, explicit narrow head_dim, an untied head.
pub const flipped =
    \\{"architectures": ["CohereAsrV2ForConditionalGeneration"], "model_type": "cohere_asr_v2", "torch_dtype": "bfloat16",
    \\ "encoder_config": {"hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2, "head_dim": 6,
    \\  "intermediate_size": 20, "hidden_act": "silu", "attention_bias": true, "mlp_bias": false, "rms_norm_eps": 1e-5,
    \\  "rope_parameters": {"rope_type": "default", "rope_theta": 500.0}, "convolution_bias": false, "conv_kernel_size": 3,
    \\  "subsampling_factor": 4, "subsampling_conv_channels": 3, "subsampling_conv_kernel_size": 3,
    \\  "subsampling_conv_stride": 2, "num_mel_bins": 8},
    \\ "decoder_config": {"vocab_size": 33, "hidden_size": 12, "num_hidden_layers": 1, "num_attention_heads": 3,
    \\  "num_key_value_heads": 1, "head_dim": 4, "intermediate_size": 18, "hidden_act": "silu", "rms_norm_eps": 1e-6,
    \\  "rope_parameters": {"rope_type": "default", "rope_theta": 1000.0}, "attention_bias": true, "mlp_bias": true,
    \\  "max_position_embeddings": 32},
    \\ "vocab_size": 33, "tie_word_embeddings": false, "is_encoder_decoder": true, "pad_token_id": 0, "bos_token_id": 1,
    \\ "eos_token_id": 2, "decoder_start_token_id": 5,
    \\ "alignment_head_config": {"word_timestamp_layer": 1, "vocab_size": 5, "word_boundary_layer": 0, "hidden_size": 4,
    \\  "kernel_size": 5, "word_boundary_dilations": [2]}}
;

pub fn parse(json: []const u8) !cfg.Config {
    var p: cfg.Problem = .{};
    return cfg.parse(std.testing.allocator, json, &p) catch |e| {
        std.debug.print("fixture config refused: {s}\n", .{p.text()});
        return e;
    };
}

/// A seeded value for tensor `name`: norms and BatchNorm scales near 1, variances positive, the rest small.
fn value(r: std.Random, name: []const u8) f32 {
    const u = r.float(f32) * 2 - 1;
    const v: f32 = if (std.mem.endsWith(u8, name, "running_var"))
        0.5 + r.float(f32)
    else if (std.mem.endsWith(u8, name, "norm.weight") or std.mem.indexOf(u8, name, "layernorm") != null or std.mem.endsWith(u8, name, "out_norm.weight"))
        1 + 0.25 * u
    else
        0.6 * u;
    return @bitCast(@as(u32, @bitCast(v)) & 0xffff0000);
}

pub const Extra = struct { featurizer: bool = true, counters: bool = false, stored_head: ?enum { equal, different } = null };

/// A safetensors image of every tensor the layout implies, seeded by `seed`, owned by `a`.
pub fn image(a: std.mem.Allocator, c: cfg.Config, seed: u64, extra: Extra) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    var specs: std.ArrayList(layout.Spec) = .empty;
    try specs.appendSlice(ar, try layout.specs(ar, c));
    if (extra.featurizer) {
        try specs.append(ar, .{ .name = "preprocessor.featurizer.fb", .rank = 3, .shape = .{ 1, c.encoder.mels, 9, 1 } });
        try specs.append(ar, .{ .name = "preprocessor.featurizer.window", .rank = 1, .shape = .{ 16, 1, 1, 1 } });
    }
    if (extra.stored_head != null) try specs.append(ar, .{ .name = "proj_out.weight", .rank = 2, .shape = .{ c.decoder.vocab, c.decoder.hidden, 1, 1 } });
    var prng = std.Random.DefaultPrng.init(seed);
    var header: std.Io.Writer.Allocating = .init(ar);
    var data: std.ArrayList(u8) = .empty;
    try header.writer.writeAll("{");
    var embed_at: usize = 0;
    for (specs.items, 0..) |s, i| {
        const begin = data.items.len;
        if (std.mem.eql(u8, s.name, "model.decoder.embed_tokens.weight")) embed_at = begin;
        if (std.mem.eql(u8, s.name, "proj_out.weight") and extra.stored_head == .equal) {
            try data.appendSlice(ar, try ar.dupe(u8, data.items[embed_at..][0 .. s.elems() * 2]));
        } else for (0..s.elems()) |_| {
            const bits: u16 = @intCast(@as(u32, @bitCast(value(prng.random(), s.name))) >> 16);
            try data.appendSlice(ar, &std.mem.toBytes(std.mem.nativeToLittle(u16, bits)));
        }
        if (i > 0) try header.writer.writeAll(",");
        try header.writer.print("\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[", .{s.name});
        for (s.shape[0..s.rank], 0..) |d, k| try header.writer.print("{s}{d}", .{ if (k > 0) "," else "", d });
        try header.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ begin, data.items.len });
    }
    if (extra.counters) for (0..c.encoder.layers) |l| {
        const begin = data.items.len;
        try data.appendSlice(ar, &std.mem.toBytes(@as(i64, 0)));
        try header.writer.print(",\"model.encoder.layers.{d}.conv.norm.num_batches_tracked\":{{\"dtype\":\"I64\",\"shape\":[],\"data_offsets\":[{d},{d}]}}", .{ l, begin, data.items.len });
    };
    try header.writer.writeAll("}");
    const h = header.written();
    const out = try a.alloc(u8, 8 + h.len + data.items.len);
    std.mem.writeInt(u64, out[0..8], h.len, .little);
    @memcpy(out[8..][0..h.len], h);
    @memcpy(out[8 + h.len ..], data.items);
    return out;
}

/// Seeded log-mel rows [frames, mels] as bf16 values, the dtype the processor's features take on the model.
pub fn mel(a: std.mem.Allocator, frames: usize, mels: usize, seed: u64) ![]f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    const out = try a.alloc(f32, frames * mels);
    for (out) |*v| v.* = @bitCast(@as(u32, @bitCast(prng.random().float(f32) * 4 - 2)) & 0xffff0000);
    return out;
}
