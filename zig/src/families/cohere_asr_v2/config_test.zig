//! Admission of both released config.json files with their own values, and refusals that name what they lack.
const std = @import("std");
const cfg = @import("config.zig");
const t = std.testing;

const big = @embedFile("fixtures/transcribe-2.0.config.json");
const nano = @embedFile("fixtures/transcribe-2.0-nano.config.json");

fn admit(json: []const u8) !cfg.Config {
    var p: cfg.Problem = .{};
    return cfg.parse(t.allocator, json, &p) catch |e| {
        std.debug.print("refused: {s}\n", .{p.text()});
        return e;
    };
}

fn expectRefused(json: []const u8, want: anyerror, part: []const u8) !void {
    var p: cfg.Problem = .{};
    if (cfg.parse(t.allocator, json, &p)) |_| return error.Admitted else |e| {
        if (e != want or std.mem.indexOf(u8, p.text(), part) == null) {
            std.debug.print("got {s} \"{s}\", want {s} naming \"{s}\"\n", .{ @errorName(e), p.text(), @errorName(want), part });
            return error.WrongRefusal;
        }
    }
}

/// `json` with the first `from` replaced by `to` (the fixture must contain it once).
fn edit(from: []const u8, to: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, big, from) orelse return error.NoSuchText;
    if (std.mem.indexOfPos(u8, big, at + 1, from) != null) return error.AmbiguousEdit;
    return std.mem.concat(t.allocator, u8, &.{ big[0..at], to, big[at + from.len ..] });
}

fn expectEditRefused(from: []const u8, to: []const u8, want: anyerror, part: []const u8) !void {
    const json = try edit(from, to);
    defer t.allocator.free(json);
    try expectRefused(json, want, part);
}

test "cohere-transcribe-2.0's config.json is admitted with every value it gives" {
    const c = try admit(big);
    try t.expectEqual(cfg.Encoder{
        .hidden = 1280,
        .layers = 48,
        .heads = 8,
        .head_dim = 160,
        .inter = 3840,
        .eps = 2.44140625e-10,
        .rope_theta = 10000,
        .attention_bias = false,
        .mlp_bias = true,
        .conv_bias = true,
        .conv_kernel = 9,
        .sub_factor = 8,
        .sub_layers = 3,
        .sub_channels = 256,
        .sub_kernel = 3,
        .sub_stride = 2,
        .mels = 128,
    }, c.encoder);
    try t.expectEqual(cfg.Decoder{
        .vocab = 16384,
        .hidden = 1024,
        .inter = 3072,
        .layers = 8,
        .heads = 8,
        .kv_heads = 4,
        .head_dim = 128,
        .max_pos = 4096,
        .eps = 2.44140625e-10,
        .rope_theta = 10000,
        .attention_bias = false,
        .mlp_bias = false,
    }, c.decoder);
    try t.expectEqual(@as(u32, 8), c.alignment.timestamp_layer);
    try t.expectEqual(@as(u32, 24), c.alignment.boundary_layer);
    try t.expectEqual(@as(u32, 14965), c.alignment.vocab);
    try t.expectEqual(@as(u32, 256), c.alignment.hidden);
    try t.expectEqual(@as(u32, 5), c.alignment.kernel);
    try t.expectEqualSlices(u32, &.{ 1, 2, 4, 8 }, c.alignment.dilations[0..c.alignment.blocks]);
    try t.expectEqual(cfg.Tokens{ .pad = 2, .bos = 4, .eos = 3, .decoder_start = 13764 }, c.tokens);
    try t.expect(c.tie);
    try t.expectEqual(@as(usize, 16), c.encoder.subWidth());
    // 35 s of 10 ms frames, the processor's longest clip: 3501 mel frames, 438 encoder frames
    try t.expectEqual(@as(usize, 438), c.encoder.frames(3501));
}

test "cohere-transcribe-2.0-nano's config.json is admitted with its smaller encoder and decoder" {
    const c = try admit(nano);
    try t.expectEqual(@as(u32, 768), c.encoder.hidden);
    try t.expectEqual(@as(u32, 24), c.encoder.layers);
    try t.expectEqual(@as(u32, 96), c.encoder.head_dim);
    try t.expectEqual(@as(u32, 2304), c.encoder.inter);
    try t.expectEqual(@as(u32, 4), c.decoder.layers);
    try t.expectEqual(@as(u32, 1024), c.decoder.hidden);
    try t.expectEqual(@as(u32, 18), c.alignment.boundary_layer);
    try t.expectEqual(@as(u32, 8), c.alignment.timestamp_layer);
}

test "the other model types and the v1 class are refused by name" {
    try expectRefused("{\"model_type\": \"cohere_asr\"}", error.NotCohereAsrV2, "Cohere ASR v1");
    try expectRefused("{\"model_type\": \"whisper\"}", error.NotCohereAsrV2, "\"whisper\"");
    try expectEditRefused("\"CohereAsrV2ForConditionalGeneration\"", "\"CohereAsrForConditionalGeneration\"", error.NotCohereAsrV2, "v1 class");
    try expectEditRefused("\"model_type\": \"cohere_asr_v2_encoder\"", "\"model_type\": \"parakeet_encoder\"", error.NotCohereAsrV2, "parakeet_encoder");
    try expectRefused("[1, 2]", error.BadConfig, "not an object");
    try expectRefused("{\"model_type\": ", error.BadConfig, "not JSON");
}

test "values the reference runs one way only are refused when a config asks for another" {
    try expectEditRefused("\"dtype\": \"bfloat16\"", "\"dtype\": \"float16\"", error.Unsupported, "dtype");
    try expectEditRefused("\"qk_norm\": true", "\"qk_norm\": false", error.Unsupported, "qk_norm");
    try expectEditRefused("\"feed_forward_residual_scale\": 0.5", "\"feed_forward_residual_scale\": 1.0", error.Unsupported, "feed_forward_residual_scale");
    try expectEditRefused("\"attention_output_bias\": true", "\"attention_output_bias\": false", error.Unsupported, "attention_output_bias");
    try expectEditRefused("\"subsampling_act\": \"silu\"", "\"subsampling_act\": \"relu\"", error.Unsupported, "subsampling_act");
    try expectEditRefused("\"is_encoder_decoder\": true", "\"is_encoder_decoder\": false", error.Unsupported, "is_encoder_decoder");
    try expectEditRefused("\"hidden_act\": \"silu\",\n    \"attention_bias\": false,\n    \"mlp_bias\": true", "\"hidden_act\": \"gelu\",\n    \"attention_bias\": false,\n    \"mlp_bias\": true", error.Unsupported, "hidden_act");
    try expectEditRefused("\"rope_type\": \"default\",\n      \"rope_theta\": 10000.0\n    },\n    \"convolution_bias\"", "\"rope_type\": \"yarn\",\n      \"rope_theta\": 10000.0\n    },\n    \"convolution_bias\"", error.Unsupported, "yarn");
    try expectEditRefused("\"rope_theta\": 10000.0\n    },\n    \"attention_bias\": false,\n    \"mlp_bias\": false", "\"rope_theta\": 10000.0, \"partial_rotary_factor\": 0.5\n    },\n    \"attention_bias\": false,\n    \"mlp_bias\": false", error.Unsupported, "partial_rotary_factor");
    try expectEditRefused("\"word_boundary_layer\": 24,", "\"word_boundary_layer\": 24, \"hidden_act\": \"relu\",", error.Unsupported, "hidden_act");
}

test "keys no module reads are refused by name, in every section" {
    try expectEditRefused("\"vocab_size\": 16384,\n  \"tie", "\"vocab_size\": 16384, \"quantization_config\": {},\n  \"tie", error.Unsupported, "\"quantization_config\"");
    try expectEditRefused("\"subsampling_act\": \"silu\"", "\"subsampling_act\": \"silu\", \"use_relative_positions\": true", error.Unsupported, "\"use_relative_positions\"");
    try expectEditRefused("\"encoder_hidden_size\": 1280", "\"encoder_hidden_size\": 1280, \"sliding_window\": 128", error.Unsupported, "\"sliding_window\"");
    try expectEditRefused("\"kernel_size\": 5,", "\"kernel_size\": 5, \"num_groups\": 2,", error.Unsupported, "\"num_groups\"");
}

test "malformed geometry is refused, naming the key and the bound" {
    try expectEditRefused("\"num_key_value_heads\": 4", "\"num_key_value_heads\": 3", error.Layout, "key/value heads");
    try expectEditRefused("\"head_dim\": 128", "\"head_dim\": 127", error.Layout, "head_dim");
    try expectEditRefused("\"conv_kernel_size\": 9", "\"conv_kernel_size\": 8", error.Layout, "conv_kernel_size");
    try expectEditRefused("\"subsampling_factor\": 8", "\"subsampling_factor\": 6", error.Layout, "subsampling_factor");
    try expectEditRefused("\"num_mel_bins\": 128", "\"num_mel_bins\": 129", error.Layout, "mel bins");
    try expectEditRefused("\"encoder_hidden_size\": 1280", "\"encoder_hidden_size\": 1024", error.Layout, "encoder_hidden_size");
    try expectEditRefused("\"word_boundary_layer\": 24", "\"word_boundary_layer\": 48", error.Layout, "word_boundary_layer");
    try expectEditRefused("\"kernel_size\": 5", "\"kernel_size\": 4", error.Layout, "kernel_size");
    try expectEditRefused("\"vocab_size\": 16384,\n  \"tie", "\"vocab_size\": 16000,\n  \"tie", error.Layout, "vocab_size");
    try expectEditRefused("\"decoder_start_token_id\": 13764", "\"decoder_start_token_id\": 16384", error.Layout, "decoder_start token id");
    try expectEditRefused("\"num_attention_heads\": 8,\n    \"intermediate_size\": 3840", "\"num_attention_heads\": 7,\n    \"intermediate_size\": 3840", error.Layout, "split over 7 heads");
    try expectEditRefused("\"hidden_size\": 1280", "\"hidden_size\": 0", error.BadConfig, "hidden_size");
    try expectEditRefused("\"hidden_size\": 1280", "\"hidden_size\": 1280.5", error.BadConfig, "hidden_size");
    try expectEditRefused("\"rms_norm_eps\": 2.44140625e-10,\n    \"rope_parameters\": {\n      \"rope_type\": \"default\",\n      \"rope_theta\": 10000.0\n    },\n    \"convolution_bias\"", "\"rms_norm_eps\": -1,\n    \"rope_parameters\": {\n      \"rope_type\": \"default\",\n      \"rope_theta\": 10000.0\n    },\n    \"convolution_bias\"", error.BadConfig, "rms_norm_eps");
    try expectEditRefused("\"word_boundary_dilations\": [", "\"word_boundary_dilations\": [0, ", error.BadConfig, "word_boundary_dilations");
}

test "missing core values are refused by name, not defaulted" {
    try expectEditRefused("\"head_dim\": 128,", "", error.BadConfig, "head_dim is missing");
    try expectEditRefused("\"conv_kernel_size\": 9,", "", error.BadConfig, "conv_kernel_size is missing");
    try expectEditRefused("\"tie_word_embeddings\": true,", "", error.BadConfig, "tie_word_embeddings is missing");
    try expectEditRefused("\"dtype\": \"bfloat16\",", "", error.BadConfig, "dtype is missing");
}
