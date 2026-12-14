//! Admission tests: the published JSON, NeMo YAML, tiny configs and named refusals.
const std = @import("std");
const cfg = @import("config.zig");
const fixture = @import("fixture.zig");
const t = std.testing;

const published =
    \\{
    \\  "architectures": ["ParakeetForTDT"],
    \\  "blank_token_id": 8192,
    \\  "decoder_hidden_size": 640,
    \\  "dtype": "float32",
    \\  "durations": [0, 1, 2, 3, 4],
    \\  "encoder_config": {
    \\    "conv_kernel_size": 9, "hidden_size": 1024, "intermediate_size": 4096,
    \\    "max_position_embeddings": 5000, "num_attention_heads": 8,
    \\    "num_hidden_layers": 24, "num_mel_bins": 128,
    \\    "subsampling_conv_channels": 256, "subsampling_factor": 8
    \\  },
    \\  "max_symbols_per_step": 10,
    \\  "model_type": "parakeet_tdt",
    \\  "num_decoder_layers": 2,
    \\  "vocab_size": 8193
    \\}
;

fn expectReplaceError(expected: anyerror, from: []const u8, to: []const u8) !void {
    const text = try std.mem.replaceOwned(u8, t.allocator, published, from, to);
    defer t.allocator.free(text);
    try t.expectError(expected, cfg.Config.parse(t.allocator, text));
}

test "config: the published checkpoint is admitted as fp32" {
    const c = try cfg.Config.parse(t.allocator, published);
    try t.expectEqual(@as(usize, 1024), c.encoder.d);
    try t.expectEqual(@as(usize, 24), c.encoder.layers);
    try t.expectEqual(@as(usize, 4096), c.encoder.ffn);
    try t.expectEqual(@as(usize, 8192), c.blank);
    try t.expectEqual(@as(usize, 10), c.max_symbols);
    try t.expectEqualSlices(usize, &.{ 0, 1, 2, 3, 4 }, c.durations.slice());
    try t.expectEqual(@as(usize, 16), c.encoder.subsampledMels());
}

test "config: bf16, f16 and quantised dtypes are refused by name" {
    for ([_][]const u8{ "bfloat16", "bf16", "float16", "q8_0", "int8" }) |name| {
        var buf: [32]u8 = undefined;
        const quoted = try std.fmt.bufPrint(&buf, "\"{s}\"", .{name});
        try expectReplaceError(error.UnsupportedWeightDType, "\"float32\"", quoted);
    }
}

test "config: missing blank, zero-only durations and bad geometry are refused" {
    try expectReplaceError(error.BadConfig, "\"blank_token_id\": 8192,", "");
    try expectReplaceError(error.BadDurations, "[0, 1, 2, 3, 4]", "[0, 0, 0]");
    try expectReplaceError(error.BadDurations, "[0, 1, 2, 3, 4]", "[0, -1, 4]");
    try expectReplaceError(error.UnsupportedGeometry, "\"hidden_size\": 1024", "\"hidden_size\": 1000");
    try expectReplaceError(error.BadConfig, "\"max_symbols_per_step\": 10", "\"max_symbols_per_step\": 0");
    try expectReplaceError(error.UnsupportedWeightDType, "\"dtype\": \"float32\",", "\"torch_dtype\": \"bfloat16\",");
    try expectReplaceError(error.UnsupportedWeightDType, "\"dtype\": \"float32\",", "\"quantization_config\": {}, \"dtype\": \"float32\",");
    try expectReplaceError(error.UnsupportedGeometry, "\"vocab_size\": 8193", "\"vocab_size\": 1000001");
    const huge = try std.mem.replaceOwned(u8, t.allocator, published, "\"hidden_size\": 1024", "\"hidden_size\": 4611686018427387904");
    defer t.allocator.free(huge);
    const no_ffn = try std.mem.replaceOwned(u8, t.allocator, huge, "\"intermediate_size\": 4096,", "");
    defer t.allocator.free(no_ffn);
    try t.expect(!std.mem.eql(u8, huge, no_ffn));
    try t.expectError(error.Overflow, cfg.Config.parse(t.allocator, no_ffn));
}

test "config: a realistic NeMo model_config.yaml with comments and inline lists" {
    const yaml =
        \\model:
        \\  precision: 32  # the checkpoint is fp32
        \\  encoder:
        \\    d_model: 8
        \\    n_layers: 2
        \\    n_heads: 2
        \\    ff_expansion_factor: 4
        \\    conv_kernel_size: 3
        \\    subsampling_conv_channels: 4
        \\    subsampling_factor: 8
        \\    feat_in: 128
        \\    pos_emb_max_len: 5000
        \\  decoder:
        \\    prednet:
        \\      pred_hidden: 8
        \\      pred_rnn_layers: 2
        \\      blank_as_pad: true
        \\  joint:
        \\    jointnet:
        \\      joint_hidden: 8
        \\    num_classes: 8192  # blank is index 8192
        \\  model_defaults:
        \\    tdt_durations: [0, 1, 2, 3, 4]  # inline
        \\
    ;
    const c = try cfg.Config.parse(t.allocator, yaml);
    try t.expectEqual(@as(usize, 8193), c.vocab);
    try t.expectEqual(@as(usize, 8192), c.blank);
    try t.expectEqual(@as(usize, 5), c.durations.len);
    try t.expectEqual(@as(usize, 2), c.decoder_layers);
    try t.expectEqual(@as(usize, 5000), c.encoder.max_positions);
    try t.expect(c.blank_as_pad);
}

test "config: a NeMo YAML without the model wrapper parses too" {
    const yaml =
        \\encoder:
        \\  d_model: 8
        \\  n_layers: 2
        \\  n_heads: 2
        \\  ff_expansion_factor: 4
        \\  conv_kernel_size: 3
        \\  subsampling_conv_channels: 4
        \\  subsampling_factor: 8
        \\  feat_in: 128
        \\  max_position_embeddings: 64
        \\decoder:
        \\  prednet:
        \\    pred_hidden: 8
        \\    num_layers: 2
        \\joint:
        \\  jointnet:
        \\    joint_hidden: 8
        \\  num_classes: 8
        \\decoding:
        \\  durations: [0, 1, 2, 3]
        \\
    ;
    const c = try cfg.Config.parse(t.allocator, yaml);
    try t.expectEqual(@as(usize, 9), c.vocab);
    try t.expectEqual(@as(usize, 8), c.blank);
    try t.expectEqual(@as(usize, 4), c.durations.len);
}

const labelled =
    \\model:
    \\  encoder:
    \\    d_model: 8
    \\    n_layers: 2
    \\    n_heads: 2
    \\    ff_expansion_factor: 4
    \\    conv_kernel_size: 3
    \\    subsampling_conv_channels: 4
    \\    subsampling_factor: 8
    \\    feat_in: 128
    \\    pos_emb_max_len: 64
    \\  decoder:
    \\    prednet:
    \\      pred_hidden: 8
    \\      pred_rnn_layers: 2
    \\  joint:
    \\    jointnet:
    \\      joint_hidden: 8
    \\    num_classes: 3
    \\  labels:
    \\    - a
    \\    - b
    \\    - c
    \\  model_defaults:
    \\    tdt_durations: [0, 1, 2]
    \\
;

test "config: NeMo labels are non-blank even when num_classes equals their count" {
    const c = try cfg.Config.parse(t.allocator, labelled);
    try t.expectEqual(@as(usize, 4), c.vocab);
    try t.expectEqual(@as(usize, 3), c.blank);
}

test "config: NeMo labels without num_classes still get a blank index" {
    const text = try std.mem.replaceOwned(u8, t.allocator, labelled, "    num_classes: 3\n", "");
    defer t.allocator.free(text);
    try t.expect(!std.mem.eql(u8, labelled, text));
    const c = try cfg.Config.parse(t.allocator, text);
    try t.expectEqual(@as(usize, 4), c.vocab);
    try t.expectEqual(@as(usize, 3), c.blank);
}

test "config: non-scalar and non-f32 YAML precision are refused" {
    const yaml =
        \\model:
        \\  precision: 32
        \\  encoder:
        \\    d_model: 8
        \\    n_layers: 2
        \\    n_heads: 2
        \\    ff_expansion_factor: 4
        \\    conv_kernel_size: 3
        \\    subsampling_conv_channels: 4
        \\    subsampling_factor: 8
        \\    feat_in: 128
        \\    pos_emb_max_len: 64
        \\  decoder:
        \\    prednet:
        \\      pred_hidden: 8
        \\      pred_rnn_layers: 2
        \\  joint:
        \\    jointnet:
        \\      joint_hidden: 8
        \\    num_classes: 3
        \\  model_defaults:
        \\    tdt_durations: [0, 1, 2]
        \\
    ;
    for ([_][]const u8{ "bf16", "16", "fp16", "mixed", "[32]", "{a: 1}" }) |bad| {
        var buf: [32]u8 = undefined;
        const repl = try std.fmt.bufPrint(&buf, "precision: {s}", .{bad});
        const text = try std.mem.replaceOwned(u8, t.allocator, yaml, "precision: 32", repl);
        defer t.allocator.free(text);
        try t.expectError(error.UnsupportedWeightDType, cfg.Config.parse(t.allocator, text));
    }
}

test "config: a NeMo model_config.yaml admits the same geometry" {
    const yaml =
        \\model:
        \\  precision: 32
        \\  encoder:
        \\    d_model: 8
        \\    n_layers: 2
        \\    n_heads: 2
        \\    ff_expansion_factor: 4
        \\    conv_kernel_size: 3
        \\    subsampling_conv_channels: 4
        \\    subsampling_factor: 8
        \\    feat_in: 128
        \\    max_position_embeddings: 64
        \\  decoder:
        \\    prednet:
        \\      pred_hidden: 8
        \\      num_layers: 2
        \\  joint:
        \\    jointnet:
        \\      joint_hidden: 8
        \\    num_classes: 8
        \\  loss:
        \\    durations:
        \\      - 0
        \\      - 1
        \\      - 2
        \\      - 3
        \\
    ;
    const c = try cfg.Config.parse(t.allocator, yaml);
    try t.expectEqual(fixture.tinyConfig().encoder.d, c.encoder.d);
    try t.expectEqual(@as(usize, 9), c.vocab);
    try t.expectEqual(@as(usize, 8), c.blank);
    try t.expectEqual(@as(usize, 4), c.durations.len);
}

test "config: a structured tiny config validates and refuses zero-only durations" {
    const c = fixture.tinyConfig();
    try c.validate();
    var bad = c;
    bad.durations = cfg.Durations.init(&.{ 0, 0, 0 }) catch unreachable;
    try t.expectError(error.BadDurations, bad.validate());
}
