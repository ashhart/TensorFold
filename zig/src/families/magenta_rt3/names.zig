//! Exact safetensors tensor inventory and shape/dtype validator for google/magenta-realtime-3 (mrt3_base).
const std = @import("std");
const st = @import("core").safetensors;
const cfg = @import("config.zig");

pub const total_expected_tensors: usize = 510;
pub const depthformer_tensor_count: usize = 413;
pub const soundstream_tensor_count: usize = 97;

pub const Summary = struct {
    tensors: usize = 0,
    depthformer_params: u64 = 0,
    soundstream_params: u64 = 0,
};

fn expectTensor(h: *const st.Header, name: []const u8, shape: []const usize) !u64 {
    const e = h.get(name) orelse return error.MissingTensor;
    if (e.dtype != .f32 and e.dtype != .bf16) return error.UnsupportedDType;
    if (e.rank != shape.len) return error.WrongShape;
    var count: u64 = 1;
    for (shape, 0..) |d, i| {
        if (e.shape[i] != d) return error.WrongShape;
        count *= @intCast(d);
    }
    return count;
}

fn checkBlock(h: *const st.Header, buf: []u8, prefix: []const u8, d: usize, ffn: usize, heads: usize, hd: usize, has_sink: bool, has_cross: bool) !struct { n: usize, params: u64 } {
    var n: usize = 0;
    var p: u64 = 0;
    const sa_names = .{
        .{ "self_attention/pre_norm/scale", &[_]usize{d} },
        .{ "self_attention/post_norm/scale", &[_]usize{d} },
        .{ "self_attention/attention/query_projection/kernel", &[_]usize{ d, heads, hd } },
        .{ "self_attention/attention/key_projection/kernel", &[_]usize{ d, heads, hd } },
        .{ "self_attention/attention/value_projection/kernel", &[_]usize{ d, heads, hd } },
        .{ "self_attention/output_projection/kernel", &[_]usize{ d, heads, hd } },
        .{ "ffn/pre_norm/scale", &[_]usize{d} },
        .{ "ffn/post_norm/scale", &[_]usize{d} },
        .{ "ffn/ffn_layer1/kernel", &[_]usize{ d, ffn } },
        .{ "ffn/ffn_layer1/bias", &[_]usize{ffn} },
        .{ "ffn/ffn_layer2/kernel", &[_]usize{ ffn, d } },
        .{ "ffn/ffn_layer2/bias", &[_]usize{d} },
    };
    inline for (sa_names) |spec| {
        const key = std.fmt.bufPrint(buf, "{s}/{s}", .{ prefix, spec[0] }) catch unreachable;
        p += try expectTensor(h, key, spec[1]);
        n += 1;
    }
    if (has_sink) {
        const key = std.fmt.bufPrint(buf, "{s}/self_attention/attention/sink_scalars", .{prefix}) catch unreachable;
        p += try expectTensor(h, key, &.{heads});
        n += 1;
    }
    if (has_cross) {
        const ca_names = .{
            .{ "cross_attention/pre_norm/scale", &[_]usize{d} },
            .{ "cross_attention/post_norm/scale", &[_]usize{d} },
            .{ "cross_attention/attention/query_projection/kernel", &[_]usize{ d, heads, hd } },
            .{ "cross_attention/attention/key_projection/kernel", &[_]usize{ d, heads, hd } },
            .{ "cross_attention/attention/value_projection/kernel", &[_]usize{ d, heads, hd } },
            .{ "cross_attention/output_projection/kernel", &[_]usize{ d, heads, hd } },
            .{ "cross_attention/attention/sink_scalars", &[_]usize{heads} },
        };
        inline for (ca_names) |spec| {
            const key = std.fmt.bufPrint(buf, "{s}/{s}", .{ prefix, spec[0] }) catch unreachable;
            p += try expectTensor(h, key, spec[1]);
            n += 1;
        }
    }
    return .{ .n = n, .params = p };
}

pub const ConvSpec = struct { name: []const u8, shape: []const usize };

/// All 48 SpectroStream encoder tensors inside params/soundstream/encoder/.
pub const ss_encoder_specs = [_]ConvSpec{
    .{ .name = "base_conv_first/conv/kernel", .shape = &.{ 7, 7, 2, 32 } },
    .{ .name = "base_conv_first/conv/bias", .shape = &.{32} },
    .{ .name = "encoder_0/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 32, 32 } },
    .{ .name = "encoder_0/conv2d_3x3/conv/bias", .shape = &.{32} },
    .{ .name = "encoder_0/conv2d_3x4_a/conv/kernel", .shape = &.{ 3, 4, 32, 64 } },
    .{ .name = "encoder_0/conv2d_3x4_a/conv/bias", .shape = &.{64} },
    .{ .name = "encoder_0/shortcut_layer/conv1x1/conv/kernel", .shape = &.{ 1, 1, 32, 64 } },
    .{ .name = "encoder_0/shortcut_layer/conv1x1/conv/bias", .shape = &.{64} },
    .{ .name = "encoder_1/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 64, 64 } },
    .{ .name = "encoder_1/conv2d_3x3/conv/bias", .shape = &.{64} },
    .{ .name = "encoder_1/conv2d_3x4_a/conv/kernel", .shape = &.{ 3, 4, 64, 64 } },
    .{ .name = "encoder_1/conv2d_3x4_a/conv/bias", .shape = &.{64} },
    .{ .name = "encoder_2/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 64, 64 } },
    .{ .name = "encoder_2/conv2d_3x3/conv/bias", .shape = &.{64} },
    .{ .name = "encoder_2/conv2d_3x6_a/conv/kernel", .shape = &.{ 3, 6, 64, 128 } },
    .{ .name = "encoder_2/conv2d_3x6_a/conv/bias", .shape = &.{128} },
    .{ .name = "encoder_2/shortcut_layer/conv1x1/conv/kernel", .shape = &.{ 1, 1, 64, 128 } },
    .{ .name = "encoder_2/shortcut_layer/conv1x1/conv/bias", .shape = &.{128} },
    .{ .name = "encoder_3/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 128, 128 } },
    .{ .name = "encoder_3/conv2d_3x3/conv/bias", .shape = &.{128} },
    .{ .name = "encoder_3/conv2d_3x4_a/conv/kernel", .shape = &.{ 3, 4, 128, 128 } },
    .{ .name = "encoder_3/conv2d_3x4_a/conv/bias", .shape = &.{128} },
    .{ .name = "encoder_4/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 128, 128 } },
    .{ .name = "encoder_4/conv2d_3x3/conv/bias", .shape = &.{128} },
    .{ .name = "encoder_4/conv2d_3x4_a/conv/kernel", .shape = &.{ 3, 4, 128, 128 } },
    .{ .name = "encoder_4/conv2d_3x4_a/conv/bias", .shape = &.{128} },
    .{ .name = "encoder_5/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 128, 128 } },
    .{ .name = "encoder_5/conv2d_3x3/conv/bias", .shape = &.{128} },
    .{ .name = "encoder_5/conv2d_4x4_a/conv/kernel", .shape = &.{ 4, 4, 128, 256 } },
    .{ .name = "encoder_5/conv2d_4x4_a/conv/bias", .shape = &.{256} },
    .{ .name = "encoder_5/shortcut_layer/conv1x1/conv/kernel", .shape = &.{ 1, 1, 128, 256 } },
    .{ .name = "encoder_5/shortcut_layer/conv1x1/conv/bias", .shape = &.{256} },
    .{ .name = "encoder_6/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 512, 512 } },
    .{ .name = "encoder_6/conv2d_3x3/conv/bias", .shape = &.{512} },
    .{ .name = "encoder_6/conv2d_4x3_a/conv/kernel", .shape = &.{ 4, 3, 512, 256 } },
    .{ .name = "encoder_6/conv2d_4x3_a/conv/bias", .shape = &.{256} },
    .{ .name = "encoder_6/shortcut_layer/conv1x1/conv/kernel", .shape = &.{ 1, 1, 512, 256 } },
    .{ .name = "encoder_6/shortcut_layer/conv1x1/conv/bias", .shape = &.{256} },
    .{ .name = "bottleneck/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 256, 256 } },
    .{ .name = "bottleneck/conv2d_3x3/conv/bias", .shape = &.{256} },
    .{ .name = "bottleneck/conv2d_3x3_a/conv/kernel", .shape = &.{ 3, 3, 256, 256 } },
    .{ .name = "bottleneck/conv2d_3x3_a/conv/bias", .shape = &.{256} },
    .{ .name = "output_convs/conv1x1_last/conv/kernel", .shape = &.{ 1, 1, 1280, 256 } },
    .{ .name = "output_convs/conv1x1_last/conv/bias", .shape = &.{256} },
    .{ .name = "output_convs/shortcut_layer/conv1x1_b1/conv/kernel", .shape = &.{ 1, 1, 1280, 1280 } },
    .{ .name = "output_convs/shortcut_layer/conv1x1_b1/conv/bias", .shape = &.{1280} },
    .{ .name = "output_convs/shortcut_layer/conv1x1_b2/conv/kernel", .shape = &.{ 1, 1, 1280, 256 } },
    .{ .name = "output_convs/shortcut_layer/conv1x1_b2/conv/bias", .shape = &.{256} },
};

/// All 48 SpectroStream decoder tensors inside params/soundstream/decoder/.
pub const ss_decoder_specs = [_]ConvSpec{
    .{ .name = "input_layer/conv1x1_first/conv/kernel", .shape = &.{ 1, 1, 256, 2560 } },
    .{ .name = "input_layer/conv1x1_first/conv/bias", .shape = &.{2560} },
    .{ .name = "input_layer/shortcut_layer/conv1x1_b1/conv/kernel", .shape = &.{ 1, 1, 256, 2560 } },
    .{ .name = "input_layer/shortcut_layer/conv1x1_b1/conv/bias", .shape = &.{2560} },
    .{ .name = "input_layer/shortcut_layer/conv1x1_b2/conv/kernel", .shape = &.{ 1, 1, 2560, 2560 } },
    .{ .name = "input_layer/shortcut_layer/conv1x1_b2/conv/bias", .shape = &.{2560} },
    .{ .name = "input_layers_residual_unit/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 512, 512 } },
    .{ .name = "input_layers_residual_unit/conv2d_3x3/conv/bias", .shape = &.{512} },
    .{ .name = "input_layers_residual_unit/conv2d_3x3_a/conv/kernel", .shape = &.{ 3, 3, 512, 512 } },
    .{ .name = "input_layers_residual_unit/conv2d_3x3_a/conv/bias", .shape = &.{512} },
    .{ .name = "decoder_0/conv2dtranspose_4x3/conv/kernel", .shape = &.{ 4, 3, 512, 1024 } },
    .{ .name = "decoder_0/conv2dtranspose_4x3/conv/bias", .shape = &.{1024} },
    .{ .name = "decoder_0/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 1024, 1024 } },
    .{ .name = "decoder_0/conv2d_3x3/conv/bias", .shape = &.{1024} },
    .{ .name = "decoder_0/shortcut_layer/conv1x1/conv/kernel", .shape = &.{ 1, 1, 512, 1024 } },
    .{ .name = "decoder_0/shortcut_layer/conv1x1/conv/bias", .shape = &.{1024} },
    .{ .name = "decoder_1/conv2dtranspose_4x4/conv/kernel", .shape = &.{ 4, 4, 512, 256 } },
    .{ .name = "decoder_1/conv2dtranspose_4x4/conv/bias", .shape = &.{256} },
    .{ .name = "decoder_1/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 256, 256 } },
    .{ .name = "decoder_1/conv2d_3x3/conv/bias", .shape = &.{256} },
    .{ .name = "decoder_1/shortcut_layer/conv1x1/conv/kernel", .shape = &.{ 1, 1, 512, 256 } },
    .{ .name = "decoder_1/shortcut_layer/conv1x1/conv/bias", .shape = &.{256} },
    .{ .name = "decoder_2/conv2dtranspose_3x4/conv/kernel", .shape = &.{ 3, 4, 256, 256 } },
    .{ .name = "decoder_2/conv2dtranspose_3x4/conv/bias", .shape = &.{256} },
    .{ .name = "decoder_2/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 256, 256 } },
    .{ .name = "decoder_2/conv2d_3x3/conv/bias", .shape = &.{256} },
    .{ .name = "decoder_3/conv2dtranspose_3x4/conv/kernel", .shape = &.{ 3, 4, 256, 256 } },
    .{ .name = "decoder_3/conv2dtranspose_3x4/conv/bias", .shape = &.{256} },
    .{ .name = "decoder_3/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 256, 256 } },
    .{ .name = "decoder_3/conv2d_3x3/conv/bias", .shape = &.{256} },
    .{ .name = "decoder_4/conv2dtranspose_3x6/conv/kernel", .shape = &.{ 3, 6, 256, 128 } },
    .{ .name = "decoder_4/conv2dtranspose_3x6/conv/bias", .shape = &.{128} },
    .{ .name = "decoder_4/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 128, 128 } },
    .{ .name = "decoder_4/conv2d_3x3/conv/bias", .shape = &.{128} },
    .{ .name = "decoder_4/shortcut_layer/conv1x1/conv/kernel", .shape = &.{ 1, 1, 256, 128 } },
    .{ .name = "decoder_4/shortcut_layer/conv1x1/conv/bias", .shape = &.{128} },
    .{ .name = "decoder_5/conv2dtranspose_3x4/conv/kernel", .shape = &.{ 3, 4, 128, 128 } },
    .{ .name = "decoder_5/conv2dtranspose_3x4/conv/bias", .shape = &.{128} },
    .{ .name = "decoder_5/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 128, 128 } },
    .{ .name = "decoder_5/conv2d_3x3/conv/bias", .shape = &.{128} },
    .{ .name = "decoder_6/conv2dtranspose_3x4/conv/kernel", .shape = &.{ 3, 4, 128, 64 } },
    .{ .name = "decoder_6/conv2dtranspose_3x4/conv/bias", .shape = &.{64} },
    .{ .name = "decoder_6/conv2d_3x3/conv/kernel", .shape = &.{ 3, 3, 64, 64 } },
    .{ .name = "decoder_6/conv2d_3x3/conv/bias", .shape = &.{64} },
    .{ .name = "decoder_6/shortcut_layer/conv1x1/conv/kernel", .shape = &.{ 1, 1, 128, 64 } },
    .{ .name = "decoder_6/shortcut_layer/conv1x1/conv/bias", .shape = &.{64} },
    .{ .name = "output_layer/base_conv_last/conv/kernel", .shape = &.{ 7, 7, 64, 2 } },
    .{ .name = "output_layer/base_conv_last/conv/bias", .shape = &.{2} },
};

/// Verify every tensor name, shape and dtype in a mrt3_base.safetensors header; refuses missing or extra tensors.
pub fn validateHeader(h: *const st.Header, c: cfg.Config) !Summary {
    try c.validate();
    var out: Summary = .{};
    var buf: [256]u8 = undefined;
    var pbuf: [256]u8 = undefined;

    out.depthformer_params += try expectTensor(h, "params/depthformer/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding", &.{ c.mulan_vocab, c.mulan_dim });
    out.depthformer_params += try expectTensor(h, "params/depthformer/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel", &.{ c.mulan_dim, c.model_dim });
    out.depthformer_params += try expectTensor(h, "params/depthformer/encoder/body/layers_1/branched_regular_embedder/regular_embedder/embedding", &.{ c.regular_vocab, c.model_dim });
    out.depthformer_params += try expectTensor(h, "params/depthformer/encoder/body/encoder_ln/scale", &.{c.model_dim});
    out.depthformer_params += try expectTensor(h, "params/depthformer/encoder/body/encoder_ln/bias", &.{c.model_dim});
    out.tensors += 5;

    for (0..c.encoder_layers) |l| {
        const pref = std.fmt.bufPrint(&pbuf, "params/depthformer/encoder/body/transformer/x_layers_{d}", .{l}) catch unreachable;
        const r = try checkBlock(h, &buf, pref, c.model_dim, c.ffn_dim, c.num_heads, c.head_dim, true, false);
        out.tensors += r.n;
        out.depthformer_params += r.params;
    }

    out.depthformer_params += try expectTensor(h, "params/depthformer/decoder/decoder_embedding/embedding/embedding", &.{ c.decoderVocab(), c.model_dim });
    out.tensors += 1;
    for (0..c.temporal_layers) |l| {
        const pref = std.fmt.bufPrint(&pbuf, "params/depthformer/decoder/temporal_body/transformer/x_layers_{d}", .{l}) catch unreachable;
        const r = try checkBlock(h, &buf, pref, c.model_dim, c.ffn_dim, c.num_heads, c.head_dim, true, true);
        out.tensors += r.n;
        out.depthformer_params += r.params;
    }

    out.depthformer_params += try expectTensor(h, "params/depthformer/decoder/depth_body/depth_input_adapter/kernel", &.{ c.model_dim, c.depth_dim });
    out.depthformer_params += try expectTensor(h, "params/depthformer/decoder/depth_body/final_ln/scale", &.{c.depth_dim});
    out.depthformer_params += try expectTensor(h, "params/depthformer/decoder/depth_body/final_ln/bias", &.{c.depth_dim});
    out.depthformer_params += try expectTensor(h, "params/depthformer/decoder/depth_body/to_logits/kernel", &.{ c.depth_dim, c.decoderVocab() });
    out.depthformer_params += try expectTensor(h, "params/depthformer/decoder/depth_body/to_logits/bias", &.{c.decoderVocab()});
    out.tensors += 5;
    for (0..c.depth_layers) |l| {
        const pref = std.fmt.bufPrint(&pbuf, "params/depthformer/decoder/depth_body/transformer/x_layers_{d}", .{l}) catch unreachable;
        const r = try checkBlock(h, &buf, pref, c.depth_dim, c.depth_ffn_dim, c.depth_heads, c.depth_head_dim, false, false);
        out.tensors += r.n;
        out.depthformer_params += r.params;
    }

    for (ss_encoder_specs) |spec| {
        const key = std.fmt.bufPrint(&buf, "params/soundstream/encoder/{s}", .{spec.name}) catch unreachable;
        out.soundstream_params += try expectTensor(h, key, spec.shape);
        out.tensors += 1;
    }
    for (ss_decoder_specs) |spec| {
        const key = std.fmt.bufPrint(&buf, "params/soundstream/decoder/{s}", .{spec.name}) catch unreachable;
        out.soundstream_params += try expectTensor(h, key, spec.shape);
        out.tensors += 1;
    }
    out.soundstream_params += try expectTensor(h, "params/soundstream/quantizer/embedding", &.{ cfg.num_quantizer_levels, cfg.codebook_size, cfg.quantizer_dim });
    out.tensors += 1;

    if (out.tensors != h.count()) return error.UnexpectedExtraTensor;
    return out;
}

test "validateHeader accepts real google/magenta-realtime-3 mrt3_base.safetensors header and refuses mutations" {
    const t = std.testing;
    const raw = @embedFile("fixtures/mrt3_base.safetensors.header.json");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var h = try st.parseHeader(arena.allocator(), raw, 9_500_000_000);
    const sum = try validateHeader(&h, cfg.Config.base);
    try t.expectEqual(total_expected_tensors, sum.tensors);
    try t.expectEqual(@as(u64, 2_306_516_694), sum.depthformer_params);
    try t.expectEqual(@as(u64, 61_713_666), sum.soundstream_params);
    try t.expectEqual(@as(u64, 2_368_230_360), sum.depthformer_params + sum.soundstream_params);

    // Mutate one tensor's shape and confirm explicit refusal.
    const ptr = h.getPtr("params/depthformer/decoder/depth_body/to_logits/kernel").?;
    const orig = ptr.shape[1];
    ptr.shape[1] = orig - 1;
    try t.expectError(error.WrongShape, validateHeader(&h, cfg.Config.base));
    ptr.shape[1] = orig;

    // Remove one tensor and confirm explicit refusal.
    _ = h.swapRemove("params/soundstream/quantizer/embedding");
    try t.expectError(error.MissingTensor, validateHeader(&h, cfg.Config.base));
}
