const std = @import("std");
const cp = @import("core").checkpoint_metal;
const weights = @import("gpu_weights.zig");
const native = @import("gpu_native.zig");
const repacked = weights.repacked;
const Tensor = weights.Tensor;

test "repacked names the modules the graph reads only through owned copies" {
    try std.testing.expect(repacked("language_model.model.layers.3.mlp.gate_proj.weight", 2));
    try std.testing.expect(repacked("model.layers.3.self_attn.o_proj.scales", 2));
    try std.testing.expect(repacked("language_model.model.layers.0.linear_attn.out_proj.biases", 2));
    try std.testing.expect(repacked("language_model.lm_head.weight", 2));
    try std.testing.expect(repacked("lm_head.scales", 2));
    try std.testing.expect(!repacked("language_model.model.embed_tokens.weight", 2));
    try std.testing.expect(!repacked("language_model.model.layers.0.linear_attn.conv1d.weight", 2));
    try std.testing.expect(!repacked("language_model.model.layers.3.self_attn.q_norm.weight", 2));
    try std.testing.expect(!repacked("language_model.model.norm.weight", 2));
    try std.testing.expect(!repacked("language_model.model.layers.0.linear_attn.A_log", 2));
}

test "A_log loads in bf16 or in f32, as mlx-vlm conversions store it, and refuses other dtypes and shapes" {
    var t: Tensor = .{ .buffer = undefined, .offset = 0, .bytes = 32 * 4, .dtype = .f32, .rank = 1 };
    t.shape[0] = 32;
    try std.testing.expectEqual(cp.DType.f32, (try native.decayLog(t, &.{32})).dtype);
    t.dtype = .bf16;
    t.bytes = 32 * 2;
    try std.testing.expectEqual(cp.DType.bf16, (try native.decayLog(t, &.{32})).dtype);
    t.dtype = .f16;
    try std.testing.expectError(error.BadNativeTensor, native.decayLog(t, &.{32}));
    t.dtype = .f32;
    t.bytes = 32 * 4;
    try std.testing.expectError(error.BadNativeTensor, native.decayLog(t, &.{48}));
}

test "a stage's uniform MLP check reads only its own layers" {
    const four: @import("projection.zig").Linear = .{ .words = undefined, .pairs = undefined, .n = 64, .k = 64, .tile = 1, .slices = 1 };
    var eight = four;
    eight.bits = 8;
    var layers = [_]weights.Layer{ weights.unowned(.linear), weights.unowned(.attention) };
    layers[0].gu = four;
    layers[0].down = four;
    layers[1].gu = eight;
    layers[1].down = eight;
    var w: weights.Weights = .{ .allocator = std.testing.allocator, .layers = &layers, .embed = undefined, .norm = undefined, .head = undefined, .stage = .{ 0, 1 } };
    try std.testing.expectEqual(@as(usize, 1), w.mine().len);
    try std.testing.expect(w.uniformMlp());
    w.stage = null;
    try std.testing.expect(!w.uniformMlp());
}
