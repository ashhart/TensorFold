//! weights.zig's tests: RoPE inverse frequencies with optional rope_freqs scales.
const weights = @import("weights.zig");
const std = @import("std");
const ModelConfig = weights.ModelConfig;
const isQuantizedGgmlType = weights.isQuantizedGgmlType;
const ModelWeights = weights.ModelWeights;
const computeRopeInvFreqs = weights.computeRopeInvFreqs;

test "isQuantizedGgmlType classifies ggml quant and float types" {
    try std.testing.expect(isQuantizedGgmlType(.q4_0));
    try std.testing.expect(isQuantizedGgmlType(.q4_1));
    try std.testing.expect(isQuantizedGgmlType(.q5_0));
    try std.testing.expect(isQuantizedGgmlType(.q5_1));
    try std.testing.expect(isQuantizedGgmlType(.q8_0));
    try std.testing.expect(isQuantizedGgmlType(.q4_k));
    try std.testing.expect(isQuantizedGgmlType(.q5_k));
    try std.testing.expect(isQuantizedGgmlType(.q6_k));

    try std.testing.expect(!isQuantizedGgmlType(.f32));
    try std.testing.expect(!isQuantizedGgmlType(.f16));
    try std.testing.expect(!isQuantizedGgmlType(.bf16));
    try std.testing.expect(!isQuantizedGgmlType(@fromBackingInt(999)));
}

test "computeRopeInvFreqs applies optional rope_freqs scale factors" {
    const c = ModelConfig{
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_layers = 32,
        .vocab_size = 128256,
        .num_heads = 32,
        .num_kv_heads = 8,
        .head_dim = 128,
        .rms_eps = 1e-5,
        .rope_dims = 128,
        .rope_theta = 500_000.0,
    };

    var base: [64]f32 = undefined;
    computeRopeInvFreqs(c, null, &base);
    try std.testing.expectApproxEqRel(@as(f32, 1.0), base[0], 1e-6);

    var scales: [64]f32 = @splat(1.0);
    scales[1] = 2.0;
    scales[10] = 8.0;
    scales[20] = 32.0;
    scales[30] = 0.0;
    scales[31] = -4.0;

    var scaled: [64]f32 = undefined;
    computeRopeInvFreqs(c, &scales, &scaled);

    try std.testing.expectApproxEqRel(base[0], scaled[0], 1e-6);
    try std.testing.expectApproxEqRel(base[1] / 2.0, scaled[1], 1e-6);
    try std.testing.expectApproxEqRel(base[10] / 8.0, scaled[10], 1e-6);
    try std.testing.expectApproxEqRel(base[20] / 32.0, scaled[20], 1e-6);
    try std.testing.expectEqual(base[30], scaled[30]);
    try std.testing.expectEqual(base[31], scaled[31]);

    const partial = [_]f32{ 4.0, 8.0 };
    var partial_out: [64]f32 = undefined;
    computeRopeInvFreqs(c, &partial, &partial_out);
    try std.testing.expectApproxEqRel(base[0] / 4.0, partial_out[0], 1e-6);
    try std.testing.expectApproxEqRel(base[1] / 8.0, partial_out[1], 1e-6);
    try std.testing.expectEqual(base[2], partial_out[2]);

    _ = &ModelWeights.load;
    _ = &ModelWeights.loadEx;
    _ = &ModelWeights.loadFromGguf;
}

test "quant weight loaders refuse malformed scale shapes" {
    const st = @import("safetensors.zig");
    var arena: weights.WeightArena = undefined;
    var pctx: weights.PackContext = undefined;
    pctx.allow_pack = false;

    const w8 = @as([8]u8, @splat(0));
    const w_t = st.Tensor{ .bytes = &w8, .dtype = .u32, .shape = .{ 4, 0, 0, 0, 0, 0 }, .rank = 1 };

    // A scale tensor with no dimensions makes `shape[rank - 1]` underflow.
    const rank0 = st.Tensor{ .bytes = &w8, .dtype = .bf16, .shape = @splat(0), .rank = 0 };
    try std.testing.expectError(error.ShapeMismatch, weights.loadEmbed(&arena, w_t, rank0, rank0, 4, 4));
    try std.testing.expectError(error.ShapeMismatch, weights.loadLinearFromTensors(&arena, &pctx, "", w_t, rank0, rank0, 4, 4));

    // A zero last dim divides hidden/k by zero groups.
    const groups0 = st.Tensor{ .bytes = &w8, .dtype = .bf16, .shape = .{ 0, 0, 0, 0, 0, 0 }, .rank = 1 };
    try std.testing.expectError(error.ShapeMismatch, weights.loadEmbed(&arena, w_t, groups0, groups0, 4, 4));
    try std.testing.expectError(error.ShapeMismatch, weights.loadLinearFromTensors(&arena, &pctx, "", w_t, groups0, groups0, 4, 4));

    // More groups than the row width leave gs = 0 and divide by it later.
    const groups_big = st.Tensor{ .bytes = &w8, .dtype = .bf16, .shape = .{ 9, 0, 0, 0, 0, 0 }, .rank = 1 };
    try std.testing.expectError(error.ShapeMismatch, weights.loadEmbed(&arena, w_t, groups_big, groups_big, 4, 4));
    try std.testing.expectError(error.ShapeMismatch, weights.loadLinearFromTensors(&arena, &pctx, "", w_t, groups_big, groups_big, 4, 4));

    // A valid one-group shape but an empty weight leaves bits = 0.
    const groups1 = st.Tensor{ .bytes = &w8, .dtype = .bf16, .shape = .{ 4, 1, 0, 0, 0, 0 }, .rank = 2 };
    const w_empty = st.Tensor{ .bytes = &[0]u8{}, .dtype = .u32, .shape = @splat(0), .rank = 0 };
    try std.testing.expectError(error.ShapeMismatch, weights.loadEmbed(&arena, w_empty, groups1, groups1, 4, 4));
    try std.testing.expectError(error.ShapeMismatch, weights.loadLinearFromTensors(&arena, &pctx, "", w_empty, groups1, groups1, 4, 4));
}
