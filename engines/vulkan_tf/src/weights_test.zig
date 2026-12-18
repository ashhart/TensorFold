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

test "weight loaders refuse tensors whose shape disagrees with the model config" {
    const st = @import("safetensors.zig");
    var arena: weights.WeightArena = undefined;
    var pctx: weights.PackContext = undefined;
    pctx.allow_pack = false;

    const w8 = @as([8]u8, @splat(0));
    // A dense f16 [1,4] tensor where the model expects [4,4].
    const wrong_n = st.Tensor{ .bytes = &w8, .dtype = .f16, .shape = .{ 1, 4, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.ShapeMismatch, weights.loadEmbed(&arena, wrong_n, null, null, 4, 4));
    try std.testing.expectError(error.ShapeMismatch, weights.loadLinearFromTensors(&arena, &pctx, "", wrong_n, null, null, 4, 4));

    // Leading dim matches but the element count does not fill [n,k].
    const short_k = st.Tensor{ .bytes = &w8, .dtype = .f16, .shape = .{ 4, 2, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.ShapeMismatch, weights.loadEmbed(&arena, short_k, null, null, 4, 4));
    try std.testing.expectError(error.ShapeMismatch, weights.loadLinearFromTensors(&arena, &pctx, "", short_k, null, null, 4, 4));
}

test "assembleMlaKvBFromMlx refuses malformed scale and weight shapes" {
    const mla = @import("weights_mla.zig");
    const st = @import("safetensors.zig");
    const a = std.testing.allocator;

    var arena: weights.WeightArena = .{ .a = a, .ctx = undefined, .slab_cap = 0 };
    const c = std.mem.zeroInit(ModelConfig, .{
        .num_heads = 2,
        .kv_lora_rank = 4,
        .qk_nope_head_dim = 8,
        .v_head_dim = 8,
    });

    const eq_bytes = try a.alloc(u8, 2 * 4 * 8 * 4);
    defer a.free(eq_bytes);
    const uo_bytes = try a.alloc(u8, 2 * 8 * 4 * 4);
    defer a.free(uo_bytes);
    const short_eq = try a.alloc(u8, 8);
    defer a.free(short_eq);

    const Case = struct {
        eq_s_shape: [6]usize,
        eq_s_rank: usize,
        eq_b_shape: [6]usize,
        eq_b_rank: usize,
        eq_w_bytes: []const u8,
    };
    const cases = [_]Case{
        .{ .eq_s_shape = @splat(0), .eq_s_rank = 0, .eq_b_shape = .{16} ++ @as([5]usize, @splat(0)), .eq_b_rank = 1, .eq_w_bytes = eq_bytes },
        .{ .eq_s_shape = .{0} ++ @as([5]usize, @splat(0)), .eq_s_rank = 1, .eq_b_shape = .{16} ++ @as([5]usize, @splat(0)), .eq_b_rank = 1, .eq_w_bytes = eq_bytes },
        .{ .eq_s_shape = .{4} ++ @as([5]usize, @splat(0)), .eq_s_rank = 1, .eq_b_shape = .{4} ++ @as([5]usize, @splat(0)), .eq_b_rank = 1, .eq_w_bytes = short_eq },
        .{ .eq_s_shape = .{3} ++ @as([5]usize, @splat(0)), .eq_s_rank = 1, .eq_b_shape = .{3} ++ @as([5]usize, @splat(0)), .eq_b_rank = 1, .eq_w_bytes = eq_bytes },
    };

    for (cases) |tc| {
        var ckpt: st.Checkpoint = .{ .a = a };
        defer ckpt.tensors.deinit(a);
        const eq_w: st.Tensor = .{ .bytes = tc.eq_w_bytes, .dtype = .u32, .shape = .{ 2, 4, 8 } ++ @as([3]usize, @splat(0)), .rank = 3 };
        const eq_s: st.Tensor = .{ .bytes = tc.eq_w_bytes, .dtype = .bf16, .shape = tc.eq_s_shape, .rank = tc.eq_s_rank };
        const eq_b: st.Tensor = .{ .bytes = tc.eq_w_bytes, .dtype = .bf16, .shape = tc.eq_b_shape, .rank = tc.eq_b_rank };
        const uo_w: st.Tensor = .{ .bytes = uo_bytes, .dtype = .bf16, .shape = .{ 2, 8, 4 } ++ @as([3]usize, @splat(0)), .rank = 3 };
        const k1 = try std.fmt.allocPrint(a, "layers.0.self_attn.embed_q.weight", .{});
        const k2 = try std.fmt.allocPrint(a, "layers.0.self_attn.embed_q.scales", .{});
        const k3 = try std.fmt.allocPrint(a, "layers.0.self_attn.embed_q.biases", .{});
        const k4 = try std.fmt.allocPrint(a, "layers.0.self_attn.unembed_out.weight", .{});
        defer a.free(k1);
        defer a.free(k2);
        defer a.free(k3);
        defer a.free(k4);
        try ckpt.tensors.put(a, k1, eq_w);
        try ckpt.tensors.put(a, k2, eq_s);
        try ckpt.tensors.put(a, k3, eq_b);
        try ckpt.tensors.put(a, k4, uo_w);
        try std.testing.expectError(error.ShapeMismatch, mla.assembleMlaKvBFromMlx(&arena, &ckpt, "", 0, c));
    }

    // Refuse a non-divisible group count before the truncated group size is used.
    {
        var ckpt: st.Checkpoint = .{ .a = a };
        defer ckpt.tensors.deinit(a);
        const eq_w: st.Tensor = .{ .bytes = eq_bytes, .dtype = .u32, .shape = .{ 2, 4, 8 } ++ @as([3]usize, @splat(0)), .rank = 3 };
        const eq_s: st.Tensor = .{ .bytes = eq_bytes, .dtype = .bf16, .shape = .{ 2, 4, 3 } ++ @as([3]usize, @splat(0)), .rank = 3 };
        const eq_b: st.Tensor = .{ .bytes = eq_bytes, .dtype = .bf16, .shape = .{ 2, 4, 3 } ++ @as([3]usize, @splat(0)), .rank = 3 };
        const uo_w: st.Tensor = .{ .bytes = uo_bytes, .dtype = .bf16, .shape = .{ 2, 8, 4 } ++ @as([3]usize, @splat(0)), .rank = 3 };
        const k1 = try std.fmt.allocPrint(a, "layers.0.self_attn.embed_q.weight", .{});
        const k2 = try std.fmt.allocPrint(a, "layers.0.self_attn.embed_q.scales", .{});
        const k3 = try std.fmt.allocPrint(a, "layers.0.self_attn.embed_q.biases", .{});
        const k4 = try std.fmt.allocPrint(a, "layers.0.self_attn.unembed_out.weight", .{});
        defer a.free(k1);
        defer a.free(k2);
        defer a.free(k3);
        defer a.free(k4);
        try ckpt.tensors.put(a, k1, eq_w);
        try ckpt.tensors.put(a, k2, eq_s);
        try ckpt.tensors.put(a, k3, eq_b);
        try ckpt.tensors.put(a, k4, uo_w);
        try std.testing.expectError(error.ShapeMismatch, mla.assembleMlaKvBFromMlx(&arena, &ckpt, "", 0, c));
    }

    // Dense fallback: weight tensor shorter than H * kv_lora * qk_nope elements.
    var ckpt: st.Checkpoint = .{ .a = a };
    defer ckpt.tensors.deinit(a);
    const eq_w: st.Tensor = .{ .bytes = short_eq, .dtype = .bf16, .shape = .{4} ++ @as([5]usize, @splat(0)), .rank = 1 };
    const uo_w: st.Tensor = .{ .bytes = uo_bytes, .dtype = .bf16, .shape = .{ 2, 8, 4 } ++ @as([3]usize, @splat(0)), .rank = 3 };
    const k1 = try std.fmt.allocPrint(a, "layers.0.self_attn.embed_q.weight", .{});
    const k4 = try std.fmt.allocPrint(a, "layers.0.self_attn.unembed_out.weight", .{});
    defer a.free(k1);
    defer a.free(k4);
    try ckpt.tensors.put(a, k1, eq_w);
    try ckpt.tensors.put(a, k4, uo_w);
    try std.testing.expectError(error.ShapeMismatch, mla.assembleMlaKvBFromMlx(&arena, &ckpt, "", 0, c));
}

test {
    _ = @import("weights_mla_test.zig");
}

test "shouldImportZeroCopyShards skips Intel UMA unless force_zero_copy" {
    const gpu = @import("gpu.zig");
    const weights_load = @import("weights_load.zig");
    const intel_uma = gpu.DeviceCaps{
        .vendor_id = 0x8086,
        .is_uma = true,
        .has_ext_host_mem = true,
    };
    const amd_uma = gpu.DeviceCaps{
        .vendor_id = gpu.amd_vendor_id,
        .is_uma = true,
        .has_ext_host_mem = true,
    };
    const discrete_amd = gpu.DeviceCaps{
        .vendor_id = gpu.amd_vendor_id,
        .is_uma = false,
        .has_ext_host_mem = true,
    };
    const no_host_mem = gpu.DeviceCaps{
        .vendor_id = gpu.amd_vendor_id,
        .is_uma = true,
        .has_ext_host_mem = false,
    };

    try std.testing.expect(!weights_load.shouldImportZeroCopyShards(false, intel_uma));
    try std.testing.expect(weights_load.shouldImportZeroCopyShards(true, intel_uma));
    try std.testing.expect(weights_load.shouldImportZeroCopyShards(false, amd_uma));
    try std.testing.expect(weights_load.shouldImportZeroCopyShards(true, amd_uma));
    try std.testing.expect(!weights_load.shouldImportZeroCopyShards(false, discrete_amd));
    try std.testing.expect(!weights_load.shouldImportZeroCopyShards(false, no_host_mem));
}
