//! Pre-allocation budget checks for small per-layer buffers loaded by weights_load.zig.
const std = @import("std");
const config = @import("config.zig");
const st = @import("safetensors.zig");
const weights = @import("weights.zig");
const ModelConfig = config.ModelConfig;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;

/// Refuses tensors copied raw or without room into the small buffer, before anything is allocated or copied.
pub fn checkSmallSources(ckpt: *const st.Checkpoint, c: ModelConfig, prefix: []const u8) !void {
    var nb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        if (getLayerOpt(ckpt, &nb, prefix, li, "layer_scalar")) |ls| {
            if (!c.is_gemma4 or ls.elemCount() * 2 > 64) return error.InvalidCheckpoint;
        }
        if (c.layer_kinds[li] == .linear) {
            try requireBf16(ckpt, prefix, li, "linear_attn.conv1d.weight", c.gdnQkvDim() * c.conv_kernel);
            try requireBf16(ckpt, prefix, li, "linear_attn.dt_bias", c.gdn_v_heads);
            try requireBf16(ckpt, prefix, li, "linear_attn.norm.weight", c.gdn_v_dim);
            if ((try getLayer(ckpt, &nb, prefix, li, "linear_attn.A_log")).elemCount() != c.gdn_v_heads) return error.InvalidCheckpoint;
        } else if (c.layer_kinds[li] != .short_conv and !c.use_mla and c.has_qkv_bias) {
            try requireBf16(ckpt, prefix, li, "self_attn.q_proj.bias", c.layerQProjOut(li));
            try requireBf16(ckpt, prefix, li, "self_attn.k_proj.bias", c.layerKvProjOut(li));
            try requireBf16(ckpt, prefix, li, "self_attn.v_proj.bias", c.layerKvProjOut(li));
        }
        const conv = c.layer_kinds[li] == .short_conv and !c.conv_bias;
        const mla = c.layer_kinds[li] != .linear and c.layer_kinds[li] != .short_conv and c.use_mla and !c.has_qkv_bias;
        const unbudgeted: []const []const u8 = if (conv) &.{ "conv.in_proj.bias", "conv.conv.bias", "conv.out_proj.bias" } else if (mla) &.{ "self_attn.q_a_proj.bias", "self_attn.kv_a_proj_with_mqa.bias" } else &.{};
        for (unbudgeted) |sfx| if (getLayerOpt(ckpt, &nb, prefix, li, sfx) != null) return error.InvalidCheckpoint;
    }
}

fn requireBf16(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, suffix: []const u8, n: usize) !void {
    var nb: [160]u8 = undefined;
    const t = try getLayer(ckpt, &nb, prefix, li, suffix);
    if (t.dtype != .bf16 or t.bytes.len != std.math.mul(usize, n, 2) catch return error.InvalidCheckpoint) return error.InvalidCheckpoint;
}

test "weights_load refuses small-buffer tensors past their budget" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var c: ModelConfig = .{ .hidden_size = 4, .intermediate_size = 8, .num_layers = 1, .vocab_size = 2, .num_heads = 2, .num_kv_heads = 1, .head_dim = 2, .rms_eps = 1e-6, .rope_dims = 2, .rope_theta = 1e4, .bits = 8, .attn_output_gate = false, .has_qk_norm = false, .has_qkv_bias = true };
    c.layer_kinds[0] = .full;
    const head = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]},\"model.layers.0.self_attn.";
    const ok_qkv = "q_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,24]},\"model.layers.0.self_attn.k_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[24,28]},\"model.layers.0.self_attn.v_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[28,32]}";
    const bad = [_][]const u8{
        "q_proj.bias\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]},\"model.layers.0.self_attn.k_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[32,36]},\"model.layers.0.self_attn.v_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[36,40]}}",
        "q_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,24]},\"model.layers.0.self_attn.k_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[6],\"data_offsets\":[24,36]},\"model.layers.0.self_attn.v_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[36,40]}}",
        ok_qkv ++ ",\"model.layers.0.layer_scalar\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[32,36]}}",
    };
    var raw: [512]u8 = @splat(0);
    for (bad ++ [_][]const u8{ok_qkv ++ "}"}, 0..) |tail, i| {
        std.mem.writeInt(u64, raw[0..8], head.len + tail.len, .little);
        @memcpy(raw[8..][0..head.len], head);
        @memcpy(raw[8 + head.len ..][0..tail.len], tail);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = raw[0 .. 8 + head.len + tail.len + 40] });
        var ckpt = try st.Checkpoint.openDir(t.allocator, dir);
        defer ckpt.close();
        const got = checkSmallSources(&ckpt, c, "model.");
        if (i < bad.len) try t.expectError(error.InvalidCheckpoint, got) else try got;
    }
}
