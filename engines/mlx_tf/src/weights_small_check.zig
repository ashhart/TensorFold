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
    if (weights.getPrefixedOpt(ckpt, prefix, "norm.weight") orelse weights.getPrefixedOpt(ckpt, prefix, "embedding_norm.weight")) |fn_t| {
        const fn_n = fn_t.checkedElemCount() catch return error.InvalidCheckpoint;
        try checkNormTensor(fn_t, fn_n);
    }
    var nb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        try checkLayerNorms(ckpt, &nb, c, prefix, li);
        if (getLayerOpt(ckpt, &nb, prefix, li, "layer_scalar")) |ls| {
            const n = ls.checkedElemCount() catch return error.InvalidCheckpoint;
            try checkNormTensor(ls, n);
            if (!c.is_gemma4 or (std.math.mul(usize, n, 2) catch return error.InvalidCheckpoint) > 64) return error.InvalidCheckpoint;
        }
        if (c.layer_kinds[li] == .linear) {
            try requireBf16(ckpt, prefix, li, "linear_attn.conv1d.weight", c.gdnQkvDim() * c.conv_kernel);
            try requireBf16(ckpt, prefix, li, "linear_attn.dt_bias", c.gdn_v_heads);
            try requireBf16(ckpt, prefix, li, "linear_attn.norm.weight", c.gdn_v_dim);
            const al = try getLayer(ckpt, &nb, prefix, li, "linear_attn.A_log");
            try checkNormTensor(al, c.gdn_v_heads);
        } else if (c.layer_kinds[li] == .short_conv) {
            if (getLayerOpt(ckpt, &nb, prefix, li, "conv.conv.weight")) |cw| {
                const need = std.math.mul(usize, c.hidden_size, c.conv_l_cache) catch return error.InvalidCheckpoint;
                if (cw.rank == 0) return error.InvalidCheckpoint;
                try checkNormTensor(cw, need);
            }
            if (c.conv_bias) {
                const in_n = std.math.mul(usize, 3, c.hidden_size) catch return error.InvalidCheckpoint;
                try checkOptNorm(ckpt, &nb, prefix, li, "conv.in_proj.bias", in_n);
                try checkOptNorm(ckpt, &nb, prefix, li, "conv.conv.bias", c.hidden_size);
                try checkOptNorm(ckpt, &nb, prefix, li, "conv.out_proj.bias", c.hidden_size);
            }
        } else if (c.use_mla) {
            if (c.q_lora_rank > 0) {
                try checkOptNorm(ckpt, &nb, prefix, li, "self_attn.q_a_layernorm.weight", c.q_lora_rank);
                if (c.has_qkv_bias) try checkOptNorm(ckpt, &nb, prefix, li, "self_attn.q_a_proj.bias", c.q_lora_rank);
            }
            try checkOptNorm(ckpt, &nb, prefix, li, "self_attn.kv_a_layernorm.weight", c.kv_lora_rank);
            if (c.has_qkv_bias) try checkOptNorm(ckpt, &nb, prefix, li, "self_attn.kv_a_proj_with_mqa.bias", c.mlaKvAOut());
        } else {
            if (c.has_qk_norm) {
                const hd = c.layerHeadDim(li);
                if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_norm.weight") orelse
                    getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_layernorm.weight")) |qn| try checkNormTensor(qn, hd);
                if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.k_norm.weight") orelse
                    getLayerOpt(ckpt, &nb, prefix, li, "self_attn.k_layernorm.weight")) |kn| try checkNormTensor(kn, hd);
            }
            if (c.has_qkv_bias) {
                try requireBf16(ckpt, prefix, li, "self_attn.q_proj.bias", c.layerQProjOut(li));
                try requireBf16(ckpt, prefix, li, "self_attn.k_proj.bias", c.layerKvProjOut(li));
                try requireBf16(ckpt, prefix, li, "self_attn.v_proj.bias", c.layerKvProjOut(li));
            }
        }
        const conv = c.layer_kinds[li] == .short_conv and !c.conv_bias;
        const mla = c.layer_kinds[li] != .linear and c.layer_kinds[li] != .short_conv and c.use_mla and !c.has_qkv_bias;
        const unbudgeted: []const []const u8 = if (conv) &.{ "conv.in_proj.bias", "conv.conv.bias", "conv.out_proj.bias" } else if (mla) &.{ "self_attn.q_a_proj.bias", "self_attn.kv_a_proj_with_mqa.bias" } else &.{};
        for (unbudgeted) |sfx| if (getLayerOpt(ckpt, &nb, prefix, li, sfx) != null) return error.InvalidCheckpoint;
    }
}

fn checkLayerNorms(ckpt: *const st.Checkpoint, nb: *[160]u8, c: ModelConfig, prefix: []const u8, li: usize) !void {
    if (getLayerOpt(ckpt, nb, prefix, li, "input_layernorm.weight") orelse
        getLayerOpt(ckpt, nb, prefix, li, "operator_norm.weight")) |t| try checkNormTensor(t, c.hidden_size);
    if (c.glm4_post_norms) {
        try checkOptNorm(ckpt, nb, prefix, li, "post_self_attn_layernorm.weight", c.hidden_size);
        try checkOptNorm(ckpt, nb, prefix, li, "post_attention_layernorm.weight", c.hidden_size);
        try checkOptNorm(ckpt, nb, prefix, li, "post_mlp_layernorm.weight", c.hidden_size);
    } else if (c.has_post_norms) {
        try checkOptNorm(ckpt, nb, prefix, li, "post_attention_layernorm.weight", c.hidden_size);
        try checkOptNorm(ckpt, nb, prefix, li, "pre_feedforward_layernorm.weight", c.hidden_size);
        try checkOptNorm(ckpt, nb, prefix, li, "post_feedforward_layernorm.weight", c.hidden_size);
    } else if (getLayerOpt(ckpt, nb, prefix, li, "post_attention_layernorm.weight") orelse
        getLayerOpt(ckpt, nb, prefix, li, "ffn_norm.weight")) |t| try checkNormTensor(t, c.hidden_size);
}

fn checkOptNorm(ckpt: *const st.Checkpoint, nb: *[160]u8, prefix: []const u8, li: usize, suffix: []const u8, want: usize) !void {
    if (getLayerOpt(ckpt, nb, prefix, li, suffix)) |t| try checkNormTensor(t, want);
}

fn checkNormTensor(t: st.Tensor, want: usize) !void {
    if (t.dtype != .bf16 and t.dtype != .f16 and t.dtype != .f32) return error.InvalidCheckpoint;
    const count = t.checkedElemCount() catch return error.InvalidCheckpoint;
    if (count != want) return error.InvalidCheckpoint;
    const need_bytes = std.math.mul(usize, count, t.dtype.byteSize()) catch return error.InvalidCheckpoint;
    if (t.bytes.len != need_bytes) return error.InvalidCheckpoint;
}

fn requireBf16(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, suffix: []const u8, n: usize) !void {
    var nb: [160]u8 = undefined;
    const t = try getLayer(ckpt, &nb, prefix, li, suffix);
    if (t.dtype != .bf16 or t.bytes.len != std.math.mul(usize, n, 2) catch return error.InvalidCheckpoint) return error.InvalidCheckpoint;
}

fn add(a: usize, b: usize) error{IntegerOverflow}!usize {
    return std.math.add(usize, a, b) catch return error.IntegerOverflow;
}

fn mul(a: usize, b: usize) error{IntegerOverflow}!usize {
    return std.math.mul(usize, a, b) catch return error.IntegerOverflow;
}

fn aligned64(n: usize) error{IntegerOverflow}!usize {
    return (try add(n, 63)) & ~@as(usize, 63);
}

fn addAligned(total: *usize, n: usize) error{IntegerOverflow}!void {
    total.* = try add(total.*, try aligned64(n));
}

pub fn checkedMambaInterDim(c: ModelConfig) error{IntegerOverflow}!usize {
    return mul(c.mamba_num_heads, c.mamba_head_dim);
}

pub fn checkedMambaConvDim(c: ModelConfig) error{IntegerOverflow}!usize {
    return add(try checkedMambaInterDim(c), try mul(try mul(2, c.mamba_n_groups), c.ssm_state_size));
}

pub fn checkedGdnQkvDim(c: ModelConfig) error{IntegerOverflow}!usize {
    return add(try mul(2, try mul(c.gdn_k_heads, c.gdn_k_dim)), try mul(c.gdn_v_heads, c.gdn_v_dim));
}

/// Computes Nemotron-H small-buffer allocation size with overflow-checked arithmetic.
pub fn checkedSmallBytesNemotron(c: ModelConfig, final_norm_bytes: usize) error{IntegerOverflow}!usize {
    if (c.num_layers > config.max_layers) return error.IntegerOverflow;
    var total = try aligned64(final_norm_bytes);
    for (0..c.num_layers) |li| {
        try addAligned(&total, try mul(c.hidden_size, 2));
        switch (c.layer_kinds[li]) {
            .mamba => {
                const conv_dim = try checkedMambaConvDim(c);
                const inter_dim = try checkedMambaInterDim(c);
                try addAligned(&total, try mul(try mul(conv_dim, c.conv_kernel), 2));
                try addAligned(&total, try mul(conv_dim, 2));
                try addAligned(&total, try mul(c.mamba_num_heads, 4));
                try addAligned(&total, try mul(c.mamba_num_heads, 2));
                try addAligned(&total, try mul(c.mamba_num_heads, 2));
                try addAligned(&total, try mul(inter_dim, 2));
            },
            .moe => {
                try addAligned(&total, try mul(try mul(c.n_routed_experts, c.hidden_size), 2));
                try addAligned(&total, try mul(c.n_routed_experts, 4));
            },
            else => {},
        }
    }
    return total;
}

/// Computes standard small-buffer allocation size with overflow-checked arithmetic.
pub fn checkedSmallBytesStandard(c: ModelConfig, final_norm_elems: usize) error{IntegerOverflow}!usize {
    if (c.num_layers > config.max_layers) return error.IntegerOverflow;
    var total = try aligned64(try mul(final_norm_elems, 2));
    for (0..c.num_layers) |li| {
        const norm_bytes = try aligned64(try mul(c.hidden_size, 2));
        total = try add(total, try mul(norm_bytes, if (c.has_post_norms) @as(usize, 4) else 2));
        if (c.is_gemma4) total = try add(total, 64);
        if (c.layer_kinds[li] == .linear) {
            const gdn_qkv = try checkedGdnQkvDim(c);
            try addAligned(&total, try mul(try mul(gdn_qkv, c.conv_kernel), 2));
            try addAligned(&total, try mul(c.gdn_v_heads, 4));
            try addAligned(&total, try mul(c.gdn_v_heads, 2));
            try addAligned(&total, try mul(c.gdn_v_dim, 2));
        } else if (c.layer_kinds[li] == .short_conv) {
            try addAligned(&total, try mul(try mul(c.hidden_size, c.conv_l_cache), 2));
            if (c.conv_bias) {
                try addAligned(&total, try mul(try mul(3, c.hidden_size), 2));
                total = try add(total, try mul(norm_bytes, 2));
            }
        } else if (c.use_mla) {
            if (c.q_lora_rank > 0) {
                const q_b = try aligned64(try mul(c.q_lora_rank, 2));
                total = try add(total, q_b);
                if (c.has_qkv_bias) total = try add(total, q_b);
            }
            try addAligned(&total, try mul(c.kv_lora_rank, 2));
            if (c.has_qkv_bias) try addAligned(&total, try mul(try add(c.kv_lora_rank, c.qk_rope_head_dim), 2));
        } else {
            const l_hd = c.layerHeadDim(li);
            if (c.has_qk_norm) total = try add(total, try mul(try aligned64(try mul(l_hd, 2)), 2));
            if (c.has_qkv_bias) {
                const q_mult: usize = if (c.attn_output_gate) 2 else 1;
                const q_out = try mul(q_mult, try mul(c.num_heads, l_hd));
                const kv_out = try mul(c.layerKvHeads(li), l_hd);
                const kv_mult: usize = if (c.layer_k_eq_v[li]) 1 else 2;
                try addAligned(&total, try mul(try add(q_out, try mul(kv_mult, kv_out)), 2));
            }
        }
    }
    return total;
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
