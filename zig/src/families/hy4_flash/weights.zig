//! Required tensor names and logical dimensions for the Hy4-flash backbone and DFly2.
const std = @import("std");
const config = @import("config.zig");

pub const Model = config.Model;

pub const Affine = struct {
    bits: u8,
    group_size: u16,

    pub fn check(self: Affine, weights: anytype, prefix: []const u8, name: []const u8, logical: []const usize) !void {
        if ((self.bits != 4 and self.bits != 6 and self.bits != 8) or
            (self.group_size != 32 and self.group_size != 64) or
            logical.len < 2 or logical.len > 3) return error.UnsupportedHy4Affine;
        const last = logical.len - 1;
        const width = logical[last];
        if (width == 0 or width % self.group_size != 0) return error.UnsupportedHy4Affine;
        var shape: [3]usize = undefined;
        @memcpy(shape[0..logical.len], logical);
        shape[last] = try std.math.mul(usize, width, self.bits) / 32;
        try expect(weights, prefix, name, ".weight", .u32, shape[0..logical.len]);
        shape[last] = width / self.group_size;
        try expect(weights, prefix, name, ".scales", .bf16, shape[0..logical.len]);
        try expect(weights, prefix, name, ".biases", .bf16, shape[0..logical.len]);
    }
};

pub const DType = enum { bf16, f32, i32, u32 };

fn expect(weights: anytype, prefix: []const u8, name: []const u8, suffix: []const u8, dtype: DType, shape: []const usize) !void {
    var name_buffer: [200]u8 = undefined;
    const full = try std.fmt.bufPrint(&name_buffer, "{s}{s}{s}", .{ prefix, name, suffix });
    _ = try weights.expect(full, dtype, shape);
}

fn checkLayerNorms(weights: anytype, layer: []const u8, t: config.Text) !void {
    for ([_][]const u8{ "input_layernorm", "post_attention_layernorm", "self_attn.post_proj_norm" }) |name| {
        try expect(weights, layer, name, ".weight", .bf16, &.{t.hidden_size});
    }
    try expect(weights, layer, "self_attn.q_a_layernorm", ".weight", .bf16, &.{t.q_lora_rank});
    try expect(weights, layer, "self_attn.kv_a_layernorm", ".weight", .bf16, &.{t.kv_lora_rank});
}

fn checkLinear(weights: anytype, prefix: []const u8, name: []const u8, logical: []const usize, bits: u8) !void {
    if (bits == 16) {
        try expect(weights, prefix, name, ".weight", .bf16, logical);
        return;
    }
    const affine: Affine = .{ .bits = bits, .group_size = 64 };
    try affine.check(weights, prefix, name, logical);
}

fn checkCompressedIndexer(weights: anytype, layer: []const u8, t: config.Text, bits: u8) !void {
    const c = t.compressed_indexer_head_dim;
    const num_heads = t.compressed_indexer_num_attention_heads;
    const prefix = "self_attn.compressed_indexer.";
    try checkLinear(weights, layer, prefix ++ "token_key_projection", &.{ c, t.hidden_size }, bits);
    try checkLinear(weights, layer, prefix ++ "query_projection", &.{ @as(usize, num_heads) * c, t.q_lora_rank }, bits);
    try checkLinear(weights, layer, prefix ++ "head_weight_projection", &.{ num_heads, t.hidden_size }, bits);
    try expect(weights, layer, prefix, "key_value_projection.weight", .f32, &.{ c, c });
    try expect(weights, layer, prefix, "key_gate_projection.weight", .f32, &.{ c, c });
    try expect(weights, layer, prefix, "intra_group_ape", .f32, &.{ t.compressed_indexer_compress_ratio, c });
    try expect(weights, layer, prefix, "key_norm.weight", .f32, &.{c});
    try expect(weights, layer, prefix, "token_key_norm.weight", .bf16, &.{c});
}

fn checkMlp(weights: anytype, layer: []const u8, comptime mlp: []const u8, bits: u8, h: usize, inner: usize) !void {
    try checkLinear(weights, layer, mlp ++ "gate_proj", &.{ inner, h }, bits);
    try checkLinear(weights, layer, mlp ++ "up_proj", &.{ inner, h }, bits);
    try checkLinear(weights, layer, mlp ++ "down_proj", &.{ h, inner }, bits);
}

fn checkEngram(weights: anytype, t: config.Text, layer: []const u8, number: u32, bits: u8) !void {
    const orders = t.engram_max_ngram_size - 1;
    const rows = try t.engramRows(number);
    const head_width = t.engram_n_embed_per_ngram / t.engram_n_head_per_ngram;
    const input = @as(usize, orders) * t.engram_n_embed_per_ngram;
    if (bits == 16) {
        try expect(weights, layer, "engram_layer.multi_head_embedding.embedding", ".weight", .bf16, &.{ rows, head_width });
    } else {
        const table_affine: Affine = .{ .bits = bits, .group_size = 32 };
        try table_affine.check(weights, layer, "engram_layer.multi_head_embedding.embedding", &.{ rows, head_width });
    }
    try expect(weights, layer, "engram_layer.lookup_table", "", .i32, &.{t.engram_lookup_table_size});
    try checkLinear(weights, layer, "engram_layer.value_proj", &.{ t.hidden_size, input }, bits);
    try expect(weights, layer, "engram_layer.value_proj", ".bias", .bf16, &.{t.hidden_size});
    try expect(weights, layer, "engram_layer.unified_pre_gamma", "", .bf16, &.{t.hidden_size});
    for (0..@as(usize, orders) * t.engram_n_head_per_ngram) |head| {
        var buffer: [68]u8 = undefined;
        const name = try std.fmt.bufPrint(&buffer, "engram_layer.lookup_per_head_norms.{d}", .{head});
        try expect(weights, layer, name, ".weight", .bf16, &.{head_width});
    }
    for (0..t.hc_mult) |stream| {
        var buffer: [68]u8 = undefined;
        const key = try std.fmt.bufPrint(&buffer, "engram_layer.key_projs.{d}", .{stream});
        try checkLinear(weights, layer, key, &.{ t.hidden_size, input }, bits);
        try expect(weights, layer, key, ".bias", .bf16, &.{t.hidden_size});
        const fields = [_][]const u8{ "norm_key", "norm_query", "unified_per_hc_scales" };
        for (fields, [_][]const u8{ ".weight", ".weight", "" }) |field, suffix| {
            const name = try std.fmt.bufPrint(&buffer, "engram_layer.{s}.{d}", .{ field, stream });
            try expect(weights, layer, name, suffix, .bf16, &.{t.hidden_size});
        }
    }
}

/// How the routed experts are stored: stacked affine, EXL3 tuples, official BF16, or FITQ 2.0.
pub const ExpertFormat = enum { affine, exl3, bf16, fitq2 };

pub fn check(weights: anytype, model: config.Model, bits: u8, experts: ExpertFormat) !void {
    try model.validate();
    const t = model.text_config;
    const h = t.hidden_size;
    const hcs = t.hc_mult;
    try checkLinear(weights, "model.", "embed_tokens", &.{ t.vocab_size, h }, bits);
    try checkLinear(weights, "", "lm_head", &.{ t.vocab_size, h }, bits);
    try expect(weights, "model.", "norm.weight", "", .bf16, &.{h});
    try expect(weights, "model.hc_head.", "hc_head_fn", "", .f32, &.{ hcs, @as(usize, hcs) * h });
    try expect(weights, "model.hc_head.", "hc_head_base", "", .f32, &.{hcs});
    try expect(weights, "model.hc_head.", "hc_head_scale", "", .f32, &.{1});
    for (0..t.num_hidden_layers) |index| {
        var prefix_buffer: [56]u8 = undefined;
        const layer = try std.fmt.bufPrint(&prefix_buffer, "model.layers.{d}.", .{index});
        const heads = t.headShape(@intCast(index));
        const values = @as(usize, heads.heads) * heads.value;
        try checkLayerNorms(weights, layer, t);
        try checkLinear(weights, layer, "self_attn.q_a_proj", &.{ t.q_lora_rank, h }, bits);
        try checkLinear(weights, layer, "self_attn.q_b_proj", &.{ heads.queryRows(), t.q_lora_rank }, bits);
        try checkLinear(weights, layer, "self_attn.kv_a_proj_with_mqa", &.{ @as(usize, t.kv_lora_rank) + heads.rotary, h }, bits);
        try checkLinear(weights, layer, "self_attn.kv_b_proj", &.{ heads.kvRows(), t.kv_lora_rank }, bits);
        try checkLinear(weights, layer, "self_attn.linear_gate", &.{ values, h }, bits);
        try checkLinear(weights, layer, "self_attn.o_proj", &.{ h, values }, bits);
        try expect(weights, layer, "self_attn.learnable_sink_param", "", .f32, &.{heads.heads});
        for ([_][]const u8{ "hc_attn_layer.hc_pre.", "hc_mlp_layer.hc_pre." }) |hc| {
            try expect(weights, layer, hc, "hc_fn", .f32, &.{ @as(usize, hcs) * 2, @as(usize, hcs) * h });
            try expect(weights, layer, hc, "hc_base", .f32, &.{@as(usize, hcs) * 2});
            try expect(weights, layer, hc, "hc_scale", .f32, &.{2});
        }
        if (t.layer_types[index] == .deepseek_sparse_attention) {
            try checkCompressedIndexer(weights, layer, t, bits);
        }
        if (t.mlp_layer_types[index] == .sparse) {
            const expert = t.n_routed_experts;
            const inner = t.moe_intermediate_size;
            const latent = t.routed_expert_hidden_size;
            try expect(weights, layer, "mlp.gate.weight", "", .bf16, &.{ expert, h });
            try expect(weights, layer, "mlp.gate.e_score_correction_bias", "", .f32, &.{expert});
            try checkLinear(weights, layer, "mlp.routed_expert_down_proj", &.{ latent, h }, bits);
            try checkLinear(weights, layer, "mlp.routed_expert_up_proj", &.{ h, latent }, bits);
            switch (experts) {
                .affine => {
                    const affine: Affine = .{ .bits = bits, .group_size = 64 };
                    try affine.check(weights, layer, "mlp.experts.gate_up_proj", &.{ expert, @as(usize, inner) * 2, latent });
                    try affine.check(weights, layer, "mlp.experts.down_proj", &.{ expert, latent, inner });
                },
                .bf16 => {
                    try expect(weights, layer, "mlp.experts.gate_up_proj", "", .bf16, &.{ expert, @as(usize, inner) * 2, latent });
                    try expect(weights, layer, "mlp.experts.down_proj", "", .bf16, &.{ expert, latent, inner });
                },
                .exl3, .fitq2 => {},
            }
            try checkMlp(weights, layer, "mlp.shared_experts.", bits, h, @as(usize, inner) * t.n_shared_experts);
            try expect(weights, layer, "mlp.combine_output_norm", ".weight", .bf16, &.{h});
        } else {
            try checkMlp(weights, layer, "mlp.", bits, h, t.intermediate_size);
            try expect(weights, layer, "mlp.post_fc2_norm", ".weight", .bf16, &.{h});
        }
        if (std.mem.indexOfScalar(u32, t.engram_layer_ids, @intCast(index + 1)) != null) {
            try checkEngram(weights, t, layer, @intCast(index + 1), bits);
        }
    }

    try expect(weights, "vit.embeddings.", "patch_embedding.weight", "", .bf16, &.{ model.vision_config.hidden_size, 3, model.vision_config.patch_size, model.vision_config.patch_size });
    try checkDraft(weights, model);
}

/// Names the CUDA target deliberately leaves to the indexer, vision and DFly2 consumers; only names matter here.
pub fn checkCudaAuxiliary(weights: anytype, model: config.Model, bits: u8) !void {
    _ = bits;
    const t = model.text_config;
    for (0..t.num_hidden_layers) |index| {
        if (t.layer_types[index] != .deepseek_sparse_attention) continue;
        var prefix_buffer: [56]u8 = undefined;
        try checkCudaIndexer(weights, try std.fmt.bufPrint(&prefix_buffer, "model.layers.{d}.", .{index}));
    }
    try checkCudaVision(weights, model);
    try checkCudaDraft(weights, model);
}

/// One full tensor name in `buffer`; a name too long for it is refused rather than truncated.
fn join(buffer: []u8, prefix: []const u8, name: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buffer, "{s}{s}", .{ prefix, name }) catch return error.BadTensorName;
}

/// An indexer stores two projections whole and, in a Full-EXL3 pack, `query_projection` as a tuple.
fn checkCudaIndexer(weights: anytype, layer: []const u8) !void {
    const base = "self_attn.compressed_indexer.";
    var buffer: [192]u8 = undefined;
    inline for ([_][]const u8{ "token_key_projection", "query_projection", "head_weight_projection" }) |name|
        try weights.projection(try join(&buffer, layer, base ++ name));
    inline for ([_][]const u8{ "key_value_projection.weight", "key_gate_projection.weight", "intra_group_ape", "key_norm.weight", "token_key_norm.weight" }) |name|
        try weights.expect(try join(&buffer, layer, base ++ name), .f32, &.{});
}

/// The vision tower: embeddings, per-layer norms and biased projections (EXL3 or BF16), then perceive.
fn checkCudaVision(weights: anytype, model: config.Model) !void {
    var buffer: [192]u8 = undefined;
    inline for ([_][]const u8{ "patch_embedding.weight", "patch_embedding.bias", "position_embedding.weight" }) |name|
        try weights.expect(try join(&buffer, "vit.embeddings.", name), .bf16, &.{});
    for (0..model.vision_config.num_hidden_layers) |index| {
        var prefix_buffer: [56]u8 = undefined;
        const layer = try std.fmt.bufPrint(&prefix_buffer, "vit.layers.{d}.", .{index});
        inline for ([_][]const u8{ "input_layernorm", "post_attention_layernorm" }) |norm|
            inline for ([_][]const u8{ "weight", "bias" }) |suffix|
                try weights.expect(try join(&buffer, layer, norm ++ "." ++ suffix), .bf16, &.{});
        inline for ([_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h" }) |name|
            try weights.biasedProjection(try join(&buffer, layer, name));
    }
    inline for ([_][]const u8{
        "vit.perceive.image_newline",
        "vit.perceive.norm.weight",
        "vit.perceive.proj.0.weight",
        "vit.perceive.proj.0.bias",
        "vit.perceive.proj.2.weight",
        "vit.perceive.proj.2.bias",
    }) |name| try weights.expect(name, .bf16, &.{});
}

/// The DFly2 head: norms and sinks as stored, every linear projection as BF16, affine parts or a tuple.
fn checkCudaDraft(weights: anytype, model: config.Model) !void {
    const root = "model.dfly_layers.";
    inline for ([_][]const u8{ "final_norm.weight", "confidence_head.proj.weight", "confidence_head.proj.bias", "mtp_fusion.enorm.weight", "mtp_fusion.hnorm.weight", "mtp_fusion.gate", "hidden_correction.embed_norm.weight", "hidden_correction.hidden_norm.weight" }) |name|
        try weights.expect(root ++ name, .bf16, &.{});
    inline for ([_][]const u8{ "mtp_fusion.eh_proj", "hidden_correction.gate_proj", "hidden_correction.up_proj", "hidden_correction.down_proj" }) |name|
        try weights.projection(root ++ name);
    var buffer: [192]u8 = undefined;
    for (0..model.dfly_num_hidden_layers) |layer_index| {
        var prefix_buffer: [64]u8 = undefined;
        const layer = try std.fmt.bufPrint(&prefix_buffer, root ++ "{d}.", .{layer_index});
        inline for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.post_proj_norm.weight", "self_attn.q_a_layernorm.weight", "self_attn.kv_a_layernorm.weight", "self_attn.learnable_sink_param" }) |name|
            try weights.expect(try join(&buffer, layer, name), .bf16, &.{});
        inline for ([_][]const u8{ "self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.kv_b_proj", "self_attn.linear_gate", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" }) |name|
            try weights.projection(try join(&buffer, layer, name));
    }
}

fn checkDraft(weights: anytype, model: config.Model) !void {
    const t = model.text_config;
    const h = t.hidden_size;
    const inner = model.dfly_intermediate_size orelse try std.math.mul(u32, h, 3);
    const root = "model.dfly_layers.";
    const fusion = root ++ "mtp_fusion.";
    const correction = if (try model.drafter() == .dfly21) root ++ "logit_correction." else root ++ "hidden_correction.";
    try expect(weights, root, "final_norm.weight", "", .bf16, &.{h});
    const version = try model.drafter();
    const rank = model.dfly_logit_correction_rank orelse 0;
    const seen = if (model.dfly_confidence_head_with_lc) @as(usize, h) + rank else h;
    try expect(weights, root ++ "confidence_head.", "proj.weight", "", .bf16, &.{ 1, seen });
    try expect(weights, root ++ "confidence_head.", "proj.bias", "", .bf16, &.{1});
    for ([_][]const u8{ "enorm.weight", "hnorm.weight", "gate" }) |name| {
        try expect(weights, fusion, name, "", .bf16, &.{h});
    }
    try expect(weights, fusion, "eh_proj.weight", "", .bf16, &.{ h, @as(usize, h) * 2 });
    const wide = if (version == .dfly21) model.dfly_logit_correction_intermediate_size orelse h else h;
    for ([_][]const u8{ "embed_norm.weight", "hidden_norm.weight" }) |name| {
        try expect(weights, correction, name, "", .bf16, &.{h});
    }
    try expect(weights, correction, "gate_proj.weight", "", .bf16, &.{ wide, @as(usize, h) * 2 });
    try expect(weights, correction, "up_proj.weight", "", .bf16, &.{ wide, @as(usize, h) * 2 });
    try expect(weights, correction, "down_proj.weight", "", .bf16, &.{ if (version == .dfly21) rank else h, wide });
    if (version == .dfly21) {
        try expect(weights, fusion, "gate1", "", .bf16, &.{h});
        try expect(weights, fusion, "gate2", "", .bf16, &.{h});
        try expect(weights, correction, "out_proj.weight", "", .bf16, &.{ t.vocab_size, rank });
        try expect(weights, correction, "slot_scale", "", .bf16, &.{model.dfly_logit_correction_num_slots.?});
    }
    for (model.dfly_target_kv_layers, 0..) |target_layer, draft_layer| {
        var prefix_buffer: [60]u8 = undefined;
        const layer = try std.fmt.bufPrint(&prefix_buffer, root ++ "{d}.", .{draft_layer});
        const heads = t.headShape(target_layer);
        const channels = @as(usize, heads.heads) * heads.value;
        try checkLayerNorms(weights, layer, t);
        try expect(weights, layer, "self_attn.q_a_proj.weight", "", .bf16, &.{ t.q_lora_rank, h });
        try expect(weights, layer, "self_attn.q_b_proj.weight", "", .bf16, &.{ heads.queryRows(), t.q_lora_rank });
        try expect(weights, layer, "self_attn.kv_a_proj_with_mqa.weight", "", .bf16, &.{ @as(usize, t.kv_lora_rank) + heads.rotary, h });
        try expect(weights, layer, "self_attn.kv_b_proj.weight", "", .bf16, &.{ heads.kvRows(), t.kv_lora_rank });
        try expect(weights, layer, "self_attn.linear_gate.weight", "", .bf16, &.{ channels, h });
        try expect(weights, layer, "self_attn.o_proj.weight", "", .bf16, &.{ h, channels });
        try expect(weights, layer, "self_attn.learnable_sink_param", "", .bf16, &.{heads.heads});
        try expect(weights, layer, "mlp.gate_proj.weight", "", .bf16, &.{ inner, h });
        try expect(weights, layer, "mlp.up_proj.weight", "", .bf16, &.{ inner, h });
        try expect(weights, layer, "mlp.down_proj.weight", "", .bf16, &.{ h, inner });
    }
}
