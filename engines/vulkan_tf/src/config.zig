// HuggingFace config.json and GGUF parser for Qwen, Llama, Mistral, Gemma, DeepSeek, GLM, LFM2, Nemotron-H, and Ergo.
const std = @import("std");
const os = @import("os.zig");
const gguf = @import("gguf.zig");

pub const Arch = enum { qwen35_hybrid, qwen2_dense, nemotron_h, ergo, nemochonk };
pub const LayerKind = enum { linear, full, mamba, moe, short_conv };
pub const QuantFormat = enum { affine, tfq3, tfq5, bf16 };
pub const MoeStyle = enum { none, relu2_sigmoid, swiglu_softmax };
pub const RopeType = enum { default, llama3, linear, yarn };
pub const max_layers = 128;
pub const max_eos = 8;

pub const ModelConfig = struct {
    arch: Arch = .qwen35_hybrid,
    hidden_size: usize,
    intermediate_size: usize,
    num_layers: usize,
    vocab_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    // Gated DeltaNet geometry
    gdn_k_heads: usize = 0,
    gdn_v_heads: usize = 0,
    gdn_k_dim: usize = 128,
    gdn_v_dim: usize = 128,
    conv_kernel: usize = 4,
    // Mistral 5 / NemoChonk dynamic geometry
    nc_num_residuals: usize = 3,
    nc_gdp_heads: usize = 0,
    nc_gdp_qk_dim: usize = 128,
    nc_gdp_v_dim: usize = 64,
    nc_gdp_householder: usize = 3,
    nc_expert_latent_dim: usize = 0,
    nc_dsa_topk: usize = 2048,
    nc_dsa_ix_heads: usize = 4,
    // Mamba-2 geometry
    mamba_num_heads: usize = 0,
    mamba_head_dim: usize = 0,
    ssm_state_size: usize = 0,
    mamba_n_groups: usize = 0,
    dt_min: f32 = 0.0,
    dt_max: f32 = std.math.inf(f32),
    // Sparse MoE geometry
    moe_style: MoeStyle = .none,
    moe_use_sigmoid: bool = false,
    n_routed_experts: usize = 0,
    num_experts_per_tok: usize = 0,
    moe_intermediate_size: usize = 0,
    moe_shared_intermediate_size: usize = 0,
    has_shared_expert: bool = false,
    shared_expert_gated: bool = false,
    routed_scaling_factor: f32 = 1.0,
    norm_topk_prob: bool = true,
    n_group: usize = 0,
    topk_group: usize = 0,
    layer_is_moe: [max_layers]bool = @splat(false),
    // Multi-Head Latent Attention geometry
    use_mla: bool = false,
    q_lora_rank: usize = 0,
    kv_lora_rank: usize = 0,
    qk_nope_head_dim: usize = 0,
    qk_rope_head_dim: usize = 0,
    v_head_dim: usize = 0,
    mla_attn_scale: f32 = 0.0,
    num_nextn_predict_layers: usize = 0,
    // Normalization, RoPE, and attention modifiers
    rms_eps: f32,
    rope_dims: usize,
    rope_theta: f64,
    use_rope: bool = true,
    rope_interleaved: bool = false,
    rope_mscale: f32 = 1.0,
    rope_type: RopeType = .default,
    rope_factor: f64 = 1.0,
    rope_low_freq_factor: f64 = 1.0,
    rope_high_freq_factor: f64 = 4.0,
    rope_orig_max_pos: f64 = 8192.0,
    rope_beta_fast: f64 = 32.0,
    rope_beta_slow: f64 = 1.0,
    sliding_window: usize = 0,
    attn_softcap: f32 = 0.0,
    final_logit_softcap: f32 = 0.0,
    // Gemma, GLM-4, LFM2, and Ergo modifiers
    is_gemma: bool = false,
    is_gemma4: bool = false,
    glm4_post_norms: bool = false,
    is_lfm: bool = false,
    is_ergo: bool = false,
    global_attention_scale: f32 = 1.0,
    conv_l_cache: usize = 3,
    conv_bias: bool = false,
    embed_scale: f32 = 1.0,
    query_pre_attn_scalar: f32 = 0.0,
    rms_norm_add_one: bool = false,
    has_post_norms: bool = false,
    use_geglu: bool = false,
    has_v_norm: bool = false,
    has_dual_rope: bool = false,
    rope_local_theta: f64 = 10_000.0,
    global_head_dim: usize = 0,
    global_kv_heads: usize = 0,
    global_partial_rotary: f64 = 1.0,
    layer_is_sliding: [max_layers]bool = @splat(false),
    layer_has_nope: [max_layers]bool = @splat(false),
    layer_head_dim: [max_layers]usize = @splat(0),
    layer_kv_heads: [max_layers]usize = @splat(0),
    layer_k_eq_v: [max_layers]bool = @splat(false),
    // Quantization and embeddings
    quant_format: QuantFormat = .affine,
    bits: usize = 4,
    group_size: usize = 64,
    has_quant_config: bool = false,
    tie_word_embeddings: bool = false,
    attn_output_gate: bool = true,
    has_qk_norm: bool = true,
    has_qkv_bias: bool = false,
    bos_token_id: ?u32 = null,
    // Layer schedule and EOS
    layer_kinds: [max_layers]LayerKind = @splat(.linear),
    eos_ids: [max_eos]u32 = @splat(0),
    eos_count: usize = 0,
    max_position: usize = 262144,

    pub fn qProjOut(self: ModelConfig) usize {
        return if (self.attn_output_gate) 2 * self.num_heads * self.head_dim else self.num_heads * self.head_dim;
    }

    pub fn kvProjOut(self: ModelConfig) usize {
        return self.num_kv_heads * self.head_dim;
    }

    pub fn layerHeadDim(self: ModelConfig, li: usize) usize {
        return if (self.layer_head_dim[li] != 0) self.layer_head_dim[li] else self.head_dim;
    }

    pub fn layerKvHeads(self: ModelConfig, li: usize) usize {
        return if (self.layer_kv_heads[li] != 0) self.layer_kv_heads[li] else self.num_kv_heads;
    }

    pub fn layerQProjOut(self: ModelConfig, li: usize) usize {
        const hd = self.layerHeadDim(li);
        return if (self.attn_output_gate) 2 * self.num_heads * hd else self.num_heads * hd;
    }

    pub fn layerKvProjOut(self: ModelConfig, li: usize) usize {
        return self.layerKvHeads(li) * self.layerHeadDim(li);
    }

    pub fn layerQkvStride(self: ModelConfig, li: usize) usize {
        const kv_mult: usize = if (self.layer_k_eq_v[li]) 1 else 2;
        return self.layerQProjOut(li) + kv_mult * self.layerKvProjOut(li);
    }

    pub fn mlaQHeadDim(self: ModelConfig) usize {
        return self.qk_nope_head_dim + self.qk_rope_head_dim;
    }

    pub fn mlaKvAOut(self: ModelConfig) usize {
        return self.kv_lora_rank + self.qk_rope_head_dim;
    }

    pub fn mlaKvBOut(self: ModelConfig) usize {
        return self.num_heads * (self.qk_nope_head_dim + self.v_head_dim);
    }

    pub fn maxHeadDim(self: ModelConfig) usize {
        if (self.use_mla) return @max(self.mlaQHeadDim(), self.v_head_dim);
        return @max(self.head_dim, self.global_head_dim);
    }

    pub fn maxKvWidth(self: ModelConfig) usize {
        if (self.use_mla) return self.num_heads * @max(self.mlaQHeadDim(), self.v_head_dim);
        var m = self.kvProjOut();
        for (0..self.num_layers) |li| {
            const w = self.layerKvProjOut(li);
            if (w > m) m = w;
        }
        return m;
    }

    pub fn maxAttnQkvOut(self: ModelConfig) usize {
        if (self.use_mla) {
            return @max(self.mlaKvBOut(), @max(self.num_heads * self.mlaQHeadDim(), @max(self.q_lora_rank, self.mlaKvAOut())));
        }
        var m = self.qProjOut() + 2 * self.kvProjOut();
        if (self.is_lfm) m = @max(m, 3 * self.hidden_size);
        for (0..self.num_layers) |li| {
            const w = self.layerQkvStride(li);
            if (w > m) m = w;
        }
        return m;
    }

    pub fn maxAttnOutDim(self: ModelConfig) usize {
        if (self.use_mla) return self.num_heads * @max(self.mlaQHeadDim(), self.v_head_dim);
        return @max(self.num_heads * self.maxHeadDim(), if (self.is_lfm) self.hidden_size else 0);
    }

    pub fn gdnKeyDim(self: ModelConfig) usize {
        return self.gdn_k_heads * self.gdn_k_dim;
    }

    pub fn gdnValDim(self: ModelConfig) usize {
        return self.gdn_v_heads * self.gdn_v_dim;
    }

    pub fn gdnQkvDim(self: ModelConfig) usize {
        return 2 * self.gdnKeyDim() + self.gdnValDim();
    }

    pub fn mambaInterDim(self: ModelConfig) usize {
        return self.mamba_num_heads * self.mamba_head_dim;
    }

    pub fn mambaConvDim(self: ModelConfig) usize {
        return self.mambaInterDim() + 2 * self.mamba_n_groups * self.ssm_state_size;
    }

    pub fn mambaInProjOut(self: ModelConfig) usize {
        return self.mambaInterDim() + self.mambaConvDim() + self.mamba_num_heads;
    }

    pub fn numFullLayers(self: ModelConfig) usize {
        var n: usize = 0;
        for (self.layer_kinds[0..self.num_layers]) |k| if (k == .full) {
            n += 1;
        };
        return n;
    }

    pub fn numLinearLayers(self: ModelConfig) usize {
        var n: usize = 0;
        for (self.layer_kinds[0..self.num_layers]) |k| if (k == .linear) {
            n += 1;
        };
        return n;
    }

    pub fn numMambaLayers(self: ModelConfig) usize {
        var n: usize = 0;
        for (self.layer_kinds[0..self.num_layers]) |k| if (k == .mamba) {
            n += 1;
        };
        return n;
    }

    pub fn numMoeLayers(self: ModelConfig) usize {
        var n: usize = 0;
        for (self.layer_kinds[0..self.num_layers]) |k| if (k == .moe) {
            n += 1;
        };
        return n;
    }

    pub fn numShortConvLayers(self: ModelConfig) usize {
        var n: usize = 0;
        for (self.layer_kinds[0..self.num_layers]) |k| if (k == .short_conv) {
            n += 1;
        };
        return n;
    }

    pub fn isEos(self: ModelConfig, tok: u32) bool {
        for (self.eos_ids[0..self.eos_count]) |e| {
            if (e == tok) return true;
        }
        return false;
    }

    pub fn load(a: std.mem.Allocator, model_dir: []const u8) !ModelConfig {
        const path = try std.fs.path.join(a, &.{ model_dir, "config.json" });
        defer a.free(path);
        const bytes = os.mapFile(a, path) catch |err| blk: {
            const ppath = try std.fs.path.join(a, &.{ model_dir, "params.json" });
            defer a.free(ppath);
            break :blk os.mapFile(a, ppath) catch return err;
        };
        defer os.unmapFile(bytes);
        return parseJsonBytes(a, bytes);
    }

    pub fn parseJsonBytes(a: std.mem.Allocator, bytes: []const u8) !ModelConfig {
        const c = try @import("config_json.zig").parse(a, bytes);
        try checkShaderGeometry(c);
        return c;
    }

    pub fn loadAuto(a: std.mem.Allocator, path: []const u8) !ModelConfig {
        if (gguf.isGgufPath(path)) {
            var gf = try gguf.GgufFile.open(a, path);
            defer gf.close();
            return loadFromGguf(a, &gf);
        }
        return load(a, path);
    }

    pub fn loadFromGguf(a: std.mem.Allocator, gf: *const gguf.GgufFile) !ModelConfig {
        return @import("config_gguf.zig").parse(a, gf);
    }
};

/// buildShortConvStep holds 8 taps a channel and strides weights by that clamped count, so longer caches misread.
pub const max_short_conv_cache = 8;
/// buildMlaDecodeAttn stages Q in 1024 floats and four waves of V partials in 4096.
pub const max_mla_head_dim = 1024;

pub fn checkShaderGeometry(c: ModelConfig) !void {
    if (c.numShortConvLayers() > 0 and (c.conv_l_cache == 0 or c.conv_l_cache > max_short_conv_cache)) return error.UnsupportedScanGeometry;
    if (c.use_mla and (c.mlaQHeadDim() > max_mla_head_dim or c.v_head_dim > max_mla_head_dim)) return error.UnsupportedHeadGeometry;
}

pub fn addEos(cfg: *ModelConfig, id: u32) void {
    if (cfg.isEos(id) or cfg.eos_count >= max_eos) return;
    cfg.eos_ids[cfg.eos_count] = id;
    cfg.eos_count += 1;
}

test {
    _ = @import("config_test.zig");
    _ = @import("config_sliding_pattern_test.zig");
    _ = @import("ergo_config_test.zig");
    _ = @import("config_types_test.zig");
}

test "config: LFM2 short-conv caches past 8 taps and MLA heads past the decode stages refuse at load" {
    const a = std.testing.allocator;
    const lfm = "{\"model_type\":\"lfm2\",\"hidden_size\":1024,\"num_hidden_layers\":2,\"vocab_size\":32000,\"num_attention_heads\":16,\"num_key_value_heads\":8,\"layer_types\":[\"conv\",\"full_attention\"],\"conv_L_cache\":";
    _ = try ModelConfig.parseJsonBytes(a, lfm ++ "3}");
    _ = try ModelConfig.parseJsonBytes(a, lfm ++ "8}");
    try std.testing.expectError(error.UnsupportedScanGeometry, ModelConfig.parseJsonBytes(a, lfm ++ "10}"));
    try std.testing.expectError(error.UnsupportedScanGeometry, ModelConfig.parseJsonBytes(a, lfm ++ "0}"));
    const mla = "{\"model_type\":\"deepseek_v3\",\"hidden_size\":1024,\"num_hidden_layers\":2,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":8,\"q_lora_rank\":256,\"kv_lora_rank\":512,\"qk_rope_head_dim\":64,";
    _ = try ModelConfig.parseJsonBytes(a, mla ++ "\"qk_nope_head_dim\":128,\"v_head_dim\":128}");
    _ = try ModelConfig.parseJsonBytes(a, mla ++ "\"qk_nope_head_dim\":960,\"v_head_dim\":1024}");
    try std.testing.expectError(error.UnsupportedHeadGeometry, ModelConfig.parseJsonBytes(a, mla ++ "\"qk_nope_head_dim\":1024,\"v_head_dim\":128}"));
    try std.testing.expectError(error.UnsupportedHeadGeometry, ModelConfig.parseJsonBytes(a, mla ++ "\"qk_nope_head_dim\":128,\"v_head_dim\":2048}"));
}
