//! HuggingFace config.json parser supporting:
//!   - Qwen3.5 / Qwen3.8 Hybrid GDN + GQA (4-bit MLX or raw BF16 checkpoints)
//!   - Qwen2 / Qwen2.5 / Llama Standard Dense Transformers (BF16 or 4-bit MLX checkpoints)
//!   - NVIDIA Nemotron-H / Nemotron-3.5 Sparse MoE + Mamba-2 + NoPE GQA (4-bit MLX checkpoints)
const std = @import("std");
const safetensors = @import("safetensors.zig");
const shaders = @import("shaders");

pub const Arch = enum { qwen35_hybrid, qwen2_dense, nemotron_h, ergo };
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
    // Gated DeltaNet (linear_attention) geometry
    gdn_k_heads: usize = 0,
    gdn_v_heads: usize = 0,
    gdn_k_dim: usize = 128,
    gdn_v_dim: usize = 128,
    conv_kernel: usize = 4,
    // Mamba-2 (nemotron_h) geometry
    mamba_num_heads: usize = 0,
    mamba_head_dim: usize = 0,
    ssm_state_size: usize = 0,
    mamba_n_groups: usize = 0,
    dt_min: f32 = 0.0,
    dt_max: f32 = std.math.inf(f32),
    // Sparse MoE (Nemotron-H, Qwen3 MoE, Qwen3.5/3.6 MoE, Mixtral, DeepSeek, GLM)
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
    // Multi-Head Latent Attention (DeepSeek-V2 / V3 / R1 / V3.2, GLM-4.7-Flash / GLM-5)
    use_mla: bool = false,
    q_lora_rank: usize = 0,
    kv_lora_rank: usize = 0,
    qk_nope_head_dim: usize = 0,
    qk_rope_head_dim: usize = 0,
    v_head_dim: usize = 0,
    mla_attn_scale: f32 = 0.0,
    num_nextn_predict_layers: usize = 0,
    // Normalization, RoPE & Attention modifiers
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
    // Gemma 2 / 3 / 4, GLM-4, and LiquidAI LFM2 / LFM2.5 modifiers
    is_gemma: bool = false,
    is_gemma4: bool = false,
    glm4_post_norms: bool = false,
    is_lfm: bool = false,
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
    layer_head_dim: [max_layers]usize = @splat(0),
    layer_kv_heads: [max_layers]usize = @splat(0),
    layer_k_eq_v: [max_layers]bool = @splat(false),
    // Amazon-FMR/Ergo (ErgoForCausalLM) geometry
    first_dense_intermediate_size: usize = 0,
    global_attention_every_n_layers: usize = 4,
    local_attention_window: usize = 512,
    global_attention_scale: f64 = 1.0, // as config.json writes it: the reference takes its sqrt in f64
    moe_expert_output_rms_norm: bool = false,
    num_dense_blocks: usize = 0,
    // Quantization & embeddings
    quant_format: QuantFormat = .affine,
    bits: usize = 4,
    group_size: usize = 64,
    has_quant_config: bool = false,
    tie_word_embeddings: bool = false,
    attn_output_gate: bool = true,
    has_qk_norm: bool = true,
    has_qkv_bias: bool = false,
    bos_token_id: ?u32 = null,
    // Layer schedule & EOS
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

    pub fn isErgoLocalLayer(self: ModelConfig, li: usize) bool {
        const n = @max(@as(usize, 1), self.global_attention_every_n_layers);
        return ((li + 1) % n) != 0;
    }

    pub fn isErgoMoeLayer(self: ModelConfig, li: usize) bool {
        return li >= self.num_dense_blocks;
    }

    pub fn numErgoLocalLayers(self: ModelConfig) usize {
        if (self.arch != .ergo) return 0;
        var n: usize = 0;
        for (0..self.num_layers) |li| if (self.isErgoLocalLayer(li)) {
            n += 1;
        };
        return n;
    }

    pub fn numErgoGlobalLayers(self: ModelConfig) usize {
        if (self.arch != .ergo) return 0;
        return self.num_layers - self.numErgoLocalLayers();
    }

    pub fn isEos(self: ModelConfig, tok: u32) bool {
        for (self.eos_ids[0..@min(self.eos_count, self.eos_ids.len)]) |e| {
            if (e == tok) return true;
        }
        return false;
    }

    pub fn load(a: std.mem.Allocator, model_dir: []const u8) !ModelConfig {
        const path = try std.fs.path.join(a, &.{ model_dir, "config.json" });
        defer a.free(path);
        const bytes = try safetensors.mapFile(a, path);
        defer safetensors.unmapFile(bytes);
        return parseJson(a, bytes);
    }

    pub const parseJson = @import("config_json.zig").Methods.parseJson;
};

fn optPositiveF64(v: std.json.Value) ?f64 {
    const x: f64 = switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return null,
    };
    return if (std.math.isFinite(x) and x > 0.0) x else null;
}

fn optNonNegF64(v: std.json.Value) ?f64 {
    const x: f64 = switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return null,
    };
    return if (std.math.isFinite(x) and x >= 0.0) x else null;
}

pub fn parseRopeScaling(
    ro: std.json.ObjectMap,
    rope_type: *RopeType,
    factor: *f64,
    low_f: *f64,
    high_f: *f64,
    orig_max: *f64,
    beta_fast: *f64,
    beta_slow: *f64,
    mscale: *f64,
    mscale_all_dim: *f64,
) void {
    const rt_val = ro.get("rope_type") orelse ro.get("type");
    if (rt_val) |rv| {
        if (rv == .string) {
            if (std.mem.eql(u8, rv.string, "llama3")) {
                rope_type.* = .llama3;
            } else if (std.mem.eql(u8, rv.string, "linear")) {
                rope_type.* = .linear;
            } else if (std.mem.eql(u8, rv.string, "yarn")) {
                rope_type.* = .yarn;
            }
        }
    }
    if (ro.get("factor")) |v| if (optPositiveF64(v)) |x| {
        factor.* = x;
    };
    if (ro.get("low_freq_factor")) |v| if (optPositiveF64(v)) |x| {
        low_f.* = x;
    };
    if (ro.get("high_freq_factor")) |v| if (optPositiveF64(v)) |x| {
        high_f.* = x;
    };
    if (ro.get("original_max_position_embeddings")) |v| if (optPositiveF64(v)) |x| {
        orig_max.* = x;
    };
    if (ro.get("beta_fast")) |v| if (optPositiveF64(v)) |x| {
        beta_fast.* = x;
    };
    if (ro.get("beta_slow")) |v| if (optPositiveF64(v)) |x| {
        beta_slow.* = x;
    };
    if (ro.get("mscale")) |v| if (optNonNegF64(v)) |x| {
        mscale.* = x;
    };
    if (ro.get("mscale_all_dim")) |v| if (optNonNegF64(v)) |x| {
        mscale_all_dim.* = x;
    };
}

pub fn addEos(cfg: *ModelConfig, id: u32) void {
    if (cfg.isEos(id) or cfg.eos_count >= max_eos) return;
    cfg.eos_ids[cfg.eos_count] = id;
    cfg.eos_count += 1;
}

pub fn getUsize(obj: std.json.ObjectMap, key: []const u8) error{InvalidConfig}!usize {
    const v = obj.get(key) orelse return error.InvalidConfig;
    if (v != .integer) return error.InvalidConfig;
    return std.math.cast(usize, v.integer) orelse error.InvalidConfig;
}

pub fn getUsizeOr(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    if (v != .integer) return fallback;
    return std.math.cast(usize, v.integer) orelse fallback;
}

pub fn asF64(v: std.json.Value) f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0,
    };
}

test "parseRopeScaling preserves positive defaults on malformed or non-positive values" {
    const a = std.testing.allocator;
    const raw =
        \\{"rope_type":"yarn","factor":"bad","low_freq_factor":false,"high_freq_factor":0,
        \\"original_max_position_embeddings":-1,"beta_fast":0,"beta_slow":"x","mscale":-2.0,"mscale_all_dim":"nope"}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();

    var rt: RopeType = .default;
    var factor: f64 = 1.0;
    var low_f: f64 = 1.0;
    var high_f: f64 = 4.0;
    var orig_max: f64 = 8192.0;
    var beta_fast: f64 = 32.0;
    var beta_slow: f64 = 1.0;
    var mscale: f64 = 0.0;
    var mscale_all: f64 = 0.0;
    parseRopeScaling(parsed.value.object, &rt, &factor, &low_f, &high_f, &orig_max, &beta_fast, &beta_slow, &mscale, &mscale_all);

    try std.testing.expectEqual(RopeType.yarn, rt);
    try std.testing.expectEqual(@as(f64, 1.0), factor);
    try std.testing.expectEqual(@as(f64, 1.0), low_f);
    try std.testing.expectEqual(@as(f64, 4.0), high_f);
    try std.testing.expectEqual(@as(f64, 8192.0), orig_max);
    try std.testing.expectEqual(@as(f64, 32.0), beta_fast);
    try std.testing.expectEqual(@as(f64, 1.0), beta_slow);
    try std.testing.expectEqual(@as(f64, 0.0), mscale);
    try std.testing.expectEqual(@as(f64, 0.0), mscale_all);

    // Valid positive scaling numbers and non-negative mscales still apply identically.
    const ok_raw =
        \\{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.5,"high_freq_factor":6.0,
        \\"original_max_position_embeddings":4096,"beta_fast":16,"beta_slow":2,"mscale":0.7,"mscale_all_dim":0}
    ;
    const ok_parsed = try std.json.parseFromSlice(std.json.Value, a, ok_raw, .{});
    defer ok_parsed.deinit();
    parseRopeScaling(ok_parsed.value.object, &rt, &factor, &low_f, &high_f, &orig_max, &beta_fast, &beta_slow, &mscale, &mscale_all);

    try std.testing.expectEqual(RopeType.llama3, rt);
    try std.testing.expectEqual(@as(f64, 8.0), factor);
    try std.testing.expectEqual(@as(f64, 1.5), low_f);
    try std.testing.expectEqual(@as(f64, 6.0), high_f);
    try std.testing.expectEqual(@as(f64, 4096.0), orig_max);
    try std.testing.expectEqual(@as(f64, 16.0), beta_fast);
    try std.testing.expectEqual(@as(f64, 2.0), beta_slow);
    try std.testing.expectEqual(@as(f64, 0.7), mscale);
    try std.testing.expectEqual(@as(f64, 0.0), mscale_all);

    // Non-finite floats also preserve defaults without poisoning downstream RoPE math.
    var nf_obj: std.json.ObjectMap = .empty;
    defer nf_obj.deinit(a);
    try nf_obj.put(a, "factor", .{ .float = std.math.inf(f64) });
    try nf_obj.put(a, "mscale", .{ .float = std.math.nan(f64) });
    parseRopeScaling(nf_obj, &rt, &factor, &low_f, &high_f, &orig_max, &beta_fast, &beta_slow, &mscale, &mscale_all);
    try std.testing.expectEqual(@as(f64, 8.0), factor);
    try std.testing.expectEqual(@as(f64, 0.7), mscale);

    // Oversized eos_count clamps cleanly instead of indexing past eos_ids.
    var cfg = ModelConfig{
        .hidden_size = 64,
        .intermediate_size = 128,
        .num_layers = 1,
        .vocab_size = 100,
        .num_heads = 2,
        .num_kv_heads = 2,
        .head_dim = 32,
        .rms_eps = 1e-5,
        .rope_dims = 32,
        .rope_theta = 10000.0,
        .eos_count = max_eos + 4,
    };
    cfg.eos_ids[0] = 7;
    try std.testing.expect(cfg.isEos(7));
    try std.testing.expect(!cfg.isEos(99));
}
