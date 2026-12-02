// HuggingFace config.json and GGUF parser for Qwen, Llama, Mistral, Gemma, DeepSeek, GLM, LFM2, Nemotron-H, and Ergo.
const std = @import("std");
const os = @import("os.zig");
const gguf = @import("gguf.zig");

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
    // Gated DeltaNet geometry
    gdn_k_heads: usize = 0,
    gdn_v_heads: usize = 0,
    gdn_k_dim: usize = 128,
    gdn_v_dim: usize = 128,
    conv_kernel: usize = 4,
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
        const bytes = try os.mapFile(a, path);
        defer os.unmapFile(bytes);
        return parseJsonBytes(a, bytes);
    }

    pub fn parseJsonBytes(a: std.mem.Allocator, bytes: []const u8) !ModelConfig {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        const tc = if (root.get("text_config")) |v| v.object else root;

        const num_layers = getUsize(tc, "num_hidden_layers");
        if (num_layers > max_layers) return error.TooManyLayers;

        const mtype = if (tc.get("model_type")) |mv| mv.string else "qwen3_5";
        const is_nemotron = std.mem.eql(u8, mtype, "nemotron_h");
        const is_ergo = std.mem.eql(u8, mtype, "ergo");
        const is_llama = std.mem.eql(u8, mtype, "llama");
        const is_mistral = std.mem.eql(u8, mtype, "mistral");
        const is_mixtral = std.mem.eql(u8, mtype, "mixtral");
        const is_qwen2 = std.mem.eql(u8, mtype, "qwen2");
        const is_qwen3 = std.mem.eql(u8, mtype, "qwen3");
        const is_qwen3_moe = std.mem.eql(u8, mtype, "qwen3_moe");
        const is_qwen35_moe = std.mem.eql(u8, mtype, "qwen3_5_moe") or
            std.mem.eql(u8, mtype, "qwen3_5_moe_text") or
            std.mem.eql(u8, mtype, "qwen3_next") or
            std.mem.eql(u8, mtype, "qwen3_6_moe") or
            std.mem.eql(u8, mtype, "qwen3_6_moe_text");
        const is_gemma2 = std.mem.eql(u8, mtype, "gemma2");
        const is_gemma3 = std.mem.eql(u8, mtype, "gemma3") or std.mem.eql(u8, mtype, "gemma3_text");
        const is_gemma4 = std.mem.eql(u8, mtype, "gemma4") or std.mem.eql(u8, mtype, "gemma4_text") or
            std.mem.eql(u8, mtype, "gemma4_unified") or std.mem.eql(u8, mtype, "gemma4_unified_text");
        const is_gemma = is_gemma2 or is_gemma3 or is_gemma4;
        const is_deepseek_v2 = std.mem.eql(u8, mtype, "deepseek_v2");
        const is_deepseek_v3 = std.mem.eql(u8, mtype, "deepseek_v3") or std.mem.eql(u8, mtype, "deepseek_v32");
        const is_glm4 = std.mem.eql(u8, mtype, "glm4") or std.mem.eql(u8, mtype, "glm");
        const is_glm4_moe = std.mem.eql(u8, mtype, "glm4_moe");
        const is_glm_mla = std.mem.eql(u8, mtype, "glm4_moe_lite") or std.mem.eql(u8, mtype, "glm_moe_dsa") or std.mem.eql(u8, mtype, "glm5");
        const is_mla = is_deepseek_v2 or is_deepseek_v3 or is_glm_mla;
        const is_glm = is_glm4 or is_glm4_moe or is_glm_mla;
        const is_lfm2 = std.mem.eql(u8, mtype, "lfm2") or std.mem.eql(u8, mtype, "lfm2_vl");
        const is_lfm2_moe = std.mem.eql(u8, mtype, "lfm2_moe");
        const is_lfm = is_lfm2 or is_lfm2_moe;
        const is_dense_attn = is_qwen2 or is_llama or is_mistral or is_mixtral or is_qwen3 or is_qwen3_moe or is_gemma or is_mla or is_glm or is_lfm;
        const arch: Arch = if (is_ergo) .ergo else if (is_nemotron) .nemotron_h else if (is_dense_attn) .qwen2_dense else .qwen35_hybrid;

        const hidden_size = getUsize(tc, "hidden_size");
        const num_heads = getUsize(tc, "num_attention_heads");
        const q_lora_rank: usize = if (is_mla) getUsizeOr(tc, "q_lora_rank", 0) else 0;
        const kv_lora_rank: usize = if (is_mla) getUsizeOr(tc, "kv_lora_rank", 512) else 0;
        const qk_nope_head_dim: usize = if (is_mla) getUsizeOr(tc, "qk_nope_head_dim", 128) else 0;
        const qk_rope_head_dim: usize = if (is_mla) getUsizeOr(tc, "qk_rope_head_dim", 64) else 0;
        const v_head_dim: usize = if (is_mla) getUsizeOr(tc, "v_head_dim", 128) else 0;
        const head_dim = if (is_mla) (qk_nope_head_dim + qk_rope_head_dim) else getUsizeOr(tc, "head_dim", hidden_size / num_heads);
        var rope_theta: f64 = if (is_ergo)
            1_000_000.0
        else if (is_nemotron or is_mistral or is_gemma2 or is_deepseek_v2 or is_deepseek_v3 or is_glm4 or is_glm4_moe)
            10_000.0
        else if (is_llama)
            500_000.0
        else if (is_dense_attn)
            1_000_000.0
        else
            10_000_000.0;
        var rope_local_theta: f64 = if (tc.get("rope_local_base_freq")) |v| asF64(v) else 10_000.0;
        var global_partial_rotary: f64 = if (is_gemma4) 0.25 else 1.0;
        var partial_rotary: f64 = if (is_glm4 or is_glm4_moe) 0.5 else if (is_dense_attn or is_nemotron or is_ergo) 1.0 else 0.25;
        var rope_type: RopeType = .default;
        var rope_factor: f64 = 1.0;
        var rope_low_freq_factor: f64 = 1.0;
        var rope_high_freq_factor: f64 = 4.0;
        var rope_orig_max_pos: f64 = 8192.0;
        var rope_beta_fast: f64 = 32.0;
        var rope_beta_slow: f64 = 1.0;
        var rope_mscale_cfg: f64 = 0.0;
        var rope_mscale_all_dim: f64 = 0.0;

        if (tc.get("rope_parameters")) |rp| {
            if (rp == .object) {
                const ro = rp.object;
                if (ro.get("full_attention")) |fa| {
                    if (fa == .object) {
                        if (fa.object.get("rope_theta")) |t| rope_theta = asF64(t);
                        if (fa.object.get("partial_rotary_factor")) |p| global_partial_rotary = asF64(p);
                        parseRopeScaling(fa.object, &rope_type, &rope_factor, &rope_low_freq_factor, &rope_high_freq_factor, &rope_orig_max_pos, &rope_beta_fast, &rope_beta_slow, &rope_mscale_cfg, &rope_mscale_all_dim);
                    }
                }
                if (ro.get("sliding_attention")) |sa| {
                    if (sa == .object) {
                        if (sa.object.get("rope_theta")) |t| rope_local_theta = asF64(t);
                    }
                }
                if (ro.get("rope_theta")) |t| rope_theta = asF64(t);
                if (ro.get("partial_rotary_factor")) |p| partial_rotary = asF64(p);
                parseRopeScaling(ro, &rope_type, &rope_factor, &rope_low_freq_factor, &rope_high_freq_factor, &rope_orig_max_pos, &rope_beta_fast, &rope_beta_slow, &rope_mscale_cfg, &rope_mscale_all_dim);
            }
        } else {
            if (tc.get("rope_theta")) |t| rope_theta = asF64(t);
            if (tc.get("partial_rotary_factor")) |p| partial_rotary = asF64(p);
        }
        if (tc.get("rope_scaling")) |rs| {
            if (rs == .object) {
                parseRopeScaling(rs.object, &rope_type, &rope_factor, &rope_low_freq_factor, &rope_high_freq_factor, &rope_orig_max_pos, &rope_beta_fast, &rope_beta_slow, &rope_mscale_cfg, &rope_mscale_all_dim);
            }
        }

        const rms_eps: f32 = @floatCast(if (tc.get("rms_norm_eps")) |e|
            asF64(e)
        else if (tc.get("layer_norm_epsilon")) |e|
            asF64(e)
        else if (tc.get("norm_eps")) |e|
            asF64(e)
        else if (is_ergo)
            @as(f64, 1e-12)
        else
            @as(f64, 1e-6));

        const is_swiglu_moe = is_mixtral or is_qwen3_moe or is_qwen35_moe or is_glm4_moe or is_lfm2_moe or
            (getUsizeOr(tc, "num_experts", 0) > 0 and !is_nemotron and !is_ergo) or
            (getUsizeOr(tc, "num_local_experts", 0) > 0 and !is_nemotron and !is_ergo) or
            (getUsizeOr(tc, "n_routed_experts", 0) > 0 and !is_nemotron and !is_ergo);
        const moe_style: MoeStyle = if (is_nemotron or is_ergo) .relu2_sigmoid else if (is_swiglu_moe) .swiglu_softmax else .none;
        const scoring_str = if (tc.get("scoring_func")) |v| (if (v == .string) v.string else "") else "";
        const moe_use_sigmoid = if (scoring_str.len > 0)
            std.mem.eql(u8, scoring_str, "sigmoid")
        else
            (is_ergo or is_deepseek_v3 or is_glm4_moe or is_glm_mla or is_lfm2_moe);
        const n_routed: usize = if (is_ergo)
            getUsizeOr(tc, "num_experts", getUsizeOr(tc, "n_routed_experts", getUsizeOr(tc, "num_local_experts", 256)))
        else if (is_nemotron)
            getUsizeOr(tc, "n_routed_experts", 128)
        else if (is_swiglu_moe)
            getUsizeOr(tc, "num_experts", getUsizeOr(tc, "num_local_experts", getUsizeOr(tc, "n_routed_experts", 0)))
        else
            0;
        const top_k: usize = if (is_ergo)
            getUsizeOr(tc, "num_experts_per_tok", getUsizeOr(tc, "top_k", 8))
        else if (is_nemotron)
            getUsizeOr(tc, "num_experts_per_tok", 6)
        else if (is_swiglu_moe)
            getUsizeOr(tc, "num_experts_per_tok", 2)
        else
            0;
        const moe_inter: usize = if (is_ergo)
            getUsizeOr(tc, "moe_intermediate_size", 4096)
        else if (is_nemotron)
            getUsizeOr(tc, "moe_intermediate_size", 1856)
        else if (is_swiglu_moe)
            getUsizeOr(tc, "moe_intermediate_size", getUsizeOr(tc, "intermediate_size", 0))
        else
            0;
        const n_sh_exp = getUsizeOr(tc, "n_shared_experts", 0);
        const shared_inter: usize = if (is_ergo)
            getUsizeOr(tc, "shared_intermediate_size", getUsizeOr(tc, "shared_expert_intermediate_size", getUsizeOr(tc, "moe_shared_expert_intermediate_size", 8192)))
        else if (is_nemotron)
            getUsizeOr(tc, "moe_shared_expert_intermediate_size", 3712)
        else if (is_swiglu_moe)
            getUsizeOr(tc, "shared_expert_intermediate_size", getUsizeOr(tc, "moe_shared_expert_intermediate_size", n_sh_exp * moe_inter))
        else
            0;

        // MLA YaRN mscale attention scaling and rotary scaling
        var mla_attn_scale: f32 = 0.0;
        var rope_mscale_val: f32 = 1.0;
        if (is_mla) {
            const q_hd_f: f64 = @floatFromInt(qk_nope_head_dim + qk_rope_head_dim);
            var mscale_all: f64 = 1.0;
            if (rope_mscale_all_dim > 0.0 and rope_factor > 1.0) {
                mscale_all = 0.1 * rope_mscale_all_dim * @log(rope_factor) + 1.0;
            }
            mla_attn_scale = @floatCast((1.0 / @sqrt(q_hd_f)) * mscale_all * mscale_all);
            if (rope_type == .yarn and rope_factor > 1.0 and rope_mscale_cfg > 0.0) {
                const ms = 0.1 * rope_mscale_cfg * @log(rope_factor) + 1.0;
                rope_mscale_val = @floatCast(ms / mscale_all);
            }
        }
        const rope_interleaved = if (is_mla or is_ergo)
            true
        else if (is_glm4)
            (if (tc.get("rope_traditional")) |v| (if (v == .bool) v.bool else true) else true)
        else
            false;
        const glm4_moe_qk_norm = is_glm4_moe and (if (tc.get("use_qk_norm")) |v| (v == .bool and v.bool) else false);

        const use_sw = if (tc.get("use_sliding_window")) |v| (v == .bool and v.bool) else (is_mistral or is_mixtral or is_gemma or is_ergo);
        const sw_val = if (use_sw) (if (is_ergo) getUsizeOr(tc, "local_attention_window", getUsizeOr(tc, "sliding_window", 512)) else getUsizeOr(tc, "sliding_window", if (is_gemma2) 4096 else if (is_gemma) 1024 else 0)) else 0;
        const global_attn_scale: f32 = if (tc.get("global_attention_scale")) |v| (if (v == .null) 1.0 else @floatCast(asF64(v))) else 1.0;
        const embed_scale: f32 = if (is_gemma) blk: {
            const raw_s: f32 = @sqrt(@as(f32, @floatFromInt(hidden_size)));
            const bits_u: u32 = @bitCast(raw_s);
            break :blk @bitCast((bits_u +% 0x7FFF +% ((bits_u >> 16) & 1)) & 0xFFFF0000);
        } else 1.0;
        const q_pre_scalar: f32 = if (is_gemma4)
            1.0
        else if (tc.get("query_pre_attn_scalar")) |v|
            (if (v == .null) 0.0 else @floatCast(asF64(v)))
        else
            0.0;
        const final_cap: f32 = if (tc.get("final_logit_softcapping")) |v|
            (if (v == .null) 0.0 else @floatCast(asF64(v)))
        else if (is_gemma2 or is_gemma4)
            30.0
        else
            0.0;
        const attn_cap: f32 = if (tc.get("attn_logit_softcapping")) |v|
            (if (v == .null) 0.0 else @floatCast(asF64(v)))
        else if (is_gemma2)
            50.0
        else
            0.0;
        const act_str = if (tc.get("hidden_activation")) |v| (if (v == .string) v.string else "") else if (tc.get("hidden_act")) |v| (if (v == .string) v.string else "") else "";
        const use_geglu = is_gemma or std.mem.indexOf(u8, act_str, "gelu") != null;
        const global_hd: usize = if (is_gemma4) getUsizeOr(tc, "global_head_dim", 512) else head_dim;
        const num_kv_h = getUsizeOr(tc, "num_key_value_heads", num_heads);
        const global_kv_h: usize = if (is_gemma4) getUsizeOr(tc, "num_global_key_value_heads", num_kv_h) else num_kv_h;

        // LFM2 optional auto_adjust_ff_dim intermediate size calculation
        var inter_size: usize = if (is_ergo) getUsizeOr(tc, "first_dense_intermediate_size", getUsizeOr(tc, "intermediate_size", 32768)) else getUsizeOr(tc, "intermediate_size", getUsizeOr(tc, "block_ff_dim", moe_inter));
        if (is_lfm2) {
            const auto_adj = if (tc.get("block_auto_adjust_ff_dim")) |v| (v == .bool and v.bool) else false;
            if (auto_adj) {
                var ff_dim: usize = (2 * getUsizeOr(tc, "block_ff_dim", inter_size)) / 3;
                if (tc.get("block_ffn_dim_multiplier")) |mv| {
                    if (mv != .null) ff_dim = @intFromFloat(asF64(mv) * @as(f64, @floatFromInt(ff_dim)));
                }
                const mult_of = @max(@as(usize, 1), getUsizeOr(tc, "block_multiple_of", 256));
                inter_size = mult_of * ((ff_dim + mult_of - 1) / mult_of);
            }
        }

        const bos_val = tc.get("bos_token_id") orelse root.get("bos_token_id");

        var cfg = ModelConfig{
            .arch = arch,
            .hidden_size = hidden_size,
            .intermediate_size = inter_size,
            .num_layers = num_layers,
            .vocab_size = getUsize(tc, "vocab_size"),
            .num_heads = num_heads,
            .num_kv_heads = num_kv_h,
            .head_dim = head_dim,
            .gdn_k_heads = if (arch == .qwen35_hybrid) getUsizeOr(tc, "linear_num_key_heads", 16) else 0,
            .gdn_v_heads = if (arch == .qwen35_hybrid) getUsizeOr(tc, "linear_num_value_heads", 16) else 0,
            .gdn_k_dim = getUsizeOr(tc, "linear_key_head_dim", 128),
            .gdn_v_dim = getUsizeOr(tc, "linear_value_head_dim", 128),
            .conv_kernel = if (is_nemotron) getUsizeOr(tc, "conv_kernel", 4) else getUsizeOr(tc, "linear_conv_kernel_dim", 4),
            .mamba_num_heads = if (is_nemotron) getUsizeOr(tc, "mamba_num_heads", 64) else 0,
            .mamba_head_dim = if (is_nemotron) getUsizeOr(tc, "mamba_head_dim", 64) else 0,
            .ssm_state_size = if (is_nemotron) getUsizeOr(tc, "ssm_state_size", 128) else 0,
            .mamba_n_groups = if (is_nemotron) getUsizeOr(tc, "n_groups", 8) else 0,
            .moe_style = moe_style,
            .moe_use_sigmoid = moe_use_sigmoid,
            .n_routed_experts = n_routed,
            .num_experts_per_tok = top_k,
            .moe_intermediate_size = moe_inter,
            .moe_shared_intermediate_size = shared_inter,
            .has_shared_expert = shared_inter > 0,
            .shared_expert_gated = is_qwen35_moe,
            .routed_scaling_factor = if (tc.get("routed_scaling_factor")) |v| @floatCast(asF64(v)) else (if (is_ergo) @as(f32, 2.8284271247461903) else 1.0),
            .norm_topk_prob = if (tc.get("norm_topk_prob")) |v| (if (v == .bool) v.bool else true) else true,
            .n_group = getUsizeOr(tc, "n_group", 0),
            .topk_group = getUsizeOr(tc, "topk_group", 0),
            .use_mla = is_mla,
            .q_lora_rank = q_lora_rank,
            .kv_lora_rank = kv_lora_rank,
            .qk_nope_head_dim = qk_nope_head_dim,
            .qk_rope_head_dim = qk_rope_head_dim,
            .v_head_dim = v_head_dim,
            .mla_attn_scale = mla_attn_scale,
            .num_nextn_predict_layers = getUsizeOr(tc, "num_nextn_predict_layers", 0),
            .rms_eps = rms_eps,
            .rope_dims = if (is_mla) qk_rope_head_dim else @intFromFloat(@round(@as(f64, @floatFromInt(head_dim)) * partial_rotary)),
            .rope_theta = rope_theta,
            .use_rope = !is_nemotron,
            .rope_interleaved = rope_interleaved,
            .rope_mscale = rope_mscale_val,
            .rope_type = rope_type,
            .rope_factor = rope_factor,
            .rope_low_freq_factor = rope_low_freq_factor,
            .rope_high_freq_factor = rope_high_freq_factor,
            .rope_orig_max_pos = rope_orig_max_pos,
            .rope_beta_fast = rope_beta_fast,
            .rope_beta_slow = rope_beta_slow,
            .sliding_window = sw_val,
            .attn_softcap = attn_cap,
            .final_logit_softcap = final_cap,
            .is_gemma = is_gemma,
            .is_gemma4 = is_gemma4,
            .glm4_post_norms = is_glm4,
            .is_lfm = is_lfm,
            .is_ergo = is_ergo,
            .global_attention_scale = global_attn_scale,
            .conv_l_cache = getUsizeOr(tc, "conv_L_cache", 3),
            .conv_bias = if (tc.get("conv_bias")) |v| (v == .bool and v.bool) else false,
            .embed_scale = embed_scale,
            .query_pre_attn_scalar = q_pre_scalar,
            .rms_norm_add_one = is_gemma2 or is_gemma3,
            .has_post_norms = is_gemma or is_glm4 or is_ergo,
            .use_geglu = use_geglu,
            .has_v_norm = is_gemma4,
            .has_dual_rope = is_gemma3 or is_gemma4,
            .rope_local_theta = rope_local_theta,
            .global_head_dim = global_hd,
            .global_kv_heads = global_kv_h,
            .global_partial_rotary = global_partial_rotary,
            .tie_word_embeddings = if (tc.get("tie_word_embeddings")) |v| v.bool else (if (root.get("tie_word_embeddings")) |v| v.bool else (is_gemma or is_lfm)),
            .attn_output_gate = if (arch == .qwen35_hybrid) (if (tc.get("attn_output_gate")) |v| v.bool else true) else false,
            .has_qk_norm = (arch == .qwen35_hybrid) or is_ergo or is_qwen3 or is_qwen3_moe or is_gemma3 or is_gemma4 or glm4_moe_qk_norm or is_lfm,
            .has_qkv_bias = if (tc.get("attention_bias")) |v| (v == .bool and v.bool) else (is_qwen2 or is_glm4),
            .bos_token_id = if (bos_val) |v| (if (v == .integer) @as(u32, @intCast(v.integer)) else null) else (if (is_ergo) @as(?u32, 2) else null),
            .max_position = getUsizeOr(tc, "max_position_embeddings", if (is_ergo) 1048576 else 262144),
        };

        // Per-layer sliding vs global attention schedule
        const k_eq_v_global = if (tc.get("attention_k_eq_v")) |v| (v == .bool and v.bool) else false;
        const sw_pattern = getUsizeOr(tc, "sliding_window_pattern", if (is_gemma2) 2 else 6);
        for (0..num_layers) |li| {
            cfg.layer_head_dim[li] = head_dim;
            cfg.layer_kv_heads[li] = num_kv_h;
            if (is_ergo) {
                const is_local = if (tc.get("layer_types")) |lt|
                    (li < lt.array.items.len and !std.mem.eql(u8, lt.array.items[li].string, "full_attention"))
                else
                    ((li + 1) % 4 != 0);
                cfg.layer_is_sliding[li] = is_local;
                cfg.layer_has_nope[li] = !is_local;
            } else if (is_gemma) {
                const is_sliding = if (tc.get("layer_types")) |lt|
                    (li < lt.array.items.len and std.mem.eql(u8, lt.array.items[li].string, "sliding_attention"))
                else if (is_gemma2)
                    (li % 2 == 0)
                else
                    ((li + 1) % sw_pattern != 0);
                cfg.layer_is_sliding[li] = is_sliding;
                if (is_gemma4 and !is_sliding) {
                    cfg.layer_head_dim[li] = global_hd;
                    cfg.layer_kv_heads[li] = global_kv_h;
                    cfg.layer_k_eq_v[li] = k_eq_v_global;
                }
            } else if (sw_val > 0) {
                cfg.layer_is_sliding[li] = true;
            }
        }

        if (is_ergo) {
            const first_k_dense = getUsizeOr(tc, "first_k_dense_replace", getUsizeOr(tc, "num_dense_layers", 1));
            for (0..num_layers) |li| {
                cfg.layer_is_moe[li] = (li >= first_k_dense);
            }
        } else if (moe_style == .swiglu_softmax) {
            const first_k_dense = getUsizeOr(tc, "first_k_dense_replace", getUsizeOr(tc, "num_dense_layers", 0));
            const moe_freq = @max(@as(usize, 1), getUsizeOr(tc, "moe_layer_freq", getUsizeOr(tc, "decoder_sparse_step", 1)));
            for (0..num_layers) |li| {
                cfg.layer_is_moe[li] = (li >= first_k_dense) and
                    (if (is_mla or is_glm4_moe or is_lfm2_moe) (li % moe_freq == 0) else ((li + 1) % moe_freq == 0));
            }
            if (tc.get("mlp_only_layers")) |mol| {
                if (mol == .array) {
                    for (mol.array.items) |item| {
                        const idx: usize = @intCast(item.integer);
                        if (idx < num_layers) cfg.layer_is_moe[idx] = false;
                    }
                }
            }
        }

        if (tc.get("time_step_limit")) |tsl| {
            if (tsl == .array and tsl.array.items.len >= 2) {
                cfg.dt_min = @floatCast(asF64(tsl.array.items[0]));
                cfg.dt_max = @floatCast(asF64(tsl.array.items[1]));
            }
        }

        const qv_opt = root.get("quantization") orelse root.get("quantization_config") orelse tc.get("quantization") orelse tc.get("quantization_config");
        if (qv_opt) |qv| {
            if (qv == .object) {
                const qo = qv.object;
                cfg.has_quant_config = true;
                cfg.bits = getUsizeOr(qo, "bits", 4);
                cfg.group_size = getUsizeOr(qo, "group_size", 64);
                if (qo.get("mode")) |mv| {
                    if (mv == .string) {
                        if (std.mem.eql(u8, mv.string, "tfq3")) {
                            cfg.quant_format = .tfq3;
                        } else if (std.mem.eql(u8, mv.string, "tfq5")) {
                            cfg.quant_format = .tfq5;
                        }
                    }
                }
            }
        } else {
            cfg.quant_format = .bf16;
        }

        // Layer schedule
        if (is_nemotron) {
            if (tc.get("layers_block_type")) |lbt| {
                for (lbt.array.items, 0..) |item, i| {
                    if (i >= num_layers) break;
                    const s = item.string;
                    cfg.layer_kinds[i] = if (std.mem.eql(u8, s, "mamba"))
                        .mamba
                    else if (std.mem.eql(u8, s, "moe"))
                        .moe
                    else
                        .full;
                }
            } else if (tc.get("hybrid_override_pattern")) |hop| {
                switch (hop) {
                    .string => |pat| {
                        for (pat, 0..) |ch, i| {
                            if (i >= num_layers) break;
                            cfg.layer_kinds[i] = if (ch == 'M') .mamba else if (ch == 'E') .moe else .full;
                        }
                    },
                    .array => |arr| {
                        for (arr.items, 0..) |item, i| {
                            if (i >= num_layers) break;
                            const ch = item.string[0];
                            cfg.layer_kinds[i] = if (ch == 'M') .mamba else if (ch == 'E') .moe else .full;
                        }
                    },
                    else => {},
                }
            }
        } else if (is_lfm) {
            for (0..num_layers) |i| cfg.layer_kinds[i] = .short_conv;
            if (tc.get("layer_types")) |lt| {
                if (lt == .array) {
                    for (lt.array.items, 0..) |item, i| {
                        if (i >= num_layers) break;
                        cfg.layer_kinds[i] = if (std.mem.eql(u8, item.string, "full_attention")) .full else .short_conv;
                    }
                }
            } else if (tc.get("full_attn_idxs")) |fi| {
                if (fi == .array) {
                    for (fi.array.items) |item| {
                        const idx: usize = @intCast(item.integer);
                        if (idx < num_layers) cfg.layer_kinds[idx] = .full;
                    }
                }
            }
        } else if (is_dense_attn or is_ergo) {
            for (0..num_layers) |i| cfg.layer_kinds[i] = .full;
        } else if (tc.get("layer_types")) |lt| {
            for (lt.array.items, 0..) |item, i| {
                if (i >= num_layers) break;
                cfg.layer_kinds[i] = if (std.mem.eql(u8, item.string, "full_attention")) .full else .linear;
            }
        } else {
            const interval = getUsizeOr(tc, "full_attention_interval", 4);
            for (0..num_layers) |i| {
                cfg.layer_kinds[i] = if ((i + 1) % interval == 0) .full else .linear;
            }
        }

        // EOS token IDs
        if (tc.get("eos_token_id") orelse root.get("eos_token_id")) |ev| {
            switch (ev) {
                .integer => |id| addEos(&cfg, @intCast(id)),
                .array => |arr| {
                    for (arr.items) |item| addEos(&cfg, @intCast(item.integer));
                },
                else => {},
            }
        }
        if (is_ergo) {
            if (cfg.eos_count == 0) {
                addEos(&cfg, 1);
                addEos(&cfg, 248);
            }
        } else if (is_nemotron) {
            addEos(&cfg, 2);
            addEos(&cfg, 11);
        } else if (is_qwen2 or is_qwen3 or is_qwen3_moe) {
            addEos(&cfg, 151645);
        } else if (is_llama) {
            if (cfg.eos_count == 0) addEos(&cfg, 128001);
            if (cfg.vocab_size > 128009) addEos(&cfg, 128009);
        } else if (is_mistral or is_mixtral) {
            if (cfg.eos_count == 0) addEos(&cfg, 2);
        } else if (is_gemma) {
            if (cfg.eos_count == 0) addEos(&cfg, 1);
            if (cfg.vocab_size > 106) addEos(&cfg, 106);
        } else if (is_deepseek_v2 or is_deepseek_v3) {
            if (cfg.eos_count == 0) addEos(&cfg, 1);
        } else if (is_glm) {
            if (cfg.eos_count == 0) addEos(&cfg, 151329);
        } else {
            addEos(&cfg, 248046);
            addEos(&cfg, 248044);
        }

        return cfg;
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
        _ = a;
        const arch_str = gf.getString("general.architecture") orelse return error.UnsupportedArchitecture;
        if (gguf.isInkling2Arch(arch_str)) return error.UnsupportedArchitecture;

        const is_llama = std.mem.eql(u8, arch_str, "llama");
        const is_mistral = std.mem.eql(u8, arch_str, "mistral");
        const is_qwen2 = std.mem.eql(u8, arch_str, "qwen2");
        const is_qwen3 = std.mem.eql(u8, arch_str, "qwen3");
        const is_qwen3moe = std.mem.eql(u8, arch_str, "qwen3moe");
        const is_gemma1 = std.mem.eql(u8, arch_str, "gemma");
        const is_gemma2 = std.mem.eql(u8, arch_str, "gemma2");
        const is_gemma3 = std.mem.eql(u8, arch_str, "gemma3");
        const is_qwen = is_qwen2 or is_qwen3 or is_qwen3moe;
        const is_gemma = is_gemma1 or is_gemma2 or is_gemma3;
        if (!(is_llama or is_mistral or is_qwen or is_gemma)) return error.UnsupportedArchitecture;

        const num_layers = ggufUsize(gf, arch_str, "block_count") orelse return error.MissingMetadata;
        if (num_layers == 0) return error.InvalidMetadata;
        if (num_layers > max_layers) return error.TooManyLayers;

        const hidden_size = ggufUsize(gf, arch_str, "embedding_length") orelse return error.MissingMetadata;
        if (hidden_size == 0) return error.InvalidMetadata;

        const ff_len = ggufUsize(gf, arch_str, "feed_forward_length") orelse 0;
        const exp_ff_len = ggufUsize(gf, arch_str, "expert_feed_forward_length") orelse 0;
        const intermediate_size = if (ff_len > 0) ff_len else if (exp_ff_len > 0) exp_ff_len else return error.MissingMetadata;

        const num_heads = ggufUsize(gf, arch_str, "attention.head_count") orelse return error.MissingMetadata;
        if (num_heads == 0) return error.InvalidMetadata;
        const num_kv_heads = ggufUsize(gf, arch_str, "attention.head_count_kv") orelse num_heads;
        if (num_kv_heads == 0) return error.InvalidMetadata;
        const key_len = ggufUsize(gf, arch_str, "attention.key_length") orelse 0;
        const head_dim = if (key_len > 0) key_len else (hidden_size / num_heads);
        if (head_dim == 0) return error.InvalidMetadata;

        const vocab_size: usize = blk: {
            if (ggufUsize(gf, arch_str, "vocab_size")) |v| {
                if (v > 0) break :blk v;
            }
            if (gf.tokens_loc) |tl| {
                if (tl.count > 0) break :blk @intCast(tl.count);
            }
            if (gf.getTensor("token_embd.weight")) |t| {
                if (t.n_dims >= 2 and t.dims[1] > 0) break :blk @intCast(t.dims[1]);
            }
            return error.MissingMetadata;
        };

        const max_position = ggufUsize(gf, arch_str, "context_length") orelse 8192;
        const default_eps: f32 = if (is_llama or is_mistral) 1e-5 else 1e-6;
        const rms_eps: f32 = ggufF32(gf, arch_str, "attention.layer_norm_rms_epsilon") orelse default_eps;

        const default_theta: f64 = if (is_llama and vocab_size >= 128_000)
            500_000.0
        else if (is_qwen or is_gemma3)
            1_000_000.0
        else
            10_000.0;
        const rope_theta: f64 = ggufF64(gf, arch_str, "rope.freq_base") orelse default_theta;
        const rope_dims_raw = ggufUsize(gf, arch_str, "rope.dimension_count") orelse 0;
        const rope_dims: usize = if (rope_dims_raw > 0) rope_dims_raw else head_dim;
        const rope_interleaved = is_llama or is_mistral;

        var rope_type: RopeType = .default;
        if (ggufString(gf, arch_str, "rope.scaling.type")) |st| {
            if (std.mem.eql(u8, st, "linear")) {
                rope_type = .linear;
            } else if (std.mem.eql(u8, st, "yarn")) {
                rope_type = .yarn;
            } else if (std.mem.eql(u8, st, "llama3")) {
                rope_type = .llama3;
            }
        }
        const rope_factor: f64 = ggufF64(gf, arch_str, "rope.scaling.factor") orelse 1.0;
        const rope_orig_max_pos: f64 = ggufF64(gf, arch_str, "rope.scaling.original_context_length") orelse 8192.0;

        const embed_scale: f32 = if (is_gemma) blk: {
            const raw_s: f32 = @sqrt(@as(f32, @floatFromInt(hidden_size)));
            const bits_u: u32 = @bitCast(raw_s);
            break :blk @bitCast((bits_u +% 0x7FFF +% ((bits_u >> 16) & 1)) & 0xFFFF0000);
        } else 1.0;

        const has_post_norms = is_gemma2 or is_gemma3 or (gf.getTensor("blk.0.post_attention_norm.weight") != null);
        const attn_softcap: f32 = ggufF32(gf, arch_str, "attn_logit_softcapping") orelse (if (is_gemma2) @as(f32, 50.0) else @as(f32, 0.0));
        const final_logit_softcap: f32 = ggufF32(gf, arch_str, "final_logit_softcapping") orelse (if (is_gemma2) @as(f32, 30.0) else @as(f32, 0.0));
        const sliding_window: usize = ggufUsize(gf, arch_str, "attention.sliding_window") orelse (if (is_gemma2) 4096 else if (is_gemma3) 1024 else 0);
        const rope_local_theta: f64 = ggufF64(gf, arch_str, "rope.local_freq_base") orelse 10_000.0;
        const query_pre_attn_scalar: f32 = ggufF32(gf, arch_str, "attention.query_pre_attn_scalar") orelse
            (if (is_gemma2 and hidden_size == 4608 and num_heads == 32) @as(f32, 144.0) else @as(f32, 0.0));

        const has_qk_norm = gf.getTensor("blk.0.attn_q_norm.weight") != null;
        const has_qkv_bias = gf.getTensor("blk.0.attn_q.bias") != null;
        const tie_word_embeddings = gf.getTensor("output.weight") == null;

        const n_routed_experts: usize = ggufUsize(gf, arch_str, "expert_count") orelse 0;
        const num_experts_per_tok: usize = ggufUsize(gf, arch_str, "expert_used_count") orelse 0;
        const moe_intermediate_size: usize = if (n_routed_experts > 0)
            (if (exp_ff_len > 0) exp_ff_len else intermediate_size)
        else
            0;
        const moe_style: MoeStyle = if (n_routed_experts > 0) .swiglu_softmax else .none;

        var cfg = ModelConfig{
            .arch = .qwen2_dense,
            .hidden_size = hidden_size,
            .intermediate_size = intermediate_size,
            .num_layers = num_layers,
            .vocab_size = vocab_size,
            .num_heads = num_heads,
            .num_kv_heads = num_kv_heads,
            .head_dim = head_dim,
            .moe_style = moe_style,
            .n_routed_experts = n_routed_experts,
            .num_experts_per_tok = num_experts_per_tok,
            .moe_intermediate_size = moe_intermediate_size,
            .norm_topk_prob = true,
            .rms_eps = rms_eps,
            .rope_dims = rope_dims,
            .rope_theta = rope_theta,
            .use_rope = true,
            .rope_interleaved = rope_interleaved,
            .rope_type = rope_type,
            .rope_factor = rope_factor,
            .rope_orig_max_pos = rope_orig_max_pos,
            .sliding_window = sliding_window,
            .attn_softcap = attn_softcap,
            .final_logit_softcap = final_logit_softcap,
            .is_gemma = is_gemma,
            .embed_scale = embed_scale,
            .query_pre_attn_scalar = query_pre_attn_scalar,
            .rms_norm_add_one = false,
            .has_post_norms = has_post_norms,
            .use_geglu = is_gemma,
            .has_dual_rope = is_gemma3,
            .rope_local_theta = rope_local_theta,
            .global_head_dim = head_dim,
            .global_kv_heads = num_kv_heads,
            .tie_word_embeddings = tie_word_embeddings,
            .attn_output_gate = false,
            .has_qk_norm = has_qk_norm,
            .has_qkv_bias = has_qkv_bias,
            .bos_token_id = gf.getU32("tokenizer.ggml.bos_token_id"),
            .max_position = max_position,
        };

        for (0..num_layers) |li| {
            cfg.layer_kinds[li] = .full;
            cfg.layer_head_dim[li] = head_dim;
            cfg.layer_kv_heads[li] = num_kv_heads;
            cfg.layer_is_sliding[li] = if (is_gemma2)
                (li % 2 == 0)
            else if (is_gemma3)
                ((li + 1) % 6 != 0)
            else
                (sliding_window > 0);
        }

        if (n_routed_experts > 0) {
            var has_any_router = false;
            var tbuf: [64]u8 = undefined;
            for (0..num_layers) |li| {
                const tname = std.fmt.bufPrint(&tbuf, "blk.{d}.ffn_gate_inp.weight", .{li}) catch "";
                if (gf.getTensor(tname) != null) {
                    has_any_router = true;
                    break;
                }
            }
            for (0..num_layers) |li| {
                if (has_any_router) {
                    const tname = std.fmt.bufPrint(&tbuf, "blk.{d}.ffn_gate_inp.weight", .{li}) catch "";
                    cfg.layer_is_moe[li] = gf.getTensor(tname) != null;
                } else {
                    cfg.layer_is_moe[li] = true;
                }
            }
        }

        if (gf.getU32("tokenizer.ggml.eos_token_id")) |id| addEos(&cfg, id);
        if (gf.getU32("tokenizer.ggml.eot_token_id")) |id| addEos(&cfg, id);
        if (is_qwen) {
            addEos(&cfg, 151645);
        } else if (is_llama) {
            if (cfg.eos_count == 0) addEos(&cfg, 128001);
            if (cfg.vocab_size > 128009) addEos(&cfg, 128009);
        } else if (is_mistral) {
            if (cfg.eos_count == 0) addEos(&cfg, 2);
        } else if (is_gemma) {
            if (cfg.eos_count == 0) addEos(&cfg, 1);
            if (cfg.vocab_size > 106) addEos(&cfg, 106);
        }

        return cfg;
    }
};

fn parseRopeScaling(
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
    if (ro.get("factor")) |v| if (v != .null) {
        factor.* = asF64(v);
    };
    if (ro.get("low_freq_factor")) |v| if (v != .null) {
        low_f.* = asF64(v);
    };
    if (ro.get("high_freq_factor")) |v| if (v != .null) {
        high_f.* = asF64(v);
    };
    if (ro.get("original_max_position_embeddings")) |v| if (v != .null) {
        orig_max.* = asF64(v);
    };
    if (ro.get("beta_fast")) |v| if (v != .null) {
        beta_fast.* = asF64(v);
    };
    if (ro.get("beta_slow")) |v| if (v != .null) {
        beta_slow.* = asF64(v);
    };
    if (ro.get("mscale")) |v| if (v != .null) {
        mscale.* = asF64(v);
    };
    if (ro.get("mscale_all_dim")) |v| if (v != .null) {
        mscale_all_dim.* = asF64(v);
    };
}

fn addEos(cfg: *ModelConfig, id: u32) void {
    if (cfg.isEos(id) or cfg.eos_count >= max_eos) return;
    cfg.eos_ids[cfg.eos_count] = id;
    cfg.eos_count += 1;
}

fn getUsize(obj: std.json.ObjectMap, key: []const u8) usize {
    return @intCast(obj.get(key).?.integer);
}

fn getUsizeOr(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    if (v == .null) return fallback;
    return @intCast(v.integer);
}

fn asF64(v: std.json.Value) f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0,
    };
}

fn ggufKey(buf: []u8, arch: []const u8, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ arch, suffix }) catch "";
}

fn ggufUsize(gf: *const gguf.GgufFile, arch: []const u8, suffix: []const u8) ?usize {
    var buf: [128]u8 = undefined;
    const v = gf.getU32(ggufKey(&buf, arch, suffix)) orelse return null;
    return @intCast(v);
}

fn ggufF32(gf: *const gguf.GgufFile, arch: []const u8, suffix: []const u8) ?f32 {
    var buf: [128]u8 = undefined;
    return gf.getF32(ggufKey(&buf, arch, suffix));
}

fn ggufF64(gf: *const gguf.GgufFile, arch: []const u8, suffix: []const u8) ?f64 {
    var buf: [128]u8 = undefined;
    return gf.getF64(ggufKey(&buf, arch, suffix));
}

fn ggufString(gf: *const gguf.GgufFile, arch: []const u8, suffix: []const u8) ?[]const u8 {
    var buf: [128]u8 = undefined;
    return gf.getString(ggufKey(&buf, arch, suffix));
}

const TestGgufKv = union(enum) {
    str: []const u8,
    u32_v: u32,
    f32_v: f32,
    f64_v: f64,
    tokens: []const []const u8,
};

const TestGgufEntry = struct {
    key: []const u8,
    val: TestGgufKv,
};

const TestGgufTensor = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64 = .{ 1, 1, 1, 1 },
};

fn testAppendInt(a: std.mem.Allocator, buf: *std.ArrayList(u8), comptime T: type, val: T) !void {
    var raw: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &raw, val, .little);
    try buf.appendSlice(a, &raw);
}

fn testAppendStr(a: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
    try testAppendInt(a, buf, u64, s.len);
    try buf.appendSlice(a, s);
}

fn writeSyntheticGguf(
    a: std.mem.Allocator,
    path: []const u8,
    kvs: []const TestGgufEntry,
    tensors: []const TestGgufTensor,
) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.appendSlice(a, "GGUF");
    try testAppendInt(a, &buf, u32, 3);
    try testAppendInt(a, &buf, u64, tensors.len);
    try testAppendInt(a, &buf, u64, kvs.len);

    for (kvs) |kv| {
        try testAppendStr(a, &buf, kv.key);
        switch (kv.val) {
            .str => |s| {
                try testAppendInt(a, &buf, u32, 8);
                try testAppendStr(a, &buf, s);
            },
            .u32_v => |v| {
                try testAppendInt(a, &buf, u32, 4);
                try testAppendInt(a, &buf, u32, v);
            },
            .f32_v => |v| {
                try testAppendInt(a, &buf, u32, 6);
                try testAppendInt(a, &buf, u32, @bitCast(v));
            },
            .f64_v => |v| {
                try testAppendInt(a, &buf, u32, 12);
                try testAppendInt(a, &buf, u64, @bitCast(v));
            },
            .tokens => |toks| {
                try testAppendInt(a, &buf, u32, 9);
                try testAppendInt(a, &buf, u32, 8);
                try testAppendInt(a, &buf, u64, toks.len);
                for (toks) |t| try testAppendStr(a, &buf, t);
            },
        }
    }

    var total_data: u64 = 0;
    for (tensors) |t| {
        try testAppendStr(a, &buf, t.name);
        try testAppendInt(a, &buf, u32, t.n_dims);
        var elems: u64 = 1;
        for (0..t.n_dims) |d| {
            try testAppendInt(a, &buf, u64, t.dims[d]);
            elems *= t.dims[d];
        }
        // Use F16 (ggml_type = 1) to keep synthetic tensor buffers tiny.
        try testAppendInt(a, &buf, u32, 1);
        try testAppendInt(a, &buf, u64, total_data);
        total_data = std.mem.alignForward(u64, total_data + elems * 2, 32);
    }

    while (buf.items.len % 32 != 0) try buf.append(a, 0);
    if (total_data > 0) {
        const start = buf.items.len;
        try buf.resize(a, start + @as(usize, @intCast(total_data)));
        @memset(buf.items[start..], 0);
    }

    try os.writeFile(a, path, buf.items);
}

fn deleteTempFile(a: std.mem.Allocator, path: []const u8) void {
    const z = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(z);
    if (@import("builtin").os.tag != .windows) _ = std.c.unlink(z.ptr);
}

test "loadFromGguf Llama-3, Qwen2.5, Qwen3, Gemma2, Gemma3, Mistral, Mixtral, Qwen3MoE, and errors" {
    const a = std.testing.allocator;
    const cache_dir = try os.getCacheDir(a);
    defer a.free(cache_dir);
    os.ensureDir(a, cache_dir);

    const path = try std.fs.path.join(a, &.{ cache_dir, "vktf_config_gguf_test.gguf" });
    defer a.free(path);
    defer deleteTempFile(a, path);

    // 1. Llama-3 with llama3 RoPE scaling and untied output.weight.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "llama" } },
        .{ .key = "llama.block_count", .val = .{ .u32_v = 32 } },
        .{ .key = "llama.embedding_length", .val = .{ .u32_v = 4096 } },
        .{ .key = "llama.feed_forward_length", .val = .{ .u32_v = 14336 } },
        .{ .key = "llama.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "llama.attention.head_count_kv", .val = .{ .u32_v = 8 } },
        .{ .key = "llama.vocab_size", .val = .{ .u32_v = 128256 } },
        .{ .key = "llama.context_length", .val = .{ .u32_v = 131072 } },
        .{ .key = "llama.rope.scaling.type", .val = .{ .str = "llama3" } },
        .{ .key = "llama.rope.scaling.factor", .val = .{ .f32_v = 8.0 } },
        .{ .key = "llama.rope.scaling.original_context_length", .val = .{ .u32_v = 8192 } },
        .{ .key = "tokenizer.ggml.bos_token_id", .val = .{ .u32_v = 128000 } },
        .{ .key = "tokenizer.ggml.eos_token_id", .val = .{ .u32_v = 128001 } },
    }, &.{
        .{ .name = "output.weight", .n_dims = 2, .dims = .{ 4, 4, 1, 1 } },
    });
    const llama_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expectEqual(Arch.qwen2_dense, llama_cfg.arch);
    try std.testing.expectEqual(@as(usize, 32), llama_cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 4096), llama_cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 14336), llama_cfg.intermediate_size);
    try std.testing.expectEqual(@as(usize, 32), llama_cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 8), llama_cfg.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 128), llama_cfg.head_dim);
    try std.testing.expectEqual(@as(usize, 128256), llama_cfg.vocab_size);
    try std.testing.expectEqual(@as(usize, 131072), llama_cfg.max_position);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), llama_cfg.rms_eps, 1e-8);
    try std.testing.expectEqual(@as(f64, 500_000.0), llama_cfg.rope_theta);
    try std.testing.expectEqual(@as(usize, 128), llama_cfg.rope_dims);
    try std.testing.expect(llama_cfg.rope_interleaved);
    try std.testing.expectEqual(RopeType.llama3, llama_cfg.rope_type);
    try std.testing.expectEqual(@as(f64, 8.0), llama_cfg.rope_factor);
    try std.testing.expectEqual(@as(f64, 8192.0), llama_cfg.rope_orig_max_pos);
    try std.testing.expect(!llama_cfg.rms_norm_add_one);
    try std.testing.expect(!llama_cfg.has_qk_norm);
    try std.testing.expect(!llama_cfg.has_qkv_bias);
    try std.testing.expect(!llama_cfg.has_post_norms);
    try std.testing.expect(!llama_cfg.tie_word_embeddings);
    try std.testing.expect(!llama_cfg.attn_output_gate);
    try std.testing.expectEqual(@as(?u32, 128000), llama_cfg.bos_token_id);
    try std.testing.expect(llama_cfg.isEos(128001));
    try std.testing.expect(llama_cfg.isEos(128009));

    // 2. Qwen2.5 with QKV bias, tied embeddings, and vocab from tokenizer.ggml.tokens.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "qwen2" } },
        .{ .key = "qwen2.block_count", .val = .{ .u32_v = 28 } },
        .{ .key = "qwen2.embedding_length", .val = .{ .u32_v = 3584 } },
        .{ .key = "qwen2.feed_forward_length", .val = .{ .u32_v = 18944 } },
        .{ .key = "qwen2.attention.head_count", .val = .{ .u32_v = 28 } },
        .{ .key = "qwen2.attention.head_count_kv", .val = .{ .u32_v = 4 } },
        .{ .key = "qwen2.context_length", .val = .{ .u32_v = 32768 } },
        .{ .key = "tokenizer.ggml.eos_token_id", .val = .{ .u32_v = 151643 } },
        .{ .key = "tokenizer.ggml.tokens", .val = .{ .tokens = &.{ "a", "b", "c", "d", "e" } } },
    }, &.{
        .{ .name = "blk.0.attn_q.bias", .n_dims = 1, .dims = .{ 4, 1, 1, 1 } },
    });
    const qwen2_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expectEqual(@as(usize, 5), qwen2_cfg.vocab_size);
    try std.testing.expect(!qwen2_cfg.rope_interleaved);
    try std.testing.expect(!qwen2_cfg.rms_norm_add_one);
    try std.testing.expect(qwen2_cfg.has_qkv_bias);
    try std.testing.expect(!qwen2_cfg.has_qk_norm);
    try std.testing.expect(qwen2_cfg.tie_word_embeddings);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-6), qwen2_cfg.rms_eps, 1e-9);
    try std.testing.expectEqual(@as(f64, 1_000_000.0), qwen2_cfg.rope_theta);
    try std.testing.expect(qwen2_cfg.isEos(151643));
    try std.testing.expect(qwen2_cfg.isEos(151645));

    // 3. Qwen3 with QK norm, explicit key_length, and vocab from token_embd.weight dims[1].
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "qwen3" } },
        .{ .key = "qwen3.block_count", .val = .{ .u32_v = 36 } },
        .{ .key = "qwen3.embedding_length", .val = .{ .u32_v = 2560 } },
        .{ .key = "qwen3.feed_forward_length", .val = .{ .u32_v = 9728 } },
        .{ .key = "qwen3.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "qwen3.attention.head_count_kv", .val = .{ .u32_v = 8 } },
        .{ .key = "qwen3.attention.key_length", .val = .{ .u32_v = 128 } },
        .{ .key = "qwen3.rope.freq_base", .val = .{ .f64_v = 1_000_000.0 } },
    }, &.{
        .{ .name = "token_embd.weight", .n_dims = 2, .dims = .{ 4, 16, 1, 1 } },
        .{ .name = "blk.0.attn_q_norm.weight", .n_dims = 1, .dims = .{ 4, 1, 1, 1 } },
    });
    const qwen3_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expectEqual(@as(usize, 128), qwen3_cfg.head_dim);
    try std.testing.expectEqual(@as(usize, 16), qwen3_cfg.vocab_size);
    try std.testing.expect(!qwen3_cfg.rope_interleaved);
    try std.testing.expect(!qwen3_cfg.rms_norm_add_one);
    try std.testing.expect(qwen3_cfg.has_qk_norm);
    try std.testing.expect(!qwen3_cfg.has_qkv_bias);
    try std.testing.expect(qwen3_cfg.tie_word_embeddings);
    try std.testing.expect(qwen3_cfg.isEos(151645));

    // 4. Gemma2 27B geometry verifying rms_norm_add_one == false, post norms, softcaps, and 144.0 scalar.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "gemma2" } },
        .{ .key = "gemma2.block_count", .val = .{ .u32_v = 4 } },
        .{ .key = "gemma2.embedding_length", .val = .{ .u32_v = 4608 } },
        .{ .key = "gemma2.feed_forward_length", .val = .{ .u32_v = 36864 } },
        .{ .key = "gemma2.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "gemma2.attention.head_count_kv", .val = .{ .u32_v = 16 } },
        .{ .key = "gemma2.attention.key_length", .val = .{ .u32_v = 128 } },
        .{ .key = "gemma2.vocab_size", .val = .{ .u32_v = 256000 } },
    }, &.{});
    const g2_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(g2_cfg.is_gemma);
    try std.testing.expect(g2_cfg.use_geglu);
    try std.testing.expect(!g2_cfg.rms_norm_add_one);
    try std.testing.expect(g2_cfg.has_post_norms);
    try std.testing.expect(!g2_cfg.rope_interleaved);
    try std.testing.expectEqual(@as(f32, 50.0), g2_cfg.attn_softcap);
    try std.testing.expectEqual(@as(f32, 30.0), g2_cfg.final_logit_softcap);
    try std.testing.expectEqual(@as(usize, 4096), g2_cfg.sliding_window);
    try std.testing.expectEqual(@as(f32, 144.0), g2_cfg.query_pre_attn_scalar);
    try std.testing.expect(!g2_cfg.has_dual_rope);
    try std.testing.expect(g2_cfg.layer_is_sliding[0]);
    try std.testing.expect(!g2_cfg.layer_is_sliding[1]);
    try std.testing.expect(g2_cfg.layer_is_sliding[2]);
    try std.testing.expect(!g2_cfg.layer_is_sliding[3]);
    try std.testing.expectApproxEqAbs(@as(f32, 68.0), g2_cfg.embed_scale, 0.5);
    try std.testing.expect(g2_cfg.isEos(1));
    try std.testing.expect(g2_cfg.isEos(106));

    // 5. Gemma3 verifying dual RoPE, 5:1 sliding pattern, QK norm, linear scaling, and rms_norm_add_one == false.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "gemma3" } },
        .{ .key = "gemma3.block_count", .val = .{ .u32_v = 12 } },
        .{ .key = "gemma3.embedding_length", .val = .{ .u32_v = 2560 } },
        .{ .key = "gemma3.feed_forward_length", .val = .{ .u32_v = 10240 } },
        .{ .key = "gemma3.attention.head_count", .val = .{ .u32_v = 8 } },
        .{ .key = "gemma3.attention.head_count_kv", .val = .{ .u32_v = 4 } },
        .{ .key = "gemma3.attention.key_length", .val = .{ .u32_v = 256 } },
        .{ .key = "gemma3.vocab_size", .val = .{ .u32_v = 262144 } },
        .{ .key = "gemma3.rope.scaling.type", .val = .{ .str = "linear" } },
        .{ .key = "gemma3.rope.scaling.factor", .val = .{ .f32_v = 8.0 } },
        .{ .key = "gemma3.rope.local_freq_base", .val = .{ .f32_v = 10000.0 } },
        .{ .key = "tokenizer.ggml.eot_token_id", .val = .{ .u32_v = 106 } },
    }, &.{
        .{ .name = "blk.0.attn_q_norm.weight", .n_dims = 1, .dims = .{ 4, 1, 1, 1 } },
    });
    const g3_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(g3_cfg.is_gemma);
    try std.testing.expect(g3_cfg.use_geglu);
    try std.testing.expect(!g3_cfg.rms_norm_add_one);
    try std.testing.expect(g3_cfg.has_post_norms);
    try std.testing.expect(g3_cfg.has_qk_norm);
    try std.testing.expect(g3_cfg.has_dual_rope);
    try std.testing.expect(!g3_cfg.rope_interleaved);
    try std.testing.expectEqual(@as(f64, 1_000_000.0), g3_cfg.rope_theta);
    try std.testing.expectEqual(@as(f64, 10_000.0), g3_cfg.rope_local_theta);
    try std.testing.expectEqual(RopeType.linear, g3_cfg.rope_type);
    try std.testing.expectEqual(@as(f64, 8.0), g3_cfg.rope_factor);
    try std.testing.expectEqual(@as(usize, 1024), g3_cfg.sliding_window);
    try std.testing.expectEqual(@as(f32, 0.0), g3_cfg.attn_softcap);
    try std.testing.expectEqual(@as(f32, 0.0), g3_cfg.final_logit_softcap);
    try std.testing.expect(g3_cfg.layer_is_sliding[4]);
    try std.testing.expect(!g3_cfg.layer_is_sliding[5]);
    try std.testing.expect(g3_cfg.layer_is_sliding[10]);
    try std.testing.expect(!g3_cfg.layer_is_sliding[11]);

    // 6. Mistral with sliding window and interleaved RoPE.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "mistral" } },
        .{ .key = "mistral.block_count", .val = .{ .u32_v = 4 } },
        .{ .key = "mistral.embedding_length", .val = .{ .u32_v = 4096 } },
        .{ .key = "mistral.feed_forward_length", .val = .{ .u32_v = 14336 } },
        .{ .key = "mistral.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "mistral.attention.head_count_kv", .val = .{ .u32_v = 8 } },
        .{ .key = "mistral.attention.sliding_window", .val = .{ .u32_v = 4096 } },
        .{ .key = "mistral.vocab_size", .val = .{ .u32_v = 32000 } },
    }, &.{
        .{ .name = "output.weight", .n_dims = 2, .dims = .{ 4, 4, 1, 1 } },
    });
    const mistral_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(mistral_cfg.rope_interleaved);
    try std.testing.expect(!mistral_cfg.rms_norm_add_one);
    try std.testing.expectEqual(@as(f64, 10_000.0), mistral_cfg.rope_theta);
    try std.testing.expectEqual(@as(usize, 4096), mistral_cfg.sliding_window);
    try std.testing.expect(mistral_cfg.layer_is_sliding[0]);
    try std.testing.expect(mistral_cfg.layer_is_sliding[3]);
    try std.testing.expect(mistral_cfg.isEos(2));

    // 7. Mixtral under llama architecture (header-only MoE plus selective per-layer MoE).
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "llama" } },
        .{ .key = "llama.block_count", .val = .{ .u32_v = 3 } },
        .{ .key = "llama.embedding_length", .val = .{ .u32_v = 4096 } },
        .{ .key = "llama.expert_feed_forward_length", .val = .{ .u32_v = 14336 } },
        .{ .key = "llama.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "llama.attention.head_count_kv", .val = .{ .u32_v = 8 } },
        .{ .key = "llama.vocab_size", .val = .{ .u32_v = 32000 } },
        .{ .key = "llama.expert_count", .val = .{ .u32_v = 8 } },
        .{ .key = "llama.expert_used_count", .val = .{ .u32_v = 2 } },
        .{ .key = "tokenizer.ggml.eos_token_id", .val = .{ .u32_v = 2 } },
    }, &.{});
    const mixtral_hdr = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(mixtral_hdr.rope_interleaved);
    try std.testing.expectEqual(MoeStyle.swiglu_softmax, mixtral_hdr.moe_style);
    try std.testing.expect(mixtral_hdr.norm_topk_prob);
    try std.testing.expectEqual(@as(usize, 8), mixtral_hdr.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 2), mixtral_hdr.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 14336), mixtral_hdr.intermediate_size);
    try std.testing.expectEqual(@as(usize, 14336), mixtral_hdr.moe_intermediate_size);
    try std.testing.expect(mixtral_hdr.layer_is_moe[0]);
    try std.testing.expect(mixtral_hdr.layer_is_moe[1]);
    try std.testing.expect(mixtral_hdr.layer_is_moe[2]);

    // 8. Qwen3-MoE with YaRN scaling and per-layer router tensors.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "qwen3moe" } },
        .{ .key = "qwen3moe.block_count", .val = .{ .u32_v = 2 } },
        .{ .key = "qwen3moe.embedding_length", .val = .{ .u32_v = 2048 } },
        .{ .key = "qwen3moe.feed_forward_length", .val = .{ .u32_v = 6144 } },
        .{ .key = "qwen3moe.expert_feed_forward_length", .val = .{ .u32_v = 768 } },
        .{ .key = "qwen3moe.attention.head_count", .val = .{ .u32_v = 32 } },
        .{ .key = "qwen3moe.attention.head_count_kv", .val = .{ .u32_v = 4 } },
        .{ .key = "qwen3moe.attention.key_length", .val = .{ .u32_v = 128 } },
        .{ .key = "qwen3moe.vocab_size", .val = .{ .u32_v = 151936 } },
        .{ .key = "qwen3moe.expert_count", .val = .{ .u32_v = 128 } },
        .{ .key = "qwen3moe.expert_used_count", .val = .{ .u32_v = 8 } },
        .{ .key = "qwen3moe.rope.scaling.type", .val = .{ .str = "yarn" } },
        .{ .key = "qwen3moe.rope.scaling.factor", .val = .{ .f32_v = 4.0 } },
        .{ .key = "qwen3moe.rope.scaling.original_context_length", .val = .{ .u32_v = 32768 } },
    }, &.{
        .{ .name = "blk.0.attn_q_norm.weight", .n_dims = 1, .dims = .{ 4, 1, 1, 1 } },
        .{ .name = "blk.0.ffn_gate_inp.weight", .n_dims = 2, .dims = .{ 4, 2, 1, 1 } },
        .{ .name = "output.weight", .n_dims = 2, .dims = .{ 4, 4, 1, 1 } },
    });
    const q3moe_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(!q3moe_cfg.rope_interleaved);
    try std.testing.expect(q3moe_cfg.has_qk_norm);
    try std.testing.expect(!q3moe_cfg.tie_word_embeddings);
    try std.testing.expectEqual(RopeType.yarn, q3moe_cfg.rope_type);
    try std.testing.expectEqual(@as(f64, 4.0), q3moe_cfg.rope_factor);
    try std.testing.expectEqual(@as(f64, 32768.0), q3moe_cfg.rope_orig_max_pos);
    try std.testing.expectEqual(MoeStyle.swiglu_softmax, q3moe_cfg.moe_style);
    try std.testing.expectEqual(@as(usize, 128), q3moe_cfg.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 8), q3moe_cfg.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 768), q3moe_cfg.moe_intermediate_size);
    try std.testing.expect(q3moe_cfg.layer_is_moe[0]);
    try std.testing.expect(!q3moe_cfg.layer_is_moe[1]);

    // 9. Unsupported architectures (Inkling-2 and unknown) fail cleanly.
    for ([_][]const u8{ "inkling2_loop", "inkling2", "mamba_unknown" }) |bad_arch| {
        try writeSyntheticGguf(a, path, &.{
            .{ .key = "general.architecture", .val = .{ .str = bad_arch } },
        }, &.{});
        try std.testing.expectError(error.UnsupportedArchitecture, ModelConfig.loadAuto(a, path));
    }

    // 10. Gemma 1 and layer count validation.
    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "gemma" } },
        .{ .key = "gemma.block_count", .val = .{ .u32_v = 2 } },
        .{ .key = "gemma.embedding_length", .val = .{ .u32_v = 2048 } },
        .{ .key = "gemma.feed_forward_length", .val = .{ .u32_v = 16384 } },
        .{ .key = "gemma.attention.head_count", .val = .{ .u32_v = 8 } },
        .{ .key = "gemma.attention.head_count_kv", .val = .{ .u32_v = 1 } },
        .{ .key = "gemma.attention.key_length", .val = .{ .u32_v = 256 } },
        .{ .key = "gemma.vocab_size", .val = .{ .u32_v = 256000 } },
    }, &.{});
    const g1_cfg = try ModelConfig.loadAuto(a, path);
    try std.testing.expect(g1_cfg.is_gemma);
    try std.testing.expect(g1_cfg.use_geglu);
    try std.testing.expect(!g1_cfg.rms_norm_add_one);
    try std.testing.expect(!g1_cfg.has_post_norms);
    try std.testing.expect(!g1_cfg.has_dual_rope);
    try std.testing.expectEqual(@as(f32, 0.0), g1_cfg.attn_softcap);
    try std.testing.expectEqual(@as(usize, 0), g1_cfg.sliding_window);
    try std.testing.expect(!g1_cfg.layer_is_sliding[0]);

    try writeSyntheticGguf(a, path, &.{
        .{ .key = "general.architecture", .val = .{ .str = "llama" } },
        .{ .key = "llama.block_count", .val = .{ .u32_v = max_layers + 1 } },
    }, &.{});
    try std.testing.expectError(error.TooManyLayers, ModelConfig.loadAuto(a, path));

    // 11. loadAuto dispatches directory paths to HuggingFace config.json loader.
    const hf_dir = try std.fs.path.join(a, &.{ cache_dir, "vktf_config_hf_auto_test" });
    defer a.free(hf_dir);
    os.ensureDir(a, hf_dir);
    const hf_cfg_path = try std.fs.path.join(a, &.{ hf_dir, "config.json" });
    defer a.free(hf_cfg_path);
    defer deleteTempFile(a, hf_cfg_path);
    try os.writeFile(a, hf_cfg_path,
        \\{"model_type":"llama","hidden_size":1024,"intermediate_size":2816,"num_hidden_layers":4,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rms_norm_eps":1e-5}
    );
    const hf_cfg = try ModelConfig.loadAuto(a, hf_dir);
    try std.testing.expectEqual(@as(usize, 4), hf_cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 1024), hf_cfg.hidden_size);
    try std.testing.expect(!hf_cfg.rope_interleaved);
}

test "parseJsonBytes parses Amazon-FMR/Ergo config with 3:1 local/global schedule and tfq5 quant" {
    const a = std.testing.allocator;
    const ergo_json =
        \\{
        \\  "architectures": ["ErgoForCausalLM"],
        \\  "model_type": "ergo",
        \\  "hidden_size": 8192,
        \\  "intermediate_size": 32768,
        \\  "num_hidden_layers": 64,
        \\  "vocab_size": 262144,
        \\  "num_attention_heads": 64,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "max_position_embeddings": 1048576,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000.0,
        \\  "sliding_window": 512,
        \\  "num_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_intermediate_size": 4096,
        \\  "shared_intermediate_size": 8192,
        \\  "routed_scaling_factor": 2.8284271247461903,
        \\  "global_attention_scale": 1.25,
        \\  "bos_token_id": 2,
        \\  "eos_token_id": [1, 248],
        \\  "quantization_config": { "mode": "tfq5", "bits": 3 }
        \\}
    ;
    const cfg = try ModelConfig.parseJsonBytes(a, ergo_json);
    try std.testing.expectEqual(Arch.ergo, cfg.arch);
    try std.testing.expect(cfg.is_ergo);
    try std.testing.expectEqual(QuantFormat.tfq5, cfg.quant_format);
    try std.testing.expectEqual(@as(usize, 64), cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 8192), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 32768), cfg.intermediate_size);
    try std.testing.expectEqual(@as(usize, 262144), cfg.vocab_size);
    try std.testing.expectEqual(@as(usize, 1048576), cfg.max_position);
    try std.testing.expectEqual(@as(usize, 64), cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 128), cfg.head_dim);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-12), cfg.rms_eps, 1e-15);
    try std.testing.expectEqual(@as(f64, 1_000_000.0), cfg.rope_theta);
    try std.testing.expect(cfg.rope_interleaved);
    try std.testing.expect(cfg.has_qk_norm);
    try std.testing.expect(cfg.has_post_norms);
    try std.testing.expect(!cfg.attn_output_gate);
    try std.testing.expectEqual(@as(usize, 512), cfg.sliding_window);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), cfg.global_attention_scale, 1e-6);
    try std.testing.expectEqual(MoeStyle.relu2_sigmoid, cfg.moe_style);
    try std.testing.expect(cfg.moe_use_sigmoid);
    try std.testing.expectEqual(@as(usize, 256), cfg.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 4096), cfg.moe_intermediate_size);
    try std.testing.expectEqual(@as(usize, 8192), cfg.moe_shared_intermediate_size);
    try std.testing.expect(cfg.has_shared_expert);
    try std.testing.expect(!cfg.shared_expert_gated);
    try std.testing.expectApproxEqAbs(@as(f32, 2.8284271247461903), cfg.routed_scaling_factor, 1e-5);
    try std.testing.expectEqual(@as(?u32, 2), cfg.bos_token_id);
    try std.testing.expect(cfg.isEos(1));
    try std.testing.expect(cfg.isEos(248));

    // Verify Layer 0 dense / Layers 1..63 MoE and 3:1 local SWA / global NoPE schedule
    var n_local: usize = 0;
    var n_global: usize = 0;
    for (0..64) |li| {
        try std.testing.expectEqual(LayerKind.full, cfg.layer_kinds[li]);
        try std.testing.expectEqual(li > 0, cfg.layer_is_moe[li]);
        const exp_local = ((li + 1) % 4 != 0);
        try std.testing.expectEqual(exp_local, cfg.layer_is_sliding[li]);
        try std.testing.expectEqual(!exp_local, cfg.layer_has_nope[li]);
        if (cfg.layer_is_sliding[li]) n_local += 1 else n_global += 1;
    }
    try std.testing.expectEqual(@as(usize, 48), n_local);
    try std.testing.expectEqual(@as(usize, 16), n_global);
}
