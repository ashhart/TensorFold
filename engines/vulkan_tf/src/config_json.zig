//! Hugging Face configuration parsing, including family schedules and quantization metadata.
const std = @import("std");
const config = @import("config.zig");
const ModelConfig = config.ModelConfig;
const Arch = config.Arch;
const LayerKind = config.LayerKind;
const QuantFormat = config.QuantFormat;
const MoeStyle = config.MoeStyle;
const RopeType = config.RopeType;
const max_layers = config.max_layers;
const max_eos = config.max_eos;
const addEos = config.addEos;
const ergo_fields = @import("ergo_config.zig");
const values = @import("config_values.zig");
const getUsize = values.getUsize;
const getUsizeOr = values.getUsizeOr;
const asF64 = values.asF64;
const asFiniteF64 = values.asFiniteF64;
const asFiniteF32 = values.asFiniteF32;
const optFiniteF64 = values.optFiniteF64;
const optFiniteF32 = values.optFiniteF32;
const parseRopeScaling = values.parseRopeScaling;

pub fn parse(a: std.mem.Allocator, bytes: []const u8) !ModelConfig {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfig;
    const root = parsed.value.object;
    const tc = if (root.get("text_config")) |v| (if (v == .object) v.object else return error.InvalidConfig) else root;

    if (tc.get("model_type")) |mv| {
        if (mv == .string and (std.mem.eql(u8, mv.string, "nemochonk") or
            std.mem.eql(u8, mv.string, "mistral5") or
            std.mem.eql(u8, mv.string, "mistral_next")))
        {
            return @import("config_mistral5.zig").parse(tc);
        }
    }
    if (tc.get("num_hidden_layers") == null and tc.get("n_layers") != null and tc.get("dim") != null) {
        return @import("config_mistral5.zig").parse(tc);
    }

    const published: ?ergo_fields.Fields = if (ergo_fields.matches(tc)) try ergo_fields.parse(tc) else null;
    const mtype = if (tc.get("model_type")) |mv| (if (mv == .string) mv.string else return error.InvalidConfig) else "qwen3_5";
    const num_layers = try getUsize(tc, "num_hidden_layers");
    if (num_layers == 0) return error.InvalidConfig;
    if (num_layers > max_layers) return error.TooManyLayers;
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
    const is_qwen35 = is_qwen35_moe or
        std.mem.eql(u8, mtype, "qwen3_5") or
        std.mem.eql(u8, mtype, "qwen3_5_text") or
        std.mem.eql(u8, mtype, "qwen3_5_vl") or
        std.mem.eql(u8, mtype, "qwen3_5_vl_text") or
        std.mem.eql(u8, mtype, "qwen3_vl") or
        std.mem.eql(u8, mtype, "qwen3_vl_text") or
        std.mem.eql(u8, mtype, "qwen3_vl_moe") or
        std.mem.eql(u8, mtype, "qwen3_vl_moe_text");
    // an unrecognised model_type is refused here, not served as a Qwen3.5 hybrid: a wrong architecture shows up later as a bad tensor
    const arch: Arch = if (is_ergo) .ergo else if (is_nemotron) .nemotron_h else if (is_dense_attn) .qwen2_dense else if (is_qwen35) .qwen35_hybrid else {
        const at = if (root.get("text_config") != null) "text_config.model_type" else "model_type";
        std.log.warn("vulkan_tf: config.json {s} \"{s}\" is not a model this engine serves", .{ at, mtype });
        return error.UnsupportedModelType;
    };

    const hidden_size = try getUsize(tc, "hidden_size");
    const num_heads = try getUsize(tc, "num_attention_heads");
    const vocab_size = try getUsize(tc, "vocab_size");
    if (hidden_size == 0 or num_heads == 0 or vocab_size == 0) return error.InvalidConfig;
    const q_lora_rank: usize = if (is_mla) getUsizeOr(tc, "q_lora_rank", 0) else 0;
    const kv_lora_rank: usize = if (is_mla) getUsizeOr(tc, "kv_lora_rank", 512) else 0;
    const qk_nope_head_dim: usize = if (is_mla) getUsizeOr(tc, "qk_nope_head_dim", 128) else 0;
    const qk_rope_head_dim: usize = if (is_mla) getUsizeOr(tc, "qk_rope_head_dim", 64) else 0;
    const v_head_dim: usize = if (is_mla) getUsizeOr(tc, "v_head_dim", 128) else 0;
    const head_dim = if (is_mla) (std.math.add(usize, qk_nope_head_dim, qk_rope_head_dim) catch return error.InvalidConfig) else getUsizeOr(tc, "head_dim", hidden_size / num_heads);
    if (head_dim == 0) return error.InvalidConfig;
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
    var rope_local_theta: f64 = try optFiniteF64(tc, "rope_local_base_freq", 10_000.0);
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

    const rp_obj: ?std.json.ObjectMap = if (tc.get("rope_parameters")) |rp| switch (rp) {
        .object => |o| o,
        .null => null,
        else => return error.InvalidConfig,
    } else null;
    if (rp_obj) |ro| {
        if (ro.get("full_attention")) |fa| {
            if (fa == .object) {
                if (!is_ergo) rope_theta = try optFiniteF64(fa.object, "rope_theta", rope_theta);
                global_partial_rotary = try optFiniteF64(fa.object, "partial_rotary_factor", global_partial_rotary);
                try parseRopeScaling(fa.object, &rope_type, &rope_factor, &rope_low_freq_factor, &rope_high_freq_factor, &rope_orig_max_pos, &rope_beta_fast, &rope_beta_slow, &rope_mscale_cfg, &rope_mscale_all_dim);
            }
        }
        if (ro.get("sliding_attention")) |sa| {
            if (sa == .object) {
                rope_local_theta = try optFiniteF64(sa.object, "rope_theta", rope_local_theta);
            }
        }
        if (!is_ergo) rope_theta = try optFiniteF64(ro, "rope_theta", rope_theta);
        partial_rotary = try optFiniteF64(ro, "partial_rotary_factor", partial_rotary);
        try parseRopeScaling(ro, &rope_type, &rope_factor, &rope_low_freq_factor, &rope_high_freq_factor, &rope_orig_max_pos, &rope_beta_fast, &rope_beta_slow, &rope_mscale_cfg, &rope_mscale_all_dim);
    } else {
        if (!is_ergo) rope_theta = try optFiniteF64(tc, "rope_theta", rope_theta);
        partial_rotary = try optFiniteF64(tc, "partial_rotary_factor", partial_rotary);
    }
    if (tc.get("rope_scaling")) |rs| switch (rs) {
        .object => |so| try parseRopeScaling(so, &rope_type, &rope_factor, &rope_low_freq_factor, &rope_high_freq_factor, &rope_orig_max_pos, &rope_beta_fast, &rope_beta_slow, &rope_mscale_cfg, &rope_mscale_all_dim),
        .null => {},
        else => return error.InvalidConfig,
    };

    const rms_eps: f32 = if (is_ergo)
        published.?.rms_eps
    else if (tc.get("rms_norm_eps")) |e|
        (if (e == .null) @as(f32, 1e-6) else try asFiniteF32(e))
    else if (tc.get("layer_norm_epsilon")) |e|
        (if (e == .null) @as(f32, 1e-6) else try asFiniteF32(e))
    else if (tc.get("norm_eps")) |e|
        (if (e == .null) @as(f32, 1e-6) else try asFiniteF32(e))
    else
        @as(f32, 1e-6);

    const is_swiglu_moe = is_mixtral or is_qwen3_moe or is_qwen35_moe or is_glm4_moe or is_lfm2_moe or
        (getUsizeOr(tc, "num_experts", 0) > 0 and !is_nemotron and !is_ergo) or
        (getUsizeOr(tc, "num_local_experts", 0) > 0 and !is_nemotron and !is_ergo) or
        (getUsizeOr(tc, "n_routed_experts", 0) > 0 and !is_nemotron and !is_ergo);
    const moe_style: MoeStyle = if (is_nemotron or is_ergo) .relu2_sigmoid else if (is_swiglu_moe) .swiglu_softmax else .none;
    const scoring_str = if (tc.get("scoring_func")) |v| (if (v == .string) v.string else "") else "";
    const moe_use_sigmoid = if (is_ergo) true else if (scoring_str.len > 0)
        std.mem.eql(u8, scoring_str, "sigmoid")
    else
        (is_ergo or is_deepseek_v3 or is_glm4_moe or is_glm_mla or is_lfm2_moe);
    const n_routed: usize = if (is_ergo)
        published.?.num_experts
    else if (is_nemotron)
        getUsizeOr(tc, "n_routed_experts", 128)
    else if (is_swiglu_moe)
        getUsizeOr(tc, "num_experts", getUsizeOr(tc, "num_local_experts", getUsizeOr(tc, "n_routed_experts", 0)))
    else
        0;
    const top_k: usize = if (is_ergo)
        published.?.top_k
    else if (is_nemotron)
        getUsizeOr(tc, "num_experts_per_tok", 6)
    else if (is_swiglu_moe)
        getUsizeOr(tc, "num_experts_per_tok", 2)
    else
        0;
    if (n_routed > 0 and (top_k == 0 or top_k > n_routed)) return error.InvalidConfig;
    const moe_inter: usize = if (is_ergo)
        published.?.moe_intermediate_size
    else if (is_nemotron)
        getUsizeOr(tc, "moe_intermediate_size", 1856)
    else if (is_swiglu_moe)
        getUsizeOr(tc, "moe_intermediate_size", getUsizeOr(tc, "intermediate_size", 0))
    else
        0;
    const n_sh_exp = getUsizeOr(tc, "n_shared_experts", 0);
    const shared_inter: usize = if (is_ergo)
        published.?.shared_intermediate_size
    else if (is_nemotron)
        getUsizeOr(tc, "moe_shared_expert_intermediate_size", 3712)
    else if (is_swiglu_moe)
        getUsizeOr(tc, "shared_expert_intermediate_size", getUsizeOr(tc, "moe_shared_expert_intermediate_size", std.math.mul(usize, n_sh_exp, moe_inter) catch return error.InvalidConfig))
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
    const sw_val = if (is_ergo) published.?.sliding_window else if (use_sw) getUsizeOr(tc, "sliding_window", if (is_gemma2) 4096 else if (is_gemma) 1024 else 0) else 0;
    const global_attn_scale: f32 = if (is_ergo) published.?.global_attention_scale else try optFiniteF32(tc, "global_attention_scale", 1.0);
    const embed_scale: f32 = if (is_gemma) blk: {
        const raw_s: f32 = @sqrt(@as(f32, @floatFromInt(hidden_size)));
        const bits_u: u32 = @bitCast(raw_s);
        break :blk @bitCast((bits_u +% 0x7FFF +% ((bits_u >> 16) & 1)) & 0xFFFF0000);
    } else 1.0;
    const q_pre_scalar: f32 = if (is_gemma4) 1.0 else try optFiniteF32(tc, "query_pre_attn_scalar", 0.0);
    const final_cap: f32 = try optFiniteF32(tc, "final_logit_softcapping", if (is_gemma2 or is_gemma4) 30.0 else 0.0);
    const attn_cap: f32 = try optFiniteF32(tc, "attn_logit_softcapping", if (is_gemma2) 50.0 else 0.0);
    const act_str = if (tc.get("hidden_activation")) |v| (if (v == .string) v.string else "") else if (tc.get("hidden_act")) |v| (if (v == .string) v.string else "") else "";
    const use_geglu = is_gemma or std.mem.indexOf(u8, act_str, "gelu") != null;
    const global_hd: usize = if (is_gemma4) getUsizeOr(tc, "global_head_dim", 512) else head_dim;
    const num_kv_h = getUsizeOr(tc, "num_key_value_heads", num_heads);
    const global_kv_h: usize = if (is_gemma4) getUsizeOr(tc, "num_global_key_value_heads", num_kv_h) else num_kv_h;

    // LFM2 optional auto_adjust_ff_dim intermediate size calculation
    var inter_size: usize = if (is_ergo) published.?.first_dense_intermediate_size else getUsizeOr(tc, "intermediate_size", getUsizeOr(tc, "block_ff_dim", moe_inter));
    if (is_lfm2) {
        const auto_adj = if (tc.get("block_auto_adjust_ff_dim")) |v| (v == .bool and v.bool) else false;
        if (auto_adj) {
            var ff_dim: usize = std.math.mul(usize, getUsizeOr(tc, "block_ff_dim", inter_size), 2) catch return error.InvalidConfig;
            ff_dim /= 3;
            if (tc.get("block_ffn_dim_multiplier")) |mv| {
                if (mv == .integer or mv == .float) {
                    const prod = asF64(mv) * @as(f64, @floatFromInt(ff_dim));
                    if (prod >= 0.0 and prod < 1.8446744073709552e19) ff_dim = @intFromFloat(prod);
                }
            }
            const mult_of = @max(@as(usize, 1), getUsizeOr(tc, "block_multiple_of", 256));
            const q = ff_dim / mult_of;
            const bump: usize = if (ff_dim % mult_of == 0) 0 else 1;
            inter_size = std.math.mul(usize, mult_of, q + bump) catch inter_size;
        }
    }

    const bos_val = tc.get("bos_token_id") orelse root.get("bos_token_id");

    var cfg = ModelConfig{
        .arch = arch,
        .hidden_size = hidden_size,
        .intermediate_size = inter_size,
        .num_layers = num_layers,
        .vocab_size = vocab_size,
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
        .routed_scaling_factor = if (is_ergo) published.?.routed_scaling_factor else try optFiniteF32(tc, "routed_scaling_factor", 1.0),
        .norm_topk_prob = if (is_ergo) true else if (tc.get("norm_topk_prob")) |v| (if (v == .bool) v.bool else true) else true,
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
        .rms_eps = if (is_ergo) published.?.rms_eps else rms_eps,
        .rope_dims = if (is_mla) qk_rope_head_dim else blk: {
            const rd = @as(f64, @floatFromInt(head_dim)) * partial_rotary;
            break :blk if (rd >= 0.0 and rd <= @as(f64, @floatFromInt(head_dim))) @intFromFloat(@round(rd)) else head_dim;
        },
        .rope_theta = if (is_ergo) published.?.rope_theta else rope_theta,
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
        .global_attention_scale = if (is_ergo) published.?.global_attention_scale else global_attn_scale,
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
        .tie_word_embeddings = if (tc.get("tie_word_embeddings")) |v| (if (v == .bool) v.bool else (is_gemma or is_lfm)) else (if (root.get("tie_word_embeddings")) |v| (if (v == .bool) v.bool else (is_gemma or is_lfm)) else (is_gemma or is_lfm)),
        .attn_output_gate = if (arch == .qwen35_hybrid) (if (tc.get("attn_output_gate")) |v| (if (v == .bool) v.bool else true) else true) else false,
        .has_qk_norm = (arch == .qwen35_hybrid) or is_ergo or is_qwen3 or is_qwen3_moe or is_gemma3 or is_gemma4 or glm4_moe_qk_norm or is_lfm,
        .has_qkv_bias = if (tc.get("attention_bias")) |v| (v == .bool and v.bool) else (is_qwen2 or is_glm4),
        .bos_token_id = if (bos_val) |v| (if (v == .integer) std.math.cast(u32, v.integer) else null) else (if (is_ergo) @as(?u32, 2) else null),
        .max_position = getUsizeOr(tc, "max_position_embeddings", if (is_ergo) 1048576 else 262144),
    };

    // Per-layer sliding vs global attention schedule
    const k_eq_v_global = if (tc.get("attention_k_eq_v")) |v| (v == .bool and v.bool) else false;
    const sw_pattern = getUsizeOr(tc, "sliding_window_pattern", if (is_gemma2) 2 else 6);
    for (0..num_layers) |li| {
        cfg.layer_head_dim[li] = head_dim;
        cfg.layer_kv_heads[li] = num_kv_h;
        if (is_ergo) {
            const is_local = ((li + 1) % published.?.global_every != 0);
            cfg.layer_is_sliding[li] = is_local;
            cfg.layer_has_nope[li] = !is_local;
        } else if (is_gemma) {
            const is_sliding = if (tc.get("layer_types")) |lt|
                (lt == .array and li < lt.array.items.len and lt.array.items[li] == .string and std.mem.eql(u8, lt.array.items[li].string, "sliding_attention"))
            else if (is_gemma2)
                (li % 2 == 0)
            else blk: {
                if (sw_pattern == 0) return error.InvalidConfig;
                break :blk ((li + 1) % sw_pattern != 0);
            };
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
        const first_k_dense = published.?.num_dense_blocks;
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
                    if (item != .integer) continue;
                    const idx = std.math.cast(usize, item.integer) orelse continue;
                    if (idx < num_layers) cfg.layer_is_moe[idx] = false;
                }
            }
        }
    }

    if (tc.get("time_step_limit")) |tsl| {
        if (tsl == .array and tsl.array.items.len >= 2) {
            cfg.dt_min = try asFiniteF32(tsl.array.items[0]);
            cfg.dt_max = try asFiniteF32(tsl.array.items[1]);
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
            if (lbt == .array) {
                for (lbt.array.items, 0..) |item, i| {
                    if (i >= num_layers) break;
                    if (item != .string) continue;
                    const s = item.string;
                    cfg.layer_kinds[i] = if (std.mem.eql(u8, s, "mamba"))
                        .mamba
                    else if (std.mem.eql(u8, s, "moe"))
                        .moe
                    else
                        .full;
                }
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
                        if (item != .string or item.string.len == 0) continue;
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
                    if (item != .string) continue;
                    cfg.layer_kinds[i] = if (std.mem.eql(u8, item.string, "full_attention")) .full else .short_conv;
                }
            }
        } else if (tc.get("full_attn_idxs")) |fi| {
            if (fi == .array) {
                for (fi.array.items) |item| {
                    if (item != .integer) continue;
                    const idx = std.math.cast(usize, item.integer) orelse continue;
                    if (idx < num_layers) cfg.layer_kinds[idx] = .full;
                }
            }
        }
    } else if (is_dense_attn or is_ergo) {
        for (0..num_layers) |i| cfg.layer_kinds[i] = .full;
    } else if (tc.get("layer_types")) |lt| {
        if (lt == .array) {
            for (lt.array.items, 0..) |item, i| {
                if (i >= num_layers) break;
                if (item != .string) continue;
                cfg.layer_kinds[i] = if (std.mem.eql(u8, item.string, "full_attention")) .full else .linear;
            }
        }
    } else {
        const interval = @max(@as(usize, 1), getUsizeOr(tc, "full_attention_interval", 4));
        for (0..num_layers) |i| {
            cfg.layer_kinds[i] = if ((i + 1) % interval == 0) .full else .linear;
        }
    }

    // EOS token IDs
    if (tc.get("eos_token_id") orelse root.get("eos_token_id")) |ev| {
        switch (ev) {
            .integer => |id| {
                if (std.math.cast(u32, id)) |u| addEos(&cfg, u);
            },
            .array => |arr| {
                for (arr.items) |item| {
                    if (item == .integer) {
                        if (std.math.cast(u32, item.integer)) |u| addEos(&cfg, u);
                    }
                }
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
        // <end_of_turn> is 107 in Gemma 2, where 106 is <start_of_turn>, and 106 from Gemma 3 on
        const turn_end: u32 = if (is_gemma2) 107 else 106;
        if (cfg.vocab_size > turn_end) addEos(&cfg, turn_end);
    } else if (is_deepseek_v2 or is_deepseek_v3) {
        if (cfg.eos_count == 0) addEos(&cfg, 1);
    } else if (is_glm) {
        if (cfg.eos_count == 0) addEos(&cfg, 151329);
    } else {
        addEos(&cfg, 248046);
        addEos(&cfg, 248044);
    }

    try values.validateParsedConfig(&cfg, partial_rotary);
    return cfg;
}

test "config_json: null rope_parameters falls back to top-level rope fields and rejects non-objects" {
    const t = std.testing;
    const a = t.allocator;
    const null_rp = try parse(a,
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rope_parameters":null,"rope_theta":10000.0,"partial_rotary_factor":0.5}
    );
    try t.expectEqual(@as(f64, 10_000.0), null_rp.rope_theta);
    try t.expectEqual(@as(usize, 64), null_rp.rope_dims);

    try t.expectError(error.InvalidConfig, parse(a,
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rope_parameters":null,"rope_theta":-1}
    ));
    try t.expectError(error.InvalidConfig, parse(a,
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rope_parameters":123}
    ));
    try t.expectError(error.InvalidConfig, parse(a,
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rope_scaling":123}
    ));

    const obj_rp = try parse(a,
        \\{"model_type":"llama","hidden_size":1024,"num_hidden_layers":2,"vocab_size":32000,"num_attention_heads":8,"num_key_value_heads":4,"rope_parameters":{"rope_theta":20000.0,"partial_rotary_factor":0.5}}
    );
    try t.expectEqual(@as(f64, 20_000.0), obj_rp.rope_theta);
    try t.expectEqual(@as(usize, 64), obj_rp.rope_dims);
}
