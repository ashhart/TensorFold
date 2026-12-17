//! A Hugging Face config.json as a ModelConfig: every family's fields, defaults and checks.
const config = @import("config.zig");
const std = @import("std");
const shaders = @import("shaders");
const Arch = config.Arch;
const ModelConfig = config.ModelConfig;
const MoeStyle = config.MoeStyle;
const RopeType = config.RopeType;
const addEos = config.addEos;
const asF64 = config.asF64;
const getUsize = config.getUsize;
const getUsizeOr = config.getUsizeOr;
const max_layers = config.max_layers;
const parseRopeScaling = config.parseRopeScaling;

pub const Methods = struct {
    pub fn parseJson(a: std.mem.Allocator, bytes: []const u8) !ModelConfig {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidConfig;
        const root = parsed.value.object;
        const tc = if (root.get("text_config")) |v| (if (v == .object) v.object else return error.InvalidConfig) else root;

        const num_layers = try getUsize(tc, "num_hidden_layers");
        if (num_layers == 0) return error.InvalidConfig;
        if (num_layers > max_layers) return error.TooManyLayers;

        const mtype = if (tc.get("model_type")) |mv| (if (mv == .string) mv.string else return error.InvalidConfig) else "qwen3_5";
        var is_ergo = std.mem.eql(u8, mtype, "ergo");
        if (!is_ergo) {
            if (root.get("architectures")) |av| {
                if (av == .array) {
                    for (av.array.items) |item| {
                        if (item == .string and std.mem.eql(u8, item.string, "ErgoForCausalLM")) {
                            is_ergo = true;
                            break;
                        }
                    }
                }
            }
        }
        const is_nemotron = std.mem.eql(u8, mtype, "nemotron_h");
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
        // vision_config admits any root model_type containing "qwen3_vl"/"qwen3_5_vl"; its text
        // tower then parses here under names like "qwen3_vl_text" (Qwen3-VL) rather than the root's
        const is_qwen35_vl = std.mem.indexOf(u8, mtype, "qwen3_vl") != null or std.mem.indexOf(u8, mtype, "qwen3_5_vl") != null;
        const is_qwen35 = std.mem.eql(u8, mtype, "qwen3_5") or std.mem.eql(u8, mtype, "qwen3_5_text") or
            is_qwen35_vl or is_qwen35_moe;
        // an unrecognised model_type is refused by name, not served as a Qwen3.5 hybrid: a wrong architecture shows up later as a bad tensor
        const arch: Arch = if (is_ergo) .ergo else if (is_nemotron) .nemotron_h else if (is_dense_attn) .qwen2_dense else if (is_qwen35) .qwen35_hybrid else return error.UnsupportedModelType;

        const hidden_size = if (is_ergo) try ergoCount(tc, "hidden_size", null) else try getUsize(tc, "hidden_size");
        const num_heads = if (is_ergo) try ergoCount(tc, "num_attention_heads", null) else try getUsize(tc, "num_attention_heads");
        const vocab_size = try getUsize(tc, "vocab_size");
        if (hidden_size == 0 or num_heads == 0 or vocab_size == 0) return error.InvalidConfig;
        if (is_ergo) {
            if (hidden_size % 128 != 0) return error.InvalidErgoConfig_hidden_size;
            const kv_heads = try ergoCount(tc, "num_key_value_heads", num_heads);
            if (num_heads % kv_heads != 0) return error.InvalidErgoConfig_num_key_value_heads;
        }
        const q_lora_rank: usize = if (is_mla) getUsizeOr(tc, "q_lora_rank", 0) else 0;
        const kv_lora_rank: usize = if (is_mla) getUsizeOr(tc, "kv_lora_rank", 512) else 0;
        const qk_nope_head_dim: usize = if (is_mla) getUsizeOr(tc, "qk_nope_head_dim", 128) else 0;
        const qk_rope_head_dim: usize = if (is_mla) getUsizeOr(tc, "qk_rope_head_dim", 64) else 0;
        const v_head_dim: usize = if (is_mla) getUsizeOr(tc, "v_head_dim", 128) else 0;
        const head_dim = if (is_mla) (std.math.add(usize, qk_nope_head_dim, qk_rope_head_dim) catch return error.InvalidConfig) else getUsizeOr(tc, "head_dim", hidden_size / num_heads);
        var rope_theta: f64 = if (is_nemotron or is_mistral or is_gemma2 or is_deepseek_v2 or is_deepseek_v3 or is_glm4 or is_glm4_moe)
            10_000.0
        else if (is_llama)
            500_000.0
        else if (is_dense_attn or is_ergo)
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
        // past 0..1 falls back to full rotation, as rope_dims does; model_init casts gdim * this / 2 to a pair count
        if (!(global_partial_rotary >= 0 and global_partial_rotary <= 1)) global_partial_rotary = 1.0;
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

        const is_swiglu_moe = !is_ergo and (is_mixtral or is_qwen3_moe or is_qwen35_moe or is_glm4_moe or is_lfm2_moe or
            (getUsizeOr(tc, "num_experts", 0) > 0 and !is_nemotron) or
            (getUsizeOr(tc, "num_local_experts", 0) > 0 and !is_nemotron) or
            (getUsizeOr(tc, "n_routed_experts", 0) > 0 and !is_nemotron));
        const moe_style: MoeStyle = if (is_ergo or is_nemotron) .relu2_sigmoid else if (is_swiglu_moe) .swiglu_softmax else .none;
        const scoring_str = if (tc.get("scoring_func")) |v| (if (v == .string) v.string else "") else "";
        const moe_use_sigmoid = if (scoring_str.len > 0)
            std.mem.eql(u8, scoring_str, "sigmoid")
        else
            (is_ergo or is_deepseek_v3 or is_glm4_moe or is_glm_mla or is_lfm2_moe);
        const n_routed: usize = if (is_ergo)
            getUsizeOr(tc, "num_routed_experts", getUsizeOr(tc, "n_routed_experts", getUsizeOr(tc, "num_experts", 256)))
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
        if (n_routed > 0 and (top_k == 0 or top_k > n_routed)) return error.InvalidConfig;
        // The router kernels' threadgroup arrays hold this many experts and picks; a wider config writes past them.
        if (is_ergo and n_routed > shaders.ergo_max_router_experts) return error.TooManyRouterExperts;
        if (is_ergo and top_k > shaders.ergo_max_router_topk) return error.RouterTopKTooLarge;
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
            getUsizeOr(tc, "shared_expert_intermediate_size", getUsizeOr(tc, "moe_shared_expert_intermediate_size", std.math.mul(usize, n_sh_exp, moe_inter) catch return error.InvalidConfig))
        else
            0;
        const first_dense_inter: usize = if (is_ergo)
            getUsizeOr(tc, "first_dense_intermediate_size", getUsizeOr(tc, "intermediate_size", 32768))
        else
            0;
        const ergo_global_every: usize = getUsizeOr(tc, "global_attention_every_n_layers", 4);
        const ergo_local_win: usize = getUsizeOr(tc, "local_attention_window", getUsizeOr(tc, "sliding_window", 512));
        const ergo_global_scale: f64 = if (tc.get("global_attention_scale")) |v|
            (if (v == .null) 1.0 else asF64(v))
        else
            1.0;
        const ergo_expert_out_rms: bool = if (tc.get("moe_expert_output_rms_norm")) |v|
            (v == .bool and v.bool)
        else
            is_ergo;
        const ergo_num_dense_blocks: usize = if (is_ergo)
            getUsizeOr(tc, "num_dense_blocks", getUsizeOr(tc, "first_k_dense_replace", 1))
        else
            0;

        // MLA YaRN mscale attention scaling & rotary scaling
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
        const sw_val = if (is_ergo) ergo_local_win else if (use_sw) getUsizeOr(tc, "sliding_window", if (is_gemma2) 4096 else if (is_gemma) 1024 else 0) else 0;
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
        var inter_size: usize = if (is_ergo) first_dense_inter else getUsizeOr(tc, "intermediate_size", getUsizeOr(tc, "block_ff_dim", moe_inter));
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
            .routed_scaling_factor = if (tc.get("moe_routed_scaling_factor") orelse tc.get("routed_scaling_factor")) |v|
                @floatCast(asF64(v))
            else if (is_ergo)
                @as(f32, 2.8284271247461903)
            else
                1.0,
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
            .rope_dims = if (is_mla) qk_rope_head_dim else blk: {
                const rd = @as(f64, @floatFromInt(head_dim)) * partial_rotary;
                break :blk if (rd >= 0.0 and rd <= @as(f64, @floatFromInt(head_dim))) @intFromFloat(@round(rd)) else head_dim;
            },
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
            .first_dense_intermediate_size = first_dense_inter,
            .global_attention_every_n_layers = ergo_global_every,
            .local_attention_window = ergo_local_win,
            .global_attention_scale = ergo_global_scale,
            .moe_expert_output_rms_norm = ergo_expert_out_rms,
            .num_dense_blocks = ergo_num_dense_blocks,
            .tie_word_embeddings = if (tc.get("tie_word_embeddings")) |v| (if (v == .bool) v.bool else (is_gemma or is_lfm)) else (if (root.get("tie_word_embeddings")) |v| (if (v == .bool) v.bool else (is_gemma or is_lfm)) else (is_gemma or is_lfm)),
            .attn_output_gate = if (arch == .qwen35_hybrid) (if (tc.get("attn_output_gate")) |v| (if (v == .bool) v.bool else true) else true) else false,
            .has_qk_norm = (arch == .qwen35_hybrid) or is_qwen3 or is_qwen3_moe or is_gemma3 or is_gemma4 or glm4_moe_qk_norm or is_lfm or is_ergo,
            .has_qkv_bias = if (tc.get("attention_bias")) |v| (v == .bool and v.bool) else (is_qwen2 or is_glm4),
            .bos_token_id = if (tc.get("bos_token_id")) |v| (if (v == .integer) std.math.cast(u32, v.integer) else null) else if (is_ergo) @as(u32, 2) else null,
            .max_position = getUsizeOr(tc, "max_position_embeddings", if (is_ergo) 1048576 else 262144),
        };

        // Per-layer sliding vs global attention schedule & Gemma 4 per-layer head_dim/kv_heads/k_eq_v
        const k_eq_v_global = if (tc.get("attention_k_eq_v")) |v| (v == .bool and v.bool) else false;
        const sw_pattern = getUsizeOr(tc, "sliding_window_pattern", if (is_gemma2) 2 else 6);
        for (0..num_layers) |li| {
            cfg.layer_head_dim[li] = head_dim;
            cfg.layer_kv_heads[li] = num_kv_h;
            if (is_ergo) {
                cfg.layer_is_sliding[li] = ((li + 1) % @max(@as(usize, 1), ergo_global_every)) != 0;
                cfg.layer_is_moe[li] = (li >= ergo_num_dense_blocks);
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
        // Attention narrows a sliding layer's window to u32 (model_layer_attn, model_ergo_forward): refuse wider.
        if (sw_val > std.math.maxInt(u32) and std.mem.indexOfScalar(bool, cfg.layer_is_sliding[0..num_layers], true) != null) return error.InvalidConfig;

        if (moe_style == .swiglu_softmax) {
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
                cfg.dt_min = @floatCast(asF64(tsl.array.items[0]));
                cfg.dt_max = @floatCast(asF64(tsl.array.items[1]));
            }
        }

        if (root.get("quantization") orelse root.get("quantization_config")) |qv| {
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
        if (tc.get("eos_token_id")) |ev| {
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
            addEos(&cfg, 11); // Nemotron-3.5 <|im_end|>
        } else if (is_qwen2 or is_qwen3 or is_qwen3_moe) {
            addEos(&cfg, 151645); // Qwen2/3 <|im_end|>
        } else if (is_llama) {
            if (cfg.eos_count == 0) addEos(&cfg, 128001);
            if (cfg.vocab_size > 128009) addEos(&cfg, 128009); // Llama 3 <|eot_id|>
        } else if (is_mistral or is_mixtral) {
            if (cfg.eos_count == 0) addEos(&cfg, 2);
        } else if (is_gemma) {
            if (cfg.eos_count == 0) addEos(&cfg, 1);
            if (cfg.vocab_size > 107 or !is_gemma2 and cfg.vocab_size > 106) addEos(&cfg, if (is_gemma2) 107 else 106);
        } else if (is_deepseek_v2 or is_deepseek_v3) {
            if (cfg.eos_count == 0) addEos(&cfg, 1);
        } else if (is_glm) {
            if (cfg.eos_count == 0) addEos(&cfg, 151329);
        } else {
            addEos(&cfg, 248046); // Qwen3.5/3.8 <|im_end|>
            addEos(&cfg, 248044);
        }

        return cfg;
    }
};

fn ergoCount(o: std.json.ObjectMap, comptime key: []const u8, fallback: ?usize) !usize {
    const fault = @field(anyerror, "InvalidErgoConfig_" ++ key);
    const v = o.get(key) orelse return fallback orelse fault;
    if (v == .null) return fallback orelse fault;
    if (v != .integer or v.integer <= 0) return fault;
    return std.math.cast(usize, v.integer) orelse fault;
}

test "sliding windows past u32 refuse when a layer slides and load unchanged otherwise" {
    const a = std.testing.allocator;
    const head = "{\"num_hidden_layers\":4,\"hidden_size\":256,\"num_attention_heads\":2,\"vocab_size\":32,";
    inline for (.{ "\"model_type\":\"mistral\",\"sliding_window\":", "\"model_type\":\"ergo\",\"local_attention_window\":" }) |kind| {
        try std.testing.expectError(error.InvalidConfig, Methods.parseJson(a, head ++ kind ++ "4294967296}"));
        try std.testing.expectEqual(4294967295, (try Methods.parseJson(a, head ++ kind ++ "4294967295}")).sliding_window);
    }
    const full = "\"model_type\":\"gemma3_text\",\"sliding_window\":4294967296,\"layer_types\":[\"full_attention\"]}";
    try std.testing.expectEqual(4294967296, (try Methods.parseJson(a, head ++ full)).sliding_window);
}
