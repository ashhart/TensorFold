//! The one switch every family's decode goes through: a step's kernels, by backend and by whose bits they keep.
const desc = @import("desc.zig");
const forms = @import("forms.zig");

/// The text that runs a step for one family.
pub const Kernel = struct {
    of: desc.Family,
    /// Under zig/kernels/<backend>, or from the repository's root for text kept beside host code.
    file: []const u8,
    /// The functions holding the arithmetic, the plain decode step's first; an entry point may wrap one.
    names: []const []const u8,
    form: forms.Form = .own,
};

pub const Row = struct { metal: []const Kernel = &.{}, cuda: []const Kernel = &.{} };

/// No else branch: a new step compiles only once it says which kernels run it.
pub fn row(op: desc.Op) Row {
    return switch (op) {
        .embed => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/glue.metal", .names = &.{"tf_dsv41_embed"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_embed_bf16"} },
                .{ .of = .qwen4_moe, .file = "qwen4/bf16_proj_fused.metal", .names = &.{"qwen4_embed_broadcast"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_ops.metal", .names = &.{"mg_embed_rms_norm"} },
                .{ .of = .nemochonk, .file = "nemochonk/wide_res.metal", .names = &.{ "nc_embed_wide", "nc_embed_one" } },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/glue.cu", .names = &.{ "embed_send_kernel", "embed_sum_kernel" } },
                .{ .of = .qwen4_moe, .file = "qwen4_hc_opt.cuh", .names = &.{"tf_qwen4_embed_broadcast"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/ops.cu", .names = &.{"tf_mg_embed_lookup"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_wide_res.cu", .names = &.{ "nc_embed_wide", "nc_embed_one" } },
            },
        },
        .norm => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/glue.metal", .names = &.{"tf_dsv41_rms"}, .form = forms.norm_deepseek },
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_rms_norm_bf16"}, .form = forms.norm_glm },
                .{ .of = .qwen4_moe, .file = "qwen4/bf16_proj.metal", .names = &.{"qwen4_hc_norm_fused"}, .form = forms.norm_qwen },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_ops.metal", .names = &.{"mg_rms_norm_gemma"}, .form = forms.norm_muse },
                .{ .of = .nemochonk, .file = "nemochonk/norms_argmax.metal", .names = &.{"nc_rms_norm"}, .form = forms.norm_nemo },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/release_glue.cu", .names = &.{"tf_dsv41_rel_rms_actq"} },
                .{ .of = .qwen4_moe, .file = "qwen4_hc_opt.cuh", .names = &.{"tf_qwen4_hc_norm_2048_4"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/ops.cu", .names = &.{"tf_mg_rmsnorm"}, .form = forms.norm_muse_cuda },
                .{ .of = .nemochonk, .file = "nemochonk/nc_wide_res.cu", .names = &.{"nc_rms_norm"}, .form = forms.norm_nemo_cuda },
            },
        },
        .add_norm => .{
            .metal = &.{
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_add_rms_norm_bf16"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_ops.metal", .names = &.{ "mg_post_norm_add_pre_norm", "mg_post_norm_add" } },
                .{ .of = .nemochonk, .file = "nemochonk/norms_argmax.metal", .names = &.{"nc_add_rms_norm"} },
            },
            .cuda = &.{
                .{ .of = .muse_glimmer, .file = "muse_glimmer/ops.cu", .names = &.{"tf_mg_post_norm_residual"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_wide_res.cu", .names = &.{"nc_add_rms_norm"} },
            },
        },
        .add => .{
            .metal = &.{
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_add_inplace_bf16"}, .form = forms.add_bf16 },
                .{ .of = .nemochonk, .file = "nemochonk/vision.metal", .names = &.{"nc_vis_add_inplace"}, .form = forms.add_bf16 },
            },
            .cuda = &.{
                .{ .of = .nemochonk, .file = "nemochonk/nc_vision.cu", .names = &.{"nc_vis_add_inplace"} },
            },
        },
        .stream_read => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/hc.metal", .names = &.{"tf_dsv41_hc_pre"} },
                .{ .of = .qwen4_moe, .file = "qwen4/bf16_proj.metal", .names = &.{"qwen4_hc_up_mix_r1"} },
                .{ .of = .nemochonk, .file = "nemochonk/wide_res.metal", .names = &.{"nc_wide_read_norm"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/mhc_cuda.cu", .names = &.{"boundary_kernel"} },
                .{ .of = .qwen4_moe, .file = "qwen4_projection.cu", .names = &.{"tf_qwen4_hcn_upmix_k256"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_wide_res.cu", .names = &.{"nc_wide_read_norm"} },
            },
        },
        .stream_mix => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/hc.metal", .names = &.{"tf_dsv41_hc_mix"} },
                .{ .of = .qwen4_moe, .file = "qwen4/bf16_proj.metal", .names = &.{"q4_hc_down_inject_ksplit_multi"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/mhc_cuda.cu", .names = &.{"coef_kernel"} },
                .{ .of = .qwen4_moe, .file = "qwen4_hc.cu", .names = &.{"tf_qwen4_hcn_down_inject_k256"} },
            },
        },
        .stream_write => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/hc.metal", .names = &.{"tf_dsv41_hc_post"} },
                .{ .of = .qwen4_moe, .file = "qwen4/bf16_proj_fused.metal", .names = &.{"qwen4_hc_writeback_norm"} },
                .{ .of = .nemochonk, .file = "nemochonk/wide_res.metal", .names = &.{ "nc_wide_write_read", "nc_wide_write" } },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/mhc_cuda.cu", .names = &.{"boundary_kernel"} },
                .{ .of = .qwen4_moe, .file = "qwen4_hc_opt.cuh", .names = &.{"tf_qwen4_hc_writeback_norm_2048_4"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_wide_res.cu", .names = &.{ "nc_wide_write_read", "nc_wide_write" } },
            },
        },
        .region_gate => .{
            .metal = &.{
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_enter_region_bf16"} },
            },
        },
        .dense => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/mv.metal", .names = &.{"tf_dsv41_mv"}, .form = forms.dot_strided },
                .{ .of = .glm_loop, .file = "glm_loop/gl_dense.metal", .names = &.{ "gl_linear_bf16_bf16", "gl_linear_bf16_f32" }, .form = forms.dot_runs },
                .{ .of = .qwen4_moe, .file = "qwen4/bf16_proj.metal", .names = &.{ "qwen4_bf16_gemv_r1", "q4_bf16_gemv_chunk", "q4_bf16_gemv_multi" }, .form = forms.dot_pairs },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_dense.metal", .names = &.{ "mg_bf16_gemv", "mg_bf16_tree_gemv" }, .form = forms.dot_pairs },
                .{ .of = .nemochonk, .file = "nemochonk/dense_bf16.metal", .names = &.{"nc_bf16_u4_gemv"}, .form = forms.dot_pairs },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/release_proj.cu", .names = &.{"tf_dsv41_rel_bf16"} },
                .{ .of = .qwen4_moe, .file = "qwen4_projection.cu", .names = &.{"tf_wo_run"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dense_bf16.cu", .names = &.{"nc_bf16_gemv_r1_impl"} },
            },
        },
        .packed_dense => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/fp8_nax_dec.metal", .names = &.{"tf_dsv41_fp8_fast1"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_dense.metal", .names = &.{"gl_linear_mxfp8_bf16"} },
                .{ .of = .qwen4_moe, .file = "qwen4/q8_proj.metal", .names = &.{"qwen4_q8_gemv_r1"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_q4k.metal", .names = &.{"mg_q4k_gemv"} },
                .{ .of = .nemochonk, .file = "nemochonk/lbf11_dense.metal", .names = &.{"nc_lbf11_gemv_impl"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/release_proj.cu", .names = &.{"tf_dsv41_rel_fp8"} },
                .{ .of = .qwen4_moe, .file = "qwen4_projection.cu", .names = &.{"tf_wo_run"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/q4.cu", .names = &.{"tf_mg_q4_gemm_mma"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_lbf11_gemv.cu", .names = &.{"nc_lbf11_gemv_r1_impl"} },
            },
        },
        .rotate_in => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "core/exl3_projection.metal", .names = &.{"tf_exl3_rotate_in"}, .form = forms.rotate_exl3 },
                .{ .of = .qwen4_moe, .file = "core/exl3_projection.metal", .names = &.{"tf_exl3_rotate_in"}, .form = forms.rotate_exl3 },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_exl3_fuse.metal", .names = &.{"mg_exl3_norm_rot_in_blk"} },
                .{ .of = .nemochonk, .file = "nemochonk/exl3_dense.metal", .names = &.{"nc_exl3_rot_in"}, .form = forms.rotate_exl3 },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "exl3_block/linear.cu", .names = &.{"rot_in_kernel"}, .form = forms.rotate_exl3 },
                .{ .of = .qwen4_moe, .file = "exl3_linear.cu", .names = &.{"rot_in_body"}, .form = forms.rotate_exl3 },
                .{ .of = .muse_glimmer, .file = "exl3_linear.cu", .names = &.{"rot_in_body"}, .form = forms.rotate_exl3 },
                .{ .of = .nemochonk, .file = "nemochonk/nc_exl3_dense.cu", .names = &.{"nc_exl3_rot_in"}, .form = forms.rotate_exl3 },
            },
        },
        .rotate_out => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "core/exl3_projection.metal", .names = &.{"tf_exl3_rotate_out"} },
                .{ .of = .qwen4_moe, .file = "core/exl3_projection.metal", .names = &.{"tf_exl3_rotate_out"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_exl3_fuse.metal", .names = &.{ "mg_exl3_rot_out_swiglu_rot_in", "mg_exl3_qkvg_rot_out_rope_kv" } },
                .{ .of = .nemochonk, .file = "nemochonk/exl3_dense.metal", .names = &.{"nc_exl3_rot_out"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "exl3_block/steps.cuh", .names = &.{"finish"} },
                .{ .of = .qwen4_moe, .file = "exl3_linear.cu", .names = &.{"finish"} },
                .{ .of = .muse_glimmer, .file = "exl3_linear.cu", .names = &.{"finish"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_exl3_dense.cu", .names = &.{"nc_exl3_rot_out"} },
            },
        },
        .positions => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/fused.metal", .names = &.{"tf_dsv41_f_kv"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_mla.metal", .names = &.{"gl_mla_kv_store"} },
                .{ .of = .qwen4_moe, .file = "flashnext/q4_attn_prep_63a42a6cd8e0434a.metal", .names = &.{"custom_kernel_q4_attn_prep_63a42a6cd8e0434a_bfloat16_t_int32_t_float_float_float_floatc_floatc_bfloat16_t_bfloat16_t_bfloat16_t"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_ops.metal", .names = &.{"mg_qk_norm_rope_kv"} },
                .{ .of = .nemochonk, .file = "nemochonk/dsa.metal", .names = &.{"nc_dsa_kv_ix_write"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/kv_glue.cu", .names = &.{"kv_norm_store"} },
                .{ .of = .qwen4_moe, .file = "flashnext_attn.cu", .names = &.{"fn_attn_prep"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/ops.cu", .names = &.{"tf_mg_rope_neox_kv_write"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dsa.cu", .names = &.{"nc_dsa_kv_ix_write"} },
            },
        },
        .index_key => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/compress.metal", .names = &.{"tf_dsv41_c_pool2"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_mla.metal", .names = &.{ "gl_index_key", "gl_index_q_prep" } },
                .{ .of = .qwen4_moe, .file = "flashnext/q4_idx_pool_6d826f5ebecec197.metal", .names = &.{"custom_kernel_q4_idx_pool_6d826f5ebecec197_bfloat16_t_int32_tc_float_floatc_floatc_bfloat16_t"} },
                .{ .of = .nemochonk, .file = "nemochonk/dsa.metal", .names = &.{"nc_dsa_kv_ix_write"} },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "flashnext_attn.cu", .names = &.{"fn_qsa_pool"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dsa.cu", .names = &.{"nc_dsa_kv_ix_write"} },
            },
        },
        .index_scores => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/index.metal", .names = &.{"tf_dsv41_ix_scores_dec"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_mla.metal", .names = &.{"gl_index_scores"} },
                .{ .of = .qwen4_moe, .file = "flashnext/q4_idx_scores_44c714a153f460b5.metal", .names = &.{"custom_kernel_q4_idx_scores_44c714a153f460b5_bfloat16_t_bfloat16_t_int32_t_float"} },
                .{ .of = .nemochonk, .file = "nemochonk/dsa.metal", .names = &.{"nc_dsa_ix_scores"} },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "flashnext_attn.cu", .names = &.{"fn_qsa_scores"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dsa.cu", .names = &.{"nc_dsa_ix_scores"} },
            },
        },
        .index_select => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/topk512.metal", .names = &.{"tf_topk512"}, .form = forms.rank_nan_low },
                .{ .of = .glm_loop, .file = "glm_loop/gl_mla.metal", .names = &.{"gl_index_topk"}, .form = forms.rank_nan_last },
                .{ .of = .qwen4_moe, .file = "flashnext/q4_idx_select_4092b8bd389cc7ed.metal", .names = &.{"custom_kernel_q4_idx_select_4092b8bd389cc7ed_float_int32_t_int32_t_int32_t"}, .form = forms.rank_blocks },
                .{ .of = .nemochonk, .file = "nemochonk/dsa.metal", .names = &.{"nc_dsa_ix_topk"}, .form = forms.rank_nan_last },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/topk_cuda.cu", .names = &.{"topk_kernel"}, .form = forms.rank_nan_first },
                .{ .of = .qwen4_moe, .file = "flashnext_batch.cu", .names = &.{"fn_qsa_select"}, .form = forms.rank_blocks },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dsa.cu", .names = &.{"nc_dsa_ix_topk"}, .form = forms.rank_by_bits },
            },
        },
        .index_blocks => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/cand.metal", .names = &.{"tf_cand"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/topk_cuda.cu", .names = &.{"topk_kernel"}, .form = forms.rank_nan_first },
            },
        },
        .latent_query => .{
            .metal = &.{
                .{ .of = .glm_loop, .file = "glm_loop/gl_mla.metal", .names = &.{"gl_mla_q_absorb_mxfp8"} },
            },
        },
        .latent_value => .{
            .metal = &.{
                .{ .of = .glm_loop, .file = "glm_loop/gl_mla.metal", .names = &.{"gl_mla_v_up_mxfp8"} },
            },
        },
        .attend => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/csa2_attn.metal", .names = &.{"tf_dsv41_attn_dec"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_mla.metal", .names = &.{"gl_mla_attend"} },
                .{ .of = .qwen4_moe, .file = "flashnext/q4_attn_parts_f6b4ffe8e2609998.metal", .names = &.{"custom_kernel_q4_attn_parts_f6b4ffe8e2609998_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_floatc_float_float"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_attn.metal", .names = &.{"mg_attn_decode_split"} },
                .{ .of = .nemochonk, .file = "nemochonk/dsa.metal", .names = &.{"nc_dsa_mqa_attend"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/attn_cuda.cu", .names = &.{"attn_kernel"} },
                .{ .of = .qwen4_moe, .file = "flashnext_attn.cu", .names = &.{"fn_attn_chunks"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/attn.cu", .names = &.{"tf_mg_gqa_decode_splitkv"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dsa.cu", .names = &.{"nc_dsa_mqa_attend"} },
            },
        },
        .attend_merge => .{
            .metal = &.{
                .{ .of = .glm_loop, .file = "glm_loop/gl_mla.metal", .names = &.{"gl_mla_merge"} },
                .{ .of = .qwen4_moe, .file = "qwen4/bf16_proj_fused.metal", .names = &.{"qwen4_qsa_merge_gated"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_attn.metal", .names = &.{"mg_attn_reduce"} },
                .{ .of = .nemochonk, .file = "nemochonk/dsa.metal", .names = &.{"nc_dsa_mqa_merge"} },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "flashnext_attn.cu", .names = &.{"fn_attn_merge"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/attn.cu", .names = &.{"tf_mg_gqa_reduce_gated"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dsa.cu", .names = &.{"nc_dsa_mqa_merge"} },
            },
        },
        .delta_step => .{
            .metal = &.{
                .{ .of = .qwen4_moe, .file = "qwen4/gdn_fast.metal", .names = &.{"qwen4_gdn_step_split"} },
                .{ .of = .nemochonk, .file = "nemochonk/gdp_dec.metal", .names = &.{"nc_gdp_dec"} },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "qwen4_gdn.cu", .names = &.{"qwen4_gdn_chain"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_gdp_dec.cu", .names = &.{"nc_gdp_dec"} },
            },
        },
        .delta_norm => .{
            .metal = &.{
                .{ .of = .qwen4_moe, .file = "qwen4/gdn_fast.metal", .names = &.{"qwen4_gdn_norm_gate"} },
                .{ .of = .nemochonk, .file = "nemochonk/gdp_round.metal", .names = &.{"nc_gdp_onorm"} },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "qwen4_gdn_m1.cuh", .names = &.{"qwen4_gdn_m1_norm"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_gdp_seq.cu", .names = &.{"nc_gdp_onorm"} },
            },
        },
        .act => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/fused.metal", .names = &.{"tf_dsv41_f_swiglu"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_silu_mul_bf16"}, .form = forms.silu_reciprocal },
                // hybrid_hc_sources.zig swaps in the SiLU that divides by 1 + e^-|x|.
                .{ .of = .qwen4_moe, .file = "prefill/fn_prompt.metal", .names = &.{"pf_act"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_ops.metal", .names = &.{"mg_swiglu"}, .form = forms.silu_reciprocal },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/pointwise.cu", .names = &.{"swiglu_kernel"} },
                .{ .of = .qwen4_moe, .file = "qwen4_hc.cu", .names = &.{"qwen4_dense_act"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/ops.cu", .names = &.{"tf_mg_swiglu"}, .form = forms.silu_quotient },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dense_bf16.cu", .names = &.{"nc_clamped_relu2_inplace"} },
            },
        },
        .route => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/route.metal", .names = &.{"tf_dsv41_route_select"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_moe_route_f32"} },
                .{ .of = .qwen4_moe, .file = "zig/src/families/qwen4/moe_route.metal", .names = &.{"q4_route"} },
                .{ .of = .nemochonk, .file = "nemochonk/norms_argmax.metal", .names = &.{"nc_router_topk"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/router_gemv.cu", .names = &.{"gemv_kernel"} },
                .{ .of = .qwen4_moe, .file = "qwen4_moe_route.cuh", .names = &.{"q4_route_ranked"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_route.cu", .names = &.{"nc_router_topk"} },
            },
        },
        .expert_plan => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/route.metal", .names = &.{"tf_dsv41_route_gate_plan"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_moe_pack_pinned"} },
                .{ .of = .nemochonk, .file = "nemochonk/experts.metal", .names = &.{"nc_route_plan"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/release_experts.cu", .names = &.{"tf_dsv41_rel_group"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_experts_dec.cu", .names = &.{"nc_route_plan"} },
            },
        },
        .expert_in => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/experts_mxfp4_dec.metal", .names = &.{"tf_dsv41_xdec_up"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_dense.metal", .names = &.{"gl_moe_mxfp8_gu_silu"} },
                .{ .of = .qwen4_moe, .file = "qwen4/moe_nvfp4.metal", .names = &.{"qwen4_nvfp4_experts"} },
                .{ .of = .nemochonk, .file = "nemochonk/experts.metal", .names = &.{"nc_xp_w1_r1"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/release_experts.cu", .names = &.{"tf_dsv41_rel_gateup"} },
                .{ .of = .qwen4_moe, .file = "experts_bf16.cu", .names = &.{"body"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_experts_dec.cu", .names = &.{"nc_xp_w1_r1"} },
            },
        },
        .expert_out => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/experts_mxfp4_dec.metal", .names = &.{"tf_dsv41_xdec_down"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_dense.metal", .names = &.{"gl_moe_mxfp8_down"} },
                .{ .of = .qwen4_moe, .file = "qwen4/moe_nvfp4.metal", .names = &.{"qwen4_nvfp4_experts"} },
                .{ .of = .nemochonk, .file = "nemochonk/experts.metal", .names = &.{"nc_xp_w2_r1"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/release_experts.cu", .names = &.{"tf_dsv41_rel_down"} },
                .{ .of = .qwen4_moe, .file = "experts_bf16.cu", .names = &.{"body"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_experts_dec.cu", .names = &.{"nc_xp_w2_r1"} },
            },
        },
        .expert_mix => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/glue.metal", .names = &.{"tf_dsv41_moe_join"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_moe_combine_bf16"} },
                .{ .of = .qwen4_moe, .file = "zig/src/families/qwen4/moe_route.metal", .names = &.{"q4_mix"} },
                .{ .of = .nemochonk, .file = "nemochonk/experts.metal", .names = &.{"nc_xp_combine_norm_r1"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/release_experts.cu", .names = &.{"tf_dsv41_rel_combine"} },
                .{ .of = .qwen4_moe, .file = "qwen4_moe_route.cuh", .names = &.{"q4_mix"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_experts_mma.cu", .names = &.{"nc_xp_combine_norm"} },
            },
        },
        .memory_gate => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/engram.metal", .names = &.{"tf_dsv41_engram_gate"} },
                .{ .of = .qwen4_moe, .file = "flashnext/q4_ple_gate_6b4b48a5b2338042.metal", .names = &.{"custom_kernel_q4_ple_gate_6b4b48a5b2338042_bfloat16_t_bfloat16_t_float_float_float_floatc_bfloat16_t_bfloat16_t"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/engram_fuse_dec.cuh", .names = &.{"dsv41_engram_fuse_dec"} },
                .{ .of = .qwen4_moe, .file = "qwen4_ple.cu", .names = &.{"qwen4_ple_gate"} },
            },
        },
        .memory_add => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/engram.metal", .names = &.{"tf_dsv41_engram_add"} },
                .{ .of = .qwen4_moe, .file = "flashnext/q4_ple_conv_f30f7bbf4be76b4e.metal", .names = &.{"custom_kernel_q4_ple_conv_f30f7bbf4be76b4e_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t"} },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/engram_fuse_dec.cuh", .names = &.{"dsv41_engram_fuse_dec"} },
                .{ .of = .qwen4_moe, .file = "qwen4_ple.cu", .names = &.{"qwen4_ple_conv"} },
            },
        },
        .grammar_mask => .{
            .metal = &.{
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_grammar_mask_f32"}, .form = forms.mask_f32 },
                .{ .of = .qwen4_moe, .file = "core/grammar_mask.metal", .names = &.{"tf_grammar_mask"}, .form = forms.mask_bf16 },
                .{ .of = .nemochonk, .file = "nemochonk/grammar_mask.metal", .names = &.{"nc_grammar_mask_f32"}, .form = forms.mask_f32 },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "sample.cu", .names = &.{"tf_grammar_mask"}, .form = forms.mask_bf16 },
            },
        },
        .greedy => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/decode_fused.metal", .names = &.{"tf_dsv41_greedy_argmax"}, .form = forms.pick_refuses_nan },
                .{ .of = .glm_loop, .file = "glm_loop/gl_ops.metal", .names = &.{"gl_argmax_f32"}, .form = forms.pick_skips_nan },
                .{ .of = .qwen4_moe, .file = "qwen4/bf16_proj_fused.metal", .names = &.{"qwen4_bf16_argmax"}, .form = forms.pick_nan_wins },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_ops.metal", .names = &.{"mg_softcap_argmax"}, .form = forms.pick_softcapped },
                .{ .of = .nemochonk, .file = "nemochonk/norms_argmax.metal", .names = &.{ "nc_argmax_f32_part", "nc_argmax_f32_join" }, .form = forms.pick_skips_nan },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/glue.cu", .names = &.{ "pick_pack_kernel", "pick_merge_kernel" } },
                .{ .of = .qwen4_moe, .file = "qwen4_hc_opt.cuh", .names = &.{ "tf_qwen4_argmax_bf16_part", "tf_qwen4_argmax_bf16_final" }, .form = forms.pick_nan_wins },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/ops.cu", .names = &.{"tf_mg_argmax_f32"}, .form = forms.pick_refuses_infinity },
                .{ .of = .nemochonk, .file = "nemochonk/nc_route.cu", .names = &.{ "nc_argmax_f32_part", "nc_argmax_f32_join" }, .form = forms.pick_skips_nan },
            },
        },
        .draft_norm => .{
            .metal = &.{
                .{ .of = .qwen4_moe, .file = "core/qwen4_dflash2.metal", .names = &.{ "tf_q4d2_rms_sum", "tf_q4d2_rms" } },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_ops.metal", .names = &.{"mg_rms_norm_plain"}, .form = forms.norm_muse_plain },
                .{ .of = .nemochonk, .file = "nemochonk/dflash2.metal", .names = &.{"nc_df2_norm16"}, .form = forms.norm_draft_metal },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "flashnext_dflash2.cu", .names = &.{ "tf_fn_df2_norm", "tf_fn_df2_norm16" }, .form = forms.norm_draft },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/ops.cu", .names = &.{"tf_mg_rmsnorm"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dflash2.cu", .names = &.{ "nc_df2_norm", "nc_df2_norm16" }, .form = forms.norm_draft },
            },
        },
        .draft_conv => .{
            .metal = &.{
                .{ .of = .qwen4_moe, .file = "core/draft_ops.metal", .names = &.{"tf_dynamic_conv2"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_dflash2.metal", .names = &.{ "mg_df_conv_prep", "mg_df_conv_finish_add" } },
                .{ .of = .nemochonk, .file = "nemochonk/dflash2.metal", .names = &.{"nc_df2_conv"} },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "flashnext_dflash2.cu", .names = &.{"tf_fn_df2_conv"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/dflash2.cu", .names = &.{ "tf_mg_df_conv_prep", "tf_mg_df_conv_finish_add" } },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dflash2.cu", .names = &.{"nc_df2_conv"} },
            },
        },
        .draft_act => .{
            .metal = &.{
                .{ .of = .qwen4_moe, .file = "prefill/fn_prompt.metal", .names = &.{"pf_act"} },
                .{ .of = .nemochonk, .file = "nemochonk/dflash2.metal", .names = &.{"nc_df2_silu"}, .form = forms.silu_stable },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "flashnext_dflash2.cu", .names = &.{"tf_fn_df2_silu_mul"}, .form = forms.silu_stable },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dflash2.cu", .names = &.{"nc_df2_silu"}, .form = forms.silu_stable },
            },
        },
        .draft_attend => .{
            .metal = &.{
                .{ .of = .qwen4_moe, .file = "core/qwen4_dflash2.metal", .names = &.{ "tf_q4d2_scores", "tf_q4d2_attention" } },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_dflash2.metal", .names = &.{"mg_df_attn"} },
                .{ .of = .nemochonk, .file = "nemochonk/dflash2.metal", .names = &.{ "nc_df2_attend", "nc_df2_attend_merge" } },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "flashnext_dflash2.cu", .names = &.{ "tf_fn_df2_attend", "tf_fn_df2_attend_merge" } },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/dflash2.cu", .names = &.{"tf_mg_df_attn"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dflash2.cu", .names = &.{ "nc_df2_attend", "nc_df2_attend_merge" } },
            },
        },
        .draft_top => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/markov_topk.metal", .names = &.{ "tf_dsv41_markov_topk_part", "tf_dsv41_markov_topk_merge" } },
                .{ .of = .qwen4_moe, .file = "core/bf16_topk.metal", .names = &.{"tf_bf16_topk"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_dflash2.metal", .names = &.{ "mg_df_softcap_topk_p1", "mg_df_topk_p2" } },
                .{ .of = .nemochonk, .file = "nemochonk/dflash2.metal", .names = &.{ "nc_df2_topk32_part", "nc_df2_topk32_join" } },
            },
            .cuda = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/glue.cu", .names = &.{"ds_cands_kernel"} },
                .{ .of = .qwen4_moe, .file = "flashnext_dflash2.cu", .names = &.{ "tf_fn_df2_topk16_split", "tf_fn_df2_topk16_merge" } },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/dflash2.cu", .names = &.{ "tf_mg_df_softcap_topk_p1", "tf_mg_df_topk_p2" } },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dflash2.cu", .names = &.{ "nc_df2_topk32_part", "nc_df2_topk32_join" } },
            },
        },
        .draft_walk => .{
            .metal = &.{
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_dflash2.metal", .names = &.{"mg_df_walk"} },
                .{ .of = .nemochonk, .file = "nemochonk/dflash2.metal", .names = &.{"nc_df2_walk"} },
            },
            .cuda = &.{
                .{ .of = .qwen4_moe, .file = "flashnext_dflash2.cu", .names = &.{"tf_fn_df2_walk"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/dflash2.cu", .names = &.{"tf_mg_df_walk"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_dflash2.cu", .names = &.{"nc_df2_walk"} },
            },
        },
        .vision_attend => .{
            .metal = &.{
                .{ .of = .deepseek_v41, .file = "deepseek_v41/vision.metal", .names = &.{"tf_dsv41_vis_attn"} },
                .{ .of = .glm_loop, .file = "glm_loop/gl_vision.metal", .names = &.{"glv_attn_bf16"} },
                .{ .of = .muse_glimmer, .file = "muse_glimmer/mg_vision.metal", .names = &.{"mg_vis_attn"} },
                .{ .of = .nemochonk, .file = "nemochonk/vision.metal", .names = &.{"nc_vis_attn"} },
            },
            .cuda = &.{
                .{ .of = .muse_glimmer, .file = "muse_glimmer/vision.cu", .names = &.{"tf_mg_vis_attn"} },
                .{ .of = .nemochonk, .file = "nemochonk/nc_vision.cu", .names = &.{"nc_vis_attn"} },
            },
        },
    };
}
