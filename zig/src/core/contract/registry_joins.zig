//! registry.zig's record joins, one module a line, in order; add a module beside its family's lines, not at the end.
const registry = @import("registry.zig");

pub const cuda_after = @import("registry_media.zig").cuda ++
    @import("nemotron_prompt_records.zig").cuda ++
    @import("glm_cuda_records.zig").cuda ++
    @import("tfq3_records.zig").cuda ++
    @import("tfq5_records.zig").cuda ++
    @import("tfq6_rows_records.zig").cuda ++
    @import("tfq6_moe_rows_records.zig").cuda ++
    @import("flashnext_qsa_cl_records.zig").cuda ++
    @import("tfq5_grouped_records.zig").cuda ++
    @import("tfq5_mma_records.zig").cuda ++
    @import("ergo_records.zig").cuda ++
    @import("tfq5_moe_shared_records.zig").cuda ++
    @import("tfq6_records.zig").cuda ++
    @import("glm_tfq3_prompt_records.zig").cuda ++
    @import("registry_shared_attention.zig").records(registry.CudaRecord) ++
    @import("sparse_attention_records.zig").cuda ++
    @import("sparse_index_records.zig").cuda ++
    @import("gemma_cuda_records.zig").cuda ++
    @import("spark_cuda_records.zig").cuda ++
    @import("act_situ_records.zig").cuda ++
    @import("row_cuda_records.zig").cuda ++
    @import("flashnext_tile_records.zig").cuda ++
    @import("flashnext_dflash2_cuda_records.zig").cuda ++
    @import("window_rows_records.zig").cuda ++
    @import("window_vonly_records.zig").cuda ++
    @import("modelopt_lane_records.zig").cuda ++
    @import("nvfp4_fact_records.zig").cuda ++
    @import("nvfp4_thor_records.zig").records ++
    @import("thor_union_records.zig").records ++
    @import("thor_vl1_mask_records.zig").records ++
    @import("nvfp4_experts32_records.zig").cuda ++
    @import("experts_bf16_records.zig").cuda ++
    @import("experts_mxfp4_records.zig").cuda ++
    @import("lane_half_records.zig").cuda ++
    @import("lane_fused_records.zig").cuda ++
    @import("pocket_records.zig").cuda ++
    @import("minimax_cuda_records.zig").cuda ++
    @import("bytehinge_cuda_records.zig").cuda ++
    @import("inkling2_cuda_records.zig").cuda ++
    @import("inkling2_dflash2_cuda_records.zig").cuda ++
    @import("ernie5_5_records.zig").cuda ++
    @import("gigachat4_records.zig").cuda ++
    @import("nemotron_decision_records.zig").cuda ++
    @import("moss_image_cuda_records.zig").cuda ++
    @import("qwen_image_cuda_records.zig").cuda ++
    @import("ideogram46_cuda_records.zig").cuda ++
    @import("nemo_audio_cuda_records.zig").cuda ++
    @import("idol_cuda_sets.zig").cuda ++
    @import("qwen3_asr_cuda_records.zig").cuda ++
    @import("zonos3_cuda_records.zig").cuda ++
    @import("hy4_engram_fp8_records.zig").cuda ++
    @import("hy4_index_paged_records.zig").cuda ++
    @import("exl3_dense_records.zig").cuda ++
    @import("exl3_finish_records.zig").cuda ++
    @import("lfm2_moe_cuda_records.zig").cuda ++
    @import("lfm3_cuda_records.zig").cuda ++
    @import("dense_attention_records.zig").cuda ++
    @import("dots_mocr_cuda_records.zig").cuda ++
    @import("hy4_ihc_hc_records.zig").cuda ++
    @import("hy4_route_rows_records.zig").cuda ++
    @import("hy4_fitq2_cuda_records.zig").cuda ++
    @import("hy4_mla_paged_records.zig").cuda ++
    @import("fitq_cuda_records.zig").cuda ++
    @import("muse_glimmer_nvfp4_records.zig").cuda ++
    @import("nemochonk_tp_cuda_records.zig").cuda ++
    @import("nemochonk_dsa_topk_cuda_records.zig").cuda ++
    @import("nemochonk_head_screen_cuda_records.zig").cuda ++
    @import("nemochonk_vision_cuda_records.zig").cuda ++
    @import("sioq_cuda_records.zig").cuda;
pub const nvcc_132_after = @import("registry_learning.zig").cuda_132 ++
    @import("paging_pending.zig").cuda_132 ++
    @import("lfm2_moe_cuda_records.zig").cuda_132 ++
    @import("nemotron_prompt_records.zig").cuda_132 ++
    @import("glm_cuda_records.zig").cuda_132 ++
    @import("qwen_served_records.zig").cuda_132 ++
    @import("flashnext_tile_records.zig").cuda_132 ++
    @import("flashnext_dflash2_cuda_records.zig").cuda_132 ++
    @import("nvfp4_fact_records.zig").cuda_132 ++
    @import("experts_bf16_records.zig").cuda_132 ++
    @import("hy4_route_rows_records.zig").cuda_132 ++
    @import("pocket_records.zig").cuda_132 ++
    @import("minimax_cuda_records.zig").cuda_132 ++
    @import("inkling2_cuda_records.zig").cuda_132 ++
    @import("qwen3_asr_cuda_records.zig").cuda_132 ++
    @import("nemochonk_tp_cuda_records.zig").cuda_132 ++
    @import("nemochonk_dsa_topk_cuda_records.zig").cuda_132 ++
    @import("nemochonk_head_screen_cuda_records.zig").cuda_132 ++
    @import("nemochonk_vision_cuda_records.zig").cuda_132;
pub const nvcc_133_after = @import("flashnext_tile_records.zig").cuda_133 ++
    @import("flashnext_dflash2_cuda_records.zig").cuda_133 ++
    @import("glm_cuda_records.zig").cuda_133 ++
    @import("nvcc_133_records.zig").cuda_133 ++
    @import("minimax_cuda_records.zig").cuda_133 ++
    @import("inkling2_cuda_records.zig").cuda_133 ++
    @import("nvfp4_experts32_records.zig").cuda_133 ++
    @import("paging_pending.zig").cuda_133 ++
    @import("experts_bf16_records.zig").cuda_133 ++
    @import("int4_records.zig").cuda_133;
pub const cuda_sets_after = [_]registry.CudaSet{
    .{ .release = .{ .major = 13, .minor = 4 }, .usage = &@import("mhc_cuda_records.zig").cuda_134 },
    .{ .release = .{ .major = 13, .minor = 5 }, .usage = &(@import("dense_rows_cuda_pending.zig").cuda_135 ++ @import("dsv41_release_records.zig").cuda_135 ++ @import("qwen4_qsa_reuse_records.zig").cuda_135) },
};
pub const cuda_pending = @import("gemma_moe.zig").records ++ @import("nvfp4_prefill_records.zig").records ++
    @import("qmmf_sk1_pending.zig").records ++
    @import("gemma_exlr8_records.zig").cuda ++ @import("draft_staged_records.zig").records ++ @import("draft_gather_records.zig").records ++ @import("qwen_exlr8_records.zig").cuda ++ @import("exlr8_records.zig").cuda ++ @import("mhc_cuda_records.zig").cuda ++ @import("loop_cuda_records.zig").cuda ++ @import("glm_decode_records.zig").records ++
    @import("roce_sum_records.zig").records ++
    @import("uocr_cuda_records.zig").cuda ++
    @import("qwen_whole_records.zig").records ++
    @import("glm_mtp_pick_records.zig").records ++
    @import("qwen_decode_w2_records.zig").records ++
    @import("qwen_merge_wide_records.zig").records ++
    @import("qwen_prompt_split_records.zig").records ++
    @import("qwen_prompt_coop_records.zig").records ++
    @import("qwen_int8_tiles_records.zig").records ++
    @import("flashnext_tile_records.zig").pending ++
    @import("int4_records.zig").records ++
    @import("exl3_prompt_pending.zig").records ++
    @import("exl3_items_records.zig").cuda ++
    @import("exl3_mul1_prompt_records.zig").cuda ++
    @import("fitq2_cuda_records.zig").cuda ++
    @import("nemotron_draw_records.zig").records ++
    @import("cuda_lane_pending.zig").records ++
    @import("glm_index_nan_pending.zig").records ++
    @import("qwen4_qsa_reuse_records.zig").records ++
    @import("qmmf_quarter_records.zig").cuda ++
    @import("moss_image_encoder_records.zig").records ++
    @import("moss_image_decoder_records.zig").records ++
    @import("weight_only_records.zig").cuda ++
    @import("weight_only_fast_records.zig").cuda ++
    @import("projection_tile_records.zig").cuda ++
    @import("hc_activation_records.zig").cuda ++
    @import("qwen4_hcn_rows.zig").cuda ++
    @import("qwen4_records.zig").cuda ++
    @import("q4wide_records.zig").cuda ++
    @import("qwen4_moe_records.zig").cuda ++ @import("qwen4_paged_attn_pending.zig").records ++
    @import("qwen4_m1_opt_records.zig").cuda ++
    @import("utq_cuda_records.zig").cuda ++
    @import("utq_cuda_records.zig").qwen4_hcn_gs64 ++
    @import("qwen4_m1_opt_records.zig").pending ++
    @import("ricursive_cuda_records.zig").cuda ++
    @import("ricursive_prep_records.zig").cuda ++
    @import("ricursive_attn_records.zig").cuda ++
    @import("ricursive_dflash2_attn_records.zig").cuda ++
    @import("ricursive_dflash2_records.zig").cuda ++
    @import("inkling2_ops_records.zig").pending ++
    @import("inkling2_ops_records.zig").conv_v2_pending ++
    @import("inkling2_experts_records.zig").pending ++
    @import("inkling2_attn_records.zig").pending ++
    @import("registry_media.zig").cuda_pending ++
    @import("h3_image_cuda_records.zig").records ++
    @import("dense_rows_cuda_pending.zig").records ++
    @import("dots_mocr_cuda_records.zig").pending ++
    @import("gdn_vsplit_records.zig").records ++
    @import("tfq6_records.zig").pending ++
    @import("tfq3_grouped_pending.zig").records ++
    @import("muse_glimmer_cuda_records.zig").pending ++
    @import("muse_cuda_records.zig").pending;
pub const metal_before = @import("fitq_metal_records.zig").metal ++
    @import("fitq2_metal_records.zig").metal ++
    @import("fitq_metal_records.zig").v2_metal ++
    @import("fitq2_moe_records.zig").metal ++
    @import("sioq_metal_records.zig").metal ++
    @import("w4a8_metal_records.zig").records ++ @import("fsr_records.zig").metal ++
    @import("tfq3_records.zig").metal ++
    @import("clef_metal_records.zig").records ++
    @import("scale_index_records.zig").metal ++
    @import("lfm3_records.zig").metal;
pub const all_metal = @import("gemma_exlr8_records.zig").metal ++ @import("exlr8_records.zig").metal ++ @import("penalties_records.zig").records ++
    @import("lane_q8_records.zig").records ++
    @import("attention_pv_records.zig").records ++
    registry.metal ++
    @import("q27_mixed_records.zig").records ++
    @import("q27_qk_records.zig").records ++
    @import("qwen27_records.zig").metal ++
    @import("delta_slots_records.zig").records ++
    @import("delta_slots_records.zig").columns ++
    @import("q27_out_sums_records.zig").records ++
    @import("flashnext_pending.zig").records ++
    @import("simd_pairs_records.zig").records ++
    @import("simd_half_records.zig").records ++
    @import("glm_ep_records.zig").records ++
    @import("metal_pair_records.zig").records ++
    @import("glm_rows_records.zig").records ++
    @import("glm_launch_records.zig").records ++
    @import("glm_tap_records.zig").records ++
    @import("core_blocks_records.zig").records ++
    @import("utq_metal_records.zig").records ++
    @import("exl3_nax_records.zig").records ++
    @import("exl3_nax_int8_records.zig").records ++
    @import("muse_glimmer_exl3_records.zig").records ++
    @import("muse_glimmer_attn_records.zig").records ++
    @import("glm_dflash_records.zig").records ++
    @import("glm_mtp_records.zig").records ++
    @import("row_wide_records.zig").records ++
    @import("gguf_row_records.zig").records ++
    @import("weight_only_records.zig").metal ++
    @import("weight_only_fast_records.zig").metal ++
    @import("grouped_records.zig").metal ++
    @import("prompt_index_records.zig").metal ++
    @import("hc_activation_records.zig").metal ++
    @import("qwen4_records.zig").metal ++
    @import("qwen4_nvfp4_records.zig").metal ++
    @import("qwen4_dflash2_records.zig").metal ++
    @import("qwen4_blocks_records.zig").metal ++
    @import("qwen4_metal4_records.zig").metal ++
    @import("qwen35_ane_records.zig").records ++
    @import("tree_round_metal_records.zig").records ++
    @import("q27_stack_records.zig").records ++
    @import("lfm2_records.zig").records ++
    @import("nemotron_experts_records.zig").records ++
    @import("nemotron_pages_records.zig").records ++
    @import("nemotron_attention_records.zig").records ++
    @import("nemotron_prompt_mask_records.zig").records ++
    @import("nemotron_ssd_records.zig").records ++
    @import("flashnext_attention_records.zig").records ++
    @import("flashnext_35b_records.zig").records ++
    @import("flashnext_ane_records.zig").records ++
    @import("spark25_records.zig").records ++
    @import("gemma_attention_records.zig").records ++
    @import("moss_image_records.zig").records ++
    @import("idol_dino_records.zig").records ++
    @import("idol_records.zig").records ++
    @import("h3_image_records.zig").records ++
    @import("dsv41_metal_records.zig").records ++
    @import("nemochonk_dsa_records.zig").records ++
    @import("nemochonk_exl3_metal_records.zig").records ++
    @import("minimax_records.zig").records ++
    @import("ling_route_records.zig").records ++
    @import("ling_mla_records.zig").records ++
    @import("ling_tfq6_records.zig").records ++
    @import("ling_dspark_records.zig").records ++
    @import("ling_fp8_records.zig").records ++
    @import("ling_window_records.zig").records ++
    @import("qwen27_moe_records.zig").records ++
    @import("qwen27_dspine_records.zig").records ++
    @import("qwen27_prompt_records.zig").records ++
    @import("affine_gather_records.zig").records ++
    @import("inkling2_attention_metal_records.zig").records ++
    @import("inkling2_glue_metal_records.zig").records ++
    @import("inkling2_affine4_metal_records.zig").records ++
    @import("inkling2_experts_metal_records.zig").records ++
    @import("inkling2_exl3_units_metal_records.zig").records ++
    @import("inkling2_exl3_wave_metal_records.zig").records ++
    @import("inkling2_exl3_draft_metal_records.zig").records ++
    @import("inkling2_mma_metal_records.zig").records ++
    @import("inkling2_dense_metal_records.zig").records ++
    @import("inkling2_units_metal_records.zig").records ++
    @import("inkling2_loop_metal_records.zig").records ++
    @import("inkling2_runtime_metal_records.zig").records ++
    @import("inkling2_tree_metal_records.zig").records ++
    @import("inkling2_dspark_metal_records.zig").records ++
    @import("inkling2_dspark_units_metal_records.zig").records ++
    @import("inkling2_vision_metal_records.zig").records ++
    @import("inkling2_dflash2_metal_records.zig").records ++
    @import("inkling2_sample_metal_records.zig").records ++
    @import("inkling2_small_metal_records.zig").records ++
    @import("inkling2_small_dspark_metal_records.zig").records ++
    @import("inkling2_semiar_metal_records.zig").records ++
    @import("flint_records.zig").records ++
    @import("hy4_records.zig").metal ++
    @import("uocr_records.zig").records ++
    @import("qwen3_asr_metal_records.zig").records ++
    @import("bolt_records.zig").records ++
    @import("steer_records.zig").metal ++
    @import("ricursive_records.zig").records ++
    @import("dory_metal_records.zig").records ++
    @import("zonos3_records.zig").records ++
    @import("mlx_tf_tfq5_records.zig").records;
pub const landed_cuda = registry.cuda ++ @import("muse_cuda_records.zig").cuda ++
    @import("dory_cuda_records.zig").cuda ++
    @import("ricursive_tp2_records.zig").cuda ++
    @import("ricursive_tp2_draft_records.zig").cuda ++
    registry.gradient_pending ++
    registry.qwen_learning_pending ++
    @import("paging_pending.zig").extra ++
    @import("qwen_served_records.zig").records ++
    cuda_pending ++
    @import("qwen_decode_pending.zig").records ++
    @import("qwen_bf16_norm_records.zig").records ++
    @import("joint_cuda_records.zig").records ++
    @import("clef_cuda_records.zig").records ++
    registry.glm_pending.sampling ++
    @import("glm_kv_pending.zig").records ++
    @import("mla_cuda_records.zig").records ++
    @import("exl3_grouped_records.zig").records ++
    @import("proposal_sampling_records.zig").records ++
    @import("flashnext_pages_pending.zig").records ++
    @import("flashnext_heads_records.zig").records ++
    @import("glm_f32w_pending.zig").records ++
    @import("penalty_sampling_records.zig").records ++
    registry.repetition_sampling.records ++
    @import("flashnext_attn_lanes_pending.zig").records ++
    @import("flashnext_loop_records.zig").records ++
    @import("glm_l2pf_pending.zig").records ++
    @import("ling_cuda_records.zig").records ++
    @import("nemochonk_exl3_cuda_records.zig").records;
pub const all_cuda = @import("qmmf_prompt_records.zig").records ++
    @import("qmmf_exact_records.zig").records ++
    @import("moetile_records.zig").records ++
    @import("qmmf_bf16_tails_records.zig").records ++
    @import("qmmf_many_records.zig").records ++
    @import("gb10_many_records.zig").records ++
    @import("nvfp4_tile_pending.zig").records ++
    @import("nvfp4_fact128_pending.zig").records ++
    landed_cuda ++
    dsv41_pending ++
    @import("dsv41_release_records.zig").cuda ++
    @import("inc4_pending.zig").trees ++
    @import("inc4_pending.zig").rows ++
    @import("affine_verify_records.zig").records;
pub const dsv41_pending = @import("registry_union.zig").extra(
    landed_cuda,
    @import("dsv41_pending_1.zig").records ++
        @import("dsv41_pending_2.zig").records,
);

test {
    _ = @import("mla_cuda_records.zig");
    _ = @import("inkling2_cuda_records.zig");
    _ = @import("inkling2_attention_metal_records.zig");
    _ = @import("inkling2_glue_metal_records.zig");
    _ = @import("inkling2_affine4_metal_records.zig");
    _ = @import("inkling2_experts_metal_records.zig");
    _ = @import("inkling2_exl3_units_metal_records.zig");
    _ = @import("inkling2_exl3_wave_metal_records.zig");
    _ = @import("inkling2_exl3_draft_metal_records.zig");
    _ = @import("inkling2_semiar_metal_records.zig");
    _ = @import("inkling2_mma_metal_records.zig");
    _ = @import("inkling2_dense_metal_records.zig");
    _ = @import("inkling2_units_metal_records.zig");
    _ = @import("inkling2_loop_metal_records.zig");
    _ = @import("inkling2_runtime_metal_records.zig");
    _ = @import("inkling2_tree_metal_records.zig");
    _ = @import("inkling2_dspark_metal_records.zig");
    _ = @import("inkling2_dspark_units_metal_records.zig");
    _ = @import("inkling2_sample_metal_records.zig");
    _ = @import("h3_image_cuda_records.zig");
    _ = @import("inkling2_vision_metal_records.zig");
    _ = @import("inkling2_dflash2_metal_records.zig");
    _ = @import("inkling2_small_metal_records.zig");
    _ = @import("inkling2_small_dspark_metal_records.zig");
    _ = @import("zonos3_cuda_records.zig");
    _ = @import("qwen35_ane_records.zig");
    _ = @import("hy4_ihc_hc_records.zig");
    _ = @import("ling_fp8_records.zig");
    _ = @import("qmmf_many_records.zig");
    _ = @import("hy4_route_rows_records.zig");
    _ = @import("hy4_fitq2_cuda_records.zig");
    _ = @import("hy4_engram_fp8_records.zig");
    _ = @import("hy4_mla_paged_records.zig");
    _ = @import("hy4_index_paged_records.zig");
    _ = @import("qwen4_blocks_records.zig");
    _ = @import("qwen4_metal4_records.zig");
    _ = @import("flashnext_dflash2_cuda_records.zig");
    _ = @import("dory_metal_records.zig");
    _ = @import("dsv41_release_records.zig");
    _ = @import("fitq_cuda_records.zig");
    _ = @import("utq_cuda_records.zig");
    _ = @import("sioq_cuda_records.zig");
    _ = @import("qmmf_quarter_records.zig");
    _ = @import("exl3_items_records.zig");
    _ = @import("exl3_mul1_prompt_records.zig");
    _ = @import("fitq2_cuda_records.zig");
    _ = @import("exl3_nax_records.zig");
    _ = @import("exl3_nax_int8_records.zig");
    _ = @import("muse_glimmer_exl3_records.zig");
    _ = @import("muse_glimmer_attn_records.zig");
    _ = @import("mlx_tf_tfq5_records.zig");
    _ = @import("gguf_row_records.zig");
    _ = @import("nemochonk_exl3_cuda_records.zig");
    _ = @import("nemochonk_tp_cuda_records.zig");
    _ = @import("nemochonk_dsa_topk_cuda_records.zig");
    _ = @import("nemochonk_head_screen_cuda_records.zig");
    _ = @import("nemochonk_vision_cuda_records.zig");
    _ = @import("muse_glimmer_cuda_records.zig");
    _ = @import("muse_cuda_records.zig");
    _ = @import("utq_metal_records.zig");
}
