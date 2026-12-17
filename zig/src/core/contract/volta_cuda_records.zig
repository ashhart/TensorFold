//! Gate 5 launch records for Volta (sm_70): every active kernel launched by the qualified sm_70 Qwen3.5 + DFlash2 path.
const std = @import("std");
const registry = @import("registry.zig");
const CudaRecord = registry.CudaRecord;
const none = registry.none;

/// Dynamic shared memory for hpattn_p256_ids_kernel on sm_70: 64 KiB tiles + 768 page ids (3 KiB) = 68,608 bytes.
pub const hpattn_p256_ids_dynamic: u32 = 65536 + 4 * 768;

/// Complete, deduplicated Gate 5 audit set for sm_70 (cubin-audited on sm_70, keeping sm_80..121 registry untouched).
pub const sm70 = [_]CudaRecord{
    // qmm_volta: Volta sm_70 mma.m8n8k4 affine-4 projections
    .{ .launch = .{ .name = "qmm_volta tf_volta_pack4_words", .symbol = "tf_volta_pack4_words", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_pack4_scales", .symbol = "tf_volta_pack4_scales", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_prep", .symbol = "tf_volta_prep", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_prep_frag", .symbol = "tf_volta_prep_frag", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_mt1", .symbol = "tf_volta_qmm4_mt1", .image = "qmm_volta", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_mt1_frag", .symbol = "tf_volta_qmm4_mt1_frag", .image = "qmm_volta", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_mt2_frag", .symbol = "tf_volta_qmm4_mt2_frag", .image = "qmm_volta", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_mt4_frag", .symbol = "tf_volta_qmm4_mt4_frag", .image = "qmm_volta", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_reduce", .symbol = "tf_volta_reduce", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmm_volta tf_volta_qmm4_prefill", .symbol = "tf_volta_qmm4_prefill", .image = "qmm_volta", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // prefill_attention_volta: Volta causal prompt attention (64 KiB base + optional 3 KiB page-id table)
    .{ .launch = .{ .name = "prefill_attention volta hpattn_whole", .symbol = "_ZN20tf_prefill_attention19hpattn_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifi", .image = "prefill_attention_volta", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "prefill_attention volta hpattn_paged", .symbol = "_ZN20tf_prefill_attention13hpattn_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi", .image = "prefill_attention_volta", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "prefill_attention volta hpattn_p256", .symbol = "_ZN20tf_prefill_attention18hpattn_p256_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi", .image = "prefill_attention_volta", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "prefill_attention volta hpattn_p256_ids", .symbol = "_ZN20tf_prefill_attention22hpattn_p256_ids_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi", .image = "prefill_attention_volta", .threads = 256, .dynamic = hpattn_p256_ids_dynamic, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // gdn_prefill: prompt DeltaNet chain
    .{ .launch = .{ .name = "gdn_prefill volta chain_kernel", .symbol = "_ZN14tf_gdn_prefill12chain_kernelI13__nv_bfloat16S1_Li64ELi32EEEvPKT_S4_PKS1_PKfPKT0_S8_PfPS1_iii", .image = "gdn_prefill", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // qwen35: active decode/prompt kernels (excludes 1024-thread legacy attention and BF16 shift norms)
    .{ .launch = .{ .name = "qwen35 volta tf_q35_norm", .symbol = "tf_q35_norm", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_sums", .symbol = "tf_q35_sums", .image = "qwen35", .threads = 64, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_argmax_slices", .symbol = "tf_q35_argmax_slices", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_argmax_merge", .symbol = "tf_q35_argmax_merge", .image = "qwen35", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_pre", .symbol = "tf_q35_gdn_pre", .image = "qwen35", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_conv_commit", .symbol = "tf_q35_conv_commit", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_chain", .symbol = "tf_q35_gdn_chain", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_1", .symbol = "tf_q35_gdn_slots_1", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_2", .symbol = "tf_q35_gdn_slots_2", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_4", .symbol = "tf_q35_gdn_slots_4", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_8", .symbol = "tf_q35_gdn_slots_8", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_gdn_slots_16", .symbol = "tf_q35_gdn_slots_16", .image = "qwen35", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_rope", .symbol = "tf_q35_rope", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_tap", .symbol = "tf_q35_tap", .image = "qwen35", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_partial", .symbol = "tf_q35_attn_partial", .image = "qwen35", .threads = 128, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_rows", .symbol = "tf_q35_attn_rows", .image = "qwen35", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_merge", .symbol = "tf_q35_attn_merge", .image = "qwen35", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_partial_whole", .symbol = "tf_q35_attn_partial_whole", .image = "qwen35", .threads = 128, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_rows_whole", .symbol = "tf_q35_attn_rows_whole", .image = "qwen35", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35 volta tf_q35_attn_rows_join", .symbol = "tf_q35_attn_rows_join", .image = "qwen35", .threads = 256, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // qwen35_keep: state commit/compaction
    .{ .launch = .{ .name = "qwen35_keep volta tf_q35k_apply", .symbol = "tf_q35k_apply", .image = "qwen35_keep", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_keep volta tf_q35k_apply_pend", .symbol = "tf_q35k_apply_pend", .image = "qwen35_keep", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_keep volta tf_q35k_conv", .symbol = "tf_q35k_conv", .image = "qwen35_keep", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_keep volta tf_q35k_compact", .symbol = "tf_q35k_compact", .image = "qwen35_keep", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // qwen35_draft: active DFlash2 drafter kernels (excludes DSpine bridge/sender kernels)
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_gather_rows", .symbol = "tf_q35d_gather_rows", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_dyn_conv_batch", .symbol = "tf_q35d_dyn_conv_batch", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_norm_rope_batch", .symbol = "tf_q35d_norm_rope_batch", .image = "qwen35_draft", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_mask_rows", .symbol = "tf_q35d_mask_rows", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_attn_partial", .symbol = "tf_q35d_attn_partial", .image = "qwen35_draft", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_attn_merge", .symbol = "tf_q35d_attn_merge", .image = "qwen35_draft", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_table", .symbol = "tf_q35d_table", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qwen35_draft volta tf_q35d_transpose", .symbol = "tf_q35d_transpose", .image = "qwen35_draft", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // sample: active sampling and top-k kernels
    .{ .launch = .{ .name = "sample volta tf_draw", .symbol = "tf_draw", .image = "sample", .threads = 1024, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_draw_ids_rows", .symbol = "tf_draw_ids_rows", .image = "sample", .threads = 1024, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_draw_pitched", .symbol = "tf_draw_pitched", .image = "sample", .threads = 1024, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_logprob_rows", .symbol = "tf_logprob_rows", .image = "sample", .threads = 1024, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_grammar_mask", .symbol = "tf_grammar_mask", .image = "sample", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_penalize_rows", .symbol = "tf_penalize_rows", .image = "sample", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_topk_slices", .symbol = "tf_topk_slices", .image = "sample", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "sample volta tf_topk_merge", .symbol = "tf_topk_merge", .image = "sample", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // nvfp4_experts: Volta sm_70 small-item quarter-unit decode/verify, classic/waves decode, and FACT prompt tiles
    .{ .launch = .{ .name = "nvfp4_experts volta tf_nvfp4_sm70_row1_up", .symbol = "tf_nvfp4_sm70_row1_up", .image = "nvfp4_experts", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts volta tf_nvfp4_sm70_row1_down", .symbol = "tf_nvfp4_sm70_row1_down", .image = "nvfp4_experts", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts volta decode gate-up", .symbol = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", .image = "nvfp4_experts", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts volta decode down f32", .symbol = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", .image = "nvfp4_experts", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts volta waves gate-up", .symbol = "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", .image = "nvfp4_experts", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts volta waves down f32", .symbol = "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", .image = "nvfp4_experts", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts volta half gate-up", .symbol = "_ZN16tf_nvfp4_experts17nvfp4_expert_halfILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", .image = "nvfp4_experts", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts volta tf_nvfp4_fact_swiglu", .symbol = "tf_nvfp4_fact_swiglu", .image = "nvfp4_experts", .threads = 128, .dynamic = 34816, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts volta tf_nvfp4_fact_down_f32", .symbol = "tf_nvfp4_fact_down_f32", .image = "nvfp4_experts", .threads = 256, .dynamic = 34816, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // experts_bf16 and fp8_experts: Volta sm_70 embedded MTP draft-head expert kernels
    .{ .launch = .{ .name = "experts_bf16 volta tf_bf16_experts_swiglu", .symbol = "tf_bf16_experts_swiglu", .image = "experts_bf16", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "experts_bf16 volta tf_bf16_experts_down_f32", .symbol = "tf_bf16_experts_down_f32", .image = "experts_bf16", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "experts_bf16 volta tf_bf16_experts_prompt_swiglu", .symbol = "tf_bf16_experts_prompt_swiglu", .image = "experts_bf16", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "experts_bf16 volta tf_bf16_experts_prompt_down_f32", .symbol = "tf_bf16_experts_prompt_down_f32", .image = "experts_bf16", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "fp8_experts volta decode gate-up", .symbol = "_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", .image = "fp8_experts", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "fp8_experts volta decode down f32", .symbol = "_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", .image = "fp8_experts", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "fp8_experts volta prompt gate-up", .symbol = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", .image = "fp8_experts", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "fp8_experts volta prompt down f32", .symbol = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", .image = "fp8_experts", .threads = 128, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // p2p_collective: Volta sm_70 direct CUDA IPC P2P all-gather and rank-order FP32 all-reduce
    .{ .launch = .{ .name = "p2p_collective volta tf_p2p_gather", .symbol = "tf_p2p_gather", .image = "p2p_collective", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "p2p_collective volta tf_p2p_sum_f32", .symbol = "tf_p2p_sum_f32", .image = "p2p_collective", .threads = 256, .min_sm = 70, .max_sm = 70 }, .usage = none },
    // Volta sm_70 opt-in FP16 Tensor Core (mma.m8n8k4) fatbins behind TF_CUDA_VOLTA_FP16=1
    .{ .launch = .{ .name = "qmmf_vtc volta fp4 bm64", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf_vtc", .threads = 128, .dynamic = 41984, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmmf_vtc volta bf16 bm64", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf_vtc", .threads = 128, .dynamic = 65536, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "qmmf_vtc volta fp4 bm16 half", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi0ELi16ELi32ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf_vtc", .threads = 128, .dynamic = 12800, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts_vtc volta row1_up", .symbol = "tf_nvfp4_sm70_row1_up", .image = "nvfp4_experts_vtc", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts_vtc volta row1_down", .symbol = "tf_nvfp4_sm70_row1_down", .image = "nvfp4_experts_vtc", .threads = 32, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts_vtc volta fact_swiglu", .symbol = "tf_nvfp4_fact_swiglu", .image = "nvfp4_experts_vtc", .threads = 128, .dynamic = 34816, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "nvfp4_experts_vtc volta fact_down_f32", .symbol = "tf_nvfp4_fact_down_f32", .image = "nvfp4_experts_vtc", .threads = 256, .dynamic = 34816, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_attn_vtc volta fn_attn_chunks", .symbol = "fn_attn_chunks", .image = "flashnext_attn_vtc", .threads = 128, .dynamic = 43520, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_attn_vtc volta fn_attn_chunks_one", .symbol = "fn_attn_chunks_one", .image = "flashnext_attn_vtc", .threads = 128, .dynamic = 26624, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_attn_vtc volta fn_attn_chunks_ahead", .symbol = "fn_attn_chunks_ahead", .image = "flashnext_attn_vtc", .threads = 128, .dynamic = 77312, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_attn_vtc volta fn_attn_fused", .symbol = "fn_attn_fused", .image = "flashnext_attn_vtc", .threads = 128, .dynamic = 26624, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_attn_vtc volta fn_attn_chunks_one_paged", .symbol = "fn_attn_chunks_one_paged", .image = "flashnext_attn_vtc", .threads = 128, .dynamic = 26624, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_attn_vtc volta fn_attn_chunks_ahead_paged", .symbol = "fn_attn_chunks_ahead_paged", .image = "flashnext_attn_vtc", .threads = 128, .dynamic = 77312, .opt_in = true, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_attn_vtc volta fn_attn_fused_paged", .symbol = "fn_attn_fused_paged", .image = "flashnext_attn_vtc", .threads = 128, .dynamic = 26624, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_hcn_vtc volta fn_hcn_down2", .symbol = "fn_hcn_down2", .image = "flashnext_hcn_vtc", .threads = 224, .dynamic = 13312, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_hcn_vtc volta fn_hcn_down3", .symbol = "fn_hcn_down3", .image = "flashnext_hcn_vtc", .threads = 224, .dynamic = 19968, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_hcn_vtc volta fn_hcn_down4", .symbol = "fn_hcn_down4", .image = "flashnext_hcn_vtc", .threads = 224, .dynamic = 26624, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_hcn_vtc volta fn_hcn_up3", .symbol = "fn_hcn_up3", .image = "flashnext_hcn_vtc", .threads = 256, .dynamic = 43776, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_hcn_qwen4_vtc volta fn_hcn_down2", .symbol = "fn_hcn_down2", .image = "flashnext_hcn_qwen4_vtc", .threads = 224, .dynamic = 13312, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_hcn_qwen4_vtc volta fn_hcn_down3", .symbol = "fn_hcn_down3", .image = "flashnext_hcn_qwen4_vtc", .threads = 224, .dynamic = 19968, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_hcn_qwen4_vtc volta fn_hcn_down4", .symbol = "fn_hcn_down4", .image = "flashnext_hcn_qwen4_vtc", .threads = 224, .dynamic = 26624, .min_sm = 70, .max_sm = 70 }, .usage = none },
    .{ .launch = .{ .name = "flashnext_hcn_qwen4_vtc volta fn_hcn_up3", .symbol = "fn_hcn_up3", .image = "flashnext_hcn_qwen4_vtc", .threads = 256, .dynamic = 43776, .min_sm = 70, .max_sm = 70 }, .usage = none },
};

test "volta sm_70 Gate 5 records: unique names and symbols, exact sm_70 bounds, and p256_ids shared budget" {
    var names: std.StringHashMapUnmanaged(void) = .empty;
    defer names.deinit(std.testing.allocator);
    var seen_gdn = false;
    var seen_norm = false;
    var seen_sums = false;
    var seen_p256_ids = false;
    var seen_row1_up = false;
    var seen_row1_down = false;
    var vtc_images: std.StringHashMapUnmanaged(void) = .empty;
    defer vtc_images.deinit(std.testing.allocator);
    for (sm70, 0..) |r, i| {
        try std.testing.expectEqual(@as(u32, 70), r.launch.min_sm);
        try std.testing.expectEqual(@as(u32, 70), r.launch.max_sm);
        try std.testing.expect(r.launch.threads > 0);
        try std.testing.expect(!(try names.fetchPut(std.testing.allocator, r.launch.name, {}) != null));
        for (sm70[0..i]) |prev| {
            try std.testing.expect(!(std.mem.eql(u8, prev.launch.image, r.launch.image) and std.mem.eql(u8, prev.launch.symbol, r.launch.symbol)));
        }
        if (std.mem.eql(u8, r.launch.image, "gdn_prefill")) seen_gdn = true;
        if (std.mem.eql(u8, r.launch.symbol, "tf_q35_norm")) seen_norm = true;
        if (std.mem.eql(u8, r.launch.symbol, "tf_q35_sums")) seen_sums = true;
        if (std.mem.eql(u8, r.launch.name, "prefill_attention volta hpattn_p256_ids")) {
            try std.testing.expectEqual(hpattn_p256_ids_dynamic, r.launch.dynamic);
            seen_p256_ids = true;
        }
        if (std.mem.eql(u8, r.launch.symbol, "tf_nvfp4_sm70_row1_up")) seen_row1_up = true;
        if (std.mem.eql(u8, r.launch.symbol, "tf_nvfp4_sm70_row1_down")) seen_row1_down = true;
        if (std.mem.endsWith(u8, r.launch.image, "_vtc")) try vtc_images.put(std.testing.allocator, r.launch.image, {});
    }
    try std.testing.expect(seen_gdn and seen_norm and seen_sums and seen_p256_ids and seen_row1_up and seen_row1_down);
    try std.testing.expectEqual(@as(usize, 5), vtc_images.count());
    for ([_][]const u8{ "qmmf_vtc", "nvfp4_experts_vtc", "flashnext_attn_vtc", "flashnext_hcn_vtc", "flashnext_hcn_qwen4_vtc" }) |img|
        try std.testing.expect(vtc_images.contains(img));
}
