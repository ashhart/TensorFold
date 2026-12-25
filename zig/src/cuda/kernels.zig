//! Our .cu kernels as fatbins built at build time with each Python extension's nvcc flags, embedded in the binary.

const std = @import("std");
const options = @import("kernel_options");

fn Blob(comptime import_name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(import_name).*;
    };
}

/// False in host-only builds (no nvcc, no prebuilt fatbins); every image is then empty.
pub const available = options.with_kernels;
/// Whether Flash Next's lane backend serves the qwen4_moe shape set (-Dflashnext-qwen4-moe).
pub const flashnext_qwen4_moe = options.flashnext_qwen4_moe;
/// The one SM (10 * major + minor) every image is built for (-Dgpu), or null for a build that holds several.
pub const built_sm: ?u32 = options.built_sm;
/// The embedded images' declared SASS capabilities; empty means unknown for a custom prebuilt bundle.
pub const target_sms: []const u32 = options.sms;

pub fn supports(capability: u32) ?bool {
    if (!available) return false;
    if (target_sms.len == 0) return null;
    return covers(target_sms, capability);
}

/// Whether SASS for `sms` runs on `capability`: exact match (including sm_70), or on 8.x a lower minor of its major.
pub fn covers(sms: []const u32, capability: u32) bool {
    for (sms) |sm| {
        if (sm == capability) return true;
        if (sm >= 80 and sm < 90 and sm / 10 == capability / 10 and sm % 10 <= capability % 10) return true;
    }
    return false;
}

pub const qwen4_hc: []const u8 = if (available) &Blob("fatbin_qwen4_hc").bytes else &.{};
pub const qwen4_dflash2: []const u8 = if (available) &Blob("fatbin_qwen4_dflash2").bytes else &.{};
pub const qwen4_ple: []const u8 = if (available) &Blob("fatbin_qwen4_ple").bytes else &.{};
pub const gemma4_ple: []const u8 = if (available) &Blob("fatbin_gemma4_ple").bytes else &.{};
pub const gemma4_moe: []const u8 = if (available) &Blob("fatbin_gemma4_moe").bytes else &.{};
pub const qwen4_gdn: []const u8 = if (available) &Blob("fatbin_qwen4_gdn").bytes else &.{};
pub const qwen4_projection: []const u8 = if (available) &Blob("fatbin_qwen4_projection").bytes else &.{};
pub const gdn: []const u8 = if (available) &Blob("fatbin_gdn").bytes else &.{};
pub const flashnext_gdn: []const u8 = if (available) &Blob("fatbin_flashnext_gdn").bytes else &.{};
pub const flashnext_gdn_qwen4: []const u8 = if (available) &Blob("fatbin_flashnext_gdn_qwen4").bytes else &.{};
pub const flashnext_batch: []const u8 = if (available) &Blob("fatbin_flashnext_batch").bytes else &.{};
pub const flashnext_batch_qwen4: []const u8 = if (available) &Blob("fatbin_flashnext_batch_qwen4").bytes else &.{};
pub const flashnext_batch_h4: []const u8 = if (available) &Blob("fatbin_flashnext_batch_h4").bytes else &.{};
pub const flashnext_batch_qwen4_h4: []const u8 = if (available) &Blob("fatbin_flashnext_batch_qwen4_h4").bytes else &.{};
pub const flashnext_mtp: []const u8 = if (available) &Blob("fatbin_flashnext_mtp").bytes else &.{};
pub const probe: []const u8 = if (available) &Blob("fatbin_probe").bytes else &.{};
pub const qmm_group: []const u8 = if (available) &Blob("fatbin_qmm_group").bytes else &.{};
pub const qmm: []const u8 = if (available) &Blob("fatbin_qmm").bytes else &.{};
pub const qmm_prefill: []const u8 = if (available) &Blob("fatbin_qmm_prefill").bytes else &.{};
pub const flashnext_fact: []const u8 = if (available) &Blob("fatbin_flashnext_fact").bytes else &.{};
pub const flashnext_hcf: []const u8 = if (available) &Blob("fatbin_flashnext_hcf").bytes else &.{};
pub const flashnext_hcn: []const u8 = if (available) &Blob("fatbin_flashnext_hcn").bytes else &.{};
pub const flashnext_hcn_qwen4: []const u8 = if (available) &Blob("fatbin_flashnext_hcn_qwen4").bytes else &.{};
pub const flashnext_loop: []const u8 = if (available) &Blob("fatbin_flashnext_loop").bytes else &.{};
pub const flashnext_fexp: []const u8 = if (available) &Blob("fatbin_flashnext_fexp").bytes else &.{};
pub const w4a8_prefill: []const u8 = if (available) &Blob("fatbin_w4a8_prefill").bytes else &.{};
pub const experts: []const u8 = if (available) &Blob("fatbin_experts").bytes else &.{};
pub const experts_prefill: []const u8 = if (available) &Blob("fatbin_experts_prefill").bytes else &.{};
pub const experts_pack: []const u8 = if (available) &Blob("fatbin_experts_pack").bytes else &.{};
pub const experts_rows: []const u8 = if (available) &Blob("fatbin_experts_rows").bytes else &.{};
pub const prefill_attention: []const u8 = if (available) &Blob("fatbin_prefill_attention").bytes else &.{};
pub const prefill_attention_volta: []const u8 = if (available) &Blob("fatbin_prefill_attention_volta").bytes else &.{};
pub const lfm2: []const u8 = if (available) &Blob("fatbin_lfm2").bytes else &.{};
pub const nemotron_decision: []const u8 = if (available) &Blob("fatbin_nemotron_decision").bytes else &.{};
pub const lfm2_moe: []const u8 = if (available) &Blob("fatbin_lfm2_moe").bytes else &.{};
pub const dots_mocr: []const u8 = if (available) &Blob("fatbin_dots_mocr").bytes else &.{};
pub const lfm3: []const u8 = if (available) &Blob("fatbin_lfm3").bytes else &.{};
pub const vit: []const u8 = if (available) &Blob("fatbin_vit").bytes else &.{};
pub const moss_image: []const u8 = if (available) &Blob("fatbin_moss_image").bytes else &.{};
pub const nemo_audio: []const u8 = if (available) &Blob("fatbin_nemo_audio").bytes else &.{};
pub const moss_image_decoder: []const u8 = if (available) &Blob("fatbin_moss_image_decoder").bytes else &.{};
pub const moss_image_encoder: []const u8 = if (available) &Blob("fatbin_moss_image_encoder").bytes else &.{};
pub const ricursive_tp2_draft: []const u8 = if (available) &Blob("fatbin_ricursive_tp2_draft").bytes else &.{};
pub const ricursive_tp2: []const u8 = if (available) &Blob("fatbin_ricursive_tp2").bytes else &.{};
pub const uocr: []const u8 = if (available) &Blob("fatbin_uocr").bytes else &.{};
pub const scan_rows: []const u8 = if (available) &Blob("fatbin_scan_rows").bytes else &.{};
pub const nemotron_ops: []const u8 = if (available) &Blob("fatbin_nemotron_ops").bytes else &.{};
pub const lane_gemv: []const u8 = if (available) &Blob("fatbin_lane_gemv").bytes else &.{};
pub const affine4_pack: []const u8 = if (available) &Blob("fatbin_affine4_pack").bytes else &.{};
pub const qmm_volta: []const u8 = if (available) &Blob("fatbin_qmm_volta").bytes else &.{};
pub const affine8: []const u8 = if (available) &Blob("fatbin_affine8").bytes else &.{};
pub const affine_prefill: []const u8 = if (available) &Blob("fatbin_affine_prefill").bytes else &.{};
pub const fp8_experts: []const u8 = if (available) &Blob("fatbin_fp8_experts").bytes else &.{};
pub const exlr8: []const u8 = if (available) &Blob("fatbin_exlr8").bytes else &.{};
pub const exlr8_dense: []const u8 = if (available) &Blob("fatbin_exlr8_dense").bytes else &.{};
pub const nvfp4_experts_tile: []const u8 = if (available) &Blob("fatbin_nvfp4_experts_tile").bytes else &.{};
pub const experts_bf16: []const u8 = if (available) &Blob("fatbin_experts_bf16").bytes else &.{};
pub const experts_mxfp4: []const u8 = if (available) &Blob("fatbin_experts_mxfp4").bytes else &.{};
pub const nvfp4_experts: []const u8 = if (available) &Blob("fatbin_nvfp4_experts").bytes else &.{};
pub const nvfp4_experts32: []const u8 = if (available) &Blob("fatbin_nvfp4_experts32").bytes else &.{};
pub const rank_sum: []const u8 = if (available) &Blob("fatbin_rank_sum").bytes else &.{};
pub const sample: []const u8 = if (available) &Blob("fatbin_sample").bytes else &.{};
pub const train: []const u8 = if (available) &Blob("fatbin_train").bytes else &.{};
pub const mhc_ref = @import("mhc_ref.zig");
pub const mhc_sig = @import("mhc_sig.zig");
pub const qwen35_mhc: []const u8 = if (available) &Blob("fatbin_qwen35_mhc").bytes else &.{};
pub const loop_ref = @import("loop_ref.zig");
pub const loop_sig = @import("loop_sig.zig");
pub const qwen35_loop: []const u8 = if (available) &Blob("fatbin_qwen35_loop").bytes else &.{};
pub const qwen35: []const u8 = if (available) &Blob("fatbin_qwen35").bytes else &.{};
pub const qwen35_draft: []const u8 = if (available) &Blob("fatbin_qwen35_draft").bytes else &.{};
pub const qwen35_keep: []const u8 = if (available) &Blob("fatbin_qwen35_keep").bytes else &.{};
pub const joint_schema: []const u8 = if (available) &Blob("fatbin_joint_schema").bytes else &.{};
pub const qwen_vision: []const u8 = if (available) &Blob("fatbin_qwen_vision").bytes else &.{};
pub const qwen35_kv8: []const u8 = if (available) &Blob("fatbin_qwen35_kv8").bytes else &.{};
pub const qwen35_bf16_rows: []const u8 = if (available) &Blob("fatbin_qwen35_bf16_rows").bytes else &.{};
pub const gdn_prefill: []const u8 = if (available) &Blob("fatbin_gdn_prefill").bytes else &.{};
pub const qmmf: []const u8 = if (available) &Blob("fatbin_qmmf").bytes else &.{};
pub const qmmf_vtc: []const u8 = if (available) &Blob("fatbin_qmmf_vtc").bytes else &.{};
pub const nvfp4_experts_vtc: []const u8 = if (available) &Blob("fatbin_nvfp4_experts_vtc").bytes else &.{};
pub const flashnext_attn_vtc: []const u8 = if (available) &Blob("fatbin_flashnext_attn_vtc").bytes else &.{};
pub const flashnext_hcn_vtc: []const u8 = if (available) &Blob("fatbin_flashnext_hcn_vtc").bytes else &.{};
pub const flashnext_hcn_qwen4_vtc: []const u8 = if (available) &Blob("fatbin_flashnext_hcn_qwen4_vtc").bytes else &.{};
pub const prompt16: []const u8 = if (available) &Blob("fatbin_prompt16").bytes else &.{};
pub const tree_attention: []const u8 = if (available) &Blob("fatbin_tree_attention").bytes else &.{};
pub const sparse_index: []const u8 = if (available) &Blob("fatbin_sparse_index").bytes else &.{};
pub const sparse_index_r1: []const u8 = if (available) &Blob("fatbin_sparse_index_r1").bytes else &.{};
pub const sparse_rows: []const u8 = if (available) &Blob("fatbin_sparse_rows").bytes else &.{};
pub const sparse_pool: []const u8 = if (available) &Blob("fatbin_sparse_pool").bytes else &.{};
pub const topk_rows: []const u8 = if (available) &Blob("fatbin_topk_rows").bytes else &.{};
pub const block_attention: []const u8 = if (available) &Blob("fatbin_block_attention").bytes else &.{};
pub const sparse_attention: []const u8 = if (available) &Blob("fatbin_sparse_attention").bytes else &.{};
pub const window_attention: []const u8 = if (available) &Blob("fatbin_window_attention").bytes else &.{};
pub const window_rows: []const u8 = if (available) &Blob("fatbin_window_rows").bytes else &.{};
pub const window_pages: []const u8 = if (available) &Blob("fatbin_window_pages").bytes else &.{};
pub const window_vonly: []const u8 = if (available) &Blob("fatbin_window_vonly").bytes else &.{};
pub const moe_glue: []const u8 = if (available) &Blob("fatbin_moe_glue").bytes else &.{};
pub const mla: []const u8 = if (available) &Blob("fatbin_mla").bytes else &.{};
pub const dense_rows: []const u8 = if (available) &Blob("fatbin_dense_rows").bytes else &.{};
pub const modelopt_pack: []const u8 = if (available) &Blob("fatbin_modelopt_pack").bytes else &.{};
pub const glm_glue: []const u8 = if (available) &Blob("fatbin_glm_glue").bytes else &.{};
pub const glm_ops: []const u8 = if (available) &Blob("fatbin_glm_ops").bytes else &.{};
pub const glm_index: []const u8 = if (available) &Blob("fatbin_glm_index").bytes else &.{};
pub const hy4_indexpool: []const u8 = if (available) &Blob("fatbin_hy4_indexpool").bytes else &.{};
pub const affine_experts: []const u8 = if (available) &Blob("fatbin_affine_experts").bytes else &.{};
pub const hy4_index_recall: []const u8 = if (available) &Blob("fatbin_hy4_index_recall").bytes else &.{};
pub const hy4_index_paged: []const u8 = if (available) &Blob("fatbin_hy4_index_paged").bytes else &.{};
pub const hy4_attention_sink: []const u8 = if (available) &Blob("fatbin_hy4_attention_sink").bytes else &.{};
pub const hy4_mla_project: []const u8 = if (available) &Blob("fatbin_hy4_mla_project").bytes else &.{};
pub const hy4_mla_attention: []const u8 = if (available) &Blob("fatbin_hy4_mla_attention").bytes else &.{};
pub const hy4_ihc: []const u8 = if (available) &Blob("fatbin_hy4_ihc").bytes else &.{};
pub const hy4_engram: []const u8 = if (available) &Blob("fatbin_hy4_engram").bytes else &.{};
pub const hy4_engram_fp8: []const u8 = if (available) &Blob("fatbin_hy4_engram_fp8").bytes else &.{};
pub const gigachat4_norm: []const u8 = if (available) &Blob("fatbin_gigachat4_norm").bytes else &.{};
pub const minimax_m3: []const u8 = if (available) &Blob("fatbin_minimax_m3").bytes else &.{};
pub const minimax_m3_attn: []const u8 = if (available) &Blob("fatbin_minimax_m3_attn").bytes else &.{};
pub const idol: []const u8 = if (available) &Blob("fatbin_idol").bytes else &.{};
pub const idol_decoder: []const u8 = if (available) &Blob("fatbin_idol_decoder").bytes else &.{};
pub const inkling2_attn: []const u8 = if (available) &Blob("fatbin_inkling2_attn").bytes else &.{};
pub const inkling2_pattn: []const u8 = if (available) &Blob("fatbin_inkling2_pattn").bytes else &.{};
pub const inkling2_ops: []const u8 = if (available) &Blob("fatbin_inkling2_ops").bytes else &.{};
pub const ernie5_5_head: []const u8 = if (available) &Blob("fatbin_ernie5_5_head").bytes else &.{};
pub const ernie5_5_index: []const u8 = if (available) &Blob("fatbin_ernie5_5_index").bytes else &.{};
pub const ernie5_5_mhc: []const u8 = if (available) &Blob("fatbin_ernie5_5_mhc").bytes else &.{};
pub const ernie5_5_hca: []const u8 = if (available) &Blob("fatbin_ernie5_5_hca").bytes else &.{};
pub const ernie5_5_hca_attn: []const u8 = if (available) &Blob("fatbin_ernie5_5_hca_attn").bytes else &.{};
pub const ernie5_5_moe: []const u8 = if (available) &Blob("fatbin_ernie5_5_moe").bytes else &.{};
pub const ernie5_5_dspark: []const u8 = if (available) &Blob("fatbin_ernie5_5_dspark").bytes else &.{};
pub const inkling2_rows: []const u8 = if (available) &Blob("fatbin_inkling2_rows").bytes else &.{};
pub const inkling2_dspark: []const u8 = if (available) &Blob("fatbin_inkling2_dspark").bytes else &.{};
pub const inkling2_dflash2: []const u8 = if (available) &Blob("fatbin_inkling2_dflash2").bytes else &.{};
pub const flashnext_dflash2: []const u8 = if (available) &Blob("fatbin_flashnext_dflash2").bytes else &.{};
pub const flashnext_gdn_vsplit: []const u8 = if (available) &Blob("fatbin_flashnext_gdn_vsplit").bytes else &.{};
pub const ricursive_dflash2_attn: []const u8 = if (available) &Blob("fatbin_ricursive_dflash2_attn").bytes else &.{};
pub const ricursive_dflash2: []const u8 = if (available) &Blob("fatbin_ricursive_dflash2").bytes else &.{};
pub const ricursive: []const u8 = if (available) &Blob("fatbin_ricursive").bytes else &.{};
pub const ricursive_prep: []const u8 = if (available) &Blob("fatbin_ricursive_prep").bytes else &.{};
pub const inkling2_experts: []const u8 = if (available) &Blob("fatbin_inkling2_experts").bytes else &.{};
pub const inkling2_modelopt: []const u8 = if (available) &Blob("fatbin_inkling2_modelopt").bytes else &.{};
pub const inkling2_modelopt_check: []const u8 = if (available) &Blob("fatbin_inkling2_modelopt_check").bytes else &.{};
pub const inkling2_loop_math: []const u8 = if (available) &Blob("fatbin_inkling2_loop_math").bytes else &.{};
pub const inkling2_vision: []const u8 = if (available) &Blob("fatbin_inkling2_vision").bytes else &.{};
pub const glm_quant: []const u8 = if (available) &Blob("fatbin_glm_quant").bytes else &.{};
pub const glm_vision: []const u8 = if (available) &Blob("fatbin_glm_vision").bytes else &.{};
pub const glm_mm: []const u8 = if (available) &Blob("fatbin_glm_mm").bytes else &.{};
pub const glm_dflash: []const u8 = if (available) &Blob("fatbin_glm_dflash").bytes else &.{};
pub const glm_kda: []const u8 = if (available) &Blob("fatbin_glm_kda").bytes else &.{};
pub const exl3_linear: []const u8 = if (available) &Blob("fatbin_exl3_linear").bytes else &.{};
pub const exl3_experts: []const u8 = if (available) &Blob("fatbin_exl3_experts").bytes else &.{};
pub const exl3_candidate: []const u8 = if (available) &Blob("fatbin_exl3_candidate").bytes else &.{};
pub const tfq3: []const u8 = if (available) &Blob("fatbin_tfq3").bytes else &.{};
pub const tfq3_moe: []const u8 = if (available) &Blob("fatbin_tfq3_moe").bytes else &.{};
pub const tfq3_grouped: []const u8 = if (available) &Blob("fatbin_tfq3_grouped").bytes else &.{};
pub const tfq4: []const u8 = if (available) &Blob("fatbin_tfq4").bytes else &.{};
pub const tfq5: []const u8 = if (available) &Blob("fatbin_tfq5").bytes else &.{};
pub const tfq6: []const u8 = if (available) &Blob("fatbin_tfq6").bytes else &.{};
pub const ergo: []const u8 = if (available) &Blob("fatbin_ergo").bytes else &.{};
pub const torch_argmax: []const u8 = if (available) &Blob("fatbin_torch_argmax").bytes else &.{};
pub const torch_topk: []const u8 = if (available) &Blob("fatbin_torch_topk").bytes else &.{};
pub const torch_pointwise: []const u8 = if (available) &Blob("fatbin_torch_pointwise").bytes else &.{};
pub const torch_indexing: []const u8 = if (available) &Blob("fatbin_torch_indexing").bytes else &.{};
pub const torch_movement: []const u8 = if (available) &Blob("fatbin_torch_movement").bytes else &.{};
pub const torch_nemotron_constants: []const u8 = if (available) &Blob("fatbin_torch_nemotron_constants").bytes else &.{};
pub const muse_dflash: []const u8 = if (available) &Blob("fatbin_muse_dflash").bytes else &.{};
pub const muse_glue: []const u8 = if (available) &Blob("fatbin_muse_glue").bytes else &.{};
pub const muse_attention: []const u8 = if (available) &Blob("fatbin_muse_attention").bytes else &.{};
pub const muse_dflash2: []const u8 = if (available) &Blob("fatbin_muse_dflash2").bytes else &.{};
pub const muse_glimmer_nvfp4: []const u8 = if (available) &Blob("fatbin_muse_glimmer_nvfp4").bytes else &.{};
pub const muse_experts2: []const u8 = if (available) &Blob("fatbin_muse_experts2").bytes else &.{};
pub const muse_linear: []const u8 = if (available) &Blob("fatbin_muse_linear").bytes else &.{};
pub const nemotron_route: []const u8 = if (available) &Blob("fatbin_nemotron_route").bytes else &.{};
pub const nemotron_mamba: []const u8 = if (available) &Blob("fatbin_nemotron_mamba").bytes else &.{};
pub const nemotron_attention: []const u8 = if (available) &Blob("fatbin_nemotron_attention").bytes else &.{};
pub const nemotron_keyed: []const u8 = if (available) &Blob("fatbin_nemotron_keyed").bytes else &.{};
pub const nemotron_latent: []const u8 = if (available) &Blob("fatbin_nemotron_latent").bytes else &.{};
pub const ck_lane: []const u8 = if (available) &Blob("fatbin_ck_lane").bytes else &.{};
pub const ck_experts: []const u8 = if (available) &Blob("fatbin_ck_experts").bytes else &.{};
pub const norms: []const u8 = if (available) &Blob("fatbin_norms").bytes else &.{};
pub const nvfp4_round: []const u8 = if (available) &Blob("fatbin_nvfp4_round").bytes else &.{};
pub const embed_rows: []const u8 = if (available) &Blob("fatbin_embed_rows").bytes else &.{};
pub const tree_round: []const u8 = if (available) &Blob("fatbin_tree_round").bytes else &.{};
pub const act_rows: []const u8 = if (available) &Blob("fatbin_act_rows").bytes else &.{};
pub const gdn_prep: []const u8 = if (available) &Blob("fatbin_gdn_prep").bytes else &.{};
pub const qk_rows: []const u8 = if (available) &Blob("fatbin_qk_rows").bytes else &.{};
pub const roce_gather: []const u8 = if (available) &Blob("fatbin_roce_gather").bytes else &.{};
pub const roce_bulk: []const u8 = if (available) &Blob("fatbin_roce_bulk").bytes else &.{};
pub const p2p_collective: []const u8 = if (available) &Blob("fatbin_p2p_collective").bytes else &.{};
pub const l2pf: []const u8 = if (available) &Blob("fatbin_l2pf").bytes else &.{};
pub const l2pace: []const u8 = if (available) &Blob("fatbin_l2pace").bytes else &.{};
pub const route_rows: []const u8 = if (available) &Blob("fatbin_route_rows").bytes else &.{};
pub const flashnext_hc: []const u8 = if (available) &Blob("fatbin_flashnext_hc").bytes else &.{};
pub const flashnext_hc_qwen4: []const u8 = if (available) &Blob("fatbin_flashnext_hc_qwen4").bytes else &.{};
pub const flashnext_attn: []const u8 = if (available) &Blob("fatbin_flashnext_attn").bytes else &.{};
pub const qwen4_paged_attn: []const u8 = if (available) &Blob("fatbin_qwen4_paged_attn").bytes else &.{};
pub const hy4_hc: []const u8 = if (available) &Blob("fatbin_hy4_hc").bytes else &.{};
pub const hy4_ihc_fused: []const u8 = if (available) &Blob("fatbin_hy4_ihc_fused").bytes else &.{};
pub const hy4_route: []const u8 = if (available) &Blob("fatbin_hy4_route").bytes else &.{};
pub const hy4_rows: []const u8 = if (available) &Blob("fatbin_hy4_rows").bytes else &.{};
pub const hy4_dfly2_glue: []const u8 = if (available) &Blob("fatbin_hy4_dfly2_glue").bytes else &.{};
pub const hy4_mla_paged: []const u8 = if (available) &Blob("fatbin_hy4_mla_paged").bytes else &.{};
pub const hy4_mla_attn_paged: []const u8 = if (available) &Blob("fatbin_hy4_mla_attn_paged").bytes else &.{};
pub const hy4_mla_c2: []const u8 = if (available) &Blob("fatbin_hy4_mla_c2").bytes else &.{};

/// Symbols in the gdn image as cuobjdump lists them for the built fatbin (named namespace tf_gdn).
pub const gdn_symbols = struct {
    pub const replay_bf16 = "_ZN6tf_gdn13replay_kernelI13__nv_bfloat16Li8ELi4EEEvPKxiPKiiS5_iPfiii";
    pub const replay_f32 = "_ZN6tf_gdn13replay_kernelIfLi8ELi4EEEvPKxiPKiiS4_iPfiii";
};

/// Every instantiation gdn.cu exports; tests resolve each one so a wrong name cannot hide behind an unused path.
pub const gdn_variants = [_]TreeVariant{
    tree(0, 8, 4, true),  tree(1, 8, 4, false), tree(2, 8, 2, false),  tree(2, 4, 4, false),
    tree(4, 2, 4, false), tree(8, 2, 4, false), tree(16, 2, 2, false), tree(32, 2, 1, false),
};

pub const TreeVariant = struct { slots: u32, r: u32, warps: u32, chain: bool, symbol: [:0]const u8 };

fn tree(comptime slots: u32, comptime r: u32, comptime warps: u32, comptime chain: bool) TreeVariant {
    const name = std.fmt.comptimePrint("_ZN6tf_gdn11tree_kernelI13__nv_bfloat16Li{d}ELi{d}ELi{d}ELb{d}" ++
        "EEEvPKT_S4_PKS1_PKfS8_S8_PKxPKiSC_iPS1_iiiNS_7PendingIS2_EEPfSA_b", .{ slots, r, warps, @intFromBool(chain) });
    return .{ .slots = slots, .r = r, .warps = warps, .chain = chain, .symbol = name };
}

/// The tree_kernel instantiation gdn.cu's dispatch_tree launches for bf16 keys on this GPU.
pub fn treeVariant(slots: u32, streams: u32, major: c_int, minor: c_int, sms: c_int) TreeVariant {
    const wide = streams >= 2 and major == 12 and minor == 0 and sms >= 96;
    if (slots == 0) return tree(0, 8, 4, true);
    if (wide and slots <= 1) return tree(1, 8, 4, false);
    if (wide and slots <= 2) return tree(2, 8, 2, false);
    if (slots <= 2) return tree(2, 4, 4, false);
    if (slots <= 4) return tree(4, 2, 4, false);
    if (slots <= 8) return tree(8, 2, 4, false);
    if (slots <= 16) return tree(16, 2, 2, false);
    return tree(32, 2, 1, false);
}

pub const moe: []const u8 = if (available) &Blob("fatbin_moe").bytes else &.{};
pub const qwen36_mtp: []const u8 = if (available) &Blob("fatbin_qwen36_mtp").bytes else &.{};

pub const experts3: []const u8 = if (available) &Blob("fatbin_experts3").bytes else &.{};
pub const experts3_prefill: []const u8 = if (available) &Blob("fatbin_experts3_prefill").bytes else &.{};
pub const ggml: []const u8 = if (available) &Blob("fatbin_ggml").bytes else &.{};
pub const drama3: []const u8 = if (available) &Blob("fatbin_drama3").bytes else &.{};
pub const drama3_fp8: []const u8 = if (available) &Blob("fatbin_drama3_fp8").bytes else &.{};
pub const drama3_codec: []const u8 = if (available) &Blob("fatbin_drama3_codec").bytes else &.{};
pub const fn_int4: []const u8 = if (available) &Blob("fatbin_fn_int4").bytes else &.{};
pub const utq: []const u8 = if (available) &Blob("fatbin_utq").bytes else &.{};
pub const fitq_load: []const u8 = if (available) &Blob("fatbin_fitq_load").bytes else &.{};
pub const fitq_rot: []const u8 = if (available) &Blob("fatbin_fitq_rot").bytes else &.{};
pub const fitq_dec: []const u8 = if (available) &Blob("fatbin_fitq_dec").bytes else &.{};
pub const fitq_pre: []const u8 = if (available) &Blob("fatbin_fitq_pre").bytes else &.{};
pub const fitq_fuse: []const u8 = if (available) &Blob("fatbin_fitq_fuse").bytes else &.{};
pub const fitq_moe: []const u8 = if (available) &Blob("fatbin_fitq_moe").bytes else &.{};
pub const fitq_mix: []const u8 = if (available) &Blob("fatbin_fitq_mix").bytes else &.{};
pub const sioq_hi6_decode: []const u8 = if (available) &Blob("fatbin_sioq_hi6_decode").bytes else &.{};
pub const sioq_hi6_prefill: []const u8 = if (available) &Blob("fatbin_sioq_hi6_prefill").bytes else &.{};
pub const sioq_hi6_quant: []const u8 = if (available) &Blob("fatbin_sioq_hi6_quant").bytes else &.{};
pub const sioq_hi6_reset: []const u8 = if (available) &Blob("fatbin_sioq_hi6_reset").bytes else &.{};
pub const sioq_hsq4_decode: []const u8 = if (available) &Blob("fatbin_sioq_hsq4_decode").bytes else &.{};
pub const sioq_hsq4_prefill: []const u8 = if (available) &Blob("fatbin_sioq_hsq4_prefill").bytes else &.{};
pub const sioq_hsq4_quant: []const u8 = if (available) &Blob("fatbin_sioq_hsq4_quant").bytes else &.{};
pub const sioq_hsq4_moe: []const u8 = if (available) &Blob("fatbin_sioq_hsq4_moe").bytes else &.{};
pub const drama3_staged_gemv: []const u8 = if (available) &Blob("fatbin_drama3_staged_gemv").bytes else &.{};
pub const zonos3: []const u8 = if (available) &Blob("fatbin_zonos3").bytes else &.{};
pub const zonos3_codec: []const u8 = if (available) &Blob("fatbin_zonos3_codec").bytes else &.{};
pub const zonos3_encoder: []const u8 = if (available) &Blob("fatbin_zonos3_encoder").bytes else &.{};
pub const zonos3_teacher: []const u8 = if (available) &Blob("fatbin_zonos3_teacher").bytes else &.{};
pub const gdn_train: []const u8 = if (available) &Blob("fatbin_gdn_train").bytes else &.{};
pub const train_q4: []const u8 = if (available) &Blob("fatbin_train_q4").bytes else &.{};
pub const train_attn: []const u8 = if (available) &Blob("fatbin_train_attn").bytes else &.{};
pub const flashnext_train: []const u8 = if (available) &Blob("fatbin_flashnext_train").bytes else &.{};
pub const attn_train: []const u8 = if (available) &Blob("fatbin_attn_train").bytes else &.{};
pub const qwen27_train: []const u8 = if (available) &Blob("fatbin_qwen27_train").bytes else &.{};

test "covers restricts minor fallback to sm_8x and keeps sm_70 exact-match only" {
    try std.testing.expect(covers(&.{70}, 70));
    try std.testing.expect(!covers(&.{70}, 75));
    try std.testing.expect(!covers(&.{70}, 80));
    try std.testing.expect(covers(&.{80}, 86));
}
