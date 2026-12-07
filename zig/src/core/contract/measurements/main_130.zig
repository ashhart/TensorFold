//! nvcc 13.0 resources from the five-SM audit; other compiler selections remain unchanged.
const std = @import("std");
const r = @import("../registry.zig");
pub const records = [_]r.Override{
    .{ .name = "qwen35_loop sum", .usage = .{ .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 22, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 } } },
    .{ .name = "qwen35_loop lora up", .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .name = "qwen35_loop lora down", .usage = .{ .{ .regs = 27, .static = 32, .bound = 256 }, .{ .regs = 28, .static = 32, .bound = 256 }, .{ .regs = 28, .static = 32, .bound = 256 }, .{ .regs = 38, .static = 32, .bound = 256 }, .{ .regs = 38, .static = 32, .bound = 256 } } },
    .{ .name = "qwen35_loop mix", .usage = .{ .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 37, .static = 0, .bound = 256 }, .{ .regs = 37, .static = 0, .bound = 256 }, .{ .regs = 36, .static = 0, .bound = 256 }, .{ .regs = 36, .static = 0, .bound = 256 } } },
    .{ .name = "qwen35_loop entry", .usage = .{ .{ .regs = 32, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 } } },
    .{ .name = "qwen35_loop down", .usage = .{ .{ .regs = 32, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 } } },
    .{ .name = "act_rows tf_gelu_erf_rows", .usage = .{ .{ .regs = 29, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 } } },
    .{ .name = "act_rows tf_gelu_erf_rows, 16 rows or fewer", .usage = .{ .{ .regs = 29, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 } } },
    // Unmeasured since 0ca34f11a added it: bdcb6e608's five-SM audit, sm_121 again on a GB10 at 9d6baa11bf.
    .{ .name = "drama3 d3_router_compact", .usage = .{ .{ .regs = 19, .static = 592, .bound = 0 }, .{ .regs = 19, .static = 592, .bound = 0 }, .{ .regs = 19, .static = 592, .bound = 0 }, .{ .regs = 26, .static = 592, .bound = 0 }, .{ .regs = 26, .static = 592, .bound = 0 } } },
    .{ .name = "flashnext_attn fn_attn_chunks_lanes", .usage = .{ .{ .regs = 95, .static = 768, .bound = 128 }, .{ .regs = 95, .static = 768, .bound = 128 }, .{ .regs = 95, .static = 768, .bound = 128 }, .{ .regs = 71, .static = 768, .bound = 128 }, .{ .regs = 71, .static = 768, .bound = 128 } } },
    .{ .name = "flashnext_attn fn_attn_merge_lanes", .usage = .{ .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 }, .{ .regs = 28, .static = 0, .bound = 256 } } },
    .{ .name = "flashnext_attn fn_qsa_scores_lanes", .usage = .{ .{ .regs = 219, .static = 16384, .bound = 256 }, .{ .regs = 215, .static = 16384, .bound = 256 }, .{ .regs = 215, .static = 16384, .bound = 256 }, .{ .regs = 218, .static = 16384, .bound = 256 }, .{ .regs = 218, .static = 16384, .bound = 256 } } },
    .{ .name = "flashnext_batch fn_gdn_chain_tpr", .usage = .{ .{ .regs = 129, .static = 0, .bound = 256 }, .{ .regs = 129, .static = 0, .bound = 256 }, .{ .regs = 129, .static = 0, .bound = 256 }, .{ .regs = 156, .static = 0, .bound = 256 }, .{ .regs = 156, .static = 0, .bound = 256 } } },
    .{ .name = "flashnext_batch fn_gdn_front_log", .usage = .{ .{ .regs = 26, .static = 1024, .bound = 256 }, .{ .regs = 26, .static = 1024, .bound = 256 }, .{ .regs = 26, .static = 1024, .bound = 256 }, .{ .regs = 34, .static = 1024, .bound = 256 }, .{ .regs = 34, .static = 1024, .bound = 256 } } },
    .{ .name = "flashnext_batch fn_gdn_fused", .usage = .{ .{ .regs = 168, .static = 0, .bound = 384 }, .{ .regs = 168, .static = 0, .bound = 384 }, .{ .regs = 168, .static = 0, .bound = 384 }, .{ .regs = 168, .static = 0, .bound = 384 }, .{ .regs = 168, .static = 0, .bound = 384 } } },
    .{ .name = "flashnext_batch fn_qsa_select", .usage = .{ .{ .regs = 32, .static = 1168, .bound = 1024 }, .{ .regs = 52, .static = 1168, .bound = 1024 }, .{ .regs = 52, .static = 1168, .bound = 1024 }, .{ .regs = 55, .static = 1168, .bound = 1024 }, .{ .regs = 64, .static = 1168, .bound = 1024 } } },
    .{ .name = "flashnext_batch fn_qsa_select_lanes", .usage = .{ .{ .regs = 48, .static = 1168, .bound = 1024 }, .{ .regs = 52, .static = 1168, .bound = 1024 }, .{ .regs = 52, .static = 1168, .bound = 1024 }, .{ .regs = 55, .static = 1168, .bound = 1024 }, .{ .regs = 64, .static = 1168, .bound = 1024 } } },
    .{ .name = "flashnext_hc fn_hc_writeback_norm_moe", .usage = .{ .{ .regs = 64, .static = 1296, .bound = 256 }, .{ .regs = 62, .static = 1296, .bound = 256 }, .{ .regs = 62, .static = 1296, .bound = 256 }, .{ .regs = 70, .static = 1296, .bound = 256 }, .{ .regs = 70, .static = 1296, .bound = 256 } } },
    // 3f96b6052 took nvcc 13.3's counts for 13.0; sm_120/121 from bdcb6e608's audit and a GB10 at 9d6baa11bf.
    .{ .name = "flashnext_hcn fn_hcn_down2", .usage = .{ .{ .regs = 162, .static = 0, .bound = 224 }, .{ .regs = 162, .static = 0, .bound = 224 }, .{ .regs = 162, .static = 0, .bound = 224 }, .{ .regs = 161, .static = 0, .bound = 224 }, .{ .regs = 161, .static = 0, .bound = 224 } } },
    .{ .name = "flashnext_hcn fn_hcn_down3", .usage = .{ .{ .regs = 191, .static = 0, .bound = 224 }, .{ .regs = 191, .static = 0, .bound = 224 }, .{ .regs = 191, .static = 0, .bound = 224 }, .{ .regs = 190, .static = 0, .bound = 224 }, .{ .regs = 190, .static = 0, .bound = 224 } } },
    .{ .name = "flashnext_hcn fn_hcn_up3", .usage = .{ .{ .regs = 126, .static = 0, .bound = 256 }, .{ .regs = 126, .static = 0, .bound = 256 }, .{ .regs = 126, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 } } },
    .{ .name = "nvfp4_experts_tile tf_nvfp4_tile_down_f32", .usage = .{ .{ .regs = 123, .static = 0, .bound = 128 }, .{ .regs = 123, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 } } },
    .{ .name = "nvfp4_experts_tile tf_nvfp4_tile_swiglu", .usage = .{ .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 } } },
    .{ .name = "qwen35 tf_q35_attn_partial", .usage = .{ .{ .regs = 203, .static = 11648, .bound = 128 }, .{ .regs = 203, .static = 11648, .bound = 128 }, .{ .regs = 203, .static = 11648, .bound = 128 }, .{ .regs = 168, .static = 11648, .bound = 128 }, .{ .regs = 168, .static = 11648, .bound = 128 } } },
    .{ .name = "qwen35 tf_q35_attn_partial_contiguous", .usage = .{ .{ .regs = 48, .static = 0, .bound = 0 }, .{ .regs = 48, .static = 0, .bound = 0 }, .{ .regs = 48, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 } } },
    .{ .name = "qwen35 tf_q35_attn_partial_legacy", .usage = .{ .{ .regs = 54, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 } } },
    .{ .name = "qwen35 tf_q35_attn_partial_paged", .usage = .{ .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 } } },
    .{ .name = "qwen35 tf_q35_attn_rows", .usage = .{ .{ .regs = 255, .static = 6912, .bound = 256 }, .{ .regs = 255, .static = 6912, .bound = 256 }, .{ .regs = 255, .static = 6912, .bound = 256 }, .{ .regs = 254, .static = 6912, .bound = 256 }, .{ .regs = 254, .static = 6912, .bound = 256 } } },
    .{ .name = "qwen35_keep tf_q35k_compact", .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 23, .static = 0, .bound = 256 }, .{ .regs = 23, .static = 0, .bound = 256 } } },
    .{ .name = "qwen35_kv8 tf_q35_attn_partial8", .usage = .{ .{ .regs = 219, .static = 44672, .bound = 128 }, .{ .regs = 219, .static = 44672, .bound = 128 }, .{ .regs = 228, .static = 44672, .bound = 128 }, .{ .regs = 209, .static = 44672, .bound = 128 }, .{ .regs = 209, .static = 44672, .bound = 128 } } },
    .{ .name = "qwen35_kv8 tf_q35_attn_partial8_contiguous", .usage = .{ .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 34, .static = 0, .bound = 0 }, .{ .regs = 34, .static = 0, .bound = 0 } } },
    .{ .name = "qwen35_kv8 tf_q35_attn_partial8_legacy", .usage = .{ .{ .regs = 60, .static = 0, .bound = 0 }, .{ .regs = 62, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 62, .static = 0, .bound = 0 }, .{ .regs = 62, .static = 0, .bound = 0 } } },
    .{ .name = "qwen35_kv8 tf_q35_attn_partial8_paged", .usage = .{ .{ .regs = 61, .static = 0, .bound = 0 }, .{ .regs = 62, .static = 0, .bound = 0 }, .{ .regs = 56, .static = 0, .bound = 0 }, .{ .regs = 54, .static = 0, .bound = 0 }, .{ .regs = 54, .static = 0, .bound = 0 } } },
    .{ .name = "qwen35_kv8 tf_q35_attn_rows8", .usage = .{ .{ .regs = 255, .static = 39936, .bound = 256 }, .{ .regs = 255, .static = 39936, .bound = 256 }, .{ .regs = 255, .static = 39936, .bound = 256 }, .{ .regs = 248, .static = 39936, .bound = 256 }, .{ .regs = 248, .static = 39936, .bound = 256 } } },
    .{ .name = "qwen35_kv8 tf_q35k_compact8", .usage = .{ .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 36, .static = 0, .bound = 256 }, .{ .regs = 36, .static = 0, .bound = 256 } } },
    .{ .name = "qwen35_mhc enter", .usage = .{ .{ .regs = 18, .static = 0 }, .{ .regs = 18, .static = 0 }, .{ .regs = 18, .static = 0 }, .{ .regs = 17, .static = 0 }, .{ .regs = 17, .static = 0 } } },
    .{ .name = "qwen35_mhc route", .usage = .{ .{ .regs = 40, .static = 1068 }, .{ .regs = 40, .static = 1068 }, .{ .regs = 40, .static = 1068 }, .{ .regs = 39, .static = 1068 }, .{ .regs = 39, .static = 1068 } } },
    .{ .name = "qwen35_mhc merge", .usage = .{ .{ .regs = 28, .static = 0 }, .{ .regs = 29, .static = 0 }, .{ .regs = 29, .static = 0 }, .{ .regs = 28, .static = 0 }, .{ .regs = 28, .static = 0 } } },
    .{ .name = "qwen35_mhc leave", .usage = .{ .{ .regs = 22, .static = 0 }, .{ .regs = 24, .static = 0 }, .{ .regs = 24, .static = 0 }, .{ .regs = 18, .static = 0 }, .{ .regs = 18, .static = 0 } } },
    .{ .name = "qwen4_gdn qwen4_gdn_chain", .usage = .{ .{ .regs = 51, .static = 2060, .bound = 1024 }, .{ .regs = 55, .static = 2060, .bound = 1024 }, .{ .regs = 55, .static = 2060, .bound = 1024 }, .{ .regs = 61, .static = 2060, .bound = 1024 }, .{ .regs = 61, .static = 2060, .bound = 1024 } } },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_nan", .usage = .{ .{ .regs = 51, .static = 2060, .bound = 1024 }, .{ .regs = 55, .static = 2060, .bound = 1024 }, .{ .regs = 55, .static = 2060, .bound = 1024 }, .{ .regs = 60, .static = 2060, .bound = 1024 }, .{ .regs = 61, .static = 2060, .bound = 1024 } } },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_repeat", .usage = .{ .{ .regs = 52, .static = 2060, .bound = 1024 }, .{ .regs = 58, .static = 2060, .bound = 1024 }, .{ .regs = 58, .static = 2060, .bound = 1024 }, .{ .regs = 60, .static = 2060, .bound = 1024 }, .{ .regs = 61, .static = 2060, .bound = 1024 } } },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_sums", .usage = .{ .{ .regs = 51, .static = 2060, .bound = 1024 }, .{ .regs = 55, .static = 2060, .bound = 1024 }, .{ .regs = 55, .static = 2060, .bound = 1024 }, .{ .regs = 61, .static = 2060, .bound = 1024 }, .{ .regs = 61, .static = 2060, .bound = 1024 } } },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_tail", .usage = .{ .{ .regs = 48, .static = 2060, .bound = 1024 }, .{ .regs = 52, .static = 2060, .bound = 1024 }, .{ .regs = 52, .static = 2060, .bound = 1024 }, .{ .regs = 60, .static = 2060, .bound = 1024 }, .{ .regs = 62, .static = 2060, .bound = 1024 } } },
    .{ .name = "qwen4_hc q4_route", .usage = .{ .{ .regs = 31, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 } } },
    .{ .name = "qwen4_hc q4_route_bad_nan", .usage = .{ .{ .regs = 32, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 } } },
    .{ .name = "qwen4_hc q4_route_bad_repeat", .usage = .{ .{ .regs = 31, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 } } },
    .{ .name = "qwen4_hc q4_route_bad_tail", .usage = .{ .{ .regs = 31, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 } } },
    .{ .name = "qwen4_hc q4_route_bad_sums", .usage = .{ .{ .regs = 31, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 28, .static = 0, .bound = 32 }, .{ .regs = 28, .static = 0, .bound = 32 } } },
    .{ .name = "qwen4_hc q4_mix", .usage = .{ .{ .regs = 29, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 } } },
    .{ .name = "qwen4_hc q4_mix_bad_nan", .usage = .{ .{ .regs = 29, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 } } },
    .{ .name = "qwen4_hc q4_mix_bad_repeat", .usage = .{ .{ .regs = 29, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 } } },
    .{ .name = "qwen4_hc q4_mix_bad_tail", .usage = .{ .{ .regs = 29, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 } } },
    .{ .name = "qwen4_hc q4_mix_bad_sums", .usage = .{ .{ .regs = 30, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 } } },
    .{ .name = "qwen4_hc qwen4_dense_act", .usage = .{ .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_dense_act_bad_nan", .usage = .{ .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_dense_act_bad_repeat", .usage = .{ .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_dense_act_bad_tail", .usage = .{ .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_hc_activation", .usage = .{ .{ .regs = 15, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_hc_activation_bad_nan", .usage = .{ .{ .regs = 15, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_hc_activation_bad_repeat", .usage = .{ .{ .regs = 15, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_hc_activation_bad_tail", .usage = .{ .{ .regs = 15, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 17, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_hc_pointwise", .usage = .{ .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_hc_pointwise_bad_nan", .usage = .{ .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_hc_pointwise_bad_repeat", .usage = .{ .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_hc qwen4_hc_pointwise_bad_tail", .usage = .{ .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 } } },
    .{ .name = "qwen4_ple qwen4_ple_conv", .usage = .{ .{ .regs = 23, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 } } },
    .{ .name = "qwen4_ple qwen4_ple_conv_bad_nan", .usage = .{ .{ .regs = 23, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 } } },
    .{ .name = "qwen4_ple qwen4_ple_conv_bad_repeat", .usage = .{ .{ .regs = 23, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 } } },
    .{ .name = "qwen4_ple qwen4_ple_conv_bad_sums", .usage = .{ .{ .regs = 23, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 }, .{ .regs = 35, .static = 0, .bound = 512 } } },
    .{ .name = "qwen4_ple qwen4_ple_conv_bad_tail", .usage = .{ .{ .regs = 6, .static = 0, .bound = 512 }, .{ .regs = 6, .static = 0, .bound = 512 }, .{ .regs = 6, .static = 0, .bound = 512 }, .{ .regs = 8, .static = 0, .bound = 512 }, .{ .regs = 8, .static = 0, .bound = 512 } } },
    .{ .name = "qwen4_ple qwen4_ple_gate", .usage = .{ .{ .regs = 32, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 } } },
    .{ .name = "qwen4_ple qwen4_ple_gate_bad_nan", .usage = .{ .{ .regs = 32, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 } } },
    .{ .name = "qwen4_ple qwen4_ple_gate_bad_repeat", .usage = .{ .{ .regs = 31, .static = 128, .bound = 512 }, .{ .regs = 38, .static = 128, .bound = 512 }, .{ .regs = 38, .static = 128, .bound = 512 }, .{ .regs = 38, .static = 128, .bound = 512 }, .{ .regs = 38, .static = 128, .bound = 512 } } },
    .{ .name = "qwen4_ple qwen4_ple_gate_bad_sums", .usage = .{ .{ .regs = 32, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 }, .{ .regs = 37, .static = 128, .bound = 512 } } },
    .{ .name = "qwen4_ple qwen4_ple_gate_bad_tail", .usage = .{ .{ .regs = 32, .static = 128, .bound = 512 }, .{ .regs = 34, .static = 128, .bound = 512 }, .{ .regs = 34, .static = 128, .bound = 512 }, .{ .regs = 38, .static = 128, .bound = 512 }, .{ .regs = 38, .static = 128, .bound = 512 } } },
    .{ .name = "qwen4_projection tf_qwen4_projection", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
    .{ .name = "qwen4_projection tf_qwen4_projection_bad_nan", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
    .{ .name = "qwen4_projection tf_qwen4_projection_bad_repeat", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
    .{ .name = "qwen4_projection tf_qwen4_projection_bad_sums", .usage = .{ .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
    .{ .name = "qwen4_projection tf_qwen4_projection_bad_tail", .usage = .{ .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 38, .static = 0, .bound = 128 }, .{ .regs = 38, .static = 0, .bound = 128 } } },
    .{ .name = "tf_q35_attn_rows8_mt2", .usage = .{ .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 243, .static = 36992, .bound = 128 }, .{ .regs = 243, .static = 36992, .bound = 128 } } },
    .{ .name = "dsv41_glp_add dsv41_glp_add_stream", .usage = .{ .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 42, .static = 0, .bound = 320 } } },
    .{ .name = "dsv41_glp_add dsv41_glp_add_writer", .usage = .{ .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 44, .static = 0, .bound = 320 } } },
    .{ .name = "dsv41_glp_add dsv41_glp_add_final", .usage = .{ .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 48, .static = 176, .bound = 320 } } },
};

pub fn lookup(name: []const u8) ?[5]@import("../limits.zig").Usage {
    for (records) |rec| if (std.mem.eql(u8, name, rec.name)) return rec.usage;
    return null;
}

test "main 13.0 receipts: unique registered launches and all measured usages fit" {
    const t = std.testing;
    for (records, 0..) |rec, i| {
        for (records[0..i]) |previous| try t.expect(!std.mem.eql(u8, rec.name, previous.name));
        var named: ?r.CudaRecord = null;
        for (r.all_cuda) |entry| if (std.mem.eql(u8, entry.launch.name, rec.name)) {
            named = entry;
            break;
        };
        var entry = named orelse return error.UnregisteredReceipt;
        try t.expectEqualDeep(rec.usage, r.usageFor(entry, .{ .major = 13, .minor = 0 }));
        entry.usage = rec.usage;
        try t.expectEqual(@as(usize, 0), try r.checkCuda(t.allocator, &.{entry}, true));
    }
    try t.expect(lookup("not a registered launch") == null);
}

test "main 13.0 receipts: a GB10's live sm_121 limits at 9d6baa11bf for the launches it found stale" {
    const live = [_]struct { []const u8, u32, u32 }{
        .{ "qmm_prefill many bit-exact BF16 launch fusion", 130, 0 },
        .{ "drama3 d3_router_compact", 26, 592 },
        .{ "flashnext_hcn fn_hcn_down2", 161, 0 },
        .{ "flashnext_hcn fn_hcn_down3", 190, 0 },
        .{ "flashnext_hcn fn_hcn_up3", 128, 0 },
    };
    for (live) |want| {
        const entry = for (r.all_cuda) |e| {
            if (std.mem.eql(u8, e.launch.name, want[0])) break e;
        } else return error.UnregisteredReceipt;
        const got = r.usageFor(entry, .{ .major = 13, .minor = 0 })[4];
        try std.testing.expectEqual(want[1], got.regs);
        try std.testing.expectEqual(want[2], got.static);
    }
}
