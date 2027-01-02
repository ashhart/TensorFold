//! The registered launches gate 5 checks: each one's threads and memory, and the limits its compiles recorded.
const std = @import("std");
const limits = @import("limits.zig");
const M = limits.MetalLaunch;
const C = limits.CudaLaunch;
const U = limits.Usage;
const joins = @import("registry_joins.zig");
/// A CUDA launch and what nvcc made of it for the five recorded SMs (sms' order; regs 0: none).
pub const CudaRecord = struct {
    launch: C,
    usage: [limits.sms.len]U,
    geometry_pending: bool = false,
    optional_shared: bool = false,
    /// Keep the independent later compiler selection when adding a late 13.0 receipt.
    later_pending: bool = false,
};
const target = @import("registry_target.zig");
pub const TargetDecision = target.TargetDecision;
pub const targetDecision = target.targetDecision;
pub const clefSymbol = @import("clef_cuda_records.zig").symbol;
pub const none: [limits.sms.len]U = @splat(.{ .regs = 0, .static = 0 });
const group_symbol = "_ZN12tf_qmm_group12group_kernelILi64ELi16ELi64ELi1ELi4ELi8ELb0ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfNS_5PartsEiiiii";
const gemv_symbol = "_ZN12tf_lane_gemv11gemv_kernelILi64ELi64ELi8EEEvPK13__nv_bfloat16PKfNS_4PartEiii";
const prompt_symbol = "_ZN11tf_prompt1613prompt_kernelILi{d}ELi128ELi128ELi2ELi2ELi2ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPviiiiii";
const prompt_smallm_symbol = "_ZN11tf_prompt1613prompt_kernelILi1ELi16ELi128ELi1ELi4ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii";
const lean_symbol = "_ZN11tf_prompt1611prompt_leanILi0ELi128ELi256ELi1ELi8ELi3ELi{d}EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi";
const qmmf_f32_symbol = "_ZN7tf_qmmf11qmmf_kernelILi0ELi{d}ELi64ELi1ELi4ELi4ELb1ELb{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
const vision80_symbol = "_ZN20tf_prefill_attention13vision_kernelILi80ELi8EEEvPK13__nv_bfloat16PS1_iif";
const full72_symbol = "_ZN20tf_prefill_attention11full_kernelILi72ELi8ELi8EEEvPK13__nv_bfloat16PS1_iif";
/// CUDA kernels as launched; tf-cuda-test kernel-contract-limits re-derives the usage records.
pub const cuda = @import("flashnext_cuda_records.zig").cuda ++ [_]CudaRecord{
    .{ .launch = .{ .name = "embed_rows tf_embed_rows_bf16_copies", .symbol = "tf_embed_rows_bf16_copies", .image = "embed_rows", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "norms tf_rms_rows_sums", .symbol = "tf_rms_rows_sums", .image = "norms", .threads = 1024 }, .usage = .{ .{ .regs = 31, .static = 132, .bound = 1024 }, .{ .regs = 37, .static = 132, .bound = 1024 }, .{ .regs = 37, .static = 132, .bound = 1024 }, .{ .regs = 34, .static = 132, .bound = 1024 }, .{ .regs = 34, .static = 132, .bound = 1024 } } },
    .{ .launch = .{ .name = "route_rows tf_route_logits", .symbol = "tf_route_logits", .image = "route_rows", .threads = 128, .dynamic = 26112 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "route_rows tf_route_logits_few", .symbol = "tf_route_logits_few", .image = "route_rows", .threads = 128, .dynamic = 76032, .opt_in = true }, .usage = .{ .{ .regs = 31, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 37, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "route_rows tf_route_logits_m32", .symbol = "tf_route_logits_m32", .image = "route_rows", .threads = 256, .dynamic = 99840, .opt_in = true }, .usage = .{ .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 64, .static = 0, .bound = 256 }, .{ .regs = 64, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "route_rows tf_route_logits_m64", .symbol = "tf_route_logits_m64", .image = "route_rows", .threads = 256, .dynamic = 84480, .opt_in = true }, .usage = .{ .{ .regs = 39, .static = 0, .bound = 256 }, .{ .regs = 39, .static = 0, .bound = 256 }, .{ .regs = 39, .static = 0, .bound = 256 }, .{ .regs = 64, .static = 0, .bound = 256 }, .{ .regs = 64, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "route_rows tf_route_logits_slice", .symbol = "tf_route_logits_slice", .image = "route_rows", .threads = 128, .dynamic = 101376, .opt_in = true }, .usage = .{ .{ .regs = 31, .static = 0, .bound = 128 }, .{ .regs = 31, .static = 0, .bound = 128 }, .{ .regs = 31, .static = 0, .bound = 128 }, .{ .regs = 33, .static = 0, .bound = 128 }, .{ .regs = 33, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "route_rows tf_route_topk", .symbol = "tf_route_topk", .image = "route_rows", .threads = 128 }, .usage = .{ .{ .regs = 38, .static = 576, .bound = 128 }, .{ .regs = 38, .static = 576, .bound = 128 }, .{ .regs = 38, .static = 576, .bound = 128 }, .{ .regs = 34, .static = 576, .bound = 128 }, .{ .regs = 34, .static = 576, .bound = 128 } } },
    .{ .launch = .{ .name = "route_rows tf_route_topk_warp", .symbol = "tf_route_topk_warp", .image = "route_rows", .threads = 128 }, .usage = .{ .{ .regs = 46, .static = 0, .bound = 128 }, .{ .regs = 46, .static = 0, .bound = 128 }, .{ .regs = 46, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "route_rows tf_route_topk_warp_ep", .symbol = "tf_route_topk_warp_ep", .image = "route_rows", .threads = 128 }, .usage = .{ .{ .regs = 72, .static = 1024, .bound = 128 }, .{ .regs = 72, .static = 1024, .bound = 128 }, .{ .regs = 72, .static = 1024, .bound = 128 }, .{ .regs = 48, .static = 1024, .bound = 128 }, .{ .regs = 48, .static = 1024, .bound = 128 } } },
    .{ .launch = .{ .name = "route_rows tf_route_fused_decode", .symbol = "tf_route_fused_decode", .image = "route_rows", .threads = 256, .dynamic = 101360, .opt_in = true }, .usage = .{ .{ .regs = 64, .static = 16, .bound = 256 }, .{ .regs = 64, .static = 16, .bound = 256 }, .{ .regs = 64, .static = 16, .bound = 256 }, .{ .regs = 46, .static = 16, .bound = 256 }, .{ .regs = 48, .static = 16, .bound = 256 } } },
    .{ .launch = .{ .name = "route_rows tf_route_fused_decode_v2", .symbol = "tf_route_fused_decode_v2", .image = "route_rows", .threads = 256, .dynamic = 101360, .opt_in = true }, .usage = .{ .{ .regs = 70, .static = 16, .bound = 256 }, .{ .regs = 64, .static = 16, .bound = 256 }, .{ .regs = 64, .static = 16, .bound = 256 }, .{ .regs = 64, .static = 16, .bound = 256 }, .{ .regs = 64, .static = 16, .bound = 256 } } },
    .{ .launch = .{ .name = "route_rows tf_route_logits_w1", .symbol = "tf_route_logits_w1", .image = "route_rows", .threads = 32, .dynamic = 38016 }, .usage = .{ .{ .regs = 45, .static = 0, .bound = 32 }, .{ .regs = 50, .static = 0, .bound = 32 }, .{ .regs = 46, .static = 0, .bound = 32 }, .{ .regs = 40, .static = 0, .bound = 32 }, .{ .regs = 40, .static = 0, .bound = 32 } } },
    .{ .launch = .{ .name = "route_rows tf_route_logits_eb2_k256", .symbol = "tf_route_logits_eb2_k256", .image = "route_rows", .threads = 32, .dynamic = 25344 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 32 }, .{ .regs = 74, .static = 0, .bound = 32 }, .{ .regs = 66, .static = 0, .bound = 32 }, .{ .regs = 60, .static = 0, .bound = 32 }, .{ .regs = 60, .static = 0, .bound = 32 } } },
    .{ .launch = .{ .name = "route_rows tf_route_logits_eb4_k128", .symbol = "tf_route_logits_eb4_k128", .image = "route_rows", .threads = 32, .dynamic = 19584 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 32 }, .{ .regs = 80, .static = 0, .bound = 32 }, .{ .regs = 74, .static = 0, .bound = 32 }, .{ .regs = 62, .static = 0, .bound = 32 }, .{ .regs = 62, .static = 0, .bound = 32 } } },
    .{ .launch = .{ .name = "route_rows tf_route_topk_plan_r8", .symbol = "tf_route_topk_plan_r8", .image = "route_rows", .threads = 256 }, .usage = .{ .{ .regs = 38, .static = 1344, .bound = 256 }, .{ .regs = 38, .static = 1344, .bound = 256 }, .{ .regs = 38, .static = 1344, .bound = 256 }, .{ .regs = 40, .static = 1344, .bound = 256 }, .{ .regs = 40, .static = 1344, .bound = 256 } } },
    .{ .launch = .{ .name = "route_rows tf_route_logits_topk_bm128", .symbol = "tf_route_logits_topk_bm128", .image = "route_rows", .threads = 512, .dynamic = 66560, .opt_in = true }, .usage = .{ .{ .regs = 126, .static = 0, .bound = 512 }, .{ .regs = 125, .static = 0, .bound = 512 }, .{ .regs = 125, .static = 0, .bound = 512 }, .{ .regs = 126, .static = 0, .bound = 512 }, .{ .regs = 126, .static = 0, .bound = 512 } } },
    .{ .launch = .{ .name = "norms tf_rms_rows_bf16", .symbol = "tf_rms_rows_bf16", .image = "norms", .threads = 256 }, .usage = .{ .{ .regs = 79, .static = 32, .bound = 256 }, .{ .regs = 79, .static = 32, .bound = 256 }, .{ .regs = 79, .static = 32, .bound = 256 }, .{ .regs = 80, .static = 32, .bound = 256 }, .{ .regs = 80, .static = 32, .bound = 256 } } },
    .{ .launch = .{ .name = "norms tf_rms_rows", .symbol = "tf_rms_rows", .image = "norms", .threads = 1024 }, .usage = .{ .{ .regs = 32, .static = 132, .bound = 1024 }, .{ .regs = 46, .static = 132, .bound = 1024 }, .{ .regs = 46, .static = 132, .bound = 1024 }, .{ .regs = 45, .static = 132, .bound = 1024 }, .{ .regs = 45, .static = 132, .bound = 1024 } } },
    .{ .launch = .{ .name = "router tf_nemo_router", .symbol = "tf_nemo_router", .image = "nemotron_route", .threads = 256, .dynamic = 28800 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "latent tf_super_topk_few", .symbol = "tf_super_topk_few", .image = "nemotron_latent", .threads = 1024 }, .usage = .{ .{ .regs = 32, .static = 4352, .bound = 1024 }, .{ .regs = 38, .static = 4352, .bound = 1024 }, .{ .regs = 38, .static = 4352, .bound = 1024 }, .{ .regs = 30, .static = 4352, .bound = 1024 }, .{ .regs = 30, .static = 4352, .bound = 1024 } } },
    .{ .launch = .{ .name = "qmm_group cluster of 8", .symbol = group_symbol, .image = "qmm_group", .threads = 128, .dynamic = 35328, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 54, .static = 0, .bound = 128 }, .{ .regs = 54, .static = 0, .bound = 128 }, .{ .regs = 54, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmm_group one CTA a tile", .symbol = group_symbol, .image = "qmm_group", .threads = 128, .dynamic = 35328 }, .usage = .{ .{ .regs = 54, .static = 0, .bound = 128 }, .{ .regs = 54, .static = 0, .bound = 128 }, .{ .regs = 54, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 } } },
    // sm_121 130 registers since 83bc87103 set its copy addresses before the K loop (a GB10 at 9d6baa11bf).
    .{ .launch = .{ .name = "qmm_prefill many bit-exact BF16 launch fusion", .symbol = "tf_qmm_prefill_many", .image = "qmm_prefill", .threads = 256, .dynamic = 62976, .opt_in = true, .min_sm = 121 }, .usage = .{ .{ .regs = 171, .static = 0, .bound = 256 }, .{ .regs = 171, .static = 0, .bound = 256 }, .{ .regs = 171, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 1024, .bound = 256 }, .{ .regs = 130, .static = 0, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "qmm_prefill 2x2 bit-exact BF16 GB10 large tile", .symbol = "_ZN14tf_qmm_prefill14prefill_kernelILi64ELi128ELi128ELi2ELi2ELi2ELb0EEEvPK13__nv_bfloat16PKjS3_S3_Pviiiiii", .image = "qmm_prefill", .threads = 128, .dynamic = 41984 }, .usage = .{ .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 214, .static = 0, .bound = 128 }, .{ .regs = 214, .static = 0, .bound = 128 } }, .later_pending = true },
    .{ .launch = .{ .name = "lane_gemv", .symbol = gemv_symbol, .image = "lane_gemv", .threads = 128, .dynamic = 35328 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 57, .static = 0, .bound = 128 }, .{ .regs = 57, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "lane_gemv split-K", .symbol = "tf_lane_gemv_split", .image = "lane_gemv", .threads = 128, .dynamic = 17664 }, .usage = .{ .{ .regs = 62, .static = 128, .bound = 128 }, .{ .regs = 56, .static = 128, .bound = 128 }, .{ .regs = 56, .static = 128, .bound = 128 }, .{ .regs = 44, .static = 128, .bound = 128 }, .{ .regs = 44, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "lane_gemv segmented split-K", .symbol = "tf_lane_gemv_seg", .image = "lane_gemv", .threads = 128, .dynamic = 17664 }, .usage = .{ .{ .regs = 62, .static = 128, .bound = 128 }, .{ .regs = 56, .static = 128, .bound = 128 }, .{ .regs = 56, .static = 128, .bound = 128 }, .{ .regs = 54, .static = 128, .bound = 128 }, .{ .regs = 54, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "prompt16 FP4", .symbol = std.fmt.comptimePrint(prompt_symbol, .{ 0, 0 }), .image = "prompt16", .threads = 128, .dynamic = 41984 }, .usage = .{ .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 212, .static = 0, .bound = 128 }, .{ .regs = 212, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "prompt16 FP8", .symbol = std.fmt.comptimePrint(prompt_symbol, .{ 1, 0 }), .image = "prompt16", .threads = 128, .dynamic = 49152 }, .usage = .{ .{ .regs = 243, .static = 0, .bound = 128 }, .{ .regs = 243, .static = 0, .bound = 128 }, .{ .regs = 243, .static = 0, .bound = 128 }, .{ .regs = 218, .static = 0, .bound = 128 }, .{ .regs = 218, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "prompt16 FP8 small-row", .symbol = prompt_smallm_symbol, .image = "prompt16", .threads = 128, .dynamic = 20480 }, .usage = .{ .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 } }, .later_pending = true },
    .{ .launch = .{ .name = "prompt16 FP4 fp32 out", .symbol = std.fmt.comptimePrint(prompt_symbol, .{ 0, 1 }), .image = "prompt16", .threads = 128, .dynamic = 41984 }, .usage = .{ .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 212, .static = 0, .bound = 128 }, .{ .regs = 212, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "prompt16 FP4 lean", .symbol = std.fmt.comptimePrint(lean_symbol, .{0}), .image = "prompt16", .threads = 256, .dynamic = 76848, .opt_in = true }, .usage = .{ .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 253, .static = 0, .bound = 256 }, .{ .regs = 253, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "prompt16 FP4 lean fp32 out", .symbol = std.fmt.comptimePrint(lean_symbol, .{1}), .image = "prompt16", .threads = 256, .dynamic = 76848, .opt_in = true }, .usage = .{ .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 251, .static = 0, .bound = 256 }, .{ .regs = 251, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "prompt16 FP4 lean SwiGLU pair", .symbol = std.fmt.comptimePrint(lean_symbol, .{2}), .image = "prompt16", .threads = 256, .dynamic = 76848, .opt_in = true }, .usage = .{ .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 255, .static = 0, .bound = 256 }, .{ .regs = 247, .static = 0, .bound = 256 }, .{ .regs = 247, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "qmmf FP4 fp32 out 16-row tile", .symbol = std.fmt.comptimePrint(qmmf_f32_symbol, .{ 16, 0, 0 }), .image = "qmmf", .threads = 128, .dynamic = 17408 }, .usage = .{ .{ .regs = 88, .static = 0, .bound = 128 }, .{ .regs = 88, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP4 fp32 out 16-row tile, cluster of 8", .symbol = std.fmt.comptimePrint(qmmf_f32_symbol, .{ 16, 1, 0 }), .image = "qmmf", .threads = 128, .dynamic = 17408, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 50, .static = 0, .bound = 128 }, .{ .regs = 50, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP4 fp32 out 32-row tile", .symbol = std.fmt.comptimePrint(qmmf_f32_symbol, .{ 32, 0, 0 }), .image = "qmmf", .threads = 128, .dynamic = 25600 }, .usage = .{ .{ .regs = 106, .static = 0, .bound = 128 }, .{ .regs = 106, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP4 fp32 out 32-row tile, cluster of 8", .symbol = std.fmt.comptimePrint(qmmf_f32_symbol, .{ 32, 1, 0 }), .image = "qmmf", .threads = 128, .dynamic = 25600, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 63, .static = 0, .bound = 128 }, .{ .regs = 63, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP4 fp32 out 64-row tile", .symbol = std.fmt.comptimePrint(qmmf_f32_symbol, .{ 64, 0, 0 }), .image = "qmmf", .threads = 128, .dynamic = 41984 }, .usage = .{ .{ .regs = 148, .static = 0, .bound = 128 }, .{ .regs = 148, .static = 0, .bound = 128 }, .{ .regs = 180, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP4 fp32 out 64-row tile, cluster of 8", .symbol = std.fmt.comptimePrint(qmmf_f32_symbol, .{ 64, 1, 0 }), .image = "qmmf", .threads = 128, .dynamic = 41984, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP4 fp32 out fused slices", .symbol = std.fmt.comptimePrint(qmmf_f32_symbol, .{ 64, 0, 1 }), .image = "qmmf", .threads = 128, .dynamic = 41984 }, .usage = .{ .{ .regs = 182, .static = 0, .bound = 128 }, .{ .regs = 182, .static = 0, .bound = 128 }, .{ .regs = 228, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 16-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 25088 }, .usage = .{ .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 60, .static = 0, .bound = 128 }, .{ .regs = 60, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 16-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 25088, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 69, .static = 0, .bound = 128 }, .{ .regs = 69, .static = 0, .bound = 128 }, .{ .regs = 69, .static = 0, .bound = 128 }, .{ .regs = 58, .static = 0, .bound = 128 }, .{ .regs = 58, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 32-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 33280 }, .usage = .{ .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 57, .static = 0, .bound = 128 }, .{ .regs = 57, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 32-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 33280, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 64-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49664, .opt_in = true }, .usage = .{ .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 108, .static = 0, .bound = 128 }, .{ .regs = 108, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 64-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49664, .opt_in = true, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 103, .static = 0, .bound = 128 }, .{ .regs = 103, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 64-row tile, fused slices", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49664, .opt_in = true }, .usage = .{ .{ .regs = 229, .static = 0, .bound = 128 }, .{ .regs = 229, .static = 0, .bound = 128 }, .{ .regs = 229, .static = 0, .bound = 128 }, .{ .regs = 159, .static = 0, .bound = 128 }, .{ .regs = 159, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf reduce_kernel<false>", .symbol = "_ZN7tf_qmmf13reduce_kernelILb0EEEvPKfPvxif", .image = "qmmf", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 0 }, .{ .regs = 36, .static = 0, .bound = 0 }, .{ .regs = 36, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "qmmf FP8 fp32 out 16-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 24576 }, .usage = .{ .{ .regs = 90, .static = 0, .bound = 128 }, .{ .regs = 90, .static = 0, .bound = 128 }, .{ .regs = 90, .static = 0, .bound = 128 }, .{ .regs = 50, .static = 0, .bound = 128 }, .{ .regs = 50, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8 fp32 out 16-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 24576, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8 fp32 out 32-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi1ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 32768 }, .usage = .{ .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8 fp32 out 32-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi1ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 32768, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8 fp32 out 64-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi1ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49152 }, .usage = .{ .{ .regs = 126, .static = 0, .bound = 128 }, .{ .regs = 126, .static = 0, .bound = 128 }, .{ .regs = 126, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8 fp32 out 64-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi1ELi64ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49152, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8 fp32 out 64-row tile, fused slices", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi1ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49152 }, .usage = .{ .{ .regs = 179, .static = 0, .bound = 128 }, .{ .regs = 179, .static = 0, .bound = 128 }, .{ .regs = 179, .static = 0, .bound = 128 }, .{ .regs = 141, .static = 0, .bound = 128 }, .{ .regs = 141, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 fp32 out 16-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 25088 }, .usage = .{ .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 94, .static = 0, .bound = 128 }, .{ .regs = 60, .static = 0, .bound = 128 }, .{ .regs = 60, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 fp32 out 16-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 25088, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 69, .static = 0, .bound = 128 }, .{ .regs = 69, .static = 0, .bound = 128 }, .{ .regs = 69, .static = 0, .bound = 128 }, .{ .regs = 58, .static = 0, .bound = 128 }, .{ .regs = 58, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 fp32 out 32-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 33280 }, .usage = .{ .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 57, .static = 0, .bound = 128 }, .{ .regs = 57, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 fp32 out 32-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 33280, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 fp32 out 64-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49664, .opt_in = true }, .usage = .{ .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 108, .static = 0, .bound = 128 }, .{ .regs = 108, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 fp32 out 64-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49664, .opt_in = true, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 103, .static = 0, .bound = 128 }, .{ .regs = 103, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf MXFP8 fp32 out 64-row tile, fused slices", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49664, .opt_in = true }, .usage = .{ .{ .regs = 229, .static = 0, .bound = 128 }, .{ .regs = 229, .static = 0, .bound = 128 }, .{ .regs = 229, .static = 0, .bound = 128 }, .{ .regs = 159, .static = 0, .bound = 128 }, .{ .regs = 159, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8G fp32 out 16-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 25600 }, .usage = .{ .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 92, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8G fp32 out 16-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 25600, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8G fp32 out 32-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi3ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 33792 }, .usage = .{ .{ .regs = 116, .static = 0, .bound = 128 }, .{ .regs = 116, .static = 0, .bound = 128 }, .{ .regs = 116, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8G fp32 out 32-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi3ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 33792, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8G fp32 out 64-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi3ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 50176, .opt_in = true }, .usage = .{ .{ .regs = 164, .static = 0, .bound = 128 }, .{ .regs = 164, .static = 0, .bound = 128 }, .{ .regs = 164, .static = 0, .bound = 128 }, .{ .regs = 108, .static = 0, .bound = 128 }, .{ .regs = 108, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8G fp32 out 64-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi3ELi64ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 50176, .opt_in = true, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 122, .static = 0, .bound = 128 }, .{ .regs = 122, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf FP8G fp32 out 64-row tile, fused slices", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi3ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 50176, .opt_in = true }, .usage = .{ .{ .regs = 196, .static = 0, .bound = 128 }, .{ .regs = 196, .static = 0, .bound = 128 }, .{ .regs = 196, .static = 0, .bound = 128 }, .{ .regs = 157, .static = 0, .bound = 128 }, .{ .regs = 157, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf BF16 fp32 out 16-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 40960 }, .usage = .{ .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf BF16 fp32 out 16-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 40960, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf BF16 fp32 out 32-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49152 }, .usage = .{ .{ .regs = 93, .static = 0, .bound = 128 }, .{ .regs = 93, .static = 0, .bound = 128 }, .{ .regs = 93, .static = 0, .bound = 128 }, .{ .regs = 47, .static = 0, .bound = 128 }, .{ .regs = 47, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf BF16 fp32 out 32-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 49152, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf BF16 fp32 out 64-row tile", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 65536, .opt_in = true }, .usage = .{ .{ .regs = 124, .static = 0, .bound = 128 }, .{ .regs = 124, .static = 0, .bound = 128 }, .{ .regs = 124, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 }, .{ .regs = 72, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf BF16 fp32 out 64-row tile, cluster of 8", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 65536, .opt_in = true, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 }, .{ .regs = 64, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf BF16 fp32 out 64-row tile, fused slices", .symbol = "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .image = "qmmf", .threads = 128, .dynamic = 65536, .opt_in = true }, .usage = .{ .{ .regs = 180, .static = 0, .bound = 128 }, .{ .regs = 180, .static = 0, .bound = 128 }, .{ .regs = 180, .static = 0, .bound = 128 }, .{ .regs = 143, .static = 0, .bound = 128 }, .{ .regs = 143, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qmmf reduce_kernel<true>", .symbol = "_ZN7tf_qmmf13reduce_kernelILb1EEEvPKfPvxif", .image = "qmmf", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 0 }, .{ .regs = 36, .static = 0, .bound = 0 }, .{ .regs = 36, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "ck tf_ck4_up_relu2_few", .symbol = "tf_ck4_up_relu2_few", .image = "ck_experts", .threads = 128, .min_sm = 120 }, .usage = .{ .{ .regs = 19, .static = 0, .bound = 128 }, .{ .regs = 19, .static = 0, .bound = 128 }, .{ .regs = 19, .static = 0, .bound = 128 }, .{ .regs = 125, .static = 0, .bound = 128 }, .{ .regs = 125, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "ck tf_ck4_down_f32_few", .symbol = "tf_ck4_down_f32_few", .image = "ck_experts", .threads = 128, .min_sm = 120 }, .usage = .{ .{ .regs = 24, .static = 0, .bound = 128 }, .{ .regs = 24, .static = 0, .bound = 128 }, .{ .regs = 24, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 }, .{ .regs = 128, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "mamba tf_nemo_scan", .symbol = "tf_nemo_scan", .image = "nemotron_mamba", .threads = 128 }, .usage = .{ .{ .regs = 138, .static = 41088, .bound = 128 }, .{ .regs = 144, .static = 41088, .bound = 128 }, .{ .regs = 144, .static = 41088, .bound = 128 }, .{ .regs = 116, .static = 41088, .bound = 128 }, .{ .regs = 116, .static = 41088, .bound = 128 } } },
    .{ .launch = .{ .name = "rank_sum tf_rank_sum", .symbol = "tf_rank_sum", .image = "rank_sum", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "vit vision_kernel<80, 8> (RADIO)", .symbol = vision80_symbol, .image = "prefill_attention", .threads = 256, .dynamic = 45056 }, .usage = .{ .{ .regs = 143, .static = 0, .bound = 256 }, .{ .regs = 143, .static = 0, .bound = 256 }, .{ .regs = 143, .static = 0, .bound = 256 }, .{ .regs = 122, .static = 0, .bound = 256 }, .{ .regs = 122, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "vit full_kernel<72> (SigLIP2)", .symbol = full72_symbol, .image = "prefill_attention", .threads = 256, .dynamic = 65536, .opt_in = true }, .usage = .{ .{ .regs = 158, .static = 0, .bound = 256 }, .{ .regs = 158, .static = 0, .bound = 256 }, .{ .regs = 158, .static = 0, .bound = 256 }, .{ .regs = 169, .static = 0, .bound = 256 }, .{ .regs = 169, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "vit tf_vit_layer_norm", .symbol = "tf_vit_layer_norm", .image = "vit", .threads = 256 }, .usage = .{ .{ .regs = 38, .static = 32, .bound = 256 }, .{ .regs = 38, .static = 32, .bound = 256 }, .{ .regs = 38, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 } } },
    .{ .launch = .{ .name = "vit tf_vit_pointwise", .symbol = "tf_vit_pointwise", .image = "vit", .threads = 256 }, .usage = .{ .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "vit tf_vit_bias", .symbol = "tf_vit_bias", .image = "vit", .threads = 256 }, .usage = .{ .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 } } },
    @import("vit_records.zig").record,
    .{ .launch = .{ .name = "vit tf_vit_unshuffle", .symbol = "tf_vit_unshuffle", .image = "vit", .threads = 256 }, .usage = .{ .{ .regs = 29, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "qwen_vision tf_qv_embed", .symbol = "tf_qv_embed", .image = "qwen_vision", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 33, .static = 0, .bound = 256 }, .{ .regs = 33, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "qwen_vision tf_qv_layernorm", .symbol = "tf_qv_layernorm", .image = "qwen_vision", .threads = 256 }, .usage = .{ .{ .regs = 23, .static = 132, .bound = 256 }, .{ .regs = 26, .static = 132, .bound = 256 }, .{ .regs = 26, .static = 132, .bound = 256 }, .{ .regs = 23, .static = 132, .bound = 256 }, .{ .regs = 23, .static = 132, .bound = 256 } } },
    .{ .launch = .{ .name = "qwen_vision tf_qv_qkv_rope", .symbol = "tf_qv_qkv_rope", .image = "qwen_vision", .threads = 128 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 36, .static = 0, .bound = 128 }, .{ .regs = 36, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "qwen_vision tf_qv_attention72", .symbol = "tf_qv_attention72", .image = "qwen_vision", .threads = 64 }, .usage = .{ .{ .regs = 180, .static = 18432, .bound = 64 }, .{ .regs = 180, .static = 18432, .bound = 64 }, .{ .regs = 180, .static = 18432, .bound = 64 }, .{ .regs = 186, .static = 18432, .bound = 64 }, .{ .regs = 186, .static = 18432, .bound = 64 } } },
    .{ .launch = .{ .name = "qwen_vision tf_qv_attention64", .symbol = "tf_qv_attention64", .image = "qwen_vision", .threads = 64 }, .usage = .{ .{ .regs = 164, .static = 16384, .bound = 64 }, .{ .regs = 164, .static = 16384, .bound = 64 }, .{ .regs = 164, .static = 16384, .bound = 64 }, .{ .regs = 167, .static = 16384, .bound = 64 }, .{ .regs = 167, .static = 16384, .bound = 64 } } },
    .{ .launch = .{ .name = "qwen_vision tf_qv_bias_gelu", .symbol = "tf_qv_bias_gelu", .image = "qwen_vision", .threads = 256 }, .usage = .{ .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "qwen_vision tf_qv_bias_residual", .symbol = "tf_qv_bias_residual", .image = "qwen_vision", .threads = 256 }, .usage = .{ .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "qwen_vision tf_qv_bias_cast", .symbol = "tf_qv_bias_cast", .image = "qwen_vision", .threads = 256 }, .usage = .{ .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "qwen_vision tf_qv_splice", .symbol = "tf_qv_splice", .image = "qwen_vision", .threads = 256 }, .usage = .{ .{ .regs = 13, .static = 0, .bound = 0 }, .{ .regs = 13, .static = 0, .bound = 0 }, .{ .regs = 13, .static = 0, .bound = 0 }, .{ .regs = 14, .static = 0, .bound = 0 }, .{ .regs = 14, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "flashnext_attn fn_attn_prep_media", .symbol = "fn_attn_prep_media", .image = "flashnext_attn", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 128, .bound = 256 }, .{ .regs = 34, .static = 128, .bound = 256 }, .{ .regs = 34, .static = 128, .bound = 256 }, .{ .regs = 30, .static = 128, .bound = 256 }, .{ .regs = 30, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "flashnext_attn fn_qsa_pool_media", .symbol = "fn_qsa_pool_media", .image = "flashnext_attn", .threads = 128 }, .usage = .{ .{ .regs = 32, .static = 1152, .bound = 128 }, .{ .regs = 40, .static = 1152, .bound = 128 }, .{ .regs = 40, .static = 1152, .bound = 128 }, .{ .regs = 39, .static = 1152, .bound = 128 }, .{ .regs = 39, .static = 1152, .bound = 128 } } },
    // EXL3: the linear's instantiations at their most rows' shared bytes, the routed experts, Dense's tile candidate
    .{ .launch = .{ .name = "exl3_linear tf_exl3_rot_in", .symbol = "tf_exl3_rot_in", .image = "exl3_linear", .threads = 128 }, .usage = .{ .{ .regs = 19, .static = 0, .bound = 128 }, .{ .regs = 22, .static = 0, .bound = 128 }, .{ .regs = 22, .static = 0, .bound = 128 }, .{ .regs = 22, .static = 0, .bound = 128 }, .{ .regs = 22, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_2_2_4", .symbol = "tf_exl3_linear_2_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 152, .static = 128, .bound = 128 }, .{ .regs = 152, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_4_2_4", .symbol = "tf_exl3_linear_4_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 152, .static = 128, .bound = 128 }, .{ .regs = 152, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_6_2_4", .symbol = "tf_exl3_linear_6_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 155, .static = 128, .bound = 128 }, .{ .regs = 155, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_8_2_4", .symbol = "tf_exl3_linear_8_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 154, .static = 128, .bound = 128 }, .{ .regs = 154, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_10_2_4", .symbol = "tf_exl3_linear_10_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_12_2_4", .symbol = "tf_exl3_linear_12_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_14_2_4", .symbol = "tf_exl3_linear_14_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 167, .static = 128, .bound = 128 }, .{ .regs = 167, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_16_2_4", .symbol = "tf_exl3_linear_16_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 125, .static = 128, .bound = 128 }, .{ .regs = 125, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_3_2_4", .symbol = "tf_exl3_linear_3_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 153, .static = 128, .bound = 128 }, .{ .regs = 153, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_5_2_4", .symbol = "tf_exl3_linear_5_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 155, .static = 128, .bound = 128 }, .{ .regs = 155, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_7_2_4", .symbol = "tf_exl3_linear_7_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_9_2_4", .symbol = "tf_exl3_linear_9_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_11_2_4", .symbol = "tf_exl3_linear_11_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_13_2_4", .symbol = "tf_exl3_linear_13_2_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 167, .static = 128, .bound = 128 }, .{ .regs = 167, .static = 128, .bound = 128 }, .{ .regs = 126, .static = 128, .bound = 128 }, .{ .regs = 126, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_2_1_4", .symbol = "tf_exl3_linear_2_1_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 153, .static = 128, .bound = 128 }, .{ .regs = 153, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_4_1_4", .symbol = "tf_exl3_linear_4_1_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 153, .static = 128, .bound = 128 }, .{ .regs = 153, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_6_1_4", .symbol = "tf_exl3_linear_6_1_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 154, .static = 128, .bound = 128 }, .{ .regs = 154, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_8_1_4", .symbol = "tf_exl3_linear_8_1_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 150, .static = 128, .bound = 128 }, .{ .regs = 150, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_10_1_4", .symbol = "tf_exl3_linear_10_1_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_12_1_4", .symbol = "tf_exl3_linear_12_1_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_14_1_4", .symbol = "tf_exl3_linear_14_1_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 166, .static = 128, .bound = 128 }, .{ .regs = 166, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_16_1_4", .symbol = "tf_exl3_linear_16_1_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 123, .static = 128, .bound = 128 }, .{ .regs = 123, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_2_0_4", .symbol = "tf_exl3_linear_2_0_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 151, .static = 128, .bound = 128 }, .{ .regs = 151, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_4_0_4", .symbol = "tf_exl3_linear_4_0_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 151, .static = 128, .bound = 128 }, .{ .regs = 151, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_6_0_4", .symbol = "tf_exl3_linear_6_0_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 164, .static = 128, .bound = 128 }, .{ .regs = 158, .static = 128, .bound = 128 }, .{ .regs = 158, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_8_0_4", .symbol = "tf_exl3_linear_8_0_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 159, .static = 128, .bound = 128 }, .{ .regs = 159, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_10_0_4", .symbol = "tf_exl3_linear_10_0_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_12_0_4", .symbol = "tf_exl3_linear_12_0_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_14_0_4", .symbol = "tf_exl3_linear_14_0_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 168, .static = 128, .bound = 128 }, .{ .regs = 126, .static = 128, .bound = 128 }, .{ .regs = 126, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_16_0_4", .symbol = "tf_exl3_linear_16_0_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384 }, .usage = .{ .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 128, .static = 128, .bound = 128 }, .{ .regs = 126, .static = 128, .bound = 128 }, .{ .regs = 126, .static = 128, .bound = 128 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_2_2_8", .symbol = "tf_exl3_linear_2_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 196, .static = 128, .bound = 256 }, .{ .regs = 196, .static = 128, .bound = 256 }, .{ .regs = 196, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_4_2_8", .symbol = "tf_exl3_linear_4_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 196, .static = 128, .bound = 256 }, .{ .regs = 196, .static = 128, .bound = 256 }, .{ .regs = 196, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_6_2_8", .symbol = "tf_exl3_linear_6_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 159, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_8_2_8", .symbol = "tf_exl3_linear_8_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 202, .static = 128, .bound = 256 }, .{ .regs = 202, .static = 128, .bound = 256 }, .{ .regs = 202, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_10_2_8", .symbol = "tf_exl3_linear_10_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 178, .static = 128, .bound = 256 }, .{ .regs = 178, .static = 128, .bound = 256 }, .{ .regs = 178, .static = 128, .bound = 256 }, .{ .regs = 223, .static = 128, .bound = 256 }, .{ .regs = 223, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_12_2_8", .symbol = "tf_exl3_linear_12_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 181, .static = 128, .bound = 256 }, .{ .regs = 181, .static = 128, .bound = 256 }, .{ .regs = 181, .static = 128, .bound = 256 }, .{ .regs = 222, .static = 128, .bound = 256 }, .{ .regs = 222, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_14_2_8", .symbol = "tf_exl3_linear_14_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 225, .static = 128, .bound = 256 }, .{ .regs = 225, .static = 128, .bound = 256 }, .{ .regs = 225, .static = 128, .bound = 256 }, .{ .regs = 127, .static = 128, .bound = 256 }, .{ .regs = 127, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_16_2_8", .symbol = "tf_exl3_linear_16_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 214, .static = 128, .bound = 256 }, .{ .regs = 214, .static = 128, .bound = 256 }, .{ .regs = 214, .static = 128, .bound = 256 }, .{ .regs = 124, .static = 128, .bound = 256 }, .{ .regs = 124, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_3_2_8", .symbol = "tf_exl3_linear_3_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 159, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_5_2_8", .symbol = "tf_exl3_linear_5_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 160, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_7_2_8", .symbol = "tf_exl3_linear_7_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 179, .static = 128, .bound = 256 }, .{ .regs = 179, .static = 128, .bound = 256 }, .{ .regs = 179, .static = 128, .bound = 256 }, .{ .regs = 232, .static = 128, .bound = 256 }, .{ .regs = 232, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_9_2_8", .symbol = "tf_exl3_linear_9_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 176, .static = 128, .bound = 256 }, .{ .regs = 177, .static = 128, .bound = 256 }, .{ .regs = 177, .static = 128, .bound = 256 }, .{ .regs = 220, .static = 128, .bound = 256 }, .{ .regs = 220, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_11_2_8", .symbol = "tf_exl3_linear_11_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 181, .static = 128, .bound = 256 }, .{ .regs = 181, .static = 128, .bound = 256 }, .{ .regs = 181, .static = 128, .bound = 256 }, .{ .regs = 222, .static = 128, .bound = 256 }, .{ .regs = 222, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_13_2_8", .symbol = "tf_exl3_linear_13_2_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 216, .static = 128, .bound = 256 }, .{ .regs = 216, .static = 128, .bound = 256 }, .{ .regs = 216, .static = 128, .bound = 256 }, .{ .regs = 127, .static = 128, .bound = 256 }, .{ .regs = 127, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_2_1_8", .symbol = "tf_exl3_linear_2_1_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 224, .static = 128, .bound = 256 }, .{ .regs = 224, .static = 128, .bound = 256 }, .{ .regs = 224, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_4_1_8", .symbol = "tf_exl3_linear_4_1_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 224, .static = 128, .bound = 256 }, .{ .regs = 224, .static = 128, .bound = 256 }, .{ .regs = 224, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_6_1_8", .symbol = "tf_exl3_linear_6_1_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 160, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_8_1_8", .symbol = "tf_exl3_linear_8_1_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 225, .static = 128, .bound = 256 }, .{ .regs = 225, .static = 128, .bound = 256 }, .{ .regs = 225, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_10_1_8", .symbol = "tf_exl3_linear_10_1_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 203, .static = 128, .bound = 256 }, .{ .regs = 203, .static = 128, .bound = 256 }, .{ .regs = 203, .static = 128, .bound = 256 }, .{ .regs = 224, .static = 128, .bound = 256 }, .{ .regs = 224, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_12_1_8", .symbol = "tf_exl3_linear_12_1_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 200, .static = 128, .bound = 256 }, .{ .regs = 200, .static = 128, .bound = 256 }, .{ .regs = 200, .static = 128, .bound = 256 }, .{ .regs = 220, .static = 128, .bound = 256 }, .{ .regs = 220, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_14_1_8", .symbol = "tf_exl3_linear_14_1_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 227, .static = 128, .bound = 256 }, .{ .regs = 227, .static = 128, .bound = 256 }, .{ .regs = 227, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_16_1_8", .symbol = "tf_exl3_linear_16_1_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 218, .static = 128, .bound = 256 }, .{ .regs = 218, .static = 128, .bound = 256 }, .{ .regs = 218, .static = 128, .bound = 256 }, .{ .regs = 122, .static = 128, .bound = 256 }, .{ .regs = 122, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_2_0_8", .symbol = "tf_exl3_linear_2_0_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 222, .static = 128, .bound = 256 }, .{ .regs = 222, .static = 128, .bound = 256 }, .{ .regs = 222, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_4_0_8", .symbol = "tf_exl3_linear_4_0_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 222, .static = 128, .bound = 256 }, .{ .regs = 222, .static = 128, .bound = 256 }, .{ .regs = 222, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_6_0_8", .symbol = "tf_exl3_linear_6_0_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 159, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 161, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 }, .{ .regs = 128, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_8_0_8", .symbol = "tf_exl3_linear_8_0_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 228, .static = 128, .bound = 256 }, .{ .regs = 228, .static = 128, .bound = 256 }, .{ .regs = 228, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 }, .{ .regs = 126, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_10_0_8", .symbol = "tf_exl3_linear_10_0_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 196, .static = 128, .bound = 256 }, .{ .regs = 196, .static = 128, .bound = 256 }, .{ .regs = 196, .static = 128, .bound = 256 }, .{ .regs = 223, .static = 128, .bound = 256 }, .{ .regs = 223, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_12_0_8", .symbol = "tf_exl3_linear_12_0_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 198, .static = 128, .bound = 256 }, .{ .regs = 198, .static = 128, .bound = 256 }, .{ .regs = 198, .static = 128, .bound = 256 }, .{ .regs = 226, .static = 128, .bound = 256 }, .{ .regs = 226, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_14_0_8", .symbol = "tf_exl3_linear_14_0_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 225, .static = 128, .bound = 256 }, .{ .regs = 225, .static = 128, .bound = 256 }, .{ .regs = 225, .static = 128, .bound = 256 }, .{ .regs = 127, .static = 128, .bound = 256 }, .{ .regs = 127, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_16_0_8", .symbol = "tf_exl3_linear_16_0_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768 }, .usage = .{ .{ .regs = 220, .static = 128, .bound = 256 }, .{ .regs = 220, .static = 128, .bound = 256 }, .{ .regs = 220, .static = 128, .bound = 256 }, .{ .regs = 125, .static = 128, .bound = 256 }, .{ .regs = 125, .static = 128, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_group", .symbol = "tf_exl3_group", .image = "exl3_experts", .threads = 1024, .dynamic = 49152, .opt_in = true }, .usage = .{ .{ .regs = 32, .static = 128, .bound = 1024 }, .{ .regs = 42, .static = 128, .bound = 1024 }, .{ .regs = 42, .static = 128, .bound = 1024 }, .{ .regs = 42, .static = 128, .bound = 1024 }, .{ .regs = 42, .static = 128, .bound = 1024 } } },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_experts_rot_in", .symbol = "tf_exl3_experts_rot_in", .image = "exl3_experts", .threads = 32 }, .usage = .{ .{ .regs = 24, .static = 0, .bound = 0 }, .{ .regs = 24, .static = 0, .bound = 0 }, .{ .regs = 24, .static = 0, .bound = 0 }, .{ .regs = 19, .static = 0, .bound = 0 }, .{ .regs = 19, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_grouped_0", .symbol = "tf_exl3_grouped_0", .image = "exl3_experts", .threads = 128 }, .usage = .{ .{ .regs = 128, .static = 32832, .bound = 0 }, .{ .regs = 128, .static = 32832, .bound = 0 }, .{ .regs = 128, .static = 32832, .bound = 0 }, .{ .regs = 149, .static = 32832, .bound = 0 }, .{ .regs = 149, .static = 32832, .bound = 0 } }, .later_pending = true },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_grouped_1", .symbol = "tf_exl3_grouped_1", .image = "exl3_experts", .threads = 128 }, .usage = .{ .{ .regs = 128, .static = 32832, .bound = 0 }, .{ .regs = 127, .static = 32832, .bound = 0 }, .{ .regs = 127, .static = 32832, .bound = 0 }, .{ .regs = 157, .static = 32832, .bound = 0 }, .{ .regs = 157, .static = 32832, .bound = 0 } }, .later_pending = true },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_grouped_2", .symbol = "tf_exl3_grouped_2", .image = "exl3_experts", .threads = 128 }, .usage = .{ .{ .regs = 128, .static = 32832, .bound = 0 }, .{ .regs = 128, .static = 32832, .bound = 0 }, .{ .regs = 128, .static = 32832, .bound = 0 }, .{ .regs = 145, .static = 32832, .bound = 0 }, .{ .regs = 145, .static = 32832, .bound = 0 } }, .later_pending = true },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_gateup_epilogue", .symbol = "tf_exl3_gateup_epilogue", .image = "exl3_experts", .threads = 32 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_down_combine", .symbol = "tf_exl3_down_combine", .image = "exl3_experts", .threads = 1024 }, .usage = .{ .{ .regs = 32, .static = 16384, .bound = 0 }, .{ .regs = 40, .static = 16384, .bound = 0 }, .{ .regs = 40, .static = 16384, .bound = 0 }, .{ .regs = 44, .static = 16384, .bound = 0 }, .{ .regs = 44, .static = 16384, .bound = 0 } } },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_plan_rotate", .symbol = "tf_exl3_plan_rotate", .image = "exl3_experts", .threads = 32 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 0 }, .{ .regs = 33, .static = 0, .bound = 0 }, .{ .regs = 33, .static = 0, .bound = 0 }, .{ .regs = 31, .static = 0, .bound = 0 }, .{ .regs = 31, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_plan_finish", .symbol = "tf_exl3_plan_finish", .image = "exl3_experts", .threads = 32 }, .usage = .{ .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_prompt_rotate", .symbol = "tf_exl3_prompt_rotate", .image = "exl3_experts", .threads = 32 }, .usage = .{ .{ .regs = 24, .static = 0, .bound = 0 }, .{ .regs = 24, .static = 0, .bound = 0 }, .{ .regs = 24, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 }, .{ .regs = 20, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_tc_0", .symbol = "tf_exl3_tc_0", .image = "exl3_candidate", .threads = 256 }, .usage = .{ .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_tc_1", .symbol = "tf_exl3_tc_1", .image = "exl3_candidate", .threads = 256 }, .usage = .{ .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_tc_2", .symbol = "tf_exl3_tc_2", .image = "exl3_candidate", .threads = 256 }, .usage = .{ .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 }, .{ .regs = 128, .static = 8196, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_prompt_0", .symbol = "tf_exl3_prompt_0", .image = "exl3_candidate", .threads = 256 }, .usage = .{ .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 75, .static = 32768, .bound = 256 }, .{ .regs = 75, .static = 32768, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_prompt_1", .symbol = "tf_exl3_prompt_1", .image = "exl3_candidate", .threads = 256 }, .usage = .{ .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 76, .static = 32768, .bound = 256 }, .{ .regs = 76, .static = 32768, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_prompt_2", .symbol = "tf_exl3_prompt_2", .image = "exl3_candidate", .threads = 256 }, .usage = .{ .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 80, .static = 32768, .bound = 256 }, .{ .regs = 80, .static = 32768, .bound = 256 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_rotate_f", .symbol = "tf_exl3_rotate_f", .image = "exl3_candidate", .threads = 32 }, .usage = .{ .{ .regs = 28, .static = 0, .bound = 32 }, .{ .regs = 28, .static = 0, .bound = 32 }, .{ .regs = 28, .static = 0, .bound = 32 }, .{ .regs = 24, .static = 0, .bound = 32 }, .{ .regs = 24, .static = 0, .bound = 32 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_rotate_h", .symbol = "tf_exl3_rotate_h", .image = "exl3_candidate", .threads = 32 }, .usage = .{ .{ .regs = 26, .static = 0, .bound = 32 }, .{ .regs = 28, .static = 0, .bound = 32 }, .{ .regs = 26, .static = 0, .bound = 32 }, .{ .regs = 20, .static = 0, .bound = 32 }, .{ .regs = 20, .static = 0, .bound = 32 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_codebook", .symbol = "tf_exl3_codebook", .image = "exl3_candidate", .threads = 256 }, .usage = .{ .{ .regs = 6, .static = 0, .bound = 0 }, .{ .regs = 6, .static = 0, .bound = 0 }, .{ .regs = 6, .static = 0, .bound = 0 }, .{ .regs = 8, .static = 0, .bound = 0 }, .{ .regs = 8, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "exl3_candidate tf_exl3_unpack", .symbol = "tf_exl3_unpack", .image = "exl3_candidate", .threads = 32 }, .usage = .{ .{ .regs = 31, .static = 0, .bound = 32 }, .{ .regs = 31, .static = 0, .bound = 32 }, .{ .regs = 31, .static = 0, .bound = 32 }, .{ .regs = 21, .static = 0, .bound = 32 }, .{ .regs = 21, .static = 0, .bound = 32 } } },
    // Affine-3 experts: the decode pair and down, the prompt pair and down at their shared bytes, the repacks
    .{ .launch = .{ .name = "experts3 decode pair", .symbol = "_ZN11tf_experts313expert_kernelILi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i", .image = "experts3", .threads = 128 }, .usage = .{ .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 }, .{ .regs = 255, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "experts3 decode down", .symbol = "_ZN11tf_experts313expert_kernelILi1ELi0ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i", .image = "experts3", .threads = 128 }, .usage = .{ .{ .regs = 196, .static = 0, .bound = 128 }, .{ .regs = 197, .static = 0, .bound = 128 }, .{ .regs = 197, .static = 0, .bound = 128 }, .{ .regs = 190, .static = 0, .bound = 128 }, .{ .regs = 190, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "experts3 decode split", .symbol = "_ZN11tf_experts312split_kernelILi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i", .image = "experts3", .threads = 128 }, .usage = .{ .{ .regs = 254, .static = 25600, .bound = 128 }, .{ .regs = 255, .static = 25600, .bound = 128 }, .{ .regs = 255, .static = 25600, .bound = 128 }, .{ .regs = 255, .static = 25600, .bound = 128 }, .{ .regs = 255, .static = 25600, .bound = 128 } } },
    .{ .launch = .{ .name = "experts3_prefill pair", .symbol = "_ZN19tf_experts3_prefill14prefill_kernelILi2ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i", .image = "experts3_prefill", .threads = 256, .dynamic = 46080, .opt_in = true }, .usage = .{ .{ .regs = 179, .static = 0, .bound = 256 }, .{ .regs = 179, .static = 0, .bound = 256 }, .{ .regs = 179, .static = 0, .bound = 256 }, .{ .regs = 146, .static = 0, .bound = 256 }, .{ .regs = 146, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "experts3_prefill down", .symbol = "_ZN19tf_experts3_prefill14prefill_kernelILi1ELi3ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i", .image = "experts3_prefill", .threads = 256, .dynamic = 47104, .opt_in = true }, .usage = .{ .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 128, .static = 0, .bound = 256 }, .{ .regs = 98, .static = 0, .bound = 256 }, .{ .regs = 98, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "experts3 tf_experts3_widen", .symbol = "tf_experts3_widen", .image = "experts3", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 0 }, .{ .regs = 36, .static = 0, .bound = 0 }, .{ .regs = 36, .static = 0, .bound = 0 }, .{ .regs = 32, .static = 0, .bound = 0 }, .{ .regs = 32, .static = 0, .bound = 0 } } },
    .{ .launch = .{ .name = "experts3 tf_experts3_planes", .symbol = "tf_experts3_planes", .image = "experts3", .threads = 256 }, .usage = .{ .{ .regs = 26, .static = 0, .bound = 0 }, .{ .regs = 28, .static = 0, .bound = 0 }, .{ .regs = 28, .static = 0, .bound = 0 }, .{ .regs = 36, .static = 0, .bound = 0 }, .{ .regs = 36, .static = 0, .bound = 0 } } },
} ++ joins.cuda_after;
/// The nvcc release `cuda`'s usage records come from: the compiler that builds the release fatbins.
pub const cuda_release: limits.Nvcc = .{ .major = 13, .minor = 0 };
/// One launch's usage under a later nvcc, by the record's name.
pub const Override = struct { name: []const u8, usage: [limits.sms.len]U };
/// A later nvcc's records: the launches it compiles differently from the release before it.
pub const CudaSet = struct { release: limits.Nvcc, usage: []const Override };
/// The later releases' sets, rising by release; a tree's images are checked against the newest at or below their own.
pub const cuda_sets = @import("bytehinge_cuda_records.zig").withCompilerSets(@import("registry_cuda_sets.zig").cuda_sets);
pub fn newer(x: limits.Nvcc, y: limits.Nvcc) bool {
    return x.major > y.major or (x.major == y.major and x.minor > y.minor);
}
fn overrideFor(name: []const u8, release: limits.Nvcc) ?[limits.sms.len]U {
    var usage: ?[limits.sms.len]U = null;
    for (cuda_sets) |s| {
        if (newer(s.release, release)) break;
        for (s.usage) |o| if (std.mem.eql(u8, o.name, name)) {
            usage = o.usage;
        };
    }
    return usage;
}
/// The release whose records a compiler's images are checked against: the newest set at or below it, else cuda's.
pub fn setFor(release: ?limits.Nvcc) limits.Nvcc {
    var at = cuda_release;
    const rel = release orelse return at;
    for (cuda_sets) |s| {
        if (newer(s.release, rel)) break;
        at = s.release;
    }
    return at;
}
/// A record's usage on every SM for images built by `release` (null: an image that names no compiler, cuda's).
pub fn usageFor(r: CudaRecord, release: ?limits.Nvcc) [limits.sms.len]U {
    if (@import("window_rows_records.zig").unmeasuredLater(r.launch.name, release)) return none;
    if (@import("exl3_prompt_pending.zig").owns(r.launch.name)) return none;
    if (release) |v| if (v.major == 13 and v.minor == 0) if (@import("measurements/main_130.zig").lookup(r.launch.name)) |u| return u;
    var u = r.usage;
    const rel = release orelse return u;
    if (r.later_pending and !newer(.{ .major = 13, .minor = 2 }, rel)) u = none;
    const versioned = overrideFor(r.launch.name, rel);
    if (for (u) |v| {
        if (v.regs > 0) break false;
    } else true) u = versioned orelse @import("pending_132.zig").lookup(r.launch.name, rel) orelse return u else if (versioned) |measured| u = measured;
    return u;
}

test "a later compiler receipt survives a missing intermediate pending record" {
    const record = for (all_cuda) |r| {
        if (std.mem.eql(u8, r.launch.name, "qwen4_gdn qwen4_gdn_chain")) break r;
    } else return error.MissingQwen4GdnRecord;
    const pending = usageFor(record, .{ .major = 13, .minor = 2 });
    try std.testing.expectEqual(@as(u32, 0), pending[3].regs);
    for ([_]limits.Nvcc{ .{ .major = 13, .minor = 3 }, .{ .major = 13, .minor = 4 } }) |version|
        try std.testing.expectEqual(@as(u32, 0), usageFor(record, version)[3].regs);
    const measured = usageFor(record, .{ .major = 13, .minor = 5 });
    try std.testing.expectEqual(@as(u32, 64), measured[3].regs);
    try std.testing.expectEqual(@as(u32, 2060), measured[3].static);
    try std.testing.expectEqual(@as(u32, 1024), measured[3].bound);
    const inherited = usageFor(record, .{ .major = 14, .minor = 0 });
    try std.testing.expectEqual(measured, inherited);
}
/// Restored Qwen launches, and Ripple's unmeasured ones, retain a pending entry wherever a compiler receipt is absent.
pub const cuda_pending = joins.cuda_pending ++ @import("qwen_prompt_stages2_records.zig").cuda;
/// Optional SM121 archive, separate from the default fatbins. test-dspark16-contract reads its cubin.
pub const dspark16 = @import("dspark16_records.zig");
/// Gate 5's planted CUDA controls: a launch past its __launch_bounds__, one needing more registers than a block has.
pub const cuda_controls = [_]CudaRecord{
    .{ .launch = .{ .name = "control: past its bounds", .symbol = "tf_ctl_bounded", .image = "contract_controls", .threads = 512 }, .usage = .{ .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "control: heavy at 1,024 threads", .symbol = "tf_ctl_heavy", .image = "contract_controls", .threads = 1024 }, .usage = .{ .{ .regs = 168, .static = 0, .bound = 0 }, .{ .regs = 166, .static = 0, .bound = 0 }, .{ .regs = 166, .static = 0, .bound = 0 }, .{ .regs = 166, .static = 0, .bound = 0 }, .{ .regs = 166, .static = 0, .bound = 0 } } },
};
/// Every CUDA record's problems on the five pinned SMs, printed; returns how many (a missing record is one).
pub fn checkCuda(a: std.mem.Allocator, list: []const CudaRecord, quiet: bool) !usize {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var n: usize = 0;
    for (list) |r| for (limits.sms, r.usage) |t, u| {
        const decision = targetDecision(r, t, u);
        if (decision != .applicable) {
            if (decision == .optional_shared_limit) try out.print(a, "N/A {s} on sm_{d}: optional shared-memory limit\n", .{ r.launch.name, t.sm });
            continue;
        }
        if (r.geometry_pending) {
            try out.print(a, "{s} on sm_{d}: exact launch geometry pending\n", .{ r.launch.name, t.sm });
            n += 1;
        } else if (u.regs == 0) {
            try out.print(a, "{s} on sm_{d}: no compiled usage recorded\n", .{ r.launch.name, t.sm });
            n += 1;
        } else n += try limits.cuda(r.launch, u, t, &out, a);
    };
    if (!quiet and out.items.len > 0) std.debug.print("{s}", .{out.items});
    return n;
}
/// Metal pipelines as the engine launches them; tg_memory is the most any chip reflects, m1 and m2 the compiled limits.
pub const metal = joins.metal_before ++ [_]M{
    .{ .name = "nemochonk wide read_norm nc_wide_read_norm_fast", .threads = 256, .tg_memory = 64, .reserved = 256 },
    .{ .name = "nemochonk wide write_read nc_wide_write_read_fast", .threads = 256, .tg_memory = 64, .reserved = 256 },
    .{ .name = "qwen3 heads q3_head_norm", .threads = 128, .tg_memory = 16, .offline = false },
    .{ .name = "contract masked values tf_masked_control", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "softmax tf_softmax_bf16", .threads = 1024, .tg_memory = 256, .m1 = 1024, .m2 = 1024 },
    .{ .name = "rms tf_rms_norm_bf16", .threads = 1024, .tg_memory = 144, .m1 = 1024, .m2 = 1024 },
    .{ .name = "top-k tf_bf16_topk", .threads = 256, .tg_memory = 80, .m1 = 768, .m2 = 768 },
    .{ .name = "top-k tf_bf16_topk_max", .threads = 256, .tg_memory = 80, .m1 = 1024, .m2 = 1024 },
    .{ .name = "top-k tf_bf16_topk_span", .threads = 256, .tg_memory = 80, .m1 = 704, .m2 = 704 },
    .{ .name = "top-k tf_bf16_topk_merge", .threads = 256, .tg_memory = 80, .m1 = 1024, .m2 = 1024 },
    .{ .name = "row projection q4 g64 tf_row_projection_q4_f32", .threads = 64, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "row projection q6 g32 tf_row_projection_q6_f32", .threads = 64, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "row projection q8 g64 tf_row_projection_q8_f32", .threads = 64, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "row projection q3 g32 tf_row_projection_q3_f32", .threads = 64, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "affine_mm q4 g64 tf_affine_row_sums", .threads = 64, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "affine_mm q4 g64 tf_affine_mm", .threads = 128, .tg_memory = 9728, .offline = false },
    .{ .name = "affine_mm q8 g32 tf_affine_mm", .threads = 128, .tg_memory = 10240, .offline = false },
    .{ .name = "simd_qmm tf_sq_mma_16_4_1", .threads = 512, .tg_memory = 16384, .m1 = 576, .m2 = 576, .adapts = true },
    .{ .name = "simd_qmm tf_sq_mma_16_2_2", .threads = 512, .tg_memory = 16384, .m1 = 448, .m2 = 448, .adapts = true },
    .{ .name = "simd_qmm tf_sq_mma_8_4_1", .threads = 256, .tg_memory = 8192, .m1 = 576, .m2 = 576, .adapts = true },
    .{ .name = "simd_qmm tf_sq_mma_8_4_2", .threads = 256, .tg_memory = 16384, .m1 = 576, .m2 = 576, .adapts = true },
    .{ .name = "simd_qmm_bits tf_sqw_mma_q3_16_4_1", .threads = 512, .tg_memory = 16384, .adapts = true, .m1 = 512, .m2 = 512 },
    .{ .name = "simd_qmm_bits tf_sqw_mma_q6_16_4_1", .threads = 512, .tg_memory = 16384, .adapts = true, .m1 = 512, .m2 = 512 },
    .{ .name = "simd_qmm_bits tf_sqw_mma_q8_16_4_1", .threads = 512, .tg_memory = 16384, .adapts = true, .m1 = 224, .m2 = 224 },
    .{ .name = "lane order q5 tf_lane_order_q5", .threads = 256, .tg_memory = 1280, .m1 = 1024, .m2 = 1024 },
    .{ .name = "lane order q6 tf_lane_order_q6", .threads = 256, .tg_memory = 1536, .m1 = 1024, .m2 = 1024 },
    .{ .name = "lane order q8 tf_lane_order_q8", .threads = 256, .tg_memory = 2048, .m1 = 1024, .m2 = 1024 },
    .{ .name = "lane projection q6 g32 sk1 tf_lane", .threads = 32, .tg_memory = 3072, .offline = false },
    .{ .name = "lane projection q6 g32 sk4 tf_lane", .threads = 128, .tg_memory = 10240, .offline = false },
    .{ .name = "lane projection q5 g64 reg sk1 tf_lane_reg", .threads = 32, .tg_memory = 0, .offline = false },
    .{ .name = "lane projection q5 g64 reg sk8 tf_lane_reg", .threads = 256, .tg_memory = 14336, .offline = false },
    .{ .name = "lane projection q5 g64 reg pair sk1 tf_lane_reg", .threads = 32, .tg_memory = 0, .offline = false },
    .{ .name = "lane projection q5 g64 reg pair sk8 tf_lane_reg", .threads = 256, .tg_memory = 28672, .offline = false },
    .{ .name = "lane projection q6 g64 reg sk1 tf_lane_reg", .threads = 32, .tg_memory = 0, .offline = false },
    .{ .name = "lane projection q6 g64 reg sk8 tf_lane_reg", .threads = 256, .tg_memory = 14336, .offline = false },
    .{ .name = "lane projection q6 g64 reg pair sk1 tf_lane_reg", .threads = 32, .tg_memory = 0, .offline = false },
    .{ .name = "lane projection q6 g64 reg pair sk8 tf_lane_reg", .threads = 256, .tg_memory = 28672, .offline = false },
    .{ .name = "lane projection q8 g64 reg sk1 tf_lane_reg", .threads = 32, .tg_memory = 0, .offline = false },
    .{ .name = "lane projection q8 g64 reg sk8 tf_lane_reg", .threads = 256, .tg_memory = 14336, .offline = false },
    .{ .name = "lane projection q8 g64 reg pair sk1 tf_lane_reg", .threads = 32, .tg_memory = 0, .offline = false },
    .{ .name = "lane projection q8 g64 reg pair sk8 tf_lane_reg", .threads = 256, .tg_memory = 28672, .offline = false },
    .{ .name = "tile_qmm q4 tf_tile_qmm_q4", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped q4 tf_tile_qmm_grouped_q4", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped glu q4 tf_tile_qmm_grouped_glu_q4", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm twin q4 tf_tile_qmv_q4", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 448, .m2 = 448 },
    .{ .name = "tile_qmm twin indexed q4 tf_tile_qmv_indexed_q4", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm twin glu q4 tf_tile_qmv_glu_q4", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm twin few q4 tf_tile_qmv_few_q4", .threads = 64, .tg_memory = 16, .dynamic = 10240, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm window rows q4 tf_tile_qmv_rows_q4", .threads = 64, .tg_memory = 4096, .m1 = 640, .m2 = 640 },
    .{ .name = "tile_qmm twin by expert q4 tf_tile_qmv_grouped_q4", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 512, .m2 = 512 },
    .{ .name = "tile_qmm twin by expert glu q4 tf_tile_qmv_grouped_glu_q4", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 512, .m2 = 512 },
    .{ .name = "tile_qmm q6 tf_tile_qmm_q6", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped q6 tf_tile_qmm_grouped_q6", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped glu q6 tf_tile_qmm_grouped_glu_q6", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm twin q6 tf_tile_qmv_q6", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 640, .m2 = 640 },
    .{ .name = "tile_qmm twin indexed q6 tf_tile_qmv_indexed_q6", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 640, .m2 = 640 },
    .{ .name = "tile_qmm twin glu q6 tf_tile_qmv_glu_q6", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 640, .m2 = 640 },
    .{ .name = "tile_qmm twin few q6 tf_tile_qmv_few_q6", .threads = 64, .tg_memory = 16, .dynamic = 10240, .m1 = 512, .m2 = 512 },
    .{ .name = "tile_qmm window rows q6 tf_tile_qmv_rows_q6", .threads = 64, .tg_memory = 4096, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm twin by expert q6 tf_tile_qmv_grouped_q6", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 448, .m2 = 448 },
    .{ .name = "tile_qmm twin by expert glu q6 tf_tile_qmv_grouped_glu_q6", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 384, .m2 = 384 },
    .{ .name = "tile_qmm q8 tf_tile_qmm_q8", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped q8 tf_tile_qmm_grouped_q8", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped glu q8 tf_tile_qmm_grouped_glu_q8", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm twin q8 tf_tile_qmv_q8", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 896, .m2 = 896 },
    .{ .name = "tile_qmm twin indexed q8 tf_tile_qmv_indexed_q8", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 896, .m2 = 896 },
    .{ .name = "tile_qmm twin glu q8 tf_tile_qmv_glu_q8", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 832, .m2 = 832 },
    .{ .name = "tile_qmm twin few q8 tf_tile_qmv_few_q8", .threads = 64, .tg_memory = 16, .dynamic = 10240, .m1 = 512, .m2 = 512 },
    .{ .name = "tile_qmm window rows q8 tf_tile_qmv_rows_q8", .threads = 64, .tg_memory = 4096, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm twin by expert q8 tf_tile_qmv_grouped_q8", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 448, .m2 = 448 },
    .{ .name = "tile_qmm twin by expert glu q8 tf_tile_qmv_grouped_glu_q8", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 384, .m2 = 384 },
    .{ .name = "tile_qmm work list tf_tile_qmm_work", .threads = 1, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "tile_qmm twin picks by expert tf_tile_qmv_group", .threads = 128, .tg_memory = 1024, .m1 = 1024, .m2 = 1024 },
    .{ .name = "tile_qmm group sums tf_tile_xsum", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "glm hc_expand_10 custom_kernel_tf_glm5_fused_hc_expand_cc77af98f2__4096_1_0_0_0_bfloat16_t_bfloat16_t_float_float_floatc_bfloat16_t_float_float", .threads = 1024, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "glm gather glm_gather_glu", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "glm gather glm_gather_down", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "glm gather glm_rows_bf16_nax", .threads = 256, .tg_memory = 5120, .m1 = 1024, .m2 = 1024, .offline = false },
    .{ .name = "h3 rows in h3_rows_in", .threads = 1024, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 modulated norm h3_norm", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 gated add h3_gate_add", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 pooled branch mix h3_gate_mix", .threads = 256, .tg_memory = 0, .m1 = 928, .m2 = 928 },
    .{ .name = "h3 SwiGLU h3_swiglu", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 final norm h3_final_norm", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 rows out h3_rows_out", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 head layout h3_heads", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 tile means h3_pool", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 tile scores h3_tile_scores", .threads = 256, .tg_memory = 0, .m1 = 928, .m2 = 928 },
    .{ .name = "h3 tile top-k h3_topk", .threads = 32, .tg_memory = 288, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 pooled branch h3_coarse", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 AdaLN tables h3_modulation", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 routed attention h3_attention", .threads = 256, .tg_memory = 25856, .offline = false },
    .{ .name = "h3 gemm whole custom_kernel_tf_gemm_nax_bf16_n_t_t_t_n_64_128_256_2_4_bfloat16_t_bfloat16_t_int32_t_bfloat16_t", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "h3 gemm ragged custom_kernel_tf_gemm_nax_bf16_n_t_n_t_n_64_128_256_2_4_bfloat16_t_bfloat16_t_int32_t_bfloat16_t", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "h3 product 32x64 h3_gemm_32x64", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "h3 product 32x64 ragged h3_gemm_32x64_ragged", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "h3 product swiglu h3_gemm_32x32_swiglu", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "h3 product swiglu ragged h3_gemm_32x32_swiglu_ragged", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "metal vision heads g4v_heads", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal vision heads s5v_heads", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal vision heads glmv_heads", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "qwen vision qwv_gemm_bf16_nt_00", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_bf16_nt_01", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_bf16_nt_10", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_bf16_nt_11", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nt_00", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nt_01", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nt_10", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nt_11", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nn_00", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nn_01", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nn_10", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nn_11", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_embed", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_layer_norm", .threads = 256, .tg_memory = 144, .reserved = 256 },
    .{ .name = "qwen vision qwv_qkv", .threads = 216, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_softmax", .threads = 256, .tg_memory = 144, .reserved = 256 },
    .{ .name = "qwen vision qwv_heads", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_bias_gelu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_residual", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_bias", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_mod_norm", .threads = 256, .tg_memory = 144, .reserved = 256 },
    .{ .name = "qwen image qi_text_norm", .threads = 256, .tg_memory = 144, .reserved = 256 },
    .{ .name = "qwen image qi_gelu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_qk", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_prefix", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_gate_add", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_swiglu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_attention_full_00", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_full_01", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_full_10", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_full_11", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_causal_00", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_causal_01", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_causal_10", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_causal_11", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen27 copy q27_take", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 dense d3_rows_r1", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 dense d3_rows_r8", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 dense d3_rmsnorm", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 dense d3_add_rmsnorm", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 dense d3_embed_backbone", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 dense d3_swiglu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 dense d3_moe_combine", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 dense d3_tower_mix", .threads = 256, .tg_memory = 8320, .reserved = 256 },
    .{ .name = "drama3 gdn d3_conv_silu", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 gdn d3_gdn", .threads = 128, .tg_memory = 1536, .reserved = 128 },
    .{ .name = "drama3 gdn d3_gated_norm", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 attn d3_qk_rope", .threads = 256, .tg_memory = 1152, .reserved = 256 },
    .{ .name = "drama3 attn d3_attn", .threads = 256, .tg_memory = 8256, .reserved = 256 },
    .{ .name = "drama3 moe d3_router", .threads = 256, .tg_memory = 256, .reserved = 256 },
    .{ .name = "drama3 moe d3_act_quant", .threads = 128, .tg_memory = 128, .reserved = 128 },
    .{ .name = "drama3 moe d3_plan", .threads = 1024, .tg_memory = 1024, .reserved = 1024 },
    .{ .name = "drama3 moe d3_expert_up", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 moe d3_expert_down", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 nvfp4 d3_nvfp4_up", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 nvfp4 d3_nvfp4_down", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 nvfp4 d3_router_compact", .threads = 256, .tg_memory = 256, .reserved = 256 },
    .{ .name = "drama3 nvfp4 d3_nvfp4_combine", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 guidance d3_cfg_mix", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 sample d3_argmax", .threads = 1024, .tg_memory = 256, .reserved = 1024 },
    .{ .name = "drama3 sample d3_sample_main", .threads = 256, .tg_memory = 3632, .reserved = 256 },
    .{ .name = "drama3 sample d3_sample_code", .threads = 256, .tg_memory = 3632, .reserved = 256 },
    .{ .name = "drama3 sample d3_finish_frame", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "drama3 sample d3_next_input", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "drama3 sample d3_copy_i32", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "drama3 codec c_gemm", .threads = 256, .tg_memory = 8192, .reserved = 256 },
    .{ .name = "drama3 codec c_vq_gather", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_vq_encode", .threads = 256, .tg_memory = 400, .reserved = 256 },
    .{ .name = "drama3 codec c_rmsnorm", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 codec c_layernorm", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 codec c_rope_kv", .threads = 512, .tg_memory = 0, .reserved = 512 },
    .{ .name = "drama3 codec c_attn", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_add_gamma", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_silu_mul", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_gelu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_bias", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_snake", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_dwconv7", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_copy", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "nemochonk gdp dec_fast nc_gdp_dec_fast", .threads = 512, .tg_memory = 6784, .reserved = 512 },
};
/// Gate 5's planted Metal controls: a launch past M1/M2's compiled limit (#708's class), 36 KiB of threadgroup memory.
pub const metal_controls = [_]M{
    .{ .name = "control: row projection q4 g64 at 1024 threads tf_row_projection_q4_f32", .threads = 1024, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "control: 36 KiB tf_ctl_big_tg", .threads = 256, .tg_memory = 36 * 1024 },
};
/// Every Metal launch's problems on every family we serve, printed; returns how many.
pub fn checkMetal(a: std.mem.Allocator, list: []const M, quiet: bool) !usize {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var n: usize = 0;
    for (list) |l| for (limits.apple) |f| {
        n += try limits.metal(l, f, &out, a);
    };
    if (!quiet and out.items.len > 0) std.debug.print("{s}", .{out.items});
    return n;
}
test "the registered launches fit every Apple family and every SM, and each planted control breaks one" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 0), try checkMetal(a, &metal, false));
    for (metal_controls) |l| try std.testing.expect(try checkMetal(a, &.{l}, true) > 0);
    try std.testing.expectEqual(@as(usize, 0), try checkCuda(a, &cuda, false));
    try std.testing.expectEqual(@as(usize, 0), try checkCuda(a, &dspark16.cuda, false));
    try std.testing.expectEqual(@as(usize, 1), try checkCuda(a, &.{dspark16.control}, true));
    for (cuda_controls) |r| try std.testing.expect(try checkCuda(a, &.{r}, true) > 0);
}
const paging = @import("paging_pending.zig");
/// The Metal collector keeps measured slots and the restored vision declarations.
pub const all_metal = joins.all_metal;
const learning = @import("registry_learning.zig");
pub const gradient_pending = learning.gradient_pending;
pub const qwen_learning_pending = learning.qwen_learning_pending;
pub const glm_pending = @import("glm_sampling_pending.zig");
pub const repetition_sampling = @import("repetition_sampling_records.zig");
pub const landed_cuda = joins.landed_cuda;
pub const all_cuda = joins.all_cuda;
pub const dsv41_pending = joins.dsv41_pending;
pub const sensenova_mhc = @import("sensenova_mhc_records.zig");
test {
    _ = sensenova_mhc;
    _ = learning;
    _ = repetition_sampling;
    _ = @import("qwen4_cuda_receipts_test.zig");
    _ = @import("moss_image_cuda_records.zig");
    _ = @import("sparse_attention_records.zig");
    _ = @import("glm_kv_pending.zig");
    _ = @import("glm_launch_records.zig");
    _ = @import("minimax_cuda_records.zig");
    _ = @import("glm_f32w_pending.zig");
    _ = @import("glm_l2pf_pending.zig");
    _ = @import("exl3_prompt_pending.zig");
    _ = @import("registry_pending_test.zig");
    _ = @import("window_rows_records.zig");
    _ = @import("flashnext_pages_pending.zig");
    _ = @import("flashnext_attn_lanes_pending.zig");
    _ = @import("qwen4_paged_attn_pending.zig");
    _ = @import("flashnext_loop_records.zig");
    _ = @import("glm_index_nan_pending.zig");
    _ = @import("nvfp4_fact128_pending.zig");
    _ = @import("tfq3_grouped_pending.zig");
}
test "unmeasured CUDA records cannot pass a compiled resource check" {
    for (cuda_pending) |r| {
        if (!std.meta.eql(none, r.usage)) continue;
        var expected: usize = 0;
        for (limits.sms, r.usage) |t, u| {
            if (targetDecision(r, t, u) == .applicable) expected += 1;
        }
        try std.testing.expect(expected > 0);
        try std.testing.expectEqual(expected, try checkCuda(std.testing.allocator, &.{r}, true));
    }
}

fn expectQvVisionTile(name: []const u8, usage: []const U) !void {
    const head_dim: u32 = if (std.mem.endsWith(u8, name, "64")) 64 else 72;
    const expected = 2 * 64 * head_dim * @sizeOf(u16);
    for (usage) |u| try std.testing.expectEqual(expected, u.static);
}

test "Qwen CUDA vision tiles halve shared storage without changing BF16 values" {
    for (cuda) |r| if (std.mem.startsWith(u8, r.launch.name, "qwen_vision tf_qv_attention"))
        try expectQvVisionTile(r.launch.name, &r.usage);
    for (cuda_sets) |set| for (set.usage) |o| if (std.mem.startsWith(u8, o.name, "qwen_vision tf_qv_attention"))
        try expectQvVisionTile(o.name, &o.usage);
    for (0..1 << 16) |bits| {
        const narrow: u16 = @intCast(bits);
        const wide: f32 = @bitCast(@as(u32, narrow) << 16);
        const stored: u16 = @truncate(@as(u32, @bitCast(wide)) >> 16);
        try std.testing.expectEqual(narrow, stored);
    }
}
