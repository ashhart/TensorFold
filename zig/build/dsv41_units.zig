const cuda_build = @import("cuda_kernels.zig");
pub const units = [_]cuda_build.Kernel{
    .{ .name = "dsv41_exl3_experts", .src = "exl3_block/exl3_experts", .min_sm = 80, .flags = &.{"-O3"} }, // tensorfold_exl3_experts_v1
    .{ .name = "dsv41_x3ld", .src = "exl3_block/x3ld", .min_sm = 80, .flags = &.{"-O3"} }, // tf_dsv41_x3ld_v1
    .{ .name = "dsv41_x3pf", .src = "exl3_block/x3pf", .min_sm = 80, .flags = &.{"-O3"} }, // tf_dsv41_x3pf_v1
    .{ .name = "dsv41_x3gm", .src = "exl3_block/x3gm", .min_sm = 80, .flags = &.{"-O3"} }, // tf_dsv41_x3gm_v1
    .{ .name = "dsv41_linear", .src = "exl3_block/linear", .min_sm = 80, .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // tensorfold_exl3_linear_v4
    .{ .name = "dsv41_x3seg", .src = "exl3_block/x3seg", .min_sm = 80, .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // tf_dsv41_x3seg_v3
    .{ .name = "dsv41_dense3", .src = "exl3_block/dense3", .min_sm = 80, .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // tf_dsv41_dense3_v1
    .{ .name = "dsv41_attn", .src = "deepseek_v41/attn_cuda", .min_sm = 90, .flags = &.{ "-O3", "--fmad=false" } }, // tf_dsv41_attn_cuda_v1
    .{ .name = "dsv41_topk", .src = "deepseek_v41/topk_cuda", .min_sm = 90, .flags = &.{ "-O3", "--fmad=false" } }, // tf_dsv41_attn_cuda_v1
    .{ .name = "dsv41_mhc", .src = "deepseek_v41/mhc_cuda", .min_sm = 80, .flags = &.{ "-O3", "--fmad=false" } }, // tf_dsv41_mhc_cuda_v1
    .{ .name = "dsv41_mhc_pf", .src = "deepseek_v41/mhc_pf", .min_sm = 80, .flags = &.{ "-O3", "--fmad=false" } }, // tf_dsv41_mhc_pf_v1
    .{ .name = "dsv41_router_gemv", .src = "deepseek_v41/router_gemv", .min_sm = 80, .flags = &.{"-O3"} }, // tf_dsv41_router_gemv_v2
    .{ .name = "dsv41_pfdense_k8", .src = "exl3_block/pfdense_k8", .min_sm = 80, .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // tf_dsv41_pfdense_v1
    .{ .name = "dsv41_pfdense_k10", .src = "exl3_block/pfdense_k10", .min_sm = 80, .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // tf_dsv41_pfdense_v1
    .{ .name = "dsv41_pfdense_k12", .src = "exl3_block/pfdense_k12", .min_sm = 80, .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // tf_dsv41_pfdense_v1
    .{ .name = "dsv41_pfdense_k16", .src = "exl3_block/pfdense_k16", .min_sm = 80, .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // tf_dsv41_pfdense_v1
    .{ .name = "dsv41_engram_gate", .src = "deepseek_v41/engram_gate", .min_sm = 80, .flags = &.{"-O3"} }, // tf_dsv41_engram_gate_v1
    .{ .name = "dsv41_l2pace", .src = "deepseek_v41/l2pace", .min_sm = 80, .flags = &.{"-O3"} }, // tf_dsv41_l2pace_v1
    .{ .name = "dsv41_l2pf", .src = "deepseek_v41/l2pf", .min_sm = 80, .flags = &.{"-O3"} }, // tf_dsv41_l2pf_v1
    .{ .name = "dsv41_x3gm_plan", .src = "exl3_block/x3gm_plan", .min_sm = 80, .flags = &.{"-O3"} }, // ours: x3gm.plan's torch ops
    .{ .name = "dsv41_topk_keys", .src = "deepseek_v41/topk_keys", .min_sm = 80, .flags = &.{"-O3"} }, // ours: pick.top's torch.topk
    .{ .name = "dsv41_pointwise", .src = "deepseek_v41/pointwise", .min_sm = 80, .flags = &.{ "-O3", "--fmad=false" } }, // ours: prefill MoE's torch pointwise ops
    .{ .name = "dsv41_kvsplit", .src = "deepseek_v41/kvsplit", .min_sm = 80, .flags = &.{"-O3"} }, // ours: split KV's exchange copies
    .{ .name = "dsv41_glue", .src = "deepseek_v41/glue", .min_sm = 80, .flags = &.{ "-O3", "--fmad=false" } }, // ours: the window's torch glue
    .{ .name = "dsv41_x3gm3", .src = "exl3_block/x3gm3", .min_sm = 80, .flags = &.{"-O3"} }, // ours: x3gm v3 (x3gm.cu's device code)
    .{ .name = "dsv41_pfglue", .src = "deepseek_v41/prefill_glue", .min_sm = 80, .flags = &.{ "-O3", "--fmad=false" } }, // ours: the prefill segment's torch glue
    .{ .name = "dsv41_router_glue", .src = "deepseek_v41/router_glue", .min_sm = 80, .flags = &.{"-O3"} }, // histogram group + upstream rotation
    .{ .name = "dsv41_kv_glue", .src = "deepseek_v41/kv_glue", .min_sm = 80, .flags = &.{"-O3"} }, // KV RMS in rounded FP64; store keeps Triton's FMA
    .{ .name = "dsv41_x3ld_epi", .src = "exl3_block/x3ld_epi", .min_sm = 80, .flags = &.{"-O3"} }, // ours: x3ld + the expert epilogues
    .{ .name = "dsv41_topk_b", .src = "deepseek_v41/topk_b", .min_sm = 90, .flags = &.{ "-O3", "--fmad=false" } }, // ours: topk_cuda.cu row-bounded
};

/// Optional images: the keyed sampler (TF_DSV41_SAMPLING) and two-tile linears (TF_DSV41_LIN2); empty, they refuse.
pub const optional = [_]cuda_build.Kernel{
    .{ .name = "dsv41_router_guard", .src = "deepseek_v41/router_guard", .min_sm = 80, .flags = &.{"-O3"} },
    .{ .name = "dsv41_sampling", .src = "deepseek_v41/sampling", .min_sm = 80, .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "dsv41_lin2", .src = "exl3_block/lin2", .min_sm = 90, .flags = &.{ "-O3", "--expt-relaxed-constexpr" } },
};

/// The release-format set (release_fp8 checkpoints): sm_121a's block-scaled mma only, IEEE glue arithmetic.
pub const release = [_]cuda_build.Kernel{
    .{ .name = "dsv41_rel", .src = "deepseek_v41/release_proj", .min_sm = 121, .arch_specific = true, .flags = &.{ "-O3", "--fmad=false", "--ftz=false" } }, // ours: FP8 and BF16 projections
    .{ .name = "dsv41_rel_ex", .src = "deepseek_v41/release_experts", .min_sm = 121, .arch_specific = true, .flags = &.{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true" } }, // ours: MXFP4 experts
    .{ .name = "dsv41_rel_glue", .src = "deepseek_v41/release_glue", .min_sm = 121, .arch_specific = true, .flags = &.{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true" } }, // ours: FP8 round trips
    .{ .name = "dsv41_sioq_cpt", .src = "deepseek_v41/dsv41_sioq_cpt", .min_sm = 121, .arch_specific = true, .flags = &.{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true" } }, // ours: SiOQ CPT-I8/FP8 + DynaMoE hot MXFP4 experts
};
