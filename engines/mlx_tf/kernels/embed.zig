//! Embedded Metal shader sources so TensorFold mlx_tf is a completely self-contained binary / dylib.
const std = @import("std");
pub const qk = @embedFile("qk.metal") ++ @embedFile("moe_nax_swiglu.metal");
pub const qk_prefill = qk ++ @embedFile("qk_nosplit.metal") ++ @embedFile("qk_moe_batched.metal");
pub const qk_universal = @embedFile("qk_universal.metal");
pub const norm_ops = @embedFile("norm_ops.metal");
pub const gdn_ops = @embedFile("gdn_ops.metal") ++ @embedFile("gdn_step_rewind.metal");
pub const gdn_chunk_nax = @embedFile("gdn_chunk_nax.metal");
pub const attention = @embedFile("attention.metal") ++ @embedFile("attention_forked.metal") ++ @embedFile("attention_std128.metal") ++ @embedFile("attention_decode_prefill.metal") ++ @embedFile("attention_generic.metal") ++ @embedFile("attention_mla.metal");
pub const mlp_ops = @embedFile("mlp_ops.metal");
pub const sample = @embedFile("sample.metal");
pub const dflash = @embedFile("dflash.metal");
pub const mamba2 = @embedFile("mamba2.metal");
pub const moe = @embedFile("router_score.metal") ++ @embedFile("moe.metal") ++ @embedFile("moe_batched_swiglu.metal") ++ @embedFile("moe_swiglu_fast.metal");
pub const affine_any = @embedFile("affine_any.metal") ++ @embedFile("affine_fast.metal");
pub const turbo_gemv = @embedFile("affine_any.metal") ++ @embedFile("turbo_gemv.metal");
pub const nax_affine = @embedFile("nax_affine.metal");
pub const attn_nax_prefill = @embedFile("attn_nax_prefill.metal");
pub const tfq3 = @embedFile("tfq3.metal") ++ @embedFile("tfq3_split_prefill.metal");
pub const tfq3_encode = @embedFile("tfq3_encode.metal");
pub const tfq5 = @embedFile("tfq5.metal") ++ @embedFile("tfq5_gemm_moe.metal") ++ @embedFile("tfq5_moe_batched.metal");
/// Ergo's router workgroup arrays: one entry per expert, and one per pick; the config refuses an Ergo config wider.
pub const ergo_max_router_experts = 512;
pub const ergo_max_router_topk = 16;
pub const ergo = std.fmt.comptimePrint("#define ERGO_MAX_ROUTER_EXPERTS {d}\n#define ERGO_MAX_ROUTER_TOPK {d}\n", .{
    ergo_max_router_experts,
    ergo_max_router_topk,
}) ++ @embedFile("router_score.metal") ++ @embedFile("ergo.metal") ++ @embedFile("ergo_moe.metal");
pub const ergo_dspark = @embedFile("ergo_dspark.metal");
pub const vision = @embedFile("vision.metal");
pub const lbf11 = @embedFile("lbf11.metal");

pub const tfq3_split_prefill_contract = @import("tfq3_split_prefill_contract.zig");
