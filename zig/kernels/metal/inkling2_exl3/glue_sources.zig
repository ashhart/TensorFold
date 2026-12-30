//! Inkling 2 Mini glue kernel sources concatenated for one Metal library.
pub const glue = @embedFile("glue.metal") ++ "\n" ++ @embedFile("glue_fp8.metal");
pub const glue_norm = @embedFile("glue_norm.metal");
pub const glue_kv_conv = @embedFile("glue_kv_conv.metal");
pub const prefill_one_tg = @embedFile("prefill_one_tg.metal");
pub const router_prefill = @embedFile("router_prefill.metal");
pub const prefill_conv_res_fuse = @embedFile("prefill_conv_res_fuse.metal");
pub const decode_loop_w8 = @embedFile("decode_loop_w8.metal");
pub const decode_aux_w9 = @embedFile("decode_aux_w9.metal");
pub const decode_tree_post_w10 = @embedFile("decode_tree_post_w10.metal");
pub const decode_gnr_w10 = @embedFile("decode_gnr_w10.metal");
pub const decode_prep_w10 = @embedFile("decode_prep_w10.metal");
pub const fp8_matmul = @embedFile("fp8_matmul.metal");
pub const fp8_matmul_nax = @embedFile("../nax.h") ++ "\n" ++ @embedFile("../core/fp8_half_exact.h") ++ "\n" ++ @embedFile("../core/fp8_nax41.h") ++ "\n" ++ @embedFile("units.metal") ++ @embedFile("fp8_matmul_nax.metal") ++ "\n" ++ @embedFile("fp8_logits_nax.metal") ++ "\n" ++ @embedFile("fp8_fused_nax.metal") ++ "\n" ++ @embedFile("fp8_prefill_nax.metal") ++ "\n" ++ @embedFile("fp8_nax41.metal") ++ "\n" ++ @embedFile("fp8_logits_nax41.metal");
