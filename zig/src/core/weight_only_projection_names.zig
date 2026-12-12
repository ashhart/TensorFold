//! Optional CUDA projection symbols in adapter index order.
pub const f16_tiles = [_][:0]const u8{
    "tf_qwen4_fast_f16_k512_m1", "tf_qwen4_fast_f16_k512_m2", "tf_qwen4_fast_f16_k512_m4", "tf_qwen4_fast_f16_k512_m8", "tf_qwen4_fast_f16_k512_m16",
    "tf_qwen4_fast_f16_k256_m1", "tf_qwen4_fast_f16_k256_m2", "tf_qwen4_fast_f16_k256_m4", "tf_qwen4_fast_f16_k256_m8", "tf_qwen4_fast_f16_k256_m16",
};
pub const wide = [_][:0]const u8{ "tf_qwen4_wide_permute", "tf_qwen4_wide_bf16_r32", "tf_qwen4_wide_f16_r32", "tf_qwen4_wide_bf16_r24", "tf_qwen4_wide_f16_r24" };
pub const wide4 = [_][:0]const u8{ "tf_qwen4_wide4_bf16_r16", "tf_qwen4_wide4_f16_r16", "tf_qwen4_wide4_bf16_r8", "tf_qwen4_wide4_f16_r8" };
pub const split = [_][:0]const u8{ "tf_qwen4_split_bf16_r16", "tf_qwen4_split_f16_r16", "tf_qwen4_split_finish" };
pub const pack = "tf_qwen4_pack_columns";
pub const all = f16_tiles ++ wide ++ wide4 ++ split ++ [_][:0]const u8{pack};
