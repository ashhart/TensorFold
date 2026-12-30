// Muse Glimmer verbatim BF16 GQA-16 attention entry points (muse_glimmer/attention.hpp); gfx12 WMMA kernels.

#include "muse_glimmer/attention.hpp"
#include "muse_glimmer/attention_qk.hpp"

using namespace mg_attn;

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_prefill_bf16(PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefill<Exact>(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    decode_lr<Exact>(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_max_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    decode_max(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact>(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_attn_verify_bf16_8w(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact, 8>(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_max_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify_max<kVerifyWaves>(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_attn_verify_max_bf16_8w(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify_max<8>(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(32) void tf_mg_attn_prefix_max(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefix_max(a);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_merge(MergeArgs a) { merge<Exact>(a); }

extern "C" __global__ __launch_bounds__(32) void tf_mg_attn_merge128(MergeArgs a) { merge128<Exact>(a); }

extern "C" __global__ __launch_bounds__(256) void tf_mg_kv_write_bf16(KvWriteArgs a) { kv_write<Exact>(a); }

// Fused QK norm + RoPE + BF16 KV write inside decode/verify attention (distinct sequences per launch).
extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_bf16_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    decode_lr_qk<Exact>(a, qk);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_max_bf16_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    decode_max_qk(a, qk);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_bf16_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_qk<Exact>(a, qk);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_attn_verify_bf16_8w_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_qk<Exact, 8>(a, qk);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_max_bf16_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_max_qk<kVerifyWaves>(a, qk);
#else
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_attn_verify_max_bf16_8w_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_max_qk<8>(a, qk);
#else
    __builtin_trap();
#endif
}
