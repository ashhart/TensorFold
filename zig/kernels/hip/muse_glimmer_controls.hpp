// Gate 3 planted controls for Muse Glimmer verbatim BF16 attention (included by contract_controls.hip).
#pragma once

#include "muse_glimmer/attention.hpp"
#include "muse_glimmer/attention_qk.hpp"

struct TfCtlMgKeepV : mg_attn::Exact {
    static constexpr bool keep_masked_v = true;
};
struct TfCtlMgDropTile : mg_attn::Exact {
    static constexpr bool drop_last_tile = true;
};
struct TfCtlMgMergeDrop : mg_attn::Exact {
    static constexpr bool merge_drop_last = true;
};
struct TfCtlMgPlainV : mg_attn::Exact {
    static constexpr bool kv_plain_v = true;
};

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 8))) void
tf_ctl_mg_prefill_keep_masked_v(mg_attn::PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::prefill<TfCtlMgKeepV>(a);
#else
    __builtin_trap();
#endif
}
extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 8))) void
tf_ctl_mg_prefill_drop_last_tile(mg_attn::PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::prefill<TfCtlMgDropTile>(a);
#else
    __builtin_trap();
#endif
}
extern "C" __global__ __launch_bounds__(128) void tf_ctl_mg_decode_keep_masked_v(mg_attn::DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::decode_lr<TfCtlMgKeepV>(a);
#else
    __builtin_trap();
#endif
}
extern "C" __global__ __launch_bounds__(128) void tf_ctl_mg_decode_drop_last_tile(mg_attn::DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::decode_lr<TfCtlMgDropTile>(a);
#else
    __builtin_trap();
#endif
}
extern "C" __global__ __launch_bounds__(512) void tf_ctl_mg_verify_keep_masked_v(mg_attn::DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::verify<TfCtlMgKeepV>(a);
#else
    __builtin_trap();
#endif
}
extern "C" __global__ __launch_bounds__(512) void tf_ctl_mg_verify_drop_last_tile(mg_attn::DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::verify<TfCtlMgDropTile>(a);
#else
    __builtin_trap();
#endif
}
extern "C" __global__ __launch_bounds__(512) void tf_ctl_mg_merge_drop_last(mg_attn::MergeArgs a) {
    mg_attn::merge<TfCtlMgMergeDrop>(a);
}
extern "C" __global__ __launch_bounds__(32) void tf_ctl_mg_merge128_drop_last(mg_attn::MergeArgs a) {
    mg_attn::merge128<TfCtlMgMergeDrop>(a);
}
extern "C" __global__ __launch_bounds__(256) void tf_ctl_mg_kv_write_plain_v(mg_attn::KvWriteArgs a) {
    mg_attn::kv_write<TfCtlMgPlainV>(a);
}
extern "C" __global__ __launch_bounds__(128) void tf_ctl_mg_decode_qk_keep_masked_v(mg_attn::DecodeArgs a,
                                                                                    mg_attn::QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::decode_lr_qk<TfCtlMgKeepV>(a, qk);
#else
    __builtin_trap();
#endif
}
extern "C" __global__ __launch_bounds__(128) void tf_ctl_mg_decode_qk_drop_last_tile(mg_attn::DecodeArgs a,
                                                                                     mg_attn::QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::decode_lr_qk<TfCtlMgDropTile>(a, qk);
#else
    __builtin_trap();
#endif
}
extern "C" __global__ __launch_bounds__(512) void tf_ctl_mg_verify_qk_drop_last_tile(mg_attn::DecodeArgs a,
                                                                                     mg_attn::QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::verify_qk<TfCtlMgDropTile>(a, qk);
#else
    __builtin_trap();
#endif
}
extern "C" __global__ __launch_bounds__(256) void tf_ctl_mg_verify_qk_8w_drop_last_tile(mg_attn::DecodeArgs a,
                                                                                        mg_attn::QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    mg_attn::verify_qk<TfCtlMgDropTile, 8>(a, qk);
#else
    __builtin_trap();
#endif
}
