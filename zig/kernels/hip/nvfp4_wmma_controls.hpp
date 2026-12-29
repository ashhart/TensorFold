#pragma once

// Planted controls for gfx12 NVFP4 W4A16 WMMA decode/verify and exact BF16 prompt products.

#define TF_NV4_NO_ENTRIES
#include "quant/nvfp4_wmma.hpp"
#include "muse_glimmer/nvfp4_prefill.hpp"

// Gate 4: the NVFP4 W4A16 16-row tile adding each 16-deep step in BF16, while its spec declares fp32 sums.
struct TfCtlNv4Bf16Step : tf::rocm::Nv4Exact {
#if TF_DEVICE_WMMA_GFX12
    __device__ static tf::rocm::nv4_f32x8 mma(tf::rocm::nv4_bf16x8 a, tf::rocm::nv4_bf16x8 b, tf::rocm::nv4_f32x8 c) {
        tf::rocm::nv4_bf16x8 s;
        for (int e = 0; e < 8; ++e) s[e] = static_cast<__bf16>(c[e]);
        s = __builtin_amdgcn_wmma_bf16_16x16x16_bf16_w32_gfx12(a, b, s);
        tf::rocm::nv4_f32x8 d;
        for (int e = 0; e < 8; ++e) d[e] = static_cast<float>(s[e]);
        return d;
    }
    __device__ static tf::rocm::nv4_f32x8 fold(tf::rocm::nv4_f32x8 acc, tf::rocm::nv4_f32x8 q, float scale) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = tf::rocm::nv4_bf16_round(fmaf(q[e], scale, tf::rocm::nv4_bf16_round(acc[e])));
        return acc;
    }
#endif
};

// Gate 3: each step's K halves (lanes 16-31's, then 0-15's) as two fp32 WMMAs, so a one-row launch's bits differ.
struct TfCtlNv4HalvesStep : tf::rocm::Nv4Exact {
#if TF_DEVICE_WMMA_GFX12
    __device__ static tf::rocm::nv4_f32x8 mma(tf::rocm::nv4_bf16x8 a, tf::rocm::nv4_bf16x8 b, tf::rocm::nv4_f32x8 c) {
        const tf::rocm::nv4_bf16x8 zero = {};
        const bool high = (threadIdx.x & 31) >= 16;
        c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(high ? a : zero, b, c);
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(high ? zero : a, b, c);
    }
#endif
};

// Gate 3 against separate BF16 projections + tf_silu_mul: SwiGLU without intermediate BF16 rounding points.
struct TfCtlNv4SwigluUnrounded : tf::rocm::Nv4Exact {
    static constexpr bool round_swiglu = false;
};

// Gate 3 against scalar tf_nvfp4_gemm: pre-scaling e2m1 levels before WMMA instead of post-group fmaf(q, scale, acc).
struct TfCtlNv4Prescaled : tf::rocm::Nv4Exact {
    static constexpr bool post_scale = false;
    __device__ static tf::rocm::nv4_bf16x8 dequant(unsigned w, float scale) {
        const tf::rocm::nv4_bf16x8 u = tf::rocm::nv4_dequant_unscaled(w);
        tf::rocm::nv4_bf16x8 r;
#pragma unroll
        for (int e = 0; e < 8; ++e) r[e] = static_cast<__bf16>(static_cast<float>(u[e]) * scale);
        return r;
    }
};

extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_ctl_nv4_bf16_sum(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<1, 1, 1, tf::rocm::kNv4LdsWaves, TfCtlNv4Bf16Step>(a);
}

extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_ctl_nv4_halves(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<1, 1, 1, tf::rocm::kNv4LdsWaves, TfCtlNv4HalvesStep>(a);
}

extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_ctl_nv4_swiglu_unrounded(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<1, 1, 1, tf::rocm::kNv4LdsWaves, TfCtlNv4SwigluUnrounded>(a);
}

extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4LdsWaves * 32) tf_ctl_nv4_prescaled(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_lds<1, 1, 1, tf::rocm::kNv4LdsWaves, TfCtlNv4Prescaled>(a);
}

// Gate 4: the 128-row wide NVFP4 W4A16 kernel with the same BF16 step.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_nv4_wide_bf16_sum(tf::rocm::Nv4Wmma a) {
    tf::rocm::nv4_wmma_dtvb<2, false, TfCtlNv4Bf16Step>(a);
}

// Exact BF16 NVFP4 prompt products (muse_glimmer/nvfp4_prefill.hpp), each with one fault of the served tile.
namespace mg_pre_ctl {
struct Unordered : mg_pre::Exact {
    static constexpr bool ordered = false;
};
struct ShortTail : mg_pre::Exact {
    static constexpr bool full_tail = false;
};
struct Bf16Sums : mg_pre::Exact {
    static constexpr bool fp32_sums = false;
};
struct DropNan : mg_pre::Exact {
    static constexpr bool keep_nan = false;
};
struct Unrounded : mg_pre::Exact {
    static constexpr bool round_gu = false;
};
}  // namespace mg_pre_ctl

#if TF_DEVICE_WMMA_GFX12
#define TF_CTL_MG_PRE(name, PAIR, Fault, W) \
    extern "C" __global__ __launch_bounds__(32 * W) void name(mg_pre::Args a) { mg_pre::gemm<PAIR, Fault, W>(a); }
#else
#define TF_CTL_MG_PRE(name, PAIR, Fault, W) \
    extern "C" __global__ __launch_bounds__(32 * W) void name(mg_pre::Args) {}
#endif

// Gate 3: the K loop without its LDS barriers, so a wave reads a step another wave has not staged.
TF_CTL_MG_PRE(tf_ctl_mg_pre_unordered, false, mg_pre_ctl::Unordered, 8)
// Gate 3: the last K step left out.
TF_CTL_MG_PRE(tf_ctl_mg_pre_short_tail, false, mg_pre_ctl::ShortTail, 8)
TF_CTL_MG_PRE(tf_ctl_mg_pre_swiglu_short_tail, true, mg_pre_ctl::ShortTail, 8)
TF_CTL_MG_PRE(tf_ctl_mg_pre_tall_short_tail, false, mg_pre_ctl::ShortTail, 16)
TF_CTL_MG_PRE(tf_ctl_mg_pre_tall_swiglu_short_tail, true, mg_pre_ctl::ShortTail, 16)
// Gate 4: the accumulators rounded to bf16 after every K step.
TF_CTL_MG_PRE(tf_ctl_mg_pre_bf16_sums, false, mg_pre_ctl::Bf16Sums, 8)
// Gate 1: a NaN product stored as 0.
TF_CTL_MG_PRE(tf_ctl_mg_pre_drop_nan, false, mg_pre_ctl::DropNan, 8)
// Gate 3 against gemm_bf16 then tf_silu_mul: silu on the unrounded gate product.
TF_CTL_MG_PRE(tf_ctl_mg_pre_swiglu_unrounded, true, mg_pre_ctl::Unrounded, 8)
#undef TF_CTL_MG_PRE
