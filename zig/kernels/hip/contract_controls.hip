// The kernel contract's planted controls on HIP: each breaks one gate on purpose, and that gate must go red.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "attention/prefill.hpp"
#include "quant/dense_tiles.hpp"
#include "quant/mlx_tiles.hpp"
#include "tiles/wmma12_gemm_k32_ref.hpp"
#include "quant/act.hpp"
#include "quant/mlx_decoder.hpp"
#include "quant/tfq6_moe_impl.hpp"
#include "tiles/wmma12_affine.hpp"

__device__ __forceinline__ float tf_ctl_x(const uint16_t* x, int64_t i) {
    return __uint_as_float(static_cast<uint32_t>(x[i]) << 16);
}

#include "columns_controls.hpp"
#include "idx_scores_controls.hpp"

// Gate 1: a row's maximum by fmaxf, which drops a NaN input, so a row holding NaN reads as its largest number.
extern "C" __global__ void tf_ctl_fmax_max(const uint16_t* X, int K, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    float m = -INFINITY;
    for (int i = lane; i < K; i += 32) m = fmaxf(m, tf_ctl_x(X, static_cast<int64_t>(row) * K + i));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
    if (lane == 0) Y[row] = m;
}

// Gate 2: row sums by an atomicAdd an input from threads all over the grid, so the order varies run to run.
extern "C" __global__ void tf_ctl_atomic_sum(const uint16_t* X, int K, float* Y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (i < K) atomicAdd(Y + row, tf_ctl_x(X, static_cast<int64_t>(row) * K + i));
}

// A wave's sum of every 32nd input of a row up to `end`, in lane order.
__device__ __forceinline__ float tf_ctl_rowsum(const uint16_t* X, int K, int row, int end, int lane) {
    float s = 0.0f;
    for (int i = lane; i < end; i += 32) s += tf_ctl_x(X, static_cast<int64_t>(row) * K + i);
    return s;
}

__device__ __forceinline__ float tf_ctl_wave(float s) {
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
    return s;
}

// Gate 2 too: a row sum that writes the sum back into its own input, which its spec says it never does.
extern "C" __global__ void tf_ctl_scribble_sum(uint16_t* X, int K, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const float s = tf_ctl_wave(tf_ctl_rowsum(X, K, row, K, lane));
    if (lane == 0) {
        Y[row] = s;
        X[static_cast<int64_t>(row) * K] = static_cast<uint16_t>(__float_as_uint(s) >> 16);
    }
}

// Gate 3: a row sum whose partial tail loses its last input: right whenever K is a whole number of 32s.
extern "C" __global__ void tf_ctl_tail_sum(const uint16_t* X, int K, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x, whole = K / 32 * 32;
    float s = tf_ctl_rowsum(X, K, row, whole, lane);
    if (lane < K - whole - 1) s += tf_ctl_x(X, static_cast<int64_t>(row) * K + whole + lane);
    s = tf_ctl_wave(s);
    if (lane == 0) Y[row] = s;
}

// Gate 4: a dot product summed in half, while its spec declares fp32 sums.
extern "C" __global__ void tf_ctl_half_dot(const uint16_t* X, int K, float* Y, const uint16_t* W) {
    const int row = blockIdx.x, lane = threadIdx.x;
    __half s = __float2half(0.0f);
    for (int i = lane; i < K; i += 32)
        s = __hadd(s, __float2half(tf_ctl_x(X, static_cast<int64_t>(row) * K + i) * tf_ctl_x(W, i)));
    for (int o = 16; o > 0; o >>= 1) s = __hadd(s, __float2half(__shfl_xor(__half2float(s), o, 32)));
    if (lane == 0) Y[row] = __half2float(s);
}

// Gate 5: bounded to 256 threads a workgroup, which the registry says its launcher gives 512.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_bounded(const float* X, float* Y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Y[i] = X[i] * 2.0f;
}

// Gate 5 too: 40 KiB of static LDS, which the registry says its launcher adds 32 KiB of dynamic LDS to.
extern "C" __global__ void tf_ctl_big_lds(const float* X, float* Y) {
    __shared__ float fixed[10240];
    extern __shared__ float more[];
    const int t = threadIdx.x;
    for (int i = t; i < 10240; i += blockDim.x) fixed[i] = X[i];
    for (int i = t; i < 8192; i += blockDim.x) more[i] = X[i] * 3.0f;
    __syncthreads();
    Y[t] = fixed[(t * 37) % 10240] + more[(t * 11) % 8192];
}

// Not a control: tf_embed_dense's fp32 gather as it was before its table kind, the baseline its fp32 rows must equal.
__device__ __forceinline__ uint16_t tf_base_bf16(float f) {
    if (f != f) return 0x7fc0;
    uint32_t u = __float_as_uint(f);
    return static_cast<uint16_t>((u + ((u >> 16) & 1u) + 0x7fffu) >> 16);
}

extern "C" __global__ void tf_base_embed_dense(const float* table, const int* ids, int n, int k, void* out, int out_kind) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(n) * k) return;
    int r = static_cast<int>(i / k), c = static_cast<int>(i % k);
    float v = table[static_cast<long long>(ids[r]) * k + c];
    if (out_kind == 0) static_cast<float*>(out)[i] = v;
    else if (out_kind == 1) static_cast<__half*>(out)[i] = __float2half_rn(v);
    else static_cast<uint16_t*>(out)[i] = tf_base_bf16(v);
}

// Gate 4: the WMMA dense tile adding each 16-deep step in BF16 (v_wmma_bf16), while its spec declares fp32 sums.
struct TfCtlBf16Step {
#if TF_DEVICE_WMMA_GFX12
    __device__ static tf::rocm::f32x8 mma(tf::rocm::bf16x8 a, tf::rocm::bf16x8 b, tf::rocm::f32x8 c) {
        tf::rocm::bf16x8 s;
        for (int e = 0; e < 8; ++e) s[e] = static_cast<__bf16>(c[e]);
        s = __builtin_amdgcn_wmma_bf16_16x16x16_bf16_w32_gfx12(a, b, s);
        tf::rocm::f32x8 d;
        for (int e = 0; e < 8; ++e) d[e] = static_cast<float>(s[e]);
        return d;
    }
#endif
};

extern "C" __global__ void __launch_bounds__(tf::rocm::W12Small::Threads) tf_ctl_wmma12_bf16_sum(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma12_gemm_tile<W12Small, IdentityAct<DotBF16>, GemmOut<DotBF16>, TfCtlBf16Step>(a);
}

__device__ __forceinline__ uint16_t tf_ctl_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return f != f ? 0x7fc0 : static_cast<uint16_t>((u + ((u >> 16) & 1u) + 0x7fffu) >> 16);
}

__device__ __forceinline__ float tf_ctl_r16(float f) { return __uint_as_float(static_cast<uint32_t>(tf_ctl_bf16(f)) << 16); }

// Gate 4: tf_js_layer_norm with both sums rounded to bf16 at every add, while its spec declares fp32 sums.
extern "C" __global__ void tf_ctl_js_norm_bf16(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* y,
                                               int dim, float eps) {
    if (threadIdx.x != 0) return;
    const int64_t at = static_cast<int64_t>(blockIdx.x) * dim;
    float s = 0.0f;
    for (int i = 0; i < dim; ++i) s = tf_ctl_r16(s + tf_ctl_x(x, at + i));
    const float mean = s / static_cast<float>(dim);
    float q = 0.0f;
    for (int i = 0; i < dim; ++i) q = tf_ctl_r16(q + (tf_ctl_x(x, at + i) - mean) * (tf_ctl_x(x, at + i) - mean));
    const float inv = 1.0f / sqrtf(q / static_cast<float>(dim) + eps);
    for (int i = 0; i < dim; ++i) y[at + i] = tf_ctl_bf16((tf_ctl_x(x, at + i) - mean) * inv * tf_ctl_x(w, i) + tf_ctl_x(b, i));
}

// Gate 1: tf_js_softmax_rows that skips non-finite scores as masked, so a row holding NaN or infinity stays finite.
extern "C" __global__ void tf_ctl_js_softmax_safe(float* s, int cols) {
    if (threadIdx.x != 0) return;
    float* row = s + static_cast<int64_t>(blockIdx.x) * cols;
    float m = -INFINITY;
    for (int i = 0; i < cols; ++i) if (isfinite(row[i])) m = fmaxf(m, row[i]);
    float t = 0.0f;
    for (int i = 0; i < cols; ++i) t += isfinite(row[i]) ? expf(row[i] - m) : 0.0f;
    for (int i = 0; i < cols; ++i) row[i] = isfinite(row[i]) ? expf(row[i] - m) / t : 0.0f;
}

// Gate 3: tf_js_combine without its three intermediate roundings, so its logits miss the head's BF16 points.
extern "C" __global__ void tf_ctl_js_combine_unrounded(const float* prior, const float* cosine, const uint16_t* res, int n,
                                                       float joint_scale, float gate, uint16_t* logits) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    logits[j] = tf_ctl_bf16(prior[j] + gate * (joint_scale * cosine[j] + tf_ctl_x(res, j)));
}

// Gate 1: the prompt tile with neither mask nor edge pass, so 0 x inf at a key past a row's edge gives NaN in that row.
extern "C" __global__ void __launch_bounds__(256, 1)
tf_ctl_fa_wide_unmasked_f16(const float* q, const __half* k, const __half* v, float* out, int qlen, int span, int heads,
                            int kv_heads, int d, float scale, int q_pos0, long long k_sb, long long k_sh, long long k_ss,
                            long long v_sb, long long v_sh, long long v_ss) {
    fa_dot2<__half, false, true, false, false>(q, k, v, out, qlen, span, heads, kv_heads, d, scale, q_pos0, k_sb, k_sh,
                                               k_ss, v_sb, v_sh, v_ss, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(256, 1)
tf_ctl_fa_wide_unmasked_bf16(const float* q, const hip_bfloat16* k, const hip_bfloat16* v, float* out, int qlen,
                             int span, int heads, int kv_heads, int d, float scale, int q_pos0, long long k_sb,
                             long long k_sh, long long k_ss, long long v_sb, long long v_sh, long long v_ss) {
    fa_dot2<hip_bfloat16, false, true, false, false>(q, k, v, out, qlen, span, heads, kv_heads, d, scale, q_pos0, k_sb,
                                                     k_sh, k_ss, v_sb, v_sh, v_ss, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(256, 1)
tf_ctl_fa_paged_unmasked_f16(const float* q, const __half* k, const __half* v, float* out, int qlen, int span,
                             int heads, int kv_heads, int d, float scale, int q_pos0, const unsigned* table, int count) {
    fa_dot2<__half, true, true, false, false>(q, k, v, out, qlen, span, heads, kv_heads, d, scale, q_pos0, 0, 0, 0, 0,
                                              0, 0, table, count);
}

extern "C" __global__ void __launch_bounds__(256, 1)
tf_ctl_fa_paged_unmasked_bf16(const float* q, const hip_bfloat16* k, const hip_bfloat16* v, float* out, int qlen,
                              int span, int heads, int kv_heads, int d, float scale, int q_pos0, const unsigned* table,
                              int count) {
    fa_dot2<hip_bfloat16, true, true, false, false>(q, k, v, out, qlen, span, heads, kv_heads, d, scale, q_pos0, 0, 0,
                                                    0, 0, 0, 0, table, count);
}

// Gate 3: the routed item tile's few-row passes stop after a wave's first, leaving the block's other columns unwritten.
struct TfCtlItemFewOnePass {
    using Dot = tf::rocm::DotBF16;
    using Epi = tf::rocm::GemmOut<tf::rocm::DotBF16>;
    static constexpr bool every_pass = false;
};

extern "C" __global__ void __launch_bounds__(256) tf_ctl_item_few_one_pass(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma_item_tile<MlxDecoder<4>, BF16Act, WmmaBF16, GemmOut<WmmaBF16>, 4, TfCtlItemFewOnePass>(a);
}

// Gate 3: the big block loading its operands without the stores' swizzle, and without its K loop's barriers.
struct TfCtlUnswizzled {
    static constexpr bool swizzled_loads = false, ordered = true;
};
struct TfCtlUnordered {
    static constexpr bool swizzled_loads = true, ordered = false;
};

extern "C" __global__ void __launch_bounds__(tf::rocm::W12Big::Threads) tf_ctl_wmma12_unswizzled(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma12_gemm_tile<W12Big, IdentityAct<DotBF16>, GemmOut<DotBF16>, W12Step, TfCtlUnswizzled>(a);
}

extern "C" __global__ void __launch_bounds__(tf::rocm::W12Big::Threads) tf_ctl_wmma12_unordered(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma12_gemm_tile<W12Big, IdentityAct<DotBF16>, GemmOut<DotBF16>, W12Step, TfCtlUnordered>(a);
}

// The gfx12 affine tile without its K loop's barriers, and folding each row's bias with the next row's sum of x.
struct TfCtlStaleSums {
    static constexpr bool swizzled_loads = true, ordered = true, stale_sums = true;
};

extern "C" __global__ void __launch_bounds__(tf::rocm::W12Affine::Threads)
tf_ctl_affine12_unordered(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma12_affine_tile<W12Affine, MlxDecoder<4>, BF16Act, GemmOut<DotBF16>, W12Step, TfCtlUnordered>(a);
}

extern "C" __global__ void __launch_bounds__(tf::rocm::W12Affine::Threads)
tf_ctl_affine12_stale_sums(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma12_affine_tile<W12Affine, MlxDecoder<4>, BF16Act, GemmOut<DotBF16>, W12Step, TfCtlStaleSums>(a);
}

// The same two faults on the K-parallel few-row block: its round's fold without barriers, and stale sums of x.
extern "C" __global__ void __launch_bounds__(tf::rocm::W12AffineKp::Threads)
tf_ctl_affine12kp_unordered(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma12_affine_kp_tile<W12AffineKp, MlxDecoder<4>, BF16Act, GemmOut<DotBF16>, W12Step, TfCtlUnordered>(a);
}

extern "C" __global__ void __launch_bounds__(tf::rocm::W12AffineKp::Threads)
tf_ctl_affine12kp_stale_sums(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma12_affine_kp_tile<W12AffineKp, MlxDecoder<4>, BF16Act, GemmOut<DotBF16>, W12Step, TfCtlStaleSums>(a);
}

// Gate 3: the fused silu product applying silu to the fp32 gate sum, not to the BF16 sum the plain product stores.
struct TfCtlSiluUnrounded {
    static constexpr bool pairs = true;
    template <class Args>
    __device__ static void store_pair(const Args& a, int row, int f, float g, float u) {
        using namespace tf::rocm;
        using Out = SiluPairOut<DotBF16>;
        const float s = Out::widen(narrow<DotBF16>(g / (1.0f + expf(-g))));
        const float ub = Out::widen(narrow<DotBF16>(u));
        static_cast<DotBF16::elem*>(static_cast<void*>(a.out16))[out_row(a, row) * (a.n / 2) + f] = narrow<DotBF16>(s * ub);
    }
};

extern "C" __global__ void __launch_bounds__(tf::rocm::W12Pair::Threads) tf_ctl_silu_unrounded(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma12_gemm_tile<W12Pair, IdentityAct<DotBF16>, TfCtlSiluUnrounded>(a);
}

// Not a control: the WMMA big block as served before #2264, the byte baseline the faster block replaces (gate 3).
extern "C" __global__ void __launch_bounds__(256) tf_ref_wmma12_k32(tf::rocm::Affine a) {
    using namespace tf::rocm;
    wmma12_k32_ref_tile<IdentityAct<DotBF16>, GemmOut<DotBF16>>(a);
}

// Gate 3: the plain item-rows stream tile over items one row short, so each item's last row is never summed or stored.
struct TfCtlShortItems : tf::rocm::MlxDecoder<4> {
    __device__ static bool take_item(tf::rocm::Affine& a, int z) {
        if (!tf::rocm::take_item(a, z)) return false;
        a.m -= a.m > 1 ? 1 : 0;
        return true;
    }
};

#if TF_DOT2_BF16
using TfCtlDot = tf::rocm::DotBF16;
#else
using TfCtlDot = tf::rocm::DotF16;
#endif

template <int CB>
__device__ void tf_ctl_items(tf::rocm::Affine& a, const tf::rocm::StreamSides& s, int lpc_log2, int gshift) {
    using namespace tf::rocm;
    stream_tile<TfCtlShortItems, IdentityAct<TfCtlDot>, TfCtlDot, StreamRound<TfCtlDot>, 4, CB>(a, s, lpc_log2, gshift);
}

#define TF_CTL_ITEMS_PLAIN(CB)                                                                                        \
    extern "C" __global__ void __launch_bounds__(128)                                                                 \
        tf_ctl_items_short_plain_##CB(tf::rocm::Affine a, tf::rocm::StreamSides s, int lpc_log2, int gshift) {        \
        tf_ctl_items<CB>(a, s, lpc_log2, gshift);                                                                     \
    }
TF_CTL_ITEMS_PLAIN(2)
TF_CTL_ITEMS_PLAIN(4)

// Gate 3: TFQ6 A16 and A8 MoE calibration controls: omit S_u on gate+up, or omit S_v on down.
extern "C" __global__ __launch_bounds__(256) void tf_ctl_tfq6_moe_gu_a16_omit_su(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1,
    uint32_t flags) {
    tf::rocm::tfq6_moe_gu_impl<false, true>(words, scales, su_sv, metas, x, items, members, act_out, dims, inter,
                                            experts, x_div, x_stride, act_mode, param0, param1, flags);
}

extern "C" __global__ __launch_bounds__(256) void tf_ctl_tfq6_moe_down_a16_omit_sv(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t flags) {
    tf::rocm::tfq6_moe_down_impl<false, true>(words, scales, su_sv, metas, act_in, items, members, y_out, dims, inter,
                                              experts, flags);
}

extern "C" __global__ __launch_bounds__(256) void tf_ctl_tfq6_moe_gu_omit_su(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1,
    uint32_t flags) {
    tf::rocm::tfq6_moe_gu_impl<true, true>(words, scales, su_sv, metas, x, items, members, act_out, dims, inter, experts,
                                           x_div, x_stride, act_mode, param0, param1, flags);
}

extern "C" __global__ __launch_bounds__(256) void tf_ctl_tfq6_moe_down_omit_sv(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t flags) {
    tf::rocm::tfq6_moe_down_impl<true, true>(words, scales, su_sv, metas, act_in, items, members, y_out, dims, inter,
                                             experts, flags);
}

// Gate 3: the BM8 A8 strips with the same omissions, held to main's kernel so its byte oracle must go red.
extern "C" __global__ __launch_bounds__(256, 2) void tf_ctl_tfq6_moe_gu_a8_bm8_omit_su(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ act_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t x_div, uint32_t x_stride, uint32_t act_mode, float param0, float param1,
    uint32_t flags) {
    tf::rocm::tfq6_moe_gu_impl<true, true, 8u>(words, scales, su_sv, metas, x, items, members, act_out, dims, inter,
                                               experts, x_div, x_stride, act_mode, param0, param1, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_ctl_tfq6_moe_down_a8_bm8_omit_sv(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv,
    const tf::rocm::Tfq6ExpertMeta* __restrict__ metas, const void* __restrict__ act_in,
    const int32_t* __restrict__ items, const int32_t* __restrict__ members, void* __restrict__ y_out, uint32_t dims,
    uint32_t inter, uint32_t experts, uint32_t flags) {
    tf::rocm::tfq6_moe_down_impl<true, true, 8u>(words, scales, su_sv, metas, act_in, items, members, y_out, dims,
                                                 inter, experts, flags);
}

// Gate 3: wave32 BF16 decode folding every 64 K elements instead of every 128-element group (breaks replaces bytes).
extern "C" __global__ void __launch_bounds__(32) tf_ctl_dense_dec1_fold64(tf::rocm::Affine a) {
    tf::rocm::dense_decode_wave_impl<tf::rocm::DotBF16, 1, true>(a);
}

#include "nvfp4_wmma_controls.hpp"
#include "muse_glimmer_controls.hpp"
