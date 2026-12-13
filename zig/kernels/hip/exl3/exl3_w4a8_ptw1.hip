// EXL3 W4A8 INT8 WMMA 256x128 prefill kernels (dense, group, hc) on gfx1201; _pre reads B from prepack_k*.

#include "exl3/exl3_f16_wide.hpp"

namespace {

using namespace tf::exl3;

// The ptw1 trellis core, or with PRE the 4x4 prepacked-B core; both hand the epilogue identical int32 sums.
template <int K2, bool NT, bool PRE, typename Epi>
__device__ __forceinline__ void ptw1_core(const int8_t* xq, const float* x_scale, const float* x_sum, const uint32_t* t,
                                          long long stride_k, const __half* svh, int row0, int cnt, int nb, int K,
                                          Epi&& epi) {
    if constexpr (PRE) w4a8_i8core_256x128(xq, x_scale, x_sum, t, stride_k, svh, row0, cnt, nb, K, epi);
    else w4a8_256x128_fast_core<K2, NT>(xq, x_scale, x_sum, t, stride_k, svh, row0, cnt, nb, K, epi);
}

template <int K2, bool NT, bool PRE = false>
__device__ __forceinline__ void dense_tile_fast(const Exl3W4A8DenseMat& mat, int block_row0, int rows_end, int nb, int K) {
    const int cnt = min(kPtwBM, rows_end - block_row0);
    if (cnt <= 0) return;
    const uint32_t* t_base = mat.T + static_cast<long long>(nb) * mat.stride_nb;
    ptw1_core<K2, NT, PRE>(
        mat.xq, mat.x_scale, mat.x_sum, t_base, mat.stride_k, mat.svh, block_row0, cnt, nb, K,
        [&](const auto& dot, auto& e, const float (&sv)[4], int r0, int c, int cb, int wv, int ln) {
            ptw1_run_epilogue(dot, e, sv, r0, c, cb, wv, ln,
                              [&](long long g_row, int col_base, const float (&o4)[4], int) {
                                  store4_out(mat.y, mat.y_kind, g_row * mat.N + col_base, o4);
                              });
        });
}

template <int K2, bool NT, bool PRE = false>
__device__ __forceinline__ void dense_body_fast(const Exl3W4A8DenseArgs a) {
    int bx, by;
    ptw1_band_tile(bx, by);
    const int nb = a.nb0 + bx;
    if (nb >= (a.mat.N >> 7)) return;
    dense_tile_fast<K2, NT, PRE>(a.mat, a.m0 + by * kPtwBM, min(a.M, a.m0 + a.m_count), nb, a.K);
}

template <int K2, bool NT, bool PRE = false>
__device__ __forceinline__ void dense_group_body_fast(const Exl3W4A8DenseGroupArgs a) {
    int bx, by;
    ptw1_band_tile(bx, by);
    int nb = a.nb0 + bx;
    int sel = -1;
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        const int blocks = a.mats[m].N >> 7;
        if (sel < 0 && nb < blocks) sel = m;
        else if (sel < 0) nb -= blocks;
    }
    if (sel < 0) return;
    Exl3W4A8DenseMat mat = a.mats[0];
    if (sel == 1) mat = a.mats[1];
    else if (sel == 2) mat = a.mats[2];
    else if (sel == 3) mat = a.mats[3];
    dense_tile_fast<K2, NT, PRE>(mat, a.m0 + by * kPtwBM, min(a.M, a.m0 + a.m_count), nb, a.K);
}

__device__ __forceinline__ float ptw1_bf16_round(float v) {
    return __uint_as_float(static_cast<uint32_t>(bf16_bits(v)) << 16);
}

__device__ __forceinline__ float ptw1_wave_sum32(float sum) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    return sum;
}

// The fused 4-stream HC write + deterministic `part_sq` of one row's 128 outputs at `col_base` (block col_base >> 7).
__device__ __forceinline__ void ptw1_hc_emit(const Exl3W4A8DenseHcArgs& a, int nb_n, int h_rs, long long h_ss,
                                             long long g_row, int col_base, const float (&o4)[4], int lane) {
    const int nb = col_base >> 7;
    const bool fast_bf16 = (uniform_i32(a.kind) == 2 && uniform_i32(a.streams) == 4);
    if (fast_bf16) {
        float b4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) b4[j] = ptw1_bf16_round(o4[j]);
        const u32x2 inj_raw = *gl(reinterpret_cast<const u32x2*>(
            static_cast<const uint16_t*>(a.inject) + g_row * 4));
        uint16_t* hb = static_cast<uint16_t*>(a.h) + g_row * h_rs + col_base;
        const u32x2 h0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(hb)));
        const u32x2 h1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(hb + h_ss)));
        const u32x2 h2 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(hb + 2 * h_ss)));
        const u32x2 h3 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(hb + 3 * h_ss)));
#pragma clang loop unroll(disable)
        for (int s = 0; s < 4; ++s) {
            const u32x2 hr = (s == 0) ? h0 : (s == 1) ? h1 : (s == 2) ? h2 : h3;
            const uint32_t iw = (s < 2) ? inj_raw[0] : inj_raw[1];
            const float injs = __uint_as_float((s & 1) ? (iw & 0xffff0000u) : (iw << 16));
            const float h4[4] = {
                __uint_as_float((hr[0] & 0xffffu) << 16),
                __uint_as_float(hr[0] & 0xffff0000u),
                __uint_as_float((hr[1] & 0xffffu) << 16),
                __uint_as_float(hr[1] & 0xffff0000u),
            };
            uint32_t ob[4];
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float add = ptw1_bf16_round(b4[j] * injs);
                ob[j] = bf16_bits(h4[j] + add);
                const float hn = __uint_as_float(ob[j] << 16);
                sq += hn * hn;
            }
            __builtin_nontemporal_store(
                u32x2{ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16)},
                reinterpret_cast<u32x2*>(hb + static_cast<long long>(s) * h_ss));
            if (a.part_sq != nullptr) {
                const float tot = ptw1_wave_sum32(sq);
                if (lane == 0) a.part_sq[(g_row * 4 + s) * nb_n + nb] = tot;
            }
        }
        return;
    }
    float b4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) b4[j] = rounded(o4[j], a.kind);
#pragma clang loop unroll(disable)
    for (int s = 0; s < a.streams; ++s) {
        const long long hat = g_row * h_rs + static_cast<long long>(s) * h_ss + col_base;
        float h4[4];
        load4(a.h, a.kind, hat, h4);
        const float inj = load(a.inject, a.kind, g_row * a.streams + s);
        float hn[4];
        float sq = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            hn[j] = rounded(h4[j] + rounded(b4[j] * inj, a.kind), a.kind);
            sq += hn[j] * hn[j];
        }
        store4_out(a.h, a.kind, hat, hn);
        if (a.part_sq != nullptr) {
            const float tot = ptw1_wave_sum32(sq);
            if (lane == 0) a.part_sq[(g_row * a.streams + s) * nb_n + nb] = tot;
        }
    }
}

template <int K2, bool NT, bool PRE = false>
__device__ __forceinline__ void dense_hc_body_fast(const Exl3W4A8DenseHcArgs a) {
    int bx, by;
    ptw1_band_tile(bx, by);
    const int nb = a.nb0 + bx;
    const int nb_n = a.N >> 7;
    if (nb >= nb_n) return;
    const int block_row0 = a.m0 + by * kPtwBM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(kPtwBM, rows_end - block_row0);
    if (cnt <= 0) return;
    const uint32_t* t_base = a.T + static_cast<long long>(nb) * a.stride_nb;
    const int h_rs = uniform_i32((a.h_row_stride > 0) ? a.h_row_stride : (a.streams * a.N));
    const long long h_ss = static_cast<long long>(uniform_i32((a.h_stream_stride > 0) ? a.h_stream_stride : a.N));

    ptw1_core<K2, NT, PRE>(
        a.xq, a.x_scale, a.x_sum, t_base, a.stride_k, a.svh, block_row0, cnt, nb, a.K,
        [&](const auto& dot, auto& e, const float (&sv)[4], int r0, int c, int cb, int wv, int ln) {
            ptw1_run_epilogue(dot, e, sv, r0, c, cb, wv, ln,
                              [&](long long g_row, int col_base, const float (&o4)[4], int lane) {
                                  ptw1_hc_emit(a, nb_n, h_rs, h_ss, g_row, col_base, o4, lane);
                              });
        });
}

// dense_hc on the wide 256x256 BK=64 core over N-block-major prepacked B (`a.T`, nb0 counts 256-col pairs).
__device__ __forceinline__ void dense_hc_wide_body(const Exl3W4A8DenseHcArgs a) {
    int bx, by;
    ptw1_band_tile(bx, by);
    const int nb_n = a.N >> 7;
    const int nb0 = (a.nb0 + bx) * 2;
    if (nb0 >= nb_n) return;
    const int nb1 = min(nb0 + 1, nb_n - 1);
    const bool has_nb1 = (nb0 + 1) < nb_n;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    const int h_rs = uniform_i32((a.h_row_stride > 0) ? a.h_row_stride : (a.streams * a.N));
    const long long h_ss = static_cast<long long>(uniform_i32((a.h_stream_stride > 0) ? a.h_stream_stride : a.N));
    w4a8_i8wide_tile_256x256_bk64(a.xq, a.x_scale, a.x_sum, a.T, a.svh, row0, cnt, nb0, nb1, has_nb1, a.K,
                                  [&](long long g_row, int col_base, const float (&o4)[4], int lane) {
                                      ptw1_hc_emit(a, nb_n, h_rs, h_ss, g_row, col_base, o4, lane);
                                  });
}

__device__ __forceinline__ void dense_wide_body(const Exl3W4A8DenseArgs a) {
    int bx, by;
    ptw1_band_tile(bx, by);
    const int nb0 = (a.nb0 + bx) * 2;
    const int nb_tot = a.mat.N >> 7;
    if (nb0 >= nb_tot) return;
    const int nb1 = min(nb0 + 1, nb_tot - 1);
    const bool has_nb1 = (nb0 + 1) < nb_tot;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    w4a8_i8core_256x256_bk64(a.mat, row0, cnt, nb0, nb1, has_nb1, a.K);
}

__device__ __forceinline__ void dense_group_wide_body(const Exl3W4A8DenseGroupArgs a) {
    int bx, by;
    ptw1_band_tile(bx, by);
    int pair = a.nb0 + bx;
    int sel = -1;
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        const int pairs_m = ((a.mats[m].N >> 7) + 1) >> 1;
        if (sel < 0 && pair < pairs_m) sel = m;
        else if (sel < 0) pair -= pairs_m;
    }
    if (sel < 0) return;
    Exl3W4A8DenseMat mat = a.mats[0];
    if (sel == 1) mat = a.mats[1];
    else if (sel == 2) mat = a.mats[2];
    else if (sel == 3) mat = a.mats[3];
    const int nb_m = mat.N >> 7;
    const int nb0 = pair * 2;
    const int nb1 = min(nb0 + 1, nb_m - 1);
    const bool has_nb1 = (nb0 + 1) < nb_m;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    w4a8_i8core_256x256_bk64(mat, row0, cnt, nb0, nb1, has_nb1, a.K);
}

__device__ __forceinline__ void dense_nb128_body(const Exl3W4A8DenseArgs a) {
    int bx, by;
    ptw1_band_tile(bx, by);
    const int nb = a.nb0 + bx;
    if (nb >= (a.mat.N >> 7)) return;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    w4a8_i8core_256x128_bk32(a.mat, row0, cnt, nb, a.K);
}

__device__ __forceinline__ void dense_group_nb128_body(const Exl3W4A8DenseGroupArgs a) {
    int bx, by;
    ptw1_band_tile(bx, by);
    int nb = a.nb0 + bx;
    int sel = -1;
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        const int blocks = a.mats[m].N >> 7;
        if (sel < 0 && nb < blocks) sel = m;
        else if (sel < 0) nb -= blocks;
    }
    if (sel < 0) return;
    Exl3W4A8DenseMat mat = a.mats[0];
    if (sel == 1) mat = a.mats[1];
    else if (sel == 2) mat = a.mats[2];
    else if (sel == 3) mat = a.mats[3];
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    w4a8_i8core_256x128_bk32(mat, row0, cnt, nb, a.K);
}

__device__ __forceinline__ void f16_dense_group_wide_body(const Exl3F16DenseGroupArgs a) {
    int bx, by;
    ptw1_band_tile(bx, by);
    int pair = a.nb0 + bx;
    int sel = -1;
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        const int pairs_m = ((a.mats[m].N >> 7) + 1) >> 1;
        if (sel < 0 && pair < pairs_m) sel = m;
        else if (sel < 0) pair -= pairs_m;
    }
    if (sel < 0) return;
    Exl3F16DenseMat mat = a.mats[0];
    if (sel == 1) mat = a.mats[1];
    else if (sel == 2) mat = a.mats[2];
    else if (sel == 3) mat = a.mats[3];
    const int nb_m = mat.N >> 7;
    const int nb0 = pair * 2;
    const int nb1 = min(nb0 + 1, nb_m - 1);
    const bool has_nb1 = (nb0 + 1) < nb_m;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    f16_wide_core_256x256_bk32(mat, row0, cnt, nb0, nb1, has_nb1, a.K);
}

}  // namespace

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_PTW1_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#define TF_EXL3_PTW1_LB512 __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8)))
#define TF_EXL3_PTW1_HC_PRE_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_EXL3_PTW1_LB __launch_bounds__(256)
#define TF_EXL3_PTW1_LB512 __launch_bounds__(512)
#define TF_EXL3_PTW1_HC_PRE_LB __launch_bounds__(256)
#endif

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_W4A8_FAST_SET(K2_)                                                                                     \
    extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_k##K2_(const Exl3W4A8DenseArgs a) {            \
        dense_body_fast<K2_, false>(a);                                                                                \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_group_k##K2_(const Exl3W4A8DenseGroupArgs a) { \
        dense_group_body_fast<K2_, false>(a);                                                                          \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_hc_k##K2_(const Exl3W4A8DenseHcArgs a) {       \
        dense_hc_body_fast<K2_, false>(a);                                                                             \
    }
#else
#define TF_EXL3_W4A8_FAST_SET(K2_)                                                                                     \
    extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_k##K2_(const Exl3W4A8DenseArgs) {              \
        __builtin_trap();                                                                                              \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_group_k##K2_(const Exl3W4A8DenseGroupArgs) {   \
        __builtin_trap();                                                                                              \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_hc_k##K2_(const Exl3W4A8DenseHcArgs) {         \
        __builtin_trap();                                                                                              \
    }
#endif

TF_EXL3_W4A8_FAST_SET(4)
TF_EXL3_W4A8_FAST_SET(6)
TF_EXL3_W4A8_FAST_SET(8)
TF_EXL3_W4A8_FAST_SET(10)
TF_EXL3_W4A8_FAST_SET(12)
TF_EXL3_W4A8_FAST_SET(16)
#undef TF_EXL3_W4A8_FAST_SET

#if TF_DEVICE_WMMA_GFX12
extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_pre(const Exl3W4A8DenseArgs a) {
    dense_body_fast<16, false, true>(a);
}
extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_group_pre(const Exl3W4A8DenseGroupArgs a) {
    dense_group_body_fast<16, false, true>(a);
}
extern "C" __global__ void TF_EXL3_PTW1_HC_PRE_LB tf_exl3_w4a8_ptw1_dense_hc_pre(const Exl3W4A8DenseHcArgs a) {
    dense_hc_body_fast<16, false, true>(a);
}
#else
extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_pre(const Exl3W4A8DenseArgs) { __builtin_trap(); }
extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_group_pre(const Exl3W4A8DenseGroupArgs) { __builtin_trap(); }
extern "C" __global__ void TF_EXL3_PTW1_HC_PRE_LB tf_exl3_w4a8_ptw1_dense_hc_pre(const Exl3W4A8DenseHcArgs) { __builtin_trap(); }
#endif

// Decodes `tiles` stored 16x16 trellis tiles into frag-native uint8 B (lane l's 8 bytes at word 2l), one wave a tile.
#define TF_EXL3_W4A8_PREPACK(K2_)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_w4a8_prepack_k##K2_(const uint32_t* __restrict__ t, uint32_t* __restrict__ q, long long tiles) {           \
        const long long tile = static_cast<long long>(blockIdx.x) * 8 + (threadIdx.x >> 5);                          \
        if (tile >= tiles) return;                                                                                     \
        const int lane = threadIdx.x & 31;                                                                             \
        const i32x2 b = decode_tile_b_u8<K2_>(t + tile * (4 * K2_), CompactWin<K2_>(lane));                         \
        reinterpret_cast<i32x2*>(q + tile * 64)[lane] = b;                                                             \
    }

TF_EXL3_W4A8_PREPACK(4)
TF_EXL3_W4A8_PREPACK(6)
TF_EXL3_W4A8_PREPACK(8)
TF_EXL3_W4A8_PREPACK(10)
TF_EXL3_W4A8_PREPACK(12)
TF_EXL3_W4A8_PREPACK(16)
#undef TF_EXL3_W4A8_PREPACK

#if TF_DEVICE_WMMA_GFX12
extern "C" __global__ void TF_EXL3_PTW1_LB512 tf_exl3_w4a8_ptw1_dense_wide(const Exl3W4A8DenseArgs a) {
    dense_wide_body(a);
}
extern "C" __global__ void TF_EXL3_PTW1_LB512 tf_exl3_w4a8_ptw1_dense_group_wide(const Exl3W4A8DenseGroupArgs a) {
    dense_group_wide_body(a);
}
extern "C" __global__ void TF_EXL3_PTW1_LB512 tf_exl3_w4a8_ptw1_dense_hc_wide(const Exl3W4A8DenseHcArgs a) {
    dense_hc_wide_body(a);
}
extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_nb128(const Exl3W4A8DenseArgs a) {
    dense_nb128_body(a);
}
extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_group_nb128(const Exl3W4A8DenseGroupArgs a) {
    dense_group_nb128_body(a);
}
#define TF_EXL3_W4A8_PREPACK_NB(K2_)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_w4a8_prepack_nb_group_k##K2_(const Exl3W4A8PrepackGroupArgs a) {                                           \
        prepack_nb_group_body<K2_>(a);                                                                                 \
    }
extern "C" __global__ void TF_EXL3_PTW1_LB512 tf_exl3_f16_dense_group_wide(const Exl3F16DenseGroupArgs a) {
    f16_dense_group_wide_body(a);
}
#define TF_EXL3_F16_PREPACK_NB(K2_)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_f16_prepack_nb_group_k##K2_(const Exl3F16PrepackGroupArgs a) {                                             \
        prepack_f16_nb_group_body<K2_>(a);                                                                             \
    }
#else
extern "C" __global__ void TF_EXL3_PTW1_LB512 tf_exl3_w4a8_ptw1_dense_wide(const Exl3W4A8DenseArgs) { __builtin_trap(); }
extern "C" __global__ void TF_EXL3_PTW1_LB512 tf_exl3_w4a8_ptw1_dense_group_wide(const Exl3W4A8DenseGroupArgs) { __builtin_trap(); }
extern "C" __global__ void TF_EXL3_PTW1_LB512 tf_exl3_w4a8_ptw1_dense_hc_wide(const Exl3W4A8DenseHcArgs) { __builtin_trap(); }
extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_nb128(const Exl3W4A8DenseArgs) { __builtin_trap(); }
extern "C" __global__ void TF_EXL3_PTW1_LB tf_exl3_w4a8_ptw1_dense_group_nb128(const Exl3W4A8DenseGroupArgs) { __builtin_trap(); }
#define TF_EXL3_W4A8_PREPACK_NB(K2_)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_w4a8_prepack_nb_group_k##K2_(const Exl3W4A8PrepackGroupArgs) { __builtin_trap(); }
extern "C" __global__ void TF_EXL3_PTW1_LB512 tf_exl3_f16_dense_group_wide(const Exl3F16DenseGroupArgs) { __builtin_trap(); }
#define TF_EXL3_F16_PREPACK_NB(K2_)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_exl3_f16_prepack_nb_group_k##K2_(const Exl3F16PrepackGroupArgs) { __builtin_trap(); }
#endif

TF_EXL3_W4A8_PREPACK_NB(4)
TF_EXL3_W4A8_PREPACK_NB(6)
TF_EXL3_W4A8_PREPACK_NB(8)
TF_EXL3_W4A8_PREPACK_NB(10)
TF_EXL3_W4A8_PREPACK_NB(12)
TF_EXL3_W4A8_PREPACK_NB(16)
#undef TF_EXL3_W4A8_PREPACK_NB

TF_EXL3_F16_PREPACK_NB(4)
TF_EXL3_F16_PREPACK_NB(6)
TF_EXL3_F16_PREPACK_NB(8)
TF_EXL3_F16_PREPACK_NB(10)
TF_EXL3_F16_PREPACK_NB(12)
TF_EXL3_F16_PREPACK_NB(16)
#undef TF_EXL3_F16_PREPACK_NB
