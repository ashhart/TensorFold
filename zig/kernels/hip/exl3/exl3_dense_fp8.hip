// Opt-in gfx12 FP8 WMMA variant of EXL3 dense, grouped, and fused-epilogue prefill GEMMs (per-128-K block scales).

#include "exl3/exl3_dense_fp8_body.hpp"

namespace {

using namespace tf::exl3;

struct Exl3Fp8RotGroupArgs {
    const void* x;
    int x_kind;
    const __half* suh[kMaxGroup];
    uint8_t* xh_fp8[kMaxGroup];
    float* xa_blk[kMaxGroup];
    int count;
    int M;
    int K;
    int m0;
};

struct Exl3Fp8QuantGroupArgs {
    const __half* xh[kMaxGroup];
    uint8_t* xh_fp8[kMaxGroup];
    float* xa_blk[kMaxGroup];
    int count;
    int M;
    int K;
    int m0;
};

struct Exl3Fp8DenseMat {
    const uint8_t* xh_fp8;
    const float* xa_blk;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    int y_kind;
    int N;
};

struct Exl3Fp8DenseArgs {
    Exl3Fp8DenseMat mat;
    int M;
    int K;
    int m0;
    int m_count;
    int nb0;
};

struct Exl3Fp8DenseGroupArgs {
    Exl3Fp8DenseMat mats[kMaxGroup];
    int count;
    int M;
    int K;
    int m0;
    int m_count;
    int nb0;
};

struct Exl3Fp8DenseFusedArgs {
    const uint8_t* xh_fp8;
    const float* xa_blk;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    const float* rinv;
    void* out;
    const void* aux;
    const float* row_gate;
    float* part_sq;
    int kind;
    int epi_mode;
    int streams;
    int gate_stride;
    int gate_off;
    int M;
    int K;
    int N;
    int m0;
    int m_count;
    int nb0;
    int h_row_stride;
    int h_stream_stride;
};

}  // namespace

// Single-pass barrier-free per-128-K-block rot_in + FP8 E4M3FN quant of x against 1..4 suh vectors (any K % 128 == 0).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_rot_in_group_fp8(const Exl3Fp8RotGroupArgs a) {
    const int row = a.m0 + static_cast<int>(blockIdx.x);
    if (row >= a.M) return;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int blocks = a.K >> 7;
    const long long row_off = static_cast<long long>(row) * a.K;

    for (int blk = wave; blk < blocks; blk += 4) {
        const int k = blk * 128 + 4 * lane;
        float xv[4];
        load4(a.x, a.x_kind, row_off + k, xv);
        const long long sc_at = static_cast<long long>(blk) * a.M + row;
#pragma unroll
        for (int m = 0; m < kMaxGroup; ++m) {
            if (m >= a.count) break;
            float sv[4];
            load4_f16(a.suh[m], k, sv);
            float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
            store4_fp8_blk128(a.xh_fp8[m], a.xa_blk[m], row_off + k, sc_at, o4, lane);
        }
    }
}

// Single-pass barrier-free per-128-K-block FP16 xh -> FP8 E4M3FN fallback quantizer (unused on fused producer paths).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_quant_xh_group_fp8(const Exl3Fp8QuantGroupArgs a) {
    const int row = a.m0 + static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (row >= a.M || m >= a.count) return;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int blocks = a.K >> 7;
    const long long row_off = static_cast<long long>(row) * a.K;
    const __half* xh = a.xh[m];
    uint8_t* xh_fp8 = a.xh_fp8[m];
    float* xa_blk = a.xa_blk[m];

    for (int blk = wave; blk < blocks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float v[4];
        load4_f16(xh, row_off + k, v);
        store4_fp8_blk128(xh_fp8, xa_blk, row_off + k, static_cast<long long>(blk) * a.M + row, v, lane);
    }
}

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_FP8_DEN_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_EXL3_FP8_DEN_LB __launch_bounds__(256)
#endif

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_FP8_DENSE_KERNELS(K2_)                                                                                 \
    extern "C" __global__ void TF_EXL3_FP8_DEN_LB tf_exl3_dense_fp8_k##K2_(const Exl3Fp8DenseArgs a) {                 \
        int bx, by;                                                                                                    \
        band_tile(bx, by);                                                                                             \
        const int nb = a.nb0 + bx;                                                                                     \
        if (nb * 128 >= a.mat.N) return;                                                                               \
        dense_tile_fp8_core<K2_>(a.mat.xh_fp8, a.mat.xa_blk, a.mat.T, a.mat.stride_k, a.mat.stride_nb, a.mat.svh,      \
                                 a.m0 + by * kDenBM, min(a.M, a.m0 + a.m_count), nb, a.M, a.K,                         \
                                 [&](long long g_row, int col_base, const float (&o4)[4], int) {                       \
                                     store4_out(a.mat.y, a.mat.y_kind, g_row * a.mat.N + col_base, o4);                \
                                 });                                                                                   \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_FP8_DEN_LB tf_exl3_dense_group_fp8_k##K2_(const Exl3Fp8DenseGroupArgs a) {      \
        int bx, by;                                                                                                    \
        band_tile(bx, by);                                                                                             \
        int nb = a.nb0 + bx;                                                                                           \
        int sel = -1;                                                                                                  \
        for (int m = 0; m < kMaxGroup; ++m) {                                                                          \
            if (m >= a.count) break;                                                                                   \
            const int blocks = a.mats[m].N >> 7;                                                                       \
            if (sel < 0 && nb < blocks) sel = m;                                                                       \
            else if (sel < 0) nb -= blocks;                                                                            \
        }                                                                                                              \
        if (sel < 0) return;                                                                                           \
        Exl3Fp8DenseMat chosen = a.mats[0];                                                                            \
        if (sel == 1) chosen = a.mats[1];                                                                              \
        else if (sel == 2) chosen = a.mats[2];                                                                         \
        else if (sel == 3) chosen = a.mats[3];                                                                         \
        dense_tile_fp8_core<K2_>(chosen.xh_fp8, chosen.xa_blk, chosen.T, chosen.stride_k, chosen.stride_nb,            \
                                 chosen.svh, a.m0 + by * kDenBM, min(a.M, a.m0 + a.m_count), nb, a.M, a.K,             \
                                 [&](long long g_row, int col_base, const float (&o4)[4], int) {                       \
                                     store4_out(chosen.y, chosen.y_kind, g_row * chosen.N + col_base, o4);             \
                                 });                                                                                   \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_FP8_DEN_LB tf_exl3_dense_fused_fp8_k##K2_(const Exl3Fp8DenseFusedArgs a) {      \
        int bx, by;                                                                                                    \
        band_tile(bx, by);                                                                                             \
        const int nb = a.nb0 + bx;                                                                                     \
        const int nb_n = a.N >> 7;                                                                                     \
        if (nb >= nb_n) return;                                                                                        \
        dense_tile_fp8_core<K2_>(                                                                                      \
            a.xh_fp8, a.xa_blk, a.T, a.stride_k, a.stride_nb, a.svh, a.m0 + by * kDenBM, min(a.M, a.m0 + a.m_count),   \
            nb, a.M, a.K, [&](long long g_row, int col_base, const float (&raw4)[4], int lane) {                       \
                const float rscale = (a.rinv != nullptr) ? a.rinv[g_row] : 1.f;                                        \
                float o4[4] = {raw4[0] * rscale, raw4[1] * rscale, raw4[2] * rscale, raw4[3] * rscale};                \
                if (a.epi_mode == 1) {                                                                                 \
                    const int h_rs = (a.h_row_stride > 0) ? a.h_row_stride : (a.streams * a.N);                        \
                    const long long h_ss = static_cast<long long>((a.h_stream_stride > 0) ? a.h_stream_stride : a.N);  \
                    float b4[4];                                                                                       \
                    for (int j = 0; j < 4; ++j) b4[j] = rounded(o4[j], a.kind);                                        \
                    for (int s = 0; s < a.streams; ++s) {                                                              \
                        const long long hat = g_row * h_rs + static_cast<long long>(s) * h_ss + col_base;              \
                        float h4[4];                                                                                   \
                        load4(a.out, a.kind, hat, h4);                                                                 \
                        const float inj = load(a.aux, a.kind, g_row * a.streams + s);                                  \
                        float hn[4];                                                                                   \
                        float sq = 0.f;                                                                                \
                        for (int j = 0; j < 4; ++j) {                                                                  \
                            hn[j] = rounded(h4[j] + rounded(b4[j] * inj, a.kind), a.kind);                             \
                            sq += hn[j] * hn[j];                                                                       \
                        }                                                                                              \
                        store4_out(a.out, a.kind, hat, hn);                                                            \
                        if (a.part_sq != nullptr) {                                                                    \
                            for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);                  \
                            if (lane == 0) a.part_sq[(g_row * a.streams + s) * nb_n + nb] = sq;                        \
                        }                                                                                              \
                    }                                                                                                  \
                } else if (a.epi_mode == 2) {                                                                          \
                    const float g = (a.row_gate != nullptr) ? a.row_gate[g_row * a.gate_stride + a.gate_off] : 1.f;    \
                    const long long dst = g_row * a.N + col_base;                                                      \
                    float r4[4];                                                                                       \
                    load4(a.aux, a.kind, dst, r4);                                                                     \
                    float y4[4];                                                                                       \
                    for (int j = 0; j < 4; ++j) y4[j] = r4[j] + o4[j] * g;                                             \
                    store4_out(a.out, a.kind, dst, y4);                                                                \
                } else {                                                                                               \
                    const long long dst = g_row * a.N + col_base;                                                      \
                    float r4[4];                                                                                       \
                    load4(a.aux, a.kind, dst, r4);                                                                     \
                    float y4[4];                                                                                       \
                    for (int j = 0; j < 4; ++j) y4[j] = r4[j] + (a.kind == 0 ? o4[j] : rounded(o4[j], a.kind));        \
                    store4_out(a.out, a.kind, dst, y4);                                                                \
                }                                                                                                      \
            });                                                                                                        \
    }
#else
#define TF_EXL3_FP8_DENSE_KERNELS(K2_)                                                                                 \
    extern "C" __global__ void TF_EXL3_FP8_DEN_LB tf_exl3_dense_fp8_k##K2_(const Exl3Fp8DenseArgs) {                   \
        __builtin_trap();                                                                                              \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_FP8_DEN_LB tf_exl3_dense_group_fp8_k##K2_(const Exl3Fp8DenseGroupArgs) {        \
        __builtin_trap();                                                                                              \
    }                                                                                                                  \
    extern "C" __global__ void TF_EXL3_FP8_DEN_LB tf_exl3_dense_fused_fp8_k##K2_(const Exl3Fp8DenseFusedArgs) {        \
        __builtin_trap();                                                                                              \
    }
#endif

TF_EXL3_FP8_DENSE_KERNELS(4)
TF_EXL3_FP8_DENSE_KERNELS(6)
TF_EXL3_FP8_DENSE_KERNELS(8)
TF_EXL3_FP8_DENSE_KERNELS(10)
TF_EXL3_FP8_DENSE_KERNELS(12)
TF_EXL3_FP8_DENSE_KERNELS(16)
#undef TF_EXL3_FP8_DENSE_KERNELS
