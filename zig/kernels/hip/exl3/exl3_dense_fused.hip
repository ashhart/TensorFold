// Fused EXL3 dense prefill epilogues (HC write + part_sq, residual add, gated add) on 256T WMMA and the wide FP16 core.

#include "exl3/exl3_dense_body.hpp"
#include "exl3/exl3_f16_wide.hpp"

namespace {

using namespace tf::exl3;

// Epilogue modes: 0 = residual add, 1 = 4-stream HC write + part_sq, 2 = row-gated residual add.
struct Exl3DenseFusedArgs {
    const __half* xh;        // [M, K] FP16 rotated input
    const uint32_t* T;       // EXL3 trellis words
    long long stride_k;
    long long stride_nb;
    const __half* svh;       // [N] FP16 output rotation scale
    const float* rinv;       // [M] FP32 optional per-row RMSNorm scale (nullptr disables)
    void* out;               // [M, N] (mode 0/2) or [M, S * N] streams h in-place (mode 1)
    const void* aux;         // [M, N] residual (mode 0/2, may alias out) or [M, S] inject (mode 1)
    const float* row_gate;   // [M] FP32 optional scalar gate per row (mode 2; stride `gate_stride`, offset `gate_off`)
    float* part_sq;          // [M, S, N / 128] FP32 partial sum-of-squares (mode 1, optional)
    int kind;                // 0: fp32 (mode 0/2), 1: fp16, 2: bf16
    int epi_mode;            // 0: residual add, 1: HC write + part_sq, 2: row-gated residual add
    int streams;             // S (mode 1, e.g. 4)
    int gate_stride;         // stride of row_gate per row (mode 2, e.g. top_k + 1)
    int gate_off;            // offset inside row_gate (mode 2, e.g. top_k)
    int M;
    int K;
    int N;
    int m0;
    int m_count;
    int nb0;
    int h_row_stride;
    int h_stream_stride;
};

__device__ __forceinline__ void dense_fused_emit(const Exl3DenseFusedArgs& a, int nb, int nb_n, long long g_row,
                                                 int col_base, const float (&raw4)[4], int lane) {
    const float rscale = (a.rinv != nullptr) ? a.rinv[g_row] : 1.f;
    float o4[4] = {raw4[0] * rscale, raw4[1] * rscale, raw4[2] * rscale, raw4[3] * rscale};

    if (a.epi_mode == 1) {
        const int h_rs = (a.h_row_stride > 0) ? a.h_row_stride : (a.streams * a.N);
        const long long h_ss = static_cast<long long>((a.h_stream_stride > 0) ? a.h_stream_stride : a.N);
        if (uniform_i32(a.kind) == 2 && uniform_i32(a.streams) == 4) {
            float b4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) b4[j] = __uint_as_float(static_cast<uint32_t>(bf16_bits(o4[j])) << 16);
            const u32x2 inj_raw = *gl(reinterpret_cast<const u32x2*>(
                static_cast<const uint16_t*>(a.aux) + g_row * 4));
            uint16_t* hb = static_cast<uint16_t*>(a.out) + g_row * h_rs + col_base;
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
                    const float add = __uint_as_float(static_cast<uint32_t>(bf16_bits(b4[j] * injs)) << 16);
                    ob[j] = bf16_bits(h4[j] + add);
                    const float hn = __uint_as_float(ob[j] << 16);
                    sq += hn * hn;
                }
                __builtin_nontemporal_store(
                    u32x2{ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16)},
                    reinterpret_cast<u32x2*>(hb + static_cast<long long>(s) * h_ss));
                if (a.part_sq != nullptr) {
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
                    if (lane == 0) a.part_sq[(g_row * 4 + s) * nb_n + nb] = sq;
                }
            }
            return;
        }
        float b4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) b4[j] = rounded(o4[j], a.kind);
        for (int s = 0; s < a.streams; ++s) {
            const long long hat = g_row * h_rs + static_cast<long long>(s) * h_ss + col_base;
            float h4[4];
            load4(a.out, a.kind, hat, h4);
            const float inj = load(a.aux, a.kind, g_row * a.streams + s);
            float hn[4];
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                hn[j] = rounded(h4[j] + rounded(b4[j] * inj, a.kind), a.kind);
                sq += hn[j] * hn[j];
            }
            store4_out(a.out, a.kind, hat, hn);
            if (a.part_sq != nullptr) {
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
                if (lane == 0) a.part_sq[(g_row * a.streams + s) * nb_n + nb] = sq;
            }
        }
    } else if (a.epi_mode == 2) {
        const float g = (a.row_gate != nullptr) ? a.row_gate[g_row * a.gate_stride + a.gate_off] : 1.f;
        const long long dst = g_row * a.N + col_base;
        float r4[4];
        load4(a.aux, a.kind, dst, r4);
        float y4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) y4[j] = r4[j] + o4[j] * g;
        store4_out(a.out, a.kind, dst, y4);
    } else {
        const long long dst = g_row * a.N + col_base;
        float r4[4];
        load4(a.aux, a.kind, dst, r4);
        float y4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) y4[j] = r4[j] + (a.kind == 0 ? o4[j] : rounded(o4[j], a.kind));
        store4_out(a.out, a.kind, dst, y4);
    }
}

template <int K2>
__device__ __forceinline__ void dense_fused_body(const Exl3DenseFusedArgs& a) {
    int bx, by;
    band_tile(bx, by);
    const int nb = a.nb0 + bx;
    const int nb_n = a.N >> 7;
    if (nb >= nb_n) return;
    const int block_row0 = a.m0 + by * kDenBM;
    const int rows_end = min(a.M, a.m0 + a.m_count);

    dense_tile_f16_core<K2>(a.xh, a.T, a.stride_k, a.stride_nb, a.svh, block_row0, rows_end, nb, a.K,
                            [&](long long g_row, int col_base, const float (&raw4)[4], int lane) {
                                dense_fused_emit(a, nb, nb_n, g_row, col_base, raw4, lane);
                            });
}

// `T` is the N-block-major f16x8 prepack (`tf_exl3_f16_prepack_nb_group_k*`); one block covers 2 N-blocks.
__device__ __forceinline__ void dense_fused_wide_body(const Exl3DenseFusedArgs& a) {
    int bx, by;
    if ((a.K & 31) != 0 || (a.N & 127) != 0) return;
    ptw1_band_tile(bx, by);
    const int nb_n = a.N >> 7;
    const int nb0 = a.nb0 + 2 * bx;
    if (nb0 >= nb_n) return;
    const int nb1 = min(nb0 + 1, nb_n - 1);
    const bool has_nb1 = (nb0 + 1) < nb_n;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    f16_wide_tile_256x256_bk32(a.xh, a.T, a.svh, row0, cnt, nb0, nb1, has_nb1, a.K,
                               [&](long long g_row, int col_base, const float (&raw4)[4], int lane) {
                                   dense_fused_emit(a, col_base >> 7, nb_n, g_row, col_base, raw4, lane);
                               });
}

}  // namespace

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_FUS_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#define TF_EXL3_FUS_LB512 __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_EXL3_FUS_LB __launch_bounds__(256)
#define TF_EXL3_FUS_LB512 __launch_bounds__(512)
#endif

#define TF_EXL3_DENSE_FUSED(K2_)                                                                                       \
    extern "C" __global__ void TF_EXL3_FUS_LB tf_exl3_dense_fused_k##K2_(const Exl3DenseFusedArgs a) {                 \
        dense_fused_body<K2_>(a);                                                                                      \
    }

TF_EXL3_DENSE_FUSED(4)
TF_EXL3_DENSE_FUSED(6)
TF_EXL3_DENSE_FUSED(8)
TF_EXL3_DENSE_FUSED(10)
TF_EXL3_DENSE_FUSED(12)
TF_EXL3_DENSE_FUSED(16)
#undef TF_EXL3_DENSE_FUSED

extern "C" __global__ void TF_EXL3_FUS_LB512 tf_exl3_dense_fused_wide(const Exl3DenseFusedArgs a) {
#if TF_DEVICE_WMMA_GFX12
    dense_fused_wide_body(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
